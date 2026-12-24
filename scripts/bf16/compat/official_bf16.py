"""Decode official FP8/FP4 checkpoint values to BF16 in memory (no output checkpoint).

The loader dispatches by the concrete model class:
  * target model: decodes only target layers (never ``mtp.*``);
  * DSpark draft: decodes only ``mtp.*`` plus the shared top-level
    ``embed.weight`` / ``head.weight`` entries.
"""
import json
import os
import re
from collections import defaultdict
from pathlib import Path

import torch as th
from safetensors import safe_open

FP4_VALUES = [0., .5, 1., 1.5, 2., 3., 4., 6., -0., -.5, -1., -1.5, -2., -3., -4., -6.]
FP8 = ('F8_E4M3', 'F8_E4M3FN')
ENGRAM = re.compile(r'^layers\.\d+\.engram\.embed\.weight$')
DRAFT_EXTRAS = ('embed.weight', 'head.weight', 'hc_head_fn', 'hc_head_base', 'hc_head_scale')


def _is_draft_model(model):
    """Use an attribute present on DSparkDeepseekV41ForCausalLM and absent on
    AscendDeepseekV41LLMForCausalLM. No target-layer names are inspected."""
    return hasattr(type(model), 'draft_id_to_target_id')


def _expert_id(name):
    """Return the routed expert id for target layers and MTP draft stages.

    Target: layers.{L}.ffn.experts.{E}.w{1,2,3}.weight
    MTP:    mtp.{S}.ffn.experts.{E}.w{1,2,3}.weight

    Shared-expert weights have no numeric expert segment and are not routed
    expert weights; they are decoded as dense FP8.
    """
    parts = name.split('.')
    if (
        len(parts) == 7
        and parts[2] == 'ffn'
        and parts[3].startswith('expert')
        and parts[4].isdigit()
        and parts[5] in ('w1', 'w2', 'w3')
        and parts[6] == 'weight'
    ):
        return int(parts[4])
    return None


def decode(weight, scale, fmt):
    if scale.dtype != th.float8_e8m0fnu or len(weight.shape) != 2:
        raise ValueError(f'Unexpected weight/scale format: {weight.shape}, {scale.dtype}')
    rows, cols = weight.shape
    factors = scale.float()
    if fmt == 'fp4':
        if weight.dtype != th.int8 or (cols * 2) % 32 or factors.shape != (rows, cols // 16):
            raise ValueError(f'Unexpected FP4 layout {weight.shape}, {scale.shape}')
        raw = weight.view(th.uint8)
        table = th.tensor(FP4_VALUES, dtype=th.float32, device='cpu')
        v = th.stack((table[(raw & 15).long()], table[(raw >> 4).long()]), dim=-1)
        v = v.reshape(rows, cols // 16, 32) * factors[:, :, None]
        return v.reshape(rows, cols * 2).to(th.bfloat16)
    if weight.dtype != th.float8_e4m3fn or cols % 32:
        raise ValueError(f'Unexpected FP8 layout {weight.shape}, {weight.dtype}')
    if fmt == 'engram':
        if factors.shape != (rows, cols // 32):
            raise ValueError(f'Unexpected Engram scales {scale.shape}')
        return (weight.float().reshape(rows, cols // 32, 32) * factors[:, :, None]).reshape(rows, cols).to(th.bfloat16)
    if fmt != 'fp8' or rows % 32 or factors.shape != (rows // 32, cols // 32):
        raise ValueError(f'Unexpected dense FP8 scales {scale.shape}, {weight.shape}')
    v = weight.float().reshape(rows // 32, 32, cols // 32, 32)
    return (v * factors[:, None, :, None]).reshape(rows, cols).to(th.bfloat16)


def _draft_local_experts(module, model_config, model, provided):
    """Recompute the draft EP-local expert set from its own config/topology.

    V4.1 DSpark uses 128 routed experts. Its draft parallel config disables
    EPLB because the draft cannot share the target expert layout. Recompute
    the local set from the current draft parallel config and actual ranks, and
    require agreement with BaseModelLoader id set when present.
    """
    nex = int(model_config.get_num_experts())
    if nex <= 0:
        raise RuntimeError(f'Invalid draft expert count: {nex}')

    from vllm.config import get_current_vllm_config
    from vllm.distributed import get_dp_group, get_pcp_group, get_tensor_model_parallel_rank

    parallel_config = get_current_vllm_config().parallel_config
    if parallel_config.enable_eplb:
        raise RuntimeError(
            'BF16 DSpark draft loader requires EPLB disabled for the draft parallel config '
            '(V4.1 DSpark uses its own routed-expert shard)'
        )
    dp_size = parallel_config.data_parallel_size
    tp_size = parallel_config.tensor_parallel_size
    pcp_size = parallel_config.prefill_context_parallel_size
    dp_rank = get_dp_group().rank_in_group if dp_size > 1 else 0
    tp_rank = get_tensor_model_parallel_rank() if tp_size > 1 else 0
    pcp_rank = get_pcp_group().rank_in_group if pcp_size > 1 else 0
    ep_size = dp_size * pcp_size * tp_size
    ep_rank = dp_rank * pcp_size * tp_size + pcp_rank * tp_size + tp_rank
    expected = module.compute_local_expert_ids(
        nex,
        ep_size,
        ep_rank,
        placement=parallel_config.expert_placement_strategy,
    )
    if expected is None or len(expected) == 0:
        raise RuntimeError(
            f'Could not resolve draft EP-local experts: nex={nex}, '
            f'ep_size={ep_size}, ep_rank={ep_rank}'
        )
    expected = set(expected)
    if provided is not None and set(provided) != expected:
        raise RuntimeError(
            'Draft EP weight-filter mismatch: BaseModelLoader ids do not match the '
            f'draft config/actual ranks (configured={sorted(set(provided))}, '
            f'computed={sorted(expected)}, nex={nex}, '
            f'ep_size={ep_size}, ep_rank={ep_rank})'
        )
    return expected

def iter_weights(root, local_experts, *, include_mtp=True, include_main=True, draft_extras=False):
    """Yield decoded BF16 (or already-BF16/F32) checkpoint tensors in name order."""
    root = Path(root)
    weights = json.loads((root / 'model.safetensors.index.json').read_text())['weight_map']
    local_experts = set(local_experts)
    shards = defaultdict(list)
    for name, filename in weights.items():
        if name.endswith('.scale'):
            continue  # consumed alongside the corresponding .weight below
        parts = name.split('.')
        is_mtp = parts[0] == 'mtp'
        if is_mtp:
            if not include_mtp:
                continue
        elif draft_extras and name in DRAFT_EXTRAS:
            pass  # shared target embed/head used by the draft loader
        elif not include_main:
            continue
        expert_id = _expert_id(name)
        if expert_id is not None and expert_id not in local_experts:
            continue
        shards[filename].append(name)

    for filename, names in shards.items():
        with safe_open(root / filename, framework='pt', device='cpu') as sf:
            for name in names:
                if ENGRAM.fullmatch(name):
                    # The model's bound loader reads only this rank's Engram rows.
                    yield name, th.empty(0, device='cpu')
                    continue
                scale_name = name[:-len('.weight')] + '.scale' if name.endswith('.weight') else None
                kind = sf.get_slice(name).get_dtype()
                expert_id = _expert_id(name)
                if scale_name is not None and scale_name in weights:
                    if weights[scale_name] != filename or not name.endswith('.weight'):
                        raise ValueError(f'Unrecognized scale placement for {name}')
                    fmt = 'fp4' if expert_id is not None else 'fp8'
                    yield name, decode(sf.get_tensor(name), sf.get_tensor(scale_name), fmt)
                elif kind in FP8 or expert_id is not None:
                    raise ValueError(f'Missing scale for {name}')
                else:
                    yield name, sf.get_tensor(name)


def patch_loader(module):
    original = module.DefaultModelLoader.get_all_weights

    def get_weights(self, model_config, model):
        if not os.environ.get('BF16_VIEW') or Path(model_config.model).resolve() != Path(os.environ['BF16_VIEW']).resolve():
            yield from original(self, model_config, model)
            return
        if model_config.quantization is not None:
            raise RuntimeError('Official BF16 compatibility loader requires an unquantized BF16 model')

        if _is_draft_model(model):
            local_experts = _draft_local_experts(
                module,
                model_config,
                model,
                getattr(self, 'local_expert_ids', None),
            )
            yield from iter_weights(
                Path(model_config.model),
                local_experts,
                include_mtp=True,
                include_main=False,
                draft_extras=True,
            )
            return

        if not self.local_expert_ids:
            raise RuntimeError('Official BF16 compatibility loader requires EP weight filtering for the target model')
        yield from iter_weights(
            Path(model_config.model),
            self.local_expert_ids,
            include_mtp=False,
            include_main=True,
        )

    module.DefaultModelLoader.get_all_weights = get_weights


def patch_engram(module):
    orig_dtype = module.engram_storage_dtype
    orig_load = module.AscendParallelEngramEmbedding._load_into_storage

    def dtype(root, layer_id):
        found = orig_dtype(root, layer_id)
        return th.bfloat16 if found == th.float8_e4m3fn else found

    def load(self, root, key, chunk_rows):
        root = Path(root)
        index = self._checkpoint_index(root, key)
        scale_name = key[:-len('.weight')] + '.scale' if key.endswith('.weight') else key + '.scale'
        with safe_open(root / index[key], framework='pt', device='cpu') as sf:
            w = sf.get_slice(key)
            if self.weight.dtype != th.bfloat16 or w.get_dtype() not in FP8:
                return orig_load(self, root, key, chunk_rows)
            if index[scale_name] != index[key]:
                raise ValueError(f'Scale shard mismatch: {key}')
            s = sf.get_slice(scale_name)
            start, end = self.vocab_start_idx, self.vocab_end_idx
            for a in range(start, end, min(16384, chunk_rows)):
                b = min(a + min(16384, chunk_rows), end)
                v = decode(w[a:b], s[a:b], 'engram')
                self.weight.data[a - start:b - start].copy_(v)

    module.engram_storage_dtype = dtype
    module.AscendParallelEngramEmbedding._load_into_storage = load

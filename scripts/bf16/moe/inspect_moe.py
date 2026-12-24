#!/usr/bin/env python3
"""Read-only MoE/BF16 diagnostic. No torch/NPU imports and no file writes.

Run after `source ./env.sh`:
    python3 -B "$D/scripts/bf16/moe/inspect_moe.py"
    python3 -B "$D/scripts/bf16/moe/inspect_moe.py" --json
"""
from __future__ import annotations

import glob
import json
import os
import regex as re
import sys
import time
from pathlib import Path


def first(pattern):
    hits = sorted(glob.glob(pattern))
    return hits[0] if hits else None


def read(path):
    if path is None:
        return ""
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except (OSError, ValueError, AttributeError):
        return ""


def has_all(text, *needles):
    return all(n in text for n in needles)


def main():
    D = os.environ.get("PROJ_ROOT") or os.environ.get("D") or os.getcwd()
    R = os.environ.get("R")
    if not R:
        asc = os.environ.get("ASCEND_HOME_PATH") or os.environ.get("ASCEND_HOME_PATH") or ""
        if "/usr/local/Ascend/" in asc:
            R = asc.split("/usr/local/Ascend/")[0]
    report = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "cwd": os.getcwd(), "D": D, "R": R}

    # Model metadata.
    model = {"path": os.path.join(os.environ.get("DSV41_BF16_VIEW") or os.path.join(D, "view"), "config.json")}
    try:
        cfg = json.loads(Path(model["path"]).read_text())
        tcfg = cfg.get("text_config", {}) or {}
        model.update(
            {
                "dtype": cfg.get("dtype"),
                "hidden_size": tcfg.get("hidden_size"),
                "moe_intermediate_size": tcfg.get("moe_intermediate_size"),
                "num_hidden_layers": tcfg.get("num_hidden_layers"),
                "n_routed_experts": tcfg.get("n_routed_experts"),
                "n_shared_experts": tcfg.get("n_shared_experts"),
                "num_experts_per_tok": tcfg.get("num_experts_per_tok"),
                "num_nextn_predict_layers": tcfg.get("num_nextn_predict_layers"),
                "quant_keys_present": {
                    k: tcfg[k]
                    for k in ("moe_quantize", "quantize", "quantization", "load_format")
                    if k in tcfg
                },
            }
        )
    except (OSError, ValueError, AttributeError) as e:
        model["error"] = f"{type(e).__name__}: {e}"
    report["model"] = model

    if not R:
        print("ERROR: R not known; source $D/env.sh first or pass R=...")
        return 2
    A = first(os.path.join(R, "*workspace", "vllm-asc*"))
    W = first(os.path.join(R, "*workspace", "vllm"))
    report["source_roots"] = {"W": W, "A": A}
    if not A:
        print("ERROR: Ascend source tree not found under R=" + repr(R))
        return 2

    # Ops files: one directory level, no recursive glob over huge trees.
    ops_py = sorted(glob.glob(os.path.join(A, "*", "ops", "fused_*", "*.py")))
    direct = {}

    def choose(name_test, pred=None):
        for f in ops_py:
            b = os.path.basename(f)
            if pred and not pred(f, b):
                continue
            if name_test(b):
                return f
        return None

    files = {
        "hardware_profile": first(os.path.join(A, "*", "device", "hardware_profile.py")),
        "ascend_config": first(os.path.join(A, "*", "ascend_config.py")),
        "forward_context": first(os.path.join(A, "*", "ascend_forward_context.py")),
        "routed_experts": choose(
            lambda b: "routed" in b and ("expert" in b or "expert" in b),
            lambda f, b: "AscendUnquantizedFusedMoEMethod" in read(f),
        ),
        "moe_comm_method": choose(lambda b: "comm_method" in b or "moe_comm" in b),
        "token_dispatcher": choose(lambda b: "token" in b and "dispatch" in b),
        "moe_mlp": choose(lambda b: "moe_mlp" in b or "moe_mlp" in b),
        "moe_utils": choose(lambda b: "moe_utils" in b),
        "patch_parallel": first(os.path.join(A, "*", "patch", "platform", "patch_parallel_config.py")),
    }
    shared_hits = []
    for f in ops_py:
        b = os.path.basename(f)
        if ("shared" in b or "sharded" in b) and "expert" in b:
            t = read(f)
            if "A3/INT8" in t and "supported_quant_types" in t:
                shared_hits.append((f, t))
    files["shared_experts"] = shared_hits[0][0] if shared_hits else None
    texts = {k: read(v) for k, v in files.items()}
    report["files"] = files

    # BF16 op delegation evidence: shallow glob only.
    adapter = None
    adapter_txt = ""
    for f in sorted(glob.glob(os.path.join(A, "csrc", "mc2", "*", "*.h"))):
        t = read(f)
        if "aclnnDispatchFFNCombineBF16" in t:
            adapter, adapter_txt = f, t
            break
    bf16_def = None
    bf16_txt = ""
    candidates = sorted(glob.glob(os.path.join(A, "csrc", "mc2", "*bf16*", "op_host", "*.cpp")))
    if not candidates:
        candidates = sorted(glob.glob(os.path.join(A, "csrc", "mc2", "*", "op_host", "*.cpp")))
    for f in candidates:
        t = read(f)
        if "DispatchFFNCombineBF16" in t or "DispatchFFNCombineBF16" in t:
            bf16_def, bf16_txt = f, t
            break
    report["bf16_op_evidence"] = {
        "torch_adapter": adapter,
        "torch_adapter_dtype_dispatch": has_all(adapter_txt, "is_int8", "is_int4", "aclnnDispatchFFNCombineBF16"),
        "torch_adapter_else_bf16": re.search(r"else\s*\{[^}]*aclnnDispatchFFNCombineBF16", adapter_txt, re.S) is not None,
        "bf16_def": bf16_def,
        "bf16_def_has_BF16": ("DT_BF16" in bf16_txt or "DT_BFLOAT16" in bf16_txt),
        "bf16_def_has_INT64_scales": "DT_INT64" in bf16_txt,
    }

    # Policy and selector.
    hpro = texts["hardware_profile"]
    ia = hpro.find("DeviceType.A3:")
    ib = hpro.find("DeviceType.A5:")
    a3blk = hpro[ia:ib] if ia >= 0 and ib > ia else ""
    fwd = texts["forward_context"]
    report["a3_policy"] = {
        "a3_fused_or_capacity": "FUSED_OR_CAPACITY" in a3blk or "FUSED_OR_CAPACITY" in a3blk,
        "a3_has_cann_megamoe": "CANN_MEGAMOE" in a3blk,
        "a3_has_megamoe_mxfp": "CANN_MEGAMOE_MXFP" in a3blk,
        "selector_checks_enable_fused_mc2_1_and_ep_le_32": (
            "enable_fused_mc2 == 1" in fwd and "world_size <= 32" in fwd
        ) or ("enable_fused_mc2 == 1" in fwd and "<= 32" in fwd),
        "files": {"hardware_profile": files["hardware_profile"], "forward_context": files["forward_context"]},
        "note": "FlashComm1 disabled => generic all2all_backend=flashinfer_all2allv is a decoy: A3 uses MoECommPolicy.FUSED_OR_CAPACITY + Ascend select_moe_comm_method; flashinfer_all2allv is deliberately absent from use_sequence_parallel_moe allow-list.",
    }

    acfg = texts["ascend_config"]
    ac_compact = acfg.replace(" ", "")
    report["config_semantics"] = {
        "file": files["ascend_config"],
        "default_enable_fused_mc2_zero": "enable_fused_mc2:int=0" in ac_compact,
        "has_direct_0_1_branch": re.search(r"enable\w*_fused_mc2in\(0,1\)", ac_compact) is not None,
        "2_3_sets_megamoe_supported_from_package": "self._megamoe_supported=importlib.util.find_spec" in ac_compact,
        "flashcomm_off_overrides_generic_all2all": "flashinfer_all2allv" in acfg and "flasheffective" not in acfg and "flashcomm" in acfg.lower(),
        "factory_sets_supported_global": "_MEGA_MOE_SUPPORTED=new_config._megamoe_supported" in ac_compact,
        "note": "=1 direct leaves _megamoe_supported=False; is_mega_moe_supported()=>False; use_cann_megamoe()=>False. =2/3 sets True when CANN package exists.",
    }

    route_txt = texts["routed_experts"]
    comm_txt = texts["moe_comm_method"]
    disp_txt = texts["token_dispatcher"]
    mlp_txt = texts["moe_mlp"]
    report["default_path"] = {
        "route_quant_type_ambient": has_all(route_txt, "quant_type", "QuantType.NONE"),
        "unquant_nz_cast": has_all(route_txt, "npu_format_cast", "ACL_FORMAT_FRACTAL_NZ"),
        "unquant_dummy_int64_scale_and_fp32_bias": has_all(
            route_txt, "dtype=torch.int64", "dtype=torch.float32"
        ),
        "plain_fused_calls_C_ascend_dispatch": has_all(comm_txt, "dispatch_ffn_combine", "max_output_size = 65536"),
        "native_mc2_dispatch_v2": "npu_moe_distribute_dispatch_v2" in disp_txt,
        "native_mc2_combine_v2": "npu_moe_distribute_combine_v2" in disp_txt,
        "mc2_quant_mode_zero_for_unquant": "dispatch_with_quant" in disp_txt and "quant_mode = 0" in disp_txt,
        "alltoallv_cpu_pinned_split": ("pin_memory=True" in disp_txt and "all_to_all" in disp_txt),
        "gmm1_gmm2_npu_grouped":"npu_grouped_matmul" in route_txt and "apply_gmm1" in route_txt and "apply_gmm2" in route_txt,
        "mp_mlp_files": {"moe_comm_method": files["moe_comm_method"], "token_dispatcher": files["token_dispatcher"], "moe_mlp": files["moe_mlp"]},
    }

    shtxt = shared_hits[0][1] if shared_hits else ""
    report["megamoe_gates"] = {
        "a3_shared_fusion_supported_quant_W8A8_W4A8": has_all(shtxt, "QuantType.W8A8", "QuantType.W4A8", "A3/INT8"),
        "megamoe_quant_map_has_NONE": "QuantType.NONE" in texts["moe_utils"],
        "shared_fusion_source": files["shared_experts"],
        "note": "=2/3 enters CANN MegaMoe; CANN quant map has NONE and the current whole-tree whitelist accepts 5120/2304, but A3 shared fusion is only W8A8/W4A8 and BF16 MegaMoe is not end-to-end qualified here. Do not bundle =2/3 with Stage A.",
    }

    # Capacity for current eger config (max_num_seqs=2, decode_len=1, TP=8).
    max_reqs, decode_len, tp = 2, 1, 8
    cap = ((max_reqs * decode_len + tp - 1) // tp) * tp
    report["capacity"] = {
        "max_num_seqs_log": max_reqs,
        "decode_query_len": decode_len,
        "tp_size": tp,
        "mc2_tokens_capacity": cap,
        "formula": "ceil(max_num_seqs * decode_query_len / tp) * tp",
    }

    logs = sorted(glob.glob(os.path.join(D, "state", "bf16", "runs", "bf16-run-*", "node0.log")), key=os.path.getmtime)
    latest = logs[-1] if logs else None
    ltxt = read(latest)
    logev = {"path": latest}
    if latest:
        m = re.search(r"additional_config'\s*:\s*\{([^}]*)\}", ltxt)
        logev["additional_config"] = m.group(0).strip() if m else None
        m = re.search(r"'max_num_seqs'\s*:\s*([0-9]+)", ltxt)
        logev["max_num_seqs"] = m.group(1) if m else None
        for k, s in (
            ("flashcomm_disabled", "FlashComm1 is disabled"),
            ("using_eager", "using eager mode by default"),
            ("cudagraph_disabled", "Cudagraph is disabled under eager mode"),
            ("speculative_config_none", "speculative_config=None"),
            ("megamoe_symbuffer_alloc", "CANN MegaMoe sym buffer"),
            ("a5_unquant_fallback_warn", "Unquantized MoE weights are not supported by the A5"),
        ):
            logev[k] = s in ltxt
        logev["cudagraph_capture_sizes_empty"] = re.search(r"cudagraph_capture_sizes'\s*:\s*\[\]", ltxt) is not None
    report["latest_log"] = logev

    # Runtime current enable: default 0 if no explicit additional_config key.
    current_enable = 0
    ac_line = logev.get("additional_config") or ""
    m = re.search(r"enable_fused_mc2[^0-9]*([0-9]+)", ac_line)
    if m:
        current_enable = int(m.group(1))
    report["interpretation"] = {
        "current_enable_fused_mc2_default_or_log": current_enable,
        "current_decode_likely": "MC2" if current_enable == 0 else ("FUSED_MC2_BF16" if current_enable == 1 else "MegaMoe"),
        "current_prefill_likely": (
            "ALLTOALL if num_tokens>8, MC2 if num_tokens<=8"
            if current_enable == 0
            else ("FUSED_MC2_BF16" if current_enable == 1 else "MegaMoe")
        ),
        "suggested_extra_json": os.environ.get("MOE_EXTRA_JSON", '{"enable_fused_mc2":1}'),
        "caution": "Read-only diagnostic (no NPU). enable_fused_mc2=1 still requires a minimal service A/B and greedy-token compare.",
    }

    if "--json" in sys.argv[1:]:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

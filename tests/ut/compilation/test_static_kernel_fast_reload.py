#!/usr/bin/env python3
"""CPU-only unit tests for A3-hardened 0008 static_kernel fast-reload patch."""
import importlib.util
import json
import os
import sys
import tempfile
import types
from pathlib import Path
from unittest import mock

import torch


def load_patched_module(src_path: Path):
    """Import patched static_kernel.py with stubbed vllm/vllm_ascend/torch_npu."""
    fake_vllm = types.ModuleType("vllm")
    fake_envs = types.SimpleNamespace(VLLM_DISABLE_COMPILE_CACHE=False)
    fake_vllm.envs = fake_envs

    fake_vllm_config = types.ModuleType("vllm.config")
    fake_vllm_config.VllmConfig = object

    fake_vllm_comp = types.ModuleType("vllm.config.compilation")
    fake_vllm_comp.CUDAGraphMode = types.SimpleNamespace(NONE="NONE", FULL="FULL")

    fake_vllm_dist = types.ModuleType("vllm.distributed.parallel_state")
    fake_vllm_dist.get_node_count = lambda: 1

    fake_ascend_cfg_mod = types.ModuleType("vllm_ascend.ascend_config")
    fake_ascend_cfg_mod.AscendCompilationConfig = object
    fake_ascend_cfg_obj = types.SimpleNamespace(
        ascend_compilation_config=types.SimpleNamespace(
            enable_super_kernel=False,
            enable_npugraph_ex=False,
            enable_static_kernel=True,
        ),
        weight_nz_mode=2,
        enable_fused_mc2=3,
        enable_flashcomm1=True,
        enable_shared_expert_dp=True,
        multistream_overlap_shared_expert=False,
    )
    fake_ascend_cfg_mod.get_ascend_config = lambda: fake_ascend_cfg_obj

    reselect_calls = []
    fake_torch_npu = types.ModuleType("torch_npu")
    fake_torch_npu.npu = types.SimpleNamespace(
        utils=types.SimpleNamespace(get_cann_version=lambda: "9.3.0"),
        get_device_name=lambda: "Ascend910_9392",
        _get_deterministic_level=lambda: 0,
        _aclnn_reselect_static_kernel_with_path=lambda p: reselect_calls.append(p),
        current_device=lambda: 0,
        synchronize=lambda: None,
    )
    torch.npu = fake_torch_npu.npu

    fake_sk_mod = types.SimpleNamespace(
        _use_process_isolation=True,
        _owns_install_path=None,
        _current_install_path=None,
        _set_static_kernel_blacklist=lambda bl: None,
        compile_static_kernel=lambda *a, **k: (_ for _ in ()).throw(AssertionError("should not compile on fast reload")),
        uninstall_static_kernel=lambda: (_ for _ in ()).throw(AssertionError("should not uninstall cached snapshot")),
    )
    fake_npugraph_ex = types.ModuleType("npugraph_ex")
    fake_acl_cg = types.ModuleType("npugraph_ex._acl_concrete_graph")
    fake_acl_cg.static_kernel = fake_sk_mod

    injected = {
        "vllm": fake_vllm,
        "vllm.config": fake_vllm_config,
        "vllm.config.compilation": fake_vllm_comp,
        "vllm.distributed": types.ModuleType("vllm.distributed"),
        "vllm.distributed.parallel_state": fake_vllm_dist,
        "vllm_ascend": types.ModuleType("vllm_ascend"),
        "vllm_ascend.ascend_config": fake_ascend_cfg_mod,
        "torch_npu": fake_torch_npu,
        "npugraph_ex": fake_npugraph_ex,
        "npugraph_ex._acl_concrete_graph": fake_acl_cg,
        "npugraph_ex._acl_concrete_graph.static_kernel": fake_sk_mod,
    }

    with mock.patch.dict(sys.modules, injected):
        spec = importlib.util.spec_from_file_location("patched_static_kernel", str(src_path))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod, injected, reselect_calls, fake_sk_mod, fake_envs


def make_cfg(num_blocks=25985, dp=2):
    return types.SimpleNamespace(
        model_config=types.SimpleNamespace(model="/m/dsv41", dtype="bfloat16", quantization="ascend"),
        parallel_config=types.SimpleNamespace(
            tensor_parallel_size=8,
            data_parallel_size=dp,
            enable_expert_parallel=True,
            pipeline_parallel_size=1,
        ),
        cache_config=types.SimpleNamespace(
            block_size=128,
            num_gpu_blocks=num_blocks,
            num_gpu_blocks_override=num_blocks,
        ),
        compilation_config=types.SimpleNamespace(
            cudagraph_mode="FULL_DECODE_ONLY",
            prefill_cudagraph_capture_token_sizes=[],
            decode_cudagraph_capture_request_sizes=[],
            cudagraph_capture_sizes=[6, 12, 18, 24],
        ),
        speculative_config=types.SimpleNamespace(method="dspark", num_speculative_tokens=5),
        scheduler_config=types.SimpleNamespace(max_num_batched_tokens=16384, max_num_seqs=32),
    )


def run_tests(src_path: Path):
    mod, injected, reselect_calls, fake_sk_mod, fake_envs = load_patched_module(src_path)

    with mock.patch.dict(sys.modules, injected), tempfile.TemporaryDirectory() as td:
        cache_root = Path(td) / "install_cache"
        live_install = Path(td) / "live_install"
        (live_install / "static_kernel" / "ai_core").mkdir(parents=True)
        (live_install / "static_kernel" / "ai_core" / "config.ini").write_text("ok=1\n")
        (live_install / "static_kernel" / "ai_core" / "op1.o").write_bytes(b"ELF")

        os.environ["VLLM_ASCEND_STATIC_KERNEL_INSTALL_CACHE_DIR"] = str(cache_root)
        os.environ["VLLM_ASCEND_STATIC_KERNEL_FAST_RELOAD"] = "1"
        os.environ["VLLM_ASCEND_V41_COLD_PREFILL_GRAPH"] = "2112"
        os.environ["VLLM_ASCEND_V41_WARM_PREFILL_BUCKETS"] = "14,28,52"

        cfg = make_cfg(25985, dp=2)

        # 1. Fingerprint sensitivity to A3 warm/cold prefill env, extra blacklist, DP, and num_blocks
        fp_base, meta_base = mod._compute_snapshot_fingerprint(cfg, num_gpu_blocks=25985)
        assert meta_base["dp"] == 2
        assert meta_base["schema_version"] == 2
        assert meta_base["v41_cold_prefill_graph"] == "2112"

        os.environ["VLLM_ASCEND_V41_COLD_PREFILL_GRAPH"] = "1024"
        fp_cold_diff, _ = mod._compute_snapshot_fingerprint(cfg, num_gpu_blocks=25985)
        assert fp_cold_diff != fp_base, "fingerprint must change when COLD_PREFILL_GRAPH changes"
        os.environ["VLLM_ASCEND_V41_COLD_PREFILL_GRAPH"] = "2112"

        os.environ["VLLM_ASCEND_STATIC_KERNEL_BLACKLIST"] = "CustomOpX"
        fp_bl_diff, _ = mod._compute_snapshot_fingerprint(cfg, num_gpu_blocks=25985)
        assert fp_bl_diff != fp_base, "fingerprint must change when extra blacklist changes"
        os.environ.pop("VLLM_ASCEND_STATIC_KERNEL_BLACKLIST", None)

        fp_blk_diff, _ = mod._compute_snapshot_fingerprint(cfg, num_gpu_blocks=25984)
        assert fp_blk_diff != fp_base, "fingerprint must change on 1-block diff"

        # 2. Miss -> Save snapshot -> Hit -> Prepare -> Release (without deleting snapshot)
        assert mod.try_fast_reload_static_kernels(cfg, num_gpu_blocks=25985) is False
        assert mod._last_consensus_same_fp is True

        fake_sk_mod._owns_install_path = os.getpid()
        fake_sk_mod._current_install_path = str(live_install)
        mod.save_static_kernel_snapshot(cfg, num_gpu_blocks=25985)

        snap_dir = cache_root / f"sk_{fp_base}"
        assert (snap_dir / ".complete").is_file()
        assert (snap_dir / "manifest.json").is_file()
        assert (snap_dir / "static_kernel" / "ai_core" / "op1.o").is_file()

        # Hit!
        assert mod.try_fast_reload_static_kernels(cfg, num_gpu_blocks=25985) is True
        assert reselect_calls == [str(snap_dir)]

        called = []
        mod.prepare_static_kernels(lambda mode: called.append(mode), None)
        assert called == ["NONE"]

        mod.release_static_kernels()
        assert mod._fast_reloaded_install_path is None
        assert (snap_dir / ".complete").is_file(), "release must preserve cached snapshot"

        # 3. DP2 world consensus mismatch (e.g. DP0=25984 vs DP1=25985) -> refuse fast-reload AND refuse mixed save!
        with mock.patch.object(mod, "_world_consensus_ready_and_fp", return_value=(True, False)):
            assert mod.try_fast_reload_static_kernels(cfg, num_gpu_blocks=25985) is False
            assert mod._last_consensus_same_fp is False

        snap_dir2 = cache_root / f"sk_{fp_blk_diff}"
        mod.save_static_kernel_snapshot(cfg, num_gpu_blocks=25984)
        assert not snap_dir2.exists(), "must NOT save snapshot when DP ranks had mismatched fingerprints"

        # 4. Partial reselect failure across ranks -> global fallback
        with mock.patch.object(mod, "_world_consensus_ready_and_fp", return_value=(True, True)), \
             mock.patch.object(mod, "_world_consensus_all_ok", return_value=False):
            assert mod.try_fast_reload_static_kernels(cfg, num_gpu_blocks=25985) is False
            assert mod._fast_reloaded_install_path is None

        # 5. Disabled by env or VLLM_DISABLE_COMPILE_CACHE
        os.environ["VLLM_ASCEND_STATIC_KERNEL_FAST_RELOAD"] = "0"
        assert mod.try_fast_reload_static_kernels(cfg, num_gpu_blocks=25985) is False
        os.environ["VLLM_ASCEND_STATIC_KERNEL_FAST_RELOAD"] = "1"
        fake_envs.VLLM_DISABLE_COMPILE_CACHE = True
        assert mod.try_fast_reload_static_kernels(cfg, num_gpu_blocks=25985) is False
        fake_envs.VLLM_DISABLE_COMPILE_CACHE = False

    print("ALL_0008_A3_UNIT_TESTS_PASS")


if __name__ == "__main__":
    run_tests(Path(sys.argv[1]))

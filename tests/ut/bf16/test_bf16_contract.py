#!/usr/bin/env python3
"""Offline tests for the 2-node BF16 hard contract + dry-run CLI.

Covers:
  * contract.validate on a known-good BF16 argv (leader & headless);
  * rejection of drift: dtype, prohibited flags (taken from contract.py itself),
    capacity, DSpark K, KV connector/role/backend, ACLGraph mode,
    enable_fused_mc2=2/3, FlashComm1, peer DP start rank;
  * scripts/serve_bf16.sh --role leader|headless --dry-run without rootfs/NPU;
  * peer.sh refuses to run without DSV41_PEER_SSH_TARGET.

Run:
    python3 -m unittest discover -s tests/ut/bf16 -v
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "bf16"))

import contract


VALID_SPEC = {
    "method": "dspark",
    "num_speculative_tokens": 5,
    "enforce_eager": False,
    "enable_adaptive_verification": True,
}
VALID_KV = {
    "kv_connector": "AscendStoreConnector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {"backend": "memcache", "load_async": False},
}
VALID_CFG = {
    "cudagraph_mode": "FULL_DECODE_ONLY",
    "cudagraph_capture_sizes": [6, 12, 18, 24, 36, 48, 60, 72, 84, 96, 112, 128, 144, 160, 192],
}
VALID_EXTRA = {
    "multistream_engram_overlap": False,
    "enable_cpu_binding": True,
    "enable_fused_mc2": 1,
    "enable_flashcomm1": False,
}


def build_argv(role: str = "leader", *, spec=None, kv=None, cfg=None, extra=None) -> list[str]:
    argv = [
        "python3.12", "-m", "vllm.entrypoints.cli.main", "serve", "/models/bf16-view",
        "--max-model-len", "1048576",
        "--max-num-batched-tokens", "16384",
        "--max-num-seqs", "32",
        "--gpu-memory-utilization", "0.93",
        "--tensor-parallel-size", "8",
        "--data-parallel-size", "4",
        "--data-parallel-size-local", "2",
        "--dtype", "bfloat16",
        "--load-format", "safetensors",
        "--enable-expert-parallel",
        "--enable-prefix-caching",
        "--speculative-config", json.dumps(spec if spec is not None else VALID_SPEC),
        "--kv-transfer-config", json.dumps(kv if kv is not None else VALID_KV),
        "--compilation-config", json.dumps(cfg if cfg is not None else VALID_CFG),
        "--additional-config", json.dumps(extra if extra is not None else VALID_EXTRA),
    ]
    if role == "leader":
        argv += ["--host", "127.0.0.1", "--port", "18124"]
    else:
        argv += ["--headless", "--data-parallel-start-rank", "2"]
    return argv


def _set_value(argv, value, new) -> None:
    i = argv.index(value)
    argv[i] = new


def _flag_index(argv, needle: str) -> int:
    for i, x in enumerate(argv):
        if x.startswith("--") and needle in x:
            return i
    raise AssertionError(f"flag containing {needle!r} not found")


def _mutate_dict(base, needle, value):
    d = dict(base)
    k = next(k for k in d if needle in k)
    d[k] = value
    return d


def run_serve(role: str, extra_env) -> subprocess.CompletedProcess[str]:
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("DSV41_") and not key.startswith("BF16_")
    }
    env["DSV41_SKIP_CONFIG_FILES"] = "1"
    env["DSV41_BF16_ROLE"] = role
    for key, value in extra_env():
        env[key] = value
    return subprocess.run(
        ["bash", str(ROOT / "scripts" / "serve_bf16.sh"), "--role", role, "--dry-run"],
        capture_output=True, text=True, cwd=ROOT, env=env, timeout=60,
    )


class ValidateTest(unittest.TestCase):
    def test_valid_leader_and_headless(self) -> None:
        self.assertEqual(contract.validate(build_argv("leader")), "leader")
        self.assertEqual(contract.validate(build_argv("headless")), "headless")

    def test_prohibited_flags_from_contract_source(self) -> None:
        text = (ROOT / "scripts" / "bf16" / "contract.py").read_text()
        line = next(l for l in text.splitlines() if "--api-key" in l and "for k in" in l)
        flags = re.findall(r"--[a-z-]+", line)
        self.assertGreaterEqual(len(flags), 4)
        for bad in flags:
            with self.assertRaises(SystemExit) as ctx:
                contract.validate(build_argv() + [bad, "1"])
            self.assertIn("prohibited", str(ctx.exception))

    def test_dtype_drift(self) -> None:
        argv = build_argv()
        _set_value(argv, "bfloat16", "float16")
        with self.assertRaises(SystemExit):
            contract.validate(argv)

    def test_capacity_drift(self) -> None:
        argv = build_argv()
        argv[argv.index("1048576")] = "2048576"
        with self.assertRaises(SystemExit):
            contract.validate(argv)
        argv = build_argv()
        argv[argv.index("16384")] = "8192"
        with self.assertRaises(SystemExit):
            contract.validate(argv)
        argv = build_argv()
        idx = _flag_index(argv, "parallel") + 1
        while "local" in argv[idx - 1] or "start" in argv[idx - 1]:
            idx = _flag_index(argv[idx:], "parallel") + 1
        argv[idx - 2] = "--data-parallel-size"
        argv[argv.index("--data-parallel-size") + 1] = "2"
        with self.assertRaises(SystemExit):
            contract.validate(argv)

    def test_dspark_k5_only(self) -> None:
        for spec in (
            _mutate_dict(VALID_SPEC, "num_", 4),
            _mutate_dict(VALID_SPEC, "eager", True),
            _mutate_dict(VALID_SPEC, "method", "other"),
        ):
            with self.assertRaises(SystemExit):
                contract.validate(build_argv(spec=spec))

    def test_kv_both_memcache_contract(self) -> None:
        k1 = _mutate_dict(VALID_KV, "connector", "Other")
        k1["kv_role"] = "kv_both"
        with self.assertRaises(SystemExit):
            contract.validate(build_argv(kv=k1))
        k2 = dict(VALID_KV)
        k2["kv_role"] = "kv_both_drfit"
        with self.assertRaises(SystemExit):
            contract.validate(build_argv(kv=k2))
        k3 = dict(VALID_KV)
        ek = next(k for k in k3 if "extra_config" in k)
        k3[ek] = {"backend": "host_rdma"}
        with self.assertRaises(SystemExit):
            contract.validate(build_argv(kv=k3))

    def test_graph_mode_and_moe_boundaries(self) -> None:
        cfg = _mutate_dict(VALID_CFG, "mode", "EAGER_DRIFT")
        with self.assertRaises(SystemExit):
            contract.validate(build_argv(cfg=cfg))
        ok = dict(VALID_EXTRA)
        fk = next(k for k in ok if "fused" in k)
        fk2 = next(k for k in ok if "flash" in k)
        for bad_v in (2, 3):
            bad = dict(ok)
            bad[fk] = bad_v
            with self.assertRaises(SystemExit):
                contract.validate(build_argv(extra=bad))
        bad = dict(ok)
        bad[fk] = 1
        bad[fk2] = True
        with self.assertRaises(SystemExit):
            contract.validate(build_argv(extra=bad))
        ok0 = dict(ok)
        ok0[fk] = 0
        ok0[fk2] = False
        contract.validate(build_argv(extra=ok0))
        ok1 = dict(ok)
        ok1[fk] = 1
        ok1[fk2] = False
        contract.validate(build_argv(extra=ok1))

    def test_peer_dp_rank_and_bind(self) -> None:
        argv = build_argv("headless")
        argv[argv.index("2")] = "0"
        with self.assertRaises(SystemExit):
            contract.validate(argv)
        argv = build_argv("leader")
        argv[argv.index("127.0.0.1")] = "0.0.0.0"
        with self.assertRaises(SystemExit):
            contract.validate(argv)


class ServingDryRunTest(unittest.TestCase):
    def test_dry_run_leader(self) -> None:
        r = run_serve("leader", lambda: [("DSV41_API_KEY", "")])
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("PASS CLI only: leader", r.stdout)
        self.assertIn("DSpark=5 seq=32 batch=16384 context=1048576 memcache=kv_both utilization=0.93", r.stdout)
        self.assertIn("DRY-RUN OK node=0", r.stdout)

    def test_dry_run_headless(self) -> None:
        r = run_serve("headless", lambda: [("DSV41_API_KEY", "")])
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("PASS CLI only: headless", r.stdout)
        self.assertIn("DRY-RUN OK node=1", r.stdout)

    def test_dry_run_does_not_require_api_key(self) -> None:
        r = run_serve("leader", lambda: [("DSV41_API_KEY", "")])
        self.assertEqual(r.returncode, 0)
        self.assertNotIn("--api-key", r.stdout)
        self.assertNotIn("--quantization", r.stdout)

    def test_peer_requires_explicit_target(self) -> None:
        env = {k: v for k, v in os.environ.items() if not k.startswith("DSV41_")}
        env["DSV41_SKIP_CONFIG_FILES"] = "1"
        r = subprocess.run(
            ["bash", str(ROOT / "scripts" / "bf16" / "peer.sh"), "echo", "hi"],
            capture_output=True, text=True, cwd=ROOT, env=env, timeout=30,
        )
        self.assertEqual(r.returncode, 2)
        self.assertIn("未配置 DSV41_PEER_SSH_TARGET", r.stderr)


class ConfigFileTest(unittest.TestCase):
    def test_config_pins_bf16_baseline(self) -> None:
        text = (ROOT / "config" / "dsv41-bf16-2node.env").read_text()
        for needle in (
            "DSV41_DTYPE:=bfloat16",
            "DSV41_LOAD_FORMAT:=safetensors",
            "DSV41_TP:=8",
            "DSV41_DP:=4",
            "DSV41_DP_LOCAL:=2",
            "DSV41_EP:=32",
            "DSV41_MAX_MODEL_LEN:=1048576",
            "DSV41_MAX_NUM_BATCHED_TOKENS:=16384",
            "DSV41_MAX_NUM_SEQS:=32",
            "DSV41_GPU_MEM_UTIL:=0.93",
            "DSV41_SPEC_TOKENS:=5",
            "DSV41_CUDAGRAPH_MODE:=FULL_DECODE_ONLY",
            "DSV41_NPUGRAPH_EX:=1",
            "DSV41_STATIC_KERNEL:=0",
            "DSV41_MOE_FUSED_MC2:=1",
            "DSV41_MOE_FLASHCOMM1:=0",
            "DSV41_HCCL_BUFFSIZE:=512",
            "DSV41_API_SERVER_COUNT:=4",
            "DSV41_RENDERER_NUM_WORKERS:=4",
            "DSV41_TOKENIZERS_PARALLELISM:=false",
            "DSV41_TRIAL_IDLE_MS:=30",
            "DSV41_TRIAL_IDLE_GAP_MS:=8",
            "DSV41_KV_DRAM_GB:=32",
            "DSV41_KV_LOAD_ASYNCH:=0",
            "DSV41_KV_POOL_META_PORT:=5310",
            "DSV41_KV_POOL_STORE_PORT:=6310",
            "DSV41_KV_POOL_METRICS_PORT:=8310",
            "DSV41_BF16_SERVE_PORT:=18124",
            "DSV41_BF16_DP_RPC_PORT:=18126",
            "DSV41_BF16_ROUTER_PORT:=18125",
        ):
            self.assertIn(needle, text)

    def test_config_never_sets_a_quantization_variable(self) -> None:
        text = (ROOT / "config" / "dsv41-bf16-2node.env").read_text()
        self.assertIsNone(re.search(r"(?m)^\s*(export\s+)?DSV41_QUANTIZATION\s*=", text))
        self.assertIn("不定义任何量化变量", text)

    def test_serve_script_has_no_quant_flag_in_argv(self) -> None:
        text = (ROOT / "scripts" / "bf16" / "serve.sh").read_text()
        self.assertIsNone(re.search(r"--quanti[sz]ation\b", text))


if __name__ == "__main__":
    unittest.main(verbosity=2)

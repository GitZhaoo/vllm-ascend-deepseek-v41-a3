# Changelog

All notable changes to this deployment project are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [1.2.0] — 2026-12-16

### Changed

- **1214-W8A8 为默认部署**：`scripts/serve.sh` 默认自动加载 `config/dsv41-1214.env`
  （权重路径、served name、容量、KV 池开关、`libatb.so` / `libascend_hal.so` 环境补丁、
  HCCL 模式）；`scripts/common.sh` 默认值、`config/dsv41.env.example`、
  `config/dsv41.docker.env.example`、`tests/smoke_test.py` 与文档默认模型同步切到 1214。
  1017-W8A8 保留为回滚基线，新增 `scripts/serve_1017.sh`（导出 1017 模型级覆盖并关闭
  1214 默认 env 文件）。默认配置带 `VLLM_ASCEND_V41_WARM_PREFILL_GRAPH=128` 与
  `VLLM_ASCEND_V41_FUSE_KV_ROPE_SCATTER=1`。
- **README 实测性能改为 1214-W8A8 终态读数**（2026-12-16，EXP-1a/1b + F1）：单流 `166.95 / 159.53 / 154.36 / 148.96 tok/s`；
  双前缀 `c=2..64 = 294.6 / 502.6 / 920.1 / 1,578.8 / 2,722.9 / 4,340.4 tok/s`（并附 12-15 基线对比）。

## [1.1.0] — 2026-12-15

### Added

- **1214-W8A8 权重部署**：`config/dsv41-1214.env` + `scripts/serve_1214.sh` 在完全相同的
  `v0.34.0rc1` 运行时栈、端口族与 KV 池配置上部署 `DeepSeek-V4.1-Flash-1214`（ModelScope
  量化包，139 个 safetensors / ≈727.2 GiB）。`DSV41_MODEL` 指向量化包目录、`DSV41_SERVED_NAME`
  是服务对外名；它与 1017 共用 16 die 与端口族，切换前先停掉当前实例。
- [`docs/deploy-1214.md`](docs/deploy-1214.md)：1214 部署方案——模型级配置、`libatb.so` /
  `libascend_hal.so` 环境补丁、HCCL 展开模式（默认 AIV，旧 HDK 可命令行覆盖 HOST）、
  启动 / 验收 / 回滚。

### Fixed

- **router `/tokenize` 400 on tool-call messages**：带 `tool_calls` 的 assistant 消息通常
  `content: null`，`/tokenize` 的火 `deepcopy` 会因 Pydantic `ValidatIterator` 不可 pickle
  抛 400；`scripts/prefix_router.py` 现在只在**发往 `/tokenize` 的 payload 副本**里把
  `content: null` 归一成 `""`，转发的推理 body 原样不动。`tests/test_router_logic.py` 新增回归用例。

## [1.0.1] — 2026-12-14

### Fixed

- **A3 cross-stream AIV deadlock**: with `DSV41_FUSED_MC2=3`, enabling `multistream_engram_overlap` made
  Layer 0 `MegaMoe` (48/48 AIV cores + `SyncAll<true>()`) run concurrently with the TP=8 HCCL AIV
  `AllGather` that `_engram_prepare_stream` submits for Layer 1 / Layer 14, so the two streams
  starved each other's AIV cores on DP1 and deadlocked (three production hangs on 2026-12-13 and
  2026-12-14, each ended by the AI Core FFTS+ watchdog). `scripts/serve.sh` now ships
  `DSV41_ENGRAM_OVERLAP=0` by default — matching upstream `ascend_config.py` on A3 — while every
  T1-C / T2 / P1 optimization stays on. Cost: ~0.1-0.2 ms/step.

### Added

- [`docs/ops-incidents-2026-12-14.md`](docs/ops-incidents-2026-12-14.md): instruction-level evidence
  (device dumps, AIV/AIC PC, HCCL group split) and the root-cause analysis behind the fix.

## [1.0.0] — 2026-12-10

Open-source, **v0.34.0rc1-only** release. Every number in this repository was measured on
one 8×Ascend 910C (A3, 16 die) node with the scripts shipped here.

### Changed

- **Single stack**: the repository now ships only the vLLM Ascend `v0.34.0rc1` (`f76408c`) +
  vLLM `0.34.0` stack. Every pre-v0.34 runtime, patch series and note is gone.
- **One entrypoint**: `scripts/serve.sh` is the only launcher — it owns the `rootfs034/`
  default, the HCCL-9.2 shim, the KV-pool defaults (`host_shm`, `GPU_MEM_UTIL=0.93`), the OPP
  overlay auto-detect and the T1-C / T2 / P1 tuning defaults. The `Makefile` targets (`serve`,
  `status`, `stop`, `probe`, `bench`, `bench8`, `bench-dual`) all call it or the two benchmark
  scripts.
- **Docs restructured** into seven pages: `deployment`, `offline-deployment`, `architecture`,
  `performance-changelog`, `patches`, `troubleshooting`, `api`. Root `README` is cut to
  ~110 lines: positioning, core features, the two current benchmark tables and a 5-step
  quick start.
- **Every internal reference removed** (host names, filesystem paths, node addresses, API
  keys). Hardware is always described as “8×Ascend 910C (A3, 16 die)”.
- **Benchmarks are reproducible by construction**: single stream uses
  `bench_stream.py --prompt-repeat <13|52|104|200>`（每次一个档位），concurrency 用
  `bench_dual.py --prompt-repeat 11 --strict`; both are quoted with the exact commands.

### Added

- [`docs/performance-changelog.md`](docs/performance-changelog.md): per-milestone record of
  what each version / optimization changed, what it measured, and how to reproduce it.
- Documented the v0.34 patch series (`0001`, `0202`, `0301`, `0401`–`0405`) and the two
  in-house AscendC kernels (`HcPre v8`, `HcPostAivFast`) with build / install / revert flows.
- `docs/offline-deployment.md` §14: docker runtime on the `v0.34.0rc1-a3` image.

### Current reference numbers

| 项 | 值 |
|---|---|
| 单流 decode（≈2.0K 输入） | **169.82 tok/s**，24.70 ms/step，接受率 63.5% |
| 单流 decode（≈32.9K 输入） | **148.73 tok/s**，24.55 ms/step |
| 双前缀并发 c=16 / c=32 / c=64 | **1,489.0 / 2,643.3 / 4,215.3 tok/s** |
| 可用热 KV | **13.09 GiB/die**（整机 209.4 GiB） |

## [0.4.0] — 2026-12-10

P1: `HcPostAivFast` + KV 显存校准.

### Added

- `HcPostAivFast` (`hc_post_aiv_fast.h`, `TILING_KEY=1`): tiered 2D pure-AIV replacement of
  `HcPost`, jointly recompiled with `HcPre v8` into one `libcust_opmaster_rt2.0.so`.
- `DSV41_GPU_MEM_UTIL=0.93` calibration: “run the whole stress set, then still keep ≥1.5 GiB
  physical HBM free”.
- KV-pool correctness gate documented (`kvpool.sh` refuses to start when the target tree
  lacks the MRV2 preemption fix).

### Changed

- Step latency **24.55–24.70 ms/step** (−0.13 ~ −0.22 ms); 8K **167.06**, 16K **161.34** tok/s.
- Dual-prefix c=16 **1,489.0 (+8.7%)**, c=32 **2,643.3 (+5.6%)**, c=64 TTFT **658 → 468 ms**.
- Available KV **11.25 → 13.09 GiB/die (+16.4%)**; whole-node hot KV 180.0 → 209.4 GiB.

### Fixed

- `HcPost` batch >16 now falls back to the original `TILING_KEY=0` path instead of degrading.
- 128 B L2 Cache Line isolation for all GM writes (the 96 B stride caused multi-core false
  sharing and cost acceptance).

## [0.3.0] — 2026-12-09

T2: `HcPre v8` AscendC low-M pure-AIV fusion kernel.

### Added

- `hc_pre_aiv48.h` (`TILING_KEY=2`, `KERNEL_TYPE_MIX_AIV_1_0`, `blockDim=48`, zero AIC cores):
  40 cores do the contiguous `K` slices with dual accumulators, the 8 otherwise idle cores
  compute `y = Σ(pre_mix·x)` and `sq_sum = Σx²`, zero-barrier 20-round scalar Sinkhorn.
- `scripts/build_hc_pre_a3_opt.sh` (build / `--install-rootfs` / `--revert-rootfs`).

### Changed

- Step latency **24.99–25.17 ms/step**; single stream 2K/8K **163.1 / 163.0 tok/s** (peak 168.3);
  dual c=8 **906.7 tok/s**.

### Fixed

- v7's 96 B workspace stride shared an L2 cache line with the stage-2 `DataCopyPad`, causing
  multi-core false sharing: acceptance slid with `bs` (25–35%) and dead-locked at c=8.

## [0.2.5] — 2026-12-09

T1-C: patch series `0401`–`0404` (plus optional `0405`).

### Added

- `0401-wo-a-2d-nz-fix`, `0402-engram-wkv-tp`, `0403-triton-slot-mapping-qnorm-fuse`,
  `0404-a3-async-device-metadata`, `0405-megamoe-shared-overlap`.
- Runtime gates `VLLM_ASCEND_V41_{ENGRAM_WKV_TP,QNORM_FUSE,TRITON_SLOT_MAPPING,A3_ASYNC_METADATA}`.
- `scripts/fix-v034-dspark-cache.sh`: restore a known-good DSpark compile cache when a node
  that previously ran an older stack keeps producing corrupted drafts.
- Directed regression tests for slot mapping, MRV2 preemption marker and tokenizer safety.

### Changed

- Step latency 28.80–29.59 → **26.39–26.63 ms/step (−8.5% ~ −10.0%)**; single stream
  133.6 → **153.2** (2K), 143.3 → **150.5** (8K); warm TTFT −41% ~ −48%;
  dual c=16 **1115.5 → 1484.6 tok/s (+33.1%)**, TTFT **759 → 303 ms**;
  available KV **10.26 → 11.26 GiB/die**.

### Fixed

- `weight_nz_mode=2` on TP8 raised `aclnnMatmulWeightNz EZ1001` (3D FRACTAL_NZ had 5D storage).
- `MoeDistributeDispatchV2` used `SyncFunc<S_V>()` instead of `S_MTE3` with
  `--cce-auto-sync=off`, corrupting `ep_recv_counts` and crashing `MoeDistributeCombineV2`
  (`EZ9999` / `ERR02005`). Fixed through a non-invasive OPP overlay (`build_dispatch_v2_fix.sh`).
- Re-loading a stale `dspark_head` AOT cache dropped acceptance to 3.9–21.3% and made
  `temperature=0` output non-deterministic; `VLLM_DISABLE_COMPILE_CACHE=1` restores it.

## [0.2.0] — 2026-12-05

v0.34.0rc1 upgrade (first runnable v0.34 deployment).

### Added

- `scripts/serve.sh` (v0.34 rootfs + tuned defaults), `scripts/bench_stream.py`,
  `scripts/bench_dual.py`, `scripts/tests/hccl_collective.py` (collective self-checks).
- `third_party/hccl-9.2-libs/` shim: CAMN 9.2 HCCL 17 个库前置到 `LD_LIBRARY_PATH`.
- `0001-expert-map-log-cpu.patch` for the missing single-argument NPU `torch.where(cond)`.

### Changed

- Single stream **111.2 tok/s** with the A3 recipe, moving to **33.3 ms/step**; with
  `enable_fused_mc2=3` + `enable_shared_expert_dp=true` → **124.6 (+12%)**, plus adaptive
  verification → **128.2**; the tuned structural overlap variant reached **130.4**.
- Default `--no-swa-bounded-replay` (`bounded replay` + prefix caching returned 1 token on
  ~2K prompts), `enable_adaptive_verification=true`, `HCCL_BUFFSIZE=512`.

### Notes

- Excluded after measurement: `static_kernel`, DP4/TP4, DP8/TP2, `num_speculative_tokens=8`,
  W4A8 weights, `--no-async-scheduling` (92.4 tok/s), `combine_quant_mode=4`,
  `draft_lm_head_quantization`, `enable_kv_nz`, `quantized_all_reduce`, `enable_prefill_mc2`.
  The full list lives in [the performchangelog](docs/performance-changelog.md).

## [0.1.2] — 2026-11-05

Historical hardening of the earlier runtime (kept for history only; that runtime is no longer shipped).

- Added: patch content fingerprints (per-marker SHA-256 + `series.fingerprint`), KV-pool MRV2
  preemption fix, directed regression tests, router `cost` policy with a max-skew guardrail.
- Fixed: external KV pool reverted to the reference `MemCache`/`host_shm` implementation
  (cross-card HIXL was unusable on this A3 generation), capacity preflight, `cost` policy
  fairness, torch/triton compile-cache pollution across batch-size experiments.

## [0.1.1] — 2026-11-01

- Fixed: patch series regenerated from the runtime-verified tree; partial-apply detection;
  Engram WKV gate pinned in both readers; refuse a second instance on an occupied port;
  benchmark completion-token double counting; watchdog duplicate/stale instance handling.
- Added: `scripts/doctor.sh` read-only preflight, patch/OCI offline unit tests,
  CI workflow, `make test` / `make doctor`.

## [0.1.0] — 2026-11-01

- Added: reproducible Docker-free rootfs extraction (OCI whiteout handling, SHA-256 per layer,
  resumable layers, execute-bit restoration); production launcher for DeepSeek-V4.1-Flash-1017-W8A8
  (DP2/TP8 expert parallel, Model Runner V2, DSpark `K=5`, `FULL_DECODE_ONLY` with `6N` graph buckets,
  1M context, prefix caching, Engram CPU offload); health-check watchdog; cleanup script;
  2K/8K benchmarks; smoke test; OpenAI / curl examples; optional systemd units;
  deployment / architecture / perf / patch / troubleshooting docs.

[1.0.0]: https://example.invalid/vllm-ascend-deepseek-v41-a3/releases/tag/v1.0.0

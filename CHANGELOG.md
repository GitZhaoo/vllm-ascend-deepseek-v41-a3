# Changelog

All notable changes to this deployment project are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).


## [1.5.0] — 2026-12-29

### Added

- **可选 Round-5 A3 融合解码算子（`scripts/patches/optional/round5-a3-decode-kernels/`，默认 opt-in）**：
  - **`mhc_a3`（V7b BF16-Gate）**：移植并定制融合 `HcPost + HcPre + RmsNorm + Router Gate` AscendC 算子
    （`normalize<false>`，跳过 A3 MegaMoE 不需要的 `DynamicQuant`），通过 Dynamo `direct_register_custom_op`
    叶子算子接入 target 43 层（跳过 Engram 层 1/14）与 DSpark 3 层 MTP，并在 `fused_moe.py` 透传预计算 FP32
    `router_logits`（保持 `gate.skip_weight_nz_conversion=True`，+0 MiB HBM）。
  - **`qb8`（融合 `Q_B` W8A8 + partial RoPE）**：`mode=6`（`Parts=2`, 16-AIC），将 `binding.cpp` 上限扩至
    `M<=192` 覆盖 A3 全部 15 个 6N decode 桶；`profile_run` 预打包权重（约 +198 MiB/die）并在 `M=6/24/192`
    执行逐 bit 自检。
  - 实机 16/16 rank 验证（0 fallback / 0 error / 0 Traceback、`temp=0` 指纹 `532ff64864919509` 逐字节一致）：
    单流 2K **182.85 tok/s（22.16 ms/step）**、8K **179.86**、16K **161.96**、32K **158.83**、冷 ~512 TTFT **81.5 ms**；
    双前缀并发 `c=16` **1,871.5**（`+8.1%`）、`c=32` **3,178.4**（`+7.2%`）、`c=64` **5,005.6 tok/s / TTFT 296.5 ms**
    （`+6.5%` / `−84.7 ms` vs Round-3）。
  - 通过 `DSV41_OPT_MHC=1` / `DSV41_OPT_QB8=1` 按需开启；默认不修改 `series.conf` 与 `config/dsv41-1214.env`。
- **文档**：新增 [`docs/optimization-2026-12-29-a3-decode-kernels.md`](docs/optimization-2026-12-29-a3-decode-kernels.md)，
  同步更新 `README.md`、`docs/patches.md` 与 `docs/performance-changelog.md`。

## [1.4.0] — 2026-12-24

### Added

- **2 节点无量化（BF16）部署方案**：在 2 × (8×Ascend 910C A3, 16 die) = 32 die 上以
  `TP8 × DP4`（每节点 local DP2）/ `EP32` 运行官方 FP8/FP4 checkpoint；新增
  `config/dsv41-bf16-2node.env`、`scripts/serve_bf16.sh`、`scripts/bf16/`（`env.sh`、
  `serve.sh`、`integration.sh`、`contract.py`、`check.sh`、`start.sh`、`stop_instance.sh`、
  `rollback.sh`、`peer.sh`、`graph/`、`moe/`、`kv/`、`router/`、`compat/`）。
- **官方 FP8/FP4 流式解码到 BF16**：`scripts/bf16/compat/official_bf16.py` 按 rank 过滤
  目标 dense FP8 / routed-expert FP4 / FP8-E8M0 Engram 并解码为 BF16；DSpark draft 用
  自身并行配置重算 EP-local 专家集并与 `BaseModelLoader` 严格对账；不二次量化，
  `contract.py` 禁止 argv 出现 `--quantization` / `--api-key` 等旗标。
- **每节点独立 512 GiB MemCache 池**：`host_shm`、`32 GiB/rank × 16 = 512 GiB/node`、
  `kv_role=kv_both`、`load_async=false`、端口 `5310/6310/8310`；`kvctl.sh` 以 PID 身份 /
  环回监听归属 / metrics 三重核验 `ready`。
- **无状态 DP 路由**：`scripts/bf16/router/dp_router.py`（`127.0.0.1:18125` → `:18124`，
  dp-size=4、node-size=2、max_skew=0、O(1) 多点长前缀指纹、同节点兄弟 DP 亲和、
  有界 64 MiB 透明 `Content-Encoding: gzip` 解压、`/router/health`）。
- **单测**：`tests/test_dp_router.py`（11/11）、`tests/ut/bf16/test_idle_wave.py`（8/8）、
  `tests/ut/bf16/test_bf16_contract.py`（15/15）、`tests/ut/bf16/test_official_bf16.py`（10/10）。
- **文档**：[`docs/deploy-2node-bf16.md`](docs/deploy-2node-bf16.md)、
  [`docs/architecture.md`](docs/architecture.md) 2 节点拓扑与路由分工、
  [`docs/performance-changelog.md`](docs/performance-changelog.md) §16。

### Changed

- `Makefile` 新增 `serve-bf16` / `bf16-check` / `test-bf16`，`lint` 与 `test` 覆盖
  `scripts/bf16/` 与 `tests/ut/bf16/`；`.github/workflows/ci.yml` 同步扩展 shell/Python/
  py3.7 语法与单测目录；`.gitignore` 忽略 `bf16-run*/`、`scripts/bf16/kv/state/`、
  `scripts/bf16/graph/state/`、`scripts/bf16/cache/`、`*.prom`。
- **实测（本机回环 `127.0.0.1:18125` / `:18124`）**：`single` **120.2 tok/s**（峰 128.5）/
  TTFT **232.7 ms**；`dual c32` **2,339.7 tok/s**（峰 2,387.0）/ TTFT **464.9 ms**；
  `dual c64` **3,909.5 tok/s**（峰 4,084.3，直连峰 4,319.9）/ TTFT **593.7 ms**
  （pinned 442.8–455.5 ms，64/64 <500 ms）；128K cold **10.03 s** / HBM warm **0.32 s** /
  DRAM 命中 **0.44 s**（130,944 tokens）；256K cold **21.51 s** / HBM warm **0.59 s**；
  1M（983,040 tokens）**133.41 s** 通过。

## [1.3.0] — 2026-12-20

Round-2 / Round-3 / Round-3.1 性能优化、静态核快加载与稳定性补丁同步。

### Added

- **Warm / Cold Prefill FULL ACLGraph（`vllm-0.34.0/0003-warm-cold-prefill-aclgraph.patch`）**：
  将热前缀尾与 ≤2112 token 的冷 Prefill 纳入 FULL ACLGraph（13 个 Prefill 桶），大幅压低冷热 TTFT 与突发并发尾延迟。
- **NPU Fast `greedy_argmax`（`vllm-0.34.0/0004-fast-greedy-argmax.patch`）**：
  通过 `VLLM_ASCEND_V41_FAST_GREEDY_ARGMAX=1` 消除 DSpark 贪心采样路径的冗余 NaN 掩码全词表扫描。
- **F1 KV 写入链 Triton 融合（`vllm-ascend-v0.34/0406-fuse-kv-rope-scatter.patch`）**：
  新增 `kv_norm_partial_rope_scatter.py`，单次 Triton launch 融合 `kv_norm + partial RoPE + SWA scatter`（`VLLM_ASCEND_V41_FUSE_KV_ROPE_SCATTER=1`）。
- **Capture-time Static Kernel + A3 加固版 `0008` 预装快照快加载（`0408-static-kernel-a3-fast-reload.patch` + `torch-npu-v0.34/0001-static-kernel-opp-env.patch`）**：
  补齐 A3 原生 rootfs 下 Static Kernel 全部 5 处修复（`tbe` `PYTHONPATH`、`enable_super_kernel=false`、`op_compiler` OPP 路径隔离、`makeself*.sh +x`、`HcPre`/`HcPost` 黑名单防覆盖自研算子），并支持 DP2 16-rank 全局共识校验与预装静态核快照快加载；`scripts/serve.sh` 新增 `DSV41_SUPER_KERNEL`、`DSV41_STATIC_KERNEL_WORKDIR`、`DSV41_STATIC_KERNEL_FAST_RELOAD`、`DSV41_NUM_GPU_BLOCKS_OVERRIDE` 及未打补丁 rootfs 的安全回退预检。
- **多模态 `encoder_cache_size` 解耦（`vllm-0.34.0/0005-encoder-cache-tokens.patch`）**：
  支持单独通过 `V41_ENCODER_CACHE_TOKENS=32768` 放大缓存而不提高计算预算/HBM 峰值。
- **Engram ≤5 GiB 分块主机内存注册（`vllm-ascend-v0.34/0407-engram-chunked-register-21566.patch`）**：
  适配 `vllm-ascend#21566`，按 `CHUNK_ROWS` 对齐 ≤5 GiB 分块调用 `aclrtHostRegisterV2` 并支持部分失败回滚，兼容新版本 HDK。
- **V4.1 对话文本字面图像占位符转义（`vllm-0.34.0/0002-deepseek-v41-literal-image-placeholder.patch`）**：
  将文本 / reasoning / tool_reference 中的字面图像占位符做零宽字符转义，避免日志或工具回放内容触发 400 报错，同时保留真实多模态图像占位符。
- **可选 Round-4 补丁归档（`scripts/patches/optional/round4-eager-ttft/`）**：
  提供 `0009` eager 单流 QKV 与 TTFT CPU 快路径子集的手动 opt-in 补丁及实测记录（不进默认 `series.conf`）。
- **回归单测**：新增 `tests/ut/vllm/test_literal_image_placeholder.py`、`tests/ut/compilation/test_static_kernel_fast_reload.py` 与 `tests/ut/engram/test_engram_chunked_register.py`。

### Changed

- **`config/dsv41-1214.env` 升级至 Round-3.1 生产配置**：
  固化 15 个核心 6N Decode 图桶、13 个 Warm/Cold Prefill FULL 桶（≤2112）、`VLLM_ASCEND_V41_FAST_GREEDY_ARGMAX=1`、`VLLM_ASCEND_V41_LIMIT_CORE_{AUX,MAIN}_AIV=0`、`DSV41_NPUGRAPH_EX=0`、`DSV41_STATIC_KERNEL=1`、`DSV41_SUPER_KERNEL=0`、`DSV41_DISABLE_COMPILE_CACHE=0`、`V41_ENCODER_CACHE_TOKENS=32768`、`DSV41_NUM_GPU_BLOCKS_OVERRIDE=25985` 与 `DSV41_STATIC_KERNEL_FAST_RELOAD=1`。
- **`scripts/apply_patches.sh` 扩展至三组件管理**：
  在 `vllm-ascend` 与 `vllm` 之外自动管理 `torch-npu` 补丁、在 `apply` 时补齐 `makeself*.sh` 执行权限，并支持新补丁校验与新增文件的干净回滚。
- **实测性能提升（1214-W8A8，8×Ascend 910C）**：
  单流 2K **178.20–180.60 tok/s**（峰 181.40，**22.38–22.62 ms/step**）、8K **175.53**、16K **160.06**、32K **154.51 tok/s**；冷启动 TTFT ~512 / ~1K / ~2K = **87.2 / 118.7 / 189.2 ms**；双前缀并发 `c=2..64` = **320.5 / 561.5 / 1,046.3 / 1,731.8 / 2,965.7 / 4,701.1 tok/s**（快加载复测 `c=64` 达 **4,772.0 tok/s**）；二次冷启耗时 **40.6 min → 6.4 min**（63 张图捕获 **2,127 s → 64 s**）。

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

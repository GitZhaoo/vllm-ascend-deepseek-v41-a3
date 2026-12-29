# 补丁与自研 A3 算子

本仓库只保留 **v0.34.0rc1 栈实际执行**的补丁：`vllm` 侧 5 个、`vllm-ascend` 侧 10 个
（其中 2 个可选不在默认序列）、`torch_npu` 侧 1 个，加上 2 组可选补丁（Round-4 / Round-5）、2 个默认可选 AscendC 算子头文件与 1 个 OPP 覆盖层构建脚本。

```
scripts/patches/
├── vllm-0.34.0/
│   ├── 0001-expert-map-log-cpu.patch
│   ├── 0002-deepseek-v41-literal-image-placeholder.patch
│   ├── 0003-warm-cold-prefill-aclgraph.patch
│   ├── 0004-fast-greedy-argmax.patch
│   ├── 0005-encoder-cache-tokens.patch
│   └── series.conf
├── vllm-ascend-v0.34/
│   ├── 0202-limit-core-num.patch
│   ├── 0301-decode-profiler.patch               # 可选，不在 series.conf
│   ├── 0401-wo-a-2d-nz-fix.patch
│   ├── 0402-engram-wkv-tp.patch
│   ├── 0403-triton-slot-mapping-qnorm-fuse.patch
│   ├── 0404-a3-async-device-metadata.patch
│   ├── 0405-megamoe-shared-overlap.patch        # 可选，不在 series.conf
│   ├── 0406-fuse-kv-rope-scatter.patch
│   ├── 0407-engram-chunked-register-21566.patch
│   ├── 0408-static-kernel-a3-fast-reload.patch
│   ├── series.conf
│   ├── hc_pre_a3/hc_pre_aiv48.h                 # HcPre v8（AscendC）
│   └── hc_post_a3/hc_post_aiv_fast.h            # HcPostAivFast（AscendC）
├── torch-npu-v0.34/
│   ├── 0001-static-kernel-opp-env.patch
│   └── series.conf
└── optional/
    ├── round4-eager-ttft/                       # 可选 opt-in（0009 + ttft 子集）
    └── round5-a3-decode-kernels/                # 可选 opt-in（mhc_a3 + qb8 融合算子与补丁）
```

基线：`vllm-ascend v0.34.0rc1`（`f76408c`）与 `vllm 0.34.0`（v0.34.0rc1-a3 镜像自带）。

---

## 1. 补丁一览

### 0001 — `ExpertMapManager` 日志路径改在 CPU（`vllm`）

`vllm/.../ExpertMapManager.get_compressed_map_string()` 用 `torch.where(map != -1)[0]`，
而 Ascend 后端未实现单参数 `where`：

```
IndexError: Dimension out of range (expected to be in range of [-1, 0], but got 1)
```

最小复现：`torch.where(torch.arange(384, device="npu") != -1)[0]`。
该函数只用于日志，补丁把它改到 CPU 上算。**不解决这一条后续所有步骤都起不来服务。**

### 0002 — V4.1 对话文本字面图像占位符转义（`vllm/tokenizers/deepseek_v41.py`）

原实现遇到普通文本（例如日志回放、工具返回或 reasoning 字段）里含保留图像占位符字面量时会直接抛
`ValueError`（HTTP 400）。补丁改为在 `_normalize_messages()` 中插入零宽字符（`\u200b`）对文本中的字面占位符做转义，
同时保持真实 `image_url` / `input_image` 块的多模态占位符不受影响。回归测试见
`tests/ut/vllm/test_literal_image_placeholder.py`。

### 0003 — Warm / Cold Prefill FULL ACLGraph（`vllm/v1/worker/gpu/{model_runner,cudagraph_utils}.py`）

在 `FULL_DECODE_ONLY` 模式下，将命中前缀后的热尾 prefill 与长度 `≤2112` 的冷 prefill 也纳入 FULL ACLGraph
捕获与回放，避免小 prefill 回退 eager 触发 Host 下发瓶颈与突发并发尾延迟：

- `VLLM_ASCEND_V41_WARM_PREFILL_GRAPH`（默认 0，`config/dsv41-1214.env` 设为 `128`）
- `VLLM_ASCEND_V41_COLD_PREFILL_GRAPH`（默认 0，`config/dsv41-1214.env` 设为 `2112`）
- `VLLM_ASCEND_V41_WARM_PREFILL_BUCKETS`（自定义 Prefill 图桶列表，`14..2112` 共 13 桶）

### 0004 — NPU Fast `greedy_argmax`（`vllm/v1/worker/gpu/sample/greedy_argmax.py`）

DSpark 顺序采样路径在 NPU 上默认走 `logits.masked_fill(logits.isnan(), -inf).argmax(-1)`，每步对
129K 词表做多次全表扫描。打开 `VLLM_ASCEND_V41_FAST_GREEDY_ARGMAX=1` 后直接走 `logits.argmax(dim=-1)`，
有限 logits 下与原实现完全等价。

### 0005 — 多模态 `encoder_cache_size` 解耦（`vllm/config/scheduler.py`）

新增 `V41_ENCODER_CACHE_TOKENS` 与 `V41_ENCODER_COMPUTE_TOKENS` 两个独立环境变量（默认 0 = 上游行为），
允许只放大缓存容量（如 `32768`）来规避多模态“encoder cache 满 + 前缀命中图像位导致 `num_new_tokens=0`”调度挂起，
而不拉高单步计算预算与视觉激活峰值显存，对纯文本零开销。

### 0202 — 多流 vector 核预算（`attention/dsa_v41.py`，默认关）

`dsa_v41.py` 的两条重叠流分工是：主流 cube 密集（`wq_a` / `wq_b` matmul），
重叠流 vector 密集（quantize / kv_norm / RoPE / SWA 写）。补丁用 CAMN 低时延 recipe 的
`torch.npu.npugraph_ex.scope.limit_core_num` 把 48 个 vector 核在两流之间分区：

| env | 默认 | 作用 |
|---:|---:|---:|
| `VLLM_ASCEND_V41_LIMIT_CORE_MAIN_AIV` | `0`（关） | 主流保留的 vector 核数（推荐 16） |
| `VLLM_ASCEND_V41_LIMIT_CORE_AUX_AIV` | `0` | 重叠流 vector 核数（推荐 32） |
| `VLLM_ASCEND_V41_LIMIT_CORE_AIC` | `0` | cube 预算（推荐 24，不缩） |

实测（早期 rc 版本的配对 A/B）：单流 100.4–104.2 → 105.1–106.8 tok/s、ms/step 40.4–41.1 → 40.2–40.3；
**移植到 v0.34 后为 127.6 tok/s（28.9 ms/step），与基线同档**，因此保留补丁但默认关。

### 0301 — decode profiler（`worker/…`，默认关）

`torch_npu.profiler.profiler` 的**触发文件式**采集：`touch /tmp/dsv41-prof/trigger`
让该 rank 立刻抓 15 个 decode step，产物落在
`rank{0,1}/*ascend_pt/PROF_*/devices_{0,1}/`（单 rank 约 48 MB）。用
`scripts/analyze_serve_log.py` / 离线 `kernel_details.csv` 解析后即可得到
“每步哪些算子占多少毫秒”的完整画像（本项目 P0 分析就是这样定位到 `HcPost` / `RmsNorm` 的）。

> 采集本身有轻微开销（实测未开 profiler 24.87 ms/step → 采集时 25.57 ms/step），
> **不要在生产常态打开**；文本导出还需要显式 `prof.start()/stop()` 驱动 schedule。

### 0401 — `wo_a` 在 TP8 + `weight_nz_mode=2` 下的 3D NZ 修复（`ops/linear.py`）

`weight_nz_mode=2` 让 BF16/FP16 的 `wo_a` 也走 NZ 布局，但 `_should_reshape_wo_a_to_3d()`
把单 local group 的权重整成 3D FRACTAL_NZ（内部 5D 存储），随后 2D matmul 视图触发
`aclnnMatmulWeightNz EZ1001`。补丁在 `n_local_groups == 1 && weight_nz_mode == 2` 时
保留 2D `[K, N]`，让 `maybe_trans_nz` 直接生成 4D FRACTAL_NZ。

**收益**：解锁 **199 次 BF16 `MatMulV2`** 的 NZ 加速；配合 Engram 多流重叠后
ms/step 28.77 → 28.08–28.21。这是 T0 里程碑。

### 0402 — Engram `wkv` 按 TP 分片（`models/deepseek_v41/engram/layer.py`）

`engram.wkv`（`[25600, 6144]` BF16）原来每个 rank 都持一份完整副本（`ReplicatedLinear`）。
补丁改为 `ColumnParallelLinear(..., gather_output=True)`：按输出维在 TP8 内切分，
计算后 all-gather 回全宽。

**收益**：2 次 MatMul **547 µs → ≈40 µs**，每 die 释放 **+0.52 GiB** KV 显存；
位级等价（BF16 结果与复制版本一致）。gate：`VLLM_ASCEND_V41_ENGRAM_WKV_TP`（默认 1）。

### 0403 — A3 Triton 槽位映射核 + QNorm 融合（`ops/triton/…`、`attention/dsa_v41.py`）

- 上游在 A3 上走 eager 链构建 packed-cache 槽位映射（每步按 KV cache group 重复约 21 次，
  每组只有 6 个 token，设备大量空转）。补丁改成**单次 int32/pow2 Triton kernel launch**
  （单次 ≈2.6 µs），直接写 flat slot / page / row，顺带修正 int32/int64 比较与 padding 尾部有效性；
- `npu_rms_norm_dynamic_quant` 融合 35 层的 `q_norm + wq_b.quantize`。

**收益**：消掉 348 个 eager 微算子中的 **236** 个；每步 kernel 数 **2,325 → 1,669**。
gate：`VLLM_ASCEND_V41_TRITON_SLOT_MAPPING` / `VLLM_ASCEND_V41_QNORM_FUSE`（默认 1）。

### 0404 — A3 设备元数据外置事件异步流（`attention/dsa_v41.py`）

在 A3 上启用 `TargetDeviceMetadata(capture_producers=False)`：按 `desc.num_tokens` 精确配对
producer / consumer，capture 后 reset，把 Layer 0 前 5 个串行 Metadata 核移到辅流重叠。

**收益**：**0.722 ms/step** 串行开销被吃掉；这是 T1-C 相对 T1-A 的关键一步
（双前缀 c=16 聚合 1372 → **1484.6 tok/s**，TTFT 759 → 303 ms）。
gate：`VLLM_ASCEND_V41_A3_ASYNC_METADATA`（默认 1）。

### 0405 — 放开 MegaMoE 共享专家重叠（`ascend_config.py`，可选）

`ascend_config.py:925` 在 `enable_fused_mc2 ∈ {1,2,3}` 时无条件下关
`multistream_overlap_shared_expert`，导致独立共享专家与 MegaMoE 完全串行（+1.4–1.6 ms/step）。
补丁只在 `_megamoe_supported and not megamoe_shared_expert_fusion and enable_shared_expert_dp`
时放行（即 `fused_mc2=2` 组合）。

**收益**：`fused_mc2=2` 组合步长从 30.09–30.38 压回 26.90–27.07 ms/step，
但综合仍略逊 `fused_mc2=3`（T1-A/T1-C），因此**不在默认序列**里；
想自己 A/B 时手工 `git apply` 该补丁。

### 0406 — F1：`kv_norm + partial RoPE + SWA scatter` Triton 融合（`ops/triton/…`、`attention/dsa_v41.py`）

新增 `vllm_ascend/ops/triton/kv_norm_partial_rope_scatter.py`，用单次 Ascend Triton kernel launch
替换 `dsa_v41.py` 辅流中的 `kv_norm → apply_rotary → _write_swa_cache` 三段算子，严格复现 FP32 均方根与
interleave partial RoPE 舍入契约。gate：`VLLM_ASCEND_V41_FUSE_KV_ROPE_SCATTER`（默认 0，`config/dsv41-1214.env` 设为 `1`）。

**收益**：单流四档步长稳定下降 **0.23–0.52 ms/step**，`c=4..32` 吞吐 **+1.2% ~ +3.9%**，`temperature=0` 逐字节一致。

### 0407 — Engram ≤5 GiB 分块主机内存注册（`models/deepseek_v41/engram/npu.py`）

对应上游 `vllm-ascend#21566`：原生 `HostUvaBuffer` / `SharedUvaBuffer` 单次对整张 >12 GiB 表调用
`aclrtHostRegisterV2`，在新版 HDK（26.1.1+）下会返回 `rc=207001`。补丁按 `MAX_HOST_REGISTER_BYTES=5 GiB`
且对齐 `CHUNK_ROWS` 分块注册与释放，并支持部分注册失败时回滚已注册块。CPU mock 单测见
`tests/ut/engram/test_engram_chunked_register.py`。

### 0408 — A3 Static Kernel 黑名单保护 + `0008` 预装快照快加载（`compilation/static_kernel.py`、`worker/worker.py`）

合并两项 A3 Static Kernel 关键改造：

1. **自研算子黑名单保护**：将 `"HcPre"` 与 `"HcPost"` 加入 `STATIC_KERNEL_BLACKLIST`（并支持
   `VLLM_ASCEND_STATIC_KERNEL_BLACKLIST` 扩展），防止静态核编译产出覆盖自研 `HcPre v8` / `HcPostAivFast` 导致 tiling 不匹配与 UB 越界（`retCode=0x31`）。
2. **A3 加固版 `0008` 快加载**：支持将已安装的静态核目录持久化为本地快照，并通过 24 位 SHA-256 指纹（含 DP 规模、`enable_npugraph_ex`、全部 V4.1 图桶/融合开关与黑名单）及 **DP2 16-rank 全局 `all_reduce` 共识**校验，避免部分命中引发 Gloo 屏障超时死锁。配合 `DSV41_NUM_GPU_BLOCKS_OVERRIDE=25985` 消除动态 profiling 的 ±1 block 抖动后，二次重启 16/16 rank 在 **~0.65 s** 命中快照，63 张 FULL 图捕获 **2,127 s → 64 s（33.2×）**，整机重启 **40.6 min → 6.4 min**。单测见 `tests/ut/compilation/test_static_kernel_fast_reload.py`。

### `torch-npu-v0.34/0001` — `op_compiler` 子进程 OPP 路径隔离（`torch_npu/.../static_kernel.py`）

当启用外部 OPP 覆盖层（如 `ASCEND_OPP_PATH=state/opp-dispatch-v2-fix`）时，`op_compiler` 会错误地以
`dirname(ASCEND_OPP_PATH)` 推导平台配置目录而失败。该补丁仅为 `op_compiler` 子进程把 `ASCEND_OPP_PATH` 设为
`$ASCEND_HOME_PATH/opp`，运行时主进程仍完整保留 `opp-dispatch-v2-fix`。`scripts/apply_patches.sh apply` 会在检测到 rootfs
内存在 `torch_npu` 时自动应用该补丁，并补齐 CANN `makeself*.sh` 的可执行权限。

### 可选 Round-4 补丁（`scripts/patches/optional/round4-eager-ttft/`，默认不进 `series.conf`）

包含 `0009-dsa-v41-eager-single-stream-qkv.patch`（eager prefill 期单流 QKV 投影）与 `ttft-cpu-opt-subset.patch`
（`validate_token_ids` `np.frombuffer` 快路径 + `DecodeStream` 32 token 尾窗口）。实测长上下文与高并发呈小幅净正向，
详见同目录 [`README.md`](../scripts/patches/optional/round4-eager-ttft/README.md)。

### 可选 Round-5 融合解码算子（`scripts/patches/optional/round5-a3-decode-kernels/`，默认不进 `series.conf`）

从上游 `CJYLZS/vllm-ascend-deepseek-v41-a2` 移植并适配至 Ascend 910C（A3，`dav-2201`）W8A8 的两组 opt-in AscendC 融合解码算子：

- **`mhc_a3/` + `0001_mhc_a3_v7b_bf16_gate.patch`**：融合 `HcPost + HcPre + RmsNorm + Router Gate`（`normalize<false>`，跳过 A3 MegaMoE 不需要的 `DynamicQuant`），通过 Dynamo `direct_register_custom_op` 叶子算子接入 target 43 层（跳过 Engram 层 1/14）与 3 层 DSpark MTP，保持 `gate.skip_weight_nz_conversion=True`（+0 MiB HBM）。
- **`qkv_a3/` + `0002_qb8_fused_query_rope.patch`**：融合 `Q_B` W8A8 量化矩阵乘 + 部分 RoPE（`mode=6`，上限扩至 `M<=192` 覆盖全部 15 个 6N decode 桶），在 `profile_run` 预打包权重（约 +198 MiB/die）并在 `M=6/24/192` 逐 bit 自检。

实测单流 2K **182.85 tok/s（22.16 ms/step）**、双前缀并发 `c=64` **5,005.6 tok/s / TTFT 296.5 ms**（`+6.5%` / `−84.7 ms` vs Round-3），详见 [`README.md`](../scripts/patches/optional/round5-a3-decode-kernels/README.md) 与 [`docs/optimization-2026-12-29-a3-decode-kernels.md`](optimization-2026-12-29-a3-decode-kernels.md)。

---

## 2. 自研 A3 算子

两个算子都属 **AscendC 纯 AIV** 路线：A3 的 AIV 小算子启动 / 调度延迟随 `blockDim`
线性上升（`d40` 40 核比 `d8` 8 核慢 2.6×），所以关键是**按 batch 分层选核数**，
并把所有 GM 写按 **128B L2 Cache Line 严格隔离**（否则多核伪共享写竞争会让接受率
随 `bs` 线性下滑，甚至死锁）。

### `HcPre v8`（`hc_pre_a3/hc_pre_aiv48.h`）

- `hc_pre_tiling.cpp` 新增 `TILING_KEY=2`（`bs ≤ 12, d = 5120, hc_mult = 4, hc_mix = 24`），
  以 `KERNEL_TYPE_MIX_AIV_1_0`（`taskRation="0:1"`, `crossCoreSync=1`, `blockDim=48`，
  **0 个 AIC 核**）发射；`key=0/1` 保持 100% 原版上游逻辑，可随时回退；
- 40 个 AIV 核做连续 `K=20480` 切片（每核 512 float、2 KB 连续突发读 `hc_fn`，
  Batched-M 双累加器只用 5 个 `PipeBarrier`）；原本闲置的 8 核（`aivIdx=40..47`）
  并行算 `y = Σ(pre_mix·x)` 与 `sq_sum = Σx²`；
- 零屏障 20 轮 Scalar Sinkhorn（单 token ≈0.45 µs，FP32 相对参考误差 `~5.96e-8`，
  比原版 Cube BF16 高约 300×）；
- `wsMmGm_` / `wsSqGm_` 统一扩到 128B/核槽，Stage 2 按 8 token（`8×16B=128B`）编组写
  `pre` / `post` / `comb_frag`。

实测：`bs=1` 35.84 → **17.57 µs**，`bs=2` 38.0 → 20.62 µs，`bs=4` 41.55 → 26.30 µs。

### `HcPostAivFast`（`hc_post_a3/hc_post_aiv_fast.h`）

- 针对 `x/residual=bf16, post/comb=fp32, hc=4, d=5120` 增加 `TILING_KEY=1` 分支，
  `TILING_KEY=0` 原版全量路径保留；
- 去掉 `Brcb` / `sumTempBuf` / `DataCopyPad` 的主体搬运，改单次全 `dTile` 连续加载、
  `Muls` / `Axpy` 标量广播融合、128B L2 隔离的原生 `DataCopy` 写出；
- 分层策略：`bs ≤ 3` → `mCores = bs, dCores = 4`（`dTile = 1280`）；
  `4 ≤ bs ≤ 16` → `mCores = bs, dCores = 2`（`dTile = 2560`）；`bs > 16` → 回退原版。

实测：`bs=1` 5.04 → **2.27 µs（2.22×）**、`bs=16` 6.61 → 6.24 µs；精度 26 组用例
`worst max_diff 7.81e-03`、`0` NaN/Inf，`HcPre v8` 回归 `max_y = 0.00e+00`。

### 构建 / 安装 / 回退

```bash
bash scripts/build_hc_pre_a3_opt.sh                       # 只出产物到 /tmp/dsv41-hcpre-a3-out
bash scripts/build_hc_pre_a3_opt.sh  --install-rootfs "$PWD/rootfs034"
bash scripts/build_hc_post_a3_opt.sh --install-rootfs "$PWD/rootfs034"   # 联合重编 .so
bash scripts/build_hc_post_a3_opt.sh --revert-hcpost-rootfs "$PWD/rootfs034"
bash scripts/build_hc_pre_a3_opt.sh  --revert-rootfs "$PWD/rootfs034"
```

两个脚本都会：检查运行中的 vLLM（在跑则拒绝，除非 `ALLOW_LIVE_ROOTFS=1`）、
首次安装时把目标文件备份成 `.orig`、安装后校验 `FUNC` 符号与库版本。
`build_hc_post_a3_opt.sh` 会**同时**重编 `hc_pre_tiling.cpp`（保住 `HcPre v8`）与
`hc_post_tiling.cpp`，所以顺序必须是"先 HcPre 后 HcPost"。

---

## 3. OPP 覆盖层：`MoeDistributeDispatchV2` 流水线修复

见[部署指南第 8 节](deployment.md)。要点：

- 根因是 `moe_distribute_dispatch_v2_full_mesh.h` 的 `CalRecvAndSetFlag()` 在
  `--cce-auto-sync=off` 下用 `SyncFunc<HardEvent::S_V>()` 代替 `S_MTE3`，让 `PIPE_MTE3`
  抢读未落盘的行计数；
- `scripts/build_dispatch_v2_fix.sh` 用 CAMN 9.3 自带工具重编两个 `.o`，
  **软链成覆盖层**（默认 `state/opp-dispatch-v2-fix/`），通过 `DSV41_ASCEND_OPP_PATH` 生效；
- 因为只加一份软链，不修改 `rootfs034/`，所以共享同一 rootfs 的其它实例完全不受影响；
- 收益是**稳定性**（消除 `EZ9999` / `ERR02005` 级联退出），吞吐 **0 退化**
  （8K 28.80 ms/step / 143.31 tok/s 与修复前一致）。

---

## 4. 应用 / 回滚机制

```bash
bash scripts/apply_patches.sh status     # 每个组件 / 每个补丁 + gate 默认值
bash scripts/apply_patches.sh check      # 状态检查（不改文件）
bash scripts/apply_patches.sh apply      # 应用 + 固化默认值（幂等）
bash scripts/apply_patches.sh verify     # 6 个 gate（含模块级读取）
bash scripts/apply_patches.sh revert --force
```

细节：

- 默认管理三个组件：`$DSV41_ROOTFS/vllm-workspace/vllm-ascend`、
  `$DSV41_ROOTFS/vllm-workspace/vllm`，以及（检测到 site-packages 时自动启用的）`torch-npu`，并在 `apply` 时补齐 CANN `makeself*.sh` 执行权限；
- 单组件调试可用 `SRC=` / `PATCH_DIR=` 覆盖；
- 目标不是 git 工作树时自动退回 `patch -p1`，但 `revert` 仍需 git；
- 每个 marker 记录补丁 SHA-256 与 `series.fingerprint`（series.conf + 各补丁 + 目标 HEAD）。
  补丁内容变了而树里还是旧版 → `[补丁已变更]`，必须 `revert --force` 后重新 `apply`；
- `apply` 是幂等的：已应用则跳过 `git apply`，但仍会执行 gate 默认值固化；
- 回滚只 `git checkout` 补丁涉及的文件，不影响其它本地改动。

### 定向回归

```bash
make test-patches ROOTFS=$PWD/rootfs034 \
  PYTHON=$PWD/rootfs034/usr/local/python3.12*/bin/python3.12
```

- `tests/ut/ops/triton/test_packed_cache_slot_mapping.py`：槽位映射等价性用例；
- `tests/ut/distributed/ascend_store/test_mrv2_preempt_marker.py`：MRV2 抢占标记回归；
- `tests/ut/vllm/test_encoding_safety.py`：tokenizer 输入安全。

---

## 5. 重新生成本仓库的补丁

```bash
# 1) 在 scratch rootfs 上应用现有序列并改源码
# 2) 逐文件生成补丁（保留上游 a/ b/ 路径前缀）
cd "$DSV41_ROOTFS/vllm-workspace/vllm-ascend"
git diff -- vllm_ascend/<path> > /tmp/new.patch
# 3) 放进 scripts/patches/vllm-ascend-v0.34/，按序号命名（04xx 递增）
```

要点：

- 序号带含义：`00xx` 基础修复、`02xx` 调度 / 核预算、`03xx` 采集、`04xx` 性能优化；
- 每次改补丁都要重跑 `bash scripts/apply_patches.sh check`（干净树）+ `verify`（gate）；
- 补丁必须**可回退**且**位级或数值等价**（除非它就是精度修复）；
- 性能类补丁请在 PR 里附“固定并发 + 固定 prompt 下的 ms/step 与接受率前后对比”。

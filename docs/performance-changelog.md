# 性能变更日志（Performance Changelog）

本文按**里程碑**记录每一次版本升级与优化改了什么、实测拿到了多少收益，以及如何复现。
所有读数均来自单机 **8×Ascend 910C（A3，16 die）**、W8A8、DP2 × TP8（EP16）的同一套
启动脚本与压测脚本；只看结论请看第 1 节的总览表。

> 键康前提：本文的“收益”一律指 **decode 每步时延（ms/step）下降** 或
> **同口径单流 / 整机聚合 tok/s 上升**。单流 tok/s 同时受 DSpark 接受率抽签影响，
> 跨进程不能直接相减；比较优化时优先看 ms/step（见 [`performance`](performance-changelog.md)）。

---

> **默认部署说明（2026-12-15 起）**：本页记录的是 v0.34.0rc1 优化里程碑的历史读数（模型为 1017-W8A8 基线）。1214-W8A8 已是当前默认部署，其读数见 [README](../README.md)「实测性能」与 [1214 部署方案](deploy-1214.md)。

## 0. 读数口径

| 项 | 约定 |
|---:|---:|
| 硬件 | 8×Ascend 910C（A3，16 die），单机 |
| 拓扑 | `--data-parallel-size 2` × `--tensor-parallel-size 8`，`--enable-expert-parallel`（EP16） |
| 模型 | DeepSeek-V4.1-Flash-1017-W8A8，40 层，hidden 5120，384 routed experts top-6 |
| 投机 | DSpark `K=5`，`enable_adaptive_verification=true`，`--no-swa-bounded-replay` |
| 单流 | 直连 DP rank `:8022`，`temperature=0`，256 输出，1 warmup + 3 次取中位 |
| 并发 | 经 router `:8021` 交替发 A/B 两个热前缀（2,058 / 2,018 token），256 输出，5 轮取中位，`--strict` |
| 必看指标 | `ms/step`（decode 每步时延）、接受率 / tok/step、TTFT、整机聚合 tok/s、可用 KV |

`bench_stream.py` 的 `--prompt-repeat 13/52/104/200` 分别对应 ≈2.0K / 8.2K / 16.4K / 32.9K 输入。
**`--prompt-repeat 1/2`（158/316 token）在本模型上会直接输出 EOS 只生成 1 token**，
这不是吞吐退化；单流基准请用 `--prompt-repeat ≥ 3`。

---

## 1. 里程碑总览

| 里程碑 | 日期 | 核心改动 | 步长 ms/step | 单流 2K tok/s | 双前缀 c=16 | 可用 KV GiB/die |
|---:|---:|---:|---:|---:|---:|---:|
| **起步基线** | 2026-12-05 | v0.34.0rc1 + 对齐 A3 recipe（`npugraph_ex=1`、`fused_mc2=1`、`shared_expert_dp`、`--no-swa-bounded-replay`） | 33.3 | 111.2 | — | — |
| **MegaMoE 融合** | 2026-12-05 | `fused_mc2=3` + `shared_expert_dp=true` | 29.4 | 124.6 | 1368.9 | 10.75 |
| **自适应验证** | 2026-12-05 | `enable_adaptive_verification=true` | 28.8 | 128.2 | — | 10.75 |
| **稳定性基线 E1** | 2026-12-09 | + `MoeDistributeDispatchV2` OPP 覆盖层 + 关 AOT 编译缓存 | 28.80–29.59 | 133.6 | 1115.5 | 10.26 |
| **T0** | 2026-12-09 | 0401 + `weight_nz_mode=2` + Engram 多流重叠 | 28.08 | 135.9 | 1343.4 | 10.74 |
| **T1-A** | 2026-12-09 | 0402（Engram WKV TP8）+ 0403（Triton 槽位 / QNorm 融合） | 26.58 | 152.9 | 1372.3 | 11.26 |
| **T1-C** | 2026-12-09 | T1-A + 0404（A3 异步 DeviceMetadata） | 26.39 | 153.2 | **1484.6** | 11.26 |
| **T2** | 2026-12-09 | `HcPre v8`（AscendC low-M 纯 AIV 融合算子） | 25.17 | 163.1 | 1369.2 | 11.25 |
| **P1** | 2026-12-10 | `HcPostAivFast` + `GPU_MEM_UTIL 0.90→0.93` | **24.55** | **169.82** | **1489.0** | **13.09** |

所有行都在同一台机器、同一套压测脚本上按第 0 节口径采集；空白表示当轮没有测该口径。T0 之后的行都以 **E1** 为比较基线，早期两行以「起步基线」为基线。

累计：单流 **111.2 → 169.82 tok/s（+52.7%）**，步长 **33.3 → 24.55–24.70 ms/step（−26%）**；
以 E1 为基线则双前缀 c=16 聚合 **1115.5 → 1489.0 tok/s（+33.4%）**，可用 KV **10.26 → 13.09 GiB/die（+27.6%）**。

---

## 2. 起步基线：v0.34.0rc1 对齐 A3 recipe

**改了什么**：把启动参数对齐到 v0.34.0rc1（vLLM 0.34.0 / vLLM Ascend `f76408c` / CANN 9.3.0.P257 /
Python 3.12.13）的 A3 单机 recipe——恢复本版本**默认开启**的优化器（`npugraph_ex`、
Engram 多流重叠、`weight_nz_mode=1`），并补齐三件硬前提（详见[部署指南](deployment.md)）：
CANN 9.3 的 HCCL 与宿主 HDK 25.2.1 在 >≈40 MiB 集合通信上不兼容（改用 CANN 9.2 的 HCCL 库）、
NPU 不支持单参数 `torch.where(cond)`（补丁 `0001`）、SWA bounded replay 必须关闭。

**实测**：单流 **111.2 tok/s**、**33.3 ms/step**、TTFT 196 ms。这是全篇的「起步基线」，
后面的 MegaMoE / 自适应验证 / T0 / T1 / T2 / P1 都在它之上叠加。

**复现**：

```bash
bash scripts/setup_rootfs.sh --rootfs "$PWD/rootfs034" --tag v0.34.0rc1-a3
DSV41_ROOTFS="$PWD/rootfs034" bash scripts/apply_patches.sh apply
bash scripts/serve.sh
python3 scripts/bench_stream.py --base-url http://127.0.0.1:8022 --prompt-repeat 13 --repeats 3
```

---

## 3. MegaMoE 共享专家融合（+12%）

**改了什么**：`enable_fused_mc2=3`（CANM MegaMoE + 共享专家融进同一算子）+
`enable_shared_expert_dp=true`（TP>1 时必需，否则静默回退）；同时
`multistream_overlap_shared_expert` 必须为 0（与 `fused_mc2` 互斥）。

**实测**：111.2 → **124.6 tok/s（+12%）**，ms/step 33.3 → 29.4，与上游 release note
「A3 decode ≈+13%」一致。配套证据：`MegaMoe shared-expert fusion gate passed (A3/INT8)`。

**复现**：`DSV41_FUSED_MC2=3 bash scripts/serve.sh`（`serve.sh` 已是默认值）。

---

## 4. 自适应验证（+3%）

**改了什么**：`enable_adaptive_verification=true`——按请求置信度逐步调验证深度。
前置条件：全图（`FULL_DECODE_ONLY`）、无 LoRA、无 PP。

**实测**：124.6 → **128.2 tok/s（+2.9%）**，ms/step 29.4 → 28.8；代价是 TTFT 200 → 256 ms。
接受率计数器口径不变（53.4%），收益来自验证计算量下降。

---

## 5. T0：`0401` + NZ 权重 + Engram 多流重叠

**改了什么**：

- `0401-wo-a-2d-nz-fix.patch`：修 `weight_nz_mode=2` 在 A3 TP8（`n_local_groups=1`）下把
  `wo_a` 整成 3D FRACTAL_NZ（内部 5D 存储）导致 `aclnnMatmulWeightNz EZ1001`；
  改为保留 2D `[K, N]` 让 `maybe_trans_nz` 生成 4D FRACTAL_NZ；
- `weight_nz_mode=2`：BF16/FP16 的 `wo_a` 也走 NZ 布局，解锁 **199 次 BF16 `MatMulV2`** 的 NZ 加速；
- `multistream_engram_overlap=true`：Engram 查表与前向多流重叠。

**实测**：ms/step 28.77 → **28.08–28.21**，16K 单流 138.2 → **148.6 tok/s**，接受率不变。

---

## 6. T1-A / T1-B / T1-C：三个补丁的叠加（步长 −10%）

**改了什么**：

| 补丁 | 内容 | 单项收益 |
|---:|---:|---:|
| `0402-engram-wkv-tp.patch` | `engram.wkv`（`[25600, 6144]` BF16）改 `ColumnParallelLinear(gather_output=True)` 按 TP8 切片 | 2 次 MatMul **547 µs → ≈40 µs**，每 die 释放 **+0.52 GiB** KV |
| `0403-triton-slot-mapping-qnorm-fuse.patch` | A3 启用 int32/pow2 Triton 槽位映射核；`q_norm + wq_b.quantize` 35 层融合 | 去掉 348 个 eager 微算子中的 236 个；每步 kernel 数 **2,325 → 1,669** |
| `0404-a3-async-device-metadata.patch` | A3 启用 `TargetDeviceMetadata(capture_producers=False)` 外置事件异步流 | 把 Layer 0 前 5 个串行 Metadata 核 **0.722 ms/step** 移到辅流 |
| `0405-megamoe-shared-overlap.patch`（可选） | 放开 `fused_mc2 ∈ {1,2}` 下 `multistream_overlap_shared_expert` | 修 +1.4–1.6 ms/step 的串行惩罚；但仍略逊 `fused_mc2=3` |

**实测（T1-C vs 升级后同参数基线）**：

| 指标 | 基线 | T1-C | Δ |
|---:|---:|---:|---:|
| ms/step（2K/8K/16K） | 28.80–29.59 | **26.39–26.63** | **−8.5% ~ −10.0%** |
| 单流 2K / 8K | 133.6 / 143.3 | **153.2 / 150.5** | +14.7% / +5.0% |
| 热 TTFT | 327–343 ms | **170–205 ms** | −41% ~ −48% |
| 冷 TTFT 2K / 8K / 16K | 398 / 892 / 2042 ms | **206 / 635 / 1401 ms** | −48% / −29% / −31% |
| 双前缀 c=16 聚合 | 1115.5 | **1484.6** | **+33.1%** |
| 双前缀 c=16 TTFT | 759 ms | **303 ms** | **−60%** |
| 可用 KV | 10.26 GiB/die | **11.26 GiB/die** | +1.00 GiB |

**复现**：`bash scripts/serve.sh`（默认已启用 0401–0404 与全套开关）；
回退单项把对应 `VLLM_ASCEND_V41_*` 置 0，回退补丁用
`DSV41_ROOTFS=$PWD/rootfs034 bash scripts/apply_patches.sh revert --force`。

---

## 7. T2：`HcPre v8` AscendC low-M 纯 AIV 融合算子

**改了什么**：`rootfs034/` 内的 `HcPre`（`KERNEL_TYPE_MIX_AIC_1_2`）在低 batch 下单次耗时
35.84–42.76 µs，其中 **72 个 AIC 核的启动/拆解底座就占 17.76 µs**（1.53 ms/step）。
自研 `hc_pre_aiv48.h` 新增 `TILING_KEY=2` 分支（`bs≤12, d=5120, hc_mult=4, hc_mix=24`），
以 `KERNEL_TYPE_MIX_AIV_1_0`（`taskRation="0:1"`，`blockDim=48`，0 个 AIC 核）发射：
40 核做连续 K 切片双累加器、余下 8 核并行算 `y=Σ(pre_mix·x)` 与 `sq_sum=Σx²`、
零屏障 20 轮 Scalar Sinkhorn（FP32，相对参考误差 ~5.96e-8）。
**稳定性关键**：所有 GM 写按 **128B L2 Cache Line 严格隔离**（v7 的 96B 步长导致多核伪共享写竞争，
接受率跌到 25–35%）。

**实测**：

| 项 | 改前 | 改后 |
|---:|---:|---:|
| `HcPre` 单次 `bs=1` / `bs=2` / `bs=4` | 35.84 / 38.0 / 41.55 µs | **17.57 / 20.62 / 26.30 µs** |
| 16-die 端到端步长 | 26.39–26.63 ms/step | **24.99–25.17 ms/step** |
| 单流 2K / 8K / 16K | 153.2 / 150.5 / 145.5 | **163.1 / 163.0 / 155.1**（峰 168.3） |
| 双前缀 c=8 | 831.9 | **906.7**（TTFT 196 ms） |

---

## 8. P1a：`HcPostAivFast` 分层 2D 纯 AIV 算子

**改了什么**：`HcPost` 每步 86 次、占 0.468 ms/step（5.44 µs/次）。新的
`hc_post_aiv_fast.h` 针对 `x/residual=bf16, post/comb=fp32, hc=4, d=5120` 增加
`TILING_KEY=1` 分支：去掉 `Brcb` / `sumTempBuf` / `DataCopyPad` 主体搬运，改单次全 `dTile`
连续加载 + `Muls`/`Axpy` 标量广播融合 + 128B L2 Cache Line 隔离的原生 `DataCopy` 写出；
与 `hc_pre_tiling.cpp` **联合重编** `libcust_opmaster_rt2.0.so`（保留 `HcPre v8`）。

**分层直觉（Gate 1 发现）**：A3 的 AIV 小算子启动延迟随 `blockDim` 线性上升
（`d40` 40 核比 `d8` 8 核慢 2.6×），因此按 `bs` 分层：`bs≤3` → `m=bs, d=4`（`dTile=1280`）、
`4≤bs≤16` → `m=bs, d=2`（`dTile=2560`）、`bs>16` → 回退原版 `TILING_KEY=0`。

**实测**：`bs=1` 5.04 → **2.27 µs（2.22×）**，`bs=16` 6.61 → 6.24 µs；端到端步长再降
**0.13–0.22 ms/step**，8K **167.06**、16K **161.34 tok/s**，TTFT 分别 −14 / −21 / −42 ms。
精度：26 组用例 `worst max_diff 7.81e-03`、`0` NaN/Inf；`HcPre v8` 回归 `max_y=0.00e+00`。

---

## 9. P1b：物理 HBM 余量校准 → `GPU_MEM_UTIL 0.93`

**改了什么**：`0.90` 时启动日志声称 `--kv-cache-memory=16.29 GiB`，但
`expandable_segents:True` 下跑完 32K 与 c=64 后 `npu-smi` 物理占用已达 61,799 / 65,536 MB
（仅余 3.65 GiB）。按“跑完全套压测仍留 ≥1.5 GiB”的安全线校准，锁定 **0.93**。

**实测**：可用 KV **11.25 → 13.09 GiB/die（+1.84 GiB，+16.4%）**，整机热 KV 180.0 → 209.4 GiB；
全套 2K/8K/16K/32K 单流 + 冷启 16K + 2 轮 c=2..64 `--strict` 压测后最忙 die 峰值
63,671 / 65,536 MB（余 1.82 GiB），**0 OOM / 0 抢占 / 0 报错**；`0.94` 会跌破 1.5 GiB 安全线。

---

## 10. 1214-W8A8 二阶段优化：Warm Prefill FULL ACLGraph + F1 KV 融合（2026-12-16）

2026-12-15 起默认权重切换至 `DeepSeek-V4.1-Flash-1214-W8A8-Ascend`（12-15 基线：单流 2K/8K/16K/32K =
169.33 / 161.14 / 145.06 / 148.33 tok/s，24.50–24.71 ms/step；双前缀 `c=2..64` =
269.2 / 448.2 / 818.3 / 1,377.3 / 2,471.3 / 4,143.0 tok/s）。在此基线上叠加两项优化：

- **EXP-1a/1b（Warm Prefill FULL ACLGraph）**：`VLLM_ASCEND_V41_WARM_PREFILL_GRAPH=128`，将命中 prefix cache 后的短热尾 prefill 纳入 FULL ACLGraph，消除回落 eager 的 Host 下发瓶颈；
- **F1（`0406-fuse-kv-rope-scatter.patch`）**：`VLLM_ASCEND_V41_FUSE_KV_ROPE_SCATTER=1`，新增 Triton 核 `kv_norm_partial_rope_scatter.py` 单次发射融合 `kv_norm + interleave partial RoPE + SWA scatter`。

**实测**：单流 2K/8K/16K/32K 步长降至 **24.06–24.35 ms/step**，TTFT 降 **−29% ~ −59%**（2K 189.0 → **77.2 ms**）；双前缀 `c=2..64` 提至 **294.6 / 502.6 / 920.1 / 1,578.8 / 2,722.9 / 4,340.4 tok/s**（**+4.8% ~ +14.6%**，TTFT −30% ~ −69%），`temperature=0` 逐字节一致。

---

## 11. Round-2：Warm/Cold Prefill FULL ACLGraph（≤2112）+ Fast `greedy_argmax` + 释放 `AUX_AIV=0`（2026-12-17）

**改了什么**：

- **Warm/Cold Prefill FULL 桶扩展（`0003-warm-cold-prefill-aclgraph.patch`）**：将 `VLLM_ASCEND_V41_COLD_PREFILL_GRAPH` 扩至 `2112` 并配置 13 个 Prefill FULL 桶（`14..2112`），覆盖高并发热尾突发与 `≤2K` 冷 Prefill；
- **NPU Fast `greedy_argmax`（`0004-fast-greedy-argmax.patch`）**：`VLLM_ASCEND_V41_FAST_GREEDY_ARGMAX=1`，砍掉 DSpark 顺序采样中每步 15 次冗余全词表 NaN 掩码扫描；
- **释放过期核限制**：F1 融合后辅流不再是瓶颈，设 `VLLM_ASCEND_V41_LIMIT_CORE_AUX_AIV=0`、`MAIN_AIV=0`。

**实测**：

- 单流 2K/8K/16K/32K 步长压至 **23.91–24.39 ms/step**（同配置峰值 2K **172.78 tok/s · 23.96 ms/step**、8K **167.31 tok/s**）；
- 冷启 TTFT（`cached_tokens=0`）：**~512 tok 210.8 → 113.0 ms（−46.4%）**、**~1K tok 232.1 → 145.7 ms（−37.2%）**；
- 双前缀并发 `c=2..64` = **298.4 / 507.4 / 978.8 / 1,630.6 / 2,826.0 / 4,598.9 tok/s**（`c=16` TTFT **249.7 → 153.0 ms，−38.7%**）。

---

## 12. Round-3 & Round-3.1：Capture-time Static Kernel + `0008` 快加载（2026-12-17）

**改了什么**：逐层定位并修复此前 A3 原生 rootfs 无法启用 Static Kernel 的全部 **5 个根因**：

1. `scripts/serve.sh` `PYTHONPATH` 补齐 `$CANN/opp/built-in/op_impl/ai_core/tbe`；
2. 显式透传 `enable_super_kernel=false`（规避 A3 `AclskOptimize error 500001` 卡死）；
3. `torch-npu-v0.34/0001-static-kernel-opp-env.patch` 仅为 `op_compiler` 子进程隔离 `ASCEND_OPP_PATH=$ASCEND_HOME_PATH/opp`（运行时仍保留 `opp-dispatch-v2-fix`）；
4. `scripts/apply_patches.sh` 补齐 CANN `makeself*.sh` 执行权限；
5. `0408-static-kernel-a3-fast-reload.patch` 将 `"HcPre"` / `"HcPost"` 加入静态核黑名单（保护自研 `HcPre v8` / `HcPostAivFast` 不被覆盖导致 UB 越界 `0x31`）。

同时由 `npugraph_ex=1`（Mode A，异构形状下服务期触发 `run_eagerly_compile` 会致 DP2 Gloo 180 s 超时）切至 **Capture-time Static Kernel（Mode B：`npugraph_ex=0 + static_kernel=1 + super_kernel=0`）**，启动捕获期锁步编译全部 35 Target + 28 DSpark = 63 张图，配合 15 个核心 6N Decode 桶；并合入 `0005-encoder-cache-tokens.patch`（`V41_ENCODER_CACHE_TOKENS=32768`）与 `0407-engram-chunked-register-21566.patch`（Engram ≤5 GiB 分块注册）。

**Round-3.1 启动加速（`0008` 快加载 + `NUM_GPU_BLOCKS_OVERRIDE=25985`）**：消除动态显存 profiling ±1 block 抖动导致的静态核缓存失效，并在 `0408` 中实现 DP2 16-rank 全局共识校验与本地预装快照快加载：

| 指标 | 首次冷编（建快照） | **二次重启（0008 快加载）** | 加速 |
|---|---:|---:|:---|
| 静态核加载 | 63 桶编译 + 保存 136 MiB 快照 | **16/16 rank 0.64–0.66 s 命中，`compile_start=0`** | 跳过全部编译与 `.run` 安装 |
| 63 张 FULL 图捕获 | 2,127 s（35.5 min） | **64–65 s（1.1 min）** | **33.2×** |
| 整机冷启至全端口 200 | 2,438 s（40.6 min） | **383 s（6.4 min）** | **6.4×** |

---

## 13. 可选 Round-4：Eager 单流 QKV + TTFT CPU 快路径子集（2026-12-20，opt-in）

`scripts/patches/optional/round4-eager-ttft/` 收录两项手动可选补丁（不进默认 `series.conf`）：
`0009-dsa-v41-eager-single-stream-qkv.patch`（eager prefill 走单流 QKV）与 `ttft-cpu-opt-subset.patch`
（`validate_token_ids` `np.frombuffer` 快路径 + `DecodeStream` 32 token 尾窗口）。同机配对 A/B 实测长 prompt 单流
**+1.3% ~ +2.6%**、冷长上下文（8K/32K/128K）TTFT **−1.7% ~ −2.1%**、`c=16/32` 聚合 **+2.1%**，`temperature=0` 一致；
详见 [`scripts/patches/optional/round4-eager-ttft/README.md`](../scripts/patches/optional/round4-eager-ttft/README.md)。

---

## 14. 当前基线（v0.34.0rc1 + Round-3 / Round-3.1，默认部署 1214-W8A8）

**单流 decode**（`:8022`，256 输出，1 warmup + 3 取中位）与冷启 TTFT（`cached_tokens=0`）：

| 输入 | tok/s | TTFT | ms/step | 备注 |
|---:|---:|---:|---:|:---|
| ≈2.0K (r=13) | **178.20** | **72.4 ms** | **22.62** | Round-3.1 快加载复测 **180.60 tok/s（22.44 ms/step）**，EXP-8b 峰值 **181.40 tok/s（22.38 ms/step）** |
| ≈8.2K (r=52) | **175.53** | **81.7 ms** | **22.59** | 峰值 **178.31 tok/s** |
| ≈16.4K (r=104) | **160.06** | **114.8 ms** | **22.60** | 峰值 **162.88 tok/s** |
| ≈32.9K (r=200) | **154.51** | **182.5 ms** | **22.57** | EXP-8b 实测 **157.61 tok/s（22.42 ms/step）** |
| 冷 ~512 / ~1K / ~2K | — | **87.2 / 118.7 / 189.2 ms** | — | Cold Prefill FULL ACLGraph + Static Kernel |

**双前缀并发**（`:8021`，2,058 / 2,018 token 输入，256 输出，5 轮中位 `--strict`）：

| 并发 | 整机聚合 tok/s | 每请求 decode tok/s | TTFT 中位 |
|---:|---:|---:|---:|
| 2 | **320.5** | **169.8** | **86.0 ms** |
| 4 | **561.5** | **148.4** | **85.4 ms** |
| 8 | **1,046.3** | **140.3** | **112.2 ms** |
| 16 | **1,731.8** | **119.5** | **150.9 ms** |
| 32 | **2,965.7** | **104.1** | **234.8 ms** |
| 64 | **4,701.1**（快加载复测 **4,772.0**） | **84.9** | **381.2 ms** |

可用热 KV 维持 **13.10 GiB/die**（`NUM_GPU_BLOCKS_OVERRIDE=25985`），图捕获 1.06–1.07 GiB，`temperature=0` 输出与基线逐字节一致。

---

## 15. 已实测排除的方向（不要重复投入）

| 改动 | 结果 |
|---:|---:|
| `enable_super_kernel=1`（或 `npugraph_ex=1` 配 `static_kernel=1`） | `super_kernel=1` 触发 A3 `AclskOptimize 500001` 卡死；`npugraph_ex=1` 在 DP2 异构形状下服务期触发 `run_eagerly_compile` 致 180 s Gloo 超时（**注**：单纯 `enable_static_kernel=1` 在关闭 `npugraph_ex`/`super_kernel` 并完成 §12 的 5 处修复后已验证可用且带来大幅收益） |
| `F2a + F2b` Indexer Triton 五核合一 | 单流步长反增 **+0.62 ~ +0.85 ms/step**（解码 T 过小并行度不足 + 额外 event 同步），已回退 |
| `dspark_draft_topk=64`（M1 / True M1-Plus） | NPU `topk(64)` over 129K 耗时反超收益，步长反增 **+0.08 ~ +0.40 ms/step**，已回退 |
| `DP1 × TP16 × EP16` | 硬架构阻断：`o_groups=8` 与 `Engram hash cols=24` 均不能被 16 整除 |
| `DSV41_ADAPTIVE_VERIFY=0` | 单流退化 **+0.95 ms/step** 且长序列不稳定，已回退 |
| `0006-tp-shard-qli` | `FULL ACLGraph + varlen_decode` 下捕获与回放 `num_reqs` 不等，A3 默认不启用 |
| `kv_cache_utils.py` block-hash fast path | DSpark 接受率下跌 7–10 个百分点、单流吞吐跌 10–13%，已排除 |
| Super-Slot KV 打包（0010） | 同 HBM 下 KV blocks +46.5%，但短 prompt 单流 −0.6% ~ −1.8%、冷启 512/1K/2K TTFT +3~5 ms，未纳入默认 |
| DP4/TP4 或 DP8/TP2 | 124.0 / 119.2 tok/s，低于 DP2/TP8；DP8/TP2 的 KV 放不下 1M 上下文 |
| `num_speculative_tokens=8` | 120.8（接受率跌到 33%）；K=5 是最优点 |
| W4A8 权重 | 121.1，单流低于 W8A8（W4A8 价值在并发 / 带宽） |
| `--no-async-scheduling` | **92.4**（39.7 ms/step）；异步调度是本部署的关键项 |
| `combine_quant_mode=4` | W8A8 部署下 `aclnn` 调用失败，引擎初始化不过 |
| `draft_lm_head_quantization=fp8` | drafter 不共享 target `lm_head`，`ValueError` |
| `enable_kv_nz=true` | 只支持 PD 分离的 D 节点，colocated 不可用 |
| `quantized_all_reduce` | A3 明确不支持（BF16 HCCS 带宽高，量化路径净负） |
| `enable_prefill_mc2=true` | 需 HBCL 缓冲 ≥4 GiB，双缓冲挤占 KV，启动失败 |
| `FULL_AND_PIECEWISE` | 首个 prefill 触发 NPU/HCCL 异常退出 |
| `Engram use_thp` | DP2 共置部署不可用（需 `dp_shared_memory=false` + 每 rank 一份大表） |
| `0202 limit-core`（移植到 v0.34） | 127.6，与基线同档；保留但默认关 |

---

## 16. 2 节点无量化（BF16）部署（2026-12-24）

**改了什么**：新增 2 × (8×Ascend 910C A3, 16 die) = 32 die 的 BF16 方案：官方 FP8/FP4
checkpoint 由 `scripts/bf16/compat/official_bf16.py` 在内存里流式解码到 BF16（不二次
量化、零精度损失）；`TP8 × DP4`（每节点 local DP2）/ `EP32`；`FULL_DECODE_ONLY` +
15 个 6N 桶；`NPUGRAPH_EX=1`（AOT graph）替代静态核；`MOE_FUSED_MC2=1`（BF16 plain
fused）+ `HCCL_BUFFSIZE=512`；每节点独立 512 GiB MemCache `host_shm` 池
（`kv_both`、`load_async=false`、5310/6310/8310）；无状态 `dp_router`（18125 → 18124，
max_skew=0、O(1) 多点长前缀指纹、同节点兄弟 DP 亲和、有界 64 MiB 透明 `gzip` 解压）。
入口：`scripts/serve_bf16.sh` / `scripts/bf16/start.sh` / `scripts/bf16/check.sh`，
配置 `config/dsv41-bf16-2node.env`（详见 [2 节点 BF16 部署方案](deploy-2node-bf16.md)）。

**实测**（本机回环 `127.0.0.1:18125` / `:18124`，温度 0、流式输出）：

| 场景 | 整机聚合/单流 tok/s | 峰值 tok/s | TTFT 中位 |
|---:|---:|---:|---:|
| `single` | **120.2** | **128.5** | **232.7 ms** |
| `dual c32` | **2,339.7** | **2,387.0** | **464.9 ms** |
| `dual c64` | **3,909.5** | **4,084.3**（直连峰值 **4,319.9**） | **593.7 ms** |

- `dual c64` pinned 复测 TTFT **442.8–455.5 ms**，**64/64 请求 < 500 ms**；
- 长上下文（本机回环 `127.0.0.1:18125`）：128K cold **10.03 s** / HBM warm **0.32 s** /
  跨 DP 同节点 MemCache DRAM 命中 **0.44 s**（搬运 **130,944 tokens**）；256K cold
  **21.51 s** / HBM warm **0.59 s**；1M（`983,040` tokens）**133.41 s** 通过。

**工程验证记录**：

- 2 节点 BF16 上 `NPUGRAPH_EX=1`（AOT graph）全面优于 capture-time 静态核方案；
- `AscendStoreConnector` 的 `load_async=true` 会让单流与冷 Prefill 显著退化，保持关闭；
- `MOE_FUSED_MC2=2/3` 与 `FlashComm1` 是 W8A8 专属，`moe/env.sh` / `contract.py` 双层拒绝。

**复现**：

```bash
bash scripts/bf16/check.sh
bash scripts/bf16/start.sh --confirmed-bf16
bash scripts/bf16/router/start.sh
python3 scripts/bench_stream.py --base-url http://127.0.0.1:18125 --prompt-repeat 13 --max-tokens 256 --warmup 1 --repeats 3 --spec-k 5
python3 scripts/bench_dual.py --base-url http://127.0.0.1:18125 --prompt-repeat 11 --max-tokens 256 --concurrency 32,64 --repeats 5 --strict
```


---

## 17. 可选 Round-5：A3 融合解码算子 `mhc_a3` (V7b BF16-Gate) + `qb8`（2026-12-29，opt-in）

**改了什么**：从上游 `CJYLZS/vllm-ascend-deepseek-v41-a2`（`5b456fe..cc0ef83`）移植并适配两组 AscendC 融合解码算子，归档于 [`scripts/patches/optional/round5-a3-decode-kernels/`](../scripts/patches/optional/round5-a3-decode-kernels/README.md)（默认不进入 `series.conf`，通过 `DSV41_OPT_MHC=1` / `DSV41_OPT_QB8=1` 按需开启）：

- `mhc_a3`：V7b 融合 `HcPost + HcPre + RmsNorm` + 定制无冗余量化 `forward_gate`（`normalize<false>`，BF16 输出直供 MegaMoE），经 Dynamo `direct_register_custom_op` 接入 43L target + 3L DSpark MTP；
- `qb8`：融合 `Q_B` W8A8 量化矩阵乘 + 部分 RoPE（`mode=6`, `Parts=2`），`M<=192` 覆盖全部 15 个 6N decode 桶，并在 `M=6/24/192` 逐 bit 自检。

**正确性与显存**：16/16 rank 命中且 0 fallback / 0 error / 0 Traceback；`smoke_test` `[PASS]`；`temp=0` 指纹 `532ff64864919509` 逐字节一致；稳态 HBM `61,990 / 65,536 MB`（`c=64 --strict` 峰值 `64,725 MB`，0 OOM）。

**单流实测**（`bench_stream.py`, `:8022`, `max_tokens=256`, `warmup=1`, `repeats=3`, `spec-k=5`）：

| 档位 | Round-3 基线 (`tok/s · TTFT · ms/step`) | **Round-5 (`mhc_a3 + qb8`)** | 对比 Round-3 |
|---:|---:|---:|:---|
| ≈2.0K (`r=13`) | 178.20 · 72.4 ms · 22.62 ms | **182.85 · 70.4 ms · 22.16 ms** | **+2.6% (`−0.46 ms/step`)** |
| ≈8.2K (`r=52`) | 175.53 · 81.7 ms · 22.59 ms | **179.86 · 84.2 ms · 22.15 ms** | **+2.5% (`−0.44 ms/step`)** |
| ≈16.4K (`r=104`) | 160.06 · 114.8 ms · 22.60 ms | **161.96 · 110.4 ms · 22.23 ms** | **+1.2% (`−0.37 ms/step`)** |
| ≈32.9K (`r=200`) | 154.51 · 182.5 ms · 22.57 ms | **158.83 · 177.3 ms · 21.85 ms** | **+2.8% (`−0.72 ms/step`)** |
| 冷 ~512 (`cached=0`) | 87.2 ms | **81.5 ms** (min 80.2 ms) | **−6.5% (`−5.7 ms`)** |

**双前缀并发**（`bench_dual.py`, `:8021`, `prompt_repeat=11`, `max_tokens=256`, `repeats=5 --strict`）：

| 并发 | Round-3 基线 (`agg · TTFT`) | Round-3.1 最佳 | **Round-5 (`agg · stream · TTFT`)** | 对比 Round-3 |
|---:|---:|---:|---:|:---|
| 2 | 320.5 · 86.0 ms | 325.7 | **326.1 · 175.4 · 84.9 ms** | **+1.7%** |
| 4 | 561.5 · 85.4 ms | 567.8 | **591.2 · 156.4 · 73.1 ms** | **+5.3% (`−12.3 ms`)** |
| 8 | 1,046.3 · 112.2 ms | 1,046.3 | **1,085.7 · 147.4 · 116.7 ms** | **+3.8%** |
| 16 | 1,731.8 · 150.9 ms | 1,771.2 | **1,871.5 · 129.2 · 161.5 ms** | **+8.1%** |
| 32 | 2,965.7 · 234.8 ms | 2,987.5 | **3,178.4 · 111.0 · 231.8 ms** | **+7.2%** |
| 64 | 4,701.1 · 381.2 ms | 4,772.0 (`340.8 ms`) | **5,005.6 · 88.8 · 296.5 ms** | **+6.5% (`−84.7 ms`)** |

完整设计与分析见 [docs/optimization-2026-12-29-a3-decode-kernels.md](optimization-2026-12-29-a3-decode-kernels.md)。

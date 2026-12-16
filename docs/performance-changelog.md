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

## 10. 当前基线（v0.34.0rc1 + T2 + P1）

**单流 decode**（`:8022`，256 输出，1 warmup + 3 取中位）：

| 输入 | tok/s | TTFT | 接受率 / tok/step | ms/step |
|---:|---:|---:|---:|---:|
| ≈2.0K | **169.82** | 179.5 ms | 63.5% / 4.18 | **24.70** |
| ≈8.2K | **167.06** | 203.6 ms | 61.9% / 4.10 | **24.61** |
| ≈16.4K | **161.34** | 211.2 ms | 59.2% / 3.96 | **24.63** |
| ≈32.9K | **148.73** | 236.0 ms | 52.7% / 3.64 | **24.55** |

**双前缀并发**（`:8021`，2,058 / 2,018 token 输入，256 输出）：

| 并发 | 整机聚合 tok/s | 每请求 decode tok/s | TTFT 中位 |
|---:|---:|---:|---:|
| 2 | **285.9** | 163.9 | 192 ms |
| 4 | 480.8 | 139.1 | 194 ms |
| 8 | 850.7 | 127.4 | 349 ms |
| 16 | **1,489.0** | 111.1 | 345 ms |
| 32 | **2,643.3** | 97.6 | 383 ms |
| 64 | 4,215.3 | 79.9 | 468 ms |

---

## 11. 已实测排除的方向（不要重复投入）

| 改动 | 结果 |
|---:|---:|
| `enable_static_kernel=1`（连带 SuperKernel） | `static kernel compile fail` 后图捕获卡死 >12 min |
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

# 2026-12-29 Round-5 可选优化：A3 适配融合算子 `mhc_a3` (V7b BF16-Gate) + `qb8`

- **硬件与软件栈**：单台 8×Ascend 910C（A3，16 die，24 AIC + 48 AIV/die，`dav-2201`，HDK 25.2.1，CANN 9.3.0.P257，2 TiB DRAM）
- **模型与基线**：`DeepSeek-V4.1-Flash-1214-W8A8-Ascend`（DP2×TP8 / EP16，DSpark K=5，MegaMoE `enable_fused_mc2=3` + `shared_expert_dp`，`flashcomm1=1`，`weight_nz_mode=2`，Round-3.1 Static Kernel Fast-Reload + `NUM_GPU_BLOCKS_OVERRIDE=25985` + 512 GiB 外部 KV 池）
- **默认状态**：可选（opt-in），默认不进入 `series.conf` 与 `config/dsv41-1214.env`，通过环境变量按需开启；未开启时对默认部署零影响。

## 1. 上游 A2 移植评估

审阅上游开源项目 [CJYLZS/vllm-ascend-deepseek-v41-a2](https://github.com/CJYLZS/vllm-ascend-deepseek-v41-a2) 提交 `5b456fe..cc0ef83` 及 `DeepSeek-V4.1-Flash-1214-W8A8-Ascend/quant_model_description.json` 实际量化映射（仅 `wq_b` 43L、`indexer.wq_b` 8L、`shared_experts` 43L 与 routed experts 为 `W8A8_DYNAMIC`；`wq_a`/`wkv`/`wo_a`/`wo_b`/`ffn.gate` 为 BF16）：

| 上游项 | A3 910C W8A8 适用性 | 决策 |
|---|---|---|
| `mhc_a2` V7b (`HcPost + HcPre + RmsNorm + Gate`) | 高收益：替代 86 处/步（target 43L×2 + MTP 3L）残差与 mHC 边界，且 A3 MegaMoE 吃 BF16 输入，需裁剪 A2 的 `DynamicQuant` | **移植并定制 `mhc_a3` (`forward_gate`)** |
| `qb8` (`Q_B` W8A8 + partial RoPE) | 高收益：43 层 `wq_b` 均为 W8A8 且支持直接融合 partial RoPE；需将 `binding.cpp` 上限扩至 `M<=192` 覆盖 A3 全部 15 个 6N 桶 | **移植 `qkv_a3` (`mode=6`, `M<=192`)** |
| `fused_gate_topk` / `moe_dispatch` 等 A2 专用提交 | A3 已由 `enable_fused_mc2=3` (MegaMoE) 融合 | 不适用 |

## 2. 算子设计与单算子 NPUGraph 微基准

### 2.1 `qb8` (`qkv_a3/qkv910.so`)

- 放宽 `binding.cpp` 限制 `n <= 128` → `n <= 192`；在 910C 上对比 `mode=6`（`Parts=2`, 16 AIC）vs `Parts=3`（24 AIC）vs 原生 `npu_quant_matmul + inplace_partial_rotary_mul`：
  - 数值精度：`M=6,12,24,48,96,128,144,160,192` 全档 **100% 逐 bit 精确一致（`torch.equal == True`）**。
  - `mode=6` 优于 `Parts=3`（11.67 µs）及原生算子，43 层单步收益 **`+0.21 ~ +0.39 ms/step`**：
    - `M=6`: `17.18 → 9.89 µs` (`+0.314 ms/step`)；`M=12`: `17.85 → 10.49 µs` (`+0.316 ms/step`)；`M=48`: `23.46 → 15.11 µs` (`+0.359 ms/step`)；`M=144`: `35.05 → 25.97 µs` (`+0.391 ms/step`)；`M=192`: `37.38 → 31.31 µs` (`+0.261 ms/step`)。

### 2.2 `mhc_a3` (`mhc_a3/mhc_a3.so`)

- 新增 `lxr_mhc910_fast_gate_kernel` 与 `lxr_mhc910_tiled_gate_kernel`（`normalize<false>`，跳过冗余 `DynamicQuant`），注册为 `torch.ops.lxr_mhc910_exact.forward_gate`。
- 在 910C 上与 A3 自研 `HcPostAivFast + HcPre v8 + RmsNorm (+ gate)` 进行 NPUGraph 对比：
  - 数值精度：`diff_y = 0.00e+00`，`diff_r = 0.00e+00`（逐 bit 一致），`diff_g <= 9.06e-6`。
  - 86 边界单步收益随 batch 显著放大：
    - `N=1 (c=1)`: **`+0.470 ms/step`**（非 gate `20.79 → 17.99 µs`，gate `28.29 → 19.76 µs`）
    - `N=6 (c=8)`: **`+1.541 ms/step`**
    - `N=12 (c=16)`: **`+2.191 ms/step`**
    - `N=24 (c=32)`: **`+3.278 ms/step`**
    - `N=48 (c=64)`: **`+4.126 ms/step`**

### 2.3 Dynamo `fullgraph=True` 与框架集成要点

- `DeepseekV41Model.forward` 与 `dspark_head` 均经 Dynamo `aot_compile_fullgraph` 追踪（`FakeTensor` + `SymInt`），因此 `mhc_a3` 通过 `direct_register_custom_op` 封装为叶子算子（`torch.ops.vllm.dsv41_mhc_step` / `dsv41_mhc_gate_step`），避免追踪期调用 `get_npu_format` / `data_ptr`。
- `DeepseekV41MoE` 保持 `self.gate.skip_weight_nz_conversion = True`（ND 格式，+0 MiB HBM），将预计算 FP32 `router_logits` 沿纯张量路径透传至 `fused_moe.py`，跳过重复 `AscendGateLinear`。
- `dsa_v41.py` 位于 attention custom op 内，在 `profile_run` 阶段预先打包 43 层 `wq_b` 权重（每 die 增 ~198 MiB HBM）并在 `M=6/24/192` 执行逐 bit 自检，命中后用轻量标记跳过 `_apply_rotary`。

## 3. 端到端实测结果（2026-12-29）

### 3.1 正确性与健康

- 16/16 rank 全部命中 `mhc_lib_loaded`、`mhc_fused_applied (M=1..64)`、`mhc_fused_gate_applied (M=1..64)`、`qb8_lib_loaded`、`qb8_packed`、`qb8_selfcheck_pass (M=6/24/192)`、`qb8_applied_M=1..192`、`qb8_rotary_skipped`，**0 fallback / 0 error / 0 Traceback**。
- `tests/smoke_test.py`：**`[PASS] (reasoning parser active)`**。
- `temp=0` 语义指纹（冷/热前缀两发）：`chars=226`，`sha256=532ff64864919509f92cf8c73d5d15fa0bf53b4f49dd16c528554c82490767e3`（与基线逐字符一致）。
- HBM：稳态 `61,990 / 65,536 MB`（余量 3.55 GiB/die）；`c=64 --strict` 压测后峰值 `64,725 / 65,536 MB`（0 OOM）。

### 3.2 单流解码（`bench_stream.py`, `:8022`, `max_tokens=256`, `warmup=1`, `repeats=3`, `spec-k=5`）

| 档位 | Round-3 基线 (`tok/s · TTFT · ms/step`) | Round-3.1 复测 | **Round-5 (`mhc_a3 + qb8`)** | 对比 Round-3 |
|---|---:|---:|---:|:---|
| ≈2.0K (`r=13`) | 178.20 · 72.4 ms · 22.62 ms | 180.60 · 22.44 ms | **182.85** (182.80–185.89) · **70.4 ms** · **22.16 ms** | **+2.6% (`−0.46 ms/step`)** |
| ≈8.2K (`r=52`) | 175.53 · 81.7 ms · 22.59 ms | 175.01 tok/s | **179.86** (179.81–180.15) · 84.2 ms · **22.15 ms** | **+2.5% (`−0.44 ms/step`)** |
| ≈16.4K (`r=104`) | 160.06 · 114.8 ms · 22.60 ms | — | **161.96** (161.57–163.94) · **110.4 ms** · **22.23 ms** | **+1.2% (`−0.37 ms/step`)** |
| ≈32.9K (`r=200`) | 154.51 · 182.5 ms · 22.57 ms | — | **158.83** (154.30–160.87) · **177.3 ms** · **21.85 ms** | **+2.8% (`−0.72 ms/step`)** |
| 冷 ~512 (`cached=0`) | 87.2 ms | — | **81.5 ms** (min **80.2 ms**) | **−6.5% (`−5.7 ms`)** |

### 3.3 双前缀并发（`bench_dual.py`, `:8021`, `prompt_repeat=11`, `max_tokens=256`, `repeats=5 --strict`）

| 并发 | Round-3 基线 (`agg · stream · TTFT`) | Round-3.1 最佳 | **Round-5 (`mhc_a3 + qb8`)** | 对比 Round-3 | 对比 R3.1 |
|---:|---:|---:|---:|:---|:---|
| 2 | 320.5 · 169.8 · 86.0 ms | 325.7 | **326.1 · 175.4 · 84.9 ms** | **+1.7%** | +0.1% |
| 4 | 561.5 · 148.4 · 85.4 ms | 567.8 | **591.2 · 156.4 · 73.1 ms** | **+5.3%** (`TTFT −12.3 ms`) | **+4.1%** |
| 8 | 1,046.3 · 140.3 · 112.2 ms | 1,046.3 | **1,085.7 · 147.4 · 116.7 ms** | **+3.8%** | **+3.8%** |
| 16 | 1,731.8 · 119.5 · 150.9 ms | 1,771.2 | **1,871.5 · 129.2 · 161.5 ms** | **+8.1%** | **+5.7%** |
| 32 | 2,965.7 · 104.1 · 234.8 ms | 2,987.5 | **3,178.4 · 111.0 · 231.8 ms** | **+7.2%** | **+6.4%** |
| 64 | 4,701.1 · 84.9 · 381.2 ms | 4,772.0 (`340.8 ms`) | **5,005.6 · 88.8 · 296.5 ms** | **+6.5% (`TTFT −84.7 ms`)** | **+4.9% (`−44.3 ms`)** |

## 4. 补丁包与回退

- 补丁与 AscendC 源码归档：[`scripts/patches/optional/round5-a3-decode-kernels/`](../scripts/patches/optional/round5-a3-decode-kernels/README.md)
- 环境变量热关闭（无需回退代码）：`DSV41_OPT_QB8=0 DSV41_OPT_MHC=0`
- 补丁反向回退：`patch -d $DSV41_ROOTFS/vllm-workspace/vllm-ascend -p1 -R < 0002_qb8_fused_query_rope.patch` 与 `0001_mhc_a3_v7b_bf16_gate.patch`。

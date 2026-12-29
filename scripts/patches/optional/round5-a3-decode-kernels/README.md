# 可选补丁（Round-5）：A3 适配融合解码算子 `mhc_a3` (V7b BF16-Gate) + `qb8`

本目录存放移植并适配自上游开源项目 [CJYLZS/vllm-ascend-deepseek-v41-a2](https://github.com/CJYLZS/vllm-ascend-deepseek-v41-a2)（commits `5b456fe..cc0ef83`）、针对单台 8×Ascend 910C（A3，16 die，`dav-2201`，DP2×TP8 / EP16）+ `DeepSeek-V4.1-Flash-1214-W8A8` 实机验证通过的**可选（opt-in）**融合 AscendC 解码算子与补丁组合。默认不进入 `series.conf` 与 `config/dsv41-1214.env`，未设置环境变量时零影响。

## 包含内容

1. **`mhc_a3/` + `0001_mhc_a3_v7b_bf16_gate.patch`**
   - 融合 `HcPost + HcPre + RmsNorm` 及定制无冗余量化 `forward_gate`（`normalize<false>`，跳过 A3 MegaMoE 不需要的 `DynamicQuant`，直接输出 BF16 激活 + FP32 router logits）。
   - 通过 Dynamo `direct_register_custom_op` 叶子算子（`torch.ops.vllm.dsv41_mhc_step` / `dsv41_mhc_gate_step`）接入 target 43 层（跳过 Engram 层 1/14）与 DSpark 3 层 MTP，并将预计算 logits 透传至 `fused_moe.py`；保持 `gate.skip_weight_nz_conversion=True` 保障 ND 格式（+0 MiB HBM）。
2. **`qkv_a3/` + `0002_qb8_fused_query_rope.patch`**
   - 融合 `Q_B` W8A8 量化矩阵乘 + 部分 RoPE（`mode=6`, `Parts=2` 16-AIC），将 `binding.cpp` 限制由 `M<=128` 放宽至 `M<=192` 以覆盖 A3 全部 15 个 6N decode 桶。
   - 在 `dsa_v41.py` 的 `profile_run` 预打包权重（每 die 约 +198 MiB HBM）并在 `M=6/24/192` 执行逐 bit 自检，命中后跳过后续独立 `_apply_rotary`。

## 构建与应用

```bash
DSV41_ROOTFS="$PWD/rootfs034" \
  bash scripts/patches/optional/round5-a3-decode-kernels/apply_round5_a3_kernels.sh
```

仅打补丁、暂不编译时可追加 `--skip-build`；产物输出目录可通过 `A3_KERNELS_OUT_DIR` 覆盖（默认 `$PWD/state/a3-decode-kernels`）。

## 启用环境变量（默认关闭）

```bash
export DSV41_OPT_MHC=1
export DSV41_OPT_MHC_MAX_M=96
export DSV41_OPT_MHC_FUSE_GATE=1
export DSV41_OPT_MHC_GATE_MAX_M=96
export DSV41_OPT_MHC_SO="$PWD/state/a3-decode-kernels/mhc_a3/mhc_a3.so"

export DSV41_OPT_QB8=1
export DSV41_OPT_QB8_MODE=6
export DSV41_OPT_QB8_MAX_M=192
export DSV41_OPT_QB8_SO="$PWD/state/a3-decode-kernels/qkv_a3/qkv910.so"

export DSV41_OPT_MARKERS_LOG="$PWD/logs/dsv41_opt_markers.log"
```

## 回退

- 环境变量热关闭（无需回退代码）：`DSV41_OPT_QB8=0 DSV41_OPT_MHC=0`
- 补丁反向回退：在 `rootfs034/vllm-workspace/vllm-ascend` 下对 `0002_qb8_fused_query_rope.patch` 与 `0001_mhc_a3_v7b_bf16_gate.patch` 执行 `patch -p1 -R`

## 实测结果

完整设计与实测记录详见 [`docs/optimization-2026-12-29-a3-decode-kernels.md`](../../../../docs/optimization-2026-12-29-a3-decode-kernels.md)。

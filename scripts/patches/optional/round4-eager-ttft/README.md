# 可选补丁（Round-4）：Eager 单流 QKV + TTFT CPU 快路径子集

本目录存放经过单台 8×Ascend 910C（A3，16 die）实机配对 A/B 验证、相对 Round-3.1 基线呈净小幅正向收益的**可选（opt-in）**补丁组合：

| 补丁 | 目标文件 | 内容 |
|---|---|---|
| `0009-dsa-v41-eager-single-stream-qkv.patch` | `vllm_ascend/attention/dsa_v41.py` | eager prefill 阶段 `_multistream_qkv` 仅在 `torch.npu.is_current_stream_capturing()` 时走多流，其余走单流投影，降低 Host 下发与混批 prefill 期 decode 抖动 |
| `ttft-cpu-opt-subset.patch` | `vllm/renderers/base.py`、`vllm/v1/engine/detokenizer.py` | ① `validate_token_ids` 对 `array('i')` 走 `np.frombuffer` C 快路径；② `DecodeStream` 仅传 prompt 末尾 32 token |

> 参考上游开源社区 [CJYLZS/vllm-ascend-deepseek-v41-a2](https://github.com/CJYLZS/vllm-ascend-deepseek-v41-a2) 相关优化并在 A3 上实测筛选。

**明确不包含**（A3 实测退化或未过验收）：

- `vllm/v1/core/kv_cache_utils.py` block-hash fast path：实测 DSpark 接受率下降 7–10 个百分点、单流吞吐下降 10–13%，已排除；
- Super-Slot KV 打包：同 HBM 下 KV blocks +46.5%，但短 prompt 单流 −0.6% ~ −1.8%、冷启 512/1K/2K TTFT +3~5 ms，未纳入；
- `nope448_int8`：存在精度漂移风险，未纳入。

## 同机 A/B 实测参考（对照 Round-3.1 基线，8×Ascend 910C）

| 指标 | Round-3.1 基线 | + 0009 & ttft 子集 | 变化 |
|---|---:|---:|---:|
| 单流 2.0K (r=13) tok/s · TTFT · ms/step | 176.56 · 72.8 ms · 22.83 | **176.77 · 71.5 ms · 22.81** | +0.12% · −1.3 ms |
| 单流 8.2K (r=52) tok/s · TTFT · ms/step | 176.48 · 89.0 ms · 22.84 | **178.82 · 87.5 ms · 22.90** | +1.33% · −1.5 ms |
| 单流 16.4K (r=104) tok/s · TTFT · ms/step | 155.62 · 107.9 ms · 23.12 | **159.68 · 99.6 ms · 23.08** | +2.61% · −8.3 ms |
| 单流 32.9K (r=200) tok/s · TTFT · ms/step | 153.30 · 187.2 ms · 22.74 | **155.99 · 175.5 ms · 22.97** | +1.75% · −11.7 ms |
| 双前缀并发 c=16 / c=32 / c=64 agg tok/s | 1,692.7 / 2,901.2 / 4,720.6 | **1,728.6 / 2,962.0 / 4,746.8** | +2.12% / +2.10% / +0.55% |
| 冷启 TTFT 8K / 32K / 128K (ms) | 620.8 / 2,577.8 / 11,366.9 | **610.4 / 2,524.4 / 11,132.9** | −1.68% / −2.07% / −2.06% |
| `temperature=0` 输出校验 | 逐字节一致 | 逐字节一致 | 0 差异 |

收益主要集中在长 prompt 单流（+1.3%~+2.6%）、长上下文冷启 TTFT（−1.7%~−2.1%）及高并发 c=16/c=32（+2.1%），属小幅可选优化，故不进入默认 `series.conf`。

## 应用方式（手动 opt-in）

```bash
bash scripts/patches/optional/round4-eager-ttft/apply_round4_keep.sh "$PWD/rootfs034"
```

静态核快照指纹不受这两处源码变动影响，重启时可直接命中已有静态核快照。如需回退，在 `rootfs034/vllm-workspace/{vllm,vllm-ascend}` 中对受影响的 3 个文件执行反向 `patch -R` 或还原备份即可。

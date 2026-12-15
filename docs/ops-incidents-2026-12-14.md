# 运维事故分析（2026-12-13 ~ 2026-12-14）：MegaMoE 与 Engram 异步重叠跨流 AIV 核 AB-BA 死锁

## 1. 事故总览

在 单台 8×Ascend 910C（A3，16 die，DP2 × TP8 / EP16，CANN 9.3.0.P257）上，2026-12-09 晚启用 T1-C 配置（`DSV41_FUSED_MC2=3` + `DSV41_ENGRAM_OVERLAP=1` + `DSV41_HCCL_OP_EXPANSION_MODE=AIV`）后，连续 3 次长跑生产实例全部以完全相同的模式卡死约 9 分钟后触发 AI Core FFTS+ 硬件超时退出：

| 事故 | 卡死 → 超时报错（CST） | 故障图/流/任务 | 故障内核 & `execTimes` | Group 2（主卡死，全在 DP1） | Group 1（受害等待） |
|---|---|---|---|---|---|
| A | ~12-13 12:00:19 → 12:09:23 | `model_id=18`, `stream=198`, `task=47` | `MegaMoe_..._5188`, `89,294,408` | 5 卡：`EP 8, 9, 12, 14, 15` | 11 卡：`EP 0..7, 10, 11, 13` |
| B | ~12-14 01:44:47 → 01:53:55 | `stream=198`, `task=47` | `MegaMoe_..._5188`, `13,192,861` | 1 卡：`EP 12`（此时 DP0 空闲 `run=0`） | 15 卡：`EP 0..11, 13..15` |
| C | 12-14 11:33:58 → 11:43:13 | `model_id=18`, `stream=198`, `task=47` | `MegaMoe_..._5188`, `722,345` | 2 卡：`EP 8` + 另一 DP1 卡 | 14 卡（含 `EP 0, 6` 等） |

服务日志中的 `507011`、`HCCL ERR02005`、`EngineDeadError` 均为 `MegaMoe_8cea9965e7a3601afa44c4ca75024961_5188` 超时中止设备上下文后的连锁报错，与 12-08 的 `MoeDistributeDispatchV2` 事故无关。

---

## 2. 设备二进制转储与指令级证据

对三起事故采集到的全部 35 份 `mc2_exception_info_MegaMoe.198.47.*` 设备转储（每份 792,224 字节，按 CANN 9.3 `arch22` `mc2_exception_dump.h` + `MegaMoeA2A3TilingData` 232 字节 0 余数精确解包）和 `MegaMoe_8cea9965e7a3601afa44c4ca75024961_5188_host.o` 反汇编核验：

1. **Tiling 参数 16 卡完全一致**：`M=1, K=5120, N=4608, expertPerRank=24, aivNum=48, totalUbSize=196352, topK=6, epWorldSize=16, maxRecvTokenNum=96, sharedExpertNum=1, sharedIsQuant=1`。无缓冲容量不匹配。
2. **故障任务为 Layer 0 `MegaMoe`**：`run/plog` 确认 `model_id=18` 为 Target 最小 FULL ACLGraph 桶（`padded_tokens=8`，FlashComm1 SP=8 下每卡 `M=1`），`task_id=47` 为该图内第一个 `MegaMoe`（Layer 0）。
3. **16 卡严格分裂为两组**：
   - **Group 2（主卡死）**：`ExceptionDump::Init()` 与 `Dump()` 已完成（`execTimes` 已更新到本步，`dumpCount == 5`），但从未进入 `Stage::MOE_INIT_ROUTING`。
     - AIV `+0x2100`（`0x341a98`）：`SET_CROSS_CORE.MTE3 #3585 (mode=0, flag=14)` → **`WAIT_FLAG_DEV #14`**，对应 `arch22/mega_moe_kernel_a3.hpp:1112` `PrepareSharedInput()` 末尾的 `AscendC::SyncAll<true>()`。
     - AIC `+0xfa4`（`0x32e2e0`）：`WAIT_FLAG_DEV #12`，对应 `mega_moe_kernel_a3.hpp:383` 等待 `SYNCFLAG_SHARED_INPUT_V2C`。
   - **Group 1（受害等待）**：已通过 `PrepareSharedInput()` 并向全部 16 卡的 `peerTokenPerExpert` 写入 `0x800000 | count` 就绪标记（事故 A/B/C 在 Group 2 的 dump 中分别测得 `11×512`、`15×512`、`14×512` 条）。
     - AIV 路由核 `+0x4df0 / +0x4e00`（`0x344788 / 0x344798`）：在 `mega_moe_kernel_a3_mask.hpp:232` `AllGatherTokenPerExpert()` 中自旋等待 Group 2 就绪标志。
     - AIV 其余 32 核 `+0x4504`（`0x343e9c`）：停在 `mega_moe_kernel_a3_mask.hpp:245` `SyncAll<true>()`。
     - AIC `+0x3928`（`0x330c64`）：停在 `mega_moe_kernel_a3.hpp:403` `WAIT_FLAG_DEV #0`。

---

## 3. 根因机理：跨流物理 AIV 核资源 AB-BA 死锁

四项条件同时满足形成环路死锁：

1. **`DSV41_FUSED_MC2=3`**：Layer 0 `MegaMoe` 以 `blockDim=24`（mix 1:2 = 24 AIC + **48 AIV = 100% 物理 AIV 核**）发射，入口 `PrepareSharedInput()` 依赖硬件全核屏障 `SyncAll<true>()`（必须全部 48 个 AIV sub-block 同时上核），随后跨 **EP=16** 等待全员到达。
2. **`DSV41_ENGRAM_OVERLAP=1`（`multistream_engram_overlap=true`）**：FULL 图重放前在 `_engram_prepare_stream` 异步提交 `prepare_engram()`。由于 `engram_layer_ids = [1, 14]`，主图在 Layer 0 前只等待 `engram_mask_ready_event`，直到 Layer 1 / Layer 14 才等待 `engram_pending`，因此 **Layer 0 `MegaMoe` 与 `_engram_prepare_stream` 并发执行**。
3. **Engram 查表含 TP=8 集合通信**：`engram/embedding.py:574-575` 在 `_engram_prepare_stream` 上为 Layer 1 / Layer 14 执行 `tensor_model_parallel_all_gather(out, dim=1)`（DP1 走 `group_name_5` TP=8 通信域）。
4. **`DSV41_HCCL_OP_EXPANSION_MODE=AIV`**：TP=8 `AllGather` 同样在物理 **AIV 核** 上展开执行并自旋等待全部 8 个 TP peer 到达。

当 DP1（`EP 8..15`）分裂为非空子集 $S$（Group 2）与 $T = \{8..15\} \setminus S$（Group 1）：
- **$T$ 组**：`MegaMoe` 先占满 48/48 物理 AIV 核，在 `AllGatherTokenPerExpert` 死等 $S$ 组 `MegaMoe`，导致 $T$ 组的 Engram TP=8 HCCL AIV `AllGather` 无法获得任何 AIV 核；
- **$S$ 组**：Engram TP=8 HCCL AIV `AllGather` 先占住 $k$ 个物理 AIV 核，死等 $T$ 组的 TP=8 `AllGather`；随后到达的 `MegaMoe` 仅能调度出 `48 - k` 个 AIV sub-block，已上核的 `48 - k` 个核在 `PrepareSharedInput()` 末尾 `SyncAll<true>()`（`0x341a98`）永远等不到未上核的 `k` 个 sub-block。

约 545–555 秒后，AI Core FFTS+ 看门狗早于 HCCL `1836s` 超时触发，中止设备上下文并退出。

**DP1 独占触发的原因**：
- 事故 B 卡死时 DP0 空闲（`run=0`），`dp_shared_memory=True` 下空闲副本跳过 Engram 查表与 TP AllGather（`model.py:1525-1527`），只有活跃的 DP1 会触发；
- 事故 A/C 中，192 GB Engram 共享表由 `rank_in_group == 0`（DP0）创建并首次写入（`engram/npu.py:320-322`、`engram/embedding.py:431-433`），页分配落在 DP0 侧 NUMA 节点，DP1 跨 NUMA UVA 读表延迟更高、8 卡抖动更大，使 Engram TP AllGather 更易与 Layer 0 `MegaMoe` 发射窗口撞车。

---

## 4. 修复方案

在保留 `DSV41_FUSED_MC2=3` 及 T1-C/T2/P1 全部主力优化的前提下，将 `scripts/serve.sh` 中 `DSV41_ENGRAM_OVERLAP` 默认值由 `1` 改为 `0`（向 vLLM Ascend 上游 `ascend_config.py:673-677` 在 A3 上默认关闭 `multistream_engram_overlap` 的策略对齐）。

- `prepare_engram()` 在主流上同步完成后再启动 FULL ACLGraph，彻底消除辅助流跨卡 AIV 集合通信与 48/48 满核 `MegaMoe` 的并发；
- 代价极小（`E7 → T0` 历史实测中含 `0401 + nz2 + engram_overlap` 三项合计仅 0.24 ms/step，`engram_overlap` 单项约 0.1–0.2 ms/step）。

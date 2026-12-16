# vllm-ascend-deepseek-v41-a3

**在单台 8×Ascend 910C（A3，16 die）上，用 vLLM Ascend `v0.34.0rc1` 原生部署 DeepSeek-V4.1-Flash-1214-W8A8
（2026-12-15 起默认；1017-W8A8 保留为回滚基线）的可复现部署仓库。** 仓库只做部署与**已验证**的优化增量：
启动 / 托管 / 诊断脚本、v0.34 补丁序列、自研 A3 AscendC 融合算子、外部 KV 池与 prefix router，
以及全部实测数据与复现命令。它不是 vLLM / vLLM Ascend 的 fork。

> **2026-12-14 稳定性修复（关闭 A3 多流 Engram 重叠）**：在保留 `DSV41_FUSED_MC2=3` 及 T1-C/T2/P1 全部优化的前提下，把 `DSV41_ENGRAM_OVERLAP` 默认值由 `1` 改为 `0`（对齐上游 `ascend_config.py` 在 A3 上的默认策略），消除 Layer 0 满核 `MegaMoE`（48/48 AIV + `SyncAll<true>()`）与 `_engram_prepare_stream` 上 TP=8 HCCL AIV `AllGather` 并发导致的跨流 AIV 核资源 AB-BA 死锁；完整定位与设备转储证据见 [2026-12-14 事故分析](docs/ops-incidents-2026-12-14.md)。

> **2026-12-15 起默认部署 1214-W8A8**：`scripts/serve.sh` 自动加载 `config/dsv41-1214.env`（权重、served name、容量、KV 池与环境补丁）；回滚 1017 用 `scripts/serve_1017.sh`，不改文件。详见[1214 部署方案](docs/deploy-1214.md)。

![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)
![Stack](https://img.shields.io/badge/vLLM_Ascend-v0.34.0rc1-orange.svg)

## 核心特性

- **原生 rootfs 运行时**：OCI 层解包到宿主目录，Python / CANN / `LD_LIBRARY_PATH` 全部指向镜像内部，与宿主完全隔离；离线或旧 glibc 宿主可切 `DSV41_RUNTIME=docker`。
- **DP2 × TP8 = EP16**：16 个 die 刚好用满；Model Runner V2、异步调度、`FULL_DECODE_ONLY` + 37 个图桶（含 6N 桶）、1M 上下文；DSpark `K=5` + 自适应验证，每步 `num_reqs × 6` 个 token 全部落在 ACL 图内。
- **MegaMoE 共享专家融合**：`enable_fused_mc2=3` + `enable_shared_expert_dp=true`，把 384 个 routed experts 的 dispatch/combine 与共享专家合成一条 MoE 路径。
- **自研 A3 算子**：`HcPre v8`（low-M 纯 AIV，48 核，128B L2 隔离）与 `HcPostAivFast`（分层 2D AIV）联合重编 `libcust_opmaster_rt2.0.so`，可一键回退。
- **外部 KV 池 + prefix router**：AscendStoreConnector + MemCache（`host_shm`）把 prefix cache 扩到宿主内存；`cost` 策略按“未命中 token + 排队 prefill + KV 饱和”选 rank。

## 实测性能（v0.34.0rc1 + T2 + P1，默认部署 1214-W8A8）

默认部署 `DeepSeek-V4.1-Flash-1214`（W8A8-Ascend 量化包，139 个 safetensors / 727.2 GiB）在 2026-12-16 的终态读数；
相对 12-15 23:00 基线的变化列在最后一栏（`warm prefill` 进 FULL ACLGraph + F1 KV 融合，开关已写入
`config/dsv41-1214.env`）。温度 0、流式输出，**不含首 token 等待**；每档 1 warmup + 3 发取中位。
硬件 8×Ascend 910C（A3，16 die），W8A8、DP2/TP8、EP16，外部 KV 池（13.09 GiB/die 热 KV）、自适应验证。

```bash
# 单流：4 个 prompt 档位
for r in 13 52 104 200; do python3 scripts/bench_stream.py --base-url http://127.0.0.1:8022 --prompt-repeat $r --max-tokens 256 --warmup 1 --repeats 3 --spec-k 5; done
# 双前缀并发（A/B = 2,058 / 2,018 token，每请求 256 输出，5 轮取中位）
python3 scripts/bench_dual.py --base-url http://127.0.0.1:8021 --prompt-repeat 11 --max-tokens 256 --concurrency 2,4,8,16,32,64 --repeats 5 --strict
```

**单流**（直连 DP rank `:8022`）：

| 输入 | 12-15 23:00 基线 tok/s · TTFT · ms/step | **12-16 终态 tok/s · TTFT · ms/step** | 变化 |
|---:|:|---:|:---|
| ≈2.0K (r=13) | 169.33 · 189.0 ms · 24.71 | **166.95 · 77.2 ms · 24.30** | TTFT **−59.2%**，ms −0.41 |
| ≈8.2K (r=52) | 161.14 · 179.6 · 24.57 | **159.53 · 93.6 · 24.35** | TTFT −47.9%，ms −0.22 |
| ≈16.4K (r=104) | 145.06 · 235.9 · 24.59 | **154.36 · 134.0 · 24.14** | tok/s **+6.4%**，TTFT −43.2%，ms −0.45 |
| ≈32.9K (r=200) | 148.33 · 270.9 · 24.50 | **148.96 · 192.3 · 24.06** | TTFT −29.0%，ms −0.44 |

**双前缀并发**（经 router `:8021`）：

| 并发 | 12-15 基线 聚合 · TTFT | **12-16 终态 聚合 · TTFT** | 变化 |
|---:|:|---:|:---|
| 2 | 269.2 · 244 ms | **294.6 · 75.3 ms** | +9.4%，TTFT −69% |
| 4 | 448.2 · 268 | **502.6 · 98.1** | +12.1%，TTFT −63% |
| 8 | 818.3 · 353 | **920.1 · 155.3** | +12.4%，TTFT −56% |
| 16 | 1,377.3 · 385 | **1,578.8 · 249.7** | +14.6%，TTFT −35% |
| 32 | 2,471.3 · 428 | **2,722.9 · 257.5** | **+10.2%**，TTFT −40% |
| 64 | 4,143.0 · 435 | **4,340.4 · 302.6** | +4.8%，TTFT −30% |

相对 v0.34.0rc1 的基线读数（单流 111.2 tok/s、33.3 ms/step；比较基线 E1 双前缀 c=16 1115.5、可用 KV 10.26 GiB/die）：
单流 **+50.1%**、步长 **−27%**、双前缀 **+41.5%**、KV **+27.6%**；里程碑记录见[性能变更日志](docs/performance-changelog.md)，参数取舍见[架构与运行时](docs/architecture.md)。

## 快速开始

```bash
# 1) 取代码并生成本机配置（监听端口、API key；1214 模型级配置已默认加载）
git clone https://github.com/GitZhaoo/vllm-ascend-deepseek-v41-a3.git vllm-ascend-deepseek-v41-a3 && cd vllm-ascend-deepseek-v41-a3
cp config/dsv41.env.example config/dsv41.local.env && $EDITOR config/dsv41.local.env

# 2) 解包 v0.34.0rc1 rootfs（≈22 GB；按层校验 SHA-256，可续跑）
bash scripts/setup_rootfs.sh --rootfs "$PWD/rootfs034" --tag v0.34.0rc1-a3

# 3) 应用 v0.34 补丁序列 + 只读预检（verify 应报 6 个 gate 默认值为 1）
DSV41_ROOTFS="$PWD/rootfs034" bash scripts/apply_patches.sh apply
DSV41_ROOTFS="$PWD/rootfs034" bash scripts/apply_patches.sh verify
bash scripts/doctor.sh

# 4) 起服、验收、压测
bash scripts/serve.sh            # = make serve；默认部署 1214-W8A8（自动加载 config/dsv41-1214.env）
curl --noproxy '*' --fail http://127.0.0.1:8021/health
python3 tests/smoke_test.py && python3 scripts/bench_stream.py --prompt-repeat 13 --repeats 3
```

可选增强：DispatchV2 OPP 覆盖层：`bash scripts/build_dispatch_v2_fix.sh`（运行中即可做，约 40s，`serve.sh` 会自动接管
`state/opp-dispatch-v2-fix/`）。托管与停止：`bash scripts/watchdog.sh start`（生产推荐，= `make watchdog-start`）、
`STOP=1 bash scripts/serve.sh`（只停本部署 tag 的进程，= `make stop`）。

自研算子是**可选项**（安装前须先停服，`build_hc_post_a3_opt.sh` 会联合编译 `HcPre v8` 与 `HcPostAivFast`）：

```bash
STOP=1 bash scripts/serve.sh
bash scripts/build_hc_pre_a3_opt.sh  --install-rootfs "$PWD/rootfs034"   # 自动备份 .orig
bash scripts/build_hc_post_a3_opt.sh --install-rootfs "$PWD/rootfs034"   # 联合重编 .so
bash scripts/serve.sh
# 回退：--revert-hcpost-rootfs（只退 HcPost） / --revert-rootfs（退到原版 T1-C）
```

HDK 兼容库、OPP 覆盖层与完整回滚矩阵见[部署指南](docs/deployment.md)；1214 默认部署的模型级配置、
`libatb.so` / `libascend_hal.so` 环境补丁与 HCCL 展开模式见 [1214 部署方案](docs/deploy-1214.md)。

## 文档

| 文档 | 内容 |
|---|---|
| [deployment.md](docs/deployment.md) | 从零到可服务：rootfs、补丁、OPP、自研算子、HDK 兼容、回滚 |
| [deploy-1214.md](docs/deploy-1214.md) | 1214-W8A8 权重部署：模型级配置、环境补丁、HCCL 模式、启动/切换/回滚 |
| [offline-deployment.md](docs/offline-deployment.md) | 离线 / 旧 glibc 宿主的 docker 运行时（含 v0.34 镜像切法） |
| [architecture.md](docs/architecture.md) | 进程与端口拓扑、请求链路、prefix router、KV 池、显存布局 |
| [performance-changelog.md](docs/performance-changelog.md) | 每个版本 / 优化改了什么、拿到多少、如何复现 |
| [patches.md](docs/patches.md) | v0.34 补丁序列、gate 固化、自研 A3 算子与 OPP 覆盖层 |
| [troubleshooting.md](docs/troubleshooting.md) | 症状 → 原因 → 修复（启动 / 运行 / 显存 / 清理） |
| [api.md](docs/api.md) | OpenAI 兼容接口、SDK 示例、reasoning 字段、工具调用 |

## 后续优化方向

- **融合 `HcPre` 与后续 `RMSNorm`**：减少解码中的中间张量读写。
- **探索 INT8 序列并行通信**：仅对可直接消费量化输入的注意力路径传输 INT8 激活与量化尺度，其他路径保留原实现。
- **探索 DSpark 分片采样**：优先验证贪心解码路径，减少全词表 logits 的跨卡传输。

以上为候选方向，尚未实现或计入性能数据。

## 许可证与致谢

本仓库以 **Apache-2.0** 发布。补丁修改的文件来自 [vLLM](https://github.com/vllm-project/vllm) 与 [vLLM Ascend](https://github.com/vllm-project/vllm-ascend)
（均为 Apache-2.0）；`scripts/patches/vllm-ascend-v0.34/hc_pre_a3/` 与 `hc_post_a3/` 下的 AscendC 头文件由本项目编写、同样以 Apache-2.0 发布。
模型权重由 Eco-Tech 单独发布（模型卡片声明 MIT），本仓库不分发权重；完整声明见 [`NOTICE`](NOTICE)。

特别致谢以下社区开源项目在 Ascend 平台部署与优化上的参考与启发：

- [CJYLZS/vllm-ascend-deepseek-v41-a2](https://github.com/CJYLZS/vllm-ascend-deepseek-v41-a2)
- [deepseek-v4.1-flash (chiro2001/deepseek-v4.1-flash-ascend910B)](https://github.com/chiro2001/deepseek-v4.1-flash-ascend910B)

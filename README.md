# vllm-ascend-deepseek-v41-a3

**在单台 8×Ascend 910C（A3，16 die）上，用 vLLM Ascend `v0.34.0rc1` 原生部署 DeepSeek-V4.1-Flash-1214-W8A8
（默认；1017-W8A8 保留为回滚基线）的可复现部署仓库。** 仓库只做部署与**已验证**的优化增量：
启动 / 托管 / 诊断脚本、v0.34 补丁序列、自研 A3 AscendC 融合算子、外部 KV 池与 prefix router，
以及全部实测数据与复现命令。它不是 vLLM / vLLM Ascend 的 fork。

> **2 节点无量化（BF16）方案**：在 2 × (8×Ascend 910C A3, 16 die) = 32 die 上，以
> TP8 × DP4（每节点 local DP2）/ EP32 部署官方 FP8/FP4 checkpoint：由
> `scripts/bf16/compat/official_bf16.py` 在内存里流式解码到 BF16（不二次量化、零精度损失），
> 配官方 AOT graph（`NPUGRAPH_EX=1`）、plain BF16 MoE（`MOE_FUSED_MC2=1`）、每节点独立
> 512 GiB MemCache 池（5310/6310/8310）与无状态 `dp_router`（127.0.0.1:18125 → 127.0.0.1:18124）。
> 入口 `scripts/serve_bf16.sh`，详见[2 节点 BF16 部署方案](docs/deploy-2node-bf16.md)。

> **2026-12-17 Round-3 / Round-3.1（Capture-time Static Kernel + 0008 快加载）**：修复 A3 原生 rootfs 下 Static Kernel 的 5 处根因并切换为捕获期静态核编译（`npugraph_ex=0 + static_kernel=1 + super_kernel=0`），叠加 Warm/Cold Prefill FULL ACLGraph（≤2112）、F1 KV 融合、NPU Fast `greedy_argmax` 与 A3 加固版 `0008` 预装快照快加载（二次冷启 40.6 min → **6.4 min**，63 图捕获 2,127 s → **64 s**）；单流 2K 达 **178–181 tok/s（22.4–22.6 ms/step）**，双前缀并发 `c=64` 达 **4,701–4,772 tok/s**。同步合入 `vllm-ec` encoder 缓存解耦、`vllm-ascend#21566` Engram 分块注册及 V4.1 文本图像占位符转义补丁。

> **2026-12-14 稳定性修复（关闭 A3 多流 Engram 重叠）**：在保留 `DSV41_FUSED_MC2=3` 及全部优化的前提下，把 `DSV41_ENGRAM_OVERLAP` 默认值设为 `0`（对齐上游 `ascend_config.py` 在 A3 上的默认策略），消除 Layer 0 满核 `MegaMoE`（48/48 AIV + `SyncAll<true>()`）与 `_engram_prepare_stream` 上 TP=8 HCCL AIV `AllGather` 并发导致的跨流 AIV 核资源 AB-BA 死锁；完整定位与设备转储证据见 [2026-12-14 事故分析](docs/ops-incidents-2026-12-14.md)。

> **默认部署 1214-W8A8**：`scripts/serve.sh` 自动加载 `config/dsv41-1214.env`（权重、served name、容量、KV 池与环境补丁）；回滚 1017 用 `scripts/serve_1017.sh`，不改文件。详见[1214 部署方案](docs/deploy-1214.md)。

![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)
![Stack](https://img.shields.io/badge/vLLM_Ascend-v0.34.0rc1-orange.svg)

## 核心特性

- **原生 rootfs 运行时**：OCI 层解包到宿主目录，Python / CANN / `LD_LIBRARY_PATH` 全部指向镜像内部，与宿主完全隔离；离线或旧 glibc 宿主可切 `DSV41_RUNTIME=docker`。
- **DP2 × TP8 = EP16**：16 个 die 刚好用满；Model Runner V2、异步调度、`FULL_DECODE_ONLY` + 15 核心 6N Decode 桶 + 13 Warm/Cold Prefill FULL 桶（≤2112）、1M 上下文；DSpark `K=5` + 自适应验证 + NPU Fast `greedy_argmax`。
- **Capture-time Static Kernel + 0008 快加载**：启动捕获期锁步编译 35 Target + 28 DSpark 静态核并持久化本地预装快照（16-rank 全局共识校验 + 固定 `NUM_GPU_BLOCKS_OVERRIDE=25985`），规避运行期 Gloo 阻塞，二次重启 63 图捕获 **2,127 s → 64 s**。
- **MegaMoE 与自研 / 融合算子**：`enable_fused_mc2=3` + `enable_shared_expert_dp=true`；F1 Triton 单核融合 `kv_norm + partial RoPE + SWA scatter`；自研 A3 纯 AIV 算子 `HcPre v8` 与 `HcPostAivFast`（联合重编 `libcust_opmaster_rt2.0.so`，支持黑名单保护与一键回退）。
- **稳定性与协议加固**：Engram `aclrtHostRegisterV2` ≤5 GiB 分块注册（`#21566`，兼容新 HDK）、多模态 `encoder_cache_size` 解耦（`V41_ENCODER_CACHE_TOKENS=32768`）、V4.1 对话文本中字面图像占位符自动转义。
- **外部 KV 池 + prefix router**：AscendStoreConnector + MemCache（`host_shm`）把 prefix cache 扩到宿主内存；`cost` 策略按“未命中 token + 排队 prefill + KV 饱和”选 rank。
- **2 节点无量化（BF16）方案**：32 die 上 TP8 × DP4 / EP32 跑官方 FP8/FP4 checkpoint，
  由 `official_bf16` 流式解码为 BF16（不产生二次量化 checkpoint）；`NPUGRAPH_EX=1` +
  `MOE_FUSED_MC2=1` + 每节点独立 512 GiB MemCache `host_shm` 池 + 无状态 `dp_router`
  （同节点兄弟 DP 亲和、O(1) 多点长前缀指纹、有界 64 MiB 透明 `gzip` 解压）。

## 实测性能（v0.34.0rc1 + Round-3 / Round-3.1，默认部署 1214-W8A8；Round-5 可选算子为 opt-in）

默认部署 `DeepSeek-V4.1-Flash-1214`（W8A8-Ascend，139 safetensors / 727.2 GiB）在单台 8×Ascend 910C（A3，16 die）上的实测读数；
温度 0、流式输出，**不含首 token 等待**；每档 1 warmup + 3 发取中位（`temperature=0` 与基线逐字节一致）。

```bash
for r in 13 52 104 200; do python3 scripts/bench_stream.py --base-url http://127.0.0.1:8022 --prompt-repeat $r --max-tokens 256 --warmup 1 --repeats 3 --spec-k 5; done
python3 scripts/bench_dual.py --base-url http://127.0.0.1:8021 --prompt-repeat 11 --max-tokens 256 --concurrency 2,4,8,16,32,64 --repeats 5 --strict
```

**单流**（直连 DP rank `:8022`）：

| 输入 token | 单流 decode（tok/s） | TTFT | ms/step |
|---:|---:|---:|---:|
| ≈2.0K (r=13) | **178.20**（快加载复测 **180.60** / 峰 181.40） | **72.4 ms** | **22.62**（最低 22.38） |
| ≈8.2K (r=52) | **175.53** | **81.7 ms** | **22.59** |
| ≈16.4K (r=104) | **160.06** | **114.8 ms** | **22.60** |
| ≈32.9K (r=200) | **154.51** | **182.5 ms** | **22.57** |

冷启动 TTFT（`cached_tokens=0`，Cold Prefill FULL ACLGraph + Static Kernel）：**~512 tok = 87.2 ms**、**~1K tok = 118.7 ms**、**~2K tok = 189.2 ms**。

**双前缀并发**（router `:8021`，A/B = 2,058 / 2,018 token，5 轮中位 `--strict`）：

| 并发 | 整机聚合（tok/s） | 每请求 decode（tok/s） | TTFT 中位 |
|---:|---:|---:|---:|
| 2 | **320.5** | **169.8** | **86.0 ms** |
| 4 | **561.5** | **148.4** | **85.4 ms** |
| 8 | **1,046.3** | **140.3** | **112.2 ms** |
| 16 | **1,731.8** | **119.5** | **150.9 ms** |
| 32 | **2,965.7** | **104.1** | **234.8 ms** |
| 64 | **4,701.1**（快加载复测 **4,772.0**） | **84.9** | **381.2 ms** |

### 2026-12-29 Round-5 可选融合解码算子：`mhc_a3` (V7b BF16-Gate) + `qb8`（opt-in，`c=64` 达 5,005.6 tok/s）

> 从上游开源项目 [CJYLZS/vllm-ascend-deepseek-v41-a2](https://github.com/CJYLZS/vllm-ascend-deepseek-v41-a2) 移植并适配至 Ascend 910C（A3，`dav-2201`）W8A8 的两组**可选（opt-in）**融合解码算子（默认不改 `series.conf` 与默认配置，按需通过 `DSV41_OPT_MHC=1` / `DSV41_OPT_QB8=1` 开启）：`mhc_a3`（融合 `HcPost + HcPre + RmsNorm + Router Gate`，BF16 输出直供 MegaMoE，Dynamo `direct_register_custom_op` 接入 43L target + 3L MTP）与 `qb8`（融合 `Q_B` W8A8 + partial RoPE，`mode=6`，扩至 `M<=192` 覆盖全部 15 个 6N decode 桶）。16/16 rank 命中且通过 `M=6/24/192` 逐 bit 自检、0 fallback、0 Traceback，`temp=0` 语义指纹 `532ff64864919509` 逐字节一致，稳态 HBM `61,990 / 65,536 MB`。补丁与 AscendC 源码见 [`scripts/patches/optional/round5-a3-decode-kernels/`](scripts/patches/optional/round5-a3-decode-kernels/README.md)，完整记录见 [`docs/optimization-2026-12-29-a3-decode-kernels.md`](docs/optimization-2026-12-29-a3-decode-kernels.md)。

**单流**（`bench_stream.py`，直连 `:8022`，`max_tokens=256`，`spec-k=5`，3 发中位）：

| 输入 token | Round-3.1 默认（tok/s · TTFT · ms/step） | **Round-5 `mhc_a3 + qb8`（tok/s · TTFT · ms/step）** | 变化 |
|---:|:---:|:---|:---|
| ≈2.0K (r=13) | 178.20 · 72.4 ms · 22.62 | **182.85** (182.80–185.89) · **70.4 ms** · **22.16** | **+2.6%** · −0.46 ms/step |
| ≈8.2K (r=52) | 175.53 · 81.7 ms · 22.59 | **179.86** (179.81–180.15) · **84.2 ms** · **22.15** | **+2.5%** · −0.44 ms/step |
| ≈16.4K (r=104) | 160.06 · 114.8 ms · 22.60 | **161.96** (161.57–163.94) · **110.4 ms** · **22.23** | **+1.2%** · −0.37 ms/step |
| ≈32.9K (r=200) | 154.51 · 182.5 ms · 22.57 | **158.83** (154.30–160.87) · **177.3 ms** · **21.85** | **+2.8%** · −0.72 ms/step |
| 冷 ~512 (`cached=0`) | 87.2 ms | **81.5 ms**（min 80.2 ms） | **−6.5%** · −5.7 ms |

**双前缀并发**（`bench_dual.py`，router `:8021`，`prompt_repeat=11`，`max_tokens=256`，`repeats=5 --strict`）：

| 并发 | Round-3 终态（agg · TTFT） | Round-3.1 最佳 | **Round-5 `mhc_a3 + qb8`（agg · stream · TTFT）** | vs Round-3 |
|---:|---:|---:|---:|:---|
| 2 | 320.5 · 86.0 ms | 325.7 | **326.1 · 175.4 · 84.9 ms** | **+1.7%** |
| 4 | 561.5 · 85.4 ms | 567.8 | **591.2 · 156.4 · 73.1 ms** | **+5.3%** · TTFT −12.3 ms |
| 8 | 1,046.3 · 112.2 ms | 1,046.3 | **1,085.7 · 147.4 · 116.7 ms** | **+3.8%** |
| 16 | 1,731.8 · 150.9 ms | 1,771.2 | **1,871.5 · 129.2 · 161.5 ms** | **+8.1%**（+5.7% vs EXP-8b） |
| 32 | 2,965.7 · 234.8 ms | 2,987.5 | **3,178.4 · 111.0 · 231.8 ms** | **+7.2%**（+6.4% vs EXP-8b） |
| 64 | 4,701.1 · 381.2 ms | 4,772.0（`340.8 ms`） | **5,005.6 · 88.8 · 296.5 ms** | **+6.5%** · TTFT −84.7 ms（+4.9% vs R3.1） |

> 注：Round-5 为可选项，默认部署仍为 Round-3 / Round-3.1 配置；以上为其开启后的实测读数，开启方式见 [`README.md`](scripts/patches/optional/round5-a3-decode-kernels/README.md)。

### 2 节点无量化（BF16，2×16 die，TP8 × DP4 / EP32）

本机回环 `127.0.0.1:18125`（DP 路由）/ `:18124`（上游）实测，温度 0、流式输出；仅列回环数字：

| 场景 | 整机聚合 / 单流（tok/s） | 峰值（tok/s） | TTFT 中位 |
|---:|---:|---:|---:|
| `single`（单流） | **120.2** | **128.5** | **232.7 ms** |
| `dual c32` | **2,339.7** | **2,387.0** | **464.9 ms** |
| `dual c64` | **3,909.5** | **4,084.3**（直连峰值 4,319.9） | **593.7 ms** |

`dual c64` pinned 复测 TTFT **442.8–455.5 ms，64/64 请求 <500 ms**。长上下文（本机回环）：
128K cold **10.03 s** / HBM warm **0.32 s** / 跨 DP 同节点 MemCache DRAM 命中 **0.44 s**
（搬运 130,944 tokens）；256K cold **21.51 s** / HBM warm **0.59 s**；1M（983,040 tokens）
**133.41 s** 通过。完整表格、工程验证记录与回滚见[2 节点 BF16 部署方案](docs/deploy-2node-bf16.md)。

## 快速开始

```bash
# 1) 取代码并生成本机配置（监听端口、API key；1214 模型级配置已默认加载）
git clone https://github.com/GitZhaoo/vllm-ascend-deepseek-v41-a3.git vllm-ascend-deepseek-v41-a3 && cd vllm-ascend-deepseek-v41-a3
cp config/dsv41.env.example config/dsv41.local.env && $EDITOR config/dsv41.local.env

# 2) 解包 v0.34.0rc1 rootfs（≈22 GB；按层校验 SHA-256，可续跑）
bash scripts/setup_rootfs.sh --rootfs "$PWD/rootfs034" --tag v0.34.0rc1-a3

# 3) 应用 v0.34 补丁序列（含 vllm / vllm-ascend / torch_npu 与 makeself 权限）+ 只读预检
DSV41_ROOTFS="$PWD/rootfs034" bash scripts/apply_patches.sh apply
DSV41_ROOTFS="$PWD/rootfs034" bash scripts/apply_patches.sh verify
bash scripts/doctor.sh

# 4) 起服、验收、压测（首次 static_kernel 冷编约 40 min，后续 0008 快加载约 6.4 min）
bash scripts/serve.sh            # = make serve；默认部署 1214-W8A8（自动加载 config/dsv41-1214.env）
curl --noproxy '*' --fail http://127.0.0.1:8021/health
python3 tests/smoke_test.py && python3 scripts/bench_stream.py --prompt-repeat 13 --repeats 3
```

2 节点无量化（BF16，32 die）时（先在 `config/dsv41.local.env` 配好两个管理地址、
权重目录、`DSV41_API_KEY` 与 peer SSH 占位）：

```bash
bash scripts/bf16/check.sh                       # 双节点 dry-run + KV 池预检
bash scripts/bf16/start.sh --confirmed-bf16      # leader + peer 事务启动
bash scripts/bf16/router/start.sh                # 127.0.0.1:18125 → 127.0.0.1:18124
curl --noproxy '*' -fs http://127.0.0.1:18125/router/health
```

可选增强：DispatchV2 OPP 覆盖层：`bash scripts/build_dispatch_v2_fix.sh`（运行中即可做，约 40s，`serve.sh` 会自动接管
`state/opp-dispatch-v2-fix/`）；Round-4 可选小幅优化（eager 单流 QKV + TTFT CPU 快路径子集）见
[`scripts/patches/optional/round4-eager-ttft/`](scripts/patches/optional/round4-eager-ttft/README.md)；
Round-5 可选融合解码算子（`mhc_a3` V7b BF16-Gate + `qb8`，opt-in，`c=64` 实测 **5,005.6 tok/s**、单流 2K **182.85 tok/s**）见
[`scripts/patches/optional/round5-a3-decode-kernels/`](scripts/patches/optional/round5-a3-decode-kernels/README.md)。
托管与停止：`bash scripts/watchdog.sh start`（生产推荐，= `make watchdog-start`）、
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
| [deploy-2node-bf16.md](docs/deploy-2node-bf16.md) | 2 节点无量化（BF16）：TP8×DP4/EP32、官方 FP8/FP4 流式解码、512 GiB/node KV 池、dp_router、实测与回滚 |
| [offline-deployment.md](docs/offline-deployment.md) | 离线 / 旧 glibc 宿主的 docker 运行时（含 v0.34 镜像切法） |
| [architecture.md](docs/architecture.md) | 进程与端口拓扑、请求链路、prefix router、KV 池、显存布局 |
| [performance-changelog.md](docs/performance-changelog.md) | 每个版本 / 优化改了什么、拿到多少、如何复现 |
| [optimization-2026-12-29-a3-decode-kernels.md](docs/optimization-2026-12-29-a3-decode-kernels.md) | Round-5 可选融合解码算子 `mhc_a3` (V7b BF16-Gate) + `qb8` 设计与实测 |
| [patches.md](docs/patches.md) | v0.34 补丁序列、gate 固化、自研 A3 算子与 OPP 覆盖层 |
| [troubleshooting.md](docs/troubleshooting.md) | 症状 → 原因 → 修复（启动 / 运行 / 显存 / 清理） |
| [api.md](docs/api.md) | OpenAI 兼容接口、SDK 示例、reasoning 字段、工具调用 |

## 后续优化方向

- **融合 `HcPre` 与后续 `RMSNorm`**：已在可选 Round-5 `mhc_a3`（V7b BF16-Gate，融合 `HcPost + HcPre + RmsNorm + Router Gate`）中实现并验证，详见[`docs/optimization-2026-12-29-a3-decode-kernels.md`](docs/optimization-2026-12-29-a3-decode-kernels.md)（默认 opt-in）。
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

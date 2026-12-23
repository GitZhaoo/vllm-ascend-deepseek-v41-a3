# DeepSeek-V4.1-Flash-1214 部署（权重 = ModelScope 的 W8A8-Ascend 量化包）

本页是 `DeepSeek-V4.1-Flash-1214`（W8A8 量化包）的部署方案，也是本仓库的**默认部署**：在单台
**8×Ascend 910C（A3，16 die）** 节点上，沿用与 1017 完全相同的 `v0.34.0rc1`
运行时栈、端口、API key 与 KV 池配置，只替换权重与模型级配置。`scripts/serve.sh` 会自动加载
`config/dsv41-1214.env`；1017-W8A8 保留为回滚基线（`scripts/serve_1017.sh`）。

设计前提：

- **换模型不改部署形态**：端口、API key、拓扑、批次全部来自 `config/dsv41.local.env`
  （与同一节点上的 1017 部署同一套）。1214 只提供 `config/dsv41-1214.env` 里的
  模型级差异，启动入口 `scripts/serve_1214.sh` 复用既有的 `scripts/serve.sh`。
- **所有部署文件都在本仓库内**：配置、脚本、文档、日志、pid 都落在仓库内或宿主标准位置，
  节点上不留 rootfs 副本、不依赖 `/etc` 标记文件。
- **运行时树就是仓库里的 `rootfs034`**（vLLM Ascend v0.34.0rc1-a3，已通过 `scripts/apply_patches.sh apply`
  应用完整 `vllm-ascend` / `vllm` / `torch-npu` 补丁序列），与 1017 共用同一棵树，只读使用。

## 1. 部署文件清单

| 文件 | 作用 |
|---|---|
| `config/dsv41.local.env` | **端口 / API key / 拓扑 / 批次**（与 1017 共用，未改动） |
| `config/dsv41-1214.env` | 本模型的：权重路径、served name、量化方式、容量、KV 池开关、环境补丁、HCCL 模式 |
| `config/dsv41-1214.env` 尾部 | Round-2 / Round-3 / Round-3.1 生产开关：Warm/Cold Prefill FULL ACLGraph（≤2112）、F1 KV 融合、Fast `greedy_argmax`、Capture-time Static Kernel（`npugraph_ex=0 + static_kernel=1 + super_kernel=0`）、15 核 Decode 桶、`V41_ENCODER_CACHE_TOKENS=32768`、`NUM_GPU_BLOCKS_OVERRIDE=25985` 与 `0008` 快加载 |
| `scripts/serve_1214.sh` | 显式入口：导出 `config/dsv41-1214.env` → `exec scripts/serve.sh`（`serve.sh` 默认已加载同一份配置） |
| `scripts/serve_1017.sh` | 回滚入口：导出 1017 模型级覆盖并关闭 1214 默认 env 文件 → `exec scripts/serve.sh` |
| `scripts/serve.sh` | 既有 v0.34.0rc1 启动栈（T1-C / T2 / P1 默认值 + 全量参数组装） |
| `rootfs034/` | 运行时树（只读，与 1017 共用） |
| `logs/` | 运行日志（`serve_dsv41w8a8rc2-<时间>.log`、`router.log`、`watchdog.log`） |
| `/tmp/dsv41_*.pid` | pid 文件（与 1017 同位置；两个实例不会同时在同一台机上跑） |

模型参数（`config/dsv41-1214.env`）：

| 项 | 值 |
|---|---|
| 权重 | `DeepSeek-V4.1-Flash-1214-W8A8-Ascend`（139 个 `quant_model_weights-*.safetensors` / ≈727.2 GiB；目录名带量化后缀，服务对外名字不带） |
| 服务对外名 | `DeepSeek-V4.1-Flash-1214` |
| 量化方式 | `DSV41_QUANTIZATION=ascend` |
| 拓扑 | DP2 × TP8，EP16，DSpark K=5，MegaMoE 共享专家融合（日志确认 `QuantType.W8A8`） |
| 容量 | `max_model_len=1048576`，`max_num_batched_tokens=16384`，`max_num_seqs=32` |
| 入口 | router `:8021` → supervisor `:8020` → rank `:8022/:8023`（与 1017 同一套） |
| 鉴权 | `DSV41_API_KEY`（`config/dsv41.local.env`，与 1017 同一个 key） |
| KV 池 | `DSV41_KV_POOL=1`（与 1017 一致：16 rank × 32 GiB = 512 GiB，端口 5100/6100/8100） |

## 2. 权重准备

权重发布页：ModelScope `Eco-Tech/DeepSeek-V4.1-Flash-1214-W8A8-Ascend`
（W8A8 量化包，139 个 `quant_model_weights-*.safetensors`，约 727 GiB）。

```bash
pip install modelscope
modelscope download --model Eco-Tech/DeepSeek-V4.1-Flash-1214-W8A8-Ascend \
  --local_dir models/DeepSeek-V4.1-Flash-1214-W8A8-Ascend
```

把 `config/dsv41-1214.env` 的 `DSV41_MODEL` 指到该目录（默认 `/models/DeepSeek-V4.1-Flash-1214-W8A8-Ascend`）。
校验建议：对 manifest 逐条比对 139 个 safetensors 的字节数（0 mismatch）。全量
`sha256sum -c SHA256SUMS.txt` 需读盘 780 GB（约 40 min），会与 mmap 加载抢 IO，非必需。

- 权重目录一旦确定不要改：编译缓存与模型路径相关，改路径等于一次全量冷启动。
- 优先放在本地 NVMe；NFS 只适合只读挂载与多机复用。

## 3. 环境补丁（已全部落在 `config/dsv41-1214.env`）

### 3.1 `OSError: libatb.so: cannot open shared object file`（EngineCore 起不来）

`torch_npu/op_plugin/atb` 会 `dlopen(libop_plugin_atb.so)`，其 NEEDED 的 `libatb.so`
只在镜像内 NNAL 树里，而 `scripts/serve.sh` 构造的 `LD_LIBRARY_PATH` 不含它：

```bash
ATB_HOME_PATH="$DSV41_ROOTFS/usr/local/Ascend/nnal/atb/latest/atb/cxx_abi_1"
ASDSIP_HOME_PATH="$DSV41_ROOTFS/usr/local/Ascend/nnal/asdsip/latest/"
```

### 3.2 `ImportError: libascend_hal.so: cannot open ...`

镜像的 `driver/lib64` 是空壳（native 用宿主驱动），而 `serve.sh` 指的是
`<rootfs>/usr/local/Ascend/driver/lib64/...`。修法是**不在 rootfs 里做软链**
（避免改动共享的 rootfs 树），直接把宿主驱动目录追加进 `LD_LIBRARY_PATH`：

```bash
LD_LIBRARY_PATH="$ATB_HOME_PATH/lib:$ATB_HOME_PATH/examples:$ASDSIP_HOME_PATH/lib:/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver"
```

## 4. HCCL 集合通信展开模式

`config/dsv41-1214.env` 显式写死 `DSV41_HCCL_OP_EXPANSION_MODE=AIV`（与 1017 生产一致），
`scripts/serve_1214.sh` 直接导出给 `serve.sh`（后者 export 为 `HCCL_OP_EXPANSION_MODE`）。
在 8×Ascend 910C（A3，16 die）上 1017 基线即跑 AIV，16-rank allgather 探针可通过。

注意：部分较旧的 HDK（25.5.x）上 AIV 会把 16-rank 集合通信下沉为 AICPU 内核下发
（`RunAicpuRpcSrvLaunchV2_allgather` / `libccl_kernel.so`），直接以 `aicpu exception` 失败，
随后 engine 初始化挂在 `determine_available_memory`。如在该类驱动上部署，命令行覆盖回 HOST：

```bash
DSV41_HCCL_OP_EXPANSION_MODE=HOST bash scripts/serve_1214.sh
```

## 5. 启动、停止与验收

```bash
# 起（生产用后台；`bash scripts/serve.sh` 默认就是 1214，等价）
setsid nohup bash -c "bash scripts/serve_1214.sh" > logs/boot-1214w8a8.out 2>&1 < /dev/null &

# 停 / 状态 / 健康
STOP=1   bash scripts/serve_1214.sh
STATUS=1 bash scripts/serve_1214.sh
curl --noproxy '*' http://127.0.0.1:8021/health

# 冒烟 / 压测
python3 tests/smoke_test.py --model DeepSeek-V4.1-Flash-1214 --api-key "$DSV41_API_KEY"
python3 scripts/bench_stream.py --base-url http://127.0.0.1:8022 --prompt-repeat 13 --max-tokens 256 --warmup 1 --repeats 3 --spec-k 5
python3 scripts/bench_dual.py --base-url http://127.0.0.1:8021 --prompt-repeat 11 --max-tokens 256 --concurrency 2,8 --repeats 5 --strict
```

验收判定：

- `/health` = 200；`/v1/models` 列出 `DeepSeek-V4.1-Flash-1214`，`max_model_len=1048576`；
- `/v1/chat/completions` 返回 200，`reasoning` 与 `content` 均有内容（`tests/smoke_test.py` 打印 `[PASS]`）；
- 启动日志确认 `QuantType.W8A8` 与期望拓扑（DP2 × TP8 / EP16）。

首次开启 Capture-time Static Kernel 冷编译 63 张图约 **35–40 分钟**（并在本地 `DSV41_STATIC_KERNEL_WORKDIR` 生成约 136 MiB 的 `0008` 预装快照）；快照就绪后二次冷启仅需约 **6.4 分钟**（63 图捕获 **2,127 s → 64 s**）。若目标 rootfs 未安装 Static Kernel 补丁，`scripts/serve.sh` 预检守卫会自动安全回退 `DSV41_STATIC_KERNEL=0`。
日志：`logs/serve_dsv41w8a8rc2-<时间>.log`。

托管（可选）：

```bash
bash scripts/watchdog.sh start
# 注意：它的 pid 探测按 cmdline 子串匹配，同机若有别的 *watchdog* 进程会误判“已在运行”，
# 可改为后台起后手写 pid 文件：
#   setsid nohup bash -c 'set -a; . config/dsv41-1214.env; \
#     echo $$ > /tmp/dsv41_watchdog.pid; exec bash scripts/watchdog.sh run' &
```

## 6. 切换到 1214 / 回滚到 1017

因为端口 / key / KV 池端口与 1017 **完全一致**，同一台机上只能有一个实例。切换步骤：

```bash
# 1) 先停掉当前实例（1017 或 1214），并确认它独占的 16 die 已让出
STOP=1 bash scripts/serve.sh
npu-smi info | grep -E '[0-9]+/ 65536'          # 等到 ~3.2 GB/die

# 2) 直接跑 1214（不需要改任何文件）
setsid nohup bash -c "bash scripts/serve_1214.sh" > logs/boot-1214w8a8.out 2>&1 < /dev/null &

# 3) 按 §5 验收
```

回滚到 1017 时做同样两步：`STOP=1 bash scripts/serve_1214.sh` 停 1214，
再 `bash scripts/serve_1017.sh` 起 1017（同一份 `config/dsv41.local.env`，不需要改文件）。

> 若一台机要同时跑两个模型，必须派生端口族（router / supervisor / rank / KV events / KV 池
> meta-store-metrics）并把 `DSV41_PID_DIR`、`LOG_DIR` 分开——那是另一个部署形态，本页不覆盖。

## 7. 注意事项

1. 外部 KV 池配置为 `DSV41_KV_POOL=1`，**需冷启动生效**；起服前可先过
   `bash scripts/kvpool.sh check-capacity`（512 GiB / 上限 603.1 GiB）。
2. 切换前确认 16 个 rank 的 KV 池 MetaService 与 stale shm 段已清理，避免新实例
   复用旧的 `/dev/shm/memfabric_hybrid_*` 段。
3. 未做精度回归与视觉输入测试（上游 W8A8 包本身也只做包完整性校验）。
4. 权重、rootfs、端口与 key 都在 `config/dsv41.local.env` / `config/dsv41-1214.env`；
   不要把本机路径、主机名或 API key 写进仓库文件。

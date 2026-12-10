# 架构与运行时

本页描述单机 **8×Ascend 910C（A3，16 die）** 上的进程拓扑、请求链路、路由与缓存层次，
以及显存预算。部署步骤见[部署指南](deployment.md)，性能数据见[性能变更日志](performance-changelog.md)。

## 1. 总体拓扑

生产默认使用 external LB + prefix router（`DSV41_LB_MODE=external`）：

```
                        ┌────────────────────────────────────┐
 OpenAI 兼容客户端 ─────▶│ prefix_router.py  (0.0.0.0:8021)   │
 (HTTP / SSE)           │ cost 策略：前缀亲和 + KV 饱和规避    │
                        └──────┬──────────────────┬─────────┘
                               │                  │
                  ┌────────────▼──┐        ┌──────▼─────────┐
                  │ APIServer DP0 │        │ APIServer DP1  │
                  │ 0.0.0.0:8022  │        │ 0.0.0.0:8023   │
                  └──────┬────────┘        └──────┬─────────┘
                         │ KV 事件                 │ KV 事件
                    tcp://*:5557             tcp://*:5558
                         │                         │
                  ┌──────▼────────┐        ┌──────▼─────────┐
                  │ EngineCore DP0│        │ EngineCore DP1 │
                  │ TP8 / EP16    │        │ TP8 / EP16     │
                  └──────┬────────┘        └──────┬─────────┘
                         └─────── 16 × Ascend 910C die ───────┘
```

- **DP2 × TP8 = 16 die**（8 张 910C，每张 2 die）刚好用满；`--enable-expert-parallel`
  让 384 个 routed experts 分布在整个 EP16 组上。
- `DPSupervisor :8020` 只聚合两个子 rank 的 `/health`，不参与推理。
- `DSV41_LB_MODE=internal` 时回退到单端口 8021 + vLLM 内置 DP 负载均衡；
  两种模式共用同一套 rootfs、补丁与启动参数，只改变 DP 的端口布局。
- 所有 NPU worker 的进程名以 `VLLM::` 开头，这是清理脚本的可靠匹配依据
  （`pgrep -f` 会误匹配 shell 自身命令行，不能用于杀进程）。

## 2. 运行时：裸 rootfs（native）与 docker

native（默认，`DSV41_RUNTIME=native`）把镜像 OCI 层直接解包到宿主目录，然后：

1. `PYTHONHOME` / `PYTHONPATH` / `LD_LIBRARY_PATH` / `ASCEND_HOME_PATH` 指向 rootfs 内部；
2. 宿主 NPU 驱动设备节点直连，不映射、不隔离设备；
3. 与宿主的 Python / vLLM / CANN 完全隔离，不影响同机其它模型。

| 变量 | 取值 | 说明 |
|---:|---:|---:|
| `PYTHONHOME` | `$ROOTFS/usr/local/python3.12*`（自动探测） | 避免用到宿主 Python 标准库 |
| `PYTHONPATH` | CANN python/site-packages + vllm-ascend + vllm | 顺序不能反 |
| `ASCEND_HOME_PATH` | `$ROOTFS/usr/local/Ascend/cann-*` | **必须用具体版本目录**，指向 `ascend-toolkit/latest` 符号链接会让驱动的主机路径检查失败 |
| `LD_LIBRARY_PATH` | CANN lib64 / opskernel / nnengine / driver lib64（+ 可选 HCCL 兼容库前置） | 缺一不可 |
| `LD_PRELOAD` | `libjemalloc.so.2` | 可选，降低长 decode 的分配器抖动 |

离线或宿主 glibc 过旧时切 `DSV41_RUNTIME=docker`：服务跑在由本机镜像创建的长驻容器里
（`--net=host --ipc=host --pid=host`），控制面脚本（watchdog / kill_vllm / doctor）仍在宿主执行；
共享 PID 命名空间后它们能直接看到容器内进程。详见[离线部署指南](offline-deployment.md)。

## 3. 请求链路

1. 客户端 POST `/v1/chat/completions` 到 router `:8021`；
2. router 调一次 `/tokenize` 拿 prompt token，按 128-token 计算前缀指纹链；
3. router 用两个 rank 的 KV `BlockStored` 事件求“从第一个 block 起连续命中的最长长度”，
   再按第 4 节的 cost 打分选 rank；
4. 请求转发到该 rank 的独立 ApiServer（`:8022` / `:8023`）；
5. ApiServer 做 reasoning parser / tool parser；
6. 调度器按 prefix cache 命中与 KV block 分配决定 batch；
7. EngineCore 执行 `execute_model`，通过 HCCL 在 TP / EP 组内通信；
8. DSpark draft 模型先产 `K=5` 个候选 token，target 模型一次前向验证；
9. 采样后流式返回 SSE chunk，经 router 原样透传；`reasoning_content` 与 `content` 分离。

decode 阶段命中 `FULL_DECODE_ONLY` ACL 图，prefill 走 eager / 编译混合路径。
图桶按 `num_reqs × (1 + K)` 设计，`K=5` 时以 6 为步长：

```
1,2,4,6,8,12,16,18,24,30,32,40,48,54,56,64,72,78,80,88,96,102,104,112,
120,126,128,136,144,150,152,160,168,174,176,184,192          # 37 个桶
```

缺 `6N` 桶时 draft 步会退回 eager，推测解码收益大幅缩水。

## 4. prefix router：为什么按 token 打分

DP2 下两个 EngineCore 的 KV cache 互相独立，同一段前缀落到不同 rank 就只能各自重新 prefill。
router 维护每条 token 指纹链（`digest_i = BLAKE2b(digest_{i-1} || tokens[i*128:(i+1)*128])`）
并把 `BlockStored` / `BlockRemoved` 事件按引用计数去重（同一 block 会被 12 个 KV cache group
各发一次事件），然后对每个健康 rank 算一个**单位是 token** 的分数，取最低者：

```
score(rank) = 该 rank 上未命中的 prompt token
            + PREFILL_WEIGHT × 该 rank 已派发、尚未产出首字节的 prefill token
            + SAT_PENALTY    （KV 使用率 ≥ KV_HIGH，或 num_requests_waiting > 0）
```

| env | 默认 | 作用 |
|---:|---:|---:|
| `DSV41_ROUTER_POLICY` | `cost` | `legacy` 可回退到“最长前缀 + 请求数 skew” |
| `DSV41_ROUTER_KV_HIGH` | `0.90` | KV 使用率 ≥ 此值视为饱和 |
| `DSV41_ROUTER_SAT_PENALTY` | `32768` | 饱和 / 排队 rank 的罚分（token） |
| `DSV41_ROUTER_PREFILL_WEIGHT` | `0.5` | 已排队 prefill token 的权重 |
| `DSV41_ROUTER_LOAD_INTERVAL` | `2` | 抓取 `/metrics` 的间隔（秒），0 关闭 |
| `DSV41_ROUTER_MAX_SKEW` | `8` | 仅 `legacy` 使用的 active 差上限 |

为什么不能只按请求数均衡：真实长上下文负载中，一个 rank 的 KV 会先被打满（实测 rank0 长期
86–87%、p90 约 97%，rank1 只有 46–58%，而两边 active 请求数只差 1–2 个），此时按请求数的策略
看不到失衡。`/router/stats` 暴露 `policy` / `inflight_tokens` / `pending_prefill` / `kv_usage` /
`waiting` / `spills` / `sat_avoid`，是调这三个参数的唯一依据。

`/health` 只有在**两个 rank 都健康**时才返回 200；单 rank 未就绪返回 503。
只重启路由器（不动 vLLM，约 1 秒中断）：`ROUTER_RESTART=1 bash scripts/serve.sh`。

## 5. 外部 KV 池（MemCache / `host_shm`）

prefix cache 只活在 die 的 HBM 里，容量有限。外部池把它扩到宿主内存：

```
client → prefix_router:8021 ─┬─→ rank0 API :8022 ─ DP0/TP8 ─┐
                             └─→ rank1 API :8023 ─ DP1/TP8 ─┤
                                                            ├─ host_shm 注册的 DRAM
              MetaService :5100 / :6100 / :8100 ←──────────┘  (默认 2 GB/rank)
              (memcache_hybrid，纯 CPU，不占 HBM)
```

`serve.sh` 在启动 vLLM 前调 `bash scripts/kvpool.sh ensure`：校验宿主内存预算与源码树的
**MRV2 抢占恢复**是否就位 → 写 `state/kvpool/mmc-*.conf` → 启动或复用 MetaService。
引擎侧拿到 `MMC_LOCAL_CONFIG_PATH` 与
`--kv-transfer-config '{"kv_connector":"AscendStoreConnector","kv_role":"kv_both","kv_connector_extra_config":{"backend":"memcache"}}'`。

| env | 默认 | 说明 |
|---:|---:|---:|
| `DSV41_KV_POOL` | `1`（`serve.sh`） | 0 = 完全回滚到无池行为 |
| `DSV41_KV_DRAM_GB` | `2` | **每 rank** 注册的宿主内存；生产用 32 → 32 GB × 16 = 512 GiB |
| `DSV41_KV_PROTOCOL` | `host_shm` | 本镜像唯一验证可用的传输 |
| `DSV41_KVPOOL_MAX_MEM_PCT` / `MIN_FREE_GIB` | `25` / `64` | 预检上限：池 ≤ MemTotal 25%，且保留 64 GiB |
| `DSV41_KV_WORLD_SIZE` | `256` | memcache_hybrid local service 世界大小 |

两个必须保住的硬约束：

1. **传输只用 `host_shm`**：`host_rdma` 依赖的 `libmf_hybm_accoffload.so` 在镜像里是 0 字节，
   加载即失败；`device_rdma` 单 rank 能过、多 rank 会 segvault。
2. **正确性闸门**：`kvpool.sh` 会检查源码树是否含 MRV2 抢占恢复（`_preempted_req_ids.discard(...)`）。
   缺它时抢占后池 key 可能关联到错误的 block，命中池就会读到别人的 KV 且日志不报错。
   v0.34.0rc1 源码树已包含，闸门默认通过；`DSV41_KV_ALLOW_UNFIXED_TREE=1` 是“明知带病跑”，不要用。

池容量不足或端口冲突时 `kvpool.sh ensure` 直接失败并**中止起服**（不会等到模型加载完才炸）。
上调容量前先跑 `bash scripts/kvpool.sh check-capacity`（= `make kvpool-check`）。

## 6. 显存布局（实测，单 die）

| 项 | 8192 批次 | 16384 批次（生产） | `GPU_MEM_UTIL=0.93` |
|---:|---:|---:|---:|
| 权重 | ≈38.3 GiB | ≈38.7 GiB | ≈38.7 GiB |
| 峰值激活 | ≈4.1 GiB | ≈8.2 GiB | ≈8.2 GiB |
| 非 torch（CAMN / HCCL / 图等） | ≈3.1 GiB | ≈1.5 GiB + 图 0.7 GiB | 同左 |
| 可用 KV cache（1M 上限） | ≈9.7 GiB | ≈11.25 GiB | **≈13.09 GiB** |
| KV token 容量 / DP rank | ≈2.09M | 1,268,538 | 更大 |
| 整机热 KV | — | 180.0 GiB | **209.4 GiB** |

`0.93` 是把“跑完全套 2K/8K/16K/32K 单流 + 冷启 16K + 两轮 c=2..64 `--strict` 后，
`npu-smi` 物理占用仍留 ≥1.5 GiB”这条安全线校准出来的：实测最忙 die 峰值
63,671 / 65,536 MB（余 1.82 GiB）；再抬到 `0.94` 会跌破安全线，因此锁定 `0.93`。

32768 批次需要约 16.4 GiB 激活，在 1M 上下文下放不进预算；若坚持 1M 上下文，
**不要开 32768**。改 `--max-model-len` / `--max-num-seqs` / `--max-num-batched-tokens`
都会改变 KV 与图内存，日志里的 `Free memory on device` 行会给出可选 `--kv-cache-memory` 建议值。

## 7. 端口、PID 与日志

| 项 | 默认值 | 覆盖变量 |
|---:|---:|---:|
| 客户端 / router 端口 | 8021 | `DSV41_PORT` |
| DP supervisor 端口 | 8020 | `DSV41_DP_SUPERVISOR_PORT` |
| rank0 / rank1 API 端口 | 8022 / 8023 | `DSV41_DP_BASE_PORT` |
| KV 事件 ZMQ 端口 | 5557 / 5558 | `DSV41_KV_EVENTS_BASE_PORT` |
| KV 池 MetaService | 5100 / 6100 / 8100 | `DSV41_KV_META_PORT` / `_STORE_PORT` / `_METRICS_PORT` |
| ApiServer 鉴权 | `--api-key` | `DSV41_API_KEY` |
| 服务 / router / watchdog PID | `/tmp/dsv41_{serve,router,watchdog}.pid` | `DSV41_{SERVE,ROUTER,WATCHDOG}_PID_FILE` |
| 服务日志 / router 日志 / watchdog 日志 | `logs/serve_<ts>.log` / `logs/router.log` / `logs/watchdog.log` | `DSV41_RESULTS` / `DSV41_LOG_DIR` |

PID 文件缺失时脚本会扫描 `/proc/*/cmdline`：external 模式匹配
`--data-parallel-multi-port-external-lb` 的 supervisor，internal 模式匹配
`vllm.entrypoints.cli.main ... --port <PORT>`；router 按 `prefix_router.py` 匹配。

## 8. 启动阶段

| 阶段 | 典型耗时 | 日志标志 |
|---:|---:|---:|
| Python / CAMN 初始化 | 数秒 | `Available plugins for group vllm.platform_plugins` |
| 权重加载（142 shard） | ≈4–5 min | `Loading safetensors checkpoint shards` |
| 引擎初始化（KV cache / warmup） | ≈70 s | `init engine (profile, create kv cache, warmup model) took ...` |
| ACL graph 捕获 | 数十秒 | `ACL graph replay is active for the V2 target model` |
| HTTP 就绪 | — | `Application startup complete.` + `/health` 200 |

冷启总时长约 6 分钟；有编译缓存时略快，但权重加载仍是主要开销（v0.34 的 `--load-format bigtensorloader` 会把 per-rank 后处理的设备权重快照一次，
后续重启走 mmap + 批量 H2D 还原，上游 release note 给出 **2×–7.7×** 的 `load_model` 提速，
代价是首次多写一份快照）。

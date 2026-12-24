# 2 节点无量化（BF16）部署方案（TP8 × DP4 / EP32）

本页描述在 **2 × (8×Ascend 910C A3, 16 die) = 32 die** 上部署
`DeepSeek-V4.1-Flash-1214` 官方 FP8/FP4 权重的无量化 BF16 方案：权重由
`scripts/bf16/compat/official_bf16.py` 在内存里按 rank 过滤后流式解码到 BF16，
**不产生二次量化 checkpoint，也不向 vLLM 传任何量化旗标**。

与单机 1214-W8A8 方案的关系：

- **同一套 v0.34.0rc1 运行时栈与补丁序列**（`rootfs034/` + `scripts/apply_patches.sh apply`）；
- **独立入口与配置**：`scripts/serve_bf16.sh` + `scripts/bf16/` +
  `config/dsv41-bf16-2node.env`，不覆盖/不修改 W8A8 默认部署的任何文件语义；
- **独立端口族**：每节点 vLLM 单入口 18124、DP RPC 18126，DP 路由 18125；
  每节点独立 MemCache KV 池 `5310/6310/8310`，不与 W8A8 的 8021/8020/8022-8023/
  5100/6100/8100 冲突；
- **零本机硬编码**：地址、权重目录、API key、SSH 占位全部走环境变量 /
  gitignored 的 `config/dsv41.local.env`。

## 1. 硬件、拓扑与端口

| 项 | 值 |
|---|---|
| 节点 | 2 台，每台 8×Ascend 910C（A3，16 die）→ 合计 32 die |
| 并行 | `TP8 × DP4`，其中每节点 local DP = 2（`--data-parallel-size-local 2`），`EP32` |
| 角色 | 第 0 节点 `leader`；第 1 节点 `headless`（`--headless --data-parallel-start-rank 2`） |
| 权重 | `<models>/DeepSeek-V4.1-Flash-1214`（官方 FP8 dense / FP4 expert / FP8 E8M0 Engram checkpoint） |
| 服务对外名 | `DeepSeek-V4.1-Flash-1214`（`DSV41_SERVED_NAME`） |
| 量化 | **无**：`--dtype bfloat16`、`DSV41_LOAD_FORMAT=safetensors`、不传量化旗标 |
| 容量 | `max_model_len=1048576`、`max_num_batched_tokens=16384`、`max_num_seqs=32`、`gpu_memory_utilization=0.93` |
| 投机 | DSpark `K=5`（`num_speculative_tokens=5`、`method=dspark`），15 个 6N 桶 |
| 图 | `FULL_DECODE_ONLY`，`DSV41_NPUGRAPH_EX=1`（AOT graph），静态核关闭 |
| MoE / HCCL | `DSV41_MOE_FUSED_MC2=1`（plain fused BF16）；拒绝 `2/3` 与 `FlashComm1`；`DSV41_HCCL_BUFFSIZE=512` |
| 前端 | 每节点 `--api-server-count 4`、`--renderer-num-workers 4`；`TOKENIZERS_PARALLELISM=false`；`--reasoning-parser deepseek_v41 --tool-call-parser deepseek_v41 --enable-auto-tool-choice` |
| 自适应 idle wave | `DSV41_TRIAL_IDLE_MS=30`、`DSV41_TRIAL_IDLE_GAP_MS=8` |
| 外部 KV 池 | 每节点独立 MemCache `host_shm`：`32 GiB/rank × 16 rank = 512 GiB/node`，`kv_role=kv_both`，`load_async=false`，端口 `5310/6310/8310` |
| 服务端口 | 每节点 vLLM 单入口 `127.0.0.1:18124`、DP RPC `18126`；DP 路由 `127.0.0.1:18125` → 上游 `http://127.0.0.1:18124` |
| 鉴权 | `DSV41_API_KEY`（环境变量或 `config/dsv41.local.env`，示例 `change-me-to-a-long-random-string`） |

## 2. 加载层：为什么用「官方 FP8/FP4 流式解码到 BF16」

Ascend 910C A3 没有经过验证的原生 FP8 计算路径，而官方发布的 1214 checkpoint 是
FP8 dense / FP4 routed-expert / FP8-E8M0 Engram 的量化存储格式。BF16 部署不把 checkpoint
重新量化成某一种低精度格式，而是：

1. `scripts/bf16/compat/sitecustomize.py` 在进程启动期挂上 `official_bf16` 的模块加载钩子，
   仅当 `BF16_VIEW` 指向本次部署的 view 时生效；其它 checkpoint 原样走上游 loader；
2. 目标模型：只解码目标层的 dense FP8 与 routed-expert FP4 权重，跳过 `mtp.*`；
   `scale` 必须与对应 `weight` 同 shard；
3. DSpark draft：使用 draft 自身的 `parallel_config` 与 `compute_local_expert_ids`
   重算 EP-local 专家集，只解码 `mtp.*` 与共享的 `embed.weight` / `head.weight` 等
   `DRAFT_EXTRAS`，并与 `BaseModelLoader` 给出的 `local_expert_ids` 严格对账；
4. Engram：`engram_storage_dtype` 从 FP8 改为 BF16，`_load_into_storage` 按 rank 的
   vocab 行窗口分块解码写入，避免整表驻留 FP8。

关键点：

- **零精度损失**：解码后的张量直接是 BF16，模型在 A3 上走既有成熟 BF16 算子
  （`MatMulV2`、BF16 MoE、BF16 HCCL 全归约）；
- **不二次量化**：`contract.py` 禁止 argv 里出现 `--quantization` / `--api-key` /
  `--kv-cache-memory-bytes` 等旗标；config 不定义量化变量；
- **权重 view 只读**：`start.sh` 核验 `config.json` / `model.safetensors.index.json` /
  48 个 shard symlink，不创建或替换链接；
- **draft 专家过滤显式对账**：`enable_eplb` 对 draft 必须为关；`provided` 与重算集合
  不一致直接抛错，避免 draft 咬错专家 shard。

## 3. 关键组件

### 3.1 `NPUGRAPH_EX=1`：AOT graph，而非静态核

BF16 / 32 die 下，AOT graph（`enable_npugraph_ex=true`）在启动与吞吐上全面优于
capture-time 静态核（`npugraph_ex=0 + static_kernel=1`）。因此 BF16 配置显式钉住：

```bash
DSV41_NPUGRAPH_EX=1
DSV41_STATIC_KERNEL=0
DSV41_SUPER_KERNEL=0
```

`scripts/bf16/graph/env.sh` 会对 `static_kernel` 与 `npugraph_ex` 的互斥做兜底守卫；
即使命令行覆盖 `DSV41_NPUGRAPH_EX=0`，也只在 rootfs 已装静态核补丁标记
（`HcPost` blacklist + OPP env 隔离）时才生效，否则安全回退 `static_kernel=0`。
本仓库**不再**带任何只读 rootfs 的旧静态核 overlay 代码（`serve.sh` 在
`DSV41_BF16_STATIC_KERNEL_OVERLAY=1` 时直接拒绝启动）。

### 3.2 `MOE_FUSED_MC2=1` 与 `HCCL_BUFFSIZE=512`

BF16 只允许 `enable_fused_mc2=1`（plain fused BF16 `dispatch_ffn_combine`）；
`2/3` 会进入 CANN MegaMoE 路径（A3 shared-expert 融合只对 W8A8/W4A8 开放，
BF16 MegaMoE 未端到端验收），`FlashComm1` 为 W8A8 专属：

- `config/dsv41-bf16-2node.env`：`DSV41_MOE_FUSED_MC2=1`、`DSV41_MOE_FLASHCOMM1=0`；
- `scripts/bf16/moe/env.sh`：对 `2/3` 与 `FlashComm1=1` **显式拒绝**（返回非零，
  不起服）；只输出 `{"enable_fused_mc2":1}`。

`HCCL_BUFFSIZE=512` 在 32 die 跨节点 Collectives 上回收约 1 GiB/卡的常驻 HBM，
同时保持 decode 固定延迟区不变（见 `performance-changelog.md` 的 HBM 依据）。

### 3.3 `dp_router`：无状态前缀 + 负载均衡

`scripts/bf16/router/dp_router.py` 是零重启的本地 DP 路由：不依赖 ZMQ KV 事件，
不读取、不记录 API key（客户端 `Authorization` 原样透传上游），只绑定 `127.0.0.1:18125`。

- **无状态（max_skew=0）**：不做“先看负载再迁移”；按 `in_flight` → `pending_prefill` →
  `total_served` 选最小候选；
- **O(1) 多点长前缀指纹**：对 prompt 文本 / int 序列 / messages 取样定长 head（2048 字符）
  + 固定偏移窗口（`2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576`）
  + 尾窗（2048 字符），BLAKE2b 128-bit；采样器保留字符数有界，与 prompt 总长无关；
  相同 body 经 `MAX_BODY_CACHE=2048` 缓存复用指纹；
- **同节点兄弟 DP 亲和**：`node_size=2` 时，同一请求前缀优先落同节点另一 DP
  （另一 8 卡节点数据面更近，MemCache 命中更稳）；不能命中时再按总服务量；
- **有界透明 `Content-Encoding: gzip` 解压**：接受 `gzip` / `x-gzip`，流式解压上限
  `MAX_BODY_SIZE=64 MiB`，超限 413、坏包 400，并记录 `gzip_requests_total` /
  `gzip_bytes_in` / `gzip_bytes_out`；
- **观测**：`GET /router/health` 返回 `in_freight`、`pending_prefill`、`total_served`、
  `routed_total`、`passthrough_total`、`node_sibling_hits` 等快照，不暴露任何鉴权信息。

`prefix_router.py`（W8A8 单机 external LB，:`8021`）与 `dp_router.py` 的分工：

| 维度 | `prefix_router.py` | `dp_router.py`（本方案） |
|---|---|---|
| 部署 | 单机 16 die，DP2 / EP16 | 2 节点 32 die，DP4 / EP32 |
| 端口 | 8021 → supervisor 8020 → rank 8022/8023 | 18125 → 每节点 18124（dp-size=4） |
| 前缀输入 | ZMQ KV `BlockStored` / `BlockRemoved` 事件 + 128-token 链式指纹 | 无状态；多点定长前缀指纹，直接读请求体 |
| 策略 | `cost`（未命中 token + 排队 prefill + KV 饱和罚分） | 同节点兄弟亲和 + `in_flight` / `pending_prefill` 均衡 |
| 重启 | 只重启 router 不动 vLLM（`ROUTER_RESTART=1`） | 独立进程，`router/start.sh` / `stop.sh` |

### 3.4 OPP 的覆盖层

`scripts/build_dispatch_v2_fix.sh` 生成的 `state/opp-dispatch-v2-fix/`
（`.dispatch_v2_s_mte3_fix.stamp` 存在时）会被 `scripts/bf16/env.sh` **自动检测**，
`serve.sh` 最终导出给 vLLM 的 `ASCEND_OPP_PATH` 指到它；也可在
`config/dsv41.local.env` 里用 `DSV41_ASCEND_OPP_PATH` 显式覆盖（非目录或含 `..` 会拒绝启动）。

## 4. 部署文件清单

| 文件 | 作用 |
|---|---|
| `config/dsv41-bf16-2node.env` | 仓库默认 BF16 配置（模型、拓扑、容量、MoE/HCCL、端口、KV 池、idle wave） |
| `config/dsv41.local.env` | 本机覆盖（gitignored）：`DSV41_NODE0_ADDR` / `DSV41_PEER_ADDR` / 权重目录 / `DSV41_API_KEY` / SS 占位 |
| `scripts/serve_bf16.sh` | 单节点入口：`--role leader|headless`、`--dry-run` |
| `scripts/bf16/env.sh` | 配置加载（exported env 优先）+ rootfs/Python/CANN 探测 |
| `scripts/bf16/serve.sh` | CLI 组装 + `contract.py` 校验 + 真启动 |
| `scripts/bf16/integration.sh` | graph / moe / kv 片段 + `additional-config` 深合并 |
| `scripts/bf16/contract.py` | BF16 / TP8×DP4 / EP32 / DSpark K=5 / 容量 / 禁旗标硬契约 |
| `scripts/bf16/check.sh` | 双节点 dry-run + KV 预检 |
| `scripts/bf16/start.sh` | 双节点事务启动（leader + peer） |
| `scripts/bf16/peer.sh` | 只读环境变量的 peer SSH 执行器 |
| `scripts/bf16/stop_instance.sh` / `rollback.sh` | 身份核验 + 只停止指定 run（不自动恢复旧服务） |
| `scripts/bf16/graph/env.sh` | ACLGraph / DSpark 片段 |
| `scripts/bf16/moe/env.sh` | BF16 MoE 片段（拒绝 MegaMoE 2/3 与 FlashComm1） |
| `scripts/bf16/kv/*` | 每节点独立 512 GiB MemCache 池（`env.sh` / `kvctl.sh` / `check.sh` / `ensure.sh` / `stop.sh` / `status.sh` / `templates/`） |
| `scripts/bf16/compat/official_bf16.py` | 官方 FP8/FP4 流式解码到 BF16 + draft 专家过滤 |
| `scripts/bf16/compat/sitecustomize.py` | 统一 env 门控的加载钩子（只读 env，不污染 rootfs） |
| `scripts/bf16/compat/idle_wave.py` | 自适应 idle wave（只在 payload 空闲窗口批处理，绝不拖慢运行中的 decode） |
| `scripts/bf16/router/dp_router.py` + `start.sh` / `stop.sh` | 无状态前缀均衡 DP 路由（:18125） |
| `scripts/bf16/moe/inspect_moe.py` | 只读 MoE/BF16 诊断（无 torchnpu 依赖） |

## 5. 准备环境变量（占位）

```bash
cp config/dsv41.env.example config/dsv41.local.env && chmod 600 config/dsv41.local.env
$EDITOR config/dsv41.local.env
```

在 `config/dsv41.local.env` 中至少设置：

```bash
DSV41_NODE0_ADDR=<NODE0_IP>
DSV41_PEER_ADDR=<NODE1_IP>
DSV41_BF16_MODEL=<models>/DeepSeek-V4.1-Flash-1214
DSV41_BF16_VIEW=<models>/DeepSeek-V4.1-Flash-1214/view   # 可选；默认 = $DSV41_BF16_MODEL/view
DSV41_API_KEY=change-me-to-a-long-random-string           # 生产请换成长随机串
DSV41_PEER_SSH_TARGET=<NODE1_SSH_TARGET>                  # 例 use@<NODE1_IP> 或 host
DSV41_PEER_SSH_PORT=22
DSV41_PEER_SSH_IDENTITY=
DSV41_PEER_KNOWN_HOSTS=
```

注意：

- `<NODE0_IP>` / `<NODE1_IP>` 是**每节点的管理地址**；`serve.sh` 把它们用作
  `--data-parallel-address`、`VLLM_HOST_IP` / `HCCL_IF_IP`。占位未替换时真启动会显式拒绝；
- API key 只从环境变量或 gitignored 的 `local.env` 读，绝不写进代码/规则文件；
- `peer.sh` 未配置 `DSV41_PEER_SSH_TARGET` 时直接以清晰提示退出，不猜测、不在本机误跑。

## 6. 运行时与权重准备

与仓库既有部署一致：

```bash
bash scripts/setup_rootfs.sh --rootfs "$PWD/rootfs034" --tag v0.34.0rc1-a3
DSV41_ROOTFS="$PWD/rootfs034" bash scripts/apply_patches.sh apply
DSV41_ROOTFS="$PWD/rootfs034" bash scripts/apply_patches.sh verify
bash scripts/doctor.sh
```

权重：把官方 FP8/FP4 checkpoint 放到 `<models>/DeepSeek-V4.1-Flash-1214`，并按仓库
`link_verified_view` 等价方式生成只读 `view/`（`config.json` +
`model.safetensors.index.json` + 48 个 shard symlink）。`start.sh` 在启动前只读核验
这些目标齐全；权重目录一旦确定不要改（静态核/编译缓存与模型路径相关）。

可选合并 OPP 覆盖层（只影响运行中实例，不改 rootfs）：

```bash
bash scripts/build_dispatch_v2_fix.sh
```

## 7. 双节点分步启动

### 7.1 KV 池就绪与预检（每节点各自）

先在两节点各自拉起 MetaService 并渲染 `state/node<N>/mmc-*.conf`（幂等；已运行则复用），
再跑只读预检：

```bash
# 第 0 节点（leader）
bash scripts/bf16/kv/ensure.sh
bash scripts/bf16/kv/check.sh
# 第 1 节点（headless）
DSV41_BF16_ROLE=headless bash scripts/bf16/kv/ensure.sh
DSV41_BF16_ROLE=headless bash scripts/bf16/kv/check.sh
```

> `start.sh` 在真启动前会自动在两端调用 `kv/ensure.sh`，随后 `check.sh` 与
> `kvctl.sh ready` 都通过才拉起 vLLM；上面的手动命令用于排障或独立预检。


`check.sh` 会核验：模板 keys、容量（≤ MemTotal 30% 且留 64 GiB；cgroup 与 `/dev/shm`
可用量）、0101 抢占恢复标记（`_preempted_req_ids.discard(request.req_id)`）、
5310/6310/8310 端口空闲，以及每节点 512 GiB 预算（`32 GiB/rank × 16`）。
`kvctl.sh ensure` 会在起服前渲染 `state/node<N>/mmc-*.conf`（`gitignored`）并拉起纯 CPU
MetaService，就绪后由 `kvctl.sh ready` 做 PID 身份 / 监听环回 / metrics 三重核验。

> KV 池的 `load_async=true` 会让单流与冷 Prefill 显式劣化，本方案固定
> `DSV41_KV_LOAD_ASYNCH=0`，模板渲染成 `"load_async":false`；
> `host_rdma` / `device_rdma` 在本镜像不可用，只用 `host_shm`。

### 7.2 契约 dry-run（两端，不读密钥）

```bash
bash scripts/bf16/check.sh
# 内部逐项：
#   DSV41_BF16_ROLE=leader   bash scripts/bf16/serve.sh bf16 --dry-run
#   DSV41_BF16_ROLE=headless bash scripts/bf16/serve.sh bf16 --dry-run   （经 peer）
#   kv/check.sh 两端
```

期望输出包含：

```
PASS CLI only: leader   DSpark=5 seq=32 batch=16384 context=1048576 memcache=kv_both utilization=0.93
DRY-RUN OK node=0
PASS CLI only: headless DSpark=5 seq=32 batch=16384 context=1048576 memcache=kv_both utilization=0.93
DRY-RUN OK node=1
PASS dry-run + kv pool both nodes
```

### 7.3 双节点启动

```bash
bash scripts/bf16/start.sh --confirmed-bf16
# 输出：run=<run 目录>\nleader=<pid>\npeer=<pid>
```

`start.sh` 事务顺序（任一步失败即拒绝继续）：

1. `state/bf16/start.lock` 互斥；
2. 共享 `view/` 只读核验（`config.json` / index / 48 shard）；
3. 本地端口 `18124/18126` 空闲 + 无在途 vLLM；`peer.sh` 触发对端 `--peer-preflight`；
4. 两端 8 卡均无 NPU running process（`npu-smi` 不可用时只告警跳过）；
5. `check.sh`（两端 dry-run + KV 预检，除非继承自切换事务）；
6. 两端 `kvctl.sh ready`（PID / 监听 / metrics 身份核验）；
7. 在 `state/bf16/runs/bf16-run-XXXXXXXX` 落 `node0.log` / `node1.log` /
   `node0.pid` / `node1.pid`，同时拉起两端 `serve.sh bf16`。

日志：`state/bf16/runs/<run>/node0.log`、`node1.log`（不在仓库根散落）。
启动后应能在 leader 日志确认 `PASS CLI only: leader ...` 与
`Application startup complete.`（vLLM 自身就绪标志）。

### 7.4 启动 DP 路由

```bash
bash scripts/bf16/router/start.sh
# 期望：dp_router started pid=<pid> log=logs/dp-router.log
curl --noproxy '*' http://127.0.0.1:18125/router/health
```

DP 路由启动后 `GET /router/health` 应返回 200 JSON；停机：
`bash scripts/bf16/router/stop.sh`（只停 `dp_router.py` 且先核 cmdline）。

### 7.5 验收

```bash
# 路由健康 + 上游健康
curl --noproxy '*' -fs http://127.0.0.1:18125/router/health
curl --noproxy '*' -fs http://127.0.0.1:18124/health

# 单流（经 DP 路由 18125；bearer 取自环境变量，勿写进 shell 历史）
curl --noproxy '*' -fs http://127.0.0.1:18125/v1/models

# 压测（示例；与 performance-changelog 的采集口径一致）
python3 scripts/bench_stream.py --base-url http://127.0.0.1:18125 --prompt-repeat 13 --max-tokens 256 --warmup 1 --repeats 3 --spec-k 5
python3 scripts/bench_dual.py --base-url http://127.0.0.1:18125 --prompt-repeat 11 --max-tokens 256 --concurrency 32,64 --repeats 5 --strict
```

验收判定：

- `/router/health` 返回 200，`dp_size=4`、`node_size=2`、`in_flight=[0,0,0,0]`；
- `/v1/models` 列出 `DeepSeek-V4.1-Flash-1214`；
- 日志确认 `PASS CLI only: <role>`、`max_num_seqs=32`、`max_num_batched_tokens=16384`、
  `max_model_len=1048576`、`kv_role=kv_both`、`enable_fused_mc2=1`；
- 两端 `kv/status.sh` 显示 `MetaService RUNNING identity=verified`，且
  `memcache_total_capacity_bytes` 约为每节点 512 GiB。

## 8. 实测性能（本机回环，仅 127.0.0.1:18125 / :18124）

所有数字都只用本机回环 `127.0.0.1:18125`（DP 路由）/ `:18124`（上游 vLLM）采集，
不包含任何公网/隧道/运维通道数据。温度 0、流式输出，口径为多轮中位。

### 8.1 常规并发（路由 `127.0.0.1:18125`）

| 场景 | 整机聚合/单流（tok/s） | 峰值（tok/s） | TTFT 中位 |
|---|---:|---:|---:|---:|
| `single`（单流） | **120.2** | **128.5** | **232.7 ms** |
| `dual c32` | **2,339.7** | **2,387.0** | **464.9 ms** |
| `dual c64` | **3,909.5** | **4,084.3**（直连峰值 **4,319.9**） | **593.7 ms** |

`dual c64` 的 pinned 复测 TTFT 落在 **442.8–455.5 ms**，**64/64 请求均 < 500 ms**；
峰值列是单轮最高值，TTFT 列是 5 轮中位。

### 8.2 长上下文（本机回环 `127.0.0.1:18125`）

| 上下文 | 冷 Prefill | HBM warm prefill | 备注 |
|:|---:|---:|---|
| 128K | **10.03 s** | **0.32 s** | 跨 DP 同节点 MemCache DRAM 命中 **0.44 s**（搬运 **130,944 tokens**） |
| 256K | **21.51 s** | **0.59 s** | — |
| 1M（`983,040` tokens） | **133.41 s** | — | 通过 |

冷 Prefill 为 `cached_tokens=0` 的全量计算；HBM warm 为同一请求前缀已在 die HBM cache；
DRAM 命中为同一前缀落到同节点另一个 DP 的 MemCache 池。

## 9. 工程验证记录

- **`NPUGRAPH_EX=1` 是 BF16 的正确选择**：2 节点 BF16 上 `DSV41_NPUGRAPH_EX=1`（AOT
  graph）在启动耗时、冷热 Prefill 与并发吞吐上全面优于 capture-time 静态核方案；
  静态核不走默认路径。
- **`AscendStoreConnector` 的 `load_async=true` 必须保持关闭**：打开后单流与冷 Prefill
  显著退化，本方案固定 `load_async=false`。
- **`MOE_FUSED_MC2=2/3` 与 `FlashComm1` 是 W8A8 专属**：BF16 上不得开启；
  `moe/env.sh` 与 `contract.py` 双层拒绝。
- **`HCCL_BUFFSIZE=512`**：降低每卡常驻 HBM，同时 decode 报文落在 HCCL 固定延迟区，
  端到端步长基本不变。
- **BF16 不做二次量化**：`--dtype bfloat16` 直接跑 BF16 算子；一切 `--quantization` /
  `--api-key` / `--kv-cache-memory-bytes` 等旗标被 `contract.py` 拒绝。

## 10. 安全回滚

只停止本次 run，不自动恢复旧服务（恢复由主控另行显式启动旧实例）：

```bash
# 1) 只停 DP 路由
bash scripts/bf16/router/stop.sh

# 2) 先两端只读 identity check，再逐端 SIGTERM（rollback.sh 已包含两阶段）
bash scripts/bf16/rollback.sh state/bf16/runs/bf16-run-XXXXXXXX

# 3) 如需连 KV MetaService 一起停（每端）
bash scripts/bf16/kv/stop.sh
DSV41_BF16_ROLE=headless bash scripts/bf16/kv/stop.sh   # 在 peer 上执行
```

`rollback.sh` 只接受精确 `bf16-run-XXXXXXXX`（在 `state/bf16/runs` 下、非 symlink）；
进程身份核验使用 `/proc/<pid>/environ` 中同时匹配
`DSV41_BF16_RUN=<run>`、`BF16_VIEW=<view>`、`DSV41_BF16_APPROVED=1` 三个标记，
任意缺失都会拒绝触碰（不发送信号）。

## 11. 注意事项

1. **换节点只改 `config/dsv41.local.env`**：地址、权重路径、API key、peer SS 占位都在那；
   仓库文件里不放本机路径/主机名/密钥。
2. **端口族不与 W8A8 混用**：W8A8 用 8020-8023 + 5100/6100/8100，BF16 用
   18124/18125/18126 + 5310/6310/8310；同一台机同时跑两套需自行错开日志/PID。
3. `start.sh` 的 view 核验按 `DSV41_BF16_SHART_COUNT=48` 检查 shard symlink；若官方
   checkpoint 的 shard 数不同，请在 `config/dsv41.local.env` 覆盖该值。
4. `kv/ensure.sh` 会写 `scripts/bf16/kv/state/node<N>/mmc-*.conf`（`.gitignore` 已忽略），
   不要把状态文件提交进仓库。
5. 未做视觉输入回归；BF16 的精度验收以官方 FP8/FP4 checkpoint 流式解码逻辑与
   `tests/ut/bf16/` 覆盖为准。

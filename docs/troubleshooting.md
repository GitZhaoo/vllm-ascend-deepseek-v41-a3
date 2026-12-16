# 故障排查

先跑这五条，能定位大部分问题：

```bash
bash scripts/doctor.sh                       # 只读预检（rootfs/权重/补丁/端口/API key）
DSV41_PROBE=1 bash scripts/serve.sh       # 真正 import 栈并统计 NPU
DSV41_ROOTFS="$PWD/rootfs034" bash scripts/apply_patches.sh status
STATUS=1 bash scripts/serve.sh
tail -n 200 logs/serve_*.log
```

---

## 1. 启动阶段

| 症状 | 原因 | 修复 |
|---:|---:|---:|
| `Could not find triton-mlir-opt tool` / `Permission denied: bishengir-compile` | 解包丢失执行位 | 重跑 `bash scripts/setup_rootfs.sh --rootfs "$PWD/rootfs034" --tag v0.34.0rc1-a3`（脚本按 tar member mode 恢复 +x） |
| `IndexError: Dimension out of range (expected to be in range of [-1, 0], but got 1)` | NPU 不支持单参数 `torch.where(cond)`，`ExpertMapManager` 崩 | `DSV41_ROOTFS="$PWD/rootfs034" bash scripts/apply_patches.sh apply`（补丁 `0001-expert-map-log-cpu`） |
| `tecpu exception (ERR02005 DIST internal error)` / `RunAicpuRpcSrvLaunchV2_allgather` 崩在 `determine_available_memory` | CAMN 9.3 自带 HCCL 与宿主 HDK 25.2.1 在 >≈40 MiB 集合通信上不兼容 | 准备 `third_party/hccl-9.2-libs/`（或 `DSV41_HCCL_LIB_DIR`），见[部署指南第 5 节](deployment.md) |
| MoE dispatch 报 `openSo(rtsLibraryPath)` 失败 | 同上（HCCL 兼容库替换范围不足） | 必须把 `libra*` / `librs*` / `libccl_dpu` 一并纳入兼容库目录 |
| `ImportError: cannot import name 'is_fake_tensor'` | rootfs 解包未处理 OCI whiteout，旧 torch 文件残留 | `bash scripts/setup_rootfs.sh --rootfs "$PWD/rootfs034" --force --tag v0.34.0rc1-a3` |
| `ModuleNotFoundError: No module named 'acl'` | `PYTHONPATH` 缺 CAMN 的 python/site-packages | 用 `serve.sh` / `serve.sh`（已包含），不要手写 env |
| `No module named 'vllm_ascend'` | `PYTHONPATH` 顺序 / 路径错误 | 确认 `rootfs034/vllm-workspace/` 两个树都在，用脚本起服 |
| `ASCEND_HOME_PATH` 相关错误 | 指向了 `ascend-toolkit/latest` 符号链接 | 指向具体目录 `cann-9.3.0.P257`（脚本已这样做） |
| `Free memory on device ... less than desired GPU memory utilization` | 启动时同机其它 worker 占用了这些 die 的 HBM | `bash scripts/kill_vllm.sh` 后重试；或显式调低 `DSV41_GPU_MEM_UTIL` |
| worker 卡在 `D` 状态（`__lock_page`） | 权重在 NFS 上并发 mmap 触发 page-lock 死锁 | 权重复制到本地 NVMe；或减少 `DSV41_LOADER_THREADS` |
| `Address already in use` | 旧 ApiServer / EngineCore 残留 | `bash scripts/kill_vllm.sh` |
| ApiServer 超时退出但 worker 仍在 | 大模型加载 / 编译超过默认超时 | 内置 `VLLM_ENGINE_READY_TIMEOUT_S=36000`，勿手工降低 |
| `MetaService 60s 内未就绪` | 5100 / 6100 / 8100 被占用、`/dev/shm` 不足或 `memcache_hybrid` 依赖缺失 | 看 `logs/memcache_meta.log`；`ss -ltnp` 查端口；`bash scripts/kvpool.sh status` |
| `KV_OFFLOAD 已开启，但源码树不含 MRV2 抢占恢复` | 目标源码树缺 `_preempted_req_ids.discard(...)`；缺它会让池 key 关联到错误 block 并**静默算错** | 换用 v0.34.0rc1 的源码树（已包含）；不要用 `DSV41_KV_ALLOW_UNFIXED_TREE=1` 绕 |
| `host_rdma` 0 字节 / 8 rank segvault | 传输配错：本镜像只有 `host_shm` 可用 | 设回 `DSV41_KV_PROTOCOL=host_shm`；容器里也不要额外注入 `-e LD_LIBRARY_PATH` |
| `vllm/version.py` / `_version.py` 的版本号比实际代码旧 | 补丁不改版本文件，版本号**不是**补丁与代码真实状态的判据 | 用 `apply_patches.sh status` 看补丁与 gate 真实状态 |

---

## 2. 运行阶段：正确性与语义

| 症状 | 原因 | 修复 |
|---:|---:|---:|
| 请求 401 | 启用了 `--api-key`，客户端未带 Bearer | 加 `Authorization: Bearer $DSV41_API_KEY` |
| 404 `model not found` | `model` 字段与 `--served-model-name` 不一致 | 必须完全一致：`DeepSeek-V4.1-Flash-1214` |
| 输出乱码 / 控制符 | `--block-size` 不是 128 | 恢复 `DSV41_BLOCK_SIZE=128`（V4.1 混合注意力要求） |
| 长 prompt 命中缓存后**只输出 1 token**（`finish_reason=stop`） | v0.34 的 SWA bounded replay 默认开，与 prefix caching 冲突 | 必须 `DSV41_NO_SWA_BOUNDED_REPLAY=1`（`serve.sh` 默认） |
| `--prompt-repeat 1/2`（158 / 316 token）只出 1 token | 极短 prompt 下模型直接输出 EOS，属模型行为 | 单流基准用 `--prompt-repeat ≥ 3`；不要当成吞吐退化 |
| `temperature=0` 下同一请求输出**不确定**、接受率暴跌到 4–21%（2K 掉到 ≈42 tok/s） | 复用了磁盘上旧栈的 `dspark_head` AOT 编译产物 | `DSV41_DISABLE_COMPILE_CACHE=1`（`serve.sh` 默认；新编译仅 ≈1.4 s，接受率回到 57–62%） |
| 生成卡死：所有 worker 停在 `adaptive_verification.py` 的 `record_confidences` → `torch_npu/.../streams.py` 的 `synchronize`，`/health` 仍 200 但不出 token | 同样是错误的 DSpark 编译产物（不是自适应验证本身的 bug） | 清掉编译缓存后重起；临时跳过可 `DSV41_ADAPTIVE_VERIFY=0` |
| 长上下文 / 多轮问答出现语义漂移但日志无报错 | 外部 KV 池的抢占标记未清（旧源码树） | 见第 1 节最后两行的池闸门 |
| 每步都“正常”但整体明显变慢，日志无报错 | gate 静默失效 / 图桶缺失 / draft 回退 eager | `apply_patches.sh verify`；确认图桶含 `6N`；确认 `VLLM_ASCEND_V41_*` 为 1 |
| 出现 `Unknown vLLM environment variable` | spawn worker 不继承 env，gate 未固化默认值 | 重跑 `apply_patches.sh apply` 并重启 |

## 3. 运行阶段：性能与时延

| 症状 | 原因 | 修复 |
|---:|---:|---:|
| 只有 2–3 个请求却全部卡顿；一个 rank 的 `Avg generation throughput` 掉到个位数，另一个 rank 的 `Avg prompt throughput` 数万 | DP+EP lockstep：一个 rank 的长 prefill 分块把两个 rank 的 decode 一起拖慢 | 短 prompt 压测分离；长文档走外部 KV 池；交互优先部署下调 `DSV41_MAX_NUM_BATCHED_TOKENS`；把 500K+ 请求单独排期 |
| 长期只打一个 rank | 热前缀亲和；或 `legacy` 策略下 skew 太小 | 默认 `cost` 策略按 token / KV 分流；`legacy` 下调大 `DSV41_ROUTER_MAX_SKEW` |
| `cached_prefix_digests=0` | 请求 <128 token / router 刚重启 / 无 KV 事件 | 发 >128 token 请求；确认 5557 / 5558 |
| `/health` 503 但 8022 / 8023 各自 200 | router 的健康轮询尚未完成 | 等 5 s；看 `logs/router.log` |
| TTFT 忽高忽低 | prefix cache 命中差异、并发排队 | 统一 prompt / 并发后再比较；看 `usage.promt_tokens_details.cached_tokens` |
| 压测数字比[性能变更日志](performance-changelog.md)低一档 | 未装自研算子 / `GPU_MEM_UTIL` 被本地配置覆盖 / 未启用 OPP / 接受率抽签差异 | 逐项对照 `serve.sh` 默认值；比较 **ms/step** 而不是跨进程 tok/s |
| `make bench` / `make bench8` 用的 prompt 太小 | `bench_stream.py` 默认 `--prompt-repeat 3`（≈474 token），不是 2K 口径 | `make bench ARGS='--prompt-repeat 13 --repeats 3'`；口径见[性能变更日志](performance-changelog.md)第 0 节 |
| 装了 `HcPostAivFast` 却没有变化 | `bs > 16` 的 batch 会回退原版 `TILING_KEY=0` | 属预期；单流低 batch 才有 2.2× 收益 |
| 物理 HBM 余量 <1.5 GiB / 偶发 OOM | `GPU_MEM_UTIL` 抬太高或同机其它任务占卡 | 退回 `DSV41_GPU_MEM_UTIL=0.90`；或降 `MAX_MODEL_LEN` / `MAX_NUM_SEQS` |

router 诊断：

```bash
tail -n 100 logs/router.log
curl --noproxy '*' http://127.0.0.1:8021/router/stats -H "Authorization: Bearer $DSV41_API_KEY"
grep -E ':15B5|:15B6' /proc/net/tcp        # 5557 / 5558 的十六进制
ss -ltnp | grep -E ':(8020|8022|8023)'    # ZMQ 端口用 /proc/net/tcp 更可靠
ROUTER_RESTART=1 bash scripts/serve.sh # 只重启 router，不动 vLLM
```

---

## 4. 自研算子与 OPP 覆盖层

| 症状 | 原因 | 修复 |
|---:|---:|---:|
| `build_hc_*_a3_opt.sh` 报“检测到运行中的 vLLM”并退出 | 安装会替换 `libcust_opmaster_rt2.0.so`，必须停服 | `STOP=1 bash scripts/serve.sh` 后再装；紧急热替换可用 `ALLOW_LIVE_ROOTFS=1`（不建议） |
| 只装 `HcPost` 后 `HcPre v8` 不见了 | 两者共用一个 host tiling 库 | 必须“先 `--install-rootfs` 装 HcPre，再 `--install-rootfs` 装 HcPost”（后者联合重编） |
| 想只退 `HcPost` | — | `bash scripts/build_hc_post_a3_opt.sh --revert-hcpost-rootfs "$PWD/rootfs034"`（保留 HcPre v8） |
| `MoeDistributeCombineV2` 越界 / `EZ9999` / `ERR02005` 级联退出 | `MoeDistributeDispatchV2` 用错流水线同步事件（`S_V` 应为 `S_MTE3`） | `bash scripts/build_dispatch_v2_fix.sh` 构建 OPP 覆盖层（运行中可做，约 40 s） |
| 覆盖层建好了但没生效 | stamp 不在默认位置 / `DSV41_ASCEND_OPP_PATH` 被指到别处 | 确认 `state/opp-dispatch-v2-fix/.dispatch_v2_s_mte3_fix.stamp`；或显式传 `DSV41_ASCEND_OPP_PATH` |

---

## 5. 清理与进程

| 症状 | 原因 | 修复 |
|---:|---:|---:|
| `pgrep -f "Worker_DP"` 杀错进程 | 命令行自身被匹配 | 用 `ps -eo comm` 匹配 `VLLM::` 前缀（脚本已如此实现） |
| 停服务后端口仍被占用 | ApiServer / EngineCore 子进程残留 | `bash scripts/kill_vllm.sh`（只清本部署 tag，含孤儿 worker） |
| NPU 仍显示 `VLLMWorker_DP` | 可能是本部署残留，也可能是同机其它模型 | 先 `kill_vllm.sh`；仍在的多半不属于本部署（脚本刻意不动它们） |
| 端口释放但 HBM 未释放 | 进程处于不可中断状态 | 等待或重启节点；确认没有 NFS 卡死 |
| watchdog 反复拉起服务 | 手工 `STOP=1` 时 watchdog 仍在运行 | 先 `bash scripts/watchdog.sh stop` 再停服务 |

```bash
ps -eo pid,ppid,comm,etime | grep -E 'VLLM::|vllm.entrypoints'
npu-smi info | grep -E 'VLLMWorker|/ 65536'
ss -ltnp | grep -E ':(8020|8021|8022|8023)'
```

---

## 6. rootfs / 镜像

| 症状 | 原因 | 修复 |
|---:|---:|---:|
| 解包中断 | 网络或磁盘失败 | 重跑 `setuprootfs.sh`（已完成层会跳过） |
| blob digest mismatch | 下载不完整 / 镜像被替换 | 删 `rootfs034.layers/L*.tar` 后重跑；核对 `.dsv41-image` 的 digest |
| 磁盘不足 | 层缓存 + 解包同时占空间 | 确保 ≥25 GiB 临时空间；校验通过后可删 `rootfs034.layers/` |
| rootfs 树缺 `.so` | 镜像层缺失或解包异常 | `setuprootfs.sh --force` |
| `git apply` 冲突 | 补丁与镜像版本不匹配 | `apply_patches.sh check` 定位；按[补丁文档](patches.md)重新生成 |
| `revert` 失败 | rootfs 不是 git 工作树 | 重新解包 rootfs |

---

## 7. docker 运行时（离线 / 旧 glibc 宿主）

v0.34 的镜像切法与注意事项见[离线部署指南第 14 节](offline-deployment.md)。

| 症状 | 原因 | 修复 |
|---:|---:|---:|
| `version 'GLIBC_2.3x' not found`（直接用 rootfs 跑） | 宿主 glibc 2.28 < 镜像的 2.35 | 改用 `DSV41_RUNTIME=docker` |
| `container.sh up`：`本机没有镜像` | 镜像未加载或 tag 不同 | `docker images`；`docker load -i`；或设置 `DSV41_IMAGE` |
| `serve.sh` 报“未找到 v0.34.0rc1 rootfs” | 包装脚本仍要先看到宿主 rootfs 目录 | 建一个空的 `rootfs034/vllm-workspace/vllm-ascend` 目录，或按离线指南直接 `DSV41_RUNTIME=docker bash scripts/serve.sh` 并导出 v0.34 默认值 |
| `缺少必需的挂载源 …driver/lib64 / npu-smi` | 宿主驱动路径不在默认位置 | 确认 `/usr/local/Ascend/driver/lib64`、`/usr/local/bin/npu-smi` 存在 |
| `DSV41_PID_DIR 不能是 /tmp` | docker 运行时要把 pid 目录挂进容器 | `DSV41_PID_DIR=/run/dsv41` |
| 改了挂载 / 参数没生效 | 容器是创建时固化的 | `bash scripts/container.sh recreate`（补丁会自动重新应用） |
| `serve.sh run` 里 Ctrl-C 没停服务 | `docker exec` 不转发信号（非 TTY） | 在交互终端运行，或另开终端 `STOP=1 bash scripts/serve.sh` |

---

## 8. 启动日志里的三条“已知无害”警告

### `NPU Triton causal_conv1d_update is unavailable`

上游早期版本就删除了该 Triton 符号，但 `patch_triton.py` 仍无条件尝试导入；它只被
GDN / KDA 类模型（GLM-5.3、Qwen3-Next 等）调用，DeepSeek-V4.1 的模型代码不引用它。
**对本模型无影响。**

### `Failed to import the DeepSelect extension (vllm._deepselect_C)`

该扩展是 CUDA 12.9+ / SM100 的可选目标，Ascend 镜像不构建它；NPU 上
`SparseIndexerTopk` 走 `per_row` 路径。**预期行为，无需处理。**

### `Engram Host VMM runtime probe failed`

宿主走 `HostRegister` 回退路径（UVA/VMM 注册失败）。功能正确，只是随机行查表可能更慢；
排查方向是宿主 `memlock` 限额与 NUMA 绑定。

---

## 9. 提交问题时需要附带的材料

```bash
uname -a
npu-smi info
cat "$DSV41_ROOTFS/.dsv41-image"
DSV41_ROOTFS="$PWD/rootfs034" bash scripts/apply_patches.sh status
bash scripts/watchdog.sh status
tail -n 300 "$(ls -t logs/serve_*.log | head -1)"
```

请先脱敏：日志可能包含请求内容、内网地址；配置文件与 shell history 可能含 API key
（`serve.log` 本身不写 key）。

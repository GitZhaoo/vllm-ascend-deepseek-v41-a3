# 部署指南（v0.34.0rc1）

本文从一台空白的 **8×Ascend 910C（A3，16 die）** 节点开始，完成 rootfs 解包、权重准备、
补丁应用、HDK 兼容准备、OPP 覆盖层、自研 A3 算子安装、起服、验收与托管。
每一步都给出**可观察的判定点**，便于定位失败环节。

> 本文是 **rootfs 直跑**（`DSV41_RUNTIME=native`）流程，要求宿主 glibc ≥ 2.35 且能访问 registry。
> 离线服务器或宿主 glibc 较旧时请看[离线部署指南](offline-deployment.md)（docker 运行时）。
> 本仓库只提供 **v0.34.0rc1 单一栈**，不包含更旧的运行时。

---

## 0. 前置条件

| 项 | 要求 | 检查命令 |
|---:|---:|---:|
| 架构 | aarch64 | `unane -m` |
| NPU | 8×910C（16 die），驱动可用 | `npu-smi info` |
| 权限 | root（或可访问 NPU 设备与 rootfs 目录） | `id -u` |
| 磁盘 | 权重 ≈727 GB；rootfs ≈22 GB（外加 25 GB 临时空间） | `df -h /cache /models` |
| 端口 | 8021 / 8020 / 8022 / 8023 + 5557 / 5558 + 5100 / 6100 / 8100 未被占用 | `ss -ltnp \| grep -E ':(8020\|8021\|8022\|8023\|5557\|5558)'` |
| 内存 | 建议 ≥1 TB（Engram CPU offload + 权重页缓存 + KV 池宿主内存） | `free -g` |

启动前确认没有其它 vLLM 占用 NPU：

```bash
npu-smi info | grep -E "VLLMWorker|/ 65536"
bash scripts/kill_vllm.sh --dry-run     # 只列出会处理哪些进程
```

清理默认只处理本部署的进程（`DSV41_CLEAN_ALL_VLLM=0`，`serve.sh` 启动的进程带 `DSV41_PROC_TAG`），
不会误杀同机其它模型服务；只有显式 `DSV41_CLEAN_ALL_VLLM=1` 或 `kill_vllm.sh --all` 才终止本机所有
`VLLM::` worker。

---

## 1. 获取代码与配置

```bash
git clone https://github.com/GitZhaoo/vllm-ascend-deepseek-v41-a3.git vllm-ascend-deepseek-v41-a3
cd vllm-ascend-deepseek-v41-a3

cp config/dsv41.env.example config/dsv41.local.env
$EDITOR config/dsv41.local.env
```

`config/dsv41.local.env` 至少修改：

```bash
DSV41_ROOTFS=/cache/dsv41-v034-rootfs
DSV41_MODEL=/models/DeepSeek-V4.1-Flash-1214-W8A8-Ascend
DSV41_API_KEY=<长随机字符串>       # 生成: openssl rand -hex 32
```

配置优先级：**导出的环境变量 > `config/dsv41.local.env` > `config/dsv41.env` > 脚本默认值**。
所有脚本都会自动 source 这两个文件。

> **默认部署 1214-W8A8**：`scripts/serve.sh` 默认自动加载 `config/dsv41-1214.env`，其中带上了 `libatb.so` / `libascend_hal.so` 的 `LD_LIBRARY_PATH` 环境补丁、served name 与容量；回滚 1017 用 `scripts/serve_1017.sh`。细节见 [1214 部署方案](deploy-1214.md)。

---

## 2. 准备权重

权重发布页：ModelScope `Eco-Tech/DeepSeek-V4.1-Flash-1214-W8A8-Ascend`
（W8A8_DYNAMIC，139 个 `quant_model_weights-*.safetensors`，727.2 GiB）。

```bash
pip install modelscope
modelscope download --model Eco-Tech/DeepSeek-V4.1-Flash-1214-W8A8-Ascend \
  --local_dir models/DeepSeek-V4.1-Flash-1214-W8A8-Ascend
```

校验：

```bash
ls models/DeepSeek-V4.1-Flash-1214-W8A8-Ascend/config.json
ls models/DeepSeek-V4.1-Flash-1214-W8A8-Ascend/quant_model_weights-*.safetensors | wc -l   # 139
du -sh models/DeepSeek-V4.1-Flash-1214-W8A8-Ascend                                          # ≈727G
```

建议：

- **优先本地 NVMe**。权重放在 NFS 上时，16 个 worker 并发 mmap 容易触发 page-lock 死锁
  （进程进入 `D` 状态且不可中断）；NFS 只适合只读挂载与多机复用。
- 权重目录一旦确定不要改：编译缓存与模型路径相关，改路径等于一次全量冷启动。

---

## 3. 解包 v0.34.0rc1 rootfs

```bash
bash scripts/setup_rootfs.sh --dry-run --tag v0.34.0rc1-a3     # 先看层列表与大小
bash scripts/setup_rootfs.sh --rootfs "$PWD/rootfs034" --tag v0.34.0rc1-a3
```

默认镜像（16 层，8.43 GB 压缩 → ≈22 GB 解包）：

```
quay.nju.edu.cn/ascend/vllm-ascend:v0.34.0rc1-a3   (linux/aarch64)
vLLM 0.34.0 / vLLM Ascend v0.34.0rc1 (f76408c) / CAMN 9.3.0.P257 / Python 3.12.13
```

脚本行为：请求 manifest → 逐层下载并校验 SHA-256 → 按序解包并处理 OCI whiteout →
每层写完成标记（可续跑）→ **恢复执行位**（`.so` / `*-opt` / `*-compile` / CAMN `bin/`）→
写 `<rootfs>/.dsv41-image` 记录 registry / tag / resolved digest。

预期结果：

```bash
du -sh rootfs034                                  # ≈22G
cat rootfs034/.dsv41-image
ls rootfs034/vllm-workspace/                      # vllm / vllm-ascend
sort -V rootfs034/usr/local/Ascend/ | tail -1     # cann-9.3.0.P257
```

> 解包中断 → 重跑同一条命令，已完成层会跳过。**`rootfs034.layers/` 只是下载层缓存，
> 校验通过后可以删**；不要删 `rootfs034/` 本身。

> 若报 `Could not find triton-mlir-opt tool` 或 `Permission denied: bishengir-compile`，
> 说明执行位丢失；`setuprootfs.sh` 已按 tar member mode 恢复，重新跑一遍即可。

---

## 4. 应用补丁序列

```bash
DSV41_ROOTFS="$PWD/rootfs034" bash scripts/apply_patches.sh status
DSV41_ROOTFS="$PWD/rootfs034" bash scripts/apply_patches.sh check
DSV41_ROOTFS="$PWD/rootfs034" bash scripts/apply_patches.sh apply     # 幂等
DSV41_ROOTFS="$PWD/rootfs034" bash scripts/apply_patches.sh verify
```

`verify` 必须输出：

```
[verify] ✅ 6 个 gate 已定义且默认值为 1（含模块级读取）
```

序列内容（详见[补丁与自研算子](patches.md)）：

| 组件 | 补丁 | 作用 |
|---:|---:|---:|
| `vllm` 0.34.0 | `0001-expert-map-log-cpu` | NPU 不支持单参数 `torch.where(cond)`，`ExpertMapManager` 日志路径改在 CPU 上算 |
| `vllm-ascend` v0.34 | `0202-limit-core-num` | 可选：多流 vector 核预算（默认关） |
| 同上 | `0401-wo-a-2d-nz-fix` | 修 `weight_nz_mode=2` 在 TP8 下的 `aclnnMatmulWeightNz EZ1001` |
| 同上 | `0402-engram-wkv-tp` | `engram.wkv` 按 TP8 切片（MatMul 547 → ≈40 µs，+0.52 GiB KV/die） |
| 同上 | `0403-triton-slot-mapping-qnorm-fuse` | A3 槽位映射核 + `q_norm` 融合（每步 kernel 2,325 → 1,669） |
| 同上 | `0404-a3-async-device-metadata` | A3 设备元数据外置事件异步流 |
| 同上 | `0405-megamoe-shared-overlap` | 可选，不在 `series.conf` 内；放开 `fused_mc2=1/2` 的共享专家重叠 |

`apply` 除了 `git apply`，还会把 gate 源码默认值固化为 `1`——因为 worker 由
`VLLM_WORKER_MULTIPROC_METHOD=spawn` 拉起，**不继承父进程的 `os.environ`**：

| 位置 | 改动 |
|---:|---:|
| `vllm_ascend/envs.py` | 6 个 `_strict_binary_env("GATE")` → `..., "1"` |
| `engram/layer.py`、`model.py` | `VLLM_ASCEND_V41_ENGRAM_WKV_TP` 默认 `1`（两处必须同步） |
| `indexer.py`、`token_dispatcher.py` | QLI / mask-range gate 默认 `1` |

回滚：

```bash
DSV41_ROOTFS="$PWD/rootfs034" bash scripts/apply_patches.sh revert --force
```

> 回滚只把补丁涉及的文件恢复到 rootfs 内 git HEAD。若 rootfs 不是 git 工作树，需重新解包。

---

## 5. HDK 兼容：CAMN 9.3 HCCL 与宿主驱动

**症状**：引擎初始化在 `determine_available_memory`（DP 组 allgather ≈165 MB）崩溃：

```
AI CPU kernel execution failed, device_id=0, soName=libccl_kernel.so,
funcName=RunAicpuRpcSrvLaunchV2, kernelName=RunAicpuRpcSrvLaunchV2_allgather
rtMemcpyAsync execution failed, reason=aicpu exception (ERR02005 DIST internal error)
```

**根因**：CAMN 9.3 自带的 HCCL 与宿主 HDK 25.2.1 在 **>≈40 MiB** 的集合通信报文上不兼容
（40 MiB 正常，80/160 MiB 崩溃或挂死），与 BAT、`HCCL_BUFFSIZE`、
`HCCL_OP_EXPANSION_MODE` 都无关。用 `scripts/tests/hccl_collective.py` 可在真实服务环境里复现。

**解法**：把 CAMN **9.2** 的 HCCL 库前置到 `LD_LIBRARY_PATH`（CAMN 9.3 继续提供 toolkit / ops /
`cann_ops_transformer`）：

```bash
# 17 个库：libhccl* libhcomm libhcom_* libes_hccl libra* librs libccl_dpu
mkdir -p third_party/hccl-9.2-libs
ln -sf /path/to/cann-9.2.0/lib64/{libhccl*,libhcomm*,libhcom_*,libes_hccl,libra*,librs*,libccl_dpu} \
  third_party/hccl-9.2-libs/
# 也可以指到任何已准备好的兼容库目录
export DSV41_HCCL_LIB_DIR=/path/to/hccl-compatible-libs
```

只要 `third_party/hccl-9.2-libs/` 存在，`serve.sh` 会自动设置 `DSV41_HCCL_LIB_DIR`。

> 踩坑记录：只挑 `libhccl*` 子集会在 torch_npu 导入期连环报缺符号
> （`g_taskExpMemMap` → `RaCtxUpdateCi` → `RaHdcCtxQpBind` → `RaPeerCtxQpBind` → `RsCtxQpUnbind`），
> 必须把 `libra*` / `librs*` / `libccl_dpu` 一并纳入。

判定点：`scripts/tests/hccl_collective.py` 在 8 卡全量 allgather 165 MiB 上通过。

---

## 6. 只读预检

```bash
bash scripts/doctor.sh                 # 架构/NPU、rootfs 与执行位、权重分片、补丁、端口、API key
DSV41_PROBE=1 bash scripts/serve.sh # 真正 import torch_npu / vllm_ascend，打印 npo_op_ok / cann_ops_transformer
```

`serve.sh` 在起服前还会做三件事：检查 `rootfs034/vllm-workspace/vllm-ascend` 是否存在、
把 `DSV41_ROOTFS` 指到 `rootfs034`、把下面第 7 节的全部默认值 export 出来。

---

## 7. 关键启动参数（`scripts/serve.sh` 默认值）

| 参数 / env | 值 | 作用 |
|---:|---:|---:|
| `DSV41_DP` / `DSV41_TP` | `2` / `8` | 16 die = DP2 × TP8（EP16） |
| `DSV41_MAX_MODEL_LEN` | `1048576` | 1M 上下文 |
| `DSV41_MAX_NUM_BATCHED_TOKENS` | `16384` | prefill 批大小；激活峰值 ≈8.2 GiB |
| `DSV41_MAX_NUM_SEQS` | `32` | 与图桶上限对齐 |
| `DSV41_GPU_MEM_UTIL` | **`0.93`** | 可用 KV ≈13.09 GiB/die（余 ≥1.82 GiB 物理空闲） |
| `DSV41_SPEC_TOKENS` | `5` | DSpark `K=5`（训练块大小） |
| `DSV41_ADAPTIVE_VERIFY` | `1` | 自适应验证（唯一直接抬接受率的开关） |
| `DSV41_NO_SWA_BOUNDED_REPLAY` | `1` | **必须**：否则 ~2K 长 prompt 只输出 1 token |
| `DSV41_FUSED_MC2` | `3` | MegaMoE + 共享专家融合 |
| `DSV41_SHARED_EXPERT_DP` | `true` | `fused_mc2=3` 在 TP>1 下的必需前提 |
| `DSV41_MULTISTREAM_SHARED_EXPERT` | `0` | 与 `fused_mc2` 互斥，须为 0 |
| `DSV41_FLASHCOMM1` | `1` | FlashComm1（TP8 上做 SP MoE） |
| `DSV41_WEIGHT_NZ_MODE` | `2` | `wo_a` 也走 NZ（依赖 `0401`） |
| `DSV41_ENGRAM_OVERLAP` | `0` | Engram 查表改为同步（2026-12-14 起），规避与满核 `MegaMoe` 的跨流 AIV 死锁（[事故分析](ops-incidents-2026-12-14.md)） |
| `DSV41_DISABLE_COMPILE_CACHE` | `1` | 不复用磁盘 AOT 缓存（`dspark_head` 新编译仅 ≈1.4 s） |
| `VLLM_ASCEND_V41_{ENGRAM_WKV_TP,QNORM_FUSE,TRITON_SLOT_MAPPING,A3_ASYNC_METADATA}` | `1` | 0402/0403/0404 的运行时 gate |
| `DSV41_HCCL_BUFFSIZE` / `_OP_EXPANSION_MODE` | `512` / `AIV` | 通信缓冲 / 集合通信展开下沉到 Vector Core |
| `DSV41_LB_MODE` | `external`（配置里） | prefix router `:8021` + rank API `:8022/8023` |
| `DSV41_KV_POOL` | `1` | 外部 KV 池（MemCache，`host_shm`） |

任何一项都可以用环境变量覆盖，例如 `DSV41_GPU_MEM_UTIL=0.90 bash scripts/serve.sh`。

---

## 8. 可选：DispatchV2 OPP 覆盖层

`MoeDistributeDispatchV2` 在 `--cce-auto-sync=off` 下用错了流水线同步事件
（`S_V` 应为 `S_MTE3`），导致 `PIPE_MTE3` 抢读未写入的 `outCountLocal`、污染 `ep_recv_counts`，
最终在下游 `MoeDistributeCombineV2` 越界访存（`EZ9999` → `ERR02005` 级联退出）。
本仓库提供非侵入式的 **OPP 覆盖层** 修法：

```bash
bash scripts/build_dispatch_v2_fix.sh          # 运行中的服务也可执行，约 40s
```

它用 CAMN 9.3 自带的 `ascopc` 工具重编两个 `MoeDistributeDispatchV2*.o`（BF16→INT8 / BF16→BF16），
把产物软链成 `state/opp-dispatch-v2-fix/` 覆盖层并写
`.dispatch_v2_s_mte3_fix.stamp`；**不改动 `rootfs034/`**，因此共享同一 rootfs 的运行实例不受影响。

`serve.sh` 检测到 stamp 会自动设置 `DSV41_ASCEND_OPP_PATH` 并启用；也可手动指定：

```bash
DSV41_ASCEND_OPP_PATH=/path/to/overlay bash scripts/serve.sh
```

验证：ELF 的 `FUNC` 符号与大小与基线完全一致（只改同步事件目标，无额外指令）；
16-die 引擎日志里 E3 断言的源码路径指向重编后的内核，且 8K 步长无退化。

---

## 9. 可选：自研 A3 融合算子（`HcPre v8` + `HcPostAivFast`）

两个算子把 A3 上最贵的两个逐层小算子换成 AscendC 纯 AIV 实现，并**联合重编**同一个
`libcust_opmaster_rt2.0.so`（host tiling 库）：

| 算子 | 源码 | 适用 batch | 收益（单次调用） |
|---:|---:|---:|---:|
| `HcPre v8` | `scripts/patches/vllm-ascend-v0.34/hc_pre_a3/hc_pre_aiv48.h` | `bs ≤ 12` | 35.84 → **17.57 µs**（`bs=1`，2.04×） |
| `HcPostAivFast` | `scripts/patches/vllm-ascend-v0.34/hc_post_a3/hc_post_aiv_fast.h` | `bs ≤ 16` | 5.04 → **2.27 µs**（`bs=1`，2.22×） |

安装（**必须先停服**；脚本会检测运行中的 vLLM 并拒绝执行，自动备份 `.orig`）：

```bash
STOP=1 bash scripts/serve.sh                      # 先确认 watchdog 不会把旧版拉回来
bash scripts/build_hc_pre_a3_opt.sh  --install-rootfs "$PWD/rootfs034"   # 先装 HcPre v8
bash scripts/build_hc_post_a3_opt.sh --install-rootfs "$PWD/rootfs034"   # 再联合重编（含 HcPre v8）
bash scripts/serve.sh
```

只编译产物、不碰 rootfs034（可在线做）：`bash scripts/build_hc_post_a3_opt.sh --out-dir /tmp/out`。

回退（同样须先停服）：

```bash
# 只退 HcPost，保留 HcPre v8 与 T1-C 全套开关
bash scripts/build_hc_post_a3_opt.sh --revert-hcpost-rootfs "$PWD/rootfs034"
# 连 HcPre v8 一起退到原版 T1-C
bash scripts/build_hc_pre_a3_opt.sh  --revert-rootfs "$PWD/rootfs034"
bash scripts/serve.sh
```

`bs > 16` 的 batch 会自动回退原版 `TILING_KEY=0` 路径，精度与上游一致。
紧急热替换（内核在进程启动时加载）可用 `ALLOW_LIVE_ROOTFS=1`，但不建议在生产上用。

---

## 10. 启动与验收

```bash
bash scripts/serve.sh              # 后台起服（= make serve）
bash scripts/serve.sh run          # 前台（调试看完整错误）
STATUS=1 bash scripts/serve.sh     # 状态 / 就绪
tail -f logs/serve_*.log
```

首次启动约 **6 分钟**（权重加载 ≈5 min + 引擎初始化 / KV cache / 图捕获 ≈1 min）。
external 模式下会同时拉起 `prefix_router.py`（8021）、DP supervisor（8020）与两个 rank API
（8022 / 8023）。就绪判定以 router 的 `/health` 为准——两个 rank 都健康才返回 200：

```bash
curl --noproxy '*' -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8021/health
curl --noproxy '*' http://127.0.0.1:8021/router/stats -H "Authorization: Bearer $DSV41_API_KEY"
python3 tests/smoke_test.py          # [PASS] (reasoning parser active)
```

压测（参考值见[性能变更日志](performance-changelog.md)）：

```bash
# 单流：4 个 prompt 档位（≈2.0K / 8.2K / 16.4K / 32.9K），每档 1 warmup + 3 发取中位
# --prompt-repeat 只接受单个整数，因此分档用循环（make bench 同一套参数）
for r in 13 52 104 200; do
  python3 scripts/bench_stream.py --base-url http://127.0.0.1:8022 --prompt-repeat "$r" --max-tokens 256 --warmup 1 --repeats 3 --spec-k 5
done
# 单档等价写法：make bench ARGS='--prompt-repeat 13 --repeats 3'
# 双前缀并发（make bench-dual 转发同一组参数）
make bench-dual ARGS='--prompt-repeat 11 --max-tokens 256 --concurrency 2,4,8,16,32,64 --repeats 5 --strict'
```

---

## 11. 生产托管

```bash
bash scripts/watchdog.sh start        # = make watchdog-start
bash scripts/watchdog.sh status
```

`watchdog.sh start` 会自动发现 pid 文件丢失但仍在运行的实例，避免重复启动；
`serve.sh` / `serve.sh` 默认也会拒绝在已占用端口上再起一个实例（`DSV41_ALLOW_MULTI=1` 关闭）。

| 情况 | 动作 |
|---:|---:|
| `/health` 200 | 每 30 s 复检 |
| 进程在但 `/health` 异常 | 宽限 180 s（加载 / 抖动），仍异常则重启 |
| 进程消失 | 立即清理残留并重启 |
| 启动阶段退出 | 120 s 内快速判定失败，冷却后重试 |
| 重启后 3600 s 仍未就绪 | 冷却 120 s 后重试，不放弃 |

日志 `logs/watchdog.log`（10 MB 轮转，保留 5 份）；PID 在 `$DSV41_PID_DIR` 下。
停止：

```bash
bash scripts/watchdog.sh stop     # 只停 watchdog
STOP=1 bash scripts/serve.sh   # 停服务（含残留清理）
bash scripts/kill_vllm.sh         # watchdog + 服务 + NPU worker 全清
```

systemd（可选，开机自启）：

```bash
sudo cp systemd/dsv41-watchdog.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now dsv41-watchdog
```

单元假定仓库位于 `/opt/vllm-ascend-deepseek-v41-a3`、配置位于 `/etc/dsv41.env`，按实际路径修改后再装。

---

## 12. 回滚矩阵

由浅到深，每一级都只需一条命令，且都不需要重新解包：

| 级别 | 操作 | 恢复到 |
|---:|---:|---:|
| 1 | `bash scripts/build_hc_post_a3_opt.sh --revert-hcpost-rootfs "$PWD/rootfs034"` | 只退 `HcPostAivFast`，保留 `HcPre v8` + T1-C |
| 2 | `bash scripts/build_hc_pre_a3_opt.sh --revert-rootfs "$PWD/rootfs034"` | 退到原版 `HcPre`（T1-C 全套开关仍在） |
| 3 | `DSV41_GPU_MEM_UTIL=0.90 bash scripts/serve.sh` | 退 `0.93` KV 扩容（回到 ≈11.25 GiB/die） |
| 4 | 逐个 `VLLM_ASCEND_V41_*` / `DSV41_WEIGHT_NZ_MODE` / `DSV41_ENGRAM_OVERLAP` 置 0 | 退 T1-C 的补丁级优化 |
| 5 | `DSV41_ASCEND_OPP_PATH='' bash scripts/serve.sh` | 退 DispatchV2 OPP 覆盖层 |
| 6 | `DSV41_KV_POOL=0 bash scripts/serve.sh` | 关闭外部 KV 池（纯 HBM prefix cache） |

每次回滚后都按第 10 节重新验收（`/health`、`smoke_test.py`、一档单流压测）。

---

## 13. 升级与重建

| 场景 | 操作 |
|---:|---:|
| 重建 rootfs | `bash scripts/setup_rootfs.sh --rootfs "$PWD/rootfs034" --force --tag v0.34.0rc1-a3`，然后重新 `apply_patches.sh apply` |
| 换镜像 tag | `TAG=<new> bash scripts/setup_rootfs.sh --rootfs "$PWD/rootfs-<new>"`；补丁可能需重新生成 |
| 更新权重 | 替换权重目录但**保持路径不变**，否则接受一次完整冷启动 |
| 改补丁 | 编辑 `scripts/patches/...`，删 `<rootfs>/vllm-workspace/vllm-ascend/.patches-applied` 后重新 `apply` |
| 升级 vLLM Ascend | 重新核对补丁上下文：`apply_patches.sh check` 会提前暴露冲突 |

---

## 14. 上线检查清单

- [ ] `npu-smi info` 全部健康，启动前无残留 `VLLMWorker_DP`
- [ ] 权重 139 个 shard 完整，`config.json` 可读
- [ ] `setuprootfs.sh` 校验通过，`.dsv41-image` 的 digest 与预期一致
- [ ] `apply_patches.sh verify` 报 6 个 gate 默认值为 1（含 `model.py`）
- [ ] `third_party/hccl-9.2-libs/`（或 `DSV41_HCCL_LIB_DIR`）就位，`hccl_collective.py` 通过
- [ ] `DSV41_PROBE=1 bash scripts/serve.sh` 打印 `npo_op_ok=True` / `cann_ops_transformer=True`
- [ ] `scripts/doctor.sh` 无失败项
- [ ] `DSV41_API_KEY` 已设为强随机值
- [ ] `/health` = 200，`tests/smoke_test.py` PASS
- [ ] 压测吞吐与[性能变更日志](performance-changelog.md)第 10 节同量级
- [ ] `npu-smi` 物理 HBM 余量 ≥1.5 GiB（`0.93` 的安全线）
- [ ] watchdog 已启动，日志无反复重启
- [ ] 服务只监听本机 / 内网地址，未直接监听不可信网络

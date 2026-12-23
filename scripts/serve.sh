#!/usr/bin/env bash
# =============================================================================
# serve.sh — start / stop / inspect the DeepSeek-V4.1-Flash-1214-W8A8-Ascend server
#
# Single entrypoint for the vLLM Ascend v0.34.0rc1 stack:
#   * vLLM Ascend v0.34.0rc1 (DSV41_RUNTIME=native rootfs034, or =docker container)
#   * DP2 / TP8 on one 8-card A3 node (16 dies), expert parallel
#   * Model Runner V2 + DSpark speculative decoding (K=5)
#   * FULL_DECODE_ONLY ACL graph with 6N-sized buckets
#   * 1M context, prefix caching, engram CPU offload / DP shared memory,
#     prompt_tokens_details in usage
#   * optional Bearer-token authentication (--api-key)
#
# Usage:
#   bash scripts/serve.sh                 # start in background
#   bash scripts/serve.sh run             # start in foreground (debug)
#   STOP=1 bash scripts/serve.sh          # stop this deployment (never other NPU jobs)
#   STATUS=1 bash scripts/serve.sh        # show status / readiness
#   DSV41_PROBE=1 bash scripts/serve.sh   # import the stack, print versions, exit
#
# First run on a fresh node:
#   bash scripts/setup_rootfs.sh --tag v0.34.0rc1-a3   # see scripts/setup_rootfs.sh
#   bash scripts/apply_patches.sh apply                 # vllm-ascend-v0.34 + vllm-0.34.0
#
# With DSV41_RUNTIME=docker the start path re-executes itself inside the
# container (scripts/container.sh); STOP/STATUS always run on the host.
# Prefer scripts/watchdog.sh for unattended operation.
# =============================================================================
set -Eeuo pipefail

SELF_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJ_ROOT=$(cd "$SELF_DIR/.." && pwd)

# ---- v0.34.0rc1 rootfs ------------------------------------------------------
# The v0.34.0rc1 stack lives in its own extracted rootfs (rootfs034/). Override
# DSV41_ROOTFS to reuse a tree that was extracted elsewhere.
export DSV41_ROOTFS="${DSV41_ROOTFS:-$PROJ_ROOT/rootfs034}"

# ---- HCCL compatibility shim -----------------------------------------------
# The CANN 9.3 HCCL shipped in v0.34.0rc1 crashes against host driver HDK 25.2.1
# for collectives larger than ~40 MiB (AICPU exception in
# RunAicpuRpcSrvLaunchV2_allgather, which kills engine init inside
# determine_available_memory). The CANN 9.2 HCCL runs the same collectives fine,
# so the optional third_party/hccl-9.2-libs tree shadows only the
# LD_LIBRARY_PATH prefix; CANN 9.3 keeps providing the toolkit, ops and
# cann_ops_transformer. Verified by scripts/tests/hccl_collective.py.
if [ -z "${DSV41_HCCL_LIB_DIR:-}" ] && [ -d "$PROJ_ROOT/third_party/hccl-9.2-libs" ]; then
  DSV41_HCCL_LIB_DIR="$PROJ_ROOT/third_party/hccl-9.2-libs"
fi
export DSV41_HCCL_LIB_DIR

# ---- default model deployment: DeepSeek-V4.1-Flash-1214 (W8A8) -------------
# 1214-W8A8 is the default deployment of this repo. Its model-level env file
# carries the weight path, served name, quantization, capacity, KV-pool switch,
# env patches (libatb.so / libascend_hal.so) and HCCL expansion mode. Override
# DSV41_MODEL_ENV to another file (or /dev/null) before starting serve.sh to use a
# different model configuration; scripts/serve_1017.sh does that for the
# 1017-W8A8 rollback.
: "${DSV41_MODEL_ENV:=$PROJ_ROOT/config/dsv41-1214.env}"
if [ -f "$DSV41_MODEL_ENV" ]; then
  set -a
  # shellcheck source=config/dsv41-1214.env
  . "$DSV41_MODEL_ENV"
  set +a
fi

# shellcheck source=common.sh
. "$SELF_DIR/common.sh"

# ---- tunables (override via environment or config/*.env) --------------------
# The defaults below are the v0.34.0rc1 tuning round (T1-C / T2 / P1); every one
# of them can still be overridden from the environment or config/*.env.
: "${DSV41_KV_POOL:=1}"                 # external KV pool on; DSV41_KV_POOL=0 disables it
: "${DSV41_DP:=2}"
: "${DSV41_TP:=8}"
: "${DSV41_MAX_MODEL_LEN:=1048576}"
: "${DSV41_MAX_NUM_BATCHED_TOKENS:=16384}"
: "${DSV41_MAX_NUM_SEQS:=32}"
# 0.93 lifts the hot KV per die from 11.25 to 13.09 GiB (+16.4%) on an 8-card A3
# node (DP2/TP8, 32K + c=64 stress) while keeping >= 1.82 GiB/die physical HBM
# free (63,671 / 65,536 MB).
: "${DSV41_GPU_MEM_UTIL:=0.93}"
: "${DSV41_BLOCK_SIZE:=128}"
: "${DSV41_SPEC_TOKENS:=5}"
: "${DSV41_SPEC_DISABLE:=0}"   # 1 = launch without --speculative-config (diagnostics)
: "${DSV41_USE_V2:=1}"
: "${DSV41_ENABLE_PREFIX_CACHING:=1}"
: "${DSV41_ENABLE_EXPERT_PARALLEL:=1}"
: "${DSV41_ENABLE_PROMPT_TOKENS_DETAILS:=1}"    # usage.prompt_tokens_details.cached_tokens
: "${DSV41_OFFLINE:=1}"                         # never reach out to model hubs / usage-stat servers
: "${DSV41_SAFETENSORS_LOAD_STRATEGY:=lazy}"
: "${DSV41_LOADER_THREADS:=128}"
# v0.34 adds --load-format bigtensorloader: it snapshots the per-rank
# post-processed device weights once and restores them via mmap+batched H2D on
# later restarts (release notes: 2x-7.7x faster load_model). Empty = upstream
# default loader.
: "${DSV41_LOAD_FORMAT:=}"
: "${DSV41_LOADER_JSON:=}"
: "${DSV41_ENGINE_READY_TIMEOUT_S:=36000}"
# NPU allocator mode. expandable_segments avoids fragmentation but is known to
# interact badly with some CANN/HDK pairs (aicpu exception inside
# rtMemcpyAsync during the available-memory probe); tune freely.
: "${DSV41_ALLOC_CONF:=expandable_segments:True}"
# HCCL library override. Empty = use the CANN bundled HCCL. Set to a directory
# that holds an older libhccl*.so set when the CANN HCCL disagrees with the
# host kernel driver: with CANN 9.3 + HDK 25.2.1 the bundled HCCL dies with
# "aicpu exception / RunAicpuRpcSrvLaunchV2_allgather" for collectives above
# ~40 MiB, while the CANN 9.2 HCCL set runs them fine.
: "${DSV41_HCCL_LIB_DIR:=}"
# HCCL 通信缓冲（MB）。每 rank 两份常驻 HBM：1024 比 HCCL 默认 200 多吃约
# 1.6 GiB/die，曾把 Available KV cache 压到 5.12 GiB（< 1M 上下文需要的
# 5.56 GiB）导致起服失败。512 可回收约 1 GiB，KV 回到 ~6.1 GiB；decode 报文
# 落在 HCCL 固定延迟区，实测 ms/step 基本不变。
: "${DSV41_HCCL_BUFFSIZE:=512}"
: "${DSV41_HCCL_OP_EXPANSION_MODE:=AIV}"
: "${DSV41_TOKENIZER_MODE:=deepseek_v41}"
: "${DSV41_REASONING_PARSER:=deepseek_v41}"
: "${DSV41_TOOL_CALL_PARSER:=deepseek_v41}"
: "${DSV41_CUDAGRAPH_MODE:=FULL_DECODE_ONLY}"
: "${DSV41_CUDAGRAPH_SIZES:=1,2,4,6,8,12,16,18,24,30,32,40,48,54,56,64,72,78,80,88,96,102,104,112,120,126,128,136,144,150,152,160,168,174,176,184,192}"
: "${DSV41_EXTRA_SERVE_ARGS:=}"
: "${DSV41_ENGRAM_DP_SHARED:=true}"
: "${DSV41_ENGRAM_USE_THP:=0}"   # THP-backed private Engram tables (needs dp_shared_memory=false)
# ---- v0.34.0rc1 performance switches (T1-C / T2 / P1 defaults ON) ----------
# Every knob below stays opt-out: set it to 0 (or "") to fall back to upstream
# behaviour. Measured on an 8-card A3 node (DP2/TP8, KV pool on, DSpark K=5)
# with patches 0401-0405, T1-C set vs the E1 baseline:
#   * step latency  : 28.80-29.59 -> 26.39-26.63 ms/step (-8.5% ~ -10.0%)
#   * single stream : 2K 133.6 -> 153.2 (+14.7%), 8K 143.3 -> 150.5, 16K 139.1 -> 145.5 tok/s
#   * warm TTFT     : 327-343 -> 170-205 ms (-40% ~ -48%)
#   * cold TTFT 2K  : 398 -> 206 ms (-48%) | 8K 892 -> 635 ms (-29%) | 16K 2042 -> 1401 ms (-31%)
#   * dual conc agg : c2 262.5 (+16%), c4 456.6 (+18%), c8 831.9 (+31%), c16 1484.6 (+33%)
#   * Available KV  : 10.26 -> 11.26 GiB/die (+1.00 GiB/die)
# DISABLE_COMPILE_CACHE=1 avoids reloading a corrupted dspark_head AOT cache
# (a stale key dropped acceptance to 4-21% / 42 tok/s; a fresh compile is ~1.4 s).
: "${DSV41_QUANTIZATION:=ascend}"               # ascend | deepseek_v4_fp8 | ...
: "${DSV41_ENABLE_CPU_BINDING:=1}"
: "${DSV41_NPUGRAPH_EX:=1}"                     # AOT graph exec (enable_npugraph_ex)
: "${DSV41_STATIC_KERNEL:=0}"                   # capture-time static kernel (set SUPER_KERNEL=0 on A3)
: "${DSV41_SUPER_KERNEL:=0}"                    # A3 AclskOptimize 500001 hangs if inherited True from STATIC_KERNEL
: "${DSV41_STATIC_KERNEL_WORKDIR:=}"            # local writable workdir for static_kernel outputs & install cache
: "${DSV41_STATIC_KERNEL_FAST_RELOAD:=1}"       # 1 = enable 0008 preinstalled snapshot fast-reload (~0.7s)
: "${DSV41_NUM_GPU_BLOCKS_OVERRIDE:=}"          # optional fixed KV block count to avoid +-1 block cache busting
: "${DSV41_MULTISTREAM_SHARED_EXPERT:=0}"       # must be 0 when fused_mc2=3
: "${DSV41_FUSED_MC2:=3}"                        # "" | 1 | 2 | 3 (MegaMoE)
: "${DSV41_SHARED_EXPERT_DP:=true}"                 # "" | true | false
: "${DSV41_WEIGHT_NZ_MODE:=2}"                   # "" | 0 | 1 | 2  (A3 wo_a NZ layout)
# Keep Engram synchronous on A3 (matches upstream ascend_config.py A3 default):
# multistream_engram_overlap=true runs TP=8 HCCL AIV AllGather on _engram_prepare_stream
# concurrently with Layer 0 MegaMoe (blockDim=24 -> 48/48 AIV cores + SyncAll<true>()),
# causing a cross-stream AIV core-starvation AB-BA deadlock (see docs/ops-incidents-2026-12-14.md).
: "${DSV41_ENGRAM_OVERLAP:=0}"                   # "" | 0 | 1 (multistream_engram_overlap)
: "${DSV41_QUANT_ALLREDUCE:=}"                  # "" | 0 | 1 (quantized all-reduce)
: "${DSV41_ASYNC_SCHEDULING:=0}"                # --async-scheduling
: "${DSV41_NO_SWA_BOUNDED_REPLAY:=1}"           # --no-swa-bounded-replay
: "${DSV41_ADAPTIVE_VERIFY:=1}"                 # DSpark adaptive verification (default on)
: "${DSV41_MC2_COMM_ALG:=}"                  # "" | fullmesh | hierarchy | fullmesh_v2 (A3)
: "${DSV41_KV_NZ:=}"                         # MLA KV cache NZ layout
: "${DSV41_COMBINE_QUANT_MODE:=}"            # 0 | 2 | 3 | 4 (MC2 combine comm quant)
: "${DSV41_PREFILL_MC2:=}"                   # "" | 0 | 1 (MC2 up to 4096 tokens during prefill)
: "${DSV41_FLASHCOMM1:=1}"                    # "" | 0 | 1 (FlashComm1 / SP MoE)
: "${DSV41_ASCEND_OPP_PATH:=}"               # optional OPP overlay dir (e.g. patched DispatchV2)
# S_MTE3-patched MoeDistributeDispatchV2 overlay: scripts/build_dispatch_v2_fix.sh
# writes it under state/ and drops .dispatch_v2_s_mte3_fix.stamp; when the stamp
# is present the overlay is enabled automatically (measured 0% perf cost).
_DSV41_OPP_OVERLAY="${DSV41_STATE_DIR:-$PROJ_ROOT/state}/opp-dispatch-v2-fix"
if [ -z "${DSV41_ASCEND_OPP_PATH:-}" ] && [ -f "$_DSV41_OPP_OVERLAY/.dispatch_v2_s_mte3_fix.stamp" ]; then
  DSV41_ASCEND_OPP_PATH="$_DSV41_OPP_OVERLAY"
fi
unset _DSV41_OPP_OVERLAY
: "${DSV41_DISABLE_COMPILE_CACHE:=1}"        # 1 = export VLLM_DISABLE_COMPILE_CACHE=1 (avoids broken dspark AOT reload)
: "${DSV41_ADDITIONAL_JSON:=}"                  # full override of --additional-config
: "${DSV41_COMPILATION_EXTRA:=}"                # extra keys merged into --compilation-config
: "${DSV41_SPEC_EXTRA:=}"                       # extra keys merged into --speculative-config

: "${DSV41_LB_MODE:=internal}"                 # internal | external
: "${DSV41_DP_BASE_PORT:=$((DSV41_PORT + 1))}"  # rank0 port (external mode)
: "${DSV41_DP_SUPERVISOR_PORT:=$((DSV41_PORT - 1))}"
: "${DSV41_KV_EVENTS:=1}"
: "${DSV41_KV_EVENTS_BASE_PORT:=5557}"
: "${DSV41_ROUTER_SCRIPT:=$SELF_DIR/prefix_router.py}"
: "${DSV41_ROUTER_LOG:=$DSV41_RESULTS/router.log}"
: "${DSV41_ROUTER_MAX_SKEW:=8}"                # affinity spill bound (both policies)
# cost (default): score ranks in tokens - uncached prompt + queued prefill + KV saturation.
# legacy: longest prefix wins unless the active-request gap exceeds DSV41_ROUTER_MAX_SKEW.
: "${DSV41_ROUTER_POLICY:=cost}"
: "${DSV41_ROUTER_KV_HIGH:=0.90}"               # KV usage (0-1) at which a rank counts as saturated
: "${DSV41_ROUTER_SAT_PENALTY:=32768}"          # tokens added to a saturated / queueing rank's score
: "${DSV41_ROUTER_PREFILL_WEIGHT:=0.5}"         # weight of prompt tokens already queued for prefill
: "${DSV41_ROUTER_LOAD_INTERVAL:=2}"            # seconds between /metrics scrapes (0 disables)

RUN_ID="dsv41w8a8v034-$(date +%Y%m%d_%H%M%S)"
LOG_FILE="$DSV41_RESULTS/serve_${RUN_ID}.log"

stop_router() {
  local pid
  pid=$(dsv41_find_router_pid || true)
  if [ -n "$pid" ]; then
    echo "[serve] 停止 router pid=$pid"
    kill "$pid" 2>/dev/null || true
    for _ in $(seq 1 10); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
    kill -9 "$pid" 2>/dev/null || true
  fi
  rm -f "$DSV41_ROUTER_PID_FILE"
}

start_router() {
  local i
  local -a rargs=(--listen "$DSV41_PORT" --host "$DSV41_HOST" --model "$DSV41_SERVED_NAME"
    --block-size "$DSV41_BLOCK_SIZE" --max-skew "$DSV41_ROUTER_MAX_SKEW"
    --policy "$DSV41_ROUTER_POLICY" --kv-high "$DSV41_ROUTER_KV_HIGH"
    --sat-penalty "$DSV41_ROUTER_SAT_PENALTY" --prefill-weight "$DSV41_ROUTER_PREFILL_WEIGHT"
    --load-interval "$DSV41_ROUTER_LOAD_INTERVAL")
  for i in $(seq 0 $((DSV41_DP - 1))); do
    rargs+=(--upstream "http://127.0.0.1:$((DSV41_DP_BASE_PORT + i))")
    if [ "$DSV41_KV_EVENTS" = "1" ]; then
      rargs+=(--kv-events "tcp://127.0.0.1:$((DSV41_KV_EVENTS_BASE_PORT + i))")
    fi
  done
  if [ -f "$DSV41_ROUTER_LOG" ] && [ "$(stat -c%s "$DSV41_ROUTER_LOG" 2>/dev/null || echo 0)" -gt 10485760 ]; then
    mv -f "$DSV41_ROUTER_LOG" "$DSV41_ROUTER_LOG.1"
  fi
  echo "[serve] 启动 prefix-aware router: 0.0.0.0:$DSV41_PORT -> $(for i in $(seq 0 $((DSV41_DP - 1))); do printf 'rank%d=127.0.0.1:%d ' "$i" "$((DSV41_DP_BASE_PORT + i))"; done)"
  echo "[serve] router policy=$DSV41_ROUTER_POLICY kv_high=$DSV41_ROUTER_KV_HIGH sat_penalty=$DSV41_ROUTER_SAT_PENALTY prefill_weight=$DSV41_ROUTER_PREFILL_WEIGHT load_interval=${DSV41_ROUTER_LOAD_INTERVAL}s"
  nohup "$PY" "$DSV41_ROUTER_SCRIPT" "${rargs[@]}" >> "$DSV41_ROUTER_LOG" 2>&1 &
  echo $! > "$DSV41_ROUTER_PID_FILE"
  echo "[serve] router pid=$(cat "$DSV41_ROUTER_PID_FILE") 日志=$DSV41_ROUTER_LOG"
}

# ---- stop / status ---------------------------------------------------------
if [ "${STOP:-0}" = "1" ]; then
  pid=$(dsv41_find_serve_pid || true)
  if [ -n "$pid" ]; then
    echo "[serve] 停止 pid=$pid"
    kill "$pid" 2>/dev/null || true
    for _ in $(seq 1 30); do
      kill -0 "$pid" 2>/dev/null || break
      sleep 2
    done
    kill -9 "$pid" 2>/dev/null || true
  else
    echo "[serve] 无运行实例"
  fi
  stop_router
  dsv41_cleanup_residual
  if [ "$DSV41_KVPOOL_STOP_WITH_SERVE" = "1" ]; then
    bash "$SELF_DIR/kvpool.sh" stop || true
  elif [ "$DSV41_KV_POOL" = "1" ]; then
    echo "[serve] MemCache MetaService 仍在运行；需要时: bash scripts/kvpool.sh stop"
  fi
  echo "[serve] 已停"
  exit 0
fi

if [ "${STATUS:-0}" = "1" ]; then
  pid=$(dsv41_find_serve_pid || true)
  rpid=$(dsv41_find_router_pid || true)
  if [ -n "$pid" ]; then
    echo "[serve] vLLM/DP supervisor 运行中 pid=$pid ($(ps -o etime= -p "$pid" 2>/dev/null | tr -d ' '))"
  else
    echo "[serve] vLLM 未运行"
  fi
  if [ "$DSV41_LB_MODE" = "external" ]; then
    if [ -n "$rpid" ]; then
      echo "[serve] router 运行中 pid=$rpid"
    else
      echo "[serve] router 未运行"
    fi
  fi
  curl -s --noproxy '*' --max-time 5 "http://127.0.0.1:$DSV41_PORT/health" \
    -o /dev/null -w "health: HTTP %{http_code}\n" 2>/dev/null || echo "health: 不可达"
  if [ "$DSV41_KV_POOL" = "1" ]; then
    bash "$SELF_DIR/kvpool.sh" status || true
  fi
  exit 0
fi

# ---- container runtime hand-off ----------------------------------------------
# Everything below needs the image's Python / CANN, so with DSV41_RUNTIME=docker
# it runs inside the container (no-op on the native runtime or when already inside).
dsv41_reexec_in_container "$SELF_DIR/serve.sh" "$@"

# ---- preflight -------------------------------------------------------------
dsv41_unset_proxy
mkdir -p "$DSV41_RESULTS" "$DSV41_PID_DIR"

# Refuse to go on without the v0.34.0rc1 tree: every later probe would
# otherwise fail with a confusing "no rootfs Python" message.
if [ ! -d "$DSV41_ROOTFS/vllm-workspace/vllm-ascend" ]; then
  echo "[serve] ❌ 未找到 v0.34.0rc1 rootfs: $DSV41_ROOTFS" >&2
  echo "[serve]    bash scripts/setup_rootfs.sh --rootfs \"$PROJ_ROOT/rootfs034\" --tag v0.34.0rc1-a3" >&2
  exit 1
fi

# DSV41_ROOTFS=/ (container runtime) must not produce "//usr/local/..." paths.
RFS=${DSV41_ROOTFS%/}

PYTHON_HOME_DIR=${DSV41_PYTHONHOME:-$(find "$RFS/usr/local" -maxdepth 1 -type d -name 'python3.12*' 2>/dev/null | sort -V | tail -1)}
CANN=${DSV41_CANN_HOME:-$(find "$RFS/usr/local/Ascend" -maxdepth 1 -type d -name 'cann-*' 2>/dev/null | sort -V | tail -1)}
PY="$PYTHON_HOME_DIR/bin/python3.12"

if [ -z "$PYTHON_HOME_DIR" ] || [ ! -x "$PY" ]; then
  echo "[serve] ❌ 找不到 rootfs Python: ${PYTHON_HOME_DIR:-<none>}/bin/python3.12" >&2
  echo "[serve]    先运行: bash scripts/setup_rootfs.sh；或设置 DSV41_PYTHONHOME" >&2
  exit 1
fi
if [ -z "$CANN" ] || [ ! -d "$CANN" ]; then
  echo "[serve] ❌ 找不到 CANN 目录: ${CANN:-<none>}" >&2
  echo "[serve]    设置 DSV41_CANN_HOME 指向 rootfs 内的 cann-* 目录" >&2
  exit 1
fi
if [ ! -f "$DSV41_MODEL/config.json" ]; then
  echo "[serve] ❌ 找不到模型: $DSV41_MODEL/config.json" >&2
  echo "[serve]    设置 DSV41_MODEL 指向 DeepSeek-V4.1-Flash-1214-W8A8-Ascend 权重目录" >&2
  exit 1
fi

# Refuse to silently start a second instance on the same node.
# (DSV41_PROBE=1 only imports the stack and exits, so it may run next to a live server.)
if [ "${DSV41_ALLOW_MULTI:-0}" != "1" ] && [ "${ROUTER_RESTART:-0}" != "1" ] && [ "${DSV41_PROBE:-0}" != "1" ]; then
  existing=$(dsv41_find_serve_pid || true)
  if [ -n "$existing" ]; then
    echo "[serve] ❌ 端口 $DSV41_PORT 上已有 vLLM 实例 (pid=$existing)" >&2
    echo "[serve]    先 STOP=1 bash scripts/serve.sh；确实要多实例请设 DSV41_ALLOW_MULTI=1" >&2
    exit 1
  fi
  if command -v ss >/dev/null 2>&1 && ss -ltn 2>/dev/null | grep -qE ":${DSV41_PORT}([^0-9]|$)"; then
    echo "[serve] ❌ 端口 $DSV41_PORT 已被其它进程占用:" >&2
    ss -ltnp 2>/dev/null | grep -E ":${DSV41_PORT}([^0-9]|$)" >&2 || true
    exit 1
  fi
  if ! command -v ss >/dev/null 2>&1 && command -v netstat >/dev/null 2>&1 \
     && netstat -tln 2>/dev/null | grep -qE ":${DSV41_PORT}([^0-9]|$)"; then
    echo "[serve] ❌ 端口 $DSV41_PORT 已被其它进程占用:" >&2
    netstat -tlnp 2>/dev/null | grep -E ":${DSV41_PORT}([^0-9]|$)" >&2 || true
    exit 1
  fi
fi

if [ "${DSV41_ALLOW_MULTI:-0}" != "1" ] && [ "${ROUTER_RESTART:-0}" != "1" ] && [ "${DSV41_PROBE:-0}" != "1" ] && [ "$DSV41_LB_MODE" = "external" ]; then
  for p in "$DSV41_DP_SUPERVISOR_PORT" $(seq "$DSV41_DP_BASE_PORT" $((DSV41_DP_BASE_PORT + DSV41_DP - 1))); do
    busy=0
    if command -v ss >/dev/null 2>&1; then
      ss -ltn 2>/dev/null | grep -qE ":${p}([^0-9]|$)" && busy=1
    elif command -v netstat >/dev/null 2>&1; then
      netstat -tln 2>/dev/null | grep -qE ":${p}([^0-9]|$)" && busy=1
    fi
    if [ "$busy" = 1 ]; then
      echo "[serve] ❌ external 模式端口 $p 已被占用" >&2
      exit 1
    fi
  done
fi

# Warn (do not silently disable auth) when the server would be unauthenticated.
if [ -z "$DSV41_API_KEY" ]; then
  echo "[serve] ⚠ 未设置 DSV41_API_KEY：服务将不带鉴权，请仅在可信网络内使用" >&2
fi

# ---- process environment ---------------------------------------------------
unset NPU_VISIBLE_DEVICES ASCEND_VISIBLE_DEVICES 2>/dev/null || true

# Map our tunable onto vLLM's knob. Plain `export VAR` only exports an already
# set variable, so a cold start (slow NFS weight load > 600 s default) used to
# die with "Timed out waiting for engine core processes to start".
export VLLM_ENGINE_READY_TIMEOUT_S="$DSV41_ENGINE_READY_TIMEOUT_S"
export PYTORCH_NPU_ALLOC_CONF="$DSV41_ALLOC_CONF"
# Same trap as VLLM_ENGINE_READY_TIMEOUT_S: a bare `export VAR` only exports an
# already-set variable, so DSV41_HCCL_BUFFSIZE was never applied (verified via
# /proc/<engine>/environ). Assign it explicitly.
export HCCL_BUFFSIZE="$DSV41_HCCL_BUFFSIZE"
export HCCL_OP_EXPANSION_MODE="$DSV41_HCCL_OP_EXPANSION_MODE"
[ "$DSV41_USE_V2" = "1" ] && export VLLM_USE_V2_MODEL_RUNNER=1
[ "$DSV41_DISABLE_COMPILE_CACHE" = "1" ] && export VLLM_DISABLE_COMPILE_CACHE=1

# Air-gapped nodes: the model is a local directory; stop transformers / hub /
# vLLM from probing the internet (each probe otherwise waits for a timeout).
if [ "$DSV41_OFFLINE" = "1" ]; then
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
  export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
fi

# Tag every process launched below (server, workers, router). Cleanup and
# kill_vllm.sh only touch tagged processes, never other vLLM/NPU jobs on the node.
export DSV41_PROC_TAG="$DSV41_INSTANCE_ID"

# jemalloc reduces allocator contention during long decode loops.
JEMALLOC=${DSV41_JEMALLOC:-$RFS/usr/lib/aarch64-linux-gnu/libjemalloc.so.2}
if [ -f "$JEMALLOC" ]; then
  export LD_PRELOAD="$JEMALLOC${LD_PRELOAD:+:$LD_PRELOAD}"
fi

# Optimization gates. They are also defaulted to 1 inside the patched tree
# (spawned workers do not inherit os.environ), but exporting them keeps the
# configuration self-documenting and works when running without patches.
export VLLM_ASCEND_V41_TRITON_SLOT_MAPPING="${VLLM_ASCEND_V41_TRITON_SLOT_MAPPING:-1}"
export VLLM_ASCEND_ROPE_INDEX_SELECT="${VLLM_ASCEND_ROPE_INDEX_SELECT:-1}"
export VLLM_ASCEND_V41_MOE_MASK_RANGE="${VLLM_ASCEND_V41_MOE_MASK_RANGE:-1}"
export VLLM_ASCEND_V41_O_PROJ_2D="${VLLM_ASCEND_V41_O_PROJ_2D:-1}"
export VLLM_ASCEND_V41_QLI_NO_CANDIDATE="${VLLM_ASCEND_V41_QLI_NO_CANDIDATE:-1}"
export VLLM_ASCEND_V41_ENGRAM_WKV_TP="${VLLM_ASCEND_V41_ENGRAM_WKV_TP:-1}"
export VLLM_ASCEND_V41_QNORM_FUSE="${VLLM_ASCEND_V41_QNORM_FUSE:-1}"
export VLLM_ASCEND_V41_A3_ASYNC_METADATA="${VLLM_ASCEND_V41_A3_ASYNC_METADATA:-1}"
# Optional per-stream core budget (A3 only; needs scripts/patches/vllm-ascend-v0.34/
# 0202-limit-core-num.patch applied). 0 = disabled (upstream behaviour).
# Measured on 2026-11-12: MAIN=16/AUX=32 gave +3~6% single-stream decode.
# Defaults ON (2026-11-12): measured single-stream decode 100.4-104.2 -> 105.1-106.8 tok/s
# (ms/step 40.4-41.1 -> 40.2-40.3; paired same-acceptance口径 ≈+1%) with production
# batch/seqs/bucket settings unchanged.
# Set to 0 to restore upstream behaviour.
export VLLM_ASCEND_V41_LIMIT_CORE_MAIN_AIV="${VLLM_ASCEND_V41_LIMIT_CORE_MAIN_AIV:-16}"
export VLLM_ASCEND_V41_LIMIT_CORE_AUX_AIV="${VLLM_ASCEND_V41_LIMIT_CORE_AUX_AIV:-32}"
export VLLM_ASCEND_V41_LIMIT_CORE_AIC="${VLLM_ASCEND_V41_LIMIT_CORE_AIC:-24}"

# ---- rootfs Python + CANN --------------------------------------------------
export PYTHONHOME="$PYTHON_HOME_DIR"
export PYTHONPATH="$RFS/vllm-workspace/vllm-ascend:$RFS/vllm-workspace/vllm"
# Use the concrete cann-9.2.0 directory, not the ascend-toolkit/latest symlink:
# the driver performs a host-path check that fails through the symlink.
export ASCEND_HOME_PATH="$CANN"
export ASCEND_TOOLKIT_HOME="$CANN"
export ASCEND_OPP_PATH="${DSV41_ASCEND_OPP_PATH:-$CANN/opp}"
export ASCEND_AICPU_PATH="$CANN"
export LD_LIBRARY_PATH="${DSV41_HCCL_LIB_DIR:+$DSV41_HCCL_LIB_DIR:}$CANN/lib64:$CANN/lib64/plugin/opskernel:$CANN/lib64/plugin/nnengine:$CANN/opp/built-in/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64:$RFS/usr/local/Ascend/driver/lib64:$RFS/usr/local/Ascend/driver/lib64/common:$RFS/usr/local/Ascend/driver/lib64/driver:$RFS/usr/local/lib:${LD_LIBRARY_PATH:-}"
export PATH="$CANN/bin:$PYTHON_HOME_DIR/bin:${PATH:-}"
export PYTHONPATH="$CANN/python/site-packages:$CANN/opp/built-in/op_impl/ai_core/tbe:$PYTHONPATH"

# Environment probe:  DSV41_PROBE=1 bash scripts/serve.sh
# Imports the stack with the exact serving environment (rootfs/container Python,
# CANN, host driver libs), prints versions and the visible NPU count, and exits.
# Must stay before the KV-pool bootstrap: probing must not start MetaService.
if [ "${DSV41_PROBE:-0}" = "1" ] && [ -n "${DSV41_PROBE_CMD:-}" ]; then
  # Escape hatch for debugging: run an arbitrary command with the exact serving
  # environment (used by the HCCL / collective latency probes under tests/).
  exec bash -c "$DSV41_PROBE_CMD"
fi
if [ "${DSV41_PROBE:-0}" = "1" ]; then
  exec "$PY" -c '
import importlib.util

import torch, torch_npu
print("torch", torch.__version__, "torch_npu", torch_npu.__version__)
print("npu_count", torch.npu.device_count())
import vllm, vllm_ascend
print("vllm", vllm.__version__, "vllm_ascend", getattr(vllm_ascend, "__version__", "?"))
print("cann_ops_transformer", importlib.util.find_spec("cann_ops_transformer") is not None)
# Driver/CANN smoke test: a real device op proves the host kernel driver and the
# image CANN match (a version mismatch fails here, not 15 minutes into loading).
try:
    torch.npu.set_device(0)
    x = torch.ones((512, 512), dtype=torch.float16, device="npu:0")
    y = x @ x
    # Element check, not a reduction: fp16 accumulation overflows on .sum().
    print("npu_op_ok", y[0, 0].item() == 512.0)
    print("npu_name", torch.npu.get_device_name(0))
except Exception as exc:  # noqa: BLE001 - probe reports, it does not raise
    print("npu_op_FAILED", type(exc).__name__, str(exc)[:400])
'
fi

# ---- external KV pool (AscendStoreConnector + MemCache) -------------------
# Mirrors CJYLZS/vllm-ascend-deepseek-v41-a2's kv_offload.sh: a CPU-only
# MetaService speaks memcache_hybrid over host_shm; each rank registers
# DSV41_KV_DRAM_GB of host RAM and the engine gets AscendStoreConnector with
# backend=memcache. It deliberately does NOT use Mooncake/HIXL: on this A3 node
# cross-card HIXL fails (halDeviceDisableP2P ret:17), while host_shm does not
# touch HIXL at all. The script also enforces the 0101 MRV2-preemption fix.
KVPOOL_JSON=""
if [ "$DSV41_KV_POOL" = "1" ]; then
  if ! KVPOOL_CFG=$(bash "$SELF_DIR/kvpool.sh" ensure); then
    echo "[serve] ❌ 外部 KV 池未就绪，已中止启动（修好容量/配置后重试，或 DSV41_KV_POOL=0 回滚）" >&2
    exit 1
  fi
  export MMC_LOCAL_CONFIG_PATH="$KVPOOL_CFG"
  KVPOOL_JSON='{"kv_connector":"AscendStoreConnector","kv_role":"kv_both","kv_connector_extra_config":{"backend":"memcache"}}'
fi

# ---- compose arguments -----------------------------------------------------
dsv41_json_bool() { case "$1" in 1|true|True|TRUE) printf true ;; *) printf false ;; esac; }

SPEC_JSON=$(printf '{"num_speculative_tokens":%s,"method":"dspark","enforce_eager":false' "$DSV41_SPEC_TOKENS")
[ "$DSV41_ADAPTIVE_VERIFY" = "1" ] && SPEC_JSON="$SPEC_JSON,\"enable_adaptive_verification\":true"
[ -n "${DSV41_SPEC_EXTRA// /}" ] && SPEC_JSON="$SPEC_JSON,${DSV41_SPEC_EXTRA}"
SPEC_JSON="$SPEC_JSON}"

COMP_JSON=$(printf '{"cudagraph_mode":"%s","cudagraph_capture_sizes":[%s]' "$DSV41_CUDAGRAPH_MODE" "$DSV41_CUDAGRAPH_SIZES")
[ -n "${DSV41_COMPILATION_EXTRA// /}" ] && COMP_JSON="$COMP_JSON,${DSV41_COMPILATION_EXTRA}"
COMP_JSON="$COMP_JSON}"

if [ -n "$DSV41_LOADER_JSON" ]; then
  LOADER_JSON="$DSV41_LOADER_JSON"
else
  LOADER_JSON=$(printf '{"enable_multithread_load":true,"num_threads":%s}' "$DSV41_LOADER_THREADS")
fi

# Static-kernel preflight guard: requires HcPost blacklist (vllm-ascend) and
# op_compiler OPP env isolation (torch_npu) in target rootfs.
if [ "$DSV41_STATIC_KERNEL" = "1" ]; then
  _sk_va="$RFS/vllm-workspace/vllm-ascend/vllm_ascend/compilation/static_kernel.py"
  _sk_tn=$(ls "$RFS"/usr/local/python*/lib/python*/site-packages/torch_npu/dynamo/npugraph_ex/_acl_concrete_graph/static_kernel.py 2>/dev/null | head -n 1 || true)
  if ! grep -q '"HcPost"' "$_sk_va" 2>/dev/null || [ -z "$_sk_tn" ] || ! grep -q '_sub_env\["ASCEND_OPP_PATH"\]' "$_sk_tn" 2>/dev/null; then
    echo "[serve] ⚠ rootfs ($RFS) 未安装 A3 static_kernel 补丁（HcPost blacklist / OPP env），安全回退 DSV41_STATIC_KERNEL=0" >&2
    DSV41_STATIC_KERNEL=0
    DSV41_SUPER_KERNEL=0
  fi
  unset _sk_va _sk_tn
fi

# additional-config: assembled from switches so experiments stay declarative.
ADD_FRAGS=()
[ "$DSV41_ENABLE_CPU_BINDING" = "1" ] && ADD_FRAGS+=('"enable_cpu_binding":true')
ADD_FRAGS+=("$(printf '"ascend_compilation_config":{"enable_npugraph_ex":%s,"enable_static_kernel":%s,"enable_super_kernel":%s}' \
  "$(dsv41_json_bool "$DSV41_NPUGRAPH_EX")" "$(dsv41_json_bool "$DSV41_STATIC_KERNEL")" "$(dsv41_json_bool "$DSV41_SUPER_KERNEL")")")
ADD_FRAGS+=("$(printf '"multistream_overlap_shared_expert":%s' "$(dsv41_json_bool "$DSV41_MULTISTREAM_SHARED_EXPERT")")")
[ -n "$DSV41_FUSED_MC2" ]       && ADD_FRAGS+=("\"enable_fused_mc2\":$DSV41_FUSED_MC2")
[ -n "$DSV41_SHARED_EXPERT_DP" ] && ADD_FRAGS+=("\"enable_shared_expert_dp\":$DSV41_SHARED_EXPERT_DP")
[ -n "$DSV41_WEIGHT_NZ_MODE" ]  && ADD_FRAGS+=("\"weight_nz_mode\":$DSV41_WEIGHT_NZ_MODE")
[ -n "$DSV41_ENGRAM_OVERLAP" ]  && ADD_FRAGS+=("$(printf '"multistream_engram_overlap":%s' "$(dsv41_json_bool "$DSV41_ENGRAM_OVERLAP")")")
[ -n "$DSV41_MC2_COMM_ALG" ] && ADD_FRAGS+=("\"mc2_comm_alg\":\"$DSV41_MC2_COMM_ALG\"")
[ -n "$DSV41_KV_NZ" ] && ADD_FRAGS+=("$(printf '"enable_kv_nz":%s' "$(dsv41_json_bool "$DSV41_KV_NZ")")")
[ -n "$DSV41_COMBINE_QUANT_MODE" ] && ADD_FRAGS+=("\"combine_quant_mode\":$DSV41_COMBINE_QUANT_MODE")
[ -n "$DSV41_PREFILL_MC2" ] && ADD_FRAGS+=("$(printf '"enable_prefill_mc2":%s' "$(dsv41_json_bool "$DSV41_PREFILL_MC2")")")
[ -n "$DSV41_FLASHCOMM1" ] && ADD_FRAGS+=("$(printf '"enable_flashcomm1":%s' "$(dsv41_json_bool "$DSV41_FLASHCOMM1")")")
[ -n "$DSV41_QUANT_ALLREDUCE" ] && ADD_FRAGS+=("$(printf '"quantized_all_reduce_config":{"enable":%s}' "$(dsv41_json_bool "$DSV41_QUANT_ALLREDUCE")")")
if [ -n "$DSV41_ADDITIONAL_JSON" ]; then
  ADDITIONAL_JSON="$DSV41_ADDITIONAL_JSON"
else
  ADDITIONAL_JSON="{$(IFS=,; printf '%s' "${ADD_FRAGS[*]}")}"
fi
ENGRAM_JSON=$(printf '{"cpu_offload":true,"dp_shared_memory":%s' "$DSV41_ENGRAM_DP_SHARED")
[ "$DSV41_ENGRAM_USE_THP" = "1" ] && ENGRAM_JSON="$ENGRAM_JSON,\"use_thp\":true"
ENGRAM_JSON="$ENGRAM_JSON}"

ARGS=(
  serve "$DSV41_MODEL"
  --host "$DSV41_HOST"
  --max-model-len "$DSV41_MAX_MODEL_LEN"
  --max-num-batched-tokens "$DSV41_MAX_NUM_BATCHED_TOKENS"
  --served-model-name "$DSV41_SERVED_NAME"
  --gpu-memory-utilization "$DSV41_GPU_MEM_UTIL"
  --max-num-seqs "$DSV41_MAX_NUM_SEQS"
  --tensor-parallel-size "$DSV41_TP"
  --tokenizer-mode "$DSV41_TOKENIZER_MODE"
  --reasoning-parser "$DSV41_REASONING_PARSER"
  --tool-call-parser "$DSV41_TOOL_CALL_PARSER"
  --enable-auto-tool-choice
  --model-loader-extra-config "$LOADER_JSON"
  --quantization "$DSV41_QUANTIZATION"
  --block-size "$DSV41_BLOCK_SIZE"
  --compilation-config "$COMP_JSON"

  --engram-config "$ENGRAM_JSON"
  --additional-config "$ADDITIONAL_JSON"
)

[ "$DSV41_SPEC_DISABLE" = "1" ] || ARGS+=(--speculative-config "$SPEC_JSON")

if [ -n "$DSV41_LOAD_FORMAT" ]; then
  # Loader plugins (netloader / bigtensorloader / ...) own weight loading; the
  # safetensors lazy strategy does not apply and is rejected by newer vLLM.
  ARGS+=(--load-format "$DSV41_LOAD_FORMAT")
else
  ARGS+=(--safetensors-load-strategy "$DSV41_SAFETENSORS_LOAD_STRATEGY")
fi

if [ "$DSV41_LB_MODE" = "external" ]; then
  ARGS+=(
    --data-parallel-size "$DSV41_DP"
    --data-parallel-size-local "$DSV41_DP"
    --data-parallel-multi-port-external-lb
    --port "$DSV41_DP_BASE_PORT"
    --data-parallel-supervisor-port "$DSV41_DP_SUPERVISOR_PORT"
  )
  if [ "$DSV41_KV_EVENTS" = "1" ]; then
    KV_JSON=$(printf '{"enable_kv_cache_events":true,"publisher":"zmq","endpoint":"tcp://*:%s","topic":"kv-events"}' "$DSV41_KV_EVENTS_BASE_PORT")
    ARGS+=(--kv-events-config "$KV_JSON")
  fi
else
  ARGS+=(--data-parallel-size "$DSV41_DP" --port "$DSV41_PORT")
fi
[ -n "$DSV41_API_KEY" ] && ARGS+=(--api-key "$DSV41_API_KEY")
if [ -n "$KVPOOL_JSON" ]; then
  ARGS+=(--kv-transfer-config "$KVPOOL_JSON")
fi
[ "$DSV41_ENABLE_EXPERT_PARALLEL" = "1" ] && ARGS+=(--enable-expert-parallel)
[ "$DSV41_ENABLE_PREFIX_CACHING" = "1" ] && ARGS+=(--enable-prefix-caching)
[ "$DSV41_ENABLE_PROMPT_TOKENS_DETAILS" = "1" ] && ARGS+=(--enable-prompt-tokens-details)
[ "$DSV41_ASYNC_SCHEDULING" = "1" ] && ARGS+=(--async-scheduling)
[ "$DSV41_NO_SWA_BOUNDED_REPLAY" = "1" ] && ARGS+=(--no-swa-bounded-replay)
if [ -n "$DSV41_NUM_GPU_BLOCKS_OVERRIDE" ]; then
  [[ "$DSV41_NUM_GPU_BLOCKS_OVERRIDE" =~ ^[1-9][0-9]*$ ]] || {
    echo "[serve] ❌ DSV41_NUM_GPU_BLOCKS_OVERRIDE=$DSV41_NUM_GPU_BLOCKS_OVERRIDE 须为正整数" >&2
    exit 2
  }
  ARGS+=(--num-gpu-blocks-override "$DSV41_NUM_GPU_BLOCKS_OVERRIDE")
fi
if [ -n "${DSV41_EXTRA_SERVE_ARGS// /}" ]; then
  # Deliberately simple word splitting: do not put spaces inside a value here.
  # shellcheck disable=SC2206
  EXTRA=( $DSV41_EXTRA_SERVE_ARGS )
  ARGS+=("${EXTRA[@]}")
fi

# ---- launch ----------------------------------------------------------------
echo "[serve] runtime=$DSV41_RUNTIME ROOTFS=$DSV41_ROOTFS instance=$DSV41_INSTANCE_ID offline=$DSV41_OFFLINE"
if [ "$DSV41_KV_POOL" = "1" ]; then
  echo "[serve] kv_pool=on backend=$DSV41_KV_BACKEND protocol=$DSV41_KV_PROTOCOL dram=${DSV41_KV_DRAM_GB}GB/rank meta=127.0.0.1:$DSV41_KV_META_PORT config=$MMC_LOCAL_CONFIG_PATH"
else
  echo "[serve] kv_pool=off (DSV41_KV_POOL=0)"
fi
echo "[serve] model=$DSV41_MODEL tp=$DSV41_TP dp=$DSV41_DP port=$DSV41_PORT served=$DSV41_SERVED_NAME"
echo "[serve] api-key: $([ -n "$DSV41_API_KEY" ] && echo "已启用 (len=${#DSV41_API_KEY})" || echo "未启用 (仅限内网)")"
echo "[serve] V2=$DSV41_USE_V2 DSpark K=$DSV41_SPEC_TOKENS FULL_DECODE_ONLY max_len=$DSV41_MAX_MODEL_LEN prompt_tokens_details=$DSV41_ENABLE_PROMPT_TOKENS_DETAILS"
echo "[serve] gates: triton_slot=$VLLM_ASCEND_V41_TRITON_SLOT_MAPPING qnorm_fuse=$VLLM_ASCEND_V41_QNORM_FUSE a3_async_meta=$VLLM_ASCEND_V41_A3_ASYNC_METADATA rope_idx=$VLLM_ASCEND_ROPE_INDEX_SELECT moe_mask=$VLLM_ASCEND_V41_MOE_MASK_RANGE qli=$VLLM_ASCEND_V41_QLI_NO_CANDIDATE engram_wkv_tp=$VLLM_ASCEND_V41_ENGRAM_WKV_TP o_proj_2d=$VLLM_ASCEND_V41_O_PROJ_2D"
echo "[serve] engram: cpu_offload=true dp_shared_memory=true"
echo "[serve] perf: async_sched=$DSV41_ASYNC_SCHEDULING no_swa_replay=$DSV41_NO_SWA_BOUNDED_REPLAY adaptive_verify=$DSV41_ADAPTIVE_VERIFY fused_mc2=${DSV41_FUSED_MC2:--} shared_exp_dp=${DSV41_SHARED_EXPERT_DP:--} ms_shared_exp=$DSV41_MULTISTREAM_SHARED_EXPERT flashcomm1=${DSV41_FLASHCOMM1:--} combine_q=${DSV41_COMBINE_QUANT_MODE:--} npugraph_ex=$DSV41_NPUGRAPH_EX static_kernel=$DSV41_STATIC_KERNEL nz_mode=${DSV41_WEIGHT_NZ_MODE:--} engram_ov=${DSV41_ENGRAM_OVERLAP:--} qar=${DSV41_QUANT_ALLREDUCE:--} no_compile_cache=$DSV41_DISABLE_COMPILE_CACHE"
[ -n "$DSV41_ASCEND_OPP_PATH" ] && echo "[serve] opp_overlay=$DSV41_ASCEND_OPP_PATH"
echo "[serve] additional-config: $ADDITIONAL_JSON"
echo "[serve] spec-config: $SPEC_JSON"
echo "[serve] 日志：$LOG_FILE"

if [ "$DSV41_LB_MODE" = "external" ]; then
  "$PY" -c 'import aiohttp, zmq, msgspec' 2>/dev/null || {
    echo "[serve] ❌ external 模式需要 router 依赖: aiohttp pyzmq msgspec" >&2
    exit 1
  }
fi

if [ "${ROUTER_RESTART:-0}" = "1" ]; then
  if [ "$DSV41_LB_MODE" != "external" ]; then
    echo "[serve] ❌ ROUTER_RESTART=1 仅用于 DSV41_LB_MODE=external" >&2
    exit 1
  fi
  stop_router
  start_router
  exit 0
fi

if [ "$DSV41_STATIC_KERNEL" = "1" ]; then
  if [ -z "$DSV41_STATIC_KERNEL_WORKDIR" ]; then
    if [ -d /workspace ] && [ -w /workspace ]; then
      DSV41_STATIC_KERNEL_WORKDIR=/workspace/static-kernel-work
    else
      DSV41_STATIC_KERNEL_WORKDIR="${DSV41_STATE_DIR:-$PROJ_ROOT/state}/static-kernel-work"
    fi
  fi
  mkdir -p "$DSV41_STATIC_KERNEL_WORKDIR"
  export VLLM_ASCEND_STATIC_KERNEL_FAST_RELOAD="${VLLM_ASCEND_STATIC_KERNEL_FAST_RELOAD:-$DSV41_STATIC_KERNEL_FAST_RELOAD}"
  export VLLM_ASCEND_STATIC_KERNEL_INSTALL_CACHE_DIR="${VLLM_ASCEND_STATIC_KERNEL_INSTALL_CACHE_DIR:-$DSV41_STATIC_KERNEL_WORKDIR/static_kernel_install_cache}"
  mkdir -p "$VLLM_ASCEND_STATIC_KERNEL_INSTALL_CACHE_DIR"
  echo "[serve] static_kernel_workdir=$DSV41_STATIC_KERNEL_WORKDIR fast_reload=$VLLM_ASCEND_STATIC_KERNEL_FAST_RELOAD install_cache=$VLLM_ASCEND_STATIC_KERNEL_INSTALL_CACHE_DIR${DSV41_NUM_GPU_BLOCKS_OVERRIDE:+ num_gpu_blocks=$DSV41_NUM_GPU_BLOCKS_OVERRIDE}"
  cd "$DSV41_STATIC_KERNEL_WORKDIR"
fi

if [ "${1:-}" = "run" ]; then
  # Keep the real Python PID and forward signals correctly.
  exec > >(tee -a "$LOG_FILE") 2>&1
  if [ "$DSV41_LB_MODE" = "external" ]; then
    start_router
    trap 'stop_router' EXIT INT TERM
    "$PY" -m vllm.entrypoints.cli.main "${ARGS[@]}"
    rc=$?
    stop_router
    exit $rc
  fi
  exec "$PY" -m vllm.entrypoints.cli.main "${ARGS[@]}"
fi

nohup "$PY" -m vllm.entrypoints.cli.main "${ARGS[@]}" > "$LOG_FILE" 2>&1 &
cpid=$!
disown 2>/dev/null || true
echo "$cpid" > "$DSV41_SERVE_PID_FILE"
echo "[serve] 已提交 pid=$cpid，run_id=$RUN_ID"
if [ "$DSV41_LB_MODE" = "external" ]; then
  start_router
  echo "[serve] DP supervisor health: curl --noproxy '*' http://127.0.0.1:$DSV41_DP_SUPERVISOR_PORT/health"
  echo "[serve] rank endpoints: $(seq -f "http://127.0.0.1:%g" "$DSV41_DP_BASE_PORT" $((DSV41_DP_BASE_PORT + DSV41_DP - 1)) | tr '\n' ' ')"
fi
echo "[serve] 健康检查：curl --noproxy '*' http://127.0.0.1:$DSV41_PORT/health"
echo "[serve] 停服：STOP=1 bash $SELF_DIR/serve.sh"

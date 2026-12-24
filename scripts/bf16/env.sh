#!/usr/bin/env bash
# =============================================================================
# scripts/bf16/env.sh — 2 节点 BF16 部署的共享环境（可 source）
#
# 契约：
#   source "$PROJ_ROOT/scripts/bf16/env.sh"
#   * 只计算路径、默认值并 export 变量：不 cd、不起进程、不读密钥文件、不写状态；
#   * 角色由调用方以环境变量给出：DSV41_BF16_ROLE=leader|headless（默认 leader）；
#   * 配置加载优先级（高→低）：
#       1. 调用方已 export 的 DSV41_* 变量
#       2. config/dsv41.local.env（gitignored，本机）
#       3. config/dsv41-bf16-2node.env（仓库默认）
#       4. 本文件尾部 fallback 默认值
#     DSV41_SKIP_CONFIG_FILES=1 跳过 2/3（单测 / 应急排障）。
# =============================================================================

BF16_ENV_SELF="${BASH_SOURCE[0]:-}"
if [ -n "$BF16_ENV_SELF" ]; then
  BF16_ENV_DIR=$(cd "$(dirname "$BF16_ENV_SELF")" && pwd)
else
  BF16_ENV_DIR="${BF16_ENV_DIR:-$(pwd)}"
fi
PROJ_ROOT=$(cd "$BF16_ENV_DIR/../.." && pwd)
export PROJ_ROOT
: "${DSV41_PROJ_ROOT:=$PROJ_ROOT}"
export DSV41_PROJ_ROOT

# ---- 加载配置（exported env 优先）------------------------------------------
if [ "${DSV41_SKIP_CONFIG_FILES:-0}" != "1" ]; then
  _bf16_env_bk=$(mktemp "${TMPDIR:-/tmp}/bf16-env.XXXXXX")
  export -p | grep -E '^declare -x DSV41_[A-Za-z0-9_]+=' > "$_bf16_env_bk" || true
  for _bf16_cfg in \
    "$PROJ_ROOT/config/dsv41-bf16-2node.env" \
    "$PROJ_ROOT/config/dsv41.local.env"; do
    if [ -f "$_bf16_cfg" ]; then
      set -a
      # shellcheck disable=SC1090
      . "$_bf16_cfg"
      set +a
    fi
  done
  if [ -s "$_bf16_env_bk" ]; then
    set -a
    # shellcheck disable=SC1090
    . "$_bf16_env_bk"
    set +a
  fi
  rm -f "$_bf16_env_bk"
  unset _bf16_cfg _bf16_env_bk
fi

# ---- 角色与节点编号 --------------------------------------------------------
: "${DSV41_BF16_ROLE:=leader}"
case "$DSV41_BF16_ROLE" in
  leader|headless) ;;
  *)
    echo "[bf16/env] 无效 DSV41_BF16_ROLE=$DSV41_BF16_ROLE（只能是 leader 或 headless）" >&2
    return 1 2>/dev/null || exit 1
    ;;
esac
case "$DSV41_BF16_ROLE" in
  leader)   : "${DSV41_BF16_NODE:=0}" ;;
  headless) : "${DSV41_BF16_NODE:=1}" ;;
esac
case "${DSV41_BF16_NODE:-}" in
  0|1) ;;
  *)
    echo "[bf16/env] 无效 DSV41_BF16_NODE=${DSV41_BF16_NODE:-<empty>}（必须是 0 或 1）" >&2
    return 1 2>/dev/null || exit 1
    ;;
esac
export DSV41_BF16_ROLE DSV41_BF16_NODE
# 兼容旧脚本里短的 NODE 读取（只读）。
NODE="$DSV41_BF16_NODE"
export NODE

# ---- 节点地址（占位）-------------------------------------------------------
: "${DSV41_NODE0_ADDR:=<NODE0_IP>}"
: "${DSV41_PEER_ADDR:=<NODE1_IP>}"
if [ "$NODE" = "0" ]; then
  DSV41_NODE_ADDR="$DSV41_NODE0_ADDR"
else
  DSV41_NODE_ADDR="$DSV41_PEER_ADDR"
fi
export DSV41_NODE0_ADDR DSV41_PEER_ADDR DSV41_NODE_ADDR

# ---- 路径 -----------------------------------------------------------------
: "${DSV41_ROOTFS:=$PROJ_ROOT/rootfs034}"
export DSV41_ROOTFS
RFS="${DSV41_ROOTFS%/}"
R="$RFS"
export R

: "${DSV41_BF16_MODEL:=models/DeepSeek-V4.1-Flash-1214}"
case "$DSV41_BF16_MODEL" in
  /*) _bf16_model_abs="$DSV41_BF16_MODEL" ;;
  *)  _bf16_model_abs="$PROJ_ROOT/$DSV41_BF16_MODEL" ;;
esac
: "${DSV41_BF16_VIEW:=$_bf16_model_abs/view}"
unset _bf16_model_abs
export DSV41_BF16_VIEW
export BF16_VIEW="$DSV41_BF16_VIEW"

: "${DSV41_BF16_STATE_DIR:=$PROJ_ROOT/state/bf16}"
: "${DSV41_BF16_RUNS_DIR:=$DSV41_BF16_STATE_DIR/runs}"
: "${DSV41_LOG_DIR:=$PROJ_ROOT/logs}"
: "${DSV41_PID_DIR:=/tmp}"
: "${DSV41_BF16_ROUTER_PID_FILE:=$DSV41_BF16_STATE_DIR/dp-router.pid}"
: "${DSV41_BF16_ROUTER_LOG:=$DSV41_LOG_DIR/dp-router.log}"
export DSV41_BF16_STATE_DIR DSV41_BF16_RUNS_DIR DSV41_LOG_DIR DSV41_PID_DIR
export DSV41_BF16_ROUTER_PID_FILE DSV41_BF16_ROUTER_LOG

# ---- 模型 / 拓扑默认（即使 config/*.env 缺失也能给出明确报错）------------
: "${DSV41_SERVED_NAME:=DeepSeek-V4.1-Flash-1214}"
: "${DSV41_TP:=8}"
: "${DSV41_DP:=4}"
: "${DSV41_DP_LOCAL:=2}"
: "${DSV41_EP:=32}"
: "${DSV41_DTYPE:=bfloat16}"
: "${DSV41_LOAD_FORMAT:=safetensors}"
: "${DSV41_OFFLINE:=1}"
: "${DSV41_MAX_MODEL_LEN:=1048576}"
: "${DSV41_MAX_NUM_BATCHED_TOKENS:=16384}"
: "${DSV41_MAX_NUM_SEQS:=32}"
: "${DSV41_GPU_MEM_UTIL:=0.93}"
: "${DSV41_BLOCK_SIZE:=128}"
: "${DSV41_SPEC_TOKENS:=5}"
: "${DSV41_SPEC_DISABLE:=0}"
: "${DSV41_ADAPTIVE_VERIFY:=1}"
: "${DSV41_CUDAGRAPH_MODE:=FULL_DECODE_ONLY}"
: "${DSV41_CUDAGRAPH_SIZES:=6,12,18,24,36,48,60,72,84,96,112,128,144,160,192}"
: "${DSV41_NPUGRAPH_EX:=1}"
: "${DSV41_STATIC_KERNEL:=0}"
: "${DSV41_SUPER_KERNEL:=0}"
: "${DSV41_DISABLE_COMPILE_CACHE:=0}"
: "${DSV41_STATIC_KERNEL_FAST_RELOAD:=0}"
: "${DSV41_BF16_STATIC_KERNEL_OVERLAY:=0}"
: "${DSV41_BF16_SHART_COUNT:=48}"
: "${DSV41_RUNTIME:=native}"

# ---- 服务端口 / 路由 ------------------------------------------------------
: "${DSV41_BF16_SERVE_HOST:=127.0.0.1}"
: "${DSV41_BF16_SERVE_PORT:=18124}"
: "${DSV41_BF16_DP_RPC_PORT:=18126}"
: "${DSV41_BF16_ROUTER_HOST:=127.0.0.1}"
: "${DSV41_BF16_ROUTER_PORT:=18125}"
: "${DSV41_BF16_ROUTER_DP_SIZE:=4}"
: "${DSV41_BF16_ROUTER_NODE_SIZE:=2}"
: "${DSV41_BF16_UPSTREAM:=http://127.0.0.1:18124}"
export DSV41_BF16_SERVE_HOST DSV41_BF16_SERVE_PORT DSV41_BF16_DP_RPC_PORT
export DSV41_BF16_ROUTER_HOST DSV41_BF16_ROUTER_PORT DSV41_BF16_ROUTER_DP_SIZE
export DSV41_BF16_ROUTER_NODE_SIZE DSV41_BF16_UPSTREAM

# ---- 鉴权：只从环境 / gitignored local.env 读，不读固定文件 ---------------
: "${DSV41_API_KEY:=}"

# ---- 外部 KV 池 ------------------------------------------------------------
: "${DSV41_KV_POOL:=1}"
: "${DSV41_KV_LOAD_ASYNCH:=0}"
: "${DSV41_KV_DRAM_GB:=32}"
: "${DSV41_KV_POOL_MAX_MEM_PCT:=30}"
: "${DSV41_KV_POOL_MIN_FREE_GIB:=64}"
: "${DSV41_KV_POOL_WORLD_SIZE:=256}"
: "${DSV41_KV_POOL_META_PORT:=5310}"
: "${DSV41_KV_POOL_STORE_PORT:=6310}"
: "${DSV41_KV_POOL_METRICS_PORT:=8310}"
: "${DSV41_KV_POOL_PROTOCOL:=host_shm}"
: "${DSV41_KV_POOL_BACKEND:=memcache}"
export DSV41_KV_POOL DSV41_KV_LOAD_ASYNCH DSV41_KV_DRAM_GB
export DSV41_KV_POOL_MAX_MEM_PCT DSV41_KV_POOL_MIN_FREE_GIB DSV41_KV_POOL_WORLD_SIZE
export DSV41_KV_POOL_META_PORT DSV41_KV_POOL_STORE_PORT DSV41_KV_POOL_METRICS_PORT
export DSV41_KV_POOL_PROTOCOL DSV41_KV_POOL_BACKEND

# ---- MoE / HCCL / 前端 -----------------------------------------------------
: "${DSV41_MOE_FUSED_MC2:=1}"
: "${DSV41_MOE_FLASHCOMM1:=0}"
: "${DSV41_HCCL_BUFFSIZE:=512}"
: "${DSV41_HCCL_OP_EXPANSION_MODE:=AIV}"
: "${DSV41_API_SERVER_COUNT:=4}"
: "${DSV41_RENDERER_NUM_WORKERS:=4}"
: "${DSV41_TOKENIZERS_PARALLELISM:=false}"
: "${DSV41_TOKENIZER_MODE:=deepseek_v41}"
: "${DSV41_REASONING_PARSER:=deepseek_v41}"
: "${DSV41_TOOL_CALL_PARSER:=deepseek_v41}"
: "${DSV41_TRIAL_IDLE_MS:=30}"
: "${DSV41_TRIAL_IDLE_GAP_MS:=8}"
export DSV41_MOE_FUSED_MC2 DSV41_MOE_FLASHCOMM1 DSV41_HCCL_BUFFSIZE
export DSV41_HCCL_OP_EXPANSION_MODE DSV41_API_SERVER_COUNT DSV41_RENDERER_NUM_WORKERS
export DSV41_TOKENIZERS_PARALLELISM DSV41_TOKENIZER_MODE
export DSV41_REASONING_PARSER DSV41_TOOL_CALL_PARSER
export DSV41_TRIAL_IDLE_MS DSV41_TRIAL_IDLE_GAP_MS

# ---- OPP 覆盖层 ------------------------------------------------------------
: "${DSV41_ASCEND_OPP_PATH:=}"
if [ -z "$DSV41_ASCEND_OPP_PATH" ] \
   && [ -f "$PROJ_ROOT/state/opp-dispatch-v2-fix/.dispatch_v2_s_mte3_fix.stamp" ]; then
  DSV41_ASCEND_OPP_PATH="$PROJ_ROOT/state/opp-dispatch-v2-fix"
fi
export DSV41_ASCEND_OPP_PATH

# ---- peer.sh 占位 ----------------------------------------------------------
: "${DSV41_PEER_SSH_TARGET:=}"
: "${DSV41_PEER_SSH_PORT:=22}"
: "${DSV41_PEER_SSH_IDENTITY:=}"
: "${DSV41_PEER_KNOWN_HOSTS:=}"
export DSV41_PEER_SSH_TARGET DSV41_PEER_SSH_PORT DSV41_PEER_SSH_IDENTITY
export DSV41_PEER_KNOWN_HOSTS

# ---- rootfs Python / CANN 探测 ---------------------------------------------
_bf16_py_home="${DSV41_PYTHONHOME:-}"
if [ -z "$_bf16_py_home" ] && [ -d "$RFS/usr/local" ]; then
  _bf16_py_home=$(find "$RFS/usr/local" -maxdepth 1 -type d -name 'python3.12*' 2>/dev/null | sort -V | tail -n 1 || true)
fi
: "${DSV41_PYTHONHOME:=$_bf16_py_home}"
_bf16_cann="${DSV41_CANN_HOME:-}"
if [ -z "$_bf16_cann" ] && [ -d "$RFS/usr/local/Ascend" ]; then
  _bf16_cann=$(find "$RFS/usr/local/Ascend" -maxdepth 1 -type d -name 'cann-*' 2>/dev/null | sort -V | tail -n 1 || true)
fi
: "${DSV41_CANN_HOME:=$_bf16_cann}"
BF16_PY="${DSV41_BF16_PYTHON:-${DSV41_PYTHONHOME:-}/bin/python3.12}"
if [ ! -x "$BF16_PY" ]; then
  BF16_PY=$(command -v python3.12 2>/dev/null || command -v python3 2>/dev/null || true)
fi
export DSV41_PYTHONHOME DSV41_CANN_HOME BF16_PY
unset _bf16_py_home _bf16_cann

# ---- 运行时环境（v0.34 风格）-----------------------------------------------
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$RFS/vllm-workspace/vllm-ascend:$RFS/vllm-workspace/vllm"
export PYTHONHOME="${DSV41_PYTHONHOME:-}"
if [ -n "${DSV41_CANN_HOME:-}" ]; then
  export ASCEND_HOME_PATH="$DSV41_CANN_HOME"
  export ASCEND_TOOLKIT_HOME="$DSV41_CANN_HOME"
  export ASCEND_OPP_PATH="${DSV41_ASCEND_OPP_PATH:-$DSV41_CANN_HOME/opp}"
  export ASCEND_AICPU_PATH="$DSV41_CANN_HOME"
  export PYTHONPATH="$DSV41_CANN_HOME/python/site-packages:$DSV41_CANN_HOME/opp/built-in/op_impl/ai_core/tbe:$PYTHONPATH"
  export LD_LIBRARY_PATH="$DSV41_CANN_HOME/lib64:$DSV41_CANN_HOME/lib64/plugin/opskernel:$DSV41_CANN_HOME/lib64/plugin/nnengine:$DSV41_CANN_HOME/opp/built-in/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64:$RFS/usr/local/Ascend/driver/lib64:$RFS/usr/local/Ascend/driver/lib64/common:$RFS/usr/local/Ascend/driver/lib64/driver:$RFS/usr/local/lib:${LD_LIBRARY_PATH:-}"
  export PATH="$DSV41_CANN_HOME/bin:${DSV41_PYTHONHOME:-}/bin:${PATH:-}"
fi

export VLLM_USE_V2_MODEL_RUNER=1
export VLLM_ENGINE_READY_TIMEOUT_S="${DSV41_ENGINE_READY_TIMEOUT_S:-5400}"
export OMP_NUM_THREADS=4
export HCCL_BUFFSIZE="$DSV41_HCCL_BUFFSIZE"
export HCCL_OP_EXPANSION_MODE="$DSV41_HCCL_OP_EXPANSION_MODE"
export DSV41_OFFLINE

if [ "$DSV41_OFFLINE" = "1" ]; then
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
  export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
fi

# HCCL 网卡 / GLOO 只接受具体管理地址；占位时留给真启动前校验报错。
case "$DSV41_NODE_ADDR" in
  '<'*'>'|'') ;;
  *)
    export VLLM_HOST_IP="$DSV41_NODE_ADDR"
    export HCCL_IF_IP="$DSV41_NODE_ADDR"
    export GLOO_SOCKET_IFNAME=eth0
    export TP_SOCKET_IFNAME=eth0
    ;;
esac

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
export no_proxy='127.0.0.1,localhost,::1' NO_PROXY='127.0.0.1,localhost,::1'

export BF16_VIEW="$DSV41_BF16_VIEW"

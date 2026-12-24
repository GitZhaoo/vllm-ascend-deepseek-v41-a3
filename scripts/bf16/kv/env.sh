# =============================================================================
# scripts/bf16/kv/env.sh — 每节点独立外部 KV 池（MemCache / host_shm）环境
#
# 契约：
#   source scripts/bf16/env.sh; source "$O/kv/env.sh"
#   * 只 export 变量（含 KV_ARGS），不开进程、不写状态；
#   * 拓扑：TP8 × DP4（每节点 DP2 local）/ EP32，每节点 16 rank；
#   * 容量：32 GiB/rank × 16 = 512 GiB/node，纯 CPU MetaService，不占 HBM；
#   * 端口族（每节点独立、互不碰撞）：meta=5310 / store=6310 / metrics=8310；
#   * 协议：只用 host_shm；kv_role=kv_both；load_async=false（开著显式劣化
#     单流与冷 Prefill）。
# =============================================================================
: "${PROJ_ROOT:?source scripts/bf16/env.sh first}"
: "${NODE:?source scripts/bf16/env.sh first}"
: "${R:?source scripts/bf16/env.sh first}"

KV_SELF="${BASH_SOURCE[0]:-}"
if [ -n "$KV_SELF" ]; then
  KV_POOL_DIR=$(cd "$(dirname "$KV_SELF")" && pwd)
else
  KV_POOL_DIR="$O/kv"
fi

# ---- 拓扑与容量 -----------------------------------------------------------
export KV_POOL_ON="${DSV41_KV_POOL:-1}"
export KV_POOL_BACKEND="${DSV41_KV_POOL_BACKEND:-memcache}"
export KV_POOL_PROTOCOL="${DSV41_KV_POOL_PROTOCOL:-host_shm}"

export KV_POOL_TP="${DSV41_TP:-8}"
export KV_POOL_DP_TOTAL="${DSV41_DP:-4}"
export KV_POOL_DP_LOCAL="${DSV41_DP_LOCAL:-2}"
export KV_POOL_RANKS_PER_NODE=16
export KV_POOL_TOTAL_RANKS="$((KV_POOL_TP * KV_POOL_DP_TOTAL))"

export KV_POOL_DRAM_GB="${DSV41_KV_DRAM_GB:-32}"
export KV_POOL_MAX_MEM_PCT="${DSV41_KV_POOL_MAX_MEM_PCT:-30}"
export KV_POOL_MIN_FREE_GIB="${DSV41_KV_POOL_MIN_FREE_GIB:-64}"
export KV_POOL_WORLD_SIZE="${DSV41_KV_POOL_WORLD_SIZE:-256}"

export KV_POOL_META_PORT="${DSV41_KV_POOL_META_PORT:-5310}"
export KV_POOL_STORE_PORT="${DSV41_KV_POOL_STORE_PORT:-6310}"
export KV_POOL_METRICS_PORT="${DSV41_KV_POOL_METRICS_PORT:-8310}"
export KV_POOL_BACKEND
export KV_POOL_PROTOCOL

# ---- 状态目录（每节点隔离；gitignored）-------------------------------------
export KV_POOL_STATE_DIR="$KV_POOL_DIR/state/node${NODE}"
export KV_POOL_LOCAL_CONF="$KV_POOL_STATE_DIR/mmc-local.conf"
export KV_POOL_META_CONF="$KV_POOL_STATE_DIR/mmc-meta.conf"
export KV_POOL_META_PID_FILE="$KV_POOL_STATE_DIR/meta.pid"
export KV_POOL_META_LOG="$KV_POOL_STATE_DIR/memcache-meta.log"
export KV_POOL_TEMPLATE_DIR="$KV_POOL_DIR/templates"
export KV_POOL_ROOTFS="$R"
export KV_POOL_PYTHON="${DSV41_BF16_PYTHON:-$BF16_PY}"
export MMC_LOCAL_CONFIG_PATH="$KV_POOL_LOCAL_CONF"

# ---- 引擎侧 --kv-transfer-config -------------------------------------------
# 字段名与 contract.py 硬契约一致：kv_connector / kv_role=kv_both /
# kv_connector_extra_config.backend=memcache；load_async 显式写成 false。
case "${DSV41_KV_LOAD_ASYNCH:-0}" in
  0) KV_LOAD_ASYNCH_BOOL=false ;;
  1) KV_LOAD_ASYNCH_BOOL=true ;;
  *)
    echo "[kv/env] 拒绝 DSV41_KV_LOAD_ASYNCH=${DSV41_KV_LOAD_ASYNCH:-<empty>}（只允许 0/1；生产必须为 0）" >&2
    return 85 2>/dev/null || exit 85
    ;;
esac
KV_POOL_JSON=$(printf '{"kv_connector":"AscendStoreConnector","kv_role":"kv_both","kv_connector_extra_config":{"backend":"memcache","load_async":%s}}' "$KV_LOAD_ASYNCH_BOOL")
KV_ARGS=(--kv-transfer-config "$KV_POOL_JSON")

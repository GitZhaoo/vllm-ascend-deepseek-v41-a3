#!/usr/bin/env bash
# =============================================================================
# scripts/bf16/serve.sh — 2 节点 BF16 单节点启动器
#
# 由 scripts/serve_bf16.sh（--role leader|headless / --dry-run）或
# scripts/bf16/start.sh 调用；也可直接：
#   DSV41_BF16_ROLE=leader   bash scripts/bf16/serve.sh bf16 --dry-run
#   DSV41_BF16_ROLE=headless bash scripts/bf16/serve.sh bf16 --dry-run
#
# 流程：
#   1. source scripts/bf16/env.sh（加载配置、只读环境）；
#   2. source integration.sh（graph / moe / kv 参数片段 + 深合并 additional-config）；
#   3. 组装完整 CLI，交给 contract.py 做硬契约校验（BF16 无量化 / TP8×DP4 /
#      EP32 / DSpark K=5 / 容量 / 禁止 --api-key、量化旗标）；
#   4. --dry-run 到此退出（不读取 API key、不碰 NPU）；真启动才导出
#      VLLM_API_KEY 并 exec。
# =============================================================================
set -Eeuo pipefail

SELF_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJ_ROOT=$(cd "$SELF_DIR/../.." && pwd)
export PROJ_ROOT
# shellcheck source=env.sh
. "$SELF_DIR/env.sh"

O="$SELF_DIR"
export O
export BF16_VIEW="$DSV41_BF16_VIEW"
# contract.py 要求 BF16 加载层优先：compat 必须是 PYTHONPATH 的第一项。
export PYTHONPATH="$O/compat:$PYTHONPATH"
export PYTHONDONTWRITEBYTECODE=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_ENGINE_READY_TIMEOUT_S=5400 PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_ASCEND_V41_ENGRAM_WKV_TP=1
export TOKENIZERS_PARALLELISM="${DSV41_TOKENIZERS_PARALLELISM:-false}"
if [[ ${1:-} == bf16 ]]; then
    shift
else
    echo 'serve.sh 只接受模式 bf16' >&2
    exit 2
fi
dry=0
if [[ $# == 1 && ${1:-} == --dry-run ]]; then
    dry=1
elif [[ $# != 0 ]]; then
    echo 'usage: serve.sh bf16 [--dry-run]' >&2
    exit 2
fi
if (( dry == 0 )); then
    [[ ${DSV41_BF16_APPROVED:-} == 1 ]] || { echo '拒绝启动：缺少 DSV41_BF16_APPROVED=1' >&2; exit 4; }
    [[ ${DSV41_BF16_RUN:-} =~ ^$DSV41_BF16_RUNS_DIR/bf16-run-[A-Za-z0-9]{8}$ && -d ${DSV41_BF16_RUN:-} ]] || {
        echo '拒绝启动：运行目录身份标记缺失或不合法' >&2
        exit 8
    }
fi
unset GRAPH_EXTRA_JSON MOE_EXTRA_JSON
# shellcheck source=integration.sh
. "$SELF_DIR/integration.sh" || exit 81
export BF16_STATIC_KERNEL_OVERLAY="${DSV41_BF16_STATIC_KERNEL_OVERLAY:-0}"
[[ $BF16_STATIC_KERNEL_OVERLAY =~ ^[01]$ ]] || exit 85
if [[ $BF16_STATIC_KERNEL_OVERLAY == 1 ]]; then
    echo '[serve] 静态核只读 overlay 已移除；BF16 使用 DSV41_NPUGRAPH_EX=1 的 AOT graph' >&2
    exit 85
fi
if [[ -n ${DSV41_ASCEND_OPP_PATH:-} ]]; then
    [[ $DSV41_ASCEND_OPP_PATH != *..* ]] || exit 85
    [[ -d $DSV41_ASCEND_OPP_PATH ]] || { echo "[serve] DSV41_ASCEND_OPP_PATH 不存在: $DSV41_ASCEND_OPP_PATH" >&2; exit 85; }
    export ASCEND_OPP_PATH="$DSV41_ASCEND_OPP_PATH"
fi
export VLLM_ASCEND_V41_WARM_PREFILL_GRAPH=${DSV41_WARM_PREFILL_GRAPH:-0}
export VLLM_ASCEND_V41_COLD_PREFILL_GRAPH=${DSV41_COLD_PREFILL_GRAPH:-0}
export VLLM_ASCEND_V41_WARM_PREFILL_BUCKETS=${DSV41_WARM_PREFILL_BUCKETS:-}
export VLLM_ASCEND_V41_FAST_GREEDY_ARGMAX=${DSV41_FAST_GREEDY_ARGMAX:-0}
[[ $VLLM_ASCEND_V41_WARM_PREFILL_GRAPH =~ ^(0|[1-9][0-9]{0,3})$ ]] || exit 85
[[ $VLLM_ASCEND_V41_COLD_PREFILL_GRAPH =~ ^(0|[1-9][0-9]{0,3})$ ]] || exit 85
[[ $VLLM_ASCEND_V41_WARM_PREFILL_BUCKETS =~ ^([1-9][0-9]*(,[1-9][0-9]*)*)?$ ]] || exit 85
[[ $VLLM_ASCEND_V41_FAST_GREEDY_ARGMAX =~ ^[01]$ ]] || exit 85
export BF16_IDLE_WAVE_MS=${DSV41_TRIAL_IDLE_MS:-0}
export BF16_IDLE_GAP_MS=${DSV41_TRIAL_IDLE_GAP_MS:-0}
[[ $BF16_IDLE_WAVE_MS =~ ^(0|[1-9]|[1-5][0-9]|60)$ ]] || exit 85
[[ $BF16_IDLE_GAP_MS =~ ^(0|[1-9]|[1-5][0-9]|60)$ ]] || exit 85
(( BF16_IDLE_GAP_MS <= BF16_IDLE_WAVE_MS )) || exit 85
api_server_count=${DSV41_API_SERVER_COUNT:-1}
renderer_workers=${DSV41_RENDERER_NUM_WORKERS:-24}
[[ $api_server_count =~ ^[1-8]$ ]] || exit 85
[[ $renderer_workers =~ ^([1-9]|[12][0-9]|3[0-2])$ ]] || exit 85
args=(--host "$DSV41_BF16_SERVE_HOST" --port "$DSV41_BF16_SERVE_PORT" --api-server-count "$api_server_count")
if [[ $NODE == 1 ]]; then args=(--headless --data-parallel-start-rank 2); fi
format="${DSV41_LOAD_FORMAT:-safetensors}"
cmd=("$BF16_PY" -m vllm.entrypoints.cli.main serve "$DSV41_BF16_VIEW" --served-model-name "$DSV41_SERVED_NAME" --load-format "$format" --enable-ep-weight-filter --tensor-parallel-size "$DSV41_TP" --data-parallel-size "$DSV41_DP" --data-parallel-size-local "$DSV41_DP_LOCAL" --data-parallel-address "$DSV41_NODE_ADDR" --data-parallel-rpc-port "$DSV41_BF16_DP_RPC_PORT" --enable-expert-parallel --dtype "$DSV41_DTYPE" --block-size "$DSV41_BLOCK_SIZE" --tokenizer-mode "$DSV41_TOKENIZER_MODE" --reasoning-parser "$DSV41_REASONING_PARSER" --tool-call-parser "$DSV41_TOOL_CALL_PARSER" --enable-auto-tool-choice --renderer-num-workers "$renderer_workers" --max-model-len "$DSV41_MAX_MODEL_LEN" --max-num-batched-tokens "$DSV41_MAX_NUM_BATCHED_TOKENS" --max-num-seqs "$DSV41_MAX_NUM_SEQS" --gpu-memory-utilization "$DSV41_GPU_MEM_UTIL" --engram-config '{"cpu_offload":true,"dp_shared_memory":false}' --enable-prefix-caching "${OPT_ARGS[@]}" "${args[@]}")
# 先做全量 CLI 契约校验；此时尚未读取或导出任何 API 密钥。
"$BF16_PY" "$O/contract.py" "${cmd[@]}" || exit 84
if (( dry == 1 )); then
    printf 'DRY-RUN OK node=%s\n' "$NODE"
    exit 0
fi
case "$DSV41_NODE_ADDR" in
    '<'*'>'|'')
        echo '[serve] 拒绝启动：DSV41_NODE0_ADDR / DSV41_PEER_ADDR 仍为占位，请先在 config/dsv41.local.env 配置' >&2
        exit 8
        ;;
esac
unset VLLM_API_KEY
if [[ $NODE == 0 ]]; then
    if [[ -z $DSV41_API_KEY ]]; then
        echo '[serve] 警告：未设置 DSV41_API_KEY，服务将不带鉴权（仅限可信内网 / loopback）' >&2
    else
        export VLLM_API_KEY="$DSV41_API_KEY"
    fi
fi
exec "${cmd[@]}"

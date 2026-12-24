# =============================================================================
# scripts/bf16/integration.sh — 参数片段深合并（由 serve.sh source）
#
# 只做参数与 env 合并，不读密钥、不起任何进程：
#   * graph/env.sh → GRAPH_ARGS + GRAPH_EXTRA_JSON（ACLGraph / DSpark K=5）
#   * moe/env.sh   → MOE_EXTRA_JSON（BF16 只允许 enable_fused_mc2=1）
#   * kv/env.sh    → KV_ARGS（每节点独立 512 GiB MemCache / host_shm / kv_both）
# 最终导出 OPT_ARGS = GRAPH_ARGS + KV_ARGS + --additional-config <深合并 JSON>。
# =============================================================================
[[ -n "${PROJ_ROOT:-}" && "$O" == "$PROJ_ROOT/scripts/bf16" && $NODE =~ ^[01]$ ]] || return 81
export VLLM_DISABLE_COMPILE_CACHE=0
export VLLM_CACHE_ROOT="$O/cache/${BF16_CACHE_LABEL:-tp8-dp4-ep32-bf16-k5}/node$NODE"
unset GRAPH_EXTRA_JSON MOE_EXTRA_JSON
# 可选的隔离调参层（由本机维护），不存在则跳过。
if [[ -f "$O/tuning.env" ]]; then
    # shellcheck disable=SC1090
    source "$O/tuning.env"
fi
source "$O/graph/env.sh" || { echo "BLOCKED: graph env" >&2; return 82; }
source "$O/moe/env.sh" || { echo "BLOCKED: moe env" >&2; return 82; }
source "$O/kv/env.sh" || { echo "BLOCKED: kv env" >&2; return 82; }
[[ -n "${PROJ_ROOT:-}" && -s "$O/compat/official_bf16.py" && ${#GRAPH_ARGS[@]} -gt 0 && ${#KV_ARGS[@]} -gt 0 ]] || return 82
extra=$("$BF16_PY" -S - "${GRAPH_EXTRA_JSON:-}" "${MOE_EXTRA_JSON:-}" <<'PY'
import json,sys
cfg={'multistream_engram_overlap':False,'enable_cpu_binding':True}
for raw in sys.argv[1:]:
    patch=json.loads(raw or '{}')
    if not isinstance(patch,dict): raise SystemExit('Invalid additional configuration')
    for k,v in patch.items():
        if k in cfg and cfg[k]!=v: raise SystemExit('Configuration conflict: '+k)
        cfg[k]=v
print(json.dumps(cfg,separators=(',',':')))
PY
) || return 83
OPT_ARGS=("${GRAPH_ARGS[@]}" "${KV_ARGS[@]}" --additional-config "$extra")

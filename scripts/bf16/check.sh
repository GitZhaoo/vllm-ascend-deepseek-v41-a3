#!/usr/bin/env bash
# =============================================================================
# scripts/bf16/check.sh — 双节点 dry-run 契约 + KV 池预检（只读，不读取密钥）
#
# 只从第 0 节点（leader）运行：
#   * 本地/peer 各自用本节点角色（leader / headless）跑 serve.sh bf16 --dry-run；
#   * 本地/peer 各自跑 kv/check.sh（模板 / 容量 / 0101 / 端口 / config 校验）；
#   * 任一项失败 → 汇总 FAIL 并返回非零（调用方据此拒绝真启动）。
# =============================================================================
set -Eeuo pipefail

SELF_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJ_ROOT=$(cd "$SELF_DIR/../.." && pwd)
export PROJ_ROOT
# shellcheck source=env.sh
. "$SELF_DIR/env.sh"

[[ "$NODE" == "0" ]] || { echo '请仅从首节点运行 check.sh' >&2; exit 2; }
[[ -f "$O/serve.sh" && -f "$O/contract.py" && -f "$O/integration.sh" && -f "$O/peer.sh" ]] || {
    echo 'scripts/bf16 契约文件不完整' >&2
    exit 81
}

local_rc=0
peer_rc=0
kv_local=0
kv_peer=0

DSV41_BF16_ROLE=leader DSV41_BF16_APPROVED=1 bash "$O/serve.sh" bf16 --dry-run || local_rc=$?
bash "$O/peer.sh" "DSV41_SKIP_CONFIG_FILES=\${DSV41_SKIP_CONFIG_FILES:-} DSV41_BF16_ROLE=headless DSV41_BF16_APPROVED=1 bash scripts/bf16/serve.sh bf16 --dry-run" || peer_rc=$?
bash "$SELF_DIR/kv/check.sh" || kv_local=$?
bash "$O/peer.sh" "DSV41_SKIP_CONFIG_FILES=\${DSV41_SKIP_CONFIG_FILES:-} DSV41_BF16_ROLE=headless bash scripts/bf16/kv/check.sh" || kv_peer=$?

if (( local_rc != 0 || peer_rc != 0 || kv_local != 0 || kv_peer != 0 )); then
    printf 'FAIL dry-run leader=%s peer=%s kv leader=%s peer=%s\n' \
        "$local_rc" "$peer_rc" "$kv_local" "$kv_peer" >&2
    exit 1
fi
printf 'PASS dry-run + kv pool both nodes\n'

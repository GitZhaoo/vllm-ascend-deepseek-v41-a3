#!/usr/bin/env bash
# =============================================================================
# scripts/bf16/rollback.sh <explicit run dir>
#
# 只接受一个精确 run 目录（state/bf16/runs/bf16-run-XXXXXXXX，或该目录名）。
# 先做两端只读 identity check，两端都通过后才逐端调用 stop_instance.sh；
# 不自动恢复旧服务（恢复由调用方另行显式启动）。
# =============================================================================
set -Eeuo pipefail

SELF_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJ_ROOT=$(cd "$SELF_DIR/../.." && pwd)
export PROJ_ROOT
# shellcheck source=env.sh
. "$SELF_DIR/env.sh"
O="$SELF_DIR"

[[ "$NODE" == "0" ]] || { echo '请仅从第 0 节点（leader）运行 rollback.sh' >&2; exit 2; }
[[ $# == 1 ]] || { echo 'usage: rollback.sh <explicit bf16-run-XXXXXXXX directory>' >&2; exit 2; }
run_raw="${1:-}"
[[ -n "$run_raw" ]] || { echo '拒绝：未提供明确的 run 目录' >&2; exit 3; }

run_abs=$("$BF16_PY" - "$PROJ_ROOT" "$run_raw" <<'RUNPY'
import re
import sys
from pathlib import Path
root = Path(sys.argv[1]).resolve(strict=True)
raw = sys.argv[2]
cand = Path(raw) if raw.startswith('/') else root / 'state' / 'bf16' / 'runs' / raw
if cand.is_symlink() or not cand.is_dir():
    raise SystemExit('拒绝：只接受 state/bf16/runs 下、非 symlink 的精确 bf16-run-XXXXXXXX 目录')
try:
    run = cand.resolve(strict=True)
except (OSError, RuntimeError) as exc:
    raise SystemExit('拒绝：run 目录不存在或无法解析: ' + str(exc))
if run.parent != (root / 'state' / 'bf16' / 'runs').resolve(strict=True):
    raise SystemExit('拒绝：run 目录解析后不在本次部署的 state/bf16/runs')
if re.fullmatch(r'bf16-run-[A-Za-z0-9]{8}', run.name) is None:
    raise SystemExit('拒绝：run 目录名不符合 bf16-run-XXXXXXXX')
print(run)
RUNPY
) || exit 3
printf '目标 run=%s\n' "$run_abs"

# ---- 第一阶段：两端只读 identity check；不全部通过就不发任何 stop 信号 -----
check_local=0
check_peer=0
bash "$O/stop_instance.sh" "$run_abs" check || check_local=$?
bash "$O/peer.sh" "DSV41_SKIP_CONFIG_FILES=\${DSV41_SKIP_CONFIG_FILES:-} DSV41_BF16_ROLE=headless bash scripts/bf16/stop_instance.sh '$run_abs' check" || check_peer=$?
printf 'IDENTITY-CHECK leader_rc=%s peer_rc=%s\n' "$check_local" "$check_peer"
if (( check_local != 0 || check_peer != 0 )); then
    echo '拒绝停止：两端 identity check 未全部通过；未向任何一端发送 stop' >&2
    exit 1
fi

# ---- 第二阶段：两端 check 通过后，逐端 stop；失败时不自动恢复 ------------
local_rc=0
peer_rc=0
bash "$O/stop_instance.sh" "$run_abs" stop || local_rc=$?
bash "$O/peer.sh" "DSV41_SKIP_CONFIG_FILES=\${DSV41_SKIP_CONFIG_FILES:-} DSV41_BF16_ROLE=headless bash scripts/bf16/stop_instance.sh '$run_abs' stop" || peer_rc=$?
printf '停止结果 leader_rc=%s peer_rc=%s\n' "$local_rc" "$peer_rc"
if (( local_rc != 0 || peer_rc != 0 )); then
    echo '至少一端 stop 返回非零；本脚本不自动恢复旧服务' >&2
    exit 1
fi
echo 'rollback 完成：只停止了指定 run；未自动恢复旧服务'

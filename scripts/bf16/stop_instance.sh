#!/usr/bin/env bash
# =============================================================================
# scripts/bf16/stop_instance.sh <explicit run dir> [check|stop]
#
# 只操作 state/bf16/runs/bf16-run-XXXXXXXX 下的 pid 文件；发送信号前严格
# 核验 /proc/<pid>/environ 的部署身份标记（DSV41_BF16_RUN + BF16_VIEW +
# DSV41_BF16_APPROVED=1），不匹配则拒绝触碰。
# 由 rollback.sh 调用；不自动恢复旧服务。
# =============================================================================
set -Eeuo pipefail

SELF_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJ_ROOT=$(cd "$SELF_DIR/../.." && pwd)
export PROJ_ROOT
# shellcheck source=env.sh
. "$SELF_DIR/env.sh"

exec "$BF16_PY" - "$PROJ_ROOT" "$DSV41_BF16_VIEW" "$NODE" "${1:-}" "${2:-check}" <<'PY'
from pathlib import Path
import os
import signal
import sys
import time

root = Path(sys.argv[1]).resolve(strict=True)
view = sys.argv[2]
node = sys.argv[3]
run_raw = sys.argv[4]
action = sys.argv[5]
if action not in ('check', 'stop'):
    raise SystemExit('Invalid action: ' + action)
if run_raw.startswith('/'):
    cand = Path(run_raw)
else:
    cand = root / 'state' / 'bf16' / 'runs' / run_raw
if cand.is_symlink() or not cand.is_dir():
    raise SystemExit(f'Invalid run directory (must be a real directory): {cand}')
run = cand.resolve(strict=True)
runs = (root / 'state' / 'bf16' / 'runs').resolve(strict=True)
if run.parent != runs:
    raise SystemExit(f'Refusing to touch run outside {runs}: {run}')
name = run.name
if not name.startswith('bf16-run-') or len(name) != len('bf16-run-') + 8:
    raise SystemExit(f'Invalid run directory name: {name}')
if any(ch not in 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789' for ch in name[len('bf16-run-'):]):
    raise SystemExit(f'Invalid run directory name: {name}')

pid_path = run / f'node{node}.pid'
if not pid_path.exists():
    raise SystemExit(f'Missing pid file: {pid_path}')
try:
    pid = int(pid_path.read_text().strip())
except Exception as exc:
    raise SystemExit(f'Malformed pid file {pid_path}: {exc}')
proc_dir = Path(f'/proc/{pid}')
if not proc_dir.exists():
    print(f'node {node}: run process already exited (pid={pid})')
    sys.exit(0)

raw_env = Path(f'/proc/{pid}/environ').read_bytes().split(b'\0')
required = {
    ('DSV41_BF16_RUN=' + str(run)).encode(),
    ('BF16_VIEW=' + view).encode(),
    b'DSV41_BF16_APPROVED=1',
}
missing = required - set(raw_env)
if missing:
    raise SystemExit(
        f'Refusing to touch pid {pid} (node {node}): identity env markers missing: '
        + repr(sorted(x.decode('utf-8', 'replace') for x in missing))
    )
try:
    cmdline = Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0', b' ').decode('utf-8', 'replace')
except Exception:
    cmdline = ''
if ('bf16/serve.sh' not in cmdline) and ('vllm.entrypoints.cli.main' not in cmdline) and ('vllm.entrypoints.cli.main' not in cmdline):
    raise SystemExit(f'Refusing to touch pid {pid}: unexpected cmdline: {cmdline[:200]}')

if action == 'stop':
    os.kill(pid, signal.SIGTERM)
    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline:
        if not proc_dir.exists():
            print(f'node {node}: stopped isolated launcher PID {pid} (SIGTERM)')
            sys.exit(0)
        time.sleep(0.2)
    print(f'node {node}: pid {pid} still alive 15s after SIGTERM', file=sys.stderr)
    sys.exit(1)
else:
    print(f'node {node}: validated isolated launcher PID {pid}')
PY

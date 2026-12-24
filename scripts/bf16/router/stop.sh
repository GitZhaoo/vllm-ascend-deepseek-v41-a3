#!/usr/bin/env bash
# =============================================================================
# scripts/bf16/router/stop.sh — 优雅停止本机由 router/start.sh 启动的 DP 路由
# =============================================================================
set -u

SELF_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJ_ROOT=$(cd "$SELF_DIR/../../.." && pwd)
export PROJ_ROOT
# shellcheck source=env.sh
. "$PROJ_ROOT/scripts/bf16/env.sh"

PIDFILE="${DSV41_BF16_ROUTER_PID_FILE:-$DSV41_BF16_STATE_DIR/dp-router.pid}"

if [ ! -f "$PIDFILE" ]; then
  echo "dp_router pid file not found; nothing to stop"
  exit 0
fi

pid=$(cat "$PIDFILE" 2>/dev/null || true)
if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then
  echo "dp_router not running (stale pid file)"
  rm -f "$PIDFILE"
  exit 0
fi

cmdline=$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null || true)
case "$cmdline" in
  *dp_router.py*)
    ;;
  *)
    echo "pid $pid is not dp_router.py; refusing to stop" >&2
    exit 1
    ;;
esac

kill -TERM "$pid" 2>/dev/null || true
for i in $(seq 1 30); do
  if ! kill -0 "$pid" 2>/dev/null; then
    rm -f "$PIDFILE"
    echo "dp_router stopped pid=$pid"
    exit 0
  fi
  sleep 0.2
done

echo "dp_router pid=$pid did not exit after SIGTERM" >&2
exit 1

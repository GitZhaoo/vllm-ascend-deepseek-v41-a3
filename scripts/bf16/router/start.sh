#!/usr/bin/env bash
# =============================================================================
# scripts/bf16/router/start.sh — 启动零重启 DP 前缀 + 负载均衡路由
#
# 监听 127.0.0.1:18125 → 上游 vLLM 单入口 http://127.0.0.1:18124（dp-size=4）。
# router 不读取、不记录 API key：客户端 Authorization 原样透传到上游。
# =============================================================================
set -u

SELF_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJ_ROOT=$(cd "$SELF_DIR/../../.." && pwd)
export PROJ_ROOT
# shellcheck source=env.sh
. "$PROJ_ROOT/scripts/bf16/env.sh"

PIDFILE="${DSV41_BF16_ROUTER_PID_FILE:-$DSV41_BF16_STATE_DIR/dp-router.pid}"
LOGFILE="${DSV41_BF16_ROUTER_LOG:-$DSV41_LOG_DIR/dp-router.log}"
mkdir -p "$(dirname "$PIDFILE")" "$(dirname "$LOGFILE")"
set +e

if [ -f "$PIDFILE" ]; then
  old=$(cat "$PIDFILE" 2>/dev/null || true)
  if [ -n "$old" ] && kill -0 "$old" 2>/dev/null; then
    echo "dp_router already running pid=$old"
    exit 0
  fi
fi

nohup "$BF16_PY" -B "$SELF_DIR/dp_router.py" \
  --host "$DSV41_BF16_ROUTER_HOST" --port "$DSV41_BF16_ROUTER_PORT" \
  --upstream "$DSV41_BF16_UPSTREAM" \
  --dp-size "$DSV41_BF16_ROUTER_DP_SIZE" \
  --node-size "$DSV41_BF16_ROUTER_DP_SIZE" >>"$LOGFILE" 2>&1 &
pid=$!
echo "$pid" > "$PIDFILE"

for i in $(seq 1 80); do
  code=$(curl -s -o /dev/null -w '%{http_code}' --noproxy '*' --max-time 2 \
    "http://127.0.0.1:${DSV41_BF16_ROUTER_PORT}/router/health" || true)
  if [ "$code" = "200" ]; then
    echo "dp_router started pid=$pid log=$LOGFILE"
    exit 0
  fi
  sleep 1
done

echo "dp_router failed to become ready on 127.0.0.1:${DSV41_BF16_ROUTER_PORT}" >&2
tail -n 40 "$LOGFILE" >&2 || true
kill -TERM "$pid" 2>/dev/null || true
rm -f "$PIDFILE"
exit 1

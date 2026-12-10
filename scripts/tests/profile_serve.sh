#!/usr/bin/env bash
# =============================================================================
# profile_serve.sh — profile ONE single-stream benchmark window with msprof
#
# msprof can only profile an application it launches (no late attach), so this
# script starts the deployment under msprof, waits for /health, runs
# scripts/bench_stream.py, stops the deployment, then parses the collected
# kernels into a ranked summary.
#
# Usage:
#   timeout 2400 bash scripts/tests/profile_serve.sh
#   OUT=$PWD/logs/msprof2 bash scripts/tests/profile_serve.sh
#
# Caveats: engine startup (~11 min) is inside the trace too; --storage-limit
# caps the raw dump. Only the last PROF_* dir is parsed.
# =============================================================================
set -Eeuo pipefail

SELF_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJ=$(cd "$SELF_DIR/../.." && pwd)
OUT=${OUT:-$PROJ/logs/msprof}
BASE_URL=${BASE_URL:-http://127.0.0.1:8022}
CANN=$(find "$PROJ/rootfs034/usr/local/Ascend" -maxdepth 1 -type d -name 'cann-*' | sort -V | tail -1)
PROF_BIN="$CANN/tools/profiler/bin/msprof"
PYROOT="$PROJ/rootfs034/usr/local/python3.12.13"
API_KEY=$(grep -E '^DSV41_API_KEY=' "$PROJ/config/dsv41.local.env" | cut -d= -f2)

[ -x "$PROF_BIN" ] || { echo "[prof] msprof not found: $PROF_BIN" >&2; exit 1; }
mkdir -p "$OUT"

echo "[prof] stopping any running deployment"
STOP=1 bash "$PROJ/scripts/serve.sh" >/dev/null 2>&1 || true
sleep 5

# ---- driver: wait for readiness, benchmark, stop ----------------------------
(
  for _ in $(seq 1 90); do
    code=$(curl -s --noproxy '*' -o /dev/null -w '%{http_code}' http://127.0.0.1:8021/health || true)
    if [ "$code" = "200" ]; then
      echo "[prof] server ready — benchmarking"
      DSV41_API_KEY="$API_KEY" python3 "$PROJ/scripts/bench_stream.py" \
          --base-url "$BASE_URL" --repeats 3 --max-tokens 256 \
          --json "$OUT/bench_record.jsonl" || true
      sleep 3
      echo "[prof] stopping deployment so msprof can finalise"
      STOP=1 bash "$PROJ/scripts/serve.sh" >/dev/null 2>&1 || true
      exit 0
    fi
    sleep 20
  done
  echo "[prof] server never became ready" >&2
  STOP=1 bash "$PROJ/scripts/serve.sh" >/dev/null 2>&1 || true
) &
DRIVER=$!

# ---- profiler ---------------------------------------------------------------
export PYTHONHOME="${PYTHONHOME:-}"
echo "[prof] launching msprof (output=$OUT)"
set +e
PATH="$CANN/bin:$PYROOT/bin:$PATH" \
LD_LIBRARY_PATH="$CANN/lib64:$CANN/aarch64-linux/lib64/device/lib64:${LD_LIBRARY_PATH:-}" \
  "$PROF_BIN" --output="$OUT" --ai-core=on --task-time=l0 \
    --runtime-api=off --ascendcl=off \
    bash "$PROJ/scripts/serve.sh" run
RC=$?
set -e
wait $DRIVER 2>/dev/null || true
echo "[prof] msprof rc=$RC"

# ---- parse ------------------------------------------------------------------
latest=$(ls -dt "$OUT"/PROF_* 2>/dev/null | head -1 || true)
echo "[prof] latest trace: ${latest:-<none>}"
if [ -n "$latest" ] && [ -x "$PROF_BIN" ]; then
  PATH="$CANN/bin:$PYROOT/bin:$PATH" LD_LIBRARY_PATH="$CANN/lib64:$LD_LIBRARY_PATH" \
    "$PROF_BIN" --parse --output "$latest" --python-path "$PYROOT/bin/python3" >/dev/null 2>&1 || true
  python3 "$PROJ/scripts/tests/summarize_kernels.py" "$latest" || true
fi

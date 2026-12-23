#!/usr/bin/env bash
# Apply the optional Round-4 patches (eager single-stream QKV + TTFT CPU opt subset) to an A3 rootfs.
# Usage: bash apply_round4_keep.sh /path/to/rootfs034
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && echo "$PWD")
R="${1:?usage: apply_round4_keep.sh /path/to/rootfs034}"
if [ ! -d "$R/usr" ]; then
  echo "not a rootfs: $R" >&2
  exit 2
fi
patch --batch --forward -p1 -d "$R" -i "$HERE/0009-dsa-v41-eager-single-stream-qkv.patch"
patch --batch --forward -p1 -d "$R" -i "$HERE/ttft-cpu-opt-subset.patch"
echo "[round4-opt] applied 0009 + ttft subset to $R (restart required)"

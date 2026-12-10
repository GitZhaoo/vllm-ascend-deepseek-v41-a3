#!/usr/bin/env bash
# =============================================================================
# fix-v034-dspark-cache.sh — repair v0.34 DSpark decode corruption on a node
# that previously ran an older stack.
#
# Root cause: v0.34 DSpark reused torch.compile/Triton cache keys that collided
# with artifacts compiled under the old rootfs. Two nodes with identical
# computation_graph.py produced different AOT binaries; on those nodes the stale
# artifacts produced corrupted draft tokens for long/complex prompts. Restoring
# caches known-good on a node where DSpark decodes correctly fixes it.
#
# Usage (on the affected node, with the vLLM service stopped):
#   bash scripts/fix-v034-dspark-cache.sh /path/to/known-good-cache.tar.gz
# =============================================================================
set -Eeuo pipefail

SELF_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJ_ROOT=$(cd "$SELF_DIR/.." && pwd)
ARCHIVE="${1:-}"
if [ -z "$ARCHIVE" ] || [ ! -f "$ARCHIVE" ]; then
  echo "usage: $0 /path/to/known-good-cache.tar.gz" >&2
  exit 2
fi

backup_dir="$PROJ_ROOT/logs/cache-backup-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$backup_dir"
for d in /root/.cache/vllm/torch_compile_cache/torch_aot_compile /root/.triton/cache; do
  [ -d "$d" ] || continue
  name=$(basename "$(dirname "$d")")-$(basename "$d")
  tar -czf "$backup_dir/$name.tar.gz" -C "$(dirname "$d")" "$(basename "$d")"
  echo "[fix] backed up $d -> $backup_dir/$name.tar.gz"
done

rm -rf /root/.cache/vllm/torch_compile_cache/torch_aot_compile /root/.triton/cache
mkdir -p /root/.cache/vllm/torch_compile_cache /root/.triton
tar -xzf "$ARCHIVE" -C /root/.cache/vllm
tar -xzf "$ARCHIVE" -C /root/.triton cache
echo "[fix] restored known-good caches. Restart with: bash scripts/serve.sh"

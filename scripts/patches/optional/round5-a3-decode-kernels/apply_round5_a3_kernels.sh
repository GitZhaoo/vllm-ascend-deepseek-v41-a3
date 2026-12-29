#!/usr/bin/env bash
# Apply Round-5 A3 decode kernel patches (mhc_a3 + qb8) to a local rootfs copy
# and build both AscendC shared libraries.
#
# Usage:
#   DSV41_ROOTFS="$PWD/rootfs034" bash apply_round5_a3_kernels.sh [--skip-build]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOTFS="${DSV41_ROOTFS:-$PWD/rootfs034}"
TARGET="$ROOTFS/vllm-workspace/vllm-ascend"
OUT_BASE="${A3_KERNELS_OUT_DIR:-$PWD/state/a3-decode-kernels}"
SKIP_BUILD=0
if [[ "${1:-}" == "--skip-build" ]]; then
  SKIP_BUILD=1
fi

apply_one() {
  local p="$1"
  if patch -d "$TARGET" -p1 --reverse --dry-run --silent < "$p" >/dev/null 2>&1; then
    echo "[apply] Already applied: $(basename "$p")"
    return 0
  fi
  patch -d "$TARGET" -p1 --dry-run < "$p"
  patch -d "$TARGET" -p1 < "$p"
  echo "[apply] Applied: $(basename "$p")"
}

apply_one "$SCRIPT_DIR/0001_mhc_a3_v7b_bf16_gate.patch"
apply_one "$SCRIPT_DIR/0002_qb8_fused_query_rope.patch"

if [[ "$SKIP_BUILD" == "0" ]]; then
  DSV41_ROOTFS="$ROOTFS" bash "$SCRIPT_DIR/mhc_a3/build_mhc_a3.sh" "$OUT_BASE/mhc_a3"
  DSV41_ROOTFS="$ROOTFS" bash "$SCRIPT_DIR/qkv_a3/build_qb8_a3.sh" "$OUT_BASE/qkv_a3"
fi

echo "[apply] Done. Enable at launch with:"
echo "  export DSV41_OPT_MHC=1 DSV41_OPT_MHC_MAX_M=96 DSV41_OPT_MHC_FUSE_GATE=1 DSV41_OPT_MHC_GATE_MAX_M=96"
echo "  export DSV41_OPT_MHC_SO=$OUT_BASE/mhc_a3/mhc_a3.so"
echo "  export DSV41_OPT_QB8=1 DSV41_OPT_QB8_MODE=6 DSV41_OPT_QB8_MAX_M=192"
echo "  export DSV41_OPT_QB8_SO=$OUT_BASE/qkv_a3/qkv910.so"

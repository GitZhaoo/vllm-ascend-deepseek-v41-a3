#!/usr/bin/env bash
set -Eeuo pipefail
KV_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJ_ROOT=$(cd "$KV_DIR/../../.." && pwd)
export PROJ_ROOT
# shellcheck source=env.sh
. "$PROJ_ROOT/scripts/bf16/env.sh"
bash "$KV_DIR/kvctl.sh" render-config >/dev/null || exit 1
exec bash "$KV_DIR/kvctl.sh" check

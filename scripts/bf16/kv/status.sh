#!/usr/bin/env bash
set -Eeuo pipefail
KV_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJ_ROOT=$(cd "$KV_DIR/../../.." && pwd)
export PROJ_ROOT
# shellcheck source=env.sh
. "$PROJ_ROOT/scripts/bf16/env.sh"
exec bash "$KV_DIR/kvctl.sh" status

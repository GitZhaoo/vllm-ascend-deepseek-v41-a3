#!/usr/bin/env bash
# =============================================================================
# serve_1017.sh — rollback entrypoint to the 1017-W8A8 baseline deployment
#
# The repo deploys 1214-W8A8 by default (scripts/serve.sh auto-loads
# config/dsv41-1214.env). This wrapper exports the 1017 model-level overrides
# and disables the 1214 default env file so common.sh restores these values
# over config/dsv41.local.env. Same stack, ports, API key and KV pool.
# =============================================================================
set -Eeuo pipefail

SELF_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

export DSV41_MODEL_ENV=/dev/null
export DSV41_MODEL="${DSV41_MODEL:-/models/DeepSeek-V4.1-Flash-1017-w8a8}"
export DSV41_SERVED_NAME="${DSV41_SERVED_NAME:-DeepSeek-V4.1-Flash-1017}"

exec bash "$SELF_DIR/serve.sh" "$@"

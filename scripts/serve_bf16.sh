#!/usr/bin/env bash
# =============================================================================
# serve_bf16.sh — 2 节点无量化（BF16）部署的统一启动入口
#
# 拓扑：2 × (8×Ascend 910C A3, 16 die) = 32 die，TP8 × DP4（local=2）/ EP32。
# 权重为官方 FP8/FP4 checkpoint，由 scripts/bf16/compat/official_bf16.py 在内存里
# 流式解码到 BF16：不产生二次量化 checkpoint，不传 --quantization。
#
# 结构（与 scripts/serve_1214.sh 同风格：轻入口 + scripts/bf16/ 实现）：
#   * config/dsv41-bf16-2node.env      ：仓库默认配置（模型、拓扑、容量、MoE/HCCL、
#                                        前端、idle wave、KV 池、端口、OPP 覆盖层）
#   * config/dsv41.local.env           ：本机覆盖（gitignored）：节点地址 / 权重目录 /
#                                        API key / peer SSH 占位
#   * scripts/bf16/env.sh              ：配置加载（exported env 优先）+ 路径探测
#   * scripts/bf16/serve.sh            ：单节点 CLI 组装 + contract.py 硬契约校验
#   * scripts/bf16/contract.py         ：BF16 无量化 / TP8×DP4 / EP32 / DSpark K=5 /
#                                        容量 / 禁止 --api-key、--quantization
#   * scripts/bf16/start.sh            ：双节点事务启动（leader + peer）
#   * scripts/bf16/check.sh            ：双节点 dry-run + KV 池预检
#   * scripts/bf16/rollback.sh         ：只停止指定的 run（不自动恢复旧服务）
#
# 用法：
#   # 单节点（leader 在第 0 节点，headless 在第 1 节点）
#   DSV41_BF16_ROLE=leader   bash scripts/serve_bf16.sh --role leader   --dry-run
#   DSV41_BF16_ROLE=headless bash scripts/serve_bf16.sh --role headless --dry-run
#   bash scripts/serve_bf16.sh --role leader            # 真起（前台；生产用 start.sh）
#
#   # 双节点推荐：预检 → 起两节点 → 起 DP 路由
#   bash scripts/bf16/check.sh
#   bash scripts/bf16/start.sh --confirmed-bf16
#   bash scripts/bf16/router/start.sh
# =============================================================================
set -Eeuo pipefail

SELF_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJ_ROOT=$(cd "$SELF_DIR/.." && pwd)
export PROJ_ROOT

role="${DSV41_BF16_ROLE:-leader}"
dry=0
while [ $# -gt 0 ]; do
  case "${1:-}" in
    --role)
      shift
      role="${1:-}"
      ;;
    --role=*)
      role="${1#*=}"
      ;;
    --dry-run)
      dry=1
      ;;
    -h|--help)
      sed -n '2,40p' "$SELF_DIR/serve_bf16.sh"
      exit 0
      ;;
    *)
      echo "[serve_bf16] 未知参数: ${1:-}" >&2
      echo "usage: serve_bf16.sh [--role leader|headless] [--dry-run]" >&2
      exit 2
      ;;
  esac
  shift 2>/dev/null || true
done

case "$role" in
  leader)
    export DSV41_BF16_ROLE=leader
    export DSV41_BF16_NODE=0
    ;;
  headless)
    export DSV41_BF16_ROLE=headless
    export DSV41_BF16_NODE=1
    ;;
  *)
    echo "[serve_bf16] 无效 --role=$role（只能是 leader 或 headless）" >&2
    exit 2
    ;;
esac

if [ "$dry" = "1" ]; then
  exec bash "$PROJ_ROOT/scripts/bf16/serve.sh" bf16 --dry-run
fi
exec bash "$PROJ_ROOT/scripts/bf16/serve.sh" bf16

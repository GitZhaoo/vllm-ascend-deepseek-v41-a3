#!/usr/bin/env bash
# =============================================================================
# serve_1214.sh — DeepSeek-V4.1-Flash-1214-Ascend 的统一启动入口
#
# 同一套部署跑所有 8×Ascend 910C（A3，16 die）节点（1214-W8A8 已是默认部署；
# scripts/serve.sh 也会自动加载同一份 config/dsv41-1214.env）：
#   * 端口、API key、拓扑：来自 config/dsv41.local.env（与 1017 生产同一套）
#   * 模型与环境补丁：config/dsv41-1214.env
#   * 运行时：rootfs034（serve.sh 默认，与 1017 用的同一棵树）
#   * 本脚本不带任何节点路径；节点上不需要 /etc 标记文件、不需要 rootfs 副本
#
# 用法：
#   bash scripts/serve_1214.sh              # 前台起（生产请用下面后台形式）
#   setsid nohup bash -c "bash scripts/serve_1214.sh" > logs/boot-1214w8a8.out 2>&1 < /dev/null &
#   STOP=1 bash scripts/serve_1214.sh       # 停
#   STATUS=1 bash scripts/serve_1214.sh     # 状态
#
# 部署 / 切换到 1214 时：因为端口/key 与 1017 完全一致，必须先把 1017 停掉
# （16 die 的 HBM 与 8020-8023/5557-5558/5100-6100-8100 都会冲突）。
# =============================================================================
set -Eeuo pipefail

SELF_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJ_ROOT=$(cd "$SELF_DIR/.." && pwd)

# 运行时树固定为仓库内的 rootfs034（与 1017 生产同一棵；不再拷副本到 /cache）
: "${DSV41_ROOTFS:=$PROJ_ROOT/rootfs034}"
export DSV41_ROOTFS

MODEL_ENV="${DSV41_MODEL_ENV:-$PROJ_ROOT/config/dsv41-1214.env}"
if [ ! -f "$MODEL_ENV" ]; then
  echo "[serve_1214] ❌ 缺少模型配置: $MODEL_ENV" >&2
  exit 1
fi

# 只导出模型级变量；端口 / API key / 拓扑由 config/dsv41.local.env 提供，
# common.sh 的“导出优先、配置文件次之”逻辑会把这里的值钉住。
set -a
# shellcheck source=config/dsv41-1214.env
. "$MODEL_ENV"
set +a

: "${DSV41_MODEL:?配置缺少 DSV41_MODEL}"

export DSV41_HCCL_OP_EXPANSION_MODE

exec bash "$SELF_DIR/serve.sh" "$@"

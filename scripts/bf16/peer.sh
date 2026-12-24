#!/usr/bin/env bash
# =============================================================================
# scripts/bf16/peer.sh — 在 peer（第 1 节点）上执行一条命令
#
# 只读环境变量，不内置任何主机名 / IP / 端口 / identity 文件：
#   DSV41_PEER_SSH_TARGET   必填：ssh 目标（user@host 或 host，占位 <NODE1_SSH_TARGET>）
#   DSV41_PEER_SSH_PORT     默认 22
#   DSV41_PEER_SSH_IDENTITY 可选：ssh -i 私钥路径
#   DSV41_PEER_KNOWN_HOSTS  可选：ssh -o UserKnownHostsFile=<path>
#
# 未配置 target 时给出明确提示并退出（不猜测、不 fallback 到本机）。
# 用法：bash scripts/bf16/peer.sh "commands..."
# =============================================================================
set -Eeuo pipefail

SELF_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJ_ROOT=$(cd "$SELF_DIR/../.." && pwd)
export PROJ_ROOT

target="${DSV41_PEER_SSH_TARGET:-}"
port="${DSV41_PEER_SSH_PORT:-22}"
identity="${DSV41_PEER_SSH_IDENTITY:-}"
known_hosts="${DSV41_PEER_KNOWN_HOSTS:-}"

if [ -z "$target" ]; then
  cat >&2 <<'EOF'
[bf16/peer] ❌ 未配置 DSV41_PEER_SSH_TARGET，无法在第 1 节点执行命令。
  在 config/dsv41.local.env（gitignored）中设置：
    DSV41_PEER_SSH_TARGET="<NODE1_SSH_TARGET>"   # 例如 root@<NODE1_IP>
    DSV41_PEER_SSH_PORT=22                       # 或环境所需的 SSH 端口
    DSV41_PEER_SSH_IDENTITY=""                   # 可选：ssh -i 私钥路径
    DSV41_PEER_KNOWN_HOSTS=""                    # 可选：known_hosts 文件
  未配置时 peer.sh 不会猜测目标，也不会把命令误执行在本机。
EOF
  exit 2
fi
case "$port" in
  ''|*[!0-9]*)
    echo "[bf16/peer] ❌ 无效 DSV41_PEER_SSH_PORT=$port" >&2
    exit 2
    ;;
esac
if [ $# -lt 1 ]; then
  echo "usage: peer.sh <command...>" >&2
  exit 2
fi

opts=(-o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=8 -p "$port")
if [ -n "$known_hosts" ]; then
  if [ ! -f "$known_hosts" ]; then
    echo "[bf16/peer] ❌ DSV41_PEER_KNOWN_HOSTS 不存在: $known_hosts" >&2
    exit 2
  fi
  opts+=(-o "UserKnownHostsFile=$known_hosts")
fi
if [ -n "$identity" ]; then
  if [ ! -r "$identity" ]; then
    echo "[bf16/peer] ❌ DSV41_PEER_SSH_IDENTITY 不可读: $identity" >&2
    exit 2
  fi
  opts+=(-i "$identity")
fi

exec ssh "${opts[@]}" "$target" "cd '$PROJ_ROOT' && $*"

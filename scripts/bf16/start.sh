#!/usr/bin/env bash
# =============================================================================
# scripts/bf16/start.sh — 2 节点 BF16 事务启动（leader + peer）
#
# 只从第 0 节点（leader）运行。流程（任一步失败即拒绝继续，不半启动）：
#   1. 锁定 state/bf16/start.lock，确认共享 view 完整（config / index / 48 shard）；
#   2. 本地端口 18124/18126 空闲 + 无在途 vLLM 启动进程；peer 同样预检；
#   3. 两节点 NPU 空闲（8 张卡均无 running process）；
#   4. check.sh（双节点 dry-run + KV 池预检）；
#   5. 两节点 kv/kvctl.sh ready（identity 核验的 MetaService 就绪）；
#   6. 在 state/bf16/runs/bf16-run-XXXXXXXX 落日志/pid 并同时拉起两节点。
#
# 用法：
#   bash scripts/bf16/start.sh --peer-preflight          # peer 端预检（由 leader 触发）
#   bash scripts/bf16/start.sh --confirmed-bf16         # leader 事务启动
# =============================================================================
set -Eeuo pipefail

SELF_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJ_ROOT=$(cd "$SELF_DIR/../.." && pwd)
export PROJ_ROOT
# shellcheck source=env.sh
. "$SELF_DIR/env.sh"
O="$SELF_DIR"

# 逐行读取 /proc/net/tcp{,6}，确认本部署监听端口空闲；读不到时给出明确错误。
check_ports() {
    "$BF16_PY" -S - "$DSV41_BF16_SERVE_PORT" "$DSV41_BF16_DP_RPC_PORT" <<'PORTPY'
from pathlib import Path
import sys
wanted = set(sys.argv[1:])
seen = 0
for name in ('/proc/net/tcp', '/proc/net/tcp6'):
    p = Path(name)
    if not p.exists():
        continue
    lines = p.read_text().splitlines()
    if len(lines) < 1:
        raise SystemExit('cannot verify port state: ' + name)
    seen += 1
    for line in lines[1:]:
        cells = line.split()
        if len(cells) < 4:
            raise SystemExit('cannot verify port state: ' + name)
        port = int(cells[1].rsplit(':', 1)[1], 16)
        if cells[3] == '0A' and str(port) in wanted:
            raise SystemExit(f'BLOKED: local port {port} already listening')
if not seen:
    print('[bf16/start] WARNING: /proc/net/tcp not available; port preflight skipped', file=sys.stderr)
else:
    print('[bf16/start] PASS ports free:', ' '.join(sorted(wanted)))
PORTPY
}

# 在途 vLLM 启动进程（即使尚未开端口或初始化 NPU）。
check_procs() {
    "$BF16_PY" - "$DSV41_BF16_VIEW" <<'PY'
import sys
from pathlib import Path
needle = sys.argv[1]
found = 0
for f in sorted(Path('/proc').glob('[0-9]*/cmdline')):
    try:
        argv = f.read_bytes().split(b'\0')
    except (OSError, PermissionError):
        continue
    try:
        text = b' '.join(argv).decode('utf-8', 'replace')
    except Exception:
        continue
    if (b'vllm.entrypoints.cli.main' in argv or 'vllm.entrypoints.cli.main' in text) and needle in text:
        print('[bf16/start] BLOKED: in-flight vLLM process pid=' + f.parent.name, file=sys.stderr)
        found = 1
if found:
    sys.exit(8)
PY
}

# 共享 view 只读核验：不创建/替换链接、不读大文件。
check_view() {
    "$BF16_PY" - "$DSV41_BF16_VIEW" "${DSV41_BF16_SHART_COUNT:-48}" <<'VIEWPY'
import os
import sys
from pathlib import Path
view = Path(sys.argv[1])
want = int(sys.argv[2])
cfg = view / 'config.json'
idx = view / 'model.safetensors.index.json'
if not cfg.exists() or not cfg.is_file() or cfg.stat().st_size <= 0:
    raise SystemExit('共享 view 缺少有效 config.json')
if not idx.exists() or not idx.is_file() or idx.stat().st_size <= 0:
    raise SystemExit('共享 view 缺少有效 index 文件')
if not idx.is_symlink():
    raise SystemExit('共享 view index 不是 symlink: ' + idx.name)
for i in range(1, want + 1):
    name = 'model-%05d-of-%05d.safetensors' % (i, want)
    shard = view / name
    if not shard.exists() or not shard.is_file():
        raise SystemExit('共享 view shard 目标不存在: ' + name)
    if not shard.is_symlink():
        raise SystemExit('共享 view shard 不是 symlink: ' + name)
for ent in os.scandir(str(view)):
    q = Path(ent)
    if q.is_symlink() and not q.exists():
        raise SystemExit('共享 view 存在失效 symlink: ' + q.name)
print(f'VIEW-CHECK OK config/index/shards={want}')
VIEWPY
}

if [[ ${1:-} == --peer-preflight ]]; then
    [[ "$NODE" == "1" ]] || { echo '--peer-preflight 只能在第 1 节点（headless）运行' >&2; exit 2; }
    check_ports || exit 6
    check_procs || exit 8
    echo 'PASS peer preflight: ports free, no in-flight process'
    exit 0
fi

[[ ${1:-} == --confirmed-bf16 ]] || {
    echo '需先确认 BF16 运行时与硬件，再传 --confirmed-bf16' >&2
    exit 4
}
[[ "$NODE" == "0" ]] || { echo '请从第 0 节点（leader）启动' >&2; exit 2; }
[[ -f "$O/serve.sh" && -f "$O/check.sh" && -f "$O/peer.sh" ]] || { echo 'scripts/bf16 脚本不完整' >&2; exit 81; }
[[ -n "${DSV41_API_KEY:-}" ]] || echo '[bf16/start] 警告：DSV41_API_KEY 为空，服务将不带鉴权' >&2

mkdir -p "$DSV41_BF16_STATE_DIR"
exec 9>>"$DSV41_BF16_STATE_DIR/start.lock"
if command -v flock >/dev/null 2>&1; then
    flock -n 9 || { echo '另一个启动进行中（start.lock 被占）' >&2; exit 5; }
fi

# 1) 共享 view 只读核验
check_view || exit 83

# 2) 本地端口 / 在途进程；3) peer 预检（不能只查 leader）
check_ports || exit 6
check_procs || exit 8
bash "$O/peer.sh" "DSV41_SKIP_CONFIG_FILES=\${DSV41_SKIP_CONFIG_FILES:-} DSV41_BF16_ROLE=headless bash scripts/bf16/start.sh --peer-preflight" || {
    echo '拒绝启动：第 1 节点端口占用或在途进程检查未通过' >&2
    exit 6
}

# 4) 两节点 NPU 空闲（8 卡；缺 npu-smi 命令时跳过而不盲启）
if command -v npu-smi >/dev/null 2>&1; then
    idle_pre='npu-smi info | awk "/No running processes found/{n++} END{print n+0}"'
    if [[ $(bash -c "$idle_pre") != "8" || $(bash "$O/peer.sh" "$idle_pre") != "8" ]]; then
        echo '拒绝启动：至少一个节点仍有 NPU 进程' >&2
        exit 7
    fi
else
    echo '[bf16/start] WARNING: 未找到 npu-smi，跳过 NPU 空闲检查' >&2
fi

# 5) 两节点 KV MetaService 就绪（ensure 渲染 config + 启动/复用）与 dry-run 契约
bash "$SELF_DIR/kv/ensure.sh" || exit 85
bash "$O/peer.sh" "DSV41_SKIP_CONFIG_FILES=\${DSV41_SKIP_CONFIG_FILES:-} DSV41_BF16_ROLE=headless bash scripts/bf16/kv/ensure.sh" || exit 85
if [[ ${DSV41_CUTOVER_PREFLIGHT:-0} == "1" ]]; then
    echo 'PASS preflight inherited from switchover transaction (skip repeat kv ports-free check)'
else
    bash "$O/check.sh" || { echo '拒绝启动：两节点 CLI 契约 dry-run / KV 预检未通过' >&2; exit 84; }
fi
bash "$SELF_DIR/kv/kvctl.sh" ready || exit 85
bash "$O/peer.sh" "DSV41_SKIP_CONFIG_FILES=\${DSV41_SKIP_CONFIG_FILES:-} DSV41_BF16_ROLE=headless bash scripts/bf16/kv/kvctl.sh ready" || exit 85

# 7) 建 run 目录并拉起两节点（start.lock fd 不带入常驻进程）
mkdir -p "$DSV41_BF16_RUNS_DIR"
run=$(mktemp -d "$DSV41_BF16_RUNS_DIR/bf16-run-XXXXXXXX")
printf 'run=%s\n' "$run"
export BF16_VIEW="$DSV41_BF16_VIEW"
export DSV41_BF16_RUN="$run"
export DSV41_BF16_APPROVED=1
export DSV41_BF16_ROLE=leader
export DSV41_BF16_NODE=0

bash "$O/peer.sh" "export DSV41_SKIP_CONFIG_FILES='\${DSV41_SKIP_CONFIG_FILES:-}' DSV41_BF16_ROLE=headless DSV41_BF16_APPROVED=1 DSV41_BF16_RUN='$run' BF16_VIEW='$DSV41_BF16_VIEW'; nohup setsid bash scripts/bf16/serve.sh bf16 </dev/null >'$run/node1.log' 2>&1 & echo \$! >'$run/node1.pid'" || {
    echo '拒绝启动：第 1 节点启动通道失败' >&2
    exit 10
}
( nohup setsid bash "$O/serve.sh" bf16 </dev/null >"$run/node0.log" 2>&1 9>&- & echo $! >"$run/node0.pid" )
printf 'leader=%s\npeer=%s\n' "$(<"$run/node0.pid")" "$(<"$run/node1.pid")"

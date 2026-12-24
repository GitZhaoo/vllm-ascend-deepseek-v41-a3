#!/usr/bin/env bash
# Isolated per-node external KV pool controller.
#
#   bash kvctl.sh check          read-only preflight
#   bash kvctl.sh ensure         capacity + 0101 + render + start local MetaService
#   bash kvctl.sh stop           stop only the MetaService recorded by this pool
#   bash kvctl.sh status         config/process/binding/metrics on this node
#   bash kvctl.sh render-config  write state/node<N>/mmc-*.conf only
#   bash kvctl.sh print-env      print resolved settings (no secrets)
set -Eeuo pipefail

KV_SELF="${BASH_SOURCE[0]:-}"
KV_DIR="$(cd "$(dirname "$KV_SELF")" && pwd)"
KV_PROJECT_DIR="$(cd "$KV_DIR/../../.." && pwd)"
. "$KV_PROJECT_DIR/scripts/bf16/env.sh"
. "$KV_DIR/env.sh"

KV_PY="${KV_POOL_PYTHON:-$(command -v python3.12 || true)}"
KV_PATCH_MARKER='_preempted_req_ids.discard(request.req_id)'
KV_MEMCACHE_MODEL='memcache_hybrid'

log() { printf '[kvpool] %s\n' "$*" >&2; }
warn() { printf '[kvpool] WARN: %s\n' "$*" >&2; }
die() { local rc="${KV_DIE_CODE:-1}"; printf '[kvpool] ERROR: %s\n' "$*" >&2; exit "$rc"; }

read_bindings() {
  "$KV_PY" -S - "$KV_POOL_META_PORT" "$KV_POOL_STORE_PORT" "$KV_POOL_METRICS_PORT" <<'PORTPY'
from pathlib import Path
from socket import inet_ntop, AF_INET, AF_INET6
import sys
wanted=set(map(int,sys.argv[1:]))
for family, name in ((AF_INET,'tcp'),(AF_INET6,'tcp6')):
    p=Path('/proc/net')/name
    if name=='tcp6' and not p.exists(): continue
    for line in p.read_text().splitlines()[1:]:
        cells=line.split(); address, port=cells[1].split(':'); port=int(port,16)
        if cells[3]!='0A' or port not in wanted: continue
        raw=bytes.fromhex(address)
        raw=b''.join(raw[i:i+4][::-1] for i in range(0,len(raw),4)) if sys.byteorder=='little' else raw
        print(f'{port} {inet_ntop(family,raw)} inode={cells[9]}')
PORTPY
}

metrics_read() {
  local body
  body=$(/usr/bin/curl -q --proxy '' --noproxy '*' -sfS --max-time 2 "http://127.0.0.1:${KV_POOL_METRICS_PORT}/metrics" 2>/dev/null) || return 1
  case "$body" in
    *memcache_*) printf '%s' "$body" ;;
    *) return 1 ;;
  esac
}

metrics_ok() {
  metrics_read >/dev/null 2>&1
}

proc_ticks() {
  local pid="$1"
  "$KV_PY" - "$pid" <<'PY'
import sys
pid = sys.argv[1]
try:
    raw = open("/proc/" + pid + "/stat", encoding="ascii").read()
    tail = raw[raw.rfind(")") + 2:].split()
    print(tail[19])
except Exception:
    sys.exit(1)
PY
}

pid_get() {
  local key="$1"
  [ -f "$KV_POOL_META_PID_FILE" ] || return 1
  sed -n "s/^${key}=//p" "$KV_POOL_META_PID_FILE" | head -n 1
}

verify_managed_pid() {
  local pid="$1" rec_pid rec_ticks rec_conf now_ticks owner
  case "$pid" in ''|*[!0-9]*) return 1 ;; esac
  [ -d "/proc/$pid" ] || return 1
  owner=$(stat -c '%u' "/proc/$pid" 2>/dev/null || true)
  [ "$owner" = "$(id -u)" ] || return 1
  rec_pid=$(pid_get pid || true)
  rec_ticks=$(pid_get start_ticks || true)
  rec_conf=$(pid_get meta_conf || true)
  [ "$rec_pid" = "$pid" ] || return 1
  [ "$rec_conf" = "$KV_POOL_META_CONF" ] || return 1
  now_ticks=$(proc_ticks "$pid" || true)
  [ -n "$now_ticks" ] && [ "$rec_ticks" = "$now_ticks" ] || return 1
  "$KV_PY" - "$pid" "$KV_MEMCACHE_MODEL" "$KV_POOL_META_CONF" <<'PY'
import sys
pid, module, conf = sys.argv[1], sys.argv[2], sys.argv[3]
try:
    cmd = open("/proc/" + pid + "/cmdline", "rb").read().replace(b"\0", b" ").decode("utf-8", "replace")
    envs = open("/proc/" + pid + "/environ", "rb").read().split(b"\0")
except Exception:
    sys.exit(1)
want = "from " + module + " import MetaService; MetaService.main()"
if want not in cmd:
    sys.exit(1)
if (("MMC_META_CONFIG_PATH=" + conf).encode()) not in envs:
    sys.exit(1)
PY
}

managed_pid() {
  [ -f "$KV_POOL_META_PID_FILE" ] || return 1
  local pid
  pid=$(pid_get pid || true)
  [ -n "$pid" ] || return 1
  verify_managed_pid "$pid" || return 1
  printf '%s\n' "$pid"
}

write_pid_file() {
  local pid="$1" tics="$2"
  umask 077
  {
    printf 'pid=%s\n' "$pid"
    printf 'start_ticks=%s\n' "$tics"
    printf 'meta_conf=%s\n' "$KV_POOL_META_CONF"
    printf 'metrics_port=%s\n' "$KV_POOL_METRICS_PORT"
  } > "$KV_POOL_META_PID_FILE"
}

check_python() {
  if [ -z "$KV_PY" ] || [ ! -x "$KV_PY" ]; then
    printf '[kvpool] CHECK FAIL python: runtime Python 3.12 not found\n' >&2
    return 1
  fi
  printf '[kvpool] CHECK PASS python: %s\n' "$KV_PY"
}

find_patch_file() {
  local root="${KV_POOL_ROOTFS:-${R:-}}" ws f
  [ -n "$root" ] && [ -d "$root" ] || return 1
  while IFS= read -r ws; do
    while IFS= read -r f; do
      if grep -qF -- "$KV_PATCH_MARKER" "$f" 2>/dev/null; then
        printf '%s\n' "$f"
        return 0
      fi
    done < <(find "$ws" -maxdepth 8 -type f -name 'pool_scheduler.py' -print 2>/dev/null || true)
  done < <(find "$root" -maxdepth 1 -type d -name '*workspace' -print 2>/dev/null || true)
  return 1
}

check_patch() {
  local f
  f=$(find_patch_file || true)
  if [ -z "$f" ]; then
    printf '[kvpool] CHECK FAIL 0101: pool_scheduler.py not found under %s\n' "$KV_POOL_ROOTFS" >&2
    return 1
  fi
  if ! grep -qF -- "$KV_PATCH_MARKER" "$f"; then
    printf '[kvpool] CHECK FAIL 0101: marker missing in %s\n' "$f" >&2
    printf '[kvpool]   Apply/repair the source patch first; refusing to bypass.\n' >&2
    return 1
  fi
  printf '[kvpool] CHECK PASS 0101: %s\n' "$f"
}

check_capacity() {
  local dram ranks reserve total memtotal_kib memavail_kib memtotal_gib memavail_gib limit_gib
  local cg_limit_file cg_usage_file cg_limit cg_usage cg_avail_gib shm_dir shm_avail_b shm_avail_gib
  dram="${KV_POOL_DRAM_GB:-32}"
  ranks="${KV_POOL_RANKS_PER_NODE:-16}"
  reserve="${KV_POOL_MIN_FREE_GIB:-64}"
  if ! [[ "$dram" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then
    printf '[kvpool] CHECK FAIL capacity: invalid KV_POOL_DRAM_GB=%s\n' "$dram" >&2
    return 1
  fi
  total=$(awk -v d="$dram" -v r="$ranks" 'BEGIN {printf "%.1f", d * r}')
  read -r memtotal_kib memavail_kib < <(awk '/^MemTotal:/ {t=$2} /^MemAvailable:/ {a=$2} END {print t, a}' /proc/meminfo 2>/dev/null || true)
  if [ -z "${memtotal_kib:-}" ] || [ -z "${memavail_kib:-}" ] || [ "${memtotal_kib:-0}" -le 0 ]; then
    printf '[kvpool] CHECK FAIL capacity: cannot read MemTotal/MemAvailable from /proc/meminfo\n' >&2
    return 1
  fi
  memtotal_gib=$(awk -v k="$memtotal_kib" 'BEGIN {printf "%.1f", k / 1024 / 1024}')
  memavail_gib=$(awk -v k="$memavail_kib" 'BEGIN {printf "%.1f", k / 1024 / 1024}')
  limit_gib=$(awk -v t="$memtotal_gib" -v p="$KV_POOL_MAX_MEM_PCT" 'BEGIN {printf "%.1f", t * p / 100}')
  if ! awk -v total="$total" -v limit="$limit_gib" -v avale="$memavail_gib" -v reserve="$reserve" \
        'BEGIN {exit !(total <= limit && total <= avale - reserve)}'; then
    printf '[kvpool] CHECK FAIL capacity host node%s: requested %s GiB > min(host cap %s, available-reserve %.1f) GiB\n' \
      "${NODE:-?}" "$total" "$limit_gib" "$(awk -v a="$memavail_gib" -v r="$reserve" 'BEGIN {print a-r}')" >&2
    return 1
  fi
  printf '[kvpool] CHECK PASS capacity host node%s: pool=%s GiB, MemTotal=%s GiB, available=%s GiB, cap=%s GiB, reserve=%s GiB\n' \
    "${NODE:-?}" "$total" "$memtotal_gib" "$memavail_gib" "$limit_gib" "$reserve"

  cg_limit_file=/sys/fs/cgroup/memory/memory.limit_in_bytes
  cg_usage_file=/sys/fs/cgroup/memory/memory.usage_in_bytes
  if [ ! -r "$cg_limit_file" ] || [ ! -r "$cg_usage_file" ]; then
    printf '[kvpool] CHECK FAIL cgroup: memory.limit_in_bytes/usage_in_bytes unavailable\n' >&2
    return 1
  fi
  cg_limit=$(cat "$cg_limit_file" 2>/dev/null || true)
  cg_usage=$(cat "$cg_usage_file" 2>/dev/null || true)
  if ! [[ "$cg_limit" =~ ^[0-9]+$ ]] || ! [[ "$cg_usage" =~ ^[0-9]+$ ]]; then
    printf '[kvpool] CHECK FAIL cgroup: non-numeric limit=%s usage=%s\n' "$cg_limit" "$cg_usage" >&2
    return 1
  fi
  if awk -v l="$cg_limit" 'BEGIN {exit !(l > 0 && l < 10000000000000000000)}'; then
    cg_avail_gib=$(awk -v l="$cg_limit" -v u="$cg_usage" 'BEGIN {printf "%.1f", (l - u) / 1024 / 1024 / 1024}')
    if ! awk -v total="$total" -v avale="$cg_avail_gib" -v reserve="$reserve" \
          'BEGIN {exit !(total <= avale - reserve)}'; then
      printf '[kvpool] CHECK FAIL cgroup node%s: pool=%s GiB > cgroup available-reserve (%s - %s) GiB\n' \
        "${NODE:-?}" "$total" "$cg_avail_gib" "$reserve" >&2
      return 1
    fi
    printf '[kvpool] CHECK PASS cgroup node%s: limit=%s bytes, usage=%s bytes, available=%s GiB, pool=%s GiB reserve=%s GiB\n' \
      "${NODE:-?}" "$cg_limit" "$cg_usage" "$cg_avail_gib" "$total" "$reserve"
  else
    printf '[kvpool] WARN cgroup node%s: limit appears unlimited (%s); not used as finite cap\n' "${NODE:-?}" "$cg_limit"
  fi

  shm_dir=""
  for d in /dev/shm /dev/sm; do
    if [ -d "$d" ]; then shm_dir="$d"; break; fi
  done
  if [ -z "$shm_dir" ]; then
    printf '[kvpool] CHECK FAIL dev_shm: /dev/shm not found\n' >&2
    return 1
  fi
  shm_avail_b=$(df -B1 "$shm_dir" 2>/dev/null | tail -n 1 | awk '{print $4}')
  if ! [[ "${shm_avail_b:-}" =~ ^[0-9]+$ ]]; then
    printf '[kvpool] CHECK FAIL dev_shm: cannot read available bytes for %s\n' "$shm_dir" >&2
    return 1
  fi
  shm_avail_gib=$(awk -v b="$shm_avail_b" 'BEGIN {printf "%.1f", b / 1024 / 1024 / 1024}')
  if ! awk -v total="$total" -v avale="$shm_avail_gib" 'BEGIN {exit !(total <= avale)}'; then
    printf '[kvpool] CHECK FAIL dev_shm node%s: %s available=%s GiB < pool=%s GiB\n' \
      "${NODE:-?}" "$shm_dir" "$shm_avail_gib" "$total" >&2
    return 1
  fi
  printf '[kvpool] CHECK PASS dev_shm node%s: %s available=%s GiB, pool=%s GiB\n' "${NODE:-?}" "$shm_dir" "$shm_avail_gib" "$total"
}

check_templates() {
  [ -f "$KV_POOL_TEMPLATE_DIR/mmc-local.conf.in" ] || return 1
  [ -f "$KV_POOL_TEMPLATE_DIR/mmc-meta.conf.in" ] || return 1
  return 0
}

check_ports_free() {
  local bindings pid
  if ! bindings=$(read_bindings); then
    log 'CHECK FAIL ports: cannot read TCP binding state'
    return 1
  fi
  if [ -n "$bindings" ]; then
    if pid=$(managed_pid 2>/dev/null) && metrics_ok; then
      printf '[kvpool] CHECK PASS ports node%s: 5310/6310/8310 owned by managed MetaService pid=%s\n' "$NODE" "$pid"
      return 0
    fi
    printf '[kvpool] CHECK FAIL ports node%s: already listening:\n%s\n' "$NODE" "$bindings" >&2
    return 1
  fi
  printf '[kvpool] CHECK PASS ports node%s: meta=%s store=%s metrics=%s free\n' \
    "$NODE" "$KV_POOL_META_PORT" "$KV_POOL_STORE_PORT" "$KV_POOL_METRICS_PORT"
}

render_config() {
  umask 077
  mkdir -p "$KV_POOL_STATE_DIR" "$KV_POOL_STATE_DIR/logs"
  mp "$KV_POOL_TEMPLATE_DIR/mmc-local.conf.in" "$KV_POOL_LOCAL_CONF" "$KV_POOL_META_PORT" "$KV_POOL_STORE_PORT" "$KV_POOL_DRAM_GB" 2>/dev/null || die "render local conf failed"
  mp "$KV_POOL_TEMPLATE_DIR/mmc-meta.conf.in" "$KV_POOL_META_CONF" "$KV_POOL_META_PORT" "$KV_POOL_STORE_PORT" "$KV_POOL_METRICS_PORT" 2>/dev/null || die "render meta conf failed"
  append_logging "$KV_POOL_META_CONF" || die "append meta logging policy failed"
  printf '%s\n' "$KV_POOL_LOCAL_CONF"
}

append_logging() {
  local f="$1" prefix
  prefix=$(sed -n 's/^\(.*\.\)log_level =.*/\1/p' "$f" | head -n 1)
  [ -n "$prefix" ] || return 1
  {
    printf '%slog_output_target = screen\n' "$prefix"
    printf '%slog_path = %s\n' "$prefix" "$KV_POOL_STATE_DIR"
  } >> "$f"
  grep -qF "${prefix}log_output_target = screen" "$f" || return 1
  grep -qF "${prefix}log_path = $KV_POOL_STATE_DIR" "$f" || return 1
  return 0
}

mp() {
  local src="$1" dst="$2" p1="$3" p2="$4" p3="$5" tmp
  [ -f "$src" ] || return 1
  tmp="$dst.tmp.$$"
  sed -e "s/5310/$p1/g" -e "s/6310/$p2/g" -e "s/32GB/${p3}GB/g" -e "s/8310/$p3/g" "$src" > "$tmp" || { rm -f "$tmp"; return 1; }
  mv -f "$tmp" "$dst"
}

clear_stale_pid() {
  [ -f "$KV_POOL_META_PID_FILE" ] || return 0
  local pid
  pid=$(pid_get pid || true)
  if [ -z "$pid" ] || [ ! -d "/proc/$pid" ]; then
    log "removing stale pid record pid=${pid:-unknown}"
    rm -f "$KV_POOL_META_PID_FILE"
    return 0
  fi
  die "pid metadata names live process $pid but identity does not match this pool; refusing to touch it"
}

lock_begin() {
  umask 077
  mkdir -p "$KV_POOL_STATE_DIR"
  [ -x /usr/bin/flock ] || die "flock helper /usr/bin/flock missing"
  exec 9>>"$KV_POOL_STATE_DIR/control.flock"
  if ! /usr/bin/flock -x -w 10 9; then
    printf '[kvpool] ERROR: could not acquire per-node state flock within 10s\n' >&2
    exit 75
  fi
  trap 'exec 9>&-' EXIT
}

start_meta() {
  local pid tics try
  check_python || die "runtime Python 3.12 missing"
  check_capacity || die "capacity preflight failed; refusing to bypass"
  check_patch || die "0101 correctness gate failed; refusing to bypass"
  render_config >/dev/null
  umask 077
  mkdir -p "$(dirname "$KV_POOL_META_LOG")" "$(dirname "$KV_POOL_META_PID_FILE")"
  if pid=$(managed_pid 2>/dev/null); then
    if metrics_ok; then
      log "reusing managed MetaService pid=$pid metrics=:$KV_POOL_META_PORT"
      return 0
    fi
    die "managed MetaService pid=$pid exists but metrics :$KV_POOL_META_PORT is not healthy; stop first"
  fi
  clear_stale_pid
  if metrics_ok; then
    die "isolated metrics :$KV_POOL_META_PORT responds without managed pid metadata; refusing to adopt/kill unknown process"
  fi
  check_ports_free || die "isolated ports are occupied; refusing to start/reuse foreign process"
  check_templates || die "config templates missing"

  local pycode="from ${KV_MEMCACHE_MODEL} import MetaService; MetaService.main()"
  # FD 9 is the control flock; keep it in this lock-holder only, never in MetaService.
  MMC_META_CONFIG_PATH="$KV_POOL_META_CONF" nohup "$KV_PY" -c "$pycode" 9>&- >"$KV_POOL_META_LOG" 2>&1 &
  pid=$!
  tics=""
  for try in $(seq 1 10); do
    tics=$(proc_ticks "$pid" || true)
    [ -n "$tics" ] && break
    [ -d "/proc/$pid" ] || break
    sleep 0.1
  done
  if [ -z "$tics" ]; then
    if [ -d "/proc/$pid" ]; then
      write_pid_file "$pid" "unknown"
      tail -n 30 "$KV_POOL_META_LOG" >&2 || true
      die "spawned MetaService pid=$pid is alive but start ticks could not be read; metadata retained"
    fi
    die "spawned MetaService pid=$pid exited immediately; see $KV_POOL_META_LOG"
  fi
  write_pid_file "$pid" "$tics"
  local i
  for i in $(seq 1 60); do
    if metrics_ok && verify_managed_pid "$pid"; then
      log "MetaService ready on node${NODE} pid=$pid metrics=:$KV_POOL_META_PORT conf=$KV_POOL_META_CONF"
      return 0
    fi
    kill -0 "$pid" 2>/dev/null || break
    sleep 1
  done

  tail -n 30 "$KV_POOL_META_LOG" >&2 || true
  if verify_managed_pid "$pid"; then
    die "MetaService not ready within 60s; live pid=$pid remains managed, metadata retained; inspect then use stop.sh"
  fi
  local rec_tics cur_tics
  rec_tics=$(pid_get start_ticks || true)
  cur_tics=$(proc_ticks "$pid" || true)
  if [ -n "$rec_tics" ] && [ -n "$cur_tics" ] && [ "$rec_tics" = "$cur_tics" ]; then
    die "MetaService not ready and wrong live process holds pid=$pid; metadata retained for inspection"
  fi
  rm -f "$KV_POOL_META_PID_FILE"
  die "MetaService pid=$pid exited before readiness; confirmed exit, stale metadata removed"
}

pidfd_term_wait() {
  local pid="$1" tics="$2" conf="$3" module="$4" rc
  set +e
  "$KV_PY" - "$pid" "$tics" "$conf" "$module" <<'PY'
import os
import select
import signal
import sys
pid_text, want_ticks, want_conf, want_mod = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
pid = int(pid_text)
fd = None

def current_ticks():
    try:
        raw = open("/proc/" + pid_text + "/stat").read()
        return raw[raw.rfind(")") + 2:].split()[19]
    except Exception:
        return None

try:
    try:
        fd = os.pidfd_open(pid)
    except Exception:
        sys.exit(0 if not os.path.exists("/proc/" + pid_text) else 22)
    if current_ticks() != want_ticks:
        sys.exit(20)
    try:
        if os.stat("/proc/" + pid_text).st_uid != os.getuid():
            sys.exit(20)
    except Exception:
        sys.exit(20)
    try:
        cmd = open("/proc/" + pid_text + "/cmdline", "rb").read().replace(b"\0", b" ").decode("utf-8", "replace")
        envs = open("/proc/" + pid_text + "/environ", "rb").read().split(b"\0")
    except Exception:
        sys.exit(20)
    if ("from " + want_mod + " import MetaService; MetaService.main()") not in cmd:
        sys.exit(20)
    if (("MMC_META_CONFIG_PATH=" + want_conf).encode()) not in envs:
        sys.exit(20)
    try:
        signal.pidfd_send_signal(fd, signal.SIGTERM)
    except Exception as exc:
        sys.stderr.write("pidfd send error: " + repr(exc))
        if not os.path.exists("/proc/" + pid_text):
            sys.exit(0)
        sys.exit(22)
    p = select.poll()
    p.register(fd, getattr(select, "POLLIN") | getattr(select, "POLLHUP"))
    if not p.poll(30000):
        sys.exit(21)
    sys.exit(0)
except Exception as exc:
    sys.stderr.write("pidfd helper error: " + repr(exc) + "\n")
    sys.exit(22)
finally:
    if fd is not None:
        try:
            os.close(fd)
        except Exception:
            pass
PY
  rc=$?
  return "$rc"
}

stop_meta() {
  local pid tics conf rc
  if [ ! -f "$KV_POOL_META_PID_FILE" ]; then
    if metrics_ok; then
      die "isolated metrics :$KV_POOL_META_PORT responds without pid metadata; refusing to stop unknown process"
    fi
    log "MetaService not running on node${NODE} (no pid metadata)"
    return 0
  fi
  pid=$(pid_get pid || true)
  if [ -z "$pid" ] || [ ! -d "/proc/$pid" ]; then
    rm -f "$KV_POOL_META_PID_FILE"
    if metrics_ok; then die "stale pid cleaned, but isolated metrics still responds; refusing to stop unknown process"; fi
    log "cleaned stale pid metadata; no live process to stop"
    return 0
  fi
  if ! verify_managed_pid "$pid"; then
    die "live pid=$pid does not match managed MetaService identity; metadata retained and refusing to signal"
  fi
  tics=$(pid_get start_ticks || true)
  conf=$(pid_get meta_conf || true)
  if [ "$conf" != "$KV_POOL_META_CONF" ]; then
    die "pid metadata config mismatch for pid=$pid; metadata retained and refusing to signal"
  fi
  log "stopping pid=$pid with held pidfd SIGTERM only"

  set +e
  pidfd_term_wait "$pid" "$tics" "$conf" "$KV_MEMCACHE_MODEL"
  rc=$?
  set -e
  case "$rc" in
    0)
      rm -f "$KV_POOL_META_PID_FILE"
      if metrics_ok; then die "managed pid=$pid exited, but metrics still responds; metadata removed; investigate another listener"; fi
      log "MetaService stopped on node${NODE} (pidfd exit confirmed)"
      ;;
    20)
      die "pidfd identity verification failed for pid=$pid; no signal sent and metadata retained"
      ;;
    21)
      die "pid=$pid still alive 30s after pidfd SIGTERM; no KILL sent and metadata retained; investigate before retry"
      ;;
    *)
      die "pidfd SIGTERM helper failed rc=$rc; metadata retained for pid=$pid"
      ;;
  esac
}

show_bindings() {
  local p lines bindings
  if ! bindings=$(read_bindings); then printf '  binding: unavailable\n'; return 1; fi
  for p in "$KV_POOL_META_PORT" "$KV_POOL_STORE_PORT" "$KV_POOL_METRICS_PORT"; do
    lines=$(awk -v p="$p" '$1==p' <<<"$bindings")
    if [ -n "$lines" ]; then
      printf '%s\n' "$lines" | sed 's/^/  binding: port /'
    else
      printf '  binding: :%s NOT listening\n' "$p"
    fi
  done
}

show_metrics() {
  local body
  if ! body=$(metrics_read 2>/dev/null); then
    printf '  metrics: unavailable at http://127.0.0.1:%s/metrics\n' "$KV_POOL_METRICS_PORT"
    return 1
  fi
  printf '  metrics: reachable at http://127.0.0.1:%s/metrics\n' "$KV_POOL_METRICS_PORT"
  printf '%s\n' "$body" | grep -E '^memcache_|^external_prefix_cache_' | head -n 20 | sed 's/^/  /' || true
  return 0
}

show_status() {
  local rc=0 pid
  printf '=== isolated external KV pool: node%s (%s) ===\n' "${NODE:-?}" "${IP:-?}"
  printf '  backend=%s protocol=%s role=kv_both\n' "$KV_POOL_BACKEND" "$KV_POOL_PROTOCOL"
  printf '  topology TP%s x DP%s total (DP%s local/node), local ranks=%s\n' \
    "$KV_POOL_TP" "$KV_POOL_DP_TOTAL" "$KV_POOL_DP_LOCAL" "$KV_POOL_RANKS_PER_NODE"
  printf '  per-node pool=%s GiB/rank x %s=%s GiB, independent host_shm per node\n' \
    "$KV_POOL_DRAM_GB" "$KV_POOL_RANKS_PER_NODE" "$(awk -v d="$KV_POOL_DRAM_GB" -v r="$KV_POOL_RANKS_PER_NODE" 'BEGIN {printf "%.1f", d*r}')"
  printf '  ports meta=%s store=%s metrics=%s\n' "$KV_POOL_META_PORT" "$KV_POOL_STORE_PORT" "$KV_POOL_METRICS_PORT"
  printf '  state=%s\n' "$KV_POOL_STATE_DIR"
  printf '  local_conf=%s\n' "$KV_POOL_LOCAL_CONF"
  printf '  env MMC_LOCAL_CONFIG_PATH=%s\n' "$MMC_LOCAL_CONFIG_PATH"
  printf '  KV_ARGS items=%s\n' "${#KV_ARGS[@]}"
  check_patch || rc=8
  check_capacity || rc=8
  if [ -f "$KV_POOL_META_PID_FILE" ]; then
    pid=$(pid_get pid || true)
    if [ -n "$pid" ] && verify_managed_pid "$pid"; then
      printf '  process: RUNNING pid=%s identity=verified\n' "$pid"
      show_bindings
      show_metrics || true
    else
      printf '  process: IDENTITY MISMATCH pid=%s (metadata retained for safety)\n' "${pid:-unknown}"
      rc=5
    fi
  else
    printf '  process: not running (no managed pid metadata)\n'
    show_bindings
    show_metrics || true
    [ "$rc" -ne 0 ] || rc=3
  fi
  return "$rc"
}

print_env() {
  cat <<EOF
node=${NODE:-}
ip=${IP:-}
kv_pool_on=$KV_POOL_ON
backend=$KV_POOL_BACKEND
protocol=$KV_POOL_PROTOCOL
dram_gb=$KV_POOL_DRAM_GB
ranks_per_node=$KV_POOL_RANKS_PER_NODE
ranks_total=$KV_POOL_TOTAL_RANKS
max_mem_pct=$KV_POOL_MAX_MEM_PCT
min_free_gib=$KV_POOL_MIN_FREE_GIB
meta_port=$KV_POOL_META_PORT
store_port=$KV_POOL_STORE_PORT
metrics_port=$KV_POOL_METRICS_PORT
state_dir=$KV_POOL_STATE_DIR
local_conf=$KV_POOL_LOCAL_CONF
meta_conf=$KV_POOL_META_CONF
pid_file=$KV_POOL_META_PID_FILE
meta_log=$KV_POOL_META_LOG
MMC_LOCAL_CONFIG_PATH=$MMC_LOCAL_CONFIG_PATH
KV_ARGS_JSON=$KV_POOL_JSON
EOF
}

validate_config() {
  local local_conf="${1:-$KV_POOL_LOCAL_CONF}" meta_conf="${2:-$KV_POOL_META_CONF}"
  if [ -z "${KV_PY:-}" ] || [ ! -x "${KV_PY:-}" ]; then
    printf '[kvpool] CHECK FAIL config node%s: validator needs runtime Python\n' "${NODE:-?}" >&2
    return 1
  fi
  "$KV_PY" - "$local_conf" "$meta_conf" "$KV_POOL_STATE_DIR" "$KV_POOL_META_PORT" "$KV_POOL_STORE_PORT" "$KV_POOL_METRICS_PORT" "$KV_POOL_DRAM_GB" "${NODE:-?}" <<'KVVALPY'
import sys

local_conf, meta_conf, state_dir, meta_port, store_port, metrics_port, dram_gb, node = sys.argv[1:9]
errors = []


def report(level, message):
    stream = sys.stderr if level == "FAIL" else sys.stdout
    stream.write("[kvpool] CHECK %s config node%s: %s\n" % (level, node, message))


def read_kv(path, name):
    try:
        with open(path, "r", encoding="utf-8") as handle:
            raw_lines = handle.read().splitlines()
    except Exception as exc:
        errors.append("%s: cannot read %s: %s" % (name, path, exc))
        return []
    items = []
    for lineno, line in enumerate(raw_lines, 1):
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        if "=" not in text:
            errors.append("%s:%s: malformed line (missing '=')" % (name, lineno))
            continue
        key, value = text.split("=", 1)
        items.append((key.strip(), value.strip()))
    return items


def check_section(name, path, expected, forbidden, exact_count):
    items = read_kv(path, name)
    expected_map = dict(expected)
    keys = [key for key, _ in items]
    if exact_count and len(items) != len(expected):
        errors.append("%s: expected exactly %s keys, found %s" % (name, len(expected), len(items)))
    if len(set(keys)) != len(keys):
        dups = sorted({key for key in keys if keys.count(key) > 1})
        errors.append("%s: duplicate keys: %s" % (name, ", ".join(dups)))
    for key in keys:
        if key in forbidden:
            errors.append("%s: forbidden key present: %s" % (name, key))
    for key, value in items:
        if key in expected_map and value != expected_map[key]:
            errors.append("%s: %s expected '%s', got '%s'" % (name, key, expected_map[key], value))
    missing = [key for key in expected_map if key not in keys]
    if missing:
        errors.append("%s: missing keys: %s" % (name, ", ".join(missing)))
    unexpected = sorted({key for key in keys if key not in expected_map})
    if unexpected:
        errors.append("%s: unexpected keys: %s" % (name, ", ".join(unexpected)))
    return items


expected_local = [
    ("ock.mmc.meta_service_url", "tcp://127.0.0.1:" + meta_port),
    ("ock.mmc.local_service.config_store_url", "tcp://127.0.0.1:" + store_port),
    ("ock.mmc.log_level", "info"),
    ("ock.mmc.local_service.world_size", "256"),
    ("ock.mmc.local_service.protocol", "host_shm"),
    ("ock.mmc.local_service.dram.size", dram_gb + "GB"),
]
forbidden_local = ("ock.mmc.log_output_target", "ock.mmc.log_path")

expected_meta = [
    ("ock.mmc.meta_service_url", "tcp://127.0.0.1:" + meta_port),
    ("ock.mmc.meta_service.config_store_url", "tcp://127.0.0.1:" + store_port),
    ("ock.mmc.meta_service.metrics_url", "http://127.0.0.1:" + metrics_port),
    ("ock.mmc.log_level", "info"),
    ("ock.mmc.log_output_target", "screen"),
    ("ock.mmc.log_path", state_dir),
]

local_items = check_section("mmc-local.conf", local_conf, expected_local, forbidden_local, True)
meta_items = check_section("mmc-meta.conf", meta_conf, expected_meta, (), True)

if not state_dir.startswith("/") or not state_dir.rstrip("/").endswith("state/node" + node):
    errors.append("state dir is not an absolute state/node%s path: %s" % (node, state_dir))
meta_log_paths = [value for key, value in meta_items if key == "ock.mmc.log_path"]
if any(not value.startswith("/") for value in meta_log_paths):
    errors.append("mmc-meta.conf: log_path must be an absolute path")
if state_dir not in meta_log_paths:
    errors.append("mmc-meta.conf: log_path must be state/node%s (%s)" % (node, state_dir))

if errors:
    for message in errors:
        report("FAIL", message)
    sys.exit(1)

report("PASS", "mmc-local.conf keys=6 only: meta_service_url/config_store_url 5310/6310, log_level=info, world_size=256, protocol=host_shm, dram.size=%sGB; no log_output_target/log_path" % dram_gb)
report("PASS", "mmc-meta.conf keys=6: base4 + log_output_target=screen + log_path=%s" % state_dir)
sys.exit(0)
KVVALPY
}

report_residual_shm_files() {
  local d shm_dir="" f count=0 bytes=0 size mib
  for d in /dev/shm /dev/sm; do
    if [ -d "$d" ]; then shm_dir="$d"; break; fi
  done
  if [ -z "$shm_dir" ]; then
    printf '[kvpool] HINT residual: shm dir unavailable; no residual scan performed (read-only)\n'
    return 0
  fi
  for f in "$shm_dir"/memfabric_hybrid_*; do
    [ -e "$f" ] || continue
    size=$(stat -c '%s' "$f" 2>/dev/null || true)
    [[ "${size:-}" =~ ^[0-9]+$ ]] || size=0
    count=$((count + 1))
    bytes=$((bytes + size))
  done
  mib=$(awk -v b="$bytes" 'BEGIN {printf "%.1f", b / 1024 / 1024}')
  printf '[kvpool] HINT residual %s/memfabric_hybrid_* node%s: count=%s bytes=%s MiB=%s (read-only; not removed)\n' \
    "$shm_dir" "${NODE:-?}" "$count" "$bytes" "$mib"
  return 0
}

check_all() {
  local rc=0
  check_python || rc=1
  if check_templates; then printf '[kvpool] CHECK PASS templates\n'; else printf '[kvpool] CHECK FAIL templates missing\n' >&2; rc=1; fi
  validate_config || rc=1
  check_capacity || rc=1
  check_patch || rc=1
  check_ports_free || rc=1
  report_residual_shm_files
  if [ -n "${KV_POOL_JSON:-}" ] && [[ "$KV_POOL_JSON" == *'"backend":"memcache"'* ]]; then
    printf '[kvpool] CHECK PASS KV_ARGS: %s item(s)\n' "${#KV_ARGS[@]}"
  else
    printf '[kvpool] CHECK FAIL KV_ARGS JSON\n' >&2
    rc=1
  fi
  return "$rc"
}

# Check the live pool without rerendering config or applying new-pool capacity checks.
require_ready() {
  local pid bindings
  pid=$(managed_pid) || die "node${NODE}: no identity-verified MetaService"
  bindings=$(read_bindings) || die "node${NODE}: cannot read KV listener state"
  "$KV_PY" -S - "$pid" "$bindings" "$KV_POOL_META_PORT" "$KV_POOL_STORE_PORT" "$KV_POOL_METRICS_PORT" <<'READY_PY' || die "node${NODE}: KV listener ownership or loopback check failed"
import os, sys
pid, bindings, *ports = sys.argv[1:]
seen = set()
fds = set()
with os.scandir(f'/proc/{pid}/fd') as entries:
    for entry in entries:
        try:
            fds.add(os.readlink(entry.path))
        except FileNotFoundError:
            continue
for line in bindings.splitlines():
    port, address, inode = line.split()
    if port in seen or address != '127.0.0.1' or not inode.startswith('inode=') or f'socket:[{inode[6:]}]' not in fds:
        sys.exit(1)
    seen.add(port)
sys.exit(seen != set(ports))
READY_PY
  metrics_ok && verify_managed_pid "$pid" || die "node${NODE}: managed KV metrics/identity check failed"
  log "READY node${NODE} pid=$pid verified loopback listeners and metrics"
}

case "${1:-status}" in
  check)          check_all ;;
  ensure|start)   lock_begin; start_meta ;;
  stop)           lock_begin; stop_meta ;;
  status)         show_status ;;
  ready)          require_ready ;;
  render-config)  render_config >/dev/null; log "rendered configs in $KV_POOL_STATE_DIR" ;;
  validate-config)
                  validate_config "${2:-$KV_POOL_LOCAL_CONF}" "${3:-$KV_POOL_META_CONF}" ;;
  print-env)      print_env ;;
  *) printf 'usage: %s {check|ensure|stop|status|ready|render-config|validate-config|print-env}\n' "$0" >&2; exit 2 ;;
esac

#!/usr/bin/env bash
# Build the Ascend 910C (A3) Low-M Pure-AIV HcPre kernel (v8, TILING_KEY=2)
# and patched host tiling library (libcust_opmaster_rt2.0.so).
#
# By default, builds artifacts into an isolated directory ($OUT_DIR, default
# /tmp/dsv41-hcpre-a3-out) WITHOUT touching rootfs034/ (safe while a production
# a host is actively serving from rootfs034/).
#
# Usage:
#   # 1. Build artifacts only (zero impact on live rootfs034):
#   bash scripts/build_hc_pre_a3_opt.sh [--out-dir /path/to/out]
#
#   # 2. Build and install into a stopped rootfs (creates .orig backups once):
#   bash scripts/build_hc_pre_a3_opt.sh --install-rootfs /path/to/rootfs034
#
#   # 3. Revert an installed rootfs from .orig backups:
#   bash scripts/build_hc_pre_a3_opt.sh --revert-rootfs /path/to/rootfs034
#
# Install/revert refuse to run while a vLLM service using this repo is live.
# For an emergency hot-swap (kernel is loaded at process start, so a running
# instance is unaffected) set ALLOW_LIVE_ROOTFS=1.
set -Eeuo pipefail

SELF_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJ_ROOT=$(cd "$SELF_DIR/.." && pwd)
SRC_ROOTFS="${DSV41_ROOTFS:-$PROJ_ROOT/rootfs034}"
HEADER_SRC="$SELF_DIR/patches/vllm-ascend-v0.34/hc_pre_a3/hc_pre_aiv48.h"
OUT_DIR="/tmp/dsv41-hcpre-a3-out"
INSTALL_ROOTFS=""
REVERT_ROOTFS=""
BS_MAX=12

while [[ $# -gt 0 ]]; do
  case "$1" in
    --src-rootfs)     SRC_ROOTFS="$2"; shift 2 ;;
    --out-dir)        OUT_DIR="$2"; shift 2 ;;
    --install-rootfs) INSTALL_ROOTFS="$2"; shift 2 ;;
    --revert-rootfs)  REVERT_ROOTFS="$2"; shift 2 ;;
    --bs-max)         BS_MAX="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,20p' "$0"
      exit 0
      ;;
    *) echo "[hcpre-a3] Unknown option: $1" >&2; exit 2 ;;
  esac
done

BIN_STEM="HcPre_6c9f0fa710253eff38b1c0e6be6a67be"
REL_TILING="vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64/libcust_opmaster_rt2.0.so"
REL_KERNEL_DIR="vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer/op_impl/ai_core/tbe/kernel/ascend910_93/hc_pre"

# ---- live-service guard -----------------------------------------------------
# Installing/reverting replaces files inside rootfs034 that a running vLLM
# supervisor has open. Refuse by default; the operator can override explicitly.
assert_rootfs_stopped() {
  [[ "${ALLOW_LIVE_ROOTFS:-0}" = "1" ]] && return 0
  local live
  live=$(ps -eo args 2>/dev/null | grep -E "[v]llm\.entrypoints\.cli\.main|[p]refix_router\.py" || true)
  if [[ -n "$live" ]]; then
    echo "[hcpre-a3] ❌ vLLM 服务仍在运行，拒绝修改 rootfs；请先 STOP=1 bash scripts/serve.sh" >&2
    echo "$live" >&2
    echo "[hcpre-a3] 如确需热替换（内核在进程启动时加载），设置 ALLOW_LIVE_ROOTFS=1 重试。" >&2
    exit 3
  fi
}

if [[ -n "$REVERT_ROOTFS" || -n "$INSTALL_ROOTFS" ]]; then
  assert_rootfs_stopped
fi

if [[ -n "$REVERT_ROOTFS" ]]; then
  for rel in "$REL_TILING" "$REL_KERNEL_DIR/${BIN_STEM}.o" "$REL_KERNEL_DIR/${BIN_STEM}.json"; do
    dst="$REVERT_ROOTFS/$rel"
    if [[ -f "${dst}.orig" ]]; then
      mv -f "${dst}.orig" "$dst"
      echo "[hcpre-a3] Reverted: $dst"
    else
      echo "[hcpre-a3] No backup found (skipping): ${dst}.orig"
    fi
  done
  exit 0
fi

[[ -f "$HEADER_SRC" ]] || { echo "[hcpre-a3] Missing header: $HEADER_SRC" >&2; exit 1; }

CANN=$(find "$SRC_ROOTFS/usr/local/Ascend" -maxdepth 1 -type d -name 'cann-*' | sort -V | tail -1)
PY_HOME=$(find "$SRC_ROOTFS/usr/local" -maxdepth 1 -type d -name 'python3.12*' | sort -V | tail -1)
PY="$PY_HOME/bin/python3.12"
CSRC="$SRC_ROOTFS/vllm-workspace/vllm-ascend/csrc"
CBUILD="$CSRC/build"
CUST_ROOT="$SRC_ROOTFS/vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer"
SRC_DYNAMIC="$CUST_ROOT/op_impl/ai_core/tbe/custom_transformer_impl/dynamic/hc_pre.py"
SRC_ASCENDC="$CUST_ROOT/op_impl/ai_core/tbe/custom_transformer_impl/ascendc/hc_pre"
PARAM_JSON="$CBUILD/binary/ascend910_93/gen/${BIN_STEM}_param.json"

WORK=$(mktemp -d /tmp/dsv41-hcpre-work.XXXXXX)
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/src/dynamic" "$WORK/src/ascendc/common" "$WORK/out" "$WORK/host" "$OUT_DIR"

# =============================================================================
# Part 1: Patch & recompile hc_pre_tiling.cpp + relink libcust_opmaster_rt2.0.so
# =============================================================================
cp "$CSRC/moe/hc_pre/op_host/hc_pre_tiling.cpp" "$WORK/host/"
cp "$CSRC/moe/hc_pre/op_host/hc_pre_tiling.h" "$WORK/host/"
cp "$CSRC/moe/hc_pre/op_host/hc_pre_tiling_arch35.h" "$WORK/host/"

python3 - "$WORK/host/hc_pre_tiling.cpp" "$BS_MAX" <<'PY'
import sys
p, bs_max = sys.argv[1], int(sys.argv[2])
s = open(p).read()

old_k = "constexpr uint64_t ORIGINAL_TILING_KEY = 1;"
new_k = (
    "constexpr uint64_t ORIGINAL_TILING_KEY = 1;\n"
    "constexpr uint64_t AIV_LOW_M_TILING_KEY = 2;"
)
assert s.count(old_k) == 1, "ORIGINAL_TILING_KEY anchor not found"
s = s.replace(old_k, new_k, 1)

old_post = """ge::graphStatus HcPreTiling::PostTiling()
{
    context_->SetTilingKey(tilingKey_);
    context_->SetBlockDim(aicCoreNum_);"""
new_post = f"""ge::graphStatus HcPreTiling::PostTiling()
{{
    if (tilingKey_ == ORIGINAL_TILING_KEY &&
        bs_ > 0 && bs_ <= {bs_max} && hcMult_ == 4 && hcMix_ == 24 &&
        d_ == 5120 && aivCoreNum_ >= 48) {{
        tilingKey_ = AIV_LOW_M_TILING_KEY;
        context_->SetTilingKey(tilingKey_);
        context_->SetBlockDim(48);
        workspaceSize_ += 256 * 1024;
    }} else {{
        context_->SetTilingKey(tilingKey_);
        context_->SetBlockDim(aicCoreNum_);
    }}"""
assert s.count(old_post) == 1, "PostTiling anchor not found"
s = s.replace(old_post, new_post, 1)
open(p, "w").write(s)
PY

echo "[hcpre-a3] Compiling patched hc_pre_tiling.cpp (bs <= $BS_MAX) & relinking libcust_opmaster_rt2.0.so ..."
python3 - "$CBUILD/build.ninja" "$SRC_ROOTFS" "$CBUILD" "$WORK/host" "$CANN" <<'PY'
import os, re, subprocess, sys

ninja_path, orig_rfs, cbuild, work_host, cann = sys.argv[1:6]
txt = open(ninja_path).read()

def remap(s):
    s = s.replace("/vllm-workspace/", orig_rfs + "/vllm-workspace/")
    s = s.replace("/usr/local/Ascend/", orig_rfs + "/usr/local/Ascend/")
    return s

m = re.search(r"build [^\n]*hc_pre_tiling\.cpp\.o:[^\n]*\n(.*?)(?=\n\nbuild |\Z)", txt, re.S)
assert m, "hc_pre_tiling.cpp.o rule not found in build.ninja"
blk = m.group(1)

def get_var(name, b):
    mm = re.search(rf"^\s*{name}\s*=\s*(.*)$", b, re.M)
    return mm.group(1) if mm else ""

defines = remap(get_var("DEFINES", blk))
flags = remap(get_var("FLAGS", blk))
includes = remap(get_var("INCLUDES", blk))
cmd_compile = (
    f"g++ {defines} -I{work_host} {includes} {flags} "
    f"-c {work_host}/hc_pre_tiling.cpp -o {work_host}/hc_pre_tiling.cpp.o"
)
subprocess.run(cmd_compile, shell=True, check=True)

ml = re.search(
    r"build libcust_opmaster_rt2\.0\.so: CXX_SHARED_LIBRARY_LINKER__cust_opmaster_Release ([^\n]+)\n(.*?)(?=\n\nbuild |\Z)",
    txt, re.S,
)
assert ml, "libcust_opmaster_rt2.0.so rule not found"
inputs_raw = ml.group(1).split(" | ")[0].strip()
lblk = ml.group(2)
objs = []
for tok in inputs_raw.split():
    if tok.endswith("hc_pre_tiling.cpp.o"):
        objs.append(os.path.join(work_host, "hc_pre_tiling.cpp.o"))
    else:
        objs.append(os.path.join(cbuild, tok))

lang_flags = remap(get_var("LANGUAGE_COMPILE_FLAGS", lblk))
link_flags = remap(get_var("LINK_FLAGS", lblk))
link_libs = remap(get_var("LINK_LIBRARIES", lblk))
link_path = remap(get_var("LINK_PATH", lblk))

fixed_libs = []
for tok in link_libs.split():
    if tok.startswith("common/") or tok == "liboptiling.so":
        fixed_libs.append(os.path.join(cbuild, tok))
    else:
        fixed_libs.append(tok)

cann_lib64 = os.path.join(cann, "aarch64-linux/lib64")
out_so = os.path.join(work_host, "libcust_opmaster_rt2.0.so")
cmd_link = (
    f"g++ -fPIC {lang_flags} {link_flags} -Wl,-soname,libcust_opmaster_rt2.0.so "
    f"-o {out_so} {' '.join(objs)} {link_path} -L{cann_lib64} -L{cbuild} {' '.join(fixed_libs)}"
)
subprocess.run(cmd_link, shell=True, check=True)
PY

cp "$WORK/host/libcust_opmaster_rt2.0.so" "$OUT_DIR/libcust_opmaster_rt2.0.so"

# =============================================================================
# Part 2: Compile HcPre kernel (key=0/1 upstream, key=2 AIV48 v8 128B-isolated)
# =============================================================================
cp "$SRC_DYNAMIC" "$WORK/src/dynamic/HcPre.py"
cp -a "$SRC_ASCENDC" "$WORK/src/ascendc/"
cp "$CSRC/common/include/cann_compat.h" "$WORK/src/ascendc/common/"
cp "$HEADER_SRC" "$WORK/src/ascendc/hc_pre/hc_pre_aiv48.h"

python3 - "$WORK/src/ascendc/hc_pre/hc_pre.cpp" <<'PY'
import sys
p = sys.argv[1]
s = open(p).read()

inc_old = '    #include "hc_pre_base.h"'
inc_new = '    #include "hc_pre_base.h"\n    #include "hc_pre_aiv48.h"'
assert s.count(inc_old) == 1, "hc_pre_base.h include anchor not found"
s = s.replace(inc_old, inc_new, 1)

old_key1 = """        } else if (TILING_KEY_IS(1)) {
            GET_TILING_DATA_WITH_STRUCT(HcPreTilingData, tiling_data_in, tiling);
            const HcPreTilingData *__restrict tilingData = &tiling_data_in;
            HcPre::HcPreMembaseKSplitCorePart1<DTYPE_X> op;
            op.Init(x, hc_fn, userWs, tilingData, &pipe);
            op.Process();

            pipe.Destroy();

            TPipe pipeStage2;
            HcPre::HcPreMembaseKSplitCorePart2<DTYPE_X, true> op2;
            op2.Init(x, hc_scale, hc_base, y, post, comb_frag, pre_mix, pre, userWs, tilingData, &pipeStage2);
            op2.Process();

            pipeStage2.Destroy();
        }"""

new_key12 = old_key1 + """ else if (TILING_KEY_IS(2)) {
            KERNEL_TASK_TYPE(2, KERNEL_TYPE_MIX_AIV_1_0);
            GET_TILING_DATA_WITH_STRUCT(HcPreTilingData, tiling_data_in, tiling);
            const HcPreTilingData *__restrict tilingData = &tiling_data_in;
            HcPre::HcPreAiv48<DTYPE_X> fastOp;
            fastOp.Init(x, hc_fn, hc_scale, hc_base, pre_mix, y, post, comb_frag, pre,
                        userWs, tilingData, &pipe);
            fastOp.Process();
        }"""
assert s.count(old_key1) == 1, "TILING_KEY_IS(1) block not found"
s = s.replace(old_key1, new_key12, 1)
open(p, "w").write(s)
PY

cp "$PARAM_JSON" "$WORK/param.json"

export ASCEND_HOME_PATH="$CANN"
export ASCEND_TOOLKIT_HOME="$CANN"
export ASCEND_OPP_PATH="$CANN/opp"
export ASCEND_CUSTOM_OPP_PATH="$CUST_ROOT"
export ASCEND_AICPU_PATH="$CANN"
export PYTHONHOME="$PY_HOME"
export PYTHONPATH="$CANN/python/site-packages:$CANN/opp/built-in/op_impl/ai_core/tbe"
export PATH="$CANN/aarch64-linux/bin:$CANN/tools/bisheng_compiler/bin:$PY_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$OUT_DIR:$CANN/lib64:$CANN/lib64/plugin/opskernel:$CANN/lib64/plugin/nnengine:$CANN/opp/built-in/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64:${LD_LIBRARY_PATH:-}"
export BISHENG_REAL_PATH="$CANN/tools/bisheng_compiler/bin/bisheng"
export HI_PYTHON="$PY"
export TILINGKEY_PAR_COMPILE=1
export BIN_FILENAME_HASHED=1

(
  cd "$WORK"
  echo "[hcpre-a3] Compiling $BIN_STEM (key=0/1 upstream + key=2 MIX_AIV_1_0 v8) ..."
  "$PY" "$CANN/python/site-packages/opc_tool/opc.py" \
    "$WORK/src/dynamic/HcPre.py" \
    --input_param="$WORK/param.json" \
    --main_func=hc_pre \
    --output="$WORK/out" \
    --soc_version=Ascend910_9391 \
    --impl_mode=high_performance,optional \
    --simplified_key_mode=0 \
    --op_mode=dynamic
)

ORIG_DIR="$CUST_ROOT/op_impl/ai_core/tbe/kernel/ascend910_93/hc_pre"
cp "$WORK/out/${BIN_STEM}.o" "$OUT_DIR/${BIN_STEM}.o"
python3 - "$ORIG_DIR/${BIN_STEM}.json" "$WORK/out/${BIN_STEM}.json" "$WORK/out/${BIN_STEM}.o" "$OUT_DIR/${BIN_STEM}.json" <<'PY'
import hashlib, json, sys
orig_j, gen_j, new_o, dst_j = sys.argv[1:5]
d = json.load(open(orig_j))
g = json.load(open(gen_j))
d["kernelList"] = g.get("kernelList", d["kernelList"])
d["coreType"] = g.get("coreType", d["coreType"])
d["taskRation"] = g.get("taskRation", d.get("taskRation"))
d["sha256"] = hashlib.sha256(open(new_o, "rb").read()).hexdigest()
json.dump(d, open(dst_j, "w"), indent=1)
print(f"[hcpre-a3] kernelList={d['kernelList']}")
print(f"[hcpre-a3] Built artifacts in {dst_j} (sha256={d['sha256'][:16]}...)")
PY

if [[ -n "$INSTALL_ROOTFS" ]]; then
  echo "[hcpre-a3] Installing artifacts into $INSTALL_ROOTFS (backing up .orig once) ..."
  for pair in \
    "$OUT_DIR/libcust_opmaster_rt2.0.so:$INSTALL_ROOTFS/$REL_TILING" \
    "$OUT_DIR/${BIN_STEM}.o:$INSTALL_ROOTFS/$REL_KERNEL_DIR/${BIN_STEM}.o" \
    "$OUT_DIR/${BIN_STEM}.json:$INSTALL_ROOTFS/$REL_KERNEL_DIR/${BIN_STEM}.json"; do
    src=${pair%%:*}
    dst=${pair##*:}
    if [[ ! -f "${dst}.orig" && -f "$dst" ]]; then
      cp -a "$dst" "${dst}.orig"
    fi
    rm -f "$dst"
    cp "$src" "$dst"
  done
  echo "[hcpre-a3] ✅ Installed into $INSTALL_ROOTFS"
else
  echo "[hcpre-a3] ✅ Artifacts ready in $OUT_DIR (source rootfs untouched)."
  echo "[hcpre-a3] To install during a maintenance window:"
  echo "  bash scripts/build_hc_pre_a3_opt.sh --install-rootfs $SRC_ROOTFS"
fi

#!/usr/bin/env bash
# Build the Ascend 910C (A3) 2D Pure-AIV HcPost kernel (TILING_KEY=1)
# and unified patched host tiling library (libcust_opmaster_rt2.0.so,
# preserving HcPre v8 TILING_KEY=2 alongside HcPost TILING_KEY=1).
#
# By default, builds artifacts into an isolated directory ($OUT_DIR, default
# /tmp/dsv41-hcpost-a3-out) WITHOUT touching rootfs034/.
#
# Usage:
#   # 1. Build artifacts only (zero impact on live rootfs034):
#   bash scripts/build_hc_post_a3_opt.sh [--out-dir /path/to/out]
#
#   # 2. Build and install into a stopped rootfs (creates .orig backups once):
#   bash scripts/build_hc_post_a3_opt.sh --install-rootfs /path/to/rootfs034
#
#   # 3. Revert HcPost in a stopped rootfs (keeps HcPre v8 intact):
#   bash scripts/build_hc_post_a3_opt.sh --revert-hcpost-rootfs /path/to/rootfs034
set -Eeuo pipefail

SELF_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJ_ROOT=$(cd "$SELF_DIR/.." && pwd)
SRC_ROOTFS="${DSV41_ROOTFS:-$PROJ_ROOT/rootfs034}"
HCPRE_HEADER_SRC="$SELF_DIR/patches/vllm-ascend-v0.34/hc_pre_a3/hc_pre_aiv48.h"
HCPOST_HEADER_SRC="$SELF_DIR/patches/vllm-ascend-v0.34/hc_post_a3/hc_post_aiv_fast.h"
OUT_DIR="/tmp/dsv41-hcpost-a3-out"
INSTALL_ROOTFS=""
REVERT_HCPOST_ROOTFS=""
BS_MAX=16
HCPRE_BS_MAX=12
HCPOST_MAX_DCORES=4

while [[ $# -gt 0 ]]; do
  case "$1" in
    --src-rootfs)           SRC_ROOTFS="$2"; shift 2 ;;
    --out-dir)              OUT_DIR="$2"; shift 2 ;;
    --install-rootfs)       INSTALL_ROOTFS="$2"; shift 2 ;;
    --revert-hcpost-rootfs) REVERT_HCPOST_ROOTFS="$2"; shift 2 ;;
    --bs-max)               BS_MAX="$2"; shift 2 ;;
    --hcpre-bs-max)         HCPRE_BS_MAX="$2"; shift 2 ;;
    --hcpost-max-dcores)    HCPOST_MAX_DCORES="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,18p' "$0"
      exit 0
      ;;
    *) echo "[hcpost-a3] Unknown option: $1" >&2; exit 2 ;;
  esac
done

BIN_STEM="HcPost_d2fe6614722b27afa6f8d964c215447e"
REL_TILING="vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64/libcust_opmaster_rt2.0.so"
REL_KERNEL_DIR="vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer/op_impl/ai_core/tbe/kernel/ascend910_93/hc_post"

assert_rootfs_stopped() {
  [[ "${ALLOW_LIVE_ROOTFS:-0}" = "1" ]] && return 0
  local live
  live=$(ps -eo args 2>/dev/null | grep -E "[v]llm\.entrypoints\.cli\.main|[p]refix_router\.py" || true)
  if [[ -n "$live" ]]; then
    echo "[hcpost-a3] ❌ vLLM 服务仍在运行，拒绝修改 rootfs；请先 STOP=1 bash scripts/serve.sh" >&2
    echo "$live" >&2
    exit 3
  fi
}

if [[ -n "$REVERT_HCPOST_ROOTFS" || -n "$INSTALL_ROOTFS" ]]; then
  assert_rootfs_stopped
fi

if [[ -n "$REVERT_HCPOST_ROOTFS" ]]; then
  for rel in "$REL_KERNEL_DIR/${BIN_STEM}.o" "$REL_KERNEL_DIR/${BIN_STEM}.json"; do
    dst="$REVERT_HCPOST_ROOTFS/$rel"
    if [[ -f "${dst}.orig" ]]; then
      mv -f "${dst}.orig" "$dst"
      echo "[hcpost-a3] Reverted: $dst"
    else
      echo "[hcpost-a3] No backup found (skipping): ${dst}.orig"
    fi
  done
  # Rebuild and reinstall HcPre-v8-only libcust_opmaster_rt2.0.so (preserving HcPre v8!)
  echo "[hcpost-a3] Restoring HcPre-v8-only libcust_opmaster_rt2.0.so via build_hc_pre_a3_opt.sh ..."
  bash "$SELF_DIR/build_hc_pre_a3_opt.sh" --src-rootfs "$REVERT_HCPOST_ROOTFS" --bs-max "$HCPRE_BS_MAX" --out-dir "/tmp/dsv41-hcpre-revert-out"
  cp "/tmp/dsv41-hcpre-revert-out/libcust_opmaster_rt2.0.so" "$REVERT_HCPOST_ROOTFS/$REL_TILING"
  echo "[hcpost-a3] ✅ Reverted HcPost cleanly while preserving HcPre v8."
  exit 0
fi

[[ -f "$HCPOST_HEADER_SRC" ]] || { echo "[hcpost-a3] Missing header: $HCPOST_HEADER_SRC" >&2; exit 1; }
[[ -f "$HCPRE_HEADER_SRC" ]] || { echo "[hcpost-a3] Missing header: $HCPRE_HEADER_SRC" >&2; exit 1; }

CANN=$(find "$SRC_ROOTFS/usr/local/Ascend" -maxdepth 1 -type d -name 'cann-*' | sort -V | tail -1)
PY_HOME=$(find "$SRC_ROOTFS/usr/local" -maxdepth 1 -type d -name 'python3.12*' | sort -V | tail -1)
PY="$PY_HOME/bin/python3.12"
CSRC="$SRC_ROOTFS/vllm-workspace/vllm-ascend/csrc"
CBUILD="$CSRC/build"
CUST_ROOT="$SRC_ROOTFS/vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer"
SRC_DYNAMIC="$CUST_ROOT/op_impl/ai_core/tbe/custom_transformer_impl/dynamic/hc_post.py"
SRC_ASCENDC="$CUST_ROOT/op_impl/ai_core/tbe/custom_transformer_impl/ascendc/hc_post"
PARAM_JSON="$CBUILD/binary/ascend910_93/gen/${BIN_STEM}_param.json"

WORK=$(mktemp -d /tmp/dsv41-hcpost-work.XXXXXX)
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/src/dynamic" "$WORK/src/ascendc/common" "$WORK/out" "$WORK/host_pre" "$WORK/host_post" "$OUT_DIR"

# =============================================================================
# Part 1: Compile BOTH patched hc_pre_tiling.cpp (v8) & hc_post_tiling.cpp
#         and relink unified libcust_opmaster_rt2.0.so
# =============================================================================
cp "$CSRC/moe/hc_pre/op_host/hc_pre_tiling.cpp" "$WORK/host_pre/"
cp "$CSRC/moe/hc_pre/op_host/hc_pre_tiling.h" "$WORK/host_pre/"
cp "$CSRC/moe/hc_pre/op_host/hc_pre_tiling_arch35.h" "$WORK/host_pre/"

cp "$CSRC/moe/hc_post/op_host/hc_post_tiling.cpp" "$WORK/host_post/"
cp "$CSRC/moe/hc_post/op_host/hc_post_tiling.h" "$WORK/host_post/"
cp "$CSRC/moe/hc_post/op_host/hc_post_tiling_arch35.h" "$WORK/host_post/"

python3 - "$WORK/host_pre/hc_pre_tiling.cpp" "$HCPRE_BS_MAX" <<'PY'
import sys
p, bs_max = sys.argv[1], int(sys.argv[2])
s = open(p).read()

old_k = "constexpr uint64_t ORIGINAL_TILING_KEY = 1;"
new_k = (
    "constexpr uint64_t ORIGINAL_TILING_KEY = 1;\n"
    "constexpr uint64_t AIV_LOW_M_TILING_KEY = 2;"
)
assert s.count(old_k) == 1, "HcPre ORIGINAL_TILING_KEY anchor not found"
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
assert s.count(old_post) == 1, "HcPre PostTiling anchor not found"
s = s.replace(old_post, new_post, 1)
open(p, "w").write(s)
PY

python3 - "$WORK/host_post/hc_post_tiling.cpp" "$BS_MAX" "$HCPOST_MAX_DCORES" <<'PY'
import sys
p, bs_max, max_dcores = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
s = open(p).read()

old_const = "constexpr int64_t DEFAULT_DEAL_DPARAM = 2048;"
new_const = f"""constexpr int64_t DEFAULT_DEAL_DPARAM = 2048;
constexpr int64_t FAST_BS_MAX = {bs_max};
constexpr int64_t FAST_MAX_DCORES = {max_dcores};
constexpr uint64_t FAST_AIV_TILING_KEY = 1;"""
assert s.count(old_const) == 1, "HcPost DEFAULT_DEAL_DPARAM anchor not found"
s = s.replace(old_const, new_const, 1)

old_do = """ge::graphStatus HcPostTiling::DoOpTiling()
{
    int64_t batchSize = bsParam_;"""
new_do = """ge::graphStatus HcPostTiling::DoOpTiling()
{
    int64_t batchSize = bsParam_;
    auto xDesc = context_->GetInputDesc(INPUT_IDX_X);
    auto postDesc = context_->GetInputDesc(INPUT_IDX_POST);
    const bool useFastAiv =
        (xDesc != nullptr && xDesc->GetDataType() == ge::DT_BF16) &&
        (postDesc != nullptr && postDesc->GetDataType() == ge::DT_FLOAT) &&
        (hcParam_ == 4 && dParam_ == 5120) &&
        (batchSize > 0 && batchSize <= FAST_BS_MAX) &&
        (coreNum_ >= 40);

    if (useFastAiv) {
        int64_t bestDCores = (batchSize <= 3 && FAST_MAX_DCORES >= 4) ? 4 : 2;
        if (FAST_MAX_DCORES > 4) {
            constexpr int64_t kCandDCores[] = {40, 20, 16, 10, 8, 5, 4, 2};
            int64_t bestWork = (1LL << 60);
            int64_t bestTotalCores = -1;
            int64_t bestMcSearch = 1;
            for (int64_t dc : kCandDCores) {
                if (dc > FAST_MAX_DCORES || dc > coreNum_) {
                    continue;
                }
                int64_t maxMc = coreNum_ / dc;
                if (maxMc < 1) {
                    continue;
                }
                int64_t mc = batchSize < maxMc ? batchSize : maxMc;
                int64_t toksPerCore = CeilDiv(batchSize, mc);
                int64_t dTileCand = dParam_ / dc;
                int64_t work = toksPerCore * dTileCand;
                int64_t totalCores = mc * dc;
                if (work < bestWork || (work == bestWork && totalCores > bestTotalCores)) {
                    bestWork = work;
                    bestTotalCores = totalCores;
                    bestMcSearch = mc;
                    bestDCores = dc;
                }
            }
            (void)bestMcSearch;
        }
        int64_t maxMc = coreNum_ / bestDCores;
        int64_t bestMCores = batchSize < maxMc ? batchSize : maxMc;
        int64_t useCoreNum = bestMCores * bestDCores;
        int64_t batchOneCore = CeilDiv(batchSize, bestMCores);
        int64_t batchOneCoreTail = batchOneCore - 1;
        int64_t frontCore = batchSize - batchOneCoreTail * bestMCores;
        int64_t dTile = dParam_ / bestDCores;
        tilingData_.set_usedCoreNum(useCoreNum);
        tilingData_.set_batchOneCore(batchOneCore);
        tilingData_.set_batchOneCoreTail(batchOneCoreTail);
        tilingData_.set_frontCore(frontCore);
        tilingData_.set_dSplitTime(bestDCores);
        tilingData_.set_dOnceDealing(dTile);
        tilingData_.set_dLastDealing(bestMCores);
        context_->SetBlockDim(useCoreNum);
        return ge::GRAPH_SUCCESS;
    }"""
assert s.count(old_do) == 1, "HcPost DoOpTiling anchor not found"
s = s.replace(old_do, new_do, 1)

old_post = """ge::graphStatus HcPostTiling::PostTiling()
{
    context_->SetTilingKey(0);
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    workspaces[0] = WORKSPACE_SIZE;"""
new_post = """ge::graphStatus HcPostTiling::PostTiling()
{
    const bool isFastAiv = (tilingData_.get_dOnceDealing() != DEFAULT_DEAL_DPARAM);
    context_->SetTilingKey(isFastAiv ? FAST_AIV_TILING_KEY : 0);
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    workspaces[0] = isFastAiv ? 32 : WORKSPACE_SIZE;"""
assert s.count(old_post) == 1, "HcPost PostTiling anchor not found"
s = s.replace(old_post, new_post, 1)
open(p, "w").write(s)
PY

echo "[hcpost-a3] Compiling patched hc_pre_tiling.cpp (bs <= $HCPRE_BS_MAX) & hc_post_tiling.cpp (bs <= $BS_MAX, max_dcores=$HCPOST_MAX_DCORES) ..."
python3 - "$CBUILD/build.ninja" "$SRC_ROOTFS" "$CBUILD" "$WORK/host_pre" "$WORK/host_post" "$CANN" <<'PY'
import os, re, subprocess, sys

ninja_path, orig_rfs, cbuild, work_pre, work_post, cann = sys.argv[1:7]
txt = open(ninja_path).read()

def remap(s):
    s = s.replace("/vllm-workspace/", orig_rfs + "/vllm-workspace/")
    s = s.replace("/usr/local/Ascend/", orig_rfs + "/usr/local/Ascend/")
    return s

def get_var(name, b):
    mm = re.search(rf"^\s*{name}\s*=\s*(.*)$", b, re.M)
    return mm.group(1) if mm else ""

def compile_obj(pattern, src_dir, cpp_name):
    m = re.search(rf"build [^\n]*{pattern}:[^\n]*\n(.*?)(?=\n\nbuild |\Z)", txt, re.S)
    assert m, f"{pattern} rule not found in build.ninja"
    blk = m.group(1)
    defines = remap(get_var("DEFINES", blk))
    flags = remap(get_var("FLAGS", blk))
    includes = remap(get_var("INCLUDES", blk))
    cmd = f"g++ {defines} -I{src_dir} {includes} {flags} -c {src_dir}/{cpp_name} -o {src_dir}/{cpp_name}.o"
    subprocess.run(cmd, shell=True, check=True)

compile_obj(r"hc_pre_tiling\.cpp\.o", work_pre, "hc_pre_tiling.cpp")
compile_obj(r"hc_post_tiling\.cpp\.o", work_post, "hc_post_tiling.cpp")

ml = re.search(
    r"build libcust_opmaster_rt2\.0\.so: CXX_SHARED_LIBRARY_LINKER__cust_opmaster_Release ([^\n]+)\n(.*?)(?=\n\nbuild |\Z)",
    txt, re.S,
)
assert ml, "libcust_opmaster_rt2.0.so rule not found"
inputs_raw = ml.group(1).split(" | ")[0].strip()
lblk = ml.group(2)
objs = []
replaced_pre = False
replaced_post = False
for tok in inputs_raw.split():
    if tok.endswith("hc_pre_tiling.cpp.o"):
        objs.append(os.path.join(work_pre, "hc_pre_tiling.cpp.o"))
        replaced_pre = True
    elif tok.endswith("hc_post_tiling.cpp.o"):
        objs.append(os.path.join(work_post, "hc_post_tiling.cpp.o"))
        replaced_post = True
    else:
        objs.append(os.path.join(cbuild, tok))
assert replaced_pre and replaced_post, f"Failed to replace both objs: pre={replaced_pre} post={replaced_post}"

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
out_so = os.path.join(work_post, "libcust_opmaster_rt2.0.so")
cmd_link = (
    f"g++ -fPIC {lang_flags} {link_flags} -Wl,-soname,libcust_opmaster_rt2.0.so "
    f"-o {out_so} {' '.join(objs)} {link_path} -L{cann_lib64} -L{cbuild} {' '.join(fixed_libs)}"
)
subprocess.run(cmd_link, shell=True, check=True)
PY

cp "$WORK/host_post/libcust_opmaster_rt2.0.so" "$OUT_DIR/libcust_opmaster_rt2.0.so"

# =============================================================================
# Part 2: Compile HcPost kernel (key=0 upstream + key=1 2D Pure-AIV fast path)
# =============================================================================
cp "$SRC_DYNAMIC" "$WORK/src/dynamic/HcPost.py"
cp -a "$SRC_ASCENDC" "$WORK/src/ascendc/"
cp "$CSRC/common/include/cann_compat.h" "$WORK/src/ascendc/common/"
cp "$HCPOST_HEADER_SRC" "$WORK/src/ascendc/hc_post/hc_post_aiv_fast.h"

python3 - "$WORK/src/ascendc/hc_post/hc_post.cpp" <<'PY'
import sys
p = sys.argv[1]
s = open(p).read()

inc_old = '  #include "hc_post_d_split.h"'
inc_new = '  #include "hc_post_d_split.h"\n  #include "hc_post_aiv_fast.h"'
assert s.count(inc_old) == 1, "hc_post_d_split.h include anchor not found"
s = s.replace(inc_old, inc_new, 1)

key_old = """    #else
        GET_TILING_DATA_WITH_STRUCT(HcPostTilingData, tilingData, tiling);
        const HcPostTilingData *__restrict hcPostTilingData = &tilingData;
        if (tilingData.hcParam == 4) {
            HcPostKernelDSplit<DTYPE_X, DTYPE_POST, 4> op;
            op.Init(x, residual, post, comb, y, workspace, hcPostTilingData, &pipe);
            op.Process();
            return;
        }
        HcPostKernelDSplit<DTYPE_X, DTYPE_POST> op;
        op.Init(x, residual, post, comb, y, workspace, hcPostTilingData, &pipe);
        op.Process();
        return;
    #endif"""
key_new = """    #else
        if (TILING_KEY_IS(0)) {
            GET_TILING_DATA_WITH_STRUCT(HcPostTilingData, tilingData, tiling);
            const HcPostTilingData *__restrict hcPostTilingData = &tilingData;
            if (tilingData.hcParam == 4) {
                HcPostKernelDSplit<DTYPE_X, DTYPE_POST, 4> op;
                op.Init(x, residual, post, comb, y, workspace, hcPostTilingData, &pipe);
                op.Process();
                return;
            }
            HcPostKernelDSplit<DTYPE_X, DTYPE_POST> op;
            op.Init(x, residual, post, comb, y, workspace, hcPostTilingData, &pipe);
            op.Process();
            return;
        } else if (TILING_KEY_IS(1)) {
            GET_TILING_DATA_WITH_STRUCT(HcPostTilingData, tilingData, tiling);
            const HcPostTilingData *__restrict hcPostTilingData = &tilingData;
            HcPost::HcPostAivFast<DTYPE_X, DTYPE_POST> fastOp;
            fastOp.Init(x, residual, post, comb, y, workspace, hcPostTilingData, &pipe);
            fastOp.Process();
            return;
        }
    #endif"""
assert s.count(key_old) == 1, "#else anchor not found"
s = s.replace(key_old, key_new, 1)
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
  echo "[hcpost-a3] Compiling $BIN_STEM (key=0 upstream + key=1 AIV 2D fast) ..."
  "$PY" "$CANN/python/site-packages/opc_tool/opc.py" \
    "$WORK/src/dynamic/HcPost.py" \
    --input_param="$WORK/param.json" \
    --main_func=hc_post \
    --output="$WORK/out" \
    --soc_version=Ascend910_9391 \
    --impl_mode=high_performance,optional \
    --simplified_key_mode=0 \
    --op_mode=dynamic
)

ORIG_DIR="$CUST_ROOT/op_impl/ai_core/tbe/kernel/ascend910_93/hc_post"
cp "$WORK/out/${BIN_STEM}.o" "$OUT_DIR/${BIN_STEM}.o"
python3 - "$ORIG_DIR/${BIN_STEM}.json" "$WORK/out/${BIN_STEM}.json" "$WORK/out/${BIN_STEM}.o" "$OUT_DIR/${BIN_STEM}.json" <<'PY'
import hashlib, json, sys
orig_j, gen_j, new_o, dst_j = sys.argv[1:5]
d = json.load(open(orig_j))
g = json.load(open(gen_j))
d["kernelList"] = g.get("kernelList", d["kernelList"])
d["coreType"] = g.get("coreType", d["coreType"])
if "taskRation" in g:
    d["taskRation"] = g["taskRation"]
d["sha256"] = hashlib.sha256(open(new_o, "rb").read()).hexdigest()
names = [k.get("kernelName", "") for k in d["kernelList"]]
assert any(n.endswith("_0") for n in names) and any(n.endswith("_1") for n in names), f"Missing _0/_1 in kernelList: {d['kernelList']}"
json.dump(d, open(dst_j, "w"), indent=1)
print(f"[hcpost-a3] kernelList={d['kernelList']}")
print(f"[hcpost-a3] Built artifacts in {dst_j} (sha256={d['sha256'][:16]}...)")
PY

if [[ -n "$INSTALL_ROOTFS" ]]; then
  echo "[hcpost-a3] Installing artifacts into $INSTALL_ROOTFS (preserving existing .orig backups) ..."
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
  echo "[hcpost-a3] ✅ Installed into $INSTALL_ROOTFS"
else
  echo "[hcpost-a3] ✅ Artifacts ready in $OUT_DIR (source rootfs untouched)."
fi

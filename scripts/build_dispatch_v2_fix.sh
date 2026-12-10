#!/usr/bin/env bash
# =============================================================================
# build_dispatch_v2_fix.sh — compile patched CANN 9.3 MoeDistributeDispatchV2
#
# Fixes the hardware pipeline race in
#   MoeDistributeDispatchV2FullMesh::CalRecvAndSetFlag()
#   (moe_distribute_dispatch_v2_full_mesh.h:1352):
#     SyncFunc<HardEvent::S_V>()  ->  SyncFunc<HardEvent::S_MTE3>()
#
# With --cce-auto-sync=off, the missing S->MTE3 barrier allowed DataCopyPad
# (PIPE_MTE3) to read outCountLocal before scalar writes (PIPE_S) landed,
# corrupting ep_recv_counts (selfSendCnt_) and crashing downstream
# MoeDistributeCombineV2 with EZ9999 / ERR02005 (see docs/ops-incidents-2026-12-08.md).
#
# Builds a non-invasive symlink OPP overlay (never modifies rootfs034/) so
# running instances sharing rootfs034 are unaffected. Use via:
#   DSV41_ASCEND_OPP_PATH=<overlay_dir> bash scripts/serve.sh
# =============================================================================
set -Eeuo pipefail

SELF_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJ_ROOT=$(cd "$SELF_DIR/.." && pwd)
export DSV41_ROOTFS="${DSV41_ROOTFS:-$PROJ_ROOT/rootfs034}"
# shellcheck source=common.sh
. "$SELF_DIR/common.sh"

RFS=${DSV41_ROOTFS%/}
PY_HOME=${DSV41_PYTHONHOME:-$(find "$RFS/usr/local" -maxdepth 1 -type d -name 'python3.12*' 2>/dev/null | sort -V | tail -1)}
CANN=${DSV41_CANN_HOME:-$(find "$RFS/usr/local/Ascend" -maxdepth 1 -type d -name 'cann-*' 2>/dev/null | sort -V | tail -1)}
PY="$PY_HOME/bin/python3.12"
SOC_VERSION="${DSV41_SOC_VERSION:-Ascend910_9392}"
OVERLAY_DIR="${1:-${DSV41_OPP_OVERLAY_DIR:-$DSV41_STATE_DIR/opp-dispatch-v2-fix}}"
FORCE="${FORCE:-0}"

if [ -z "$CANN" ] || [ ! -d "$CANN/opp" ]; then
  echo "[dispatch-v2-fix] ❌ 找不到 CANN OPP: ${CANN:-<none>}" >&2
  exit 1
fi
if [ -z "$PY_HOME" ] || [ ! -x "$PY" ]; then
  echo "[dispatch-v2-fix] ❌ 找不到 rootfs Python: ${PY_HOME:-<none>}" >&2
  exit 1
fi

PATCHED_SUBDIR="built-in/op_impl/ai_core/tbe/kernel/ascend910_93/ops_transformer/moe_distribute_dispatch_v2_a3"
STAMP_FILE="$OVERLAY_DIR/.dispatch_v2_s_mte3_fix.stamp"
BIN_INT8="MoeDistributeDispatchV2_e3e2549baf4795bf56c350e970d2218a"
BIN_BF16="MoeDistributeDispatchV2_6e10fae5687734f0c2243300f905c125"

if [ "$FORCE" != "1" ] && [ -f "$STAMP_FILE" ] \
   && [ -f "$OVERLAY_DIR/$PATCHED_SUBDIR/${BIN_INT8}.o" ] \
   && [ -f "$OVERLAY_DIR/$PATCHED_SUBDIR/${BIN_BF16}.o" ]; then
  echo "[dispatch-v2-fix] ✅ 已存在修复版 OPP 覆盖层: $OVERLAY_DIR"
  exit 0
fi

WORK=$(mktemp -d "${TMPDIR:-/tmp}/dsv41-dispatch-v2-fix.XXXXXX")
trap 'rm -rf "$WORK"' EXIT

mkdir -p "$WORK/src/dynamic" "$WORK/src/ascendc" "$WORK/out"

SRC_DYNAMIC="$CANN/opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/dynamic/moe_distribute_dispatch_v2_a3.py"
SRC_ASCENDC="$CANN/opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/ascendc/moe_distribute_dispatch_v2"
SRC_COMMON="$CANN/opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/ascendc/common"
CFG_JSON="$CANN/opp/built-in/op_impl/ai_core/tbe/kernel/config/ascend910_93/ops_transformer/moe_distribute_dispatch_v2_a3.json"

cp "$SRC_DYNAMIC" "$WORK/src/dynamic/"
cp -a "$SRC_ASCENDC" "$WORK/src/ascendc/"
ln -s "$SRC_COMMON" "$WORK/src/ascendc/common"

echo "[dispatch-v2-fix] Patching moe_distribute_dispatch_v2_full_mesh.h (S_V -> S_MTE3)..."
python3 - "$WORK/src/ascendc/moe_distribute_dispatch_v2/op_kernel/arch22/moe_distribute_dispatch_v2_full_mesh.h" <<'PY'
import sys
p = sys.argv[1]
s = open(p).read()
old = """        curCnt += count;
        outCountLocal.SetValue(i, curCnt);
    }
    SyncFunc<HardEvent::S_V>();
    GM_ADDR wAddr = (__gm__ uint8_t*)(recvCntWorkspaceGM_);"""
new = """        curCnt += count;
        outCountLocal.SetValue(i, curCnt);
    }
    SyncFunc<HardEvent::S_MTE3>();
    GM_ADDR wAddr = (__gm__ uint8_t*)(recvCntWorkspaceGM_);"""
if s.count(old) != 1:
    raise SystemExit(f"Expected 1 occurrence of buggy S_V sync in {p}, found {s.count(old)}")
open(p, "w").write(s.replace(old, new, 1))
PY

echo "[dispatch-v2-fix] Generating opc parameter specs for BF16->INT8 and BF16->BF16..."
python3 - "$CFG_JSON" "$WORK" "$BIN_INT8" "$BIN_BF16" <<'PY'
import json, os, sys
cfg_path, work, bin_int8, bin_bf16 = sys.argv[1:5]
d = json.load(open(cfg_path))
targets = {bin_int8, bin_bf16}
found = {}
for item in d["binList"]:
    jp = item.get("binInfo", {}).get("jsonFilePath", "")
    stem = os.path.splitext(os.path.basename(jp))[0]
    if stem in targets:
        def norm_io(lst):
            out = []
            for x in lst:
                y = dict(x)
                y["param_type"] = y.pop("paramType", "required")
                y["shape_range"] = [[-1, -1]]
                out.append(y)
            return out
        op = {
            "inputs": norm_io(item["inputs"]),
            "outputs": norm_io(item["outputs"]),
            "attrs": item["attrs"],
            "impl_mode": item["implMode"],
            "op_mode": item["opMode"],
            "optional_input_mode": item["optionalInputMode"],
            "optional_output_mode": item["optionalOutputMode"],
            "deterministic": item["deterministic"],
            "bin_filename": stem,
        }
        out_p = os.path.join(work, f"{stem}.param.json")
        json.dump({"op_type": "MoeDistributeDispatchV2", "op_list": [op]}, open(out_p, "w"), indent=2)
        found[stem] = out_p
if set(found) != targets:
    raise SystemExit(f"Missing target kernels in {cfg_path}: expected {targets}, found {set(found)}")
PY

export ASCEND_HOME_PATH="$CANN"
export ASCEND_TOOLKIT_HOME="$CANN"
export ASCEND_OPP_PATH="$CANN/opp"
export ASCEND_AICPU_PATH="$CANN"
export PYTHONHOME="$PY_HOME"
export PYTHONPATH="$CANN/python/site-packages:$CANN/opp/built-in/op_impl/ai_core/tbe"
export PATH="$CANN/aarch64-linux/bin:$CANN/tools/bisheng_compiler/bin:$PY_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CANN/lib64:$CANN/lib64/plugin/opskernel:$CANN/lib64/plugin/nnengine:$CANN/opp/built-in/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64:${LD_LIBRARY_PATH:-}"
export BISHENG_REAL_PATH="$CANN/tools/bisheng_compiler/bin/bisheng"

# Run opc from $WORK so temporary kernel_meta_* dirs never pollute the repo root
(
  cd "$WORK"
  for bin in "$BIN_INT8" "$BIN_BF16"; do
    echo "[dispatch-v2-fix] Compiling $bin (soc=$SOC_VERSION)..."
    "$PY" "$CANN/python/site-packages/asc_opc_tool/opc.py" \
      "$WORK/src/dynamic/moe_distribute_dispatch_v2_a3.py" \
      --input_param="$WORK/${bin}.param.json" \
      --main_func=moe_distribute_dispatch_v2 \
      --output="$WORK/out" \
      --soc_version="$SOC_VERSION" \
      --bin_filename="$bin" \
      --log=error
  done
)

echo "[dispatch-v2-fix] Building isolated OPP overlay at $OVERLAY_DIR ..."
rm -rf "$OVERLAY_DIR"
python3 - "$CANN/opp" "$OVERLAY_DIR" "$WORK/out" "$BIN_INT8" "$BIN_BF16" <<'PY'
import hashlib, json, os, shutil, sys

cann_opp, overlay, new_dir, bin_int8, bin_bf16 = sys.argv[1:6]
rel_chain = [
    "built-in", "op_impl", "ai_core", "tbe", "kernel",
    "ascend910_93", "ops_transformer", "moe_distribute_dispatch_v2_a3",
]
cur_src, cur_dst = cann_opp, overlay
for part in rel_chain:
    os.makedirs(cur_dst, exist_ok=True)
    for name in os.listdir(cur_src):
        if name == part:
            continue
        os.symlink(os.path.join(cur_src, name), os.path.join(cur_dst, name))
    cur_src = os.path.join(cur_src, part)
    cur_dst = os.path.join(cur_dst, part)

os.makedirs(cur_dst, exist_ok=True)
patched = {bin_int8, bin_bf16}
for name in os.listdir(cur_src):
    stem, ext = os.path.splitext(name)
    if stem in patched and ext == ".o":
        shutil.copy2(os.path.join(new_dir, name), os.path.join(cur_dst, name))
    elif stem in patched and ext == ".json":
        orig_json = json.load(open(os.path.join(cur_src, name)))
        o_bytes = open(os.path.join(new_dir, stem + ".o"), "rb").read()
        orig_json["sha256"] = hashlib.sha256(o_bytes).hexdigest()
        json.dump(orig_json, open(os.path.join(cur_dst, name), "w"), indent=1)
        print(f"[dispatch-v2-fix]   installed {stem}.o (sha256={orig_json['sha256'][:16]}...)")
    else:
        os.symlink(os.path.join(cur_src, name), os.path.join(cur_dst, name))
PY

date -Is > "$STAMP_FILE"
echo "[dispatch-v2-fix] ✅ 完成: $OVERLAY_DIR"

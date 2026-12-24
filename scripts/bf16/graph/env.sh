#!/usr/bin/env bash
# =============================================================================
# scripts/bf16/graph/env.sh — BF16 / TP8 × DP4 / EP32 的 ACLGraph + DSpark 片段
#
# 契约：
#   source scripts/bf16/env.sh; source "$O/graph/env.sh"
#   * 只 export 变量与 GRAPH_ARGS（flag + value 对）；不 cd、不启进程；
#   * 默认 DSV41_NPUGRAPH_EX=1（AOT graph 执行）；若显式设 0，则仅在 rootfs 已
#     装 HcPost blacklist 与 OPP env 补丁时才启用 capture-time static kernel；
#   * 不引入任何只读 rootfs 的旧 overlay 逻辑。
# =============================================================================
: "${PROJ_ROOT:?source scripts/bf16/env.sh first}"
: "${DSV41_NPUGRAPH_EX:=1}"
GRAPH_EXT_DIR="$O/graph"
GRAPH_STATE_DIR="$GRAPH_EXT_DIR/state/static-kernel-bf16-tp8-dp4-ep32"

# ---- ACLGraph FULL decode-only 模式与 6N 桶（DSpark K=5: 6N=(K+1)*N）--------
export DSV41_CUDAGRAPH_MODE="${DSV41_CUDAGRAPH_MODE:-FULL_DECODE_ONLY}"
export DSV41_CUDAGRAPH_SIZES="${DSV41_CUDAGRAPH_SIZES:-6,12,18,24,36,48,60,72,84,96,112,128,144,160,192}"
# ---- DSpark K=5（同时编码进 GRAPH_ARGS）-----------------------------------
export DSV41_SPEC_TOKENS="${DSV41_SPEC_TOKENS:-5}"
export DSV41_SPEC_DISABLE="${DSV41_SPEC_DISABLE:-0}"
export DSV41_ADAPTIVE_VERIFY="${DSV41_ADAPTIVE_VERIFY:-1}"

# ---- 静态核：BF16 默认不使用；显式 DSV41_NPUGRAPH_EX=0 时检查 rootfs 补丁 ----
export DSV41_DISABLE_COMPILE_CACHE="${DSV41_DISABLE_COMPILE_CACHE:-0}"
export DSV41_STATIC_KERNEL_WORKDIR="${DSV41_STATIC_KERNEL_WORKDIR:-$GRAPH_STATE_DIR}"
export DSV41_STATIC_KERNEL_FAST_RELOAD="${DSV41_STATIC_KERNEL_FAST_RELOAD:-0}"
export VLLM_DISABLE_COMPILE_CACHE=0
unset DSV41_NUM_GPU_BLOCKS_OVERRIDE 2>/dev/null || true

GRPH_ROOTFS="${R:-}"
GRPH_HAS_STATIC=0
if [ -n "$GRPH_ROOTFS" ]; then
  _sk_va=$(ls "$GRPH_ROOTFS"/vllm-workspace/vllm-ascend/vllm_ascend/compilation/static_kernel.py 2>/dev/null | head -n 1 || true)
  _sk_tn=$(ls "$GRPH_ROOTFS"/usr/local/python*/lib/python*/site-packages/torch_npu/dynamo/npugraph_ex/_acl_concrete_graph/static_kernel.py 2>/dev/null | head -n 1 || true)
  if [ -n "$_sk_va" ] && [ -n "$_sk_tn" ] \
     && grep -q '"HcPost"' "$_sk_va" 2>/dev/null \
     && grep -q '_sub_env\["ASCEND_OPP_PATH"\]' "$_sk_tn" 2>/dev/null; then
    GRPH_HAS_STATIC=1
  fi
  unset _sk_va _sk_tn
fi

if [ "$DSV41_NPUGRAPH_EX" = "1" ]; then
  export DSV41_STATIC_KERNEL=0
  export DSV41_SUPER_KERNEL=0
  GRPH_JBOOL=false
elif [ "$DSV41_NPUGRAPH_EX" = "0" ] && [ "$GRPH_HAS_STATIC" = "1" ]; then
  export DSV41_STATIC_KERNEL="${DSV41_STATIC_KERNEL:-1}"
  export DSV41_SUPER_KERNEL=0
  if [ "$DSV41_STATIC_KERNEL" = "1" ]; then GRPH_JBOOL=true; else GRPH_JBOOL=false; fi
else
  export DSV41_STATIC_KERNEL=0
  export DSV41_SUPER_KERNEL=0
  GRPH_JBOOL=false
  echo "[graph/env.sh] WARNING: DSV41_NPUGRAPH_EX=$DSV41_NPUGRAPH_EX 但 rootfs static-kernel 补丁标记缺失；fallback static_kernel=0" >&2
fi

if [ "$DSV41_NPUGRAPH_EX" = "1" ]; then
  if [ "$GRPH_JBOOL" = "true" ]; then
    echo "[graph/env.sh] WARNING: enable_npugraph_ex=true 与 static kernel 互斥；已强制 static_kernel=0" >&2
    GRPH_JBOOL=false
    export DSV41_STATIC_KERNEL=0
    export DSV41_SUPER_KERNEL=0
  fi
fi

export GRAPH_EXTRA_JSON="{\"ascend_compilation_config\":{\"enable_npugraph_ex\":$( [ "$DSV41_NPUGRAPH_EX" = "1" ] && printf true || printf false ),\"enable_static_kernel\":$GRPH_JBOOL,\"enable_super_kernel\":false}}"

# ---- launcher 的 CLI 片段（不要在片段里带 --additional-config）-------------
GRAPH_COMPILE_JSON=$(printf '{"cudagraph_mode":"%s","cudagraph_capture_sizes":[%s]}' "$DSV41_CUDAGRAPH_MODE" "$DSV41_CUDAGRAPH_SIZES")
GRAPH_SPEC_JSON='{"num_speculative_tokens":5,"method":"dspark","enforce_eager":false,"enable_adaptive_verification":true}'
GRAPH_ARGS=('--compilation-config' "$GRAPH_COMPILE_JSON" '--speculative-config' "$GRAPH_SPEC_JSON")

#!/usr/bin/env bash
# =============================================================================
# scripts/bf16/moe/env.sh — BF16 / TP8 × DP4 / EP32 的 MoE 参数片段
#
# 契约：
#   source scripts/bf16/env.sh; source "$O/moe/env.sh"
#   * 不 cd、不启进程、不写文件、不读 API key；
#   * BF16 只允许 plain `enable_fused_mc2=1`（AscendConfig._megamoe_supported=False,
#     走 Torch 适配器按 dtype 分派的 aclnnDispatchFFNCombineBF16）；
#     `2/3` 会进入 CAND MegaMoE 算子路径（A3 shared-expert 融合只对 W8A8/W4A8
#     开放，BF16 MegaMoE 未端到端验收），`enable_flashcomm1` 是 W8A8 专属：
#     两者都被显式拒绝。
#
# EP32 约束：
#   * plain fused MC2 每 TP rank 硬上限 512 token
#     （_DISPATCH_FFN_COMBINE_TOKENS_PER_RANK_LIMIT=512，TP8 → 4096），固定
#     max_output_size=65536；本部署 max_num_batched_tokens=16384 时
#     ceil(16384/8)=2048/rank 已远超 512，因此 BF16 的高吞吐档位需靠
#     max_num_batched_tokens 而不是抬这里。
#   * `mc2_comm_alg=hierarchy` 与 fused_mc2 同时开启被显式拒绝。
# =============================================================================
: "${PROJ_ROOT:?source scripts/bf16/env.sh first}"
: "${R:?R must be exported by env.sh}"
MOE_EXT_DIR="$O/moe"

# 候选开关（A/B 时可于 source 前覆盖）：
#   MOE_FUSED_MC2=0 -> 原生 MC2 / AllToAllV 分流（无 additional key）
#   MOE_FUSED_MC2=1 -> BF16 plain fused dispatch_ffn_combine（本部署默认）
#   MOE_FLASHCOMM1=1 -> 显式拒绝（W8A8 专属）
: "${MOE_FUSED_MC2:=${DSV41_MOE_FUSED_MC2:-0}}"
: "${MOE_FLASHCOMM1:=${DSV41_MOE_FLASHCOMM1:-0}}"

case "$MOE_FUSED_MC2" in
  0|1) ;;
  *)
    echo "[moe/env] 拒绝 MOE_FUSED_MC2=$MOE_FUSED_MC2：BF16 只允许 0 或 1；2/3 是 CAND MegaMoE，不可强制用于 BF16" >&2
    return 85 2>/dev/null || exit 85
    ;;
esac
case "$MOE_FLASHCOMM1" in
  0) ;;
  *)
    echo "[moe/env] 拒绝 MOE_FLASHCOMM1=$MOE_FLASHCOMM1：FlashComm1 是 W8A8 专属，BF16 不得开启" >&2
    return 85 2>/dev/null || exit 85
    ;;
esac

_moe_json='{'
_moe_sep=''
if [ "$MOE_FUSED_MC2" = "1" ]; then
  _moe_json="${_moe_json}\"enable_fused_mc2\":1"
  _moe_sep=','
fi
_moe_json="${_moe_json}}"

MOE_EXTRA_JSON="$_moe_json"
export MOE_EXTRA_JSON
unset _moe_json _moe_sep

# 冻结的 opt-in 字符串（本部署默认 MOE_EXTRA_JSON = {"enable_fused_mc2":1}）。
export MOE_EXTRA_JSON_STAGE_A='{"enable_fused_mc2":1}'
export MOE_EXTRA_JSON_STAGE_B='{"enable_fused_mc2":1,"enable_flashcomm1":true}'
export MOE_EXTRA_JSON_ROLLBACK='{}'

# 驱动/文档侧必须遵守的边界。
export MOE_STAGE_A_TP=8
export MOE_STAGE_A_MAX_BATCH_TOKENS=4096
export MOE_STAGE_A_MAX_TOKENS_PER_RANK=512
export MOE_STAGE_A_PLAIN_OP_MAX_OUTPUT=65536
export MOE_FORBIDDEN_MEGAMOE_VALUES='2,3'
export MOE_CURRENT_CONFIDENCE='source_proven_bf16_op_runtime_verified'

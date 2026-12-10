/**
 * 2D (M x D) Pure-AIV Low-M & Mid-M HcPost kernel (TILING_KEY = 1) for Ascend 910C (A3).
 *
 * Specialized for:
 *   x        : bfloat16 [bs, 5120]
 *   residual : bfloat16 [bs, 4, 5120]
 *   post     : float32  [bs, 4]
 *   comb     : float32  [bs, 4, 4]
 *   y        : bfloat16 [bs, 4, 5120]
 *
 * Math:
 *   y[b, j, k] = cast_bf16_rint(fp32(x[b, k]) * post[b, j]
 *                               + sum_{i=0..3} fp32(residual[b, i, k]) * comb[b, i, j])
 *
 * Properties:
 *   - 100% 128-byte L2 cache-line isolated across all cores:
 *     dTile = 5120 / dCores with dCores in {40, 20, 16, 10, 8, 5, 4, 2}
 *     -> dTile in {128, 256, 320, 512, 640, 1024, 1280, 2560} bf16,
 *     all exact multiples of 64 bf16 (128B L2 cache line & 256B FP32 vector width).
 *   - Zero Brcb / zero sumTempBuf overhead; scalar-broadcast Muls + Axpy.
 *   - Native 32B-aligned DataCopy for x, residual, comb, and y.
 *   - Zero workspace usage and zero inter-core barriers.
 */
#ifndef HC_POST_AIV_FAST_H
#define HC_POST_AIV_FAST_H

#include "kernel_operator.h"

namespace HcPost {
using namespace AscendC;

template <typename T1, typename T2>
class HcPostAivFast {
public:
    static constexpr int32_t HC_MULT = 4;
    static constexpr int32_t M_CHUNK = 16;
    static constexpr int32_t ALIGN_BYTES = 32;

    __aicore__ inline HcPostAivFast() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR residual, GM_ADDR post, GM_ADDR comb,
                                GM_ADDR y, GM_ADDR workspace,
                                const HcPostTilingData *tilingData, TPipe *pipe)
    {
        (void)workspace;
        pipe_ = pipe;
        tiling_ = tilingData;

        blkIdx_ = static_cast<int32_t>(GetBlockIdx());
        usedCoreNum_ = static_cast<int32_t>(tiling_->usedCoreNum);
        if (blkIdx_ >= usedCoreNum_) {
            return;
        }

        dParam_ = static_cast<int32_t>(tiling_->dParam);
        dCores_ = static_cast<int32_t>(tiling_->dSplitTime);
        dTile_ = static_cast<int32_t>(tiling_->dOnceDealing);
        mCores_ = static_cast<int32_t>(tiling_->dLastDealing);
        batchOneCore_ = static_cast<int32_t>(tiling_->batchOneCore);
        batchOneCoreTail_ = static_cast<int32_t>(tiling_->batchOneCoreTail);
        frontCore_ = static_cast<int32_t>(tiling_->frontCore);

        mCore_ = blkIdx_ / dCores_;
        dCore_ = blkIdx_ % dCores_;
        dStart_ = static_cast<int64_t>(dCore_) * dTile_;

        if (mCore_ < frontCore_) {
            mCount_ = batchOneCore_;
            mStart_ = mCore_ * batchOneCore_;
        } else {
            mCount_ = batchOneCoreTail_;
            mStart_ = mCore_ * batchOneCoreTail_ + frontCore_;
        }

        xGm_.SetGlobalBuffer((__gm__ T1 *)x);
        residualGm_.SetGlobalBuffer((__gm__ T1 *)residual);
        postGm_.SetGlobalBuffer((__gm__ T2 *)post);
        combGm_.SetGlobalBuffer((__gm__ T2 *)comb);
        yGm_.SetGlobalBuffer((__gm__ T1 *)y);
    }

    __aicore__ inline LocalTensor<float> AllocF(const LocalTensor<uint8_t> &ub, uint32_t &off, uint32_t elems)
    {
        LocalTensor<float> t = ub[off].ReinterpretCast<float>();
        off += ((elems * sizeof(float) + ALIGN_BYTES - 1) / ALIGN_BYTES) * ALIGN_BYTES;
        return t;
    }

    __aicore__ inline LocalTensor<T1> AllocT1(const LocalTensor<uint8_t> &ub, uint32_t &off, uint32_t elems)
    {
        LocalTensor<T1> t = ub[off].ReinterpretCast<T1>();
        off += ((elems * sizeof(T1) + ALIGN_BYTES - 1) / ALIGN_BYTES) * ALIGN_BYTES;
        return t;
    }

    __aicore__ inline void Process()
    {
        if (blkIdx_ >= usedCoreNum_ || mCount_ <= 0) {
            return;
        }

        // Peak UB for max dTile=2560:
        //   postLocal (512B) + combLocal (1KB) + xBf16 (5KB) + resBf16 (20KB)
        // + xFp32 (10KB) + resFp32 (40KB) + yFp32 (40KB) + yBf16 (20KB) = 136.5 KB < 144 KB.
        TBuf<QuePosition::VECCALC> sharedUb;
        pipe_->InitBuffer(sharedUb, 144 * 1024);
        LocalTensor<uint8_t> ubBase = sharedUb.Get<uint8_t>();

        uint32_t off = 0;
        LocalTensor<float> postLocal    = AllocF(ubBase, off, M_CHUNK * 8);
        LocalTensor<float> combLocal    = AllocF(ubBase, off, M_CHUNK * 16);
        LocalTensor<T1>    xBf16Local   = AllocT1(ubBase, off, dTile_);
        LocalTensor<T1>    resBf16Local = AllocT1(ubBase, off, HC_MULT * dTile_);
        LocalTensor<float> xFp32Local   = AllocF(ubBase, off, dTile_);
        LocalTensor<float> resFp32Local = AllocF(ubBase, off, HC_MULT * dTile_);
        LocalTensor<float> yFp32Local   = AllocF(ubBase, off, HC_MULT * dTile_);
        LocalTensor<T1>    yBf16Local   = AllocT1(ubBase, off, HC_MULT * dTile_);

        const uint16_t xBlkLen = static_cast<uint16_t>(dTile_ * sizeof(T1) / ALIGN_BYTES);
        const uint16_t dStrideBlk = static_cast<uint16_t>((dParam_ - dTile_) * sizeof(T1) / ALIGN_BYTES);
        const DataCopyParams xCp{1, xBlkLen, 0, 0};
        const DataCopyParams resCp{HC_MULT, xBlkLen, dStrideBlk, 0};
        const DataCopyParams yCp{HC_MULT, xBlkLen, 0, dStrideBlk};
        const DataCopyPadExtParams<float> padZero{false, 0, 0, 0};

        for (int32_t mb = 0; mb < mCount_; mb += M_CHUNK) {
            int32_t curChunk = mCount_ - mb;
            if (curChunk > M_CHUNK) {
                curChunk = M_CHUNK;
            }
            const int64_t chunkTokStart = static_cast<int64_t>(mStart_ + mb);

            // Load coefficients for the entire token chunk in 2 bursts.
            {
                DataCopyExtParams postCp{1, static_cast<uint32_t>(curChunk * HC_MULT * sizeof(float)), 0, 0, 0};
                DataCopyPad(postLocal, postGm_[chunkTokStart * HC_MULT], postCp, padZero);
                DataCopyParams combCp{1, static_cast<uint16_t>(curChunk * 2), 0, 0};  // 64B = 2 blocks/token
                DataCopy(combLocal, combGm_[chunkTokStart * 16], combCp);
            }
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

            for (int32_t m = 0; m < curChunk; ++m) {
                const int64_t tok = chunkTokStart + m;
                DataCopy(xBf16Local, xGm_[tok * dParam_ + dStart_], xCp);
                DataCopy(resBf16Local, residualGm_[tok * HC_MULT * dParam_ + dStart_], resCp);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

                float p[HC_MULT];
                float c[HC_MULT][HC_MULT];
                for (int32_t j = 0; j < HC_MULT; ++j) {
                    p[j] = postLocal.GetValue(m * HC_MULT + j);
                }
                for (int32_t i = 0; i < HC_MULT; ++i) {
                    for (int32_t j = 0; j < HC_MULT; ++j) {
                        c[i][j] = combLocal.GetValue(m * 16 + i * HC_MULT + j);
                    }
                }

                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                Cast(xFp32Local, xBf16Local, RoundMode::CAST_NONE, dTile_);
                Cast(resFp32Local, resBf16Local, RoundMode::CAST_NONE, HC_MULT * dTile_);
                PipeBarrier<PIPE_V>();

                for (int32_t j = 0; j < HC_MULT; ++j) {
                    Muls(yFp32Local[j * dTile_], xFp32Local, p[j], dTile_);
                }
                PipeBarrier<PIPE_V>();

                for (int32_t i = 0; i < HC_MULT; ++i) {
                    for (int32_t j = 0; j < HC_MULT; ++j) {
                        Axpy(yFp32Local[j * dTile_], resFp32Local[i * dTile_], c[i][j], dTile_);
                    }
                    PipeBarrier<PIPE_V>();
                }

                Cast(yBf16Local, yFp32Local, RoundMode::CAST_RINT, HC_MULT * dTile_);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

                DataCopy(yGm_[tok * HC_MULT * dParam_ + dStart_], yBf16Local, yCp);

                if (m + 1 < curChunk || mb + M_CHUNK < mCount_) {
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                }
            }
        }

        PipeBarrier<PIPE_ALL>();
        pipe_->Destroy();
    }

private:
    TPipe *pipe_ = nullptr;
    const HcPostTilingData *tiling_ = nullptr;
    GlobalTensor<T1> xGm_, residualGm_, yGm_;
    GlobalTensor<T2> postGm_, combGm_;
    int32_t blkIdx_ = -1;
    int32_t usedCoreNum_ = 0;
    int32_t dParam_ = 0;
    int32_t dCores_ = 0;
    int32_t dTile_ = 0;
    int32_t mCores_ = 0;
    int32_t mCore_ = 0;
    int32_t dCore_ = 0;
    int32_t batchOneCore_ = 0;
    int32_t batchOneCoreTail_ = 0;
    int32_t frontCore_ = 0;
    int32_t mCount_ = 0;
    int32_t mStart_ = 0;
    int64_t dStart_ = 0;
};

}  // namespace HcPost
#endif

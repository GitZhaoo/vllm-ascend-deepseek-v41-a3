/**
 * 48-Core Split-Role Pure-AIV Low-M (bs <= 24) HcPre kernel (v8, TILING_KEY = 2) for Ascend 910C (A3).
 *
 * 100% 128-byte L2 cache-line isolated across all cores on every GM write:
 *   - wsMmGm_   : [MAX_BS, K_CORES, 32] floats -> 128B per K-core slot (0 cross-core sharing!)
 *   - wsSqGm_   : [Y_CORES, 32] floats         -> 128B per Y-core slot (0 cross-core sharing!)
 *   - yGm_      : D_Y = 640 bf16               -> 1280B (10 x 128B) per Y-core (0 cross-core sharing!)
 *   - preGm_    : 1 Stage-2 core per 8 tokens  -> 8 x 16B = 128B per core (0 cross-core sharing!)
 *   - postGm_   : 1 Stage-2 core per 8 tokens  -> 8 x 16B = 128B per core (0 cross-core sharing!)
 *   - combFragGm_: 1 Stage-2 core per 8 tokens -> 8 x 64B = 512B per core (0 cross-core sharing!)
 *   - wsPreGm_  : 1 Stage-2 core per 8 tokens  -> 8 x 32B = 256B per core (0 cross-core sharing!)
 *
 * Launched with KERNEL_TASK_TYPE(2, KERNEL_TYPE_MIX_AIV_1_0) and blockDim = 48 (0 AIC cores!):
 *   - Cores 0..39 (40 AIVs): Contiguous K-split (K=20480 / 40 = 512 floats/core), 2KB bursts,
 *       batched-M matvec (5 PipeBarriers total for up to 8 tokens), zero V_S/S_MTE3 stalls.
 *   - Cores 40..47 (8 AIVs): Parallel y = sum(pre_mix * x) + partial sq_sum = sum(x^2).
 *   - Hardware FFTS SyncAll<true>() across 48 AIV cores.
 *   - Stage 2 (Cores 0..ceil(bs/8)-1): 40-way tree-reduce + 8-float sq_sum + 20-iter Scalar Sinkhorn,
 *       writing 128B-isolated blocks for pre, post, comb_frag (and wsPre if !hasPreMix).
 *   - Stage 3 (if !hasPreMix): 40-core fused y pass (128 d-elements = 256B = 2 x 128B per core).
 */
#ifndef HC_PRE_AIV48_H
#define HC_PRE_AIV48_H

#include "kernel_operator.h"
#include "hc_pre_base.h"

namespace HcPre {
using namespace AscendC;

template <typename T>
class HcPreAiv48 {
public:
    static constexpr int32_t HC_MULT = 4;
    static constexpr int32_t N_MIX = 24;
    static constexpr int32_t K_CORES = 40;
    static constexpr int32_t Y_CORES = 8;
    static constexpr int32_t K_TILE = 512;       // 20480 / 40
    static constexpr int32_t D_Y = 640;          // 5120 / 8 (1280B = 10 x 128B cache lines!)
    static constexpr int32_t M_TILE = 8;
    static constexpr int32_t M_Y_TILE = 4;
    static constexpr int32_t S2_GROUP = 8;       // 8 tokens x 16B = 128B cache line isolation!
    static constexpr int32_t WS_STRIDE = 32;     // 32 floats = 128B cache line isolation!
    static constexpr int32_t SQ_STRIDE = 32;     // 32 floats = 128B cache line isolation!
    static constexpr int32_t MAX_BS = 32;

    __aicore__ inline HcPreAiv48() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR hcFn, GM_ADDR hcScale, GM_ADDR hcBase,
                                GM_ADDR preMix, GM_ADDR y, GM_ADDR post, GM_ADDR combFrag,
                                GM_ADDR pre, GM_ADDR workspace,
                                const HcPreTilingData *tilingDataPtr, TPipe *pipePtr)
    {
        pipe_ = pipePtr;
        tiling_ = tilingDataPtr;

        xGm_.SetGlobalBuffer((__gm__ T *)x);
        hcFnGm_.SetGlobalBuffer((__gm__ float *)hcFn);
        hcScaleGm_.SetGlobalBuffer((__gm__ float *)hcScale);
        hcBaseGm_.SetGlobalBuffer((__gm__ float *)hcBase);
        preMixGm_.SetGlobalBuffer((__gm__ float *)preMix);
        yGm_.SetGlobalBuffer((__gm__ T *)y);
        postGm_.SetGlobalBuffer((__gm__ float *)post);
        combFragGm_.SetGlobalBuffer((__gm__ float *)combFrag);
        preGm_.SetGlobalBuffer((__gm__ float *)pre);

        bs_ = static_cast<int32_t>(tiling_->bs);
        d_ = static_cast<int32_t>(tiling_->d);
        k_ = static_cast<int32_t>(tiling_->k);
        iterTimes_ = static_cast<int32_t>(tiling_->iterTimes);
        hasPreMix_ = (tiling_->hasPreMix != 0);
        hasPreOut_ = (tiling_->hasPreOut != 0);
        hcEps_ = tiling_->hcEps;
        normEps_ = tiling_->normEps;
        aivIdx_ = static_cast<int32_t>(GetBlockIdx());

        // Workspace layout (all regions 128B aligned):
        //   wsMmGm_  : [MAX_BS, K_CORES, 32] = 32 * 40 * 32 floats = 160 KB
        //   wsSqGm_  : [Y_CORES, 32]         = 8 * 32 floats       =   1 KB
        //   wsPreGm_ : [MAX_BS, 8]           = 32 * 8 floats       =   1 KB
        wsMmGm_.SetGlobalBuffer((__gm__ float *)workspace);
        wsSqGm_.SetGlobalBuffer((__gm__ float *)workspace + MAX_BS * K_CORES * WS_STRIDE);
        wsPreGm_.SetGlobalBuffer((__gm__ float *)workspace + MAX_BS * K_CORES * WS_STRIDE + Y_CORES * SQ_STRIDE);
    }

    __aicore__ inline LocalTensor<float> AllocF(const LocalTensor<uint8_t> &ub, uint32_t &off, uint32_t elems)
    {
        LocalTensor<float> t = ub[off].ReinterpretCast<float>();
        off += ((elems * sizeof(float) + 31) / 32) * 32;
        return t;
    }

    __aicore__ inline LocalTensor<T> AllocT(const LocalTensor<uint8_t> &ub, uint32_t &off, uint32_t elems)
    {
        LocalTensor<T> t = ub[off].ReinterpretCast<T>();
        off += ((elems * sizeof(T) + 31) / 32) * 32;
        return t;
    }

    // Cores 0..39: Contiguous K-split matvec (ZERO y, ZERO sq_sum, ZERO V_S/S_MTE3, 128B ws isolation!)
    __aicore__ inline void RunStage1Matvec(const LocalTensor<uint8_t> &ubBase)
    {
        // UB budget: 48 + 8 + 16 + 48 + 48 + 1 = 169 KB < 192 KB
        uint32_t off = 0;
        LocalTensor<float> fnLocal    = AllocF(ubBase, off, N_MIX * K_TILE);           // 48 KB
        LocalTensor<T>     xBf16Local = AllocT(ubBase, off, M_TILE * K_TILE);          //  8 KB
        LocalTensor<float> xFp32Local = AllocF(ubBase, off, M_TILE * K_TILE);          // 16 KB
        LocalTensor<float> acc0Local  = AllocF(ubBase, off, M_TILE * N_MIX * 64);      // 48 KB
        LocalTensor<float> acc1Local  = AllocF(ubBase, off, M_TILE * N_MIX * 64);      // 48 KB
        LocalTensor<float> outWsLocal = AllocF(ubBase, off, M_TILE * N_MIX);           // 768 B

        const int64_t kStart = static_cast<int64_t>(aivIdx_) * K_TILE;
        const uint16_t fnBlkLen = K_TILE * sizeof(float) / BLOCK_SIZE;                 // 64 (2048B)
        const uint16_t fnSrcStride = static_cast<uint16_t>((k_ - K_TILE) * sizeof(float) / BLOCK_SIZE);
        const uint16_t xBlkLen = K_TILE * sizeof(T) / BLOCK_SIZE;                      // 32 (1024B)
        const uint16_t xSrcStride = static_cast<uint16_t>((k_ - K_TILE) * sizeof(T) / BLOCK_SIZE);

        const BinaryRepeatParams mmRp{1, 1, 1, 8, 64, 0};

        for (int32_t mStart = 0; mStart < bs_; mStart += M_TILE) {
            int32_t mCur = bs_ - mStart;
            if (mCur > M_TILE) {
                mCur = M_TILE;
            }

            // 1. Load x[mStart..mStart+mCur-1, kStart..kStart+511] first
            {
                DataCopyParams xcp{static_cast<uint16_t>(mCur), xBlkLen, xSrcStride, 0};
                DataCopy(xBf16Local, xGm_[static_cast<int64_t>(mStart) * k_ + kStart], xcp);
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

            // 2. Load 48 KB contiguous 2KB-burst hc_fn on MTE2 (mStart == 0 only)
            if (mStart == 0) {
                DataCopyParams fcp{N_MIX, fnBlkLen, fnSrcStride, 0};
                DataCopy(fnLocal, hcFnGm_[kStart], fcp);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            }

            // 3. Cast x while hc_fn streams in
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Cast(xFp32Local, xBf16Local, RoundMode::CAST_NONE, mCur * K_TILE);

            if (mStart == 0) {
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            }
            PipeBarrier<PIPE_V>();

            // 4. Batched-M matvec: 2 accumulators across all mCur tokens
            for (int32_t m = 0; m < mCur; ++m) {
                const int32_t aOff = m * N_MIX * 64;
                const int32_t xOff = m * K_TILE;
                Mul(acc0Local[aOff], fnLocal[0],  xFp32Local[xOff + 0],  64, N_MIX, mmRp);
                Mul(acc1Local[aOff], fnLocal[64], xFp32Local[xOff + 64], 64, N_MIX, mmRp);
            }
            PipeBarrier<PIPE_V>();
            for (int32_t m = 0; m < mCur; ++m) {
                const int32_t aOff = m * N_MIX * 64;
                const int32_t xOff = m * K_TILE;
                MulAddDst(acc0Local[aOff], fnLocal[128], xFp32Local[xOff + 128], 64, N_MIX, mmRp);
                MulAddDst(acc1Local[aOff], fnLocal[192], xFp32Local[xOff + 192], 64, N_MIX, mmRp);
            }
            PipeBarrier<PIPE_V>();
            for (int32_t m = 0; m < mCur; ++m) {
                const int32_t aOff = m * N_MIX * 64;
                const int32_t xOff = m * K_TILE;
                MulAddDst(acc0Local[aOff], fnLocal[256], xFp32Local[xOff + 256], 64, N_MIX, mmRp);
                MulAddDst(acc1Local[aOff], fnLocal[320], xFp32Local[xOff + 320], 64, N_MIX, mmRp);
            }
            PipeBarrier<PIPE_V>();
            for (int32_t m = 0; m < mCur; ++m) {
                const int32_t aOff = m * N_MIX * 64;
                const int32_t xOff = m * K_TILE;
                MulAddDst(acc0Local[aOff], fnLocal[384], xFp32Local[xOff + 384], 64, N_MIX, mmRp);
                MulAddDst(acc1Local[aOff], fnLocal[448], xFp32Local[xOff + 448], 64, N_MIX, mmRp);
            }
            PipeBarrier<PIPE_V>();

            Add(acc0Local, acc0Local, acc1Local, mCur * N_MIX * 64);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(outWsLocal, acc0Local, 64, mCur * N_MIX, 1, 1, 8);

            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            // Write 3 blocks (96B) into each core's private 4-block (128B) cache-line slot!
            {
                DataCopyParams wcp;
                wcp.blockCount = static_cast<uint16_t>(mCur);
                wcp.blockLen = N_MIX * sizeof(float) / BLOCK_SIZE;          // 3 blocks (96B)
                wcp.srcStride = 0;
                wcp.dstStride = static_cast<uint16_t>(K_CORES * 4 - 3);     // 128B per core slot!
                DataCopy(wsMmGm_[(static_cast<int64_t>(mStart) * K_CORES + aivIdx_) * WS_STRIDE],
                         outWsLocal, wcp);
            }

            if (mStart + M_TILE < bs_) {
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            }
        }
    }

    // Cores 40..47: Parallel y = sum(pre_mix * x) + partial sq_sum = sum(x^2)
    __aicore__ inline void RunStage1YAndSq(const LocalTensor<uint8_t> &ubBase)
    {
        const int32_t yCore = aivIdx_ - K_CORES;  // 0..7
        const int64_t dStart = static_cast<int64_t>(yCore) * D_Y;

        // UB budget: ~118 KB < 192 KB
        uint32_t off = 0;
        LocalTensor<float> pmLocal    = AllocF(ubBase, off, MAX_BS * 8);                     //   1 KB
        LocalTensor<T>     xBf16Local = AllocT(ubBase, off, M_Y_TILE * HC_MULT * D_Y);       //  20 KB
        LocalTensor<float> xFp32Local = AllocF(ubBase, off, M_Y_TILE * HC_MULT * D_Y);       //  40 KB
        LocalTensor<float> xSqLocal   = AllocF(ubBase, off, M_Y_TILE * HC_MULT * D_Y);       //  40 KB
        LocalTensor<float> yFp32Local = AllocF(ubBase, off, M_Y_TILE * D_Y);                 //  10 KB
        LocalTensor<T>     yBf16Local = AllocT(ubBase, off, M_Y_TILE * D_Y);                 //   5 KB
        LocalTensor<float> sqTmpLocal = AllocF(ubBase, off, M_Y_TILE * 40);                  // 640 B
        LocalTensor<float> sqRowLocal = AllocF(ubBase, off, 8);                              //  32 B
        LocalTensor<float> sqOutLocal = AllocF(ubBase, off, SQ_STRIDE);                      // 128 B

        const uint16_t xBlkLen = static_cast<uint16_t>(D_Y * sizeof(T) / BLOCK_SIZE);        // 40 (1280B)
        const uint16_t dStrideBf16Blk = static_cast<uint16_t>((d_ - D_Y) * sizeof(T) / BLOCK_SIZE);

        if (hasPreMix_) {
            DataCopyExtParams pmParams{static_cast<uint16_t>(bs_), HC_MULT * sizeof(float), 0, 0, 0};
            DataCopyPadExtParams<float> pad{false, 0, 0, 0};
            DataCopyPad(pmLocal, preMixGm_, pmParams, pad);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        }

        for (int32_t mStart = 0; mStart < bs_; mStart += M_Y_TILE) {
            int32_t mCur = bs_ - mStart;
            if (mCur > M_Y_TILE) {
                mCur = M_Y_TILE;
            }

            {
                DataCopyParams xcp{static_cast<uint16_t>(mCur * HC_MULT), xBlkLen, dStrideBf16Blk, 0};
                DataCopy(xBf16Local, xGm_[static_cast<int64_t>(mStart) * k_ + dStart], xcp);
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            if (mStart == 0 && hasPreMix_) {
                WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
            }
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

            const int32_t xElems = mCur * HC_MULT * D_Y;  // mCur * 2560
            Cast(xFp32Local, xBf16Local, RoundMode::CAST_NONE, xElems);
            PipeBarrier<PIPE_V>();

            Mul(xSqLocal, xFp32Local, xFp32Local, xElems);
            if (hasPreMix_) {
                for (int32_t m = 0; m < mCur; ++m) {
                    float w0 = pmLocal.GetValue((mStart + m) * 8 + 0);
                    Muls(yFp32Local[m * D_Y], xFp32Local[m * HC_MULT * D_Y], w0, D_Y);
                }
                PipeBarrier<PIPE_V>();
                for (int32_t j = 1; j < HC_MULT; ++j) {
                    for (int32_t m = 0; m < mCur; ++m) {
                        float wj = pmLocal.GetValue((mStart + m) * 8 + j);
                        Axpy(yFp32Local[m * D_Y], xFp32Local[m * HC_MULT * D_Y + j * D_Y], wj, D_Y);
                    }
                    PipeBarrier<PIPE_V>();
                }
                Cast(yBf16Local, yFp32Local, RoundMode::CAST_RINT, mCur * D_Y);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                DataCopyParams ycp{static_cast<uint16_t>(mCur), xBlkLen, 0, dStrideBf16Blk};
                DataCopy(yGm_[static_cast<int64_t>(mStart) * d_ + dStart], yBf16Local, ycp);
            } else {
                PipeBarrier<PIPE_V>();
            }

            // Reduce mCur * 2560 -> mCur * 40 -> mCur
            WholeReduceSum(sqTmpLocal, xSqLocal, 64, mCur * 40, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(sqRowLocal, sqTmpLocal, 40, mCur, 1, 1, 5);
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            for (int32_t m = 0; m < mCur; ++m) {
                sqOutLocal.SetValue(mStart + m, sqRowLocal.GetValue(m));
            }

            if (mStart + M_Y_TILE < bs_) {
                if (hasPreMix_) {
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                }
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            }
        }

        // Single contiguous 128B write of all bs partial sq_sums for this Y-core!
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        DataCopyParams sqcp{1, SQ_STRIDE * sizeof(float) / BLOCK_SIZE, 0, 0};
        DataCopy(wsSqGm_[static_cast<int64_t>(yCore) * SQ_STRIDE], sqOutLocal, sqcp);
    }

    // Stage 2: 1 core per S2_GROUP=8 tokens -> 128B cache-line isolated writes to pre, post, comb_frag!
    __aicore__ inline void RunStage2(const LocalTensor<uint8_t> &ubBase)
    {
        const int32_t mStart = aivIdx_ * S2_GROUP;
        if (mStart >= bs_) {
            return;
        }
        int32_t nTok = bs_ - mStart;
        if (nTok > S2_GROUP) {
            nTok = S2_GROUP;
        }

        uint32_t off = 0;
        LocalTensor<float> wsIn       = AllocF(ubBase, off, S2_GROUP * K_CORES * WS_STRIDE);  // 40 KB
        LocalTensor<float> sqAllLocal = AllocF(ubBase, off, Y_CORES * SQ_STRIDE);             //  1 KB
        LocalTensor<float> baseLocal  = AllocF(ubBase, off, 32);
        LocalTensor<float> scaleLocal = AllocF(ubBase, off, 8);
        LocalTensor<float> vecLocal   = AllocF(ubBase, off, S2_GROUP * 32);                   //  1 KB
        LocalTensor<float> sqMeanVec  = AllocF(ubBase, off, 8);                               // 32 B
        LocalTensor<float> preOut     = AllocF(ubBase, off, S2_GROUP * HC_MULT);              // 128 B
        LocalTensor<float> postOut    = AllocF(ubBase, off, S2_GROUP * HC_MULT);              // 128 B
        LocalTensor<float> combOut    = AllocF(ubBase, off, S2_GROUP * 16);                   // 512 B
        LocalTensor<float> wsPreOut   = AllocF(ubBase, off, S2_GROUP * 8);                    // 256 B

        // Single contiguous read of all nTok * 40 * 32 floats from wsMmGm_
        {
            DataCopyParams cp{1, static_cast<uint16_t>(nTok * K_CORES * 4), 0, 0};
            DataCopy(wsIn, wsMmGm_[static_cast<int64_t>(mStart) * K_CORES * WS_STRIDE], cp);
            DataCopyParams scp{1, static_cast<uint16_t>(Y_CORES * 4), 0, 0};
            DataCopy(sqAllLocal, wsSqGm_, scp);
        }
        {
            DataCopyExtParams bp{1, N_MIX * sizeof(float), 0, 0, 0};
            DataCopyPadExtParams<float> pad{false, 0, 0, 0};
            DataCopyPad(baseLocal, hcBaseGm_, bp, pad);
            DataCopyExtParams sp{1, 3 * sizeof(float), 0, 0, 0};
            DataCopyPad(scaleLocal, hcScaleGm_, sp, pad);
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID1);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);

        // Tree-reduce 40 x 32 -> 32 floats for each token t in 0..nTok-1
        // (Batched across all nTok tokens -> only 6 PipeBarriers total for up to 8 tokens!)
        for (int32_t t = 0; t < nTok; ++t) {
            int32_t base = t * K_CORES * WS_STRIDE;
            Add(wsIn[base], wsIn[base], wsIn[base + 20 * WS_STRIDE], 20 * WS_STRIDE);
        }
        PipeBarrier<PIPE_V>();
        for (int32_t t = 0; t < nTok; ++t) {
            int32_t base = t * K_CORES * WS_STRIDE;
            Add(wsIn[base], wsIn[base], wsIn[base + 10 * WS_STRIDE], 10 * WS_STRIDE);
        }
        PipeBarrier<PIPE_V>();
        for (int32_t t = 0; t < nTok; ++t) {
            int32_t base = t * K_CORES * WS_STRIDE;
            Add(wsIn[base], wsIn[base], wsIn[base + 5 * WS_STRIDE], 5 * WS_STRIDE);
        }
        PipeBarrier<PIPE_V>();
        for (int32_t t = 0; t < nTok; ++t) {
            int32_t base = t * K_CORES * WS_STRIDE;
            Add(wsIn[base], wsIn[base], wsIn[base + 3 * WS_STRIDE], 2 * WS_STRIDE);
        }
        PipeBarrier<PIPE_V>();
        for (int32_t t = 0; t < nTok; ++t) {
            int32_t base = t * K_CORES * WS_STRIDE;
            Add(wsIn[base], wsIn[base], wsIn[base + 2 * WS_STRIDE], WS_STRIDE);
        }
        PipeBarrier<PIPE_V>();
        for (int32_t t = 0; t < nTok; ++t) {
            int32_t base = t * K_CORES * WS_STRIDE;
            Add(wsIn[base], wsIn[base], wsIn[base + 1 * WS_STRIDE], WS_STRIDE);
        }
        SetFlag<HardEvent::V_S>(EVENT_ID1);

        // Compute meanSq for all nTok tokens in one 8-float vector Sqrt!
        for (int32_t t = 0; t < nTok; ++t) {
            float sqSum = 0.0f;
            const int32_t m = mStart + t;
            for (int32_t c = 0; c < Y_CORES; ++c) {
                sqSum += sqAllLocal.GetValue(c * SQ_STRIDE + m);
            }
            sqMeanVec.SetValue(t, sqSum * (1.0f / static_cast<float>(k_)) + normEps_);
        }
        for (int32_t t = nTok; t < 8; ++t) {
            sqMeanVec.SetValue(t, 1.0f);
        }
        WaitFlag<HardEvent::V_S>(EVENT_ID1);

        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        Sqrt(sqMeanVec, sqMeanVec, 8);
        SetFlag<HardEvent::V_S>(EVENT_ID2);
        WaitFlag<HardEvent::V_S>(EVENT_ID2);

        const float sc0 = scaleLocal.GetValue(0);
        const float sc1 = scaleLocal.GetValue(1);
        const float sc2 = scaleLocal.GetValue(2);

        // Prepare all nTok x 24 Exp inputs in ONE batched Exp call!
        for (int32_t t = 0; t < nTok; ++t) {
            const int32_t mmOff = t * K_CORES * WS_STRIDE;
            const int32_t vOff = t * 32;
            const float rsqrt = 1.0f / sqMeanVec.GetValue(t);
            const float s0 = sc0 * rsqrt;
            const float s1 = sc1 * rsqrt;
            const float s2 = sc2 * rsqrt;

            for (int32_t j = 0; j < 4; ++j) {
                vecLocal.SetValue(vOff + j, -(wsIn.GetValue(mmOff + j) * s0 + baseLocal.GetValue(j)));
                vecLocal.SetValue(vOff + 4 + j, -(wsIn.GetValue(mmOff + 4 + j) * s1 + baseLocal.GetValue(4 + j)));
            }
            for (int32_t r = 0; r < 4; ++r) {
                float rv[4], rmax = -1e38f;
                for (int32_t c = 0; c < 4; ++c) {
                    float v = wsIn.GetValue(mmOff + 8 + r * 4 + c) * s2 + baseLocal.GetValue(8 + r * 4 + c);
                    rv[c] = v;
                    if (v > rmax) rmax = v;
                }
                for (int32_t c = 0; c < 4; ++c) {
                    vecLocal.SetValue(vOff + 8 + r * 4 + c, rv[c] - rmax);
                }
            }
            for (int32_t p = 24; p < 32; ++p) {
                vecLocal.SetValue(vOff + p, 0.0f);
            }
        }
        SetFlag<HardEvent::S_V>(EVENT_ID1);
        WaitFlag<HardEvent::S_V>(EVENT_ID1);
        Exp(vecLocal, vecLocal, nTok * 32);
        SetFlag<HardEvent::V_S>(EVENT_ID3);
        WaitFlag<HardEvent::V_S>(EVENT_ID3);

        // Zero-barrier 20-iter Scalar Sinkhorn for each token in group
        for (int32_t t = 0; t < nTok; ++t) {
            const int32_t vOff = t * 32;
            for (int32_t j = 0; j < 4; ++j) {
                float pv = 1.0f / (1.0f + vecLocal.GetValue(vOff + j)) + hcEps_;
                float qv = 2.0f / (1.0f + vecLocal.GetValue(vOff + 4 + j));
                preOut.SetValue(t * HC_MULT + j, pv);
                postOut.SetValue(t * HC_MULT + j, qv);
                if (!hasPreMix_) {
                    wsPreOut.SetValue(t * 8 + j, pv);
                }
            }
            float cm[16];
            for (int32_t i = 0; i < 16; ++i) {
                cm[i] = vecLocal.GetValue(vOff + 8 + i);
            }
            for (int32_t r = 0; r < 4; ++r) {
                float inv = 1.0f / (cm[r * 4] + cm[r * 4 + 1] + cm[r * 4 + 2] + cm[r * 4 + 3]);
                cm[r * 4] = cm[r * 4] * inv + hcEps_; cm[r * 4 + 1] = cm[r * 4 + 1] * inv + hcEps_;
                cm[r * 4 + 2] = cm[r * 4 + 2] * inv + hcEps_; cm[r * 4 + 3] = cm[r * 4 + 3] * inv + hcEps_;
            }
            for (int32_t c = 0; c < 4; ++c) {
                float inv = 1.0f / (cm[c] + cm[4 + c] + cm[8 + c] + cm[12 + c] + hcEps_);
                cm[c] *= inv; cm[4 + c] *= inv; cm[8 + c] *= inv; cm[12 + c] *= inv;
            }
            for (int32_t it = 1; it < iterTimes_; ++it) {
                for (int32_t r = 0; r < 4; ++r) {
                    float inv = 1.0f / (cm[r * 4] + cm[r * 4 + 1] + cm[r * 4 + 2] + cm[r * 4 + 3] + hcEps_);
                    cm[r * 4] *= inv; cm[r * 4 + 1] *= inv; cm[r * 4 + 2] *= inv; cm[r * 4 + 3] *= inv;
                }
                for (int32_t c = 0; c < 4; ++c) {
                    float inv = 1.0f / (cm[c] + cm[4 + c] + cm[8 + c] + cm[12 + c] + hcEps_);
                    cm[c] *= inv; cm[4 + c] *= inv; cm[8 + c] *= inv; cm[12 + c] *= inv;
                }
            }
            for (int32_t i = 0; i < 16; ++i) {
                combOut.SetValue(t * 16 + i, cm[i]);
            }
        }
        SetFlag<HardEvent::S_MTE3>(EVENT_ID1);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID1);

        // 128B cache-line isolated output writes (mStart is always a multiple of 8!)
        if (hasPreOut_) {
            if (nTok == S2_GROUP) {
                DataCopyParams pp{1, 4, 0, 0};  // 128B native
                DataCopy(preGm_[static_cast<int64_t>(mStart) * HC_MULT], preOut, pp);
            } else {
                DataCopyExtParams pp{1, static_cast<uint32_t>(nTok * 16), 0, 0, 0};
                DataCopyPad(preGm_[static_cast<int64_t>(mStart) * HC_MULT], preOut, pp);
            }
        }
        if (!hasPreMix_) {
            DataCopyParams wp{1, static_cast<uint16_t>(nTok), 0, 0};  // nTok x 32B native
            DataCopy(wsPreGm_[static_cast<int64_t>(mStart) * 8], wsPreOut, wp);
        }
        if (nTok == S2_GROUP) {
            DataCopyParams qp{1, 4, 0, 0};
            DataCopy(postGm_[static_cast<int64_t>(mStart) * HC_MULT], postOut, qp);
        } else {
            DataCopyExtParams qp{1, static_cast<uint32_t>(nTok * 16), 0, 0, 0};
            DataCopyPad(postGm_[static_cast<int64_t>(mStart) * HC_MULT], postOut, qp);
        }
        {
            DataCopyParams cp2{1, static_cast<uint16_t>(nTok * 2), 0, 0};  // nTok x 64B native!
            DataCopy(combFragGm_[static_cast<int64_t>(mStart) * 16], combOut, cp2);
        }
    }

    __aicore__ inline void RunStage3YNoPreMix(const LocalTensor<uint8_t> &ubBase)
    {
        if (aivIdx_ >= K_CORES) {
            return;
        }
        static constexpr int32_t D_S3 = 128;  // 5120 / 40 = 256B (2 x 128B cache lines!)
        uint32_t off = 0;
        LocalTensor<float> pmLocal    = AllocF(ubBase, off, MAX_BS * 8);
        LocalTensor<T>     xBf16Local = AllocT(ubBase, off, M_TILE * HC_MULT * D_S3);
        LocalTensor<float> xFp32Local = AllocF(ubBase, off, M_TILE * HC_MULT * D_S3);
        LocalTensor<float> yFp32Local = AllocF(ubBase, off, M_TILE * D_S3);
        LocalTensor<T>     yBf16Local = AllocT(ubBase, off, M_TILE * D_S3);

        {
            DataCopyParams cp{1, static_cast<uint16_t>(bs_), 0, 0};
            DataCopy(pmLocal, wsPreGm_, cp);
        }
        SetFlag<HardEvent::MTE2_S>(EVENT_ID2);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID2);

        const int64_t dStart = static_cast<int64_t>(aivIdx_) * D_S3;
        const uint16_t dStrideBf16Blk = static_cast<uint16_t>((d_ - D_S3) * sizeof(T) / BLOCK_SIZE);
        const uint16_t xBlkLen = static_cast<uint16_t>(D_S3 * sizeof(T) / BLOCK_SIZE);

        for (int32_t mStart = 0; mStart < bs_; mStart += M_TILE) {
            int32_t mCur = bs_ - mStart;
            if (mCur > M_TILE) mCur = M_TILE;
            DataCopyParams xcp{static_cast<uint16_t>(mCur * HC_MULT), xBlkLen, dStrideBf16Blk, 0};
            DataCopy(xBf16Local, xGm_[static_cast<int64_t>(mStart) * k_ + dStart], xcp);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
            Cast(xFp32Local, xBf16Local, RoundMode::CAST_NONE, mCur * HC_MULT * D_S3);
            PipeBarrier<PIPE_V>();
            for (int32_t m = 0; m < mCur; ++m) {
                Muls(yFp32Local[m * D_S3], xFp32Local[m * HC_MULT * D_S3], pmLocal.GetValue((mStart + m) * 8), D_S3);
            }
            PipeBarrier<PIPE_V>();
            for (int32_t j = 1; j < HC_MULT; ++j) {
                for (int32_t m = 0; m < mCur; ++m) {
                    Axpy(yFp32Local[m * D_S3], xFp32Local[m * HC_MULT * D_S3 + j * D_S3],
                         pmLocal.GetValue((mStart + m) * 8 + j), D_S3);
                }
                PipeBarrier<PIPE_V>();
            }
            Cast(yBf16Local, yFp32Local, RoundMode::CAST_RINT, mCur * D_S3);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
            DataCopyParams ycp{static_cast<uint16_t>(mCur), xBlkLen, 0, dStrideBf16Blk};
            DataCopy(yGm_[static_cast<int64_t>(mStart) * d_ + dStart], yBf16Local, ycp);
            if (mStart + M_TILE < bs_) {
                SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
                SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
            }
        }
    }

    __aicore__ inline void Process()
    {
        TBuf<QuePosition::VECCALC> sharedUb;
        pipe_->InitBuffer(sharedUb, 176 * 1024);
        LocalTensor<uint8_t> ubBase = sharedUb.Get<uint8_t>();

        if (aivIdx_ < K_CORES) {
            RunStage1Matvec(ubBase);
        } else if (aivIdx_ < K_CORES + Y_CORES) {
            RunStage1YAndSq(ubBase);
        }
        PipeBarrier<PIPE_ALL>();
        SyncAll<true>();

        RunStage2(ubBase);
        PipeBarrier<PIPE_ALL>();

        if (!hasPreMix_) {
            SyncAll<true>();
            RunStage3YNoPreMix(ubBase);
            PipeBarrier<PIPE_ALL>();
        }
        pipe_->Destroy();
    }

private:
    TPipe *pipe_ = nullptr;
    const HcPreTilingData *tiling_ = nullptr;
    GlobalTensor<T> xGm_, yGm_;
    GlobalTensor<float> hcFnGm_, hcScaleGm_, hcBaseGm_, preMixGm_, postGm_, combFragGm_, preGm_;
    GlobalTensor<float> wsMmGm_, wsSqGm_, wsPreGm_;
    int32_t bs_, d_, k_, iterTimes_, aivIdx_;
    bool hasPreMix_, hasPreOut_;
    float hcEps_, normEps_;
};

}  // namespace HcPre
#endif

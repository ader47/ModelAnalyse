/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
 * the software repository for the full text of the License.
 */

#ifndef BENCHMARK_GEMM_KERNEL_STREAMK_MX_MATMUL_TLA_HPP
#define BENCHMARK_GEMM_KERNEL_STREAMK_MX_MATMUL_TLA_HPP

#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/layout/layout.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/matrix_coord.hpp"
#include "tla/tensor.hpp"
#include "tla/layout.hpp"

namespace Benchmark::Gemm::Kernel {

// Template for Matmul kernel. Compute C = A * B
template <
    class BlockMmad_,
    class BlockEpilogue_,
    class BlockScheduler_
>
class DynamicStreamkMxMatmulTla {
public:
    using BlockMmad = BlockMmad_;
    using ArchTag = typename BlockMmad::ArchTag;
    using ElementA = typename BlockMmad::ElementA;
    using LayoutA = typename BlockMmad::LayoutA;
    using ElementB = typename BlockMmad::ElementB;
    using LayoutB = typename BlockMmad::LayoutB;
    using ElementMxScaleA = typename BlockMmad::TileCopy::ElementMxScaleA;
    using LayoutMxScaleA = typename BlockMmad::TileCopy::LayoutMxScaleA;
    using ElementMxScaleB = typename BlockMmad::TileCopy::ElementMxScaleB;
    using LayoutMxScaleB = typename BlockMmad::TileCopy::LayoutMxScaleB;
    using ElementC = typename BlockMmad::ElementC;
    using LayoutC = typename BlockMmad::LayoutC;
    using ElementAccumulator = typename BlockMmad::ElementAccumulator;

    using BlockScheduler = BlockScheduler_;

    using GemmCoord = Catlass::GemmCoord;

    /// Parameters structure
    struct Params {
        // Data members
        GemmCoord problemShape;
        GemmCoord l1TileShape;
        GemmCoord l0TileShape;
        GM_ADDR ptrA;
        LayoutA layoutA;
        GM_ADDR ptrB;
        LayoutB layoutB;
        GM_ADDR ptrMxScaleA;
        LayoutMxScaleA layoutMxScaleA;
        GM_ADDR ptrMxScaleB;
        LayoutMxScaleB layoutMxScaleB;
        GM_ADDR ptrC;
        LayoutC layoutC;
        GM_ADDR ptrWorkspace;
        uint32_t swizzleOffset;
        uint32_t swizzleDirection;

        // Methods
        CATLASS_HOST_DEVICE
        Params() {}

        CATLASS_HOST_DEVICE
        Params(
            GemmCoord const &problemShape_,
            GemmCoord const &l1TileShape_,
            GemmCoord const &l0TileShape_,
            GM_ADDR ptrMxScaleA_, LayoutMxScaleA layoutMxScaleA_,
            GM_ADDR ptrA_, LayoutA layoutA_,
            GM_ADDR ptrMxscaleB_, LayoutMxScaleB layoutMxScaleB_,
            GM_ADDR ptrB_, LayoutB layoutB_,
            GM_ADDR ptrC_, LayoutC layoutC_, GM_ADDR ptrWorkspace_,
            uint32_t swizzleOffset_, uint32_t swizzleDirection_)
            : problemShape(problemShape_), l1TileShape(l1TileShape_), l0TileShape(l0TileShape_),
            ptrMxScaleA(ptrMxScaleA_), layoutMxScaleA(layoutMxScaleA_), ptrA(ptrA_), layoutA(layoutA_),
            ptrMxScaleB(ptrMxscaleB_), layoutMxScaleB(layoutMxScaleB_), ptrB(ptrB_), layoutB(layoutB_),
            ptrC(ptrC_), layoutC(layoutC_), ptrWorkspace(ptrWorkspace_),
            swizzleOffset(swizzleOffset_), swizzleDirection(swizzleDirection_) {}
    };

    // Methods
    CATLASS_DEVICE
    DynamicStreamkMxMatmulTla() {}

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE
    void operator()(Params const &params, Catlass::Arch::Resource<ArchTag> &resource);

    /// Executes one Matmul
    template <>
    CATLASS_DEVICE
    void operator()<AscendC::AIC>(Params const &params, Catlass::Arch::Resource<ArchTag> &resource)
    {
        uint32_t l1TileM = params.l1TileShape.m();
        uint32_t l1TileN = params.l1TileShape.n();
        uint32_t l1TileK = params.l1TileShape.k();

        BlockMmad blockMmad(params.l1TileShape, params.l0TileShape, resource);

        uint32_t blockDim = AscendC::GetBlockNum();
        uint32_t blockIdx = AscendC::GetBlockIdx();

        BlockScheduler matmulBlockScheduler(params.problemShape,
            GemmCoord(l1TileM, l1TileN, l1TileK), blockDim, params.swizzleOffset, params.swizzleDirection);
        uint32_t coreLoops = matmulBlockScheduler.GetCoreLoops();

        // Represent the full gm
        AscendC::GlobalTensor<ElementA> gmA;
        gmA.SetGlobalBuffer((__gm__ ElementA *)params.ptrA);
        AscendC::GlobalTensor<ElementB> gmB;
        gmB.SetGlobalBuffer((__gm__ ElementB *)params.ptrB);
        AscendC::GlobalTensor<ElementMxScaleA> gmMxScaleA;
        gmMxScaleA.SetGlobalBuffer((__gm__ ElementMxScaleA *)params.ptrMxScaleA);
        AscendC::GlobalTensor<ElementMxScaleB> gmMxScaleB;
        gmMxScaleB.SetGlobalBuffer((__gm__ ElementMxScaleB *)params.ptrMxScaleB);
        AscendC::GlobalTensor<ElementC> gmC;
        gmC.SetGlobalBuffer((__gm__ ElementC *)params.ptrC);
        AscendC::GlobalTensor<ElementAccumulator> gmW;
        gmW.SetGlobalBuffer((__gm__ ElementAccumulator *)params.ptrWorkspace);

        // Matrix A or Matrix B does not have duplicate data reads. Setting L2 Cache to Disable,
        // data reads will bypass L2 Cache.
        if (CeilDiv(params.problemShape.m(), l1TileM) == 1) {
            gmB.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        }
        if (CeilDiv(params.problemShape.n(), l1TileN) == 1) {
            gmA.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        }

        // Represent the full tensors
        auto tensorA = tla::MakeTensor(gmA, params.layoutA, Catlass::Arch::PositionGM{});
        auto tensorB = tla::MakeTensor(gmB, params.layoutB, Catlass::Arch::PositionGM{});
        auto tensorMxScaleA = tla::MakeTensor(gmMxScaleA, params.layoutMxScaleA, Catlass::Arch::PositionGM{});
        auto tensorMxScaleB = tla::MakeTensor(gmMxScaleB, params.layoutMxScaleB, Catlass::Arch::PositionGM{});
        auto tensorC = tla::MakeTensor(gmC, params.layoutC, Catlass::Arch::PositionGM{});

        typename BlockScheduler::StreamkBlockDec streamkBlockDec;

        // The number of normal blocks
        uint32_t normalBlockNum = matmulBlockScheduler.GetNormalBlockNum();
        uint32_t streamkCores = coreLoops - normalBlockNum;

        if (blockIdx >= streamkCores) {
            AscendC::CrossCoreSetFlag<0x02, PIPE_FIX>(flagAicFinish.id);
        }

        for (uint32_t loopIdx = blockIdx; loopIdx < coreLoops; loopIdx += blockDim) {

            uint32_t actualLoopIdx = loopIdx;
            if (loopIdx == normalBlockNum - blockDim + blockIdx && blockIdx < streamkCores && normalBlockNum > 0) {
                actualLoopIdx = normalBlockNum + blockIdx;
            } else if (loopIdx >= normalBlockNum && normalBlockNum > 0) {
                actualLoopIdx = normalBlockNum - blockDim + blockIdx;
            }

            // Compute block location
            matmulBlockScheduler.GetStreamkBlockDec(actualLoopIdx, streamkBlockDec);

            // Make tiled views
            auto tensorBlockA = GetTile(
                tensorA,
                tla::MakeCoord(streamkBlockDec.blockCoord.m() * l1TileM, streamkBlockDec.blockCoord.k() * l1TileK),
                tla::MakeShape(streamkBlockDec.actualBlockShape.m(), streamkBlockDec.actualBlockShape.k())
            );
            auto tensorBlockB = GetTile(
                tensorB,
                tla::MakeCoord(streamkBlockDec.blockCoord.k() * l1TileK, streamkBlockDec.blockCoord.n() * l1TileN),
                tla::MakeShape(streamkBlockDec.actualBlockShape.k(), streamkBlockDec.actualBlockShape.n())
            );
            auto tensorBlockMxScaleA = GetTile(
                tensorMxScaleA,
                tla::MakeCoord(streamkBlockDec.blockCoord.m() * l1TileM,
                               streamkBlockDec.blockCoord.k() * l1TileK / Catlass::MX_SCALE_GROUP_NUM),
                tla::MakeShape(streamkBlockDec.actualBlockShape.m(),
                               CeilDiv<Catlass::MX_SCALE_GROUP_NUM>(streamkBlockDec.actualBlockShape.k()))
            );
            auto tensorBlockMxScaleB = GetTile(
                tensorMxScaleB,
                tla::MakeCoord(streamkBlockDec.blockCoord.k() * l1TileK / Catlass::MX_SCALE_GROUP_NUM,
                               streamkBlockDec.blockCoord.n() * l1TileN),
                tla::MakeShape(CeilDiv<Catlass::MX_SCALE_GROUP_NUM>(streamkBlockDec.actualBlockShape.k()),
                               streamkBlockDec.actualBlockShape.n())
            );
            auto tensorBlockC = GetTile(
                tensorC,
                tla::MakeCoord(streamkBlockDec.blockCoord.m() * l1TileM, streamkBlockDec.blockCoord.n() * l1TileN),
                tla::MakeShape(streamkBlockDec.actualBlockShape.m(), streamkBlockDec.actualBlockShape.n())
            );

            auto layoutW = MakeLayout(
                tla::MakeShape(streamkBlockDec.actualBlockShape.m(), streamkBlockDec.actualBlockShape.n()),
                tla::MakeStride(l1TileN, tla::Int<1>{})
            );
            auto tensorW = tla::MakeTensor(gmW[l1TileM * l1TileN * 2 * blockIdx], layoutW, Catlass::Arch::PositionGM{});

            // Compute block-scoped matrix multiply-add
            if (!streamkBlockDec.isStreamkBlock) {
                blockMmad(tensorBlockA, tensorBlockB, tensorBlockC,
                    streamkBlockDec.actualBlockShape, tensorBlockMxScaleA, tensorBlockMxScaleB);
            } else {
                blockMmad(tensorBlockA, tensorBlockB, tensorW,
                    streamkBlockDec.actualBlockShape, tensorBlockMxScaleA, tensorBlockMxScaleB);
            }

            if (streamkBlockDec.isCrossBlock) {
                auto tensorBlockA = GetTile(
                    tensorA,
                    tla::MakeCoord(streamkBlockDec.streamkBlockCoord.m() * l1TileM,
                                   streamkBlockDec.streamkBlockCoord.k() * l1TileK),
                    tla::MakeShape(streamkBlockDec.streamkActualBlockShape.m(),
                                   streamkBlockDec.streamkActualBlockShape.k())
                );
                auto tensorBlockB = GetTile(
                    tensorB,
                    tla::MakeCoord(streamkBlockDec.streamkBlockCoord.k() * l1TileK,
                                   streamkBlockDec.streamkBlockCoord.n() * l1TileN),
                    tla::MakeShape(streamkBlockDec.streamkActualBlockShape.k(),
                                   streamkBlockDec.streamkActualBlockShape.n())
                );
                auto tensorBlockMxScaleA = GetTile(
                    tensorMxScaleA,
                    tla::MakeCoord(streamkBlockDec.streamkBlockCoord.m() * l1TileM,
                                   streamkBlockDec.streamkBlockCoord.k() * l1TileK / Catlass::MX_SCALE_GROUP_NUM),
                    tla::MakeShape(streamkBlockDec.streamkActualBlockShape.m(),
                                   CeilDiv<Catlass::MX_SCALE_GROUP_NUM>(streamkBlockDec.streamkActualBlockShape.k()))
                );
                auto tensorBlockMxScaleB = GetTile(
                    tensorMxScaleB,
                    tla::MakeCoord(streamkBlockDec.streamkBlockCoord.k() * l1TileK / Catlass::MX_SCALE_GROUP_NUM,
                                   streamkBlockDec.streamkBlockCoord.n() * l1TileN),
                    tla::MakeShape(CeilDiv<Catlass::MX_SCALE_GROUP_NUM>(streamkBlockDec.streamkActualBlockShape.k()),
                                   streamkBlockDec.streamkActualBlockShape.n())
                );
                auto layoutW = MakeLayout(
                    tla::MakeShape(streamkBlockDec.streamkActualBlockShape.m(),
                                   streamkBlockDec.streamkActualBlockShape.n()),
                    tla::MakeStride(l1TileN, tla::Int<1>{})
                );
                auto tensorW = tla::MakeTensor(
                    gmW[l1TileM * l1TileN * (2 * blockIdx + 1)], layoutW, Catlass::Arch::PositionGM{});

                blockMmad(tensorBlockA, tensorBlockB, tensorW,
                    streamkBlockDec.streamkActualBlockShape, tensorBlockMxScaleA, tensorBlockMxScaleB);
            }

            if (loopIdx == normalBlockNum - blockDim + blockIdx && blockIdx < streamkCores && normalBlockNum > 0) {
                AscendC::CrossCoreSetFlag<0x02, PIPE_FIX>(flagAicFinish.id);
            }
            if (normalBlockNum == 0) {
                AscendC::CrossCoreSetFlag<0x02, PIPE_FIX>(flagAicFinish.id);
            }
        }

        AscendC::PipeBarrier<PIPE_ALL>();
    }

    template <>
    CATLASS_DEVICE
    void operator()<AscendC::AIV>(Params const &params, Catlass::Arch::Resource<ArchTag> &resource)
    {
        AscendC::CrossCoreWaitFlag<0x2, PIPE_MTE2>(flagAicFinish.id);

        constexpr Catlass::Arch::FlagID flagId = Catlass::Arch::BarrierFlag<0x0, g_coreType>::ID;
        AscendC::CrossCoreSetFlag<0x0, PIPE_MTE2>(flagId);
        AscendC::CrossCoreWaitFlag<0x0, PIPE_MTE2>(flagId);

        uint32_t l1TileM = params.l1TileShape.m();
        uint32_t l1TileN = params.l1TileShape.n();
        uint32_t l1TileK = params.l1TileShape.k();

        AscendC::GlobalTensor<ElementC> gmC;
        AscendC::GlobalTensor<ElementAccumulator> gmWorkspace;
        gmC.SetGlobalBuffer(reinterpret_cast<__gm__ ElementC*>(params.ptrC));
        gmWorkspace.SetGlobalBuffer(reinterpret_cast<__gm__ ElementAccumulator*>(params.ptrWorkspace));

        constexpr uint32_t ELE_NUM_ALIGN = Catlass::BYTE_PER_BLK / sizeof(ElementC);

        AscendC::LocalTensor<ElementAccumulator>
        accumulatorBuffer = resource.ubBuf.template GetBufferByByte<ElementAccumulator>(0);
        AscendC::LocalTensor<ElementC>
        outputBuffer = resource.ubBuf.template GetBufferByByte<ElementC>(0);

        uint32_t blockDim = AscendC::GetBlockNum();
        uint32_t aivNum = blockDim * AscendC::GetSubBlockNum();
        uint32_t aivId = AscendC::GetBlockIdx();
        uint32_t aicId = aivId / AscendC::GetSubBlockNum();

        BlockScheduler matmulBlockScheduler(params.problemShape,
            GemmCoord(l1TileM, l1TileN, l1TileK), blockDim, params.swizzleOffset, params.swizzleDirection);
        // The number of tail block using the streamk algorithm
        uint32_t streamkBlockNum = matmulBlockScheduler.GetStreamkBlockNum();
        // The number of normal blocks
        uint32_t normalBlockNum = matmulBlockScheduler.GetNormalBlockNum();

        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);

        for (uint32_t skBlockId = 0; skBlockId < streamkBlockNum; ++skBlockId) {
            // If the head part of the current block and tail part of previous block are computed by the same core,
            // this flag is set to true.
            bool isHeadCross = matmulBlockScheduler.IsCross(skBlockId);
            bool isTailCross = matmulBlockScheduler.IsCross(skBlockId + 1);
            // Get the ID of first core for the current skBlock computation.
            uint32_t startCoreIdx = matmulBlockScheduler.GetCoreIdx(skBlockId);
            // Get the ID of first core for the next skBlock computation.
            uint32_t endCoreIdx = matmulBlockScheduler.GetCoreIdx(skBlockId + 1);

            uint32_t laborCoreNum = (endCoreIdx - startCoreIdx) * AscendC::GetSubBlockNum();

            if ((aicId < startCoreIdx) || (aicId >= endCoreIdx)) {
                continue;
            }

            if (isTailCross) {
                endCoreIdx = endCoreIdx + 1;
            }

            GemmCoord blockCoord = matmulBlockScheduler.GetBlockCoord(normalBlockNum + skBlockId);
            GemmCoord actualBlockShape = matmulBlockScheduler.GetActualBlockShape(blockCoord);
            uint32_t tileNum = actualBlockShape.m();
            uint32_t tileLen = actualBlockShape.n();

            uint32_t SPACE_CAPATICY = ArchTag::UB_SIZE / sizeof(ElementAccumulator);
            uint32_t tilePerCoreMax = (SPACE_CAPATICY / laborCoreNum) / RoundUp(tileLen, ELE_NUM_ALIGN);
            uint32_t tilePerCore = CeilDiv(tileNum, laborCoreNum);
            if (tilePerCore > tilePerCoreMax) {
                tilePerCore = tilePerCoreMax;
            }
            uint32_t splitkSliceNum = endCoreIdx - startCoreIdx;
            uint32_t loopsNum = CeilDiv(tileNum, tilePerCore);
            uint32_t loopStart = aivId - startCoreIdx * AscendC::GetSubBlockNum();

            for (uint32_t loopIdx = loopStart; loopIdx < loopsNum; loopIdx += laborCoreNum) {
                uint32_t tilesActual = tilePerCore;
                if (loopIdx == loopsNum - 1) {
                    tilesActual = tileNum - loopIdx * tilePerCore;
                }

                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                AscendC::DataCopyExtParams dataCopyParamsIn(
                    tilesActual,
                    tileLen * sizeof(ElementAccumulator),
                    (l1TileN - tileLen) * sizeof(ElementAccumulator),
                    (RoundUp(tileLen, ELE_NUM_ALIGN) - tileLen) * sizeof(ElementAccumulator) / Catlass::BYTE_PER_BLK,
                    0
                );
                AscendC::DataCopyPadExtParams<ElementAccumulator> padParams(false, 0, 0, 0);
                if (isHeadCross) {
                    uint64_t skBlockOffset = (startCoreIdx * 2 + 1) * l1TileM * l1TileN;
                    uint64_t srcOffset = skBlockOffset + loopIdx * tilePerCore * l1TileN;
                    AscendC::DataCopyPad(accumulatorBuffer, gmWorkspace[srcOffset], dataCopyParamsIn, padParams);
                }

                uint32_t sliceStart = isHeadCross ? 1 : 0;
                uint32_t computeNum = tilesActual * RoundUp(tileLen, ELE_NUM_ALIGN);
                for (uint32_t sliceIdx = sliceStart; sliceIdx < splitkSliceNum; ++sliceIdx) {
                    uint64_t skBlockOffset = (sliceIdx + startCoreIdx) * 2 * l1TileM * l1TileN;
                    uint64_t srcOffset = skBlockOffset + loopIdx * tilePerCore * l1TileN;
                    uint64_t dstOffset = computeNum * sliceIdx;
                    AscendC::DataCopyPad(
                        accumulatorBuffer[dstOffset], gmWorkspace[srcOffset], dataCopyParamsIn, padParams);
                }

                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

                for (uint32_t sliceIdx = 1; sliceIdx < splitkSliceNum; ++sliceIdx) {
                    AscendC::Add(accumulatorBuffer, accumulatorBuffer,
                        accumulatorBuffer[computeNum * sliceIdx], computeNum);
                    AscendC::PipeBarrier<PIPE_V>();
                }

                if constexpr (!std::is_same_v<ElementAccumulator, ElementC>) {
                    if constexpr (std::is_same_v<ElementC, half>) {
                        AscendC::Cast(outputBuffer, accumulatorBuffer, AscendC::RoundMode::CAST_NONE, computeNum);
                    } else {
                        AscendC::Cast(outputBuffer, accumulatorBuffer, AscendC::RoundMode::CAST_RINT, computeNum);
                    }
                }

                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);

                // layoutC can only be RowMajor
                uint64_t dstStride = tla::get<0>(params.layoutC.stride());
                uint64_t dstOffset = (static_cast<uint64_t>(blockCoord.m()) * l1TileM +
                    loopIdx * tilePerCore) * dstStride + static_cast<uint64_t>(blockCoord.n()) * l1TileN;
                AscendC::DataCopyExtParams dataCopyParamsOut(
                    tilesActual,
                    tileLen * sizeof(ElementC),
                    (RoundUp(tileLen, ELE_NUM_ALIGN) - tileLen) / ELE_NUM_ALIGN,
                    (dstStride - tileLen) * sizeof(ElementC),
                    0
                );
                AscendC::DataCopyPad(gmC[dstOffset], outputBuffer, dataCopyParamsOut);

                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);

        AscendC::PipeBarrier<PIPE_ALL>();
    }

private:
    static constexpr Catlass::Arch::FlagID FLAG_AIC_FINISH = 0;
    Catlass::Arch::CrossCoreFlag flagAicFinish{FLAG_AIC_FINISH};
};

} // namespace Benchmark::Gemm::Kernel

#endif // BENCHMARK_GEMM_KERNEL_STREAMK_MX_MATMUL_TLA_HPP
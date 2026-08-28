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

#ifndef BENCHMARK_CATLASS_GEMM_KERNEL_DYNAMIC_COMMON_MX_MATMUL_FIXPIPE_OPTI_TLA_HPP
#define BENCHMARK_CATLASS_GEMM_KERNEL_DYNAMIC_COMMON_MX_MATMUL_FIXPIPE_OPTI_TLA_HPP

#include "catlass/arch/resource.hpp"
#include "catlass/catlass.hpp"
#include "catlass/coord.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/matrix_coord.hpp"
#include "tla/layout.hpp"
#include "tla/tensor.hpp"

namespace Benchmark::Gemm::Kernel {

// Template for MxMatmul kernel. Compute C = (MxScaleA x A) * (MxScaleB x B) + Bias
template <class BlockMmad_, class BlockEpilogue_, class BlockScheduler_>
class DynamicMatmulMxMixFixpipeOptiTla {
public:
    using BlockMmad = BlockMmad_;
    using ArchTag = typename BlockMmad::ArchTag;
    using L1TileShape = typename BlockMmad::L1TileShape;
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
    using ElementBias = typename BlockMmad::ElementBias;
    using ElementAccumulator = typename BlockMmad::ElementAccumulator;

    using LayoutTagC = typename BlockMmad::TileCopy::LayoutTagC;
    using BlockScheduler = BlockScheduler_;
    using BlockEpilogue = BlockEpilogue_;

    using GemmCoord = Catlass::GemmCoord;

    constexpr static uint32_t UB_STAGES = 1;
    constexpr static uint32_t UB_TILE_SIZE = ArchTag::UB_SIZE / UB_STAGES;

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
            GM_ADDR ptrMxScaleA_,
            LayoutMxScaleA layoutMxScaleA_,
            GM_ADDR ptrA_,
            LayoutA layoutA_,
            GM_ADDR ptrMxScaleB_,
            LayoutMxScaleB layoutMxScaleB_,
            GM_ADDR ptrB_,
            LayoutB layoutB_,
            GM_ADDR ptrC_,
            LayoutC layoutC_,
            uint32_t swizzleOffset_ = 3,
            uint32_t swizzleDirection_ = 1
        )
            : problemShape(problemShape_),
            l1TileShape(l1TileShape_),
            l0TileShape(l0TileShape_),
            ptrMxScaleA(ptrMxScaleA_),
            layoutMxScaleA(layoutMxScaleA_),
            ptrA(ptrA_),
            layoutA(layoutA_),
            ptrMxScaleB(ptrMxScaleB_),
            layoutMxScaleB(layoutMxScaleB_),
            ptrB(ptrB_),
            layoutB(layoutB_),
            ptrC(ptrC_),
            layoutC(layoutC_),
            swizzleOffset(swizzleOffset_),
            swizzleDirection(swizzleDirection_)
        {}
    };

    // Methods
    CATLASS_DEVICE
    DynamicMatmulMxMixFixpipeOptiTla()
    {
        Catlass::Arch::Resource<ArchTag> resource;
        // Init UbTensor
        for (uint32_t i = 0; i < UB_STAGES; ++i) {
            ubTensorList_[i] = resource.ubBuf.template GetBufferByByte<ElementC>(UB_TILE_SIZE * i);
        }
        if ASCEND_IS_AIV {
            for (uint32_t i = 0; i < UB_STAGES; ++i) {
                AscendC::CrossCoreSetFlag<AIC_SYNC_AIV_MODE_4, PIPE_MTE3>(AIV_SYNC_AIC_FLAG + i);
            }
        }
    }

    CATLASS_DEVICE
    ~DynamicMatmulMxMixFixpipeOptiTla()
    {
        if ASCEND_IS_AIC {
            for (uint32_t i = 0; i < UB_STAGES; ++i) {
                AscendC::CrossCoreWaitFlag<AIC_SYNC_AIV_MODE_4, PIPE_FIX>(AIV_SYNC_AIC_FLAG + i);
                AscendC::CrossCoreWaitFlag<AIC_SYNC_AIV_MODE_4, PIPE_FIX>(AIV_SYNC_AIC_FLAG + FLAG_ID_MAX + i);
            }
        }
    }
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

        BlockScheduler matmulBlockScheduler(params.problemShape,
            Catlass::MakeCoord(l1TileM, l1TileN), params.swizzleOffset, params.swizzleDirection);
        uint32_t coreLoops = matmulBlockScheduler.GetCoreLoops();

        BlockMmad blockMmadOp(params.l1TileShape, params.l0TileShape, resource);

        // Represent the full gm
        AscendC::GlobalTensor<ElementA> gmA;
        gmA.SetGlobalBuffer((__gm__ ElementA *)params.ptrA);
        AscendC::GlobalTensor<ElementB> gmB;
        gmB.SetGlobalBuffer((__gm__ ElementB *)params.ptrB);
        AscendC::GlobalTensor<ElementMxScaleA> gmMxScaleA;
        gmMxScaleA.SetGlobalBuffer((__gm__ ElementMxScaleA *)params.ptrMxScaleA);
        AscendC::GlobalTensor<ElementMxScaleB> gmMxScaleB;
        gmMxScaleB.SetGlobalBuffer((__gm__ ElementMxScaleB *)params.ptrMxScaleB);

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

        uint32_t ubListId = 0;

        for (uint32_t loopIdx = AscendC::GetBlockIdx(); loopIdx < coreLoops; loopIdx += AscendC::GetBlockNum()) {
            // Compute block location
            GemmCoord blockCoord = matmulBlockScheduler.GetBlockCoord(loopIdx);
            GemmCoord actualBlockShape = matmulBlockScheduler.GetActualBlockShape(blockCoord);

            uint32_t blockShapeM = actualBlockShape.m();
            uint32_t blockShapeN = actualBlockShape.n();
            uint32_t blockShapeK = actualBlockShape.k();

            // Make tiled views
            auto tensorBlockA = GetTile(
                tensorA, tla::MakeCoord(blockCoord.m() * l1TileM, blockCoord.k() * l1TileK),
                tla::MakeShape(blockShapeM, blockShapeK)
            );
            auto tensorBlockB = GetTile(
                tensorB, tla::MakeCoord(blockCoord.k() * l1TileK, blockCoord.n() * l1TileN),
                tla::MakeShape(blockShapeK, blockShapeN)
            );
            auto tensorBlockMxScaleA = GetTile(
                tensorMxScaleA,
                tla::MakeCoord(blockCoord.m() * l1TileM, blockCoord.k() * l1TileK / Catlass::MX_SCALE_GROUP_NUM),
                tla::MakeShape(blockShapeM, CeilDiv<Catlass::MX_SCALE_GROUP_NUM>(blockShapeK))
            );
            auto tensorBlockMxScaleB = GetTile(
                tensorMxScaleB,
                tla::MakeCoord(blockCoord.k() * l1TileK / Catlass::MX_SCALE_GROUP_NUM, blockCoord.n() * l1TileN),
                tla::MakeShape(CeilDiv<Catlass::MX_SCALE_GROUP_NUM>(blockShapeK), blockShapeN)
            );
            int64_t alignN = RoundUp(blockShapeN, static_cast<int64_t>(Catlass::BYTE_PER_BLK / sizeof(ElementC)));
            auto ubLayout = tla::MakeLayout<ElementC, LayoutTagC>(blockShapeM, alignN);
            auto localTensorC = tla::MakeTensor(ubTensorList_[ubListId], ubLayout, Catlass::Arch::PositionUB{});

            // Synchronize with aiv
            AscendC::CrossCoreWaitFlag<AIC_SYNC_AIV_MODE_4, PIPE_FIX>(AIV_SYNC_AIC_FLAG + (ubListId));
            if (enableDualDst) {
                AscendC::CrossCoreWaitFlag<AIC_SYNC_AIV_MODE_4, PIPE_FIX>(
                    AIV_SYNC_AIC_FLAG + (ubListId) + FLAG_ID_MAX);
            }
            // Compute block-scoped matrix multiply-add
            blockMmadOp(
                tensorBlockA, tensorBlockB, localTensorC, actualBlockShape, tensorBlockMxScaleA, tensorBlockMxScaleB
            );
            // Notify aiv
            AscendC::CrossCoreSetFlag<AIC_SYNC_AIV_MODE_4, PIPE_FIX>(AIC_SYNC_AIV_FLAG + (ubListId));
            if (enableDualDst) {
                AscendC::CrossCoreSetFlag<AIC_SYNC_AIV_MODE_4, PIPE_FIX>(
                    AIC_SYNC_AIV_FLAG + (ubListId) + FLAG_ID_MAX);
            }
            ubListId = (ubListId + 1 < UB_STAGES) ? (ubListId + 1) : 0;
        }

        if constexpr (BlockMmad::DispatchPolicy::ENABLE_L1_RESIDENT) {
            blockMmadOp.RestoreStatus();
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    template <>
    CATLASS_DEVICE
    void operator()<AscendC::AIV>(Params const &params, Catlass::Arch::Resource<ArchTag> &resource)
    {
        uint32_t l1TileM = params.l1TileShape.m();
        uint32_t l1TileN = params.l1TileShape.n();

        if (!enableDualDst && AscendC::GetSubBlockIdx() > 0) {
            return;
        }

        BlockEpilogue epilogueOp;
        BlockScheduler matmulBlockScheduler(params.problemShape,
            Catlass::MakeCoord(l1TileM, l1TileN), params.swizzleOffset, params.swizzleDirection);

        AscendC::GlobalTensor<ElementC> gmC;
        gmC.SetGlobalBuffer((__gm__ ElementC *)params.ptrC);

        auto tensorC = tla::MakeTensor(gmC, params.layoutC, Catlass::Arch::PositionGM{});

        uint32_t ubListId = 0;

        uint32_t coreLoops = matmulBlockScheduler.GetCoreLoops();
        for (uint32_t loopIdx = AscendC::GetBlockIdx() / 2; loopIdx < coreLoops; loopIdx += AscendC::GetBlockNum()) {
            // Compute block location
            GemmCoord blockCoord = matmulBlockScheduler.GetBlockCoord(loopIdx);
            GemmCoord actualBlockShape = matmulBlockScheduler.GetActualBlockShape(blockCoord);

            uint32_t blockM = actualBlockShape.m();
            uint32_t blockN = actualBlockShape.n();

            // Make tiled views
            auto tensorBlockC = GetTile(tensorC,
                            tla::MakeCoord(blockCoord.m() * l1TileM, blockCoord.n() * l1TileN),
                            tla::MakeShape(blockM, blockN));

            int64_t alignN = RoundUp(blockN, static_cast<int64_t>(Catlass::BYTE_PER_BLK / sizeof(ElementC)));
            auto ubLayout = tla::MakeLayout<ElementC, LayoutTagC>(blockM, alignN);
            auto localTensorC = tla::MakeTensor(ubTensorList_[ubListId], ubLayout, Catlass::Arch::PositionUB{});

            // Synchronize with aic
            AscendC::CrossCoreWaitFlag<AIC_SYNC_AIV_MODE_4, PIPE_MTE3>(AIC_SYNC_AIV_FLAG + (ubListId));
            // Calulate epilogue
            epilogueOp(tensorBlockC, localTensorC);
            // Notify aic
            AscendC::CrossCoreSetFlag<AIC_SYNC_AIV_MODE_4, PIPE_MTE3>(AIV_SYNC_AIC_FLAG + (ubListId));
            ubListId = (ubListId + 1 < UB_STAGES) ? (ubListId + 1) : 0;
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

private:
    AscendC::LocalTensor<ElementC> ubTensorList_[UB_STAGES];
    bool enableDualDst = (AscendC::IsSameType<ElementC, ElementAccumulator>::value);

    constexpr static uint16_t AIC_SYNC_AIV_MODE_4 = 4;
    constexpr static uint16_t AIV_SYNC_AIC_FLAG = 6;
    constexpr static uint16_t AIC_SYNC_AIV_FLAG = 8;
    constexpr static int16_t FLAG_ID_MAX = 16;
};

} // namespace Catlass::Gemm::Kernel

#endif // CATLASS_GEMM_KERNEL_DYNAMIC_COMMON_MX_MATMUL_TLA_HPP
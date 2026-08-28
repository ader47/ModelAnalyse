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

#ifndef BENCHMARK_CATLASS_GEMM_KERNEL_DYNAMIC_COMMON_MX_MATMUL_LOAD_BALANCE_TLA_HPP
#define BENCHMARK_CATLASS_GEMM_KERNEL_DYNAMIC_COMMON_MX_MATMUL_LOAD_BALANCE_TLA_HPP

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
class DynamicCommonMxMatmulLoadBalanceTla {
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
            uint32_t swizzleOffset_,
            uint32_t swizzleDirection_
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
    DynamicCommonMxMatmulLoadBalanceTla() {}

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE
    void operator()(Params const &params, Catlass::Arch::Resource<ArchTag> &resource);

    /// Executes one Matmul
    template <>
    CATLASS_DEVICE
    void operator()<AscendC::AIC>(Params const &params, Catlass::Arch::Resource<ArchTag> &resource) {
        uint32_t l1TileM = params.l1TileShape.m();
        uint32_t l1TileN = params.l1TileShape.n();
        uint32_t l1TileK = params.l1TileShape.k();

        BlockScheduler matmulBlockScheduler(params.problemShape,
            Catlass::MakeCoord(l1TileM, l1TileN), params.swizzleOffset, params.swizzleDirection, TILE_STEP);
        BlockMmad blockMmad(params.l1TileShape, params.l0TileShape, resource);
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

        uint32_t coreLoops = matmulBlockScheduler.GetCoreLoops();

        for (uint32_t loopIdx = AscendC::GetBlockIdx(); loopIdx < coreLoops; loopIdx += AscendC::GetBlockNum()) {
            // Compute block location
            GemmCoord blkElemCoord = matmulBlockScheduler.GetBlockCoordByElement(loopIdx);
            GemmCoord actualBlockShape = matmulBlockScheduler.GetActualBlockShape(loopIdx);

            // Make tiled views
            auto tensorBlockA = GetTile(tensorA,
                                        tla::MakeCoord(blkElemCoord.m(), blkElemCoord.k()),
                                        tla::MakeShape(actualBlockShape.m(), actualBlockShape.k()));
            auto tensorBlockB = GetTile(tensorB,
                                        tla::MakeCoord(blkElemCoord.k(), blkElemCoord.n()),
                                        tla::MakeShape(actualBlockShape.k(), actualBlockShape.n()));
            auto tensorBlockMxScaleA = GetTile(
                tensorMxScaleA,
                tla::MakeCoord(blkElemCoord.m(), blkElemCoord.k() / Catlass::MX_SCALE_GROUP_NUM),
                tla::MakeShape(actualBlockShape.m(), CeilDiv<Catlass::MX_SCALE_GROUP_NUM>(actualBlockShape.k()))
            );
            auto tensorBlockMxScaleB = GetTile(
                tensorMxScaleB,
                tla::MakeCoord(blkElemCoord.k() / Catlass::MX_SCALE_GROUP_NUM, blkElemCoord.n()),
                tla::MakeShape(CeilDiv<Catlass::MX_SCALE_GROUP_NUM>(actualBlockShape.k()), actualBlockShape.n())
            );
            auto tensorBlockC = GetTile(tensorC,
                                        tla::MakeCoord(blkElemCoord.m(), blkElemCoord.n()),
                                        tla::MakeShape(actualBlockShape.m(), actualBlockShape.n()));

            // Compute block-scoped matrix multiply-add
            blockMmad(
                tensorBlockA, tensorBlockB, tensorBlockC, actualBlockShape, tensorBlockMxScaleA, tensorBlockMxScaleB
            );
        }

        if constexpr (BlockMmad::DispatchPolicy::ENABLE_L1_RESIDENT) {
            blockMmad.RestoreStatus();
        }

        if constexpr (BlockMmad::DispatchPolicy::ASYNC) {
            blockMmad.template SynchronizeBlock<decltype(tensorC)>();
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    template <>
    CATLASS_DEVICE
    void operator()<AscendC::AIV>(Params const &params, Catlass::Arch::Resource<ArchTag> &resource) {}
private:
    static constexpr uint32_t TILE_STEP = Catlass::BYTE_PER_C0 / sizeof(ElementA);
};

} // namespace Catlass::Gemm::Kernel

#endif // BENCHMARK_CATLASS_GEMM_KERNEL_DYNAMIC_COMMON_MX_MATMUL_LOAD_BALANCE_TLA_HPP
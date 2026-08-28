/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BENCHMARK_MULTI_CORE_SPLITK_MX_MATMUL_KERNEL_H
#define BENCHMARK_MULTI_CORE_SPLITK_MX_MATMUL_KERNEL_H

#include "kernel_utils.h"
#include "tiling_params.h"
#include "acl/acl.h"

#include "catlass/arch/arch.hpp"
#include "catlass/catlass.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"
#include "catlass/status.hpp"
#include "tla/layout.hpp"

#include "benchmark/gemm/kernel/dynamic_multi_core_splitk_mx_matmul_tla.hpp"
#include "benchmark/gemm/block/block_swizzle.hpp"
#include "benchmark/gemm/block/block_mmad.hpp"

template <class ArchTag, class ElementA, class LayoutA, class ElementB, class LayoutB,
    class ElementC, class LayoutC>
[[bisheng::core_ratio(1, 2)]] CATLASS_GLOBAL void MultiCoreSplitkMxMatmulKernel(
    __gm__ uint8_t *__restrict__ gmScaleA, __gm__ uint8_t *__restrict__ gmA,
    __gm__ uint8_t *__restrict__ gmScaleB, __gm__ uint8_t *__restrict__ gmB,
    __gm__ uint8_t *__restrict__ gmC, __gm__ uint8_t *__restrict__ gmW,
    __gm__ uint8_t *__restrict__ tilingData)
{
    Catlass::Arch::Resource<ArchTag> resource;

    // This kernel only needs to read TILING_PARAMS_BYTES bytes of data.
    constexpr uint32_t TILING_PARAMS_BYTES = 56;
    uint8_t tilingParams[TILING_PARAMS_BYTES];
    ReadTilingParams(tilingParams, tilingData, TILING_PARAMS_BYTES);

    // The byte size of the TilingParams structure may exceed TILING_PARAMS_BYTES.
    // Please avoid using pointers to access data beyond TILING_PARAMS_BYTES !!!
    TilingParams* tiling = (TilingParams*)(tilingParams);

    int64_t strideA = static_cast<int64_t>(tiling->strideA);
    int64_t strideB = static_cast<int64_t>(tiling->strideB);
    int64_t strideC = static_cast<int64_t>(tiling->strideC);
    uint32_t m = tiling->m;
    uint32_t n = tiling->n;
    uint32_t k = tiling->k;

    uint32_t m1 = static_cast<uint32_t>(tiling->m1);
    uint32_t n1 = static_cast<uint32_t>(tiling->n1);
    uint32_t k1 = static_cast<uint32_t>(tiling->k1);

    uint32_t m0 = static_cast<uint32_t>(tiling->m0);
    uint32_t n0 = static_cast<uint32_t>(tiling->n0);
    uint32_t k0 = static_cast<uint32_t>(tiling->k0);

    uint32_t swizzleOffset = static_cast<uint32_t>(tiling->swizzleOffset);
    uint32_t swizzleDirection = static_cast<uint32_t>(tiling->swizzleDirection);

    uint32_t splitkFactor = static_cast<uint32_t>(tiling->splitkFactor);

    using ElementMxScale = float8_e8m0_t;

    Catlass::GemmCoord problemShape(m, n, k);
    Catlass::GemmCoord l1TileShape(m1, n1, k1);
    Catlass::GemmCoord l0TileShape(m0, n0, k0);
    auto layoutA = tla::MakeLayout<ElementA, LayoutA>(m, k);
    auto layoutB = tla::MakeLayout<ElementB, LayoutB>(k, n);
    auto layoutC = tla::MakeLayout<ElementC, LayoutC>(m, n);

    uint32_t mxScaleK = CeilDiv<Catlass::MX_SCALE_GROUP_NUM>(k);

    using LayoutTagScaleA = typename GetScaleLayout<LayoutA>::ScaleLayout;
    using LayoutTagScaleB = typename GetScaleLayout<LayoutB>::ScaleLayout;
    auto layoutMxScaleA = tla::MakeMxScaleLayout<ElementMxScale, LayoutTagScaleA, false>(m, mxScaleK);
    auto layoutMxScaleB = tla::MakeMxScaleLayout<ElementMxScale, LayoutTagScaleB, true>(mxScaleK, n);

    constexpr bool enableUnitFlag = true;
    using DispatchPolicy = Benchmark::Gemm::DynamicMmadCommonMx<ArchTag, enableUnitFlag>;

    using TileCopy = Catlass::Gemm::Tile::PackedMxTileCopyTla<
        ArchTag, ElementA, LayoutA, ElementB, LayoutB, ElementMxScale, decltype(layoutMxScaleA), ElementMxScale,
        decltype(layoutMxScaleB), ElementC, LayoutC, void>;

    using BlockMmad = Benchmark::Gemm::Block::BlockMmadTla<
        DispatchPolicy, void, void, ElementA, ElementB, ElementC, void, TileCopy>;
    using BlockEpilogue = void;

    using BlockScheduler = typename Benchmark::Gemm::Block::DynamicSplitkGemmIdentityBlockSwizzle;
    // kernel level
    using MatmulKernel = Benchmark::Gemm::Kernel::DynamicMultiCoreSplitkMxMatmulTla<
        BlockMmad, BlockEpilogue, BlockScheduler>;
    typename MatmulKernel::Params params{
        problemShape, l1TileShape, l0TileShape,
        gmScaleA, layoutMxScaleA, gmA, layoutA,
        gmScaleB, layoutMxScaleB, gmB, layoutB,
        gmC, layoutC, gmW, splitkFactor, swizzleOffset, swizzleDirection
    };
    // call a kernel
    MatmulKernel matmul;
    matmul(params, resource);
}

template <class ArchTag, class ElementA, class LayoutA, class ElementB, class LayoutB,
    class ElementC, class LayoutC>
void LaunchMultiCoreSplitkMxMatmulKernel(aclrtStream &stream, uint8_t* dScaleA, uint8_t *dA,
    uint8_t* dScaleB, uint8_t *dB, uint8_t *dC, uint8_t* dW, uint8_t *dTilingParams, TilingParams &tilingParams)
{
    MultiCoreSplitkMxMatmulKernel<ArchTag, ElementA, LayoutA, ElementB, LayoutB, ElementC, LayoutC>
        <<<tilingParams.blockDim, nullptr, stream>>>(dScaleA, dA, dScaleB, dB, dC, dW, dTilingParams);
}

template <class ArchTag, class ElementA, class LayoutA, class ElementB, class LayoutB,
    class ElementC, class LayoutC>
size_t MultiCoreSplitkMxMatmulKernelGetWorkspaceSize(TilingParams &tilingParams)
{
    using ElementAccumulator =
        typename Catlass::Gemm::helper::ElementAccumulatorSelector<ElementA, ElementB>::ElementAccumulator;
    size_t minSpaceSize = 10 * 1024 * 1024; // 2M
    size_t workspaceSize =
        static_cast<size_t>(tilingParams.m) * tilingParams.n * tilingParams.splitkFactor * sizeof(ElementAccumulator);
    return (minSpaceSize > workspaceSize) ? minSpaceSize : workspaceSize;
}
#endif  // BENCHMARK_MULTI_CORE_SPLITK_MX_MATMUL_KERNEL_H

/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BENCHMARK_GEMM_BLOCK_BLOCK_MMAD_HPP
#define BENCHMARK_GEMM_BLOCK_BLOCK_MMAD_HPP

#include "catlass/catlass.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "catlass/gemm/tile/tile_mmad.hpp"

namespace Benchmark::Gemm::Block {

template <
    class DispatchPolicy,
    class L1TileShape,
    class L0TileShape,
    class ElementA,
    class ElementB,
    class ElementC,
    class ElementBias = void,
    class TileCopy = Catlass::Gemm::Tile::PackedTileCopyTla<typename DispatchPolicy::ArchTag, ElementA,
        Catlass::layout::RowMajor, ElementB, Catlass::layout::RowMajor, ElementC, Catlass::layout::RowMajor,
        ElementBias>,
    class TileMmad =
        Catlass::Gemm::Tile::TileMmadTla<typename DispatchPolicy::ArchTag, ElementA, typename TileCopy::LayoutTagL1A>
>
struct BlockMmadTla {
    static_assert(DEPENDENT_FALSE<DispatchPolicy>, "BlockMmadTla is not implemented for this DispatchPolicy");
};

} // namespace Benchmark::Gemm::Block

#include "benchmark/gemm/block/block_mmad_dynamic_common_tla.hpp"
#include "benchmark/gemm/block/block_mmad_dynamic_common_mx_tla.hpp"

#endif // BENCHMARK_GEMM_BLOCK_BLOCK_MMAD_HPP

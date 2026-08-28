/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2026. All rights reserved.
 * Copyright (c) Hisilicon Technologies Co., Ltd. 2025-2026. All rights reserved.
 * Create Date : 2025
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef BENCHMARK_EPILOGUE_BLOCK_EPILOGUE_FIXPIPE_HPP
#define BENCHMARK_EPILOGUE_BLOCK_EPILOGUE_FIXPIPE_HPP

#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/matrix_coord.hpp"
#include "catlass/epilogue/tile/tile_copy.hpp"
#include "catlass/gemm/helper.hpp"
#include "benchmark/epilogue/dispatch_policy.hpp"

namespace Benchmark::Epilogue::Block {
template <
    class ElementOut_,
    class ElementIn_,
    bool SPLIT_M_
>
class BlockEpilogue<
    Benchmark::Epilogue::BlockEpilogueFixpipe<SPLIT_M_>,
    ElementOut_,
    ElementIn_
> {
public:

    using DispatchPolicy = Benchmark::Epilogue::BlockEpilogueFixpipe<SPLIT_M_>;
    using ArchTag = typename DispatchPolicy::ArchTag;
    using ElementOut = ElementOut_;
    using ElementIn = ElementIn_;

    static constexpr bool SPLIT_M = DispatchPolicy::SPLIT_M;

    CATLASS_DEVICE
    BlockEpilogue() = default;

    template <class TensorOut, class TensorIn>
    CATLASS_DEVICE
    void operator()(TensorOut& tensorOut, TensorIn& tensorIn)
    {
        if (!SPLIT_M && AscendC::GetSubBlockIdx() > 0) {
            return;
        }

        int64_t blockShapeM = tla::get<0>(tensorOut.shape());
        int64_t blockShapeN = tla::get<1>(tensorOut.shape());
        int64_t halfBlockShapeM = CeilDiv(blockShapeM, AscendC::GetTaskRation());
        if (SPLIT_M) {
            blockShapeM = (static_cast<uint64_t>(blockShapeM) & 1UL) > 0UL ?
            (halfBlockShapeM - AscendC::GetSubBlockIdx()) : halfBlockShapeM;
        }

        // real copy data size
        int64_t inputSize = blockShapeM * blockShapeN;
        if (inputSize <= 0) {
            return;
        }

        auto tensorTileOut = GetTile(
            tensorOut,
            tla::MakeCoord(halfBlockShapeM * (AscendC::GetSubBlockIdx() & 0x1), 0),
            tla::MakeShape(blockShapeM, blockShapeN)
        );

        using CopyUbToGm = Catlass::Epilogue::Tile::CopyUb2GmTla<ArchTag, TensorIn, decltype(tensorTileOut)>;
        CopyUbToGm copyUbToGm;
        copyUbToGm(tensorTileOut, tensorIn);
    }
};

} // namespace Benchmark::Epilogue::Block

#endif // BENCHMARK_EPILOGUE_BLOCK_EPILOGUE_FIXPIPE_HPP

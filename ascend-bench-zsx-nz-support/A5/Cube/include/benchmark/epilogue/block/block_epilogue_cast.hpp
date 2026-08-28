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

#ifndef CATLASS_EPILOGUE_BLOCK_EPILOGUE_FIXPIPE_HPP
#define CATLASS_EPILOGUE_BLOCK_EPILOGUE_FIXPIPE_HPP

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
    class layoutTagC_
>
class BlockEpilogue<
    Benchmark::Epilogue::BlockEpilogueCast,
    ElementOut_,
    ElementIn_,
    layoutTagC_
> {
public:
    using DispatchPolicy = Benchmark::Epilogue::BlockEpilogueCast;
    using ArchTag = typename DispatchPolicy::ArchTag;
    using ElementOut = ElementOut_;
    using ElementIn = ElementIn_;
    using LayoutTagC = layoutTagC_;

    CATLASS_DEVICE
    BlockEpilogue(Catlass::Arch::Resource<ArchTag> &resource) {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(eventId);
        ubCastInTensor = resource.ubBuf.template GetBufferByByte<ElementIn>(0);
        ubCastOutTensor = resource.ubBuf.template GetBufferByByte<ElementOut>(0);
    };

    CATLASS_DEVICE
    ~BlockEpilogue() {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(eventId);
    }

    template <class TensorOut, class TensorIn>
    CATLASS_DEVICE
    void operator()(TensorOut& tensorOut, TensorIn& tensorIn)
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(eventId);
        uint32_t shapeM = tla::get<0>(tensorIn.shape());
        uint32_t shapeN = tla::get<1>(tensorIn.shape());

        uint32_t alignN = RoundUp(shapeN, static_cast<uint32_t>(Catlass::BYTE_PER_BLK / sizeof(ElementOut)));
        uint32_t dataNum = shapeM * alignN;

        auto layoutCastIn = tla::MakeLayout(tla::MakeShape(shapeM, shapeN), tla::MakeStride(alignN, tla::Int<1>{}));
        auto tensorCastIn = tla::MakeTensor(ubCastInTensor, layoutCastIn, Catlass::Arch::PositionUB{});

        auto layoutCastOut = tla::MakeLayout(tla::MakeShape(shapeM, shapeN), tla::MakeStride(alignN, tla::Int<1>{}));
        auto tensorCastOut = tla::MakeTensor(ubCastOutTensor, layoutCastOut, Catlass::Arch::PositionUB{});

        using CopyGmToUb = Catlass::Epilogue::Tile::CopyGm2UbTla<ArchTag, TensorIn, decltype(tensorCastIn)>;
        CopyGmToUb copyGmToUb;
        copyGmToUb(tensorCastIn, tensorIn);

        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eventId);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eventId);

        AscendC::Cast(tensorCastOut.data(), tensorCastIn.data(), AscendC::RoundMode::CAST_NONE, dataNum);

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(eventId);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(eventId);

        using CopyUbToGm = Catlass::Epilogue::Tile::CopyUb2GmTla<ArchTag, decltype(tensorCastOut), TensorOut>;
        CopyUbToGm copyUbToGm;
        copyUbToGm(tensorOut, tensorCastOut);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(eventId);
    }
private:
        AscendC::LocalTensor<ElementIn> ubCastInTensor;
        AscendC::LocalTensor<ElementOut> ubCastOutTensor;
        uint32_t eventId = 0;

};


} // namespace Benchmark::Epilogue::Block

#endif // BENCHMARK_EPILOGUE_BLOCK_EPILOGUE_CAST_HPP

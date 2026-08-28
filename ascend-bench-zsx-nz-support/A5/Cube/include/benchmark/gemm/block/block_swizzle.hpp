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

#ifndef BENCHMARKGEMMBLOCKBLOCKSWIZZLEHPP
#define BENCHMARKGEMMBLOCKBLOCKSWIZZLEHPP

#include "catlass/catlass.hpp"
#include "catlass/detail/alignment.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/matrix_coord.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"

namespace Benchmark::Gemm::Block {

struct DynamicGemmIdentityBlockSwizzle : public Catlass::Gemm::Block::GemmIdentityBlockSwizzle<> {
    uint32_t swizzleOffset{1};
    uint32_t swizzleDirection{0};

    CATLASS_DEVICE
    DynamicGemmIdentityBlockSwizzle(Catlass::GemmCoord const &problemShape, Catlass::MatrixCoord const &tileMN,
        uint32_t swizzleOffset, uint32_t swizzleDirection)
        : swizzleOffset(swizzleOffset), swizzleDirection(swizzleDirection),
        GemmIdentityBlockSwizzle<>(problemShape, tileMN) {}

    CATLASS_DEVICE
    DynamicGemmIdentityBlockSwizzle(Catlass::GemmCoord const &problemShape, Catlass::MatrixCoord const &tileMN)
    : GemmIdentityBlockSwizzle<>(problemShape, tileMN) {}

    CATLASS_DEVICE
    DynamicGemmIdentityBlockSwizzle() {}

    CATLASS_DEVICE
    void SetSwizzleParams(uint32_t swizzleOffset, uint32_t swizzleDirection)
    {
        swizzleOffset = swizzleOffset;
        swizzleDirection = swizzleDirection;
    }

    CATLASS_DEVICE
    Catlass::GemmCoord GetBlockCoord(uint32_t taskIdx)
    {
        uint32_t innerIdx = taskIdx % GetCoreLoops();
        if (swizzleDirection == 0) { // Zn
            uint32_t tileBlockLoop = CeilDiv(loopsMN.row(), swizzleOffset);
            uint32_t tileBlockIdx = innerIdx / (swizzleOffset * loopsMN.column());
            uint32_t inTileBlockIdx = innerIdx % (swizzleOffset * loopsMN.column());

            uint32_t nRow = swizzleOffset;
            if (tileBlockIdx == tileBlockLoop - 1) {
                nRow = loopsMN.row() - swizzleOffset * tileBlockIdx;
            }
            uint32_t mIdx = tileBlockIdx * swizzleOffset + inTileBlockIdx % nRow;
            uint32_t nIdx = inTileBlockIdx / nRow;
            if (tileBlockIdx % 2 == 1) {
                nIdx = loopsMN.column() - nIdx - 1;
            }
            return Catlass::GemmCoord{mIdx, nIdx, 0};
        } else { // Nz
            uint32_t tileBlockLoop = CeilDiv(loopsMN.column(), swizzleOffset);
            uint32_t tileBlockIdx = innerIdx / (swizzleOffset * loopsMN.row());
            uint32_t inTileBlockIdx = innerIdx % (swizzleOffset * loopsMN.row());

            uint32_t nCol = swizzleOffset;
            if (tileBlockIdx == tileBlockLoop - 1) {
                nCol = loopsMN.column() - swizzleOffset * tileBlockIdx;
            }
            uint32_t mIdx = inTileBlockIdx / nCol;
            uint32_t nIdx = tileBlockIdx * swizzleOffset + inTileBlockIdx % nCol;
            if (tileBlockIdx % 2 == 1) {
                mIdx = loopsMN.row() - mIdx - 1;
            }
            return Catlass::GemmCoord{mIdx, nIdx, 0};
        }
    }
};

struct DynamicSplitkGemmIdentityBlockSwizzle : public Catlass::Gemm::Block::SplitkGemmIdentityBlockSwizzle<> {
    uint32_t swizzleOffset{1};
    uint32_t swizzleDirection{0};

    CATLASS_DEVICE
    DynamicSplitkGemmIdentityBlockSwizzle(Catlass::GemmCoord const &problemShape, Catlass::GemmCoord const &tileMNK,
        uint32_t splitkFactor, uint32_t swizzleOffset, uint32_t swizzleDirection)
        : swizzleOffset(swizzleOffset), swizzleDirection(swizzleDirection),
        SplitkGemmIdentityBlockSwizzle<>(problemShape, tileMNK, splitkFactor) {}

    CATLASS_DEVICE
    DynamicSplitkGemmIdentityBlockSwizzle(Catlass::GemmCoord const &problemShape, Catlass::GemmCoord const &tileMNK,
        uint32_t splitkFactor) : SplitkGemmIdentityBlockSwizzle<>(problemShape, tileMNK, splitkFactor) {}

    CATLASS_DEVICE
    DynamicSplitkGemmIdentityBlockSwizzle() {}

    CATLASS_DEVICE
    void SetSwizzleParams(uint32_t swizzleOffset, uint32_t swizzleDirection)
    {
        swizzleOffset = swizzleOffset;
        swizzleDirection = swizzleDirection;
    }

    CATLASS_DEVICE
    Catlass::GemmCoord GetBlockCoord(uint32_t taskIdx)
    {
        uint32_t splitkSliceIdx = GetSplitkSliceIdx(taskIdx);
        uint32_t kIdx = GetKIdxBySplitkSliceIdx(splitkSliceIdx);

        uint32_t innerIdx = taskIdx % (loopsMNK.m() * loopsMNK.n());
        if (swizzleDirection == 0) { // Zn
            uint32_t tileBlockLoop = CeilDiv(loopsMNK.m(), swizzleOffset);
            uint32_t tileBlockIdx = innerIdx / (swizzleOffset * loopsMNK.n());
            uint32_t inTileBlockIdx = innerIdx % (swizzleOffset * loopsMNK.n());

            uint32_t nRow = swizzleOffset;
            if (tileBlockIdx == tileBlockLoop - 1) {
                nRow = loopsMNK.m() - swizzleOffset * tileBlockIdx;
            }
            uint32_t mIdx = tileBlockIdx * swizzleOffset + inTileBlockIdx % nRow;
            uint32_t nIdx = inTileBlockIdx / nRow;
            if (tileBlockIdx % 2 == 1) {
                nIdx = loopsMNK.n() - nIdx - 1;
            }
            return Catlass::GemmCoord{mIdx, nIdx, kIdx};
        } else { // Nz
            uint32_t tileBlockLoop = CeilDiv(loopsMNK.n(), swizzleOffset);
            uint32_t tileBlockIdx = innerIdx / (swizzleOffset * loopsMNK.m());
            uint32_t inTileBlockIdx = innerIdx % (swizzleOffset * loopsMNK.m());

            uint32_t nCol = swizzleOffset;
            if (tileBlockIdx == tileBlockLoop - 1) {
                nCol = loopsMNK.n() - swizzleOffset * tileBlockIdx;
            }
            uint32_t mIdx = inTileBlockIdx / nCol;
            uint32_t nIdx = tileBlockIdx * swizzleOffset + inTileBlockIdx % nCol;
            if (tileBlockIdx % 2 == 1) {
                mIdx = loopsMNK.m() - mIdx - 1;
            }
            return Catlass::GemmCoord{mIdx, nIdx, kIdx};
        }
    }
};

template <uint32_t MIN_SPLIT_K_SHPAE = 10240, bool IsSplitK = false>
struct BlockSchedulerEdgeLoadBalance : public Catlass::Gemm::Block::GemmIdentityBlockSwizzle<> {
    uint32_t coreNum{0};
    uint32_t tileNum{0};

    uint32_t mIdx{0};
    uint32_t nIdx{0};

    uint32_t mFullBlock{0};
    uint32_t nFullBlock{0};
    uint32_t mTileNum{0};
    uint32_t nTileNum{0};

    uint32_t tileStep{0};

    uint32_t splitTileM{0};
    uint32_t splitTileN{0};

    uint32_t mSplitNum{1};
    uint32_t nSplitNum{1};
    uint32_t splitNumPerTailBlock{1};

    uint32_t swizzleOffset{1};
    uint32_t swizzleDirection{0};

    uint32_t kFullShape{0};
    uint32_t splitkFactor{1};

    bool splitEnable = false;

    Catlass::GemmCoord eleCoord;
    Catlass::GemmCoord blockShape;

    CATLASS_DEVICE
    BlockSchedulerEdgeLoadBalance(Catlass::GemmCoord const &problemShape, Catlass::MatrixCoord const &tileMN,
        uint32_t swizzleOffset, uint32_t swizzleDirection, uint32_t tileStep)
        : coreNum(AscendC::GetBlockNum()),
        swizzleOffset(swizzleOffset), swizzleDirection(swizzleDirection), tileStep(tileStep),
        mTileNum(tileMN.row()), nTileNum(tileMN.column()),
        GemmIdentityBlockSwizzle<>(problemShape, tileMN)
        {
            tileNum = loopsMN.row() * loopsMN.column();
            UpdateBalanceTile(tileStep);
            if (GetTailTileNum() > 0 && GetTailTileNum() <= coreNum / MAX_TAIL_TILE_CORE_RATIO) {
                splitEnable = true;
                UpdateTailTile();
            }
            uint32_t kShape = problemShape.k();
            splitkFactor = kShape <= MIN_SPLIT_K_SHPAE || !IsSplitK ? 1 : kShape / MIN_SPLIT_K_SHPAE;
        }

    CATLASS_DEVICE
    BlockSchedulerEdgeLoadBalance(Catlass::GemmCoord const &problemShape, Catlass::MatrixCoord const &tileMN,
        uint32_t tileStep)
        : coreNum(AscendC::GetBlockNum()), mTileNum(tileMN.row()), nTileNum(tileMN.column()), tileStep(tileStep),
        GemmIdentityBlockSwizzle<>(problemShape, tileMN)
        {
            tileNum = loopsMN.row() * loopsMN.column();
            bool splitEnable = false;
            UpdateBalanceTile(tileStep);
            if (GetTailTileNum() > 0 && GetTailTileNum() <= coreNum / MAX_TAIL_TILE_CORE_RATIO) {
                splitEnable = true;
                UpdateTailTile();
            }
            uint32_t kShape = problemShape.k();
            splitkFactor = kShape <= MIN_SPLIT_K_SHPAE || !IsSplitK ? 1 : kShape / MIN_SPLIT_K_SHPAE;
        }

    CATLASS_DEVICE
    BlockSchedulerEdgeLoadBalance() {}

    CATLASS_DEVICE
    void UpdateBalanceTile(uint32_t tileStep)
    {
        uint32_t mTileNumNew = tileMN.row() - tileStep;
        uint32_t nTileNumNew = tileMN.column() - tileStep;

        if (problemShape.m() % tileMN.row() > 0 && problemShape.m() > loopsMN.row() * mTileNumNew) {
            mTileNum = mTileNumNew;
            mFullBlock = CeilDiv(problemShape.m() - loopsMN.row() * mTileNum, tileStep);
        }

        if (problemShape.n() % tileMN.column() > 0 && problemShape.n() > loopsMN.column() * nTileNumNew) {
            nTileNum = nTileNumNew;
            nFullBlock = CeilDiv(problemShape.n() - loopsMN.column() * nTileNum, tileStep);
        }
    }

    CATLASS_DEVICE
    void UpdateTailTile()
    {
        uint32_t tailTileNum = (tileNum - 1) % coreNum + 1;
        uint32_t remainTile = coreNum / tailTileNum;
        if (remainTile <= 1) {
            return;
        }

        uint32_t mTile = AscendC::Std::min(mTileNum, remainTile);
        uint32_t nTile = AscendC::Std::min(nTileNum, remainTile);

        while (mTile * nTile > remainTile) {
            if (mTile >= nTile) {
                --mTile;
            } else {
                --nTile;
            }
        }

        mSplitNum = mTile;
        nSplitNum = nTile;
        splitNumPerTailBlock = mSplitNum * nSplitNum;
    }

    CATLASS_DEVICE
    Catlass::GemmCoord GetActualBlockShape(uint32_t taskIdx)
    {
        if (IsSplit(taskIdx)) {
            uint32_t innerIdx = taskIdx % GetCoreLoops();
            uint32_t coreIdx = innerIdx % coreNum;
            return GetSplitShape(coreIdx);
        } else {
            return blockShape;
        }
    }

    CATLASS_DEVICE
    Catlass::GemmCoord GetBlockShape(uint32_t kSliceIdx = 0)
    {
        uint32_t mActual{0};
        uint32_t nActual{0};

        if (mIdx == loopsMN.row() - 1) {
            mActual = problemShape.m() - eleCoord.m();
        } else {
            mActual = (mIdx >= mFullBlock) ? mTileNum : tileMN.row();
        }

        if (nIdx == loopsMN.column() - 1) {
            nActual = problemShape.n() - eleCoord.n();
        } else {
            nActual = (nIdx >= nFullBlock) ? nTileNum : tileMN.column();
        }

        uint32_t kActual = (kSliceIdx == splitkFactor - 1) ?
            (problemShape.k() - kFullShape * (splitkFactor - 1)) : kFullShape;

        return Catlass::GemmCoord{mActual, nActual, kActual};
    }

    CATLASS_DEVICE
    Catlass::GemmCoord GetSplitShape(uint32_t coreIdx)
    {
        uint32_t splitBlkIdx = coreIdx % splitNumPerTailBlock;

        uint32_t splitTileMShape = splitBlkIdx / nSplitNum == mSplitNum - 1 ?
                            blockShape.m() - (mSplitNum - 1) * splitTileM : splitTileM;
        uint32_t splitTileNShape = splitBlkIdx % nSplitNum == nSplitNum - 1 ?
                            blockShape.n() - (nSplitNum - 1) * splitTileN : splitTileN;

        return Catlass::GemmCoord{splitTileMShape, splitTileNShape, blockShape.k()};
    }

    CATLASS_DEVICE
    Catlass::GemmCoord GetBlockCoordByElement(uint32_t taskIdx)
    {
        GetBlockCoord(taskIdx);

        eleCoord = GetElementCoord();
        blockShape = GetBlockShape();

        if (IsSplit(taskIdx)) {
            uint32_t innerIdx = taskIdx % GetCoreLoops();
            uint32_t coreIdx = innerIdx % coreNum;
            return GetSplitCoord(coreIdx, tileStep);
        } else {
            return eleCoord;
        }
    }

    CATLASS_DEVICE
    Catlass::GemmCoord GetBlockCoordByElement(uint32_t taskIdx, uint32_t kSliceIdx)
    {
        GetBlockCoord(taskIdx);

        eleCoord = GetElementCoord(kSliceIdx);
        blockShape = GetBlockShape(kSliceIdx);

        if (IsSplit(taskIdx)) {
            uint32_t innerIdx = taskIdx % GetCoreLoops();
            uint32_t coreIdx = innerIdx % coreNum;
            return GetSplitCoord(coreIdx, tileStep);
        } else {
            return eleCoord;
        }
    }

    CATLASS_DEVICE
    Catlass::GemmCoord GetElementCoord(uint32_t kSliceIdx = 0)
    {
        uint32_t mCoord = 0;
        uint32_t nCoord = 0;

        if (mIdx < mFullBlock) {
            mCoord = mIdx * tileMN.row();
        } else if (mIdx >= mFullBlock) {
            mCoord = mFullBlock * tileMN.row() + (mIdx - mFullBlock) * mTileNum;
        }

        if (nIdx < nFullBlock) {
            nCoord = nIdx * tileMN.column();
        } else if (nIdx >= nFullBlock) {
            nCoord = nFullBlock * tileMN.column() + (nIdx - nFullBlock) * nTileNum;
        }

        kFullShape = CeilDiv(problemShape.k(), splitkFactor);
        uint32_t kCoord = kSliceIdx * kFullShape;

        return Catlass::GemmCoord{mCoord, nCoord, kCoord};
    }

    CATLASS_DEVICE
    Catlass::GemmCoord GetSplitCoord(uint32_t coreIdx, uint32_t tileStep)
    {
        // 对于要被切分的块，需要获取到该子块的序号
        uint32_t splitBlkIdx = coreIdx % splitNumPerTailBlock;

        // 按n方向索引获取子块在block内部coord
        uint32_t splitTileMIdx = splitBlkIdx / nSplitNum;
        uint32_t splitTileNIdx = splitBlkIdx % nSplitNum;

        splitTileM = (CeilDiv(blockShape.m(), mSplitNum) / tileStep) * tileStep;
        splitTileN = (CeilDiv(blockShape.n(), nSplitNum) / tileStep) * tileStep;

        uint32_t mOffset = splitTileMIdx * splitTileM;
        uint32_t nOffset = splitTileNIdx * splitTileN;

        return Catlass::GemmCoord{eleCoord.m() + mOffset, eleCoord.n() + nOffset, eleCoord.k()};
    }

    CATLASS_DEVICE
    void GetBlockCoord(uint32_t taskIdx)
    {
        uint32_t innerIdx = taskIdx % GetCoreLoops();
        if (IsSplit(taskIdx)) {
            // 对于需要切分的情况，例如splitNumPerTailBlock = 4，innerIdx在4次内需要保持不变，swizzle指向同一块
            uint32_t coreIdx = innerIdx % coreNum;
            innerIdx -= (splitNumPerTailBlock - 1) * (coreIdx / splitNumPerTailBlock) + coreIdx % splitNumPerTailBlock;
        }

        if (swizzleDirection == 0) { // Zn
            uint32_t tileBlockLoop = CeilDiv(loopsMN.row(), swizzleOffset);
            uint32_t tileBlockIdx = innerIdx / (swizzleOffset * loopsMN.column());
            uint32_t inTileBlockIdx = innerIdx % (swizzleOffset * loopsMN.column());

            uint32_t nRow = swizzleOffset;
            if (tileBlockIdx == tileBlockLoop - 1) {
                nRow = loopsMN.row() - swizzleOffset * tileBlockIdx;
            }
            mIdx = tileBlockIdx * swizzleOffset + inTileBlockIdx % nRow;
            nIdx = inTileBlockIdx / nRow;
            if (tileBlockIdx % 2 == 1) {
                nIdx = loopsMN.column() - nIdx - 1;
            }
        } else { // Nz
            uint32_t tileBlockLoop = CeilDiv(loopsMN.column(), swizzleOffset);
            uint32_t tileBlockIdx = innerIdx / (swizzleOffset * loopsMN.row());
            uint32_t inTileBlockIdx = innerIdx % (swizzleOffset * loopsMN.row());

            uint32_t nCol = swizzleOffset;
            if (tileBlockIdx == tileBlockLoop - 1) {
                nCol = loopsMN.column() - swizzleOffset * tileBlockIdx;
            }
            mIdx = inTileBlockIdx / nCol;
            nIdx = tileBlockIdx * swizzleOffset + inTileBlockIdx % nCol;
            if (tileBlockIdx % 2 == 1) {
                mIdx = loopsMN.row() - mIdx - 1;
            }
        }
    }

    CATLASS_DEVICE
    uint32_t GetCoreLoops() const
    {
        return (tileNum / coreNum) * coreNum + GetSplitTileNum();
    }

    CATLASS_DEVICE
    uint32_t GetTailTileNum() const
    {
        return tileNum % coreNum;
    }

    CATLASS_DEVICE
    uint32_t GetSplitTileNum() const
    {
        return (tileNum % coreNum) * splitNumPerTailBlock;
    }

    CATLASS_DEVICE
    uint32_t GetSplitkFactor() const
    {
        return splitkFactor;
    }

    CATLASS_DEVICE
    bool IsSplit(uint32_t loopIdx) const
    {
        return (loopIdx + GetSplitTileNum() >= GetCoreLoops()) && splitEnable;
    }
private:
    constexpr static uint32_t MAX_TAIL_TILE_CORE_RATIO = 2;
};

/// Block swizzling function for TailSplitk Gemms
template <uint32_t SwizzleOffset = 1, uint32_t SwizzleDirection = 0>
struct TailSplitkGemmIdentityBlockSwizzle {
    /// Data members

    Catlass::GemmCoord problemShape;
    Catlass::GemmCoord tileShape;
    Catlass::GemmCoord loopsMNK;
    uint32_t coreNum{1};
    uint32_t normalBlockNum{1};
    uint32_t tailBlockNum{0};
    uint32_t splitkFactor{1};  // splite k dim into virtual cores
    uint32_t splitkSliceLen{0};

    /// Methods

    CATLASS_DEVICE
    TailSplitkGemmIdentityBlockSwizzle() {}

    CATLASS_DEVICE
    TailSplitkGemmIdentityBlockSwizzle(
        Catlass::GemmCoord const &problemShape_, Catlass::GemmCoord const &tileShape_, uint32_t coreNum_)
        : problemShape(problemShape_), tileShape(tileShape_), coreNum(coreNum_)
    {
        loopsMNK = CeilDiv(problemShape, tileShape);
        tailBlockNum = loopsMNK.m() * loopsMNK.n() % coreNum;
        normalBlockNum = loopsMNK.m() * loopsMNK.n() - tailBlockNum;
        if (tailBlockNum > 0) {
            splitkFactor = coreNum / tailBlockNum;
        }
        if (loopsMNK.k() < splitkFactor) {
            splitkFactor = loopsMNK.k();
        }
        splitkSliceLen = loopsMNK.k() / splitkFactor;
    }

    CATLASS_DEVICE
    uint32_t IsTailBlock(uint32_t taskIdx) const
    {
        uint32_t innerIdx = taskIdx % GetCoreLoops();
        return innerIdx >= normalBlockNum;
    }

    CATLASS_DEVICE
    uint32_t GetSplitkFactor() const
    {
        return splitkFactor;
    }

    CATLASS_DEVICE
    uint32_t GetNormalBlockNum() const
    {
        return normalBlockNum;
    }

    CATLASS_DEVICE
    uint32_t GetTailBlockNum() const
    {
        return tailBlockNum;
    }

    CATLASS_DEVICE
    uint32_t GetCoreLoops() const
    {
        return normalBlockNum + tailBlockNum * splitkFactor;
    }

    CATLASS_DEVICE
    uint32_t GetBatchIdx(uint32_t taskIdx)
    {
        return taskIdx / GetCoreLoops();
    }

    CATLASS_DEVICE
    Catlass::GemmCoord GetBlockCoord(uint32_t taskIdx)
    {
        uint32_t innerIdx = taskIdx % GetCoreLoops();
        uint32_t baseBlockIdx = innerIdx;
        uint32_t kIdx = 0;
        if (innerIdx >= normalBlockNum) {
            baseBlockIdx = normalBlockNum + (innerIdx - normalBlockNum) / splitkFactor;
            if ((innerIdx - normalBlockNum) % splitkFactor < loopsMNK.k() % splitkFactor) {
                kIdx = (innerIdx - normalBlockNum) % splitkFactor * (splitkSliceLen + 1);
            } else {
                kIdx = (innerIdx - normalBlockNum) % splitkFactor * splitkSliceLen + (loopsMNK.k() % splitkFactor);
            }
        }
        if constexpr (SwizzleDirection == 0) { // Zn
            uint32_t tileBlockLoop = CeilDiv(loopsMNK.m(), SwizzleOffset);
            uint32_t tileBlockIdx = baseBlockIdx / (SwizzleOffset * loopsMNK.n());
            uint32_t inTileBlockIdx = baseBlockIdx % (SwizzleOffset * loopsMNK.n());

            uint32_t nRow = SwizzleOffset;
            if (tileBlockIdx == tileBlockLoop - 1) {
                nRow = loopsMNK.m() - SwizzleOffset * tileBlockIdx;
            }
            uint32_t mIdx = tileBlockIdx * SwizzleOffset + inTileBlockIdx % nRow;
            uint32_t nIdx = inTileBlockIdx / nRow;
            if (tileBlockIdx % 2 == 1) {
                nIdx = loopsMNK.n() - nIdx - 1;
            }
            return Catlass::GemmCoord{mIdx, nIdx, kIdx};
        } else if constexpr (SwizzleDirection == 1) { // Nz
            uint32_t tileBlockLoop = CeilDiv(loopsMNK.n(), SwizzleOffset);
            uint32_t tileBlockIdx = baseBlockIdx / (SwizzleOffset * loopsMNK.m());
            uint32_t inTileBlockIdx = baseBlockIdx % (SwizzleOffset * loopsMNK.m());

            uint32_t nCol = SwizzleOffset;
            if (tileBlockIdx == tileBlockLoop - 1) {
                nCol = loopsMNK.n() - SwizzleOffset * tileBlockIdx;
            }
            uint32_t mIdx = inTileBlockIdx / nCol;
            uint32_t nIdx = tileBlockIdx * SwizzleOffset + inTileBlockIdx % nCol;
            if (tileBlockIdx % 2 == 1) {
                mIdx = loopsMNK.m() - mIdx - 1;
            }
            return Catlass::GemmCoord{mIdx, nIdx, kIdx};
        }
    }

    CATLASS_DEVICE
    Catlass::GemmCoord GetActualBlockShape(Catlass::GemmCoord blockCoord, uint32_t taskIdx)
    {
        uint32_t mActual = (blockCoord.m() == (loopsMNK.m() - 1)) ?
            (problemShape.m() - blockCoord.m() * tileShape.m()) : tileShape.m();
        uint32_t nActual = (blockCoord.n() == (loopsMNK.n() - 1)) ?
            (problemShape.n() - blockCoord.n() * tileShape.n()) : tileShape.n();

        uint32_t innerIdx = taskIdx % GetCoreLoops();
        uint32_t kActual{0};
        if (innerIdx >= normalBlockNum) {
            if ((innerIdx - normalBlockNum) % splitkFactor < loopsMNK.k() % splitkFactor) {
                kActual = (blockCoord.k() + splitkSliceLen >= loopsMNK.k()) ?
                    (problemShape.k() - blockCoord.k() * tileShape.k()) : (splitkSliceLen + 1) * tileShape.k();
            } else {
                kActual = (blockCoord.k() + splitkSliceLen >= loopsMNK.k()) ?
                    (problemShape.k() - blockCoord.k() * tileShape.k()) : splitkSliceLen * tileShape.k();
            }
        } else {
            kActual = problemShape.k();
        }
        return Catlass::GemmCoord{mActual, nActual, kActual};
    }
};

struct DynamicTailSplitkGemmIdentityBlockSwizzle : public Benchmark::Gemm::Block::TailSplitkGemmIdentityBlockSwizzle<> {
    uint32_t swizzleOffset{1};
    uint32_t swizzleDirection{0};

    CATLASS_DEVICE
    DynamicTailSplitkGemmIdentityBlockSwizzle(Catlass::GemmCoord const &problemShape_,
        Catlass::GemmCoord const &tileShape_, uint32_t coreNum_, uint32_t swizzleOffset_, uint32_t swizzleDirection_)
        : swizzleOffset(swizzleOffset_), swizzleDirection(swizzleDirection_),
        TailSplitkGemmIdentityBlockSwizzle<>(problemShape_, tileShape_, coreNum_) {}

    CATLASS_DEVICE
    DynamicTailSplitkGemmIdentityBlockSwizzle(Catlass::GemmCoord const &problemShape_,
        Catlass::GemmCoord const &tileShape_, uint32_t coreNum_)
        : TailSplitkGemmIdentityBlockSwizzle<>(problemShape_, tileShape_, coreNum_) {}

    CATLASS_DEVICE
    DynamicTailSplitkGemmIdentityBlockSwizzle() {}

    CATLASS_DEVICE
    void SetSwizzleParams(uint32_t swizzleOffset_, uint32_t swizzleDirection_)
    {
        swizzleOffset = swizzleOffset_;
        swizzleDirection = swizzleDirection_;
    }

    CATLASS_DEVICE
    Catlass::GemmCoord GetBlockCoord(uint32_t taskIdx)
    {
        uint32_t innerIdx = taskIdx % GetCoreLoops();
        uint32_t baseBlockIdx = innerIdx;
        uint32_t kIdx = 0;
        if (innerIdx >= normalBlockNum) {
            baseBlockIdx = normalBlockNum + (innerIdx - normalBlockNum) / splitkFactor;
            if ((innerIdx - normalBlockNum) % splitkFactor < loopsMNK.k() % splitkFactor) {
                kIdx = (innerIdx - normalBlockNum) % splitkFactor * (splitkSliceLen + 1);
            } else {
                kIdx = (innerIdx - normalBlockNum) % splitkFactor * splitkSliceLen + (loopsMNK.k() % splitkFactor);
            }
        }
        if (swizzleDirection == 0) { // Zn
            uint32_t tileBlockLoop = CeilDiv(loopsMNK.m(), swizzleOffset);
            uint32_t tileBlockIdx = baseBlockIdx / (swizzleOffset * loopsMNK.n());
            uint32_t inTileBlockIdx = baseBlockIdx % (swizzleOffset * loopsMNK.n());

            uint32_t nRow = swizzleOffset;
            if (tileBlockIdx == tileBlockLoop - 1) {
                nRow = loopsMNK.m() - swizzleOffset * tileBlockIdx;
            }
            uint32_t mIdx = tileBlockIdx * swizzleOffset + inTileBlockIdx % nRow;
            uint32_t nIdx = inTileBlockIdx / nRow;
            if (tileBlockIdx % 2 == 1) {
                nIdx = loopsMNK.n() - nIdx - 1;
            }
            return Catlass::GemmCoord{mIdx, nIdx, kIdx};
        } else { // Nz
            uint32_t tileBlockLoop = CeilDiv(loopsMNK.n(), swizzleOffset);
            uint32_t tileBlockIdx = baseBlockIdx / (swizzleOffset * loopsMNK.m());
            uint32_t inTileBlockIdx = baseBlockIdx % (swizzleOffset * loopsMNK.m());

            uint32_t nCol = swizzleOffset;
            if (tileBlockIdx == tileBlockLoop - 1) {
                nCol = loopsMNK.n() - swizzleOffset * tileBlockIdx;
            }
            uint32_t mIdx = inTileBlockIdx / nCol;
            uint32_t nIdx = tileBlockIdx * swizzleOffset + inTileBlockIdx % nCol;
            if (tileBlockIdx % 2 == 1) {
                mIdx = loopsMNK.m() - mIdx - 1;
            }
            return Catlass::GemmCoord{mIdx, nIdx, kIdx};
        }
    }
};

/// Block swizzling function for streamk Gemms
template <uint32_t SwizzleOffset = 1, uint32_t SwizzleDirection = 0>
struct StreamkGemmIdentityBlockSwizzle {
    /// Data members

    Catlass::GemmCoord problemShape;
    Catlass::GemmCoord tileMNK;
    Catlass::GemmCoord loopsMNK;
    uint32_t blockDim;
    // Represents the number of ordinary blocks.
    uint32_t normalBlocks;
    // Represents the number of blocks that need to be split according to the Streamk algorithm.
    uint32_t streamkBlocks;
    // If computing streamk blocks, how many kTile should each core process
    uint32_t kTileNumPerCore;
    // Since the number of kTiles may not be evenly divisible by the number of cores,
    // some cores need to compute one additoinal kTile compared to others
    uint32_t kTileRemain;

    struct StreamkBlockDec {
        // If the current block is a ordinary block, set it to false.
        // If it is a streamk block, set it to true.
        bool isStreamkBlock{false};
        // If the current block is a cross block-meaning it consists partly of the tail k portion of the
        // current basic block and partly of the head k portion of the next basic block, set it to true.
        bool isCrossBlock{false};

        Catlass::GemmCoord blockCoord;
        Catlass::GemmCoord actualBlockShape;
        Catlass::GemmCoord streamkBlockCoord;
        Catlass::GemmCoord streamkActualBlockShape;
    };

    /// Methods
    CATLASS_DEVICE
    StreamkGemmIdentityBlockSwizzle() {}

    CATLASS_DEVICE
    StreamkGemmIdentityBlockSwizzle(
        Catlass::GemmCoord const &problemShape_, Catlass::GemmCoord const &tileMNK_, uint32_t blockDim_
    ) : problemShape(problemShape_), tileMNK(tileMNK_), blockDim(blockDim_)
    {
        loopsMNK = CeilDiv(problemShape, tileMNK);
        streamkBlocks = loopsMNK.m() * loopsMNK.n() % blockDim;
        normalBlocks = loopsMNK.m() * loopsMNK.n() - streamkBlocks;
        kTileNumPerCore = streamkBlocks * loopsMNK.k() / blockDim;
        kTileRemain = streamkBlocks * loopsMNK.k() % blockDim;
    }

    CATLASS_DEVICE
    uint32_t GetCoreLoops() const
    {
        uint32_t blocksNum = loopsMNK.m() * loopsMNK.n();
        uint32_t coreLoops = blocksNum / blockDim * blockDim + min(streamkBlocks * loopsMNK.k(), blockDim);
        return coreLoops;
    }

    CATLASS_DEVICE
    Catlass::GemmCoord GetBlockCoord(uint32_t taskIdx)
    {
        uint32_t innerIdx = taskIdx % GetCoreLoops();
        if constexpr (SwizzleDirection == 0) { // Zn
            uint32_t tileBlockLoop = CeilDiv(loopsMNK.m(), SwizzleOffset);
            uint32_t tileBlockIdx = innerIdx / (SwizzleOffset * loopsMNK.n());
            uint32_t inTileBlockIdx = innerIdx % (SwizzleOffset * loopsMNK.n());

            uint32_t nRow = SwizzleOffset;
            if (tileBlockIdx == tileBlockLoop - 1) {
                nRow = loopsMNK.m() - SwizzleOffset * tileBlockIdx;
            }
            uint32_t mIdx = tileBlockIdx * SwizzleOffset + inTileBlockIdx % nRow;
            uint32_t nIdx = inTileBlockIdx / nRow;
            if (tileBlockIdx % 2 == 1) {
                nIdx = loopsMNK.n() - nIdx - 1;
            }
            return Catlass::GemmCoord{mIdx, nIdx, 0};
        } else if constexpr (SwizzleDirection == 1) { // Nz
            uint32_t tileBlockLoop = CeilDiv(loopsMNK.n(), SwizzleOffset);
            uint32_t tileBlockIdx = innerIdx / (SwizzleOffset * loopsMNK.m());
            uint32_t inTileBlockIdx = innerIdx % (SwizzleOffset * loopsMNK.m());

            uint32_t nCol = SwizzleOffset;
            if (tileBlockIdx == tileBlockLoop - 1) {
                nCol = loopsMNK.n() - SwizzleOffset * tileBlockIdx;
            }
            uint32_t mIdx = inTileBlockIdx / nCol;
            uint32_t nIdx = tileBlockIdx * SwizzleOffset + inTileBlockIdx % nCol;
            if (tileBlockIdx % 2 == 1) {
                mIdx = loopsMNK.m() - mIdx - 1;
            }
            return Catlass::GemmCoord{mIdx, nIdx, 0};
        }
    }

    CATLASS_DEVICE
    Catlass::GemmCoord GetActualBlockShape(Catlass::GemmCoord blockCoord)
    {
        uint32_t mActual =
            (blockCoord.m() == (loopsMNK.m() - 1)) ? (problemShape.m() - blockCoord.m() * tileMNK.m()) : tileMNK.m();
        uint32_t nActual =
            (blockCoord.n() == (loopsMNK.n() - 1)) ? (problemShape.n() - blockCoord.n() * tileMNK.n()) : tileMNK.n();
        uint32_t kActual = problemShape.k();
        return Catlass::GemmCoord{mActual, nActual, kActual};
    }

    CATLASS_DEVICE
    uint32_t GetStreamkBlockNum() { return streamkBlocks; }

    CATLASS_DEVICE
    uint32_t GetNormalBlockNum() { return normalBlocks; }

    CATLASS_DEVICE
    void GetStreamkBlockDec(uint32_t loopIdx, StreamkBlockDec &streamkBlockDec)
    {
        if (loopIdx < normalBlocks) {
            streamkBlockDec.isStreamkBlock = false;
            streamkBlockDec.isCrossBlock = false;
            streamkBlockDec.blockCoord = GetBlockCoord(loopIdx);
            streamkBlockDec.actualBlockShape = GetActualBlockShape(streamkBlockDec.blockCoord);
        } else {
            streamkBlockDec.isStreamkBlock = true;
            uint32_t curKTileNum = kTileNumPerCore;
            uint32_t kTileIdx = ((loopIdx - normalBlocks) * kTileNumPerCore + kTileRemain);
            if (loopIdx - normalBlocks < kTileRemain) {
                curKTileNum += 1;
                kTileIdx = ((loopIdx - normalBlocks) * curKTileNum);
            }
            uint32_t streamkBlockIdx = kTileIdx / loopsMNK.k();
            Catlass::GemmCoord blockCoordTmp = GetBlockCoord(normalBlocks + streamkBlockIdx);
            streamkBlockDec.blockCoord =
                Catlass::GemmCoord{blockCoordTmp.m(), blockCoordTmp.n(), kTileIdx % loopsMNK.k()};

            uint32_t nextStreamkBlockIdx = (kTileIdx + curKTileNum) / loopsMNK.k();
            streamkBlockDec.isCrossBlock = false;
            Catlass::GemmCoord actualBlockShapeTmp = GetActualBlockShape(streamkBlockDec.blockCoord);
            if ((kTileIdx % loopsMNK.k() + curKTileNum) * tileMNK.k() > problemShape.k()) {
                streamkBlockDec.actualBlockShape = Catlass::GemmCoord{actualBlockShapeTmp.m(), actualBlockShapeTmp.n(),
                    problemShape.k() - (kTileIdx % loopsMNK.k()) * tileMNK.k()};
            } else {
                streamkBlockDec.actualBlockShape =
                    Catlass::GemmCoord{actualBlockShapeTmp.m(), actualBlockShapeTmp.n(), curKTileNum * tileMNK.k()};
            }
            if (kTileIdx % loopsMNK.k() + curKTileNum > loopsMNK.k()) {
                streamkBlockDec.isCrossBlock = true;
                streamkBlockDec.streamkBlockCoord = GetBlockCoord(normalBlocks + nextStreamkBlockIdx);
                Catlass::GemmCoord streamkActualBlockShapeTmp = GetActualBlockShape(streamkBlockDec.streamkBlockCoord);
                streamkBlockDec.streamkActualBlockShape = Catlass::GemmCoord{streamkActualBlockShapeTmp.m(),
                    streamkActualBlockShapeTmp.n(), ((kTileIdx + curKTileNum) % loopsMNK.k()) * tileMNK.k()};
            }
        }
    }

    CATLASS_DEVICE
    uint32_t GetCoreIdx(uint32_t streamkBlockIdx)
    {
        if (streamkBlockIdx * loopsMNK.k() > kTileRemain * (kTileNumPerCore + 1)) {
            return kTileRemain +
                (streamkBlockIdx * loopsMNK.k() - kTileRemain * (kTileNumPerCore + 1)) / kTileNumPerCore;
        } else {
            return streamkBlockIdx * loopsMNK.k() / (kTileNumPerCore + 1);
        }
    }

    CATLASS_DEVICE
    bool IsCross(uint32_t streamkBlockIdx)
    {
        // If the head part of the current block and the tail part of the previous block are computed by
        // the same core, return true.
        if (streamkBlockIdx * loopsMNK.k() > kTileRemain * (kTileNumPerCore + 1)) {
            if ((streamkBlockIdx * loopsMNK.k() - kTileRemain * (kTileNumPerCore + 1)) % kTileNumPerCore == 0) {
                return false;
            } else {
                return true;
            }
        } else {
            if ((streamkBlockIdx * loopsMNK.k()) % (kTileNumPerCore + 1) == 0) {
                return false;
            } else {
                return true;
            }
        }
    }
};

struct DynamicStreamkGemmIdentityBlockSwizzle : public Benchmark::Gemm::Block::StreamkGemmIdentityBlockSwizzle<> {
    uint32_t swizzleOffset{1};
    uint32_t swizzleDirection{0};

    CATLASS_DEVICE
    DynamicStreamkGemmIdentityBlockSwizzle(Catlass::GemmCoord const &problemShape_,
        Catlass::GemmCoord const &tileShape_, uint32_t coreNum_, uint32_t swizzleOffset_, uint32_t swizzleDirection_)
        : swizzleOffset(swizzleOffset_), swizzleDirection(swizzleDirection_),
        StreamkGemmIdentityBlockSwizzle<>(problemShape_, tileShape_, coreNum_) {}

    CATLASS_DEVICE
    DynamicStreamkGemmIdentityBlockSwizzle(Catlass::GemmCoord const &problemShape_,
        Catlass::GemmCoord const &tileShape_, uint32_t coreNum_)
        : StreamkGemmIdentityBlockSwizzle<>(problemShape_, tileShape_, coreNum_) {}

    CATLASS_DEVICE
    DynamicStreamkGemmIdentityBlockSwizzle() {}

    CATLASS_DEVICE
    void SetSwizzleParams(uint32_t swizzleOffset_, uint32_t swizzleDirection_)
    {
        swizzleOffset = swizzleOffset_;
        swizzleDirection = swizzleDirection_;
    }

    CATLASS_DEVICE
    void GetStreamkBlockDec(uint32_t loopIdx, StreamkBlockDec &streamkBlockDec)
    {
        if (loopIdx < normalBlocks) {
            streamkBlockDec.isStreamkBlock = false;
            streamkBlockDec.isCrossBlock = false;
            streamkBlockDec.blockCoord = GetBlockCoord(loopIdx);
            streamkBlockDec.actualBlockShape = GetActualBlockShape(streamkBlockDec.blockCoord);
        } else {
            streamkBlockDec.isStreamkBlock = true;
            uint32_t curKTileNum = kTileNumPerCore;
            uint32_t kTileIdx = ((loopIdx - normalBlocks) * kTileNumPerCore + kTileRemain);
            if (loopIdx - normalBlocks < kTileRemain) {
                curKTileNum += 1;
                kTileIdx = ((loopIdx - normalBlocks) * curKTileNum);
            }
            uint32_t streamkBlockIdx = kTileIdx / loopsMNK.k();
            Catlass::GemmCoord blockCoordTmp = GetBlockCoord(normalBlocks + streamkBlockIdx);
            streamkBlockDec.blockCoord =
                Catlass::GemmCoord{blockCoordTmp.m(), blockCoordTmp.n(), kTileIdx % loopsMNK.k()};

            uint32_t nextStreamkBlockIdx = (kTileIdx + curKTileNum) / loopsMNK.k();
            streamkBlockDec.isCrossBlock = false;
            Catlass::GemmCoord actualBlockShapeTmp = GetActualBlockShape(streamkBlockDec.blockCoord);
            if ((kTileIdx % loopsMNK.k() + curKTileNum) * tileMNK.k() > problemShape.k()) {
                streamkBlockDec.actualBlockShape = Catlass::GemmCoord{actualBlockShapeTmp.m(), actualBlockShapeTmp.n(),
                    problemShape.k() - (kTileIdx % loopsMNK.k()) * tileMNK.k()};
            } else {
                streamkBlockDec.actualBlockShape =
                    Catlass::GemmCoord{actualBlockShapeTmp.m(), actualBlockShapeTmp.n(), curKTileNum * tileMNK.k()};
            }
            if (kTileIdx % loopsMNK.k() + curKTileNum > loopsMNK.k()) {
                streamkBlockDec.isCrossBlock = true;
                streamkBlockDec.streamkBlockCoord = GetBlockCoord(normalBlocks + nextStreamkBlockIdx);
                Catlass::GemmCoord streamkActualBlockShapeTmp = GetActualBlockShape(streamkBlockDec.streamkBlockCoord);
                streamkBlockDec.streamkActualBlockShape = Catlass::GemmCoord{streamkActualBlockShapeTmp.m(),
                    streamkActualBlockShapeTmp.n(), ((kTileIdx + curKTileNum) % loopsMNK.k()) * tileMNK.k()};
            }
        }
    }

    CATLASS_DEVICE
    Catlass::GemmCoord GetBlockCoord(uint32_t taskIdx)
    {
        uint32_t innerIdx = taskIdx % GetCoreLoops();
        if (swizzleDirection == 0) { // Zn
            uint32_t tileBlockLoop = CeilDiv(loopsMNK.m(), swizzleOffset);
            uint32_t tileBlockIdx = innerIdx / (swizzleOffset * loopsMNK.n());
            uint32_t inTileBlockIdx = innerIdx % (swizzleOffset * loopsMNK.n());

            uint32_t nRow = swizzleOffset;
            if (tileBlockIdx == tileBlockLoop - 1) {
                nRow = loopsMNK.m() - swizzleOffset * tileBlockIdx;
            }
            uint32_t mIdx = tileBlockIdx * swizzleOffset + inTileBlockIdx % nRow;
            uint32_t nIdx = inTileBlockIdx / nRow;
            if (tileBlockIdx % 2 == 1) {
                nIdx = loopsMNK.n() - nIdx - 1;
            }
            return Catlass::GemmCoord{mIdx, nIdx, 0};
        } else { // Nz
            uint32_t tileBlockLoop = CeilDiv(loopsMNK.n(), swizzleOffset);
            uint32_t tileBlockIdx = innerIdx / (swizzleOffset * loopsMNK.m());
            uint32_t inTileBlockIdx = innerIdx % (swizzleOffset * loopsMNK.m());

            uint32_t nCol = swizzleOffset;
            if (tileBlockIdx == tileBlockLoop - 1) {
                nCol = loopsMNK.n() - swizzleOffset * tileBlockIdx;
            }
            uint32_t mIdx = inTileBlockIdx / nCol;
            uint32_t nIdx = tileBlockIdx * swizzleOffset + inTileBlockIdx % nCol;
            if (tileBlockIdx % 2 == 1) {
                mIdx = loopsMNK.m() - mIdx - 1;
            }
            return Catlass::GemmCoord{mIdx, nIdx, 0};
        }
    }
};

}  // namespace Benchmark::Gemm::Block

#endif  // BENCHMARK_GEMM_BLOCK_BLOCK_SWIZZLE_HPP

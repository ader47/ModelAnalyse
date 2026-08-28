/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BENCHMARK_DO_TILING_H
#define BENCHMARK_DO_TILING_H

#include "tiling_params.h"
#include "platform_info.h"
#include <opdev/bfloat16.h>
#include <opdev/fp16_t.h>

using fp16_t = op::fp16_t;

void BalanceWorkload(
    uint32_t m,
    uint32_t n,
    uint32_t &m1,
    uint32_t &n1,
    uint32_t threshold,
    uint32_t align,
    PlatformInfo &platformInfo
)
{
    uint32_t maxBlocks = RoundUp(CeilDiv(m, m1) * CeilDiv(n, n1), platformInfo.coreNum);
    while (m1 > threshold && (CeilDiv(m, m1 - align) * CeilDiv(n, n1) <= maxBlocks)) {
        m1 -= align;
    }
    if (m < m1) {
        m1 = RoundUp(m, align);
    }
    if (n < n1) {
        n1 = RoundUp(n, align);
    }
}

void SetTile(TilingParams &tilingParams, uint32_t m1, uint32_t n1, uint32_t k1)
{
    // To save space, tiling parameters (m1, n1, k1) are stored as uint16_t.
    tilingParams.m1 = static_cast<uint16_t>(m1);
    tilingParams.n1 = static_cast<uint16_t>(n1);
    tilingParams.k1 = static_cast<uint16_t>(k1);
}

bool JudgeSpace(uint32_t m1, uint32_t n1, uint32_t k1, TilingParams &tilingParams, PlatformInfo &platformInfo)
{
    uint32_t bufferNum = 2;
    uint32_t accTypeSize = 4;
    uint32_t l1ScaleFactorK = 16;
    uint32_t mxScaleGroupNum = 32;

    uint32_t l1ASize = m1 * k1 * bufferNum * DataTypeSize[static_cast<uint8_t>(tilingParams.dTagA)];
    uint32_t l1BSize = k1 * n1 * bufferNum * DataTypeSize[static_cast<uint8_t>(tilingParams.dTagB)];
    if (tilingParams.dTagA == static_cast<uint8_t>(DataTypeTag::TagFloat4_e2m1_t)) {
        l1ASize = m1 * k1 * bufferNum / 2;
    }
    if (tilingParams.dTagB == static_cast<uint8_t>(DataTypeTag::TagFloat4_e2m1_t)) {
        l1BSize = k1 * n1 * bufferNum / 2;
    }

    bool judgeL1 = (l1ASize + l1BSize <= platformInfo.l1Size);
    if (tilingParams.isMxScale) {
        // A5 only support scale float8_e8m0_t
        uint32_t l1ScaleASize = m1 * k1 * l1ScaleFactorK / mxScaleGroupNum * bufferNum
            * DataTypeSize[static_cast<uint8_t>(DataTypeTag::TagFloat8_e8m0_t)];
        uint32_t l1ScaleBSize = k1 * n1 * l1ScaleFactorK / mxScaleGroupNum * bufferNum
            * DataTypeSize[static_cast<uint8_t>(DataTypeTag::TagFloat8_e8m0_t)];
        judgeL1 = (l1ASize + l1BSize + l1ScaleASize + l1ScaleBSize <= platformInfo.l1Size);
    }
    bool judgeL0C = (m1 * n1 * accTypeSize <= platformInfo.l0CSize) ? true : false;
    return judgeL1 && judgeL0C;
}

uint32_t GetMaxK1(uint32_t m1, uint32_t n1, TilingParams &tilingParams, PlatformInfo &platformInfo)
{
    std::vector<uint32_t> k1List = {1024, 512, 256, 128, 64};
    uint32_t k1 = 512 / DataTypeSize[static_cast<uint8_t>(tilingParams.dTagA)];
    for (const auto &k1t : k1List) {
        if (JudgeSpace(m1, n1, k1t, tilingParams, platformInfo)) {
            k1 = k1t;
            break;
        }
    }
    return k1;
}

void DoTiling(TilingParams &tilingParams, PlatformInfo& platformInfo)
{
    uint32_t m = tilingParams.m;
    uint32_t n = tilingParams.n;
    uint32_t k = tilingParams.k;
    uint32_t m1 = 256;
    uint32_t n1 = 256;
    uint32_t k1 = 512 / DataTypeSize[static_cast<uint8_t>(tilingParams.dTagA)];
    uint32_t align = DataTypeAlign[static_cast<uint8_t>(tilingParams.dTagA)];
    uint32_t threshold = align;
    uint32_t m1Max = 1024;
    uint32_t n1Max = 1024;
    if (tilingParams.isMxScale) {
        m1Max = 512;
        n1Max = 512;
    }
    if (n <= 256) {
        n1 = RoundUp(n, align);
        m1 = 256 * 256 / n1 / align * align;
        m1 = Min(m1, m1Max);
        BalanceWorkload(m, n, m1, n1, threshold, align, platformInfo);
        uint32_t blocks = CeilDiv(m, m1) * CeilDiv(n, n1);
        if (blocks < platformInfo.coreNum) {
            BalanceWorkload(n, m, n1, m1, threshold, align, platformInfo);
        }
    } else if (m <= 256) {
        m1 = RoundUp(m, align);
        n1 = 256 * 256 / m1 / align * align;
        n1 = Min(n1, n1Max);
        BalanceWorkload(n, m, n1, m1, threshold, align, platformInfo);
        uint32_t blocks = CeilDiv(m, m1) * CeilDiv(n, n1);
        if (blocks < platformInfo.coreNum) {
            BalanceWorkload(m, n, m1, n1, threshold, align, platformInfo);
        }
    } else {
        m1 = 256;
        n1 = 256;
        if (m > n) {
            BalanceWorkload(n, m, n1, m1, threshold, align, platformInfo);
            uint32_t blocks = CeilDiv(m, m1) * CeilDiv(n, n1);
            if (blocks < platformInfo.coreNum) {
                BalanceWorkload(m, n, m1, n1, threshold, align, platformInfo);
            }
        } else {
            BalanceWorkload(m, n, m1, n1, threshold, align, platformInfo);
            uint32_t blocks = CeilDiv(m, m1) * CeilDiv(n, n1);
            if (blocks < platformInfo.coreNum) {
                BalanceWorkload(n, m, n1, m1, threshold, align, platformInfo);
            }
        }
    }

    while (m1 > 2 * n1 && m < n) {
        uint32_t blocks = CeilDiv(m, m1) * CeilDiv(n, n1);
        uint32_t nextBlocks = CeilDiv(m, RoundUp(m1 / 2, align)) * CeilDiv(n, n1 * 2);
        if (nextBlocks >= blocks && nextBlocks <= RoundUp(blocks, platformInfo.coreNum)) {
            m1 = RoundUp(m1 / 2, align);
            n1 = n1 * 2;
        } else {
            break;
        }
    }

    while (n1 > 2 * m1 && n < m) {
        uint32_t blocks = CeilDiv(m, m1) * CeilDiv(n, n1);
        uint32_t nextBlocks = CeilDiv(n, RoundUp(n1 / 2, align)) * CeilDiv(m, m1 * 2);
        if (nextBlocks >= blocks && nextBlocks <= RoundUp(blocks, platformInfo.coreNum)) {
            n1 = RoundUp(n1 / 2, align);
            m1 = m1 * 2;
        } else {
            break;
        }
    }

    BalanceWorkload(n, m, n1, m1, threshold, align, platformInfo);
    BalanceWorkload(m, n, m1, n1, threshold, align, platformInfo);

    k1 = GetMaxK1(m1, n1, tilingParams, platformInfo);
    SetTile(tilingParams, m1, n1, k1);
}

#endif  // BENCHMARK_DO_TILING_H

/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BENCHMARK_SELECT_KERNEL_H
#define BENCHMARK_SELECT_KERNEL_H

#include <limits>

#include "platform_info.h"

void SetL0Tile(TilingParams &tilingParams, PlatformInfo &platformInfo)
{
    uint32_t bytePerC0 = 32;
    uint32_t c0NumPerFractal = 16;
    uint32_t elePerC0 = bytePerC0 / DataTypeSize[static_cast<uint8_t>(tilingParams.dTagA)];
    uint32_t m0 = tilingParams.m1;
    uint32_t n0 = tilingParams.n1;
    uint32_t k0 = 0;
    uint32_t kTileMaxA =
        platformInfo.l0ASize / 2 / DataTypeSize[static_cast<uint8_t>(tilingParams.dTagA)] / m0 / elePerC0 * elePerC0;
    uint32_t kTileMaxB =
        platformInfo.l0BSize / 2 / DataTypeSize[static_cast<uint8_t>(tilingParams.dTagB)] / n0 / elePerC0 * elePerC0;
    k0 = kTileMaxA > kTileMaxB ? kTileMaxB : kTileMaxA;

    k0 = k0 / c0NumPerFractal * c0NumPerFractal;
    tilingParams.m0 = m0;
    tilingParams.n0 = n0;
    tilingParams.k0 = k0;
}

void SetMxL0Tile(TilingParams &tilingParams, PlatformInfo &platformInfo)
{
    uint32_t bytePerC0 = 32;
    uint32_t MX_BASEK_FACTOR = 64;
    uint32_t elePerC0 = bytePerC0 / DataTypeSize[static_cast<uint8_t>(tilingParams.dTagA)];
    uint32_t m0 = tilingParams.m1;
    uint32_t n0 = tilingParams.n1;
    uint32_t k0 = 0;
    uint32_t bufferNum = 2;
    uint32_t float4PerByte = 2;
    uint32_t kTileMaxA = platformInfo.l0ASize
        / bufferNum / DataTypeSize[static_cast<uint8_t>(tilingParams.dTagA)] / m0 / elePerC0 * elePerC0;
    uint32_t kTileMaxB = platformInfo.l0BSize
        / bufferNum / DataTypeSize[static_cast<uint8_t>(tilingParams.dTagB)] / n0 / elePerC0 * elePerC0;
    if (tilingParams.dTagA == static_cast<uint8_t>(DataTypeTag::TagFloat4_e2m1_t)) {
        kTileMaxA = platformInfo.l0ASize / bufferNum * float4PerByte / m0 / elePerC0 * elePerC0;
        kTileMaxB = platformInfo.l0BSize / bufferNum * float4PerByte / n0 / elePerC0 * elePerC0;
    }
    k0 = kTileMaxA > kTileMaxB ? kTileMaxB : kTileMaxA;

    k0 = k0 / MX_BASEK_FACTOR * MX_BASEK_FACTOR;
    tilingParams.m0 = m0;
    tilingParams.n0 = n0;
    tilingParams.k0 = k0;
}

bool CommonMxMatmulHandler(TilingParams &params, PlatformInfo &platformInfo)
{
    uint8_t kernelSerial = static_cast<uint8_t>(KernelTag::CommonMxMatmul);
    uint32_t taskBlocks = CeilDiv(params.m, params.m1) * CeilDiv(params.n, params.n1);
    params.blockDim = taskBlocks > platformInfo.coreNum ? platformInfo.coreNum : taskBlocks;
    // kernelSerial, layoutTagA, layoutTagB, layoutTagC, paddingTagA, paddingTagB, paddingTagC,
    // dtypeA(defalut 0), dtypeB(defalut 0), dtypeC(defalut 0), hasBias(defalut 0).
    params.tilingKey.SetTilingKey(
        kernelSerial, params.layoutTagA, params.layoutTagB, params.layoutTagC, 0, 0, 0,
        static_cast<uint8_t>(params.dTagA), static_cast<uint8_t>(params.dTagB), static_cast<uint8_t>(params.dTagC),
        params.hasBias);
    SetMxL0Tile(params, platformInfo);
    return true;
}

bool MultiCoreSplitkMxMatmulHandler(TilingParams &params, PlatformInfo &platformInfo)
{
    uint32_t m1t = 256;
    uint32_t n1t = 256;
    uint32_t k1t = 512 / DataTypeSize[static_cast<uint8_t>(params.dTagA)];

    if (params.dTagA == static_cast<uint8_t>(DataTypeTag::TagFloat8_e4m3_t)) {
        if (k1t > 256) {
            k1t = 256;
        }
    }

    uint8_t kernelSerial = static_cast<uint8_t>(KernelTag::MultiCoreSplitkMxMatmul);
    uint32_t taskBlocks = CeilDiv(params.m, m1t) * CeilDiv(params.n, n1t);

    params.m1 = m1t;
    params.n1 = n1t;
    params.k1 = k1t;
    uint32_t splitkFactor = std::max(platformInfo.coreNum / taskBlocks, 1U);
    uint32_t kTileNum = CeilDiv(params.k, params.k1);
    splitkFactor = std::min(kTileNum, splitkFactor);
    params.blockDim = taskBlocks * splitkFactor > platformInfo.coreNum ? platformInfo.coreNum
                                                                    : taskBlocks * splitkFactor;
    params.splitkFactor = splitkFactor;
    // kernelSerial, layoutTagA, layoutTagB, layoutTagC, paddingTagA, paddingTagB, paddingTagC,
    // dtypeA(defalut 0), dtypeB(defalut 0), dtypeC(defalut 0), hasBias(defalut 0).
    params.tilingKey.SetTilingKey(
        kernelSerial, params.layoutTagA, params.layoutTagB, params.layoutTagC, 0, 0, 0,
        static_cast<uint8_t>(params.dTagA), static_cast<uint8_t>(params.dTagB), static_cast<uint8_t>(params.dTagC),
        params.hasBias);
    SetMxL0Tile(params, platformInfo);
    return true;
}

bool TailMultiCoreSplitkMxMatmulHandler(TilingParams &params, PlatformInfo &platformInfo)
{
    uint32_t m1t = 256;
    uint32_t n1t = 256;
    uint32_t k1t = 512 / DataTypeSize[static_cast<uint8_t>(params.dTagA)];
    if (params.dTagA == static_cast<uint8_t>(DataTypeTag::TagFloat8_e4m3_t)) {
        if (k1t > 256) {
            k1t = 256;
        }
    }
    uint8_t kernelSerial = static_cast<uint8_t>(KernelTag::TailMultiCoreSplitkMxMatmul);
    uint32_t taskBlocks = CeilDiv(params.m, m1t) * CeilDiv(params.n, n1t);
    uint32_t remainBlocks = taskBlocks % platformInfo.coreNum;

    params.m1 = m1t;
    params.n1 = n1t;
    params.k1 = k1t;
    params.blockDim = platformInfo.coreNum;
    // kernelSerial, layoutTagA, layoutTagB, layoutTagC, paddingTagA, paddingTagB, paddingTagC,
    // dtypeA(defalut 0), dtypeB(defalut 0), dtypeC(defalut 0), hasBias(defalut 0).
    params.tilingKey.SetTilingKey(
        kernelSerial, params.layoutTagA, params.layoutTagB, params.layoutTagC, 0, 0, 0,
        static_cast<uint8_t>(params.dTagA), static_cast<uint8_t>(params.dTagB), static_cast<uint8_t>(params.dTagC),
        params.hasBias);
    SetMxL0Tile(params, platformInfo);
    return true;
}

bool StreamkMxMatmulHandler(TilingParams &params, PlatformInfo &platformInfo)
{
    uint32_t m1t = 256;
    uint32_t n1t = 256;
    uint32_t k1t = 512 / DataTypeSize[static_cast<uint8_t>(params.dTagA)];
    if (params.dTagA == static_cast<uint8_t>(DataTypeTag::TagFloat8_e4m3_t)) {
        if (k1t > 256) {
            k1t = 256;
        }
    }
    uint8_t kernelSerial = static_cast<uint8_t>(KernelTag::StreamkMxMatmul);
    uint32_t taskBlocks = CeilDiv(params.m, m1t) * CeilDiv(params.n, n1t);
    uint32_t remainBlocks = taskBlocks % platformInfo.coreNum;

    params.m1 = m1t;
    params.n1 = n1t;
    params.k1 = k1t;
    params.blockDim = platformInfo.coreNum;
    // kernelSerial, layoutTagA, layoutTagB, layoutTagC, paddingTagA, paddingTagB, paddingTagC,
    // dtypeA(defalut 0), dtypeB(defalut 0), dtypeC(defalut 0), hasBias(defalut 0).
    params.tilingKey.SetTilingKey(
        kernelSerial, params.layoutTagA, params.layoutTagB, params.layoutTagC, 0, 0, 0,
        static_cast<uint8_t>(params.dTagA), static_cast<uint8_t>(params.dTagB), static_cast<uint8_t>(params.dTagC),
        params.hasBias);
    SetMxL0Tile(params, platformInfo);
    return true;
}

bool CommonMxMatmulFixpipeOptiHandler(TilingParams &params, PlatformInfo &platformInfo)
{
    uint8_t kernelSerial = static_cast<uint8_t>(KernelTag::CommonMxMatmulFixpipeOpti);
    uint32_t taskBlocks = CeilDiv(params.m, params.m1) * CeilDiv(params.n, params.n1);
    params.blockDim = taskBlocks > platformInfo.coreNum ? platformInfo.coreNum : taskBlocks;
    // kernelSerial, layoutTagA, layoutTagB, layoutTagC, paddingTagA, paddingTagB, paddingTagC,
    // dtypeA(defalut 0), dtypeB(defalut 0), dtypeC(defalut 0), hasBias(defalut 0).
    params.tilingKey.SetTilingKey(
        kernelSerial, params.layoutTagA, params.layoutTagB, params.layoutTagC, 0, 0, 0,
        static_cast<uint8_t>(params.dTagA), static_cast<uint8_t>(params.dTagB), static_cast<uint8_t>(params.dTagC),
        params.hasBias);
    SetMxL0Tile(params, platformInfo);
    return true;
}

bool CommonMatmulHandler(TilingParams &params, PlatformInfo &platformInfo)
{
    uint8_t kernelSerial = static_cast<uint8_t>(KernelTag::CommonMatmul);
    uint32_t taskBlocks = CeilDiv(params.m, params.m1) * CeilDiv(params.n, params.n1);
    params.blockDim = taskBlocks > platformInfo.coreNum ? platformInfo.coreNum : taskBlocks;
    // kernelSerial, layoutTagA, layoutTagB, layoutTagC, paddingTagA, paddingTagB, paddingTagC,
    // dtypeA(defalut 0), dtypeB(defalut 0), dtypeC(defalut 0), hasBias(defalut 0).
    params.tilingKey.SetTilingKey(
        kernelSerial, params.layoutTagA, params.layoutTagB, params.layoutTagC, 0, 0, 0,
        static_cast<uint8_t>(params.dTagA), static_cast<uint8_t>(params.dTagB), static_cast<uint8_t>(params.dTagC),
        params.hasBias);
    SetL0Tile(params, platformInfo);
    return true;
}

bool MultiCoreSplitkMamtulHandler(TilingParams &params, PlatformInfo &platformInfo)
{
    uint32_t m1t = 256;
    uint32_t n1t = 256;
    uint32_t k1t = 512 / DataTypeSize[static_cast<uint8_t>(params.dTagA)];

    uint8_t kernelSerial = static_cast<uint8_t>(KernelTag::MultiCoreSplitkMatmul);

    params.m1 = m1t;
    params.n1 = n1t;
    params.k1 = k1t;
    uint32_t taskBlocks = CeilDiv(params.m, m1t) * CeilDiv(params.n, n1t);
    uint32_t splitkFactor = std::max(platformInfo.coreNum / taskBlocks, 1U);
    uint32_t kTileNum = CeilDiv(params.k, params.k1);
    splitkFactor = std::min(kTileNum, splitkFactor);
    params.blockDim = taskBlocks * splitkFactor > platformInfo.coreNum ? platformInfo.coreNum
                                                                        : taskBlocks * splitkFactor;
    params.splitkFactor = splitkFactor;
    // kernelSerial, layoutTagA, layoutTagB, layoutTagC, paddingTagA, paddingTagB, paddingTagC,
    // dtypeA(defalut 0), dtypeB(defalut 0), dtypeC(defalut 0), hasBias(defalut 0).
    params.tilingKey.SetTilingKey(
        kernelSerial, params.layoutTagA, params.layoutTagB, params.layoutTagC, 0, 0, 0,
        static_cast<uint8_t>(params.dTagA), static_cast<uint8_t>(params.dTagB), static_cast<uint8_t>(params.dTagC),
        params.hasBias);

    SetL0Tile(params, platformInfo);
    return true;
}

bool CommonMatmulLoadBalanceHandler(TilingParams &params, PlatformInfo &platformInfo)
{
    uint8_t kernelSerial = static_cast<uint8_t>(KernelTag::CommonMatmulLoadBalance);
    uint32_t taskBlocks = CeilDiv(params.m, params.m1) * CeilDiv(params.n, params.n1);
    params.blockDim = taskBlocks > platformInfo.coreNum ? platformInfo.coreNum : taskBlocks;
    // kernelSerial, layoutTagA, layoutTagB, layoutTagC, paddingTagA, paddingTagB, paddingTagC,
    // dtypeA(defalut 0), dtypeB(defalut 0), dtypeC(defalut 0), hasBias(defalut 0).
    params.tilingKey.SetTilingKey(
        kernelSerial, params.layoutTagA, params.layoutTagB, params.layoutTagC, 0, 0, 0,
        static_cast<uint8_t>(params.dTagA), static_cast<uint8_t>(params.dTagB), static_cast<uint8_t>(params.dTagC),
        params.hasBias);
    SetL0Tile(params, platformInfo);
    return true;
}

bool CommonMxMatmulLoadBalanceHandler(TilingParams &params, PlatformInfo &platformInfo)
{
    uint8_t kernelSerial = static_cast<uint8_t>(KernelTag::CommonMxMatmulLoadBalance);
    uint32_t taskBlocks = CeilDiv(params.m, params.m1) * CeilDiv(params.n, params.n1);
    params.blockDim = taskBlocks > platformInfo.coreNum ? platformInfo.coreNum : taskBlocks;
    // kernelSerial, layoutTagA, layoutTagB, layoutTagC, paddingTagA, paddingTagB, paddingTagC,
    // dtypeA(defalut 0), dtypeB(defalut 0), dtypeC(defalut 0), hasBias(defalut 0).
    params.tilingKey.SetTilingKey(
        kernelSerial, params.layoutTagA, params.layoutTagB, params.layoutTagC, 0, 0, 0,
        static_cast<uint8_t>(params.dTagA), static_cast<uint8_t>(params.dTagB), static_cast<uint8_t>(params.dTagC),
        params.hasBias);
    SetMxL0Tile(params, platformInfo);
    return true;
}

bool TailMultiCoreSplitkMatmulHandler(TilingParams &params, PlatformInfo &platformInfo)
{
    uint32_t m1t = 256;
    uint32_t n1t = 256;
    uint32_t k1t = 512 / DataTypeSize[static_cast<uint8_t>(params.dTagA)];
    uint8_t kernelSerial = static_cast<uint8_t>(KernelTag::TailMultiCoreSplitkMatmul);
    params.m1 = m1t;
    params.n1 = n1t;
    params.k1 = k1t;
    params.blockDim = platformInfo.coreNum;
    // kernelSerial, layoutTagA, layoutTagB, layoutTagC, paddingTagA, paddingTagB, paddingTagC,
    // dtypeA(defalut 0), dtypeB(defalut 0), dtypeC(defalut 0), hasBias(defalut 0).
    params.tilingKey.SetTilingKey(
        kernelSerial, params.layoutTagA, params.layoutTagB, params.layoutTagC, 0, 0, 0,
        static_cast<uint8_t>(params.dTagA), static_cast<uint8_t>(params.dTagB), static_cast<uint8_t>(params.dTagC),
        params.hasBias);
    SetL0Tile(params, platformInfo);
    return true;
}

bool StreamkMatmulHandler(TilingParams &params, PlatformInfo &platformInfo)
{
    uint32_t m1t = 256;
    uint32_t n1t = 256;
    uint32_t k1t = 512 / DataTypeSize[static_cast<uint8_t>(params.dTagA)];
    uint8_t kernelSerial = static_cast<uint8_t>(KernelTag::StreamkMatmul);
    params.m1 = m1t;
    params.n1 = n1t;
    params.k1 = k1t;
    params.blockDim = platformInfo.coreNum;
    // kernelSerial, layoutTagA, layoutTagB, layoutTagC, paddingTagA, paddingTagB, paddingTagC,
    // dtypeA(defalut 0), dtypeB(defalut 0), dtypeC(defalut 0), hasBias(defalut 0).
    params.tilingKey.SetTilingKey(
        kernelSerial, params.layoutTagA, params.layoutTagB, params.layoutTagC, 0, 0, 0,
        static_cast<uint8_t>(params.dTagA), static_cast<uint8_t>(params.dTagB), static_cast<uint8_t>(params.dTagC),
        params.hasBias);
    SetL0Tile(params, platformInfo);
    return true;
}

bool CommonMatmulFixpipeOptiHandler(TilingParams &params, PlatformInfo &platformInfo)
{
    uint8_t kernelSerial = static_cast<uint8_t>(KernelTag::CommonMatmulFixpipeOpti);
    uint32_t taskBlocks = CeilDiv(params.m, params.m1) * CeilDiv(params.n, params.n1);
    params.blockDim = taskBlocks > platformInfo.coreNum ? platformInfo.coreNum : taskBlocks;
    // kernelSerial, layoutTagA, layoutTagB, layoutTagC, paddingTagA, paddingTagB, paddingTagC,
    // dtypeA(defalut 0), dtypeB(defalut 0), dtypeC(defalut 0), hasBias(defalut 0).
    params.tilingKey.SetTilingKey(
        kernelSerial, params.layoutTagA, params.layoutTagB, params.layoutTagC, 0, 0, 0,
        static_cast<uint8_t>(params.dTagA), static_cast<uint8_t>(params.dTagB), static_cast<uint8_t>(params.dTagC),
        params.hasBias);
    SetL0Tile(params, platformInfo);
    return true;
}

bool CommonMxMatmulSingleCoreSplitKHandler(TilingParams &params, PlatformInfo &platformInfo)
{
    uint8_t kernelSerial = static_cast<uint8_t>(KernelTag::CommonMxMatmulSingleCoreSplitK);
    uint32_t taskBlocks = CeilDiv(params.m, params.m1) * CeilDiv(params.n, params.n1);
    params.blockDim = taskBlocks > platformInfo.coreNum ? platformInfo.coreNum : taskBlocks;
    // kernelSerial, layoutTagA, layoutTagB, layoutTagC, paddingTagA, paddingTagB, paddingTagC,
    // dtypeA(defalut 0), dtypeB(defalut 0), dtypeC(defalut 0), hasBias(defalut 0).
    params.tilingKey.SetTilingKey(
        kernelSerial, params.layoutTagA, params.layoutTagB, params.layoutTagC, 0, 0, 0,
        static_cast<uint8_t>(params.dTagA), static_cast<uint8_t>(params.dTagB), static_cast<uint8_t>(params.dTagC),
        params.hasBias);
    SetMxL0Tile(params, platformInfo);
    return true;
}

bool CommonMatmulSingleCoreSplitKHandler(TilingParams &params, PlatformInfo &platformInfo)
{
    uint8_t kernelSerial = static_cast<uint8_t>(KernelTag::CommonMatmulSingleCoreSplitK);
    uint32_t taskBlocks = CeilDiv(params.m, params.m1) * CeilDiv(params.n, params.n1);
    params.blockDim = taskBlocks > platformInfo.coreNum ? platformInfo.coreNum : taskBlocks;
    // kernelSerial, layoutTagA, layoutTagB, layoutTagC, paddingTagA, paddingTagB, paddingTagC,
    // dtypeA(defalut 0), dtypeB(defalut 0), dtypeC(defalut 0), hasBias(defalut 0).
    params.tilingKey.SetTilingKey(
        kernelSerial, params.layoutTagA, params.layoutTagB, params.layoutTagC, 0, 0, 0,
        static_cast<uint8_t>(params.dTagA), static_cast<uint8_t>(params.dTagB), static_cast<uint8_t>(params.dTagC),
        params.hasBias);
    SetL0Tile(params, platformInfo);
    return true;
}

bool CommonMatmulPreloadAsyncHandler(TilingParams &params, PlatformInfo &platformInfo)
{
    uint8_t kernelSerial = static_cast<uint8_t>(KernelTag::CommonMatmulPreloadAsync);
    uint32_t taskBlocks = CeilDiv(params.m, params.m1) * CeilDiv(params.n, params.n1);
    params.blockDim = taskBlocks > platformInfo.coreNum ? platformInfo.coreNum : taskBlocks;
    // kernelSerial, layoutTagA, layoutTagB, layoutTagC, paddingTagA, paddingTagB, paddingTagC,
    // dtypeA(defalut 0), dtypeB(defalut 0), dtypeC(defalut 0), hasBias(defalut 0).
    params.tilingKey.SetTilingKey(
        kernelSerial, params.layoutTagA, params.layoutTagB, params.layoutTagC, 0, 0, 0,
        static_cast<uint8_t>(params.dTagA), static_cast<uint8_t>(params.dTagB), static_cast<uint8_t>(params.dTagC),
        params.hasBias);
    SetL0Tile(params, platformInfo);
    return true;
}

bool CommonMxMatmulPreloadAsyncHandler(TilingParams &params, PlatformInfo &platformInfo)
{
    uint8_t kernelSerial = static_cast<uint8_t>(KernelTag::CommonMxMatmulPreloadAsync);
    uint32_t taskBlocks = CeilDiv(params.m, params.m1) * CeilDiv(params.n, params.n1);
    params.blockDim = taskBlocks > platformInfo.coreNum ? platformInfo.coreNum : taskBlocks;
    // kernelSerial, layoutTagA, layoutTagB, layoutTagC, paddingTagA, paddingTagB, paddingTagC,
    // dtypeA(defalut 0), dtypeB(defalut 0), dtypeC(defalut 0), hasBias(defalut 0).
    params.tilingKey.SetTilingKey(
        kernelSerial, params.layoutTagA, params.layoutTagB, params.layoutTagC, 0, 0, 0,
        static_cast<uint8_t>(params.dTagA), static_cast<uint8_t>(params.dTagB), static_cast<uint8_t>(params.dTagC),
        params.hasBias);
    SetMxL0Tile(params, platformInfo);
    return true;
}

void SetSwizzleParams(TilingParams &tilingParams)
{
    if (tilingParams.m > tilingParams.n) {
        tilingParams.swizzleOffset = 3;
        tilingParams.swizzleDirection = 0;
    } else {
        tilingParams.swizzleOffset = 3;
        tilingParams.swizzleDirection = 1;
    }
}

void SelectKernel(TilingParams &tilingParams, PlatformInfo &platformInfo)
{
    using HandlerPtr = bool (*)(TilingParams &tilingParams, PlatformInfo &platformInfo);
    HandlerPtr handlers[] = {
        &CommonMatmulHandler,
        &MultiCoreSplitkMamtulHandler,
        &CommonMatmulLoadBalanceHandler,
        &TailMultiCoreSplitkMatmulHandler,
        &StreamkMatmulHandler,
        &CommonMatmulFixpipeOptiHandler,
        &CommonMxMatmulHandler,
        &CommonMatmulSingleCoreSplitKHandler,
        &CommonMxMatmulFixpipeOptiHandler,
        &MultiCoreSplitkMxMatmulHandler,
        &TailMultiCoreSplitkMxMatmulHandler,
        &StreamkMxMatmulHandler,
        &CommonMxMatmulLoadBalanceHandler,
        &CommonMatmulPreloadAsyncHandler,
        &CommonMxMatmulPreloadAsyncHandler,
        &CommonMxMatmulSingleCoreSplitKHandler
    };

    // Temporarily store the original layoutTagA and layoutTagB
    uint8_t layoutTagATmp = tilingParams.layoutTagA;
    uint8_t layoutTagBTmp = tilingParams.layoutTagB;
    if (!tilingParams.isMxScale) {
        // When m=1 or n=1, the row-major and column-major matrix layouts are indentical, the matrix can be stored
        // in either format. In such cases, the layout with higher memory transfer bandwidth should be selected.
        if (tilingParams.m == 1 && static_cast<LayoutTag>(tilingParams.layoutTagA) == LayoutTag::TagColumnMajor) {
            tilingParams.layoutTagA = static_cast<uint8_t>(LayoutTag::TagRowMajor);
        }
        if (tilingParams.n == 1 && static_cast<LayoutTag>(tilingParams.layoutTagB) == LayoutTag::TagRowMajor) {
            tilingParams.layoutTagB = static_cast<uint8_t>(LayoutTag::TagColumnMajor);
        }
    }

    handlers[static_cast<uint8_t>(tilingParams.kernelTag)](tilingParams, platformInfo);

    if (!tilingParams.isMxScale) {
        // Restore to the original layout
        tilingParams.layoutTagA = layoutTagATmp;
        tilingParams.layoutTagB = layoutTagBTmp;
    }

    SetSwizzleParams(tilingParams);
}

#endif // BENCHMARK_SELECT_KERNEL_H

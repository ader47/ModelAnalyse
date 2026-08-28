/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BENCHMARK_TOOLS_H
#define BENCHMARK_TOOLS_H

#ifdef ASCENDC_MODULE_OPERATOR_H
#undef inline
#endif

#include <fstream>
#include <iostream>

#include "dynamic_optimized_matmul.h"

size_t GetLen(uint32_t r, uint32_t c, DataTypeTag dTag, LayoutTag lTag)
{
    uint32_t bytePerC0 = 32;
    uint32_t c0NumPerFractal = 16;
    uint32_t elePerC0 = bytePerC0 / DataTypeSize[static_cast<uint8_t>(dTag)];
    if (lTag == LayoutTag::TagzN) {
        uint32_t roundR = (r + c0NumPerFractal - 1) / c0NumPerFractal * c0NumPerFractal;
        uint32_t roundC = (c + elePerC0 - 1) / elePerC0 * elePerC0;
        return static_cast<size_t>(roundR) * roundC;
    } else if (lTag == LayoutTag::TagnZ) {
        uint32_t roundR = (r + elePerC0 - 1) / elePerC0 * elePerC0;
        uint32_t roundC = (c + c0NumPerFractal - 1) / c0NumPerFractal * c0NumPerFractal;
        return static_cast<size_t>(roundR) * roundC;
    } else {
        return static_cast<size_t>(r) * c;
    }
}

LayoutTag StringToLayoutTag(const std::string& str)
{
    if (str == "RowMajor" || str == "0") return LayoutTag::TagRowMajor;
    if (str == "ColumnMajor" || str == "1") return LayoutTag::TagColumnMajor;
    if (str == "zN" || str == "2") return LayoutTag::TagzN;
    if (str == "nZ" || str == "3") return LayoutTag::TagnZ;
    return LayoutTag::TagRowMajor;
}

DataTypeTag StringToDataTypeTag(const std::string& str)
{
    if (str == "half" || str == "0") return DataTypeTag::TagHalf;
    if (str == "float" || str == "1") return DataTypeTag::TagFloat;
    if (str == "bfloat16_t" || str == "2") return DataTypeTag::TagBFloat16_t;
    if (str == "float8_e4m3_t" || str == "3") return DataTypeTag::TagFloat8_e4m3_t;
    if (str == "float8_e5m2_t" || str == "4") return DataTypeTag::TagFloat8_e5m2_t;
    if (str == "int8_t" || str == "5") return DataTypeTag::TagInt8_t;
    if (str == "int32_t" || str == "6") return DataTypeTag::TagInt32_t;
    if (str == "float4_e2m1_t" || str == "7") return DataTypeTag::TagFloat4_e2m1_t;
    if (str == "float8_e8m0_t" || str == "8") return DataTypeTag::TagFloat8_e8m0_t;
    return DataTypeTag::TagHalf;
}

KernelTag StringToKernelTag(const std::string& str)
{
    if (str == "CommonMatmul") return KernelTag::CommonMatmul;
    if (str == "MultiCoreSplitkMatmul") return KernelTag::MultiCoreSplitkMatmul;
    if (str == "CommonMatmulLoadBalance") return KernelTag::CommonMatmulLoadBalance;
    if (str == "TailMultiCoreSplitkMatmul") return KernelTag::TailMultiCoreSplitkMatmul;
    if (str == "StreamkMatmul") return KernelTag::StreamkMatmul;
    if (str == "CommonMatmulFixpipeOpti") return KernelTag::CommonMatmulFixpipeOpti;
    if (str == "CommonMxMatmul") return KernelTag::CommonMxMatmul;
    if (str == "CommonMatmulSingleCoreSplitK") return KernelTag::CommonMatmulSingleCoreSplitK;
    if (str == "CommonMxMatmulFixpipeOpti") return KernelTag::CommonMxMatmulFixpipeOpti;
    if (str == "MultiCoreSplitkMxMatmul") return KernelTag::MultiCoreSplitkMxMatmul;
    if (str == "TailMultiCoreSplitkMxMatmul") return KernelTag::TailMultiCoreSplitkMxMatmul;
    if (str == "StreamkMxMatmul") return KernelTag::StreamkMxMatmul;
    if (str == "CommonMatmulPreloadAsync") return KernelTag::CommonMatmulPreloadAsync;
    if (str == "CommonMxMatmulPreloadAsync") return KernelTag::CommonMxMatmulPreloadAsync;
    if (str == "CommonMxMatmulLoadBalance") return KernelTag::CommonMxMatmulLoadBalance;
    if (str == "CommonMxMatmulSingleCoreSplitK") return KernelTag::CommonMxMatmulSingleCoreSplitK;
    return KernelTag::CommonMatmul;
}

inline bool IsMxScale(KernelTag tag)
{
    switch (tag) {
        case KernelTag::CommonMxMatmul:
        case KernelTag::CommonMxMatmulFixpipeOpti:
        case KernelTag::MultiCoreSplitkMxMatmul:
        case KernelTag::TailMultiCoreSplitkMxMatmul:
        case KernelTag::StreamkMxMatmul:
        case KernelTag::CommonMxMatmulPreloadAsync:
        case KernelTag::CommonMxMatmulLoadBalance:
        case KernelTag::CommonMxMatmulSingleCoreSplitK:
            return true;
        case KernelTag::CommonMatmul:
        case KernelTag::MultiCoreSplitkMatmul:
        case KernelTag::CommonMatmulLoadBalance:
        case KernelTag::TailMultiCoreSplitkMatmul:
        case KernelTag::StreamkMatmul:
        case KernelTag::CommonMatmulFixpipeOpti:
        case KernelTag::CommonMatmulSingleCoreSplitK:
        case KernelTag::CommonMatmulPreloadAsync:
            return false;
    }
    return false;
}

/**
 * Function for read file.
 */
inline bool ReadBin(const std::string &filePath, void *buffer, size_t bufferSize)
{
    if (buffer == nullptr) {
        printf("Read file %s failed. Buffer is nullptr.\n", filePath.c_str());
        return false;
    }

    // Open file
    std::ifstream fd(filePath, std::ios::binary);
    if (!fd) {
        printf("Open file failed. path = %s.\n", filePath.c_str());
        return false;
    }

    // Load file data in buffer
    std::filebuf *buf = fd.rdbuf();
    size_t size = buf->pubseekoff(0, std::ios::end, std::ios::in);
    if (size == 0) {
        printf("File %s size is 0\n", filePath.c_str());
        return false;
    }
    if (size > bufferSize) {
        printf("File %s size is larger than buffer size.\n", filePath.c_str());
        return false;
    }
    buf->pubseekpos(0, std::ios::in);
    buf->sgetn(static_cast<char *>(buffer), size);
    return true;
}

inline bool WriteBin(const std::string &filePath, const void *buffer, size_t size)
{
    if (buffer == nullptr) {
        printf("Write file failed. Buffer is nullptr.");
        return false;
    }

    std::ofstream fd(filePath, std::ios::binary);
    if (!fd) {
        printf("Open file failed. path = %s", filePath.c_str());
        return false;
    }

    fd.write(static_cast<const char *>(buffer), size);
    if (!fd) {
        printf("Write file failed.");
        return false;
    }
    return true;
}

#endif // BENCHMARK_TOOLS_H

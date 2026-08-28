/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "catlass/catlass.hpp"
#include "helper.hpp"
#include "tools.h"
#include "csv.h"
#include "dynamic_optimized_matmul.h"

std::string dataPath = "../../data";

void Run(aclrtStream &stream, uint32_t m, uint32_t n, uint32_t k, LayoutTag layoutTagA, LayoutTag layoutTagB,
    DataTypeTag dTagA, DataTypeTag dTagB, DataTypeTag dTagC, KernelTag kernelTag,
    bool isCheckAccur, PlatformInfo &platformInfo)
{
    LayoutTag layoutTagC = LayoutTag::TagRowMajor;
    TilingParams tilingParams{
        m, n, k, layoutTagA, layoutTagB, layoutTagC, dTagA, dTagB, dTagC, kernelTag, IsMxScale(kernelTag)};
    DoTilingAndSelectKernel(tilingParams, platformInfo);
    std::cout << "---BATCH_TEST_MARKER---" << std::endl;
    PrintTilingParams(tilingParams, platformInfo);

    uint32_t mxScaleK = CeilDiv<Catlass::MX_SCALE_GROUP_NUM>(k);
    uint32_t mxScaleAlignedK = RoundUp<2>(mxScaleK);

    size_t lenA = GetLen(m, k, dTagA, layoutTagA);
    size_t lenB = GetLen(k, n, dTagB, layoutTagB);
    size_t lenC = GetLen(m, n, dTagC, layoutTagC);
    size_t lenScaleA = GetLen(m, mxScaleAlignedK, dTagA, layoutTagA);
    size_t lenScaleB = GetLen(mxScaleAlignedK, n, dTagB, layoutTagB);

    size_t sizeA = lenA * DataTypeSize[static_cast<uint8_t>(dTagA)];
    size_t sizeB = lenB * DataTypeSize[static_cast<uint8_t>(dTagB)];
    size_t sizeC = lenC * DataTypeSize[static_cast<uint8_t>(dTagC)];
    size_t sizeScaleA = lenScaleA;
    size_t sizeScaleB = lenScaleB;

    uint8_t *dA, *dB, *dC, *dW = nullptr, *dTilingParams;
    uint8_t *dScaleA = nullptr, *dScaleB = nullptr;

    ACL_CHECK(aclrtMalloc((void **)&dA, sizeA, ACL_MEM_MALLOC_HUGE1G_ONLY));
    ACL_CHECK(aclrtMalloc((void **)&dB, sizeB, ACL_MEM_MALLOC_HUGE1G_ONLY));
    ACL_CHECK(aclrtMalloc((void **)&dC, sizeC, ACL_MEM_MALLOC_HUGE1G_ONLY));
    ACL_CHECK(aclrtMalloc((void **)&dTilingParams, sizeof(TilingParams), ACL_MEM_MALLOC_HUGE_FIRST));
    if (tilingParams.isMxScale) {
        ACL_CHECK(aclrtMalloc((void **)&dScaleA, sizeScaleA, ACL_MEM_MALLOC_HUGE_FIRST));
        ACL_CHECK(aclrtMalloc((void **)&dScaleB, sizeScaleB, ACL_MEM_MALLOC_HUGE_FIRST));
    }

    void *hA = nullptr, *hB = nullptr, *hC = nullptr;
    void *hScaleA = nullptr, *hScaleB = nullptr;
    if (isCheckAccur) {
        ACL_CHECK(aclrtMallocHost(&hA, sizeA));
        ReadBin(dataPath + "/hA.bin", hA, sizeA);
        ACL_CHECK(aclrtMemcpy(dA, sizeA, hA, sizeA, ACL_MEMCPY_HOST_TO_DEVICE));

        ACL_CHECK(aclrtMallocHost(&hB, sizeB));
        ReadBin(dataPath + "/hB.bin", hB, sizeB);
        ACL_CHECK(aclrtMemcpy(dB, sizeB, hB, sizeB, ACL_MEMCPY_HOST_TO_DEVICE));

        if (tilingParams.isMxScale) {
            ACL_CHECK(aclrtMallocHost(&hScaleA, sizeScaleA));
            ReadBin(dataPath + "/hScaleA.bin", hScaleA, sizeScaleA);
            ACL_CHECK(aclrtMemcpy(dScaleA, sizeScaleA, hScaleA, sizeScaleA, ACL_MEMCPY_HOST_TO_DEVICE));

            ACL_CHECK(aclrtMallocHost(&hScaleB, sizeScaleB));
            ReadBin(dataPath + "/hScaleB.bin", hScaleB, sizeScaleB);
            ACL_CHECK(aclrtMemcpy(dScaleB, sizeScaleB, hScaleB, sizeScaleB, ACL_MEMCPY_HOST_TO_DEVICE));
        }
    }

    size_t workspaceSize = DynamicOptimizedMatmulGetWorkspace(tilingParams);
    if (workspaceSize > 0) {
        ACL_CHECK(aclrtMalloc((void **)&dW, workspaceSize, ACL_MEM_MALLOC_HUGE1G_ONLY));
    }
    ACL_CHECK(aclrtMemcpy(
        dTilingParams, sizeof(TilingParams), &tilingParams, sizeof(TilingParams), ACL_MEMCPY_HOST_TO_DEVICE));

    if (tilingParams.isMxScale) {
        ExecuteDynamicOptimizedMatmul(stream, dScaleA, dA, dScaleB, dB, dC, dW, dTilingParams, tilingParams);
    } else {
        ExecuteDynamicOptimizedMatmul(stream, dA, dB, dC, dW, dTilingParams, tilingParams);
    }
    ACL_CHECK(aclrtSynchronizeStream(stream));

    if (isCheckAccur) {
        ACL_CHECK(aclrtMallocHost(&hC, sizeC));
        ACL_CHECK(aclrtMemcpy(hC, sizeC, dC, sizeC, ACL_MEMCPY_DEVICE_TO_HOST));
        WriteBin(dataPath + "/hC.bin", hC, sizeC);

        ACL_CHECK(aclrtFreeHost(hA));
        ACL_CHECK(aclrtFreeHost(hB));
        ACL_CHECK(aclrtFreeHost(hC));

        if (tilingParams.isMxScale) {
            ACL_CHECK(aclrtFreeHost(hScaleA));
            ACL_CHECK(aclrtFreeHost(hScaleB));
        }
    }

    ACL_CHECK(aclrtFree(dA));
    ACL_CHECK(aclrtFree(dB));
    ACL_CHECK(aclrtFree(dC));
    ACL_CHECK(aclrtFree(dTilingParams));
    if (tilingParams.isMxScale) {
        ACL_CHECK(aclrtFree(dScaleA));
        ACL_CHECK(aclrtFree(dScaleB));
    }
    if (workspaceSize > 0) {
        ACL_CHECK(aclrtFree(dW));
    }
}

int main(int argc, const char **argv)
{
    const uint32_t deviceId = std::atoi(argv[argc - 1]);
    ACL_CHECK(aclrtSetDevice(deviceId));
    ACL_CHECK(aclInit(nullptr));
    aclrtStream stream;
    ACL_CHECK(aclrtCreateStream(&stream));

    PlatformInfo platformInfo;

    bool isCheckAccur = false;
    const uint32_t CSV_PARAMS_NUM = 5;
    const uint32_t ACCUR_CHECK_PARAMS_NUM = 12;
    if (argc == CSV_PARAMS_NUM) {
        csv::Document doc("" + std::string(argv[1]));
        int rowCount = doc.GetRowCount();
        int startIndex = std::atoi(argv[2]);
        int endIndex = std::atoi(argv[3]);
        for (int i = startIndex; i < endIndex; ++i) {
            uint32_t m = doc.GetCell<uint32_t>("M", i);
            uint32_t n = doc.GetCell<uint32_t>("N", i);
            uint32_t k = doc.GetCell<uint32_t>("K", i);
            LayoutTag layoutTagA = StringToLayoutTag(doc.GetCell<std::string>("LayoutTagA", i));
            LayoutTag layoutTagB = StringToLayoutTag(doc.GetCell<std::string>("LayoutTagB", i));
            DataTypeTag dTagA = StringToDataTypeTag(doc.GetCell<std::string>("DTagA", i));
            DataTypeTag dTagB = StringToDataTypeTag(doc.GetCell<std::string>("DTagB", i));
            DataTypeTag dTagC = StringToDataTypeTag(doc.GetCell<std::string>("DTagC", i));
            KernelTag kernelTag = StringToKernelTag(doc.GetCell<std::string>("KernelTag", i));
            Run(stream, m, n, k, layoutTagA, layoutTagB, dTagA, dTagB, dTagC, kernelTag, isCheckAccur, platformInfo);
        }
    } else {
        uint32_t m = std::atoi(argv[1]);
        uint32_t n = std::atoi(argv[2]);
        uint32_t k = std::atoi(argv[3]);
        LayoutTag layoutTagA = StringToLayoutTag(std::string(argv[4]));
        LayoutTag layoutTagB = StringToLayoutTag(std::string(argv[5]));
        DataTypeTag dTagA = StringToDataTypeTag(std::string(argv[6]));
        DataTypeTag dTagB = StringToDataTypeTag(std::string(argv[7]));
        DataTypeTag dTagC = StringToDataTypeTag(std::string(argv[8]));
        KernelTag kernelTag = StringToKernelTag(std::string(argv[9]));
        if (argc == ACCUR_CHECK_PARAMS_NUM) {
            isCheckAccur = std::atoi(argv[10]);
        }
        Run(stream, m, n, k, layoutTagA, layoutTagB, dTagA, dTagB, dTagC, kernelTag, isCheckAccur, platformInfo);
    }

    ACL_CHECK(aclrtDestroyStream(stream));
    ACL_CHECK(aclrtResetDevice(deviceId));
    ACL_CHECK(aclFinalize());
}

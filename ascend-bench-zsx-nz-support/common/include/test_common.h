/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef TEST_COMMON_H
#define TEST_COMMON_H

#include <iostream>
#include <string>
#include <vector>
#include <map>
#include <cstdlib>
#include "acl/acl.h"
#include "acl/acl_rt.h"
#include "kernel_utils_v2.h"
#include "data_utils.h"
#include <json.hpp>

// Ascend 环境管理 RAII (保持不变)
class AscendEnv {
public:
    AscendEnv(int devId) : deviceId(devId)
    {
        aclInit(nullptr);
        rtError_t error = rtSetDevice(deviceId);
        if (error) {
            printf("set device: error=%d\n", error);
        } else {
            printf("##### set device %d success ####\n\n", deviceId);
        }
    }
    ~AscendEnv()
    {
        rtDeviceReset(deviceId);
        aclFinalize();
    }
private:
    int deviceId;
};

// ---------------- 新增：将运行参数封装为配置对象 ----------------
struct KernelRunConfig {
    rtStream_t stream;
    void* funcName;
    uint32_t blockDim;
    std::string testType;          // "func" or "prof"
    std::string inputLocation;     // "hbm" or "l2"
    void* mainInputHbm = nullptr;  // 用于性能测试时的 Cache 清理
    size_t mainInputByteSize = 0;  // 用于性能测试时的 Cache 清理
    uint32_t totalRuns = 1000;     // 可选：将硬编码的循环次数提取出来
    uint32_t warmupRuns = 5;       // 可选：将热身次数提取出来
};

// ---------------- 优化：RunKernel 现缩减为 2 个参数 ----------------
template<typename KernelArgsType>
void RunKernel(const KernelRunConfig& config, KernelArgsType& kernelArgs)
{
    rtError_t error;
    aclError aclerr;

    // 分配 Cache 清理相关的内存
    void *cacheCleanHost = nullptr;
    error = aclrtMalloc((void **)&cacheCleanHost, config.mainInputByteSize, ACL_MEM_MALLOC_HUGE_FIRST);
    EXPECT_EQ(error, RT_ERROR_NONE);
    aclerr = aclrtMemset(cacheCleanHost, config.mainInputByteSize, 1, config.mainInputByteSize);
    EXPECT_EQ(aclerr, ACL_SUCCESS);

    if (config.testType == "prof") { // 测性能
        // Warmup
        for (uint32_t i = 0; i < config.warmupRuns; i++) {
            error = rtKernelLaunch((void *)config.funcName, config.blockDim, &kernelArgs,
                                   sizeof(kernelArgs), NULL, config.stream);
            EXPECT_EQ(error, RT_ERROR_NONE);
        }
        error = rtStreamSynchronize(config.stream);
        EXPECT_EQ(error, RT_ERROR_NONE);

        // Profiling
        for (uint32_t i = config.warmupRuns; i < config.totalRuns; ++i) {
            if (i > config.warmupRuns && (config.inputLocation == "hbm") && config.mainInputHbm != nullptr) {
                aclerr = aclrtMemcpyAsync(config.mainInputHbm, config.mainInputByteSize, cacheCleanHost,
                                          config.mainInputByteSize, ACL_MEMCPY_DEFAULT, config.stream);
                EXPECT_EQ(aclerr, ACL_SUCCESS);
                error = rtStreamSynchronize(config.stream);
                EXPECT_EQ(error, RT_ERROR_NONE);
            }
            
            error = rtKernelLaunch((void *)config.funcName, config.blockDim, &kernelArgs,
                                   sizeof(kernelArgs), NULL, config.stream);
            EXPECT_EQ(error, RT_ERROR_NONE);
            error = rtStreamSynchronize(config.stream);
            EXPECT_EQ(error, RT_ERROR_NONE);
        }
    } else { // 测功能
        error = rtKernelLaunch((void *)config.funcName, config.blockDim, &kernelArgs,
                               sizeof(kernelArgs), NULL, config.stream);
        EXPECT_EQ(error, RT_ERROR_NONE);
        error = rtStreamSynchronize(config.stream);
        EXPECT_EQ(error, RT_ERROR_NONE);
    }

    rtFree(cacheCleanHost);
}

#endif // TEST_COMMON_H
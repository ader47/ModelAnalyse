/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <json.hpp>
#include "kernel_utils_v2.h"
#include "data_utils.h"
#include "test_common.h"

using namespace std;

struct RmsNormArgs {
    void *input1Device;
    void *input2Device;
    void *output1Device;
    uint32_t rowNum;
    uint32_t colNum;
    uint32_t blockNum;
} ;

void RunRmsNormTest(nlohmann::json cfg_global)
{
    // 1. 获取参数
    uint32_t blockNum = cfg_global["block_num"];
    uint32_t rowNum   = cfg_global["row_num"];
    uint32_t colNum   = cfg_global["col_num"];
    uint32_t ubReuse   = cfg_global["ub_reuse"];
    
    // 2. 准备内核名称与二进制
    string funcName = (ubReuse == 1) ? "rmsnorm_ubreuse" : "rmsnorm_ubnotreuse";
    std::string binBuffer = "";
    RegisterBinaryKernel(funcName, "./op/rmsnorm.cpp.o", binBuffer);
    cout << funcName << endl;
    // 3. 分配 HBM 内存
    uint32_t dataLen = rowNum * colNum;

    size_t inputByteSize = dataLen * sizeof(uint16_t);
    size_t GAMMAByteSize = colNum * sizeof(float);
    size_t outputByteSize = dataLen * sizeof(uint16_t);

    rtStream_t stream;
    rtStreamCreate(&stream, 0);

    void *inHbm = nullptr;
    void *gammaHbm = nullptr;
    void *outHbm = nullptr;
    EXPECT_EQ(aclrtMalloc(&inHbm, inputByteSize, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);
    EXPECT_EQ(aclrtMalloc(&gammaHbm, GAMMAByteSize, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);
    EXPECT_EQ(aclrtMalloc(&outHbm, outputByteSize, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);

    // 4. 加载数据
    rtError_t error;
    string buf1;
    string buf2;
    ReadFile("./input/input_x.bin", inputByteSize, buf1, inputByteSize);
    ReadFile("./input/input_gamma.bin", GAMMAByteSize, buf2, GAMMAByteSize);
    EXPECT_EQ(aclrtMemcpy(inHbm, buf1.size(), buf1.data(), buf1.size(), ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS);
    EXPECT_EQ(aclrtMemcpy(gammaHbm, buf2.size(), buf2.data(), buf2.size(), ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS);

    // 5. 组装配置与执行

    RmsNormArgs kernelArgs {inHbm, gammaHbm, outHbm, rowNum, colNum, blockNum};
    KernelRunConfig config;
    config.stream            = stream;
    config.funcName          = (void*)funcName.c_str();
    config.blockDim          = blockNum;
    config.testType          = cfg_global["test_mode"];
    config.inputLocation     = cfg_global["input_location"];
    config.mainInputHbm      = inHbm;
    config.mainInputByteSize = inputByteSize;
    
    RunKernel(config, kernelArgs);

    // 6. 结果写回与释放
    vector<uint16_t> hostOut(dataLen);
    aclrtMemcpy(hostOut.data(), outputByteSize, outHbm, outputByteSize, ACL_MEMCPY_DEVICE_TO_HOST);

    WriteFile("./output/output_y.bin", hostOut.data(), outputByteSize);

    rtFree(inHbm);
    rtFree(gammaHbm);
    rtFree(outHbm);
    rtStreamDestroy(stream);
}

int main(int argc, char* argv[])
{
    std::ifstream file(argv[1]);
    nlohmann::json cfg_global;
    file >> cfg_global;
    AscendEnv env(cfg_global["device_id"]);
    RunRmsNormTest(cfg_global);
    return 0;
}

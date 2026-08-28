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

struct RmsNormTransposeArgs {
    void *input1Device;
    void *input2Device;
    void *output1Device;
    uint32_t rowNum;
    uint32_t dim3Len;
    uint32_t colNum;
    uint32_t blockNum;
};

void RunRmsNormTransposeTest(nlohmann::json cfg_global)
{
    // 1. 获取参数
    uint32_t blockNum = cfg_global["block_num"];
    uint32_t rowNum   = cfg_global["row_num"];
    uint32_t colNum   = cfg_global["col_num"];
    uint32_t ubReuse   = cfg_global["ub_reuse"];
    uint32_t dim3Len   = cfg_global["dim3_len"];

    string funcName = (ubReuse == 1) ? "rmsnorm_transpose_fuse_ubreuse" : "rmsnorm_transpose_fuse_ubnotreuse";
    std::string binBuffer = "";
    RegisterBinaryKernel(funcName, "./op/rmsnorm_transpose_fuse.cpp.o", binBuffer);
    cout << funcName << endl;
    uint32_t dataLen = rowNum * colNum;
    size_t inputByteSize = dataLen * sizeof(uint16_t);
    size_t GAMMAByteSize = colNum * sizeof(float);
    size_t outputByteSize = dataLen * sizeof(uint16_t);

    void *inHbm = nullptr;
    void *gammaHbm = nullptr;
    void *outHbm = nullptr;
    EXPECT_EQ(aclrtMalloc(&inHbm, inputByteSize, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);
    EXPECT_EQ(aclrtMalloc(&gammaHbm, GAMMAByteSize, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);
    EXPECT_EQ(aclrtMalloc(&outHbm, outputByteSize, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);

    // 加载与拷贝数据
    string b1;
    string b2;
    ReadFile("./input/input_x.bin", inputByteSize, b1, inputByteSize);
    ReadFile("./input/input_gamma.bin", GAMMAByteSize, b2, GAMMAByteSize);
    EXPECT_EQ(aclrtMemcpy(inHbm, b1.size(), b1.data(), b1.size(), ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS);
    EXPECT_EQ(aclrtMemcpy(gammaHbm, b2.size(), b2.data(), b2.size(), ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS);

    rtStream_t stream;
    rtStreamCreate(&stream, 0);

    RmsNormTransposeArgs kArgs = {inHbm, gammaHbm, outHbm, rowNum, dim3Len, colNum, blockNum};
    
    KernelRunConfig cfg;
    cfg.stream            = stream;
    cfg.funcName     = (void*)funcName.c_str();
    cfg.blockDim          = blockNum;
    cfg.testType          = cfg_global["test_mode"];
    cfg.inputLocation     = cfg_global["input_location"];
    cfg.mainInputHbm      = inHbm;
    cfg.mainInputByteSize = inputByteSize;

    RunKernel(cfg, kArgs);

    vector<uint16_t> hOut(dataLen);
    aclrtMemcpy(hOut.data(), outputByteSize, outHbm, outputByteSize, ACL_MEMCPY_DEVICE_TO_HOST);
    WriteFile("./output/output_y.bin", hOut.data(), outputByteSize);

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
    RunRmsNormTransposeTest(cfg_global);
    return 0;
}

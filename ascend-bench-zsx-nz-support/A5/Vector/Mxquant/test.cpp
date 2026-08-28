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

constexpr int GRANU = 32;
constexpr int FOURTOEIGHT = 2;

struct MxQuantArgs {
    void *inputDevice;
    void *outputDevice;
    void *outScaleDevice;
    uint32_t rowNum;
    uint32_t colNum;
};

void RunMxQuantTest(nlohmann::json cfg_global)
{
    aclError aclerr;
    uint32_t blockNum = cfg_global["block_num"];
    uint32_t rowNum   = cfg_global["row_num"];
    uint32_t colNum   = cfg_global["col_num"];
    string inDtype    = cfg_global["input_dtype"];
    string outDtype   = cfg_global["output_dtype"];
    string qType      = cfg_global["quant_type"];

    string funcName = "mxquant_" + inDtype + "_" + outDtype + "_" + qType;
    std::cout << funcName << std::endl;
    std::string binBuffer = "";
    std::string ret = RegisterBinaryKernel(funcName, "./op/mxquant.cpp.o", binBuffer);
    if (ret != "true") {
        printf("RegisterBinaryKernel Failed!\n");
        return;
    }
    uint32_t totalLen = rowNum * colNum;
    size_t inSize = static_cast<size_t>(totalLen) * 2; // float16
    size_t outSize = (outDtype == "float4_e2m1x2_t") ? totalLen / 2 : totalLen;
    size_t scaleSize = (totalLen / 32); // GRANU=32

    void *inHbm;
    void *outHbm;
    void *scaleHbm;
    EXPECT_EQ(aclrtMalloc(&inHbm, inSize, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);
    EXPECT_EQ(aclrtMalloc(&outHbm, outSize, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);
    EXPECT_EQ(aclrtMalloc(&scaleHbm, scaleSize, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);

    string b1;
    ReadFile("./input/input_x.bin", inSize, b1, inSize);
    aclrtMemcpy(inHbm, b1.size(), b1.data(), b1.size(), ACL_MEMCPY_HOST_TO_DEVICE);

    rtStream_t stream;
    rtStreamCreate(&stream, 0);

    MxQuantArgs kArgs = {inHbm, outHbm, scaleHbm, rowNum, colNum};

    KernelRunConfig cfg;
    cfg.stream            = stream;
    cfg.funcName     = (void*)(funcName.c_str());
    cfg.blockDim          = blockNum;
    cfg.testType          = cfg_global["test_mode"];
    cfg.inputLocation     = cfg_global["input_location"];
    cfg.mainInputHbm      = inHbm;
    cfg.mainInputByteSize = inSize;

    RunKernel(cfg, kArgs);

    // 结果拷贝逻辑 (由于比较固定，未封装)
    vector<uint8_t> hOut(outSize);
    vector<uint8_t> hScale(scaleSize);
    EXPECT_EQ(aclrtMemcpy(hOut.data(), outSize, outHbm, outSize, ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);
    EXPECT_EQ(aclrtMemcpy(hScale.data(), scaleSize, scaleHbm, scaleSize, ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);
    WriteFile("./output/output_z.bin", hOut.data(), outSize);
    WriteFile("./output/output_scale.bin", hScale.data(), scaleSize);

    rtFree(inHbm);
    rtFree(outHbm);
    rtFree(scaleHbm);
    rtStreamDestroy(stream);
}

int main(int argc, char* argv[])
{
    std::ifstream file(argv[1]);
    nlohmann::json cfg_global;
    file >> cfg_global;
    AscendEnv env(cfg_global["device_id"]);
    RunMxQuantTest(cfg_global);
    return 0;
}

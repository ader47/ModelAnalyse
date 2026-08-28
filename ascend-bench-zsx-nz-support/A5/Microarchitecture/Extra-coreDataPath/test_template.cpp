/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */


#include <acl/acl.h>
#include <cstdlib>
#include <cassert>
#include <fstream>
#include <iostream>
#include <vector>
#include "experiment/runtime/runtime/rt.h"
#include "test_template.h"

using namespace std;
static inline size_t Align32b(size_t dataLen)
{
    if (dataLen <= 0) {
        return BLOCK_32B;
    }
    return (((dataLen - 1) / BLOCK_32B) + 1) * BLOCK_32B;
}

char *ReadBinFile(const char *fileName, uint32_t *fileSize)
{
    std::filebuf *pbuf;
    std::ifstream filestr;
    size_t size;
    filestr.open(fileName, std::ios::binary);
    if (!filestr) {
        printf("cannot open file: %s\n", fileName);
        return nullptr;
    }
    pbuf = filestr.rdbuf();
    size = pbuf->pubseekoff(0, std::ios::end, std::ios::in);
    pbuf->pubseekpos(0, std::ios::in);
    char *buffer = new char[size];
    if (buffer == nullptr) {
        printf("read file failed\n");
        return nullptr;
    }
    pbuf->sgetn(buffer, size);
    *fileSize = size;
    filestr.close();
    return buffer;
}

std::string RegisterBinaryKernel(const char *funcName, const char *binFile, char **buffer)
{
    rtDevBinary_t binary;
    void *binHandle = nullptr;

    uint32_t bufferSize = 0;
    *buffer = ReadBinFile(binFile, &bufferSize);
    if (*buffer == nullptr) {
    printf("readBinFile failed\n");
        return "readBinFile failed";
    }

    binary.data = *buffer;
    binary.length = bufferSize;
    binary.magic = RT_DEV_BINARY_MAGIC_ELF;
    if (CORE_TYPE == "vec") {
        binary.magic = RT_DEV_BINARY_MAGIC_ELF_AIVEC;
    }

    binary.version = 0;
    rtError_t rtRet = rtDevBinaryRegister(&binary, &binHandle);
    if (rtRet != RT_ERROR_NONE) {
    printf("rtDevBinaryRegister failed: %d.\n", rtRet);
        return "rtDevBinaryRegister failed!";
    }

    rtRet = rtFunctionRegister(binHandle, funcName, funcName, (void *)funcName, 0);
    if (rtRet != RT_ERROR_NONE) {
        printf("rtFunctionRegister failed: %d\n", rtRet);
        return "rtFunctionRegister failed!";
    }

    return "true";
}

/**
 * @brief 各指令类别的封装子函数
 */

// 1. 通用控制参数赋值
void FillCommonArgs(KernelArgs &args, char **argv)
{
    args.blockDim             = std::stoi(argv[IDX_BLOCK_DIM]);
    args.intrinsicRepeatTimes = std::stoi(argv[IDX_REPEAT_TIMES]);
    args.addrOffst            = std::stoi(argv[IDX_ADDR_OFFSET]);
}

// 2. GmToL1 参数赋值
void FillGmToL1Args(GmToL1Args &l1, char **argv)
{
    l1.burst_num           = std::stoi(argv[IDX_G2L1_BURST_NUM]);
    l1.burst_len           = std::stoi(argv[IDX_G2L1_BURST_LEN]);
    l1.left_padding_count  = std::stoi(argv[IDX_G2L1_LEFT_PAD]);
    l1.right_padding_count = std::stoi(argv[IDX_G2L1_RIGHT_PAD]);
    l1.data_select_bit     = std::stoi(argv[IDX_G2L1_DATA_SEL]);
    l1.l2_cache_ctl        = std::stoi(argv[IDX_G2L1_L2_CTL]);
    l1.burst_src_stride    = std::stoi(argv[IDX_G2L1_SRC_STRIDE]);
    l1.burst_dst_stride    = std::stoi(argv[IDX_G2L1_DST_STRIDE]);
}
    
// 3. GmToUb (Global Memory to Unified Buffer) 参数赋值
void FillGmToUbArgs(GmToUbArgs &ub, char **argv)
{
    ub.burst_num           = std::stoi(argv[IDX_G2U_BURST_NUM]);
    ub.burst_len           = std::stoi(argv[IDX_G2U_BURST_LEN]);
    ub.left_padding_count  = std::stoi(argv[IDX_G2U_LEFT_PAD]);
    ub.right_padding_count = std::stoi(argv[IDX_G2U_RIGHT_PAD]);
    ub.data_select_bit     = std::stoi(argv[IDX_G2U_DATA_SEL]);
    ub.l2_cache_ctl        = std::stoi(argv[IDX_G2U_L2_CTL]);
    ub.burst_src_stride    = std::stoi(argv[IDX_G2U_SRC_STRIDE]);
    ub.burst_dst_stride    = std::stoi(argv[IDX_G2U_DST_STRIDE]);
}

// 4. L0CToGm (L0C Cache to Global Memory) 参数赋值
void FillL0CToGmArgs(L0CToGmArgs &l0c, char **argv)
{
    l0c.n_size                = std::stoi(argv[IDX_L02G_N_SIZE]);
    l0c.m_size                = std::stoi(argv[IDX_L02G_M_SIZE]);
    l0c.loop_dst_stride       = std::stoi(argv[IDX_L02G_DST_STRIDE]);
    l0c.loop_src_stride       = std::stoi(argv[IDX_L02G_SRC_STRIDE]);
    l0c.l2_cache_ctl          = std::stoi(argv[IDX_L02G_L2_CTL]);
    l0c.clip_relu_pre         = std::stoi(argv[IDX_L02G_CLIP_PRE]);
    l0c.unit_flag_ctl         = std::stoi(argv[IDX_L02G_UNIT_FLAG]);
    l0c.quant_pre             = std::stoi(argv[IDX_L02G_QUANT_PRE]);
    l0c.relu_pre              = std::stoi(argv[IDX_L02G_RELU_PRE]);
    l0c.split_en              = std::stoi(argv[IDX_L02G_SPLIT_EN]);
    l0c.NZ2ND_en              = std::stoi(argv[IDX_L02G_NZ2ND_EN]);
    l0c.quant_post            = std::stoi(argv[IDX_L02G_QUANT_POST]);
    l0c.relu_post             = std::stoi(argv[IDX_L02G_RELU_POST]);
    l0c.clip_relu_post        = std::stoi(argv[IDX_L02G_CLIP_POST]);
    l0c.loop_enhance_en       = std::stoi(argv[IDX_L02G_LOOP_ENHANCE]);
    l0c.eltwise_op            = std::stoi(argv[IDX_L02G_ELTWISE_OP]);
    l0c.eltwise_antq_en       = std::stoi(argv[IDX_L02G_ELTWISE_ANTQ]);
    l0c.loop_enhance_merge_en = std::stoi(argv[IDX_L02G_MERGE_EN]);
    l0c.C0_pad_en             = std::stoi(argv[IDX_L02G_C0_PAD]);
    l0c.wino_post_en          = std::stoi(argv[IDX_L02G_WINO_POST]);
    l0c.broadcast_en          = std::stoi(argv[IDX_L02G_BROADCAST]);
    l0c.NZ2DN_en              = std::stoi(argv[IDX_L02G_NZ2DN_EN]);
}

// 5. GmToL1Nd2Nz 参数赋值
void FillGmToL1Nd2NzArgs(GmToL1Nd2NzArgs &nd2nz, char **argv)
{
    nd2nz.loop1_src_stride   = std::stoi(argv[IDX_G2L1NZ_L1_SRC_STRIDE]);
    nd2nz.l2_cache_ctrl_mode = std::stoi(argv[IDX_G2L1NZ_L2_CTL]);
    nd2nz.n_value            = std::stoi(argv[IDX_G2L1NZ_N_VAL]);
    nd2nz.d_value            = std::stoi(argv[IDX_G2L1NZ_D_VAL]);
    nd2nz.loop4_src_stride   = std::stoi(argv[IDX_G2L1NZ_L4_SRC_STRIDE]);
    nd2nz.smallc0_en         = std::stoi(argv[IDX_G2L1NZ_SMALLC0]);
}

// 6. Mte2NzPara 参数赋值
void FillMte2NzParaArgs(Mte2NzParaArgs &mte2, char **argv)
{
    mte2.nd_num              = std::stoi(argv[IDX_MTE2_ND_NUM]);
    mte2.loop2_dst_stride    = std::stoi(argv[IDX_MTE2_L2_DST_STRIDE]);
    mte2.loop3_dst_stride    = std::stoi(argv[IDX_MTE2_L3_DST_STRIDE]);
    mte2.loop4_dst_stride    = std::stoi(argv[IDX_MTE2_L4_DST_STRIDE]);
}

// 7. Loop3Para 参数赋值
void FillLoop3ParaArgs(Loop3ParaArgs &lp3, char **argv)
{
    lp3.loop3_size           = std::stoi(argv[IDX_L3_SIZE]);
    lp3.loop3_src_stride     = std::stoi(argv[IDX_L3_SRC_STRIDE]);
    lp3.loop3_invalid_para   = std::stoi(argv[IDX_L3_INVALID]);
    lp3.loop3_dst_stride     = std::stoi(argv[IDX_L3_DST_STRIDE]);
}

void FillKernelArgs(KernelArgs &args, char **argv, void* aicIn, void* aicOut, void* aivIn, void* aivOut)
{
    // 内存地址赋值
    args.aicInputGm  = aicIn;
    args.aicOutputGm = aicOut;
    args.aivInputGm  = aivIn;
    args.aivOutputGm = aivOut;

    // 按类别调用子函数
    FillCommonArgs(args, argv);
    FillGmToL1Args(args.GmToL1, argv);
    FillGmToUbArgs(args.GmToUb, argv);
    FillL0CToGmArgs(args.L0CToGm, argv);
    FillGmToL1Nd2NzArgs(args.GmToL1Nd2Nz, argv);
    FillMte2NzParaArgs(args.Mte2NzPara, argv);
    FillLoop3ParaArgs(args.Loop3Para, argv);
}

/**
 * @brief 在Device侧分配内存并初始化
 * @param ptr 指针的引用
 * @param size 需要分配的大小
 * @param fillValue 初始化的数值
 * @param moduleId 模块ID
 */
void MallocAndMemsetDevice(void **ptr, size_t size, uint8_t fillValue, uint16_t moduleId)
{
    size_t alignedSize = Align32b(size);
    
    // 1. 分配 HBM 内存
    rtError_t error = rtMalloc(ptr, alignedSize, RT_MEMORY_HBM, moduleId);
    EXPECT_EQ(error, RT_ERROR_NONE);
    
    // 2. 初始化内存 (类似 memset)
    aclError aclerr = aclrtMemset(*ptr, alignedSize, fillValue, alignedSize);
    EXPECT_EQ(aclerr, ACL_SUCCESS);
}

void KernelAndEvent(const char *funcName, const char *binFile, int argc, char **argv)
{
    rtError_t error;
    char *buffer = nullptr;
    std::string ret = RegisterBinaryKernel(funcName, binFile, &buffer);
    if (ret != "true") {
        printf("RegisterBinaryKernel Failed!\n");
        return;
    }

    void *aicIn = nullptr;
    void *aivIn = nullptr;
    void *aicOut = nullptr;
    void *aivOut = nullptr;
    void *cachecleanHost = nullptr;

    aclError aclerr;
    uint16_t moduleId = 0;
    
    // --- 使用封装后的函数进行初始化 ---
    MallocAndMemsetDevice(&aicIn,           IO_BUFFER_SIZE, 1, moduleId);
    MallocAndMemsetDevice(&aivIn,           IO_BUFFER_SIZE, 1, moduleId);
    MallocAndMemsetDevice(&aicOut,          IO_BUFFER_SIZE, 1, moduleId);
    MallocAndMemsetDevice(&aivOut,          IO_BUFFER_SIZE, 1, moduleId);
    MallocAndMemsetDevice(&cachecleanHost,  IO_BUFFER_SIZE, 1, moduleId);
    
    rtStream_t stream;
    rtStreamCreate(&stream, 0);

    // Kernel Args 赋值
    KernelArgs kernelArgs;
    FillKernelArgs(kernelArgs, argv, aicIn, aicOut, aivIn, aivOut);

    int32_t blockDim = kernelArgs.blockDim;
    printf("Run with block_dim: %d\n", blockDim);

    for (int i = 0; i < WARM_UP_TIMES; i++) {
        error = rtKernelLaunch((void *)funcName, blockDim, &kernelArgs, sizeof(kernelArgs), nullptr, stream);
        EXPECT_EQ(error, RT_ERROR_NONE);

        error = rtStreamSynchronize(stream);
        EXPECT_EQ(error, RT_ERROR_NONE);
    }

    for (int i = 0; i < TEST_CYCLE_TIMES; ++i) {
        // cache invalide
        aclerr = aclrtMemcpyAsync(aivIn, Align32b(IO_BUFFER_SIZE), cachecleanHost, Align32b(IO_BUFFER_SIZE),
                                  ACL_MEMCPY_DEFAULT, stream);
        EXPECT_EQ(error, RT_ERROR_NONE);

        error = rtStreamSynchronize(stream);
        EXPECT_EQ(error, RT_ERROR_NONE);

        error = rtKernelLaunch((void *)funcName, blockDim, &kernelArgs, sizeof(kernelArgs), nullptr, stream);
        EXPECT_EQ(error, RT_ERROR_NONE);

        error = rtStreamSynchronize(stream);
        EXPECT_EQ(error, RT_ERROR_NONE);
    }

    rtFree(aicIn);
    rtFree(aicOut);
    rtFree(aivIn);
    rtFree(aivOut);
    rtFree(cachecleanHost);
    rtStreamDestroy(stream);
}


int main(int32_t argc, char *argv[])
{
    aclInit(nullptr);

    rtError_t error = rtSetDevice(DEVICE_ID);
    if (error) {
        printf("set device: error=%d\n", error);
    }
    printf("##### set device %d success ####\n\n", DEVICE_ID);

    printf("##### 入参 %d success ####\n", argc);
    for (int i = 0; i < argc; ++i) {
        if (argv[i] == nullptr) {
            std::cerr << "错误: 参数 " << i << " 是空指针" << std::endl;
            return 0;
        } else {
            std::cerr << "参数: " << i << " - " << argv[i] << std::endl;
        }
    }

    std::string func = "microbenchmark";
    std::string binFile = "./new_test.o";
    KernelAndEvent(func.c_str(), binFile.c_str(), argc, argv);

    rtDeviceReset(DEVICE_ID);
    aclFinalize();

    return 0;
}

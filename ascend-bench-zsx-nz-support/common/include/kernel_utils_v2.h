/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ASCEND_BENCH_KERNEL_UTILS_H
#define ASCEND_BENCH_KERNEL_UTILS_H

#include <acl/acl.h>

#include <string>
#include <vector>
#include <fstream>
#include <iostream>
#include <cassert>
#include <cmath>
#include <sys/time.h>
#include <pkg_inc/runtime/runtime/rt.h>
#include "data_utils.h"
#include <math.h>

#define OPT_SETS "n:p:f:c:"
#define USAGE "CCE-DEMO [-c] <acl config file>"
#include <getopt.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define core_type "vec"

#define EXPECT_EQ(a, b)                                                     \
do {                                                                        \
    if (a != b) {                                                           \
        fprintf(stderr, "Assertion failed at %s:%d\n", __FILE__, __LINE__); \
        fprintf(stderr, "  Expected: %d\n", b);                             \
        fprintf(stderr, "  Actual: %d\n", a);                               \
        fprintf(stderr, "  Function: %s\n", __func__);                      \
    }                                                                       \
} while (0)

static void PrintUsage()
{
    std::cout << USAGE << std::endl;
}

std::string readBinFile(const std::string& file_name, uint32_t *fileSize)
{
    std::filebuf *pbuf;
    std::ifstream filestr;
    size_t size;
    // std::ifstream 需要 C 风格的字符串作为路径名 (在旧版 C++ 中)，虽然 C++11 支持直接传 std::string，
    // 但使用 .c_str() 可以保证最大兼容性
    filestr.open(file_name.c_str(), std::ios::binary);
    if (!filestr) {
        std::cerr << "cannot open file " << file_name << std::endl;
        return ""; // 返回空字符串表示失败
    }
    pbuf = filestr.rdbuf();
    size = pbuf->pubseekoff(0, std::ios::end, std::ios::in);
    pbuf->pubseekpos(0, std::ios::in);

    // 使用 std::string 来接管内存，自动管理生命周期
    std::string buffer(size, '\0');
    pbuf->sgetn(&buffer[0], size);

    *fileSize = size;
    filestr.close();
    return buffer;
}

std::string RegisterBinaryKernel(const std::string& func_name, const std::string& bin_file, std::string& buffer)
{
    rtDevBinary_t binary;
    void *binHandle = NULL;

    uint32_t bufferSize = 0;
    buffer = readBinFile(bin_file, &bufferSize);
    if (buffer.empty()) {
        printf("readBinFile failed\n");
        return "readBinFile failed";
    }

    // std::string.data() 可以获取内部的连续内存指针供底层 C API 使用
    // 注意：需要确保底层的 rtDevBinaryRegister 不会尝试去 free() 这段内存
    binary.data = buffer.data();
    binary.length = bufferSize;

    binary.magic = RT_DEV_BINARY_MAGIC_ELF;
    if (strcmp(core_type, "vec") == 0) {
        binary.magic = RT_DEV_BINARY_MAGIC_ELF_AIVEC;
    }
    binary.version = 0;
    rtError_t rtRet = rtDevBinaryRegister(&binary, &binHandle);
    if (rtRet != RT_ERROR_NONE) {
        printf("rtDevBinaryRegister failed: %d.\n", rtRet);
        return "rtDevBinaryRegister failed!";
    }

    // 底层注册函数需要 const char* 和 void* 类型的指针，通过 .c_str() 转换
    rtRet = rtFunctionRegister(binHandle, func_name.c_str(), func_name.c_str(), (void *)func_name.c_str(), 0);
    if (rtRet != RT_ERROR_NONE) {
        printf("rtFunctionRegister failed: %d\n", rtRet);
        return "rtFunctionRegister failed!";
    }
    return "true";
}

#endif // ASCEND_BENCH_KERNEL_UTILS_H
/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef ASCEND_BENCH_COLLECTIVES_H
#define ASCEND_BENCH_COLLECTIVES_H

#include "kernel_operator.h"
using namespace AscendC;

// RMSNorm 的 kernel 参数
#define RMSNORM_TRANSPOSE_KERNELS_ARGS_FUN() \
    GM_ADDR x, GM_ADDR gamma, GM_ADDR y, uint32_t num_row, uint32_t dim3Len, uint32_t num_col, uint32_t num_cores

#define RMSNORM_TRANSPOSE_KERNELS_ARGS_CALL() \
    x, gamma, y, num_row, dim3Len, num_col, num_cores

// 启动 RMSNorm 算子（通用形式）
#define CLASS_RMSNORM_OP_LAUNCH(OpClass, InOutType, float) \
    do { \
        AscendC::TPipe pipe; \
        OpClass<InOutType, float> opKernel; \
        opKernel.Init(RMSNORM_TRANSPOSE_KERNELS_ARGS_CALL(), &pipe); \
        opKernel.Process(); \
    } while (0)

// 定义 kernel 名称的宏（用于拼接）
#define RMSNORM_TRANSPOSE_KERNEL_NAME(suffix) rmsnorm_transpose_fuse_##suffix

// Ceiling division: ceil(x / y)
template <typename T>
__aicore__ inline T CeilDiv(T x, T y)
{
    return y == 0 ? x : (x + y - 1) / y;
}

// Round up x to the nearest multiple of block_number
__aicore__ inline uint32_t ROUND_UP(uint32_t x, uint32_t block_number)
{
    if (block_number > 0) {
        return (x + block_number - 1) / block_number * block_number;
    }
    return 0;
}
#endif // ASCEND_BENCH_COLLECTIVES_H
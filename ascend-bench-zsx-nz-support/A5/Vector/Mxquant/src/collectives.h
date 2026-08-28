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

#define QUANT_KERNELS_ARGS_FUN() \
GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t rownum, uint32_t colnum

#define QUANT_KERNELS_ARGS_CALL() \
x, y, z, rownum, colnum

#define CLASS_QUANT_OP_LAUNCH(name, outputType, inputType) \
do { \
    name<inputType, outputType> opKernel; \
    opKernel.Init(QUANT_KERNELS_ARGS_CALL()); \
    opKernel.Process();                 \
} while (0)

#define QUANT_TYPE_FUNC(fun) \
    fun(float8_e4m3_t, bfloat16_t, 0) \
    fun(float8_e4m3_t, bfloat16_t, 1) \
    fun(float4_e2m1x2_t, bfloat16_t, 0) \
    fun(float4_e2m1x2_t, bfloat16_t, 1)

template <typename T1, typename T2>
__aicore__ inline T1 CeilDiv(T1 a, T2 b)
{
    if (b == 0) {
        return 0;
    }
    return (a + b - 1) / b;
}

#endif // ASCEND_BENCH_COLLECTIVES_H

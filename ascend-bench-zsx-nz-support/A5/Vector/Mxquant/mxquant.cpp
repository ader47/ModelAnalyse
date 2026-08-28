/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "mxfp8_quant_nd_not_tail.h"
#include "mxfp8_quant_nd_tail.h"
#include "mxfp4_quant_nd_not_tail.h"
#include "mxfp4_quant_nd_tail.h"

// 2. 核心技巧：定义专门的名称生成宏
// 第一层：负责接收参数并进行宏展开（解包）
#define MXQUANT_NAME_GET(i, o, q) MXQUANT_NAME_IMPL(i, o, q)
// 第二层：负责实际的拼接（粘贴）
#define MXQUANT_NAME_IMPL(i, o, q) mxquant_##i##_##o##_##q


#define MXQUANT_FUNC_AUTO_DEF(outputType, inputType, quantType) \
extern "C" __global__ __aicore__ void MXQUANT_NAME_GET(inputType, outputType, quantType)(QUANT_KERNELS_ARGS_FUN()) { \
    if constexpr (std::is_same<outputType, float8_e4m3_t>::value) { \
        if constexpr ((quantType) == 0) { \
            CLASS_QUANT_OP_LAUNCH(Mxfp8QuantNDTail, outputType, inputType); \
        } else { \
            CLASS_QUANT_OP_LAUNCH(Mxfp8QuantNDNotTail, outputType, inputType);  \
        } \
    } else { \
        if constexpr ((quantType) == 0) { \
            CLASS_QUANT_OP_LAUNCH(Mxfp4QuantNDTail, outputType, inputType); \
        } else { \
            CLASS_QUANT_OP_LAUNCH(Mxfp4QuantNDNotTail, outputType, inputType);  \
        } \
    } \
}


// 4. 最后进行调用
QUANT_TYPE_FUNC(MXQUANT_FUNC_AUTO_DEF)

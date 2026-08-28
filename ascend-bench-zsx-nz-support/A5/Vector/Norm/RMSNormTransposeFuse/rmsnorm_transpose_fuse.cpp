/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "collectives.h"
#include "rmsnorm_transpose_fuse_ub_not_reuse.h"      // class RmsNormTransposeFuse5120
#include "rmsnorm_transpose_fuse_ub_reuse.h"      // class RmsNormTransposeFuse7168
#define INOUT_TYPE bfloat16_t

// 辅助宏：用 kernel 名称后缀定义一个 kernel 函数
#define DEFINE_RMSNORM_TRANSPOSE_KERNEL(suffix, OpClass) \
    extern "C" __global__ __aicore__ void RMSNORM_TRANSPOSE_KERNEL_NAME(suffix)( \
        RMSNORM_TRANSPOSE_KERNELS_ARGS_FUN() \
    ) { \
        CLASS_RMSNORM_OP_LAUNCH(OpClass, INOUT_TYPE, float); \
    }

// 定义所有版本
DEFINE_RMSNORM_TRANSPOSE_KERNEL(ubnotreuse, RMSNormTransposeFuseUBNotReuse)
DEFINE_RMSNORM_TRANSPOSE_KERNEL(ubreuse, RMSNormTransposeFuseUBReuse)

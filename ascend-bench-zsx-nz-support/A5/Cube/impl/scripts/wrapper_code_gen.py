#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import os
from utils.config import Config
from templates.matmul_template import MatmulTemplate
from templates.mx_matmul_template import MxMatmulTemplate
from templates.launch_map_template import LaunchMapTemplate

if __name__ == "__main__":

    normal_kernel_info = {}
    mx_kernel_info = {}

    os.makedirs(Config.WRAPPER_CODE_PATH, exist_ok=True)

    MatmulTemplate.gen_code("CommonMatmulKernel", "half", "half", "half", normal_kernel_info)
    MatmulTemplate.gen_code("CommonMatmulKernel", "float", "float", "float", normal_kernel_info)
    MatmulTemplate.gen_code("CommonMatmulKernel", "float8_e4m3_t", "float8_e4m3_t", "float", normal_kernel_info)
    MatmulTemplate.gen_code("CommonMatmulKernel", "float8_e4m3_t", "float8_e4m3_t", "half", normal_kernel_info)

    MatmulTemplate.gen_code("MultiCoreSplitkMatmulKernel", "half", "half", "half", normal_kernel_info)
    MatmulTemplate.gen_code("MultiCoreSplitkMatmulKernel", "float", "float", "float", normal_kernel_info)
    MatmulTemplate.gen_code("MultiCoreSplitkMatmulKernel",
        "float8_e4m3_t", "float8_e4m3_t", "float", normal_kernel_info)
    MatmulTemplate.gen_code("MultiCoreSplitkMatmulKernel", "float8_e4m3_t", "float8_e4m3_t", "half", normal_kernel_info)

    MatmulTemplate.gen_code("TailMultiCoreSplitkMatmulKernel", "half", "half", "half", normal_kernel_info)
    MatmulTemplate.gen_code("TailMultiCoreSplitkMatmulKernel", "float", "float", "float", normal_kernel_info)
    MatmulTemplate.gen_code("TailMultiCoreSplitkMatmulKernel",
        "float8_e4m3_t", "float8_e4m3_t", "float", normal_kernel_info)
    MatmulTemplate.gen_code("TailMultiCoreSplitkMatmulKernel",
        "float8_e4m3_t", "float8_e4m3_t", "half", normal_kernel_info)

    MatmulTemplate.gen_code("StreamkMatmulKernel", "half", "half", "half", normal_kernel_info)
    MatmulTemplate.gen_code("StreamkMatmulKernel", "float", "float", "float", normal_kernel_info)
    MatmulTemplate.gen_code("StreamkMatmulKernel", "float8_e4m3_t", "float8_e4m3_t", "float", normal_kernel_info)
    MatmulTemplate.gen_code("StreamkMatmulKernel", "float8_e4m3_t", "float8_e4m3_t", "half", normal_kernel_info)

    MatmulTemplate.gen_code("CommonMatmulLoadBalanceKernel", "half", "half", "half", normal_kernel_info)
    MatmulTemplate.gen_code("CommonMatmulLoadBalanceKernel", "float", "float", "float", normal_kernel_info)
    MatmulTemplate.gen_code("CommonMatmulLoadBalanceKernel",
        "float8_e4m3_t", "float8_e4m3_t", "float", normal_kernel_info)
    MatmulTemplate.gen_code("CommonMatmulLoadBalanceKernel",
        "float8_e4m3_t", "float8_e4m3_t", "half", normal_kernel_info)

    MatmulTemplate.gen_code("CommonMatmulFixpipeOptiKernel", "half", "half", "half", normal_kernel_info)
    MatmulTemplate.gen_code("CommonMatmulFixpipeOptiKernel", "float", "float", "float", normal_kernel_info)
    MatmulTemplate.gen_code("CommonMatmulFixpipeOptiKernel",
        "float8_e4m3_t", "float8_e4m3_t", "float", normal_kernel_info)
    MatmulTemplate.gen_code("CommonMatmulFixpipeOptiKernel",
        "float8_e4m3_t", "float8_e4m3_t", "half", normal_kernel_info)

    MatmulTemplate.gen_code("SingleCoreSplitKL2OptiMatmulKernel", "half", "half", "half", normal_kernel_info)
    MatmulTemplate.gen_code("SingleCoreSplitKL2OptiMatmulKernel", "float", "float", "float", normal_kernel_info)
    MatmulTemplate.gen_code("SingleCoreSplitKL2OptiMatmulKernel",
        "float8_e4m3_t", "float8_e4m3_t", "float", normal_kernel_info)
    MatmulTemplate.gen_code("SingleCoreSplitKL2OptiMatmulKernel",
        "float8_e4m3_t", "float8_e4m3_t", "half", normal_kernel_info)

    MatmulTemplate.gen_code("CommonMatmulPreloadAsyncKernel", "half", "half", "half", normal_kernel_info)
    MatmulTemplate.gen_code("CommonMatmulPreloadAsyncKernel", "float", "float", "float", normal_kernel_info)
    MatmulTemplate.gen_code("CommonMatmulPreloadAsyncKernel",
        "float8_e4m3_t", "float8_e4m3_t", "float", normal_kernel_info)
    MatmulTemplate.gen_code("CommonMatmulPreloadAsyncKernel",
        "float8_e4m3_t", "float8_e4m3_t", "half", normal_kernel_info)

    MxMatmulTemplate.gen_code(
        "CommonMxMatmulKernel", "float4_e2m1x2_t", "float4_e2m1x2_t", "half", mx_kernel_info)
    MxMatmulTemplate.gen_code(
        "CommonMxMatmulKernel", "float4_e2m1x2_t", "float4_e2m1x2_t", "float", mx_kernel_info)
    MxMatmulTemplate.gen_code(
        "CommonMxMatmulKernel", "float8_e4m3_t", "float8_e4m3_t", "half", mx_kernel_info)
    MxMatmulTemplate.gen_code(
        "CommonMxMatmulKernel", "float8_e4m3_t", "float8_e4m3_t", "float", mx_kernel_info)

    MxMatmulTemplate.gen_code(
        "CommonMxMatmulPreloadAsyncKernel", "float4_e2m1x2_t", "float4_e2m1x2_t", "half", mx_kernel_info)
    MxMatmulTemplate.gen_code(
        "CommonMxMatmulPreloadAsyncKernel", "float4_e2m1x2_t", "float4_e2m1x2_t", "float", mx_kernel_info)
    MxMatmulTemplate.gen_code(
        "CommonMxMatmulPreloadAsyncKernel", "float8_e4m3_t", "float8_e4m3_t", "half", mx_kernel_info)
    MxMatmulTemplate.gen_code(
        "CommonMxMatmulPreloadAsyncKernel", "float8_e4m3_t", "float8_e4m3_t", "float", mx_kernel_info)

    MxMatmulTemplate.gen_code(
        "CommonMxMatmulLoadBalanceKernel", "float4_e2m1x2_t", "float4_e2m1x2_t", "half", mx_kernel_info)
    MxMatmulTemplate.gen_code(
        "CommonMxMatmulLoadBalanceKernel", "float4_e2m1x2_t", "float4_e2m1x2_t", "float", mx_kernel_info)
    MxMatmulTemplate.gen_code(
        "CommonMxMatmulLoadBalanceKernel", "float8_e4m3_t", "float8_e4m3_t", "half", mx_kernel_info)
    MxMatmulTemplate.gen_code(
        "CommonMxMatmulLoadBalanceKernel", "float8_e4m3_t", "float8_e4m3_t", "float", mx_kernel_info)

    MxMatmulTemplate.gen_code(
        "MultiCoreSplitkMxMatmulKernel", "float4_e2m1x2_t", "float4_e2m1x2_t", "half", mx_kernel_info)
    MxMatmulTemplate.gen_code(
        "MultiCoreSplitkMxMatmulKernel", "float4_e2m1x2_t", "float4_e2m1x2_t", "float", mx_kernel_info)
    MxMatmulTemplate.gen_code(
        "MultiCoreSplitkMxMatmulKernel", "float8_e4m3_t", "float8_e4m3_t", "half", mx_kernel_info)
    MxMatmulTemplate.gen_code(
        "MultiCoreSplitkMxMatmulKernel", "float8_e4m3_t", "float8_e4m3_t", "float", mx_kernel_info)

    MxMatmulTemplate.gen_code(
        "TailMultiCoreSplitkMxMatmulKernel", "float4_e2m1x2_t", "float4_e2m1x2_t", "half", mx_kernel_info)
    MxMatmulTemplate.gen_code(
        "TailMultiCoreSplitkMxMatmulKernel", "float4_e2m1x2_t", "float4_e2m1x2_t", "float", mx_kernel_info)
    MxMatmulTemplate.gen_code(
        "TailMultiCoreSplitkMxMatmulKernel", "float8_e4m3_t", "float8_e4m3_t", "half", mx_kernel_info)
    MxMatmulTemplate.gen_code(
        "TailMultiCoreSplitkMxMatmulKernel", "float8_e4m3_t", "float8_e4m3_t", "float", mx_kernel_info)

    MxMatmulTemplate.gen_code(
        "StreamkMxMatmulKernel", "float4_e2m1x2_t", "float4_e2m1x2_t", "half", mx_kernel_info)
    MxMatmulTemplate.gen_code(
        "StreamkMxMatmulKernel", "float4_e2m1x2_t", "float4_e2m1x2_t", "float", mx_kernel_info)
    MxMatmulTemplate.gen_code(
        "StreamkMxMatmulKernel", "float8_e4m3_t", "float8_e4m3_t", "half", mx_kernel_info)
    MxMatmulTemplate.gen_code(
        "StreamkMxMatmulKernel", "float8_e4m3_t", "float8_e4m3_t", "float", mx_kernel_info)

    MxMatmulTemplate.gen_code(
        "SingleCoreSplitKL2OptiMxMatmulKernel", "float4_e2m1x2_t", "float4_e2m1x2_t", "half", mx_kernel_info)
    MxMatmulTemplate.gen_code(
        "SingleCoreSplitKL2OptiMxMatmulKernel", "float4_e2m1x2_t", "float4_e2m1x2_t", "float", mx_kernel_info)
    MxMatmulTemplate.gen_code(
        "SingleCoreSplitKL2OptiMxMatmulKernel", "float8_e4m3_t", "float8_e4m3_t", "half", mx_kernel_info)
    MxMatmulTemplate.gen_code(
        "SingleCoreSplitKL2OptiMxMatmulKernel", "float8_e4m3_t", "float8_e4m3_t", "float", mx_kernel_info)

    MxMatmulTemplate.gen_code(
        "CommonMxMatmulFixpipeOptiKernel", "float4_e2m1x2_t", "float4_e2m1x2_t", "half", mx_kernel_info)
    MxMatmulTemplate.gen_code(
        "CommonMxMatmulFixpipeOptiKernel", "float4_e2m1x2_t", "float4_e2m1x2_t", "float", mx_kernel_info)
    MxMatmulTemplate.gen_code(
        "CommonMxMatmulFixpipeOptiKernel", "float8_e4m3_t", "float8_e4m3_t", "half", mx_kernel_info)
    MxMatmulTemplate.gen_code(
        "CommonMxMatmulFixpipeOptiKernel", "float8_e4m3_t", "float8_e4m3_t", "float", mx_kernel_info)


    LaunchMapTemplate.gen_code(normal_kernel_info, mx_kernel_info)

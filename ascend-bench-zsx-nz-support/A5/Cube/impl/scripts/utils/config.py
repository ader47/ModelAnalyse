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


class Config:
    WRAPPER_CODE_PATH = "../wrapper"
    INCLUDE_PATH = "../../include"

    LAYOUT_TAG_MAP = {
        0: "Catlass::layout::RowMajor",
        1: "Catlass::layout::ColumnMajor",
        2: "Catlass::layout::zN",
        3: "Catlass::layout::nZ"
    }
    LAYOUT_TAG_SET = list(LAYOUT_TAG_MAP.keys())

    PADDING_TAG_MAP = {
        0: "PaddingTag::NO_PADDING",
        1: "PaddingTag::PADDING_ND",
        2: "PaddingTag::PADDING_BLOCK_ND",
        3: "PaddingTag::PADDING_NZ"
    }

    KERNEL_SERIAL_MAP = {
        "CommonMatmulKernel": 0,
        "MultiCoreSplitkMatmulKernel": 1,
        "CommonMatmulLoadBalanceKernel": 2,
        "TailMultiCoreSplitkMatmulKernel": 3,
        "StreamkMatmulKernel": 4,
        "CommonMatmulFixpipeOptiKernel": 5,
        "CommonMxMatmulKernel": 6,
        "SingleCoreSplitKL2OptiMatmulKernel": 7,
        "CommonMxMatmulFixpipeOptiKernel": 8,
        "MultiCoreSplitkMxMatmulKernel": 9,
        "TailMultiCoreSplitkMxMatmulKernel": 10,
        "StreamkMxMatmulKernel": 11,
        "CommonMxMatmulLoadBalanceKernel": 12,
        "CommonMatmulPreloadAsyncKernel" :13,
        "CommonMxMatmulPreloadAsyncKernel" :14,
        "SingleCoreSplitKL2OptiMxMatmulKernel": 15

    }

    DTYPE_MAP = {
        "half": 0, "float": 1, "bfloat16_t": 2,
        "float8_e4m3_t": 3, "float8_e5m2_t":4,
        "int8_t":5, "int32_t":6,
        "float4_e2m1x2_t":7, "AscendC::fp8_e8m0_t": 8
    }

    @staticmethod
    def get_tiling_key(
        kernel_serial, dtype_a, dtype_b, dtype_c, l_tag_a, l_tag_b, l_tag_c, p_tag_a, p_tag_b, p_tag_c, has_bias
    ):
        part1 = kernel_serial  # 56-63
        part2 = Config.DTYPE_MAP[dtype_a] << 4 | Config.DTYPE_MAP[dtype_b]  # 48-55
        part3 = Config.DTYPE_MAP[dtype_c] << 4 | has_bias # 40-47
        part4 = 0  # 32-39
        part5 = 0  # 24-31
        part6 = (p_tag_a << 4) | p_tag_b  # 16-23
        part7 = (p_tag_c << 4) | l_tag_a  # 8-15
        part8 = (l_tag_b << 4) | l_tag_c  # 0-7
        hex_str = f"0x{part1:02x}{part2:02x}{part3:02x}{part4:02x}{part5:02x}{part6:02x}{part7:02x}{part8:02x}"
        return hex_str

    @staticmethod
    def camel_to_snake(name):
        result = []
        for i, c in enumerate(name):
            if c.isupper() and i > 0:
                result.append('_')
            result.append(c.lower())
        return "".join(result)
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
import sys
import logging
from pathlib import Path
import numpy as np
import utils

logging.basicConfig(level=logging.ERROR, format='%(asctime)s - %(levelname)s - %(message)s')


if __name__ == "__main__":
    os.makedirs(utils.dataPath, exist_ok=True)
    m = int(sys.argv[1])
    n = int(sys.argv[2])
    k = int(sys.argv[3])
    layoutTagA = str(sys.argv[4])
    layoutTagB = str(sys.argv[5])
    dTagA = str(sys.argv[6])
    dTagB = str(sys.argv[7])
    dTagC = str(sys.argv[8])
    kernelTag = str(sys.argv[9])
    deviceId = int(sys.argv[10])

    ALIAS = {
      "0": "half",
      "1": "float",
      "3": "float8_e4m3_t",
      "7": "float4_e2m1_t",
    }

    def normalize(tag):
        return ALIAS.get(tag, tag)

    # 归一化后只需存标准类型名
    MX_DISPATCH = {
        ("float8_e4m3_t", "float8_e4m3_t"): utils.mx_matmul_fp8e4m3_fp8e4m3,
        ("float4_e2m1_t", "float4_e2m1_t"): utils.mx_matmul_fp4e2m1_fp4e2m1,
    }

    NORMAL_DISPATCH = {
        ("half", "half"): utils.matmul_fp16_fp16,
        ("float", "float"): utils.matmul_fp32_fp32,
        ("float8_e4m3_t", "float8_e4m3_t"): utils.matmul_fp8e4m3_fp8e4m3,
    }

    # 归一化 → 查表
    tagA, tagB = normalize(dTagA), normalize(dTagB)
    dispatch = MX_DISPATCH if "Mx" in kernelTag else NORMAL_DISPATCH
    func = dispatch.get((tagA, tagB))

    if func is None:
        logging.error("Not Implemented!")
        sys.exit(1)

    func(m, n, k, layoutTagA, layoutTagB)

    cmd = f"./a5_dynamic_optimized_matmul {m} {n} {k} {layoutTagA} {layoutTagB} {dTagA} {dTagB} {dTagC} {kernelTag} {1} {deviceId}"

    os.system(f"cd {utils.SCRIPT_DIR}/../output/bin && {cmd}")

    if dTagC == "half" or dTagC == "0":
        utils.compare_result(m, n, k, np.float16, np.float32)
    elif dTagC == "float" or dTagC == "1":
        utils.compare_result(m, n, k, np.float32, np.float32)

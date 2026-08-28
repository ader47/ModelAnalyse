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
import importlib.util
import numpy as np
import torch

_base = os.path.join(os.path.dirname(__file__), '..', '3rd', 'catlass', 'examples')


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_mod1 = _load_module("gen_data_fp8", os.path.join(_base, '53_ascend950_fp8_mx_matmul', 'gen_data.py'))
gen_data_fp8_e4m3 = _mod1.gen_data_fp8_e4m3
_mod2 = _load_module("gen_data_fp4", os.path.join(_base, '54_ascend950_fp4_mx_matmul', 'gen_data.py'))
gen_data_fp4_e2m1 = _mod2.gen_data_fp4_e2m1

SCRIPT_PATH = os.path.abspath(__file__)
SCRIPT_DIR = os.path.dirname(SCRIPT_PATH)
dataPath = os.path.realpath(os.path.join(SCRIPT_DIR, "..", "data"))

CONST_16 = 16
DATA_RANGE = (-1.0, 1.0)


def gen_rand(msize, nsize, low, high):
    return low + (high - low) * torch.rand((msize, nsize), dtype=torch.float32)


def round_up(val: int, align: int) -> int:
    if (align == 0):
        return 0
    return -(val // -align) * align


def nd_to_nz(nd_mat: np.ndarray, block_size: tuple = (CONST_16, CONST_16)) -> np.ndarray:
    r = round_up(nd_mat.shape[0], block_size[0])
    c = round_up(nd_mat.shape[1], block_size[1])
    r_pad = r - nd_mat.shape[0]
    c_pad = c - nd_mat.shape[1]

    is_torch_tensor = isinstance(nd_mat, torch.Tensor)
    if is_torch_tensor:
      original_dtype = nd_mat.dtype
      nd_mat = nd_mat.float().cpu().numpy()

    nd_mat = np.pad(nd_mat, ((0, r_pad), (0, c_pad)))
    nz_mat = np.transpose(np.reshape(
        nd_mat, (r // block_size[0], block_size[0], c // block_size[1], block_size[1])), (0, 2, 3, 1))

    if is_torch_tensor:
      nz_mat = torch.from_numpy(nz_mat).to(original_dtype)
      return nz_mat

    return np.ascontiguousarray(nz_mat)


def nd_to_zn(nd_mat: np.ndarray, block_size: tuple = (CONST_16, CONST_16)) -> np.ndarray:
    r = round_up(nd_mat.shape[0], block_size[0])
    c = round_up(nd_mat.shape[1], block_size[1])
    r_pad = r - nd_mat.shape[0]
    c_pad = c - nd_mat.shape[1]

    is_torch_tensor = isinstance(nd_mat, torch.Tensor)
    if is_torch_tensor:
      original_dtype = nd_mat.dtype
      nd_mat = nd_mat.float().cpu().numpy()

    nd_mat = np.pad(nd_mat, ((0, r_pad), (0, c_pad)))
    nz_mat = np.transpose(np.reshape(
        nd_mat, (r // block_size[0], block_size[0], c // block_size[1], block_size[1])), (2, 0, 1, 3))

    if is_torch_tensor:
      nz_mat = torch.from_numpy(nz_mat).to(original_dtype)
      return nz_mat

    return np.ascontiguousarray(nz_mat)


def matmul_fp16_fp16(m, n, k, layout_tag_a, layout_tag_b) -> None:
    a = np.random.uniform(*DATA_RANGE, size=(m, k)).astype(np.float16)
    b = np.random.uniform(*DATA_RANGE, size=(k, n)).astype(np.float16)

    expect = np.dot(a.astype(np.float32), b.astype(np.float32)).astype(np.float32)

    if layout_tag_a == "ColumnMajor" or layout_tag_a == "1":
        a = np.ascontiguousarray(np.transpose(a, (1, 0)))
    elif layout_tag_a == "zN" or layout_tag_a == "2":
        a = nd_to_zn(a)
    elif layout_tag_a == "nZ" or layout_tag_a == "3":
        a = nd_to_nz(a)

    if layout_tag_b == "ColumnMajor" or layout_tag_b == "1":
        b = np.ascontiguousarray(np.transpose(b, (1, 0)))
    elif layout_tag_b == "zN" or layout_tag_b == "2":
        b = nd_to_zn(b)
    elif layout_tag_b == "nZ" or layout_tag_b == "3":
        b = nd_to_nz(b)

    a.tofile(os.path.join(dataPath, "hA.bin"))
    b.tofile(os.path.join(dataPath, "hB.bin"))
    expect.tofile(os.path.join(dataPath, "expect.bin"))


def matmul_fp32_fp32(m, n, k, layout_tag_a, layout_tag_b) -> None:
    a = np.random.uniform(*DATA_RANGE, size=(m, k)).astype(np.float32)
    b = np.random.uniform(*DATA_RANGE, size=(k, n)).astype(np.float32)

    expect = np.dot(a.astype(np.float32), b.astype(np.float32)).astype(np.float32)

    if layout_tag_a == "ColumnMajor" or layout_tag_a == "1":
        a = np.ascontiguousarray(np.transpose(a, (1, 0)))
    elif layout_tag_a == "zN" or layout_tag_a == "2":
        a = nd_to_zn(a, (16, 8))
    elif layout_tag_a == "nZ" or layout_tag_a == "3":
        a = nd_to_nz(a, (8, 16))

    if layout_tag_b == "ColumnMajor" or layout_tag_b == "1":
        b = np.ascontiguousarray(np.transpose(b, (1, 0)))
    elif layout_tag_b == "zN" or layout_tag_b == "2":
        b = nd_to_zn(b, (16, 8))
    elif layout_tag_b == "nZ" or layout_tag_b == "3":
        b = nd_to_nz(b, (8, 16))

    a.tofile(os.path.join(dataPath, "hA.bin"))
    b.tofile(os.path.join(dataPath, "hB.bin"))
    expect.tofile(os.path.join(dataPath, "expect.bin"))


def matmul_fp8e4m3_fp8e4m3(m, n, k, layout_tag_a, layout_tag_b) -> None:
    a_fp8 = gen_rand(m, k, -2, 2).to(torch.float8_e4m3fn)
    b_fp8 = gen_rand(k, n, -2, 2).to(torch.float8_e4m3fn)
    a_np = torch.tensor(a_fp8.flatten().untyped_storage(), dtype=torch.int8).numpy().reshape(m, k)
    b_np = torch.tensor(b_fp8.flatten().untyped_storage(), dtype=torch.int8).numpy().reshape(k, n)

    a_fp32 = a_fp8.to(torch.float32).numpy()
    b_fp32 = b_fp8.to(torch.float32).numpy()

    expect = np.dot(a_fp32, b_fp32).astype(np.float32)

    if layout_tag_a == "ColumnMajor" or layout_tag_a == "1":
        a_np = np.ascontiguousarray(np.transpose(a_np, (1, 0)))
    elif layout_tag_a == "zN" or layout_tag_a == "2":
        a_np = nd_to_zn(a_np, (16, 32))
    elif layout_tag_a == "nZ" or layout_tag_a == "3":
        a_np = nd_to_nz(a_np, (32, 16))

    if layout_tag_b == "ColumnMajor" or layout_tag_b == "1":
        b_np = np.ascontiguousarray(np.transpose(b_np, (1, 0)))
    elif layout_tag_b == "zN" or layout_tag_b == "2":
        b_np = nd_to_zn(b_np, (16, 32))
    elif layout_tag_b == "nZ" or layout_tag_b == "3":
        b_np = nd_to_nz(b_np, (32, 16))

    a_np.tofile(os.path.join(dataPath, "hA.bin"))
    b_np.tofile(os.path.join(dataPath, "hB.bin"))
    expect.tofile(os.path.join(dataPath, "expect.bin"))


def mx_matmul_fp4e2m1_fp4e2m1(m, n, k, layout_tag_a, layout_tag_b) -> None:
    a_uint8, a_scale, a_fp32 = gen_data_fp4_e2m1(m, k, 1, layout_tag_a == "ColumnMajor" or layout_tag_a == "1")
    b_uint8, b_scale, b_fp32 = gen_data_fp4_e2m1(k, n, 0, layout_tag_b == "ColumnMajor" or layout_tag_b == "1")

    a_scale = a_scale.reshape(a_scale.shape[0], a_scale.shape[1] // 2, 2)
    b_scale = b_scale.reshape(b_scale.shape[0] // 2, 2, b_scale.shape[1])

    if layout_tag_a == "ColumnMajor" or layout_tag_a == "1":
        a_scale = a_scale.permute(1, 0, 2)

    if layout_tag_b == "ColumnMajor" or layout_tag_b == "1":
        b_scale = b_scale.permute(2, 0, 1)
    else:
        b_scale = b_scale.permute(0, 2, 1)

    a_np = torch.tensor(a_uint8.flatten().untyped_storage(), dtype=torch.int8).numpy()
    b_np = torch.tensor(b_uint8.flatten().untyped_storage(), dtype=torch.int8).numpy()
    a_np.tofile(os.path.join(dataPath, "hA.bin"))
    b_np.tofile(os.path.join(dataPath, "hB.bin"))

    a_scale_np = torch.tensor(a_scale.flatten().untyped_storage(), dtype=torch.int8).numpy()
    b_scale_np = torch.tensor(b_scale.flatten().untyped_storage(), dtype=torch.int8).numpy()
    a_scale_np.tofile(os.path.join(dataPath, "hScaleA.bin"))
    b_scale_np.tofile(os.path.join(dataPath, "hScaleB.bin"))

    c_fp32 = a_fp32 @ b_fp32
    c_np = c_fp32.numpy()
    c_np.tofile(os.path.join(dataPath, "expect.bin"))


def mx_matmul_fp8e4m3_fp8e4m3(m, n, k, layout_tag_a, layout_tag_b) -> None:
    a_fp8, a_scale, a_fp32 = gen_data_fp8_e4m3(m, k, 1)
    b_fp8, b_scale, b_fp32 = gen_data_fp8_e4m3(k, n, 0)

    a_scale = a_scale.reshape(a_scale.shape[0], a_scale.shape[1] // 2, 2)
    b_scale = b_scale.reshape(b_scale.shape[0] // 2, 2, b_scale.shape[1])

    if layout_tag_a == "ColumnMajor" or layout_tag_a == "1":
        a_fp8 = a_fp8.t()
        a_scale = a_scale.permute(1, 0, 2)
    elif layout_tag_a == "zN" or layout_tag_a == "2":
        a_fp8 = nd_to_zn(a_fp8, (16, 32))
    elif layout_tag_a == "nZ" or layout_tag_a == "3":
        a_fp8 = nd_to_nz(a_fp8, (32, 16))
        a_scale = a_scale.permute(1, 0, 2)

    if layout_tag_b == "ColumnMajor" or layout_tag_b == "1":
        b_fp8 = b_fp8.t()
        b_scale = b_scale.permute(2, 0, 1)
    elif layout_tag_b == "zN" or layout_tag_b == "2":
        b_fp8 = nd_to_zn(b_fp8, (16, 32))
        b_scale = b_scale.permute(0, 2, 1)
    elif layout_tag_b == "nZ" or layout_tag_b == "3":
        b_fp8 = nd_to_nz(b_fp8, (32, 16))
        b_scale = b_scale.permute(2, 0, 1)
    else:
        b_scale = b_scale.permute(0, 2, 1)

    a_np = torch.tensor(a_fp8.flatten().untyped_storage(), dtype=torch.int8).numpy()
    b_np = torch.tensor(b_fp8.flatten().untyped_storage(), dtype=torch.int8).numpy()
    a_np.tofile(os.path.join(dataPath, "hA.bin"))
    b_np.tofile(os.path.join(dataPath, "hB.bin"))

    a_scale_np = torch.tensor(a_scale.flatten().untyped_storage(), dtype=torch.int8).numpy()
    b_scale_np = torch.tensor(b_scale.flatten().untyped_storage(), dtype=torch.int8).numpy()
    a_scale_np.tofile(os.path.join(dataPath, "hScaleA.bin"))
    b_scale_np.tofile(os.path.join(dataPath, "hScaleB.bin"))

    c_fp32 = a_fp32 @ b_fp32
    c_np = c_fp32.numpy()
    c_np.tofile(os.path.join(dataPath, "expect.bin"))


def compare_result(m, n, k, ret_type=np.float32, ref_type=np.float32):

    ret = np.fromfile(os.path.join(dataPath, "hC.bin"), dtype=ret_type).astype(np.float32)
    ref = np.fromfile(os.path.join(dataPath, "expect.bin"), dtype=ref_type).astype(np.float32)

    rtol = 1.0 / 256;
    if k > 2048:
        rtol = 1.0 / 128;

    diff = np.abs(np.subtract(ret, ref))
    relative = np.divide(diff, np.maximum(np.abs(ret), 1.0))
    threshold = np.multiply(np.maximum(np.abs(ret), 1.0), rtol)
    mask = np.greater(diff, threshold)

    max_abs_error_posi = np.argmax(diff)
    max_rel_error_posi = np.argmax(relative)

    print("Result: ", ret)
    print("Gloden: ", ref)
    print("Max Absolute Error: ", diff[max_abs_error_posi])
    print("Gloden Value(Absolute): ", ref[max_abs_error_posi]);
    print("Result Value(Absolute): ", ret[max_abs_error_posi]);
    print("Max Relative Error: ", relative[max_rel_error_posi]);
    print("Gloden Value(Relative): ", ref[max_rel_error_posi]);
    print("Result Value(Relative): ", ret[max_rel_error_posi]);

    error_count = np.sum(mask)
    print("Error Num: ", error_count);

    if np.any(mask) or np.any(np.isnan(ret)) or np.any(np.isinf(ret)):
        print("Status: FAILED.")
    else:
        print("Status: SUCCESS.")


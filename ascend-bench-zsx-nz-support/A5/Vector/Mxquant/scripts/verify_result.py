#!/usr/bin/python3
# coding=utf-8
#
# Copyright (C) 2023-2024. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================

import sys
import numpy as np
import os
import json
# for float16
relative_tol = 1e-3
absolute_tol = 1e-5
error_tol = 1e-3


def print_binary_head(file_path, num_bytes=16):
    if not os.path.exists(file_path):
        print(f"错误: 文件 '{file_path}' 不存在")
        return


    with open(file_path, "rb") as f:
        data = f.read(num_bytes)

    if not data:
        print("文件为空。")
        return

    output_list = []

    for byte in data:
        bin_str = f"{byte:08b}"
        formatted_byte = f"{bin_str[:4]} {bin_str[4:]}"
        output_list.append(formatted_byte)
    final_output = " | ".join(output_list)
    print(f"Read {len(data)} bytes from '{file_path}':")
    print("-" * 60)
    print(final_output)
    print("-" * 60)



def get_fp_lut(e_bits, m_bits, bias, treat_max_exp_as_normal=True):
    total_bits = 1 + e_bits + m_bits
    n_values = 1 << total_bits
    lut = np.zeros(n_values, dtype=np.float32)
    max_e_val = (1 << e_bits) - 1
    for i in range(n_values):
        s = (i >> (e_bits + m_bits)) & 0x1
        e = (i >> m_bits) & max_e_val
        m = i & ((1 << m_bits) - 1)
        if e == 0:
            val = ((-1) ** s) * (2 ** (1 - bias)) * (m / (2 ** m_bits))
        elif e == max_e_val:
            if treat_max_exp_as_normal:
                val = ((-1) ** s) * (2 ** (e - bias)) * (1 + m / (2 ** m_bits))
            else:
                if m == 0:
                    val = np.inf * ((-1) ** s)
                else:
                    val = np.nan
        else:
            val = ((-1) ** s) * (2 ** (e - bias)) * (1 + m / (2 ** m_bits))
        lut[i] = val
    return lut


LUT_FP8_E4M3 = get_fp_lut(4, 3, 7)
LUT_FP4_E2M1 = get_fp_lut(2, 1, 1)

def read_fp4(file_path):
    raw_bytes = np.fromfile(file_path, dtype=np.uint8)
    high_nibbles = raw_bytes >> 4
    low_nibbles = raw_bytes & 0x0F

    n = raw_bytes.size
    packed_indices = np.empty(n * 2, dtype=np.uint8)
    packed_indices[0::2] = high_nibbles
    packed_indices[1::2] = low_nibbles

    fp4_data = LUT_FP4_E2M1[packed_indices]
    return fp4_data


def operator_read_fp4(file_path):
    raw_bytes = np.fromfile(file_path, dtype=np.uint8)
    high_nibbles = raw_bytes >> 4
    low_nibbles = raw_bytes & 0x0F

    n = raw_bytes.size
    packed_indices = np.empty(n * 2, dtype=np.uint8)
    packed_indices[0::2] = low_nibbles
    packed_indices[1::2] = high_nibbles

    fp4_data = LUT_FP4_E2M1[packed_indices]
    return fp4_data


def read_fp8(file_path, fmt='e4m3'):
    raw_bytes = np.fromfile(file_path, dtype=np.uint8)

    if fmt == 'e4m3':
        fp8_data = LUT_FP8_E4M3[raw_bytes]
    else:
        raise NotImplementedError("Only support E4M3 for now")
    return fp8_data

def read_fp16(file_path):
    fp16_data = np.fromfile(file_path, dtype=np.float16)
    return fp16_data.astype(np.float32)

def read_bf16(file_path):

    raw_uint16 = np.fromfile(file_path, dtype=np.uint16)
    raw_uint32 = np.zeros(raw_uint16.shape, dtype=np.uint32)
    raw_uint32 = raw_uint16.astype(np.uint32) << 16

    bf16_data = raw_uint32.view(np.float32)
    return bf16_data


def read_fp32_swap_halves(file_path):
    raw_uint16 = np.fromfile(file_path, dtype=np.uint16)
    if raw_uint16.size % 2 != 0:
        raise ValueError(f"文件大小错误，uint16 数量 ({raw_uint16.size}) 不是 2 的倍数")
    pairs = raw_uint16.reshape(-1, 2)
    high_word = pairs[:, 0].astype(np.uint32)  # 文件中的前 2B -> 移动到高位
    low_word  = pairs[:, 1].astype(np.uint32)  # 文件中的后 2B -> 放在低位
    raw_uint32 = (high_word << 16) | low_word
    fp32_data = raw_uint32.view(np.float32)
    return fp32_data

def analyze_diff(test_array, golden_array, tolerance=1e-5, show_top_diff=True):
    t = test_array.flatten().astype(np.float32)
    g = golden_array.flatten().astype(np.float32)
    if t.shape != g.shape:
        print(f"警告: 形状不一致! Test: {t.shape}, Golden: {g.shape}")
        min_len = min(t.size, g.size)
        t = t[:min_len]
        g = g[:min_len]
    diff = t - g
    mse = np.nanmean(diff ** 2)
    mae = np.nanmean(np.abs(diff))
    if tolerance == 0:
        is_diff = (t != g)
    else:
        is_diff = ~np.isclose(t, g, rtol=0, atol=tolerance)

    diff_count = np.sum(is_diff)
    total_count = t.size
    diff_ratio = diff_count / total_count

    print("=" * 40)
    print(f"差异分析报告")
    print("=" * 40)
    print(f"Total Elements  : {total_count}")
    print(f"Mismatched      : {diff_count}")
    print(f"Mismatch Ratio  : {diff_ratio:.4%}")
    print("-" * 40)
    print(f"MSE (均方误差)  : {mse:.6e}")
    print(f"MAE (平均绝对误差): {mae:.6e}")
    print(f"Max Diff (最大误差): {np.nanmax(np.abs(diff)):.6f}")

    if show_top_diff and diff_count > 0:
        print("-" * 40)
        print("差异样本 (前 5 个不一致的数据):")
        diff_indices = np.where(is_diff)[0]
        for i in diff_indices[:5]:
            print(f"Idx {i:<6} | Test: {t[i]:<10.4f} | Golden: {g[i]:<10.4f} | Diff: {diff[i]:.4f}")

    return mse, diff_count, diff_ratio


if __name__ == '__main__':
    config_path = sys.argv[1]
    with open(config_path) as f:
        cfg = json.load(f)
    output_dtype = cfg["output_dtype"]
    golden, test_result = None, None
    if output_dtype == "float8_e4m3_t":
        test_result = read_fp8('./output/output_z.bin')
        golden = read_fp8('./output/golden.bin')
    else:
        test_result = operator_read_fp4('./output/output_z.bin')
        golden = read_fp4('./output/golden.bin')
    analyze_diff(test_result, golden)



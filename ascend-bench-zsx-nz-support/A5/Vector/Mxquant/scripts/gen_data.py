#!/usr/bin/python3
# coding=utf-8
#
# Copyright (C) 2023-2024. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================

import numpy as np
import torch
import os
import json
import sys
def print_binary_head(file_path, num_bytes=16):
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


eps = 1e-20
def quant_fp_new(x, E, M, g=32):
    eps = 1e-20
    dtype = x.dtype
    x = x.float()
    origin_shape = x.shape
    x = x.reshape(-1, g)
    if(E == 1):
        emax = 0
    else:
        emax = 2**(E-1)
        min_exp = -(2**(E-1)) + 2
    if(E!=4 or M!=3):
        max_norm = 2**emax * (1+(2**M-1)/(2**M))
    else:
        max_norm = 2**emax * (1+(2**M-2)/(2**M))
    scale = (x.abs().amax(-1, keepdim=True) + eps) / max_norm
    scale = 2**torch.ceil(torch.log2(scale+eps))
    x_q = x.abs() / scale
    sign = x.sign()
    if(E != 1):
        x_q_log = torch.log2(x_q + eps)
        x_exp = torch.floor(x_q_log).clip(min=min_exp)
    else:
        x_exp = torch.zeros_like(x_q)
    x_q = torch.round(x_q * 2 ** (-x_exp + M)) * 2 ** (-M + x_exp)
    return (x_q * sign).reshape(origin_shape).to(dtype)


def convert_bf16_to_packed_fp4(tensor_bf16: torch.Tensor, device='cuda') -> torch.Tensor:
    # 索引 (0-15) 对应其 4-bit 二进制表示
    # 格式: S (1bit) | E (2bit) | M (1bit), Bias = 1
    fp4_map = [
        0.0,  # 0000: 0
        0.5,  # 0001: 0.5
        1.0,  # 0010: 1.0
        1.5,  # 0011: 1.5
        2.0,  # 0100: 2.0
        3.0,  # 0101: 3.0
        4.0,  # 0110: 4.0
        6.0,  # 0111: 6.0
        -0.0, # 1000: -0
        -0.5, # 1001: -0.5
        -1.0, # 1010: -1.0
        -1.5, # 1011: -1.5
        -2.0, # 1100: -2.0
        -3.0, # 1101: -3.0
        -4.0, # 1110: -4.0
        -6.0  # 1111: -6.0
    ]
    codebook = torch.tensor(fp4_map, dtype=tensor_bf16.dtype, device=tensor_bf16.device)
    original_shape = tensor_bf16.shape
    flat_input = tensor_bf16.flatten()

    num_elements = flat_input.numel()
    if num_elements % 2 != 0:
        print(f"Warning: Input size {num_elements} is odd. Padding with one 0.0 at the end.")
        flat_input = torch.cat([flat_input, torch.tensor([0.0], dtype=flat_input.dtype, device=flat_input.device)])

    indices = torch.argmin(torch.abs(flat_input.unsqueeze(-1) - codebook), dim=-1).to(torch.uint8)

    high_nibble = indices[0::2]
    low_nibble = indices[1::2]

    packed_data = (high_nibble << 4) | low_nibble

    return packed_data


def gen_golden_data_simple(row = 128, col = 256, quant_type = 0, output_dtype = "float8_e4m3_t"):

    os.makedirs("./input", exist_ok=True)
    os.makedirs("./output", exist_ok=True)
    exponent, mantissa = int(output_dtype[8]), int(output_dtype[10])
    print(exponent, mantissa)
    seed = 99
    torch.manual_seed(seed)
    device = 'cpu'
    dtype = torch.bfloat16
    scaling_factor = 16
    print(row, col, quant_type, output_dtype)
    # x = torch.randn(row, col, device=device, dtype=dtype)
    x = torch.ones(row, col, device=device, dtype=dtype)
    x = x *scaling_factor
    if quant_type == 1: # not tail axis
        golden = quant_fp_new(x.T, exponent, mantissa, 32).T
    else: # tail axis
        golden = quant_fp_new(x, exponent, mantissa, 32)
    if output_dtype == "float8_e4m3_t":
        new_golden = golden.to(torch.float8_e4m3fn)
    else:
        new_golden = convert_bf16_to_packed_fp4(golden)

    gidx = torch.arange(256, dtype=torch.uint8)
    gather_idx = gidx.view(64, 4).t().flatten()


    x.view(torch.int16).numpy().tofile("./input/input_x.bin")
    gather_idx.numpy().tofile("./input/gather_idx.bin")
    new_golden.view(torch.int8).numpy().tofile("./output/golden.bin")


if __name__ == "__main__":

    # row = int(os.getenv('row_num'))
    # col = int(os.getenv('col_num'))
    # quant_type = int(os.getenv('quant_type'))
    # output_dtype = os.getenv('output_dtype')

    config_path = sys.argv[1]
    with open(config_path) as f:
        cfg = json.load(f)
    gen_golden_data_simple(cfg['row_num'], cfg['col_num'], cfg['quant_type'], cfg['output_dtype'])
    print_binary_head("./output/golden.bin")



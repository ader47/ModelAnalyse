import torch
import numpy as np
import os
import argparse
import sys
import json
def rms_norm_golden (x: torch.Tensor, gamma: torch.Tensor, epsilon: float = 1e-6):
    """
    Args:
        x: input tensor [batch, dim], dtype fp32/bf16
        gamma: [dim], dtype fp32
        epsilon: Numerical stability constant
    Returns:
        y: output tensor [batch, dim], dtype bf16
        rstd: reciprocal of the standard deviation [batch], dtype fp32
    """
    # transform to fp32
    if x.dtype != torch.float32:
        x = x.to(torch.float32)
    # rms = sqrt(mean(x^2) + eps), shape [batch, 1]
    rms = torch.sqrt(torch.mean(x * x, dim = -1, keepdim = True) + epsilon)
    # rstd = 1 / rms, shape [batch]
    rstd = 1.0/ rms.squeeze(-1)
    # Normalize: x * rstd
    x_norm = x * rstd.unsqueeze(1)
    # Apply gamma weight
    y = x_norm * gamma.unsqueeze(0)
    # Output cast to bf16
    if y.dtype == torch.float32:
        y = y.to(torch.bfloat16)    
    return y

def bf16_tensor_to_uint16_array(x):
    uint32_view  = x.float().numpy().view(np.uint32)
    bfloat16_aray = (uint32_view >> 16).astype(np.uint16)
    return bfloat16_aray

def gen_golden_data_rmsnorm(batch_size, hidden_size):
    torch.manual_seed(123)
    np.random.seed(123)
    device = 'cpu'
    os.makedirs("./input", exist_ok=True)
    os.makedirs("./output", exist_ok=True)

    # Generate inputs
    x = torch.randn(batch_size,
                     hidden_size, 
                     device=device, 
                     dtype=torch.bfloat16)
    gamma = torch.randn(hidden_size, 
                        device=device, 
                        dtype=torch.float32)

    # Golden computation
    y_ref = rms_norm_golden(x, gamma)

    # Save binary data
    bf16_tensor_to_uint16_array(x).tofile("./input/input_x.bin") # x bf16
    gamma.numpy().tofile("./input/input_gamma.bin")# gamma fp32
    bf16_tensor_to_uint16_array(y_ref).tofile("./output/golden_y.bin")# y bf16
   
    print("Golden data generation completed.")
    print(f"x      : shape={x.shape}, dtype={x.dtype}")
    print(f"gamma  : shape={gamma.shape}, dtype={gamma.dtype}")
    print(f"y      : shape={y_ref.shape}, dtype={y_ref.dtype}")

    print("\nValue ranges:")
    print(f"x     : [{x.min():.3f}, {x.max():.3f}]")
    print(f"gamma : [{gamma.min():.3f}, {gamma.max():.3f}]")
    print(f"y     : [{y_ref.min():.3f}, {y_ref.max():.3f}]")

if __name__ == "__main__":
    # Shape configuration
    # parser = argparse.ArgumentParser(description="Generate golden data for RMSNorm.")
    # parser.add_argument("--batch_size", type=int, default=4096, help="Batch size (default: 18)")
    # parser.add_argument("--hidden_dim", type=int, default=7168, help="Hidden dimension (default: 7168)")
    # args = parser.parse_args()
    config_path = sys.argv[1]
    with open(config_path) as f:
        cfg = json.load(f)
    gen_golden_data_rmsnorm(batch_size=cfg['row_num'], hidden_size= cfg['col_num'])
## 目录结构介绍

```
RMSNormTransposeFuse/
├── input/                               # 输入数据
│   ├── input_gamma.bin                  # 输入数据gamma
│   └── input_x.bin                      # 输入数据x
├── output/                              # 输出数据
│   ├── golden_yt.bin                    # 转置后的y真值数据，用于验证算子正确性
│   └── output_y.bin                     # 算子输出y
├── scripts/
│   ├── gen_data.py                      # 输入数据和真值数据生成脚本
│   └── verify_result.py                 # 验证输出数据和真值数据是否一致的验证脚本
├── op/                                  # 算子编译生成的.o文件
├── config.json                          # 测试配置
├── CMakeLists.txt                       # 编译工程文件
├── rmsnorm_transpose_fuse.cpp           # rmsnorm和transpose融合算子主程序
├── src/
│   ├── collectives.h                    # 常用函数
│   └── rmsnorm_transpose_fuse_xxx.h     # 算子函数
├── collectives.h                # 常用函数
└── test.cpp                     # 测试主程序
```

## 运行算子样例

### 1. 配置环境变量

```bash
source ../../scripts/setenv.sh
```

### 2. 编译算子

```bash
bash ../../scripts/build.sh Norm/RMSNormTransposeFuse
```

### 3. 测试算子

```bash
bash ../../scripts/test.sh Norm/RMSNormTransposeFuse
```

## 配置参数说明

`config.json` 文件包含以下配置参数：

| 参数 | 类型 | 说明 | 约束 |
|:-----|:-----|:-----|:-------|
| device_id | int | 设备ID | 0 |
| row_num | int | 输入矩阵行数 | 可被3整除 |
| col_num | int | 输入矩阵列数（尾轴维度） | 5120/7168 |
| dim3_len | int | 第三维长度 | 128 |
| block_num | int | 核数 | 0-64 |
| input_location | string | 输入数据位置：hbm表示从HBM加载，l2表示从L2加载 | l2/hbm |
| ub_reuse | int | UB复用标识：0表示不复用，1表示复用；col_num为7168时需开启UB复用 | 0/1 |
| test_mode | string | 测试类型：test表示功能测试，prof表示性能测试 | test/prof |

### 配置示例

```json
{
    "device_id": 0,
    "row_num": 4096,
    "col_num": 5120,
    "dim3_len": 128,
    "block_num": 64,
    "input_location": "l2",
    "test_mode": "test",
    "ub_reuse": 0
}
```

## 功能说明

RmsNormTransposeFuse算子功能：RMSNorm输入输出维度均为（row_num， col_num）,随后，将RMSNorm输出的最后一维拆分成head_num x 128, 得到(row_num, head_num, 128)形状后，执行 102 转置（即维度重排 [0, 1, 2] → [1, 0, 2]），将其重排为 (head_num, row_num, 128)的形状，以适配后续计算。输入为bfloat16格式，输出为bfloat16, 计算使用float32。
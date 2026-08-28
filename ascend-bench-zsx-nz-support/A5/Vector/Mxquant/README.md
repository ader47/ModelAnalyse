# mxquant

支持mxquant算子的benchmark测试。

## 目录结构

```
Mxquant/
├── input/                       # 输入数据
│   └── input_x.bin              # 输入数据x
├── output/                      # 输出数据
│   ├── golden.bin               # Golden数据，用于验证算子正确性
│   ├── output_scale.bin         # 算子输出scale
│   └── output_z.bin             # 算子输出y
├── scripts/
│   ├── gen_data.py              # 输入数据和真值数据生成脚本
│   └── verify_result.py         # 验证输出数据和真值数据是否一致的验证脚本
├── op/                          # 算子编译生成的.o文件
├── config.json                  # 测试配置
├── CMakeLists.txt               # 编译工程文件
├── mxquant.cpp                  # 算子主程序
├── src                          # 算子kernel文件
│   ├── mxquant_xxx.h               
│   └── collectives.h            # 常用函数 
└── test.cpp                     # 测试主程序
```

`config.json` 文件包含以下配置参数：

| 参数 | 类型 | 说明 | 约束 |
|:-----|:-----|:-----|:-------|
| device_id | int | 设备ID | 0 |
| row_num | int | 输入矩阵行数 | 16384 |
| col_num | int | 输入矩阵列数 | 2048 |
| block_num | int | 核数 | 64 |
| input_dtype | string | 输入数据类型 | bfloat16_t |
| output_dtype | string | 输出数据类型 | float8_e4m3_t |
| quant_axis | string | 量化轴：0表示尾轴，1表示非尾轴 | 0 |
| input_location | string | 输入数据存储位置：hbm表示hbmtol2，l2表示l2tol2 | hbm |
| test_mode | string | 测试类型：test表示功能测试，prof表示性能测试 | test |

scale type默认是E8M0，输出数据默认存储在L2。

### 配置示例

```json
{
    "device_id": 0,
    "row_num": 16384,
    "col_num": 2048,
    "block_num": 64,
    "input_dtype": "bfloat16_t",
    "output_dtype": "float8_e4m3_t",
    "quant_axis": "0",
    "test_mode": "test",
    "input_location": "hbm"
}
```

## 功能说明

mxquant算子采用动态量化方式，量化粒度为g32，实时计算得到E8M0的scale值，并且将高精度类型的数据量化为MXFP4或MXFP8类型。
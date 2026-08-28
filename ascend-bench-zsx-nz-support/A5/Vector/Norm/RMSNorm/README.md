## 目录结构介绍

```
RMSNorm/
├── input/                       # 输入数据
│   ├── input_gamma.bin          # 输入数据gamma
│   └── input_x.bin              # 输入数据x
├── output/                      # 输出数据
│   ├── golden_y.bin             # Golden数据，用于验证算子正确性
│   └── output_y.bin             # 算子输出y
├── scripts/
│   ├── gen_data.py              # 输入数据和真值数据生成脚本
│   └── verify_result.py         # 验证输出数据和真值数据是否一致的验证脚本
├── op/                          # 算子编译生成的.o文件
├── config.json                  # 测试配置
├── CMakeLists.txt               # 编译工程文件
├── rmsnorm.cpp              # 算子主程序
├── src/
│   ├── collectives.h            # 常用函数
│   └── rmsnorm_xxx.h            # rmsnorm算子实现
└── test.cpp                     # 测试主程序
```

## 配置参数说明

`config.json` 文件包含以下配置参数：

| 参数 | 类型 | 说明 | 约束 |
|:-----|:-----|:-----|:-------|
| device_id | int | 设备ID | 0 |
| row_num | int | 输入矩阵行数 | 无 |
| col_num | int | 输入矩阵列数（尾轴维度） | 5120/7168 |
| block_num | int | AIV核数 | 0-64 |
| ub_reuse | int | UB复用标识：0表示不复用，1表示复用， col_num为7168时需开启UB复用 | 1/0 |
| input_location | string | 输入数据位置：hbm表示从HBM加载，l2表示从L2加载 | hbm/l2 |
| test_mode | string | 测试类型：test表示功能测试，prof表示性能测试 | test/prof |

### 配置示例

```json
{
  "device_id": 0,
  "row_num": 4096,
  "col_num": 5120,
  "block_num": 64,
  "ub_reuse": 1,
  "input_location": "hbm",
  "test_mode": "test"
}
```

## 功能说明

RmsNorm算子功能：RmsNorm算子是大模型常用的归一化操作，相比LayerNorm算子，其去掉了减去均值的部分。输入为bfloat16格式，输出为bfloat16, 计算使用float32。
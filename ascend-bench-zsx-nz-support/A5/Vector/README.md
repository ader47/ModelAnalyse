# ascend-bench

支持A5、A6、A7等代际，Vector算子的benchmark建模，支持功能测试和性能测试。

## 算子列表

| 算子名称      |   输入数据类型   |        输出数据类型 |
|:----------|:----------:|--------------:|
| mxquant   | bfloat16_t | float8_e4m3_t |
| mxquant   |    bfloat16_t     | float4_e2m1_t |
| rmsnorm   | bfloat16_t | bfloat16_t |
| rmsnorm_transpose_fuse   | bfloat16_t | bfloat16_t |

## 目录结构

```
ascend-bench/A5/Vector/
├── Norm/
│   ├── RMSNorm/                  # RMSNorm算子
│   │   ├── config.json           # 测试配置
│   │   └── ...
│   └── RMSNormTransposeFuse/     # RMSNorm转置融合算子
│       ├── config.json           # 测试配置
│       └── ...
├── Mxquant/                      # 量化算子
│   ├── config.json               # 测试配置
│   └── ...
└── scripts/
    ├── setenv.sh                 # 环境变量配置
    ├── build.sh                  # 编译算子
    └── test.sh                   # 测试算子
```

## 运行算子样例
### 1. 下载第三方库
```bash
wget https://github.com/nlohmann/json/releases/latest/download/json.hpp
```
将得到的json.hpp放入./common/include文件夹中

### 2. 配置环境变量

```bash
source ./scripts/setenv.sh
```

### 3. 编译算子

```bash
bash ./scripts/build.sh <算子目录>

# 示例：编译RMSNorm算子
bash ./scripts/build.sh Norm/RMSNorm

# 示例：编译Mxquant算子
bash ./scripts/build.sh Mxquant
```

### 4. 测试算子

```bash
bash ./scripts/test.sh <算子目录>

# 示例：测试RMSNorm算子
bash ./scripts/test.sh Norm/RMSNorm

# 示例：测试Mxquant算子
bash ./scripts/test.sh Mxquant
```
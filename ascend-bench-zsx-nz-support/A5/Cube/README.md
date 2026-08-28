# CUBE BENCHMARK使用说明
## 支持情况
|DataTypeA|DataTypeB|DataTypeC|LayoutTagA|LayoutTagB|LayoutTagC|
|---------|---------|---------|----------|----------|----------|
|half|half|half|RowMajor,ColumnMajor,zN, nZ|RowMajor,ColumnMajor,zN, nZ|RowMajor|
|float|float|float|RowMajor,ColumnMajor,zN, nZ|RowMajor,ColumnMajor,zN, nZ|RowMajor|
|float8_e4m3_t|float8_e4m3_t|float|RowMajor,ColumnMajor,zN, nZ|RowMajor,ColumnMajor,zN, nZ|RowMajor|

各类型对应的枚举和值如下表:
|Type|Tag|Value|
|---------|---------|---------|
|half|DataTypeTag::TagHalf|0|
|float|DataTypeTag::TagFloat|1|
|bfloat16_t|DataTypeTag::TagBFloat16_t|2|
|float8_e4m3_t|DataTypeTag::TagFloat8_e4m3_t|3|
|float8_e5m2_t|DataTypeTag::TagFloat8_e5m2_t|4|
|RowMajor|LayoutTag::TagRowMajor|0|
|ColumnMajor|LayoutTag::TagColumnMajor|1|
|zN|LayoutTag::TagzN|2|
|nZ|LayoutTag::TagnZ|3|

当前支持如下KernelTag:
|KernelTag|功能描述|
|---------|---------|
|CommonMatmul|不切K的普通Matmul模板|


## 代码组织

```shell
.
├── 3rd
│   └── catlass-dev
├── CMakeLists.txt
├── impl
│   ├── kernel
│   │   ├── common_matmul_kernel.h
│   │   └── kernel_utils.h
│   └── scripts
│       ├── templates
│       │   ├── common_matmul_template.py
│       │   ├── ...
│       │   └── launch_map_template.py
│       ├── utils
│       │   └── config.py
│       └── wrapper_code_gen.py
├── include
│   ├── benchmark
│   │   └── gemm
│   │       ├── block
│   │       │   ├── block_mmad_dynamic_common_tla.hpp
│   │       │   ├── ...
│   │       │   ├── block_mmad.hpp
│   │       │   └── block_swizzle.hpp
│   │       ├── dispatch_policy.hpp
│   │       └── kernel
│   │           ├── ...
│   │           └── dynamic_common_matmul_tla.hpp
│   ├── csv.h
│   ├── do_tiling.h
│   ├── dynamic_optimized_matmul.h
│   ├── launch_map.h
│   ├── platform_info.h
│   ├── select_kernel.h
│   ├── tiling_params.h
│   └── tools.h
├── README.md
├── scripts
│   └── build.sh
└── src
    └── dynamic_optimized_matmul_fp16_fp16_fp16_common_matmul.cpp
```

## 使用示例

1.简单执行
```shell
# 编译
bash script/build.sh

# 执行
# M,N,K,LayoutA,LayoutB,DTagA,DTagB,DTagC,KernelTag,DeviceId
./output/bin/a5_dynamic_optimized_matmul 512 512 256 RowMajor ColumnMajor half half half CommonMatmul 0
```

2.精度测试
```shell
# 单shape精度测试
# M,N,K,LayoutA,LayoutB,DTagA,DTagB,DTagC,KernelTag,DeviceId
python scrpits/matmul_accur_test.py 512 512 256 RowMajor ColumnMajor half half half CommonMatmul 0

# 批量shape精度测试
python scrpits/perf_test.py -a scrpits/matmul_accur_test.py -i csv/test.csv -m accur_check -c 0
```

3.性能测试
```shell
# 单shape性能测试
# M,N,K,LayoutA,LayoutB,DTagA,DTagB,DTagC,KernelTag,DeviceId
msprof op ./output/bin/a5_dynamic_optimized_matmul 512 512 256 RowMajor ColumnMajor half half half CommonMatmul 0

# 批量shape性能测试
python scrpits/perf_test.py -a ./output/bin/a5_dynamic_optimized_matmul -i csv/test.csv -m single_prof -c 2,3

# 批量高速性能测试
python scrpits/perf_test.py -a ./output/bin/a5_dynamic_optimized_matmul -i csv/test.csv -m batch_prof -c 2,3
```


# David V100 Micro-Kernel 测试工程

本仓库提供 David V100 Micro-Kernel 级别的测试工程代码及单算子测试用例集，支持指令级单算子的性能 Profiling 与指令级验证。

---

## 1. 环境准备

在开始测试前，请确保已正确配置 CANN 开发环境。

1.  **配置路径**：打开 `set_env.sh`，将 `$ASCEND_TOOLKIT_HOME` 变量修改为当前环境中的 CANN 包实际安装路径。
2.  **加载变量**：
    ```bash
    source set_env.sh
    ```

## 2. 编译配置

工程支持针对不同核心类型（Core Type）进行编译。

### 步骤 A：指定核心类型
修改 `test_template.h` 中的 `CORE_TYPE` 变量：
* **Vector 算子**：设置 `CORE_TYPE = "vec"`
* **MIX/Cube 算子**：设置 `CORE_TYPE = "cube"`

### 步骤 B：执行编译脚本
根据目标算子类型执行对应的编译指令：
* **AIV 算子**：`./run_test.sh dav-c310-vec`
* **AIC 算子**：`./run_test.sh dav-c310-cube`
* **MIX 算子**：`./run_test.sh mix`

## 3. 测试入参构造

本工程采用二进制形式传入指令入参，以支持多算子的灵活切换。

1.  **参数配置**：编辑 `args_config.json`，根据测试需求修改特定参数。
2.  **生成指令**：
    ```bash
    python3 cmd_constructor.py
    ```
    运行后将生成对应的测试指令字符串。

## 4. 单算子 Profiling 测试

### 4.1 用例选择
修改 `new_test.cce` 中的主函数（如 `microbenchmark_mix_xxx`中的`GM_TO_L1<half>(FUN_ARGS_CALL());`），指定需要调用的具体测试用例。

### 4.2 执行 Profiling
使用 `msprof` 工具进行性能数据采集。
> **注意**：下述指令中的十六进制/十进制长参数由 `cmd_constructor.py` 生成。

```bash
# 示例：使用 msprof op 采集算子性能
msprof op --application="./test_template 1 1000 0 1 8192 0 0 0 0 0 0 1 8192 0 0 0 0 0 0 256 256 256 256 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 512 0 64 256 64 0 1 0 0 0 1 0 0 1" --output="./log_ca"
```

## 5. 批量测试

对于大规模指令验证，可以使用 `batch_prof_test.py` 脚本进行自动化测试。
脚本内置了两类核心测试函数，分别对应不同的指令集验证需求：

| 函数名称 | 适用场景 |
| :--- | :--- |
| **`batch_esl_processing()`** | **GM2L1/UB** 等通用搬运与计算指令批量测试 |
| **`batch_esl_processing_nd2nz()`** | **ND2NZ** 格式转换指令专项批量测试 |
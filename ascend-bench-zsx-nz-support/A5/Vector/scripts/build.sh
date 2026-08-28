#!/bin/bash
set -e

# 用法: bash scripts/build.sh <算子路径> (如 Mxquant 或 Norm/RMSnorm)
OP_RELATIVE_PATH=$1

if [ -z "$OP_RELATIVE_PATH" ]; then
    echo "用法: bash scripts/build.sh <算子目录>"
    exit 1
fi



# 获取项目根目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
TARGET_DIR="${PROJECT_ROOT}/${OP_RELATIVE_PATH}"


if [ ! -d "$TARGET_DIR" ]; then
    echo "错误: 目录 $TARGET_DIR 不存在"
    exit 1
fi

echo "--- 准备编译算子: $OP_RELATIVE_PATH ---"

# 进入具体算子目录编译
cd "$TARGET_DIR"
rm -rf build && mkdir build && cd build

# 关键：向 cmake 传递项目根目录作为 SOURCE_DIR
cmake "$PROJECT_ROOT" \
    -DCMAKE_BUILD_TYPE=Release \
    -DOP_TARGET_DIR="$TARGET_DIR" \
    -DASCEND_HOME_PATH="$ASCEND_HOME_PATH"
make ascendc_kernel test -j32

# 整理产物
mkdir -p "${TARGET_DIR}/op"
find ${TARGET_DIR}/build -name "*.o" -exec cp -f {} "${TARGET_DIR}/op/" \;
find ${TARGET_DIR}/build -name "test" -exec cp -f {} "${TARGET_DIR}/" \;

echo "--- 编译完成 ---"
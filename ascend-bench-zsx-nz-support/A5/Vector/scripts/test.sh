#!/bin/bash
set -e

# 用法: bash scripts/test.sh <算子路径> (如 Mxquant 或 Norm/RMSnorm)
OP_RELATIVE_PATH=$1
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
TARGET_DIR="${PROJECT_ROOT}/${OP_RELATIVE_PATH}"


cd $TARGET_DIR
python3 scripts/gen_data.py config.json

EXECUTABLE="test"
if [[ ${test_type} == "prof" ]]; then # 测性能
    if [ $(find -type d -name prof_ca|wc -l) -gt 0 ]; then
        rm -rf prof_ca
    fi
    msprof --application=./${EXECUTABLE} config.json --output=./prof_ca
else # 仅测正确性
    ./${EXECUTABLE} config.json
fi
python3 scripts/verify_result.py config.json

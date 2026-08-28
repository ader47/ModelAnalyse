#
# Copyright (c) 2024 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
#
cmake_minimum_required(VERSION 3.12)
project(AscendC_Project LANGUAGES CXX)

# 1. 确定系统架构
if (CMAKE_HOST_SYSTEM_PROCESSOR MATCHES "aarch64")
    set(ARCH aarch64)
else()
    set(ARCH x86_64)
endif()

# 2. 设置 CANN 路径 (优先读取环境变量)
set(ASCEND_HOME_PATH $ENV{ASCEND_HOME_PATH})
if (NOT ASCEND_HOME_PATH)
    set(ASCEND_HOME_PATH /usr/local/Ascend/latest)
endif()

# 3. 加载自定义 CCE 编译器定义 
message("==CMAKE_CURRENT_SOURCE_DIR${CMAKE_CURRENT_SOURCE_DIR}")
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/../../common/cmake")
include(CMakeDetermineCCECompiler)
include(CMakeCCEInformation)
enable_language(CCE) # 必须在加载完信息后启用

# 4. 加载业务逻辑模块
include(AscendCOperatorConfig)

# 5. 公共头文件和库路径(应该还是有冗余的)
include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/include/
    ${CMAKE_CURRENT_SOURCE_DIR}/../../common/include
    ${ASCEND_HOME_PATH}/${ARCH}-linux/include/
    ${ASCEND_HOME_PATH}/${ARCH}-linux/include/hccl/
    ${ASCEND_HOME_PATH}/${ARCH}-linux/include/experiment
    ${ASCEND_HOME_PATH}/${ARCH}-linux/
    ${ASCEND_HOME_PATH}/${ARCH}-linux/include/experiment/runtime/
    ${ASCEND_HOME_PATH}/${ARCH}-linux/include/experiment/msprof/
    ${CMAKE_SOURCE_DIR}/src/3rdparty/spdlog/include
    ${CMAKE_SOURCE_DIR}/src/3rdparty/
)
link_directories(${ASCEND_HOME_PATH}/${ARCH}-linux/lib64/)
message("${ASCEND_HOME_PATH}/${ARCH}-linux/lib64/")
if (OP_TARGET_DIR)
    message(STATUS "Building operator in: ${OP_TARGET_DIR}")
    add_subdirectory(${OP_TARGET_DIR} ${CMAKE_BINARY_DIR}/op_build)
else()
    message(FATAL_ERROR "OP_TARGET_DIR not set. Please use build.sh")
endif()
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

cmake_minimum_required(VERSION 3.16)
find_package(ASC REQUIRED)
project(Catlass LANGUAGES ASC CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT DEFINED ENV{ASCEND_HOME_PATH})
    message(FATAL_ERROR "Cannot find ASCEND_HOME_PATH, please run set_env.sh.")
else()
    set(ASCEND_HOME_PATH $ENV{ASCEND_HOME_PATH})
endif()

find_package(Python3 REQUIRED)

if(NOT DEFINED NPU_MODEL OR NPU_MODEL STREQUAL "")
    execute_process(
        COMMAND ${Python3_EXECUTABLE} -c "import acl;print(acl.get_soc_name())"
        OUTPUT_VARIABLE NPU_MODEL
        ERROR_QUIET
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    if(NPU_MODEL STREQUAL "")
        message(WARNING "Failed to get NPU_MODEL. Simulator or aclnn example may not work.\nYou can set NPU_MODEL manually by -DNPU_MODEL=Ascendxxxyy.")
    else()
        message("Detected NPU_MODEL: ${NPU_MODEL}")
    endif()
endif()

execute_process(
    COMMAND ${Python3_EXECUTABLE} -c "import acl;print(acl.get_cann_version(0)[0]['version'])"
    OUTPUT_VARIABLE CANN_VERSION
    ERROR_QUIET
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
message("Detected CANN_VERSION: ${CANN_VERSION}")

if(NOT DEFINED CMAKE_BUILD_TYPE OR NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Release")
endif()

set(CATLASS_ARCH 3510)

if(NOT DEFINED CATLASS_ARCH OR NOT CATLASS_ARCH)
    message(WARNING "CATLASS_ARCH is not defined, use default value \"2201\"")
    set(CATLASS_ARCH 2201)
endif()

add_compile_definitions(_GLIBCXX_USE_CXX11_ABI=1)
add_compile_definitions(CATLASS_ARCH=3510)
add_compile_options($<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-${CATLASS_ARCH}>)
# add_compile_options($<$<COMPILE_LANGUAGE:ASC>:--cce-aicore-arch=dav-c310>)

if(DEFINED ENABLE_PRINT AND ENABLE_PRINT)
    add_compile_options($<$<COMPILE_LANGUAGE:ASC>:--cce-enable-print>)
endif()

set(CATLASS_INCLUDE_DIR ${PROJECT_SOURCE_DIR}/3rd/catlass/include)

# Compile options for secure compile
if(CMAKE_BUILD_TYPE STREQUAL "Release")
    set(CMAKE_SKIP_RPATH TRUE)
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-fstack-protector-strong>)
    add_compile_options("SHELL:$<$<COMPILE_LANGUAGE:ASC>:-Xhost-start -fstack-protector-strong -Xhost-end>")
    add_link_options(-Wl,-z,relro,-z,now)
    add_link_options(-Wl,-z,noexecstack)
    add_link_options(-s)
endif()

# Common compile options
add_compile_options(
    $<$<COMPILE_LANGUAGE:ASC>:-Wno-macro-redefined>
    $<$<COMPILE_LANGUAGE:ASC>:-Wno-ignored-attributes>
    $<$<COMPILE_LANGUAGE:ASC>:-Wno-unused-value>
)

link_directories(${ASCEND_HOME_PATH}/lib64)
link_libraries(dl tiling_api platform c_sec nnopbase ascendcl)

if(EXISTS ${ASCEND_HOME_PATH}/lib64/libunified_dlog.so)
    link_libraries(unified_dlog)
endif()
# CANN 9.0.0.beta2 incompatible change
if(EXISTS ${ASCEND_HOME_PATH}/lib64/libascendalog.so)
    link_libraries(ascendalog)
endif()

execute_process(
    COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/impl/scripts/wrapper_code_gen.py
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/impl/scripts
)

include_directories(
    ${ASCEND_HOME_PATH}/include
    ${ASCEND_HOME_PATH}/include/experiment/runtime
    ${ASCEND_HOME_PATH}/include/experiment/msprof
    ${ASCEND_HOME_PATH}/include/aclnn
    ${CMAKE_CURRENT_SOURCE_DIR}/impl
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/baseline
    ${CMAKE_CURRENT_SOURCE_DIR}/3rd/catlass/examples/common
    ${CATLASS_INCLUDE_DIR}
)

add_custom_target(benchmark_gen_code)
file(GLOB_RECURSE AUTO_GEN_CODE_SRC CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/impl/scripts/*.py)
add_custom_command(
    TARGET benchmark_gen_code
    COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/impl/scripts/wrapper_code_gen.py
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/impl/scripts
    DEPENDS ${AUTO_GEN_CODE_SRC}
    COMMENT "Generate wrapper code, launch_map.h ...done"
)

# add_compile_definitions(TILING_KEY_VAR)
file(GLOB CATLASS_SHARED_LIB_SRC CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/impl/wrapper/*.cpp)
set_source_files_properties(${CATLASS_SHARED_LIB_SRC} PROPERTIES LANGUAGE ASC)

set(BATCH_SIZE 200)
list(LENGTH CATLASS_SHARED_LIB_SRC TOTAL_FILES)
math(EXPR BATCH_COUNT "(${TOTAL_FILES} + ${BATCH_SIZE} - 1) / ${BATCH_SIZE} - 1")

set(BENCHMARK_DYNAMIC_OPTIMIZED_MATMUL_LIBS "")
foreach(BATCH_INDEX RANGE ${BATCH_COUNT})
    math(EXPR START_INDEX "${BATCH_INDEX} * ${BATCH_SIZE}")
    math(EXPR END_INDEX "${START_INDEX} + ${BATCH_SIZE}")
    math(EXPR ACTUAL_SIZE "${BATCH_SIZE}")
    if(${END_INDEX} GREATER TOTAL_FILES)
        math(EXPR ACTUAL_SIZE "${TOTAL_FILES} - ${BATCH_INDEX} * ${BATCH_SIZE}")
    endif()
    list(SUBLIST CATLASS_SHARED_LIB_SRC ${START_INDEX} ${ACTUAL_SIZE} CURRENT_FILES)

    set(SHARED_LIB_NAME "benchmark_kernel_batch_${BATCH_INDEX}")
    add_library(${SHARED_LIB_NAME} SHARED ${CURRENT_FILES})
    list(APPEND BENCHMARK_DYNAMIC_OPTIMIZED_MATMUL_LIBS ${SHARED_LIB_NAME})
endforeach()

add_link_options(-Wl,-rpath,${CMAKE_CURRENT_SOURCE_DIR}/output/shared_lib)
link_libraries(runtime opapi)

# catlass matmul
add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-O3>)
set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/src/dynamic_optimized_matmul.cpp PROPERTIES LANGUAGE ASC)
add_executable(a5_dynamic_optimized_matmul ${CMAKE_CURRENT_SOURCE_DIR}/src/dynamic_optimized_matmul.cpp)
target_link_libraries(a5_dynamic_optimized_matmul PRIVATE ${BENCHMARK_DYNAMIC_OPTIMIZED_MATMUL_LIBS})

add_executable(a5_aclnn_fp16_fp16_fp16_matmul ${CMAKE_CURRENT_SOURCE_DIR}/baseline/aclnn_matmul_fp16_fp16_fp16_nd.cpp)
add_executable(a5_aclnn_bf16_bf16_bf16_matmul ${CMAKE_CURRENT_SOURCE_DIR}/baseline/aclnn_matmul_bf16_bf16_bf16_nd.cpp)
add_executable(a5_aclnn_fp32_fp32_fp32_matmul ${CMAKE_CURRENT_SOURCE_DIR}/baseline/aclnn_matmul_fp32_fp32_fp32_nd.cpp)
add_executable(
    a5_aclnn_fp8e4m3_fp8e4m3_fp16_matmul
    ${CMAKE_CURRENT_SOURCE_DIR}/baseline/aclnn_matmul_fp8e4m3_fp8e4m3_fp16_nd.cpp
)
add_executable(
    a5_aclnn_fp8e4m3_fp8e4m3_fp32_matmul
    ${CMAKE_CURRENT_SOURCE_DIR}/baseline/aclnn_matmul_fp8e4m3_fp8e4m3_fp32_nd.cpp
)
add_executable(
    a5_aclnn_fp4e2m1_fp4e2m1_fp16_scale_fp8e8m0_matmul
    ${CMAKE_CURRENT_SOURCE_DIR}/baseline/aclnn_matmul_fp4e2m1_fp4e2m1_fp16_scale_fp8e8m0_nd.cpp
)
add_executable(
    a5_aclnn_fp4e2m1_fp4e2m1_fp32_scale_fp8e8m0_matmul
    ${CMAKE_CURRENT_SOURCE_DIR}/baseline/aclnn_matmul_fp4e2m1_fp4e2m1_fp32_scale_fp8e8m0_nd.cpp
)
add_executable(
    a5_aclnn_fp8e4m3_fp8e4m3_fp16_scale_fp8e8m0_matmul
    ${CMAKE_CURRENT_SOURCE_DIR}/baseline/aclnn_matmul_fp8e4m3_fp8e4m3_fp16_scale_fp8e8m0_nd.cpp
)
add_executable(
    a5_aclnn_fp8e4m3_fp8e4m3_fp32_scale_fp8e8m0_matmul
    ${CMAKE_CURRENT_SOURCE_DIR}/baseline/aclnn_matmul_fp8e4m3_fp8e4m3_fp32_scale_fp8e8m0_nd.cpp
)

add_custom_target(a5_cube_benchmark)
add_dependencies(a5_cube_benchmark ${BENCHMARK_DYNAMIC_OPTIMIZED_MATMUL_LIBS} 
    a5_dynamic_optimized_matmul
)

add_custom_target(a5_aclnn_matmul)
add_dependencies(a5_aclnn_matmul
    a5_aclnn_fp16_fp16_fp16_matmul
    a5_aclnn_bf16_bf16_bf16_matmul
    a5_aclnn_fp32_fp32_fp32_matmul
    a5_aclnn_fp8e4m3_fp8e4m3_fp16_matmul
    a5_aclnn_fp8e4m3_fp8e4m3_fp32_matmul
    a5_aclnn_fp4e2m1_fp4e2m1_fp16_scale_fp8e8m0_matmul
    a5_aclnn_fp4e2m1_fp4e2m1_fp32_scale_fp8e8m0_matmul
    a5_aclnn_fp8e4m3_fp8e4m3_fp16_scale_fp8e8m0_matmul
    a5_aclnn_fp8e4m3_fp8e4m3_fp32_scale_fp8e8m0_matmul
)

foreach(LIB ${BENCHMARK_DYNAMIC_OPTIMIZED_MATMUL_LIBS})
    install(TARGETS ${LIB} DESTINATION shared_lib COMPONENT a5_cube_benchmark)
    install(TARGETS ${LIB} DESTINATION shared_lib COMPONENT all)
endforeach()
install(TARGETS a5_dynamic_optimized_matmul DESTINATION bin COMPONENT a5_cube_benchmark)
install(TARGETS a5_dynamic_optimized_matmul DESTINATION bin COMPONENT all)

install(TARGETS a5_aclnn_fp16_fp16_fp16_matmul DESTINATION bin COMPONENT a5_aclnn_matmul)
install(TARGETS a5_aclnn_bf16_bf16_bf16_matmul DESTINATION bin COMPONENT a5_aclnn_matmul)
install(TARGETS a5_aclnn_fp32_fp32_fp32_matmul DESTINATION bin COMPONENT a5_aclnn_matmul)
install(TARGETS a5_aclnn_fp8e4m3_fp8e4m3_fp16_matmul DESTINATION bin COMPONENT a5_aclnn_matmul)
install(TARGETS a5_aclnn_fp8e4m3_fp8e4m3_fp32_matmul DESTINATION bin COMPONENT a5_aclnn_matmul)
install(TARGETS a5_aclnn_fp4e2m1_fp4e2m1_fp16_scale_fp8e8m0_matmul DESTINATION bin COMPONENT a5_aclnn_matmul)
install(TARGETS a5_aclnn_fp4e2m1_fp4e2m1_fp32_scale_fp8e8m0_matmul DESTINATION bin COMPONENT a5_aclnn_matmul)
install(TARGETS a5_aclnn_fp8e4m3_fp8e4m3_fp16_scale_fp8e8m0_matmul DESTINATION bin COMPONENT a5_aclnn_matmul)
install(TARGETS a5_aclnn_fp8e4m3_fp8e4m3_fp32_scale_fp8e8m0_matmul DESTINATION bin COMPONENT a5_aclnn_matmul)

install(TARGETS a5_aclnn_fp16_fp16_fp16_matmul DESTINATION bin COMPONENT all)
install(TARGETS a5_aclnn_bf16_bf16_bf16_matmul DESTINATION bin COMPONENT all)
install(TARGETS a5_aclnn_fp32_fp32_fp32_matmul DESTINATION bin COMPONENT all)
install(TARGETS a5_aclnn_fp8e4m3_fp8e4m3_fp16_matmul DESTINATION bin COMPONENT all)
install(TARGETS a5_aclnn_fp8e4m3_fp8e4m3_fp32_matmul DESTINATION bin COMPONENT all)
install(TARGETS a5_aclnn_fp4e2m1_fp4e2m1_fp16_scale_fp8e8m0_matmul DESTINATION bin COMPONENT all)
install(TARGETS a5_aclnn_fp4e2m1_fp4e2m1_fp32_scale_fp8e8m0_matmul DESTINATION bin COMPONENT all)
install(TARGETS a5_aclnn_fp8e4m3_fp8e4m3_fp16_scale_fp8e8m0_matmul DESTINATION bin COMPONENT all)
install(TARGETS a5_aclnn_fp8e4m3_fp8e4m3_fp32_scale_fp8e8m0_matmul DESTINATION bin COMPONENT all)

# 提取自原 mxquant_cmakelists.txt 和 norm_cmakelists.txt 的公共 CCE 编译选项 
set(CCE_COMPILE_OPTION
    -O2 -std=gnu++17
    --cce-aicore-only
    -DASCENDC_DUMP=1
    "SHELL:-mllvm -cce-aicore-stack-size=0x8000"
    "SHELL:-mllvm -cce-aicore-function-stack-size=0x8000"
    "SHELL:-mllvm -cce-aicore-record-overflow=false"
    "SHELL:-mllvm -cce-aicore-addr-transform"
    "SHELL:-mllvm --cce-aicore-jump-expand=true"
)
set(PRIVATE_CCEC_PATH ${CMAKE_SOURCE_DIR}/3rdparty/compiler)
# 设置包含路径
if (EXISTS ${PRIVATE_CCEC_PATH})
    message(STATUS "Using custom ccec include directories")
    set(CCE_INCLUDE_BASE ${PRIVATE_CCEC_PATH})
message("CCE_INCLUDE_BASE = ${CCE_INCLUDE_BASE}")
else ()
    set(CCE_INCLUDE_BASE ${ASCEND_HOME_PATH}/${ARCH}-linux)
message("CCE_INCLUDE_BASE = ${CCE_INCLUDE_BASE}")
message("ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}")
endif ()

# 封装算子目标配置函数
function(add_ascendc_kernel_target TARGET_NAME SOURCE_FILE)
    add_library(${TARGET_NAME} OBJECT ${SOURCE_FILE})
    set_source_files_properties(${SOURCE_FILE} PROPERTIES LANGUAGE CCE)

    # 架构分支逻辑提取 
    if("$ENV{test_type}" STREQUAL "sim")
        set(ARCH_FLAGS --cce-aicore-arch=dav-c310 -D__DAV_C310_VEC__ -D__DAV_C310__)
    else()
        set(ARCH_FLAGS --cce-aicore-arch=dav-c310-vec -D__DAV_C310_VEC__ -D__DAV_C310__)
    endif()

    target_compile_options(${TARGET_NAME} PRIVATE ${CCE_COMPILE_OPTION} ${ARCH_FLAGS} -g)

    # 自动处理包含路径 (应该还是有冗余的)
    if (EXISTS ${ASCEND_HOME_PATH}/${ARCH}-linux/ascendc)
        target_include_directories(${TARGET_NAME} PRIVATE 
            ${ASCEND_HOME_PATH}/toolkit/toolchain/hcc/aarch64-target-linux-gnu/include/c++/7.3.0
            ${ASCEND_HOME_PATH}/toolkit/toolchain/hcc/aarch64-target-linux-gnu/include/c++/7.3.0/aarch64-target-linux-gnu/
            ${CCE_INCLUDE_BASE}/ascendc/include/basic_api/
            ${CCE_INCLUDE_BASE}/ascendc/include/basic_api/impl
            ${CCE_INCLUDE_BASE}/ascendc/include/basic_api/interface
            ${CCE_INCLUDE_BASE}/ascendc/include/highlevel_api
            ${CCE_INCLUDE_BASE}/asc
            ${CCE_INCLUDE_BASE}/asc/include
        )
    else()
        target_include_directories(${TARGET_NAME} PRIVATE 
            ${ASCEND_HOME_PATH}/toolkit/toolchain/hcc/aarch64-target-linux-gnu/include/c++/7.3.0
            ${ASCEND_HOME_PATH}/toolkit/toolchain/hcc/aarch64-target-linux-gnu/include/c++/7.3.0/aarch64-target-linux-gnu/
            ${CCE_INCLUDE_BASE}/tikcpp/tikcfw/
            ${CCE_INCLUDE_BASE}/tikcpp/tikcfw/interface/
            ${CCE_INCLUDE_BASE}/tikcpp/tikcfw/impl/
        )
    endif()
endfunction()
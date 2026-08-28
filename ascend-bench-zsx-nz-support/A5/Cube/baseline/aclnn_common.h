#ifndef BENCHMARK_ACLNN_COMMON_H
#define BENCHMARK_ACLNN_COMMON_H

#include <string>
#include <vector>
#include <iostream>
#include <memory>

#include "acl/acl.h"
#include "aclnnop/aclnn_matmul.h"
#include "aclnnop/aclnn_quant_matmul_v5.h"

#define CALL_RT(x) \
    if (auto ret = (x) != 0) { \
        std::cout << "[ERROR] Failed to exec acl api " << #x << ", result: " << ret; \
        std::cout << " at line " << __LINE__ << " in file " << __FILE__; \
        std::cout << " in function " << __func__ << std::endl; \
        return -1; \
    }

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define CHECK_FREE_RET(cond, return_expr) \
    do {                                  \
        if (!(cond)) {                    \
            Finalize(deviceId, stream);   \
            return_expr;                  \
        }                                 \
    } while (0)

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)


struct Options {
    const std::string HELPER = "exe_name m n k transA transB [deviceId]";

    uint32_t m, n, k, transA, transB;
    uint32_t deviceId = 0;

    Options() = default;

    int Parse(int argc, const char **argv)
    {
        enum class ArgsIndex {
            M_INDEX = 1,
            N_INDEX,
            K_INDEX,
            TRANSA_INDEX,
            TRANSB_INDEX,
            DEVICE_ID_INDEX,
            ARGS_MAX
        };

        if (argc > static_cast<uint32_t>(ArgsIndex::ARGS_MAX) || argc <= static_cast<uint32_t>(ArgsIndex::K_INDEX)) {
            std::cerr << HELPER << std::endl;
            return -1;
        }

        m = std::atoi(argv[static_cast<uint32_t>(ArgsIndex::M_INDEX)]);
        n = std::atoi(argv[static_cast<uint32_t>(ArgsIndex::N_INDEX)]);
        k = std::atoi(argv[static_cast<uint32_t>(ArgsIndex::K_INDEX)]);
        transA = std::atoi(argv[static_cast<uint32_t>(ArgsIndex::TRANSA_INDEX)]);
        transB = std::atoi(argv[static_cast<uint32_t>(ArgsIndex::TRANSB_INDEX)]);
        if (argc == static_cast<uint32_t>(ArgsIndex::ARGS_MAX)) {
            deviceId = std::atoi(argv[static_cast<uint32_t>(ArgsIndex::DEVICE_ID_INDEX)]);
        }
        return 0;
    }
};

size_t GetShapeSize(const std::vector<int64_t> &shape)
{
    size_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

template <typename T>
int CreateAclTensor2d(int nRow, int nCol, int transpose, void **deviceAddr, aclTensor **tensor, aclDataType dataType)
{
    std::vector<int64_t> shape {nRow, nCol};

    auto size = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);

    // Calculate the strides of a contiguous tensor
    std::vector<int64_t> strides(2, 1);
    if (transpose) {
        strides[1] = nRow;
    } else {
        strides[0] = nCol;
    }

    // Call the aclCreateTensor interface to create an aclTensor.
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
        shape.data(), shape.size(), *deviceAddr);
    return 0;
}

template <typename T>
int CreateAclTensor1d(int n, void **deviceAddr, aclTensor **tensor, aclDataType dataType)
{
    std::vector<int64_t> shape {n};

    auto size = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);

    // Calculate the strides of a contiguous tensor
    std::vector<int64_t> strides(1, 1);

    // Call the aclCreateTensor interface to create an aclTensor.
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
        shape.data(), shape.size(), *deviceAddr);
    return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<int64_t> &shape, void **deviceAddr, aclDataType dataType, aclTensor **tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);

    // Calculate the strides of a contiguous tensor
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    // Call the aclCreateTensor interface to create an aclTensor.
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
        shape.data(), shape.size(), *deviceAddr);
    return 0;
}

#endif
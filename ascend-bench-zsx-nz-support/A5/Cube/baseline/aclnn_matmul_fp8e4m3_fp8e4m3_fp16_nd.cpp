#include "aclnn_common.h"

int main(int argc, const char **argv)
{
    Options options;
    if (options.Parse(argc, argv) != 0) {
        return -1;
    }

    uint32_t deviceId = options.deviceId;
    CALL_RT(aclInit(nullptr));
    CALL_RT(aclrtSetDevice(deviceId));
    aclrtStream stream;
    CALL_RT(aclrtCreateStream(&stream));

    uint32_t m = options.m;
    uint32_t n = options.n;
    uint32_t k = options.k;
    bool transA = options.transA;
    bool transB = options.transB;
    printf("M: %d, K: %d, N: %d, transA: %d, transB: %d\n", m, k, n, transA, transB);

    size_t A_size = static_cast<size_t>(m) * k * sizeof(uint8_t);
    size_t B_size = static_cast<size_t>(n) * k * sizeof(uint8_t);
    size_t C_size = static_cast<size_t>(m) * n * sizeof(uint16_t);

    // Allocate memory on the host and device, and read the data.
    void* dA = nullptr;
    void* dB = nullptr;
    void* dC = nullptr;
    void* dX1Scale = nullptr;
    void* dX2Scale = nullptr;

    for (int j = 0; j < 1; j++) {
        aclTensor* tensorA = nullptr;
        aclTensor* tensorB = nullptr;
        aclTensor* tensorC = nullptr;
        aclTensor* x1Scale = nullptr;
        aclTensor* x2Scale = nullptr;

        CreateAclTensor2d<uint8_t>(m, k, transA, &dA, &tensorA, aclDataType::ACL_FLOAT8_E4M3FN);
        CreateAclTensor2d<uint8_t>(k, n, transB, &dB, &tensorB, aclDataType::ACL_FLOAT8_E4M3FN);
        CreateAclTensor2d<uint16_t>(m, n, 0, &dC, &tensorC, aclDataType::ACL_FLOAT16);
        CreateAclTensor1d<uint32_t>(1, &dX1Scale, &x1Scale, aclDataType::ACL_FLOAT);
        CreateAclTensor1d<uint32_t>(1, &dX2Scale, &x2Scale, aclDataType::ACL_FLOAT);

        int8_t cubeMathType = 0;
        uint64_t workspaceSize = 0;
        aclOpExecutor* executor = nullptr;
        // Call the first segment of the aclnnMm interface.
        CALL_RT(aclnnQuantMatmulV5GetWorkspaceSize(tensorA, tensorB, x1Scale, x2Scale, nullptr, nullptr, nullptr,
            nullptr, nullptr, 0, 0, 0, tensorC, &workspaceSize, &executor));

        // Allocate device memory based on the workspaceSize calculated by the first segment of the interface.
        void* workspaceAddr = nullptr;
        if (workspaceSize > 0) {
            CALL_RT(aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
        }
        // Call the second segment of the aclnnMm interface.
        CALL_RT(aclnnQuantMatmulV5(workspaceAddr, workspaceSize, executor, stream));

        CALL_RT(aclrtSynchronizeStream(stream));

        if (workspaceSize > 0) {
            aclrtFree(workspaceAddr);
        }

        aclDestroyTensor(tensorA);
        aclDestroyTensor(tensorB);
        aclDestroyTensor(tensorC);
        aclDestroyTensor(x1Scale);
        aclDestroyTensor(x2Scale);

        CALL_RT(aclrtFree(dA));
        CALL_RT(aclrtFree(dB));
        CALL_RT(aclrtFree(dC));
        CALL_RT(aclrtFree(dX1Scale));
        CALL_RT(aclrtFree(dX2Scale));
    }

    CALL_RT(aclrtResetDevice(deviceId));
    CALL_RT(aclFinalize());

    return 0;
}
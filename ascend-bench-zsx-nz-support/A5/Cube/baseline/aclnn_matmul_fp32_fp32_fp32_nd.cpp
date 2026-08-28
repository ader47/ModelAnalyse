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
    uint32_t transA = options.transA;
    uint32_t transB = options.transB;
    printf("M: %d, K: %d, N: %d, transA: %d, transB: %d\n", m, k, n, transA, transB);

    // Allocate memory on the host and device, and read the data.
    void* dA = nullptr;
    void* dB = nullptr;
    void* dC = nullptr;

    for (int j = 0; j < 1; j++) {
        aclTensor* tensorA = nullptr;
        aclTensor* tensorB = nullptr;
        aclTensor* tensorC = nullptr;

        CreateAclTensor2d<float>(m, k, transA, &dA, &tensorA, aclDataType::ACL_FLOAT);
        CreateAclTensor2d<float>(k, n, transB, &dB, &tensorB, aclDataType::ACL_FLOAT);
        CreateAclTensor2d<float>(m, n, 0, &dC, &tensorC, aclDataType::ACL_FLOAT);

        int8_t cubeMathType = 3;
        uint64_t workspaceSize = 0;
        aclOpExecutor* executor = nullptr;
        // Call the first segment of the aclnnMm interface.
        CALL_RT(aclnnMatmulGetWorkspaceSize(tensorA, tensorB, tensorC, cubeMathType, &workspaceSize, &executor));
        printf("workspaceSize: %ld \n", workspaceSize);

        // Allocate device memory based on the workspaceSize calculated by the first segment of the interface.
        void* workspaceAddr = nullptr;
        if (workspaceSize > 0) {
            CALL_RT(aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
        }
        // Call the second segment of the aclnnMm interface.
        CALL_RT(aclnnMatmul(workspaceAddr, workspaceSize, executor, stream));

        CALL_RT(aclrtSynchronizeStream(stream));

        if (workspaceSize > 0) {
            aclrtFree(workspaceAddr);
        }

        aclDestroyTensor(tensorA);
        aclDestroyTensor(tensorB);
        aclDestroyTensor(tensorC);

        CALL_RT(aclrtFree(dA));
        CALL_RT(aclrtFree(dB));
        CALL_RT(aclrtFree(dC));
    }

    CALL_RT(aclrtResetDevice(deviceId));
    CALL_RT(aclFinalize());

    return 0;
}
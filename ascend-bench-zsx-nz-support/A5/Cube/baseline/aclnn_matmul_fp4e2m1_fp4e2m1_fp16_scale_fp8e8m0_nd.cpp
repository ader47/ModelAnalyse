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
    // 仅支持transA=false,transB=true
    bool transA = options.transA;
    bool transB = options.transB;
    printf("M: %d, K: %d, N: %d, transA: %d, transB: %d\n", m, k, n, transA, transB);

    std::vector<int64_t> x1Shape = {1, m, k};
    std::vector<int64_t> x1ScaleShape = {m, (k+63)/64, 2};
    if (transA) {
        x1Shape = {1, k, m};
        x1ScaleShape = {(k+63)/64, m, 2};
    }
    std::vector<int64_t> x2Shape = {1, k, n};
    std::vector<int64_t> x2ScaleShape = {(k+63)/64, n, 2};
    if (transB) {
        x2Shape = {1, n, k};
        x2ScaleShape = {n, (k+63)/64, 2};
    }
    std::vector<int64_t> outShape = {1, m, n};

    void *x1DeviceAddr = nullptr;
    void *x2DeviceAddr = nullptr;
    void *x2ScaleDeviceAddr = nullptr;
    void *x1ScaleDeviceAddr = nullptr;
    void *outDeviceAddr = nullptr;
    aclTensor *x1 = nullptr;
    aclTensor *x2 = nullptr;
    aclTensor *x2Scale = nullptr;
    aclTensor *x1Scale = nullptr;
    aclTensor *out = nullptr;

    int ret = 0;
    ret = CreateAclTensor<uint8_t>(x1Shape, &x1DeviceAddr, aclDataType::ACL_FLOAT4_E2M1, &x1);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensor<uint8_t>(x2Shape, &x2DeviceAddr, aclDataType::ACL_FLOAT4_E2M1, &x2);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensor<uint8_t>(x1ScaleShape, &x1ScaleDeviceAddr, aclDataType::ACL_FLOAT8_E8M0, &x1Scale);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensor<uint8_t>(x2ScaleShape, &x2ScaleDeviceAddr, aclDataType::ACL_FLOAT8_E8M0, &x2Scale);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensor<uint16_t>(outShape, &outDeviceAddr, aclDataType::ACL_FLOAT16, &out);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    int8_t cubeMathType = 0;
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    int64_t groupSize = 0x100010020; // [1, 1, 32]
    // Call the first segment of the aclnnMm interface.
    CALL_RT(aclnnQuantMatmulV5GetWorkspaceSize(x1, x2, x1Scale, x2Scale, nullptr, nullptr, nullptr, nullptr, nullptr,
                                         transA, transB, groupSize, out, &workspaceSize, &executor));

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

    aclDestroyTensor(x1);
    aclDestroyTensor(x2);
    aclDestroyTensor(x2Scale);
    aclDestroyTensor(x1Scale);
    aclDestroyTensor(out);

    CALL_RT(aclrtFree(x1DeviceAddr));
    CALL_RT(aclrtFree(x2DeviceAddr));
    CALL_RT(aclrtFree(x2ScaleDeviceAddr));
    CALL_RT(aclrtFree(x1ScaleDeviceAddr));
    CALL_RT(aclrtFree(outDeviceAddr));

    CALL_RT(aclrtResetDevice(deviceId));
    CALL_RT(aclFinalize());

    return 0;
}
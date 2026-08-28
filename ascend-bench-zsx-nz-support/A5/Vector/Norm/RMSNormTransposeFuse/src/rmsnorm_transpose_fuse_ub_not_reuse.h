/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef RMSNormTransposeFuseUBNotReuse_H
#define RMSNormTransposeFuseUBNotReuse_H
#include "kernel_operator.h"
using namespace AscendC;
using namespace MicroAPI;

template <typename T, typename T_GAMMA>
class RMSNormTransposeFuseUBNotReuse {
public:
    __aicore__ inline RMSNormTransposeFuseUBNotReuse(){};
    __aicore__ inline void Init(GM_ADDR x,
                                GM_ADDR gamma,
                                GM_ADDR y,
                                uint32_t num_row,
                                uint32_t dim3Len,
                                uint32_t num_col,
                                uint32_t num_cores,
                                TPipe* pipeIn);

    __aicore__ inline void ComputeRMSNorm(__local_mem__ T* xAddr,
                                    __local_mem__ T_GAMMA* gammadAddr,
                                    __local_mem__ T* yAddr,
                                    __local_mem__ float* x_fp32Addr);

    __aicore__ inline void Process()
    {
        if (rows_per_core <= 0) {
            return;
        }
        // Repeated Get() on the same queue returns the same base address.
        // Therefore GetWithOffset() must be used to obtain disjoint buffers.
        xLocal[0] = inQueueX.Get<T>(ub_elems_per_buffer);
        xLocal[1] = inQueueX.GetWithOffset<T>(
                        ub_elems_per_buffer,
                        ub_elems_per_buffer*sizeof(T));
        yLocal[0] = outQueueY.Get<T>(ub_elems_per_buffer);
        yLocal[1] = outQueueY.GetWithOffset<T>(
                        ub_elems_per_buffer,
                        ub_elems_per_buffer*sizeof(T));

        CopyInGamma();
        LocalTensor<T_GAMMA> gammaLocal = inQueueGamma.DeQue<T_GAMMA>();
        __local_mem__ T_GAMMA* gammadAddr = (__local_mem__ T_GAMMA*)gammaLocal.GetPhyAddr();

        uint32_t iterCount  = CeilDiv(rows_per_core * BUFFER_NUM, rows_per_iter);
        // Initialize pipeline events
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);

        for (uint32_t iter  = 0; iter  < iterCount ; iter ++) {
            // Select ping-pong event/buffer
            event_t eventId = (iter & 1) ? EVENT_ID0 : EVENT_ID1;
            // Handle tail iteration
            if (iter  == (iterCount  - 1)) {
                rows_per_time = rows_per_core - ((iterCount  - 1) * rows_per_time);
            }
            // Global memory offset for this iteration
            uint32_t gm_bias = iter  * rows_per_time_fixed * num_col_;
            
            // GM -> UB (MTE2)
            WaitFlag<HardEvent::V_MTE2>(eventId);
            // change to cce can control weather input can store L2 cache
            DataCopy<T>(xLocal[iter  & 1], xGm[gm_bias], num_col_*rows_per_time);
            inQueueX.FreeTensor(xLocal[iter & 1]);

            SetFlag<HardEvent::MTE2_V>(eventId);

            // Vector compute
            WaitFlag<HardEvent::MTE2_V>(eventId);
            WaitFlag<HardEvent::MTE3_V>(eventId);
            Compute(iter, gammadAddr);
            SetFlag<HardEvent::V_MTE2>(eventId);
            SetFlag<HardEvent::V_MTE3>(eventId);

            // UB -> GM (MTE3)
            WaitFlag<HardEvent::V_MTE3>(eventId);
            CopyOutY(iter, yLocal[iter & 1]);
            SetFlag<HardEvent::MTE3_V>(eventId);
        }
        // Drain pipeline
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        // Release all tensors
        inQueueGamma.FreeTensor(gammaLocal);
        inQueueX.FreeTensor(xLocal[0]);
        inQueueX.FreeTensor(xLocal[1]);
        outQueueY.FreeTensor(yLocal[0]);
        outQueueY.FreeTensor(yLocal[1]);
    }

    __aicore__ inline void Compute(uint32_t iter, __local_mem__ T_GAMMA* gammadAddr) {
            LocalTensor<T> curXLocal = xLocal[iter  & 1];
            
            LocalTensor<T> curYLocal = yLocal[iter  & 1];
            LocalTensor<float> x_fp32Local = x_fp32_buf.Get<float>();
            
            __local_mem__ T* xAddr = (__local_mem__ T*)curXLocal.GetPhyAddr();
            __local_mem__ float* x_fp32Addr = (__local_mem__ float*)x_fp32Local.GetPhyAddr();
            __local_mem__ T* yAddr = (__local_mem__ T*)curYLocal.GetPhyAddr();
            ComputeRMSNorm(xAddr, gammadAddr, yAddr, x_fp32Addr);
    }
private:
        __aicore__ inline void CopyInGamma()
        {
            LocalTensor<T_GAMMA> gammaLocal = inQueueGamma.AllocTensor<T_GAMMA>();
            DataCopy<T_GAMMA>(gammaLocal, gammaGm, num_col_);
            inQueueGamma.EnQue(gammaLocal);
        }

        __aicore__ inline void CopyOutY(uint32_t iter, LocalTensor<T> curYLocal)
        {
            AscendC::DataCopyExtParams copyParams{
                static_cast<uint16_t>(dim2Len_), static_cast<uint32_t>(rows_per_time * dim3Len_ * typeSize), 0,
                static_cast<uint32_t>((num_row_ - rows_per_time) * dim3Len_ * typeSize), 0};
            uint64_t offset = (iter  * rows_per_time_fixed * dim3Len_);
            AscendC::DataCopyPad(yGm[offset], curYLocal, copyParams);
        }

private:
        TPipe* pipe;
        // create queues for input/output
        TBuf<TPosition::VECCALC> inQueueX;
        TQue<QuePosition::VECIN, 1> inQueueGamma;
        TBuf<TPosition::VECCALC> outQueueY;
        TBuf<TPosition::VECCALC> x_fp32_buf;

        GlobalTensor<T> xGm;
        GlobalTensor<T_GAMMA> gammaGm;
        GlobalTensor<T> yGm;

        LocalTensor<T> xLocal[2]; // equal to buffer num
        LocalTensor<T> yLocal[2]; // equal to buffer num

        uint32_t typeSize;
        uint32_t num_row_;
        uint32_t dim2Len_;
        uint32_t dim3Len_;
        uint32_t core_offset;
        uint32_t num_col_;
        uint32_t num_cores_;
        uint32_t rows_per_iter;
        uint32_t ub_elems_per_buffer;
        uint32_t GM_LENGTH_PRE_CORE;
        uint32_t BUFFER_NUM;
        uint32_t rows_per_core; // number of calculations rows on each core
        float epsilon;
        float avgFactor;
        int32_t blockIdx_;
        uint32_t rows_per_time;
        uint32_t rows_per_time_fixed;
        constexpr static AscendC::MicroAPI::CastTrait castTrait00 = {
            AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::UNKNOWN,
            AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};

        constexpr static AscendC::MicroAPI::CastTrait castTrait01 = {
            AscendC::MicroAPI::RegLayout::ONE, AscendC::MicroAPI::SatMode::UNKNOWN,
            AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};

        constexpr static AscendC::MicroAPI::CastTrait castTrait10 = {
            AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::NO_SAT,
            AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};

        constexpr static AscendC::MicroAPI::CastTrait castTrait11 = {
            AscendC::MicroAPI::RegLayout::ONE, AscendC::MicroAPI::SatMode::NO_SAT,
            AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
};

template <typename T, typename T_GAMMA>
__aicore__ inline void RMSNormTransposeFuseUBNotReuse<T, T_GAMMA>::Init(GM_ADDR x,
                                                        GM_ADDR gamma,
                                                        GM_ADDR y,
                                                        uint32_t num_row,
                                                        uint32_t dim3Len,
                                                        uint32_t num_col,
                                                        uint32_t num_cores,
                                                        TPipe* pipeIn)
{
    BUFFER_NUM = 2;
    num_row_ = num_row;
    dim3Len_ = dim3Len;
    dim2Len_ = num_col / dim3Len;
    num_col_ = num_col;
    num_cores_ =  num_cores;
    core_offset = CeilDiv(num_row, num_cores);
    
    rows_per_iter = 6;
    ub_elems_per_buffer = rows_per_iter * num_col_ / BUFFER_NUM; // 20K
    typeSize = sizeof(T);

    rows_per_time = rows_per_iter / BUFFER_NUM;
    rows_per_time_fixed = rows_per_iter / BUFFER_NUM;

    blockIdx_ = GetBlockIdx();
    if (blockIdx_ < num_cores - 1) {
        rows_per_core = core_offset;
    } else if (blockIdx_ == num_cores - 1) {
        rows_per_core = num_row - (num_cores - 1) * core_offset;
    } else {
    }

    GM_LENGTH_PRE_CORE = rows_per_core * num_col_;

    epsilon = 1e-6;
    if (num_col_ != 0) {
        avgFactor = (float)1.0 / num_col_;
    } else {
        avgFactor = 0;
    }

    // get start index for current core, core parallel
    xGm.SetGlobalBuffer((__gm__ T*)x + blockIdx_ * core_offset * num_col_, GM_LENGTH_PRE_CORE);
    gammaGm.SetGlobalBuffer((__gm__ T_GAMMA*)gamma, num_col_);
    yGm.SetGlobalBuffer((__gm__ T*)y + blockIdx_ * core_offset * dim3Len_, GM_LENGTH_PRE_CORE);

    // pipe alloc memory to queue, the unit is when rows_per_iter is 6,
    // BUFFER_NUM is 2, x_fp32_buf is 60kB,inQueueX is 60kB, outQueueY is 60kB
    // pipe alloc memory to queue, the unit is Bytes
    pipe = pipeIn;
    pipe->InitBuffer(x_fp32_buf, ub_elems_per_buffer * sizeof(float));
    pipe->InitBuffer(inQueueX, BUFFER_NUM*ub_elems_per_buffer * sizeof(T));
    pipe->InitBuffer(inQueueGamma, 1, num_col_ * sizeof(T_GAMMA));
    pipe->InitBuffer(outQueueY, BUFFER_NUM*ub_elems_per_buffer * sizeof(T));
}


template <typename T, typename T_GAMMA>
__aicore__ inline void RMSNormTransposeFuseUBNotReuse<T, T_GAMMA>::ComputeRMSNorm(
                                    __local_mem__ T* xAddr,
                                    __local_mem__ T_GAMMA* gammadAddr,
                                    __local_mem__ T* yAddr,
                                    __local_mem__ float* x_fp32Addr)
    {
        uint32_t dtypeCompute = sizeof(float); // FP32 computation
        uint32_t dtypeInOut = sizeof(T); // BF16 Input/ Output
        uint16_t VL_fp32 = AscendC::VECTOR_REG_WIDTH/dtypeCompute; // 64
        uint16_t VL_bf16 = AscendC::VECTOR_REG_WIDTH/dtypeInOut; // 128

        uint16_t col_loop_fp32 = num_col_/ VL_fp32; // the number of columns one regTensor can hold
        uint16_t col_loop_bf16 = num_col_/ VL_bf16; // the number of columns one regTensor can hold

        __VEC_SCOPE__
        {
            MaskReg preg_all = CreateMask<bfloat16_t>();
            RegTensor<T> vreg_x11, vreg_x21, vreg_x31;
            RegTensor<float> vreg_x111, vreg_x112, vreg_x211, vreg_x212, vreg_x311, vreg_x312;
            RegTensor<T_GAMMA> vreg_g11, vreg_g12;
            RegTensor<float> vreg1;
            Duplicate(vreg1, 1.0, preg_all);
            UnalignReg ureg;

            RegTensor<float> vreg_sum1, vreg_sum12;
            RegTensor<float> vreg_sum2, vreg_sum22;
            RegTensor<float> vreg_sum3, vreg_sum32;

            Duplicate(vreg_sum1, 0.0, preg_all);
            Duplicate(vreg_sum12, 0.0, preg_all);
            Duplicate(vreg_sum2, 0.0, preg_all);
            Duplicate(vreg_sum22, 0.0, preg_all);
            Duplicate(vreg_sum3, 0.0, preg_all);
            Duplicate(vreg_sum32, 0.0, preg_all);

            for (uint16_t j = 0; j < col_loop_bf16; j += 1) {
                DataCopy(vreg_x11, xAddr + 0 * (num_col_) + j * VL_bf16);
                DataCopy(vreg_x21, xAddr + 1 * (num_col_) + j * VL_bf16);
                DataCopy(vreg_x31, xAddr + 2 * (num_col_) + j * VL_bf16);

                Cast<float, bfloat16_t, castTrait00>(vreg_x111, vreg_x11, preg_all);
                Cast<float, bfloat16_t, castTrait01>(vreg_x112, vreg_x11, preg_all);

                Cast<float, bfloat16_t, castTrait00>(vreg_x211, vreg_x21, preg_all);
                Cast<float, bfloat16_t, castTrait01>(vreg_x212, vreg_x21, preg_all);

                Cast<float, bfloat16_t, castTrait00>(vreg_x311, vreg_x31, preg_all);
                Cast<float, bfloat16_t, castTrait01>(vreg_x312, vreg_x31, preg_all);

                MulAddDst(vreg_sum1, vreg_x111, vreg_x111, preg_all);
                MulAddDst(vreg_sum12, vreg_x112, vreg_x112, preg_all);

                MulAddDst(vreg_sum2, vreg_x211, vreg_x211, preg_all);
                MulAddDst(vreg_sum22, vreg_x212, vreg_x212, preg_all);

                MulAddDst(vreg_sum3, vreg_x311, vreg_x311, preg_all);
                MulAddDst(vreg_sum32, vreg_x312, vreg_x312, preg_all);

                DataCopy(x_fp32Addr + 0 * num_col_ + j * VL_bf16 + 0 * VL_fp32, vreg_x111, preg_all);
                DataCopy(x_fp32Addr + 0 * num_col_ + j * VL_bf16 + 1 * VL_fp32, vreg_x112, preg_all);

                DataCopy(x_fp32Addr + 1 * num_col_ + j * VL_bf16 + 0 * VL_fp32, vreg_x211, preg_all);
                DataCopy(x_fp32Addr + 1 * num_col_ + j * VL_bf16 + 1 * VL_fp32, vreg_x212, preg_all);

                DataCopy(x_fp32Addr + 2 * num_col_ + j * VL_bf16 + 0 * VL_fp32, vreg_x311, preg_all);
                DataCopy(x_fp32Addr + 2 * num_col_ + j * VL_bf16 + 1 * VL_fp32, vreg_x312, preg_all);
            }

            Add(vreg_sum1, vreg_sum1, vreg_sum12, preg_all);
            Add(vreg_sum2, vreg_sum2, vreg_sum22, preg_all);
            Add(vreg_sum3, vreg_sum3, vreg_sum32, preg_all);

            ReduceSum(vreg_sum1, vreg_sum1, preg_all);
            ReduceSum(vreg_sum2, vreg_sum2, preg_all);
            ReduceSum(vreg_sum3, vreg_sum3, preg_all);

            Duplicate(vreg_sum1, vreg_sum1, preg_all);
            Muls(vreg_sum1, vreg_sum1, avgFactor, preg_all);
            Adds(vreg_sum1, vreg_sum1, epsilon, preg_all);
            Sqrt(vreg_sum1, vreg_sum1, preg_all);
            Div(vreg_sum1, vreg1, vreg_sum1, preg_all);
            

            Duplicate(vreg_sum2, vreg_sum2, preg_all);
            Muls(vreg_sum2, vreg_sum2, avgFactor, preg_all);
            Adds(vreg_sum2, vreg_sum2, epsilon, preg_all);
            Sqrt(vreg_sum2, vreg_sum2, preg_all);
            Div(vreg_sum2, vreg1, vreg_sum2, preg_all);
            
            Duplicate(vreg_sum3, vreg_sum3, preg_all);
            Muls(vreg_sum3, vreg_sum3, avgFactor, preg_all);
            Adds(vreg_sum3, vreg_sum3, epsilon, preg_all);
            Sqrt(vreg_sum3, vreg_sum3, preg_all);
            Div(vreg_sum3, vreg1, vreg_sum3, preg_all);
            

            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

            for (uint16_t j = 0; j < col_loop_fp32; j += 2) {
                DataCopy(vreg_x111, x_fp32Addr + 0 * num_col_ + (j + 0) * VL_fp32);
                DataCopy(vreg_x112, x_fp32Addr + 0 * num_col_ + (j + 1) * VL_fp32);
                
                DataCopy(vreg_x211, x_fp32Addr + 1 * num_col_ + (j + 0) * VL_fp32);
                DataCopy(vreg_x212, x_fp32Addr + 1 * num_col_ + (j + 1) * VL_fp32);
                
                DataCopy(vreg_x311, x_fp32Addr + 2 * num_col_ + (j + 0) * VL_fp32);
                DataCopy(vreg_x312, x_fp32Addr + 2 * num_col_ + (j + 1) * VL_fp32);

                DataCopy<float, LoadDist::DIST_DINTLV_B32>(vreg_g11, vreg_g12, gammadAddr + (j + 0) * VL_fp32);


                Mul(vreg_x111, vreg_x111, vreg_sum1, preg_all);
                Mul(vreg_x112, vreg_x112, vreg_sum1, preg_all);
                Mul(vreg_x211, vreg_x211, vreg_sum2, preg_all);
                Mul(vreg_x212, vreg_x212, vreg_sum2, preg_all);
                Mul(vreg_x311, vreg_x311, vreg_sum3, preg_all);
                Mul(vreg_x312, vreg_x312, vreg_sum3, preg_all);

                Mul(vreg_x111, vreg_x111, vreg_g11, preg_all);
                Mul(vreg_x112, vreg_x112, vreg_g12, preg_all);
                Mul(vreg_x211, vreg_x211, vreg_g11, preg_all);
                Mul(vreg_x212, vreg_x212, vreg_g12, preg_all);
                Mul(vreg_x311, vreg_x311, vreg_g11, preg_all);
                Mul(vreg_x312, vreg_x312, vreg_g12, preg_all);

                Cast<bfloat16_t, float, castTrait10>((RegTensor<bfloat16_t> &)vreg_x111, vreg_x111, preg_all);
                Cast<bfloat16_t, float, castTrait11>((RegTensor<bfloat16_t> &)vreg_x112, vreg_x112, preg_all);
                Cast<bfloat16_t, float, castTrait10>((RegTensor<bfloat16_t> &)vreg_x211, vreg_x211, preg_all);
                Cast<bfloat16_t, float, castTrait11>((RegTensor<bfloat16_t> &)vreg_x212, vreg_x212, preg_all);
                Cast<bfloat16_t, float, castTrait10>((RegTensor<bfloat16_t> &)vreg_x311, vreg_x311, preg_all);
                Cast<bfloat16_t, float, castTrait11>((RegTensor<bfloat16_t> &)vreg_x312, vreg_x312, preg_all);

                Or((RegTensor<uint32_t> &)vreg_x11, (RegTensor<uint32_t> &)vreg_x111,
                (RegTensor<uint32_t> &)vreg_x112, preg_all);
                Or((RegTensor<uint32_t> &)vreg_x21, (RegTensor<uint32_t> &)vreg_x211,
                (RegTensor<uint32_t> &)vreg_x212, preg_all);
                Or((RegTensor<uint32_t> &)vreg_x31, (RegTensor<uint32_t> &)vreg_x311,
                (RegTensor<uint32_t> &)vreg_x312, preg_all);

                DataCopy(yAddr + 0 * VL_bf16 + j / 2 * rows_per_time_fixed * dim3Len_, vreg_x11, preg_all);
                DataCopy(yAddr + 1 * VL_bf16 + j / 2 * rows_per_time_fixed * dim3Len_, vreg_x21, preg_all);
                DataCopy(yAddr + 2 * VL_bf16 + j / 2 * rows_per_time_fixed * dim3Len_, vreg_x31, preg_all);
            }
        }
    }
#endif // RMSNormTransposeFuseUBNotReuse_H
/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef ASCEND_BENCH_MXFP4_ND_NOT_TAIL_H
#define ASCEND_BENCH_MXFP4_ND_NOT_TAIL_H
#include "collectives.h"

using namespace AscendC;

// The shape of the input is fixed as (128, 128*n), quantize in tail exis.
// T -> src dtype; U -> dst dtype

template <typename T, typename U>
class Mxfp4QuantNDNotTail {
public:
    static constexpr uint32_t Grp_size = 32;
    static constexpr uint32_t shiftnum = 7;
    static constexpr uint32_t REG_PER_NUM = 128;
    __aicore__ inline Mxfp4QuantNDNotTail() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t rownum, uint32_t colnum);
    __aicore__ inline void Compute();
    __aicore__ inline void Process();
    __aicore__ inline void CopyIn(uint32_t row_loop_idx, uint32_t col_loop_idx);
    __aicore__ inline void CopyOut(uint32_t row_loop_idx, uint32_t col_loop_idx);
    __aicore__ inline void ComputeMax(__ubuf__ T *srcAddr, __ubuf__ T *mxScaleTempAddr,
        __ubuf__ uint8_t *mxScaleLocalAddr, __ubuf__ U *dstAddr, uint16_t outer_loop_num, uint16_t inner_loop_num);
    __aicore__ inline void ComputeData(__ubuf__ T *srcAddr, __ubuf__ T *mxScaleTempAddr,
        __ubuf__ uint8_t *mxScaleLocalAddr, __ubuf__ U *dstAddr, uint16_t outer_loop_num, uint16_t inner_loop_num);

private:
    TPipe pipe_;

    AscendC::GlobalTensor<T> xGm;
    AscendC::GlobalTensor<U> yGm;
    AscendC::GlobalTensor<uint8_t> zGm;

    AscendC::TQue<QuePosition::VECIN, 1> inQueue_;
    AscendC::TQue<QuePosition::VECOUT, 1> outQueue_;
    AscendC::TQue<QuePosition::VECOUT, 1> mxScaleQueue_;
    AscendC::TBuf<QuePosition::VECCALC> mxScaleTemp;
    uint32_t row_num = 0;
    uint32_t col_num = 0;
    uint32_t total_element_num = 0;
    uint32_t quant_unit = 0;
    uint32_t quant_unit_size = 0;
    uint32_t num_units_per_ub = 0;
    uint32_t ub_element_num_max = 0;
    uint32_t ub_element_num = 0;
    uint32_t tail_ub_unit_num = 0;
    uint32_t element_num_ub = 0;
    uint32_t element_num_tail = 0;
    uint16_t outer_loop_num = 0;
    uint16_t inner_loop_num = 0;
    uint16_t ub_loop_num = 0;
    uint32_t blockIdx;
    uint32_t blockNum;
    uint32_t usedBlockNum;
    uint16_t ub_per_time_row = 0;
    uint32_t input_type_size = 0;
    uint32_t output_type_size = 0;
    uint32_t scale_type_size = 0;
    uint32_t ub_row_loop_num = 0;
    uint32_t ub_col_loop_num = 0;
    uint16_t ub_actual_time_row = 0;
    uint32_t total_row_num = 0;
    uint32_t total_col_num = 0;
};

template <typename T, typename U>
__aicore__ inline void Mxfp4QuantNDNotTail<T, U>::Process()
{
    for (uint32_t i = 0; i < ub_row_loop_num; ++i) {
        ub_actual_time_row = ub_per_time_row;
        if (i == (ub_row_loop_num - 1)) {
            ub_actual_time_row = total_row_num - (ub_row_loop_num - 1) * ub_per_time_row;
        }
        for (uint32_t j = 0; j < ub_col_loop_num; ++j) {
            CopyIn(i, j);
            Compute();
            CopyOut(i, j);
        }
    }
}


template <typename T, typename U>
__aicore__ inline void Mxfp4QuantNDNotTail<T, U>::Init(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                                       uint32_t rownum, uint32_t colnum)
{
    blockIdx = GetBlockIdx();
    blockNum = GetBlockNum();

    row_num = rownum;
    col_num = colnum;

    input_type_size = sizeof(T);
    output_type_size = sizeof(U);
    scale_type_size = sizeof(uint8_t);
    uint32_t col_split_num = CeilDiv<uint32_t, uint32_t>(col_num, REG_PER_NUM);
    uint32_t row_split_num = CeilDiv<uint32_t, uint32_t>(row_num, Grp_size);
    uint32_t ub_max_row_num = 256; // 必须32对齐
    if (col_split_num >= blockNum || col_split_num > row_split_num) { // 列数很多的时候，分核可以用满所有核，行搬运粒度可以足够大
        ub_per_time_row = 256; //  一次mte搬运256个128
    } else {
        ub_per_time_row = CeilDiv<uint32_t, uint32_t>(row_num, blockNum);
        if (ub_per_time_row < Grp_size) {
            ub_per_time_row = Grp_size;
        } else if (ub_per_time_row % Grp_size) {
            ub_per_time_row = CeilDiv<uint32_t, uint32_t>(ub_per_time_row, Grp_size) * Grp_size;
        }
        if (ub_per_time_row > ub_max_row_num) {
            ub_per_time_row = 256;
        }
    }
    ub_element_num_max = REG_PER_NUM * ub_per_time_row; // 单次mte2搬运的数据量
    row_split_num = CeilDiv<uint32_t, uint32_t>(row_num, ub_per_time_row);
    uint32_t max_split_num = min(blockNum, max(row_split_num, col_split_num));
    usedBlockNum = max_split_num;
    if (blockIdx >= max_split_num) {
        return ;
    }
    if (row_split_num >= col_split_num) { // 如果行切块数大于列切块数，则按照行进行分核，32倍数关系
        uint32_t average_row_num = CeilDiv<uint32_t, uint32_t>(row_num, usedBlockNum);
        total_row_num = average_row_num;
        if (blockIdx == (usedBlockNum - 1)) { // 尾核
            total_row_num = row_num - blockIdx * average_row_num;
        }
        total_col_num = col_num;
        total_element_num = total_row_num * col_num;
        ub_row_loop_num = CeilDiv<uint32_t, uint32_t>(total_row_num, ub_per_time_row);
        ub_col_loop_num = CeilDiv<uint32_t, uint32_t>(col_num, REG_PER_NUM);
        xGm.SetGlobalBuffer((__gm__ T *)x + blockIdx * average_row_num * col_num, total_element_num);
        yGm.SetGlobalBuffer((__gm__ U *)y + blockIdx * average_row_num * col_num / 2, total_element_num);
        zGm.SetGlobalBuffer((__gm__ uint8_t *)z + blockIdx * average_row_num * col_num / Grp_size,
                            total_element_num / Grp_size);
    } else { // 如果列数大于行数，按照列进行分核，每个核处理128倍数的列
        uint32_t average_col_num = CeilDiv<uint32_t, uint32_t>(col_num, usedBlockNum);
        total_col_num = average_col_num;
        total_row_num = row_num;
        if (blockIdx == (usedBlockNum - 1)) { // 尾核
            total_col_num = col_num - blockIdx * average_col_num;
        }
        total_element_num = total_col_num * row_num;
        ub_row_loop_num = CeilDiv<uint32_t, uint32_t>(row_num, ub_per_time_row);
        ub_col_loop_num = CeilDiv<uint32_t, uint32_t>(total_col_num, REG_PER_NUM);
        xGm.SetGlobalBuffer((__gm__ T *)x + blockIdx * average_col_num, total_element_num);
        yGm.SetGlobalBuffer((__gm__ U *)y + blockIdx * average_col_num / 2, total_element_num);
        zGm.SetGlobalBuffer((__gm__ uint8_t *)z + blockIdx * average_col_num / Grp_size, total_element_num / Grp_size);
    }
    if (total_element_num <= 0) {
        return ;
    }

    pipe_.InitBuffer(inQueue_, 2, ub_element_num_max * sizeof(T));
    pipe_.InitBuffer(outQueue_, 2, ub_element_num_max * sizeof(U) / 2);
    pipe_.InitBuffer(mxScaleQueue_, 2, ub_element_num_max * sizeof(uint8_t) / Grp_size);
    pipe_.InitBuffer(mxScaleTemp, ub_element_num_max * sizeof(uint16_t) / Grp_size);
}


template <typename T, typename U>
__aicore__ inline void Mxfp4QuantNDNotTail<T, U>::CopyIn(uint32_t row_loop_idx, uint32_t col_loop_idx)
{
    LocalTensor<T> inLocal = inQueue_.AllocTensor<T>();
    // blockCount,blockLen(B),srcStride(B),dstStride(32B),rsv
    AscendC::DataCopyExtParams copyParams{ub_actual_time_row, REG_PER_NUM * input_type_size,
                                          (col_num - REG_PER_NUM) * input_type_size, 0, 0}; // 如果源地址是gm，单位是B
    AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    uint64_t offset = row_loop_idx * ub_per_time_row * col_num + col_loop_idx * REG_PER_NUM; // 每次间隔ub_per_time_row行
    AscendC::DataCopyPad(inLocal, xGm[offset], copyParams, padParams);
    inQueue_.EnQue(inLocal);
}


template <typename T, typename U>
__aicore__ inline void Mxfp4QuantNDNotTail<T, U>::Compute()
{
    uint16_t outer_loop_num = (uint16_t)(ub_element_num_max / (128 * Grp_size));
    uint16_t inner_loop_num = 8;


    LocalTensor<T> inLocal = inQueue_.DeQue<T>();
    LocalTensor<U> outLocal = outQueue_.AllocTensor<U>();
    LocalTensor<uint8_t> mxScaleLocal = mxScaleQueue_.AllocTensor<uint8_t>();
    LocalTensor<uint16_t> mxScaleTempLocal = mxScaleTemp.Get<uint16_t>();
    auto srcAddr = reinterpret_cast<__ubuf__ T *>(inLocal.GetPhyAddr());
    auto mxScaleLocalAddr = reinterpret_cast<__ubuf__ uint8_t *>(mxScaleLocal.GetPhyAddr());
    auto mxScaleTempAddr = reinterpret_cast<__ubuf__ T *>(mxScaleTempLocal.GetPhyAddr());
    auto dstAddr = reinterpret_cast<__ubuf__ U *>(outLocal.GetPhyAddr());
    ComputeMax(srcAddr, mxScaleTempAddr, mxScaleLocalAddr, dstAddr, outer_loop_num, inner_loop_num);

    ComputeData(srcAddr, mxScaleTempAddr, mxScaleLocalAddr, dstAddr, outer_loop_num, inner_loop_num);

    inQueue_.FreeTensor(inLocal);
    outQueue_.EnQue<U>(outLocal);
    mxScaleQueue_.EnQue<uint8_t>(mxScaleLocal);
}


template <typename T, typename U>
__aicore__ inline void Mxfp4QuantNDNotTail<T, U>::ComputeMax(__ubuf__ T *srcAddr, __ubuf__ T *mxScaleTempAddr,
    __ubuf__ uint8_t *mxScaleLocalAddr, __ubuf__ U *dstAddr, uint16_t outer_loop_num, uint16_t inner_loop_num)
{
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<T> src00a;
        AscendC::MicroAPI::RegTensor<T> src00b;
        AscendC::MicroAPI::RegTensor<T> src01a;
        AscendC::MicroAPI::RegTensor<T> src01b;

        AscendC::MicroAPI::MaskReg mask_all_b8;

        constexpr uint16_t abs_mask = 0x7FFF;
        AscendC::MicroAPI::RegTensor<uint16_t> abs_mask_reg;
        AscendC::MicroAPI::Duplicate(abs_mask_reg, abs_mask);

        mask_all_b8 = AscendC::MicroAPI::CreateMask<uint8_t, AscendC::MicroAPI::MaskPattern::ALL>();

        constexpr T zeroValue = 0.0;
        AscendC::MicroAPI::RegTensor<T> max_reg;
        AscendC::MicroAPI::Duplicate(max_reg, zeroValue);


        constexpr uint32_t reciprocal_fp4_max = 0x3e2aaaab; // 1/6 in bf16
        AscendC::MicroAPI::RegTensor<uint32_t> reciprocal_fp4_max_reg;
        AscendC::MicroAPI::Duplicate(reciprocal_fp4_max_reg, reciprocal_fp4_max);


        constexpr uint16_t exp_mask = 0x7f80;
        AscendC::MicroAPI::RegTensor<uint16_t> exp_mask_reg;
        AscendC::MicroAPI::Duplicate(exp_mask_reg, exp_mask);

        constexpr uint16_t mantissa_mask = 0x007f;
        AscendC::MicroAPI::RegTensor<uint16_t> mantissa_mask_reg;
        AscendC::MicroAPI::Duplicate(mantissa_mask_reg, mantissa_mask);

        constexpr uint16_t sub_value = 0x7f00;
        AscendC::MicroAPI::RegTensor<uint16_t> sub_value_reg;
        AscendC::MicroAPI::Duplicate(sub_value_reg, sub_value);

        AscendC::MicroAPI::RegTensor<uint16_t> zero_mask_reg;
        AscendC::MicroAPI::Duplicate(zero_mask_reg, 0);

        constexpr uint16_t fp4_emax = 0x0100;
        AscendC::MicroAPI::RegTensor<uint16_t> fp4_emax_reg;
        AscendC::MicroAPI::Duplicate(fp4_emax_reg, fp4_emax);


        AscendC::MicroAPI::MaskReg cond_mant_gt0p2;
        AscendC::MicroAPI::MaskReg cond_exp_low;
        AscendC::MicroAPI::MaskReg cond_exp_high;
        AscendC::MicroAPI::MaskReg cond_mant_gt0;
        AscendC::MicroAPI::MaskReg cond_denormal_exp;
        AscendC::MicroAPI::MaskReg cond_mant_gt05;
        AscendC::MicroAPI::MaskReg cond_normal;
        AscendC::MicroAPI::MaskReg cond_denormal;
        AscendC::MicroAPI::RegTensor<uint16_t> scale_rst;

        AscendC::MicroAPI::RegTensor<uint16_t> exp_threshold_high;
        AscendC::MicroAPI::Duplicate(exp_threshold_high, 254);

        constexpr uint16_t denorm_mant_05 = 0x0040;
        AscendC::MicroAPI::RegTensor<uint16_t> denorm_mant_05_reg;
        AscendC::MicroAPI::Duplicate(denorm_mant_05_reg, denorm_mant_05);

        constexpr uint16_t exp_one = 0x0080;
        AscendC::MicroAPI::RegTensor<uint16_t> one_reg;
        AscendC::MicroAPI::Duplicate(one_reg, exp_one);


        for (uint16_t i = 0; i < outer_loop_num; i++) {
            AscendC::MicroAPI::Duplicate(max_reg, zeroValue);

            for (uint16_t j = 0; j < inner_loop_num; j++) {
                AscendC::MicroAPI::RegTensor<T> temp_0;
                AscendC::MicroAPI::RegTensor<T> temp_1;


                AscendC::MicroAPI::DataCopy(src00a, srcAddr + (i * 32 + j * 4) * REG_PER_NUM);
                AscendC::MicroAPI::DataCopy(src00b, srcAddr + (i * 32 + j * 4 + 1) * REG_PER_NUM);
                AscendC::MicroAPI::DataCopy(src01a, srcAddr + (i * 32 + j * 4 + 2) * REG_PER_NUM);
                AscendC::MicroAPI::DataCopy(src01b, srcAddr + (i * 32 + j * 4 + 3) * REG_PER_NUM);

                AscendC::MicroAPI::And((AscendC::MicroAPI::RegTensor<uint16_t> &)src00a,
                    (AscendC::MicroAPI::RegTensor<uint16_t> &)src00a, abs_mask_reg, mask_all_b8);
                AscendC::MicroAPI::And((AscendC::MicroAPI::RegTensor<uint16_t> &)src00b,
                    (AscendC::MicroAPI::RegTensor<uint16_t> &)src00b, abs_mask_reg, mask_all_b8);
                AscendC::MicroAPI::And((AscendC::MicroAPI::RegTensor<uint16_t> &)src01a,
                    (AscendC::MicroAPI::RegTensor<uint16_t> &)src01a, abs_mask_reg, mask_all_b8);
                AscendC::MicroAPI::And((AscendC::MicroAPI::RegTensor<uint16_t> &)src01b,
                    (AscendC::MicroAPI::RegTensor<uint16_t> &)src01b, abs_mask_reg, mask_all_b8);

                AscendC::MicroAPI::Max(temp_0, src00a, src00b, mask_all_b8);
                AscendC::MicroAPI::Max(temp_1, src01a, src01b, mask_all_b8);
                AscendC::MicroAPI::Max(temp_0, temp_0, temp_1, mask_all_b8);
                AscendC::MicroAPI::Max(max_reg, max_reg, temp_0, mask_all_b8);
            }


            AscendC::MicroAPI::DataCopy<T, MicroAPI::StoreDist::DIST_NORM_B16>(
                (__ubuf__ T *&)mxScaleTempAddr + i * REG_PER_NUM, max_reg, mask_all_b8);
        }

        AscendC::MicroAPI::LocalMemBar<AscendC::MicroAPI::MemType::VEC_STORE, AscendC::MicroAPI::MemType::VEC_LOAD>();


        for (uint16_t i = 0; i < outer_loop_num; i++) {
            AscendC::MicroAPI::RegTensor<T> mxScaleTemp_reg;
            AscendC::MicroAPI::RegTensor<uint16_t> mxScaleExp;
            AscendC::MicroAPI::RegTensor<uint16_t> mxScaleMantissa;
            AscendC::MicroAPI::RegTensor<uint16_t> incremented_mxexp;
            AscendC::MicroAPI::RegTensor<uint16_t> mxexp_out;
            AscendC::MicroAPI::RegTensor<uint8_t> mxexp_out_u8;
            AscendC::MicroAPI::RegTensor<uint16_t> mxScaleExp_rec;

            AscendC::MicroAPI::RegTensor<uint16_t> mxScaleTemp_reg_p2;
            AscendC::MicroAPI::RegTensor<T> mxScale_reg_fp01;
            AscendC::MicroAPI::RegTensor<T> mxScale_reg_fp02;


            AscendC::MicroAPI::DataCopy(mxScale_reg_fp01, mxScaleTempAddr + i * REG_PER_NUM);

            AscendC::MicroAPI::Interleave(mxScale_reg_fp01, mxScale_reg_fp02,
                (AscendC::MicroAPI::RegTensor<T> &)zero_mask_reg, mxScale_reg_fp01);

            AscendC::MicroAPI::Mul((AscendC::MicroAPI::RegTensor<float> &)mxScale_reg_fp01,
                (AscendC::MicroAPI::RegTensor<float> &)mxScale_reg_fp01,
                (AscendC::MicroAPI::RegTensor<float> &)reciprocal_fp4_max_reg, mask_all_b8);
            AscendC::MicroAPI::Mul((AscendC::MicroAPI::RegTensor<float> &)mxScale_reg_fp02,
                (AscendC::MicroAPI::RegTensor<float> &)mxScale_reg_fp02,
                (AscendC::MicroAPI::RegTensor<float> &)reciprocal_fp4_max_reg, mask_all_b8);

            AscendC::MicroAPI::DeInterleave((AscendC::MicroAPI::RegTensor<uint16_t> &)mxScaleTemp_reg_p2,
                (AscendC::MicroAPI::RegTensor<uint16_t> &)mxScaleTemp_reg,
                (AscendC::MicroAPI::RegTensor<uint16_t> &)mxScale_reg_fp01,
                (AscendC::MicroAPI::RegTensor<uint16_t> &)mxScale_reg_fp02);


            AscendC::MicroAPI::And(mxScaleExp, (AscendC::MicroAPI::RegTensor<uint16_t> &)mxScaleTemp_reg, exp_mask_reg,
                mask_all_b8);
            AscendC::MicroAPI::And(mxScaleMantissa, (AscendC::MicroAPI::RegTensor<uint16_t> &)mxScaleTemp_reg,
                mantissa_mask_reg, mask_all_b8);

            AscendC::MicroAPI::Compare<uint16_t, CMPMODE::GT>(cond_exp_low, mxScaleExp, zero_mask_reg,
                mask_all_b8); //  > 0
            AscendC::MicroAPI::Compare<uint16_t, CMPMODE::LT>(cond_exp_high, mxScaleExp, sub_value_reg,
                mask_all_b8); // < 0x7f00
            AscendC::MicroAPI::Compare<uint16_t, CMPMODE::GT>(cond_mant_gt0, mxScaleMantissa, zero_mask_reg,
                mask_all_b8); // mant > 0


            AscendC::MicroAPI::Compare<uint16_t, CMPMODE::GT>(cond_mant_gt0p2, mxScaleTemp_reg_p2, zero_mask_reg,
                mask_all_b8);
            AscendC::MicroAPI::MaskOr(cond_mant_gt0, cond_mant_gt0, cond_mant_gt0p2, mask_all_b8);


            AscendC::MicroAPI::MaskAnd(cond_normal, cond_exp_low, cond_exp_high, mask_all_b8);
            AscendC::MicroAPI::MaskAnd(cond_normal, cond_normal, cond_mant_gt0, mask_all_b8); // normal condition

            AscendC::MicroAPI::Compare<uint16_t, CMPMODE::EQ>(cond_denormal_exp, mxScaleExp, zero_mask_reg,
                mask_all_b8);
            AscendC::MicroAPI::Compare<uint16_t, CMPMODE::GT>(cond_mant_gt05, mxScaleMantissa, denorm_mant_05_reg,
                mask_all_b8); // mant > 0x0040


            AscendC::MicroAPI::Compare<uint16_t, CMPMODE::EQ>(cond_exp_high, mxScaleMantissa, denorm_mant_05_reg,
                mask_all_b8); // mant == 0x0040
            AscendC::MicroAPI::MaskAnd(cond_exp_high, cond_exp_high, cond_mant_gt0p2, mask_all_b8);
            AscendC::MicroAPI::MaskOr(cond_mant_gt05, cond_mant_gt05, cond_exp_high, mask_all_b8);


            AscendC::MicroAPI::MaskAnd(cond_denormal, cond_denormal_exp, cond_mant_gt05,
                mask_all_b8); // denormal condition

            AscendC::MicroAPI::MaskOr(cond_normal, cond_normal, cond_denormal, mask_all_b8); // total condition

            AscendC::MicroAPI::Add(incremented_mxexp, mxScaleExp, one_reg, mask_all_b8);

            AscendC::MicroAPI::Select(mxScaleExp, incremented_mxexp, mxScaleExp, cond_normal);

            AscendC::MicroAPI::ShiftRights(mxexp_out, mxScaleExp, (int16_t)shiftnum, mask_all_b8);
            AscendC::MicroAPI::Pack(mxexp_out_u8, mxexp_out);
            AscendC::MicroAPI::DataCopy(mxScaleLocalAddr + i * REG_PER_NUM, mxexp_out_u8, mask_all_b8);

            AscendC::MicroAPI::Sub(mxScaleExp_rec, sub_value_reg, mxScaleExp, mask_all_b8);

            AscendC::MicroAPI::DataCopy(mxScaleTempAddr + i * REG_PER_NUM,
                (AscendC::MicroAPI::RegTensor<T> &)mxScaleExp_rec, mask_all_b8);
        }
    }
    return;
}


template <typename T, typename U>
__aicore__ inline void Mxfp4QuantNDNotTail<T, U>::ComputeData(__ubuf__ T *srcAddr, __ubuf__ T *mxScaleTempAddr,
    __ubuf__ uint8_t *mxScaleLocalAddr, __ubuf__ U *dstAddr, uint16_t outer_loop_num, uint16_t inner_loop_num)
{
    constexpr static AscendC::MicroAPI::CastTrait castTraitZero = {
        AscendC::MicroAPI::RegLayout::ZERO,
        AscendC::MicroAPI::SatMode::SAT,
        AscendC::MicroAPI::MaskMergeMode::ZEROING,
        AscendC::RoundMode::CAST_RINT,
    };

    constexpr static AscendC::MicroAPI::CastTrait castTraitOne = {
        AscendC::MicroAPI::RegLayout::ONE,
        AscendC::MicroAPI::SatMode::SAT,
        AscendC::MicroAPI::MaskMergeMode::ZEROING,
        AscendC::RoundMode::CAST_RINT,
    };


    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<T> src00a;
        AscendC::MicroAPI::RegTensor<T> src00b;
        AscendC::MicroAPI::RegTensor<T> src01a;
        AscendC::MicroAPI::RegTensor<T> src01b;

        AscendC::MicroAPI::RegTensor<U> mid00a;
        AscendC::MicroAPI::RegTensor<U> mid00b;
        AscendC::MicroAPI::RegTensor<U> mid01a;
        AscendC::MicroAPI::RegTensor<U> mid01b;

        AscendC::MicroAPI::MaskReg mask_all_b16;
        AscendC::MicroAPI::MaskReg mask_all_b32;
        AscendC::MicroAPI::MaskReg mask_all_b8;


        mask_all_b16 = AscendC::MicroAPI::CreateMask<uint16_t, AscendC::MicroAPI::MaskPattern::ALL>();
        mask_all_b32 = AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
        mask_all_b8 = AscendC::MicroAPI::CreateMask<uint8_t, AscendC::MicroAPI::MaskPattern::ALL>();

        for (uint16_t i = 0; i < outer_loop_num; i++) {
            AscendC::MicroAPI::RegTensor<uint16_t> mxScaleExp_rec01;
            AscendC::MicroAPI::RegTensor<uint16_t> mxScaleExp_rec02;

            AscendC::MicroAPI::DataCopy(mxScaleExp_rec01, (__ubuf__ uint16_t *)mxScaleTempAddr + i * REG_PER_NUM);


            AscendC::MicroAPI::DeInterleave((AscendC::MicroAPI::RegTensor<float> &)mxScaleExp_rec01,
                (AscendC::MicroAPI::RegTensor<float> &)mxScaleExp_rec02,
                (AscendC::MicroAPI::RegTensor<float> &)mxScaleExp_rec01,
                (AscendC::MicroAPI::RegTensor<float> &)mxScaleExp_rec01);


            for (uint16_t j = 0; j < inner_loop_num; j++) {
                AscendC::MicroAPI::DataCopy<float, AscendC::MicroAPI::LoadDist::DIST_DINTLV_B32>(
                    (AscendC::MicroAPI::RegTensor<float> &)src00a, (AscendC::MicroAPI::RegTensor<float> &)src00b,
                    (__ubuf__ float *)srcAddr + (i * 32 + j * 4) * 64);
                AscendC::MicroAPI::DataCopy<float, AscendC::MicroAPI::LoadDist::DIST_DINTLV_B32>(
                    (AscendC::MicroAPI::RegTensor<float> &)src01a, (AscendC::MicroAPI::RegTensor<float> &)src01b,
                    (__ubuf__ float *)srcAddr + (i * 32 + j * 4 + 2) * 64);


                AscendC::MicroAPI::Mul(src00a, src00a, (AscendC::MicroAPI::RegTensor<bfloat16_t> &)mxScaleExp_rec01,
                    mask_all_b16);
                AscendC::MicroAPI::Mul(src00b, src00b, (AscendC::MicroAPI::RegTensor<bfloat16_t> &)mxScaleExp_rec02,
                    mask_all_b16);
                AscendC::MicroAPI::Mul(src01a, src01a, (AscendC::MicroAPI::RegTensor<bfloat16_t> &)mxScaleExp_rec01,
                    mask_all_b16);
                AscendC::MicroAPI::Mul(src01b, src01b, (AscendC::MicroAPI::RegTensor<bfloat16_t> &)mxScaleExp_rec02,
                    mask_all_b16);

                AscendC::MicroAPI::Cast<U, T, castTraitZero>(mid00a, src00a, mask_all_b16);
                AscendC::MicroAPI::Cast<U, T, castTraitOne>(mid00b, src00b, mask_all_b16);
                AscendC::MicroAPI::Cast<U, T, castTraitZero>(mid01a, src01a, mask_all_b16);
                AscendC::MicroAPI::Cast<U, T, castTraitOne>(mid01b, src01b, mask_all_b16);


                AscendC::MicroAPI::Or((AscendC::MicroAPI::RegTensor<uint8_t> &)mid00a,
                    (AscendC::MicroAPI::RegTensor<uint8_t> &)mid00a, (AscendC::MicroAPI::RegTensor<uint8_t> &)mid00b,
                    mask_all_b8);
                AscendC::MicroAPI::Or((AscendC::MicroAPI::RegTensor<uint8_t> &)mid01a,
                    (AscendC::MicroAPI::RegTensor<uint8_t> &)mid01a, (AscendC::MicroAPI::RegTensor<uint8_t> &)mid01b,
                    mask_all_b8);

                AscendC::MicroAPI::DeInterleave((AscendC::MicroAPI::RegTensor<uint16_t> &)mid00a,
                    (AscendC::MicroAPI::RegTensor<uint16_t> &)mid01a, (AscendC::MicroAPI::RegTensor<uint16_t> &)mid00a,
                    (AscendC::MicroAPI::RegTensor<uint16_t> &)mid01a);

                AscendC::MicroAPI::DataCopy((__ubuf__ uint8_t *)dstAddr + 256 * (i * inner_loop_num + j),
                    (AscendC::MicroAPI::RegTensor<uint8_t> &)mid00a, mask_all_b8);
            }
        }
    }
    return;
}


template <typename T, typename U>
__aicore__ inline void Mxfp4QuantNDNotTail<T, U>::CopyOut(uint32_t row_loop_idx, uint32_t col_loop_idx)
{
    AscendC::LocalTensor<U> outLocal = outQueue_.DeQue<U>();
    AscendC::LocalTensor<uint8_t> mxScaleLocal = mxScaleQueue_.DeQue<uint8_t>();

    // blockCount,blockLen(B),srcStride(B),dstStride(32B),rsv
    AscendC::DataCopyExtParams copyParams{ub_actual_time_row, REG_PER_NUM * output_type_size / 2, 0,
                                          (col_num - REG_PER_NUM) * output_type_size / 2, 0};
    uint64_t offset = row_loop_idx * ub_per_time_row * col_num + col_loop_idx * REG_PER_NUM; // 每次间隔ub_per_time_row行
    AscendC::DataCopyPad(yGm[offset], outLocal, copyParams);

    AscendC::DataCopyExtParams scaleCopyParams{ub_actual_time_row, REG_PER_NUM / Grp_size * scale_type_size, 0,
                                               (col_num - REG_PER_NUM) / Grp_size * scale_type_size, 0};
    uint64_t scaleOffset = offset / Grp_size;
    AscendC::DataCopyPad(zGm[scaleOffset], mxScaleLocal, scaleCopyParams);

    outQueue_.FreeTensor(outLocal);
    mxScaleQueue_.FreeTensor(mxScaleLocal);
}
#endif // ASCEND_BENCH_MXFP4_ND_NOT_TAIL_H
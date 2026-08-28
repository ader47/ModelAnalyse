/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef ASCEND_BENCH_MXFP8_ND_TAIL_H
#define ASCEND_BENCH_MXFP8_ND_TAIL_H
#include "collectives.h"

using namespace AscendC;

// The shape of the input is fixed as (128, 128*n), quantize in tail exis.
// T -> src dtype; U -> dst dtype
template <typename T, typename U> class Mxfp8QuantNDTail {
public:
    __aicore__ inline Mxfp8QuantNDTail() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t rownum, uint32_t colnum);
    __aicore__ inline void Compute();
    __aicore__ inline void Process();
    __aicore__ inline void CopyIn(uint32_t loop_idx);
    __aicore__ inline void CopyOut(uint32_t loop_idx);
    __aicore__ inline void ComputeMax(__ubuf__ T *srcAddr, __ubuf__ T *mxScaleTempAddr, __ubuf__ U *dstAddr,
        uint16_t first_loop_num);
    __aicore__ inline void ComputeData(__ubuf__ T *srcAddr, __ubuf__ T *mxScaleTempAddr, __ubuf__ U *dstAddr,
        uint16_t second_loop_num);
    __aicore__ inline void ComputeScale(__ubuf__ T *mxScaleTempAddr, __ubuf__ uint8_t *mxScaleLocalAddr,
        __ubuf__ U *dstAddr);

private:
    TPipe pipe_;

    AscendC::GlobalTensor<T> xGm;
    AscendC::GlobalTensor<U> yGm;
    AscendC::GlobalTensor<uint8_t> zGm;
    uint16_t elementAfterReduce_ = 0;
    uint16_t scale_loop_num = 0;

    AscendC::TQue<QuePosition::VECIN, 1> inQueue_;
    AscendC::TQue<QuePosition::VECOUT, 1> outQueue_;
    AscendC::TQue<QuePosition::VECOUT, 1> mxScaleQueue_;
    AscendC::TBuf<QuePosition::VECCALC> mxScaleTemp;

    uint32_t row_num = 0;
    uint32_t col_num = 0;
    uint32_t total_element_num = 0;
    uint32_t num_units_per_ub = 0;
    uint32_t ub_element_num_max = 0;
    uint32_t ub_element_num = 0;
    uint32_t tail_ub_unit_num = 0;
    uint32_t element_num_ub = 0;
    uint32_t element_num_tail = 0;

    uint32_t ub_loop_num = 0;
    uint32_t blockIdx;
    uint32_t blockNum;
    uint32_t input_type_size = 0;
    uint32_t output_type_size = 0;
    uint32_t scale_type_size = 0;
    uint32_t shiftnum = 0;
    uint32_t Grp_size = 0;
};

template <typename T, typename U> __aicore__ inline void Mxfp8QuantNDTail<T, U>::Process()
{
    for (uint32_t i = 0; i < ub_loop_num; ++i) {
        CopyIn(i);
        Compute();
        CopyOut(i);
    }
}


template <typename T, typename U>
__aicore__ inline void Mxfp8QuantNDTail<T, U>::Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t rownum, uint32_t colnum)
{
    blockIdx = GetBlockIdx();
    blockNum = GetBlockNum();

    row_num = rownum;
    col_num = colnum;
    shiftnum = 7;
    Grp_size = 32;

    uint32_t average_element_num = CeilDiv<uint32_t, uint32_t>(row_num * col_num, blockNum);
    total_element_num = average_element_num; // 当前核处理的数据量个数
    if (blockIdx == (blockNum - 1)) {        // 尾核
        total_element_num = row_num * col_num - blockIdx * average_element_num;
    }

    ub_element_num_max = 128 * 256;
    ub_loop_num = CeilDiv<uint32_t, uint32_t>(total_element_num, ub_element_num_max);
    input_type_size = sizeof(T);
    output_type_size = sizeof(U);
    scale_type_size = sizeof(uint8_t);

    xGm.SetGlobalBuffer((__gm__ T *)x + blockIdx * average_element_num, total_element_num);
    yGm.SetGlobalBuffer((__gm__ U *)y + blockIdx * average_element_num, total_element_num);
    zGm.SetGlobalBuffer((__gm__ uint8_t *)z + blockIdx * average_element_num / Grp_size, total_element_num / Grp_size);


    pipe_.InitBuffer(inQueue_, 2, ub_element_num_max * sizeof(T));
    pipe_.InitBuffer(outQueue_, 2, ub_element_num_max * sizeof(U));
    pipe_.InitBuffer(mxScaleQueue_, 2, ub_element_num_max * sizeof(uint8_t) / Grp_size);
    pipe_.InitBuffer(mxScaleTemp, ub_element_num_max * sizeof(uint16_t) / Grp_size);
}


template <typename T, typename U> __aicore__ inline void Mxfp8QuantNDTail<T, U>::CopyIn(uint32_t loop_idx)
{
    LocalTensor<T> inLocal = inQueue_.AllocTensor<T>();
    AscendC::DataCopy(inLocal, xGm[loop_idx * ub_element_num_max], ub_element_num_max);
    inQueue_.EnQue(inLocal);
}


template <typename T, typename U> __aicore__ inline void Mxfp8QuantNDTail<T, U>::Compute()
{
    uint16_t first_loop_num = (uint16_t)(ub_element_num_max / (128 * 2));
    uint16_t second_loop_num = (uint16_t)(ub_element_num_max / (128 * 4));
    elementAfterReduce_ = 8;
    scale_loop_num = (uint16_t)(ub_element_num_max / (128 * 32));


    LocalTensor<T> inLocal = inQueue_.DeQue<T>();
    LocalTensor<U> outLocal = outQueue_.AllocTensor<U>();
    LocalTensor<uint8_t> mxScaleLocal = mxScaleQueue_.AllocTensor<uint8_t>();
    LocalTensor<uint16_t> mxScaleTempLocal = mxScaleTemp.Get<uint16_t>();
    auto srcAddr = reinterpret_cast<__ubuf__ T *>(inLocal.GetPhyAddr());
    auto mxScaleLocalAddr = reinterpret_cast<__ubuf__ uint8_t *>(mxScaleLocal.GetPhyAddr());
    auto mxScaleTempAddr = reinterpret_cast<__ubuf__ T *>(mxScaleTempLocal.GetPhyAddr());
    auto dstAddr = reinterpret_cast<__ubuf__ U *>(outLocal.GetPhyAddr());

    ComputeMax(srcAddr, mxScaleTempAddr, dstAddr, first_loop_num);
    ComputeScale(mxScaleTempAddr, mxScaleLocalAddr, dstAddr);
    ComputeData(srcAddr, mxScaleTempAddr, dstAddr, second_loop_num);

    inQueue_.FreeTensor(inLocal);
    outQueue_.EnQue<U>(outLocal);
    mxScaleQueue_.EnQue<uint8_t>(mxScaleLocal);
}


template <typename T, typename U>
__aicore__ inline void Mxfp8QuantNDTail<T, U>::ComputeMax(__ubuf__ T *srcAddr, __ubuf__ T *mxScaleTempAddr,
    __ubuf__ U *dstAddr, uint16_t first_loop_num)
{
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<T> src00a;
        AscendC::MicroAPI::RegTensor<T> src00b;
        AscendC::MicroAPI::RegTensor<T> src01a;
        AscendC::MicroAPI::RegTensor<T> src01b;

        AscendC::MicroAPI::MaskReg mask_all_b16;
        AscendC::MicroAPI::MaskReg mask_all_b32;
        AscendC::MicroAPI::MaskReg mask_all_b8;

        constexpr uint16_t abs_mask = 0x7FFF;
        AscendC::MicroAPI::RegTensor<uint16_t> abs_mask_reg;
        AscendC::MicroAPI::Duplicate(abs_mask_reg, abs_mask);

        mask_all_b16 = AscendC::MicroAPI::CreateMask<uint16_t, AscendC::MicroAPI::MaskPattern::ALL>();
        mask_all_b32 = AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
        mask_all_b8 = AscendC::MicroAPI::CreateMask<uint8_t, AscendC::MicroAPI::MaskPattern::ALL>();

        constexpr T zeroValue = 0.0;
        AscendC::MicroAPI::RegTensor<T> max_reg;
        AscendC::MicroAPI::Duplicate(max_reg, zeroValue);

        AscendC::MicroAPI::UnalignReg u1;
        AscendC::MicroAPI::RegTensor<T> temp_0;
        AscendC::MicroAPI::RegTensor<T> temp_1;


        for (uint16_t i = 0; i < first_loop_num; i++) {
            AscendC::MicroAPI::Duplicate(max_reg, zeroValue);

            AscendC::MicroAPI::DataCopy<T, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                AscendC::MicroAPI::LoadDist::DIST_DINTLV_B16>(src00a, src00b, srcAddr, 256);

            // I use And to set the sign bit to 0; since bf16 sata type is not suportted by Abs()
            AscendC::MicroAPI::And((AscendC::MicroAPI::RegTensor<uint16_t> &)src00a,
                (AscendC::MicroAPI::RegTensor<uint16_t> &)src00a, abs_mask_reg, mask_all_b16);
            AscendC::MicroAPI::And((AscendC::MicroAPI::RegTensor<uint16_t> &)src00b,
                (AscendC::MicroAPI::RegTensor<uint16_t> &)src00b, abs_mask_reg, mask_all_b16);
            AscendC::MicroAPI::Max(temp_0, src00a, src00b, mask_all_b16);
            AscendC::MicroAPI::ReduceMaxWithDataBlock((AscendC::MicroAPI::RegTensor<uint16_t> &)max_reg,
                (AscendC::MicroAPI::RegTensor<uint16_t> &)temp_0, mask_all_b16);
            AscendC::MicroAPI::DataCopyUnAlign<T, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(mxScaleTempAddr,
                max_reg, u1, (uint32_t)elementAfterReduce_);
        }
        AscendC::MicroAPI::DataCopyUnAlignPost(mxScaleTempAddr, u1, 0);
    }
    return;
}


template <typename T, typename U>
__aicore__ inline void Mxfp8QuantNDTail<T, U>::ComputeScale(__ubuf__ T *mxScaleTempAddr,
    __ubuf__ uint8_t *mxScaleLocalAddr, __ubuf__ U *dstAddr)
{
    constexpr static AscendC::MicroAPI::CastTrait castTraitbf16fp32Zero = { AscendC::MicroAPI::RegLayout::ZERO,
        AscendC::MicroAPI::SatMode::UNKNOWN, AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN };
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::MaskReg mask_all_b8;
        mask_all_b8 = AscendC::MicroAPI::CreateMask<uint8_t, AscendC::MicroAPI::MaskPattern::ALL>();
        constexpr uint32_t reciprocal_fp8_max = 0x3B124925; // 1/448.0 in fp32
        AscendC::MicroAPI::RegTensor<uint32_t> reciprocal_fp8_max_reg;
        AscendC::MicroAPI::Duplicate(reciprocal_fp8_max_reg, reciprocal_fp8_max);

        AscendC::MicroAPI::RegTensor<T> mxScaleTemp_reg;
        AscendC::MicroAPI::RegTensor<uint16_t> mxScaleTemp_reg_p2;
        AscendC::MicroAPI::RegTensor<T> mxScale_reg_fp01;
        AscendC::MicroAPI::RegTensor<T> mxScale_reg_fp02;
        AscendC::MicroAPI::RegTensor<uint16_t> mxScaleExp;
        AscendC::MicroAPI::RegTensor<uint16_t> mxScaleMantissa;
        AscendC::MicroAPI::RegTensor<uint16_t> incremented_mxexp;
        AscendC::MicroAPI::RegTensor<uint16_t> mxexp_out;
        AscendC::MicroAPI::RegTensor<uint8_t> mxexp_out_u8;
        AscendC::MicroAPI::RegTensor<uint16_t> mxScaleExp_rec;
        AscendC::MicroAPI::RegTensor<T> temp_test_reg;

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


        for (uint16_t i = 0; i < scale_loop_num; i++) {
            AscendC::MicroAPI::DataCopy(mxScale_reg_fp01, mxScaleTempAddr + i * 128);

            AscendC::MicroAPI::Interleave(mxScale_reg_fp01, mxScale_reg_fp02,
                (AscendC::MicroAPI::RegTensor<T> &)zero_mask_reg, mxScale_reg_fp01);

            AscendC::MicroAPI::Mul((AscendC::MicroAPI::RegTensor<float> &)mxScale_reg_fp01,
                (AscendC::MicroAPI::RegTensor<float> &)mxScale_reg_fp01,
                (AscendC::MicroAPI::RegTensor<float> &)reciprocal_fp8_max_reg, mask_all_b8);
            AscendC::MicroAPI::Mul((AscendC::MicroAPI::RegTensor<float> &)mxScale_reg_fp02,
                (AscendC::MicroAPI::RegTensor<float> &)mxScale_reg_fp02,
                (AscendC::MicroAPI::RegTensor<float> &)reciprocal_fp8_max_reg, mask_all_b8);
            AscendC::MicroAPI::DeInterleave((AscendC::MicroAPI::RegTensor<uint16_t> &)mxScaleTemp_reg_p2,
                (AscendC::MicroAPI::RegTensor<uint16_t> &)mxScaleTemp_reg,
                (AscendC::MicroAPI::RegTensor<uint16_t> &)mxScale_reg_fp01,
                (AscendC::MicroAPI::RegTensor<uint16_t> &)mxScale_reg_fp02);
            AscendC::MicroAPI::And(mxScaleExp, (AscendC::MicroAPI::RegTensor<uint16_t> &)mxScaleTemp_reg, exp_mask_reg,
                mask_all_b8);
            AscendC::MicroAPI::And(mxScaleMantissa, (AscendC::MicroAPI::RegTensor<uint16_t> &)mxScaleTemp_reg,
                mantissa_mask_reg, mask_all_b8);
            AscendC::MicroAPI::Compare<uint16_t, CMPMODE::GT>(cond_normal, mxScaleExp, zero_mask_reg,
                mask_all_b8); //  > 0
            AscendC::MicroAPI::Compare<uint16_t, CMPMODE::LT>(cond_exp_high, mxScaleExp, sub_value_reg,
                mask_all_b8); // < 0x7f00
            AscendC::MicroAPI::Compare<uint16_t, CMPMODE::GT>(cond_mant_gt0, mxScaleMantissa, zero_mask_reg,
                mask_all_b8); // mant > 0
            AscendC::MicroAPI::Compare<uint16_t, CMPMODE::GT>(cond_mant_gt0p2, mxScaleTemp_reg_p2, zero_mask_reg,
                mask_all_b8);
            AscendC::MicroAPI::MaskOr(cond_mant_gt0, cond_mant_gt0, cond_mant_gt0p2, mask_all_b8);
            AscendC::MicroAPI::MaskAnd(cond_normal, cond_normal, cond_exp_high, mask_all_b8);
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
                mask_all_b8);                                                                // denormal condition
            AscendC::MicroAPI::MaskOr(cond_normal, cond_normal, cond_denormal, mask_all_b8); // total condition
            AscendC::MicroAPI::Add(incremented_mxexp, mxScaleExp, one_reg, mask_all_b8);
            AscendC::MicroAPI::Select(mxScaleExp, incremented_mxexp, mxScaleExp, cond_normal);
            AscendC::MicroAPI::ShiftRights(mxexp_out, mxScaleExp, (int16_t)shiftnum, mask_all_b8);
            AscendC::MicroAPI::Pack(mxexp_out_u8, mxexp_out);
            AscendC::MicroAPI::DataCopy(mxScaleLocalAddr + i * 128, mxexp_out_u8, mask_all_b8);
            AscendC::MicroAPI::Sub(mxScaleExp_rec, sub_value_reg, mxScaleExp, mask_all_b8);
            AscendC::MicroAPI::DataCopy(mxScaleTempAddr + i * 128, (AscendC::MicroAPI::RegTensor<T> &)mxScaleExp_rec,
                mask_all_b8);
        }
    }
    return;
}


template <typename T, typename U>
__aicore__ inline void Mxfp8QuantNDTail<T, U>::ComputeData(__ubuf__ T *srcAddr, __ubuf__ T *mxScaleTempAddr,
    __ubuf__ U *dstAddr, uint16_t second_loop_num)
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
    constexpr static AscendC::MicroAPI::CastTrait castTraitTwo = {
        AscendC::MicroAPI::RegLayout::TWO,
        AscendC::MicroAPI::SatMode::SAT,
        AscendC::MicroAPI::MaskMergeMode::ZEROING,
        AscendC::RoundMode::CAST_RINT,
    };
    constexpr static AscendC::MicroAPI::CastTrait castTraitThree = {
        AscendC::MicroAPI::RegLayout::THREE,
        AscendC::MicroAPI::SatMode::SAT,
        AscendC::MicroAPI::MaskMergeMode::ZEROING,
        AscendC::RoundMode::CAST_RINT,
    };
    constexpr static AscendC::MicroAPI::CastTrait castTraitbf16fp32Zero = { AscendC::MicroAPI::RegLayout::ZERO,
        AscendC::MicroAPI::SatMode::UNKNOWN, AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN };
    constexpr static AscendC::MicroAPI::CastTrait castTraitbf16fp32One = { AscendC::MicroAPI::RegLayout::ONE,
        AscendC::MicroAPI::SatMode::UNKNOWN, AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN };
    constexpr static AscendC::MicroAPI::CastTrait castTrait32tofp8zero = { AscendC::MicroAPI::RegLayout::ZERO,
        AscendC::MicroAPI::SatMode::SAT, AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT };
    constexpr static AscendC::MicroAPI::CastTrait castTrait32tofp8one = { AscendC::MicroAPI::RegLayout::ONE,
        AscendC::MicroAPI::SatMode::SAT, AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT };
    constexpr static AscendC::MicroAPI::CastTrait castTrait32tofp8two = { AscendC::MicroAPI::RegLayout::TWO,
        AscendC::MicroAPI::SatMode::SAT, AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT };
    constexpr static AscendC::MicroAPI::CastTrait castTrait32tofp8three = { AscendC::MicroAPI::RegLayout::THREE,
        AscendC::MicroAPI::SatMode::SAT, AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT };


    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<T> src00a;
        AscendC::MicroAPI::RegTensor<T> src00b;
        AscendC::MicroAPI::RegTensor<T> src01a;
        AscendC::MicroAPI::RegTensor<T> src01b;

        AscendC::MicroAPI::RegTensor<T> scalereg;

        AscendC::MicroAPI::RegTensor<float> fpsrc00a;
        AscendC::MicroAPI::RegTensor<float> fpsrc00b;
        AscendC::MicroAPI::RegTensor<float> fpsrc01a;
        AscendC::MicroAPI::RegTensor<float> fpsrc01b;

        AscendC::MicroAPI::RegTensor<U> mid00a;
        AscendC::MicroAPI::RegTensor<U> mid00b;
        AscendC::MicroAPI::RegTensor<U> mid01a;
        AscendC::MicroAPI::RegTensor<U> mid01b;

        AscendC::MicroAPI::RegTensor<U> merge1;
        AscendC::MicroAPI::RegTensor<U> gatherd_rst;

        AscendC::MicroAPI::MaskReg mask_all_b16;
        AscendC::MicroAPI::MaskReg mask_all_b32;
        AscendC::MicroAPI::MaskReg mask_all_b8;

        mask_all_b16 = AscendC::MicroAPI::CreateMask<uint16_t, AscendC::MicroAPI::MaskPattern::ALL>();
        mask_all_b32 = AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
        mask_all_b8 = AscendC::MicroAPI::CreateMask<uint8_t, AscendC::MicroAPI::MaskPattern::ALL>();


        for (uint16_t i = 0; i < (uint16_t)(second_loop_num * 2); i++) {
            AscendC::MicroAPI::DataCopy<T, AscendC::MicroAPI::LoadDist::DIST_DINTLV_B16>(
                (AscendC::MicroAPI::RegTensor<T> &)src00a, (AscendC::MicroAPI::RegTensor<T> &)src01a,
                (__ubuf__ T *)srcAddr + (i * 2) * 128);
            AscendC::MicroAPI::DataCopy<T, AscendC::MicroAPI::LoadDist::DIST_E2B_B16>(scalereg,
                mxScaleTempAddr + i * elementAfterReduce_);
            AscendC::MicroAPI::Mul(src00a, src00a, scalereg, mask_all_b16);
            AscendC::MicroAPI::Mul(src01a, src01a, scalereg, mask_all_b16);
            AscendC::MicroAPI::Cast<float, T, castTraitbf16fp32Zero>(fpsrc00a, src00a, mask_all_b16);
            AscendC::MicroAPI::Cast<float, T, castTraitbf16fp32One>(fpsrc00b, src00a, mask_all_b16);
            AscendC::MicroAPI::Cast<float, T, castTraitbf16fp32Zero>(fpsrc01a, src01a, mask_all_b16);
            AscendC::MicroAPI::Cast<float, T, castTraitbf16fp32One>(fpsrc01b, src01a, mask_all_b16);
            AscendC::MicroAPI::Cast<U, float, castTrait32tofp8zero>(mid00a, fpsrc00a, mask_all_b16);
            AscendC::MicroAPI::Cast<U, float, castTrait32tofp8two>(mid00b, fpsrc00b, mask_all_b16);
            AscendC::MicroAPI::Cast<U, float, castTrait32tofp8one>(mid01a, fpsrc01a, mask_all_b16);
            AscendC::MicroAPI::Cast<U, float, castTrait32tofp8three>(mid01b, fpsrc01b, mask_all_b16);
            AscendC::MicroAPI::Or((AscendC::MicroAPI::RegTensor<uint8_t> &)mid00a,
                (AscendC::MicroAPI::RegTensor<uint8_t> &)mid00a, (AscendC::MicroAPI::RegTensor<uint8_t> &)mid00b,
                mask_all_b8);
            AscendC::MicroAPI::Or((AscendC::MicroAPI::RegTensor<uint8_t> &)mid01a,
                (AscendC::MicroAPI::RegTensor<uint8_t> &)mid01a, (AscendC::MicroAPI::RegTensor<uint8_t> &)mid01b,
                mask_all_b8);
            AscendC::MicroAPI::Or((AscendC::MicroAPI::RegTensor<uint8_t> &)mid00a,
                (AscendC::MicroAPI::RegTensor<uint8_t> &)mid00a, (AscendC::MicroAPI::RegTensor<uint8_t> &)mid01a,
                mask_all_b8);
            AscendC::MicroAPI::DataCopy<uint8_t, AscendC::MicroAPI::StoreDist::DIST_NORM_B8>(
                (__ubuf__ uint8_t *)dstAddr + i * 256, (AscendC::MicroAPI::RegTensor<uint8_t> &)mid00a, mask_all_b8);
        }
    }
    return;
}


template <typename T, typename U> __aicore__ inline void Mxfp8QuantNDTail<T, U>::CopyOut(uint32_t loop_idx)
{
    AscendC::LocalTensor<U> outLocal = outQueue_.DeQue<U>();
    AscendC::LocalTensor<uint8_t> mxScaleLocal = mxScaleQueue_.DeQue<uint8_t>();
    AscendC::DataCopy(yGm[loop_idx * ub_element_num_max], outLocal, ub_element_num_max);
    AscendC::DataCopy(zGm[loop_idx * ub_element_num_max / Grp_size], mxScaleLocal, ub_element_num_max / Grp_size);
    outQueue_.FreeTensor(outLocal);
    mxScaleQueue_.FreeTensor(mxScaleLocal);
}
#endif // ASCEND_BENCH_MXFP8_ND_TAIL_H

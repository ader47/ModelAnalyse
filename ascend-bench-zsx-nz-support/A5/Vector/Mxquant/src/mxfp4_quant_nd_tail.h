/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef ASCEND_BENCH_MXFP4_ND_TAIL_H
#define ASCEND_BENCH_MXFP4_ND_TAIL_H
#include "collectives.h"

using namespace AscendC;

// The shape of the input is fixed as (128, 128*n), quantize in tail exis.
// T -> src dtype; U -> dst dtype

template <typename T, typename U>
class Mxfp4QuantNDTail {
public:
    static constexpr uint32_t shifnum = 7;
    static constexpr uint32_t row_num = 128;
    static constexpr uint32_t col_num = 256;
    __aicore__ inline Mxfp4QuantNDTail() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t rownum, uint32_t colnum);
    __aicore__ inline void Compute();
    __aicore__ inline void Process();
    __aicore__ inline void CopyIn(uint32_t loopIdx);
    __aicore__ inline void CopyOut(uint32_t loopIdx);
    __aicore__ inline void ComputeMax(__ubuf__ T *srcAddr, __ubuf__ T *mxScaleTempAddr, __ubuf__ U *dstAddr,
        uint16_t first_loop_num);
    __aicore__ inline void ComputeData(__ubuf__ T *srcAddr, __ubuf__ T *mxScaleTempAddr, __ubuf__ U *dstAddr,
        uint16_t second_loop_num);
    __aicore__ inline void ComputeScale(__ubuf__ T *mxScaleTempAddr, __ubuf__ uint8_t *mxScaleLocalAddr);

private:
    TPipe pipe_;

    AscendC::GlobalTensor<T> xGm;
    AscendC::GlobalTensor<U> yGm;
    AscendC::GlobalTensor<uint8_t> zGm;
    AscendC::GlobalTensor<uint8_t> idxGm;
    uint16_t elementAfterReduce_ = 0;
    uint16_t scale_loop_num = 0;

    AscendC::TQue<QuePosition::VECIN, 1> inQueue_;
    AscendC::TQue<QuePosition::VECOUT, 1> outQueue_;
    AscendC::TQue<QuePosition::VECOUT, 1> mxScaleQueue_;
    AscendC::TBuf<QuePosition::VECCALC> mxScaleTemp;

    uint32_t blockIdx;
    uint32_t blockNum;
    uint32_t avProcessLen;
    uint32_t inputLen;
    uint32_t curProcessLen;
    uint32_t ubLoopNum;
    uint32_t ubPerLoopLen;
    uint32_t curLoopLen;
};

template <typename T, typename U>
__aicore__ inline void Mxfp4QuantNDTail<T, U>::Process()
{
    for (int loopIdx = 0; loopIdx < ubLoopNum; loopIdx++) {
        if (loopIdx == (ubLoopNum - 1)) {
            curLoopLen = curProcessLen - (ubLoopNum - 1) * ubPerLoopLen; // 32768
        } else {
            curLoopLen = ubPerLoopLen; // 32768
        }
        CopyIn(loopIdx);
        Compute();
        CopyOut(loopIdx);
    }
}


template <typename T, typename U>
__aicore__ inline void Mxfp4QuantNDTail<T, U>::Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t rownum, uint32_t colnum)
{
    inputLen = rownum * colnum;
    blockIdx = GetBlockIdx();
    blockNum = GetBlockNum();
    avProcessLen = CeilDiv<uint32_t, uint32_t>(inputLen, blockNum); // 4,194,304/64=65,536
    curProcessLen = avProcessLen; // 65536
    if (blockIdx == (blockNum - 1)) {
        curProcessLen = inputLen - blockIdx * avProcessLen; // 65536
    }
    ubPerLoopLen = 32 * 1024; // 单次mte2搬运32K，64KB  32768
    ubLoopNum = CeilDiv<uint32_t, uint32_t>(curProcessLen, ubPerLoopLen); // 2
    xGm.SetGlobalBuffer((__gm__ T *)x + blockIdx * avProcessLen, curProcessLen * sizeof(T));
    yGm.SetGlobalBuffer((__gm__ U *)y + blockIdx * avProcessLen / 2, curProcessLen * sizeof(U) / 2);
    zGm.SetGlobalBuffer((__gm__ uint8_t *)z + blockIdx * avProcessLen / 32, curProcessLen * sizeof(uint8_t) / 32);


    pipe_.InitBuffer(inQueue_, 2, ubPerLoopLen * sizeof(T));
    pipe_.InitBuffer(outQueue_, 2, ubPerLoopLen * sizeof(U) / 2);
    pipe_.InitBuffer(mxScaleQueue_, 2, ubPerLoopLen * sizeof(uint8_t) / 32);
    pipe_.InitBuffer(mxScaleTemp, ubPerLoopLen * sizeof(uint16_t) / 16);
}


template <typename T, typename U>
__aicore__ inline void Mxfp4QuantNDTail<T, U>::CopyIn(uint32_t loopIdx)
{
    LocalTensor<T> inLocal = inQueue_.AllocTensor<T>();
    AscendC::DataCopy(inLocal, xGm[loopIdx * ubPerLoopLen], curLoopLen);
    inQueue_.EnQue(inLocal);
}


template <typename T, typename U>
__aicore__ inline void Mxfp4QuantNDTail<T, U>::Compute()
{
    uint16_t first_loop_num = (uint16_t)(curLoopLen / (128 * 2));
    uint16_t second_loop_num = (uint16_t)(curLoopLen / (128 * 4));
    elementAfterReduce_ = 8;
    scale_loop_num = (uint16_t)(curLoopLen / (128 * 32));

    LocalTensor<T> inLocal = inQueue_.DeQue<T>();
    LocalTensor<U> outLocal = outQueue_.AllocTensor<U>();
    LocalTensor<uint8_t> mxScaleLocal = mxScaleQueue_.AllocTensor<uint8_t>();
    LocalTensor<uint16_t> mxScaleTempLocal = mxScaleTemp.Get<uint16_t>();
    auto srcAddr = reinterpret_cast<__ubuf__ T *>(inLocal.GetPhyAddr());
    auto mxScaleLocalAddr = reinterpret_cast<__ubuf__ uint8_t *>(mxScaleLocal.GetPhyAddr());
    auto mxScaleTempAddr = reinterpret_cast<__ubuf__ T *>(mxScaleTempLocal.GetPhyAddr());
    auto dstAddr = reinterpret_cast<__ubuf__ U *>(outLocal.GetPhyAddr());

    ComputeMax(srcAddr, mxScaleTempAddr, dstAddr, first_loop_num);
    ComputeScale(mxScaleTempAddr, mxScaleLocalAddr);
    ComputeData(srcAddr, mxScaleTempAddr, dstAddr, second_loop_num);

    inQueue_.FreeTensor(inLocal);
    outQueue_.EnQue<U>(outLocal);
    mxScaleQueue_.EnQue<uint8_t>(mxScaleLocal);
}


template <typename T, typename U>
__aicore__ inline void Mxfp4QuantNDTail<T, U>::ComputeMax(__ubuf__ T *srcAddr, __ubuf__ T *mxScaleTempAddr,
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


        constexpr uint16_t reciprocal_fp4_max = 0x3E2B; // 1/6 in bf16
        AscendC::MicroAPI::RegTensor<uint16_t> reciprocal_fp4_max_reg;
        AscendC::MicroAPI::Duplicate(reciprocal_fp4_max_reg, reciprocal_fp4_max);

        AscendC::MicroAPI::UnalignReg u1;
        AscendC::MicroAPI::RegTensor<T> temp_0;
        AscendC::MicroAPI::RegTensor<T> temp_1;


        for (uint16_t i = 0; i < first_loop_num; i++) {
            AscendC::MicroAPI::Duplicate(max_reg, zeroValue);

            AscendC::MicroAPI::DataCopy<T, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                AscendC::MicroAPI::LoadDist::DIST_DINTLV_B16>(src00a, src00b, srcAddr, 256);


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
__aicore__ inline void Mxfp4QuantNDTail<T, U>::ComputeScale(__ubuf__ T *mxScaleTempAddr,
    __ubuf__ uint8_t *mxScaleLocalAddr)
{
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::MaskReg mask_all_b16;
        AscendC::MicroAPI::MaskReg mask_all_b32;
        AscendC::MicroAPI::MaskReg mask_all_b8;
        mask_all_b16 = AscendC::MicroAPI::CreateMask<uint16_t, AscendC::MicroAPI::MaskPattern::ALL>();
        mask_all_b32 = AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
        mask_all_b8 = AscendC::MicroAPI::CreateMask<uint8_t, AscendC::MicroAPI::MaskPattern::ALL>();

        constexpr uint16_t reciprocal_fp4_max = 0x3E2B; // 1/6 in bf16
        AscendC::MicroAPI::RegTensor<uint16_t> reciprocal_fp4_max_reg;
        AscendC::MicroAPI::Duplicate(reciprocal_fp4_max_reg, reciprocal_fp4_max);

        AscendC::MicroAPI::RegTensor<T> mxScaleTemp_reg;
        AscendC::MicroAPI::RegTensor<uint16_t> mxScaleExp;
        AscendC::MicroAPI::RegTensor<uint16_t> mxScaleMantissa;
        AscendC::MicroAPI::RegTensor<uint16_t> incremented_mxexp;
        AscendC::MicroAPI::RegTensor<uint16_t> mxexp_out;
        AscendC::MicroAPI::RegTensor<uint8_t> mxexp_out_u8;
        AscendC::MicroAPI::RegTensor<uint16_t> mxScaleExp_rec;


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


        AscendC::MicroAPI::MaskReg cond_exp_low;
        AscendC::MicroAPI::MaskReg cond_exp_high;
        AscendC::MicroAPI::MaskReg cond_mant_gt0;
        AscendC::MicroAPI::MaskReg cond_denormal_exp;
        AscendC::MicroAPI::MaskReg cond_mant_gt05;
        AscendC::MicroAPI::MaskReg cond_normal;
        AscendC::MicroAPI::MaskReg cond_denormal;
        AscendC::MicroAPI::MaskReg cond_total;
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
            AscendC::MicroAPI::DataCopy(mxScaleTemp_reg, mxScaleTempAddr + i * 128);
            AscendC::MicroAPI::Mul(mxScaleTemp_reg, mxScaleTemp_reg,
                (AscendC::MicroAPI::RegTensor<T> &)reciprocal_fp4_max_reg, mask_all_b16);

            AscendC::MicroAPI::And(mxScaleExp, (AscendC::MicroAPI::RegTensor<uint16_t> &)mxScaleTemp_reg, exp_mask_reg,
                mask_all_b16);
            AscendC::MicroAPI::And(mxScaleMantissa, (AscendC::MicroAPI::RegTensor<uint16_t> &)mxScaleTemp_reg,
                mantissa_mask_reg, mask_all_b16);

            AscendC::MicroAPI::Compare<uint16_t, CMPMODE::GT>(cond_exp_low, mxScaleExp, zero_mask_reg,
                mask_all_b16); //  > 0
            AscendC::MicroAPI::Compare<uint16_t, CMPMODE::LT>(cond_exp_high, mxScaleExp, sub_value_reg,
                mask_all_b16); // < 0x7f00
            AscendC::MicroAPI::Compare<uint16_t, CMPMODE::GT>(cond_mant_gt0, mxScaleMantissa, zero_mask_reg,
                mask_all_b16); // mant > 0
            AscendC::MicroAPI::MaskAnd(cond_normal, cond_exp_low, cond_exp_high, mask_all_b16);
            AscendC::MicroAPI::MaskAnd(cond_normal, cond_normal, cond_mant_gt0, mask_all_b16); // normal condition

            AscendC::MicroAPI::Compare<uint16_t, CMPMODE::EQ>(cond_denormal_exp, mxScaleExp, zero_mask_reg,
                mask_all_b16);
            AscendC::MicroAPI::Compare<uint16_t, CMPMODE::GT>(cond_mant_gt05, mxScaleMantissa, denorm_mant_05_reg,
                mask_all_b16); // mant > 0x0040
            AscendC::MicroAPI::MaskAnd(cond_denormal, cond_denormal_exp, cond_mant_gt05,
                mask_all_b16); // denormal condition

            AscendC::MicroAPI::MaskOr(cond_total, cond_normal, cond_denormal, mask_all_b16); // total condition

            AscendC::MicroAPI::Add(incremented_mxexp, mxScaleExp, one_reg, mask_all_b16);

            AscendC::MicroAPI::Select(mxScaleExp, incremented_mxexp, mxScaleExp, cond_total);

            AscendC::MicroAPI::ShiftRights(mxexp_out, mxScaleExp, (int16_t)shifnum, mask_all_b16);
            AscendC::MicroAPI::Pack(mxexp_out_u8, mxexp_out);
            AscendC::MicroAPI::DataCopy(mxScaleLocalAddr + i * 128, mxexp_out_u8, mask_all_b8);
            AscendC::MicroAPI::Sub(mxScaleExp_rec, sub_value_reg, mxScaleExp, mask_all_b16);
            AscendC::MicroAPI::DataCopy(mxScaleTempAddr + i * 128, (AscendC::MicroAPI::RegTensor<T> &)mxScaleExp_rec,
                mask_all_b16);
        }
    }
    return;
}


template <typename T, typename U>
__aicore__ inline void Mxfp4QuantNDTail<T, U>::ComputeData(__ubuf__ T *srcAddr, __ubuf__ T *mxScaleTempAddr,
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


    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<T> src00a;
        AscendC::MicroAPI::RegTensor<T> src00b;
        AscendC::MicroAPI::RegTensor<T> src01a;
        AscendC::MicroAPI::RegTensor<T> src01b;

        AscendC::MicroAPI::RegTensor<T> scalereg1;
        AscendC::MicroAPI::RegTensor<T> scalereg2;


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


        for (uint16_t i = 0; i < second_loop_num; i++) {
            AscendC::MicroAPI::DataCopy<float, AscendC::MicroAPI::LoadDist::DIST_DINTLV_B32>(
                (AscendC::MicroAPI::RegTensor<float> &)src00a, (AscendC::MicroAPI::RegTensor<float> &)src00b,
                (__ubuf__ float *)srcAddr + (i * 4) * 64);
            AscendC::MicroAPI::DataCopy<float, AscendC::MicroAPI::LoadDist::DIST_DINTLV_B32>(
                (AscendC::MicroAPI::RegTensor<float> &)src01a, (AscendC::MicroAPI::RegTensor<float> &)src01b,
                (__ubuf__ float *)srcAddr + (i * 4 + 2) * 64);

            AscendC::MicroAPI::DataCopy<T, AscendC::MicroAPI::LoadDist::DIST_E2B_B16>(scalereg1,
                mxScaleTempAddr + 2 * i * elementAfterReduce_);
            AscendC::MicroAPI::DataCopy<T, AscendC::MicroAPI::LoadDist::DIST_E2B_B16>(scalereg2,
                mxScaleTempAddr + (2 * i + 1) * elementAfterReduce_);

            AscendC::MicroAPI::Mul(src00a, src00a, scalereg1, mask_all_b16);
            AscendC::MicroAPI::Mul(src00b, src00b, scalereg1, mask_all_b16);
            AscendC::MicroAPI::Mul(src01a, src01a, scalereg2, mask_all_b16);
            AscendC::MicroAPI::Mul(src01b, src01b, scalereg2, mask_all_b16);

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

            AscendC::MicroAPI::DataCopy<uint8_t, AscendC::MicroAPI::StoreDist::DIST_NORM_B8>(
                (__ubuf__ uint8_t *)dstAddr + i * 256, (AscendC::MicroAPI::RegTensor<uint8_t> &)mid00a, mask_all_b8);
        }
    }
    return;
}


template <typename T, typename U>
__aicore__ inline void Mxfp4QuantNDTail<T, U>::CopyOut(uint32_t loopIdx)
{
    AscendC::LocalTensor<U> outLocal = outQueue_.DeQue<U>();
    AscendC::LocalTensor<uint8_t> mxScaleLocal = mxScaleQueue_.DeQue<uint8_t>();
    AscendC::DataCopy(yGm[loopIdx * ubPerLoopLen], outLocal, curLoopLen);
    AscendC::DataCopy(zGm[loopIdx * ubPerLoopLen / 32], mxScaleLocal, curLoopLen / 32);
    outQueue_.FreeTensor(outLocal);
    mxScaleQueue_.FreeTensor(mxScaleLocal);
}

#endif // ASCEND_BENCH_MXFP4_ND_TAIL_H
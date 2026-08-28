/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BENCHMARK_TILING_PARAMS_H
#define BENCHMARK_TILING_PARAMS_H

#include <cstdint>

enum class LayoutTag : uint8_t { TagRowMajor = 0, TagColumnMajor = 1, TagzN = 2, TagnZ = 3};

enum class DataTypeTag : uint8_t {
    TagHalf = 0,
    TagFloat = 1,
    TagBFloat16_t = 2,
    TagFloat8_e4m3_t = 3,
    TagFloat8_e5m2_t = 4,
    TagInt8_t = 5,
    TagInt32_t = 6,
    TagFloat4_e2m1_t = 7,
    TagFloat8_e8m0_t = 8,
};

enum class KernelTag : uint8_t {
    CommonMatmul = 0,
    MultiCoreSplitkMatmul = 1,
    CommonMatmulLoadBalance = 2,
    TailMultiCoreSplitkMatmul = 3,
    StreamkMatmul = 4,
    CommonMatmulFixpipeOpti = 5,
    CommonMxMatmul = 6,
    CommonMatmulSingleCoreSplitK = 7,
    CommonMxMatmulFixpipeOpti = 8,
    MultiCoreSplitkMxMatmul = 9,
    TailMultiCoreSplitkMxMatmul = 10,
    StreamkMxMatmul = 11,
    CommonMxMatmulLoadBalance = 12,
    CommonMatmulPreloadAsync = 13,
    CommonMxMatmulPreloadAsync = 14,
    CommonMxMatmulSingleCoreSplitK = 15
};

static constexpr uint8_t DataTypeSize[9] = {
    2, // TagHalf
    4, // TagFloat
    2, // TagBfloat16_t
    1, // TagFloat8_e4m3_t
    1, // TagFloat8_e5m2_t
    1, // TagInt8_t
    4, // TagInt32_t
    1, // TagFloat4_e2m1_t
    1  // TagFloat8_e8m0_t
};

static constexpr uint8_t DataTypeAlign[9] = {
    16, // TagHalf
    16, // TagFloat
    16, // TagBfloat16_t
    32, // TagFloat8_e4m3_t
    32, // TagFloat8_e5m2_t
    32, // TagInt8_t
    16, // TagInt32_t
    64, // TagFloat4_e2m1_t
    32  // TagFloat8_e8m0_t
};

/*
 * Bit field layout description (little-endian):
 * -------------------------------------------------------------------------
 * | Bit Range | Size | Field Name            | Description                |
 * |-----------|------|-----------------------|----------------------------|
 * | 0-3       | 4    | layoutTagC            | Layout tag for C matrix    |
 * | 4-7       | 4    | layoutTagB            | Layout tag for B matrix    |
 * | 8-11      | 4    | layoutTagA            | Layout tag for A matrix    |
 * | 12-15     | 4    | paddingTagC           | Padding tag for C matrix   |
 * | 16-19     | 4    | paddingTagB           | Padding tag for B matrix   |
 * | 20-23     | 4    | paddingTagA           | Padding tag for A matrix   |
 * | 24-39     | 16   | reserveBit            | Reserved for future use    |
 * | 40-43     | 4    | hasBias               | Bias flag                  |
 * | 44-47     | 4    | dtypeC                | Data type specification    |
 * | 48-51     | 4    | dtypeB                | Data type specification    |
 * | 52-55     | 4    | dtypeA                | Data type specification    |
 * | 56-63     | 8    | templateKernelSerial  | Template kernel serial ID  |
 * -------------------------------------------------------------------------
 */

union TilingKey {
    uint64_t value;
    struct {
        uint64_t layoutTagC : 4;  // 0-3
        uint64_t layoutTagB : 4;  // 4-7
        uint64_t layoutTagA : 4;  // 8-11
        uint64_t paddingTagC : 4; // 12-15
        uint64_t paddingTagB : 4; // 16-19
        uint64_t paddingTagA : 4; // 20-23
        uint64_t reserveBit : 16; // 24-39 May be used in the future
        uint64_t hasBias : 4;     // 40-43
        uint64_t dtypeC : 4;      // 44-47
        uint64_t dtypeB : 4;      // 48-51
        uint64_t dtypeA : 4;      // 52-55
        uint64_t templateKernelSerial : 8; // 56-63
    } bits;

    TilingKey() : value(0) {}
    TilingKey(uint64_t v) : value(v) {}

    uint8_t GetLayoutTagA() const {return bits.layoutTagA;}
    uint8_t GetLayoutTagB() const {return bits.layoutTagB;}
    uint8_t GetLayoutTagC() const {return bits.layoutTagC;}
    uint8_t GetHasBias() const {return bits.hasBias;}
    uint8_t GetPaddingTagTagA() const {return bits.paddingTagA;}
    uint8_t GetPaddingTagTagB() const {return bits.paddingTagB;}
    uint8_t GetPaddingTagTagC() const {return bits.paddingTagC;}
    uint8_t GetDtypeA() const {return bits.dtypeA;}
    uint8_t GetDtypeB() const {return bits.dtypeB;}
    uint8_t GetDtypeC() const {return bits.dtypeC;}
    uint8_t GetKernelSerial() const {return bits.templateKernelSerial;}

    void SetKernelSerial(uint8_t kernelSerial) { bits.templateKernelSerial = kernelSerial;}
    void SetLayoutTagA(uint8_t layoutTagA) { bits.layoutTagA = layoutTagA & 0xF; }
    void SetLayoutTagB(uint8_t layoutTagB) { bits.layoutTagB = layoutTagB & 0xF; }
    void SetLayoutTagC(uint8_t layoutTagC) { bits.layoutTagC = layoutTagC & 0xF; }
    void SetHasBias(uint8_t hasBias) { bits.hasBias = hasBias & 0xF; }
    void SetPaddingTagA(uint8_t paddingTagA) { bits.paddingTagA = paddingTagA & 0xF; }
    void SetPaddingTagB(uint8_t paddingTagB) { bits.paddingTagB = paddingTagB & 0xF; }
    void SetPaddingTagC(uint8_t paddingTagC) { bits.paddingTagC = paddingTagC & 0xF; }
    void SetDtypeA(uint8_t dtype) { bits.dtypeA = dtype & 0xF; }
    void SetDtypeB(uint8_t dtype) { bits.dtypeB = dtype & 0xF; }
    void SetDtypeC(uint8_t dtype) { bits.dtypeC = dtype & 0xF; }

    void SetTilingKey(uint8_t kernelSerial, uint8_t layoutTagA, uint8_t layoutTagB, uint32_t layoutTagC,
        uint8_t paddingTagA, uint8_t paddingTagB, uint8_t paddingTagC, uint8_t dtypeA = 0, uint8_t dtypeB = 0,
        uint8_t dtypeC = 0, uint8_t hasBias = 0)
    {
        SetKernelSerial(kernelSerial);
        SetLayoutTagA(layoutTagA);
        SetLayoutTagB(layoutTagB);
        SetLayoutTagC(layoutTagC);
        SetHasBias(hasBias);
        SetPaddingTagA(paddingTagA);
        SetPaddingTagB(paddingTagB);
        SetPaddingTagC(paddingTagC);
        SetDtypeA(dtypeA);
        SetDtypeB(dtypeB);
        SetDtypeC(dtypeC);
    }
};

struct TilingParams {
    uint64_t strideA{0};
    uint64_t strideB{0};
    uint64_t strideC{0};
    uint32_t m{0};
    uint32_t n{0};
    uint32_t k{0};
    uint16_t m1{0};
    uint16_t n1{0};
    uint16_t k1{0};
    uint8_t swizzleOffset{1};
    uint8_t swizzleDirection{0};
    uint16_t splitkFactor{1};
    uint16_t m0{0};
    uint16_t n0{0};
    uint16_t k0{0};
    uint16_t m1Factor{1};
    uint16_t n1Factor{1};
    // The following parameters are only used in tiling and are not read by the kernel.
    uint8_t layoutTagA{0};
    uint8_t layoutTagB{0};
    uint8_t layoutTagC{0};
    uint8_t paddingTagA{0};
    uint8_t paddingTagB{0};
    uint8_t paddingTagC{};
    uint8_t blockDim{0};
    uint8_t hasBias{0};
    uint8_t isMxScale{0};
    uint8_t dTagA;
    uint8_t dTagB;
    uint8_t dTagC;
    uint8_t kernelTag;
    TilingKey tilingKey;

    TilingParams() {}

    TilingParams(uint32_t m_, uint32_t n_, uint32_t k_,
        LayoutTag layoutTagA_, LayoutTag layoutTagB_, LayoutTag layoutTagC_, DataTypeTag dTagA_, DataTypeTag dTagB_,
        DataTypeTag dTagC_, KernelTag kernelTag_, bool IsMxScale_ = false)
        : m(m_), n(n_), k(k_), layoutTagA(static_cast<uint8_t>(layoutTagA_)),
          layoutTagB(static_cast<uint8_t>(layoutTagB_)), layoutTagC(static_cast<uint8_t>(layoutTagC_)),
          dTagA(static_cast<uint8_t>(dTagA_)), dTagB(static_cast<uint8_t>(dTagB_)), dTagC(static_cast<uint8_t>(dTagC_)),
          kernelTag(static_cast<uint8_t>(kernelTag_)), isMxScale(IsMxScale_)
    {
        strideA = k;
        strideB = n;
        strideC = n;
        if (static_cast<LayoutTag>(layoutTagA) == LayoutTag::TagColumnMajor) {
            strideA = m;
        }
        if (static_cast<LayoutTag>(layoutTagB) == LayoutTag::TagColumnMajor) {
            strideB = k;
        }
        if (static_cast<LayoutTag>(layoutTagC) == LayoutTag::TagColumnMajor) {
            strideC = m;
        }
    }

    TilingParams(uint32_t m_, uint32_t n_, uint32_t k_, size_t strideA_, size_t strideB_, size_t strideC_,
        LayoutTag layoutTagA_, LayoutTag layoutTagB_, LayoutTag layoutTagC_)
        : m(m_), n(n_), k(k_), strideA(strideA_), strideB(strideB_), strideC(strideC_),
          layoutTagA(static_cast<uint8_t>(layoutTagA_)), layoutTagB(static_cast<uint8_t>(layoutTagB_)),
          layoutTagC(static_cast<uint8_t>(layoutTagC_))
    {}

    void SetParams(uint32_t m_, uint32_t n_, uint32_t k_, size_t strideA_, size_t strideB_, size_t strideC_,
        LayoutTag layoutTagA_, LayoutTag layoutTagB_, LayoutTag layoutTagC_)
    {
        m = m_;
        n = n_;
        k = k_;
        strideA = strideA_;
        strideB = strideB_;
        strideC = strideC_;
        layoutTagA = static_cast<uint8_t>(layoutTagA_);
        layoutTagB = static_cast<uint8_t>(layoutTagB_);
        layoutTagC = static_cast<uint8_t>(layoutTagC_);
    }

    void SetParams(uint32_t m_, uint32_t n_, uint32_t k_, LayoutTag layoutTagA_, LayoutTag layoutTagB_,
        LayoutTag layoutTagC_, bool hasBias_)
    {
        m = m_;
        n = n_;
        k = k_;
        strideA = k;
        strideB = n;
        strideC = n;
        hasBias = hasBias_;
        if (static_cast<LayoutTag>(layoutTagA) == LayoutTag::TagColumnMajor) {
            strideA = m;
        }
        if (static_cast<LayoutTag>(layoutTagB) == LayoutTag::TagColumnMajor) {
            strideB = k;
        }
        if (static_cast<LayoutTag>(layoutTagC) == LayoutTag::TagColumnMajor) {
            strideC = m;
        }
        layoutTagA = static_cast<uint8_t>(layoutTagA_);
        layoutTagB = static_cast<uint8_t>(layoutTagB_);
        layoutTagC = static_cast<uint8_t>(layoutTagC_);
    }
};

#endif // BENCHMARK_TILING_PARAMS_H

/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef TEST_TEMPLATE_H
#define TEST_TEMPLATE_H


#define EXPECT_EQ(a, b)                 \
    do {                                \
        assert(((a) == (b)) && "error.\n"); \
    } while (0)

constexpr char CORE_TYPE[] = "cube";
constexpr int DEVICE_ID = 2;
constexpr size_t IO_BUFFER_SIZE = 4LL * 1024 * 1024 * 1024;  // host侧input, output buffer size
constexpr int WARM_UP_TIMES = 5;
constexpr int TEST_CYCLE_TIMES = 20;
constexpr int BLOCK_32B = 32;

struct GmToL1Args {
    int32_t burst_num;
    int32_t burst_len;
    int32_t left_padding_count;
    int32_t right_padding_count;
    int32_t data_select_bit;
    int32_t l2_cache_ctl;
    int32_t burst_src_stride;
    int32_t burst_dst_stride;
};

struct GmToUbArgs {
    int32_t burst_num;
    int32_t burst_len;
    int32_t left_padding_count;
    int32_t right_padding_count;
    int32_t data_select_bit;
    int32_t l2_cache_ctl;
    int32_t burst_src_stride;
    int32_t burst_dst_stride;
};

struct L0CToGmArgs {
    int32_t n_size;
    int32_t m_size;
    int32_t loop_dst_stride;
    int32_t loop_src_stride;
    int32_t l2_cache_ctl;
    int32_t clip_relu_pre;
    int32_t unit_flag_ctl;
    int32_t quant_pre;
    int32_t relu_pre;
    int32_t split_en;
    int32_t NZ2ND_en;
    int32_t quant_post;
    int32_t relu_post;
    int32_t clip_relu_post;
    int32_t loop_enhance_en;
    int32_t eltwise_op;
    int32_t eltwise_antq_en;
    int32_t loop_enhance_merge_en;
    int32_t C0_pad_en;
    int32_t wino_post_en;
    int32_t broadcast_en;
    int32_t NZ2DN_en;
};

struct GmToL1Nd2NzArgs {
    int32_t loop1_src_stride;
    int32_t l2_cache_ctrl_mode;
    int32_t n_value;
    int32_t d_value;
    int32_t loop4_src_stride;
    int32_t smallc0_en;
};

struct Mte2NzParaArgs {
    uint32_t nd_num;
    uint32_t loop2_dst_stride;
    uint32_t loop3_dst_stride;
    uint32_t loop4_dst_stride;
};

struct Loop3ParaArgs {
    uint32_t loop3_size;
    uint32_t loop3_src_stride;
    uint32_t loop3_invalid_para;
    uint32_t loop3_dst_stride;
};

struct KernelArgs {
    void *aicInputGm = nullptr;
    void *aicOutputGm = nullptr;
    void *aivInputGm = nullptr;
    void *aivOutputGm = nullptr;
    int32_t blockDim = 1; // 核数
    int32_t intrinsicRepeatTimes = 0; // 指令执行次数
    int32_t addrOffst = 0; // 指令间的偏移, 单位字节，离散访存
    int32_t magic = 123;  // 魔术字
    GmToL1Args GmToL1; // GMTOL1 指令参数
    GmToUbArgs GmToUb; // GMTOL1 指令参数
    L0CToGmArgs L0CToGm; // L0CTOGM 指令参数
    GmToL1Nd2NzArgs GmToL1Nd2Nz; // GM2L1Nd2Nz 指令参数
    Mte2NzParaArgs Mte2NzPara; // MTE2 NZ 参数，单独构造
    Loop3ParaArgs Loop3Para;
    uint64_t fftsAddr = 0;  // ffts寄存器地址，核间硬同步
};

// 定义参数索引枚举，避免魔鬼数字
enum KernelArgIndex {
    IDX_BLOCK_DIM = 1,
    IDX_REPEAT_TIMES,
    IDX_ADDR_OFFSET,
    // GMTOL1
    IDX_G2L1_BURST_NUM,
    IDX_G2L1_BURST_LEN,
    IDX_G2L1_LEFT_PAD,
    IDX_G2L1_RIGHT_PAD,
    IDX_G2L1_DATA_SEL,
    IDX_G2L1_L2_CTL,
    IDX_G2L1_SRC_STRIDE,
    IDX_G2L1_DST_STRIDE,
    // GMTOUB
    IDX_G2U_BURST_NUM,
    IDX_G2U_BURST_LEN,
    IDX_G2U_LEFT_PAD,
    IDX_G2U_RIGHT_PAD,
    IDX_G2U_DATA_SEL,
    IDX_G2U_L2_CTL,
    IDX_G2U_SRC_STRIDE,
    IDX_G2U_DST_STRIDE,
    // L0CTOGM
    IDX_L02G_N_SIZE,
    IDX_L02G_M_SIZE,
    IDX_L02G_DST_STRIDE,
    IDX_L02G_SRC_STRIDE,
    IDX_L02G_L2_CTL,
    IDX_L02G_CLIP_PRE,
    IDX_L02G_UNIT_FLAG,
    IDX_L02G_QUANT_PRE,
    IDX_L02G_RELU_PRE,
    IDX_L02G_SPLIT_EN,
    IDX_L02G_NZ2ND_EN,
    IDX_L02G_QUANT_POST,
    IDX_L02G_RELU_POST,
    IDX_L02G_CLIP_POST,
    IDX_L02G_LOOP_ENHANCE,
    IDX_L02G_ELTWISE_OP,
    IDX_L02G_ELTWISE_ANTQ,
    IDX_L02G_MERGE_EN,
    IDX_L02G_C0_PAD,
    IDX_L02G_WINO_POST,
    IDX_L02G_BROADCAST,
    IDX_L02G_NZ2DN_EN,
    // GM2L1ND2NZ
    IDX_G2L1NZ_L1_SRC_STRIDE,
    IDX_G2L1NZ_L2_CTL,
    IDX_G2L1NZ_N_VAL,
    IDX_G2L1NZ_D_VAL,
    IDX_G2L1NZ_L4_SRC_STRIDE,
    IDX_G2L1NZ_SMALLC0,
    // MTE2 NZ
    IDX_MTE2_ND_NUM,
    IDX_MTE2_L2_DST_STRIDE,
    IDX_MTE2_L3_DST_STRIDE,
    IDX_MTE2_L4_DST_STRIDE,
    // LOOP3
    IDX_L3_SIZE,
    IDX_L3_SRC_STRIDE,
    IDX_L3_INVALID,
    IDX_L3_DST_STRIDE,
    // 参数总数校验
    ARG_COUNT_REQUIRED
};


#endif // TEST_TEMPLATE_H
// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Adapted from vllm-ascend c47d861a, attention/key_pool.


/*!
 * \file KEY_POOL_template_tiling_key.h
 * \brief
 */

#ifndef KEY_POOL_TEMPLATE_TILING_KEY_H
#define KEY_POOL_TEMPLATE_TILING_KEY_H

#include "ascendc/host_api/tiling/template_argument.h"

#define ASCENDC_TPL_1_BW 1 // 每个参数占用1个bit位
#define ASCENDC_TPL_2_BW 2 // 每个参数占用2个bit位
#define ASCENDC_TPL_4_BW 4 // 每个参数占用4个bit位

// 可表示的tilingkey范围为64bit，注意不可超过限制
ASCENDC_TPL_ARGS_DECL(hy4_key_pool, // 算子唯一标识，与opType保持一致
                                // 可能需要切分之后的headdim
                                // bit:0 LAYOUT 0:BSH 1:TH
                      ASCENDC_TPL_UINT_DECL(HIDDEN_STATES_LAYOUT, ASCENDC_TPL_1_BW, ASCENDC_TPL_UI_LIST, 0, 1),
                      // bit:1-2 template_id 0:normal 1:empty 2:full load 3:no cache
                      ASCENDC_TPL_UINT_DECL(TEMPLATE_ID, ASCENDC_TPL_2_BW, ASCENDC_TPL_UI_LIST, 0, 1, 2, 3),

);

ASCENDC_TPL_SEL(

    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(HIDDEN_STATES_LAYOUT, ASCENDC_TPL_UI_LIST, 0, 1),
                         ASCENDC_TPL_UINT_SEL(TEMPLATE_ID, ASCENDC_TPL_UI_LIST, 0, 1, 2, 3),
                         ASCENDC_TPL_TILING_STRUCT_SEL(optiling::KeyPoolTilingData)), );

#endif // KEY_POOL_TEMPLATE_TILING_KEY_H

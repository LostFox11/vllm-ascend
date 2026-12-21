// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Licensed under CANN Open Software License Agreement Version 2.0.
#pragma once
#include <stdint.h>
struct PkiTiling {
    uint32_t batches, rows, pages, width, capacity, heads, block, mode, topk, general, emptyKey;
};

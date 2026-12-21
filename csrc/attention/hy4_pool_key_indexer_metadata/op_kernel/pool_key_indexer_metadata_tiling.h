// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Licensed under CANN Open Software License Agreement Version 2.0.
#pragma once
#include <stdint.h>
struct PkiMetaData {
    uint32_t batches, cores, rows, capacity, mask, wide;
};

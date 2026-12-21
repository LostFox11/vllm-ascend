// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Licensed under CANN Open Software License Agreement Version 2.0.
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/pool_key_indexer_tiling.h"
#include "../../common/hy4_pool_key_indexer_plan.h"
namespace wire = pki_plan;

ge::graphStatus Hy4PkiTiling(gert::TilingContext* ctx)
{
    auto shape = [ctx](size_t n) { return ctx->GetInputShape(n)->GetStorageShape(); };
    auto q = shape(0), k = shape(1), table = shape(5);
    auto* data = ctx->GetTilingData<PkiTiling>();
    if (!data || q.GetDimNum() != 4 || k.GetDimNum() != 4 || table.GetDimNum() != 2) return ge::GRAPH_FAILED;
    auto b = q.GetDim(0), s = q.GetDim(1), n = k.GetDim(0), p = k.GetDim(1), c = table.GetDim(1);
    auto attrs = ctx->GetAttrs();
    if (!attrs || !attrs->GetAttrPointer<int64_t>(0) || !attrs->GetAttrPointer<int64_t>(1)) return ge::GRAPH_FAILED;
    auto mode = *attrs->GetAttrPointer<int64_t>(0), top = *attrs->GetAttrPointer<int64_t>(1);
    if (mode < 1 || mode >= 2 * wire::EmptyKey) return ge::GRAPH_FAILED;
    const bool emptyKey = mode & wire::EmptyKey;
    mode &= wire::EmptyKey - 1;
    auto h = q.GetDim(2), batch = table.GetDim(0);
    bool pa = mode & wire::ModePaged, packed = mode & wire::ModePacked;
    const auto poolTokens = mode & wire::PoolMask;
    if (!poolTokens || poolTokens > 128 || (top != 512 && top != 1024 && top != 2048) || batch < 1 || batch > 256 ||
        b != (packed ? 1 : batch) || s < 1 || s > 8192 * (packed ? batch : 1) || n < 1 || n > (1 << 24) || p < 1 ||
        (pa ? (p % 16 || p > 1024) : (n != b || p > 65536 * (packed ? batch : 1))) || c < 1 || c > 4096 || h < 4 ||
        h > 64 || (h & (h - 1)) || q.GetDim(3) != 128 || k.GetDim(2) != 1 || k.GetDim(3) != 128 ||
        shape(2).GetShapeSize() != b * s * h || shape(3).GetShapeSize() != b * s * h ||
        shape(4).GetShapeSize() != n * p || shape(6).GetDimNum() != 1 || shape(6).GetDim(0) != wire::PlanWords ||
        ctx->GetOutputShape(0)->GetStorageShape().GetShapeSize() != b * s * top)
        return ge::GRAPH_FAILED;
    const bool prefill = mode == wire::PoolTokens && b == 1;
    const bool decode = mode == wire::DecodeMode && (b == wire::DecodeBatch || b == wire::LargeBatch) &&
                        s == wire::DecodeRows && (p == wire::PagePools || p == wire::LargePage);
    const bool fast = h == wire::FastHeads && top == wire::FastTokens && (prefill || decode);
    *data = {uint32_t(batch), uint32_t(s),    uint32_t(n),   uint32_t(c),     uint32_t(pa ? c * p : p), uint32_t(h),
             uint32_t(p),     uint32_t(mode), uint32_t(top), uint32_t(!fast), uint32_t(emptyKey)};
    ctx->SetBlockDim(wire::CoreGroups);
    ctx->SetTilingKey(fast ? 0 : 1);
    // Short split rows publish ordered BF16 keys, not four sorted lists.
    auto platformInfo = ctx->GetPlatformInfo();
    if (!platformInfo) return ge::GRAPH_FAILED;
    platform_ascendc::PlatformAscendC platform(platformInfo);
    const auto rawKeyBytes = b * wire::DecodeRows * wire::RawPoolsPerRow * sizeof(uint16_t);
    ctx->GetWorkspaceSizes(1)[0] =
        fast ? platform.GetLibApiWorkSpaceSize() + (pa ? rawKeyBytes : wire::WaveScratchBytes) : 0;
    return ge::GRAPH_SUCCESS;
}

namespace optiling {
IMPL_OP_OPTILING(Hy4PoolKeyIndexer).Tiling(Hy4PkiTiling);
}

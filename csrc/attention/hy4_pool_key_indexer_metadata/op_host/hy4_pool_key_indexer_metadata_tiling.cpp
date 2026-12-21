// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Licensed under CANN Open Software License Agreement Version 2.0.
#include "register/op_impl_registry.h"
#include "../op_kernel/pool_key_indexer_metadata_tiling.h"
#include "../../common/hy4_pool_key_indexer_plan.h"
namespace wire = pki_plan;

ge::graphStatus Hy4PkiMetadataTiling(gert::TilingContext* ctx)
{
    auto& s = ctx->GetInputShape(2)->GetStorageShape();
    auto* data = ctx->GetTilingData<PkiMetaData>();
    if (!data || s.GetDimNum() != 1 || s.GetDim(0) < 1 || s.GetDim(0) > wire::MaxBatch ||
        ctx->GetOutputShape(0)->GetStorageShape().GetShapeSize() != wire::PlanWords)
        return ge::GRAPH_FAILED;
    auto attrs = ctx->GetAttrs();
    if (!attrs) return ge::GRAPH_FAILED;
    auto rows = attrs->GetAttrPointer<int64_t>(0);
    auto cap = attrs->GetAttrPointer<int64_t>(1);
    auto mask = attrs->GetAttrPointer<int64_t>(2);
    bool dense = s.GetDim(0) == 1;
    if (!rows || !cap || !mask || *mask < 0 || *mask >= (1 << 30) || *rows < 1 || *rows > 8192 || *cap < 0 ||
        *cap > 65536)
        return ge::GRAPH_FAILED;
    if (*mask & wire::General) {
        auto p = (*mask >> wire::PoolShift) & wire::PoolMask, slots = (*mask >> wire::SlotShift) & wire::SlotMask;
        if (!p || p > 128 || (slots != 512 / p && slots != 1024 / p && slots != 2048 / p)) return ge::GRAPH_FAILED;
    } else if ((*mask & wire::FlagMask) > (wire::HasQ | wire::HasK) ||
               (!dense &&
                (*rows < wire::DecodeRows || (*rows != wire::DecodeRows && !(*mask & wire::HasQ)) ||
                 (s.GetDim(0) != wire::DecodeBatch && s.GetDim(0) != wire::LargeBatch) || !(*mask & wire::HasK))))
        return ge::GRAPH_FAILED;
    uint32_t wide = 0;
    for (unsigned i = 0; i < 3; ++i) {
        auto& shape = ctx->GetInputShape(i)->GetStorageShape();
        bool cu = (*mask & wire::Packed) && (i == 0 || (i == 1 && !(*mask & wire::Paged)));
        if (shape.GetDimNum() != 1 || shape.GetDim(0) != s.GetDim(0) + cu) return ge::GRAPH_FAILED;
        auto dtype = ctx->GetInputDesc(i)->GetDataType();
        if (dtype == ge::DT_INT64)
            wide |= 1U << i;
        else if (dtype != ge::DT_INT32)
            return ge::GRAPH_FAILED;
    }
    *data = {static_cast<uint32_t>(s.GetDim(0)), dense ? wire::CoreGroups : wire::DecodeCores,
             static_cast<uint32_t>(*rows),       static_cast<uint32_t>(*cap),
             static_cast<uint32_t>(*mask),       wide};
    ctx->SetBlockDim(1);
    ctx->SetTilingKey(0);
    ctx->GetWorkspaceSizes(1)[0] = 0;
    return ge::GRAPH_SUCCESS;
}

namespace optiling {
IMPL_OP_OPTILING(Hy4PoolKeyIndexerMetadata).Tiling(Hy4PkiMetadataTiling);
}

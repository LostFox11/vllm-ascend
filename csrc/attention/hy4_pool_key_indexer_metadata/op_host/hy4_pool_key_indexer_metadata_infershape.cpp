// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Licensed under CANN Open Software License Agreement Version 2.0.
#include "register/op_impl_registry.h"
#include "../../common/hy4_pool_key_indexer_plan.h"
namespace wire = pki_plan;
namespace ops {
static ge::graphStatus Infer(gert::InferShapeContext* ctx)
{
    *ctx->GetOutputShape(0) = gert::Shape({wire::PlanWords});
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus Type(gert::InferDataTypeContext* ctx)
{
    ctx->SetOutputDataType(0, ge::DT_INT32);
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(Hy4PoolKeyIndexerMetadata).InferShape(Infer).InferDataType(Type);
}

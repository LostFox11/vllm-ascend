// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Licensed under CANN Open Software License Agreement Version 2.0.
#include "register/op_def_registry.h"

namespace ops {
class Hy4PoolKeyIndexer : public OpDef {
public:
    explicit Hy4PoolKeyIndexer(const char* name) : OpDef(name)
    {
#define PORT(x, d) x.ParamType(REQUIRED).DataType({ge::d}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND})
        PORT(Input("query"), DT_FLOAT8_E4M3FN);
        PORT(Input("pool_key"), DT_FLOAT8_E4M3FN);
        PORT(Input("weights"), DT_FLOAT);
        PORT(Input("q_descale"), DT_FLOAT);
        PORT(Input("k_descale"), DT_FLOAT);
        PORT(Input("block_table"), DT_INT32);
        PORT(Input("metadata"), DT_INT32);
        PORT(Output("indices"), DT_INT32);
        PORT(Output("status"), DT_INT32);
#undef PORT
        Attr("mode").AttrType(OPTIONAL).Int(4);
        Attr("topk").AttrType(OPTIONAL).Int(2048);
        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true).DynamicShapeSupportFlag(true).NeedCheckSupportFlag(false);
        AICore().AddConfig("ascend950", config);
    }
};
OP_ADD(Hy4PoolKeyIndexer);
}  // namespace ops

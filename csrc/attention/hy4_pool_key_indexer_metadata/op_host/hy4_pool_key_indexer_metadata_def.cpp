// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Licensed under CANN Open Software License Agreement Version 2.0.
#include "register/op_def_registry.h"

namespace ops {
class Hy4PoolKeyIndexerMetadata : public OpDef {
public:
    explicit Hy4PoolKeyIndexerMetadata(const char* name) : OpDef(name)
    {
        const std::vector<ge::Format> formats(8, ge::FORMAT_ND);
        const char* names[] = {"seqused_q", "seqused_k", "pool_tail_k"};
        for (unsigned i = 0; i < 3; ++i) {
            std::vector<ge::DataType> types;
            for (unsigned j = 0; j < 8; ++j) types.push_back((j & (4U >> i)) ? ge::DT_INT32 : ge::DT_INT64);
            Input(names[i]).ParamType(REQUIRED).DataType(types).Format(formats).UnknownShapeFormat(formats);
        }
        Output("plan")
            .ParamType(REQUIRED)
            .DataType(std::vector<ge::DataType>(8, ge::DT_INT32))
            .Format(formats)
            .UnknownShapeFormat(formats);
        Attr("max_seqlen_q").AttrType(OPTIONAL).Int(4096);
        Attr("max_seqlen_k").AttrType(OPTIONAL).Int(2048);
        Attr("length_mask").AttrType(OPTIONAL).Int(0);
        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true).DynamicShapeSupportFlag(true).NeedCheckSupportFlag(false);
        AICore().AddConfig("ascend950", config);
    }
};
OP_ADD(Hy4PoolKeyIndexerMetadata);
}  // namespace ops

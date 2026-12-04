/*!
 * \file big_int_add_sub_def.cpp
 * \brief BigIntAddSub 算子定义
 */
#include "register/op_def_registry.h"

namespace ops {
class BigIntAddSub : public OpDef {
public:
    explicit BigIntAddSub(const char* name) : OpDef(name)
    {
        this->Input("a")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("b")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("result")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Attr("mode")
            .AttrType(OPTIONAL)
            .String("add");
        this->AICore().AddConfig("ascend910b");
    }
};
OP_ADD(BigIntAddSub);
} // namespace ops

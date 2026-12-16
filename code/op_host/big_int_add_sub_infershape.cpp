/*!
 * \file big_int_add_sub_infershape.cpp
 * \brief BigIntAddSub 算子形状推导实现
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

namespace ops {

static ge::graphStatus InferShapeBigIntAddSub(gert::InferShapeContext* context)
{
    const auto* a = context->GetInputShape(0);
    const auto* b = context->GetInputShape(1);
    auto* result = context->GetOutputShape(0);
    if (a == nullptr || b == nullptr || result == nullptr || a->GetDimNum() != 2 || b->GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }

    *result = *a;
    for (size_t axis = 0; axis < 2; ++axis) {
        const auto aDim = a->GetDim(axis);
        const auto bDim = b->GetDim(axis);
        if (aDim >= 0 && bDim >= 0 && aDim != bDim) {
            return ge::GRAPH_FAILED;
        }
        const auto dim = aDim >= 0 ? aDim : bDim;
        result->SetDim(axis, axis == 1 && dim >= 0 ? dim + 1 : dim);
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(BigIntAddSub).InferShape(InferShapeBigIntAddSub);

} // namespace ops

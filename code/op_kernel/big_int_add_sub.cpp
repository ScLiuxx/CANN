/*!
 * \file big_int_add_sub.cpp
 * \brief BigIntAddSub 算子 kernel 入口
 */

#include "big_int_add_sub.h"

enum class BigIntAddSubTilingKey : uint32_t
{
    TILING_KEY_BIGINTADDSUB_MODE_0 = 0,
    TILING_KEY_BIGINTADDSUB_MODE_1 = 1,
};

template <uint32_t schMode>
__global__ __aicore__ void big_int_add_sub(GM_ADDR a, GM_ADDR b, GM_ADDR result, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(BigIntAddSubTilingData);
    GET_TILING_DATA_WITH_STRUCT(BigIntAddSubTilingData, tilingData, tiling);
    if constexpr (schMode == static_cast<uint32_t>(BigIntAddSubTilingKey::TILING_KEY_BIGINTADDSUB_MODE_0)) {
        NsBigIntAddSub::BigIntAddSub<half> op;
        op.Init(a, b, result, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(BigIntAddSubTilingKey::TILING_KEY_BIGINTADDSUB_MODE_1)) {
        NsBigIntAddSub::BigIntAddSub<uint32_t> op;
        op.Init(a, b, result, &tilingData);
        op.Process();
    }
}

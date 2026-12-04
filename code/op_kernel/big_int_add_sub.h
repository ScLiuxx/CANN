/*!
 * \file big_int_add_sub.h
 * \brief BigIntAddSub 算子 kernel 类定义
 */

#ifndef BIGINTADDSUB_H
#define BIGINTADDSUB_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "big_int_add_sub_tiling_data.h"
#include "big_int_add_sub_tiling_key.h"

namespace NsBigIntAddSub {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class BigIntAddSub {
public:
    __aicore__ inline BigIntAddSub(){};

    __aicore__ inline void Init(GM_ADDR a, GM_ADDR b, GM_ADDR result, const BigIntAddSubTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

// TODO: 实现具体的 kernel 逻辑
template <typename T>
__aicore__ inline void BigIntAddSub<T>::Init(GM_ADDR a, GM_ADDR b, GM_ADDR result, const BigIntAddSubTilingData* tilingData)
{
    // TODO: 实现 Init 逻辑
}

template <typename T>
__aicore__ inline void BigIntAddSub<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    // TODO: 实现 CopyIn 逻辑
}

template <typename T>
__aicore__ inline void BigIntAddSub<T>::Compute(int64_t currentNum)
{
    // TODO: 实现 Compute 逻辑
}

template <typename T>
__aicore__ inline void BigIntAddSub<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    // TODO: 实现 CopyOut 逻辑
}

template <typename T>
__aicore__ inline void BigIntAddSub<T>::Process()
{
    // TODO: 实现 Process 逻辑
}

} // namespace NsBigIntAddSub
#endif // BIGINTADDSUB_H

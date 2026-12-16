/*!
 * \file big_int_add_sub.cpp
 * \brief BigIntAddSub 算子 kernel 入口
 */

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "big_int_add_sub_tiling_data.h"
#include "big_int_add_sub_tiling_key.h"

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201 && (!defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG == 0)
#include "c_api/asc_simd.h"
#endif

namespace {

constexpr uint32_t kBlockWords = 32 / sizeof(uint32_t);
constexpr uint32_t kMaskLanes = 64;

template <AscendC::HardEvent event>
__aicore__ inline void Sync(AscendC::TPipe &pipe)
{
    const auto eventId = pipe.FetchEventID(event);
    AscendC::SetFlag<event>(eventId);
    AscendC::WaitFlag<event>(eventId);
}

template <AscendC::HardEvent event>
__aicore__ inline void SyncStatic()
{
    AscendC::SetFlag<event>(EVENT_ID0);
    AscendC::WaitFlag<event>(EVENT_ID0);
}

__aicore__ inline uint32_t RoundUpMask(uint32_t count)
{
    return (count + kMaskLanes - 1) / kMaskLanes * kMaskLanes;
}

template <bool kSplitExtension>
__aicore__ inline void ResolveCarries(const AscendC::LocalTensor<uint64_t> &generate,
                                     const AscendC::LocalTensor<uint64_t> &propagate,
                                     uint32_t count, uint32_t rowStride, uint32_t firstEnd)
{
    uint64_t rowEnds = 0;
    for (uint32_t bit = 0; bit < kMaskLanes; bit += rowStride) {
        rowEnds |= uint64_t{1} << bit;
    }
    const uint32_t rowAdvance = rowStride - kMaskLanes % rowStride;
    uint64_t carry = 0;
    for (uint32_t i = 0; i < count; ++i) {
        const uint64_t ends = firstEnd < kMaskLanes ? rowEnds << firstEnd : 0;
        const uint64_t rawG = generate.GetValue(i);
        const uint64_t rawP = propagate.GetValue(i);
        const uint64_t g = rawG & ~ends;
        const uint64_t p = rawP & ~ends;
        // In the packed addition, G starts a carry and P passes it through.
        const uint64_t carryIn = ((g | p) + g + carry) ^ p;
        const uint64_t carryOut = rawG | (rawP & carryIn);
        carry = (carryOut & ~ends) >> (kMaskLanes - 1);
        propagate.SetValue(i, carryIn);
        if constexpr (kSplitExtension) {
            generate.SetValue(i, carryOut & ends);
        }

        firstEnd += rowAdvance;
        if (firstEnd >= rowStride) {
            firstEnd -= rowStride;
        }
    }
}

// For fixed patterns the output count is already known. Avoid the scalar
// read of RSVD_CNT between vector operations, especially inside tile loops.
template <uint8_t kPattern = 0>
__aicore__ inline void PackMasked(const AscendC::LocalTensor<int32_t> &dst,
                                  const AscendC::LocalTensor<int32_t> &src,
                                  const AscendC::LocalTensor<uint32_t> &pattern,
                                  const AscendC::GatherMaskParams &params)
{
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201 && (!defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG == 0)
    asc_set_mask_norm();
    asc_reduce((__ubuf__ uint32_t *)dst.GetPhyAddr(), (__ubuf__ uint32_t *)src.GetPhyAddr(),
               (__ubuf__ uint32_t *)pattern.GetPhyAddr(), params.repeatTimes, params.src0BlockStride,
               kPattern, params.src0RepeatStride, params.src1RepeatStride);
#else
    uint64_t kept = 0;
    if constexpr (kPattern == 0) {
        AscendC::GatherMask(dst, src, pattern, false, 0, params, kept);
    } else {
        AscendC::GatherMask(dst, src, kPattern, false, 0, params, kept);
    }
    // The CPU implementation sets a 64-lane mask for this 32-bit gather.
    // The next tile's 16-bit scan needs all 128 lanes enabled again.
    AscendC::ResetMask();
#endif
}

// One packed mask can describe 192 inputs, a multiple of the periods
// of both the triplet expansion (6 lanes) and the four-word pack (24).
__aicore__ inline void Pack192(const AscendC::LocalTensor<int32_t> &dst,
                              const AscendC::LocalTensor<int32_t> &src,
                              const AscendC::LocalTensor<uint32_t> &pattern, uint16_t groups)
{
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201 && (!defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG == 0)
    asc_set_mask_count();
    asc_set_vector_mask(0, 192);
    asc_reduce((__ubuf__ uint32_t *)dst.GetPhyAddr(), (__ubuf__ uint32_t *)src.GetPhyAddr(),
               (__ubuf__ uint32_t *)pattern.GetPhyAddr(), groups, 1, 0, 24, 0);
    asc_set_mask_norm();
#else
    uint64_t kept = 0;
    AscendC::GatherMask(dst, src, pattern, true, 192, {1, groups, 24, 0}, kept);
#endif
    AscendC::ResetMask();
}

// With a row boundary at bit 31, 32-bit additions never propagate into another mask word.
template <bool kExtension = true>
__aicore__ inline void ResolveCarriesAligned32(const AscendC::LocalTensor<uint64_t> &generate,
                                              const AscendC::LocalTensor<uint64_t> &propagate,
                                              const AscendC::LocalTensor<int32_t> &lhs,
                                              const AscendC::LocalTensor<int32_t> &rhs,
                                              uint32_t paddedCount, uint32_t rowWords)
{
    uint32_t ends = uint32_t{1} << (rowWords - 1);
    for (uint32_t stride = rowWords; stride < 32; stride *= 2) {
        ends |= ends << stride;
    }
    const uint32_t count = paddedCount / 32;
    const uint32_t halfCount = 2 * count;
    const uint32_t stride = (count + kBlockWords - 1) / kBlockWords * kBlockWords;

    // The input slots are available after the compares, until the final vector corrections.
    auto maskedG = lhs;
    auto maskedP = rhs;
    auto temp = lhs[stride];
    auto keep = rhs[stride];
    auto g = maskedG.template ReinterpretCast<uint16_t>();
    auto p = maskedP.template ReinterpretCast<uint16_t>();
    auto work = temp.template ReinterpretCast<uint16_t>();
    auto rowMask = keep.template ReinterpretCast<uint16_t>();
    auto rawG = generate.template ReinterpretCast<uint16_t>();
    auto rawP = propagate.template ReinterpretCast<uint16_t>();
    const auto keepValue = static_cast<int32_t>(~ends);
    AscendC::Duplicate(keep, keepValue, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::And(g, rawG, rowMask, halfCount);
    AscendC::And(p, rawP, rowMask, halfCount);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Or(work, g, p, halfCount);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(maskedG, temp, maskedG, count);
    AscendC::PipeBarrier<PIPE_V>();

    // Incoming = sum XOR P. At each row end the masked P is zero, so
    // the extension can consume the sum immediately, in parallel with XOR.
    const auto ext = lhs[2 * stride].template ReinterpretCast<uint16_t>();
    AscendC::Or(work, g, p, halfCount);
    AscendC::And(rowMask, g, p, halfCount);
    if constexpr (kExtension) {
        AscendC::And(ext, rawP, g, halfCount);
    }
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(propagate.template ReinterpretCast<int32_t>(), temp, keep, count);
    if constexpr (kExtension) {
        AscendC::Or(rawG, rawG, ext, halfCount);
    }
    AscendC::PipeBarrier<PIPE_V>();
}

__aicore__ inline uint32_t CarryTableStride(uint32_t limbCapacity)
{
    return (limbCapacity / 32 + kBlockWords - 1) / kBlockWords * kBlockWords;
}

__aicore__ inline void InitPackedCarryTables(AscendC::TPipe &pipe, const AscendC::LocalTensor<int32_t> &tables,
                                             uint32_t count, uint32_t stride, uint32_t rowWords)
{
    auto keep = tables;
    auto ends = tables[stride];
    auto offsets = tables[2 * stride];
    // The pattern has odd-part(rowWords) lanes. Eight copies give a DMA-aligned seed.
    const uint32_t seedSpan = (rowWords >> __builtin_ctz(rowWords)) * kBlockWords;
    const uint32_t seed = seedSpan < count ? seedSpan : count;
    const uint32_t advance = rowWords - 32 % rowWords;
    uint32_t first = rowWords - 1;
    for (uint32_t lane = 0; lane < seed; ++lane) {
        uint32_t mask = 0;
        for (uint32_t bit = first; bit < 32; bit += rowWords) {
            mask |= uint32_t{1} << bit;
        }
        ends.SetValue(lane, static_cast<int32_t>(mask));
        offsets.SetValue(lane, (lane + kBlockWords - 1) * sizeof(int32_t));
        first += advance;
        if (first >= rowWords) {
            first -= rowWords;
        }
    }
    Sync<AscendC::HardEvent::S_V>(pipe);
    for (uint32_t filled = seed; filled < count; filled *= 2) {
        const uint32_t left = count - filled;
        const uint32_t copied = filled < left ? filled : left;
        AscendC::Adds(ends[filled], ends, 0, copied);
        AscendC::Adds(offsets[filled], offsets, static_cast<int32_t>(filled * sizeof(int32_t)), copied);
        AscendC::PipeBarrier<PIPE_V>();
    }
    AscendC::Not(keep.template ReinterpretCast<uint16_t>(), ends.template ReinterpretCast<uint16_t>(), 2 * count);
    AscendC::PipeBarrier<PIPE_V>();
}

__aicore__ inline void ResolveCarriesGather(const AscendC::LocalTensor<uint64_t> &generate,
                                            const AscendC::LocalTensor<uint64_t> &propagate,
                                            const AscendC::LocalTensor<int32_t> &lhs,
                                            const AscendC::LocalTensor<int32_t> &rhs,
                                            const AscendC::LocalTensor<int32_t> &tables,
                                            uint32_t tableStride, uint32_t paddedCount)
{
    const uint32_t count = paddedCount / 32;
    const uint32_t halfCount = 2 * count;
    const uint32_t scratchStride = (count + kBlockWords - 1) / kBlockWords * kBlockWords;
    const auto keep = tables.template ReinterpretCast<uint16_t>();
    const auto offsets = tables[2 * tableStride].template ReinterpretCast<uint32_t>();

    const auto maskedG = lhs;
    const auto maskedP = rhs;
    const auto sum = lhs[scratchStride];
    const auto tmp = rhs[scratchStride];
    const auto outgoing = lhs[2 * scratchStride];
    const auto previous = rhs[2 * scratchStride];
    const auto g = maskedG.template ReinterpretCast<uint16_t>();
    const auto p = maskedP.template ReinterpretCast<uint16_t>();
    const auto s = sum.template ReinterpretCast<uint16_t>();
    const auto t = tmp.template ReinterpretCast<uint16_t>();
    const auto rawG = generate.template ReinterpretCast<uint16_t>();
    const auto rawP = propagate.template ReinterpretCast<uint16_t>();

    // The compares produce raw masks and still read lhs before its scratch can be reused.
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::And(g, rawG, keep, halfCount);
    AscendC::And(p, rawP, keep, halfCount);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Or(t, g, p, halfCount);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(sum, tmp, maskedG, count);
    AscendC::PipeBarrier<PIPE_V>();

    // Every lane contains a row reset. Its outgoing carry is independent of its predecessor.
    // With S = (G | P) + G, bit 31 of G | (P & ~S) is that outgoing carry.
    AscendC::Not(t, s, halfCount);
    AscendC::Duplicate(outgoing, 0, kBlockWords);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::And(t, t, p, halfCount);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Or(t, t, g, halfCount);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::ShiftRight(outgoing[kBlockWords], tmp, 31, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Gather(previous, outgoing, offsets, 0, count);
    AscendC::PipeBarrier<PIPE_V>();
    // Arithmetic shift produces a 0 or -1, so subtracting adds the incoming carry.
    AscendC::Sub(sum, sum, previous, count);
    AscendC::PipeBarrier<PIPE_V>();

    // OR minus AND implements XOR in each 32-bit packed lane.
    AscendC::Or(t, s, p, halfCount);
    AscendC::And(g, s, p, halfCount);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(maskedG, tmp, maskedG, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::And(t, rawP, g, halfCount);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Or(rawG, rawG, t, halfCount);
    AscendC::Or(rawP, g, g, halfCount);
    AscendC::PipeBarrier<PIPE_V>();
}

// On C220 the mask tensor address can be preloaded into a UB block. Reusing
// it avoids rebuilding the address with a scalar store before every select.
constexpr uint32_t kSelectWord = (bigint_fixed::kMaskSpaceBytes - 96) / sizeof(uint32_t);

__aicore__ inline AscendC::LocalTensor<uint32_t> SelectAddress(const AscendC::LocalTensor<uint64_t> &mask)
{
    return mask.template ReinterpretCast<uint32_t>()[kSelectWord];
}

__aicore__ inline void SelectFixed(const AscendC::LocalTensor<int32_t> &dst,
                                   const AscendC::LocalTensor<uint32_t> &address,
                                   const AscendC::LocalTensor<uint8_t> &bits,
                                   const AscendC::LocalTensor<int32_t> &whenTrue,
                                   const AscendC::LocalTensor<int32_t> &whenFalse,
                                   uint8_t repeats, const AscendC::BinaryRepeatParams &params)
{
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201 && (!defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG == 0)
    AscendC::SetCmpMask(address);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Select<float, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE>(
        dst.template ReinterpretCast<float>(), whenTrue.template ReinterpretCast<float>(),
        whenFalse.template ReinterpretCast<float>(), repeats, params);
#else
    AscendC::Select(dst.template ReinterpretCast<float>(), bits, whenTrue.template ReinterpretCast<float>(),
                    whenFalse.template ReinterpretCast<float>(), AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE,
                    uint64_t{64}, repeats, params);
    AscendC::ResetMask();
#endif
}

// Addition interleaves the limbs only at selection time. Subtraction
// already has the raw difference in the strided destination blocks.
template <uint32_t kWords, bool kSubtract>
__aicore__ inline void PackBlocks(const AscendC::LocalTensor<int32_t> &work,
                                  const AscendC::LocalTensor<int32_t> &withCarry,
                                  const AscendC::LocalTensor<int32_t> &withoutCarry,
                                  const AscendC::LocalTensor<int32_t> &highIfSet,
                                  const AscendC::LocalTensor<int32_t> &highIfClear,
                                  const AscendC::LocalTensor<uint64_t> &propagate,
                                  const AscendC::LocalTensor<uint64_t> &generate,
                                  const AscendC::LocalTensor<int32_t> &output,
                                  uint32_t count, uint32_t capacity)
{
    static_assert(kWords == 4 || kWords == 8 || kWords == 16, "unsupported packing width");
    constexpr uint8_t step = kWords == 4 ? 3 : 2;
    const uint8_t repeats = count / kMaskLanes;
    const auto pattern = work[step * capacity].template ReinterpretCast<uint32_t>();
    constexpr uint8_t off = kSubtract ? step : 1;
    SelectFixed(work, SelectAddress(propagate), propagate.template ReinterpretCast<uint8_t>(),
                withCarry, withoutCarry, repeats, {step, 1, off, 8 * step, 8, 8 * off});
    SelectFixed(work[8 * (step - 1)], SelectAddress(generate), generate.template ReinterpretCast<uint8_t>(),
                highIfSet, highIfClear, repeats, {step, 0, 0, 8 * step, 0, 0});
    AscendC::PipeBarrier<PIPE_V>();
    if constexpr (kWords == 4) {
        // Two rows share an eight-word block. Put the first extension
        // and the second row's four limbs into the intervening block.
        AscendC::SetCmpMask(generate.template ReinterpretCast<uint32_t>()[bigint_fixed::kMaskSpaceBytes / 4 - 8]);
        AscendC::Select<float, AscendC::SELMODE::VSEL_CMPMASK_SPR>(
            work[8].template ReinterpretCast<float>(), work.template ReinterpretCast<float>(),
            work[16].template ReinterpretCast<float>(), repeats, {3, 3, 3, 24, 24, 24});
        AscendC::PipeBarrier<PIPE_V>();
        Pack192(output, work, pattern, repeats);
    } else {
        PackMasked(output, work, pattern, {1, static_cast<uint16_t>(count / 32), 8, 0});
    }
}

template <bool kSubtract>
class VectorTile {
public:
    __aicore__ inline void Init(AscendC::TPipe &pipe, uint32_t tileRows, uint32_t words)
    {
        inputCapacity_ = words == 1 ? tileRows : RoundUpMask(tileRows * words);
        const uint32_t outputCapacity = tileRows * (words + 1);
        pipe.InitBuffer(limbs_, 2 * inputCapacity_ * sizeof(int32_t));
        pipe.InitBuffer(offsets_, outputCapacity * sizeof(uint32_t));
        if (words > 1) {
            const uint32_t maskBytes = (inputCapacity_ + 255) / 256 * 32;
            pipe.InitBuffer(generate_, maskBytes);
            pipe.InitBuffer(propagate_, maskBytes);
        }

        // Seed enough rows to align each vector-written part of the offset table.
        const uint32_t outWords = words + 1;
        const uint32_t seedRows = words == 1 ? kBlockWords : kBlockWords >> __builtin_ctz(outWords | kBlockWords);
        auto offsets = offsets_.Get<int32_t>();
        if (words == 1) {
            auto pairs = offsets_.Get<uint64_t>();
            uint64_t pair = static_cast<uint64_t>(inputCapacity_ * sizeof(int32_t)) << 32;
            constexpr uint64_t step = ((uint64_t{1} << 32) | 1) * sizeof(int32_t);
            for (uint32_t row = 0; row < seedRows; ++row) {
                pairs.SetValue(row, pair);
                pair += step;
            }
        } else {
            uint32_t index = 0;
            uint32_t byteOffset = 0;
            for (uint32_t row = 0; row < seedRows; ++row) {
                for (uint32_t word = 0; word < words; ++word) {
                    offsets.SetValue(index++, byteOffset);
                    byteOffset += sizeof(int32_t);
                }
                offsets.SetValue(index++, byteOffset + (inputCapacity_ - 1) * sizeof(int32_t));
            }
        }
        Sync<AscendC::HardEvent::S_V>(pipe);
        for (uint32_t filled = seedRows; filled < tileRows; filled *= 2) {
            const uint32_t remaining = tileRows - filled;
            const uint32_t rows = filled < remaining ? filled : remaining;
            const int32_t byteOffset = filled * words * sizeof(int32_t);
            AscendC::Adds(offsets[filled * outWords], offsets, byteOffset, rows * outWords);
            AscendC::PipeBarrier<PIPE_V>();
        }
    }

    template <bool kSIMD = false, bool kGatherLanes = false>
    __aicore__ inline void Compute(AscendC::TPipe &pipe, const AscendC::LocalTensor<uint32_t> &a,
                                    const AscendC::LocalTensor<uint32_t> &b,
                                    const AscendC::LocalTensor<uint32_t> &result,
                                    uint32_t rows, uint32_t words, int32_t outputRelease = -1,
                                    const AscendC::LocalTensor<int32_t> *carryTables = nullptr,
                                    uint32_t tableStride = 0)
    {
        auto lhs = a.template ReinterpretCast<int32_t>();
        auto rhs = b.template ReinterpretCast<int32_t>();
        auto output = result.template ReinterpretCast<int32_t>();
        auto limbs = limbs_.Get<int32_t>();
        auto high = limbs[inputCapacity_];
        auto offsets = offsets_.Get<uint32_t>();
        const uint32_t inputCount = rows * words;
        const uint32_t outputCount = rows * (words + 1);
        const uint32_t paddedCount = RoundUpMask(inputCount);
        if (words > 1 && paddedCount != inputCount) {
            AscendC::Duplicate(limbs[paddedCount - kMaskLanes], 0, kMaskLanes);
            AscendC::PipeBarrier<PIPE_V>();
        }

        if constexpr (kSubtract) {
            AscendC::Sub(limbs, lhs, rhs, inputCount);
        } else {
            AscendC::Add(limbs, lhs, rhs, inputCount);
        }
        if (words == 1) {
            auto left = lhs.template ReinterpretCast<uint16_t>();
            auto right = rhs.template ReinterpretCast<uint16_t>();
            auto lowBits = limbs.template ReinterpretCast<uint16_t>();
            auto highBits = high.template ReinterpretCast<uint16_t>();
            if (outputRelease >= 0) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(outputRelease);
            }
            auto common = output.template ReinterpretCast<uint16_t>();
            if constexpr (kSubtract) {
                auto inverted = output[inputCapacity_].template ReinterpretCast<uint16_t>();
                AscendC::Not(inverted, right, inputCount * 2);
                AscendC::PipeBarrier<PIPE_V>();
                right = inverted;
            }
            // The widened sign is the majority of the two operand and low-result signs.
            AscendC::And(common, left, right, inputCount * 2);
            AscendC::Or(highBits, left, right, inputCount * 2);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::And(highBits, highBits, lowBits, inputCount * 2);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Or(highBits, highBits, common, inputCount * 2);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::ShiftRight(high, high, 31, inputCount);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Gather(output, limbs, offsets, 0, outputCount);
            return;
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ShiftRight(high, lhs, 31, inputCount);
        AscendC::ShiftRight(rhs, rhs, 31, inputCount);
        AscendC::PipeBarrier<PIPE_V>();
        if constexpr (kSubtract) {
            AscendC::Sub(high, high, rhs, inputCount);
        } else {
            AscendC::Add(high, high, rhs, inputCount);
        }
        AscendC::ShiftRight(lhs, limbs, 31, paddedCount);
        AscendC::PipeBarrier<PIPE_V>();

        // Work on the packed input layout until the last operation gathers the output.
        if constexpr (kSubtract) {
            AscendC::Sub(lhs, high, lhs, inputCount);
        } else {
            AscendC::Sub(lhs, lhs, high, inputCount);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mins(lhs, lhs, int32_t{1}, inputCount);
        AscendC::PipeBarrier<PIPE_V>();

        auto generate = generate_.Get<uint64_t>();
        auto propagate = propagate_.Get<uint64_t>();
        AscendC::Compares(generate.template ReinterpretCast<uint8_t>(), lhs, 1,
                          AscendC::CMPMODE::EQ, paddedCount);
        AscendC::Compares(propagate.template ReinterpretCast<uint8_t>(), limbs, kSubtract ? 0 : -1,
                          AscendC::CMPMODE::EQ, paddedCount);
        const bool usePackedSIMD = kSIMD && paddedCount >= 1024 && words <= 32 &&
                                   (kGatherLanes || (words & (words - 1)) == 0);
        if (usePackedSIMD) {
            if constexpr (kGatherLanes) {
                ResolveCarriesGather(generate, propagate, lhs, rhs, *carryTables, tableStride, paddedCount);
            } else {
                ResolveCarriesAligned32(generate, propagate, lhs, rhs, paddedCount, words);
            }
        } else {
            Sync<AscendC::HardEvent::V_S>(pipe);
            ResolveCarries<true>(generate, propagate, paddedCount / kMaskLanes, words, words - 1);
            Sync<AscendC::HardEvent::S_V>(pipe);
        }

        AscendC::Adds(rhs, limbs, kSubtract ? -1 : 1, paddedCount);
        AscendC::Adds(lhs, high, kSubtract ? -1 : 1, inputCount);
        AscendC::PipeBarrier<PIPE_V>();
        // Select moves the chosen word bits without floating-point arithmetic.
        AscendC::Select(limbs.template ReinterpretCast<float>(), propagate.template ReinterpretCast<uint8_t>(),
                        rhs.template ReinterpretCast<float>(), limbs.template ReinterpretCast<float>(),
                        AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, paddedCount);
        AscendC::Select(high.template ReinterpretCast<float>(), generate.template ReinterpretCast<uint8_t>(),
                        lhs.template ReinterpretCast<float>(), high.template ReinterpretCast<float>(),
                        AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, inputCount);
        AscendC::PipeBarrier<PIPE_V>();
        if (outputRelease >= 0) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(outputRelease);
        }
        AscendC::Gather(output, limbs, offsets, 0, outputCount);
    }

private:
    uint32_t inputCapacity_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> limbs_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> offsets_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> generate_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> propagate_;
};

__aicore__ inline void ResolveWideVectorCarries(AscendC::TPipe *pipe,
                                                 const AscendC::LocalTensor<uint64_t> &generate,
                                                 const AscendC::LocalTensor<uint64_t> &propagate,
                                                 const AscendC::LocalTensor<int32_t> &scratch,
                                                 uint32_t maxLanes, uint32_t count)
{
    const uint32_t lanes = count / 32;
    const uint32_t alignedLanes = RoundUpMask(lanes);
    const uint32_t halfLanes = lanes * 2;
    const uint32_t secondLevelWords = (maxLanes + 255) / 256 * kBlockWords;
    const auto p = propagate.template ReinterpretCast<int32_t>();
    const auto base = scratch;
    const auto temp = scratch[maxLanes];
    const auto both = scratch[2 * maxLanes];
    const auto incoming = scratch[3 * maxLanes];
    const auto groupG = scratch[4 * maxLanes].template ReinterpretCast<uint64_t>();
    const auto groupP = scratch[4 * maxLanes + secondLevelWords].template ReinterpretCast<uint64_t>();
    const auto gBits = generate.template ReinterpretCast<uint16_t>();
    const auto pBits = p.template ReinterpretCast<uint16_t>();
    const auto baseBits = base.template ReinterpretCast<uint16_t>();
    const auto tempBits = temp.template ReinterpretCast<uint16_t>();
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Compares(groupP.template ReinterpretCast<uint8_t>(), p, -1, AscendC::CMPMODE::EQ, alignedLanes);
    AscendC::Or(tempBits, gBits, pBits, halfLanes);
    if (alignedLanes != lanes) {
        AscendC::Duplicate(incoming[alignedLanes - kMaskLanes], 0, kMaskLanes);
    }
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(base, temp, generate.template ReinterpretCast<int32_t>(), lanes);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Not(tempBits, baseBits, halfLanes);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::And(tempBits, pBits, tempBits, halfLanes);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Or(tempBits, gBits, tempBits, halfLanes);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::ShiftRight(incoming.template ReinterpretCast<uint32_t>(),
                        temp.template ReinterpretCast<uint32_t>(), 31u, lanes);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Compares(groupG.template ReinterpretCast<uint8_t>(), incoming, 1,
                      AscendC::CMPMODE::EQ, alignedLanes);
    Sync<AscendC::HardEvent::V_S>(*pipe);

    // This second scan advances over 64 groups of 32 limbs at a time.
    uint64_t carry = 0;
    for (uint32_t i = 0; i < alignedLanes / kMaskLanes; ++i) {
        const uint64_t g = groupG.GetValue(i);
        const uint64_t pGroup = groupP.GetValue(i);
        const uint64_t carryIn = ((g | pGroup) + g + carry) ^ pGroup;
        carry = (g | (pGroup & carryIn)) >> 63;
        groupP.SetValue(i, carryIn);
    }
    Sync<AscendC::HardEvent::S_V>(*pipe);
    AscendC::Duplicate(temp, 0, alignedLanes);
    AscendC::Duplicate(both, 1, alignedLanes);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Select(incoming.template ReinterpretCast<float>(), groupP.template ReinterpretCast<uint8_t>(),
                    both.template ReinterpretCast<float>(), temp.template ReinterpretCast<float>(),
                    AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, alignedLanes);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(base, base, incoming, lanes);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Or(tempBits, baseBits, pBits, halfLanes);
    AscendC::And(both.template ReinterpretCast<uint16_t>(), baseBits, pBits, halfLanes);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(propagate.template ReinterpretCast<int32_t>(), temp, both, lanes);
    AscendC::PipeBarrier<PIPE_V>();
}

__aicore__ inline void CopyPaddedOperand(const AscendC::LocalTensor<uint32_t> &local,
                                         const AscendC::GlobalTensor<uint32_t> &global,
                                         uint32_t row, uint32_t rows, uint32_t words, uint32_t filler = 0)
{
    const uint32_t offset = row * words;
    const AscendC::DataCopyParams regular{static_cast<uint16_t>(rows),
        static_cast<uint16_t>(words / kBlockWords), 0, 1};
    const AscendC::DataCopyExtParams top{static_cast<uint16_t>(rows), sizeof(uint32_t),
        static_cast<uint32_t>((words - 1) * sizeof(uint32_t)), words / kBlockWords, 0};
    const AscendC::DataCopyPadExtParams<uint32_t> pad{true, 0, kBlockWords - 1, filler};
    AscendC::DataCopy(local, global[offset], regular);
    AscendC::DataCopyPad(local[words], global[offset + words - 1], top, pad);
}

template <bool kSubtract, bool kPrefetch, bool kDoubleOutput = false>
__aicore__ inline void RunPadded(const AscendC::GlobalTensor<uint32_t> &aGlobal,
                                const AscendC::GlobalTensor<uint32_t> &bGlobal,
                                const AscendC::GlobalTensor<uint32_t> &resultGlobal,
                                uint32_t firstRow, uint32_t endRow, uint32_t tileRows, uint32_t words)
{
    // Per row, one extra DMA block holds the sign-extended limb and padding.
    const uint32_t strideWords = words + kBlockWords;
    const uint32_t capacity = RoundUpMask(tileRows * strideWords);
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECIN> aBuffer;
    AscendC::TBuf<AscendC::TPosition::VECIN> bBuffer;
    AscendC::TBuf<AscendC::TPosition::VECOUT> resultBuffer;
    AscendC::TBuf<AscendC::TPosition::VECCALC> generateBuffer;
    AscendC::TBuf<AscendC::TPosition::VECCALC> propagateBuffer;
    pipe.InitBuffer(aBuffer, capacity * sizeof(int32_t));
    pipe.InitBuffer(bBuffer, capacity * sizeof(int32_t));
    const uint32_t outputSlots = kDoubleOutput ? 2 : 1;
    pipe.InitBuffer(resultBuffer, outputSlots * capacity * sizeof(int32_t));
    const uint32_t maskBytes = (capacity + 255) / 256 * 32;
    const uint32_t maxWideLanes = RoundUpMask(capacity / 32);
    pipe.InitBuffer(generateBuffer, maskBytes);
    pipe.InitBuffer(propagateBuffer, kPrefetch ? maxWideLanes * sizeof(uint32_t) : maskBytes);
    auto aLocal = aBuffer.Get<uint32_t>();
    auto bLocal = bBuffer.Get<uint32_t>();
    auto resultStorage = resultBuffer.Get<uint32_t>();
    auto lhs = aLocal.template ReinterpretCast<int32_t>();
    auto generate = generateBuffer.Get<uint64_t>();
    auto propagate = propagateBuffer.Get<uint64_t>();
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201 && (!defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG == 0)
    const uint64_t savedCtrl = asc_get_ctrl();
    asc_set_ctrl(savedCtrl & ~(uint64_t{1} << 53));
#endif
    int32_t leftReusable = 0;
    int32_t rightReusable = 0;
    uint32_t outputSlot = 0;
    int32_t resultReusable[2]{0, 0};
    if constexpr (kDoubleOutput) {
        resultReusable[0] = pipe.AllocEventID<AscendC::HardEvent::MTE3_V>();
        resultReusable[1] = pipe.AllocEventID<AscendC::HardEvent::MTE3_V>();
    }
    if constexpr (kPrefetch) {
        leftReusable = pipe.AllocEventID<AscendC::HardEvent::V_MTE2>();
        rightReusable = pipe.AllocEventID<AscendC::HardEvent::V_MTE2>();
        CopyPaddedOperand(aLocal, aGlobal, firstRow, tileRows, words, kSubtract ? 1u : 0u);
        CopyPaddedOperand(bLocal, bGlobal, firstRow, tileRows, words);
    }
    for (uint32_t row = firstRow; row < endRow; row += tileRows) {
        const uint32_t remaining = endRow - row;
        const uint32_t rows = remaining < tileRows ? remaining : tileRows;
        const uint32_t rowsWords = rows * strideWords;
        const uint32_t count = RoundUpMask(rowsWords);
        const uint32_t nextRow = row + rows;
        const uint32_t nextRemaining = endRow - nextRow;
        const uint32_t nextRows = nextRemaining < tileRows ? nextRemaining : tileRows;
        auto rhs = bLocal.template ReinterpretCast<int32_t>();
        if constexpr (!kPrefetch) {
            const uint32_t offset = row * words;
            const AscendC::DataCopyParams regular{static_cast<uint16_t>(rows),
                static_cast<uint16_t>(words / kBlockWords), 0, 1};
            const AscendC::DataCopyExtParams top{static_cast<uint16_t>(rows), sizeof(uint32_t),
                static_cast<uint32_t>((words - 1) * sizeof(uint32_t)), words / kBlockWords, 0};
            const AscendC::DataCopyPadExtParams<uint32_t> pad{true, 0, kBlockWords - 1, 0};
            AscendC::DataCopy(aLocal, aGlobal[offset], regular);
            AscendC::DataCopy(bLocal, bGlobal[offset], regular);
            AscendC::DataCopyPad(aLocal[words], aGlobal[offset + words - 1], top, pad);
            AscendC::DataCopyPad(bLocal[words], bGlobal[offset + words - 1], top, pad);
        }
        Sync<AscendC::HardEvent::MTE2_V>(pipe);
        if (count != rowsWords) {
            AscendC::Duplicate(lhs[rowsWords], 0, count - rowsWords);
            AscendC::Duplicate(rhs[rowsWords], 0, count - rowsWords);
        }
        if constexpr (kDoubleOutput) {
            if (row - firstRow >= 2 * tileRows) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(resultReusable[outputSlot]);
            }
        }
        const auto resultLocal = resultStorage[outputSlot * capacity];
        uint64_t topMask[2]{1, 0};
        const uint8_t repeatStride = strideWords / kBlockWords;
        const AscendC::UnaryRepeatParams topStride{1, 1, repeatStride, repeatStride};
        constexpr uint32_t maxRepeat = 255;
        for (uint32_t first = 0; first < rows; first += maxRepeat) {
            const uint32_t rem = rows - first;
            const uint8_t repeat = rem < maxRepeat ? rem : maxRepeat;
            const uint32_t topStart = first * strideWords + words;
            AscendC::ShiftRight(lhs[topStart], lhs[topStart], 31, topMask, repeat, topStride);
            AscendC::ShiftRight(rhs[topStart], rhs[topStart], 31, topMask, repeat, topStride);
        }
        AscendC::PipeBarrier<PIPE_V>();
        auto output = resultLocal.template ReinterpretCast<int32_t>();
        if constexpr (kSubtract) {
            AscendC::Sub(output, lhs, rhs, count);
        } else {
            AscendC::Add(output, lhs, rhs, count);
        }
        AscendC::PipeBarrier<PIPE_V>();
        if constexpr (kPrefetch) {
            // Bias both words by 2^31 so signed min/max use unsigned limb order.
            AscendC::Adds(lhs, lhs, INT32_MIN, count);
            AscendC::Adds(rhs, output, INT32_MIN, count);
            AscendC::PipeBarrier<PIPE_V>();
            if constexpr (kSubtract) {
                AscendC::Min(lhs, lhs, rhs, count);
            } else {
                AscendC::Max(lhs, lhs, rhs, count);
            }
            const uint32_t maskLanes = count / 32;
            const uint32_t alignedMaskLanes = RoundUpMask(maskLanes);
            if (alignedMaskLanes != maskLanes) {
                AscendC::Duplicate(propagate.template ReinterpretCast<int32_t>()[alignedMaskLanes - kMaskLanes],
                                   0, kMaskLanes);
            }
            AscendC::PipeBarrier<PIPE_V>();
            // Equal means no carry (sum >= lhs) or no borrow (difference <= lhs).
            AscendC::Compare(generate.template ReinterpretCast<uint8_t>(), lhs, rhs, AscendC::CMPMODE::EQ, count);
        } else {
            AscendC::ShiftRight(lhs, lhs, 31, count);
            AscendC::ShiftRight(rhs, rhs, 31, count);
            AscendC::PipeBarrier<PIPE_V>();
            if constexpr (kSubtract) {
                AscendC::Sub(lhs, lhs, rhs, count);
            } else {
                AscendC::Add(lhs, lhs, rhs, count);
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::ShiftRight(rhs, output, 31, count);
            AscendC::PipeBarrier<PIPE_V>();
            if constexpr (kSubtract) {
                AscendC::Sub(lhs, lhs, rhs, count);
            } else {
                AscendC::Sub(lhs, rhs, lhs, count);
            }
            AscendC::PipeBarrier<PIPE_V>();
            // The difference of the sign words is in [-1, 2]. A positive value
            // generates a carry or borrow, so only clamp the upper bound before EQ.
            AscendC::Mins(lhs, lhs, int32_t{1}, count);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Compares(generate.template ReinterpretCast<uint8_t>(), lhs, 1, AscendC::CMPMODE::EQ, count);
        }
        // The first padding word stops propagation into the next row.
        AscendC::Compares(propagate.template ReinterpretCast<uint8_t>(), output, kSubtract ? 0 : -1,
                          AscendC::CMPMODE::EQ, count);
        if constexpr (kPrefetch) {
            AscendC::PipeBarrier<PIPE_V>();
            const auto generateBits = generate.template ReinterpretCast<uint16_t>();
            AscendC::Not(generateBits, generateBits, count / 16);
            if (nextRows != 0) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(leftReusable);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(leftReusable);
                CopyPaddedOperand(aLocal, aGlobal, nextRow, nextRows, words, kSubtract ? 1u : 0u);
            }
        }
        if constexpr (kPrefetch) {
            ResolveWideVectorCarries(&pipe, generate, propagate, rhs, maxWideLanes, count);
        } else {
            Sync<AscendC::HardEvent::V_S>(pipe);
            ResolveCarries<false>(generate, propagate, count / kMaskLanes, strideWords, words);
            Sync<AscendC::HardEvent::S_V>(pipe);
        }
        const auto &correction = kPrefetch ? rhs : lhs;
        AscendC::Adds(correction, output, kSubtract ? -1 : 1, count);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Select(output.template ReinterpretCast<float>(), propagate.template ReinterpretCast<uint8_t>(),
                        correction.template ReinterpretCast<float>(), output.template ReinterpretCast<float>(),
                        AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, count);
        Sync<AscendC::HardEvent::V_MTE3>(pipe);
        const AscendC::DataCopyExtParams copy{static_cast<uint16_t>(rows),
            static_cast<uint32_t>((words + 1) * sizeof(uint32_t)), 0, 0, 0};
        AscendC::DataCopyPad(resultGlobal[row * (words + 1)], resultLocal, copy);
        if constexpr (kDoubleOutput) {
            if (nextRows < nextRemaining) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(resultReusable[outputSlot]);
            }
            outputSlot ^= 1;
        }
        if constexpr (kPrefetch) {
            if (nextRows != 0) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(rightReusable);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(rightReusable);
                CopyPaddedOperand(bLocal, bGlobal, nextRow, nextRows, words);
                if constexpr (!kDoubleOutput) {
                    Sync<AscendC::HardEvent::MTE3_V>(pipe);
                }
                continue;
            }
        }
        Sync<AscendC::HardEvent::MTE3_S>(pipe);
    }
    if constexpr (kDoubleOutput) {
        pipe.ReleaseEventID<AscendC::HardEvent::MTE3_V>(resultReusable[0]);
        pipe.ReleaseEventID<AscendC::HardEvent::MTE3_V>(resultReusable[1]);
    }
    if constexpr (kPrefetch) {
        pipe.ReleaseEventID<AscendC::HardEvent::V_MTE2>(leftReusable);
        pipe.ReleaseEventID<AscendC::HardEvent::V_MTE2>(rightReusable);
    }
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201 && (!defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG == 0)
    asc_set_ctrl(savedCtrl);
#endif
}

template <bool kSubtract>
__aicore__ __attribute__((noinline)) void RunPaddedPipeline(
    const AscendC::GlobalTensor<uint32_t> &a, const AscendC::GlobalTensor<uint32_t> &b,
    const AscendC::GlobalTensor<uint32_t> &result, uint32_t firstRow, uint32_t endRow,
    uint32_t tileRows, uint32_t words)
{
    const uint32_t capacity = RoundUpMask(tileRows * (words + kBlockWords));
    const uint32_t maskBytes = (capacity + 255) / 256 * 32;
    const uint32_t propagateBytes = RoundUpMask(capacity / 32) * sizeof(uint32_t);
    if (4 * capacity * sizeof(uint32_t) + maskBytes + propagateBytes <= 192 * 1024) {
        RunPadded<kSubtract, true, true>(a, b, result, firstRow, endRow, tileRows, words);
    } else {
        RunPadded<kSubtract, true>(a, b, result, firstRow, endRow, tileRows, words);
    }
}

using CompactInputQueue = AscendC::TQue<AscendC::QuePosition::VECIN, 2>;

__aicore__ inline void EnqueueCompactInput(CompactInputQueue &queue,
                                           const AscendC::GlobalTensor<uint32_t> &a,
                                           const AscendC::GlobalTensor<uint32_t> &b,
                                           uint32_t capacity, uint32_t offset,
                                           uint32_t count, bool aligned)
{
    auto input = queue.AllocTensor<uint32_t>();
    if (aligned && count % kBlockWords == 0) {
        AscendC::DataCopy(input, a[offset], count);
        AscendC::DataCopy(input[capacity], b[offset], count);
    } else {
        const AscendC::DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(uint32_t)), 0, 0, 0};
        const AscendC::DataCopyPadExtParams<uint32_t> padding{false, 0, 0, 0};
        AscendC::DataCopyPad(input, a[offset], copy, padding);
        AscendC::DataCopyPad(input[capacity], b[offset], copy, padding);
    }
    queue.EnQue(input);
}

template <bool kSubtract, bool kGatherLanes = false>
__aicore__ inline void RunCompactPipeline(const AscendC::GlobalTensor<uint32_t> &a,
                                         const AscendC::GlobalTensor<uint32_t> &b,
                                         const AscendC::GlobalTensor<uint32_t> &result,
                                         uint32_t startRow, uint32_t endRow, uint32_t tileRows,
                                         uint32_t words, bool alignedInput)
{
    const uint32_t inputCapacity = RoundUpMask(tileRows * words);
    const uint32_t outWords = words + 1;
    AscendC::TPipe pipe;
    CompactInputQueue inputs;
    AscendC::TBuf<AscendC::TPosition::VECOUT> resultBuffer;
    pipe.InitBuffer(inputs, 2, 2 * inputCapacity * sizeof(uint32_t));
    pipe.InitBuffer(resultBuffer, tileRows * outWords * sizeof(uint32_t));
    auto output = resultBuffer.Get<uint32_t>();
    const auto outputRelease = pipe.AllocEventID<AscendC::HardEvent::MTE3_V>();

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201 && (!defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG == 0)
    const uint64_t savedCtrl = asc_get_ctrl();
    asc_set_ctrl(savedCtrl & ~(uint64_t{1} << 53));
#endif
    EnqueueCompactInput(inputs, a, b, inputCapacity, startRow * words, tileRows * words, alignedInput);
    VectorTile<kSubtract> vectorTile;
    vectorTile.Init(pipe, tileRows, words);
    AscendC::TBuf<AscendC::TPosition::VECCALC> carryTableBuffer;
    AscendC::LocalTensor<int32_t> tables;
    uint32_t tableStride = 0;
    if constexpr (kGatherLanes) {
        tableStride = CarryTableStride(inputCapacity);
        pipe.InitBuffer(carryTableBuffer, 3 * tableStride * sizeof(int32_t));
        tables = carryTableBuffer.Get<int32_t>();
        InitPackedCarryTables(pipe, tables, inputCapacity / 32, tableStride, words);
    }

    uint32_t rows = tileRows;
    for (uint32_t row = startRow; row < endRow;) {
        const uint32_t nextRow = row + rows;
        const bool hasNext = nextRow < endRow;
        uint32_t nextRows = 0;
        if (hasNext) {
            const uint32_t remaining = endRow - nextRow;
            nextRows = remaining < tileRows ? remaining : tileRows;
            EnqueueCompactInput(inputs, a, b, inputCapacity, nextRow * words, nextRows * words, alignedInput);
        }

        auto input = inputs.DeQue<uint32_t>();
        if constexpr (kGatherLanes) {
            vectorTile.template Compute<true, true>(pipe, input, input[inputCapacity], output, rows, words,
                                                    row == startRow ? -1 : outputRelease, &tables, tableStride);
        } else {
            vectorTile.template Compute<true>(pipe, input, input[inputCapacity], output, rows, words,
                                              row == startRow ? -1 : outputRelease);
        }
        AscendC::PipeBarrier<PIPE_V>();
        inputs.FreeTensor(input);
        Sync<AscendC::HardEvent::V_MTE3>(pipe);

        const uint32_t outputCount = rows * outWords;
        if (outputCount % kBlockWords == 0) {
            AscendC::DataCopy(result[row * outWords], output, outputCount);
        } else {
            const AscendC::DataCopyExtParams copy{1, static_cast<uint32_t>(outputCount * sizeof(uint32_t)), 0, 0, 0};
            AscendC::DataCopyPad(result[row * outWords], output, copy);
        }
        if (hasNext) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(outputRelease);
        }
        row = nextRow;
        rows = nextRows;
    }
    Sync<AscendC::HardEvent::MTE3_S>(pipe);
    pipe.ReleaseEventID<AscendC::HardEvent::MTE3_V>(outputRelease);
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201 && (!defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG == 0)
    asc_set_ctrl(savedCtrl);
#endif
}

__aicore__ inline void RunTinyWordAdd(GM_ADDR a, GM_ADDR b, GM_ADDR result, uint32_t rows)
{
    AscendC::SetAtomicNone();
    AscendC::GlobalTensor<int32_t> aGlobal, bGlobal;
    AscendC::GlobalTensor<uint64_t> resultGlobal;
    aGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(a), rows);
    bGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(b), rows);
    resultGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t *>(result), rows);
    const AscendC::LocalTensor<uint64_t> output(AscendC::TPosition::VECOUT, 0, 4);
    // At most four words per operand. Issue both sets of scalar reads
    // before using the vector core's DMA for the exact-length output.
    int64_t sums[4];
#pragma unroll
    for (uint32_t row = 0; row < 4; ++row) {
        if (row < rows) {
            sums[row] = static_cast<int64_t>(aGlobal.GetValue(row)) + bGlobal.GetValue(row);
        }
    }
#pragma unroll
    for (uint32_t row = 0; row < 4; ++row) {
        if (row < rows) {
            output.SetValue(row, static_cast<uint64_t>(sums[row]));
        }
    }
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    const AscendC::DataCopyExtParams copyOut{1, rows * 8, 0, 0, 0};
    AscendC::DataCopyPad(resultGlobal, output, copyOut);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
}

template <uint32_t kCapacity, bool kWholeRepeats = false>
__aicore__ inline void RunSingleWordAdd(
    const AscendC::GlobalTensor<uint32_t> &a, const AscendC::GlobalTensor<uint32_t> &b,
    const AscendC::GlobalTensor<uint32_t> &result, uint32_t firstRow, uint32_t rows)
{
    constexpr uint32_t gap = kWholeRepeats ? bigint_fixed::kBankPaddingBytes / sizeof(uint32_t) : kBlockWords;
    constexpr uint32_t operandStride = kCapacity + gap;
    constexpr uint32_t wordBytes = sizeof(uint32_t);
    constexpr uint32_t bAddr = operandStride * wordBytes;
    constexpr uint32_t outAddr = (operandStride + kCapacity) * wordBytes;
    constexpr uint32_t workAddr = outAddr + 2 * kCapacity * wordBytes;
    AscendC::InitSocState();
    const AscendC::LocalTensor<uint32_t> aLocal(AscendC::TPosition::VECIN, 0, kCapacity);
    const AscendC::LocalTensor<uint32_t> bLocal(AscendC::TPosition::VECIN, bAddr, kCapacity);
    const AscendC::LocalTensor<uint32_t> output(AscendC::TPosition::VECOUT, outAddr, 2 * kCapacity);
    const AscendC::LocalTensor<int32_t> low(AscendC::TPosition::VECCALC, workAddr, operandStride + 3 * kCapacity);
    const auto high = low[operandStride];
    const auto signs = low[operandStride + kCapacity];

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201 && (!defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG == 0)
    const uint64_t savedCtrl = asc_get_ctrl();
    asc_set_ctrl(savedCtrl & ~(uint64_t{1} << 53));
#endif
    // Overlap the first half with reads for the second half, then
    // compute that half while the first output is in flight.
    constexpr uint32_t parts = kWholeRepeats && kCapacity >= 2048 ? 2 : 1;
    const uint32_t partRows = rows / parts;
    AscendC::DataCopy(aLocal, a[firstRow], partRows);
    AscendC::DataCopy(bLocal, b[firstRow], partRows);
    if constexpr (parts == 2) {
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::DataCopy(aLocal[partRows], a[firstRow + partRows], partRows);
        AscendC::DataCopy(bLocal[partRows], b[firstRow + partRows], partRows);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
    }
    if constexpr (kWholeRepeats) {
        // Prepare the alternating selector in the gap while MTE2 fetches the operands.
        const AscendC::LocalTensor<uint32_t> alternate(AscendC::TPosition::VECCALC, kCapacity * wordBytes, 8);
        AscendC::Duplicate(alternate, 0xaaaaaaaau, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetCmpMask(alternate);
        AscendC::ResetMask();
    }

    if constexpr (parts == 1) {
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    }
#pragma unroll
    for (uint32_t part = 0; part < parts; ++part) {
        const uint32_t offset = part * partRows;
        const auto out = output[2 * offset];
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(part == 0 ? EVENT_ID0 : EVENT_ID1);
        const auto lhs = aLocal[offset].template ReinterpretCast<int32_t>();
        const auto rhs = bLocal[offset].template ReinterpretCast<int32_t>();
        const auto leftBits = aLocal[offset].template ReinterpretCast<uint16_t>();
        const auto rightBits = bLocal[offset].template ReinterpretCast<uint16_t>();
        const auto highBits = high.template ReinterpretCast<uint16_t>();
        const auto common = out.template ReinterpretCast<uint16_t>();
        const uint32_t halfCount = 2 * partRows;
        if constexpr (kWholeRepeats) {
            static_assert(kCapacity % (64 * parts) == 0 && kCapacity / 32 <= 255, "whole vector repeats only");
            const uint8_t repeats = partRows / 64;
            const AscendC::BinaryRepeatParams binary{1, 1, 1, 8, 8, 8};
            const AscendC::UnaryRepeatParams widen{1, 1, 8, 4};
            // InitSocState starts with all lanes enabled. Every repeat here is full.
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201 && (!defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG == 0)
            // The wrapping sum supplies the low word. Saturation preserves
            // the exact sign, even when the sum does not fit in int32_t.
            // The second half starts in the mode reached by the first.
            constexpr uint64_t saturate = uint64_t{1} << 53;
            const bool wrapFirst = part == 0;
            AscendC::Add<int32_t, false>(wrapFirst ? low : high, lhs, rhs, 64, repeats, binary);
            SyncStatic<AscendC::HardEvent::V_S>();
            asc_set_ctrl(wrapFirst ? savedCtrl | saturate : savedCtrl & ~saturate);
            AscendC::Add<int32_t, false>(wrapFirst ? high : low, lhs, rhs, 64, repeats, binary);
            AscendC::PipeBarrier<PIPE_V>();
#else
            AscendC::Add<int32_t, false>(low, lhs, rhs, 64, repeats, binary);
            AscendC::And<uint16_t, false>(common, leftBits, rightBits, 128, repeats, binary);
            AscendC::Or<uint16_t, false>(highBits, leftBits, rightBits, 128, repeats, binary);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::And<uint16_t, false>(highBits, highBits, low.template ReinterpretCast<uint16_t>(), 128, repeats, binary);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Or<uint16_t, false>(highBits, highBits, common, 128, repeats, binary);
            AscendC::PipeBarrier<PIPE_V>();
#endif
            AscendC::Cast<int64_t, int32_t, false>(out.template ReinterpretCast<int64_t>(), low,
                                                  AscendC::RoundMode::CAST_NONE, 32, 2 * repeats, widen);
            AscendC::Cast<int64_t, int32_t, false>(signs.template ReinterpretCast<int64_t>(), high,
                                                  AscendC::RoundMode::CAST_NONE, 32, 2 * repeats, widen);
        } else {
            AscendC::Add(low, lhs, rhs, partRows);
            AscendC::And(common, leftBits, rightBits, halfCount);
            AscendC::Or(highBits, leftBits, rightBits, halfCount);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::And(highBits, highBits, low.template ReinterpretCast<uint16_t>(), halfCount);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Or(highBits, highBits, common, halfCount);
            AscendC::PipeBarrier<PIPE_V>();
            // Widening puts the low sum in even lanes and the majority sign in odd lanes.
            AscendC::Cast(out.template ReinterpretCast<int64_t>(), low, AscendC::RoundMode::CAST_NONE, partRows);
            AscendC::Cast(signs.template ReinterpretCast<int64_t>(), high, AscendC::RoundMode::CAST_NONE, partRows);
        }
        AscendC::PipeBarrier<PIPE_V>();
        const auto packed = out.template ReinterpretCast<int32_t>();
        if constexpr (kWholeRepeats) {
            AscendC::Select<float, AscendC::SELMODE::VSEL_CMPMASK_SPR>(
                packed.template ReinterpretCast<float>(), signs.template ReinterpretCast<float>(),
                packed.template ReinterpretCast<float>(), static_cast<uint8_t>(partRows / 32), {1, 1, 1, 8, 8, 8});
        } else {
            const AscendC::UnaryRepeatParams contiguous{1, 1, 8, 8};
            constexpr uint64_t oddLanes = 0xaaaaaaaaaaaaaaaaULL;
            const uint32_t repeats = halfCount / kMaskLanes;
            const uint32_t tail = halfCount % kMaskLanes;
            if (repeats != 0) {
                uint64_t mask[2]{oddLanes, 0};
                AscendC::Adds(packed, signs, int32_t{0}, mask, static_cast<uint8_t>(repeats), contiguous);
            }
            if (tail != 0) {
                const uint32_t tailStart = repeats * kMaskLanes;
                uint64_t mask[2]{oddLanes & ((uint64_t{1} << tail) - 1), 0};
                AscendC::Adds(packed[tailStart], signs[tailStart], int32_t{0}, mask, 1, contiguous);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopy(result[2 * (firstRow + offset)], out, halfCount);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201 && (!defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG == 0)
    asc_set_ctrl(savedCtrl);
#endif
}

__aicore__ inline void RunSingleWordAddTiles(GM_ADDR a, GM_ADDR b, GM_ADDR result,
                                            const BigIntAddSubTilingData &tiling)
{
    const uint32_t rows = tiling.totalNum;
    const uint32_t blocks = AscendC::GetBlockNum();
    const uint32_t block = AscendC::GetBlockIdx();
    const uint32_t maxGroups = tiling.ubFactor / kBlockWords;
    const uint32_t groups = rows / kBlockWords;
    const uint32_t largerBlocks = groups + blocks - blocks * maxGroups;
    const uint32_t smallerBefore = block > largerBlocks ? block - largerBlocks : 0;
    const uint32_t firstRow = (block * maxGroups - smallerBefore) * kBlockWords;
    const uint32_t count = (maxGroups - (block >= largerBlocks)) * kBlockWords;
    AscendC::GlobalTensor<uint32_t> aGlobal, bGlobal, resultGlobal;
    aGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(a), rows);
    bGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(b), rows);
    resultGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(result), 2 * rows);
    if (count <= 128) {
        RunSingleWordAdd<128>(aGlobal, bGlobal, resultGlobal, firstRow, count);
    } else if (count <= 512) {
        RunSingleWordAdd<512>(aGlobal, bGlobal, resultGlobal, firstRow, count);
    } else if (count <= 2048) {
        RunSingleWordAdd<2048>(aGlobal, bGlobal, resultGlobal, firstRow, count);
    } else {
        RunSingleWordAdd<4096>(aGlobal, bGlobal, resultGlobal, firstRow, count);
    }
}

// Each 32-bit mask word describes 32 limbs. Four consecutive mask words
// form one integer. First solve for both possible incoming carries, then
// select the right result using the carry scan over the four summaries.
__aicore__ inline void ScanDenseWide(
    const AscendC::LocalTensor<uint64_t> &inclusive, const AscendC::LocalTensor<uint64_t> &propagate,
    const AscendC::LocalTensor<int32_t> &scratch, const AscendC::LocalTensor<uint32_t> &patterns,
    const AscendC::LocalTensor<int32_t> &sign,
    const AscendC::LocalTensor<int32_t> &incremented, const AscendC::LocalTensor<int32_t> &sum,
    uint8_t sumRepeats)
{
    constexpr uint32_t n = 256;
    constexpr uint8_t reps = n / 64;
    const AscendC::BinaryRepeatParams bin{1, 1, 1, 8, 8, 8};
    const AscendC::UnaryRepeatParams unary{1, 1, 8, 8};
    const auto q = inclusive.template ReinterpretCast<int32_t>();
    const auto p = propagate.template ReinterpretCast<int32_t>();
    const auto base = scratch;
    // Offset one input of the XOR emulation by eight UB banks.
    const auto merged = scratch[n + 64];
    const auto both = scratch[2 * n + 128];
    const auto outgoing = scratch[3 * n + 128];
    // Fixed summary storage is separate from both prefetched input slots.
    const auto groupG = sign[64];
    const auto groupP = sign[128];
    const auto top = scratch[4 * n + 128];
    const auto mergedBits = merged.template ReinterpretCast<uint16_t>();
    const auto pBits = p.template ReinterpretCast<uint16_t>();
    const auto baseBits = base.template ReinterpretCast<uint16_t>();
    const auto bothBits = both.template ReinterpretCast<uint16_t>();
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Compares<int32_t, uint8_t, false>(groupP.template ReinterpretCast<uint8_t>(),
                                              p, -1, AscendC::CMPMODE::EQ, 64, reps, unary);
    // Q = G | P with G and P disjoint. The no-carry sum Q + G
    // is 2*Q - P. Preserve Q until both outgoing masks are complete.
    AscendC::Add<int32_t, false>(base, q, q, 64, reps, bin);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub<int32_t, false>(base, base, p, 64, reps, bin);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds<int32_t, false>(both, base, 1, 64, reps, unary);
    AscendC::And<uint16_t, false>(outgoing.template ReinterpretCast<uint16_t>(), pBits, baseBits, 128, reps, bin);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub<int32_t, false>(outgoing, q, outgoing, 64, reps, bin);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::ShiftRight<int32_t, false>(outgoing, outgoing, 31, 64, reps, unary);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Compares<int32_t, uint8_t, false>(groupG.template ReinterpretCast<uint8_t>(),
                                              outgoing, -1, AscendC::CMPMODE::EQ, 64, reps, unary);

    // Each nibble represents four 32-limb groups of one row. Clear its
    // top bit before the scalar addition to isolate neighbouring rows.
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::Adds<int32_t, false>(incremented, sum, 1, 64, sumRepeats, unary);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    const auto gen = groupG.template ReinterpretCast<uint64_t>();
    const auto prop = groupP.template ReinterpretCast<uint64_t>();
    uint64_t in[4];
#pragma unroll
    for (uint32_t i = 0; i < 4; ++i) {
        const uint64_t a = gen.GetValue(i) & 0x7777777777777777ULL;
        const uint64_t b = prop.GetValue(i) & 0x7777777777777777ULL;
        in[i] = ((a | b) + a) ^ b;
    }
#pragma unroll
    for (uint32_t i = 0; i < 4; ++i) {
        prop.SetValue(i, in[i]);
    }
    SyncStatic<AscendC::HardEvent::S_V>();
    SelectFixed(base, patterns[48], groupP.template ReinterpretCast<uint8_t>(), both, base, reps, bin);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Or<uint16_t, false>(mergedBits, baseBits, pBits, 128, reps, bin);
    AscendC::And<uint16_t, false>(bothBits, baseBits, pBits, 128, reps, bin);
    AscendC::PipeBarrier<PIPE_V>();
    // XOR = OR - AND. Extract the true outgoing carry at bit 127 as well.
    AscendC::Sub<int32_t, false>(p, merged, both, 64, reps, bin);
    AscendC::Sub<int32_t, false>(outgoing, q, both, 64, reps, bin);
    AscendC::PipeBarrier<PIPE_V>();
    // Built-in pattern 6 takes the fourth summary (limb 127) of each row.
    PackMasked<6>(top, outgoing, patterns[16], {1, reps, 8, 0});
    PackMasked(q, p, patterns[16], {1, reps, 8, 0});
    PackMasked(q[128], p, patterns[24], {1, reps, 8, 0});
    AscendC::PipeBarrier<PIPE_V>();
    const auto bits = top.template ReinterpretCast<uint32_t>();
    AscendC::ShiftRight<uint32_t, false>(bits, bits, 31u, 64, 1, unary);
    AscendC::PipeBarrier<PIPE_V>();
    // The biased sum equals the signed result plus 2^4096. A carry out
    // therefore gives extension 0, and no carry gives extension -1.
    AscendC::Adds<int32_t, false>(sign, top, -1, 64, 1, unary);
    AscendC::PipeBarrier<PIPE_V>();
}

// Dense input and carry masks, with padding introduced only on output.
// A short job can queue both reads immediately. Only an incomplete
// first tile needs zero-initialization for the unused mask words.
template <bool kTwoTiles, bool kPartial>
__aicore__ inline void RunWidePairs(const AscendC::GlobalTensor<uint32_t> &a,
                                    const AscendC::GlobalTensor<uint32_t> &b,
                                    const AscendC::GlobalTensor<uint32_t> &result, uint32_t rows)
{
    constexpr uint16_t tileRows = 64;
    constexpr uint32_t count = tileRows * 128;
    constexpr uint32_t slotWords = tileRows * 136;
    constexpr uint32_t bytes = slotWords * sizeof(int32_t);
    constexpr uint32_t gap = bigint_fixed::kBankPaddingBytes;
    constexpr uint32_t bAddr = 2 * bytes + gap;
    constexpr uint32_t sumAddr = bAddr + 2 * bytes + gap;
    constexpr uint32_t gAddr = sumAddr + bytes;
    constexpr uint32_t pAddr = gAddr + count / 8;
    constexpr uint32_t groupAddr = sumAddr + (count + 128) * sizeof(int32_t);
    constexpr uint32_t biasAddr = pAddr + count / 8;
    constexpr uint32_t biasWords = 64;
    static_assert(count + 192 <= slotWords, "invalid wide scratch space");
    static_assert(biasAddr + biasWords * sizeof(uint32_t) == bigint_fixed::WideBytes(tileRows), "wide layout mismatch");
    static_assert(bigint_fixed::WideBytes(tileRows) <= 184 * 1024, "wide tile exceeds UB");
    AscendC::InitSocState();
    const AscendC::LocalTensor<uint32_t> left(AscendC::TPosition::VECIN, 0, 2 * slotWords);
    const AscendC::LocalTensor<uint32_t> right(AscendC::TPosition::VECIN, bAddr, 2 * slotWords);
    const AscendC::LocalTensor<int32_t> sum(AscendC::TPosition::VECCALC, sumAddr, slotWords);
    const AscendC::LocalTensor<uint64_t> inclusive(AscendC::TPosition::VECCALC, gAddr, count / 64);
    const AscendC::LocalTensor<uint64_t> propagate(AscendC::TPosition::VECCALC, pAddr, count / 64);
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201 && (!defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG == 0)
    const uint64_t savedCtrl = asc_get_ctrl();
    asc_set_ctrl(savedCtrl & ~(uint64_t{1} << 53));
#endif
    const uint32_t firstRows = kPartial ? rows - tileRows : tileRows;
    const uint32_t initial = firstRows * 128;
    AscendC::DataCopy(left, a, initial);
    AscendC::DataCopy(right, b, initial);
    if constexpr (kTwoTiles) {
        // Start the first tile while DMA loads the second.
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::DataCopy(right[slotWords], b[initial], count);
        AscendC::DataCopy(left[slotWords], a[initial], count);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        if constexpr (kPartial) {
            AscendC::Duplicate(inclusive.template ReinterpretCast<uint32_t>(), 0u, count / 32);
            AscendC::Duplicate(propagate.template ReinterpretCast<uint32_t>(), 0u, count / 32);
        }
    }
    const AscendC::LocalTensor<uint32_t> patterns(AscendC::TPosition::VECCALC, 2 * bytes, 64);
    uint64_t last[2]{uint64_t{1} << 63, 0};
    const AscendC::LocalTensor<int32_t> bias(AscendC::TPosition::VECCALC, biasAddr, biasWords);
    AscendC::Duplicate(bias, INT32_MIN, biasWords);
    AscendC::Duplicate(patterns[16], 0x33333333u, 8);
    AscendC::Duplicate(patterns[24], 0xccccccccu, 8);
    AscendC::Duplicate(patterns[32], gAddr, 8);
    AscendC::Duplicate(patterns[40], gAddr + 512, 8);
    AscendC::Duplicate(patterns[48], groupAddr, 8);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Duplicate(bias, 0, last, 1, 1, 8);
    AscendC::PipeBarrier<PIPE_V>();
    const auto sign = sum[count];
    const AscendC::BinaryRepeatParams bin{1, 1, 1, 8, 8, 8};
    const AscendC::UnaryRepeatParams unary{1, 1, 8, 8};
    for (uint32_t row = 0; row < rows;) {
        const uint8_t curRows = row == 0 ? firstRows : tileRows;
        const uint32_t next = row + curRows;
        const uint8_t groups = curRows / 8;
        const uint8_t reps = 2 * curRows;
        const uint32_t slot = (kTwoTiles ? row != 0 : (row & tileRows) != 0) ? slotWords : 0;
        const auto lhs = left[slot].template ReinterpretCast<int32_t>();
        const auto rhs = right[slot].template ReinterpretCast<int32_t>();
        const AscendC::LocalTensor<int32_t> packed(AscendC::TPosition::VECOUT, slot * sizeof(int32_t), slotWords);
        const uint32_t alternate = slotWords - slot;
        if constexpr (kTwoTiles) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(row == 0 ? EVENT_ID0 : EVENT_ID1);
        } else {
            SyncStatic<AscendC::HardEvent::MTE2_V>();
        }
        if (!kTwoTiles && next < rows) {
            if (row != 0) {
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            }
            AscendC::DataCopy(right[alternate], b[next * 128], count);
            if (row != 0) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
            AscendC::DataCopy(left[alternate], a[next * 128], count);
        }
        // The raw sum is unchanged when both sign bits flip. In the top
        // limb the sign flip and the unsigned comparison bias cancel.
        AscendC::ResetMask();
        AscendC::Add<int32_t, false>(sum, lhs, rhs, 64, reps, bin);
        AscendC::PipeBarrier<PIPE_V>();
        // The upper 64 limbs include one signed lane. Only this half
        // needs a bias vector, reused across all 64 rows.
        AscendC::Adds<int32_t, false>(rhs, lhs, INT32_MIN, 64, curRows, {1, 1, 16, 16});
        AscendC::Add<int32_t, false>(rhs[64], lhs[64], bias, 64, curRows, {1, 1, 1, 16, 16, 0});
        AscendC::PipeBarrier<PIPE_V>();
        // For unsigned x and y, x >= (x + y + 1) mod 2^32 iff
        // x + y >= 2^32 - 1. Fold the comparison bias into the +1.
        AscendC::Adds<int32_t, false>(lhs, sum, INT32_MIN + 1, 64, reps, unary);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Min<int32_t, false>(rhs, rhs, lhs, 64, reps, bin);
        // The biased candidate is INT32_MIN exactly when the raw sum
        // is UINT32_MAX. This also avoids reading the sum buffer again.
        AscendC::Compares<int32_t, uint8_t, false>(propagate.template ReinterpretCast<uint8_t>(), lhs,
                                                  INT32_MIN, AscendC::CMPMODE::EQ, 64, reps, unary);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Compare<int32_t, uint8_t, false>(inclusive.template ReinterpretCast<uint8_t>(), rhs,
                                                 lhs, AscendC::CMPMODE::EQ, 64, reps, bin);
        // The row-local scan ignores trailing zero-initialized groups.
        ScanDenseWide(inclusive, propagate, rhs, patterns, sign, lhs, sum, reps);

        const AscendC::BinaryRepeatParams extend{1, 1, 1, 17, 16, 16};
        const auto masks = inclusive.template ReinterpretCast<uint8_t>();
        SelectFixed(rhs, patterns[32], masks, lhs, sum, curRows, extend);
        SelectFixed(rhs[64], patterns[40], masks[512], lhs[64], sum[64], curRows, extend);
        AscendC::Brcb(rhs[128], sign, groups, {17, 136});
        AscendC::PipeBarrier<PIPE_V>();
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201 && (!defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG == 0)
        // Compact 136 to 129 words per row without waiting on RSVD_CNT.
        asc_set_mask_count();
        asc_set_vector_mask(0, 129);
        auto src = (__ubuf__ uint32_t *)rhs.GetPhyAddr();
        // Pattern 7 keeps all active lanes. Its pattern operand is unused.
        asc_reduce((__ubuf__ uint32_t *)packed.GetPhyAddr(), src, src + 1024, curRows, 1, 7, 17, 0);
        asc_set_mask_norm();
#else
        uint64_t kept = 0;
        AscendC::GatherMask(packed, rhs, uint8_t{7}, true, 129, {1, curRows, 17, 0}, kept);
#endif
        if (next + tileRows < rows) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        }
        SyncStatic<AscendC::HardEvent::V_MTE3>();
        AscendC::DataCopy(result[row * 129], packed.template ReinterpretCast<uint32_t>(), curRows * 129);
        if (next + tileRows < rows) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
        row = next;
    }
    SyncStatic<AscendC::HardEvent::MTE3_S>();
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201 && (!defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG == 0)
    asc_set_ctrl(savedCtrl);
#endif
}

// The four-row wide entry computes one 128-limb row per core. Its
// two 64-limb repeats use different biases, since only limb 127 is signed.
template <bool kSubtract>
__aicore__ inline void MakeTinyMasks(
    const AscendC::LocalTensor<int32_t> &lhs, const AscendC::LocalTensor<int32_t> &rhs,
    const AscendC::LocalTensor<int32_t> &low, const AscendC::LocalTensor<int32_t> &bias,
    const AscendC::LocalTensor<uint64_t> &generate, const AscendC::LocalTensor<uint64_t> &propagate)
{
    const AscendC::BinaryRepeatParams bin{1, 1, 1, 8, 8, 8};
    if constexpr (kSubtract) {
        AscendC::Add<int32_t, false>(rhs, rhs, bias, 64, 2, bin);
    } else {
        AscendC::Sub<int32_t, false>(rhs, bias[128], rhs, 64, 2, bin);
    }
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub<int32_t, false>(low, lhs, rhs, 64, 2, bin);
    AscendC::Compare<int32_t, uint8_t, false>(propagate.template ReinterpretCast<uint8_t>(), lhs, rhs,
                                             AscendC::CMPMODE::EQ, 64, 2, bin);
    AscendC::PipeBarrier<PIPE_V>();
    if constexpr (kSubtract) {
        AscendC::Max<int32_t, false>(lhs, lhs, rhs, 64, 2, bin);
    } else {
        AscendC::Min<int32_t, false>(lhs, lhs, rhs, 64, 2, bin);
    }
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Compare<int32_t, uint8_t, false>(generate.template ReinterpretCast<uint8_t>(), lhs, rhs,
                                             AscendC::CMPMODE::EQ, 64, 2, bin);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::Adds<int32_t, false>(lhs, low, -1, 64, 2, {1, 1, 8, 8});
}

// With bias 2^31 on unsigned limbs and 0 on the signed top limb,
// compare (a + bias) with (~b + bias) in signed order. Equality gives
// P and >= gives Q = G | P. Their difference is the wrapping sum + 1.
// Keep both candidates contiguous until selection, so the arithmetic
// and both input reads of VSEL use consecutive 32-byte blocks.
template <bool kPrepared>
__aicore__ inline void MakeDenseMasks(
    const AscendC::LocalTensor<int32_t> &lhs, const AscendC::LocalTensor<int32_t> &rhs,
    const AscendC::LocalTensor<int32_t> &work, const AscendC::LocalTensor<int32_t> &bias,
    const AscendC::LocalTensor<uint64_t> &generate, const AscendC::LocalTensor<uint64_t> &propagate,
    uint32_t count)
{
    const uint8_t repeats = count / 64;
    const AscendC::BinaryRepeatParams bin{1, 1, 1, 8, 8, 8};
    const AscendC::UnaryRepeatParams unary{1, 1, 8, 8};
    if constexpr (!kPrepared) {
        AscendC::Add<int32_t, false>(lhs, lhs, bias, 64, repeats, {1, 1, 1, 8, 8, 0});
    }
    AscendC::Sub<int32_t, false>(rhs, bias[64], rhs, 64, repeats, {1, 1, 1, 8, 0, 8});
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Compare<int32_t, uint8_t, false>(propagate.template ReinterpretCast<uint8_t>(), lhs, rhs,
                                             AscendC::CMPMODE::EQ, 64, repeats, bin);
    // The extra 256 bytes put the comparison input opposite rhs in UB.
    const auto cmp = work[64];
    AscendC::Min<int32_t, false>(cmp, lhs, rhs, 64, repeats, bin);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Compare<int32_t, uint8_t, false>(generate.template ReinterpretCast<uint8_t>(), cmp, rhs,
                                             AscendC::CMPMODE::EQ, 64, repeats, bin);
    AscendC::Sub<int32_t, false>(lhs, lhs, rhs, 64, repeats, bin);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds<int32_t, false>(rhs, lhs, -1, 64, repeats, unary);
}

// For D = x - y, x <= (D - 1 mod 2^32) iff x <= y. Bias both sides
// to compare unsigned limbs. The signed top limb uses the original x
// and biased D - 1, which gives x <= y in signed order at that lane.
__aicore__ inline void MakeBorrowMasks(
    const AscendC::LocalTensor<int32_t> &lhs, const AscendC::LocalTensor<int32_t> &rhs,
    const AscendC::LocalTensor<int32_t> &low, const AscendC::LocalTensor<int32_t> &bias,
    const AscendC::LocalTensor<uint64_t> &generate, const AscendC::LocalTensor<uint64_t> &propagate,
    uint32_t count)
{
    const uint8_t repeats = count / 64;
    const AscendC::BinaryRepeatParams bin{1, 1, 1, 8, 8, 8};
    const AscendC::BinaryRepeatParams parity{1, 1, 1, 16, 16, 0};
    const AscendC::UnaryRepeatParams unary{1, 1, 8, 8};
    AscendC::Sub<int32_t, false>(low, lhs, rhs, 64, repeats, {2, 1, 1, 16, 8, 8});
    AscendC::PipeBarrier<PIPE_V>();
    // Use the opposite UB bank group for the bias of each 256-byte chunk.
    AscendC::Add<int32_t, false>(rhs, lhs, bias[64], 64, repeats / 2, parity);
    AscendC::Add<int32_t, false>(rhs[64], lhs[64], bias, 64, repeats / 2, parity);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds<int32_t, false>(lhs, low, INT32_MAX, 64, repeats, {1, 2, 8, 16});
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Compares<int32_t, uint8_t, false>(propagate.template ReinterpretCast<uint8_t>(), lhs,
                                               INT32_MAX, AscendC::CMPMODE::EQ, 64, repeats, unary);
    AscendC::Max<int32_t, false>(rhs, rhs, lhs, 64, repeats, bin);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Compare<int32_t, uint8_t, false>(generate.template ReinterpretCast<uint8_t>(), lhs, rhs,
                                             AscendC::CMPMODE::EQ, 64, repeats, bin);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds<int32_t, false>(lhs, lhs, INT32_MIN, 64, repeats, unary);
}

// A single 4096-bit row fits in two 64-bit masks. Its two halves share
// just one carry. Only the final scalar store writes the extension word.
template <bool kSubtract>
__aicore__ inline void RunTinyWide(const AscendC::GlobalTensor<uint32_t> &a,
                                   const AscendC::GlobalTensor<uint32_t> &b,
                                   const AscendC::GlobalTensor<uint32_t> &result)
{
    AscendC::InitSocState();
    const AscendC::LocalTensor<int32_t> lhs(AscendC::TPosition::VECIN, 0, 128);
    const AscendC::LocalTensor<int32_t> rhs(AscendC::TPosition::VECIN, 768, 128);
    const AscendC::LocalTensor<int32_t> low(AscendC::TPosition::VECOUT, 1536, 136);
    const AscendC::LocalTensor<uint64_t> inclusive(AscendC::TPosition::VECCALC, 2112, 4);
    const AscendC::LocalTensor<uint64_t> prop(AscendC::TPosition::VECCALC, 2144, 4);
    const AscendC::LocalTensor<uint32_t> address(AscendC::TPosition::VECCALC, 2176, 8);
    const AscendC::LocalTensor<int32_t> bias(AscendC::TPosition::VECCALC, 2304, 256);
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201 && (!defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG == 0)
    const uint64_t savedCtrl = asc_get_ctrl();
    asc_set_ctrl(savedCtrl & ~(uint64_t{1} << 53));
#endif
    const uint32_t row = AscendC::GetBlockIdx();
    AscendC::DataCopy(lhs.template ReinterpretCast<uint32_t>(), a[row * 128], 128);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
    AscendC::DataCopy(rhs.template ReinterpretCast<uint32_t>(), b[row * 128], 128);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    uint64_t last[2]{uint64_t{1} << 63, 0};
    AscendC::Duplicate(bias, INT32_MIN, 128);
    AscendC::Duplicate(address, 2144u, 8);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Duplicate(bias[64], 0, last, 1, 1, 8);
    if constexpr (!kSubtract) {
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(bias[128], bias, -1, 128);
    }
    AscendC::ResetMask();
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
    AscendC::Add<int32_t, false>(lhs, lhs, bias, 64, 2, {1, 1, 1, 8, 8, 8});
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    MakeTinyMasks<kSubtract>(lhs, rhs, low, bias, inclusive, prop);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    const uint64_t q0 = inclusive.GetValue(0);
    const uint64_t p0 = prop.GetValue(0);
    const uint64_t q1 = inclusive.GetValue(1);
    const uint64_t p1 = prop.GetValue(1);
    const uint64_t s0 = q0 + q0 - p0;
    const uint64_t s1 = q1 + q1 - p1 + ((q0 - (s0 & p0)) >> 63);
    prop.SetValue(0, s0 ^ p0);
    prop.SetValue(1, s1 ^ p1);
    const int32_t lastBit = (q1 - (s1 & p1)) >> 63;
    low.SetValue(128, kSubtract ? -lastBit : lastBit - 1);
    SyncStatic<AscendC::HardEvent::S_V>();
    AscendC::PipeBarrier<PIPE_V>();
    SelectFixed(low, address, prop.template ReinterpretCast<uint8_t>(), kSubtract ? lhs : low, kSubtract ? low : lhs,
                2, {1, 1, 1, 8, 8, 8});
    SyncStatic<AscendC::HardEvent::V_MTE3>();
    const AscendC::DataCopyExtParams copy{1, 129 * sizeof(uint32_t), 0, 0, 0};
    AscendC::DataCopyPad(result[row * 129], low.template ReinterpretCast<uint32_t>(), copy);
    SyncStatic<AscendC::HardEvent::MTE3_S>();
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201 && (!defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG == 0)
    asc_set_ctrl(savedCtrl);
#endif
}

template <uint32_t kWords, uint32_t kFirst>
__aicore__ constexpr uint64_t ShortRowEnds()
{
    uint64_t mask = 0;
    for (uint32_t bit = kFirst; bit < kMaskLanes; bit += kWords) {
        mask |= uint64_t{1} << bit;
    }
    return mask;
}

template <uint64_t kEnds>
__aicore__ inline uint64_t ResolveShortMask(const AscendC::LocalTensor<uint64_t> &generate,
                                           const AscendC::LocalTensor<uint64_t> &propagate,
                                           uint32_t index, uint64_t carry)
{
    const uint64_t rawG = generate.GetValue(index);
    const uint64_t rawP = propagate.GetValue(index);
    const uint64_t g = rawG & ~kEnds;
    const uint64_t p = rawP & ~kEnds;
    const uint64_t carryIn = ((g | p) + g + carry) ^ p;
    const uint64_t carryOut = rawG | (rawP & carryIn);
    generate.SetValue(index, carryOut & kEnds);
    propagate.SetValue(index, carryIn);
    return (carryOut & ~kEnds) >> 63;
}

// Round mask storage to whole 256-byte vector repeats.
__aicore__ constexpr uint32_t ScanMaskWords(uint32_t limbs)
{
    return (limbs + 2047) / 2048 * 64;
}

// Each 16-bit lane holds one, two or four rows. With Q = G | P, the
// propagating limbs without carry-in are P & (2*Q - P). Subtracting that
// subset from Q gives carry-out. Mask row ends before shifting to the left.
template <uint32_t kWords, uint32_t kCapacity, bool kExtension = true>
__aicore__ inline void ScanShortRows(
    const AscendC::LocalTensor<uint64_t> &generate, const AscendC::LocalTensor<uint64_t> &propagate,
    const AscendC::LocalTensor<int32_t> &scratch, const AscendC::LocalTensor<int16_t> &keep)
{
    constexpr uint8_t repeats = ScanMaskWords(kCapacity) / 64;
    const AscendC::BinaryRepeatParams bin{1, 1, 1, 8, 8, 8};
    const AscendC::BinaryRepeatParams broadcast{1, 1, 0, 8, 8, 0};
    const auto q = generate.template ReinterpretCast<int16_t>();
    const auto p = propagate.template ReinterpretCast<int16_t>();
    const auto x = scratch.template ReinterpretCast<int16_t>();
    AscendC::PipeBarrier<PIPE_V>();
    if constexpr (kWords == 16 || !kExtension) {
        if constexpr (kWords != 16) {
            AscendC::And<int16_t, false>(q, q, keep, 128, repeats, broadcast);
            AscendC::And<int16_t, false>(p, p, keep, 128, repeats, broadcast);
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::Add<int16_t, false>(x, q, q, 128, repeats, bin);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sub<int16_t, false>(x, x, p, 128, repeats, bin);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::And<int16_t, false>(p, p, x, 128, repeats, bin);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sub<int16_t, false>(q, q, p, 128, repeats, bin);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add<int16_t, false>(p, q, q, 128, repeats, bin);
    } else {
        constexpr uint32_t stride = ScanMaskWords(kCapacity);
        constexpr uint32_t scanOffset = 2 * stride + 64;
        static_assert(scanOffset + 2 * stride <= kCapacity, "short scan exceeds input slot");
        const auto scratch2 = scratch[scanOffset];
        const auto y = scratch2.template ReinterpretCast<int16_t>();
        const auto temp = scratch[stride].template ReinterpretCast<int16_t>();
        const auto g = scratch2[stride].template ReinterpretCast<int16_t>();
        AscendC::Sub<int16_t, false>(g, q, p, 128, repeats, bin);
        AscendC::And<int16_t, false>(x, q, keep, 128, repeats, broadcast);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::And<int16_t, false>(y, g, keep, 128, repeats, broadcast);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add<int16_t, false>(temp, x, y, 128, repeats, bin);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::And<int16_t, false>(p, p, temp, 128, repeats, bin);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sub<int16_t, false>(x, q, p, 128, repeats, bin);
        AscendC::PipeBarrier<PIPE_V>();
        // The row end in temp holds the carry from the preceding limb.
        AscendC::Or<int16_t, false>(q, g, p, 128, repeats, bin);
        AscendC::And<int16_t, false>(x, x, keep, 128, repeats, broadcast);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add<int16_t, false>(p, x, x, 128, repeats, bin);
    }
    AscendC::PipeBarrier<PIPE_V>();
}

// Subtraction can release rhs after the scan. Addition still needs rhs
// for selection. The packed left slot is held through the MTE3 write.
template <uint32_t kWords, bool kSubtract, uint32_t kTileRows, uint32_t kMinRows, uint32_t kMaxRows>
__aicore__ inline void RunFixedStream(
    const AscendC::GlobalTensor<uint32_t> &a, const AscendC::GlobalTensor<uint32_t> &b,
    const AscendC::GlobalTensor<uint32_t> &result, uint32_t rows)
{
    constexpr uint32_t kTiles = (kMaxRows + kTileRows - 1) / kTileRows;
    constexpr bool kHasTail = kMinRows % kTileRows != 0 || kMaxRows % kTileRows != 0;
    constexpr uint32_t capacity = kTileRows * kWords;
    constexpr uint32_t bytes = capacity * sizeof(int32_t);
    constexpr uint32_t maskSpace = bigint_fixed::kMaskSpaceBytes;
    constexpr uint32_t leftPitch = bigint_fixed::PackedSlotWords(kTileRows, kWords);
    constexpr uint32_t gAddr = 2 * leftPitch * sizeof(int32_t);
    constexpr uint32_t bAddr = gAddr + maskSpace;
    constexpr uint32_t workAddr = bAddr + 2 * bytes;
    constexpr uint32_t workSize = (kWords == 4 ? 3 : 2) * bytes;
    constexpr uint32_t pAddr = workAddr + workSize + 32;
    constexpr uint32_t highAddr = workAddr + workSize + maskSpace;
    constexpr uint32_t endAddr = highAddr + 512;
    constexpr uint32_t outWords = kWords + 1;
    constexpr uint32_t scanWords = ScanMaskWords(capacity);
    static_assert(bytes % 512 == 0 && endAddr == bigint_fixed::StreamBytes(kTileRows, kWords),
                  "inconsistent streaming layout");
    static_assert(scanWords <= kSelectWord && endAddr <= 184 * 1024, "streaming UB too large");
    AscendC::InitSocState();
    const AscendC::LocalTensor<int32_t> left(AscendC::TPosition::VECIN, 0, 2 * leftPitch);
    const AscendC::LocalTensor<int32_t> right(AscendC::TPosition::VECIN, bAddr, 2 * capacity);
    const AscendC::LocalTensor<int32_t> high(AscendC::TPosition::VECCALC, highAddr, 128);
    const AscendC::LocalTensor<int32_t> work(AscendC::TPosition::VECCALC, workAddr, workSize / 4 + 8);
    const AscendC::LocalTensor<uint64_t> generate(AscendC::TPosition::VECCALC, gAddr, maskSpace / 8);
    const AscendC::LocalTensor<uint64_t> propagate(AscendC::TPosition::VECCALC, pAddr, (maskSpace - 32) / 8);
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201 && (!defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG == 0)
    const uint64_t savedCtrl = asc_get_ctrl();
    asc_set_ctrl(savedCtrl & ~(uint64_t{1} << 53));
#endif
    const auto dmaA = left.template ReinterpretCast<uint32_t>();
    const auto dmaB = right.template ReinterpretCast<uint32_t>();
    // For two tiles, always issue the smaller head first. For example,
    // 1536 and 1664 rows share a 768-row first read and end with 768
    // or 896 rows. All three GM streams stay aligned to 512 bytes.
    constexpr uint32_t headRows = kTiles == 2 ? kMaxRows - kTileRows : kTileRows;
    constexpr bool kSplitEnds = !kSubtract && kHasTail && kTiles > 2;
    static_assert(kTiles != 2 || (headRows % 128 == 0 && kMinRows > headRows),
                  "both tiles must be nonempty and aligned");
    static_assert(!kSplitEnds || kTileRows % 64 == 0, "split tiles need whole 64-row groups");
    const uint32_t edgeRows = kSplitEnds ? rows - (kTiles - 2) * kTileRows : 0;
    const uint32_t first = kSplitEnds ? (edgeRows / 256) * 128 : headRows;
    const uint32_t initial = (kTiles == 1 ? rows : first) * kWords;
    // A resident tile can normalize the first input while the second is in flight.
    constexpr bool kPrepared = kTiles <= 2 && !kSubtract;
    AscendC::DataCopy(dmaA, a, initial);
    if constexpr (kPrepared) {
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
    }
    AscendC::DataCopy(dmaB, b, initial);
    if constexpr (kSplitEnds) {
        // Queue the first full tile in the other slot before preparing the masks.
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        AscendC::DataCopy(dmaB[capacity], b[initial], capacity);
        AscendC::DataCopy(dmaA[leftPitch], a[initial], capacity);
    }
    if constexpr (kTiles == 2) {
        // Each tile owns a different pair of slots. Enqueue both before
        // constructing the masks and wait for them independently.
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        const uint32_t rest = rows * kWords - initial;
        AscendC::DataCopy(dmaA[leftPitch], a[initial], rest);
        if constexpr (kPrepared) {
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);
        }
        AscendC::DataCopy(dmaB[capacity], b[initial], rest);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
    }

    // A complete scan repeat consumes 2048 comparison bits. Full tiles
    // overwrite every bit, so only a rounded-up mask needs initialization.
    if constexpr (kHasTail || capacity % 2048 != 0) {
        AscendC::Duplicate(generate.template ReinterpretCast<int32_t>(), 0, scanWords);
        AscendC::Duplicate(propagate.template ReinterpretCast<int32_t>(), 0, scanWords);
    }
    AscendC::Duplicate(SelectAddress(generate), gAddr, 8);
    AscendC::Duplicate(SelectAddress(propagate), pAddr, 8);
    constexpr uint64_t ends = ShortRowEnds<kWords, kWords - 1>();
    uint64_t signLanes[2]{ends, 0};
    // Subtraction reads two copies of the bias and only needs a single
    // 32-byte block of -1 for the sign word. Keep it outside the scan.
    static_assert(!kSubtract || scanWords <= kSelectWord - 8, "sign block overlaps mask");
    const auto zeroBias = high;
    const auto minusBias = kSubtract ? generate.template ReinterpretCast<int32_t>()[kSelectWord - 8] : high[64];
    constexpr uint8_t copies = kSubtract ? 2 : 1;
    AscendC::Duplicate(zeroBias, INT32_MIN, 64 * copies);
    if constexpr (kSubtract) {
        AscendC::Duplicate(minusBias, -1, 8);
    }
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Duplicate(zeroBias, 0, signLanes, copies, 1, 8);
    AscendC::PipeBarrier<PIPE_V>();
    if constexpr (!kSubtract) {
        AscendC::Adds(minusBias, zeroBias, -1, 64);
    }
    constexpr uint32_t group = kWords == 16 ? 8 : 0;
    const auto highIfSet = kSubtract ? minusBias : zeroBias[group];
    const auto highIfClear = kSubtract ? zeroBias : minusBias[group];
    const auto keep = generate.template ReinterpretCast<int16_t>()[(maskSpace - 64) / 2];
    if constexpr (kWords != 16) {
        AscendC::Duplicate(keep, static_cast<int16_t>(kWords == 4 ? 0x7777 : 0x7f7f), 16);
    }
    const auto pattern = work[workSize / 4].template ReinterpretCast<uint32_t>();
    if constexpr (kWords == 4) {
        // Four-word pairs use a 24-lane input pattern.
        uint64_t mask0[2]{0x9, 0}, mask1[2]{0x12, 0}, mask2[2]{0x24, 0};
        AscendC::Duplicate(pattern, 0x0f80f80fu, mask0, 1, 1, 3);
        AscendC::Duplicate(pattern, 0xf80f80f8u, mask1, 1, 1, 3);
        AscendC::Duplicate(pattern, 0x80f80f80u, mask2, 1, 1, 3);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Duplicate(generate.template ReinterpretCast<uint32_t>()[maskSpace / 4 - 8], 0xf0f0f0f0u, 8);
    } else {
        AscendC::Duplicate(pattern, kWords == 8 ? 0x80ff80ffu : 0x80ff00ffu, 8);
    }
    AscendC::ResetMask();

    uint32_t slot = 0;
    uint32_t packedSlot = 0;
    for (uint32_t row = 0; row < rows;) {
        uint32_t curRows, next;
        if constexpr (kTiles == 2 || kSplitEnds) {
            curRows = row == 0 ? first : (rows - row < kTileRows ? rows - row : kTileRows);
            next = row + curRows;
        } else {
            next = row + kTileRows;
            curRows = kHasTail && next > rows ? rows - row : kTileRows;
        }
        const uint32_t count = curRows * kWords;
        const AscendC::LocalTensor<int32_t> output(AscendC::TPosition::VECOUT, packedSlot * 4, leftPitch);
        const auto lhs = left[packedSlot];
        packedSlot ^= leftPitch;
        const auto rhs = right[slot];
        slot ^= capacity;
        if constexpr (kPrepared) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(row == 0 ? EVENT_ID2 : EVENT_ID3);
            AscendC::Add<int32_t, false>(lhs, lhs, zeroBias, 64, count / 64, {1, 1, 1, 8, 8, 0});
        }
        if constexpr (kTiles == 2) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(row == 0 ? EVENT_ID0 : EVENT_ID1);
        } else if (kSplitEnds && row == 0) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        } else {
            SyncStatic<AscendC::HardEvent::MTE2_V>();
        }
        if (kTiles > 2 && next < rows && (!kSplitEnds || row > 0)) {
            if (row != 0) {
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            }
            const uint32_t n = kHasTail && next + kTileRows > rows ?
                               (rows - next) * kWords : capacity;
            AscendC::DataCopy(dmaB[slot], b[next * kWords], n);
            if (row != 0) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
            AscendC::DataCopy(dmaA[packedSlot], a[next * kWords], n);
        }
        if constexpr (kSubtract) {
            static_assert(kWords == 8 && kTileRows % 128 == 0 && !kPrepared, "borrow scan needs paired repeats");
            MakeBorrowMasks(lhs, rhs, work, zeroBias, generate, propagate, count);
        } else {
            MakeDenseMasks<kPrepared>(lhs, rhs, work, zeroBias, generate, propagate, count);
        }
        ScanShortRows<kWords, capacity>(generate, propagate, kSubtract ? rhs : work, keep);
        if (kSubtract && kTiles > 2 && next + kTileRows < rows) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        }
        PackBlocks<kWords, kSubtract>(work, lhs, kSubtract ? work : rhs, highIfSet, highIfClear,
                                      propagate, generate, output, count, capacity);
        if (!kSubtract && kTiles > 2 && next + kTileRows < rows) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        }
        SyncStatic<AscendC::HardEvent::V_MTE3>();
        AscendC::DataCopy(result[row * outWords], output.template ReinterpretCast<uint32_t>(), curRows * outWords);
        if (kTiles > 2 && next + kTileRows < rows) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
        row = next;
    }
    SyncStatic<AscendC::HardEvent::MTE3_S>();
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201 && (!defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG == 0)
    asc_set_ctrl(savedCtrl);
#endif
}

template <uint32_t kWords, uint32_t kRowCapacity = 256>
__aicore__ inline void RunShortCompactAdd(
    const AscendC::GlobalTensor<uint32_t> &a, const AscendC::GlobalTensor<uint32_t> &b,
    const AscendC::GlobalTensor<uint32_t> &result, uint32_t firstRow, uint32_t validRows)
{
    const uint32_t rows = validRows;
    constexpr uint32_t inputCapacity = kRowCapacity * kWords;
    constexpr uint32_t stride = inputCapacity + kBlockWords;
    constexpr uint32_t outWords = kWords + 1;
    constexpr uint32_t outputCapacity = kRowCapacity * outWords;
    constexpr uint32_t bAddress = stride * sizeof(int32_t);
    constexpr uint32_t limbsAddress = 2 * bAddress;
    constexpr uint32_t offsetsAddress = limbsAddress + 2 * bAddress;
    constexpr uint32_t resultAddress = offsetsAddress + outputCapacity * sizeof(int32_t);
    constexpr uint32_t maskAddress = resultAddress + outputCapacity * sizeof(int32_t);
    constexpr uint32_t maskBytes = (inputCapacity + 255) / 256 * 32;
    AscendC::InitSocState();
    const AscendC::LocalTensor<int32_t> lhs(AscendC::TPosition::VECIN, 0, inputCapacity);
    const AscendC::LocalTensor<int32_t> rhs(AscendC::TPosition::VECIN, bAddress, inputCapacity);
    const AscendC::LocalTensor<int32_t> low(AscendC::TPosition::VECCALC, limbsAddress, 2 * stride);
    const auto high = low[stride];
    const AscendC::LocalTensor<int32_t> offsets(AscendC::TPosition::VECCALC, offsetsAddress, outputCapacity);
    const AscendC::LocalTensor<int32_t> output(AscendC::TPosition::VECOUT, resultAddress, outputCapacity);
    const AscendC::LocalTensor<uint64_t> generate(AscendC::TPosition::VECCALC, maskAddress, maskBytes / 8);
    const AscendC::LocalTensor<uint64_t> propagate(AscendC::TPosition::VECCALC, maskAddress + maskBytes, maskBytes / 8);
    const uint32_t inputCount = rows * kWords;
    const uint32_t paddedCount = RoundUpMask(inputCount);
    const uint32_t outputCount = rows * outWords;

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201 && (!defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG == 0)
    const uint64_t savedCtrl = asc_get_ctrl();
    asc_set_ctrl(savedCtrl & ~(uint64_t{1} << 53));
#endif
    AscendC::DataCopy(lhs.template ReinterpretCast<uint32_t>(), a[firstRow * kWords], inputCount);
    AscendC::DataCopy(rhs.template ReinterpretCast<uint32_t>(), b[firstRow * kWords], inputCount);

    constexpr uint32_t seedRows = kBlockWords >> __builtin_ctz(outWords | kBlockWords);
    const auto pairs = offsets.template ReinterpretCast<uint64_t>();
#pragma unroll
    for (uint32_t pair = 0; pair < seedRows * outWords / 2; ++pair) {
        const uint32_t index = 2 * pair;
        const uint32_t row0 = index / outWords;
        const uint32_t row1 = (index + 1) / outWords;
        const uint32_t word0 = index % outWords;
        const uint32_t word1 = (index + 1) % outWords;
        const uint64_t offset0 = (row0 * kWords + word0 + (word0 == kWords ? stride - 1 : 0)) * sizeof(int32_t);
        const uint64_t offset1 = (row1 * kWords + word1 + (word1 == kWords ? stride - 1 : 0)) * sizeof(int32_t);
        pairs.SetValue(pair, (offset1 << 32) | offset0);
    }
    SyncStatic<AscendC::HardEvent::S_V>();
    for (uint32_t filled = seedRows; filled < rows; filled *= 2) {
        const uint32_t remaining = rows - filled;
        const uint32_t copied = filled < remaining ? filled : remaining;
        AscendC::Adds(offsets[filled * outWords], offsets, static_cast<int32_t>(filled * kWords * sizeof(int32_t)),
                      copied * outWords);
        AscendC::PipeBarrier<PIPE_V>();
    }

    SyncStatic<AscendC::HardEvent::MTE2_V>();
    if (paddedCount != inputCount) {
        AscendC::Duplicate(low[paddedCount - kMaskLanes], 0, kMaskLanes);
        AscendC::PipeBarrier<PIPE_V>();
    }
    AscendC::Add(low, lhs, rhs, inputCount);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::ShiftRight(high, lhs, 31, inputCount);
    AscendC::ShiftRight(rhs, rhs, 31, inputCount);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(high, high, rhs, inputCount);
    AscendC::ShiftRight(lhs, low, 31, paddedCount);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(lhs, lhs, high, inputCount);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mins(lhs, lhs, int32_t{1}, inputCount);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Compares(generate.template ReinterpretCast<uint8_t>(), lhs, 1,
                      AscendC::CMPMODE::EQ, paddedCount);
    AscendC::Compares(propagate.template ReinterpretCast<uint8_t>(), low, -1,
                      AscendC::CMPMODE::EQ, paddedCount);
    if constexpr (kWords >= 8 || (kWords == 4 && kRowCapacity > 256)) {
        ResolveCarriesAligned32(generate, propagate, lhs, rhs, paddedCount, kWords);
    } else {
        SyncStatic<AscendC::HardEvent::V_S>();
        const uint32_t count = paddedCount / kMaskLanes;
        if constexpr (kWords == 3) {
            uint32_t i = 0;
            for (; i + 3 <= count; i += 3) {
                const uint64_t c1 = ResolveShortMask<ShortRowEnds<3, 2>()>(generate, propagate, i, 0);
                const uint64_t c2 = ResolveShortMask<ShortRowEnds<3, 1>()>(generate, propagate, i + 1, c1);
                ResolveShortMask<ShortRowEnds<3, 0>()>(generate, propagate, i + 2, c2);
            }
            if (i < count) {
                const uint64_t carry = ResolveShortMask<ShortRowEnds<3, 2>()>(generate, propagate, i, 0);
                if (i + 1 < count) {
                    ResolveShortMask<ShortRowEnds<3, 1>()>(generate, propagate, i + 1, carry);
                }
            }
        } else {
            for (uint32_t i = 0; i < count; ++i) {
                ResolveShortMask<ShortRowEnds<kWords, kWords - 1>()>(generate, propagate, i, 0);
            }
        }
        SyncStatic<AscendC::HardEvent::S_V>();
    }
    AscendC::Adds(rhs, low, 1, paddedCount);
    AscendC::Adds(lhs, high, 1, inputCount);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Select(low.template ReinterpretCast<float>(), propagate.template ReinterpretCast<uint8_t>(),
                    rhs.template ReinterpretCast<float>(), low.template ReinterpretCast<float>(),
                    AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, paddedCount);
    AscendC::Select(high.template ReinterpretCast<float>(), generate.template ReinterpretCast<uint8_t>(),
                    lhs.template ReinterpretCast<float>(), high.template ReinterpretCast<float>(),
                    AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, inputCount);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Gather(output, low, offsets.template ReinterpretCast<uint32_t>(), 0, outputCount);
    SyncStatic<AscendC::HardEvent::V_MTE3>();
    AscendC::DataCopy(result[firstRow * outWords], output.template ReinterpretCast<uint32_t>(), outputCount);
    SyncStatic<AscendC::HardEvent::MTE3_S>();
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201 && (!defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG == 0)
    asc_set_ctrl(savedCtrl);
#endif
}

// Sign-extend triplets at input. The padded rows occupy exactly four lanes,
// so no row crosses the 16-bit boundary of a packed carry chain.
template <uint32_t kRows>
__aicore__ inline void RunTriplets(const AscendC::GlobalTensor<uint32_t> &a,
                                    const AscendC::GlobalTensor<uint32_t> &b,
                                    const AscendC::GlobalTensor<uint32_t> &result, uint32_t rows)
{
    constexpr uint32_t segment = bigint_fixed::TripletSegmentRows(kRows);
    constexpr bool split = segment < kRows;
    static_assert(segment % 128 == 0 && 4 * segment / 64 <= 255, "invalid triplet segment");
    static_assert(!split || kRows == 2 * segment, "triplet segment size mismatch");
    constexpr uint32_t bytes = 4 * kRows * sizeof(uint32_t);
    constexpr uint32_t gap = bigint_fixed::kBankPaddingBytes;
    constexpr uint32_t bAddr = bytes + gap;
    constexpr uint32_t tmpAddr = bAddr + bytes + gap;
    constexpr uint32_t gAddr = tmpAddr + 4 * segment * sizeof(int32_t);
    constexpr uint32_t maskBytes = ScanMaskWords(4 * segment) * sizeof(int32_t);
    constexpr uint32_t pAddr = gAddr + maskBytes;
    constexpr uint32_t endAddr = tmpAddr + 6 * segment * sizeof(int32_t);
    static_assert(gap >= 96 && pAddr + maskBytes <= endAddr &&
                  endAddr == bigint_fixed::TripletBytes(kRows), "invalid triplet layout");
    static_assert(endAddr <= 184 * 1024, "triplet UB overrun");
    AscendC::InitSocState();
    const AscendC::LocalTensor<uint32_t> left(AscendC::TPosition::VECIN, 0, 4 * kRows);
    const AscendC::LocalTensor<uint32_t> right(AscendC::TPosition::VECIN, bAddr, 4 * kRows);
    const AscendC::LocalTensor<int32_t> work(AscendC::TPosition::VECCALC, tmpAddr, 6 * segment);
    const AscendC::LocalTensor<uint32_t> pat(AscendC::TPosition::VECCALC, bAddr + bytes + 64, 8);
    const AscendC::LocalTensor<uint64_t> generate(AscendC::TPosition::VECCALC, gAddr, maskBytes / 8);
    const AscendC::LocalTensor<uint64_t> propagate(AscendC::TPosition::VECCALC, pAddr, maskBytes / 8);
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201 && (!defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG == 0)
    const uint64_t savedCtrl = asc_get_ctrl();
    asc_set_ctrl(savedCtrl & ~(uint64_t{1} << 53));
#endif
    const uint32_t front = split ? segment : rows;
    AscendC::DataCopy(left, a, 3 * front);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::DataCopy(right, b, 3 * front);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
    if constexpr (split) {
        // The first result overwrites its expanded input slot. Leave
        // room for all four words per row before the next DMA starts.
        const uint32_t tail = 3 * (rows - segment);
        AscendC::DataCopy(left[4 * segment], a[3 * segment], tail);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
        AscendC::DataCopy(right[4 * segment], b[3 * segment], tail);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);
    }
    const AscendC::LocalTensor<int16_t> keep(AscendC::TPosition::VECCALC, bAddr + bytes, 16);
    const AscendC::LocalTensor<uint32_t> address(AscendC::TPosition::VECCALC, bAddr + bytes + 32, 8);
    AscendC::Duplicate(keep, static_cast<int16_t>(0x7777), 16);
    AscendC::Duplicate(address, pAddr, 8);
    // From three sign-extended pairs keep lanes 0,2,4,5.
    uint64_t mask0[2]{0x9, 0};
    uint64_t mask1[2]{0x12, 0};
    uint64_t mask2[2]{0x24, 0};
    AscendC::Duplicate(pat, 0x75d75d75u, mask0, 1, 1, 3);
    AscendC::Duplicate(pat, 0x5d75d75du, mask1, 1, 1, 3);
    AscendC::Duplicate(pat, 0xd75d75d7u, mask2, 1, 1, 3);
    AscendC::PipeBarrier<PIPE_V>();
    for (uint32_t part = 0; part < (split ? 2 : 1); ++part) {
        const uint32_t partRows = part == 0 ? front : rows - segment;
        const uint32_t offset = part * 4 * segment;
        const uint32_t words = partRows * 3;
        const uint32_t count = partRows * 4;
        const auto lhs = left[offset].template ReinterpretCast<int32_t>();
        const auto rhs = right[offset].template ReinterpretCast<int32_t>();
        const AscendC::LocalTensor<int32_t> output(AscendC::TPosition::VECOUT, offset * sizeof(int32_t), count);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(part == 0 ? EVENT_ID0 : EVENT_ID2);
        AscendC::Cast(work.template ReinterpretCast<int64_t>(), lhs, AscendC::RoundMode::CAST_NONE, words);
        AscendC::PipeBarrier<PIPE_V>();
        Pack192(lhs, work, pat, partRows / 32);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(part == 0 ? EVENT_ID1 : EVENT_ID3);
        AscendC::Cast(work.template ReinterpretCast<int64_t>(), rhs, AscendC::RoundMode::CAST_NONE, words);
        AscendC::PipeBarrier<PIPE_V>();
        Pack192(rhs, work, pat, partRows / 32);
        AscendC::PipeBarrier<PIPE_V>();
        const uint8_t repeats = count / 64;
        const AscendC::BinaryRepeatParams bin{1, 1, 1, 8, 8, 8};
        const AscendC::UnaryRepeatParams unary{1, 1, 8, 8};
        AscendC::Add<int32_t, false>(work, lhs, rhs, 64, repeats, bin);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds<int32_t, false>(lhs, lhs, INT32_MIN, 64, repeats, unary);
        // Signed extension is already present. The comparison uses
        // unsigned order for every limb, including the fourth.
        AscendC::Adds<int32_t, false>(rhs, work, INT32_MIN + 1, 64, repeats, unary);
        AscendC::Compares<int32_t, uint8_t, false>(propagate.template ReinterpretCast<uint8_t>(),
                                                  work, -1, AscendC::CMPMODE::EQ, 64, repeats, unary);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Min<int32_t, false>(lhs, lhs, rhs, 64, repeats, bin);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Compare<int32_t, uint8_t, false>(generate.template ReinterpretCast<uint8_t>(), lhs, rhs,
                                                 AscendC::CMPMODE::EQ, 64, repeats, bin);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds<int32_t, false>(rhs, work, 1, 64, repeats, unary);
        ScanShortRows<4, 4 * segment, false>(generate, propagate, lhs, keep);
        SelectFixed(output, address, propagate.template ReinterpretCast<uint8_t>(), rhs, work, repeats, bin);
        SyncStatic<AscendC::HardEvent::V_MTE3>();
        AscendC::DataCopy(result[offset], output.template ReinterpretCast<uint32_t>(), count);
    }
    SyncStatic<AscendC::HardEvent::MTE3_S>();
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201 && (!defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG == 0)
    asc_set_ctrl(savedCtrl);
#endif
}

// Both possible row counts are compile-time constants. Only the block
// index is needed to locate the first row in each tensor.
template <uint32_t kKey>
__aicore__ inline void RunFixedTile(GM_ADDR a, GM_ADDR b, GM_ADDR result)
{
    constexpr auto tile = bigint_fixed::tiles[kKey - BIGINTADDSUB_TPL_SCH_MODE_6];
    static_assert(tile.key == kKey && tile.batch % kBlockWords == 0, "invalid fixed tiling key");
    constexpr uint32_t groupRows = bigint_fixed::GroupRows(tile);
    static_assert(tile.batch % groupRows == 0 && tile.batch >= groupRows * tile.blocks,
                  "fixed schedule requires a whole row group for every core");
    constexpr uint32_t groups = tile.batch / groupRows;
    constexpr uint32_t smallRows = groups / tile.blocks * groupRows;
    constexpr uint32_t extraBlocks = groups % tile.blocks;
    constexpr uint32_t largeRows = smallRows + (extraBlocks ? groupRows : 0);
    static_assert(!tile.subtract || tile.words == 8, "unsupported fixed subtraction");
    const uint32_t block = AscendC::GetBlockIdx();
    const uint32_t extraBefore = block < extraBlocks ? block : extraBlocks;
    const uint32_t first = block * smallRows + extraBefore * groupRows;
    const uint32_t rows = block < extraBlocks ? largeRows : smallRows;
    AscendC::GlobalTensor<uint32_t> lhs, rhs, output;
    lhs.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(a) + first * tile.words, rows * tile.words);
    rhs.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(b) + first * tile.words, rows * tile.words);
    output.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(result) + first * (tile.words + 1),
                           rows * (tile.words + 1));
    if constexpr (tile.words == 128) {
        constexpr bool pair = smallRows > 64 && largeRows <= 128;
        static_assert(tile.capacityRows == 64 && (pair || (smallRows % 64 == 0 && largeRows % 64 == 0)),
                      "wide input requires whole stream tiles or a prefetched pair");
        RunWidePairs<pair, pair && smallRows != 2 * tile.capacityRows>(lhs, rhs, output, rows);
    } else if constexpr (tile.words == 3) {
        static_assert(largeRows == tile.capacityRows && smallRows % 128 == 0 &&
                      (largeRows == bigint_fixed::TripletSegmentRows(largeRows) ||
                       smallRows > bigint_fixed::TripletSegmentRows(largeRows)),
                      "triplets require nonempty segments of whole 128-row groups");
        RunTriplets<tile.capacityRows>(lhs, rhs, output, rows);
    } else if constexpr (tile.words == 1) {
        static_assert(smallRows % 64 == 0 && largeRows == tile.capacityRows, "invalid single-word block");
        RunSingleWordAdd<largeRows, true>(lhs, rhs, output, 0, rows);
    } else {
        static_assert(tile.words == 4 || tile.words == 8 || tile.words == 16, "unexpected streaming width");
        static_assert(tile.capacityRows % kBlockWords == 0 && smallRows * tile.words % 64 == 0 &&
                      largeRows * tile.words % 64 == 0, "stream must have whole vector repeats");
        constexpr bool hasTail = smallRows % tile.capacityRows != 0 || largeRows % tile.capacityRows != 0;
        constexpr uint32_t maxTiles = (largeRows + tile.capacityRows - 1) / tile.capacityRows;
        // A short block can have one less full tile. Splitting the two
        // ends still produces the same number of nonempty transfers.
        constexpr bool splitEnds = !tile.subtract && hasTail && maxTiles > 2;
        static_assert(smallRows > (maxTiles - 1) * tile.capacityRows ||
                      (splitEnds && tile.capacityRows >= 256 && smallRows == (maxTiles - 1) * tile.capacityRows),
                      "all blocks must have the same number of nonempty tiles");
        static_assert(!splitEnds || groupRows == 128,
                      "split stream edges need whole 128-row groups");
        RunFixedStream<tile.words, tile.subtract, tile.capacityRows, smallRows, largeRows>(lhs, rhs, output, rows);
    }
}

template <bool kSubtract, bool kPipelined, bool kSingleWordTile = false, bool kShortCompact = false>
class BigIntAddSub {
public:
    __aicore__ inline void Run(GM_ADDR a, GM_ADDR b, GM_ADDR result,
                              const BigIntAddSubTilingData &tilingData)
    {
        // The template fields carry input, row, and tile lengths in words.
        const uint32_t words = static_cast<uint32_t>(tilingData.blockFactor);
        const uint32_t batchSize = static_cast<uint32_t>(tilingData.totalNum) / words;
        const uint32_t tileRows = static_cast<uint32_t>(tilingData.ubFactor) / words;
        const uint32_t outWords = words + 1;
        const uint32_t block = AscendC::GetBlockIdx();
        const uint32_t blocks = AscendC::GetBlockNum();
        const uint32_t dmaGroups = (batchSize + kBlockWords - 1) / kBlockWords;
        const bool finerGroups = blocks > dmaGroups;
        // Prefer contiguous aligned reads when eight-row groups already fill the cores.
        const uint32_t rowGroup = finerGroups ? kBlockWords >> __builtin_ctz(outWords | kBlockWords) : kBlockWords;
        const uint32_t groups = finerGroups ? (batchSize + rowGroup - 1) / rowGroup : dmaGroups;
        const uint32_t groupsPerBlock = groups / blocks;
        const uint32_t extraGroups = groups % blocks;
        const bool hasExtraGroup = block < extraGroups;
        const uint32_t firstGroup = block * groupsPerBlock + (hasExtraGroup ? block : extraGroups);
        const uint32_t blockGroups = groupsPerBlock + hasExtraGroup;
        const uint32_t firstRow = firstGroup * rowGroup;
        const uint32_t end = (firstGroup + blockGroups) * rowGroup;
        const uint32_t endRow = end < batchSize ? end : batchSize;
        // An aligned output row needs only one row of scalar Gather offsets.
        const uint32_t shortTileThreshold = outWords % kBlockWords == 0 ? 192 : 512;
        const uint32_t vectorThreshold = tileRows < 16 ? shortTileThreshold : (words == 1 ? 32 : 128);
        const uint32_t blockWords = (endRow - firstRow) * words;
        const bool useVector = blockWords >= vectorThreshold;
        const bool alignedInput = firstRow * words % kBlockWords == 0;

        AscendC::GlobalTensor<uint32_t> aGlobal, bGlobal, resultGlobal;
        aGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(a), batchSize * words);
        bGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(b), batchSize * words);
        resultGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(result), batchSize * outWords);
        if constexpr (kSingleWordTile) {
            const uint32_t rowsPerCore = endRow - firstRow;
            if (words == 1 && rowsPerCore <= tileRows && alignedInput && rowsPerCore % kBlockWords == 0) {
                if (rowsPerCore >= 64 && rowsPerCore <= 128) {
                    RunSingleWordAdd<128>(aGlobal, bGlobal, resultGlobal, firstRow, rowsPerCore);
                    return;
                }
                if (rowsPerCore >= 1024 && rowsPerCore <= 2048) {
                    RunSingleWordAdd<2048>(aGlobal, bGlobal, resultGlobal, firstRow, rowsPerCore);
                    return;
                }
            }
        }
        if constexpr (kShortCompact) {
            const uint32_t rows = endRow - firstRow;
            const bool alignedTile = rows <= tileRows && alignedInput && rows % kBlockWords == 0;
            if (alignedTile && words == 3 && rows >= 1024 && rows <= 2048) {
                RunShortCompactAdd<3, 2048>(aGlobal, bGlobal, resultGlobal, firstRow, rows);
                return;
            }
            if (alignedTile && words == 4 && rows >= 1024 && rows <= 1728) {
                RunShortCompactAdd<4, 1728>(aGlobal, bGlobal, resultGlobal, firstRow, rows);
                return;
            }
            if (alignedTile && rows >= 32 && rows <= 256) {
                switch (words) {
                    case 3: RunShortCompactAdd<3>(aGlobal, bGlobal, resultGlobal, firstRow, rows); return;
                    case 4: RunShortCompactAdd<4>(aGlobal, bGlobal, resultGlobal, firstRow, rows); return;
                    case 8: RunShortCompactAdd<8>(aGlobal, bGlobal, resultGlobal, firstRow, rows); return;
                    case 16: RunShortCompactAdd<16>(aGlobal, bGlobal, resultGlobal, firstRow, rows); return;
                    default: break;
                }
            }
        }
        if (words >= 64 && words % kBlockWords == 0 && blockWords >= 512) {
            if constexpr (kPipelined) {
                if (endRow - firstRow > tileRows) {
                    RunPaddedPipeline<kSubtract>(aGlobal, bGlobal, resultGlobal, firstRow, endRow, tileRows, words);
                    return;
                }
            }
            RunPadded<kSubtract, false>(aGlobal, bGlobal, resultGlobal, firstRow, endRow, tileRows, words);
            return;
        }

        if constexpr (kPipelined) {
            if (useVector && endRow - firstRow > tileRows) {
                const uint32_t inputCapacity = RoundUpMask(tileRows * words);
                const uint32_t outputCapacity = tileRows * outWords;
                const uint32_t maskBytes = words == 1 ? 0 : (inputCapacity + 255) / 256 * 32;
                // Four input buffers, two limb arrays, one output, and its Gather offsets.
                const uint32_t ubBytes = (6 * inputCapacity + 2 * outputCapacity) * sizeof(uint32_t) + 2 * maskBytes;
                const uint32_t tableBytes = 3 * CarryTableStride(inputCapacity) * sizeof(int32_t);
                if (words <= 32 && (words & (words - 1)) != 0 && inputCapacity >= 1024 &&
                    ubBytes + tableBytes <= 192 * 1024) {
                    RunCompactPipeline<kSubtract, true>(aGlobal, bGlobal, resultGlobal, firstRow, endRow,
                                                        tileRows, words, alignedInput);
                    return;
                }
                if (ubBytes <= 192 * 1024) {
                    RunCompactPipeline<kSubtract>(aGlobal, bGlobal, resultGlobal, firstRow, endRow,
                                                  tileRows, words, alignedInput);
                    return;
                }
            }
        }

        AscendC::TPipe pipe;
        AscendC::TBuf<AscendC::TPosition::VECIN> aBuffer;
        AscendC::TBuf<AscendC::TPosition::VECIN> bBuffer;
        AscendC::TBuf<AscendC::TPosition::VECOUT> resultBuffer;
        const uint32_t inputCapacity = useVector && words > 1 ? RoundUpMask(tileRows * words) : tileRows * words;
        pipe.InitBuffer(aBuffer, inputCapacity * sizeof(uint32_t));
        pipe.InitBuffer(bBuffer, inputCapacity * sizeof(uint32_t));
        pipe.InitBuffer(resultBuffer, tileRows * outWords * sizeof(uint32_t));
        auto aLocal = aBuffer.Get<uint32_t>();
        auto bLocal = bBuffer.Get<uint32_t>();
        auto resultLocal = resultBuffer.Get<uint32_t>();

        VectorTile<kSubtract> vectorTile;
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201 && (!defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG == 0)
        uint64_t savedCtrl = 0;
        if (useVector) {
            // Keep the low 32 bits on integer overflow.
            savedCtrl = asc_get_ctrl();
            asc_set_ctrl(savedCtrl & ~(uint64_t{1} << 53));
        }
#endif
        for (uint32_t row = firstRow; row < endRow; row += tileRows) {
            const uint32_t remaining = endRow - row;
            const uint32_t rows = remaining < tileRows ? remaining : tileRows;
            const uint32_t inputCount = rows * words;
            const uint32_t outputCount = rows * outWords;

            if (alignedInput && inputCount % kBlockWords == 0) {
                AscendC::DataCopy(aLocal, aGlobal[row * words], inputCount);
                AscendC::DataCopy(bLocal, bGlobal[row * words], inputCount);
            } else {
                const AscendC::DataCopyExtParams copy{1, static_cast<uint32_t>(inputCount * sizeof(uint32_t)), 0, 0, 0};
                const AscendC::DataCopyPadExtParams<uint32_t> padding{false, 0, 0, 0};
                AscendC::DataCopyPad(aLocal, aGlobal[row * words], copy, padding);
                AscendC::DataCopyPad(bLocal, bGlobal[row * words], copy, padding);
            }

            if (useVector) {
                if (row == firstRow) {
                    vectorTile.Init(pipe, tileRows, words);
                }
                Sync<AscendC::HardEvent::MTE2_V>(pipe);
                vectorTile.Compute(pipe, aLocal, bLocal, resultLocal, rows, words);
                Sync<AscendC::HardEvent::V_MTE3>(pipe);
            } else {
                Sync<AscendC::HardEvent::MTE2_S>(pipe);
                ComputeScalar(aLocal, bLocal, resultLocal, rows, words);
                Sync<AscendC::HardEvent::S_MTE3>(pipe);
            }

            if (outputCount % kBlockWords == 0) {
                AscendC::DataCopy(resultGlobal[row * outWords], resultLocal, outputCount);
            } else {
                const AscendC::DataCopyExtParams copy{1, static_cast<uint32_t>(outputCount * sizeof(uint32_t)), 0, 0, 0};
                AscendC::DataCopyPad(resultGlobal[row * outWords], resultLocal, copy);
            }
            Sync<AscendC::HardEvent::MTE3_S>(pipe);
        }
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201 && (!defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG == 0)
        if (useVector) {
            asc_set_ctrl(savedCtrl);
        }
#endif
    }

private:
    __aicore__ inline void ComputeScalar(const AscendC::LocalTensor<uint32_t> &a,
                                         const AscendC::LocalTensor<uint32_t> &b,
                                         const AscendC::LocalTensor<uint32_t> &result,
                                         uint32_t rows, uint32_t words)
    {
        if (words == 1) {
            auto lhs = a.template ReinterpretCast<int32_t>();
            auto rhs = b.template ReinterpretCast<int32_t>();
            auto paired = result.template ReinterpretCast<uint64_t>();
            for (uint32_t row = 0; row < rows; ++row) {
                const int64_t x = lhs.GetValue(row);
                const int64_t y = rhs.GetValue(row);
                const int64_t sum = kSubtract ? x - y : x + y;
                paired.SetValue(row, static_cast<uint64_t>(sum));
            }
            return;
        }
        // Subtraction uses A + ~B + 1 in the sign-extended width.
        constexpr uint32_t rhsMask = kSubtract ? UINT32_MAX : 0u;
        uint32_t src = 0;
        uint32_t dst = 0;
        for (uint32_t row = 0; row < rows; ++row) {
            uint32_t carry = kSubtract ? 1u : 0u;
            uint32_t lhs = 0;
            uint32_t rhs = 0;
            // Group UB reads and stores around the dependent carry chain.
            uint32_t word = 0;
            for (; word + 4 <= words; word += 4) {
                const uint32_t left0 = a.GetValue(src);
                const uint32_t left1 = a.GetValue(src + 1);
                const uint32_t left2 = a.GetValue(src + 2);
                lhs = a.GetValue(src + 3);
                const uint32_t right0 = b.GetValue(src) ^ rhsMask;
                const uint32_t right1 = b.GetValue(src + 1) ^ rhsMask;
                const uint32_t right2 = b.GetValue(src + 2) ^ rhsMask;
                rhs = b.GetValue(src + 3) ^ rhsMask;
                const uint64_t sum0 = static_cast<uint64_t>(left0) + right0 + carry;
                const uint64_t sum1 = static_cast<uint64_t>(left1) + right1 + (sum0 >> 32);
                const uint64_t sum2 = static_cast<uint64_t>(left2) + right2 + (sum1 >> 32);
                const uint64_t sum3 = static_cast<uint64_t>(lhs) + rhs + (sum2 >> 32);
                carry = sum3 >> 32;
                result.SetValue(dst, static_cast<uint32_t>(sum0));
                result.SetValue(dst + 1, static_cast<uint32_t>(sum1));
                result.SetValue(dst + 2, static_cast<uint32_t>(sum2));
                result.SetValue(dst + 3, static_cast<uint32_t>(sum3));
                src += 4;
                dst += 4;
            }
            for (; word < words; ++word) {
                lhs = a.GetValue(src);
                rhs = b.GetValue(src) ^ rhsMask;
                ++src;
                const uint64_t sum = static_cast<uint64_t>(lhs) + rhs + carry;
                carry = static_cast<uint32_t>(sum >> 32);
                result.SetValue(dst++, static_cast<uint32_t>(sum));
            }
            // The last loaded limbs determine the sign extensions of both summands.
            result.SetValue(dst++, carry - (lhs >> 31) - (rhs >> 31));
        }
    }
};
} // namespace

template <uint32_t schMode>
__global__ __aicore__ void big_int_add_sub(GM_ADDR a, GM_ADDR b, GM_ADDR result,
                                        GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(BigIntAddSubTilingData);
    if constexpr (schMode >= BIGINTADDSUB_TPL_SCH_MODE_6 && schMode <= BIGINTADDSUB_TPL_SCH_MODE_18) {
        RunFixedTile<schMode>(a, b, result);
        return;
    }
    if constexpr (schMode == BIGINTADDSUB_TPL_SCH_MODE_19) {
        RunTinyWordAdd(a, b, result, 3);
        return;
    }
    if constexpr (schMode == BIGINTADDSUB_TPL_SCH_MODE_20 || schMode == BIGINTADDSUB_TPL_SCH_MODE_21) {
        AscendC::GlobalTensor<uint32_t> lhs, rhs, output;
        lhs.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(a), 4 * 128);
        rhs.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(b), 4 * 128);
        output.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(result), 4 * 129);
        RunTinyWide<schMode == BIGINTADDSUB_TPL_SCH_MODE_21>(lhs, rhs, output);
        return;
    }
    GET_TILING_DATA_WITH_STRUCT(BigIntAddSubTilingData, tilingData, tiling);
    if constexpr (schMode == 4) {
        if (tilingData.blockFactor == 1 && tilingData.totalNum > 0 && tilingData.totalNum <= 4) {
            RunTinyWordAdd(a, b, result, tilingData.totalNum);
            return;
        }
        if (tilingData.blockFactor == 1 && tilingData.totalNum % kBlockWords == 0 &&
            tilingData.ubFactor >= 64 && tilingData.ubFactor <= 4096) {
            RunSingleWordAddTiles(a, b, result, tilingData);
            return;
        }
    }
    BigIntAddSub<schMode == 1 || schMode == 3, schMode == 2 || schMode == 3, schMode == 4, schMode == 5> op;
    op.Run(a, b, result, tilingData);
}

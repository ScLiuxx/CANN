/*!
 * \file test_big_int_add_sub.cpp
 * \brief BigIntAddSub kernel UT
 */

#include "big_int_add_sub_tiling.h"
#include "../../../op_kernel/big_int_add_sub.cpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "gtest/gtest.h"

namespace {

// Fixed kernels use the partition compiled into the key, even when a
// test launches only the first block. Size its GM buffers accordingly.
template <uint32_t key>
constexpr bigint_fixed::Tile FixedTile()
{
    constexpr auto tile = bigint_fixed::tiles[key - BIGINTADDSUB_TPL_SCH_MODE_6];
    static_assert(tile.key == key, "unexpected fixed tile");
    return tile;
}

template <uint32_t key>
constexpr uint32_t FirstBlockRows()
{
    constexpr auto tile = FixedTile<key>();
    constexpr uint32_t group = bigint_fixed::GroupRows(tile);
    return ((tile.batch / group + tile.blocks - 1) / tile.blocks) * group;
}

using GmBuffer = std::unique_ptr<uint8_t, decltype(&AscendC::GmFree)>;

GmBuffer AllocateGm(size_t bytes)
{
    return GmBuffer(static_cast<uint8_t*>(AscendC::GmAlloc(bytes)), AscendC::GmFree);
}

template <bool kPipelined = false, bool kSingleWordTile = false, uint32_t kFixedKey = 0>
std::vector<uint32_t> RunKernel(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b,
                                uint32_t batchSize, uint32_t words, uint32_t tileRows,
                                uint32_t numBlocks, bool subtract)
{
    const size_t inputBytes = a.size() * sizeof(uint32_t);
    std::vector<uint32_t> result(static_cast<size_t>(batchSize) * (words + 1));
    const size_t resultBytes = result.size() * sizeof(uint32_t);
    auto aGm = AllocateGm(inputBytes);
    auto bGm = AllocateGm(inputBytes);
    auto resultGm = AllocateGm(resultBytes);
    auto workspaceGm = AllocateGm(32);
    auto tilingGm = AllocateGm(sizeof(BigIntAddSubTilingData));
    std::memcpy(aGm.get(), a.data(), inputBytes);
    std::memcpy(bGm.get(), b.data(), inputBytes);

    const BigIntAddSubTilingData tiling{batchSize * words, words, tileRows * words};
    std::memcpy(tilingGm.get(), &tiling, sizeof(tiling));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    if (subtract && kFixedKey == 0) {
        constexpr uint32_t key = kPipelined ? 3 : 1;
        ICPU_SET_TILING_KEY(key);
        ICPU_RUN_KF((big_int_add_sub<key>), numBlocks,
                    aGm.get(), bGm.get(), resultGm.get(), workspaceGm.get(), tilingGm.get());
    } else {
        constexpr uint32_t key = kFixedKey != 0 ? kFixedKey : (kSingleWordTile ? 4 : (kPipelined ? 2 : 0));
        ICPU_SET_TILING_KEY(key);
        ICPU_RUN_KF((big_int_add_sub<key>), numBlocks,
                    aGm.get(), bGm.get(), resultGm.get(), workspaceGm.get(), tilingGm.get());
    }

    EXPECT_EQ(std::memcmp(aGm.get(), a.data(), inputBytes), 0);
    EXPECT_EQ(std::memcmp(bGm.get(), b.data(), inputBytes), 0);
    std::memcpy(result.data(), resultGm.get(), resultBytes);
    return result;
}

}  // namespace

TEST(BigIntAddSubKernelTest, Sample)
{
    const char* sampleDir = std::getenv("SAMPLE_DIR");
    ASSERT_NE(sampleDir, nullptr);
    const std::string root(sampleDir);
    std::vector<uint32_t> a(3);
    std::vector<uint32_t> b(3);
    const auto bytes = static_cast<std::streamsize>(a.size() * sizeof(uint32_t));
    std::ifstream aFile(root + "/input/a.bin", std::ios::binary);
    std::ifstream bFile(root + "/input/b.bin", std::ios::binary);
    ASSERT_TRUE(aFile.read(reinterpret_cast<char*>(a.data()), bytes));
    ASSERT_TRUE(bFile.read(reinterpret_cast<char*>(b.data()), bytes));

    const auto result = RunKernel<false, true>(a, b, 3, 1, 8, 1, false);
    const auto resultBytes = static_cast<std::streamsize>(result.size() * sizeof(uint32_t));
    std::ofstream resultFile(root + "/output/result.bin", std::ios::binary);
    ASSERT_TRUE(resultFile.write(reinterpret_cast<const char*>(result.data()), resultBytes));
}

TEST(BigIntAddSubKernelTest, SingleWordAddWithPartialTile)
{
    constexpr uint32_t batchSize = 207;
    constexpr std::array<int32_t, 5> values{INT32_MIN, -1, 0, 1, INT32_MAX};
    std::vector<uint32_t> a(batchSize);
    std::vector<uint32_t> b(batchSize);
    std::vector<uint32_t> expected(2 * batchSize);
    for (uint32_t row = 0; row < batchSize; ++row) {
        const int32_t left = values[row % values.size()];
        const int32_t right = values[(row / values.size()) % values.size()];
        a[row] = static_cast<uint32_t>(left);
        b[row] = static_cast<uint32_t>(right);
        const uint64_t sum = static_cast<uint64_t>(static_cast<int64_t>(left) + right);
        expected[2 * row] = static_cast<uint32_t>(sum);
        expected[2 * row + 1] = static_cast<uint32_t>(sum >> 32);
    }
    // The first core can use aligned DMA, and the second core has a partial block.
    const auto actual = RunKernel<false, true>(a, b, batchSize, 1, 104, 2, false);
    EXPECT_EQ(actual, expected);
}

TEST(BigIntAddSubKernelTest, AddAcrossWordsTilesAndBlocks)
{
    constexpr uint32_t allOnes = UINT32_MAX;
    constexpr uint32_t signBit = 0x80000000U;
    struct Case {
        std::array<uint32_t, 3> left;
        std::array<uint32_t, 3> right;
        std::array<uint32_t, 4> result;
    };
    constexpr Case cases[] = {
        {{allOnes, allOnes, 0}, {1, 0, 0}, {0, 0, 1, 0}},
        {{allOnes, allOnes, allOnes}, {1, 0, 0}, {0, 0, 0, 0}},
        {{0, 0, signBit}, {0, 0, signBit}, {0, 0, 0, allOnes}},
        {{allOnes, allOnes, signBit - 1}, {1, 0, 0}, {0, 0, signBit, 0}},
        {{allOnes, allOnes, allOnes}, {allOnes, allOnes, allOnes}, {allOnes - 1, allOnes, allOnes, allOnes}},
    };

    constexpr uint32_t batchSize = 25;
    std::vector<uint32_t> a;
    std::vector<uint32_t> b;
    std::vector<uint32_t> expected;
    for (uint32_t row = 0; row < batchSize; ++row) {
        const auto& example = cases[row % std::size(cases)];
        a.insert(a.end(), example.left.begin(), example.left.end());
        b.insert(b.end(), example.right.begin(), example.right.end());
        expected.insert(expected.end(), example.result.begin(), example.result.end());
    }

    EXPECT_EQ(RunKernel(a, b, batchSize, 3, 8, 2, false), expected);
}

TEST(BigIntAddSubKernelTest, SubtractAtMaximumWidth)
{
    constexpr uint32_t allOnes = UINT32_MAX;
    constexpr uint32_t signBit = 0x80000000U;
    constexpr uint32_t words = 128;
    constexpr uint32_t resultWords = words + 1;
    constexpr uint32_t batchSize = 17;
    std::vector<uint32_t> a(batchSize * words);
    std::vector<uint32_t> b(batchSize * words);
    std::vector<uint32_t> expected(batchSize * resultWords);
    for (uint32_t row = 0; row < batchSize; ++row) {
        auto left = a.begin() + row * words;
        auto right = b.begin() + row * words;
        auto result = expected.begin() + row * resultWords;
        switch (row % 5) {
            case 0:
                left[words - 1] = 1;
                right[0] = 1;
                std::fill_n(result, words - 1, allOnes);
                break;
            case 1:
                right[0] = 1;
                std::fill_n(result, resultWords, allOnes);
                break;
            case 2:
                left[words - 1] = signBit;
                right[0] = 1;
                std::fill_n(result, resultWords, allOnes);
                result[words - 1] = signBit - 1;
                break;
            case 3:
                std::fill_n(left, words, allOnes);
                left[words - 1] = signBit - 1;
                right[words - 1] = signBit;
                std::fill_n(result, words, allOnes);
                break;
            default:
                std::fill_n(left, words, allOnes);
                std::fill_n(right, words, allOnes);
                break;
        }
    }

    EXPECT_EQ(RunKernel(a, b, batchSize, words, 8, 2, true), expected);
}

TEST(BigIntAddSubKernelTest, LargeTilesMatchSignedReference)
{
    constexpr uint32_t allOnes = UINT32_MAX;
    constexpr uint32_t signBit = 0x80000000U;
    constexpr uint32_t tileBytes = 64 * 1024;
    for (uint32_t words : {1u, 2u, 3u, 6u, 7u, 8u, 12u, 15u, 16u, 31u, 32u, 63u, 64u, 65u, 127u, 128u}) {
        const uint32_t tileRows = std::min(72u, (tileBytes / (4 * (3 * words + 1))) / 8 * 8);
        const uint32_t batchSize = 3 * tileRows - 5;
        const uint32_t resultWords = words + 1;
        std::vector<uint32_t> a(batchSize * words);
        std::vector<uint32_t> b(batchSize * words);
        std::mt19937 random(words);
        for (uint32_t row = 0; row < batchSize; ++row) {
            auto left = a.begin() + row * words;
            auto right = b.begin() + row * words;
            switch (row % 8) {
                case 0:
                    std::fill_n(left, words, allOnes);
                    right[0] = 1;
                    break;
                case 1:
                    right[0] = 1;
                    break;
                case 2:
                    std::fill_n(left, words, allOnes);
                    left[words - 1] = signBit - 1;
                    right[0] = 1;
                    break;
                case 3:
                    left[words - 1] = signBit;
                    right[0] = 1;
                    break;
                case 4:
                    left[words - 1] = right[words - 1] = signBit;
                    break;
                case 5:
                    std::fill_n(left, words, allOnes);
                    left[words - 1] = signBit - 1;
                    right[words - 1] = signBit;
                    break;
                case 6:
                    std::generate_n(left, words, [&] { return random(); });
                    std::generate_n(right, words, [&] { return random(); });
                    break;
                default:
                    std::generate_n(left, words, [&] { return random(); });
                    std::copy_n(left, words, right);
                    break;
            }
        }

        for (bool subtract : {false, true}) {
            SCOPED_TRACE(testing::Message() << "words=" << words << ", subtract=" << subtract);
            std::vector<uint32_t> expected(batchSize * resultWords);
            for (uint32_t row = 0; row < batchSize; ++row) {
                const auto left = a.begin() + row * words;
                const auto right = b.begin() + row * words;
                auto result = expected.begin() + row * resultWords;
                uint64_t transfer = 0;
                for (uint32_t word = 0; word <= words; ++word) {
                    const uint64_t lhs = word < words ? left[word] : 0u - (left[words - 1] >> 31);
                    const uint64_t rhs = word < words ? right[word] : 0u - (right[words - 1] >> 31);
                    const uint64_t rhsWithTransfer = rhs + transfer;
                    if (subtract) {
                        result[word] = static_cast<uint32_t>(lhs - rhsWithTransfer);
                        transfer = lhs < rhsWithTransfer;
                    } else {
                        const uint64_t sum = lhs + rhsWithTransfer;
                        result[word] = static_cast<uint32_t>(sum);
                        transfer = sum >> 32;
                    }
                }
            }
            EXPECT_EQ(RunKernel(a, b, batchSize, words, tileRows, 1, subtract), expected);
            if (words == 6 || words == 12 || words == 128) {
                EXPECT_EQ(RunKernel<true>(a, b, batchSize, words, tileRows, 1, subtract), expected);
            }
            if (!subtract && (words == 3 || words == 4 || words == 8 || words == 16)) {
                const uint32_t alignedRows = batchSize / 8 * 8;
                const std::vector<uint32_t> alignedA(a.begin(), a.begin() + alignedRows * words);
                const std::vector<uint32_t> alignedB(b.begin(), b.begin() + alignedRows * words);
                const std::vector<uint32_t> alignedExpected(expected.begin(),
                    expected.begin() + alignedRows * resultWords);
                const auto singleTile = RunKernel<false, false, 5>(alignedA, alignedB, alignedRows, words,
                                                                   alignedRows, 1, false);
                EXPECT_EQ(singleTile, alignedExpected);
            }
        }
    }
}

TEST(BigIntAddSubKernelTest, FixedWordAddAtBlockBoundaries)
{
    constexpr auto tile = FixedTile<6>();
    constexpr uint32_t rows = tile.batch;
    const int32_t values[] = {INT32_MIN, INT32_MAX, -1, 0, 1, -65536, 65535};
    std::vector<uint32_t> a(rows), b(rows), expected(rows * 2);
    for (uint32_t i = 0; i < rows; ++i) {
        const int32_t left = values[i % 7];
        const int32_t right = values[(i / 7) % 7];
        a[i] = static_cast<uint32_t>(left);
        b[i] = static_cast<uint32_t>(right);
        const int64_t sum = static_cast<int64_t>(left) + right;
        expected[2 * i] = static_cast<uint32_t>(sum);
        expected[2 * i + 1] = sum < 0 ? UINT32_MAX : 0;
    }
    EXPECT_EQ((RunKernel<false, false, 6>(a, b, rows, 1, tile.capacityRows, tile.blocks, false)), expected);
}

TEST(BigIntAddSubKernelTest, WideCarryGroupBoundaries)
{
    constexpr uint32_t words = 128;
    constexpr uint32_t rows = 345;
    std::vector<uint32_t> a(rows * words), b(rows * words), expected(rows * (words + 1));
    // One core gets whole eight-row groups, the last core gets a partial group.
    // Cycle the generating word through the 32-, 64- and 96-limb boundaries.
    const uint32_t starts[] = {0, 30, 31, 32, 62, 63, 64, 94, 95, 96, 126, 127};
    for (uint32_t row = 0; row < rows; ++row) {
        const uint32_t start = starts[row % 12];
        const uint32_t stop = (row % 3 == 0 && start < 96) ? 96 : words;
        uint64_t carry = 0;
        for (uint32_t w = 0; w < words; ++w) {
            const uint32_t i = row * words + w;
            a[i] = w >= start && w < stop ? UINT32_MAX : 0;
            b[i] = w == start ? 1 : 0;
            if (w + 1 == words && row % 4 == 0) {
                b[i] = 0x80000000u;
            }
            const uint64_t sum = static_cast<uint64_t>(a[i]) + b[i] + carry;
            expected[row * (words + 1) + w] = static_cast<uint32_t>(sum);
            carry = sum >> 32;
        }
        const uint32_t top = (row + 1) * words - 1;
        expected[row * (words + 1) + words] = static_cast<uint32_t>(carry) - (a[top] >> 31) - (b[top] >> 31);
    }
    EXPECT_EQ(RunKernel<true>(a, b, rows, words, 80, 2, false), expected);

    constexpr uint32_t fixedRows = FirstBlockRows<14>();
    static_assert(fixedRows <= rows, "wide test requires a full block of input");
    a.resize(fixedRows * words);
    b.resize(fixedRows * words);
    expected.resize(fixedRows * (words + 1));
    EXPECT_EQ((RunKernel<false, false, 14>(a, b, fixedRows, words, FixedTile<14>().capacityRows, 1, false)), expected);
}

TEST(BigIntAddSubKernelTest, WideStreamingRowIsolation)
{
    // The first block uses both input slots thirteen times.
    constexpr uint32_t rows = FirstBlockRows<15>();
    constexpr uint32_t words = 128;
    std::vector<uint32_t> a(rows * words), b(rows * words), expected(rows * (words + 1));
    for (uint32_t row = 0; row < rows; ++row) {
        const uint32_t input = row * words;
        const uint32_t output = row * (words + 1);
        // Seven cases rotate across every 16-row bias segment and 64-row tile.
        switch (row % 7) {
            case 0:
                // -1 + 1 sends a carry through the entire row.
                std::fill_n(a.begin() + input, words, UINT32_MAX);
                b[input] = 1;
                break;
            case 1:
                // A zero row must not receive any part of the previous carry.
                break;
            case 2:
                a[input + words - 1] = 0x80000000u;
                b[input + words - 1] = 0x80000000u;
                expected[output + words] = UINT32_MAX;
                break;
            case 3:
                // Max + 1 sets the high input-width bit, with positive extension.
                std::fill_n(a.begin() + input, words - 1, UINT32_MAX);
                a[input + words - 1] = INT32_MAX;
                b[input] = 1;
                expected[output + words - 1] = 0x80000000u;
                break;
            case 4:
                // Min + (-1) clears that bit and still has negative extension.
                a[input + words - 1] = 0x80000000u;
                std::fill_n(b.begin() + input, words, UINT32_MAX);
                std::fill_n(expected.begin() + output, words - 1, UINT32_MAX);
                expected[output + words - 1] = INT32_MAX;
                expected[output + words] = UINT32_MAX;
                break;
            default:
                a[input] = row;
                b[input] = row;
                expected[output] = 2 * row;
                break;
        }
    }
    EXPECT_EQ((RunKernel<false, false, 15>(a, b, rows, words, FixedTile<15>().capacityRows, 1, false)), expected);
}

TEST(BigIntAddSubKernelTest, TripletSignAndTileBoundaries)
{
    constexpr uint32_t rows = FirstBlockRows<12>();
    std::vector<uint32_t> a(3 * rows), b(3 * rows), expected(4 * rows);
    for (uint32_t row = 0; row < rows; ++row) {
        // Rotate the first generated carry across every limb.
        const uint32_t first = row % 3;
        std::fill_n(a.begin() + row * 3 + first, 3 - first, UINT32_MAX);
        b[row * 3 + first] = 1;
        if (row % 5 == 0) {
            a[row * 3 + 2] = INT32_MAX;
            expected[row * 4 + 2] = 0x80000000u;
        }
    }
    // Check cancellation and positive overflow on opposite sides of
    // the boundary where the two segments reuse the widening buffer.
    constexpr auto segment = bigint_fixed::TripletSegmentRows(FixedTile<12>().capacityRows);
    static_assert(segment < rows && rows < 2 * segment, "expected a shorter second triplet segment");
    std::fill_n(a.begin() + (segment - 1) * 3, 6, UINT32_MAX);
    std::fill_n(b.begin() + (segment - 1) * 3, 6, 0u);
    std::fill_n(expected.begin() + (segment - 1) * 4, 8, 0u);
    b[(segment - 1) * 3] = 1;  // -1 + 1
    a[segment * 3 + 2] = INT32_MAX;
    b[segment * 3] = 1;        // INT96_MAX + 1
    expected[segment * 4 + 2] = 0x80000000u;
    EXPECT_EQ((RunKernel<false, false, 12>(a, b, rows, 3, rows, 1, false)), expected);
}

namespace {
// Launch a prefix of complete blocks, including shorter blocks when testing the whole batch.
template <uint32_t key>
void CheckFixedBlock(uint32_t rows, uint32_t words, uint32_t tileRows, bool subtract, uint32_t blocks = 1)
{
    SCOPED_TRACE(testing::Message() << "key=" << key);
    std::mt19937 random(12345 + key);
    std::vector<uint32_t> a(rows * words), b(rows * words), expected(rows * (words + 1));
    for (uint32_t row = 0; row < rows; ++row) {
        const uint32_t begin = row * words;
        if (row % 4 == 0) {
            // Propagate through every limb and then check an untouched zero row.
            std::fill_n(a.begin() + begin, words, subtract ? 0u : UINT32_MAX);
            b[begin] = 1;
        } else if (row % 4 == 2) {
            a[begin + words - 1] = b[begin + words - 1] = 0x80000000u;
        } else if (row % 8 == 5) {
            // At the top limb a propagated carry/borrow changes the extension.
            // Alternate the same top words with and without a carry from below.
            std::fill_n(a.begin() + begin, words, subtract ? 0u : UINT32_MAX);
            b[begin] = (row >> 3) & 1u;
        } else if (row % 4 == 3) {
            std::generate_n(a.begin() + begin, words, [&] { return random(); });
            std::generate_n(b.begin() + begin, words, [&] { return random(); });
        }
        if constexpr (key == 12 || key == 13 || key == 14 || key == 15 || key == 16 || key == 17 || key == 18) {
            // Exercise both sides of the DMA boundaries. The wide pairs
            // can start on an eight-row boundary, the long wide stream on 64.
            constexpr uint32_t group = key == 14 ? 8 : (key == 15 || key == 17 ? 64 : 128);
            if ((row + 1) % group == 0) {
                std::fill_n(a.begin() + begin, words, subtract ? 0u : UINT32_MAX);
                std::fill_n(b.begin() + begin, words, 0u);
                a[begin + words - 1] = subtract ? 0x80000000u : 0x7fffffffu;
                b[begin] = 1;
            } else if (row % group == 0) {
                std::fill_n(a.begin() + begin, words, 0u);
                std::fill_n(b.begin() + begin, words, 0u);
            }
        }
        if constexpr (key == 7) {
            // Distinct overflows around the start and midpoint of each block.
            const uint32_t segment = tileRows / 2;
            if (row % segment == 0) {
                a[begin] = 0x80000000u;
                b[begin] = UINT32_MAX - row;
            } else if ((row + 1) % segment == 0) {
                a[begin] = 0x7fffffffu;
                b[begin] = row + 1;
            }
        }
        uint64_t carry = subtract;
        for (uint32_t j = 0; j <= words; ++j) {
            const uint32_t left = j < words ? a[begin + j] : 0u - (a[begin + words - 1] >> 31);
            const uint32_t right = j < words ? b[begin + j] : 0u - (b[begin + words - 1] >> 31);
            carry += static_cast<uint64_t>(left) + (subtract ? ~right : right);
            expected[row * (words + 1) + j] = static_cast<uint32_t>(carry);
            carry >>= 32;
        }
    }
    const auto actual = RunKernel<false, false, key>(a, b, rows, words, tileRows, blocks, subtract);
    ASSERT_EQ(actual.size(), expected.size());
    const auto mismatch = std::mismatch(actual.begin(), actual.end(), expected.begin());
    if (mismatch.first != actual.end()) {
        const auto i = mismatch.first - actual.begin();
        ADD_FAILURE() << "row=" << i / (words + 1) << " word=" << i % (words + 1)
                      << " got=" << *mismatch.first << " expected=" << *mismatch.second;
    }
}

template <uint32_t key>
void CheckFixedSchedule(bool fullBatch = false)
{
    constexpr auto tile = FixedTile<key>();
    CheckFixedBlock<key>(fullBatch ? tile.batch : FirstBlockRows<key>(), tile.words,
                         tile.capacityRows, tile.subtract, fullBatch ? tile.blocks : 1);
}
} // namespace

TEST(BigIntAddSubKernelTest, TinyFixedBatches)
{
    // The short scalar loop is also used when a neighbouring batch
    // takes the general single-word tiling path.
    for (uint32_t rows = 1; rows <= 4; ++rows) {
        CheckFixedBlock<4>(rows, 1, 8, false);
    }
    CheckFixedBlock<19>(3, 1, 8, false);
    const std::vector<uint32_t> a{0x7fffffffu, 0x80000000u, 0xffffffffu};
    const std::vector<uint32_t> b{1, 1, 0xfffffffeu};
    const std::vector<uint32_t> expected{0x80000000u, 0, 0x80000001u, UINT32_MAX, 0xfffffffdu, UINT32_MAX};
    EXPECT_EQ((RunKernel<false, false, 19>(a, b, 3, 1, 8, 1, false)), expected);
    CheckFixedBlock<20>(4, 128, 8, false, 4);
    CheckFixedBlock<21>(4, 128, 8, true, 4);
}

TEST(BigIntAddSubKernelTest, PackedFixedRows)
{
    CheckFixedSchedule<6>(true);
    CheckFixedSchedule<7>(true);
    CheckFixedSchedule<8>(true);
    CheckFixedSchedule<9>(true);
    CheckFixedSchedule<10>(true);
    CheckFixedSchedule<11>(true);
    CheckFixedSchedule<12>(true);
    CheckFixedSchedule<13>(true);
    // Cover both block sizes and the transition to the shorter blocks.
    CheckFixedSchedule<14>(true);
    CheckFixedSchedule<15>();
    CheckFixedSchedule<16>(true);
    CheckFixedSchedule<17>(true);
    CheckFixedSchedule<18>();
}

TEST(BigIntAddSubKernelTest, TinyWideRowsStopCarries)
{
    constexpr uint32_t words = 128;
    std::vector<uint32_t> a(4 * words), b(4 * words), expected(4 * (words + 1));
    // Borrow from every limb of zero, with the following row untouched.
    b[0] = b[2 * words] = 1;
    std::fill_n(expected.begin(), words + 1, UINT32_MAX);
    std::fill_n(expected.begin() + 2 * (words + 1), words + 1, UINT32_MAX);
    EXPECT_EQ((RunKernel<false, false, 21>(a, b, 4, words, 8, 4, true)), expected);
    // -1 + -1 generates successive carries even in the sign extension.
    std::fill_n(a.begin(), words, UINT32_MAX);
    std::fill_n(b.begin(), words, UINT32_MAX);
    b[2 * words] = 0;
    expected[0] = UINT32_MAX - 1;
    std::fill_n(expected.begin() + 2 * (words + 1), words + 1, 0);
    EXPECT_EQ((RunKernel<false, false, 20>(a, b, 4, words, 8, 4, false)), expected);
}

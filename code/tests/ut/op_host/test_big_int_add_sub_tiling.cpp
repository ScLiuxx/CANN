#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "big_int_add_sub_tiling_data.h"
#include "infershape_case_executor.h"
#include "tiling_case_executor.h"

namespace BigIntAddSubUT {
namespace {
constexpr char kOpName[] = "BigIntAddSub";

struct CompileInfo {};

struct TilingCase {
    const char* name;
    int64_t batchSize;
    int64_t words;
    const char* mode;
    uint64_t availableCores;
    uint64_t ubSize;
    size_t expectedBlocks;
    uint32_t expectedTileRows;
    int64_t expectedKey;
};

constexpr TilingCase kTilingCases[] = {
    {"DefaultAdd", 3, 1, nullptr, 64, 262144, 1, 8, 19},
    {"TinyNeighbor", 4, 1, "add", 40, 196608, 1, 8, 4},
    {"TinyWideAdd", 4, 128, "add", 40, 196608, 4, 8, 20},
    {"TinyWideSub", 4, 128, "sub", 40, 196608, 4, 8, 21},
    {"TinyWideOneRowPerCore", 4, 128, "add", 4, 4096, 4, 8, 20},
    {"TinyWideFewerCores", 4, 128, "sub", 3, 196608, 1, 8, 1},
    {"WideTwoTilesFewerCores", 4096, 128, "add", 31, 196608, 31, 80, 2},
    {"SixteenWordFewerCores", 4096, 16, "add", 15, 196608, 15, 280, 0},
    {"ExplicitAdd", 8, 2, "add", 64, 262144, 1, 8, 0},
    {"SubWithPartialGroup", 17, 127, "sub", 64, 262144, 17, 8, 1},
    {"ReducedUnifiedBuffer", 96, 128, "sub", 2, 25000, 2, 8, 1},
    {"AdjacentBatchUsesGenericTiling", 4095, 3, "add", 40, 196608, 40, 104, 0},
    {"FixedShapeSubtractUsesGenericTiling", 4096, 3, "sub", 40, 196608, 40, 104, 1},
    {"FixedWord1024", 4096, 1, "add", 40, 196608, 4, 1024, 6},
    {"FixedWord4096", 65536, 1, nullptr, 48, 196608, 16, 4096, 7},
    {"SingleWordReducedUb", 65536, 1, "add", 40, 131584, 16, 4096, 7},
    {"SingleWordUbFallback", 65536, 1, "add", 40, 131552, 40, 1640, 4},
    {"SingleWordMinCores", 4096, 1, "add", 4, 33280, 4, 1024, 6},
    {"SingleWordFewerCores", 4096, 1, "add", 3, 196608, 3, 1368, 4},
    {"FixedThreeWordTile", 4096, 3, "add", 40, 196608, 8, 512, 8},
    {"FixedFourWordTile", 4096, 4, "add", 40, 196608, 16, 256, 9},
    {"TripletShortFit", 4096, 3, "add", 8, 29184, 8, 512, 8},
    {"TripletShortMissingBlock", 4096, 3, "add", 8, 29152, 8, 512, 0},
    {"TripletShortFewerCores", 4096, 3, "add", 7, 196608, 7, 592, 0},
    {"FourShortFit", 4096, 4, "add", 16, 33792, 16, 256, 9},
    {"FourShortMissingBlock", 4096, 4, "add", 16, 33760, 16, 256, 5},
    {"FourShortFewerCores", 4096, 4, "add", 15, 196608, 15, 280, 0},
    {"CompactOneTile", 4096, 8, "add", 40, 196608, 16, 256, 10},
    {"CompactOneTileMinimumCores", 4096, 8, "add", 16, 54272, 16, 256, 10},
    {"CompactOneTileMissingBlock", 4096, 8, "add", 16, 54240, 16, 256, 5},
    {"CompactFallbackFits", 4096, 8, "add", 16, 51840, 16, 256, 5},
    {"CompactFallbackMissingBlock", 4096, 8, "add", 16, 51808, 16, 256, 0},
    {"CompactOneTileFewerCores", 4096, 8, "add", 15, 196608, 15, 280, 0},
    {"SixteenWordOneTile", 4096, 16, "add", 40, 196608, 16, 256, 11},
    // An adjacent batch skips fixed dispatch but still fits the compact kernels.
    {"TripletCompactFallback", 65528, 3, "add", 39, 196608, 39, 1688, 5},
    {"FourPrefetchCompactFallback", 65528, 4, "add", 39, 196608, 39, 1688, 5},
    {"ThreeWordTiling", 65536, 3, "add", 40, 196608, 20, 3328, 12},
    {"FourWordTiling", 65536, 4, "add", 48, 196608, 24, 1536, 13},
    {"TripletExactFit", 65536, 3, "add", 40, 146944, 20, 3328, 12},
    {"TripletMissingBlock", 65536, 3, "add", 40, 146912, 40, 1632, 0},
    {"FourPrefetchExactFit", 65536, 4, "add", 40, 187392, 24, 1536, 13},
    {"FourPrefetchMissingBlock", 65536, 4, "add", 40, 187360, 40, 1640, 5},
    {"FourCompactExactFit", 65536, 4, "add", 40, 181568, 40, 1640, 5},
    {"FourCompactMissingBlock", 65536, 4, "add", 40, 181536, 40, 1256, 2},
    {"FourPrefetchMinimumCores", 65536, 4, "add", 24, 196608, 24, 1536, 13},
    {"SingleWordWithFewerCores", 65536, 1, "add", 15, 196608, 15, 4376, 0},
    {"CompactPrefetch", 65536, 8, "add", 40, 196608, 32, 896, 16},
    {"WideTwoTiles", 4096, 128, "add", 40, 196608, 32, 64, 14},
    {"WideTwoTilesLowerUbFallback", 4096, 128, "add", 40, 172032, 40, 80, 2},
    {"MaxInputElements", 65536, 128, "add", 40, 196608, 40, 64, 15},
    {"WideInputPairsLowerUbFallback", 65536, 128, "add", 40, 172032, 40, 80, 2},
    {"WideInputPairsFewerCores", 65536, 128, "add", 32, 196608, 32, 80, 2},
    {"AlignedAddPrefetch", 65536, 16, "add", 40, 196608, 32, 448, 17},
    {"SixteenPartialTileExactFit", 65536, 16, "add", 40, 179200, 32, 448, 17},
    {"SixteenPartialTileMissingBlock", 65536, 16, "add", 40, 179168, 40, 328, 2},
    {"TripletFewerCores", 65536, 3, "add", 19, 196608, 19, 1632, 0},
    {"FourWordFewerCores", 65536, 4, "add", 23, 196608, 23, 1256, 2},
    {"CompactPrefetchFewerCores", 65536, 8, "add", 31, 196608, 31, 648, 2},
    {"AlignedAddFewerCores", 65536, 16, "add", 31, 196608, 31, 328, 2},
    {"AlignedSubtractPrefetch", 1048576, 8, "sub", 40, 196608, 40, 896, 18},
    {"StreamExactlyFits", 65536, 8, "add", 40, 182272, 32, 896, 16},
    {"StreamMissingOneBlock", 65536, 8, "add", 40, 182240, 40, 648, 2},
    {"SubStreamExactlyFits", 1048576, 8, "sub", 40, 182272, 40, 896, 18},
    {"SubStreamMissingOneBlock", 1048576, 8, "sub", 40, 182240, 40, 648, 3},
    {"WideExactFit", 4096, 128, "add", 40, 176896, 32, 64, 14},
    {"WideMissingOneBlock", 4096, 128, "add", 40, 176864, 40, 80, 2},
    {"StreamOtherMode", 65536, 8, "sub", 40, 196608, 40, 648, 3},
    {"StreamFewerCores", 1048576, 8, "sub", 32, 196608, 32, 648, 3},
    {"BelowStreamingThreshold", 87381, 12, "add", 16, 262144, 16, 440, 0},
    {"AboveStreamingThreshold", 87382, 12, "add", 16, 262144, 16, 440, 2},
    {"StreamingSubtract", 262144, 6, "sub", 16, 262144, 16, 856, 3},
    {"BelowSingleWordStreamingThreshold", 262143, 1, "sub", 16, 262144, 16, 5120, 1},
    {"MaxBatchSize", 1048576, 1, "sub", 16, 262144, 16, 4096, 3},
};

class BigIntAddSubTilingTest : public testing::TestWithParam<TilingCase> {};

TEST_P(BigIntAddSubTilingTest, SetsModeAndRowTiling)
{
    const auto& test = GetParam();
    const gert::StorageShape input = {{test.batchSize, test.words}, {test.batchSize, test.words}};
    const gert::StorageShape output = {{test.batchSize, test.words + 1}, {test.batchSize, test.words + 1}};
    std::vector<gert::TilingContextPara::OpAttr> attrs;
    if (test.mode != nullptr) {
        attrs.emplace_back("mode", Ops::Math::AnyValue::CreateFrom<std::string>(test.mode));
    }
    CompileInfo compileInfo;
    const gert::TilingContextPara context(kOpName,
        {{input, ge::DT_UINT32, ge::FORMAT_ND}, {input, ge::DT_UINT32, ge::FORMAT_ND}},
        {{output, ge::DT_UINT32, ge::FORMAT_ND}}, attrs, &compileInfo, test.availableCores, test.ubSize);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(context, info));
    EXPECT_EQ(info.tilingKey, test.expectedKey);
    EXPECT_EQ(info.blockNum, test.expectedBlocks);
    EXPECT_EQ(info.workspaceSizes, std::vector<int64_t>{0});
    ASSERT_EQ(info.tilingDataSize, sizeof(BigIntAddSubTilingData));

    BigIntAddSubTilingData data{};
    std::memcpy(&data, info.tilingData.get(), sizeof(data));
    EXPECT_EQ(data.totalNum, test.batchSize * test.words);
    EXPECT_EQ(data.blockFactor, test.words);
    EXPECT_EQ(data.ubFactor, test.expectedTileRows * test.words);
}

INSTANTIATE_TEST_SUITE_P(BigIntAddSubCases, BigIntAddSubTilingTest,
    testing::ValuesIn(kTilingCases), [](const testing::TestParamInfo<TilingCase>& info) {
        return info.param.name;
    });

void CheckOutputShape(std::initializer_list<int64_t> aDims, std::initializer_list<int64_t> bDims,
    ge::graphStatus status, const std::vector<std::vector<int64_t>>& expectedShape)
{
    const gert::StorageShape a = {aDims, aDims};
    const gert::StorageShape b = {bDims, bDims};
    const gert::StorageShape output = {{}, {}};
    gert::InfershapeContextPara context(kOpName,
        {{a, ge::DT_UINT32, ge::FORMAT_ND}, {b, ge::DT_UINT32, ge::FORMAT_ND}},
        {{output, ge::DT_UINT32, ge::FORMAT_ND}});
    ExecuteTestCase(context, status, expectedShape);
}

TEST(BigIntAddSubShapeTest, ExtendsKnownWidthByOneWord)
{
    CheckOutputShape({17, 12}, {17, 12}, ge::GRAPH_SUCCESS, {{17, 13}});
    CheckOutputShape({-1, 128}, {-1, 128}, ge::GRAPH_SUCCESS, {{-1, 129}});
}

TEST(BigIntAddSubShapeTest, PreservesUnknownWidth)
{
    CheckOutputShape({5, -1}, {5, -1}, ge::GRAPH_SUCCESS, {{5, -1}});
}

TEST(BigIntAddSubShapeTest, RejectsDifferentWidths)
{
    CheckOutputShape({5, 4}, {5, 3}, ge::GRAPH_FAILED, {});
}
}  // namespace
}  // namespace BigIntAddSubUT

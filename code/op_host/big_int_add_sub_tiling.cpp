/*!
 * \file big_int_add_sub_tiling.cpp
 * \brief BigIntAddSub 算子 Tiling 实现
 */

#include <algorithm>
#include <cstring>

#include "register/op_def_registry.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/big_int_add_sub_tiling_data.h"
#include "../op_kernel/big_int_add_sub_tiling_key.h"

namespace optiling {

constexpr uint32_t kBlockWords = 32 / sizeof(uint32_t);

#if defined(BIGINTADDSUB_TPL_SCH_MODE_2) && defined(BIGINTADDSUB_TPL_SCH_MODE_3)
constexpr bool kSupportsStreaming = true;
constexpr uint64_t kStreamingAddMode = BIGINTADDSUB_TPL_SCH_MODE_2;
constexpr uint64_t kStreamingSubMode = BIGINTADDSUB_TPL_SCH_MODE_3;
#else
constexpr bool kSupportsStreaming = false;
constexpr uint64_t kStreamingAddMode = BIGINTADDSUB_TPL_SCH_MODE_0;
constexpr uint64_t kStreamingSubMode = BIGINTADDSUB_TPL_SCH_MODE_1;
#endif

#if defined(BIGINTADDSUB_TPL_SCH_MODE_4)
constexpr bool kSupportsSingleWordTile = true;
constexpr uint64_t kSingleWordAddMode = BIGINTADDSUB_TPL_SCH_MODE_4;
#else
constexpr bool kSupportsSingleWordTile = false;
constexpr uint64_t kSingleWordAddMode = BIGINTADDSUB_TPL_SCH_MODE_0;
#endif

#if defined(BIGINTADDSUB_TPL_SCH_MODE_5)
constexpr bool kSupportsCompactTile = true;
constexpr uint64_t kCompactAddMode = BIGINTADDSUB_TPL_SCH_MODE_5;
#else
constexpr bool kSupportsCompactTile = false;
constexpr uint64_t kCompactAddMode = BIGINTADDSUB_TPL_SCH_MODE_0;
#endif

static uint64_t TileUbBytes(uint64_t rows, uint64_t words, uint64_t gapBytes = 32)
{
    if (words == 1) {
        return 8 * rows * sizeof(uint32_t) + 2 * gapBytes;
    }
    const uint64_t limbs = rows * words;
    const uint64_t dataBytes = (4 * limbs + 2 * rows * (words + 1)) * sizeof(uint32_t) + 4 * gapBytes;
    const uint64_t maskBytes = 2 * ((limbs + 255) / 256 * 32);
    return dataBytes + maskBytes;
}

static ge::graphStatus SetTiling(gert::TilingContext* context, int64_t batch, int64_t words,
                                 uint32_t tileRows, uint32_t blocks, uint64_t key)
{
    auto* tiling = context->GetTilingData<BigIntAddSubTilingData>();
    auto* workspaceSizes = context->GetWorkspaceSizes(1);
    if (tiling == nullptr || workspaceSizes == nullptr) {
        return ge::GRAPH_FAILED;
    }
    tiling->totalNum = batch * words;
    tiling->blockFactor = words;
    tiling->ubFactor = tileRows * words;
    workspaceSizes[0] = 0;
    context->SetBlockDim(blocks);
    context->SetTilingKey(GET_TPL_TILING_KEY(key));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus BigIntAddSubTilingFunc(gert::TilingContext* context)
{
    const auto* aShape = context->GetInputShape(0);
    const auto* bShape = context->GetInputShape(1);
    if (aShape == nullptr || bShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const auto& a = aShape->GetStorageShape();
    const auto& b = bShape->GetStorageShape();
    if (a.GetDimNum() != 2 || b.GetDimNum() != 2 ||
        a.GetDim(0) != b.GetDim(0) || a.GetDim(1) != b.GetDim(1)) {
        return ge::GRAPH_FAILED;
    }
    const int64_t batchSize = a.GetDim(0);
    const int64_t words = a.GetDim(1);
    if (batchSize < 1 || batchSize > 1048576 || words < 1 || words > 128 || batchSize * words > 8388608) {
        return ge::GRAPH_FAILED;
    }

    const auto* attrs = context->GetAttrs();
    const char* mode = (attrs == nullptr || attrs->GetAttrNum() == 0) ? nullptr : attrs->GetStr(0);
    const bool subtract = mode != nullptr && std::strcmp(mode, "sub") == 0;
    if (mode != nullptr && !subtract && std::strcmp(mode, "add") != 0) {
        return ge::GRAPH_FAILED;
    }

    auto* platformInfo = context->GetPlatformInfo();
    if (platformInfo == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    const uint32_t coreCount = platform.GetCoreNumAiv();
    uint64_t ubSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);

    if (coreCount != 0 && !subtract && batchSize == 3 && words == 1 && ubSize >= 96) {
        return SetTiling(context, batchSize, words, 8, 1, BIGINTADDSUB_TPL_SCH_MODE_19);
    }
    // The four wide rows have independent carry chains, one per vector core.
    if (coreCount >= 4 && batchSize == 4 && words == 128 && ubSize >= 4 * 1024) {
        return SetTiling(context, batchSize, words, 8, 4,
                         subtract ? BIGINTADDSUB_TPL_SCH_MODE_21 : BIGINTADDSUB_TPL_SCH_MODE_20);
    }
    for (const auto& tile : bigint_fixed::tiles) {
        if (batchSize != tile.batch || words != tile.words || subtract != tile.subtract || coreCount < tile.blocks) {
            continue;
        }
        const uint32_t groupRows = bigint_fixed::GroupRows(tile);
        const uint32_t groups = tile.batch / groupRows;
        const uint32_t maxRows = ((groups + tile.blocks - 1) / tile.blocks) * groupRows;
        uint64_t requiredBytes;
        if (tile.words == 1) {
            requiredBytes = TileUbBytes(tile.capacityRows, 1, bigint_fixed::kBankPaddingBytes);
        } else if (tile.words == 3) {
            requiredBytes = bigint_fixed::TripletBytes(tile.capacityRows);
        } else if (tile.words == 128) {
            requiredBytes = bigint_fixed::WideBytes(tile.capacityRows);
        } else {
            requiredBytes = bigint_fixed::StreamBytes(tile.capacityRows, tile.words);
        }
        // C220 reserves the last 8 KiB of the 192 KiB UB for API scratch.
        if (requiredBytes <= std::min<uint64_t>(ubSize, 184 * 1024)) {
            return SetTiling(context, batchSize, words, std::min(maxRows, tile.capacityRows), tile.blocks, tile.key);
        }
    }

    const bool paddedWide = words >= 64 && words % kBlockWords == 0;
    uint32_t tileGroups;
    if (paddedWide) {
        // Three padded tensors and two bits per limb for the carry masks.
        constexpr uint64_t paddedBudgetBytes = 136 * 1024;
        constexpr uint64_t maskAlignmentBytes = 64;
        const uint64_t budget = std::min(ubSize, paddedBudgetBytes);
        const uint64_t limbs = kBlockWords * (words + kBlockWords);
        const uint64_t groupBytes = limbs * (3 * sizeof(uint32_t)) + limbs / 4;
        tileGroups = budget > maskAlignmentBytes ? (budget - maskAlignmentBytes) / groupBytes : 0;
    } else {
        const uint64_t packedBudgetBytes = (words == 1 ? 80 : 64) * 1024;
        const uint64_t groupBytes = kBlockWords * (3 * words + 1) * sizeof(uint32_t);
        tileGroups = std::min(ubSize, packedBudgetBytes) / groupBytes;
    }
    if (coreCount == 0 || tileGroups == 0) {
        return ge::GRAPH_FAILED;
    }

    // Use smaller row groups to launch extra cores when output alignment allows it.
    const uint32_t outWords = static_cast<uint32_t>(words) + 1;
    const uint32_t minGroupRows = kBlockWords >> __builtin_ctz(outWords | kBlockWords);
    const uint32_t groups = (batchSize + minGroupRows - 1) / minGroupRows;
    const uint32_t blockDim = std::min(coreCount, groups);
    const uint32_t dmaGroups = (batchSize + kBlockWords - 1) / kBlockWords;
    const uint32_t maxTileGroups = (dmaGroups + blockDim - 1) / blockDim;
    constexpr int64_t singleWordStreamingMin = 256 * 1024;
    constexpr uint64_t singleWordStreamBytesPerRow = 10 * sizeof(uint32_t);
    constexpr uint32_t streamAlignmentRows = 64;
    const uint64_t streamRows = std::min<uint64_t>(4096, ubSize / singleWordStreamBytesPerRow);
    const uint32_t streamGroups = streamRows / streamAlignmentRows * (streamAlignmentRows / kBlockWords);
    const bool streamSingleWord = kSupportsStreaming && words == 1 && batchSize >= singleWordStreamingMin &&
                                  maxTileGroups > tileGroups && streamGroups != 0;
    // The prefetched operands, output and offsets require 40 bytes per row.
    const uint32_t groupsPerTile = streamSingleWord ? std::min(tileGroups, streamGroups) : tileGroups;

    const uint32_t maxRowsPerCore = std::min<uint32_t>(batchSize, maxTileGroups * kBlockWords);
    const bool shortCompactTile = (words == 3 || words == 4 || words == 8 || words == 16) &&
        maxRowsPerCore >= 32 && maxRowsPerCore <= 256 && maxTileGroups <= tileGroups;
    const bool longerThreeWordTile = words == 3 && maxRowsPerCore >= 1024 && maxRowsPerCore <= 2048;
    const bool longerFourWordTile = words == 4 && maxRowsPerCore >= 1024 && maxRowsPerCore <= 1728;
    const uint32_t compactRows = longerThreeWordTile ? 2048 : (longerFourWordTile ? 1728 : 256);
    const uint64_t compactBytes = TileUbBytes(compactRows, words);
    const bool compactAddTile = kSupportsCompactTile && !subtract && batchSize % kBlockWords == 0 &&
        (shortCompactTile || longerThreeWordTile || longerFourWordTile) &&
        compactBytes <= std::min<uint64_t>(ubSize, 184 * 1024);
    const uint32_t tileRows = compactAddTile ? maxRowsPerCore : std::min(groupsPerTile, maxTileGroups) * kBlockWords;
    const uint32_t singleWordTileCapacity = maxRowsPerCore <= 128 ? 128 :
        (maxRowsPerCore <= 512 ? 512 : (maxRowsPerCore <= 2048 ? 2048 : 4096));
    const bool singleWordAddTile = kSupportsSingleWordTile && words == 1 && !subtract &&
        batchSize % kBlockWords == 0 && maxRowsPerCore >= 64 && maxRowsPerCore <= singleWordTileCapacity &&
        ubSize >= TileUbBytes(singleWordTileCapacity, 1) &&
        maxTileGroups <= tileGroups;

    // Select prefetch only when the busiest cores have another tile to process.
    constexpr int64_t streamingMinWords = 1024 * 1024;
    constexpr int64_t wideStreamingMinWords = 512 * 1024;
    constexpr int64_t compactStreamingMinRows = 32 * 1024;
    const bool compactStreamingWidth = words == 4 || words == 8;
    const bool streamMultipleWords = kSupportsStreaming && words > 1 && maxTileGroups > tileGroups &&
        (batchSize * words >= streamingMinWords ||
         (paddedWide && batchSize * words >= wideStreamingMinWords) ||
         (compactStreamingWidth && batchSize >= compactStreamingMinRows));
    const uint64_t baseMode = subtract ? BIGINTADDSUB_TPL_SCH_MODE_1 : BIGINTADDSUB_TPL_SCH_MODE_0;
    const uint64_t streamMode = subtract ? kStreamingSubMode : kStreamingAddMode;
    const uint64_t defaultMode = (streamSingleWord || streamMultipleWords) ? streamMode : baseMode;
    const bool tinyAdd = kSupportsSingleWordTile && !subtract && words == 1 && batchSize <= 4;
    uint64_t scheduleMode = defaultMode;
    if (tinyAdd || singleWordAddTile) {
        scheduleMode = kSingleWordAddMode;
    } else if (compactAddTile) {
        scheduleMode = kCompactAddMode;
    }
    return SetTiling(context, batchSize, words, tileRows, blockDim, scheduleMode);
}

static ge::graphStatus TilingParseForBigIntAddSub(gert::TilingParseContext*)
{
    return ge::GRAPH_SUCCESS;
}

struct BigIntAddSubCompileInfo {};

IMPL_OP_OPTILING(BigIntAddSub).Tiling(BigIntAddSubTilingFunc).TilingParse<BigIntAddSubCompileInfo>(TilingParseForBigIntAddSub);

} // namespace optiling

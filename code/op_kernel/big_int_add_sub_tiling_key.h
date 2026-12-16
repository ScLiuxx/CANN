/*!
 * \file big_int_add_sub_tiling_key.h
 * \brief Tiling 模板参数定义
 */

#ifndef __BIGINTADDSUB_TILING_KEY_H__
#define __BIGINTADDSUB_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

#define BIGINTADDSUB_TPL_SCH_MODE_0 0
#define BIGINTADDSUB_TPL_SCH_MODE_1 1
#define BIGINTADDSUB_TPL_SCH_MODE_2 2
#define BIGINTADDSUB_TPL_SCH_MODE_3 3
#define BIGINTADDSUB_TPL_SCH_MODE_4 4
#define BIGINTADDSUB_TPL_SCH_MODE_5 5
#define BIGINTADDSUB_TPL_SCH_MODE_6 6
#define BIGINTADDSUB_TPL_SCH_MODE_7 7
#define BIGINTADDSUB_TPL_SCH_MODE_8 8
#define BIGINTADDSUB_TPL_SCH_MODE_9 9
#define BIGINTADDSUB_TPL_SCH_MODE_10 10
#define BIGINTADDSUB_TPL_SCH_MODE_11 11
#define BIGINTADDSUB_TPL_SCH_MODE_12 12
#define BIGINTADDSUB_TPL_SCH_MODE_13 13
#define BIGINTADDSUB_TPL_SCH_MODE_14 14
#define BIGINTADDSUB_TPL_SCH_MODE_15 15
#define BIGINTADDSUB_TPL_SCH_MODE_16 16
#define BIGINTADDSUB_TPL_SCH_MODE_17 17
#define BIGINTADDSUB_TPL_SCH_MODE_18 18
#define BIGINTADDSUB_TPL_SCH_MODE_19 19
#define BIGINTADDSUB_TPL_SCH_MODE_20 20
#define BIGINTADDSUB_TPL_SCH_MODE_21 21

ASCENDC_TPL_ARGS_DECL(
    BigIntAddSub,
    ASCENDC_TPL_UINT_DECL(schMode, 5, ASCENDC_TPL_UI_LIST, BIGINTADDSUB_TPL_SCH_MODE_0, BIGINTADDSUB_TPL_SCH_MODE_1,
                        BIGINTADDSUB_TPL_SCH_MODE_2, BIGINTADDSUB_TPL_SCH_MODE_3, BIGINTADDSUB_TPL_SCH_MODE_4, BIGINTADDSUB_TPL_SCH_MODE_5,
                        BIGINTADDSUB_TPL_SCH_MODE_6, BIGINTADDSUB_TPL_SCH_MODE_7, BIGINTADDSUB_TPL_SCH_MODE_8,
                        BIGINTADDSUB_TPL_SCH_MODE_9, BIGINTADDSUB_TPL_SCH_MODE_10, BIGINTADDSUB_TPL_SCH_MODE_11,
                        BIGINTADDSUB_TPL_SCH_MODE_12, BIGINTADDSUB_TPL_SCH_MODE_13, BIGINTADDSUB_TPL_SCH_MODE_14,
                        BIGINTADDSUB_TPL_SCH_MODE_15, BIGINTADDSUB_TPL_SCH_MODE_16, BIGINTADDSUB_TPL_SCH_MODE_17,
                        BIGINTADDSUB_TPL_SCH_MODE_18, BIGINTADDSUB_TPL_SCH_MODE_19, BIGINTADDSUB_TPL_SCH_MODE_20,
                        BIGINTADDSUB_TPL_SCH_MODE_21));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST, BIGINTADDSUB_TPL_SCH_MODE_0, BIGINTADDSUB_TPL_SCH_MODE_1,
                        BIGINTADDSUB_TPL_SCH_MODE_2, BIGINTADDSUB_TPL_SCH_MODE_3, BIGINTADDSUB_TPL_SCH_MODE_4, BIGINTADDSUB_TPL_SCH_MODE_5,
                        BIGINTADDSUB_TPL_SCH_MODE_6, BIGINTADDSUB_TPL_SCH_MODE_7, BIGINTADDSUB_TPL_SCH_MODE_8,
                        BIGINTADDSUB_TPL_SCH_MODE_9, BIGINTADDSUB_TPL_SCH_MODE_10, BIGINTADDSUB_TPL_SCH_MODE_11,
                        BIGINTADDSUB_TPL_SCH_MODE_12, BIGINTADDSUB_TPL_SCH_MODE_13, BIGINTADDSUB_TPL_SCH_MODE_14,
                        BIGINTADDSUB_TPL_SCH_MODE_15, BIGINTADDSUB_TPL_SCH_MODE_16, BIGINTADDSUB_TPL_SCH_MODE_17,
                        BIGINTADDSUB_TPL_SCH_MODE_18, BIGINTADDSUB_TPL_SCH_MODE_19, BIGINTADDSUB_TPL_SCH_MODE_20,
                        BIGINTADDSUB_TPL_SCH_MODE_21)));

// Each fixed key defines the entire device work partition. Keep this table
// common to host and device so a key never reads a different number of rows.
namespace bigint_fixed {
struct Tile {
    unsigned key;
    unsigned batch;
    unsigned words;
    unsigned blocks;
    unsigned capacityRows;
    bool subtract;
};
// A whole 128-row group aligns both inputs and the expanded output to
// 512 bytes. Limit the number of cores on short jobs to amortize dispatch.
constexpr Tile tiles[] = {
    {BIGINTADDSUB_TPL_SCH_MODE_6,     4096,   1,  4, 1024, false},
    {BIGINTADDSUB_TPL_SCH_MODE_7,    65536,   1, 16, 4096, false},
    {BIGINTADDSUB_TPL_SCH_MODE_8,     4096,   3,  8,  512, false},
    {BIGINTADDSUB_TPL_SCH_MODE_9,     4096,   4,  8,  512, false},
    {BIGINTADDSUB_TPL_SCH_MODE_10,    4096,   8, 16,  256, false},
    {BIGINTADDSUB_TPL_SCH_MODE_11,    4096,  16, 16,  256, false},
    {BIGINTADDSUB_TPL_SCH_MODE_12,   65536,   3, 20, 3328, false},
    {BIGINTADDSUB_TPL_SCH_MODE_13,   65536,   4, 24, 1408, false},
    {BIGINTADDSUB_TPL_SCH_MODE_14,    4096, 128, 32,   64, false},
    {BIGINTADDSUB_TPL_SCH_MODE_15,   65536, 128, 40,   64, false},
    {BIGINTADDSUB_TPL_SCH_MODE_16,   65536,   8, 32, 1024, false},
    {BIGINTADDSUB_TPL_SCH_MODE_17,   65536,  16, 32,  448, false},
    {BIGINTADDSUB_TPL_SCH_MODE_18,1048576,   8, 40,  896, true},
};

// Prefer 512-byte alignment for all three tensors. Use 32-byte alignment
// when 128-row groups would leave some vector cores idle.
constexpr unsigned GroupRows(const Tile& tile)
{
    return tile.batch < 128 * tile.blocks ? 8 : 128;
}

constexpr unsigned kBankPaddingBytes = 256;
constexpr unsigned kMaskSpaceBytes = 1024 + kBankPaddingBytes;

// Each segment has its own input and output slots. Share the widening
// buffer so both halves of a large block fit in UB.
constexpr unsigned TripletSegmentRows(unsigned rows)
{
    return rows > 2048 ? rows / 2 : rows;
}

// The C++11 tiling generator and device must agree on the last byte of UB.
constexpr unsigned TripletBytes(unsigned rows)
{
    // Two sign-extended operands and one six-word widening buffer per
    // row. The carry masks reuse the tail of the widening buffer.
    return (8 * rows + 6 * TripletSegmentRows(rows)) * sizeof(unsigned) + 2 * kBankPaddingBytes;
}

constexpr unsigned PackedSlotWords(unsigned rows, unsigned words)
{
    return (rows * (words + 1) + 127) / 128 * 128;
}

// With two 512-row ends and a 1024-row middle tile, the two ends
// can use the same half-size slot. Other schedules use equal slots.
constexpr unsigned FirstSlotRows(unsigned rows, unsigned words)
{
    return rows == 1024 && words == 8 ? rows / 2 : rows;
}

constexpr unsigned StreamBytes(unsigned rows, unsigned words)
{
    // Each left slot doubles as a packed output. Four-word rows use
    // three interleaved blocks in the shared scratch, other rows two.
    return (((words == 4 ? 4 : 3) * rows + FirstSlotRows(rows, words)) * words +
            PackedSlotWords(rows, words) + PackedSlotWords(FirstSlotRows(rows, words), words)) * sizeof(unsigned) +
           2 * kMaskSpaceBytes + 2 * kBankPaddingBytes;
}

constexpr unsigned WideBytes(unsigned rows)
{
    // Five 136-word slots per row include space for the expanded output.
    // Both carry masks are dense. Only the high half needs a bias vector.
    return 5 * rows * 136 * sizeof(unsigned) + 2 * kBankPaddingBytes +
           2 * (rows * 128 / 32) * sizeof(unsigned) + 64 * sizeof(unsigned);
}
} // namespace bigint_fixed

#endif

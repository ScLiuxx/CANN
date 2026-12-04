/*!
 * \file test_big_int_add_sub.cpp
 * \brief BigIntAddSub 算子 kernel UT 测试
 * 
 * 独立运行，直接构造 tilingData，不依赖 op_host UT
 */

#include "big_int_add_sub_tiling.h"
#include "../../../op_kernel/big_int_add_sub.cpp"

#include <array>
#include <vector>
#include <iostream>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include "gtest/gtest.h"
#include "tikicpulib.h"

using namespace std;

static uint16_t FloatToHalf(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(float));
    uint32_t sign = (bits >> 16) & 0x8000;
    int32_t exp = ((bits >> 23) & 0xff) - 127 + 15;
    uint32_t mant = (bits >> 13) & 0x3ff;
    if (exp <= 0) return sign;
    if (exp >= 31) return sign | 0x7c00;
    return sign | (exp << 10) | mant;
}

static uint16_t FloatToBFloat16(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(float));
    return (uint16_t)(bits >> 16);
}

class BigIntAddSubKernelTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "BigIntAddSubKernelTest SetUp" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "BigIntAddSubKernelTest TearDown" << endl;
    }
};

TEST_F(BigIntAddSubKernelTest, test_kernel_run)
{
    constexpr size_t size = 3;
    constexpr size_t tilingDataSize = sizeof(BigIntAddSubTilingData);
    constexpr uint32_t numBlocks = 1;

    constexpr size_t aByteSize = 3 * 4;
    constexpr size_t bByteSize = 3 * 4;
    constexpr size_t result_0ByteSize = 6 * 4;
    std::vector<uint8_t> aHost(aByteSize);
    std::vector<uint8_t> bHost(bByteSize);
    std::vector<uint8_t> result_0Host(result_0ByteSize);
    
    
    ASSERT_NE(std::getenv("SAMPLE_DIR"), nullptr);
    const std::string root = std::getenv("SAMPLE_DIR");
    uint8_t* a = (uint8_t*)AscendC::GmAlloc(aByteSize);
    uint8_t* b = (uint8_t*)AscendC::GmAlloc(bByteSize);
    uint8_t* result_0 = (uint8_t*)AscendC::GmAlloc(result_0ByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    
    { std::ifstream f(root + "/input/a.bin", std::ios::binary); ASSERT_TRUE(f.good()); f.read(reinterpret_cast<char*>(a), 12); ASSERT_EQ(f.gcount(), 12); }
    { std::ifstream f(root + "/input/b.bin", std::ios::binary); ASSERT_TRUE(f.good()); f.read(reinterpret_cast<char*>(b), 12); ASSERT_EQ(f.gcount(), 12); }
    
    // TODO: 以下 tilingData 字段基于初始模板的 TilingData 结构。
    //       修改 TilingData 结构后请更新字段名和赋值：
    //         参考 op_kernel/big_int_add_sub_tiling_data.h 中的字段定义
    //         参考 op_host/big_int_add_sub_tiling.cpp 中的 tiling 计算逻辑
    BigIntAddSubTilingData* tilingData = reinterpret_cast<BigIntAddSubTilingData*>(tiling);
    tilingData->totalNum = size;
    tilingData->blockFactor = size;
    tilingData->ubFactor = size;
    
    // TODO: tilingKey 应与 op_host/big_int_add_sub_tiling.cpp 中 SetTilingKey 设置的值一致
    ICPU_SET_TILING_KEY(1);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    
    ICPU_RUN_KF((big_int_add_sub<1>), numBlocks, a, b, result_0, workspace, tiling);
    
    // 将动态输出的 packed buffer 拆回 individual buffers
    
    
    // 将 output 数据保存到 bin 文件供 compare_data.py 比对
    memcpy(result_0Host.data(), result_0, result_0ByteSize);
    { std::ofstream _ofs((root + "/output/result.bin"), std::ios::binary); _ofs.write(reinterpret_cast<const char*>(result_0Host.data()), result_0ByteSize); }
    
    AscendC::GmFree(a);
    AscendC::GmFree(b);
    AscendC::GmFree(result_0);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

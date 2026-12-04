#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "big_int_add_sub_tiling_data.h"

namespace BigIntAddSubUT {
using namespace std;
using namespace ge;
using namespace gert;
static const std::string OP_NAME = "BigIntAddSub";

struct BigIntAddSubTestParam {
    std::string caseName;
    std::initializer_list<int64_t> aShape;
    ge::DataType aDtype;
    ge::Format aFormat;
    std::initializer_list<int64_t> bShape;
    ge::DataType bDtype;
    ge::Format bFormat;
    std::initializer_list<int64_t> result_0Shape;
    ge::DataType result_0Dtype;
    ge::Format result_0Format;
    std::string socVersion;
    ge::graphStatus status;
    uint64_t expectTilingKey;
    std::string expectTilingData;
    std::vector<size_t> expectWorkspaces;
    uint64_t maxAIVNum;
    uint64_t ubSize;
    uint64_t tilingDataMaxSize;
};

// TODO: 以下期望值基于初始模板实现，修改 tiling 逻辑后请更新：
//   expectTilingKey:  参考 op_kernel/big_int_add_sub_tiling_key.h 和 op_host/big_int_add_sub_tiling.cpp 中 tilingKey 的逻辑
//   expectTilingData: 参考 op_host/big_int_add_sub_tiling.cpp 中 TilingData 各字段的赋值
//   expectWorkspaces: 参考 op_host/big_int_add_sub_tiling.cpp 中 GetWorkspaceSize 的逻辑
static BigIntAddSubTestParam testCases[] = {
    {"big_int_add_sub_0", {3, 1}, ge::DT_UINT32, ge::FORMAT_ND, {3, 1}, ge::DT_UINT32, ge::FORMAT_ND, {3, 2}, ge::DT_UINT32, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 1UL, "0 1 0 ", {0}, 64, 262144, 4096},
};

class BigIntAddSubTilingTest : public testing::TestWithParam<BigIntAddSubTestParam> {
protected:
    static void SetUpTestCase() {
        std::cout << "BigIntAddSubTilingTest SetUp." << std::endl;
    }
    static void TearDownTestCase() {
        std::cout << "BigIntAddSubTilingTest TearDown." << std::endl;
    }
};

struct BigIntAddSubCompileInfo {} compileInfo;

static void TestOneParamCase(const BigIntAddSubTestParam &param)
{
    gert::StorageShape aShape = {param.aShape, param.aShape};
    gert::StorageShape bShape = {param.bShape, param.bShape};
    gert::StorageShape result_0Shape = {param.result_0Shape, param.result_0Shape};
    std::vector<gert::TilingContextPara::TensorDescription> inputTensorDesc_(
        {{aShape, param.aDtype, param.aFormat},
        {bShape, param.bDtype, param.bFormat}});
    std::vector<gert::TilingContextPara::TensorDescription> outputTensorDesc_(
        {{result_0Shape, param.result_0Dtype, param.result_0Format}});
    std::vector<gert::TilingContextPara::OpAttr> attrs_;
    attrs_.push_back(gert::TilingContextPara::OpAttr("mode", Ops::Math::AnyValue::CreateFrom<std::string>("add")));
    gert::TilingContextPara tilingContextPara(
        OP_NAME,
        inputTensorDesc_,
        outputTensorDesc_,
        attrs_,
        &compileInfo,
        param.maxAIVNum,
        param.ubSize,
        param.tilingDataMaxSize);
    ExecuteTestCase(tilingContextPara, param.status, param.expectTilingKey,
                    param.expectTilingData, param.expectWorkspaces);
}

TEST_P(BigIntAddSubTilingTest, tiling_test)
{
    const BigIntAddSubTestParam &param = GetParam();
    TestOneParamCase(param);
}

INSTANTIATE_TEST_SUITE_P(
    BigIntAddSubTilingTests,
    BigIntAddSubTilingTest,
    testing::ValuesIn(testCases));

}

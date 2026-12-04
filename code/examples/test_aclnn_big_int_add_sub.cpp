#include "sample_support.h"
#include "aclnn_big_int_add_sub.h"

int main(int argc, char** argv) {
    try {
        std::string root = argc > 1 ? argv[1] : "../samples/build";
        int device = argc > 2 ? std::stoi(argv[2]) : 0;
        check(aclInit(nullptr));
        check(aclrtSetDevice(device));
        aclrtStream stream;
        check(aclrtCreateStream(&stream));
        {
            Tensor input_0_0({3, 1}, ACL_UINT32, 12, "a.bin", true, false, root);
            Tensor input_1_0({3, 1}, ACL_UINT32, 12, "b.bin", true, false, root);
            Tensor output_0_0({3, 2}, ACL_UINT32, 24, "result.bin", false, false, root);
            char attr_0[] = "add";
            uint64_t size = 0;
            aclOpExecutor* executor = nullptr;
            check(aclnnBigIntAddSubGetWorkspaceSize(
                input_0_0.tensor,
                input_1_0.tensor,
                attr_0,
                output_0_0.tensor,
                &size,
                &executor));
            void* workspace = nullptr;
            if (size)
                check(aclrtMalloc(&workspace, size, ACL_MEM_MALLOC_HUGE_FIRST));
            check(aclnnBigIntAddSub(workspace, size, executor, stream));
            check(aclrtSynchronizeStream(stream));
            output_0_0.save(root);
            if (workspace)
                check(aclrtFree(workspace));
        }
        check(aclrtDestroyStream(stream));
        check(aclrtResetDevice(device));
        check(aclFinalize());
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return 2;
    }
}

// One CANN planning query per process. No model, gradients or kernels are executed.
#include <acl/acl.h>
#include <aclnnop/aclnn_matmul.h>
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using Shape = std::vector<int64_t>;

static void check(int status) {
    if (status != 0) throw std::runtime_error("ACL status " + std::to_string(status));
}

struct Tensor {
    void *storage = nullptr;
    aclTensor *descriptor = nullptr;
    Tensor(const Tensor &) = delete;
    Tensor(Shape dims, aclDataType dtype, bool transpose = false) {
        Shape strides(dims.size());
        int64_t elements = 1;
        for (size_t j = dims.size(); j-- > 0;) {
            if (dims[j] <= 0 || elements > INT64_MAX / dims[j])
                throw std::invalid_argument("Invalid dimensions");
            strides[j] = elements;
            elements *= dims[j];
        }
        const size_t width = dtype == ACL_FLOAT ? 4 : 2;
        if (static_cast<uint64_t>(elements) > SIZE_MAX / width)
            throw std::overflow_error("Tensor byte count overflow");
        Shape physical = dims;
        if (transpose) {
            std::swap(dims[0], dims[1]);
            std::swap(strides[0], strides[1]);
        }
        check(aclrtMalloc(&storage, elements * width, ACL_MEM_MALLOC_NORMAL_ONLY));
        descriptor = aclCreateTensor(dims.data(), dims.size(), dtype, strides.data(), 0,
                                     ACL_FORMAT_ND, physical.data(), physical.size(), storage);
        if (!descriptor) {
            aclrtFree(storage);
            throw std::runtime_error("Cannot create ND descriptor");
        }
    }
    ~Tensor() {
        aclDestroyTensor(descriptor);
        aclrtFree(storage);
    }
};

int main(int argc, char **argv) {
    try {
        if (argc < 9) throw std::invalid_argument("device dtype math transpose K N ... M K");
        const int device = std::stoi(argv[1]), mode = std::stoi(argv[3]);
        const std::string dtype = argv[2];
        const bool transpose = std::stoi(argv[4]) != 0;
        if (device < 0 || mode < 0 || mode > 3 || (transpose && argc != 9) ||
            (dtype != "fp16" && dtype != "bf16" && dtype != "fp32"))
            throw std::invalid_argument("Unsupported query");
        const auto dt = dtype == "bf16" ? ACL_BF16 : dtype == "fp16" ? ACL_FLOAT16 : ACL_FLOAT;
        Shape b{std::stoll(argv[5]), std::stoll(argv[6])}, a;
        for (int j = 7; j < argc; ++j) a.push_back(std::stoll(argv[j]));
        Shape out = a;
        if (transpose) std::swap(out[0], out[1]);
        if (out.back() != b[0]) throw std::invalid_argument("Inner dimensions differ");
        out.back() = b[1];
        check(aclInit(nullptr));
        check(aclrtSetDevice(device));
        uint64_t bytes = 0;
        {
            Tensor lhs(a, dt, transpose), rhs(b, dt), result(out, dt);
            aclOpExecutor *executor = nullptr;
            check(aclnnMatmulGetWorkspaceSize(lhs.descriptor, rhs.descriptor, result.descriptor,
                                              static_cast<int8_t>(mode), &bytes, &executor));
        }
        check(aclFinalize());
        std::cout << bytes << '\n';
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

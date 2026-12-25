// CANN planning only. Batch mode shares device initialization, never tensor storage.
#include <acl/acl.h>
#include <aclnnop/aclnn_matmul.h>
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <limits>
#include <sstream>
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

static uint64_t query(const std::string &line) {
    std::istringstream in(line);
    std::string dtype;
    int mode, trans;
    Shape b(2), a;
    if (!(in >> dtype >> mode >> trans >> b[0] >> b[1]) || mode < 0 || mode > 3 ||
        trans < 0 || trans > 2 || (dtype != "fp16" && dtype != "bf16" && dtype != "fp32"))
        throw std::invalid_argument("Unsupported query");
    int64_t dim;
    while (in >> dim) a.push_back(dim);
    if (!in.eof() || a.size() < 2 || a.size() > 8 || (trans == 1 && a.size() != 2))
        throw std::invalid_argument("Invalid input shape");
    const auto dt = dtype == "bf16" ? ACL_BF16 : dtype == "fp16" ? ACL_FLOAT16 : ACL_FLOAT;
    Shape out = a;
    if (trans == 1) std::swap(out[0], out[1]);
    if (out.back() != b[trans == 2 ? 1 : 0]) throw std::invalid_argument("Inner dimensions differ");
    out.back() = b[trans == 2 ? 0 : 1];
    Tensor lhs(a, dt, trans == 1), rhs(b, dt, trans == 2), result(out, dt);
    aclOpExecutor *executor = nullptr;
    uint64_t bytes = 0;
    check(aclnnMatmulGetWorkspaceSize(lhs.descriptor, rhs.descriptor, result.descriptor,
                                     static_cast<int8_t>(mode), &bytes, &executor));
    return bytes;
}

int main(int argc, char **argv) {
    try {
        const bool batch = argc == 3 && std::string(argv[2]) == "--batch";
        if (!batch && argc < 9) throw std::invalid_argument("device dtype math transpose K N ... M K");
        const int device = std::stoi(argv[1]);
        if (device < 0) throw std::invalid_argument("Invalid device");
        check(aclInit(nullptr));
        check(aclrtSetDevice(device));
        std::string line;
        if (batch) {
            while (std::getline(std::cin, line)) std::cout << query(line) << std::endl;
        } else {
            for (int i = 2; i < argc; ++i) line += std::string(argv[i]) + " ";
            std::cout << query(line) << std::endl;
        }
        check(aclrtResetDevice(device));
        check(aclFinalize());
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

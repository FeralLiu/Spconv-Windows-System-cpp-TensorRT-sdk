// Shared helpers for the bare spconv.dll C++ verification tests.
//
// IMPORTANT (see docs/api_notes.md):
//   * Tests must be compiled with /DTV_ENABLE_HARDWARE_ACC /utf-8 /DNOMINMAX
//     /std:c++17 /MD /EHsc /O2 and linked against spconv.lib + cudart.lib.
//   * Pure MSVC translation units must NOT call tensorview's .cuda()/.cpu(),
//     tv::full or tv::zeros. Use tv::empty(..., 0) + cudaMemcpy/cudaMemset.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include <cuda_runtime.h>
#include <tensorview/tensor.h>
#include <spconvlib/spconv/csrc/sparse/all/SpconvOps.h>
#include <spconvlib/spconv/csrc/sparse/alloc/StaticAllocator.h>
#include <spconvlib/spconv/csrc/sparse/convops/SimpleExternalSpconvMatmul.h>
#include <spconvlib/spconv/csrc/sparse/convops/gemmops/GemmTunerSimple.h>
#include <spconvlib/spconv/csrc/sparse/convops/spops/ConvGemmOps.h>
#include <spconvlib/cumm/gemm/main/GemmMainUnitTest.h>

namespace spconv_bare {

inline void cuda_check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + " failed: " +
                                 cudaGetErrorString(err));
    }
}

template <typename T>
std::vector<T> read_bin(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        throw std::runtime_error("Cannot open file: " + path);
    }
    const std::streamsize size = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    if (size <= 0 ||
        size % static_cast<std::streamsize>(sizeof(T)) != 0) {
        throw std::runtime_error("Unexpected file size for: " + path);
    }
    std::vector<T> buf(static_cast<size_t>(size) / sizeof(T));
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), size)) {
        throw std::runtime_error("Failed to read file: " + path);
    }
    return buf;
}

inline std::string join_path(const std::string& dir, const std::string& name) {
    if (dir.empty()) {
        return name;
    }
    const char last = dir.back();
    if (last == '/' || last == '\\') {
        return dir + name;
    }
    return dir + "/" + name;
}

inline std::string resolve_data_dir(int argc, char** argv,
                                    const std::string& default_dir) {
    if (argc > 1 && argv[1] != nullptr && argv[1][0] != '\0') {
        return std::string(argv[1]);
    }
    return default_dir;
}

template <typename T>
void copy_h2d(tv::Tensor dst, const std::vector<T>& src) {
    const size_t need_bytes = src.size() * sizeof(T);
    if (static_cast<size_t>(dst.nbytes()) < need_bytes) {
        throw std::runtime_error("copy_h2d: host buffer larger than device tensor");
    }
    cuda_check(cudaMemcpy(dst.raw_data(), src.data(), need_bytes,
                          cudaMemcpyHostToDevice),
               "cudaMemcpy H2D");
}

inline void fill_device_i32(tv::Tensor dst, int value) {
    const std::vector<int32_t> host(static_cast<size_t>(dst.numel()),
                                    static_cast<int32_t>(value));
    copy_h2d(dst, host);
}

inline void zero_device(tv::Tensor dst) {
    cuda_check(cudaMemset(dst.raw_data(), 0,
                          static_cast<size_t>(dst.nbytes())),
               "cudaMemset");
}

template <typename T>
std::vector<T> copy_d2h(const tv::Tensor& src, size_t count) {
    if (count * sizeof(T) > static_cast<size_t>(src.nbytes())) {
        throw std::runtime_error("copy_d2h: requested count exceeds tensor size");
    }
    std::vector<T> host(count);
    cuda_check(cudaMemcpy(host.data(), src.raw_data(), count * sizeof(T),
                          cudaMemcpyDeviceToHost),
               "cudaMemcpy D2H");
    return host;
}

struct AccuracyStats {
    float max_abs_diff = 0.0f;
    double mean_abs_diff = 0.0;
    size_t num_elems = 0;
};

inline AccuracyStats compute_accuracy(const std::vector<float>& got,
                                      const std::vector<float>& ref) {
    if (got.size() != ref.size()) {
        throw std::runtime_error("compute_accuracy: size mismatch (" +
                                 std::to_string(got.size()) + " vs " +
                                 std::to_string(ref.size()) + ")");
    }
    AccuracyStats stats;
    stats.num_elems = ref.size();
    double sum = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const float d = std::fabs(got[i] - ref[i]);
        if (d > stats.max_abs_diff) {
            stats.max_abs_diff = d;
        }
        sum += static_cast<double>(d);
    }
    stats.mean_abs_diff = ref.empty() ? 0.0 : sum / static_cast<double>(ref.size());
    return stats;
}

inline int report_result(const std::string& test_name,
                         const AccuracyStats& stats,
                         const std::vector<float>& cpp_out,
                         const std::vector<float>& ref_out,
                         bool extra_ok,
                         const std::string& extra_msg = std::string()) {
    std::cout << "max_abs_diff  = " << stats.max_abs_diff << std::endl;
    std::cout << "mean_abs_diff = " << stats.mean_abs_diff << std::endl;
    if (cpp_out.size() >= 4 && ref_out.size() >= 4) {
        std::cout << "cpp_out[0..3] = "
                  << cpp_out[0] << ", " << cpp_out[1] << ", "
                  << cpp_out[2] << ", " << cpp_out[3] << std::endl;
        std::cout << "ref_out[0..3] = "
                  << ref_out[0] << ", " << ref_out[1] << ", "
                  << ref_out[2] << ", " << ref_out[3] << std::endl;
    }
    if (!extra_msg.empty()) {
        std::cout << extra_msg << std::endl;
    }
    const bool pass = std::isfinite(stats.max_abs_diff) &&
                      stats.max_abs_diff < 1e-4f && extra_ok;
    std::cout << (pass ? "[PASS] " : "[FAIL] ") << test_name << std::endl;
    return pass ? 0 : 1;
}

inline std::vector<float> first4(const std::vector<float>& v) {
    if (v.size() >= 4) {
        return {v[0], v[1], v[2], v[3]};
    }
    return v;
}

}  // namespace spconv_bare

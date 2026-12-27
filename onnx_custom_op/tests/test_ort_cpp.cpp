// Pure C++ ONNX Runtime verification for the spconv_custom custom operators.
//
// Loads ort_spconv_ops.dll via SessionOptions::RegisterCustomOpsLibrary,
// creates a CUDAExecutionProvider session, feeds data read from .bin files
// (no Python at runtime), runs the exported .onnx models and compares against
// the PyTorch + spconv reference outputs.
//
// Usage: test_ort_cpp.exe [onnx_custom_op_dir]
//   (default: current directory; batch script passes the absolute path)

#include <onnxruntime_cxx_api.h>

#include <windows.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

template <typename T>
std::vector<T> read_bin(const fs::path& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        throw std::runtime_error("Cannot open file: " + path.string());
    }
    const std::streamsize size = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    if (size <= 0 || size % static_cast<std::streamsize>(sizeof(T)) != 0) {
        throw std::runtime_error("Unexpected file size: " + path.string());
    }
    std::vector<T> buf(static_cast<size_t>(size) / sizeof(T));
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), size)) {
        throw std::runtime_error("Failed to read file: " + path.string());
    }
    return buf;
}

fs::path get_exe_dir() {
    wchar_t buf[MAX_PATH + 1] = {0};
    const DWORD n = GetModuleFileNameW(nullptr, buf, MAX_PATH);
    if (n == 0 || n >= MAX_PATH) {
        throw std::runtime_error("GetModuleFileNameW failed");
    }
    return fs::path(buf).parent_path();
}

struct FloatStats {
    float max_abs_diff = 0.0f;
    double mean_abs_diff = 0.0;
};

FloatStats compare_float(const std::vector<float>& got,
                         const std::vector<float>& ref) {
    if (got.size() != ref.size()) {
        throw std::runtime_error("float size mismatch: got " +
                                 std::to_string(got.size()) + " vs ref " +
                                 std::to_string(ref.size()));
    }
    FloatStats st;
    double sum = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const float d = std::fabs(got[i] - ref[i]);
        if (d > st.max_abs_diff) st.max_abs_diff = d;
        sum += static_cast<double>(d);
    }
    st.mean_abs_diff = ref.empty() ? 0.0 : sum / static_cast<double>(ref.size());
    return st;
}

int compare_int(const std::vector<int32_t>& got,
                const std::vector<int32_t>& ref) {
    if (got.size() != ref.size()) {
        return static_cast<int>(std::max(got.size(), ref.size()));
    }
    int mismatches = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (got[i] != ref[i]) ++mismatches;
    }
    return mismatches;
}

bool float_close(float v, float ref) {
    return std::isfinite(v) && std::fabs(v - ref) < 1e-4f;
}

std::string shape_str(const std::vector<int64_t>& s) {
    std::string r = "[";
    for (size_t i = 0; i < s.size(); ++i) {
        if (i) r += ",";
        r += std::to_string(s[i]);
    }
    r += "]";
    return r;
}

struct TestSummary {
    int passed = 0;
    int failed = 0;
};

void print_result(const std::string& name, bool pass) {
    std::cout << (pass ? "[PASS] " : "[FAIL] ") << name << std::endl;
    std::cout << std::endl;
}

fs::path resolve_sample_case_dir(const fs::path& root,
                                 const std::string& case_name) {
    fs::path p = root / "sample_data" / case_name;
    if (!fs::exists(p)) {
        p = root / ".." / "sample_data" / case_name;
    }
    return p;
}

// ----------------------------------------------------------------------------
// Common runner
// ----------------------------------------------------------------------------
std::vector<Ort::Value> run_session(
    Ort::Session& session,
    const std::vector<const char*>& input_names,
    const std::vector<Ort::Value>& inputs,
    const std::vector<const char*>& output_names) {
    return session.Run(Ort::RunOptions{nullptr},
                       input_names.data(), inputs.data(), inputs.size(),
                       output_names.data(), output_names.size());
}

std::vector<float> output_float(const Ort::Value& v,
                                std::vector<int64_t>* shape_out = nullptr) {
    auto ti = v.GetTensorTypeAndShapeInfo();
    if (ti.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        throw std::runtime_error("output is not float32");
    }
    const std::vector<int64_t> shape = ti.GetShape();
    int64_t count = 1;
    for (int64_t d : shape) count *= d;
    if (shape_out) *shape_out = shape;
    const float* p = v.GetTensorData<float>();
    return std::vector<float>(p, p + count);
}

std::vector<int32_t> output_int32(const Ort::Value& v,
                                  std::vector<int64_t>* shape_out = nullptr) {
    auto ti = v.GetTensorTypeAndShapeInfo();
    if (ti.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32) {
        throw std::runtime_error("output is not int32");
    }
    const std::vector<int64_t> shape = ti.GetShape();
    int64_t count = 1;
    for (int64_t d : shape) count *= d;
    if (shape_out) *shape_out = shape;
    const int32_t* p = v.GetTensorData<int32_t>();
    return std::vector<int32_t>(p, p + count);
}

void check_output_shape(const std::string& what,
                        const std::vector<int64_t>& got,
                        const std::vector<int64_t>& expected) {
    if (got != expected) {
        throw std::runtime_error(what + " shape mismatch: got " +
                                 shape_str(got) + " expected " +
                                 shape_str(expected));
    }
}

// ----------------------------------------------------------------------------
// Test 1-3: single-node conv models
// ----------------------------------------------------------------------------
bool test_conv_case(Ort::Env& env, TestSummary& summary,
                    const fs::path& dll_path, const fs::path& root,
                    const std::string& name, const std::string& model_file,
                    const fs::path& data_dir, bool has_bias,
                    int64_t kD, int64_t kH, int64_t kW) {
    std::cout << "=== test " << name << " (" << model_file << ") ===" << std::endl;
    try {
        const fs::path sample_dir = data_dir;
        const auto in_feat = read_bin<float>(sample_dir / "in_feat.bin");
        const auto in_idx = read_bin<int32_t>(sample_dir / "in_idx.bin");
        const auto weight = read_bin<float>(sample_dir / "weight.bin");
        const auto ref_out = read_bin<float>(sample_dir / "ref_out.bin");
        const auto ref_idx = read_bin<int32_t>(sample_dir / "ref_out_idx.bin");
        std::vector<float> bias;
        if (has_bias) {
            bias = read_bin<float>(sample_dir / "bias.bin");
        }
        if (in_idx.size() % 4 != 0) {
            throw std::runtime_error("in_idx.bin is not [N,4]");
        }
        const int64_t N = static_cast<int64_t>(in_idx.size() / 4);
        if (in_feat.size() % static_cast<size_t>(N) != 0) {
            throw std::runtime_error("in_feat.bin size mismatch");
        }
        const int64_t C_in = static_cast<int64_t>(in_feat.size() / N);
        const int64_t KV = kD * kH * kW;
        if (KV <= 0 || weight.size() % static_cast<size_t>(KV * C_in) != 0) {
            throw std::runtime_error("weight.bin size mismatch");
        }
        const int64_t C_out = static_cast<int64_t>(weight.size() / (KV * C_in));
        if (ref_out.size() % static_cast<size_t>(C_out) != 0) {
            throw std::runtime_error("ref_out.bin size mismatch");
        }
        const int64_t ref_rows = static_cast<int64_t>(ref_out.size() / C_out);
        if (ref_idx.size() != static_cast<size_t>(ref_rows) * 4) {
            throw std::runtime_error("ref_out_idx.bin size mismatch");
        }
        if (has_bias && static_cast<int64_t>(bias.size()) != C_out) {
            throw std::runtime_error("bias.bin size mismatch");
        }
        std::cout << "N=" << N << ", C_in=" << C_in << ", C_out=" << C_out
                  << ", kernel=[" << kD << "," << kH << "," << kW << "]"
                  << ", KV=" << KV << std::endl;

        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(1);
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_BASIC);
        OrtCUDAProviderOptions cuda{};
        cuda.device_id = 0;
        opts.AppendExecutionProvider_CUDA(cuda);
        opts.RegisterCustomOpsLibrary(dll_path.c_str());
        const fs::path model_path = root / "models" / model_file;
        Ort::Session session(env, model_path.c_str(), opts);

        const auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        const int64_t feat_shape[2] = {N, C_in};
        const int64_t idx_shape[2] = {N, 4};
        const int64_t w_shape[5] = {C_out, kD, kH, kW, C_in};

        std::vector<float> feat_copy = in_feat;
        std::vector<int32_t> idx_copy = in_idx;
        std::vector<float> weight_copy = weight;
        std::vector<float> bias_copy = bias;

        std::vector<const char*> in_names = {"features", "indices", "weight"};
        std::vector<Ort::Value> inputs;
        inputs.push_back(Ort::Value::CreateTensor<float>(
            mem, feat_copy.data(), feat_copy.size(), feat_shape, 2));
        inputs.push_back(Ort::Value::CreateTensor<int32_t>(
            mem, idx_copy.data(), idx_copy.size(), idx_shape, 2));
        inputs.push_back(Ort::Value::CreateTensor<float>(
            mem, weight_copy.data(), weight_copy.size(), w_shape, 5));
        if (has_bias) {
            const int64_t b_shape[1] = {C_out};
            in_names.push_back("bias");
            inputs.push_back(Ort::Value::CreateTensor<float>(
                mem, bias_copy.data(), bias_copy.size(), b_shape, 1));
        }

        const std::vector<const char*> out_names = {"out_features", "out_indices"};
        auto outputs = run_session(session, in_names, inputs, out_names);
        if (outputs.size() != 2) {
            throw std::runtime_error("expected 2 outputs");
        }
        std::vector<int64_t> f_shape_out;
        std::vector<int64_t> i_shape_out;
        const auto out_feat = output_float(outputs[0], &f_shape_out);
        const auto out_idx = output_int32(outputs[1], &i_shape_out);
        std::cout << "out_features shape: " << shape_str(f_shape_out)
                  << ", out_indices shape: " << shape_str(i_shape_out)
                  << std::endl;

        check_output_shape("out_features", f_shape_out, {ref_rows, C_out});
        check_output_shape("out_indices", i_shape_out, {ref_rows, 4});

        const auto stats = compare_float(out_feat, ref_out);
        const int idx_mismatches = compare_int(out_idx, ref_idx);
        std::cout << std::setprecision(9);
        std::cout << "max_abs_diff  = " << stats.max_abs_diff << std::endl;
        std::cout << "mean_abs_diff = " << stats.mean_abs_diff << std::endl;
        if (out_feat.size() >= 4 && ref_out.size() >= 4) {
            std::cout << "cpp_out[0..3] = " << out_feat[0] << ", " << out_feat[1]
                      << ", " << out_feat[2] << ", " << out_feat[3] << std::endl;
            std::cout << "ref_out[0..3] = " << ref_out[0] << ", " << ref_out[1]
                      << ", " << ref_out[2] << ", " << ref_out[3] << std::endl;
        }
        std::cout << "out_indices mismatches = " << idx_mismatches
                  << " (total " << out_idx.size() << " ints)" << std::endl;

        const bool pass = std::isfinite(stats.max_abs_diff) &&
                          stats.max_abs_diff < 1e-4f && idx_mismatches == 0;
        print_result(name, pass);
        if (pass) ++summary.passed; else ++summary.failed;
        return pass;
    } catch (const std::exception& e) {
        std::cout << "[FAIL] " << name << " exception: " << e.what() << std::endl;
        std::cout << std::endl;
        ++summary.failed;
        return false;
    }
}

// ----------------------------------------------------------------------------
// Test 4: SparseToDense
// ----------------------------------------------------------------------------
bool test_sparse_to_dense(Ort::Env& env, TestSummary& summary,
                          const fs::path& dll_path, const fs::path& root) {
    const std::string name = "test_sparse_to_dense";
    std::cout << "=== test " << name << " (sparse_to_dense.onnx) ===" << std::endl;
    try {
        const fs::path data_dir = root / "test_data";
        const auto in_feat = read_bin<float>(data_dir / "sparse_to_dense_in_feat.bin");
        const auto in_idx = read_bin<int32_t>(data_dir / "sparse_to_dense_in_idx.bin");
        const auto ref_dense = read_bin<float>(data_dir / "sparse_to_dense_ref_dense.bin");
        const int64_t N = static_cast<int64_t>(in_idx.size() / 4);
        const int64_t C = static_cast<int64_t>(in_feat.size() / N);

        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(1);
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_BASIC);
        OrtCUDAProviderOptions cuda{};
        cuda.device_id = 0;
        opts.AppendExecutionProvider_CUDA(cuda);
        opts.RegisterCustomOpsLibrary(dll_path.c_str());
        Ort::Session session(env, (root / "models" / "sparse_to_dense.onnx").c_str(), opts);

        const auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        const int64_t f_shape[2] = {N, C};
        const int64_t i_shape[2] = {N, 4};
        std::vector<float> feat_copy = in_feat;
        std::vector<int32_t> idx_copy = in_idx;
        std::vector<Ort::Value> inputs;
        inputs.push_back(Ort::Value::CreateTensor<float>(
            mem, feat_copy.data(), feat_copy.size(), f_shape, 2));
        inputs.push_back(Ort::Value::CreateTensor<int32_t>(
            mem, idx_copy.data(), idx_copy.size(), i_shape, 2));
        const std::vector<const char*> in_names = {"features", "indices"};
        const std::vector<const char*> out_names = {"dense"};
        auto outputs = run_session(session, in_names, inputs, out_names);
        std::vector<int64_t> out_shape;
        const auto dense = output_float(outputs[0], &out_shape);
        std::cout << "dense shape: " << shape_str(out_shape) << std::endl;
        check_output_shape("dense", out_shape, {1, C, 10, 10, 10});
        const auto stats = compare_float(dense, ref_dense);
        std::cout << std::setprecision(9);
        std::cout << "max_abs_diff  = " << stats.max_abs_diff << std::endl;
        std::cout << "mean_abs_diff = " << stats.mean_abs_diff << std::endl;
        if (dense.size() >= 4 && ref_dense.size() >= 4) {
            std::cout << "cpp_out[0..3] = " << dense[0] << ", " << dense[1] << ", "
                      << dense[2] << ", " << dense[3] << std::endl;
            std::cout << "ref_out[0..3] = " << ref_dense[0] << ", " << ref_dense[1]
                      << ", " << ref_dense[2] << ", " << ref_dense[3] << std::endl;
        }
        const bool pass = std::isfinite(stats.max_abs_diff) && stats.max_abs_diff < 1e-4f;
        print_result(name, pass);
        if (pass) ++summary.passed; else ++summary.failed;
        return pass;
    } catch (const std::exception& e) {
        std::cout << "[FAIL] " << name << " exception: " << e.what() << std::endl;
        std::cout << std::endl;
        ++summary.failed;
        return false;
    }
}

// ----------------------------------------------------------------------------
// Test 5: mini chain
// ----------------------------------------------------------------------------
bool test_mini_chain(Ort::Env& env, TestSummary& summary,
                     const fs::path& dll_path, const fs::path& root,
                     const std::string& name, const std::string& file_prefix,
                     int64_t expected_n) {
    std::cout << "=== test " << name << " (mini_chain.onnx, "
              << file_prefix << ", expected N=" << expected_n << ") ===" << std::endl;
    try {
        const fs::path data_dir = root / "test_data";
        const auto in_feat = read_bin<float>(data_dir / (file_prefix + "_in_feat.bin"));
        const auto in_idx = read_bin<int32_t>(data_dir / (file_prefix + "_in_idx.bin"));
        const auto ref_dense = read_bin<float>(data_dir / (file_prefix + "_ref_dense.bin"));
        const int64_t N = static_cast<int64_t>(in_idx.size() / 4);
        if (N != expected_n) {
            throw std::runtime_error("unexpected input N=" + std::to_string(N) +
                                     " expected " + std::to_string(expected_n));
        }
        const int64_t C_in = static_cast<int64_t>(in_feat.size() / N);
        std::cout << "N=" << N << ", C_in=" << C_in << std::endl;

        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(1);
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_BASIC);
        OrtCUDAProviderOptions cuda{};
        cuda.device_id = 0;
        opts.AppendExecutionProvider_CUDA(cuda);
        opts.RegisterCustomOpsLibrary(dll_path.c_str());
        Ort::Session session(env, (root / "models" / "mini_chain.onnx").c_str(), opts);

        const auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        const int64_t f_shape[2] = {N, C_in};
        const int64_t i_shape[2] = {N, 4};
        std::vector<float> feat_copy = in_feat;
        std::vector<int32_t> idx_copy = in_idx;
        std::vector<Ort::Value> inputs;
        inputs.push_back(Ort::Value::CreateTensor<float>(
            mem, feat_copy.data(), feat_copy.size(), f_shape, 2));
        inputs.push_back(Ort::Value::CreateTensor<int32_t>(
            mem, idx_copy.data(), idx_copy.size(), i_shape, 2));
        const std::vector<const char*> in_names = {"features", "indices"};
        const std::vector<const char*> out_names = {"dense"};
        auto outputs = run_session(session, in_names, inputs, out_names);
        std::vector<int64_t> out_shape;
        const auto dense = output_float(outputs[0], &out_shape);
        std::cout << "dense shape: " << shape_str(out_shape) << std::endl;
        check_output_shape("dense", out_shape, {1, 8, 5, 5, 5});
        const auto stats = compare_float(dense, ref_dense);
        std::cout << std::setprecision(9);
        std::cout << "max_abs_diff  = " << stats.max_abs_diff << std::endl;
        std::cout << "mean_abs_diff = " << stats.mean_abs_diff << std::endl;
        if (dense.size() >= 4 && ref_dense.size() >= 4) {
            std::cout << "cpp_out[0..3] = " << dense[0] << ", " << dense[1] << ", "
                      << dense[2] << ", " << dense[3] << std::endl;
            std::cout << "ref_out[0..3] = " << ref_dense[0] << ", " << ref_dense[1]
                      << ", " << ref_dense[2] << ", " << ref_dense[3] << std::endl;
        }
        const bool pass = std::isfinite(stats.max_abs_diff) && stats.max_abs_diff < 1e-4f;
        print_result(name, pass);
        if (pass) ++summary.passed; else ++summary.failed;
        return pass;
    } catch (const std::exception& e) {
        std::cout << "[FAIL] " << name << " exception: " << e.what() << std::endl;
        std::cout << std::endl;
        ++summary.failed;
        return false;
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const fs::path root = (argc > 1) ? fs::path(argv[1]) : fs::current_path();
        const fs::path exe_dir = get_exe_dir();
        const fs::path dll_path = exe_dir / "ort_spconv_ops.dll";
        std::cout << "=== spconv ORT custom-op verification ===" << std::endl;
        std::cout << "onnx_root = " << root.string() << std::endl;
        std::cout << "ort_dll   = " << dll_path.string() << std::endl;
        std::cout << "ORT API version: " << ORT_API_VERSION << std::endl;
        {
            auto providers = Ort::GetAvailableProviders();
            std::cout << "ORT providers: ";
            for (size_t i = 0; i < providers.size(); ++i) {
                if (i) std::cout << ", ";
                std::cout << providers[i];
            }
            std::cout << std::endl;
        }
        if (!fs::exists(dll_path)) {
            throw std::runtime_error("custom op DLL not found: " + dll_path.string());
        }

        Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "spconv_ort_test");
        TestSummary summary;
        test_conv_case(env, summary, dll_path, root, "test_subm", "subm.onnx",
                       resolve_sample_case_dir(root, "subm"), false, 3, 3, 3);
        test_conv_case(env, summary, dll_path, root, "test_spconv_s2", "spconv_s2.onnx",
                       resolve_sample_case_dir(root, "spconv_s2"), false, 3, 3, 3);
        test_conv_case(env, summary, dll_path, root, "test_bias_relu", "bias_relu.onnx",
                       resolve_sample_case_dir(root, "bias_relu"), true, 3, 3, 3);
        test_conv_case(env, summary, dll_path, root, "test_spconv_311", "spconv_311.onnx",
                       root / "test_data" / "spconv_311", false, 3, 1, 1);
        test_sparse_to_dense(env, summary, dll_path, root);
        test_mini_chain(env, summary, dll_path, root, "test_mini_chain",
                        "mini_chain", 64);
        test_mini_chain(env, summary, dll_path, root, "test_dynamic_n",
                        "mini_chain_dynN", 128);

        std::cout << "=== summary: " << summary.passed << " passed, "
                  << summary.failed << " failed ===" << std::endl;
        if (summary.failed == 0 && summary.passed == 7) {
            std::cout << "[ALL PASS] 7/7 ORT bare spconv tests passed." << std::endl;
            return 0;
        }
        std::cout << "[FAILED] Some ORT tests failed." << std::endl;
        return 1;
    } catch (const std::exception& e) {
        std::cout << "[FAIL] fatal exception: " << e.what() << std::endl;
        return 2;
    }
}

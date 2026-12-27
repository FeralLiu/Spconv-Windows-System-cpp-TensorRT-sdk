// ONNX Runtime custom operators backed by the prebuilt bare spconv.dll
// (spconv 2.3.8 Native algorithm, algo = 0).
//
// Domain: spconv_custom (opset version 1)
//   SubMConv3d(features, indices, weight, [bias])   -> (out_features, out_indices)
//   SparseConv3d(features, indices, weight, [bias]) -> (out_features, out_indices)
//   SparseToDense(features, indices)                -> dense
//
// Built as ort_spconv_ops.dll and loaded through
// OrtSessionOptions::RegisterCustomOpsLibrary("ort_spconv_ops.dll").
//
// Notes:
//   * spconv.dll is used as-is (no recompilation): conv kernels run on GPU via
//     StaticAllocator + SpconvOps::get_indice_pairs + ConvGemmOps::indice_conv.
//   * spconv 2.3.8's SubM center-offset GEMM (indice_conv_init_gemm) hardcodes
//     the legacy default stream (stream_int default = 0 in the base class).
//     To avoid a cross-stream race with ORT's compute stream, index-pair
//     generation runs on ORT's stream (ctx.GetGPUComputeStream()), then we
//     synchronize and run indice_conv on stream 0, followed by a host sync
//     before returning. SparseToDense launches its CUDA kernel directly on
//     ORT's compute stream.

#define ORT_API_MANUAL_INIT
#include <onnxruntime_cxx_api.h>
#undef ORT_API_MANUAL_INIT

#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

#include <tensorview/tensor.h>
#include <spconvlib/spconv/csrc/sparse/all/SpconvOps.h>
#include <spconvlib/spconv/csrc/sparse/alloc/StaticAllocator.h>
#include <spconvlib/spconv/csrc/sparse/convops/SimpleExternalSpconvMatmul.h>
#include <spconvlib/spconv/csrc/sparse/convops/gemmops/GemmTunerSimple.h>
#include <spconvlib/spconv/csrc/sparse/convops/spops/ConvGemmOps.h>
#include <spconvlib/cumm/gemm/main/GemmMainUnitTest.h>

#include "sparse_to_dense.h"

namespace {

// ----------------------------------------------------------------------------
// Small helpers
// ----------------------------------------------------------------------------
void check_ort(const OrtApi& api, OrtStatus* status, const char* what) {
    if (status != nullptr) {
        std::string msg = std::string(what) + ": " + api.GetErrorMessage(status);
        api.ReleaseStatus(status);
        throw std::runtime_error(msg);
    }
}

void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + " failed: " +
                                 cudaGetErrorString(err));
    }
}

bool try_get_ints(const OrtApi& api, const OrtKernelInfo* info,
                  const char* name, std::vector<int64_t>& out) {
    size_t size = 0;
    OrtStatus* status = api.KernelInfoGetAttributeArray_int64(info, name, nullptr, &size);
    if (status != nullptr) {
        api.ReleaseStatus(status);
        return false;
    }
    out.resize(size);
    status = api.KernelInfoGetAttributeArray_int64(info, name, out.data(), &size);
    if (status != nullptr) {
        std::string msg = api.GetErrorMessage(status);
        api.ReleaseStatus(status);
        throw std::runtime_error(std::string("KernelInfoGetAttributeArray_int64(") +
                                 name + ") failed: " + msg);
    }
    out.resize(size);
    return true;
}

std::vector<int64_t> get_ints(const OrtApi& api, const OrtKernelInfo* info,
                              const char* name, std::vector<int64_t> def = {}) {
    std::vector<int64_t> out;
    if (!try_get_ints(api, info, name, out)) {
        if (def.empty()) {
            throw std::runtime_error(std::string("Missing required int array attribute: ") + name);
        }
        return def;
    }
    return out;
}

int64_t get_int64(const OrtApi& api, const OrtKernelInfo* info,
                  const char* name, int64_t def) {
    int64_t value = 0;
    OrtStatus* status = api.KernelInfoGetAttribute_int64(info, name, &value);
    if (status != nullptr) {
        api.ReleaseStatus(status);
        return def;
    }
    return value;
}

std::string get_string(const OrtApi& api, const OrtKernelInfo* info,
                       const char* name, const std::string& def) {
    size_t size = 0;
    OrtStatus* status = api.KernelInfoGetAttribute_string(info, name, nullptr, &size);
    if (status != nullptr) {
        api.ReleaseStatus(status);
        return def;
    }
    std::vector<char> buf(size + 1, '\0');
    size_t cap = size + 1;
    status = api.KernelInfoGetAttribute_string(info, name, buf.data(), &cap);
    if (status != nullptr) {
        api.ReleaseStatus(status);
        return def;
    }
    return std::string(buf.data());
}

tv::Tensor make_view(void* ptr, const std::vector<int64_t>& shape, int dtype) {
    return tv::from_blob(ptr, shape, tv::DType(dtype), /*device=*/0);
}

std::vector<int> to_int_vec(const std::vector<int64_t>& v) {
    std::vector<int> r;
    r.reserve(v.size());
    for (int64_t x : v) {
        r.push_back(static_cast<int>(x));
    }
    return r;
}

int64_t product(const std::vector<int64_t>& v) {
    int64_t p = 1;
    for (int64_t x : v) {
        p *= x;
    }
    return p;
}

tv::gemm::Activation parse_activation(const std::string& name) {
    if (name.empty() || name == "None") {
        return tv::gemm::Activation::kNone;
    }
    if (name == "ReLU") {
        return tv::gemm::Activation::kReLU;
    }
    if (name == "Sigmoid") {
        return tv::gemm::Activation::kSigmoid;
    }
    if (name == "LeakyReLU") {
        return tv::gemm::Activation::kLeakyReLU;
    }
    throw std::runtime_error("Unsupported activation: " + name);
}

std::tuple<int, int> current_cuda_arch() {
    int major = 0;
    int minor = 0;
    cudaError_t e1 = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0);
    cudaError_t e2 = cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0);
    if (e1 != cudaSuccess || e2 != cudaSuccess) {
        if (e1 != cudaSuccess) cudaGetLastError();
        if (e2 != cudaSuccess) cudaGetLastError();
        return std::make_tuple(8, 9);
    }
    return std::make_tuple(major, minor);
}

// ----------------------------------------------------------------------------
// ConvKernel: shared implementation for SubMConv3d and SparseConv3d
// ----------------------------------------------------------------------------
struct ConvKernel {
    const OrtApi* api = nullptr;
    bool subm = false;
    std::vector<int64_t> spatial_shape;
    std::vector<int64_t> kernel_size;
    std::vector<int64_t> stride;
    std::vector<int64_t> padding;
    std::vector<int64_t> dilation;
    int algo = 0;
    bool has_bias = false;
    std::string activation = "None";
    tv::gemm::Activation act_type = tv::gemm::Activation::kNone;

    ConvKernel(const OrtApi& api_, const OrtKernelInfo* info, bool subm_)
        : api(&api_), subm(subm_) {
        spatial_shape = get_ints(api_, info, "spatial_shape");
        kernel_size = get_ints(api_, info, "kernel_size");
        stride = get_ints(api_, info, "stride", {1, 1, 1});
        if (stride.size() == 1) stride.assign(3, stride[0]);
        padding = get_ints(api_, info, "padding", {0, 0, 0});
        if (padding.size() == 1) padding.assign(3, padding[0]);
        dilation = get_ints(api_, info, "dilation", {1, 1, 1});
        if (dilation.size() == 1) dilation.assign(3, dilation[0]);
        algo = static_cast<int>(get_int64(api_, info, "algo", 0));
        has_bias = get_int64(api_, info, "has_bias", 0) != 0;
        activation = get_string(api_, info, "activation", "None");
        act_type = parse_activation(activation);

        if (spatial_shape.size() != 3) {
            throw std::runtime_error("spatial_shape attribute must have 3 elements");
        }
        if (kernel_size.size() != 3 || stride.size() != 3 ||
            padding.size() != 3 || dilation.size() != 3) {
            throw std::runtime_error("kernel_size/stride/padding/dilation must have 3 elements");
        }
        if (algo != 0) {
            throw std::runtime_error("only Native algorithm (algo=0) is supported");
        }
    }

    OrtStatusPtr ComputeV2(OrtKernelContext* context_raw) {
        try {
            Ort::KernelContext ctx(context_raw);
            if (ctx.GetInputCount() < 3) {
                throw std::runtime_error("spconv conv op expects at least 3 inputs");
            }
            Ort::ConstValue features_v = ctx.GetInput(0);
            Ort::ConstValue indices_v = ctx.GetInput(1);
            Ort::ConstValue weight_v = ctx.GetInput(2);
            if (!features_v || !indices_v || !weight_v) {
                throw std::runtime_error("missing required input tensor (features/indices/weight)");
            }

            auto f_ti = features_v.GetTensorTypeAndShapeInfo();
            auto i_ti = indices_v.GetTensorTypeAndShapeInfo();
            auto w_ti = weight_v.GetTensorTypeAndShapeInfo();
            if (f_ti.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
                w_ti.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
                i_ti.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32) {
                throw std::runtime_error("invalid input dtypes (expected features/weight float32, indices int32)");
            }
            const std::vector<int64_t> f_shape = f_ti.GetShape();
            const std::vector<int64_t> i_shape = i_ti.GetShape();
            const std::vector<int64_t> w_shape = w_ti.GetShape();
            if (f_shape.size() != 2 || i_shape.size() != 2 || i_shape[1] != 4 ||
                w_shape.size() != 5) {
                throw std::runtime_error("invalid input ranks (features [N,C], indices [N,4], weight [Cout,kD,kH,kW,Cin])");
            }
            const int64_t N = f_shape[0];
            const int64_t C_in = f_shape[1];
            const int64_t C_out = w_shape[0];
            if (i_shape[0] != N || w_shape[1] != kernel_size[0] ||
                w_shape[2] != kernel_size[1] || w_shape[3] != kernel_size[2] ||
                w_shape[4] != C_in) {
                throw std::runtime_error("input shape mismatch (features/indices/weight)");
            }

            const float* bias_ptr = nullptr;
            if (has_bias) {
                if (ctx.GetInputCount() < 4) {
                    throw std::runtime_error("has_bias=1 but bias input is missing");
                }
                Ort::ConstValue bias_v = ctx.GetInput(3);
                if (!bias_v) {
                    throw std::runtime_error("has_bias=1 but bias input is null");
                }
                auto b_ti = bias_v.GetTensorTypeAndShapeInfo();
                if (b_ti.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
                    throw std::runtime_error("bias must be float32");
                }
                const std::vector<int64_t> b_shape = b_ti.GetShape();
                if (b_shape.size() != 1 || b_shape[0] != C_out) {
                    throw std::runtime_error("bias shape must be [C_out]");
                }
                bias_ptr = bias_v.GetTensorData<float>();
            }

            cudaStream_t ort_stream =
                static_cast<cudaStream_t>(ctx.GetGPUComputeStream());
            if (ort_stream == nullptr) {
                throw std::runtime_error("ORT CUDA compute stream is null (CUDAExecutionProvider required)");
            }
            const std::uintptr_t ort_stream_int =
                reinterpret_cast<std::uintptr_t>(ort_stream);

            const float* feat_ptr = features_v.GetTensorData<float>();
            const int32_t* idx_ptr = indices_v.GetTensorData<int32_t>();
            const float* weight_ptr = weight_v.GetTensorData<float>();

            tv::Tensor feat_tv = make_view(const_cast<float*>(feat_ptr),
                                           {N, C_in}, tv::float32);
            tv::Tensor idx_tv = make_view(const_cast<int32_t*>(idx_ptr),
                                          {N, 4}, tv::int32);
            tv::Tensor weight_tv = make_view(const_cast<float*>(weight_ptr),
                                             {C_out, kernel_size[0], kernel_size[1],
                                              kernel_size[2], C_in},
                                             tv::float32);
            tv::Tensor bias_tv;
            if (has_bias) {
                bias_tv = make_view(const_cast<float*>(bias_ptr), {C_out}, tv::float32);
            }

            const int64_t KV = product(kernel_size);
            if (KV <= 0 || N < 0) {
                throw std::runtime_error("invalid problem size");
            }
            const int64_t max_pairs = N * KV;

            // Workspace tensors (device 0), matching docs/api_notes.md key tables.
            tv::Tensor pair_fwd = tv::empty({2, KV, N}, tv::int32, 0);
            tv::Tensor indice_num_per_loc = tv::empty({KV}, tv::int32, 0);
            tv::Tensor hash_kv;
            tv::Tensor out_indices_ws;
            tv::Tensor pairs_uniq;
            tv::Tensor pairs_uniq_backup;
            if (subm) {
                hash_kv = tv::empty({2, 2 * N}, tv::int32, 0);
                out_indices_ws = tv::empty({N, 4}, tv::int32, 0);
            } else {
                hash_kv = tv::empty({2, 2 * max_pairs}, tv::int32, 0);
                out_indices_ws = tv::empty({max_pairs, 4}, tv::int32, 0);
                pairs_uniq = tv::empty({max_pairs + 1}, tv::int32, 0);
                pairs_uniq_backup = tv::empty({max_pairs + 1}, tv::int32, 0);
            }
            const int64_t buf_rows = subm ? N : max_pairs;
            tv::Tensor inp_buffer = tv::empty({buf_rows, C_in}, tv::float32, 0);
            tv::Tensor out_buffer = tv::empty({buf_rows, C_out}, tv::float32, 0);

            check_cuda(cudaMemsetAsync(pair_fwd.raw_data(), 0xFF,
                                       static_cast<size_t>(pair_fwd.nbytes()),
                                       ort_stream),
                       "memset PairFwd -1");
            check_cuda(cudaMemsetAsync(indice_num_per_loc.raw_data(), 0,
                                       static_cast<size_t>(indice_num_per_loc.nbytes()),
                                       ort_stream),
                       "memset IndiceNumPerLoc");
            if (!subm) {
                check_cuda(cudaMemsetAsync(pairs_uniq.raw_data(), 0,
                                           static_cast<size_t>(pairs_uniq.nbytes()),
                                           ort_stream),
                           "memset IndicePairsUniq");
                check_cuda(cudaMemsetAsync(pairs_uniq_backup.raw_data(), 0,
                                           static_cast<size_t>(pairs_uniq_backup.nbytes()),
                                           ort_stream),
                           "memset IndicePairsUniqBackup");
                check_cuda(cudaMemsetAsync(out_indices_ws.raw_data(), 0xFF,
                                           static_cast<size_t>(out_indices_ws.nbytes()),
                                           ort_stream),
                           "memset OutIndices");
            }

            std::unordered_map<std::string, tv::Tensor> alloc_dict;
            alloc_dict["PairFwd"] = pair_fwd;
            alloc_dict["IndiceNumPerLoc"] = indice_num_per_loc;
            alloc_dict["HashKOrKV"] = hash_kv;
            alloc_dict["OutIndices"] = out_indices_ws;
            alloc_dict["Features"] = feat_tv;
            alloc_dict["Filters"] = weight_tv;
            alloc_dict["InpBuffer"] = inp_buffer;
            alloc_dict["OutBuffer"] = out_buffer;
            if (subm) {
                alloc_dict["IndicesNum"] = indice_num_per_loc;
                alloc_dict["IndicePairs"] = pair_fwd;
                alloc_dict["IndiceNum"] = indice_num_per_loc;
            } else {
                alloc_dict["IndicePairsUniq"] = pairs_uniq;
                alloc_dict["IndicePairsUniqBackup"] = pairs_uniq_backup;
            }

            const std::vector<int> spatial_i = to_int_vec(spatial_shape);
            const std::vector<int> ksize_i = to_int_vec(kernel_size);
            const std::vector<int> stride_i = to_int_vec(stride);
            const std::vector<int> padding_i = to_int_vec(padding);
            const std::vector<int> dilation_i = to_int_vec(dilation);
            const std::vector<int> out_padding = {0, 0, 0};

            using StaticAlloc = spconvlib::spconv::csrc::sparse::alloc::StaticAllocator;
            StaticAlloc alloc(alloc_dict);
            int num_act_out = 0;
            try {
                num_act_out = spconvlib::spconv::csrc::sparse::all::SpconvOps::get_indice_pairs(
                    alloc, idx_tv, /*batch_size=*/1, spatial_i,
                    /*algo=*/0, ksize_i, stride_i, padding_i, dilation_i,
                    out_padding, subm, /*transposed=*/false, ort_stream_int);
            } catch (const std::exception& e) {
                throw std::runtime_error(std::string("get_indice_pairs failed: ") + e.what());
            }
            // Ensure index pairs (and any prior ORT stream work) are complete
            // before the stream-0 indice_conv call below.
            check_cuda(cudaStreamSynchronize(ort_stream),
                       "cudaStreamSynchronize(ORT stream) after get_indice_pairs");

            int64_t n_out = static_cast<int64_t>(num_act_out);
            if (subm && n_out != N) {
                throw std::runtime_error("SubMConv3d output voxel count mismatch");
            }
            if (n_out < 0 || n_out > max_pairs) {
                throw std::runtime_error("invalid num_act_out from get_indice_pairs");
            }

            const int64_t feat_out_dims[2] = {n_out, C_out};
            const int64_t idx_out_dims[2] = {n_out, 4};
            Ort::UnownedValue out_feat_v = ctx.GetOutput(0, feat_out_dims, 2);
            Ort::UnownedValue out_idx_v = ctx.GetOutput(1, idx_out_dims, 2);
            float* out_feat_ptr = out_feat_v.GetTensorMutableData<float>();
            int32_t* out_idx_ptr = out_idx_v.GetTensorMutableData<int32_t>();

            // out_indices: SubM returns input indices; strided returns the
            // unique output coordinates written into the workspace buffer.
            const int32_t* idx_src = subm
                ? idx_ptr
                : reinterpret_cast<const int32_t*>(out_indices_ws.raw_data());
            if (n_out > 0) {
                check_cuda(cudaMemcpyAsync(out_idx_ptr, idx_src,
                                           static_cast<size_t>(n_out) * 4 * sizeof(int32_t),
                                           cudaMemcpyDeviceToDevice,
                                           static_cast<cudaStream_t>(0)),
                           "cudaMemcpyAsync out_indices");
            }

            tv::Tensor out_feat_tv = make_view(out_feat_ptr, {n_out, C_out}, tv::float32);
            tv::Tensor out_idx_tv = make_view(out_idx_ptr, {n_out, 4}, tv::int32);

            std::unordered_map<std::string, tv::Tensor> alloc_dict2 = alloc_dict;
            alloc_dict2["OutFeatures"] = out_feat_tv;
            alloc_dict2["OutIndices"] = out_idx_tv;
            StaticAlloc alloc2(alloc_dict2);

            if (n_out > 0) {
                using ExtMM = spconvlib::spconv::csrc::sparse::convops::SimpleExternalSpconvMatmul;
                using GemmTuner = spconvlib::spconv::csrc::sparse::convops::gemmops::GemmTunerSimple;
                ExtMM ext_mm(alloc2);
                GemmTuner gemm_tuner(spconvlib::cumm::gemm::main::GemmMainUnitTest::get_all_algo_desp());
                const std::tuple<int, int> arch = current_cuda_arch();
                try {
                    spconvlib::spconv::csrc::sparse::convops::spops::ConvGemmOps::indice_conv(
                        alloc2, ext_mm, gemm_tuner,
                        /*all_w_is_krsc=*/true, /*filter_hwio=*/false,
                        feat_tv, weight_tv, pair_fwd, indice_num_per_loc,
                        arch, num_act_out,
                        /*inverse=*/false, /*subm=*/subm,
                        /*algo=*/0, /*stream_int=*/0,
                        bias_tv, /*act_alpha=*/0.0f, /*act_beta=*/0.0f,
                        act_type, /*use_tf32=*/false);
                } catch (const std::exception& e) {
                    throw std::runtime_error(std::string("indice_conv failed: ") + e.what());
                }
                check_cuda(cudaStreamSynchronize(static_cast<cudaStream_t>(0)),
                           "cudaStreamSynchronize(0) after indice_conv");
            }
            return nullptr;
        } catch (const std::exception& e) {
            return Ort::GetApi().CreateStatus(ORT_RUNTIME_EXCEPTION, e.what());
        } catch (...) {
            return Ort::GetApi().CreateStatus(ORT_RUNTIME_EXCEPTION,
                                              "unknown exception in spconv conv kernel");
        }
    }
};

// ----------------------------------------------------------------------------
// SparseToDenseKernel
// ----------------------------------------------------------------------------
struct SparseToDenseKernel {
    const OrtApi* api = nullptr;
    std::vector<int64_t> spatial_shape;
    int64_t batch_size = 1;

    SparseToDenseKernel(const OrtApi& api_, const OrtKernelInfo* info) : api(&api_) {
        spatial_shape = get_ints(api_, info, "spatial_shape");
        batch_size = get_int64(api_, info, "batch_size", 1);
        if (spatial_shape.size() != 3) {
            throw std::runtime_error("spatial_shape attribute must have 3 elements");
        }
        if (batch_size <= 0) {
            throw std::runtime_error("batch_size must be > 0");
        }
    }

    OrtStatusPtr ComputeV2(OrtKernelContext* context_raw) {
        try {
            Ort::KernelContext ctx(context_raw);
            if (ctx.GetInputCount() < 2) {
                throw std::runtime_error("SparseToDense expects 2 inputs (features, indices)");
            }
            Ort::ConstValue features_v = ctx.GetInput(0);
            Ort::ConstValue indices_v = ctx.GetInput(1);
            if (!features_v || !indices_v) {
                throw std::runtime_error("missing input tensor (features/indices)");
            }
            auto f_ti = features_v.GetTensorTypeAndShapeInfo();
            auto i_ti = indices_v.GetTensorTypeAndShapeInfo();
            if (f_ti.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
                i_ti.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32) {
                throw std::runtime_error("invalid dtypes (features float32, indices int32)");
            }
            const std::vector<int64_t> f_shape = f_ti.GetShape();
            const std::vector<int64_t> i_shape = i_ti.GetShape();
            if (f_shape.size() != 2 || i_shape.size() != 2 || i_shape[1] != 4 ||
                f_shape[0] != i_shape[0]) {
                throw std::runtime_error("invalid shapes (features [N,C], indices [N,4])");
            }
            const int64_t N = f_shape[0];
            const int64_t C = f_shape[1];
            const int64_t D = spatial_shape[0];
            const int64_t H = spatial_shape[1];
            const int64_t W = spatial_shape[2];
            if (D <= 0 || H <= 0 || W <= 0) {
                throw std::runtime_error("spatial_shape values must be > 0");
            }
            const int64_t out_dims[5] = {batch_size, C, D, H, W};
            Ort::UnownedValue dense_v = ctx.GetOutput(0, out_dims, 5);
            float* dense_ptr = dense_v.GetTensorMutableData<float>();

            cudaStream_t stream = static_cast<cudaStream_t>(ctx.GetGPUComputeStream());
            if (stream == nullptr) {
                throw std::runtime_error("ORT CUDA compute stream is null (CUDAExecutionProvider required)");
            }
            const float* features_ptr = features_v.GetTensorData<float>();
            const int32_t* indices_ptr = indices_v.GetTensorData<int32_t>();
            cudaError_t err = spconv_custom_sparse_to_dense_launch(
                features_ptr, indices_ptr, dense_ptr,
                N, C, batch_size, D, H, W, stream);
            check_cuda(err, "spconv_custom_sparse_to_dense_launch");
            return nullptr;
        } catch (const std::exception& e) {
            return Ort::GetApi().CreateStatus(ORT_RUNTIME_EXCEPTION, e.what());
        } catch (...) {
            return Ort::GetApi().CreateStatus(ORT_RUNTIME_EXCEPTION,
                                              "unknown exception in SparseToDense kernel");
        }
    }
};

// ----------------------------------------------------------------------------
// OrtCustomOp registrations (CUDAExecutionProvider)
// ----------------------------------------------------------------------------
struct SubMConv3dOp : Ort::CustomOpBase<SubMConv3dOp, ConvKernel, true> {
    const char* GetName() const { return "SubMConv3d"; }
    const char* GetExecutionProviderType() const { return "CUDAExecutionProvider"; }
    size_t GetInputTypeCount() const { return 4; }
    ONNXTensorElementDataType GetInputType(size_t index) const {
        return index == 1 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32
                          : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    }
    size_t GetOutputTypeCount() const { return 2; }
    ONNXTensorElementDataType GetOutputType(size_t index) const {
        return index == 1 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32
                          : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    }
    OrtCustomOpInputOutputCharacteristic GetInputCharacteristic(size_t index) const {
        return index == 3 ? OrtCustomOpInputOutputCharacteristic::INPUT_OUTPUT_OPTIONAL
                          : OrtCustomOpInputOutputCharacteristic::INPUT_OUTPUT_REQUIRED;
    }
    OrtCustomOpInputOutputCharacteristic GetOutputCharacteristic(size_t) const {
        return OrtCustomOpInputOutputCharacteristic::INPUT_OUTPUT_REQUIRED;
    }
    OrtMemType GetInputMemoryType(size_t) const { return OrtMemTypeDefault; }
    OrtStatusPtr CreateKernelV2(const OrtApi& api, const OrtKernelInfo* info,
                                void** kernel) const {
        try {
            *kernel = new ConvKernel(api, info, /*subm=*/true);
            return nullptr;
        } catch (const std::exception& e) {
            return api.CreateStatus(ORT_RUNTIME_EXCEPTION, e.what());
        }
    }
};

struct SparseConv3dOp : Ort::CustomOpBase<SparseConv3dOp, ConvKernel, true> {
    const char* GetName() const { return "SparseConv3d"; }
    const char* GetExecutionProviderType() const { return "CUDAExecutionProvider"; }
    size_t GetInputTypeCount() const { return 4; }
    ONNXTensorElementDataType GetInputType(size_t index) const {
        return index == 1 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32
                          : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    }
    size_t GetOutputTypeCount() const { return 2; }
    ONNXTensorElementDataType GetOutputType(size_t index) const {
        return index == 1 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32
                          : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    }
    OrtCustomOpInputOutputCharacteristic GetInputCharacteristic(size_t index) const {
        return index == 3 ? OrtCustomOpInputOutputCharacteristic::INPUT_OUTPUT_OPTIONAL
                          : OrtCustomOpInputOutputCharacteristic::INPUT_OUTPUT_REQUIRED;
    }
    OrtCustomOpInputOutputCharacteristic GetOutputCharacteristic(size_t) const {
        return OrtCustomOpInputOutputCharacteristic::INPUT_OUTPUT_REQUIRED;
    }
    OrtMemType GetInputMemoryType(size_t) const { return OrtMemTypeDefault; }
    OrtStatusPtr CreateKernelV2(const OrtApi& api, const OrtKernelInfo* info,
                                void** kernel) const {
        try {
            *kernel = new ConvKernel(api, info, /*subm=*/false);
            return nullptr;
        } catch (const std::exception& e) {
            return api.CreateStatus(ORT_RUNTIME_EXCEPTION, e.what());
        }
    }
};

struct SparseToDenseOp : Ort::CustomOpBase<SparseToDenseOp, SparseToDenseKernel, true> {
    const char* GetName() const { return "SparseToDense"; }
    const char* GetExecutionProviderType() const { return "CUDAExecutionProvider"; }
    size_t GetInputTypeCount() const { return 2; }
    ONNXTensorElementDataType GetInputType(size_t index) const {
        return index == 1 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32
                          : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    }
    size_t GetOutputTypeCount() const { return 1; }
    ONNXTensorElementDataType GetOutputType(size_t) const {
        return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    }
    OrtMemType GetInputMemoryType(size_t) const { return OrtMemTypeDefault; }
    OrtStatusPtr CreateKernelV2(const OrtApi& api, const OrtKernelInfo* info,
                                void** kernel) const {
        try {
            *kernel = new SparseToDenseKernel(api, info);
            return nullptr;
        } catch (const std::exception& e) {
            return api.CreateStatus(ORT_RUNTIME_EXCEPTION, e.what());
        }
    }
};

}  // namespace

// ----------------------------------------------------------------------------
// DLL entry point called by ORT (RegisterCustomOpsLibrary / _V2)
// ----------------------------------------------------------------------------
extern "C" __declspec(dllexport) OrtStatus* ORT_API_CALL RegisterCustomOps(
    OrtSessionOptions* options, const OrtApiBase* api_base) {
    try {
        if (api_base == nullptr || options == nullptr) {
            return nullptr;
        }
        const OrtApi* api = api_base->GetApi(ORT_API_VERSION);
        if (api == nullptr) {
            return nullptr;
        }
        Ort::InitApi(api);
        static Ort::CustomOpDomain domain("spconv_custom");
        static SubMConv3dOp op_subm;
        static SparseConv3dOp op_sparse;
        static SparseToDenseOp op_dense;
        static bool added = false;
        if (!added) {
            domain.Add(static_cast<const OrtCustomOp*>(&op_subm));
            domain.Add(static_cast<const OrtCustomOp*>(&op_sparse));
            domain.Add(static_cast<const OrtCustomOp*>(&op_dense));
            added = true;
        }
        Ort::UnownedSessionOptions unowned(options);
        unowned.Add(static_cast<OrtCustomOpDomain*>(domain));
        return nullptr;
    } catch (const std::exception& e) {
        return Ort::GetApi().CreateStatus(ORT_RUNTIME_EXCEPTION, e.what());
    } catch (...) {
        return Ort::GetApi().CreateStatus(ORT_RUNTIME_EXCEPTION,
                                          "unknown exception in RegisterCustomOps");
    }
}

// Bare spconv.dll accuracy test #1: SubMConv3d (subm=True, algo=0 Native)
//   C_in=4, C_out=8, ksize=3, stride=1, padding=1, bias=False
//
// Usage: test_subm.exe [sample_data/subm_dir]

#include "spconv_test_common.h"

using namespace spconv_bare;

int main(int argc, char** argv) {
    const std::string data_dir = resolve_data_dir(argc, argv, "sample_data/subm");
    std::cout << "=== test_subm (SubMConv3d C_in=4 C_out=8 k=3 s=1 p=1 bias=False) ==="
              << std::endl;
    std::cout << "data_dir = " << data_dir << std::endl;

    try {
        // 1. Read the Python-exported binary files.
        const auto in_feat_vec = read_bin<float>(join_path(data_dir, "in_feat.bin"));
        const auto in_idx_vec  = read_bin<int32_t>(join_path(data_dir, "in_idx.bin"));
        const auto weight_vec  = read_bin<float>(join_path(data_dir, "weight.bin"));
        const auto ref_out_vec = read_bin<float>(join_path(data_dir, "ref_out.bin"));

        const int C_in = 4, C_out = 8, K = 3, KV = K * K * K;
        const int N = static_cast<int>(in_idx_vec.size() / 4);
        if (static_cast<int>(in_feat_vec.size()) != N * C_in ||
            static_cast<int>(weight_vec.size()) != C_out * KV * C_in ||
            static_cast<int>(ref_out_vec.size()) != N * C_out) {
            throw std::runtime_error("sample_data/subm shape mismatch");
        }

        std::vector<int> spatial_shape = {10, 10, 10};
        std::vector<int> ksize = {K, K, K};
        std::vector<int> stride = {1, 1, 1};
        std::vector<int> padding = {1, 1, 1};
        std::vector<int> dilation = {1, 1, 1};
        std::vector<int> out_padding = {0, 0, 0};

        std::cout << "Loaded N=" << N << " voxels, weight elems=" << weight_vec.size()
                  << ", ref_out elems=" << ref_out_vec.size() << std::endl;

        // 2. Copy inputs to GPU 0 (tv::empty only; no tv::zeros/full/.cuda).
        tv::Tensor in_feat = tv::empty({N, C_in}, tv::float32, 0);
        tv::Tensor in_idx  = tv::empty({N, 4}, tv::int32, 0);
        tv::Tensor weight  = tv::empty({C_out, K, K, K, C_in}, tv::float32, 0);
        copy_h2d(in_feat, in_feat_vec);
        copy_h2d(in_idx, in_idx_vec);
        copy_h2d(weight, weight_vec);

        // 3. Pre-allocate the StaticAllocator workspace for SubMConv3d.
        tv::Tensor indice_pairs    = tv::empty({2, KV, N}, tv::int32, 0);
        tv::Tensor indice_pair_num = tv::empty({KV}, tv::int32, 0);
        tv::Tensor out_feat        = tv::empty({N, C_out}, tv::float32, 0);
        tv::Tensor grid_out        = tv::empty({1000}, tv::int32, 0);  // 10*10*10
        tv::Tensor hash_kv         = tv::empty({2, 2 * N}, tv::int32, 0);
        tv::Tensor inp_buffer      = tv::empty({N, C_in}, tv::float32, 0);
        tv::Tensor out_buffer      = tv::empty({N, C_out}, tv::float32, 0);

        fill_device_i32(indice_pairs, -1);
        fill_device_i32(grid_out, -1);
        zero_device(indice_pair_num);
        zero_device(out_feat);

        std::unordered_map<std::string, tv::Tensor> alloc_dict;
        alloc_dict["HashKOrKV"]      = hash_kv;
        alloc_dict["PairFwd"]        = indice_pairs;
        alloc_dict["IndicesNum"]     = indice_pair_num;
        alloc_dict["OutFeatures"]    = out_feat;
        alloc_dict["Features"]       = in_feat;
        alloc_dict["OutIndices"]     = in_idx;
        alloc_dict["IndicePairs"]    = indice_pairs;
        alloc_dict["IndiceNum"]      = indice_pair_num;
        alloc_dict["IndiceNumPerLoc"] = indice_pair_num;
        alloc_dict["GridOut"]        = grid_out;
        alloc_dict["InpBuffer"]      = inp_buffer;
        alloc_dict["OutBuffer"]      = out_buffer;
        alloc_dict["PairIn"]         = indice_pairs;
        alloc_dict["PairOut"]        = indice_pairs;
        alloc_dict["Filters"]        = weight;

        using StaticAlloc = spconvlib::spconv::csrc::sparse::alloc::StaticAllocator;
        StaticAlloc alloc(alloc_dict);

        // 4. Build the SubM conv index pairs.
        const int num_act_out =
            spconvlib::spconv::csrc::sparse::all::SpconvOps::get_indice_pairs(
                alloc, in_idx, /*batch_size=*/1, spatial_shape,
                /*algo=*/0, ksize, stride, padding, dilation, out_padding,
                /*subm=*/true, /*transposed=*/false, /*stream_int=*/0);
        std::cout << "get_indice_pairs done, num_act_out=" << num_act_out << std::endl;

        // 5. Run the sparse convolution forward.
        using ExtMM = spconvlib::spconv::csrc::sparse::convops::SimpleExternalSpconvMatmul;
        using GemmTuner = spconvlib::spconv::csrc::sparse::convops::gemmops::GemmTunerSimple;
        ExtMM ext_mm(alloc);
        GemmTuner gemm_tuner(spconvlib::cumm::gemm::main::GemmMainUnitTest::get_all_algo_desp());

        spconvlib::spconv::csrc::sparse::convops::spops::ConvGemmOps::indice_conv(
            alloc, ext_mm, gemm_tuner,
            /*all_w_is_krsc=*/true, /*filter_hwio=*/false,
            in_feat, weight, indice_pairs, indice_pair_num,
            /*arch=*/{8, 9}, num_act_out,
            /*inverse=*/false, /*subm=*/true, /*algo=*/0, /*stream_int=*/0,
            tv::Tensor(), 0.0f, 0.0f, tv::gemm::Activation::kNone, /*use_tf32=*/false);

        cuda_check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");

        // 6. Compare against the Python reference output.
        if (num_act_out != N) {
            throw std::runtime_error("SubMConv3d must preserve voxel count: got " +
                                     std::to_string(num_act_out) + " expected " +
                                     std::to_string(N));
        }
        const auto out_vec = copy_d2h<float>(out_feat, ref_out_vec.size());
        const AccuracyStats stats = compute_accuracy(out_vec, ref_out_vec);
        return report_result("test_subm", stats, out_vec, ref_out_vec,
                             /*extra_ok=*/true);
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] test_subm exception: " << e.what() << std::endl;
        return 1;
    } catch (...) {
        std::cerr << "[FAIL] test_subm unknown exception" << std::endl;
        return 1;
    }
}

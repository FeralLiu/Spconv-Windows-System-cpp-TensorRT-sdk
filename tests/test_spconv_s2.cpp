// Bare spconv.dll accuracy test #2: SparseConv3d (subm=False, algo=0 Native)
//   C_in=4, C_out=8, ksize=3, stride=2, padding=1, bias=False
//
// Note: unlike SubMConv3d, the non-SubM (strided) path in get_indice_pairs
// additionally needs "IndicePairsUniq", "IndicePairsUniqBackup" and a larger
// "HashKOrKV" (see docs/api_notes.md).
//
// Usage: test_spconv_s2.exe [sample_data/spconv_s2_dir]

#include "spconv_test_common.h"

using namespace spconv_bare;

int main(int argc, char** argv) {
    const std::string data_dir =
        resolve_data_dir(argc, argv, "sample_data/spconv_s2");
    std::cout << "=== test_spconv_s2 (SparseConv3d C_in=4 C_out=8 k=3 s=2 p=1 bias=False) ==="
              << std::endl;
    std::cout << "data_dir = " << data_dir << std::endl;

    try {
        const auto in_feat_vec = read_bin<float>(join_path(data_dir, "in_feat.bin"));
        const auto in_idx_vec  = read_bin<int32_t>(join_path(data_dir, "in_idx.bin"));
        const auto weight_vec  = read_bin<float>(join_path(data_dir, "weight.bin"));
        const auto ref_out_vec = read_bin<float>(join_path(data_dir, "ref_out.bin"));
        const auto ref_idx_vec = read_bin<int32_t>(join_path(data_dir, "ref_out_idx.bin"));

        const int C_in = 4, C_out = 8, K = 3, KV = K * K * K;
        const int N = static_cast<int>(in_idx_vec.size() / 4);
        const int ref_rows = static_cast<int>(ref_idx_vec.size() / 4);
        if (static_cast<int>(in_feat_vec.size()) != N * C_in ||
            static_cast<int>(weight_vec.size()) != C_out * KV * C_in ||
            static_cast<int>(ref_out_vec.size()) != ref_rows * C_out) {
            throw std::runtime_error("sample_data/spconv_s2 shape mismatch");
        }

        std::vector<int> spatial_shape = {10, 10, 10};
        std::vector<int> ksize = {K, K, K};
        std::vector<int> stride = {2, 2, 2};
        std::vector<int> padding = {1, 1, 1};
        std::vector<int> dilation = {1, 1, 1};
        std::vector<int> out_padding = {0, 0, 0};

        std::cout << "Loaded N=" << N << " voxels, weight elems=" << weight_vec.size()
                  << ", ref_out elems=" << ref_out_vec.size()
                  << ", ref_out rows=" << ref_rows << std::endl;

        // Upper bound for the number of output voxels / index pairs.
        const int max_pairs = N * KV;

        tv::Tensor in_feat = tv::empty({N, C_in}, tv::float32, 0);
        tv::Tensor in_idx  = tv::empty({N, 4}, tv::int32, 0);
        tv::Tensor weight  = tv::empty({C_out, K, K, K, C_in}, tv::float32, 0);
        copy_h2d(in_feat, in_feat_vec);
        copy_h2d(in_idx, in_idx_vec);
        copy_h2d(weight, weight_vec);

        // Workspace for the non-SubM Native path.
        tv::Tensor pair_fwd          = tv::empty({2, KV, N}, tv::int32, 0);
        tv::Tensor indice_num_per_loc = tv::empty({KV}, tv::int32, 0);
        tv::Tensor pairs_uniq        = tv::empty({max_pairs + 1}, tv::int32, 0);
        tv::Tensor pairs_uniq_backup = tv::empty({max_pairs + 1}, tv::int32, 0);
        tv::Tensor hash_kv           = tv::empty({2, 2 * max_pairs}, tv::int32, 0);
        tv::Tensor out_indices       = tv::empty({max_pairs, 4}, tv::int32, 0);
        tv::Tensor out_feat          = tv::empty({max_pairs, C_out}, tv::float32, 0);
        tv::Tensor inp_buffer        = tv::empty({max_pairs, C_in}, tv::float32, 0);
        tv::Tensor out_buffer        = tv::empty({max_pairs, C_out}, tv::float32, 0);

        fill_device_i32(pair_fwd, -1);
        zero_device(indice_num_per_loc);
        zero_device(pairs_uniq);
        zero_device(pairs_uniq_backup);
        fill_device_i32(out_indices, -1);
        zero_device(out_feat);

        std::unordered_map<std::string, tv::Tensor> alloc_dict;
        alloc_dict["PairFwd"]               = pair_fwd;
        alloc_dict["IndiceNumPerLoc"]       = indice_num_per_loc;
        alloc_dict["IndicePairsUniq"]       = pairs_uniq;
        alloc_dict["IndicePairsUniqBackup"] = pairs_uniq_backup;
        alloc_dict["HashKOrKV"]             = hash_kv;
        alloc_dict["OutIndices"]            = out_indices;
        alloc_dict["Features"]              = in_feat;
        alloc_dict["Filters"]               = weight;
        alloc_dict["OutFeatures"]           = out_feat;
        alloc_dict["InpBuffer"]             = inp_buffer;
        alloc_dict["OutBuffer"]             = out_buffer;

        using StaticAlloc = spconvlib::spconv::csrc::sparse::alloc::StaticAllocator;
        StaticAlloc alloc(alloc_dict);

        const int num_act_out =
            spconvlib::spconv::csrc::sparse::all::SpconvOps::get_indice_pairs(
                alloc, in_idx, /*batch_size=*/1, spatial_shape,
                /*algo=*/0, ksize, stride, padding, dilation, out_padding,
                /*subm=*/false, /*transposed=*/false, /*stream_int=*/0);
        std::cout << "get_indice_pairs done, num_act_out=" << num_act_out
                  << " (reference rows=" << ref_rows << ")" << std::endl;

        if (num_act_out != ref_rows) {
            throw std::runtime_error("num_act_out mismatch: got " +
                                     std::to_string(num_act_out) +
                                     " expected " + std::to_string(ref_rows));
        }

        // Check that the generated output coordinates match PyTorch exactly.
        const auto out_idx_vec =
            copy_d2h<int32_t>(out_indices, static_cast<size_t>(num_act_out) * 4);
        int idx_mismatches = 0;
        for (size_t i = 0; i < out_idx_vec.size(); ++i) {
            if (out_idx_vec[i] != ref_idx_vec[i]) {
                ++idx_mismatches;
            }
        }
        const bool idx_ok = (idx_mismatches == 0);
        std::cout << "out_indices mismatches = " << idx_mismatches
                  << " (total " << out_idx_vec.size() << " ints)" << std::endl;

        using ExtMM = spconvlib::spconv::csrc::sparse::convops::SimpleExternalSpconvMatmul;
        using GemmTuner = spconvlib::spconv::csrc::sparse::convops::gemmops::GemmTunerSimple;
        ExtMM ext_mm(alloc);
        GemmTuner gemm_tuner(spconvlib::cumm::gemm::main::GemmMainUnitTest::get_all_algo_desp());

        spconvlib::spconv::csrc::sparse::convops::spops::ConvGemmOps::indice_conv(
            alloc, ext_mm, gemm_tuner,
            /*all_w_is_krsc=*/true, /*filter_hwio=*/false,
            in_feat, weight, pair_fwd, indice_num_per_loc,
            /*arch=*/{8, 9}, num_act_out,
            /*inverse=*/false, /*subm=*/false, /*algo=*/0, /*stream_int=*/0,
            tv::Tensor(), 0.0f, 0.0f, tv::gemm::Activation::kNone, /*use_tf32=*/false);

        cuda_check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");

        const size_t out_count = static_cast<size_t>(num_act_out) * C_out;
        if (out_count != ref_out_vec.size()) {
            throw std::runtime_error("out feature size mismatch");
        }
        const auto out_vec = copy_d2h<float>(out_feat, out_count);
        const AccuracyStats stats = compute_accuracy(out_vec, ref_out_vec);
        const std::string extra_msg =
            std::string("out_indices match = ") + (idx_ok ? "true" : "false");
        return report_result("test_spconv_s2", stats, out_vec, ref_out_vec,
                             /*extra_ok=*/idx_ok, extra_msg);
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] test_spconv_s2 exception: " << e.what() << std::endl;
        return 1;
    } catch (...) {
        std::cerr << "[FAIL] test_spconv_s2 unknown exception" << std::endl;
        return 1;
    }
}

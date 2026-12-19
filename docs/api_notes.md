# API Notes — Windows / MSVC / tensorview / StaticAllocator

This document collects the hard-won rules and the `StaticAllocator` key-name
reference for calling the bare `spconv.dll` (spconv 2.3.8, `spconvlib` C++/CUDA
AOT export) from a pure MSVC C++ application.

All facts below were verified on the v1.0 reference environment
(Windows 11 x64, RTX 4060 `sm_89`, CUDA 11.8, MSVC 19.44, spconv 2.3.8).

---

## 1. Mandatory MSVC compile/link flags

Every C++ translation unit that includes `spconvlib` / `tensorview` headers must
be compiled with:

```text
/DTV_ENABLE_HARDWARE_ACC /utf-8 /DNOMINMAX /std:c++17 /MD /EHsc /O2
```

and linked against:

```text
spconv.lib + cudart.lib
```

Why each matters:

| Flag / lib | Reason |
| :--- | :--- |
| `/DTV_ENABLE_HARDWARE_ACC` | Must match how `spconv.dll` itself was built. If the caller header sees a different `tensorview` configuration than the DLL, runtime state/ABI mismatches cause an uncaught termination (`exit code -1073740791` / `0xC0000409`). |
| `/MD` | `spconv.dll` is built against the release DLL CRT. Mixing `/MDd` or `/MT` with `spconv.lib` breaks heap/allocator ownership across the DLL boundary. |
| `/utf-8` | Source files contain UTF-8 comments/strings; avoids MSVC codepage warnings/errors. |
| `/DNOMINMAX` | Prevents Windows `min`/`max` macros from breaking `std::min`/`std::max` in tensorview/spconv headers. |
| `/std:c++17` | Required by tensorview/spconv headers. |
| `/EHsc /O2` | Standard exception model and release optimization. |
| `cudart.lib` | The tests use `cudaMemcpy`, `cudaMemset`, `cudaDeviceSynchronize`; `spconv.dll` itself also imports `cudart64_110.dll`. |
| `/wd4244` (optional) | Suppresses ~100 `C4244` conversion warnings originating from tensorview headers under MSVC 19.44; not required for correctness. |

The exact CMake mapping is in `CMakeLists.txt` (`add_bare_test`).

---

## 2. Pure-MSVC `tensorview` pitfalls

### 2.1 Do NOT call `.cuda()`, `.cpu()`, `tv::full`, or `tv::zeros` in a pure MSVC `.cpp`

In a translation unit compiled by `cl.exe` only (not `nvcc`), the CUDA kernel
launchers behind these APIs are not compiled into the caller. Calling them at
runtime throws:

```text
don't compiled with cuda and cuda driver
```

or terminates the process silently on Windows (`0xC0000409`).

**Rule:** in test/application `.cpp` files use only:

```cpp
tv::Tensor t = tv::empty({rows, cols}, tv::float32, 0); // device 0
cudaMemcpy(t.raw_data(), host.data(), bytes, cudaMemcpyHostToDevice);
cudaMemset(t.raw_data(), 0, bytes);
```

All CUDA-fill/zero/convert operations must happen **inside `spconv.dll`**
(e.g. `StaticAllocator::zeros/full_int`, `get_indice_pairs`, `indice_conv`).

### 2.2 `raw_data()` on a `const tv::Tensor&` is `const uint8_t*`

`cudaMemcpy`/`cudaMemset` require a non-const destination pointer. Helper
functions that write into a device tensor should take `tv::Tensor` **by value**
(the handle is cheap; the storage is shared), not `const tv::Tensor&`. See
`tests/spconv_test_common.h::copy_h2d/zero_device`.

### 2.3 Device index

`tv::empty(shape, dtype, 0)` targets CUDA device `0`. `StaticAllocator` checks
`res.device() == device` for every allocation request. Keep all input tensors,
workspace tensors and the process's active device on GPU 0 (or update both
consistently).

---

## 3. `StaticAllocator` contract

Source: `spconv_export/src/spconvlib/spconv/csrc/sparse/alloc/StaticAllocator/*.cc`

`StaticAllocator::_get_raw_and_check(name, shape, dtype, device)`:

1. Looks up `name` in `tensor_dict_` (missing key throws with a printable
   `repr_` of all available keys).
2. Asserts `res.nbytes() >= required_bytes && res.device() == device`.
   **It is a capacity check, not an exact-shape check.**
3. Returns `tv::from_blob(res.raw_data(), shape, dtype, device)` — i.e. the
   caller receives a tensor view with the requested shape over your buffer.

Consequences:

* Pre-allocate each workspace tensor **at least as large as the largest shape
  that could ever be requested**. Over-allocating is safe; under-allocating
  throws `alloc failed, tensor size too small`.
* `StaticAllocator::zeros("OutFeatures", ...)` zeros only the requested view
  (`{num_act_out, C_out}`) on the stream, not your entire oversized buffer.
  For non-SubM, the number of output voxels `num_act_out` is only known after
  `get_indice_pairs`; the only safe pre-allocation bound is `N * KV`.
* `ThrustTemp` is **special-cased** inside `StaticAllocator::empty`: it is not
  looked up in `tensor_dict_`; instead `StaticAllocator` owns
  `thrust_tmp_tensor_` and allocates it lazily with `tv::empty` (growing 1.5x
  when needed). No `"ThrustTemp"` key is needed in `alloc_dict` for the bare
  DLL — **but a TensorRT plugin that must avoid runtime `cudaMalloc` has to
  account for this allocation in its workspace plan** (see
  `trt_plugin/README.md`).

### 3.1 Key table — `SpconvOps::get_indice_pairs` (`algo = 0`, GPU)

Source: `spconv_export/src/spconvlib/spconv/csrc/sparse/all/SpconvOps/SpconvOps_get_indice_pairs.cc`

Common types: `N` = input voxel count, `KV = kD*kH*kW`, all indices/num
tensors are `int32`, all feature/filter/bias tensors are `float32`.

| Key | Shape | SubM (`subm=true`) | Strided (`subm=false`) | Notes |
| :--- | :--- | :---: | :---: | :--- |
| `PairFwd` | `{2, KV, N}` | required | required | `full_int(..., -1)`; pairs `[in_idx, out_idx]` |
| `IndiceNumPerLoc` | `{KV}` | required | required | `zeros`; valid pair count per kernel offset |
| `HashKOrKV` | `{2, 2 * N}` (SubM)<br>`{2, 2 * N * KV}` (strided) | required | required | Hash table key/value view for `int32` coordinates; strided path sizes by max possible `num_act_out <= N*KV` |
| `IndicePairsUniq` | `{KV * N + 1}` | — | **required** | Temp unique-sorted output coordinates from stage 1 |
| `IndicePairsUniqBackup` | `{KV * N + 1}` | — | **required** | Backup copy of the above for stage 2 |
| `OutIndices` | `{N * KV, 4}` | not read (SubM returns input indices) | **required** | Buffer written with `{num_act_out, 4}` output coordinates |
| `HashV` (and `int64` `HashKOrKV`) | `{2*N}` / `{2*N*KV}` int32 / int64 | only if spatial volume ≥ 2³¹ | only if spatial volume ≥ 2³¹ | `use_int64_hash_k` branch; not needed for typical LiDAR grids |
| `ThrustTemp` | internal | internal | internal | Allocated by `StaticAllocator` itself |

Notes:

* `OutIndices` is returned as a view; in the SubM path `out_inds = indices`
  (the input index tensor), so the output coordinates are identical to input.
* For the strided path, the returned `num_act_out` and the first
  `num_act_out` rows of `OutIndices` match PyTorch output order exactly (the
  same thrust unique/order logic is used). Verified in `test_spconv_s2`
  (368/368 int32 values identical).

### 3.2 Key table — `ConvGemmOps::indice_conv` (`algo = 0`, Native)

Source: `ConvGemmOps_indice_conv.cc`, `SimpleExternalSpconvMatmul_indice_conv_init_gemm.cc`

| Key | Shape | SubM (`subm=true`) | Strided (`subm=false`) | Notes |
| :--- | :--- | :---: | :---: | :--- |
| `Features` | `{N, C_in}` | required | required | Read-only input features (`get_tensor_by_name`) |
| `Filters` | `{C_out, K, K, K, C_in}` | required | required | **KRSC** layout, `all_w_is_krsc=true` |
| `OutFeatures` | `{N, C_out}` (SubM)<br>pre-allocate `{N*KV, C_out}` (strided) | required | required | SubM: `empty` then initialized by center-offset GEMM; Strided: `zeros({num_act_out, C_out})` |
| `InpBuffer` | `{N, C_in}` (SubM)<br>`{N*KV, C_in}` (strided) | allocate for parity | allocate for parity | Only used by the **CPU** execution path; harmless on GPU |
| `OutBuffer` | `{N, C_out}` (SubM)<br>`{N*KV, C_out}` (strided) | allocate for parity | allocate for parity | Only used by the **CPU** execution path |
| `bias` (function arg, not key) | `{C_out}` | optional | optional | Passed directly to `indice_conv(...)`; applied by `InferenceOps::bias_add[_act]_inplace` |
| `act_type` (function arg) | `tv::gemm::Activation` | optional | optional | `kNone`, `kReLU`, `kSigmoid`, `kLeakyReLU`; fused after bias |
| `ThrustTemp` | internal | internal | internal | Only for `get_indice_pairs` strided path |

Legacy/alias keys that appear in older snippets and are harmless to keep in
the dictionary (the Native `algo=0` path does not query them in this build):
`IndicesNum`, `IndicePairs`, `IndiceNum`, `PairIn`, `PairOut`, `GridOut`.
Our `test_subm.cpp` / `test_bias_relu.cpp` keep them for drop-in parity with
the previously working smoke test; `test_spconv_s2.cpp` uses only the keys
that the non-SubM path actually requests.

> When adding a new op, do not guess key names — grep the exported source:
> ```cmd
> findstr /S /N /C:"allocator." spconv_export\src\spconvlib\spconv\csrc\sparse\*.cc
> findstr /S /N /C:"alloc_"    spconv_export\src\spconvlib\spconv\csrc\sparse\convops\*.cc
> ```

---

## 4. Calling sequence (bare Native path)

```cpp
// 1. Inputs on GPU 0 (tv::empty + cudaMemcpy)
//    features [N, C_in] f32, indices [N, 4] int32 (batch, z, y, x)
//    weight   [C_out, K, K, K, C_in] f32 (KRSC; Python: conv.weight directly)

// 2. Fill alloc_dict (see tables above) and build StaticAllocator
StaticAllocator alloc(alloc_dict);

// 3. Build index pairs
int num_act_out = SpconvOps::get_indice_pairs(
    alloc, in_idx, /*batch_size=*/1, spatial_shape,
    /*algo=*/0, ksize, stride, padding, dilation, out_padding,
    /*subm=*/true /* or false */, /*transposed=*/false, /*stream_int=*/0);

// 4. Forward
ExtMM ext_mm(alloc);
GemmTuner gemm_tuner(GemmMainUnitTest::get_all_algo_desp());
ConvGemmOps::indice_conv(
    alloc, ext_mm, gemm_tuner,
    /*all_w_is_krsc=*/true, /*filter_hwio=*/false,
    in_feat, weight, indice_pairs, indice_pair_num,
    /*arch=*/{8, 9}, num_act_out,
    /*inverse=*/false, /*subm=*/subm, /*algo=*/0, /*stream_int=*/0,
    bias /* or tv::Tensor() */, 0.0f, 0.0f,
    /*act_type=*/tv::gemm::Activation::kNone /* or kReLU */,
    /*use_tf32=*/false);

// 5. cudaDeviceSynchronize(); copy back OutFeatures (first num_act_out rows
//    for strided) and OutIndices (first num_act_out rows for strided).
```

Key parameter notes:

* `arch = {8, 9}` for Ada `sm_89` (RTX 40 series). For other GPUs use their
  compute capability and make sure the DLL was built with that
  `CMAKE_CUDA_ARCHITECTURES`.
* `use_tf32 = false` matches Python spconv's default
  (`spconv.constants.SPCONV_ALLOW_TF32 = False`) and gave bit-exact
  `max_abs_diff = 0` on all three v1.0 tests. If you enable TF32, expect
  ~1e-3 level differences vs. FP32.
* `num_act_out` for SubM equals `N`; for stride/upsample convs it is the
  return value of `get_indice_pairs`.
* For SubM, `get_indice_pairs` is called with `subm=true` and `out_padding`
  `{0,0,0}`. `padding`/`stride` are ignored for SubM but kept consistent
  (`{1,1,1}` / `{1,1,1}`) for readability.
* Fused bias/ReLU: `bias` must be a `{C_out}` float32 device tensor;
  `act_type = tv::gemm::Activation::kReLU`, `act_alpha = act_beta = 0.0f`.
  `ConvGemmOps_indice_conv` asserts `!features.is_cpu()` when bias or
  activation is present (GPU only).

---

## 5. Python reference side notes (spconv 2.3.8)

These two traps were hit while generating the deterministic reference data:

1. **Default `algo` is NOT Native.** In `spconv/pytorch/conv.py`
   (`SparseConvolutionBase.__init__`), when `algo=None` and `KV <= 32`, the
   module selects `ConvAlgo.MaskImplicitGemm`. The bare `spconv.dll` tests use
   the Native `indice_pairs + indice_conv` path (`algo=0`), so the exporter
   must explicitly pass `algo=ConvAlgo.Native`:

   ```python
   conv = SubMConv3d(..., algo=ConvAlgo.Native)
   # or
   conv = SparseConv3d(..., algo=ConvAlgo.Native)
   ```

2. **`SubMConv3d` does not expose `act_type` in its constructor.** For fused
   bias+ReLU reference data use the base class directly:

   ```python
   conv = SparseConvolution(
       ndim=3, in_channels=4, out_channels=8, kernel_size=3,
       stride=1, padding=1, dilation=1, groups=1, bias=True, subm=True,
       algo=ConvAlgo.Native, act_type=tv.gemm.Activation.ReLU)
   conv.eval()
   ```

3. **Weight layout.** For Native + `ALL_WEIGHT_IS_KRSC=True` (the default),
   `conv.weight` is already `[C_out, K, K, K, C_in]`. Export it directly as
   `weight.bin` (no permutation needed).

4. **Deterministic data.** `python/export_test_data.py` uses
   `torch.manual_seed(42)` plus per-case `torch.Generator(seed)` for voxel
   coordinates/features and records all parameters in
   `sample_data/manifest.json`.

---

## 6. Known limits of the v1.0 bare DLL

* Prebuilt `spconv.dll` is compiled for `sm_89` only (RTX 40 series) with
  CUDA 11.8. Other architectures need a rebuild (see
  `docs/build_guide_win11.md`).
* Verified FP32 inference only: `SubMConv3d` (bias off/on + fused ReLU) and
  `SparseConv3d` stride 2. Other strides, dilations, transposed/inverse convs,
  FP16/BF16/INT8, and implicit-GEMM algorithms are present in the DLL but not
  covered by the v1.0 tests.
* There is no stable C ABI wrapper in v1.0; callers link the exported C++
  symbols from `spconv.lib` using the headers in the release package. The
  TensorRT plugin (v1.1) will isolate this C++ surface behind a plugin DLL.

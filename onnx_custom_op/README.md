<a href="README.md">English</a> | <a href="README_zh.md">简体中文</a>

# spconv ONNX Runtime Custom Ops (v1.1-ort)

ONNX export + ONNX Runtime (ORT) C++ custom-op plugin (`ort_spconv_ops.dll`) +
pure-C++ inference verification for the common 3D sparse convolution operators
used by CenterPoint / BEVFusion `SparseEncoder`.

The plugin calls the **prebuilt bare `spconv.dll`** (spconv 2.3.8, Native
`algo = 0`) without recompiling it.

> Scope: `SubMConv3d`, `SparseConv3d` (strided downsample), `SparseToDense`.
> Point-cloud voxelization stays a C++ preprocessing step (inputs are
> `features` + `indices`), and cross-layer `indice_key` reuse is not yet
> implemented — correctness first.

## Directory layout

```text
onnx_custom_op/
├── CMakeLists.txt                 builds ort_spconv_ops.dll + test_ort_cpp.exe
├── README.md / README_zh.md
├── python/
│   └── export_onnx_spconv.py      torch.library custom ops + ONNX symbolic export
├── models/                        generated .onnx models + models_summary.json
│   ├── subm.onnx                  spconv_custom::SubMConv3d
│   ├── spconv_s2.onnx             spconv_custom::SparseConv3d (stride=2)
│   ├── bias_relu.onnx             spconv_custom::SubMConv3d + bias + ReLU
│   ├── spconv_311.onnx            spconv_custom::SparseConv3d k=(3,1,1) s=(2,1,1) p=(1,0,0)
│   ├── sparse_to_dense.onnx       spconv_custom::SparseToDense
│   └── mini_chain.onnx            SubM -> SparseConv(s=2) -> SubM(+bias+ReLU) -> SparseToDense
├── src/
│   ├── ort_spconv_ops.cpp         Ort::CustomOpBase registrations + spconv runner
│   ├── sparse_to_dense.cu         CUDA scatter kernel (zero init + bounds check)
│   └── sparse_to_dense.h
├── test_data/                     reference data (SparseToDense, mini chain, N=128 dynamic-N, spconv_311/)
└── tests/
    ├── test_ort_cpp.cpp           pure C++ ORT CUDA EP verification demo
    ├── run_verify_ort.bat         one-click build + run (log -> verify_ort_log.txt)
    └── verify_ort_log.txt         full log of the reference run
```

## Verified environment (RTX 40 / sm_89)

| Component | Version / path |
| :--- | :--- |
| OS / GPU | Windows 11 x64, NVIDIA GeForce RTX 4060 (`sm_89`) |
| MSVC / CMake / Ninja | MSVC 19.44.35230, CMake 3.31.6, Ninja 1.12.1 |
| CUDA Toolkit | 11.8 (v11.8.89), `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8` |
| ONNX Runtime GPU SDK | 1.18.0, `D:\D_Docments\Project_House\onnxruntime-win-x64-gpu-1.18.0` |
| cuDNN | 8.9.2 for CUDA 11, `D:\D_Docments\Project_House\cudnn-windows-x86_64-8.9.2.26_cuda11-archive` |
| bare spconv package | `release_staging/spconv-bare-win64-cuda11.8-sm89` (`spconv.dll` + `spconv.lib` + 139 headers) |
| Python export env | conda `spconv_test`: PyTorch 2.7.1+cu118, spconv 2.3.8, onnx 1.23.2 |

> The ORT SDK must be the **GPU** package (`onnxruntime-win-x64-gpu-1.18.0`),
> which contains `onnxruntime_providers_cuda.dll`. The CPU-only package
> (`onnxruntime-win-x64-1.18.0`) cannot run the CUDA EP custom ops.

## Custom operator contract

Domain `spconv_custom`, opset version 1:

```text
SubMConv3d(features, indices, weight, [bias])   -> (out_features, out_indices)
SparseConv3d(features, indices, weight, [bias]) -> (out_features, out_indices)
SparseToDense(features, indices)                -> dense
```

| Tensor | Layout |
| :--- | :--- |
| `features` | float32 `[N, C_in]` |
| `indices` | int32 `[N, 4]` — `(batch, z, y, x)` |
| `weight` | float32 `[C_out, kD, kH, kW, C_in]` — **KRSC** |
| `bias` (optional) | float32 `[C_out]` |
| `out_features` | float32 `[N_out, C_out]` (dynamic `N_out`) |
| `out_indices` | int32 `[N_out, 4]` |
| `dense` | float32 `[B, C, D, H, W]` |

Attributes:

| Attribute | Type | Description |
| :--- | :--- | :--- |
| `spatial_shape` | int64[3] | Input spatial shape `[D, H, W]` |
| `kernel_size` | int64[3] | Kernel size (`[K,K,K]` and asymmetric `[3,1,1]` tested) |
| `stride` | int64[3] | Stride (`[1,1,1]` SubM, `[2,2,2]` and `[2,1,1]` strided tests) |
| `padding` | int64[3] | Padding (`[1,1,1]` and asymmetric `[1,0,0]` tested) |
| `dilation` | int64[3] | Dilation |
| `algo` | int64 | Must be `0` (Native; bare DLL supports only Native) |
| `has_bias` | int64 | `1` if the 4th optional `bias` input is present |
| `activation` | string | `"None"`, `"ReLU"`, `"Sigmoid"`, `"LeakyReLU"` |
| `batch_size` | int64 | `SparseToDense` only; default `1` |

Notes:

- **Dynamic voxel count `N`**: all exported models mark the input dim 0 as
  `num_voxels` (`dynamic_axes`), and the conv outputs use `num_out_voxels`.
  The same `mini_chain.onnx` runs with both N=64 and N=128; the plugin reads
  `N`, kernel sizes, strides, paddings, dilations and `num_act_out` at runtime
  (no hard-coded `3x3x3`, `KV=27` or fixed voxel count).
- **Asymmetric cross-scale conv**: `spconv_311.onnx` exercises
  `kernel_size=(3,1,1), stride=(2,1,1), padding=(1,0,0)` (CenterPoint/BEVFusion
  `conv_out` style).
- `out_features` / `out_indices` have data-dependent shapes (`N_out` is only
  known after `get_indice_pairs` in `Compute`); the ONNX models leave these
  output dimensions symbolic and the kernel allocates exact shapes via
  `KernelContext::GetOutput` at runtime.
- `SparseToDense` zero-initializes the dense tensor on the stream and skips
  out-of-bounds coordinates in the CUDA scatter kernel.
- `SubMConv3d` returns the input `indices` as `out_indices`; strided
  `SparseConv3d` returns the generated output coordinates.

## Build and run

### 1. (Optional) Re-export ONNX models + reference data

```cmd
conda run -n spconv_test python onnx_custom_op\python\export_onnx_spconv.py
```

Writes the 5 `.onnx` models to `onnx_custom_op/models/` and reference data to
`onnx_custom_op/test_data/`. The script explicitly uses `algo=ConvAlgo.Native`
and constructs the bias+ReLU layer via `SparseConvolution(..., subm=True,
bias=True, algo=ConvAlgo.Native, act_type=tv.gemm.Activation.ReLU)`.

### 2. One-click build + verify (CMD)

```cmd
onnx_custom_op\tests\run_verify_ort.bat
```

The batch script:

1. Loads VS 2022 x64 environment (`vcvars64.bat`)
2. Configures CMake + Ninja for `ort_spconv_ops.dll` and `test_ort_cpp.exe`
3. Builds with MSVC x64 + CUDA 11.8 and copies runtime DLLs next to the test exe
4. Sets `PATH` (spconv.dll dir, ORT lib dir, cuDNN 8 bin, CUDA 11.8 bin) and
   runs all 7 tests, logging to `onnx_custom_op\tests\verify_ort_log.txt`

Overridable environment variables: `ORT_ROOT`, `CUDNN_ROOT`,
`CUDA_TOOLKIT_ROOT`, `SPCONV_BARE_ROOT`, `SPCONV_CUDA_ARCH`, `VCVARS64`,
`BUILD_DIR`, `LOG_FILE`.

### Build outputs

```text
onnx_custom_op/build/bin/
├── ort_spconv_ops.dll               custom op plugin DLL
├── test_ort_cpp.exe                 pure C++ verification executable
├── onnxruntime.dll                  copied from ORT 1.18 GPU lib (app dir!)
├── onnxruntime_providers_shared.dll
├── onnxruntime_providers_cuda.dll
└── spconv.dll                       copied from the bare spconv package
```

## Workflow for RTX 30 (sm_86)

The same source/flow works for 30-series machines without code changes — only
select the sm_86 bare package and CUDA arch:

```cmd
set "SPCONV_BARE_ROOT=<repo>\release_staging\spconv-bare-win64-cuda11.8-sm86"
set "SPCONV_CUDA_ARCH=86"
onnx_custom_op\tests\run_verify_ort.bat
```

- Get `spconv-bare-win64-cuda11.8-sm86` from GitHub Releases (or build it with
  `build_spconv_dll.sh --arch 86`) and place it under `release_staging/`.
- `SPCONV_CUDA_ARCH=86` compiles `sparse_to_dense.cu` for `sm_86` and links
  `spconv.lib` from the sm_86 package; ORT/cuDNN/CUDA runtime requirements are
  identical (CUDA 11.8 + cuDNN 8 + ORT GPU 1.18.0).

## Verification results (reference run)

| Test | Model | Output shape | `max_abs_diff` | `mean_abs_diff` | Indices | Result |
| :--- | :--- | :--- | ---: | ---: | :--- | :---: |
| `test_subm` | `subm.onnx` | `[64,8]`, `[64,4]` | `0` | `0` | 0 / 256 mismatches | **PASS** |
| `test_spconv_s2` | `spconv_s2.onnx` | `[92,8]`, `[92,4]` | `0` | `0` | 0 / 368 mismatches | **PASS** |
| `test_bias_relu` | `bias_relu.onnx` | `[64,8]`, `[64,4]` | `0` | `0` | 0 / 256 mismatches | **PASS** |
| `test_spconv_311` | `spconv_311.onnx` (k=3,1,1 s=2,1,1 p=1,0,0) | `[84,8]`, `[84,4]` | `0` | `0` | 0 / 336 mismatches | **PASS** |
| `test_sparse_to_dense` | `sparse_to_dense.onnx` | `[1,8,10,10,10]` | `0` | `0` | — | **PASS** |
| `test_mini_chain` | `mini_chain.onnx` (N=64) | `[1,8,5,5,5]` | `0` | `0` | — | **PASS** |
| `test_dynamic_n` | `mini_chain.onnx` (N=128, dynamic_axes) | `[1,8,5,5,5]` | `0` | `0` | — | **PASS** |

Summary: **7/7 PASS**. Full log: [tests/verify_ort_log.txt](tests/verify_ort_log.txt).
All comparisons use the strict `< 1e-4f` tolerance; all results are bit-exact
in this run.

## Implementation notes / pitfalls

- **System32 `onnxruntime.dll` shadowing**: Windows 11 ships an older
  `onnxruntime.dll` (1.17.1) in `C:\Windows\System32`. Because the DLL search
  order checks System32 before `PATH`, the batch/CMake copies ORT 1.18 DLLs
  into the test exe directory. When deploying your own application, do the same
  (put `onnxruntime.dll` + `onnxruntime_providers_cuda.dll` +
  `onnxruntime_providers_shared.dll` beside your `.exe`) or load ORT from an
  explicit path.
- **Custom op DLL does not link `onnxruntime.lib`**: it is compiled with
  `#define ORT_API_MANUAL_INIT` and calls `Ort::InitApi(api_base->GetApi(...))`
  inside `RegisterCustomOps`.
- **Stream handling**: `spconv 2.3.8`'s `SubMConv3d` center-offset GEMM
  (`indice_conv_init_gemm`) uses the legacy default stream (`stream_int = 0`).
  To avoid a cross-stream race, `get_indice_pairs` runs on ORT's compute
  stream (`ctx.GetGPUComputeStream()`), the kernel synchronizes that stream,
  then `indice_conv` runs on stream 0 followed by a host sync before returning.
  `SparseToDense` launches directly on ORT's compute stream. This is a
  correctness-first design; stream-0 workarounds can be optimized later.
- **Workspace**: `StaticAllocator` key tables from `../docs/api_notes.md` are
  reused (SubM + strided sets); workspaces are allocated per `Compute` call
  with `tv::empty(..., 0)` + `cudaMemsetAsync` (no `tv::zeros/full` in the
  pure-MSVC translation unit).
- **Runtime dependencies** (not shipped in this folder): ORT GPU 1.18.0
  (`onnxruntime.dll`, `onnxruntime_providers_cuda.dll`,
  `onnxruntime_providers_shared.dll`), cuDNN 8.x (`cudnn64_8.dll`,
  `cudnn_ops_infer64_8.dll`, `cudnn_cnn_infer64_8.dll`, ...), CUDA 11.8
  runtime DLLs (`cudart64_110.dll`, `cublas64_11.dll`, `cublasLt64_11.dll`,
  `cufft64_10.dll`, `curand64_10.dll`), `spconv.dll`, VC++ 2015-2022 x64
  Redistributable, and `ort_spconv_ops.dll`.
- **Not yet implemented**: voxelization as an ONNX op; cross-layer
  `indice_key` pair caching (performance); multi-batch (`batch_size > 1`)
  conv inputs.

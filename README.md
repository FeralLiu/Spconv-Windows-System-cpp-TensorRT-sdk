<a href="README.md">English</a> | <a href="README_zh.md">简体中文</a>

# spconv-win-cpp-sdk

Bare **C++ / CUDA `spconv.dll`** SDK for Windows x64 (CUDA 11.8, Ada `sm_89`),
built from spconv 2.3.8 AOT-exported sources — **no Python required at
runtime**. It provides the sparse convolution building blocks needed by
CenterPoint-style 3D detectors (`SubMConv3d`, strided `SparseConv3d`,
bias + fused ReLU) through the spconv Native (`algo = 0`) API, together with
deterministic test data and bit-exact C++ verification tests.

> **Status — v1.0:** bare `spconv.dll` distribution + verified C++ tests.
> TensorRT plugin is a v1.1 placeholder (`trt_plugin/README.md`).

---

## Highlights

- **Prebuilt `spconv.dll` (97.65 MiB, `sm_89` only)** + import library
  `spconv.lib` + 139-header minimal include tree, packaged as a GitHub Release
  asset `spconv-bare-win64-cuda11.8-sm89.zip`.
- **3 verified operators** with deterministic fixtures (no PyTorch needed to
  run the C++ tests):
  - `SubMConv3d` — C_in=4, C_out=8, k=3, s=1, p=1, bias=False
  - `SparseConv3d` — C_in=4, C_out=8, k=3, s=2, p=1, bias=False (output
    coordinates verified too)
  - `SubMConv3d` + `bias=True` + fused `ReLU`
- **Exact agreement** with PyTorch 2.7.1 + spconv 2.3.8:
  `max_abs_diff = 0`, `mean_abs_diff = 0` on all 3 cases.
- **One-click verification**: `tests\run_verify_bare.bat` configures the MSVC
  x64 environment, builds with CMake/Ninja, and runs all tests.
- **Full engineering notes**: how `spconv.dll` was built (`core/`,
  `docs/build_guide_win11.md`) and every MSVC / tensorview / `StaticAllocator`
  pitfall (`docs/api_notes.md`).

---

## Verified environment

| Component | Tested version / configuration |
| :--- | :--- |
| OS | Windows 11 Home China x64 (10.0.26300) |
| GPU / driver | NVIDIA GeForce RTX 4060 (Ada Lovelace, `sm_89`, CC 8.9), driver 610.60 |
| CUDA Toolkit | 11.8 (`v11.8.89`) at `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8` |
| MSVC | 19.44.35230 (VS 2022 Build Tools, `cl.exe` 14.44.35207) |
| CMake / Ninja | 3.31.6-msvc6 / 1.12.1 |
| Python reference env | conda `spconv_test`: PyTorch 2.7.1+cu118, spconv 2.3.8, `SPCONV_ALLOW_TF32 = False` |
| `spconv.dll` SHA-256 | `A075BB6330649C02B1E6F7C02F03CFADD7E7F07B7B95E574AF850C9B9FE44067` |
| `spconv.lib` SHA-256 | `43DCE2349A9255F4A76F507BABF27E3F9B5CE12C837B38EE138CF60454855D56` |

> The prebuilt DLL contains an `sm_89` fatbin only. For RTX 30 series (`sm_86`)
> or other architectures, rebuild from source with `CMAKE_CUDA_ARCHITECTURES`
> set accordingly — see `docs/build_guide_win11.md`.

---

## Repository layout

```text
.
├── .gitignore                     ignores build/, *.exe, *.obj, *.pdb, *.engine, release_staging/
├── LICENSE                        Apache-2.0
├── THIRD_PARTY_NOTICES.txt        spconv / cumm / PyTorch / NVIDIA notices
├── CMakeLists.txt                 BUILD_BARE_TESTS=ON, BUILD_TRT_PLUGIN=OFF switches
├── README.md / README_zh.md
├── core/                          spconv.dll build notes, patches, header collector
│   ├── README.md
│   ├── build_notes.md             exact build recipe, sizes, SHA-256, runtime deps
│   ├── patch_notes.md             3 source patches and why each is needed
│   ├── collect_required_headers.py
│   ├── required_headers.txt       manifest of the 139 headers in the release include/
│   └── patches/
│       ├── shorten_cmake_targets.py
│       ├── write_top_cmake.py
│       └── add_numeric_include.py
├── python/
│   ├── export_test_data.py        deterministic fixture generator (seed 42/43/44)
│   └── export_onnx_placeholder.py v1.1 TensorRT plugin ONNX node contract (placeholder)
├── sample_data/                   committed .bin fixtures + meta.json + manifest.json
│   ├── subm/  spconv_s2/  bias_relu/
├── tests/
│   ├── spconv_test_common.h       shared helpers (read_bin, D2H/H2D, accuracy, PASS/FAIL)
│   ├── test_subm.cpp              SubMConv3d
│   ├── test_spconv_s2.cpp         SparseConv3d stride=2 (+ output indices check)
│   ├── test_bias_relu.cpp         SubMConv3d + bias + ReLU
│   ├── run_verify_bare.bat        one-click build + run (exit 0 iff 3/3 PASS)
│   └── verify_bare_log.txt        complete log of the reference run
├── docs/
│   ├── build_guide_win11.md       full Windows spconv.dll build guide (all pitfalls)
│   └── api_notes.md               MSVC/tensorview rules + StaticAllocator key tables
├── trt_plugin/
│   ├── README.md                  v1.1 TensorRT plugin design (IPluginV3 / workspace)
│   └── CMakeLists.txt             placeholder; requires -DTENSORRT_ROOT=...
└── release_staging/               (gitignored) local staging + release zip
    └── spconv-bare-win64-cuda11.8-sm89/
        ├── bin/spconv.dll
        ├── lib/spconv.lib
        ├── include/spconvlib/ + include/tensorview/
        ├── README.txt
        ├── LICENSE
        └── THIRD_PARTY_NOTICES.txt
```

---

## Release package (v1.0 asset)

Upload `release_staging/spconv-bare-win64-cuda11.8-sm89.zip` to GitHub Releases.
Asset size: 36,233,404 bytes (34.55 MiB), SHA-256:
`1951564155EA64FDA0CFACFEDA8594269314FDB96CF377A730BBBACC4D892329`.
Package layout:

```text
spconv-bare-win64-cuda11.8-sm89/
├── bin/spconv.dll                     102,399,488 bytes  (97.65 MiB)
├── lib/spconv.lib                     23,365,304 bytes   (22.28 MiB)
├── include/spconvlib/  (85 headers)
├── include/tensorview/ (54 headers)   total 139 headers, 1.77 MB
├── README.txt
├── LICENSE
└── THIRD_PARTY_NOTICES.txt
```

`include/` contains **only** the transitive header closure required by the
public API used in the tests (derived by `core/collect_required_headers.py`,
not all 19,760 headers of the export tree). The staged package was compiled and
tested standalone against its own `include/` and `lib/spconv.lib`: **3/3 PASS,
`max_abs_diff = 0`**.

### Runtime dependencies (not bundled / not committed)

`dumpbin /dependents spconv.dll` reports:

| DLL | Source | Ship with your app? |
| :--- | :--- | :---: |
| `spconv.dll` | release package `bin/` | yes |
| `cudart64_110.dll` | CUDA 11.8 `bin/` (526,848 bytes) | yes |
| `cublasLt64_11.dll` | CUDA 11.8 `bin/` (544,070,144 bytes) | yes (large!) |
| `MSVCP140.dll`, `VCRUNTIME140.dll`, `VCRUNTIME140_1.dll` | VC++ 2015–2022 x64 Redistributable | install redist |
| `api-ms-win-crt-*.dll`, `KERNEL32.dll` | Windows system | no |

A machine that already has the CUDA 11.8 runtime / Toolkit installed does not
need extra DLLs. For a driver-only clean Windows 11 machine, ship `spconv.dll`
plus the CUDA 11.8 runtime DLLs above (`cudart64_110.dll` + `cublasLt64_11.dll`)
and install the VC++ x64 Redistributable. `spconv.lib` and `.exp` are only for
compile/link time.

---

## Quick start

### Prerequisites for building the tests

- Windows 11 x64, NVIDIA RTX 40-series GPU (`sm_89`)
- VS 2022 Build Tools with MSVC x64 (or full VS 2022)
- CMake 3.31+ and Ninja (both come with VS 2022 Build Tools)
- CUDA Toolkit 11.8 (headers + `lib/x64/cudart.lib`; the test exe loads
  `spconv.dll` built for CUDA 11.8)
- The `spconv.dll` + `spconv.lib` + `include/` — either from the release
  package or from your local build at `D:\b\src` + `spconv_export`.

### Option A — verify the prebuilt release package (no source tree needed)

```cmd
set "SPCONV_LIB_DIR=D:\spconv\spconv-bare-win64-cuda11.8-sm89\lib"
set "SPCONV_INCLUDE_DIR=D:\spconv\spconv-bare-win64-cuda11.8-sm89\include"
set "CUDA_TOOLKIT_ROOT=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8"
tests\run_verify_bare.bat
```

`run_verify_bare.bat` locates `vcvars64.bat` automatically (via `vswhere` /
fallback paths), configures CMake with Ninja (or NMake Makefiles), builds
`build\bin\test_*.exe`, puts `spconv.dll` in `PATH`, runs all 3 tests, writes
`tests\verify_bare_log.txt`, and returns exit code `0` only when all pass.

### Option B — verify against the local build tree (defaults)

```cmd
set "SPCONV_LIB_DIR=D:\b\src"
set "SPCONV_EXPORT_DIR=D:\D_Docments\Project_House\Spconv_Build\spconv_export"
tests\run_verify_bare.bat
```

`SPCONV_LIB_DIR` defaults to `D:\b\src`, `SPCONV_EXPORT_DIR` defaults to
`..\spconv_export` relative to the repo root, `CUDA_TOOLKIT_ROOT` defaults to
CUDA 11.8, `BUILD_DIR` defaults to `.\build`.

### Manual compile/link for your own application

Run inside **x64 Native Tools Command Prompt for VS 2022**:

```cmd
cl /DTV_ENABLE_HARDWARE_ACC /utf-8 /DNOMINMAX /std:c++17 /MD /EHsc /O2 ^
  /I"D:\spconv\spconv-bare-win64-cuda11.8-sm89\include" ^
  /I"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\include" ^
  my_app.cpp ^
  /link "D:\spconv\spconv-bare-win64-cuda11.8-sm89\lib\spconv.lib" ^
  "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\lib\x64\cudart.lib" ^
  /OUT:my_app.exe
```

Run with `spconv.dll` (package `bin\`) and CUDA 11.8 `bin\` on `PATH`.
Compile rules and the `StaticAllocator` key map are documented in
[`docs/api_notes.md`](docs/api_notes.md).

---

## Test results (actual reference run)

| Test | Operator / config | Output | `max_abs_diff` | `mean_abs_diff` | Extra check | Result |
| :--- | :--- | :--- | ---: | ---: | :--- | :---: |
| `test_subm` | `SubMConv3d`, C_in=4→C_out=8, k=3, s=1, p=1, bias=False | `[64, 8]` | `0` | `0` | `num_act_out = 64` | **PASS** |
| `test_spconv_s2` | `SparseConv3d`, C_in=4→C_out=8, k=3, s=2, p=1, bias=False | `[92, 8]` | `0` | `0` | `out_indices` 368/368 int32 identical (0 mismatches) | **PASS** |
| `test_bias_relu` | `SubMConv3d` + bias + fused ReLU | `[64, 8]` | `0` | `0` | `num_act_out = 64` | **PASS** |

Complete log (`tests/verify_bare_log.txt`):

```text
=== spconv-win-cpp-sdk bare verification log ===
SPCONV_LIB_DIR=D:\b\src
SPCONV_DLL_DIR=D:\b\src
CUDA_TOOLKIT_ROOT=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8
BUILD_DIR=D:\D_Docments\Project_House\Spconv_Build\Spconv-Windows-System-cpp-TensorRT-sdk\build

=== test_subm (SubMConv3d C_in=4 C_out=8 k=3 s=1 p=1 bias=False) ===
data_dir = D:\D_Docments\Project_House\Spconv_Build\Spconv-Windows-System-cpp-TensorRT-sdk\sample_data\subm
Loaded N=64 voxels, weight elems=864, ref_out elems=512
get_indice_pairs done, num_act_out=64
max_abs_diff  = 0
mean_abs_diff = 0
cpp_out[0..3] = -0.322426, 0.0794752, -0.028161, -0.0592146
ref_out[0..3] = -0.322426, 0.0794752, -0.028161, -0.0592146
[PASS] test_subm
exit_code=0

=== test_spconv_s2 (SparseConv3d C_in=4 C_out=8 k=3 s=2 p=1 bias=False) ===
data_dir = D:\D_Docments\Project_House\Spconv_Build\Spconv-Windows-System-cpp-TensorRT-sdk\sample_data\spconv_s2
Loaded N=64 voxels, weight elems=864, ref_out elems=736, ref_out rows=92
get_indice_pairs done, num_act_out=92 (reference rows=92)
out_indices mismatches = 0 (total 368 ints)
max_abs_diff  = 0
mean_abs_diff = 0
cpp_out[0..3] = 0.103487, -0.0109331, 0.249706, 0.111292
ref_out[0..3] = 0.103487, -0.0109331, 0.249706, 0.111292
out_indices match = true
[PASS] test_spconv_s2
exit_code=0

=== test_bias_relu (SubMConv3d + bias + ReLU) ===
data_dir = D:\D_Docments\Project_House\Spconv_Build\Spconv-Windows-System-cpp-TensorRT-sdk\sample_data\bias_relu
Loaded N=64 voxels, weight elems=864, bias elems=8, ref_out elems=512
get_indice_pairs done, num_act_out=64
max_abs_diff  = 0
mean_abs_diff = 0
cpp_out[0..3] = 0.472624, 0.0710424, 0.0622704, 0
ref_out[0..3] = 0.472624, 0.0710424, 0.0622704, 0
[PASS] test_bias_relu
exit_code=0

[ALL PASS] 3/3 bare spconv tests passed.
```

Every test asserts `max_abs_diff < 1e-4f` in `main()` and returns `0` on PASS,
`1` on FAIL.

---

## Using the bare API (Native `algo = 0`)

1. Upload on GPU 0 with `tv::empty(..., 0)` + `cudaMemcpy` (never call
   `tv::zeros` / `tv::full` / `.cuda()` / `.cpu()` in a pure-MSVC `.cpp`).
   - `features` `[N, C_in]` float32
   - `indices` `[N, 4]` int32 — `(batch, z, y, x)`
   - `weight` `[C_out, K, K, K, C_in]` float32 — **KRSC** layout (Python's
     `conv.weight` directly for Native + `ALL_WEIGHT_IS_KRSC=True`)
   - optional `bias` `[C_out]` float32
2. Pre-allocate workspace tensors and build
   `std::unordered_map<std::string, tv::Tensor>` — required keys:
   - `SubMConv3d`: `PairFwd`, `IndiceNumPerLoc`, `HashKOrKV {2, 2*N}`,
     `Features`, `Filters`, `OutFeatures {N, C_out}`, plus `InpBuffer` /
     `OutBuffer` (GPU path doesn't use them, kept for parity).
   - Strided `SparseConv3d` additionally needs `IndicePairsUniq`,
     `IndicePairsUniqBackup`, `HashKOrKV {2, 2*N*KV}`,
     `OutIndices {N*KV, 4}`, and `OutFeatures` capacity `{N*KV, C_out}`.
     `ThrustTemp` is allocated internally by `StaticAllocator`.
3. `StaticAllocator alloc(alloc_dict);`
4. `num_act_out = SpconvOps::get_indice_pairs(alloc, in_idx, 1, spatial_shape,
   0, ksize, stride, padding, dilation, out_padding, subm, false, 0);`
5. `ConvGemmOps::indice_conv(...)` with `all_w_is_krsc=true`,
   `filter_hwio=false`, `arch={8,9}`, `use_tf32=false`, optional `bias` and
   `act_type=tv::gemm::Activation::kReLU`.

See [`tests/spconv_test_common.h`](tests/spconv_test_common.h),
[`tests/test_subm.cpp`](tests/test_subm.cpp) and
[`docs/api_notes.md`](docs/api_notes.md) for the complete key tables, shapes
and source references.

---

## Regenerating test data / rebuilding spconv.dll

- **Regenerate fixtures** (requires PyTorch + spconv 2.3.8 env):
  ```cmd
  conda run -n spconv_test python python\export_test_data.py
  ```
  See `sample_data/README.md` for file formats. Note: the script explicitly
  uses `algo=ConvAlgo.Native` (spconv 2.3.8 otherwise defaults to
  MaskImplicitGemm) and `SparseConvolution(..., subm=True,
  act_type=ReLU)` for the fused bias+ReLU case.
- **Rebuild `spconv.dll`** from `spconv_export/`:
  [`docs/build_guide_win11.md`](docs/build_guide_win11.md) (full guide),
  [`core/README.md`](core/README.md), [`core/patch_notes.md`](core/patch_notes.md).
- **Rebuild the release `include/`**:
  `conda run -n spconv_test python core\collect_required_headers.py --export-dir ..\spconv_export --out-dir release_staging\spconv-bare-win64-cuda11.8-sm89\include`

---

## Roadmap

- **v1.0 (this release):** bare `spconv.dll` SDK, deterministic fixtures,
  bit-exact C++ verification for `SubMConv3d`, strided `SparseConv3d`, and
  `bias + ReLU`.
- **v1.1 (planned):** `spconv_trt_plugin.dll` implementing
  `IPluginV3` (TRT 10) / optionally `IPluginV2DynamicExt` (TRT 8), calling the
  bare DLL with a TensorRT-workspace-backed `StaticAllocator` (including
  `ThrustTemp` reservation). Design notes and ONNX node contract are already
  in [`trt_plugin/README.md`](trt_plugin/README.md) and
  [`python/export_onnx_placeholder.py`](python/export_onnx_placeholder.py).
  Nothing is downloaded or compiled until a prebuilt `TENSORRT_ROOT` is
  supplied.

---

## License & credits

Licensed under the **Apache License 2.0** — see [`LICENSE`](LICENSE) and
[`THIRD_PARTY_NOTICES.txt`](THIRD_PARTY_NOTICES.txt).

- [spconv](https://github.com/traveller59/spconv) 2.3.8 (Apache-2.0) — the
  exported C++/CUDA sources compiled into `spconv.dll`.
- [cumm / tensorview](https://github.com/traveller59/cumm) (Apache-2.0) —
  tensor/gemm runtime headers and kernels.
- PyTorch (BSD-3-Clause) — used only to generate reference fixtures.
- NVIDIA CUDA Toolkit runtime DLLs are not redistributed; obtain them under
  the NVIDIA CUDA EULA.

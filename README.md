<a href="README.md">English</a> | <a href="README_zh.md">简体中文</a>

# spconv-win-cpp-sdk

Bare C++/CUDA **`spconv.dll` for Windows x64** (spconv 2.3.8, CUDA 11.8,
RTX 40 series / `sm_89`). No Python is needed at runtime. Supports the sparse
conv operators used by CenterPoint-style 3D detectors: `SubMConv3d`, strided
`SparseConv3d`, and `bias + ReLU`.

## Release assets

| Asset | Description |
| :--- | :--- |
| `spconv-bare-win64-cuda11.8-sm89.zip` | **Prebuilt (RTX 40 / sm_89)**: `bin/spconv.dll`, `lib/spconv.lib`, minimal `include/` (139 headers). Use directly. |
| `spconv-bare-win64-cuda11.8-sm86.zip` | **Prebuilt (RTX 30 / sm_86)**: same layout, built with `--arch 86`. |
| `spconv_win11_pack.zip` | **Source pack** exported from spconv 2.3.8 on Ubuntu. Used by `build_spconv_dll.sh` to rebuild `spconv.dll` from source. |

> `spconv_win11_pack.zip` has been uploaded to the GitHub Release together with
> the prebuilt packages.

The prebuilt `spconv.dll` is compiled from the **complete** exported spconv
2.3.8 source tree: all 777 generated object libraries are linked into the DLL
and `CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS` exports every symbol. All functions
compiled from the exported sources are therefore available (not only the 3
operators covered by the verification tests). The prebuilt packages target
**RTX 40 series (`sm_89`)** and **RTX 30 series (`sm_86`)**.

## Quick start A — use the prebuilt DLL

Requirements: Windows 11 x64, RTX 40 GPU (`sm_89`), VS 2022 Build Tools
(MSVC x64), CUDA Toolkit 11.8 (headers + `cudart.lib` for compiling).

1. Extract `spconv-bare-win64-cuda11.8-sm89.zip`.
2. In your own project, add its `include\` directory and link `lib\spconv.lib`
   + `cudart.lib`. Example (x64 Native Tools Command Prompt):

```cmd
cl /DTV_ENABLE_HARDWARE_ACC /utf-8 /DNOMINMAX /std:c++17 /MD /EHsc /O2 ^
  /I"D:\spconv\spconv-bare-win64-cuda11.8-sm89\include" ^
  /I"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\include" ^
  my_app.cpp ^
  /link "D:\spconv\spconv-bare-win64-cuda11.8-sm89\lib\spconv.lib" ^
  "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\lib\x64\cudart.lib" ^
  /OUT:my_app.exe
```

Runtime DLLs are not bundled: ship `spconv.dll` with `cudart64_110.dll` and
`cublasLt64_11.dll` from CUDA 11.8 `bin\`, plus the VC++ 2015–2022 x64
Redistributable. See [docs/api_notes.md](docs/api_notes.md).

### Optional self-check: `tests\run_verify_bare.bat`

This script is **optional** — it only checks that your build/test environment
is complete and that the DLL matches the PyTorch reference on 3 operators.
Normal use of the DLL does not need it.

```cmd
set "SPCONV_LIB_DIR=D:\spconv\spconv-bare-win64-cuda11.8-sm89\lib"
set "SPCONV_INCLUDE_DIR=D:\spconv\spconv-bare-win64-cuda11.8-sm89\include"
set "CUDA_TOOLKIT_ROOT=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8"
tests\run_verify_bare.bat
```

Expected output: `[ALL PASS] 3/3 bare spconv tests passed.`

What it does:

1. Locates and loads the VS 2022 x64 environment (`vcvars64.bat`)
2. Configures CMake + Ninja into `build\` using `SPCONV_LIB_DIR`,
   `SPCONV_INCLUDE_DIR` and `CUDA_TOOLKIT_ROOT`
3. Compiles the 3 C++ tests in `tests\` (`test_subm.cpp`,
   `test_spconv_s2.cpp`, `test_bias_relu.cpp`) against `spconv.lib` + `cudart.lib`
4. Adds the `spconv.dll` directory and CUDA 11.8 `bin\` to `PATH`
5. Runs all 3 tests, writes the full log to `tests\verify_bare_log.txt`, and
   returns exit code `0` only if all 3 print `[PASS]`

## Quick start B — rebuild from the source pack (one-click `.sh`)

This repo includes [build_spconv_dll.sh](build_spconv_dll.sh). Run it in
**Git Bash** on Windows.

Requirements: Git Bash, Python 3, VS 2022 Build Tools (MSVC x64 + CMake +
Ninja), CUDA Toolkit 11.8.

Before running, check the **USER CONFIG** block at the top of
`build_spconv_dll.sh` and adjust the paths for your machine if needed:
`PYTHON_PATH`, `VCVARS64_PATH`, `CUDA_ROOT_PATH`, and optional `JOBS`
(empty = all logical CPUs).

1. Download `spconv_win11_pack.zip` from the GitHub Release into this repo root.
2. In Git Bash:

```bash
chmod +x build_spconv_dll.sh
./build_spconv_dll.sh
```

The script will:

1. Extract `spconv_win11_pack.zip` to `../spconv_pack_src`
2. Apply the patches in `core/patches/` (CMake target-name shortening,
   top-level `CMakeLists.txt`, generated CUDA `-gencode` flags, MSVC
   `<numeric>` include)
3. Configure with CMake + Ninja and build `spconv.dll` (MSVC x64 + CUDA 11.8)
4. Copy the results to:
   - `../spconv_pack_src/out/spconv.dll`
   - `../spconv_pack_src/out/spconv.lib`

Useful options:

```bash
./build_spconv_dll.sh --arch 89         # default: RTX 40 series (sm_89)
./build_spconv_dll.sh --arch 86         # RTX 30 series (sm_86)
./build_spconv_dll.sh --pack /d/path/spconv_win11_pack.zip
./build_spconv_dll.sh --jobs 8          # limit parallel jobs
./build_spconv_dll.sh --clean           # re-extract from scratch
./build_spconv_dll.sh --verify          # optional: run the 3 accuracy tests after build
./build_spconv_dll.sh --configure-only  # stop after CMake configure
```

GPU architecture: the prebuilt DLL and the default source build target
**`sm_89` (RTX 40 series)**. `--arch <N>` rewrites both
`CMAKE_CUDA_ARCHITECTURES` in the top-level `CMakeLists.txt` and the 441
generated `-gencode=arch=compute_XX,code=sm_XX` flags in the sub-CMakeLists.
Examples: `--arch 86` (RTX 30), `--arch 80` (A100), `--arch 75` (RTX 20).
CUDA 11.8 supports up to `sm_90`; RTX 50 (`sm_120`) requires CUDA 12.8+.

The full build compiles ~1000 C++/CUDA targets and takes several minutes. For
manual build steps and troubleshooting (other CUDA architectures, common
errors), see [docs/build_guide_win11.md](docs/build_guide_win11.md).

## Verification tests

| Test | Operator | Output | `max_abs_diff` | Result |
| :--- | :--- | :--- | ---: | :---: |
| `test_subm` | `SubMConv3d`, C_in=4→C_out=8, k=3, s=1, p=1 | `[64, 8]` | `0` | PASS |
| `test_spconv_s2` | `SparseConv3d`, C_in=4→C_out=8, k=3, s=2, p=1 | `[92, 8]` | `0` | PASS |
| `test_bias_relu` | `SubMConv3d` + bias + ReLU | `[64, 8]` | `0` | PASS |

Reference environment: Windows 11, RTX 4060 (`sm_89`), CUDA 11.8,
MSVC 19.44, CMake 3.31, Ninja 1.12; reference Python: PyTorch 2.7.1+cu118,
spconv 2.3.8. Full log: [tests/verify_bare_log.txt](tests/verify_bare_log.txt).

## Repository layout

```text
.
├── build_spconv_dll.sh        one-click build from spconv_win11_pack.zip (Git Bash)
├── CMakeLists.txt             bare test build (BUILD_BARE_TESTS / BUILD_TRT_PLUGIN)
├── tests/                     3 C++ accuracy tests + run_verify_bare.bat
├── sample_data/               deterministic .bin fixtures (no PyTorch needed)
├── python/                    export_test_data.py + ONNX placeholder for v1.1
├── core/                      spconv.dll build/patch notes, patches/, header collector
├── docs/
│   ├── api_notes.md           MSVC/tensorview rules + StaticAllocator key table
│   └── build_guide_win11.md   detailed Windows build guide
├── trt_plugin/                v1.1 TensorRT plugin placeholder
├── LICENSE                    Apache-2.0
└── THIRD_PARTY_NOTICES.txt
```

## Acknowledgements

This project is derived from [spconv](https://github.com/traveller59/spconv)
by Yan Yan (Traveller59) and contributors. The exported C++/CUDA sources,
sparse convolution kernels, and API compiled into `spconv.dll` are their work.
We sincerely thank them for their outstanding contribution to the open-source
3D sparse convolution community.

## License

Apache-2.0. spconv and cumm/tensorview are Apache-2.0; PyTorch (BSD-3) is used
only to generate reference data. NVIDIA CUDA runtime DLLs are not redistributed.

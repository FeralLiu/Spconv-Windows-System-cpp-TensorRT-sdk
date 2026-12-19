<a href="README.md">English</a> | <a href="README_zh.md">简体中文</a>

# spconv-win-cpp-sdk

Bare C++/CUDA **`spconv.dll` for Windows x64** (spconv 2.3.8, CUDA 11.8,
RTX 40 series / `sm_89`). No Python is needed at runtime. Supports the sparse
conv operators used by CenterPoint-style 3D detectors: `SubMConv3d`, strided
`SparseConv3d`, and `bias + ReLU`.

## Release assets

| Asset | Description |
| :--- | :--- |
| `spconv-bare-win64-cuda11.8-sm89.zip` | **Prebuilt** `bin/spconv.dll`, `lib/spconv.lib`, minimal `include/` (139 headers). Use directly. |
| `spconv_win11_pack.zip` | **Source pack** exported from spconv 2.3.8 on Ubuntu. Used by `build_spconv_dll.sh` to rebuild `spconv.dll` from source. |

> `spconv_win11_pack.zip` will be uploaded to the GitHub Release together with
> the prebuilt package.

## Quick start A — use the prebuilt DLL

Requirements: Windows 11 x64, RTX 40 GPU, VS 2022 Build Tools (MSVC x64,
CMake, Ninja), CUDA Toolkit 11.8.

1. Extract `spconv-bare-win64-cuda11.8-sm89.zip`.
2. Run in CMD:

```cmd
set "SPCONV_LIB_DIR=D:\spconv\spconv-bare-win64-cuda11.8-sm89\lib"
set "SPCONV_INCLUDE_DIR=D:\spconv\spconv-bare-win64-cuda11.8-sm89\include"
set "CUDA_TOOLKIT_ROOT=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8"
tests\run_verify_bare.bat
```

Expected output: `[ALL PASS] 3/3 bare spconv tests passed.`

Runtime DLLs are not bundled: ship `spconv.dll` with `cudart64_110.dll` and
`cublasLt64_11.dll` from CUDA 11.8 `bin\`, plus the VC++ 2015–2022 x64
Redistributable. See [docs/api_notes.md](docs/api_notes.md).

## Quick start B — rebuild from the source pack (one-click `.sh`)

This repo includes [build_spconv_dll.sh](build_spconv_dll.sh). Run it in
**Git Bash** on Windows.

Requirements: Git Bash, Python 3, VS 2022 Build Tools (MSVC x64 + CMake +
Ninja), CUDA Toolkit 11.8.

1. Download `spconv_win11_pack.zip` from the GitHub Release into this repo root.
2. In Git Bash:

```bash
chmod +x build_spconv_dll.sh
./build_spconv_dll.sh
```

The script will:

1. Extract `spconv_win11_pack.zip` to `../spconv_pack_src`
2. Apply the 3 patches in `core/patches/` (target-name shortening, top-level
   `CMakeLists.txt`, MSVC `<numeric>` include)
3. Configure with CMake + Ninja and build `spconv.dll` (MSVC x64 + CUDA 11.8)
4. Copy the results to:
   - `../spconv_pack_src/out/spconv.dll`
   - `../spconv_pack_src/out/spconv.lib`

Useful options:

```bash
./build_spconv_dll.sh --pack /d/path/spconv_win11_pack.zip
./build_spconv_dll.sh --jobs 8          # limit parallel jobs
./build_spconv_dll.sh --clean           # re-extract from scratch
./build_spconv_dll.sh --verify          # run the 3 accuracy tests after build
./build_spconv_dll.sh --configure-only  # stop after CMake configure
```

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

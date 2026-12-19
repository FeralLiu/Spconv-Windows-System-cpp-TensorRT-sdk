# Build Notes — spconv.dll (Windows x64 / CUDA 11.8 / sm_89)

## Reference environment

| Component | Value |
| :--- | :--- |
| OS | Windows 11 Home China x64 (10.0.26300) |
| GPU / driver | NVIDIA GeForce RTX 4060 (Ada, `sm_89`, compute capability 8.9), driver 610.60 |
| CUDA Toolkit | 11.8 (`v11.8.89`), `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8` |
| MSVC | 19.44.35230 (VS 2022 Build Tools 17.14, `cl.exe` 14.44.35207) |
| CMake / Ninja | 3.31.6-msvc6 / 1.12.1 |
| spconv / cumm | 2.3.8 (Python reference env) |

## Build recipe (summary)

All commands from **x64 Native Tools Command Prompt for VS 2022** (CMD):

```cmd
cd /d <path>\spconv_export
python ..\Spconv-Windows-System-cpp-TensorRT-sdk\core\patches\shorten_cmake_targets.py .
python ..\Spconv-Windows-System-cpp-TensorRT-sdk\core\patches\write_top_cmake.py .
python ..\Spconv-Windows-System-cpp-TensorRT-sdk\core\patches\add_numeric_include.py .

cmake -S . -B D:\b -G "Ninja" -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_CUDA_COMPILER="C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v11.8/bin/nvcc.exe" ^
  -DCMAKE_CUDA_FLAGS="-allow-unsupported-compiler -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH" ^
  -DCMAKE_CXX_FLAGS="/D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH"

cmake --build D:\b -j %NUMBER_OF_PROCESSORS%
```

## Outputs

| Artifact | Path | Size (bytes) | SHA-256 |
| :--- | :--- | ---: | :--- |
| `spconv.dll` | `D:\b\src\spconv.dll` | 102,399,488 | `A075BB6330649C02B1E6F7C02F03CFADD7E7F07B7B95E574AF850C9B9FE44067` |
| `spconv.lib` | `D:\b\src\spconv.lib` | 23,365,304 | `43DCE2349A9255F4A76F507BABF27E3F9B5CE12C837B38EE138CF60454855D56` |
| `spconv.exp` | `D:\b\src\spconv.exp` | 14,067,908 | (link-time only, not distributed) |

`CMAKE_CUDA_ARCHITECTURES 89` embeds a single-architecture `sm_89` fatbin
(~86.8 MB of the DLL). For RTX 30 series rebuild with `86`; RTX 50 series
requires CUDA 12.8+.

## Runtime dependencies of `spconv.dll`

From `dumpbin /dependents D:\b\src\spconv.dll`:

```text
cudart64_110.dll
cublasLt64_11.dll
MSVCP140.dll
VCRUNTIME140.dll
VCRUNTIME140_1.dll
api-ms-win-crt-*.dll   (Windows system, do not ship)
KERNEL32.dll           (Windows system, do not ship)
```

`cublasLt64_11.dll` (544,070,144 bytes in CUDA 11.8) is the large runtime
dependency; it is **not** committed or bundled in the repo/release. Ship it
from the CUDA 11.8 `bin` directory alongside `cudart64_110.dll` when deploying
to machines without the CUDA Toolkit, or install the matching CUDA 11.8
runtime. The target machine also needs the VC++ 2015–2022 x64 Redistributable.

## Reproducing the release `include/` tree

```cmd
python core\collect_required_headers.py ^
  --export-dir ..\spconv_export ^
  --out-dir release_staging\spconv-bare-win64-cuda11.8-sm89\include ^
  --list core\required_headers.txt
```

Result: 139 headers (85 `spconvlib/`, 54 `tensorview/`, 1.77 MB, max relative
path 78 chars) — the exact transitive include closure used by the tests. The
release package was compiled and tested standalone against these headers and
passed 3/3 (`max_abs_diff = 0`).

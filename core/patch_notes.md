# Patch Notes — changes applied to the exported spconv sources

Only three patches are needed on top of the exported `spconv_export/` tree
(the generated C++/CUDA sources themselves are unmodified except for the
`<numeric>` include). The scripts in `patches/` reproduce them.

---

## Patch 1 — Shorten CMake target names (`patches/shorten_cmake_targets.py`)

**Symptom**

```text
ninja: error: Stat(src/spconvlib/cumm/conv/main/cpTuring_.../CMakeFiles/spconvlib_cumm_conv_main_..._ConvParams.dir/ConvParams_ConvParams.cu.obj): Filename longer than 260 characters
```

**Cause:** the generated `CMakeLists.txt` files use target names >100 chars
(`spconvlib_...`). Even with a short build directory (`D:\b`), nested generated
source folders push object paths past the Windows 260-char limit.

**Fix:** every `\bspconvlib_[A-Za-z0-9_]+\b` identifier across the 1,548
`src/**/CMakeLists.txt` files is mapped deterministically (sorted) to
`o_0000` .. `o_0776` (777 targets). No `.cc`/`.cu` source file is touched.

**Pitfall avoided:** an earlier one-liner
`open(p,'w').write(... open(p).read())` truncated each file before reading it
(Python evaluates `open(p,'w')` first), wiping all 1,548 files to 0 bytes.
The script reads all files into a dict first, then writes them back.

**Verification:** output `Renamed 777 targets in 1548 CMakeLists.txt files.`
and no `CMakeLists.txt` is 0 bytes.

---

## Patch 2 — Rewrite top-level `CMakeLists.txt` (`patches/write_top_cmake.py`)

**Symptoms fixed**

1. `nvcc fatal : A single input file is required for a non-link phase when an
   outputfile is specified`
   — caused by a generator expression with spaces:
   `$<$<COMPILE_LANGUAGE:CXX>:/bigobj /utf-8 /O2>` being split by CMake into
   invalid nvcc arguments (`"$<0:/bigobj" /utf-8 "/O2>"`). Each flag is now its
   own generator expression, and CUDA flags use `-Xcompiler=/bigobj,/utf-8,/O2`.
2. `fatal error C1083: 无法打开包括文件: “spconvlib/cumm/common/CompileInfo.h”`
   — the `CompileInfo` sub-target had no include directories. Added a global:
   ```cmake
   include_directories(${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/cumm/include ${CUDAToolkit_INCLUDE_DIRS})
   ```
3. Export all symbols for MSVC:
   `set(CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS ON CACHE BOOL "" FORCE)` so the DLL
   produces a linkable `spconv.lib` without editing headers.
4. Architecture `89` (RTX 40 series) via `CMAKE_CUDA_ARCHITECTURES`.

The generated file is written by `write_top_cmake.py` and is byte-identical to
the `CMakeLists.txt` used for the v1.0 build.

---

## Patch 3 — Add `<numeric>` (`patches/add_numeric_include.py`)

**Symptom**

```text
StaticAllocator__get_raw_and_check.cc(12): error C2039: "accumulate": 不是 "std" 的成员
StaticAllocator__get_raw_and_check.cc(12): error C3861: “accumulate”: 找不到标识符
```

**Cause:** MSVC 19.44 STL no longer transitively includes `<numeric>` from other
headers, and the generated file calls `std::accumulate` at line 12.

**Fix:** prepend `#include <numeric>` to

```text
src/spconvlib/spconv/csrc/sparse/alloc/StaticAllocator/StaticAllocator__get_raw_and_check.cc
```

---

## Patch 4 — CUDA GPU architecture (`patches/set_cuda_arch.py`, optional)

The exported sources hard-code `-gencode=arch=compute_89,code=sm_89` in 441
generated sub-`CMakeLists.txt` files. Setting only the top-level
`CMAKE_CUDA_ARCHITECTURES` (written by `write_top_cmake.py --arch`) is not
enough for other GPUs. `set_cuda_arch.py --arch <N>` rewrites all 441 flags to
`compute_<N>` / `sm_<N>`. Both scripts default to `89` (RTX 40 series / sm_89)
and are called by `../build_spconv_dll.sh --arch <N>`. CUDA 11.8 supports up
to `sm_90`; RTX 50 (`sm_120`) needs CUDA 12.8+.

---

## Build-time workarounds (not source patches)

Passed on the `cmake` configure command line because CUDA 11.8 does not
officially support MSVC 19.44:

```text
-DCMAKE_CUDA_FLAGS="-allow-unsupported-compiler -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH"
-DCMAKE_CXX_FLAGS="/D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH"
```

---

## Consumer-side rule (not a source patch)

Programs compiled with plain `cl.exe` against `spconv.lib` **must** be built
with `/DTV_ENABLE_HARDWARE_ACC /utf-8 /DNOMINMAX /std:c++17 /MD /EHsc /O2` and
linked with `cudart.lib`, and must avoid `tv::zeros` / `tv::full` /
`.cuda()` / `.cpu()` in pure-MSVC `.cpp` files. Missing
`/DTV_ENABLE_HARDWARE_ACC` reproduces the silent crash at the first
`tv::zeros` call (`exit code -1073740791`). See `../docs/api_notes.md`.

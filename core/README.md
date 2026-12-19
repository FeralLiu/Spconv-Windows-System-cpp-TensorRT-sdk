# core/ — spconv export & build notes

This folder documents how the prebuilt `spconv.dll` / `spconv.lib` binary in the
v1.0 release was produced from `spconv 2.3.8` without Python at runtime.

## Contents

| File | Purpose |
| :--- | :--- |
| `build_notes.md` | Concise recipe: export → patches → configure → Ninja build → artifacts & hashes. |
| `patch_notes.md` | What each patch changes and why (Windows path limit, nvcc arg splitting, MSVC `<numeric>`). |
| `patches/shorten_cmake_targets.py` | Renames 777 generated `spconvlib_*` CMake targets to `o_0000..o_0776`. |
| `patches/write_top_cmake.py` | Writes the patched top-level `CMakeLists.txt` (`--arch`, default 89). |
| `patches/set_cuda_arch.py` | Rewrites the 441 generated `-gencode=arch=compute_89,code=sm_89` flags to the selected arch (`--arch`). |
| `patches/add_numeric_include.py` | Adds `#include <numeric>` to `StaticAllocator__get_raw_and_check.cc`. |
| `collect_required_headers.py` | Builds the minimal release `include/` tree from `spconv_export` (139 headers, validated against the tests). |
| `required_headers.txt` | Sorted manifest of the 139 headers copied into the release package. |

## End-to-end pipeline

```text
spconv_export/ (exported AOT C++/CUDA sources)
      │  patch 1: shorten_cmake_targets.py   (777 spconvlib_* -> o_XXXX)
      │  patch 2: write_top_cmake.py         (top CMakeLists.txt, global includes, arch=89)
      │  patch 3: add_numeric_include.py     (#include <numeric> for MSVC 19.44)
      ▼
cmake -S spconv_export -B D:\b -G Ninja -DCMAKE_BUILD_TYPE=Release ...
cmake --build D:\b -j %NUMBER_OF_PROCESSORS%
      ▼
D:\b\src\spconv.dll  (102,399,488 bytes)
D:\b\src\spconv.lib  (23,365,304 bytes)
      │
      ├─► release_staging/spconv-bare-win64-cuda11.8-sm89/{bin,lib,include}
      │        (include built by ../../core/collect_required_headers.py)
      └─► verified by tests/run_verify_bare.bat (3/3 PASS, max_abs_diff = 0)
```

The full step-by-step Windows guide (including every error encountered during
the original build) lives in [`../docs/build_guide_win11.md`](../docs/build_guide_win11.md).

The original exported tree is kept outside the repository
(`../spconv_export/`); only the patch scripts and notes are versioned here.
The patched top-level `CMakeLists.txt` matches `spconv_export/CMakeLists.txt`.
All three scripts are safe to re-run: patch 1 detects an already-shortened
tree, patch 2 rewrites the same content, and patch 3 skips the file if
`<numeric>` is already present.

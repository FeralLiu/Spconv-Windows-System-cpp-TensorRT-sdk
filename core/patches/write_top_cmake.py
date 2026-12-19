#!/usr/bin/env python
"""Patch 2: write the top-level CMakeLists.txt for the Windows DLL build.

Replaces the generated top-level CMakeLists.txt with a minimal one that:
  * keeps MSVC/CUDA flags as *separate* generator expressions (a single
    expression containing spaces breaks nvcc with
    "A single input file is required for a non-link phase...");
  * adds global include_directories() so every sub-target (including
    CompileInfo / o_0000) finds spconvlib/cumm/CUDA headers;
  * enables CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS so all symbols are exported in
    spconv.dll / spconv.lib;
  * sets CMAKE_CUDA_ARCHITECTURES (default 89 = RTX 40 series / sm_89).

Usage:
    python core/patches/write_top_cmake.py [--arch 89] [export_dir]
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

TOP_CMAKE_TEMPLATE = """\
cmake_minimum_required(VERSION 3.20 FATAL_ERROR)
project(SpconvWinDLL LANGUAGES CXX CUDA VERSION 2.3.8)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_ARCHITECTURES {arch})
set(CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS ON CACHE BOOL "" FORCE)
set(CUMM_DISABLE_CMAKE_INSTALL ON CACHE BOOL "" FORCE)
find_package(CUDAToolkit REQUIRED)
if(MSVC)
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/bigobj> $<$<COMPILE_LANGUAGE:CXX>:/utf-8> $<$<COMPILE_LANGUAGE:CXX>:/O2> $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj,/utf-8,/O2>)
    add_compile_definitions(NOMINMAX _CRT_SECURE_NO_WARNINGS TV_ENABLE_HARDWARE_ACC)
endif()
include_directories(${{CMAKE_SOURCE_DIR}}/include ${{CMAKE_SOURCE_DIR}}/cumm/include ${{CUDAToolkit_INCLUDE_DIRS}})
add_subdirectory(cumm)
add_subdirectory(src)
"""


def main() -> None:
    here = Path(__file__).resolve()
    default_export = here.parents[2].parent / "spconv_export"
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("export_dir", nargs="?", default=str(default_export),
                    help="Exported spconv source directory")
    ap.add_argument("--arch", default="89",
                    help="CUDA compute capability without dot, e.g. 89 (RTX 40), 86 (RTX 30)")
    args = ap.parse_args()

    arch = str(args.arch).strip()
    if not re.fullmatch(r"[0-9]+", arch):
        raise SystemExit(f"Invalid --arch value: {args.arch!r} (expected digits such as 89 or 86)")

    export_dir = Path(args.export_dir).resolve()
    if not (export_dir / "src").is_dir():
        raise SystemExit(f"Not an exported spconv tree: {export_dir}")

    (export_dir / "CMakeLists.txt").write_text(
        TOP_CMAKE_TEMPLATE.format(arch=arch), encoding="utf-8")
    print(f"Wrote {export_dir / 'CMakeLists.txt'} (CMAKE_CUDA_ARCHITECTURES {arch})")


if __name__ == "__main__":
    main()

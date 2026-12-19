#!/usr/bin/env python
"""Patch 4: set the CUDA GPU architecture in all generated sub-CMakeLists.

The exported spconv sources contain 441 generated target CMakeLists.txt files
with a hard-coded GPU architecture:

    -gencode=arch=compute_89,code=sm_89

Changing only the top-level CMAKE_CUDA_ARCHITECTURES is not enough; every
sub-target still passes its own -gencode flag to nvcc. This script rewrites
those flags to the requested architecture (default 89 = RTX 40 / sm_89,
86 = RTX 30 / sm_86, etc.). The top-level CMakeLists is handled by
write_top_cmake.py --arch.

Usage:
    python core/patches/set_cuda_arch.py [--arch 89] [export_dir]
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

GENCODE_RE = re.compile(r"gencode=arch=compute_\d+,code=sm_\d+")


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
    files = sorted((export_dir / "src").rglob("CMakeLists.txt"))
    if not files:
        raise SystemExit(f"No CMakeLists.txt found under {export_dir / 'src'}")

    replacement = f"gencode=arch=compute_{arch},code=sm_{arch}"
    changed_files = 0
    changed_lines = 0
    for path in files:
        text = path.read_text(encoding="utf-8")
        new_text, count = GENCODE_RE.subn(replacement, text)
        if count:
            path.write_text(new_text, encoding="utf-8")
            changed_files += 1
            changed_lines += count

    print(f"CUDA arch set to sm_{arch}: updated {changed_lines} -gencode flags in "
          f"{changed_files} CMakeLists.txt files.")


if __name__ == "__main__":
    main()

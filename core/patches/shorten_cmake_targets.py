#!/usr/bin/env python
"""Patch 1: shorten over-long spconvlib_* CMake target names.

spconv's gencode step emits CMake target names ~100+ chars long. Combined with
the nested generated source folders they break Windows' 260-char path limit in
Ninja. This script maps every ``spconvlib_*`` identifier found in
``<export>/src/**/CMakeLists.txt`` to a compact ``o_0000`` .. ``o_NNNN`` name.

Safety: all files are read into memory FIRST, then written back. Do not write
an in-place ``open(p, 'w').write(... open(p).read())`` one-liner: Python
truncates the file before evaluating the read, leaving 0-byte CMakeLists.txt
files.

Usage:
    python core/patches/shorten_cmake_targets.py [export_dir]
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

TARGET_RE = re.compile(r"\bspconvlib_[A-Za-z0-9_]+\b")


def main() -> None:
    if len(sys.argv) > 1:
        export_dir = Path(sys.argv[1]).resolve()
    else:
        repo_root = Path(__file__).resolve().parents[2]
        export_dir = (repo_root.parent / "spconv_export").resolve()

    files = sorted(p for p in (export_dir / "src").rglob("CMakeLists.txt"))
    if not files:
        raise SystemExit(f"No CMakeLists.txt found under {export_dir / 'src'}")

    # Read everything before writing anything.
    contents = {p: p.read_text(encoding="utf-8") for p in files}

    names: set[str] = set()
    for text in contents.values():
        names.update(TARGET_RE.findall(text))

    mapping = {name: f"o_{i:04d}" for i, name in enumerate(sorted(names))}
    if not mapping:
        print("No spconvlib_* targets found (already patched?); nothing to do.")
        return

    pattern = re.compile(
        r"\b(" + "|".join(sorted(mapping, key=len, reverse=True)) + r")\b")
    for p, text in contents.items():
        p.write_text(pattern.sub(lambda m: mapping[m.group(0)], text), encoding="utf-8")

    print(f"Renamed {len(mapping)} targets in {len(files)} CMakeLists.txt files.")


if __name__ == "__main__":
    main()

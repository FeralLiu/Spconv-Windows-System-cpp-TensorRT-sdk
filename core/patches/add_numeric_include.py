#!/usr/bin/env python
"""Patch 3: add the missing <numeric> include for MSVC 19.44.

``StaticAllocator__get_raw_and_check.cc`` calls ``std::accumulate`` but does
not include ``<numeric>``. Newer MSVC STL no longer pulls it in transitively
(error C2039 / C3861). Prepend the include if it is not already present.

Usage:
    python core/patches/add_numeric_include.py [export_dir]
"""

from __future__ import annotations

import sys
from pathlib import Path

REL_PATH = Path(
    "src/spconvlib/spconv/csrc/sparse/alloc/StaticAllocator/"
    "StaticAllocator__get_raw_and_check.cc"
)


def main() -> None:
    if len(sys.argv) > 1:
        export_dir = Path(sys.argv[1]).resolve()
    else:
        repo_root = Path(__file__).resolve().parents[2]
        export_dir = (repo_root.parent / "spconv_export").resolve()

    target = export_dir / REL_PATH
    if not target.is_file():
        raise SystemExit(f"File not found: {target}")

    text = target.read_text(encoding="utf-8")
    if "<numeric>" in text:
        print(f"Already patched: {target}")
        return
    target.write_text("#include <numeric>\n" + text, encoding="utf-8")
    print(f"Patched: {target}")


if __name__ == "__main__":
    main()

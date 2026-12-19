#!/usr/bin/env python
"""Collect the minimal transitive header closure required by the bare tests.

The exported spconv source tree contains ~19,760 headers under
``include/spconvlib`` (mostly unused generated kernel headers).  Shipping all
of them bloats the release package and can exceed Windows' 260-char path
limit.  This script walks ``#include`` directives starting from the test
sources and copies only the reachable headers into a merged include tree:

    <out>/spconvlib/...   (from <export>/include/spconvlib/...)
    <out>/tensorview/...  (from <export>/cumm/include/tensorview/...)

Usage:
    python core/collect_required_headers.py \
        --export-dir ../spconv_export \
        --out-dir release_staging/spconv-bare-win64-cuda11.8-sm89/include \
        --list core/required_headers.txt
"""

from __future__ import annotations

import argparse
import re
import shutil
from collections import deque
from pathlib import Path

INCLUDE_RE = re.compile(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]')


def resolve_include(inc_name: str, including_file: Path, roots: list[Path]) -> tuple[Path, Path] | None:
    """Return (absolute header path, owning root) or None for system headers."""
    # Quoted includes may be relative to the including file first.
    cand = (including_file.parent / inc_name).resolve()
    for root in roots:
        try:
            cand.relative_to(root)
            if cand.is_file():
                return cand, root
        except ValueError:
            pass
    for root in roots:
        cand = (root / inc_name).resolve()
        try:
            cand.relative_to(root)
        except ValueError:
            continue
        if cand.is_file():
            return cand, root
    return None


def main() -> None:
    here = Path(__file__).resolve().parent
    repo_root = here.parent

    ap = argparse.ArgumentParser()
    ap.add_argument("--export-dir", default=str(repo_root.parent / "spconv_export"),
                    help="Exported spconv source dir (contains include/ and cumm/include/)")
    ap.add_argument("--out-dir", required=True,
                    help="Destination merged include tree (e.g. release/include)")
    ap.add_argument("--list", default=str(here / "required_headers.txt"),
                    help="Where to write the sorted header manifest")
    args = ap.parse_args()

    export_dir = Path(args.export_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    roots = [export_dir / "include", export_dir / "cumm" / "include"]
    for r in roots:
        if not r.is_dir():
            raise SystemExit(f"Missing include root: {r}")

    seeds = [
        repo_root / "tests" / "spconv_test_common.h",
        repo_root / "tests" / "test_subm.cpp",
        repo_root / "tests" / "test_spconv_s2.cpp",
        repo_root / "tests" / "test_bias_relu.cpp",
    ]
    for s in seeds:
        if not s.is_file():
            raise SystemExit(f"Missing seed file: {s}")

    collected: dict[str, tuple[Path, Path]] = {}  # rel posix -> (abs, root)
    queue: deque[Path] = deque(seeds)
    seen = set(seeds)

    while queue:
        cur = queue.popleft()
        try:
            text = cur.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for line in text.splitlines():
            m = INCLUDE_RE.match(line)
            if not m:
                continue
            resolved = resolve_include(m.group(1), cur, roots)
            if resolved is None:
                continue
            abs_path, root = resolved
            if abs_path in seen:
                continue
            seen.add(abs_path)
            queue.append(abs_path)
            rel = abs_path.relative_to(root).as_posix()
            collected[rel] = (abs_path, root)

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for rel, (src, _root) in sorted(collected.items()):
        dst = out_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    manifest = sorted(collected.keys())
    list_path = Path(args.list)
    list_path.parent.mkdir(parents=True, exist_ok=True)
    list_path.write_text("\n".join(manifest) + "\n", encoding="utf-8")

    n_spconvlib = sum(1 for r in manifest if r.startswith("spconvlib/"))
    n_tensorview = sum(1 for r in manifest if r.startswith("tensorview/"))
    n_other = len(manifest) - n_spconvlib - n_tensorview
    max_len = max(len(r) for r in manifest) if manifest else 0
    print(f"Collected {len(manifest)} headers -> {out_dir}")
    print(f"  spconvlib/ : {n_spconvlib}")
    print(f"  tensorview/: {n_tensorview}")
    print(f"  other      : {n_other}")
    print(f"  longest relative path: {max_len} chars")
    print(f"Manifest written to: {list_path}")


if __name__ == "__main__":
    main()

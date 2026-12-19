#!/usr/bin/env bash
# ============================================================================
# build_spconv_dll.sh
# One-click build of spconv.dll on Windows from spconv_win11_pack.zip
# (the spconv 2.3.8 AOT source pack exported on Ubuntu).
#
# Run this script in Git Bash (MSYS2) on Windows. It will:
#   1. Extract spconv_win11_pack.zip into a work directory
#   2. Apply the patches in core/patches/ (CMake target names, top-level
#      CMakeLists + GPU arch, MSVC <numeric>, generated -gencode flags)
#   3. Configure with CMake + Ninja and build spconv.dll (MSVC x64 + CUDA 11.8)
#   4. Copy spconv.dll / spconv.lib to <work-dir>/out/
#
# Default GPU architecture is 89 (RTX 40 series / sm_89). Use --arch 86 for
# RTX 30 series, etc. Note: CUDA 11.8 supports up to sm_90; RTX 50 (sm_120)
# requires CUDA 12.8+.
#
# Requirements (all on the Windows machine):
#   - Git Bash (for this script) + Python 3 (stdlib only)
#   - VS 2022 Build Tools with MSVC x64, CMake and Ninja (included in VS)
#   - NVIDIA CUDA Toolkit 11.8 (nvcc, headers, lib/x64/cudart.lib)
#
# Usage: ./build_spconv_dll.sh [options]
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$SCRIPT_DIR"

# ============================================================================
# USER CONFIG — edit these four values if your machine differs.
# Use forward slashes, e.g. "C:/Program Files/..." (or Git Bash "/c/...").
# Paths that are not found fall back to auto-detection first; if that also
# fails, the script stops and asks you to edit the value here.
# ============================================================================

# Python 3 interpreter (only the standard library is used).
PYTHON_PATH="${PYTHON_PATH:-D:/Program Files/Python312/python.exe}"

# Visual Studio 2022 x64 environment script (vcvars64.bat).
# Typical alternatives:
#   C:/Program Files (x86)/Microsoft Visual Studio/2022/BuildTools/VC/Auxiliary/Build/vcvars64.bat
#   C:/Program Files/Microsoft Visual Studio/2022/Community/VC/Auxiliary/Build/vcvars64.bat
VCVARS64_PATH="${VCVARS64_PATH:-D:/Program Files (x86)/Microsoft Visual Studio/2022/BuildTools/VC/Auxiliary/Build/vcvars64.bat}"

# CUDA Toolkit 11.8 root (must contain bin/nvcc.exe and include/cuda_runtime.h).
CUDA_ROOT_PATH="${CUDA_ROOT_PATH:-C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v11.8}"

# Parallel compile jobs. Empty = all logical CPUs (nproc / NUMBER_OF_PROCESSORS).
# The automatic value already uses all logical CPUs (e.g. 28 on i7-14700KF);
# lower it (e.g. JOBS=16) only if the machine runs low on RAM.
# --jobs on the command line overrides this value.
JOBS="${JOBS:-}"

# ============================================================================
# End of USER CONFIG
# ============================================================================

PACK=""
WORK_DIR="${SPCONV_WORK_DIR:-$REPO_ROOT/../spconv_pack_src}"
BUILD_DIR="${SPCONV_BUILD_DIR:-}"
ARCH="89"
CLEAN=0
CONFIGURE_ONLY=0
VERIFY=0

usage() {
    cat <<'EOF'
One-click Windows build of spconv.dll from spconv_win11_pack.zip

Usage:
  ./build_spconv_dll.sh [options]

Options:
  --pack <zip>         Path to spconv_win11_pack.zip
                       (default: repo root, repo parent, or release_staging/)
  --work-dir <dir>     Extraction / output directory
                       (default: ../spconv_pack_src next to the repo)
  --build-dir <dir>    CMake build directory (default: <work-dir>/build)
  --jobs <N>           Parallel build jobs (default: nproc)
  --arch <N>           CUDA GPU architecture without dot (default: 89 = RTX 40 /
                       sm_89; e.g. 86 = RTX 30, 80 = A100). Applied to the
                       top-level CMakeLists and all generated -gencode flags.
  --clean              Delete the work directory before extracting
  --configure-only     Only extract + patch + configure (skip compilation)
  --verify             Optional: after building, run tests/run_verify_bare.bat
  -h, --help           Show this help

Top-of-file USER CONFIG (edit build_spconv_dll.sh):
  PYTHON_PATH, VCVARS64_PATH, CUDA_ROOT_PATH, JOBS
Also honored via environment:
  SPCONV_WORK_DIR, SPCONV_BUILD_DIR

Outputs (default):
  ../spconv_pack_src/out/spconv.dll
  ../spconv_pack_src/out/spconv.lib
EOF
}

die() {
    echo "ERROR: $*" >&2
    exit 1
}

need_arg() {
    [[ $# -ge 2 && -n "$2" ]] || die "Option $1 requires a value."
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --pack)           need_arg "$@"; PACK="$2"; shift 2 ;;
        --work-dir)       need_arg "$@"; WORK_DIR="$2"; shift 2 ;;
        --build-dir)      need_arg "$@"; BUILD_DIR="$2"; shift 2 ;;
        --jobs)           need_arg "$@"; JOBS="$2"; shift 2 ;;
        --arch)           need_arg "$@"; ARCH="$2"; shift 2 ;;
        --clean)          CLEAN=1; shift ;;
        --configure-only) CONFIGURE_ONLY=1; shift ;;
        --verify)         VERIFY=1; shift ;;
        -h|--help)        usage; exit 0 ;;
        *)                echo "Unknown option: $1" >&2; usage; exit 1 ;;
    esac
done

# ----------------------------------------------------------------------------
# Platform / tool checks
# ----------------------------------------------------------------------------
case "$(uname -s)" in
    MINGW*|MSYS*|CYGWIN*) ;;
    *)
        die "This script builds a Windows DLL with MSVC and must be run in Git Bash (MSYS2) on Windows."
        ;;
esac
command -v cygpath >/dev/null 2>&1 || die "cygpath not found. Run this script in Git Bash."
command -v cmd.exe >/dev/null 2>&1 || die "cmd.exe not found. Run this script in Git Bash on Windows."

resolve_dir() {
    local p="$1"
    if [[ "$p" =~ ^[A-Za-z]:[\\/] ]]; then
        p="$(cygpath -u "$p")"
    fi
    if [[ "$p" != /* ]]; then
        p="$PWD/$p"
    fi
    mkdir -p "$p"
    (cd "$p" && pwd)
}

resolve_file() {
    local p="$1"
    if [[ "$p" =~ ^[A-Za-z]:[\\/] ]]; then
        p="$(cygpath -u "$p")"
    fi
    if [[ "$p" != /* ]]; then
        p="$PWD/$p"
    fi
    local d f
    d="$(cd "$(dirname "$p")" 2>/dev/null && pwd)" || return 1
    f="$(basename "$p")"
    echo "$d/$f"
}

# Python 3 (stdlib only) is used for extraction and the patch scripts.
PYTHON_BIN=""
if [[ -n "$PYTHON_PATH" && -x "$PYTHON_PATH" ]] && \
   "$PYTHON_PATH" -c 'import sys; sys.exit(0 if sys.version_info.major == 3 else 1)' >/dev/null 2>&1; then
    PYTHON_BIN="$PYTHON_PATH"
else
    if [[ -n "$PYTHON_PATH" ]]; then
        echo "WARN: PYTHON_PATH is not a usable Python 3: $PYTHON_PATH" >&2
        echo "      Trying python/python3 from PATH ..." >&2
    fi
    for cand in python python3; do
        if command -v "$cand" >/dev/null 2>&1 && \
           "$cand" -c 'import sys; sys.exit(0 if sys.version_info.major == 3 else 1)' >/dev/null 2>&1; then
            PYTHON_BIN="$cand"
            break
        fi
    done
fi
[[ -n "$PYTHON_BIN" ]] || \
    die "Python 3 not found. Edit PYTHON_PATH at the top of build_spconv_dll.sh (currently: $PYTHON_PATH)."

# ----------------------------------------------------------------------------
# Locate the source pack
# ----------------------------------------------------------------------------
if [[ -z "$PACK" ]]; then
    for cand in \
        "$REPO_ROOT/spconv_win11_pack.zip" \
        "$REPO_ROOT/../spconv_win11_pack.zip" \
        "$REPO_ROOT/release_staging/spconv_win11_pack.zip"; do
        if [[ -f "$cand" ]]; then
            PACK="$cand"
            break
        fi
    done
fi
[[ -n "$PACK" ]] || die "spconv_win11_pack.zip not found. Download it from GitHub Releases into the repo root, or pass --pack <zip>."
PACK="$(resolve_file "$PACK")" || die "Cannot access pack file: $PACK"
[[ -f "$PACK" ]] || die "Pack file not found: $PACK"

# ----------------------------------------------------------------------------
# Resolve directories
# ----------------------------------------------------------------------------
if [[ "$CLEAN" == "1" ]]; then
    # Refuse obviously dangerous targets before mkdir/rm.
    if [[ "$WORK_DIR" == "/" || "$WORK_DIR" == "$REPO_ROOT" ]]; then
        die "Refusing to --clean '$WORK_DIR'."
    fi
fi

WORK_DIR="$(resolve_dir "$WORK_DIR")"
if [[ "$WORK_DIR" == "/" || "$WORK_DIR" == "$REPO_ROOT" ]]; then
    die "Invalid work directory: $WORK_DIR"
fi
if [[ -z "$BUILD_DIR" ]]; then
    BUILD_DIR="$WORK_DIR/build"
else
    BUILD_DIR="$(resolve_dir "$BUILD_DIR")"
fi
SRC_DIR="$WORK_DIR/spconv_export"
OUT_DIR="$WORK_DIR/out"

# Windows 260-character path-limit guard (longest entry in the pack is 174 chars).
WIN_SRC_CHECK="$(cygpath -m "$SRC_DIR")"
if (( ${#WIN_SRC_CHECK} + 1 + 159 > 255 )); then
    die "Work directory path is too long for Windows' 260-char limit:
  $WIN_SRC_CHECK
Use a shorter path, e.g. --work-dir D:/spconv_pack_src"
fi

if [[ -z "$JOBS" ]]; then
    JOBS="$(nproc 2>/dev/null || echo "${NUMBER_OF_PROCESSORS:-4}")"
fi
[[ "$JOBS" =~ ^[0-9]+$ ]] || die "--jobs must be a positive integer."
[[ "$ARCH" =~ ^[0-9]+$ ]] || die "--arch must be a CUDA architecture number without dot (e.g. 89, 86)."

echo "spconv-win-cpp-sdk one-click build"
echo "  repo    : $REPO_ROOT"
echo "  pack    : $PACK"
echo "  work dir: $WORK_DIR"
echo "  build   : $BUILD_DIR"
echo "  CUDA arch: sm_$ARCH"
echo "  python  : $PYTHON_BIN"

# ----------------------------------------------------------------------------
# [1/4] Extract source pack
# ----------------------------------------------------------------------------
if [[ "$CLEAN" == "1" ]]; then
    echo "[1/4] Cleaning work directory ..."
    rm -rf -- "$WORK_DIR"
    mkdir -p "$WORK_DIR"
fi

if [[ -f "$SRC_DIR/src/CMakeLists.txt" ]]; then
    echo "[1/4] Reusing existing extracted source: $SRC_DIR"
else
    echo "[1/4] Extracting source pack ..."
    "$PYTHON_BIN" - "$(cygpath -m "$PACK")" "$(cygpath -m "$WORK_DIR")" <<'PY'
import os
import sys
import zipfile

pack, out = sys.argv[1], sys.argv[2]
out_abs = os.path.abspath(out)
with zipfile.ZipFile(pack) as zf:
    infos = zf.infolist()
    for info in infos:
        target = os.path.abspath(os.path.join(out_abs, info.filename))
        if target != out_abs and not target.startswith(out_abs + os.sep):
            raise SystemExit("Unsafe zip member: " + info.filename)
    zf.extractall(out_abs)
print(f"Extracted {len(infos)} entries.")
PY
fi

[[ -f "$SRC_DIR/src/CMakeLists.txt" ]] || \
    die "Unexpected pack layout: missing spconv_export/src/CMakeLists.txt under $WORK_DIR"

# ----------------------------------------------------------------------------
# [2/4] Apply patches
# ----------------------------------------------------------------------------
echo "[2/4] Applying Windows build patches (CUDA arch sm_$ARCH) ..."
WIN_SRC="$(cygpath -m "$SRC_DIR")"
WIN_REPO="$(cygpath -m "$REPO_ROOT")"

for patch_script in shorten_cmake_targets.py write_top_cmake.py set_cuda_arch.py add_numeric_include.py; do
    [[ -f "$REPO_ROOT/core/patches/$patch_script" ]] || \
        die "Missing patch script: core/patches/$patch_script"
done

"$PYTHON_BIN" "$WIN_REPO/core/patches/shorten_cmake_targets.py" "$WIN_SRC"
"$PYTHON_BIN" "$WIN_REPO/core/patches/write_top_cmake.py" --arch "$ARCH" "$WIN_SRC"
"$PYTHON_BIN" "$WIN_REPO/core/patches/set_cuda_arch.py" --arch "$ARCH" "$WIN_SRC"
"$PYTHON_BIN" "$WIN_REPO/core/patches/add_numeric_include.py" "$WIN_SRC"

# ----------------------------------------------------------------------------
# Locate vcvars64.bat and CUDA Toolkit
# ----------------------------------------------------------------------------
find_vcvars64() {
    local cand inst vswhere
    if [[ -n "${VCVARS64_PATH:-}" && -f "$VCVARS64_PATH" ]]; then
        echo "$VCVARS64_PATH"
        return 0
    fi
    if [[ -n "${VCVARS64_PATH:-}" ]]; then
        echo "WARN: VCVARS64_PATH not found: $VCVARS64_PATH (trying auto-detection)" >&2
    fi
    vswhere="/c/Program Files (x86)/Microsoft Visual Studio/Installer/vswhere.exe"
    if [[ -f "$vswhere" ]]; then
        inst="$("$vswhere" -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2>/dev/null | tr -d '\r\n')"
        if [[ -n "$inst" ]]; then
            cand="$(cygpath -u "$inst")/VC/Auxiliary/Build/vcvars64.bat"
            if [[ -f "$cand" ]]; then
                echo "$cand"
                return 0
            fi
        fi
    fi
    for cand in \
        "/c/Program Files/Microsoft Visual Studio/2022/Community/VC/Auxiliary/Build/vcvars64.bat" \
        "/c/Program Files/Microsoft Visual Studio/2022/Professional/VC/Auxiliary/Build/vcvars64.bat" \
        "/c/Program Files/Microsoft Visual Studio/2022/Enterprise/VC/Auxiliary/Build/vcvars64.bat" \
        "/c/Program Files (x86)/Microsoft Visual Studio/2022/BuildTools/VC/Auxiliary/Build/vcvars64.bat" \
        "/c/Program Files/Microsoft Visual Studio/2022/BuildTools/VC/Auxiliary/Build/vcvars64.bat" \
        "/d/Program Files (x86)/Microsoft Visual Studio/2022/BuildTools/VC/Auxiliary/Build/vcvars64.bat" \
        "/d/Program Files/Microsoft Visual Studio/2022/BuildTools/VC/Auxiliary/Build/vcvars64.bat"; do
        if [[ -f "$cand" ]]; then
            echo "$cand"
            return 0
        fi
    done
    return 1
}

VCVARS64_FILE="$(find_vcvars64)" || \
    die "vcvars64.bat not found. Edit VCVARS64_PATH at the top of build_spconv_dll.sh (currently: $VCVARS64_PATH)."

CUDA_ROOT=""
if [[ -n "${CUDA_ROOT_PATH:-}" && -f "$CUDA_ROOT_PATH/bin/nvcc.exe" && -f "$CUDA_ROOT_PATH/include/cuda_runtime.h" ]]; then
    CUDA_ROOT="$(cygpath -u "$CUDA_ROOT_PATH")"
else
    if [[ -n "${CUDA_ROOT_PATH:-}" ]]; then
        echo "WARN: CUDA_ROOT_PATH is not a valid CUDA Toolkit: $CUDA_ROOT_PATH" >&2
        echo "      Trying CUDA_PATH / default locations ..." >&2
    fi
    for cand in \
        "${CUDA_PATH:-}" \
        "/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v11.8" \
        "/d/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v11.8"; do
        [[ -n "$cand" ]] || continue
        cand_posix="$(cygpath -u "$cand" 2>/dev/null || true)"
        if [[ -n "$cand_posix" && -f "$cand_posix/bin/nvcc.exe" && -f "$cand_posix/include/cuda_runtime.h" ]]; then
            CUDA_ROOT="$cand_posix"
            break
        fi
    done
fi
[[ -n "$CUDA_ROOT" ]] || \
    die "CUDA Toolkit 11.8 not found. Edit CUDA_ROOT_PATH at the top of build_spconv_dll.sh (currently: $CUDA_ROOT_PATH)."
[[ -f "$CUDA_ROOT/bin/nvcc.exe" ]] || die "nvcc.exe not found under $CUDA_ROOT/bin"
[[ -f "$CUDA_ROOT/include/cuda_runtime.h" ]] || die "CUDA headers not found under $CUDA_ROOT/include"

# ----------------------------------------------------------------------------
# [3/4] Configure + build via cmd.exe with MSVC x64 environment
# ----------------------------------------------------------------------------
WIN_BUILD="$(cygpath -m "$BUILD_DIR")"
WIN_CUDA="$(cygpath -m "$CUDA_ROOT")"
WIN_VCVARS="$(cygpath -w "$VCVARS64_FILE")"
CMD_FILE="$WORK_DIR/_build_spconv_dll.cmd"

{
    printf '%s\r\n' "@echo off"
    printf '%s\r\n' "setlocal"
    printf '%s\r\n' "call \"$WIN_VCVARS\" >nul 2>nul"
    printf '%s\r\n' "if errorlevel 1 exit /b 1"
    printf '%s\r\n' "cmake -S \"$WIN_SRC\" -B \"$WIN_BUILD\" -G \"Ninja\" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=\"$WIN_CUDA/bin/nvcc.exe\" -DCUDAToolkit_ROOT=\"$WIN_CUDA\" -DCMAKE_CUDA_FLAGS=\"-allow-unsupported-compiler -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH\" -DCMAKE_CXX_FLAGS=\"/D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH\""
    printf '%s\r\n' "if errorlevel 1 exit /b 1"
    if [[ "$CONFIGURE_ONLY" != "1" ]]; then
        printf '%s\r\n' "cmake --build \"$WIN_BUILD\" -j $JOBS"
        printf '%s\r\n' "if errorlevel 1 exit /b 1"
    fi
    printf '%s\r\n' "exit /b 0"
} > "$CMD_FILE"

echo "[3/4] Configuring CMake and building with MSVC x64 + CUDA 11.8 ..."
echo "      vcvars64 : $VCVARS64_FILE"
echo "      CUDA     : $CUDA_ROOT"
echo "      jobs     : $JOBS"
if [[ "$CONFIGURE_ONLY" == "1" ]]; then
    echo "      mode     : --configure-only (no compilation)"
fi

MSYS_NO_PATHCONV=1 cmd.exe /c "$(cygpath -w "$CMD_FILE")"

if [[ "$CONFIGURE_ONLY" == "1" ]]; then
    echo "[4/4] Configure-only finished successfully."
    exit 0
fi

# ----------------------------------------------------------------------------
# [4/4] Collect artifacts
# ----------------------------------------------------------------------------
DLL_PATH="$BUILD_DIR/src/spconv.dll"
LIB_PATH="$BUILD_DIR/src/spconv.lib"
[[ -f "$DLL_PATH" ]] || die "Build finished but spconv.dll not found at $DLL_PATH"
[[ -f "$LIB_PATH" ]] || die "Build finished but spconv.lib not found at $LIB_PATH"

mkdir -p "$OUT_DIR"
cp -f "$DLL_PATH" "$OUT_DIR/spconv.dll"
cp -f "$LIB_PATH" "$OUT_DIR/spconv.lib"

DLL_SIZE="$(stat -c%s "$OUT_DIR/spconv.dll" 2>/dev/null || wc -c < "$OUT_DIR/spconv.dll")"
LIB_SIZE="$(stat -c%s "$OUT_DIR/spconv.lib" 2>/dev/null || wc -c < "$OUT_DIR/spconv.lib")"

echo "[4/4] Build succeeded."
echo "  spconv.dll : $OUT_DIR/spconv.dll ($DLL_SIZE bytes)"
echo "  spconv.lib : $OUT_DIR/spconv.lib ($LIB_SIZE bytes)"

if [[ "$VERIFY" == "1" ]]; then
    echo "[verify] Running tests/run_verify_bare.bat against the freshly built DLL ..."
    unset SPCONV_INCLUDE_DIR || true
    export SPCONV_LIB_DIR="$(cygpath -w "$OUT_DIR")"
    export SPCONV_DLL_DIR="$SPCONV_LIB_DIR"
    export SPCONV_EXPORT_DIR="$(cygpath -w "$SRC_DIR")"
    export CUDA_TOOLKIT_ROOT="$(cygpath -w "$CUDA_ROOT")"
    export BUILD_DIR="$(cygpath -w "$WORK_DIR/verify_build")"
    export LOG_FILE="$(cygpath -w "$WORK_DIR/verify_bare_log.txt")"
    MSYS_NO_PATHCONV=1 cmd.exe /c "$(cygpath -w "$REPO_ROOT/tests/run_verify_bare.bat")"
fi

@echo off
setlocal EnableExtensions

rem ============================================================
rem  run_verify_ort.bat
rem  One-click build + run of the ONNX Runtime C++ custom-op tests
rem  (ort_spconv_ops.dll + test_ort_cpp.exe).
rem
rem  Tested environment (RTX 40 / sm_89):
rem    - VS 2022 Build Tools (MSVC x64, CMake, Ninja)
rem    - CUDA Toolkit 11.8
rem    - ONNX Runtime GPU 1.18.0
rem    - cuDNN 8.9.2 for CUDA 11 (cuDNN 8.x)
rem    - bare spconv package: release_staging\spconv-bare-win64-cuda11.8-sm89
rem
rem  For RTX 30 (sm_86), override before running:
rem    set "SPCONV_BARE_ROOT=<...>\spconv-bare-win64-cuda11.8-sm86"
rem    set "SPCONV_CUDA_ARCH=86"
rem  (the same source/CMake flow then links the sm_86 spconv.lib/dll)
rem
rem  Optional overrides:
rem    ORT_ROOT, CUDNN_ROOT, CUDA_TOOLKIT_ROOT, VCVARS64,
rem    BUILD_DIR, LOG_FILE
rem ============================================================

set "SCRIPT_DIR=%~dp0"
for %%I in ("%SCRIPT_DIR%..") do set "ONNX_ROOT=%%~fI"
for %%I in ("%ONNX_ROOT%\..") do set "REPO_ROOT=%%~fI"

if not defined ORT_ROOT set "ORT_ROOT=D:\D_Docments\Project_House\onnxruntime-win-x64-gpu-1.18.0"
if not defined CUDNN_ROOT set "CUDNN_ROOT=D:\D_Docments\Project_House\cudnn-windows-x86_64-8.9.2.26_cuda11-archive"
if not defined CUDA_TOOLKIT_ROOT set "CUDA_TOOLKIT_ROOT=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8"
if not defined SPCONV_BARE_ROOT set "SPCONV_BARE_ROOT=%REPO_ROOT%\release_staging\spconv-bare-win64-cuda11.8-sm89"
if not defined SPCONV_CUDA_ARCH set "SPCONV_CUDA_ARCH=89"
if not defined BUILD_DIR set "BUILD_DIR=%ONNX_ROOT%\build"
if not defined LOG_FILE set "LOG_FILE=%SCRIPT_DIR%verify_ort_log.txt"

rem --- Validate required inputs ---
if not exist "%ORT_ROOT%\include\onnxruntime_cxx_api.h" (
    echo [ERROR] ONNX Runtime GPU SDK not found at "%ORT_ROOT%". Set ORT_ROOT first.
    exit /b 1
)
if not exist "%ORT_ROOT%\lib\onnxruntime_providers_cuda.dll" (
    echo [ERROR] "%ORT_ROOT%\lib\onnxruntime_providers_cuda.dll" missing. Need the GPU build of ONNX Runtime 1.18.
    exit /b 1
)
if not exist "%CUDNN_ROOT%\bin\cudnn64_8.dll" (
    echo [ERROR] cuDNN 8 not found at "%CUDNN_ROOT%\bin\cudnn64_8.dll". Set CUDNN_ROOT first.
    exit /b 1
)
if not exist "%CUDA_TOOLKIT_ROOT%\bin\nvcc.exe" (
    echo [ERROR] CUDA Toolkit 11.8 not found at "%CUDA_TOOLKIT_ROOT%". Set CUDA_TOOLKIT_ROOT first.
    exit /b 1
)
if not exist "%SPCONV_BARE_ROOT%\lib\spconv.lib" (
    echo [ERROR] spconv.lib not found in "%SPCONV_BARE_ROOT%\lib". Set SPCONV_BARE_ROOT first.
    exit /b 1
)
if not exist "%ONNX_ROOT%\models\subm.onnx" (
    echo [ERROR] ONNX models not found. Run:
    echo         conda run -n spconv_test python onnx_custom_op\python\export_onnx_spconv.py
    exit /b 1
)

rem --- Locate MSVC x64 environment ---
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not defined VCVARS64 (
    set "VCVARS64="
    if exist "%VSWHERE%" (
        "%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath > "%TEMP%\spconv_ort_vswhere.txt" 2>nul
        if exist "%TEMP%\spconv_ort_vswhere.txt" for /f "usebackq delims=" %%V in ("%TEMP%\spconv_ort_vswhere.txt") do (
            if exist "%%~V\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS64=%%~V\VC\Auxiliary\Build\vcvars64.bat"
        )
        if exist "%TEMP%\spconv_ort_vswhere.txt" del /q "%TEMP%\spconv_ort_vswhere.txt" >nul 2>nul
    )
    if not defined VCVARS64 if exist "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS64=C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
    if not defined VCVARS64 if exist "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS64=C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat"
    if not defined VCVARS64 if exist "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS64=C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat"
    if not defined VCVARS64 if exist "D:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS64=D:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
    if not defined VCVARS64 if exist "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS64=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
)
if not defined VCVARS64 (
    echo [ERROR] Could not locate vcvars64.bat. Set VCVARS64=^<full path^> and retry.
    exit /b 1
)

echo [1/4] Setting up MSVC x64 environment: "%VCVARS64%"
call "%VCVARS64%" >nul 2>nul
if errorlevel 1 (
    echo [ERROR] vcvars64.bat failed.
    exit /b 1
)

rem --- Prefer Ninja; fall back to NMake Makefiles ---
set "GEN=NMake Makefiles"
where ninja >nul 2>nul
if not errorlevel 1 set "GEN=Ninja"

echo [2/4] Configuring CMake (ORT=%ORT_ROOT%, spconv=%SPCONV_BARE_ROOT%, arch=sm_%SPCONV_CUDA_ARCH%)
if not exist "%BUILD_DIR%" mkdir "%BUILD_DIR%"
cmake -S "%ONNX_ROOT%" -B "%BUILD_DIR%" -G "%GEN%" -DCMAKE_BUILD_TYPE=Release ^
    -DORT_ROOT="%ORT_ROOT%" ^
    -DSPCONV_BARE_ROOT="%SPCONV_BARE_ROOT%" ^
    -DSPCONV_CUDA_ARCH="%SPCONV_CUDA_ARCH%" ^
    -DCUDA_TOOLKIT_ROOT="%CUDA_TOOLKIT_ROOT%" ^
    -DCMAKE_CUDA_COMPILER="%CUDA_TOOLKIT_ROOT%\bin\nvcc.exe" ^
    -DCMAKE_CUDA_FLAGS="-allow-unsupported-compiler -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH" ^
    -DCMAKE_CXX_FLAGS="/D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH"
if errorlevel 1 (
    echo [ERROR] CMake configure failed.
    exit /b 1
)

echo [3/4] Building ort_spconv_ops.dll and test_ort_cpp.exe
cmake --build "%BUILD_DIR%" --config Release
if errorlevel 1 (
    echo [ERROR] CMake build failed.
    exit /b 1
)

rem --- Runtime DLL search PATH (ONNX Runtime app dir copies are done by CMake) ---
set "PATH=%BUILD_DIR%\bin;%SPCONV_BARE_ROOT%\bin;%ORT_ROOT%\lib;%CUDNN_ROOT%\bin;%CUDA_TOOLKIT_ROOT%\bin;%PATH%"

echo [4/4] Running ONNX Runtime C++ verification tests
> "%LOG_FILE%" echo === spconv ONNX Runtime custom-op verification log ===
>> "%LOG_FILE%" echo ORT_ROOT=%ORT_ROOT%
>> "%LOG_FILE%" echo CUDNN_ROOT=%CUDNN_ROOT%
>> "%LOG_FILE%" echo CUDA_TOOLKIT_ROOT=%CUDA_TOOLKIT_ROOT%
>> "%LOG_FILE%" echo SPCONV_BARE_ROOT=%SPCONV_BARE_ROOT%
>> "%LOG_FILE%" echo SPCONV_CUDA_ARCH=%SPCONV_CUDA_ARCH%
>> "%LOG_FILE%" echo.

set "OUT_TXT=%BUILD_DIR%\test_ort_cpp.out.txt"
cd /d "%ONNX_ROOT%"
"%BUILD_DIR%\bin\test_ort_cpp.exe" "%ONNX_ROOT%" > "%OUT_TXT%" 2>&1
set "RC=%ERRORLEVEL%"
type "%OUT_TXT%"
type "%OUT_TXT%" >> "%LOG_FILE%"
echo exit_code=%RC%
>> "%LOG_FILE%" echo exit_code=%RC%

if "%RC%"=="0" (
    echo.
    echo [ALL PASS] ONNX Runtime custom-op verification passed.
    >> "%LOG_FILE%" echo.
    >> "%LOG_FILE%" echo [ALL PASS] ONNX Runtime custom-op verification passed.
    exit /b 0
) else (
    echo.
    echo [FAILED] ONNX Runtime custom-op verification failed. See "%LOG_FILE%".
    >> "%LOG_FILE%" echo [FAILED] ONNX Runtime custom-op verification failed.
    exit /b 1
)

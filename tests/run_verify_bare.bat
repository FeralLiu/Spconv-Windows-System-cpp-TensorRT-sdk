@echo off
setlocal EnableExtensions

rem ============================================================
rem  run_verify_bare.bat
rem  One-click build + run of the 3 bare spconv.dll accuracy tests.
rem
rem  Works with either:
rem    (A) the exported source tree  : SPCONV_EXPORT_DIR=<..\spconv_export>
rem    (B) the prebuilt release pkg : SPCONV_LIB_DIR=<pkg>\lib
rem                                    SPCONV_INCLUDE_DIR=<pkg>\include
rem
rem  Optional overrides (set before running):
rem    SPCONV_LIB_DIR      dir containing spconv.lib  (default D:\b\src)
rem    SPCONV_DLL_DIR      dir containing spconv.dll  (auto-detected)
rem    SPCONV_EXPORT_DIR   exported spconv dir (include/ + cumm/include/)
rem    SPCONV_INCLUDE_DIR  merged include tree from the release package
rem    CUDA_TOOLKIT_ROOT   CUDA Toolkit root
rem    BUILD_DIR           CMake build directory
rem    LOG_FILE            combined log output path
rem    VCVARS64            full path to vcvars64.bat
rem ============================================================

set "SCRIPT_DIR=%~dp0"
for %%I in ("%SCRIPT_DIR%..") do set "REPO_ROOT=%%~fI"

if not defined SPCONV_LIB_DIR set "SPCONV_LIB_DIR=D:\b\src"
if not defined SPCONV_EXPORT_DIR set "SPCONV_EXPORT_DIR=%REPO_ROOT%\..\spconv_export"
if not defined CUDA_TOOLKIT_ROOT set "CUDA_TOOLKIT_ROOT=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8"
if not defined BUILD_DIR set "BUILD_DIR=%REPO_ROOT%\build"
if not defined LOG_FILE set "LOG_FILE=%REPO_ROOT%\tests\verify_bare_log.txt"

if not exist "%SPCONV_LIB_DIR%\spconv.lib" (
    echo [ERROR] spconv.lib not found in "%SPCONV_LIB_DIR%". Set SPCONV_LIB_DIR first.
    exit /b 1
)

if defined SPCONV_INCLUDE_DIR (
    if not exist "%SPCONV_INCLUDE_DIR%\spconvlib" (
        echo [ERROR] spconvlib headers not found in "%SPCONV_INCLUDE_DIR%". Set SPCONV_INCLUDE_DIR first.
        exit /b 1
    )
    set "INCLUDE_ARG=-DSPCONV_INCLUDE_DIR="%SPCONV_INCLUDE_DIR%""
) else (
    if not exist "%SPCONV_EXPORT_DIR%\include\spconvlib" (
        echo [ERROR] spconv headers not found in "%SPCONV_EXPORT_DIR%\include". Set SPCONV_EXPORT_DIR first.
        exit /b 1
    )
    set "INCLUDE_ARG=-DSPCONV_EXPORT_DIR="%SPCONV_EXPORT_DIR%""
)

rem --- Locate spconv.dll (flat build dir or release pkg bin/ next to lib/) ---
if not defined SPCONV_DLL_DIR (
    if exist "%SPCONV_LIB_DIR%\spconv.dll" set "SPCONV_DLL_DIR=%SPCONV_LIB_DIR%"
)
if not defined SPCONV_DLL_DIR (
    if exist "%SPCONV_LIB_DIR%\..\bin\spconv.dll" (
        for %%I in ("%SPCONV_LIB_DIR%\..\bin") do set "SPCONV_DLL_DIR=%%~fI"
    )
)
if not defined SPCONV_DLL_DIR (
    echo [ERROR] spconv.dll not found next to spconv.lib or in ..\bin. Set SPCONV_DLL_DIR first.
    exit /b 1
)

rem --- Locate MSVC x64 environment ---
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not defined VCVARS64 (
    set "VCVARS64="
    if exist "%VSWHERE%" (
        "%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath > "%TEMP%\spconv_vswhere_path.txt" 2>nul
        if exist "%TEMP%\spconv_vswhere_path.txt" for /f "usebackq delims=" %%V in ("%TEMP%\spconv_vswhere_path.txt") do (
            if exist "%%~V\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS64=%%~V\VC\Auxiliary\Build\vcvars64.bat"
        )
        if exist "%TEMP%\spconv_vswhere_path.txt" del /q "%TEMP%\spconv_vswhere_path.txt" >nul 2>nul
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

echo [2/4] Configuring CMake (build dir: "%BUILD_DIR%")
if not exist "%BUILD_DIR%" mkdir "%BUILD_DIR%"
cmake -S "%REPO_ROOT%" -B "%BUILD_DIR%" -G "%GEN%" -DCMAKE_BUILD_TYPE=Release ^
    -DBUILD_BARE_TESTS=ON -DBUILD_TRT_PLUGIN=OFF ^
    -DSPCONV_LIB_DIR="%SPCONV_LIB_DIR%" ^
    %INCLUDE_ARG% ^
    -DCUDA_TOOLKIT_ROOT="%CUDA_TOOLKIT_ROOT%"
if errorlevel 1 (
    echo [ERROR] CMake configure failed.
    exit /b 1
)

echo [3/4] Building bare spconv tests
cmake --build "%BUILD_DIR%" --config Release
if errorlevel 1 (
    echo [ERROR] CMake build failed.
    exit /b 1
)

rem --- Make DLLs discoverable at runtime ---
set "PATH=%SPCONV_DLL_DIR%;%CUDA_TOOLKIT_ROOT%\bin;%PATH%"

echo [4/4] Running accuracy tests
> "%LOG_FILE%" echo === spconv-win-cpp-sdk bare verification log ===
>> "%LOG_FILE%" echo SPCONV_LIB_DIR=%SPCONV_LIB_DIR%
>> "%LOG_FILE%" echo SPCONV_DLL_DIR=%SPCONV_DLL_DIR%
>> "%LOG_FILE%" echo CUDA_TOOLKIT_ROOT=%CUDA_TOOLKIT_ROOT%
>> "%LOG_FILE%" echo BUILD_DIR=%BUILD_DIR%
>> "%LOG_FILE%" echo.

set "OVERALL=0"
call :run_one test_subm subm
call :run_one test_spconv_s2 spconv_s2
call :run_one test_bias_relu bias_relu

if "%OVERALL%"=="0" (
    echo.
    echo [ALL PASS] 3/3 bare spconv tests passed.
    >> "%LOG_FILE%" echo.
    >> "%LOG_FILE%" echo [ALL PASS] 3/3 bare spconv tests passed.
    exit /b 0
) else (
    echo.
    echo [FAILED] One or more bare spconv tests failed. See "%LOG_FILE%".
    >> "%LOG_FILE%" echo [FAILED] One or more bare spconv tests failed.
    exit /b 1
)

:run_one
set "TNAME=%~1"
set "CASE=%~2"
set "EXE=%BUILD_DIR%\bin\%TNAME%.exe"
if not exist "%EXE%" (
    echo [ERROR] Missing executable: "%EXE%"
    >> "%LOG_FILE%" echo [ERROR] Missing executable: "%EXE%"
    set "OVERALL=1"
    exit /b 0
)
set "TMP_OUT=%BUILD_DIR%\%TNAME%.out.txt"
"%EXE%" "%REPO_ROOT%\sample_data\%CASE%" > "%TMP_OUT%" 2>&1
set "RC=%ERRORLEVEL%"
type "%TMP_OUT%"
type "%TMP_OUT%" >> "%LOG_FILE%"
echo exit_code=%RC%
>> "%LOG_FILE%" echo exit_code=%RC%
>> "%LOG_FILE%" echo.
if not "%RC%"=="0" set "OVERALL=1"
exit /b 0

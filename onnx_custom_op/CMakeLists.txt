cmake_minimum_required(VERSION 3.20 FATAL_ERROR)
project(ort_spconv_custom_ops VERSION 1.1.0 LANGUAGES CXX CUDA)

# ----------------------------------------------------------------------------
# Build configuration / cache variables
#   -DORT_ROOT=<ONNX Runtime GPU SDK>          (default: env ORT_ROOT or D:/.../onnxruntime-win-x64-gpu-1.18.0)
#   -DSPCONV_BARE_ROOT=<bare spconv package>   (default: ../release_staging/spconv-bare-win64-cuda11.8-sm89)
#   -DSPCONV_CUDA_ARCH=89                      (89 = RTX 40 / sm_89, 86 = RTX 30 / sm_86)
#   -DCUDA_TOOLKIT_ROOT=<CUDA 11.8 root>       (default: env CUDA_PATH or standard path)
# ----------------------------------------------------------------------------
if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(MSVC)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreadedDLL")
endif()

set(ORT_ROOT "" CACHE PATH "ONNX Runtime GPU C++ SDK root (contains include/ and lib/)")
set(SPCONV_BARE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../release_staging/spconv-bare-win64-cuda11.8-sm89"
    CACHE PATH "Bare spconv package root (bin/spconv.dll, lib/spconv.lib, include/)")
set(SPCONV_CUDA_ARCH "89" CACHE STRING "CUDA compute capability without dot (89=RTX 40, 86=RTX 30)")
set(CUDA_TOOLKIT_ROOT "" CACHE PATH "CUDA Toolkit root (optional; auto-detected from CUDA_PATH)")

if(NOT ORT_ROOT AND DEFINED ENV{ORT_ROOT} AND NOT "$ENV{ORT_ROOT}" STREQUAL "")
    set(ORT_ROOT "$ENV{ORT_ROOT}")
endif()
if(NOT ORT_ROOT AND EXISTS "D:/D_Docments/Project_House/onnxruntime-win-x64-gpu-1.18.0/include/onnxruntime_cxx_api.h")
    set(ORT_ROOT "D:/D_Docments/Project_House/onnxruntime-win-x64-gpu-1.18.0")
endif()
if(NOT ORT_ROOT OR NOT EXISTS "${ORT_ROOT}/include/onnxruntime_cxx_api.h" OR NOT EXISTS "${ORT_ROOT}/lib/onnxruntime.lib")
    message(FATAL_ERROR "Valid ONNX Runtime GPU SDK not found. Pass -DORT_ROOT=<onnxruntime-win-x64-gpu-1.18.0>.")
endif()

if(NOT CUDA_TOOLKIT_ROOT AND DEFINED ENV{CUDA_PATH} AND NOT "$ENV{CUDA_PATH}" STREQUAL "")
    set(CUDA_TOOLKIT_ROOT "$ENV{CUDA_PATH}")
endif()
if(NOT CUDA_TOOLKIT_ROOT AND EXISTS "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v11.8/include/cuda_runtime.h")
    set(CUDA_TOOLKIT_ROOT "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v11.8")
endif()
if(NOT CUDA_TOOLKIT_ROOT OR NOT EXISTS "${CUDA_TOOLKIT_ROOT}/include/cuda_runtime.h")
    message(FATAL_ERROR "CUDA Toolkit 11.8 not found. Pass -DCUDA_TOOLKIT_ROOT=<CUDA dir>.")
endif()
set(CUDA_INCLUDE_DIR "${CUDA_TOOLKIT_ROOT}/include")
set(CUDA_LIB_DIR "${CUDA_TOOLKIT_ROOT}/lib/x64")

if(NOT EXISTS "${SPCONV_BARE_ROOT}/include/spconvlib" OR NOT EXISTS "${SPCONV_BARE_ROOT}/lib/spconv.lib")
    message(FATAL_ERROR "Bare spconv package not found at ${SPCONV_BARE_ROOT}. Pass -DSPCONV_BARE_ROOT=<pkg dir>.")
endif()

set(CMAKE_CUDA_ARCHITECTURES "${SPCONV_CUDA_ARCH}")
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

message(STATUS "ORT_ROOT          : ${ORT_ROOT}")
message(STATUS "SPCONV_BARE_ROOT  : ${SPCONV_BARE_ROOT}")
message(STATUS "CUDA_TOOLKIT_ROOT : ${CUDA_TOOLKIT_ROOT}")
message(STATUS "SPCONV_CUDA_ARCH  : sm_${SPCONV_CUDA_ARCH}")

# ----------------------------------------------------------------------------
# ort_spconv_ops.dll: ORT custom op plugin DLL (does NOT link onnxruntime.lib;
# uses ORT_API_MANUAL_INIT + Ort::InitApi in RegisterCustomOps).
# ----------------------------------------------------------------------------
add_library(ort_spconv_ops SHARED
    src/ort_spconv_ops.cpp
    src/sparse_to_dense.cu)

target_include_directories(ort_spconv_ops PRIVATE
    "${ORT_ROOT}/include"
    "${SPCONV_BARE_ROOT}/include"
    "${CUDA_INCLUDE_DIR}")

target_compile_definitions(ort_spconv_ops PRIVATE
    TV_ENABLE_HARDWARE_ACC
    NOMINMAX
    _CRT_SECURE_NO_WARNINGS)

if(MSVC)
    target_compile_definitions(ort_spconv_ops PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH>)
    target_compile_options(ort_spconv_ops PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/utf-8 /O2 /EHsc /MD /bigobj /wd4244 /wd4505>
        $<$<COMPILE_LANGUAGE:CUDA>:-allow-unsupported-compiler
            -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH
            -Xcompiler=/bigobj,/utf-8,/O2,/wd4005>)
endif()

target_link_libraries(ort_spconv_ops PRIVATE
    "${SPCONV_BARE_ROOT}/lib/spconv.lib"
    "${CUDA_LIB_DIR}/cudart.lib")

# ----------------------------------------------------------------------------
# test_ort_cpp.exe: pure C++ ONNX Runtime CUDA EP verification executable
# ----------------------------------------------------------------------------
add_executable(test_ort_cpp tests/test_ort_cpp.cpp)
target_include_directories(test_ort_cpp PRIVATE "${ORT_ROOT}/include")
target_compile_definitions(test_ort_cpp PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
if(MSVC)
    target_compile_options(test_ort_cpp PRIVATE /utf-8 /O2 /EHsc /MD /wd4244 /wd4005)
endif()
target_link_libraries(test_ort_cpp PRIVATE "${ORT_ROOT}/lib/onnxruntime.lib")
add_dependencies(test_ort_cpp ort_spconv_ops)

# Runtime DLLs next to the test executable:
#   * onnxruntime.dll MUST be in the app directory because Windows 11 ships an
#     older onnxruntime.dll in System32 (1.17.1) which would otherwise win the
#     DLL search order.
#   * providers_cuda/shared + spconv.dll are copied as well for standalone runs.
if(EXISTS "${ORT_ROOT}/lib/onnxruntime.dll")
    add_custom_command(TARGET test_ort_cpp POST_BUILD
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                "${ORT_ROOT}/lib/onnxruntime.dll" "$<TARGET_FILE_DIR:test_ort_cpp>")
endif()
if(EXISTS "${ORT_ROOT}/lib/onnxruntime_providers_shared.dll")
    add_custom_command(TARGET test_ort_cpp POST_BUILD
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                "${ORT_ROOT}/lib/onnxruntime_providers_shared.dll" "$<TARGET_FILE_DIR:test_ort_cpp>")
endif()
if(EXISTS "${ORT_ROOT}/lib/onnxruntime_providers_cuda.dll")
    add_custom_command(TARGET test_ort_cpp POST_BUILD
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                "${ORT_ROOT}/lib/onnxruntime_providers_cuda.dll" "$<TARGET_FILE_DIR:test_ort_cpp>")
endif()
if(EXISTS "${SPCONV_BARE_ROOT}/bin/spconv.dll")
    add_custom_command(TARGET test_ort_cpp POST_BUILD
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                "${SPCONV_BARE_ROOT}/bin/spconv.dll" "$<TARGET_FILE_DIR:test_ort_cpp>")
endif()

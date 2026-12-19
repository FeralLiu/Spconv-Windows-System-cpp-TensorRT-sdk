cmake_minimum_required(VERSION 3.20 FATAL_ERROR)
project(spconv_win_cpp_sdk VERSION 1.0.0 LANGUAGES CXX)

# ----------------------------------------------------------------------------
# Build configuration
# ----------------------------------------------------------------------------
if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MSVC)
    # spconv.dll is built with the release CRT (/MD); keep the tests consistent.
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreadedDLL")
endif()

option(BUILD_BARE_TESTS "Build the bare spconv.dll C++ accuracy tests" ON)
option(BUILD_TRT_PLUGIN "Build the TensorRT plugin skeleton (v1.1, requires TENSORRT_ROOT)" OFF)

set(SPCONV_LIB_DIR "" CACHE PATH "Directory containing spconv.lib and spconv.dll")
set(SPCONV_INCLUDE_DIR "" CACHE PATH "Directory containing spconvlib/ and tensorview/ headers (release include/)")
set(SPCONV_EXPORT_DIR "" CACHE PATH "Exported spconv source dir containing include/ and cumm/include/")
set(CUDA_TOOLKIT_ROOT "" CACHE PATH "CUDA Toolkit root (optional; auto-detected from CUDA_PATH)")
set(TENSORRT_ROOT "" CACHE PATH "TensorRT root directory (only used when BUILD_TRT_PLUGIN=ON)")

# ----------------------------------------------------------------------------
# Resolve include directories
#   Either a merged header tree (SPCONV_INCLUDE_DIR, e.g. release_staging/.../include)
#   or the exported source tree (SPCONV_EXPORT_DIR with include/ + cumm/include/).
# ----------------------------------------------------------------------------
if(NOT SPCONV_INCLUDE_DIR)
    if(NOT SPCONV_EXPORT_DIR AND DEFINED ENV{SPCONV_EXPORT_DIR} AND NOT "$ENV{SPCONV_EXPORT_DIR}" STREQUAL "")
        set(SPCONV_EXPORT_DIR "$ENV{SPCONV_EXPORT_DIR}")
    endif()
    if(NOT SPCONV_EXPORT_DIR AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../spconv_export/include/spconvlib")
        get_filename_component(SPCONV_EXPORT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../spconv_export" ABSOLUTE)
    endif()
    if(SPCONV_EXPORT_DIR)
        set(SPCONV_RESOLVED_INCLUDES
            "${SPCONV_EXPORT_DIR}/include"
            "${SPCONV_EXPORT_DIR}/cumm/include")
    endif()
else()
    set(SPCONV_RESOLVED_INCLUDES "${SPCONV_INCLUDE_DIR}")
endif()

# ----------------------------------------------------------------------------
# Resolve spconv.lib / cudart.lib / CUDA headers
# ----------------------------------------------------------------------------
if(NOT SPCONV_LIB_DIR AND DEFINED ENV{SPCONV_LIB_DIR} AND NOT "$ENV{SPCONV_LIB_DIR}" STREQUAL "")
    set(SPCONV_LIB_DIR "$ENV{SPCONV_LIB_DIR}")
endif()

if(NOT CUDA_TOOLKIT_ROOT AND DEFINED ENV{CUDA_PATH} AND NOT "$ENV{CUDA_PATH}" STREQUAL "")
    set(CUDA_TOOLKIT_ROOT "$ENV{CUDA_PATH}")
endif()

find_path(CUDA_INCLUDE_DIR cuda_runtime.h
    HINTS "${CUDA_TOOLKIT_ROOT}/include"
          "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v11.8/include")
find_library(CUDART_LIBRARY NAMES cudart
    HINTS "${CUDA_TOOLKIT_ROOT}/lib/x64"
          "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v11.8/lib/x64")

# ----------------------------------------------------------------------------
# Bare spconv.dll C++ verification tests
# ----------------------------------------------------------------------------
if(BUILD_BARE_TESTS)
    if(NOT SPCONV_RESOLVED_INCLUDES)
        message(FATAL_ERROR
            "spconv headers not found. Pass -DSPCONV_INCLUDE_DIR=<dir> or "
            "-DSPCONV_EXPORT_DIR=<exported spconv dir>.")
    endif()
    find_library(SPCONV_LIBRARY NAMES spconv
        HINTS "${SPCONV_LIB_DIR}"
        NO_DEFAULT_PATH)
    if(NOT SPCONV_LIBRARY)
        message(FATAL_ERROR
            "spconv.lib not found. Pass -DSPCONV_LIB_DIR=<dir containing spconv.lib/spconv.dll>.")
    endif()
    if(NOT CUDA_INCLUDE_DIR OR NOT CUDART_LIBRARY)
        message(FATAL_ERROR
            "CUDA Toolkit not found. Pass -DCUDA_TOOLKIT_ROOT=<CUDA dir> "
            "or set the CUDA_PATH environment variable.")
    endif()
    if(NOT MSVC)
        message(FATAL_ERROR "The bare spconv.dll tests require MSVC (Windows only).")
    endif()

    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

    function(add_bare_test target source)
        add_executable(${target} ${source})
        target_include_directories(${target} PRIVATE
            ${SPCONV_RESOLVED_INCLUDES}
            ${CUDA_INCLUDE_DIR})
        target_compile_definitions(${target} PRIVATE
            TV_ENABLE_HARDWARE_ACC
            NOMINMAX
            _CRT_SECURE_NO_WARNINGS)
        target_compile_options(${target} PRIVATE
            /utf-8 /O2 /EHsc /MD /bigobj
            # tensorview headers trigger C4244 heavily under MSVC 19.44; keep
            # output clean without hiding warnings from the test sources.
            /wd4244)
        target_link_libraries(${target} PRIVATE
            ${SPCONV_LIBRARY}
            ${CUDART_LIBRARY})
    endfunction()

    add_bare_test(test_subm       tests/test_subm.cpp)
    add_bare_test(test_spconv_s2  tests/test_spconv_s2.cpp)
    add_bare_test(test_bias_relu  tests/test_bias_relu.cpp)

    message(STATUS "spconv.lib      : ${SPCONV_LIBRARY}")
    message(STATUS "spconv includes : ${SPCONV_RESOLVED_INCLUDES}")
    message(STATUS "CUDA include    : ${CUDA_INCLUDE_DIR}")
    message(STATUS "cudart.lib      : ${CUDART_LIBRARY}")
endif()

# ----------------------------------------------------------------------------
# TensorRT plugin skeleton (v1.1, placeholder only)
# ----------------------------------------------------------------------------
if(BUILD_TRT_PLUGIN)
    add_subdirectory(trt_plugin)
endif()

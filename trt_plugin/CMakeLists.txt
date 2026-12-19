# TensorRT plugin skeleton (v1.1 placeholder).
# Nothing is compiled until a prebuilt TensorRT SDK is supplied via
# -DTENSORRT_ROOT=<dir> and BUILD_TRT_PLUGIN=ON. See trt_plugin/README.md.

if(NOT TENSORRT_ROOT OR NOT EXISTS "${TENSORRT_ROOT}")
    message(FATAL_ERROR
        "BUILD_TRT_PLUGIN=ON requires -DTENSORRT_ROOT=<TensorRT directory>.")
endif()

message(STATUS "trt_plugin: TensorRT skeleton selected, TENSORRT_ROOT=${TENSORRT_ROOT}")
message(WARNING "trt_plugin: v1.1 plugin sources are not implemented yet; no target was built.")

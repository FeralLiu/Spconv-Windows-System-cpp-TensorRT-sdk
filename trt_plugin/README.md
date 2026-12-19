# TensorRT Plugin Skeleton (v1.1 — planned)

This folder is a **placeholder** for the future `spconv_trt_plugin.dll`. Nothing is
built in v1.0; `-DBUILD_TRT_PLUGIN=ON` only checks `TENSORRT_ROOT` and emits a
warning until the v1.1 sources land.

## Planned architecture (v1.1)

```
ONNX graph:  features, indices  ──►  spconv::SparseConvolution (custom op)
                                          │
                spconv_trt_plugin.dll  ──┼──►  spconv.dll (bare, Native algo)
                                          ▼
                                  out_features, out_indices
```

1. **Plugin API**
   - Primary target: TensorRT 10.x `IPluginV3` (with `IPluginV3OneBuild` +
     `IPluginV3OneRuntime`).
   - Optional compatibility layer for TensorRT 8.x `IPluginV2DynamicExt`
     (same `enqueue`-style body).
   - Creator registered as `SparseConvolution` so `nvonnxparser` / `trtexec`
     can parse the custom ONNX node emitted by the placeholder exporter in
     `python/export_onnx_placeholder.py`.
2. **Attributes / inputs**
   - Attributes: `in_channels`, `out_channels`, `ksize`, `stride`, `padding`,
     `dilation`, `output_padding`, `subm`, `transposed`, `bias`, `act_type`.
   - Dynamic inputs: `features [N, C_in]` (FP32), `indices [N, 4]` (INT32),
     `weight [C_out, K, K, K, C_in]` (KRSC, FP32), optional `bias [C_out]`.
   - Outputs: `out_features [N_out, C_out]`, `out_indices [N_out, 4]`
     (N_out is dynamic; plugin reports `-1` from `getOutputDimensions` and
     validates at enqueue time).
3. **Workspace & memory strategy (no `cudaMalloc` inside enqueue)**
   - The `StaticAllocator` for each `enqueue()` call is backed by slices of
     the TensorRT workspace returned by `getWorkspaceSize()`:
     - SubM path: `Features`, `Filters`, `OutFeatures`, `PairFwd`,
       `IndiceNumPerLoc`, `HashKOrKV`, `InpBuffer`, `OutBuffer`, `ThrustTemp`.
     - Strided path additionally: `IndicesPairsUniq`, `IndicesPairsUniqBackup`,
       `OutIndices`, and capacity-sized `HashKOrKV`.
   - **`ThrustTemp` must be reserved in the workspace as well.** Note that
     `StaticAllocator::empty("ThrustTemp", ...)` is special-cased inside
     `spconv.dll` and calls `tv::empty` directly, so the TRT plugin must either:
     (a) size a conservative arena for thrust sort/unique scratch, or
     (b) intercept/pre-allocate using `ExternalAllocatorGuard` hooks so no
     runtime allocation happens during inference.
   - Pre-compute and cache indice pairs per `(N, spatial_shape)` signature when
     the sensor point pattern is stable, and use CUDA graphs / persistent
     streams if needed.
4. **Planned files**
   ```
   trt_plugin/
     include/spconv_trt_plugin/SparseConvolutionPlugin.h
     src/SparseConvolutionPlugin.cpp     # IPluginV3 / IPluginV3OneBuild / Runtime
     src/PluginCreator.cpp               # REGISTER_TENSORRT_PLUGIN
     src/WorkspaceAllocator.cpp          # StaticAllocator backed by TRT workspace
     CMakeLists.txt                      # links nvinfer + spconv.lib
   ```
5. **Build (once provided `TENSORRT_ROOT`)**
   ```cmd
   cmake -S . -B build_trt -G Ninja -DCMAKE_BUILD_TYPE=Release ^
         -DBUILD_BARE_TESTS=OFF -DBUILD_TRT_PLUGIN=ON ^
         -DTENSORRT_ROOT="C:/TensorRT-10.x.x.x" ^
         -DSPCONV_LIB_DIR="D:/b/src"
   cmake --build build_trt
   ```
   Then load with `trtexec --plugins=spconv_trt_plugin.dll --onnx=model.onnx
   --saveEngine=model.engine`.

> Status: **not implemented** in v1.0. No TensorRT SDK is downloaded or compiled
> by this repository.

<a href="README.md">English</a> | <a href="README_zh.md">简体中文</a>

# spconv ONNX Runtime 自定义算子（v1.1-ort）

基于预编译裸 `spconv.dll`（spconv 2.3.8，Native `algo = 0`，无需重编）实现：
ONNX 导出 + ONNX Runtime (ORT) C++ Custom Op 插件库 `ort_spconv_ops.dll` +
纯 C++ 推理验证 Demo，面向 CenterPoint / BEVFusion `SparseEncoder` 常用 3D
稀疏卷积算子。

> 当前范围：`SubMConv3d`、`SparseConv3d`（步长下采样）、`SparseToDense`。
> 点云体素化（Voxelization）仍作为 C++ 预处理输入（`features` + `indices`），
> 暂不放进 ONNX 图；`SubMConv3d` 暂未实现跨层 `indice_key` 缓存复用，先保证正确性。

## 目录结构

```text
onnx_custom_op/
├── CMakeLists.txt                 构建 ort_spconv_ops.dll + test_ort_cpp.exe
├── README.md / README_zh.md
├── python/
│   └── export_onnx_spconv.py      torch.library 自定义算子 + ONNX symbolic 导出
├── models/                        导出的 .onnx 模型 + models_summary.json
│   ├── subm.onnx                  spconv_custom::SubMConv3d
│   ├── spconv_s2.onnx             spconv_custom::SparseConv3d (stride=2)
│   ├── bias_relu.onnx             spconv_custom::SubMConv3d + bias + ReLU
│   ├── spconv_311.onnx            spconv_custom::SparseConv3d k=(3,1,1) s=(2,1,1) p=(1,0,0)
│   ├── sparse_to_dense.onnx       spconv_custom::SparseToDense
│   └── mini_chain.onnx            SubM -> SparseConv(s=2) -> SubM(+bias+ReLU) -> SparseToDense
├── src/
│   ├── ort_spconv_ops.cpp         Ort::CustomOpBase 注册 + spconv 调用
│   ├── sparse_to_dense.cu         CUDA scatter kernel（零初始化 + 越界检查）
│   └── sparse_to_dense.h
├── test_data/                     参考数据（SparseToDense、迷你串联图、N=128 动态 N、spconv_311/）
└── tests/
    ├── test_ort_cpp.cpp           纯 C++ ORT CUDA EP 验证程序
    ├── run_verify_ort.bat         一键编译并运行（日志 -> verify_ort_log.txt）
    └── verify_ort_log.txt         实测完整日志
```

## 已验证环境（RTX 40 / sm_89）

| 组件 | 版本 / 路径 |
| :--- | :--- |
| 系统 / GPU | Windows 11 x64，NVIDIA GeForce RTX 4060（`sm_89`） |
| MSVC / CMake / Ninja | MSVC 19.44.35230，CMake 3.31.6，Ninja 1.12.1 |
| CUDA Toolkit | 11.8（v11.8.89），`C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8` |
| ONNX Runtime GPU SDK | 1.18.0，`D:\D_Docments\Project_House\onnxruntime-win-x64-gpu-1.18.0` |
| cuDNN | 8.9.2 for CUDA 11，`D:\D_Docments\Project_House\cudnn-windows-x86_64-8.9.2.26_cuda11-archive` |
| 裸 spconv 包 | `release_staging/spconv-bare-win64-cuda11.8-sm89`（`spconv.dll` + `spconv.lib` + 139 头文件） |
| Python 导出环境 | conda `spconv_test`：PyTorch 2.7.1+cu118、spconv 2.3.8、onnx 1.23.2 |

> ORT 必须使用 **GPU 版** `onnxruntime-win-x64-gpu-1.18.0`（包含
> `onnxruntime_providers_cuda.dll`）；CPU 版 `onnxruntime-win-x64-1.18.0`
> 无法运行 CUDA EP 自定义算子。

## 自定义算子协议

自定义域 `spconv_custom`，opset version 1：

```text
SubMConv3d(features, indices, weight, [bias])   -> (out_features, out_indices)
SparseConv3d(features, indices, weight, [bias]) -> (out_features, out_indices)
SparseToDense(features, indices)                -> dense
```

| 张量 | 布局 |
| :--- | :--- |
| `features` | float32 `[N, C_in]` |
| `indices` | int32 `[N, 4]` —— `(batch, z, y, x)` |
| `weight` | float32 `[C_out, kD, kH, kW, C_in]` —— **KRSC** 布局 |
| `bias`（可选） | float32 `[C_out]` |
| `out_features` | float32 `[N_out, C_out]`（`N_out` 动态） |
| `out_indices` | int32 `[N_out, 4]` |
| `dense` | float32 `[B, C, D, H, W]` |

属性：

| 属性 | 类型 | 说明 |
| :--- | :--- | :--- |
| `spatial_shape` | int64[3] | 输入空间形状 `[D, H, W]` |
| `kernel_size` | int64[3] | 卷积核大小（已验证 `[K,K,K]` 及非对称 `[3,1,1]`） |
| `stride` | int64[3] | 步长（SubM `[1,1,1]`，下采样测试 `[2,2,2]`、`[2,1,1]`） |
| `padding` | int64[3] | Padding（已验证 `[1,1,1]` 及非对称 `[1,0,0]`） |
| `dilation` | int64[3] | Dilation |
| `algo` | int64 | 必须为 `0`（Native，裸 DLL 仅支持 Native） |
| `has_bias` | int64 | `1` 表示第 4 个可选输入 `bias` 存在 |
| `activation` | string | `"None"`、`"ReLU"`、`"Sigmoid"`、`"LeakyReLU"` |
| `batch_size` | int64 | 仅 `SparseToDense` 使用，默认 `1` |

说明：

- **动态体素数量 `N`**：所有导出模型均通过 `dynamic_axes` 将输入第 0 维标为
  `num_voxels`，卷积输出第 0 维标为 `num_out_voxels`。同一个 `mini_chain.onnx`
  可分别以 N=64 与 N=128 推理；插件在运行时读取 `N`、kernel_size、stride、
  padding、dilation 与 `num_act_out`，源码中没有写死的 `3x3x3`、`KV=27`
  或固定体素数。
- **非对称跨尺度卷积**：`spconv_311.onnx` 验证
  `kernel_size=(3,1,1), stride=(2,1,1), padding=(1,0,0)`（CenterPoint/BEVFusion
  `conv_out` 常见配置）。
- `out_features` / `out_indices` 输出尺寸依赖数据（strided 卷积的 `N_out`
  在 `Compute` 内调用 `get_indice_pairs` 后才知道）；ONNX 图中输出维度保持
  符号维，kernel 在运行时通过 `KernelContext::GetOutput` 分配精确形状。
- `SparseToDense` 在流上先将 dense 张量清零，再执行 CUDA scatter kernel，
  并对越界坐标做检查跳过。
- `SubMConv3d` 的 `out_indices` 等于输入 `indices`；strided `SparseConv3d`
  返回新生成的输出坐标。

## 编译与运行

### 1.（可选）重新导出 ONNX 模型与参考数据

```cmd
conda run -n spconv_test python onnx_custom_op\python\export_onnx_spconv.py
```

生成 5 个 `.onnx` 到 `onnx_custom_op/models/`，参考数据到
`onnx_custom_op/test_data/`。脚本显式指定 `algo=ConvAlgo.Native`，bias+ReLU
层通过 `SparseConvolution(..., subm=True, bias=True, algo=ConvAlgo.Native,
act_type=tv.gemm.Activation.ReLU)` 构造。

### 2. 一键编译 + 验证（CMD）

```cmd
onnx_custom_op\tests\run_verify_ort.bat
```

批处理会：

1. 加载 VS 2022 x64 环境（`vcvars64.bat`）
2. 用 CMake + Ninja 配置 `ort_spconv_ops.dll` 与 `test_ort_cpp.exe`
3. 使用 MSVC x64 + CUDA 11.8 编译，并把运行时 DLL 复制到测试 exe 同目录
4. 设置 `PATH`（spconv.dll、ORT lib、cuDNN 8 bin、CUDA 11.8 bin）并运行
   5 个测试，完整日志写入 `onnx_custom_op\tests\verify_ort_log.txt`

可覆盖的环境变量：`ORT_ROOT`、`CUDNN_ROOT`、`CUDA_TOOLKIT_ROOT`、
`SPCONV_BARE_ROOT`、`SPCONV_CUDA_ARCH`、`VCVARS64`、`BUILD_DIR`、`LOG_FILE`。

### 编译产物

```text
onnx_custom_op/build/bin/
├── ort_spconv_ops.dll               自定义算子插件 DLL
├── test_ort_cpp.exe                 纯 C++ 验证可执行文件
├── onnxruntime.dll                  从 ORT 1.18 GPU lib 复制（必须放 exe 旁）
├── onnxruntime_providers_shared.dll
├── onnxruntime_providers_cuda.dll
└── spconv.dll                       从裸 spconv 包复制
```

## RTX 30（sm_86）机器流程

同一份源码和流程，无需改代码，仅切换 sm_86 裸包与 CUDA 架构：

```cmd
set "SPCONV_BARE_ROOT=<repo>\release_staging\spconv-bare-win64-cuda11.8-sm86"
set "SPCONV_CUDA_ARCH=86"
onnx_custom_op\tests\run_verify_ort.bat
```

- 从 GitHub Release 获取 `spconv-bare-win64-cuda11.8-sm86`（或用
  `build_spconv_dll.sh --arch 86` 编译）并放到 `release_staging/` 下。
- `SPCONV_CUDA_ARCH=86` 会用 `sm_86` 编译 `sparse_to_dense.cu` 并链接 sm_86
  包的 `spconv.lib`；ORT / cuDNN / CUDA 运行时依赖与 40 系完全相同
  （CUDA 11.8 + cuDNN 8 + ORT GPU 1.18.0）。

## 验证结果（本次实测）

| 测试 | 模型 | 输出形状 | `max_abs_diff` | `mean_abs_diff` | 索引一致性 | 结果 |
| :--- | :--- | :--- | ---: | ---: | :--- | :---: |
| `test_subm` | `subm.onnx` | `[64,8]`，`[64,4]` | `0` | `0` | 0 / 256 不一致 | **PASS** |
| `test_spconv_s2` | `spconv_s2.onnx` | `[92,8]`，`[92,4]` | `0` | `0` | 0 / 368 不一致 | **PASS** |
| `test_bias_relu` | `bias_relu.onnx` | `[64,8]`，`[64,4]` | `0` | `0` | 0 / 256 不一致 | **PASS** |
| `test_spconv_311` | `spconv_311.onnx`（k=3,1,1 s=2,1,1 p=1,0,0） | `[84,8]`，`[84,4]` | `0` | `0` | 0 / 336 不一致 | **PASS** |
| `test_sparse_to_dense` | `sparse_to_dense.onnx` | `[1,8,10,10,10]` | `0` | `0` | — | **PASS** |
| `test_mini_chain` | `mini_chain.onnx`（N=64） | `[1,8,5,5,5]` | `0` | `0` | — | **PASS** |
| `test_dynamic_n` | `mini_chain.onnx`（N=128，dynamic_axes） | `[1,8,5,5,5]` | `0` | `0` | — | **PASS** |

汇总：**7/7 PASS**。完整日志：[tests/verify_ort_log.txt](tests/verify_ort_log.txt)。
所有浮点断言阈值为 `< 1e-4f`，本次实测全部逐比特一致。

## 实现要点 / 踩坑记录

- **System32 `onnxruntime.dll` 抢占**：Windows 11 的 `C:\Windows\System32`
  自带旧版 `onnxruntime.dll`（1.17.1）；DLL 搜索顺序中 System32 优先于
  `PATH`，所以批处理/CMake 会把 ORT 1.18 DLL 复制到测试 exe 同目录。自研
  程序部署时也需要把 `onnxruntime.dll`、`onnxruntime_providers_cuda.dll`、
  `onnxruntime_providers_shared.dll` 放到 `.exe` 旁边（或显式路径加载）。
- **自定义算子 DLL 不链接 `onnxruntime.lib`**：编译时定义
  `ORT_API_MANUAL_INIT`，在 `RegisterCustomOps` 内调用
  `Ort::InitApi(api_base->GetApi(...))`。
- **CUDA 流处理**：spconv 2.3.8 的 `SubMConv3d` 中心偏移 GEMM
  （`indice_conv_init_gemm`）固定使用默认流（基类默认 `stream_int = 0`）。
  为避免跨流竞争，`get_indice_pairs` 在 ORT 计算流
  （`ctx.GetGPUComputeStream()`）上执行并同步，随后 `indice_conv` 在流 0
  上执行，并在返回前做 host 同步；`SparseToDense` 直接在 ORT 计算流上
  launch。当前优先保证正确性，后续可优化掉流 0 的同步。
- **Workspace**：沿用 `../docs/api_notes.md` 的 `StaticAllocator` 键名表
  （SubM 与 strided 两套）；每次 `Compute` 用 `tv::empty(..., 0)` +
  `cudaMemsetAsync` 分配/初始化 workspace（纯 MSVC 编译单元中不使用
  `tv::zeros/full`）。
- **运行时依赖**（不随本目录分发）：ORT GPU 1.18.0（`onnxruntime.dll`、
  `onnxruntime_providers_cuda.dll`、`onnxruntime_providers_shared.dll`）、
  cuDNN 8.x（`cudnn64_8.dll`、`cudnn_ops_infer64_8.dll`、
  `cudnn_cnn_infer64_8.dll` 等）、CUDA 11.8 运行时 DLL
  （`cudart64_110.dll`、`cublas64_11.dll`、`cublasLt64_11.dll`、
  `cufft64_10.dll`、`curand64_10.dll`）、`spconv.dll`、VC++ 2015–2022 x64
  Redistributable，以及 `ort_spconv_ops.dll`。
- **暂未实现**：体素化 ONNX 算子；跨层 `indice_key` 索引对缓存复用
  （性能优化）；多 batch（`batch_size > 1`）的卷积输入。

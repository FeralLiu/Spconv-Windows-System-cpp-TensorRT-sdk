<a href="README.md">English</a> | <a href="README_zh.md">简体中文</a>

# spconv-win-cpp-sdk

Windows x64 **纯 C++/CUDA `spconv.dll`**（spconv 2.3.8，CUDA 11.8，RTX 40 系列
`sm_89`），运行时无需 Python。提供 CenterPoint 等 3D 检测网络所需的基础稀疏
卷积算子：`SubMConv3d`、带步长的 `SparseConv3d`、以及 `bias + ReLU`。

**现已支持 ONNX（`v1.1-ort`）**：`onnx_custom_op/` 提供 ONNX 导出脚本、
ONNX Runtime C++ 自定义算子插件 `ort_spconv_ops.dll`（自定义域
`spconv_custom`）以及纯 C++ 推理验证 Demo（ORT GPU 1.18.0）。

## Release 资产

| 资产 | 说明 |
| :--- | :--- |
| `spconv-bare-win64-cuda11.8-sm89.zip` | **预编译包（RTX 40 / sm_89）**：`bin/spconv.dll`、`lib/spconv.lib`、最小 `include/`（139 个头文件），可直接使用。 |
| `spconv-bare-win64-cuda11.8-sm86.zip` | **预编译包（RTX 30 / sm_86）**：结构相同，使用 `--arch 86` 编译。 |
| `onnx-ort-spconv-win64-cuda11.8-sm89.zip` | **ONNX Runtime 自定义算子插件（RTX 40 / sm_89）**：`bin/ort_spconv_ops.dll`、`bin/test_ort_cpp.exe`、示例 ONNX 模型、参考数据与自检说明。依赖 ONNX Runtime GPU 1.18.0 + cuDNN 8.x + CUDA 11.8 + 裸 `spconv.dll`（sm_89）。 |
| `spconv_win11_pack.zip` | **源码包**：在 Ubuntu 中导出的 spconv 2.3.8 C++/CUDA 源码，配合 `build_spconv_dll.sh` 可从零重新编译 `spconv.dll`。 |

> RTX 30 / `sm_86` 可按同样流程使用 `SPCONV_CUDA_ARCH=86` 与 sm86 裸包编译
> ONNX 插件，并上传为 `onnx-ort-spconv-win64-cuda11.8-sm86.zip`。

> `spconv_win11_pack.zip` 已与预编译包一起上传到 GitHub Release。

预编译 `spconv.dll` 由**完整**的 spconv 2.3.8 导出源码树编译而成：全部 777 个
生成的目标库（object libraries）均已链接进 DLL，并开启
`CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS` 导出所有符号，因此源码中编译的全部函数
（不限于测试覆盖的 3 个算子）都可用。预编译包目标架构为 **RTX 40 系列
（`sm_89`）** 与 **RTX 30 系列（`sm_86`）**。

## 方式 A — 直接使用预编译 DLL

环境要求：Windows 11 x64、RTX 40 显卡（`sm_89`）、VS 2022 Build Tools
（MSVC x64）、CUDA Toolkit 11.8（编译时需要头文件与 `cudart.lib`）。

1. 解压 `spconv-bare-win64-cuda11.8-sm89.zip`。
2. 在自己的项目中添加其 `include\` 目录，并链接 `lib\spconv.lib` +
   `cudart.lib`，例如（x64 Native Tools Command Prompt）：

```cmd
cl /DTV_ENABLE_HARDWARE_ACC /utf-8 /DNOMINMAX /std:c++17 /MD /EHsc /O2 ^
  /I"D:\spconv\spconv-bare-win64-cuda11.8-sm89\include" ^
  /I"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\include" ^
  my_app.cpp ^
  /link "D:\spconv\spconv-bare-win64-cuda11.8-sm89\lib\spconv.lib" ^
  "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\lib\x64\cudart.lib" ^
  /OUT:my_app.exe
```

运行时 DLL 不随包提供：分发时需将 `spconv.dll` 与 CUDA 11.8 `bin\` 下的
`cudart64_110.dll`、`cublasLt64_11.dll` 放在一起，并安装 VC++ 2015–2022 x64
运行库。详见 [docs/api_notes.md](docs/api_notes.md)。

### 可选自检：`tests\run_verify_bare.bat`

该脚本是**可选的**，仅用于检查本机编译/运行环境是否齐全，以及验证 DLL 与
PyTorch 参考结果在 3 个算子上的精度；日常使用 DLL 不需要运行它。

```cmd
set "SPCONV_LIB_DIR=D:\spconv\spconv-bare-win64-cuda11.8-sm89\lib"
set "SPCONV_INCLUDE_DIR=D:\spconv\spconv-bare-win64-cuda11.8-sm89\include"
set "CUDA_TOOLKIT_ROOT=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8"
tests\run_verify_bare.bat
```

预期输出：`[ALL PASS] 3/3 bare spconv tests passed.`

它具体做的事：

1. 自动定位并加载 VS 2022 x64 环境（`vcvars64.bat`）
2. 使用 `SPCONV_LIB_DIR`、`SPCONV_INCLUDE_DIR`、`CUDA_TOOLKIT_ROOT`
   在 `build\` 中配置 CMake + Ninja
3. 编译 `tests\` 下的 3 个 C++ 测试（`test_subm.cpp`、`test_spconv_s2.cpp`、
   `test_bias_relu.cpp`），链接 `spconv.lib` + `cudart.lib`
4. 将 `spconv.dll` 所在目录和 CUDA 11.8 `bin\` 加入 `PATH`
5. 依次运行 3 个测试，把完整日志写入 `tests\verify_bare_log.txt`，仅当全部
   打印 `[PASS]` 时返回退出码 `0`

## 方式 B — 从源码包一键编译（`.sh`）

仓库根目录提供 [build_spconv_dll.sh](build_spconv_dll.sh)，请在 Windows 的
**Git Bash** 中运行。

环境要求：Git Bash、Python 3、VS 2022 Build Tools（MSVC x64 + CMake +
Ninja）、CUDA Toolkit 11.8。

运行前请检查 `build_spconv_dll.sh` 顶部的 **USER CONFIG** 区，按自己机器
修改路径：`PYTHON_PATH`、`VCVARS64_PATH`、`CUDA_ROOT_PATH`，以及可选的
`JOBS`（留空 = 使用全部逻辑 CPU）。

1. 从 GitHub Release 下载 `spconv_win11_pack.zip` 放到仓库根目录。
2. 在 Git Bash 中执行：

```bash
chmod +x build_spconv_dll.sh
./build_spconv_dll.sh
```

脚本会自动：

1. 将 `spconv_win11_pack.zip` 解压到 `../spconv_pack_src`
2. 应用 `core/patches/` 中的补丁（缩短 CMake 目标名、重写顶层
   `CMakeLists.txt`、替换生成的 CUDA `-gencode` 架构、补充 MSVC 所需的
   `<numeric>`）
3. 用 CMake + Ninja 配置并编译 `spconv.dll`（MSVC x64 + CUDA 11.8）
4. 将产物复制到：
   - `../spconv_pack_src/out/spconv.dll`
   - `../spconv_pack_src/out/spconv.lib`

常用参数：

```bash
./build_spconv_dll.sh --arch 89         # 默认：RTX 40 系列（sm_89）
./build_spconv_dll.sh --arch 86         # RTX 30 系列（sm_86）
./build_spconv_dll.sh --pack /d/path/spconv_win11_pack.zip
./build_spconv_dll.sh --jobs 8          # 限制并行编译任务数
./build_spconv_dll.sh --clean           # 删除旧目录后重新解压编译
./build_spconv_dll.sh --verify          # 可选：编译完成后自动运行 3 个精度测试
./build_spconv_dll.sh --configure-only  # 仅解压、打补丁并配置 CMake
```

GPU 架构说明：预编译 DLL 和源码默认编译架构均为 **`sm_89`（RTX 40 系列）**。
`--arch <N>` 会同时修改顶层 `CMakeLists.txt` 中的 `CMAKE_CUDA_ARCHITECTURES`
以及 441 个子 `CMakeLists.txt` 中生成的
`-gencode=arch=compute_XX,code=sm_XX` 编译选项。例如 `--arch 86`（RTX 30）、
`--arch 80`（A100）、`--arch 75`（RTX 20）。CUDA 11.8 最高支持 `sm_90`；
RTX 50 系列（`sm_120`）需要 CUDA 12.8+。

完整编译约 1000 个 C++/CUDA 目标，需要数分钟。手动编译步骤、其他 CUDA 架构
说明及常见问题见 [docs/build_guide_win11.md](docs/build_guide_win11.md)。

## ONNX Runtime 支持（v1.1-ort）

`onnx_custom_op/` 在预编译裸 `spconv.dll` 之上提供 ONNX + ONNX Runtime GPU
推理能力（无需重编 `spconv.dll`）：

- **自定义域** `spconv_custom`（opset 1）：
  - `SubMConv3d(features, indices, weight, [bias]) -> (out_features, out_indices)`
  - `SparseConv3d(features, indices, weight, [bias]) -> (out_features, out_indices)`
  - `SparseToDense(features, indices) -> dense`
- **已导出的示例模型**：`subm.onnx`、`spconv_s2.onnx`、`bias_relu.onnx`、
  `spconv_311.onnx`（`kernel_size=(3,1,1), stride=(2,1,1), padding=(1,0,0)`）、
  `sparse_to_dense.onnx`、`mini_chain.onnx`
  （`SubMConv3d -> SparseConv3d(s=2) -> SubMConv3d(+bias+ReLU) -> SparseToDense`）
- **支持动态体素数量 `N`**（`dynamic_axes`：`num_voxels` / `num_out_voxels`）
  以及**非对称跨尺度稀疏卷积**；同一个 `mini_chain.onnx` 可分别以 N=64 和
  N=128 运行。
- **纯 C++ 验证**：`onnx_custom_op/tests/test_ort_cpp.cpp` 通过
  `SessionOptions::RegisterCustomOpsLibrary` 加载 `ort_spconv_ops.dll`，使用
  `CUDAExecutionProvider` 运行并与 PyTorch 参考结果比对。实测 **7/7 PASS，
  `max_abs_diff = 0`**，`spconv_s2` 输出索引 368/368 完全一致；日志见
  [onnx_custom_op/tests/verify_ort_log.txt](onnx_custom_op/tests/verify_ort_log.txt)。

ONNX 插件运行依赖：**ONNX Runtime GPU 1.18.0**（CUDA 11.8）、**cuDNN 8.x**、
CUDA 11.8 运行时，以及对应架构裸 spconv 包中的 `spconv.dll`。请将
`ort_spconv_ops.dll`、`spconv.dll` 和 ORT 运行时 DLL 放到应用程序 `.exe`
同目录（Windows 11 System32 自带旧版 `onnxruntime.dll`，否则会被优先加载）。

```cpp
Ort::SessionOptions opts;
OrtCUDAProviderOptions cuda{}; cuda.device_id = 0;
opts.AppendExecutionProvider_CUDA(cuda);
opts.RegisterCustomOpsLibrary(L"ort_spconv_ops.dll");
// 输入 features / indices / weight / [bias] 后运行 Session
```

从 PyTorch + spconv 2.3.8 导出模型（需要 Python `onnx` 包）：

```cmd
conda run -n spconv_test python onnx_custom_op\python\export_onnx_spconv.py
```

从源码编译并运行验证：

```cmd
onnx_custom_op\tests\run_verify_ort.bat
```

RTX 30（`sm_86`）：设置 `SPCONV_BARE_ROOT=<...>\spconv-bare-win64-cuda11.8-sm86`
和 `SPCONV_CUDA_ARCH=86` 后运行同一批处理即可。详细说明：
[onnx_custom_op/README_zh.md](onnx_custom_op/README_zh.md)。

## 验证测试

| 测试 | 算子 | 输出 | `max_abs_diff` | 结果 |
| :--- | :--- | :--- | ---: | :---: |
| `test_subm` | `SubMConv3d`，C_in=4→C_out=8，k=3，s=1，p=1 | `[64, 8]` | `0` | PASS |
| `test_spconv_s2` | `SparseConv3d`，C_in=4→C_out=8，k=3，s=2，p=1 | `[92, 8]` | `0` | PASS |
| `test_bias_relu` | `SubMConv3d` + bias + ReLU | `[64, 8]` | `0` | PASS |

参考环境：Windows 11、RTX 4060（`sm_89`）、CUDA 11.8、MSVC 19.44、
CMake 3.31、Ninja 1.12；Python 参考环境：PyTorch 2.7.1+cu118、spconv 2.3.8。
裸 DLL 完整日志：[tests/verify_bare_log.txt](tests/verify_bare_log.txt)。

## 仓库结构

```text
.
├── build_spconv_dll.sh        从 spconv_win11_pack.zip 一键编译（Git Bash）
├── CMakeLists.txt             测试构建（BUILD_BARE_TESTS / BUILD_TRT_PLUGIN）
├── tests/                     3 个 C++ 精度测试 + run_verify_bare.bat
├── sample_data/               固定测试数据（无需 PyTorch）
├── python/                    export_test_data.py + v1.1 ONNX 占位脚本
├── core/                      spconv.dll 构建/补丁说明、patches/、头文件收集脚本
├── docs/
│   ├── api_notes.md           MSVC/tensorview 避坑 + StaticAllocator 键名表
│   └── build_guide_win11.md   Windows 详细编译指南
├── onnx_custom_op/            ONNX 导出 + ORT 自定义算子插件（ort_spconv_ops.dll）
│   ├── python/                export_onnx_spconv.py
│   ├── models/                示例 .onnx 模型
│   ├── src/                   Ort::CustomOpBase + sparse_to_dense.cu
│   └── tests/                 test_ort_cpp.cpp + run_verify_ort.bat
├── trt_plugin/                v1.1 TensorRT 插件占位
├── LICENSE                    Apache-2.0
└── THIRD_PARTY_NOTICES.txt
```

## 致谢

本项目继承自 [spconv](https://github.com/traveller59/spconv)（作者：Yan Yan /
Traveller59 及社区贡献者）。编译为 `spconv.dll` 的导出 C++/CUDA 源码、稀疏
卷积算子与 API 均来自该项目。衷心感谢原作者对开源 3D 稀疏卷积社区做出的
杰出贡献！

## 协议

Apache-2.0。spconv 与 cumm/tensorview 为 Apache-2.0；PyTorch（BSD-3）仅用于
生成参考测试数据；NVIDIA CUDA 运行时 DLL 不随仓库分发。

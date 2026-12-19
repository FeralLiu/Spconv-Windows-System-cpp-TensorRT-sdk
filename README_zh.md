<a href="README.md">English</a> | <a href="README_zh.md">简体中文</a>

# spconv-win-cpp-sdk

面向 Windows x64（CUDA 11.8、Ada `sm_89`）的**裸 C++/CUDA `spconv.dll`** SDK。
它由 spconv 2.3.8 导出的 AOT C++/CUDA 源码编译而来，**运行时无需 Python**，
通过 spconv Native（`algo = 0`）接口提供 CenterPoint 等 3D 检测网络所需的
基础稀疏卷积算子：`SubMConv3d`、带步长的 `SparseConv3d`、bias + 融合 ReLU。
仓库同时提供固定随机种子的测试数据与逐元素对齐的 C++ 精度验证测试。

> **当前状态 — v1.0：** 裸 `spconv.dll` 分发 + 已验证的 C++ 测试。
> TensorRT 插件为 v1.1 占位骨架（见 `trt_plugin/README.md`）。

---

## 主要特性

- **预编译 `spconv.dll`（97.65 MiB，仅含 `sm_89`）+ 导入库 `spconv.lib` +
  139 个头文件的最小可编译 `include/` 目录**，打包为 GitHub Release 资产
  `spconv-bare-win64-cuda11.8-sm89.zip`。
- **3 个已验证算子**（固定测试数据，用户无需安装 PyTorch 即可直接运行 C++ 测试）：
  - `SubMConv3d` — C_in=4, C_out=8, k=3, s=1, p=1, bias=False
  - `SparseConv3d` — C_in=4, C_out=8, k=3, s=2, p=1, bias=False（同时校验输出坐标）
  - `SubMConv3d` + `bias=True` + 融合 `ReLU`
- **与 PyTorch 2.7.1 + spconv 2.3.8 完全一致**：3 组测试
  `max_abs_diff = 0`、`mean_abs_diff = 0`（逐比特一致）。
- **一键验证**：`tests\run_verify_bare.bat` 自动加载 MSVC x64 环境、
  CMake + Ninja 编译并依次运行 3 个测试。
- **完整工程文档**：`spconv.dll` 的构建过程（`core/`、
  `docs/build_guide_win11.md`）以及全部 MSVC / tensorview /
  `StaticAllocator` 避坑说明（`docs/api_notes.md`）。

---

## 已验证环境

| 组件 | 实测版本 / 配置 |
| :--- | :--- |
| 操作系统 | Windows 11 Home China x64 (10.0.26300) |
| GPU / 驱动 | NVIDIA GeForce RTX 4060（Ada Lovelace，`sm_89`，CC 8.9），驱动 610.60 |
| CUDA Toolkit | 11.8 (`v11.8.89`)，位于 `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8` |
| MSVC | 19.44.35230（VS 2022 Build Tools，`cl.exe` 14.44.35207） |
| CMake / Ninja | 3.31.6-msvc6 / 1.12.1 |
| Python 参考环境 | conda `spconv_test`：PyTorch 2.7.1+cu118、spconv 2.3.8、`SPCONV_ALLOW_TF32 = False` |
| `spconv.dll` SHA-256 | `A075BB6330649C02B1E6F7C02F03CFADD7E7F07B7B95E574AF850C9B9FE44067` |
| `spconv.lib` SHA-256 | `43DCE2349A9255F4A76F507BABF27E3F9B5CE12C837B38EE138CF60454855D56` |

> 预编译 DLL 仅内嵌 `sm_89` fatbin。如需在 RTX 30 系列（`sm_86`）或其他架构
> 上运行，请参考 `docs/build_guide_win11.md` 修改 `CMAKE_CUDA_ARCHITECTURES`
> 后重新编译。

---

## 仓库目录结构

```text
.
├── .gitignore                     忽略 build/、*.exe、*.obj、*.pdb、*.engine、release_staging/
├── LICENSE                        Apache-2.0
├── THIRD_PARTY_NOTICES.txt        spconv / cumm / PyTorch / NVIDIA 声明
├── CMakeLists.txt                 支持 BUILD_BARE_TESTS=ON、BUILD_TRT_PLUGIN=OFF
├── README.md / README_zh.md
├── core/                          spconv.dll 构建说明、补丁脚本、头文件收集脚本
│   ├── README.md
│   ├── build_notes.md             完整构建配方、产物大小、SHA-256、运行时依赖
│   ├── patch_notes.md             3 个源码补丁及其必要性说明
│   ├── collect_required_headers.py
│   ├── required_headers.txt       Release include/ 中 139 个头文件的清单
│   └── patches/
│       ├── shorten_cmake_targets.py
│       ├── write_top_cmake.py
│       └── add_numeric_include.py
├── python/
│   ├── export_test_data.py        固定 seed（42/43/44）的测试数据导出脚本
│   └── export_onnx_placeholder.py v1.1 TensorRT 插件 ONNX 节点契约（占位）
├── sample_data/                   已提交的 .bin 测试数据 + meta.json + manifest.json
│   ├── subm/  spconv_s2/  bias_relu/
├── tests/
│   ├── spconv_test_common.h       公共工具（read_bin、H2D/D2H、精度统计、PASS/FAIL）
│   ├── test_subm.cpp              SubMConv3d
│   ├── test_spconv_s2.cpp         SparseConv3d stride=2（含输出坐标校验）
│   ├── test_bias_relu.cpp         SubMConv3d + bias + ReLU
│   ├── run_verify_bare.bat        一键编译并运行（3/3 PASS 时返回 0）
│   └── verify_bare_log.txt        实测完整控制台日志
├── docs/
│   ├── build_guide_win11.md       Windows 下编译 spconv.dll 完整指南（含所有踩坑）
│   └── api_notes.md               MSVC/tensorview 规则 + StaticAllocator 键名对照表
├── trt_plugin/
│   ├── README.md                  v1.1 TensorRT 插件设计方案（IPluginV3 / workspace）
│   └── CMakeLists.txt             占位；需要 -DTENSORRT_ROOT=...
└── release_staging/               （已被 gitignore）本地 Release 打包目录
    └── spconv-bare-win64-cuda11.8-sm89/
        ├── bin/spconv.dll
        ├── lib/spconv.lib
        ├── include/spconvlib/ + include/tensorview/
        ├── README.txt
        ├── LICENSE
        └── THIRD_PARTY_NOTICES.txt
```

---

## Release 发布包（v1.0 资产）

将 `release_staging/spconv-bare-win64-cuda11.8-sm89.zip` 上传到 GitHub Releases。
资产大小：36,233,404 字节（34.55 MiB），SHA-256：
`1951564155EA64FDA0CFACFEDA8594269314FDB96CF377A730BBBACC4D892329`。
包内结构：

```text
spconv-bare-win64-cuda11.8-sm89/
├── bin/spconv.dll                     102,399,488 字节（97.65 MiB）
├── lib/spconv.lib                     23,365,304 字节（22.28 MiB）
├── include/spconvlib/  （85 个头文件）
├── include/tensorview/ （54 个头文件）  合计 139 个头文件，1.77 MB
├── README.txt
├── LICENSE
└── THIRD_PARTY_NOTICES.txt
```

`include/` **仅保留**测试所调用公共 API 实际需要的传递头文件闭包（由
`core/collect_required_headers.py` 生成，而非导出树中全部 19,760 个头文件）。
已使用该发布包的 `include/` 与 `lib/spconv.lib` 独立编译并运行全部测试：
**3/3 PASS，`max_abs_diff = 0`**。

### 运行时依赖（不随仓库/Release 打包）

`dumpbin /dependents spconv.dll` 的依赖如下：

| DLL | 来源 | 是否随应用分发 |
| :--- | :--- | :---: |
| `spconv.dll` | Release 包 `bin/` | 是 |
| `cudart64_110.dll` | CUDA 11.8 `bin/`（526,848 字节） | 是 |
| `cublasLt64_11.dll` | CUDA 11.8 `bin/`（544,070,144 字节） | 是（体积很大） |
| `MSVCP140.dll`、`VCRUNTIME140.dll`、`VCRUNTIME140_1.dll` | VC++ 2015–2022 x64 Redistributable | 安装运行库 |
| `api-ms-win-crt-*.dll`、`KERNEL32.dll` | Windows 系统自带 | 否 |

目标机如果已安装 CUDA 11.8 Runtime / Toolkit，则无需额外拷贝 DLL；对于只装
显卡驱动的干净 Win11 机器，需要随程序分发 `spconv.dll` 及上述 CUDA 11.8
运行库 DLL（`cudart64_110.dll` + `cublasLt64_11.dll`），并安装 VC++ x64
运行库。`spconv.lib` 与 `.exp` 仅用于二次开发编译链接，不参与运行时分发。

---

## 快速开始

### 编译测试的前置条件

- Windows 11 x64，NVIDIA RTX 40 系列显卡（`sm_89`）
- VS 2022 Build Tools（含 MSVC x64）或完整 VS 2022
- CMake 3.31+ 与 Ninja（VS 2022 Build Tools 已自带）
- CUDA Toolkit 11.8（头文件与 `lib/x64/cudart.lib`；测试程序需加载 CUDA 11.8
  编译的 `spconv.dll`）
- `spconv.dll` + `spconv.lib` + `include/`：来自 Release 包，或来自本地
  `D:\b\src` + `spconv_export`

### 方式 A — 直接验证预编译 Release 包（无需源码树）

```cmd
set "SPCONV_LIB_DIR=D:\spconv\spconv-bare-win64-cuda11.8-sm89\lib"
set "SPCONV_INCLUDE_DIR=D:\spconv\spconv-bare-win64-cuda11.8-sm89\include"
set "CUDA_TOOLKIT_ROOT=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8"
tests\run_verify_bare.bat
```

`run_verify_bare.bat` 会自动定位 `vcvars64.bat`（通过 `vswhere` 与常见路径），
使用 Ninja（不可用时回退 NMake Makefiles）配置并编译
`build\bin\test_*.exe`，将 `spconv.dll` 所在目录加入 `PATH`，依次运行 3 个测试，
写入完整日志 `tests\verify_bare_log.txt`，仅当 3/3 全部通过时返回退出码 `0`。

### 方式 B — 验证本地构建目录（默认值）

```cmd
set "SPCONV_LIB_DIR=D:\b\src"
set "SPCONV_EXPORT_DIR=D:\D_Docments\Project_House\Spconv_Build\spconv_export"
tests\run_verify_bare.bat
```

默认值：`SPCONV_LIB_DIR=D:\b\src`、
`SPCONV_EXPORT_DIR=..\spconv_export`（相对仓库根目录）、
`CUDA_TOOLKIT_ROOT=CUDA 11.8`、`BUILD_DIR=.\build`。

### 自研程序手动编译/链接示例

请在 **x64 Native Tools Command Prompt for VS 2022** 中执行：

```cmd
cl /DTV_ENABLE_HARDWARE_ACC /utf-8 /DNOMINMAX /std:c++17 /MD /EHsc /O2 ^
  /I"D:\spconv\spconv-bare-win64-cuda11.8-sm89\include" ^
  /I"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\include" ^
  my_app.cpp ^
  /link "D:\spconv\spconv-bare-win64-cuda11.8-sm89\lib\spconv.lib" ^
  "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\lib\x64\cudart.lib" ^
  /OUT:my_app.exe
```

运行时将 `spconv.dll`（Release 包 `bin\`）与 CUDA 11.8 `bin\` 加入 `PATH`。
完整编译规则与 `StaticAllocator` 键名对照表见
[`docs/api_notes.md`](docs/api_notes.md)。

---

## 测试结果（真实参考运行）

| 测试 | 算子 / 配置 | 输出形状 | `max_abs_diff` | `mean_abs_diff` | 附加校验 | 结果 |
| :--- | :--- | :--- | ---: | ---: | :--- | :---: |
| `test_subm` | `SubMConv3d`，C_in=4→C_out=8，k=3，s=1，p=1，bias=False | `[64, 8]` | `0` | `0` | `num_act_out = 64` | **PASS** |
| `test_spconv_s2` | `SparseConv3d`，C_in=4→C_out=8，k=3，s=2，p=1，bias=False | `[92, 8]` | `0` | `0` | `out_indices` 368/368 个 int32 完全一致（0 处不同） | **PASS** |
| `test_bias_relu` | `SubMConv3d` + bias + 融合 ReLU | `[64, 8]` | `0` | `0` | `num_act_out = 64` | **PASS** |

完整日志（`tests/verify_bare_log.txt`）：

```text
=== spconv-win-cpp-sdk bare verification log ===
SPCONV_LIB_DIR=D:\b\src
SPCONV_DLL_DIR=D:\b\src
CUDA_TOOLKIT_ROOT=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8
BUILD_DIR=D:\D_Docments\Project_House\Spconv_Build\Spconv-Windows-System-cpp-TensorRT-sdk\build

=== test_subm (SubMConv3d C_in=4 C_out=8 k=3 s=1 p=1 bias=False) ===
data_dir = D:\D_Docments\Project_House\Spconv_Build\Spconv-Windows-System-cpp-TensorRT-sdk\sample_data\subm
Loaded N=64 voxels, weight elems=864, ref_out elems=512
get_indice_pairs done, num_act_out=64
max_abs_diff  = 0
mean_abs_diff = 0
cpp_out[0..3] = -0.322426, 0.0794752, -0.028161, -0.0592146
ref_out[0..3] = -0.322426, 0.0794752, -0.028161, -0.0592146
[PASS] test_subm
exit_code=0

=== test_spconv_s2 (SparseConv3d C_in=4 C_out=8 k=3 s=2 p=1 bias=False) ===
data_dir = D:\D_Docments\Project_House\Spconv_Build\Spconv-Windows-System-cpp-TensorRT-sdk\sample_data\spconv_s2
Loaded N=64 voxels, weight elems=864, ref_out elems=736, ref_out rows=92
get_indice_pairs done, num_act_out=92 (reference rows=92)
out_indices mismatches = 0 (total 368 ints)
max_abs_diff  = 0
mean_abs_diff = 0
cpp_out[0..3] = 0.103487, -0.0109331, 0.249706, 0.111292
ref_out[0..3] = 0.103487, -0.0109331, 0.249706, 0.111292
out_indices match = true
[PASS] test_spconv_s2
exit_code=0

=== test_bias_relu (SubMConv3d + bias + ReLU) ===
data_dir = D:\D_Docments\Project_House\Spconv_Build\Spconv-Windows-System-cpp-TensorRT-sdk\sample_data\bias_relu
Loaded N=64 voxels, weight elems=864, bias elems=8, ref_out elems=512
get_indice_pairs done, num_act_out=64
max_abs_diff  = 0
mean_abs_diff = 0
cpp_out[0..3] = 0.472624, 0.0710424, 0.0622704, 0
ref_out[0..3] = 0.472624, 0.0710424, 0.0622704, 0
[PASS] test_bias_relu
exit_code=0

[ALL PASS] 3/3 bare spconv tests passed.
```

每个测试都在 `main()` 末尾断言 `max_abs_diff < 1e-4f`，通过打印 `[PASS]`
并返回退出码 `0`，否则打印 `[FAIL]` 并返回 `1`。

---

## 裸 API 使用要点（Native `algo = 0`）

1. 在 GPU 0 上使用 `tv::empty(..., 0)` + `cudaMemcpy` 准备数据（纯 MSVC
   `.cpp` 中**禁止**调用 `tv::zeros` / `tv::full` / `.cuda()` / `.cpu()`）：
   - `features` `[N, C_in]` float32
   - `indices` `[N, 4]` int32 —— `(batch, z, y, x)`
   - `weight` `[C_out, K, K, K, C_in]` float32 —— **KRSC** 布局（Native +
     `ALL_WEIGHT_IS_KRSC=True` 时 Python 的 `conv.weight` 可直接导出）
   - 可选 `bias` `[C_out]` float32
2. 预分配 workspace 张量并构造
   `std::unordered_map<std::string, tv::Tensor>`，必需键名：
   - `SubMConv3d`：`PairFwd`、`IndiceNumPerLoc`、`HashKOrKV {2, 2*N}`、
     `Features`、`Filters`、`OutFeatures {N, C_out}`，以及 `InpBuffer` /
     `OutBuffer`（GPU 路径不使用，保留以兼容旧示例）。
   - 步长 `SparseConv3d` 额外需要：`IndicePairsUniq`、
     `IndicePairsUniqBackup`、`HashKOrKV {2, 2*N*KV}`、
     `OutIndices {N*KV, 4}`，且 `OutFeatures` 需按 `{N*KV, C_out}` 容量预分配。
     `ThrustTemp` 由 `StaticAllocator` 内部特殊处理，无需提供键。
3. `StaticAllocator alloc(alloc_dict);`
4. `num_act_out = SpconvOps::get_indice_pairs(alloc, in_idx, 1, spatial_shape,
   0, ksize, stride, padding, dilation, out_padding, subm, false, 0);`
5. `ConvGemmOps::indice_conv(...)`：`all_w_is_krsc=true`、
   `filter_hwio=false`、`arch={8,9}`、`use_tf32=false`，可选传入 `bias` 与
   `act_type=tv::gemm::Activation::kReLU`。

完整键名表、形状与源码位置见 [`docs/api_notes.md`](docs/api_notes.md)，
可运行示例见 [`tests/spconv_test_common.h`](tests/spconv_test_common.h)、
[`tests/test_subm.cpp`](tests/test_subm.cpp)。

---

## 重新生成测试数据 / 重新编译 spconv.dll

- **重新生成测试数据**（需要 PyTorch + spconv 2.3.8 环境）：
  ```cmd
  conda run -n spconv_test python python\export_test_data.py
  ```
  文件格式见 `sample_data/README.md`。注意：脚本显式使用
  `algo=ConvAlgo.Native`（spconv 2.3.8 默认会选 MaskImplicitGemm），且
  bias+ReLU 用例使用 `SparseConvolution(..., subm=True, act_type=ReLU)`
  （`SubMConv3d` 构造函数不暴露 `act_type` 参数）。
- **从源码重新编译 `spconv.dll`**：见
  [`docs/build_guide_win11.md`](docs/build_guide_win11.md)（完整指南）、
  [`core/README.md`](core/README.md)、[`core/patch_notes.md`](core/patch_notes.md)。
- **重建 Release `include/`**：
  `conda run -n spconv_test python core\collect_required_headers.py --export-dir ..\spconv_export --out-dir release_staging\spconv-bare-win64-cuda11.8-sm89\include`

---

## 路线图

- **v1.0（本次发布）：** 裸 `spconv.dll` SDK、固定测试数据，以及
  `SubMConv3d`、步长 `SparseConv3d`、`bias + ReLU` 的逐比特对齐验证。
- **v1.1（规划中）：** 实现 `spconv_trt_plugin.dll`，基于 `IPluginV3`
  （TRT 10）并可选兼容 `IPluginV2DynamicExt`（TRT 8），在 TensorRT workspace
  之上构造 `StaticAllocator`（预留 `ThrustTemp`）以调用裸 `spconv.dll`，
  避免推理期频繁 `cudaMalloc`。设计方案与 ONNX 节点契约已写入
  [`trt_plugin/README.md`](trt_plugin/README.md) 与
  [`python/export_onnx_placeholder.py`](python/export_onnx_placeholder.py)。
  在提供预编译 `TENSORRT_ROOT` 之前不会下载或编译任何 TensorRT 内容。

---

## 协议与致谢

本项目采用 **Apache License 2.0** 开源，详见 [`LICENSE`](LICENSE) 与
[`THIRD_PARTY_NOTICES.txt`](THIRD_PARTY_NOTICES.txt)。

- [spconv](https://github.com/traveller59/spconv) 2.3.8（Apache-2.0）——
  导出并编译为 `spconv.dll` 的 C++/CUDA 源码。
- [cumm / tensorview](https://github.com/traveller59/cumm)（Apache-2.0）——
  张量/GEMM 运行时头文件与内核。
- PyTorch（BSD-3-Clause）——仅用于生成参考测试数据。
- NVIDIA CUDA Toolkit 运行库 DLL 不随仓库分发，请按 NVIDIA CUDA EULA 获取。

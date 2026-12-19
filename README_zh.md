<a href="README.md">English</a> | <a href="README_zh.md">简体中文</a>

# spconv-win-cpp-sdk

Windows x64 **纯 C++/CUDA `spconv.dll`**（spconv 2.3.8，CUDA 11.8，RTX 40 系列
`sm_89`），运行时无需 Python。提供 CenterPoint 等 3D 检测网络所需的基础稀疏
卷积算子：`SubMConv3d`、带步长的 `SparseConv3d`、以及 `bias + ReLU`。

## Release 资产

| 资产 | 说明 |
| :--- | :--- |
| `spconv-bare-win64-cuda11.8-sm89.zip` | **预编译包**：`bin/spconv.dll`、`lib/spconv.lib`、最小 `include/`（139 个头文件），可直接使用。 |
| `spconv_win11_pack.zip` | **源码包**：在 Ubuntu 中导出的 spconv 2.3.8 C++/CUDA 源码，配合 `build_spconv_dll.sh` 可从零重新编译 `spconv.dll`。 |

> `spconv_win11_pack.zip` 后续会与预编译包一起上传到 GitHub Release。

## 方式 A — 直接使用预编译 DLL

环境要求：Windows 11 x64、RTX 40 显卡、VS 2022 Build Tools（MSVC x64、CMake、
Ninja）、CUDA Toolkit 11.8。

1. 解压 `spconv-bare-win64-cuda11.8-sm89.zip`。
2. 在 CMD 中运行：

```cmd
set "SPCONV_LIB_DIR=D:\spconv\spconv-bare-win64-cuda11.8-sm89\lib"
set "SPCONV_INCLUDE_DIR=D:\spconv\spconv-bare-win64-cuda11.8-sm89\include"
set "CUDA_TOOLKIT_ROOT=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8"
tests\run_verify_bare.bat
```

预期输出：`[ALL PASS] 3/3 bare spconv tests passed.`

运行时 DLL 不随包提供：分发时需将 `spconv.dll` 与 CUDA 11.8 `bin\` 下的
`cudart64_110.dll`、`cublasLt64_11.dll` 放在一起，并安装 VC++ 2015–2022 x64
运行库。详见 [docs/api_notes.md](docs/api_notes.md)。

## 方式 B — 从源码包一键编译（`.sh`）

仓库根目录提供 [build_spconv_dll.sh](build_spconv_dll.sh)，请在 Windows 的
**Git Bash** 中运行。

环境要求：Git Bash、Python 3、VS 2022 Build Tools（MSVC x64 + CMake +
Ninja）、CUDA Toolkit 11.8。

1. 从 GitHub Release 下载 `spconv_win11_pack.zip` 放到仓库根目录。
2. 在 Git Bash 中执行：

```bash
chmod +x build_spconv_dll.sh
./build_spconv_dll.sh
```

脚本会自动：

1. 将 `spconv_win11_pack.zip` 解压到 `../spconv_pack_src`
2. 应用 `core/patches/` 中的 3 个补丁（缩短 CMake 目标名、重写顶层
   `CMakeLists.txt`、补充 MSVC 所需的 `<numeric>`）
3. 用 CMake + Ninja 配置并编译 `spconv.dll`（MSVC x64 + CUDA 11.8）
4. 将产物复制到：
   - `../spconv_pack_src/out/spconv.dll`
   - `../spconv_pack_src/out/spconv.lib`

常用参数：

```bash
./build_spconv_dll.sh --pack /d/path/spconv_win11_pack.zip
./build_spconv_dll.sh --jobs 8          # 限制并行编译任务数
./build_spconv_dll.sh --clean           # 删除旧目录后重新解压编译
./build_spconv_dll.sh --verify          # 编译完成后自动运行 3 个精度测试
./build_spconv_dll.sh --configure-only  # 仅解压、打补丁并配置 CMake
```

完整编译约 1000 个 C++/CUDA 目标，需要数分钟。手动编译步骤、其他 CUDA 架构
说明及常见问题见 [docs/build_guide_win11.md](docs/build_guide_win11.md)。

## 验证测试

| 测试 | 算子 | 输出 | `max_abs_diff` | 结果 |
| :--- | :--- | :--- | ---: | :---: |
| `test_subm` | `SubMConv3d`，C_in=4→C_out=8，k=3，s=1，p=1 | `[64, 8]` | `0` | PASS |
| `test_spconv_s2` | `SparseConv3d`，C_in=4→C_out=8，k=3，s=2，p=1 | `[92, 8]` | `0` | PASS |
| `test_bias_relu` | `SubMConv3d` + bias + ReLU | `[64, 8]` | `0` | PASS |

参考环境：Windows 11、RTX 4060（`sm_89`）、CUDA 11.8、MSVC 19.44、
CMake 3.31、Ninja 1.12；Python 参考环境：PyTorch 2.7.1+cu118、spconv 2.3.8。
完整日志：[tests/verify_bare_log.txt](tests/verify_bare_log.txt)。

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

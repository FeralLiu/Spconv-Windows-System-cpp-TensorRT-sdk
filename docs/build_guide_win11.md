# Windows 11 下编译纯 C++/CUDA 版 `spconv.dll` 完整复现指南

本文档详细记录了在 Windows 11 环境下，将导出的 `spconv`（C++/CUDA 源码）编译为独立动态链接库 `spconv.dll` 并通过冒烟测试的**完整流程、所有踩坑记录（含多次中断与修复）及通用复现步骤**。

---

## 一、环境准备

| 组件 | 当前实测版本 / 配置 | 说明 |
| :--- | :--- | :--- |
| **操作系统** | Windows 11 (x64) | 需开启管理员权限执行相关终端命令 |
| **GPU** | NVIDIA GeForce RTX 4060 | 架构为 Ada Lovelace (`sm_89`) |
| **CUDA Toolkit** | CUDA 11.8 (`v11.8.89`) | 位于 `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8` |
| **VS Build Tools** | VS 2022 Build Tools (`MSVC 19.44.35230`) | **必须在 `x64 Native Tools Command Prompt for VS 2022` (CMD) 中操作** |
| **构建工具** | CMake 3.31 + Ninja | Ninja 并行编译效率极高，且支持断点续编 |
| **辅助工具** | Python 3.x | 用于批量安全重命名 CMake 超长目标名及修补文件 |

> **关键提示**：
> 1. 所有构建命令均须在 **x64 Native Tools Command Prompt for VS 2022**（CMD，而非普通 PowerShell）中运行，否则找不到 `cl.exe` 且 CMD 换行符 `^` 在 PowerShell 中会报错。
> 2. 建议将构建目录设置在**尽可能短的根路径**（例如 `D:\b`），以配合目标名缩短彻底规避 Windows 260 字符路径限制。

---

## 二、标准复现步骤（已避开所有坑）

如果你在另一台新电脑上从零开始，直接按以下 **6 步** 顺序执行即可一次通过：

### 步骤 1：解压源码并进入目录
```cmd
cd /d D:\D_Docments\Project_House\Spconv_Build
tar -xf spconv_win11_pack.zip
cd spconv_export
```

### 步骤 2：使用安全的“先读后写”脚本批量缩短 CMake 目标名
`spconv` 自动生成的 `CMakeLists.txt` 中包含长达 100+ 字符的目标名（`spconvlib_...`），直接编译会触发 Windows 260 字符路径限制。运行以下单行 Python 命令将 `src/` 下 777 个超长目标名统一重命名为 `o_0000` ~ `o_0776`（不修改任何 `.cc`/`.cu` 源码）：

```cmd
python -c "import os, re; files=[os.path.join(r,f) for r,_,fs in os.walk('src') for f in fs if f=='CMakeLists.txt']; contents={p:open(p,'r',encoding='utf-8').read() for p in files}; names=set(); [names.update(re.findall(r'\bspconvlib_[A-Za-z0-9_]+\b',c)) for c in contents.values()]; mapping={n:f'o_{i:04d}' for i,n in enumerate(sorted(names))}; pat=re.compile(r'\b('+'|'.join(sorted(mapping,key=len,reverse=True))+r')\b'); [open(p,'w',encoding='utf-8').write(pat.sub(lambda m:mapping[m.group(0)],c)) for p,c in contents.items()]; print(f'Renamed {len(mapping)} targets in {len(files)} files.')"
```
> **验证**：终端应输出 `Renamed 777 targets in 1548 files.`，且 `dir src\CMakeLists.txt` 文件大小正常（非 0 字节）。

### 步骤 3：修正顶层 `CMakeLists.txt`（解决参数拆断 + 全局头文件路径）
使用单行 Python 脚本重写顶层 `CMakeLists.txt`（将 MSVC 编译选项拆分为独立生成器表达式，并补充全局 `include_directories`）：

```cmd
python -c "lines=['cmake_minimum_required(VERSION 3.20 FATAL_ERROR)','project(SpconvWinDLL LANGUAGES CXX CUDA VERSION 2.3.8)','set(CMAKE_CXX_STANDARD 17)','set(CMAKE_CUDA_STANDARD 17)','set(CMAKE_CUDA_ARCHITECTURES 89)','set(CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS ON CACHE BOOL \"\" FORCE)','set(CUMM_DISABLE_CMAKE_INSTALL ON CACHE BOOL \"\" FORCE)','find_package(CUDAToolkit REQUIRED)','if(MSVC)','    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/bigobj> $<$<COMPILE_LANGUAGE:CXX>:/utf-8> $<$<COMPILE_LANGUAGE:CXX>:/O2> $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj,/utf-8,/O2>)','    add_compile_definitions(NOMINMAX _CRT_SECURE_NO_WARNINGS TV_ENABLE_HARDWARE_ACC)','endif()','include_directories(${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/cumm/include ${CUDAToolkit_INCLUDE_DIRS})','add_subdirectory(cumm)','add_subdirectory(src)']; open('CMakeLists.txt','w',encoding='utf-8').write('\n'.join(lines)+'\n'); print('OK')"
```
*(注：若目标显卡为 RTX 30 系列，将 `89` 改为 `86` 或 `"86;89"`；RTX 50 系列 `sm_120` 需升级至 CUDA 12.8+)*

### 步骤 4：为 MSVC 19.44 补充缺失的 `<numeric>` 头文件
```cmd
python -c "p=r'src\spconvlib\spconv\csrc\sparse\alloc\StaticAllocator\StaticAllocator__get_raw_and_check.cc'; s=open(p,'r',encoding='utf-8').read(); open(p,'w',encoding='utf-8').write('#include <numeric>\n'+s) if '<numeric>' not in s else None; print('OK')"
```

### 步骤 5：CMake 配置（绕过 CUDA 11.8 与 MSVC 19.44 版本校验）
```cmd
rmdir /s /q D:\b
cmake -S . -B D:\b -G "Ninja" -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_CUDA_COMPILER="C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v11.8/bin/nvcc.exe" ^
  -DCMAKE_CUDA_FLAGS="-allow-unsupported-compiler -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH" ^
  -DCMAKE_CXX_FLAGS="/D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH"
```

### 步骤 6：Ninja 多核并行编译
```cmd
cmake --build D:\b -j %NUMBER_OF_PROCESSORS%
```
*(注：单个 `cumm` 模板内核编译约占用 1–2 GB 内存；如内存吃紧可适当降低并发数，例如 `-j 8` 或 `-j 12`。若中途报错，可用 `cmake --build D:\b -j 1` 单线程精准定位报错文件。)*

编译完成后，核心产物位于 `D:\b\src\`：
* `spconv.dll`（约 97.7 MB）
* `spconv.lib`（约 22.3 MB，供 C++ 项目链接使用）
* `spconv.exp`

---

## 三、完整踩坑与排错记录

以下是本次实战过程中遇到的所有典型问题及最终解决方案：

### 坑 1：CMake 目标名与路径超长（`Filename longer than 260 characters`）
* **现象**：即使将构建目录缩短至 `D:\b`，Ninja 仍报错：
  ```text
  ninja: error: Stat(src/spconvlib/cumm/conv/main/cpTuring_.../CMakeFiles/spconvlib_cumm_conv_main_..._ConvParams.dir/ConvParams_ConvParams.cu.obj): Filename longer than 260 characters
  ```
* **原因**：`spconv` 自动生成的 CMake **目标名（target name）本身过长**，加上子目录层级后在相对路径下直接突破 260 字符限制。
* **解决**：编写 Python 脚本遍历 `src/` 下所有 `CMakeLists.txt`，将所有匹配 `\bspconvlib_[A-Za-z0-9_]+\b` 的 777 个目标名统一映射替换为短编号 `o_0000` ~ `o_0776`。

### 坑 2：首次缩减脚本求值顺序 Bug 导致 `CMakeLists.txt` 被清空
* **现象**：重命名脚本执行后，重新运行 CMake 配置仅耗时 `0.0s`，随后 `cmake --build` 提示 `ninja: no work to do.`。
* **原因**：第一版单行 Python 脚本在同一行内写了 `open(p, 'w').write(... open(p).read())`，Python 先执行了 `open(p, 'w')` 将文件截断清空，再执行括号内的 `read()`，导致 1548 个 `CMakeLists.txt` 全部变成 0 字节。
* **解决**：从 `spconv_win11_pack.zip` 重新解压恢复 `spconv_export`，并改用**先全部读入字典 `contents`、再统一写出**的安全脚本（见本文第二节步骤 2）。

### 坑 3：顶层 `CMakeLists.txt` 编译参数被空格拆断（`nvcc fatal`）
* **现象**：编译刚启动 `[1/1013]` 就报错：
  ```text
  nvcc fatal : A single input file is required for a non-link phase when an outputfile is specified
  ```
* **原因**：原 `CMakeLists.txt` 的生成器表达式中写了空格 `$<$<COMPILE_LANGUAGE:CXX>:/bigobj /utf-8 /O2>`，CMake 按空格拆断后，向 `nvcc.exe` 传入了三个非法参数 `"$<0:/bigobj" /utf-8 "/O2>"`，`nvcc` 将其误判为多余的输入文件。
* **解决**：将每个参数拆分为独立的生成器表达式：
  ```cmake
  add_compile_options(
      $<$<COMPILE_LANGUAGE:CXX>:/bigobj>
      $<$<COMPILE_LANGUAGE:CXX>:/utf-8>
      $<$<COMPILE_LANGUAGE:CXX>:/O2>
      $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj,/utf-8,/O2>
  )
  ```
* **衍生小坑**：在 Windows CMD 下直接粘贴多行 `python -c "'''...'''"` 会报 `SyntaxError: unterminated triple-quoted string literal`，改用列表 + `\n.join()` 的纯单行写法即可。

### 坑 4：并行编译 `[762/1013]` 中断——`CompileInfo` 缺失全局头文件路径
* **现象**：`-j 4` 编译到 `[762/1013]` 时中断，日志被大量 `warning` 淹没；改用 `-j 1` 单线程复现后捕获到真实报错：
  ```text
  fatal error C1083: 无法打开包括文件: “spconvlib/cumm/common/CompileInfo.h”: No such file or directory
  ```
* **原因**：前面 760 多个子模块各自配置了头文件目录，而 `CompileInfo` (`o_0000`) 未配置，且顶层 `CMakeLists.txt` 缺少全局 `include_directories`。
* **解决**：在顶层 `CMakeLists.txt` 的 `add_subdirectory(cumm)` 前加入：
  ```cmake
  include_directories(${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/cumm/include ${CUDAToolkit_INCLUDE_DIRS})
  ```
  增量重新配置后直接续编剩余文件即可。

### 坑 5：并行编译 `[684/685]` 临门一脚中断——`std::accumulate` 找不到标识符
* **现象**：拉满 14700F 全核心编译至 `[684/685]` 时失败；用 `-j 1` 抓到最后 1 个源码报错：
  ```text
  StaticAllocator__get_raw_and_check.cc(12): error C2039: "accumulate": 不是 "std" 的成员
  StaticAllocator__get_raw_and_check.cc(12): error C3861: “accumulate”: 找不到标识符
  ```
* **原因**：MSVC 19.44 标准库不再通过其他头文件隐式传递包含 `<numeric>`。
* **解决**：在 `src\spconvlib\spconv\csrc\sparse\alloc\StaticAllocator\StaticAllocator__get_raw_and_check.cc` 顶部插入 `#include <numeric>`，重新运行 `cmake --build D:\b -j 1` 完成 `[2/2] Linking CXX shared library src\spconv.dll`。

### 坑 6：在 PowerShell 中编译测试程序找不到 `cl`
* **现象**：`cl : 无法将“cl”项识别为 cmdlet、函数、脚本文件或可运行程序的名称。`
* **原因**：普通 PowerShell 未加载 MSVC x64 环境变量。
* **解决**：切换到 **x64 Native Tools Command Prompt for VS 2022**，并在 `Result_Test` 目录下使用 `..\spconv_export\include` 等相对路径。

### 坑 7：冒烟测试 `test_smoke.exe` 静默崩溃（退出码 `-1073740791`）
* **现象**：运行 `test_smoke.exe` 只打印出 `Compiled CUDA version: 11.8`，随后在执行 `tv::zeros({4, 4}, tv::float32, 0)` 时直接退出，`echo %errorlevel%` 返回 **`-1073740791` (`0xC0000409`)**。
* **原因**：调用端编译测试程序时，**遗漏了与 `spconv.dll` 一致的编译宏 `/DTV_ENABLE_HARDWARE_ACC` 以及链接库 `cudart.lib`**，导致 `tensorview` 头文件行为/状态不匹配并触发未捕获异常/运行时终止。
* **解决**：加上 `/DTV_ENABLE_HARDWARE_ACC`、`/DNOMINMAX` 以及 `cudart.lib` 重新编译：
  ```cmd
  cl /EHsc /O2 /std:c++17 /MD /DTV_ENABLE_HARDWARE_ACC /DNOMINMAX ^
    /I..\spconv_export\include /I..\spconv_export\cumm\include ^
    /I"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\include" ^
    test1.cpp /link D:\b\src\spconv.lib ^
    "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\lib\x64\cudart.lib" ^
    /OUT:test_smoke.exe
  ```
  验证输出：
  ```text
  Compiled CUDA version: 11.8
  GPU tensor allocated ok.
  Tensor shape: 4x4, first val: 0
  ```

---

## 四、部署依赖与打包体积说明

通过 `dumpbin /dependents D:\b\src\spconv.dll` 确认，发布到只装了显卡驱动的干净 Win11 电脑时，**无需安装 CUDA Toolkit**，只需随程序打包以下非系统 DLL：

1. `spconv.dll`（约 **97.7 MB**，其中 `.nv_fatb` 单架构 `sm_89` 内核约占 86.8 MB）
2. `cudart64_110.dll`（约 **0.5 MB**，位于 CUDA `bin` 目录）
3. `cublasLt64_11.dll`（约 **300–500 MB**，真正的大头，位于 CUDA `bin` 目录）
4. `MSVCP140.dll` / `VCRUNTIME140.dll` / `VCRUNTIME140_1.dll`（目标机安装 VC++ 2015–2022 Redistributable x64 即可）

> **注意**：`spconv.exp` 和 `spconv.lib` 仅用于二次开发编译链接，不需要随程序分发；`api-ms-win-crt-*.dll` 与 `KERNEL32.dll` 为 Windows 系统自带，不要打包。
# NativeMaliMetal

> **Language**: 简体中文 | [English](en/README.md)

面向 ARM **Immortalis-G925 MC16**（Mali Valhall / CSF `PAN_ARCH=13`，`GPU_ID=0xd8300015`，小米玄戒 XRING O1）的原生 Darwin `arm64e` Metal V2 图形驱动与着色器编译栈（`NativeMaliMetalV2.bundle`），零运行时 Vulkan / `metal2vulkan` / `libLLVM` 依赖，已折叠合并 `v3.2` 与 `Wave 2.9q..3.0h` 通用性能优化（360° 竖屏旋转修复、P1-1..P1-4 流畅度优化、Defect A2 队列同步、M1/M2 防闪屏、1 MiB WC 小缓冲 slab 子分配器与 CB 热路径优化）。

## 架构分层

```text
iPadOS 27.0.1 (arm64e) NativeMaliMetalV2.bundle
  ├─ objc/NativeMaliMetalV2/   ObjC++ Metal 前端（MH_BUNDLE，128 项/192 MiB OOM 感知 IOSurface LRU）
  ├─ runtime/                  计划层、BO 复用池（6×96 MiB 大 BO）、双行 4:2:0 NEON YCbCr 与 XringMali 后端
  ├─ cache/                    .nmvalhall 二进制管线缓存（format_version=7 / abi_version=11）
  ├─ csf-mali/                 Mali CSF v13 命令流发射器（csf_mali_v13.c，经 libpandecode-arch-v13 验证）
  ├─ compiler/ & air-to-nir/   Apple AIR / .metallib -> NIR -> Mali Valhall v13 离线/在线编译链
  └─ Kernel Wire ABI           XringMaliCsf（UniXNU-xring-o1-common）AGXAccelerator 通道
```

详细架构、CSF v13 契约与优化演进见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

## 目录结构

| 目录 | 职责 |
| --- | --- |
| `air-to-nir/` | Apple `.metallib` / AIR Bitcode 解析与 NIR 翻译 |
| `compiler/` | AIR → NIR → Valhall v13 后端编译管线与单测 |
| `csf-mali/` | Mali CSF v13 描述符、指令流与 blit 内核发射器 |
| `runtime/` | 资源/BO 生命周期、IOSurface LRU、双行 4:2:0 NEON YCbCr 与 XringMaliCsf 传输层 |
| `cache/` | `.nmvalhall`（v7 / ABI 11）管线持久化缓存 |
| `objc/NativeMaliMetalV2/` | `arm64e` ObjC++ Metal Bundle 前端与 `Info.plist` |
| `runner-ios/` | iPadOS 27 用户态冒烟测试工具 |
| `bench/` | `snapopt`、`v2`、`v3.2` 单元测试与微基准 |
| `tools/` | 参数化 Host TDD 与交叉构建脚本 |

## Host TDD 验证（Mesa Asserts-ON + ASan/UBSan + `libpandecode-arch-v13`）

运行前导出已开启断言的本地 Mesa 源码与编译目录环境变量：

```sh
export MESA_SRC_DIR=/path/to/mesa
export MESA_BUILD_DIR=/path/to/mesa-host-asserts
python3 -B tools/run_host_tdd.py
```

单测自动校验 11 项核心与回归套件（`test_mali_air_to_valhall`、`test_nm_valhall_cache`、`test_csf_mali_v13`、`test_nm_mali_runtime`、`test_snapopt_unit`、`test_metal_opt_v2`、`test_metal_opt_v32`、`test_wave29q_mali_portrait`、`test_wave30c_metal_smooth`、`test_wave30e_metal_queue_sync`、`test_wave30h_metal_opt`），并断言每个测试产物含 `__assert_fail` 且 `ldd` 零 Vulkan/PanVK/`metal2vulkan`/`libLLVM` 动态依赖。

## 关联仓库

- 设备仓库：[`liang1228/UniXNU-violin`](https://github.com/liang1228/UniXNU-violin)
- SoC 公共仓库（含 `XringMaliCsf` 内核驱动）：[`liang1228/UniXNU-xring-o1-common`](https://github.com/liang1228/UniXNU-xring-o1-common)
- UEFI 固件：[`liang1228/uefi-violin`](https://github.com/liang1228/uefi-violin)

## 许可证

`BSD-2-Clause-Patent` — 见 [LICENSE](LICENSE)。

# NativeMaliMetal 架构与 `v3.2` 优化规格

> **Language**: 简体中文 | [English](en/ARCHITECTURE.md)

## 1. 目标硬件与内核契约

- **GPU**：ARM Immortalis-G925 MC16（Mali Valhall / CSF `PAN_ARCH=13`，`GPU_ID=0xd8300015`）
- **内核驱动**：`UniXNU-xring-o1-common/drivers/XringMaliCsf`（`XringMaliCsf` v2 + `AGXAccelerator` 用户态通道）
- **页表与缓存红线**：
  - LPAE SMMU/GPU 页表必须设置 `SH=3`（Inner Shareable，根治 `PRJ-068` GPU 读旧页表/数据故障）；
  - XNU `IOConnectMapMemory64` 必须使用 `0x401u`（WriteCombine，根治 `PRJ-069`）；
  - 零运行时 Vulkan Loader / `metal2vulkan-runtime` / `libLLVM` 依赖，仅在构建期静态链接 Mesa NIR/Valhall 编译器归档。

## 2. 管线缓存契约（`.nmvalhall`）

- 版本锚点：`format_version = 7`、`abi_version = 11`。
- 缓存键覆盖芯片标识、着色器字节码摘要、函数常量、像素格式、采样数、资源布局与管线状态。

## 3. 已折叠的 `v3.2` 通用优化（无应用白名单分支）

1. **消除 `backboardd` / `WebKit.GPU` IOSurface BO 导入 LRU 抖动**：将运行期可配 `set_iosurface_idle_limits` 扩展至 `128 entries / 192 MiB`，并在 `import_host_bo()` 失败时触发 OOM 感知 `purge_idle_iosurface_bo_cache()` + 重试。
2. **视频流 YCbCr 与大 BO 回收池扩容**：`kYcbcrIdleMaxBytes` 提升至 `192 MiB`（可驻留 24 帧 1080P 视频帧零驱逐），大 BO（`4..32 MiB`）最佳适配回收池扩容至 `6 slots / 96 MiB` 且在 OOM 时优先清空。
3. **双行 4:2:0 色度复用 NEON 内核（`nm_mali_ycbcr8_convert_2x8px_420_neon`）**：每对亮度行 `(y, y+1)` 共享单次 4:2:0 色度加载与乘加运算，全矩阵/范围与单行 Q13 参考 100% 比特精确。
4. **CSF 命令流与 `libpandecode-arch-v13` 闭环**：全部 CSF v13 队列指令流均通过 Mesa `libpandecode-arch-v13` 解码自检与 ASan/UBSan 回归。

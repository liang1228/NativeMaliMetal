# NativeMaliMetal Architecture and `v3.2` Optimization Spec

> **Language**: [简体中文](../ARCHITECTURE.md) | English

## 1. Target Hardware & Kernel Contract

- **GPU**: ARM Immortalis-G925 MC16 (Mali Valhall / CSF `PAN_ARCH=13`, `GPU_ID=0xd8300015`).
- **Kernel Driver**: `UniXNU-xring-o1-common/drivers/XringMaliCsf` (`XringMaliCsf` v2 + `AGXAccelerator` transport).
- **Page-Table & Cache Invariants**:
  - LPAE GPU page tables require `SH=3` (Inner Shareable, fixing `PRJ-068`);
  - XNU `IOConnectMapMemory64` mappings require `0x401u` WriteCombine (`PRJ-069`);
  - Zero runtime Vulkan loader, `metal2vulkan-runtime`, or `libLLVM` dependencies; Mesa NIR/Valhall compiler archives are linked statically at build time.

## 2. Pipeline Cache Contract (`.nmvalhall`)

- Binary contract: `format_version = 7`, `abi_version = 11`.
- Keys include GPU identity, shader digest, function constants, attachment formats, sample count, resource bindings, and pipeline state.

## 3. Folded `v3.2` Universal Optimizations (Zero App-Specific Branches)

1. **Eliminate IOSurface `BO_IMPORT` LRU Thrash**: Expands `set_iosurface_idle_limits` to `128 entries / 192 MiB` with OOM-aware `purge_idle_iosurface_bo_cache()` + retry on `import_host_bo()` failure.
2. **Video-Stream YCbCr & Large-BO Pool Scaling**: Raises `kYcbcrIdleMaxBytes` to `192 MiB` and best-fit `4..32 MiB` large-BO recycle pool to `6 slots / 96 MiB` (drained first under OOM).
3. **Dual-Row 4:2:0 Chroma-Reuse NEON Kernel (`nm_mali_ycbcr8_convert_2x8px_420_neon`)**: Processes luma row pairs `(y, y+1)` per shared 4:2:0 chroma row, halving chroma loads and MACs bit-exact against the Q13 scalar reference.
4. **CSF v13 Verification**: Every command-stream test validates emitted CSF v13 descriptors through Mesa `libpandecode-arch-v13` under ASan/UBSan.

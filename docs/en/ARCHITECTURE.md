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

## 4. Folded `Wave 2.9q..3.0h` Upgrades (Format v7 / ABI v11 Preserved)

1. **`Wave 2.9q` 360-Degree Portrait Fix**: `NmBlitRot2DParams` + `nm_mali_make_rot_2d_params` 2D affine rotation blit covering 90/180/270-degree orientations with strict bounds checks.
2. **`Wave 3.0c` P1-1..P1-4 Smoothness**: Write-back shadow staging, `alloc_bo_uninit_with_oom_retry` tail-padding zeroing, read-only flags, and intra-batch `nop_l2` flush trimming.
3. **`Wave 3.0e` Defect A2 & `Wave 3.0g` M1/M2 Flicker Cure**: Ensures `run_sync` (`active_q == nullptr`) never releases queue-owned `arena_bo`; defers `fire_scheduled_handlers()` after `submit_batch()` + `sync_written_aliases()` + `surface_write_end()` with non-scanout PA0 fences.
4. **`Wave 3.0h` 1 MiB WC Small-Buffer Slab Suballocator & CB Hot-Path**: `NmSmallBufSlab` suballocates `<= 64 KiB` internal buffers across 9 power-of-two classes with 256B alignment, separate zero-init/uninit lanes, exact `used_buffer_vas_` completion tracking, lazy `WorkerBatchScratch`, and a 16-slot `RecordedCompute` recycler while preserving `.nmvalhall` Format v7 / ABI v11 compatibility.

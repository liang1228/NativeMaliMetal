# NativeMaliMetal

> **Language**: [简体中文](../README.md) | English

Native Darwin `arm64e` Metal V2 graphics driver and shader compiler stack (`NativeMaliMetalV2.bundle`) targeting ARM **Immortalis-G925 MC16** (Mali Valhall / CSF `PAN_ARCH=13`, `GPU_ID=0xd8300015`, Xiaomi XRING O1). Zero runtime Vulkan, `metal2vulkan`, or `libLLVM` dependency; folds `v3.2` and `Wave 2.9q..3.0h` universal optimizations (360-degree portrait fix, P1-1..P1-4 smoothness, Defect A2 queue sync, M1/M2 flicker cure, 1 MiB WC small-buffer slab suballocator, and CB hot-path trim) directly into source.

## Layered Architecture

```text
iPadOS 27.0.1 (arm64e) NativeMaliMetalV2.bundle
  ├─ objc/NativeMaliMetalV2/   ObjC++ Metal frontend (MH_BUNDLE, 128-entry / 192 MiB OOM-aware IOSurface LRU)
  ├─ runtime/                  Command planner, BO pool (6x / 96 MiB large BOs), dual-row 4:2:0 NEON YCbCr & XringMali backend
  ├─ cache/                    .nmvalhall pipeline cache (format_version=7 / abi_version=11)
  ├─ csf-mali/                 Mali CSF v13 command stream emitter (csf_mali_v13.c, audited with libpandecode-arch-v13)
  ├─ compiler/ & air-to-nir/   Apple AIR / .metallib -> NIR -> Mali Valhall v13 compiler pipeline
  └─ Kernel Wire ABI           XringMaliCsf (UniXNU-xring-o1-common) AGXAccelerator transport
```

See [docs/en/ARCHITECTURE.md](../docs/en/ARCHITECTURE.md) for architecture details, CSF v13 contracts, and optimization notes.

## Host TDD Verification (Mesa Asserts-ON + ASan/UBSan + `libpandecode-arch-v13`)

Export paths to a local Mesa source checkout and host Mesa static build with asserts enabled:

```sh
export MESA_SRC_DIR=/path/to/mesa
export MESA_BUILD_DIR=/path/to/mesa-host-asserts
python3 -B tools/run_host_tdd.py
```

Runs all 11 core and regression suites (`test_mali_air_to_valhall`, `test_nm_valhall_cache`, `test_csf_mali_v13`, `test_nm_mali_runtime`, `test_snapopt_unit`, `test_metal_opt_v2`, `test_metal_opt_v32`, `test_wave29q_mali_portrait`, `test_wave30c_metal_smooth`, `test_wave30e_metal_queue_sync`, `test_wave30h_metal_opt`) and enforces `has_assert_fail == true` with zero runtime `vulkan`/`panvk`/`metal2vulkan`/`libLLVM` shared-library references.

## Related Repositories

- Device repository: [`liang1228/UniXNU-violin`](https://github.com/liang1228/UniXNU-violin)
- SoC repository (`XringMaliCsf` KMD): [`liang1228/UniXNU-xring-o1-common`](https://github.com/liang1228/UniXNU-xring-o1-common)
- UEFI firmware: [`liang1228/uefi-violin`](https://github.com/liang1228/uefi-violin)

## License

`BSD-2-Clause-Patent` — see [LICENSE](../LICENSE).

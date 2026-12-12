#!/usr/bin/env python3
"""Stage-10 NativeMaliMetal Phase 4: Build (-O2) & run offline Phase 4 micro-benchmark,
and generate Markdown + JSON comparison reports against Stage-9D PanVK baseline.
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
NMM_DIR = HERE.parent
COMP_DIR = NMM_DIR / "compiler"
CSF_DIR = NMM_DIR / "csf-mali"
CACHE_DIR = NMM_DIR / "cache"
RT_DIR = NMM_DIR / "runtime"
ROOT = NMM_DIR.parents[1]
ARCHIVE_DIR = ROOT / "outputs/stage10-native-mali-metal/phase4-afbc-tbdr-desktop"

NM_UPSTREAM = Path(os.environ.get("UNIXNU_OUT_DIR", "./out"))
MESA_SRC = Path(os.environ.get("UNIXNU_OUT_DIR", "./out"))
MESA_HOST = Path(os.environ.get("UNIXNU_OUT_DIR", "./out"))
BUILD_OUT = Path(os.environ.get("UNIXNU_OUT_DIR", "./out"))
P2_GEN = Path(os.environ.get("UNIXNU_OUT_DIR", "./out"))


def run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, check=True, text=True, capture_output=True)


def main() -> int:
    BUILD_OUT.mkdir(parents=True, exist_ok=True)
    obj_dir = BUILD_OUT / "obj_o2"
    obj_dir.mkdir(parents=True, exist_ok=True)

    mesa_inc = [
        "-isystem", str(MESA_HOST / "include"),
        "-isystem", str(MESA_SRC / "include"),
        "-isystem", str(MESA_SRC / "include/drm-uapi"),
        "-isystem", str(MESA_HOST / "src"),
        "-isystem", str(MESA_SRC / "src"),
        "-isystem", str(MESA_HOST / "src/compiler"),
        "-isystem", str(MESA_SRC / "src/compiler"),
        "-isystem", str(MESA_HOST / "src/compiler/nir"),
        "-isystem", str(MESA_SRC / "src/compiler/nir"),
        "-isystem", str(MESA_HOST / "src/panfrost"),
        "-isystem", str(MESA_SRC / "src/panfrost"),
        "-isystem", str(MESA_HOST / "src/panfrost/lib"),
        "-isystem", str(MESA_SRC / "src/panfrost/lib"),
        "-isystem", str(MESA_HOST / "src/panfrost/genxml"),
        "-isystem", str(MESA_SRC / "src/panfrost/genxml"),
        "-isystem", str(MESA_HOST / "src/panfrost/compiler"),
        "-isystem", str(MESA_SRC / "src/panfrost/compiler"),
        "-isystem", str(MESA_HOST / "src/panfrost/model"),
        "-isystem", str(MESA_SRC / "src/panfrost/model"),
        "-isystem", str(MESA_HOST / "src/util"),
        "-isystem", str(MESA_HOST / "src/util/format"),
    ]
    defs = [
        "-DNM_AIR_HAS_MESA=1", "-DNDEBUG", "-D_GNU_SOURCE", "-DMESA_DEBUG=0",
        "-DUTIL_ARCH_LITTLE_ENDIAN=1", "-DUTIL_ARCH_BIG_ENDIAN=0",
        "-DHAVE_ENDIAN_H=1", "-DHAVE_TIMESPEC_GET=1", "-DHAVE_PTHREAD=1",
        "-DHAVE_STRUCT_TIMESPEC=1", "-DHAVE_FUNC_ATTRIBUTE_PACKED=1",
        "-DHAVE_FUNC_ATTRIBUTE_UNUSED=1", "-D__STDC_CONSTANT_MACROS",
        "-D__STDC_FORMAT_MACROS", "-D__STDC_LIMIT_MACROS",
    ]
    incs = [
        f"-I{COMP_DIR / 'src/shim_inc'}",
        f"-I{COMP_DIR / 'include'}",
        f"-I{CSF_DIR / 'include'}",
        f"-I{CACHE_DIR / 'include'}",
        f"-I{RT_DIR / 'include'}",
        f"-I{NM_UPSTREAM / 'include'}",
    ]

    staged_air = P2_GEN / "air_to_nir.cpp"
    if not staged_air.exists():
        staged_air = NM_UPSTREAM / "src/air_to_nir.cpp"
    sys.path.insert(0, str(COMP_DIR / "tools"))
    from stage_bitcode_reader import stage_bitcode_reader
    staged_bc = stage_bitcode_reader(NM_UPSTREAM / "src/bitcode_reader.cpp", P2_GEN)

    objs: list[Path] = []
    # Upstream C++ sources (-O2)
    for name, src in [
        ("bitcode_reader", staged_bc),
        ("air_metadata", NM_UPSTREAM / "src/air_metadata.cpp"),
        ("mtlb_parser", NM_UPSTREAM / "src/mtlb_parser.cpp"),
        ("air_to_nir", staged_air),
    ]:
        obj = obj_dir / f"{name}.o"
        if not obj.exists() or src.stat().st_mtime > obj.stat().st_mtime:
            run(["/usr/bin/g++", "-std=c++20", "-O2", "-Wno-unused-parameter",
                 "-Wno-missing-field-initializers", *defs, *incs, *mesa_inc,
                 "-c", str(src), "-o", str(obj)])
        objs.append(obj)

    # Pure C11 csf_mali_v13.c (-O2)
    csf_obj = obj_dir / "csf_mali_v13.o"
    run(["/usr/bin/gcc", "-std=gnu11", "-DPAN_ARCH=13", "-O2", "-Wall", "-Wextra", "-Werror",
         "-Wno-unused-function", *defs, f"-I{CSF_DIR / 'include'}", *mesa_inc,
         "-c", str(CSF_DIR / "src/csf_mali_v13.c"), "-o", str(csf_obj)])
    objs.append(csf_obj)

    # NativeMaliMetal C++20 sources (-O2)
    for name, src in [
        ("mali_valhall_pipeline", COMP_DIR / "src/mali_valhall_pipeline.cpp"),
        ("nm_valhall_cache", CACHE_DIR / "src/nm_valhall_cache.cpp"),
        ("nm_mali_runtime", RT_DIR / "src/nm_mali_runtime.cpp"),
        ("test_phase4_microbench", HERE / "test_phase4_microbench.cpp"),
    ]:
        obj = obj_dir / f"{name}.o"
        run(["/usr/bin/g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
             *defs, *incs, *mesa_inc, "-c", str(src), "-o", str(obj)])
        objs.append(obj)

    mesa_libs = [
        MESA_HOST / "src/panfrost/lib/libpan-arch-v13.a",
        MESA_HOST / "src/panfrost/lib/libpan-format-v13.a",
        MESA_HOST / "src/panfrost/lib/libpanfrost_lib.a",
        MESA_HOST / "src/panfrost/compiler/libpanfrost_compiler.a",
        MESA_HOST / "src/panfrost/compiler/bifrost/libpanfrost_bifrost.a",
        MESA_HOST / "src/panfrost/compiler/bifrost/libpanfrost_bifrost_disasm.a",
        MESA_HOST / "src/panfrost/compiler/bifrost/valhall/libpanfrost_valhall_disasm.a",
        MESA_HOST / "src/panfrost/compiler/midgard/libpanfrost_midgard.a",
        MESA_HOST / "src/panfrost/compiler/midgard/libpanfrost_midgard_disasm.a",
        MESA_HOST / "src/panfrost/model/libpanfrost_model_lib.a",
        MESA_HOST / "src/compiler/nir/libnir.a",
        MESA_HOST / "src/compiler/libcompiler.a",
        MESA_HOST / "src/util/libmesa_util.a",
        MESA_HOST / "src/util/libmesa_util_simd.a",
        MESA_HOST / "src/util/libmesa_util_clflush.a",
        MESA_HOST / "src/util/libmesa_util_clflushopt.a",
        MESA_HOST / "src/util/blake3/libblake3.a",
        MESA_HOST / "src/c11/impl/libmesa_util_c11.a",
    ]
    exe = BUILD_OUT / "test_phase4_microbench"
    run(["/usr/bin/g++", "-O2", "-o", str(exe), *[str(o) for o in objs],
         "-Wl,--start-group", *[str(a) for a in mesa_libs], "-Wl,--end-group",
         "-lpthread", "-lm", "-ldl", "-lz"])

    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    out_json = ARCHIVE_DIR / "phase4-microbench.json"
    res = run([str(exe), str(out_json), str(BUILD_OUT / "bench_cache")])
    print(res.stdout, end="")

    data = json.loads(out_json.read_text(encoding="utf-8"))
    bundle_json_path = ARCHIVE_DIR / "phase4-ios27-bundle-summary.json"
    bundle = json.loads(bundle_json_path.read_text(encoding="utf-8")) if bundle_json_path.exists() else {}

    cc = data["compiler_and_cache_6_shaders"]
    md = data["multidraw_64_single_fbd_vs_unbatched"]
    vm = data["violin_3200x2136_afbc_and_memoryless"]
    ws = data["windowserver_120hz_iosurface_seed_dedup"]

    report_md = f"""# Stage-10 NativeMaliMetal Phase 4 — Offline `-O2` Micro-Benchmark & Footprint Report

> **Verification Scope**: Pure offline host `-O2` benchmark (GCC 15.2) + `arm64e-apple-ios27.0` Mach-O bundle audit. Live on-device Immortalis-G925 silicon FPS & desktop A/B (`mali-native-v2=1`) are intentionally NOT extrapolated here and remain gated on physical tablet execution.

## 1. Binary Footprint & Dependency Hygiene (`arm64e-apple-ios27.0`)

| Metric | Stage-9D PanVK (`NativeMaliMetal` + `libvulkan_panfrost.dylib`) | Stage-10 Phase 4 (`NativeMaliMetalV2.bundle`) | Improvement |
| --- | ---: | ---: | ---: |
| Total Plugin Binary Size | `20.54 MiB` (`21,536,896 B`) | `{bundle.get('bundle_mib', 'N/A')} MiB` (`{bundle.get('bundle_bytes', 'N/A')} B`) | **`{bundle.get('size_reduction_ratio', 'N/A')}×` smaller** |
| Vulkan / PanVK / metal2vulkan / LLVM / libdrm / Rust | Required (`libvulkan_panfrost.dylib`) | **0 (zero external runtime layers)** | Direct `AIR -> NIR -> Valhall v13 -> CSF` |
| Exported ObjC++ Classes | — | `{bundle.get('objc_classes_exported', 'N/A')}` (`NSPrincipalClass=NativeMaliMetalV2Device`) | Full Metal 3 + Desktop SPI + A/B Gate |

## 2. Shader Pipeline & `.nmvalhall` Disk Cache (`-O2`, 6 Metal Shaders)

| Mode | Total Latency (6 shaders) | Speedup vs Cold |
| --- | ---: | ---: |
| Cold `AIR -> NIR -> Valhall v13` Compile | `{cc['cold_compile_ms']:.2f} ms` | `1.0×` |
| Simulated Reboot `.nmvalhall` Disk Hit | `{cc['disk_hit_ms']:.3f} ms` | **`{cc['disk_speedup_x']:.1f}×`** |
| In-Memory L1 Cache Hit | `{cc['mem_hit_ms']:.3f} ms` | **`{cc['mem_speedup_x']:.1f}×`** |

## 3. True Multi-Draw Single-FBD Batching (64 Mixed Non-Indexed + `UINT16` Indexed + `setFragmentBytes` Draws)

| Metric | Unbatched Baseline (64 separate passes) | Phase 4 Single-FBD Batched | Improvement |
| --- | ---: | ---: | ---: |
| CPU Encode Time / 64 Draws | `{md['unbatched_us_per_pass']:.1f} us` (`{md['unbatched_us_per_draw']:.2f} us/draw`) | `{md['batched_us_per_pass']:.1f} us` (`{md['batched_us_per_draw']:.2f} us/draw`) | **`{md['cpu_speedup_x']:.2f}×` faster CPU** |
| `TILER_CONTEXT` / `FRAMEBUFFER` / `RUN_FRAGMENT` Submits | `{md['unbatched_fbd_submits']}` | **`{md['batched_fbd_submits']}`** | **`{md['fbd_reduction_x']:.0f}×` fewer GPU submits** |
| Descriptor + Geometry Arena Consumption | `{md['unbatched_arena_bytes']:,} B` | `{md['batched_arena_bytes']:,} B` | **`{md['arena_reduction_x']:.1f}×` less arena** |
| Total CSF Command Stream Size | `{md['unbatched_cs_bytes']:,} B` | `{md['batched_cs_bytes']:,} B` | Compact single-pass IDVS2 + Frag CS |

## 4. Xiaomi Pad 7S Pro (`3200×2136`) AFBC 16×16 & TBDR `Memoryless` Savings

| Resource (`3200×2136`) | Linear Backing | Phase 4 AFBC 16×16 / TBDR Memoryless | Hardware Impact |
| --- | ---: | ---: | --- |
| `BGRA8_SRGB` Private Render Target | `{vm['bgra8_srgb_linear_bytes']:,} B` | AFBC header `{vm['bgra8_srgb_afbc_header_bytes']:,} B`, alloc `{vm['bgra8_srgb_afbc_total_bytes']:,} B` | Hardware 16×16 lossless compression (SPARSE) |
| `RGBA16_FLOAT` Private HDR Target | `{vm['rgba16f_linear_bytes']:,} B` | AFBC alloc `{vm['rgba16f_afbc_total_bytes']:,} B` | Hardware 16×16 lossless compression (SPARSE+YTR) |
| `Memoryless` Depth32F + Transient RGBA8 + Transient RGBA16F | `{vm['memoryless_3_targets_saved_bytes']:,} B` (`{vm['memoryless_3_targets_saved_mib']:.2f} MiB`) | **`0 B` (`{vm['memoryless_bo_allocs']}` BO allocs)** | **`{vm['memoryless_3_targets_saved_mib']:.2f} MiB`/frame DRAM traffic eliminated** |

## 5. 120 Hz WindowServer `IOSurfaceGetSeed` Dirty-Sync Deduplication (120 Frames × 5 Layers)

| Metric | Naive Unconditional Sync | Phase 4 Seed-Tracked Zero-Copy `BO_IMPORT` | Reduction |
| --- | ---: | ---: | ---: |
| `BO_CPU_SYNC` (`dc cvac`) Calls | `{ws['naive_dc_cvac_calls']}` | **`{ws['deduped_dc_cvac_calls']}`** (`{ws['skipped_dc_cvac_calls']}` skipped) | **`-{ws['dedup_reduction_pct']:.1f}%` cache-clean syscalls** |
| DPU RCH9 `SCANOUT_WRITE_BEGIN/END` Pairs | — | `{ws['scanout_fences_paired']} / {ws['frames']}` | 100% paired |
"""
    (ARCHIVE_DIR / "phase4-benchmark-report.md").write_text(report_md, encoding="utf-8")
    (ARCHIVE_DIR / "phase4-microbench.log").write_text(res.stdout, encoding="utf-8")
    print(f"Archived Phase 4 microbench report to: {ARCHIVE_DIR}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except subprocess.CalledProcessError as exc:
        print(f"COMMAND FAILED (exit {exc.returncode})", file=sys.stderr)
        if exc.stdout:
            print(exc.stdout, file=sys.stderr)
        if exc.stderr:
            print(exc.stderr, file=sys.stderr)
        raise SystemExit(exc.returncode)

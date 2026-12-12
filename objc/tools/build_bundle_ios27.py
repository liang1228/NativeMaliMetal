#!/usr/bin/env python3
"""Stage-10 NativeMaliMetal Phase 3:
Cross-compile complete zero-Vulkan / zero-Rust-FFI ObjC++ Metal 3 Plugin Bundle
(NativeMaliMetalV2.bundle) for iPadOS 27 arm64e-apple-ios27.0 and audit Mach-O hygiene.
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
OBJC_DIR = HERE.parent
NMM_DIR = OBJC_DIR.parent
COMP_DIR = NMM_DIR / "compiler"
CSF_DIR = NMM_DIR / "csf-mali"
CACHE_DIR = NMM_DIR / "cache"
RT_DIR = NMM_DIR / "runtime"
RUNNER_DIR = NMM_DIR / "runner-ios"
ROOT = NMM_DIR.parents[1]
ABI_DIR = ROOT / "source/UniXNU-xring-o1-common/drivers/XringMaliCsf"
ARCHIVE_DIR = ROOT / "outputs/stage10-native-mali-metal/phase3-cache-runtime-objc"
ARCHIVE_P4_DIR = ROOT / "outputs/stage10-native-mali-metal/phase4-afbc-tbdr-desktop"

NM_UPSTREAM = Path(os.environ.get("UNIXNU_OUT_DIR", "./out"))
MESA_SRC = Path(os.environ.get("UNIXNU_OUT_DIR", "./out"))
MESA_IOS = Path(os.environ.get("UNIXNU_OUT_DIR", "./out"))
CC_IOS = Path(os.environ.get("UNIXNU_OUT_DIR", "./out"))
CXX_IOS = Path(os.environ.get("UNIXNU_OUT_DIR", "./out"))
OTOOL = Path(os.environ.get("UNIXNU_OUT_DIR", "./out"))
NM_BIN = Path(os.environ.get("UNIXNU_OUT_DIR", "./out"))
BUILD_OUT = Path(os.environ.get("UNIXNU_OUT_DIR", "./out"))
P2_IOS_OBJ = Path(os.environ.get("UNIXNU_OUT_DIR", "./out"))


def run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, check=True, text=True, capture_output=True)


def needs_rebuild(src: Path, obj: Path, deps: list[Path]) -> bool:
    if not obj.exists():
        return True
    om = obj.stat().st_mtime
    if src.stat().st_mtime > om:
        return True
    return any(d.exists() and d.stat().st_mtime > om for d in deps)


def main() -> int:
    for p in (NM_UPSTREAM, MESA_SRC, MESA_IOS, CC_IOS, CXX_IOS, ABI_DIR):
        if not p.exists():
            print(f"ERROR: missing prerequisite: {p}", file=sys.stderr)
            return 2

    BUILD_OUT.mkdir(parents=True, exist_ok=True)
    obj_dir = BUILD_OUT / "obj_arm64e"
    obj_dir.mkdir(parents=True, exist_ok=True)
    gen_dir = BUILD_OUT / "gen"
    gen_dir.mkdir(parents=True, exist_ok=True)

    staged_air = gen_dir / "air_to_nir.cpp"
    src_air = NM_UPSTREAM / "src/air_to_nir.cpp"
    if not staged_air.exists() or src_air.stat().st_mtime > staged_air.stat().st_mtime:
        shutil.copy2(src_air, staged_air)
    sys.path.insert(0, str(COMP_DIR / "tools"))
    from stage_bitcode_reader import stage_bitcode_reader
    staged_bc = stage_bitcode_reader(NM_UPSTREAM / "src/bitcode_reader.cpp", gen_dir)

    mesa_inc = [
        "-isystem", str(MESA_IOS / "include"),
        "-isystem", str(MESA_SRC / "include"),
        "-isystem", str(MESA_SRC / "include/drm-uapi"),
        "-isystem", str(MESA_IOS / "src"),
        "-isystem", str(MESA_SRC / "src"),
        "-isystem", str(MESA_IOS / "src/compiler"),
        "-isystem", str(MESA_SRC / "src/compiler"),
        "-isystem", str(MESA_IOS / "src/compiler/nir"),
        "-isystem", str(MESA_SRC / "src/compiler/nir"),
        "-isystem", str(MESA_IOS / "src/panfrost"),
        "-isystem", str(MESA_SRC / "src/panfrost"),
        "-isystem", str(MESA_IOS / "src/panfrost/lib"),
        "-isystem", str(MESA_SRC / "src/panfrost/lib"),
        "-isystem", str(MESA_IOS / "src/panfrost/genxml"),
        "-isystem", str(MESA_SRC / "src/panfrost/genxml"),
        "-isystem", str(MESA_IOS / "src/panfrost/compiler"),
        "-isystem", str(MESA_SRC / "src/panfrost/compiler"),
        "-isystem", str(MESA_IOS / "src/panfrost/compiler/bifrost"),
        "-isystem", str(MESA_SRC / "src/panfrost/compiler/bifrost"),
        "-isystem", str(MESA_IOS / "src/panfrost/model"),
        "-isystem", str(MESA_SRC / "src/panfrost/model"),
        "-isystem", str(MESA_IOS / "src/util"),
        "-isystem", str(MESA_IOS / "src/util/format"),
    ]
    common_defs = [
        "-D_DARWIN_C_SOURCE", "-DNM_AIR_HAS_MESA=1", "-DNDEBUG", "-DMESA_DEBUG=0",
        "-DUTIL_ARCH_LITTLE_ENDIAN=1", "-DUTIL_ARCH_BIG_ENDIAN=0",
        "-DHAVE_TIMESPEC_GET=1", "-DHAVE_PTHREAD=1", "-DHAVE_STRUCT_TIMESPEC=1",
        "-DHAVE_FUNC_ATTRIBUTE_PACKED=1", "-DHAVE_FUNC_ATTRIBUTE_UNUSED=1",
        "-D__STDC_CONSTANT_MACROS", "-D__STDC_FORMAT_MACROS", "-D__STDC_LIMIT_MACROS",
    ]
    inc_flags = [
        f"-I{COMP_DIR / 'src/shim_inc'}",
        f"-I{COMP_DIR / 'include'}",
        f"-I{CSF_DIR / 'include'}",
        f"-I{CACHE_DIR / 'include'}",
        f"-I{RT_DIR / 'include'}",
        f"-I{RUNNER_DIR / 'include'}",
        f"-I{ABI_DIR}",
        f"-I{NM_UPSTREAM / 'include'}",
    ]

    objs: list[Path] = []

    # Reuse unmodified upstream air-to-nir arm64e .o from Phase 2 if available, else build
    for name, src in [
        ("bitcode_reader", staged_bc),
        ("air_metadata", NM_UPSTREAM / "src/air_metadata.cpp"),
        ("mtlb_parser", NM_UPSTREAM / "src/mtlb_parser.cpp"),
        ("air_to_nir", staged_air),
    ]:
        p2o = P2_IOS_OBJ / f"{name}.o"
        obj = obj_dir / f"{name}.o"
        if p2o.exists() and not obj.exists():
            shutil.copy2(p2o, obj)
        if needs_rebuild(src, obj, [COMP_DIR / "src/shim_inc/air_to_nir_internal.hpp"]):
            run([str(CXX_IOS), "-std=c++20", "-O2", "-fPIC", "-Wno-unused-parameter",
                 "-Wno-missing-field-initializers", "-Wno-deprecated-declarations",
                 *common_defs, *inc_flags, *mesa_inc, "-c", str(src), "-o", str(obj)])
        objs.append(obj)

    # Strict Phase 1 compiler pipeline
    p1_src = COMP_DIR / "src/mali_valhall_pipeline.cpp"
    p1_obj = obj_dir / "mali_valhall_pipeline.o"
    if needs_rebuild(p1_src, p1_obj, [COMP_DIR / "include/nm_mali_compiler.h"]):
        run([str(CXX_IOS), "-std=c++20", "-O2", "-fPIC", "-Wall", "-Wextra", "-Werror",
             "-Wno-deprecated-declarations", *common_defs, *inc_flags, *mesa_inc,
             "-c", str(p1_src), "-o", str(p1_obj)])
    objs.append(p1_obj)

    # Strict Phase 2+3 pure C11 csf_mali_v13.c
    csf_src = CSF_DIR / "src/csf_mali_v13.c"
    csf_obj = obj_dir / "csf_mali_v13.o"
    if needs_rebuild(csf_src, csf_obj, [CSF_DIR / "include/nm_mali_csf.h"]):
        run([str(CC_IOS), "-std=gnu11", "-DPAN_ARCH=13", "-O2", "-fPIC", "-Wall", "-Wextra", "-Werror",
             "-Wno-unused-function", "-Wno-deprecated-declarations",
             *common_defs, f"-I{CSF_DIR / 'include'}", *mesa_inc,
             "-c", str(csf_src), "-o", str(csf_obj)])
    objs.append(csf_obj)

    # Strict Phase 3 .nmvalhall disk cache
    cache_src = CACHE_DIR / "src/nm_valhall_cache.cpp"
    cache_obj = obj_dir / "nm_valhall_cache.o"
    if needs_rebuild(cache_src, cache_obj, [CACHE_DIR / "include/nm_valhall_cache.hpp", COMP_DIR / "include/nm_mali_compiler.h"]):
        run([str(CXX_IOS), "-std=c++20", "-O2", "-fPIC", "-Wall", "-Wextra", "-Werror",
             "-Wno-deprecated-declarations", *common_defs, *inc_flags, *mesa_inc,
             "-c", str(cache_src), "-o", str(cache_obj)])
    objs.append(cache_obj)

    # Strict Phase 3 pure C++20 Metal 3 runtime
    rt_src = RT_DIR / "src/nm_mali_runtime.cpp"
    rt_obj = obj_dir / "nm_mali_runtime.o"
    rt_deps = [
        RT_DIR / "include/nm_mali_runtime.hpp",
        CSF_DIR / "include/nm_mali_csf.h",
        CSF_DIR / "include/nm_mali_csf_bridge.hpp",
        CSF_DIR / "include/nm_mali_blit_kernels.hpp",
        CACHE_DIR / "include/nm_valhall_cache.hpp",
    ]
    if needs_rebuild(rt_src, rt_obj, rt_deps):
        run([str(CXX_IOS), "-std=c++20", "-O2", "-fPIC", "-Wall", "-Wextra", "-Werror",
             "-Wno-deprecated-declarations", *common_defs, *inc_flags, *mesa_inc,
             "-c", str(rt_src), "-o", str(rt_obj)])
    objs.append(rt_obj)

    # Strict Phase 3 ObjC++ NativeMaliMetalV2.mm
    mm_src = OBJC_DIR / "NativeMaliMetalV2/NativeMaliMetalV2.mm"
    mm_obj = obj_dir / "NativeMaliMetalV2.o"
    mm_deps = rt_deps + [
        RT_DIR / "include/nm_mali_xring_backend.hpp",
        RUNNER_DIR / "include/xring_mali_transport.hpp",
        ABI_DIR / "XringMaliCsfABI.h",
    ]
    if needs_rebuild(mm_src, mm_obj, mm_deps):
        run([str(CXX_IOS), "-ObjC++", "-std=c++20", "-fobjc-arc", "-O2", "-fPIC",
             "-Wall", "-Wextra", "-Werror", "-Wno-deprecated-declarations",
             *common_defs, *inc_flags, *mesa_inc,
             "-c", str(mm_src), "-o", str(mm_obj)])
    objs.append(mm_obj)

    # Link ONLY v13 panfrost compiler/lib/nir static archives + Apple frameworks (ZERO Vulkan/PanVK/metal2vulkan/LLVM/libdrm/Rust!)
    mesa_libs = [
        MESA_IOS / "src/panfrost/lib/libpan-arch-v13.a",
        MESA_IOS / "src/panfrost/lib/libpan-format-v13.a",
        MESA_IOS / "src/panfrost/lib/libpanfrost_lib.a",
        MESA_IOS / "src/panfrost/compiler/libpanfrost_compiler.a",
        MESA_IOS / "src/panfrost/compiler/bifrost/libpanfrost_bifrost.a",
        MESA_IOS / "src/panfrost/compiler/bifrost/libpanfrost_bifrost_disasm.a",
        MESA_IOS / "src/panfrost/compiler/bifrost/valhall/libpanfrost_valhall_disasm.a",
        MESA_IOS / "src/panfrost/compiler/midgard/libpanfrost_midgard.a",
        MESA_IOS / "src/panfrost/compiler/midgard/libpanfrost_midgard_disasm.a",
        MESA_IOS / "src/panfrost/model/libpanfrost_model_lib.a",
        MESA_IOS / "src/compiler/nir/libnir.a",
        MESA_IOS / "src/compiler/libcompiler.a",
        MESA_IOS / "src/util/libmesa_util.a",
        MESA_IOS / "src/util/libmesa_util_simd.a",
        MESA_IOS / "src/util/blake3/libblake3.a",
        MESA_IOS / "src/c11/impl/libmesa_util_c11.a",
    ]
    bundle_dir = BUILD_OUT / "NativeMaliMetalV2.bundle"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    out_bin = bundle_dir / "NativeMaliMetalV2"
    shutil.copy2(OBJC_DIR / "NativeMaliMetalV2/Info.plist", bundle_dir / "Info.plist")

    run([
        str(CXX_IOS),
        "-bundle",
        "-Wl,-ios_version_min,27.0",
        "-Wl,-fixup_chains",
        "-Wl,-dead_strip",
        "-o", str(out_bin),
        *[str(o) for o in objs],
        *[str(a) for a in mesa_libs],
        "-framework", "Foundation",
        "-framework", "CoreFoundation",
        "-framework", "Metal",
        "-framework", "IOSurface",
        "-lobjc", "-lz", "-lm", "-lpthread",
    ])

    signed_with = "linker-adhoc"
    codesign = shutil.which("codesign")
    if codesign:
        run([codesign, "-f", "-s", "-", str(out_bin)])
        signed_with = f"{codesign} -f -s -"

    file_out = run(["file", str(out_bin)]).stdout.strip()
    hdr_out = run([str(OTOOL), "-hv", str(out_bin)]).stdout
    dylibs_out = run([str(OTOOL), "-L", str(out_bin)]).stdout
    exports_out = run([str(NM_BIN), "-gU", str(out_bin)]).stdout

    if "BUNDLE" not in hdr_out or "ARM64" not in hdr_out:
        print(f"ERROR: output is not an arm64e MH_BUNDLE!\n{hdr_out}", file=sys.stderr)
        return 3
    if "_OBJC_CLASS_$_NativeMaliMetalV2Device" not in exports_out:
        print("ERROR: missing exported NSPrincipalClass _OBJC_CLASS_$_NativeMaliMetalV2Device!", file=sys.stderr)
        return 3
    for req_sym in ("_nmv2_boot_arg_enabled", "_nmv2_boot_arg_disabled",
                    "_nmv2_should_handle_current_process", "_nmv2_format_telemetry_json"):
        if req_sym not in exports_out:
            print(f"ERROR: missing Phase 4b C export {req_sym}!", file=sys.stderr)
            return 3

    forbidden = ("vulkan", "panvk", "panfrost", "metal2vulkan", "freedreno", "ir3", "libllvm", "libdrm", "rust")
    for line in dylibs_out.splitlines():
        low = line.lower()
        for bad in forbidden:
            if bad in low:
                print(f"HYGIENE FAIL: forbidden dylib '{bad}' in {line}", file=sys.stderr)
                return 3

    objc_classes = [l.strip() for l in exports_out.splitlines() if "_OBJC_CLASS_$_" in l]
    stage9d_total = 11782464 + 9754432  # NativeMaliMetal + libvulkan_panfrost.dylib
    v2_bytes = out_bin.stat().st_size
    summary = {
        "phase": "stage10-phase4-ios27-objc-bundle",
        "bundle_binary_wsl": str(out_bin),
        "bundle_bytes": v2_bytes,
        "bundle_mib": round(v2_bytes / (1024 * 1024), 2),
        "stage9d_panvk_bundle_total_bytes": stage9d_total,
        "size_reduction_ratio": round(stage9d_total / max(v2_bytes, 1), 2),
        "principal_class": "NativeMaliMetalV2Device",
        "objc_classes_exported": len(objc_classes),
        "c_exports_verified": ["_nmv2_boot_arg_enabled", "_nmv2_boot_arg_disabled", "_nmv2_format_telemetry_json"],
        "boot_arg_ab_gate": "mali-native-v2=1 / mali-native-v2=0",
        "signed_with": signed_with,
        "dylibs_used": [l.strip() for l in dylibs_out.splitlines() if l.strip() and not l.strip().endswith(":")],
        "zero_vulkan_panvk_metal2vulkan_llvm_drm_rust_deps": True,
        "status": "BUILT_AND_VERIFIED_OFFLINE",
    }
    for adir in (ARCHIVE_DIR, ARCHIVE_P4_DIR):
        adir.mkdir(parents=True, exist_ok=True)
        (adir / "bundle-macho-header.txt").write_text(file_out + "\n" + hdr_out, encoding="utf-8")
        (adir / "bundle-dylibs.txt").write_text(dylibs_out, encoding="utf-8")
        (adir / "bundle-objc-classes.txt").write_text("\n".join(objc_classes) + "\n", encoding="utf-8")
    (ARCHIVE_DIR / "phase3-ios27-bundle-summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (ARCHIVE_P4_DIR / "phase4-ios27-bundle-summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== ARM64E IOS27 NativeMaliMetalV2.bundle BUILD & HYGIENE PASS ===")
    print(f"Bundle:  {out_bin} ({v2_bytes} bytes / {v2_bytes / (1024*1024):.2f} MiB vs Stage-9D 20.54 MiB)")
    print(f"Header:\n{hdr_out.strip()}")
    print(f"Signed:  {signed_with}")
    print(f"ObjC++ Classes Exported ({len(objc_classes)}): {', '.join(c.split('_OBJC_CLASS_$_')[-1] for c in objc_classes)}")
    print("Dylibs:\n" + dylibs_out.strip())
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

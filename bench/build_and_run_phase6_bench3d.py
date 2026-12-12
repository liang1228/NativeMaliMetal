#!/usr/bin/env python3
"""Stage-10 NativeMaliMetal Phase 6 (P6-4):
1. Build (-O2) & run host nm_mali_bench3d with full libpandecode-arch-v13 verification
   (Shadow DepthBias + LINE_STRIP + GPU generateMipmaps + 4x MSAA Memoryless->MALI_MSAA_AVERAGE
    Resolve + ASTC 4x4 + Cube + 3D RGB9E5 + Indirect Draw + real 24A446 rgb_to_420f NV12).
2. Cross-compile & sign arm64e-apple-ios27.0 /usr/libexec/nm_mali_bench3d_ios27
   (ZERO Vulkan / PanVK / LLVM / libdrm / Rust dependencies).
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
NMM_DIR = HERE.parent
COMP_DIR = NMM_DIR / "compiler"
CSF_DIR = NMM_DIR / "csf-mali"
CACHE_DIR = NMM_DIR / "cache"
RT_DIR = NMM_DIR / "runtime"
RUNNER_DIR = NMM_DIR / "runner-ios"
ROOT = NMM_DIR.parents[1]
VIOLIN = ROOT / "source/UniXNU-violin"
ABI_DIR = ROOT / "source/UniXNU-xring-o1-common/drivers/XringMaliCsf"
ARCHIVE_DIR = ROOT / "outputs/stage10-native-mali-metal/phase6-combo-3d"

NM_UPSTREAM = Path(os.environ.get("UNIXNU_OUT_DIR", "./out"))
MESA_SRC = Path(os.environ.get("UNIXNU_OUT_DIR", "./out"))
MESA_HOST = Path(os.environ.get("UNIXNU_OUT_DIR", "./out"))
MESA_IOS = Path(os.environ.get("UNIXNU_OUT_DIR", "./out"))
CC_IOS = Path(os.environ.get("UNIXNU_OUT_DIR", "./out"))
CXX_IOS = Path(os.environ.get("UNIXNU_OUT_DIR", "./out"))
OTOOL = Path(os.environ.get("UNIXNU_OUT_DIR", "./out"))
STAGE8F = Path(os.environ.get("UNIXNU_OUT_DIR", "./out"))
LDID_HOST = STAGE8F / "host-ldid/ldid-host"
P2_GEN = Path(os.environ.get("UNIXNU_OUT_DIR", "./out"))
P3_IOS_OBJ = Path(os.environ.get("UNIXNU_OUT_DIR", "./out"))
BUILD_OUT = Path(os.environ.get("UNIXNU_OUT_DIR", "./out"))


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


def mesa_inc_flags(mesa_build: Path) -> list[str]:
    return [
        "-isystem", str(mesa_build / "include"),
        "-isystem", str(MESA_SRC / "include"),
        "-isystem", str(MESA_SRC / "include/drm-uapi"),
        "-isystem", str(mesa_build / "src"),
        "-isystem", str(MESA_SRC / "src"),
        "-isystem", str(mesa_build / "src/compiler"),
        "-isystem", str(MESA_SRC / "src/compiler"),
        "-isystem", str(mesa_build / "src/compiler/nir"),
        "-isystem", str(MESA_SRC / "src/compiler/nir"),
        "-isystem", str(mesa_build / "src/panfrost"),
        "-isystem", str(MESA_SRC / "src/panfrost"),
        "-isystem", str(mesa_build / "src/panfrost/lib"),
        "-isystem", str(MESA_SRC / "src/panfrost/lib"),
        "-isystem", str(mesa_build / "src/panfrost/genxml"),
        "-isystem", str(MESA_SRC / "src/panfrost/genxml"),
        "-isystem", str(mesa_build / "src/panfrost/compiler"),
        "-isystem", str(MESA_SRC / "src/panfrost/compiler"),
        "-isystem", str(mesa_build / "src/panfrost/compiler/bifrost"),
        "-isystem", str(MESA_SRC / "src/panfrost/compiler/bifrost"),
        "-isystem", str(mesa_build / "src/panfrost/model"),
        "-isystem", str(MESA_SRC / "src/panfrost/model"),
        "-isystem", str(mesa_build / "src/util"),
        "-isystem", str(mesa_build / "src/util/format"),
    ]


def build_and_run_host() -> dict:
    host_obj = BUILD_OUT / "obj_host_o2"
    host_obj.mkdir(parents=True, exist_ok=True)
    mesa_inc = mesa_inc_flags(MESA_HOST)
    defs = [
        "-DNM_BENCH3D_HOST_PANDECODE=1", "-DNM_AIR_HAS_MESA=1", "-DNDEBUG",
        "-D_GNU_SOURCE", "-DMESA_DEBUG=0", "-DUTIL_ARCH_LITTLE_ENDIAN=1",
        "-DUTIL_ARCH_BIG_ENDIAN=0", "-DHAVE_ENDIAN_H=1", "-DHAVE_TIMESPEC_GET=1",
        "-DHAVE_PTHREAD=1", "-DHAVE_STRUCT_TIMESPEC=1",
        "-DHAVE_FUNC_ATTRIBUTE_PACKED=1", "-DHAVE_FUNC_ATTRIBUTE_UNUSED=1",
        "-D__STDC_CONSTANT_MACROS", "-D__STDC_FORMAT_MACROS", "-D__STDC_LIMIT_MACROS",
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
    for name, src in [
        ("bitcode_reader", staged_bc),
        ("air_metadata", NM_UPSTREAM / "src/air_metadata.cpp"),
        ("mtlb_parser", NM_UPSTREAM / "src/mtlb_parser.cpp"),
        ("air_to_nir", staged_air),
    ]:
        obj = host_obj / f"{name}.o"
        if needs_rebuild(src, obj, [COMP_DIR / "src/shim_inc/air_to_nir_internal.hpp"]):
            run(["/usr/bin/g++", "-std=c++20", "-O2", "-Wno-unused-parameter",
                 "-Wno-missing-field-initializers", *defs, *incs, *mesa_inc,
                 "-c", str(src), "-o", str(obj)])
        objs.append(obj)

    csf_obj = host_obj / "csf_mali_v13.o"
    if needs_rebuild(CSF_DIR / "src/csf_mali_v13.c", csf_obj, [CSF_DIR / "include/nm_mali_csf.h"]):
        run(["/usr/bin/gcc", "-std=gnu11", "-DPAN_ARCH=13", "-O2", "-Wall", "-Wextra", "-Werror",
             "-Wno-unused-function", *defs, f"-I{CSF_DIR / 'include'}", *mesa_inc,
             "-c", str(CSF_DIR / "src/csf_mali_v13.c"), "-o", str(csf_obj)])
    objs.append(csf_obj)

    rt_deps = [
        COMP_DIR / "include/nm_mali_compiler.h",
        CSF_DIR / "include/nm_mali_csf.h",
        CSF_DIR / "include/nm_mali_csf_bridge.hpp",
        CSF_DIR / "include/nm_mali_blit_kernels.hpp",
        CACHE_DIR / "include/nm_valhall_cache.hpp",
        RT_DIR / "include/nm_mali_runtime.hpp",
    ]
    for name, src in [
        ("mali_valhall_pipeline", COMP_DIR / "src/mali_valhall_pipeline.cpp"),
        ("nm_valhall_cache", CACHE_DIR / "src/nm_valhall_cache.cpp"),
        ("nm_mali_runtime", RT_DIR / "src/nm_mali_runtime.cpp"),
        ("nm_mali_bench3d", HERE / "nm_mali_bench3d.cpp"),
    ]:
        obj = host_obj / f"{name}.o"
        if needs_rebuild(src, obj, rt_deps):
            run(["/usr/bin/g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
                 *defs, *incs, *mesa_inc, "-c", str(src), "-o", str(obj)])
        objs.append(obj)

    pandecode_libs = sorted((MESA_HOST / "src/panfrost/genxml").glob("libpandecode-arch-v*.a"))
    pan_arch_libs = sorted((MESA_HOST / "src/panfrost/lib").glob("libpan-arch-v*.a"))
    pan_fmt_libs = sorted((MESA_HOST / "src/panfrost/lib").glob("libpan-format-v*.a"))
    mesa_libs = [
        *pandecode_libs,
        MESA_HOST / "src/panfrost/genxml/libpanfrost_decode.a",
        *pan_arch_libs,
        *pan_fmt_libs,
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
    exe = BUILD_OUT / "nm_mali_bench3d_host"
    run(["/usr/bin/g++", "-O2", "-o", str(exe), *[str(o) for o in objs],
         "-Wl,--start-group", *[str(a) for a in mesa_libs], "-Wl,--end-group",
         "-lpthread", "-lm", "-ldl", "-lz"])

    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    out_json = ARCHIVE_DIR / "phase6-bench3d.json"
    dump_dir = BUILD_OUT / "pandecode"
    if dump_dir.exists():
        shutil.rmtree(dump_dir)
    res = run([str(exe), str(out_json), str(BUILD_OUT / "host_cache"), str(dump_dir), "20"])
    print(res.stdout, end="")
    return json.loads(out_json.read_text(encoding="utf-8"))


def build_ios27_arm64e() -> dict:
    ios_obj = BUILD_OUT / "obj_arm64e"
    ios_obj.mkdir(parents=True, exist_ok=True)
    mesa_inc = mesa_inc_flags(MESA_IOS)
    defs = [
        "-DNM_BENCH3D_IOS27_LIVE=1", "-D_DARWIN_C_SOURCE", "-DNM_AIR_HAS_MESA=1",
        "-DNDEBUG", "-DMESA_DEBUG=0", "-DUTIL_ARCH_LITTLE_ENDIAN=1",
        "-DUTIL_ARCH_BIG_ENDIAN=0", "-DHAVE_TIMESPEC_GET=1", "-DHAVE_PTHREAD=1",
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
        f"-I{RUNNER_DIR / 'include'}",
        f"-I{ABI_DIR}",
        f"-I{NM_UPSTREAM / 'include'}",
    ]

    # Reuse already-compiled arm64e core objects from phase3-ios27-bundle when up to date!
    objs: list[Path] = []
    core_names = [
        "bitcode_reader", "air_metadata", "mtlb_parser", "air_to_nir",
        "mali_valhall_pipeline", "csf_mali_v13", "nm_valhall_cache", "nm_mali_runtime",
    ]
    for cname in core_names:
        o = P3_IOS_OBJ / f"{cname}.o"
        assert o.is_file(), f"Missing arm64e core object {o}; run build_bundle_ios27.py first!"
        objs.append(o)

    bench_obj = ios_obj / "nm_mali_bench3d_ios27.o"
    deps = [
        RT_DIR / "include/nm_mali_runtime.hpp",
        RT_DIR / "include/nm_mali_xring_backend.hpp",
        RUNNER_DIR / "include/xring_mali_transport.hpp",
        COMP_DIR / "include/nm_mali_test_shaders.hpp",
        CSF_DIR / "include/nm_mali_csf.h",
        ABI_DIR / "XringMaliCsfABI.h",
    ]
    if needs_rebuild(HERE / "nm_mali_bench3d.cpp", bench_obj, deps):
        run([str(CXX_IOS), "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
             "-Wno-deprecated-declarations", *defs, *incs, *mesa_inc,
             "-c", str(HERE / "nm_mali_bench3d.cpp"), "-o", str(bench_obj)])
    objs.append(bench_obj)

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
    out_bin = BUILD_OUT / "nm_mali_bench3d_ios27"
    run([
        str(CXX_IOS),
        "-Wl,-ios_version_min,27.0",
        "-Wl,-fixup_chains",
        "-Wl,-dead_strip",
        "-o", str(out_bin),
        *[str(o) for o in objs],
        *[str(a) for a in mesa_libs],
        "-lz", "-lm", "-lpthread",
    ])
    out_bin.chmod(0o755)

    # Sign with ldid-host + platform-application & no-container entitlements
    spec_s8f = importlib.util.spec_from_file_location("s8f", VIOLIN / "scripts/stage8f/build_appsync_and_trollstore.py")
    s8f = importlib.util.module_from_spec(spec_s8f)
    spec_s8f.loader.exec_module(s8f)
    s8f.assert_arm64e_macho(out_bin)
    ldid_host = LDID_HOST if LDID_HOST.is_file() else s8f.build_host_ldid()
    ent_xml = (
        b'<?xml version="1.0" encoding="UTF-8"?>\n'
        b'<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" '
        b'"http://www.apple.com/DTDs/PropertyList-1.0.dtd">\n'
        b'<plist version="1.0"><dict>\n'
        b'  <key>platform-application</key><true/>\n'
        b'  <key>com.apple.private.security.no-container</key><true/>\n'
        b'</dict></plist>\n'
    )
    with tempfile.TemporaryDirectory(prefix="bench3d-sign-", dir=BUILD_OUT) as td:
        cs = s8f.sign_with_ldid(ldid_host, out_bin, "org.unixnu.violin.nm-mali-bench3d", ent_xml=ent_xml, work=Path(td))

    dylibs_out = run([str(OTOOL), "-L", str(out_bin)]).stdout
    forbidden = ("vulkan", "panvk", "panfrost", "metal2vulkan", "freedreno", "ir3", "libllvm", "libdrm", "rust")
    for line in dylibs_out.splitlines():
        low = line.lower()
        for bad in forbidden:
            assert bad not in low, f"HYGIENE FAIL: forbidden dylib '{bad}' in {line}"

    ios_info = {
        "binary_wsl": str(out_bin),
        "bytes": out_bin.stat().st_size,
        "mib": round(out_bin.stat().st_size / (1024 * 1024), 2),
        "cdhash": cs["cdhash"],
        "dylibs_used": [l.strip() for l in dylibs_out.splitlines() if l.strip() and not l.strip().endswith(":")],
        "zero_vulkan_panvk_llvm_drm_rust": True,
    }
    print(f"=== ARM64E IOS27 nm_mali_bench3d_ios27 PASS ({ios_info['mib']} MiB, cdhash={cs['cdhash']}) ===")
    print(dylibs_out.strip())
    return ios_info


def main() -> int:
    BUILD_OUT.mkdir(parents=True, exist_ok=True)
    host_data = build_and_run_host()
    ios_info = build_ios27_arm64e()
    host_data["ios27_arm64e"] = ios_info
    out_json = ARCHIVE_DIR / "phase6-bench3d.json"
    out_json.write_text(json.dumps(host_data, indent=2) + "\n", encoding="utf-8")
    print(f"Archived Phase 6 3D bench JSON -> {out_json}")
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

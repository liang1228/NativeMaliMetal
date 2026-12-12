#!/usr/bin/env python3
"""Stage-10 NativeMaliMetal Phase 2 Step 5:
Cross-compile Phase 1 AIR->Valhall v13 compiler + Phase 2 pure C11 csf-mali-v13 +
standalone iPadOS 27 arm64e EL0 XringMaliCsf hardware smoke runner.

Links ONLY against prebuilt arm64e-apple-ios27 Mesa panfrost/compiler + panfrost/lib + libnir archives
and system libSystem / libc++ (ZERO Vulkan, ZERO PanVK, ZERO metal2vulkan, ZERO freedreno, ZERO libLLVM).
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
RUNNER_DIR = HERE.parent
NMM_DIR = RUNNER_DIR.parent
COMP_DIR = NMM_DIR / "compiler"
CSF_DIR = NMM_DIR / "csf-mali"
ROOT = NMM_DIR.parents[1]
ABI_DIR = ROOT / "source/UniXNU-xring-o1-common/drivers/XringMaliCsf"
ARCHIVE_DIR = ROOT / "outputs/stage10-native-mali-metal/phase2-ios27-runner"

NM_UPSTREAM = Path(os.environ.get("UNIXNU_OUT_DIR", "./out"))
MESA_SRC = Path(os.environ.get("UNIXNU_OUT_DIR", "./out"))
MESA_IOS = Path(os.environ.get("UNIXNU_OUT_DIR", "./out"))
CC_IOS = Path(os.environ.get("UNIXNU_OUT_DIR", "./out"))
CXX_IOS = Path(os.environ.get("UNIXNU_OUT_DIR", "./out"))
OBJDUMP = Path("/usr/bin/llvm-objdump")
OTOOL = Path(os.environ.get("UNIXNU_OUT_DIR", "./out"))
BUILD_OUT = Path(os.environ.get("UNIXNU_OUT_DIR", "./out"))


def run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, check=True, text=True, capture_output=True)


def needs_rebuild(src: Path, obj: Path, deps: list[Path]) -> bool:
    if not obj.exists():
        return True
    omtime = obj.stat().st_mtime
    if src.stat().st_mtime > omtime:
        return True
    return any(d.exists() and d.stat().st_mtime > omtime for d in deps)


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

    staged_air_to_nir = gen_dir / "air_to_nir.cpp"
    src_air_to_nir = NM_UPSTREAM / "src/air_to_nir.cpp"
    if not staged_air_to_nir.exists() or src_air_to_nir.stat().st_mtime > staged_air_to_nir.stat().st_mtime:
        shutil.copy2(src_air_to_nir, staged_air_to_nir)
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
        "-D_DARWIN_C_SOURCE",
        "-DNM_AIR_HAS_MESA=1",
        "-DNDEBUG",
        "-DMESA_DEBUG=0",
        "-DUTIL_ARCH_LITTLE_ENDIAN=1",
        "-DUTIL_ARCH_BIG_ENDIAN=0",
        "-DHAVE_TIMESPEC_GET=1",
        "-DHAVE_PTHREAD=1",
        "-DHAVE_STRUCT_TIMESPEC=1",
        "-DHAVE_FUNC_ATTRIBUTE_PACKED=1",
        "-DHAVE_FUNC_ATTRIBUTE_UNUSED=1",
        "-D__STDC_CONSTANT_MACROS",
        "-D__STDC_FORMAT_MACROS",
        "-D__STDC_LIMIT_MACROS",
    ]
    comp_inc = [
        f"-I{COMP_DIR / 'src/shim_inc'}",
        f"-I{COMP_DIR / 'include'}",
        f"-I{CSF_DIR / 'include'}",
        f"-I{RUNNER_DIR / 'include'}",
        f"-I{ABI_DIR}",
        f"-I{NM_UPSTREAM / 'include'}",
    ]
    opt_flags = ["-O2", "-fno-exceptions"]

    objs: list[Path] = []
    upstream_cpp = [
        ("bitcode_reader", staged_bc),
        ("air_metadata", NM_UPSTREAM / "src/air_metadata.cpp"),
        ("mtlb_parser", NM_UPSTREAM / "src/mtlb_parser.cpp"),
        ("air_to_nir", staged_air_to_nir),
    ]
    for name, src in upstream_cpp:
        obj = obj_dir / f"{name}.o"
        if needs_rebuild(src, obj, [COMP_DIR / "src/shim_inc/air_to_nir_internal.hpp"]):
            run([str(CXX_IOS), "-std=c++20", "-O2", "-Wno-unused-parameter", "-Wno-missing-field-initializers",
                 "-Wno-deprecated-declarations", *common_defs, *comp_inc, *mesa_inc,
                 "-c", str(src), "-o", str(obj)])
        objs.append(obj)

    p1_src = COMP_DIR / "src/mali_valhall_pipeline.cpp"
    p1_obj = obj_dir / "mali_valhall_pipeline.o"
    if needs_rebuild(p1_src, p1_obj, [COMP_DIR / "include/nm_mali_compiler.h"]):
        run([str(CXX_IOS), "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
             "-Wno-deprecated-declarations", *common_defs, *comp_inc, *mesa_inc,
             "-c", str(p1_src), "-o", str(p1_obj)])
    objs.append(p1_obj)

    csf_src = CSF_DIR / "src/csf_mali_v13.c"
    csf_obj = obj_dir / "csf_mali_v13.o"
    if needs_rebuild(csf_src, csf_obj, [CSF_DIR / "include/nm_mali_csf.h"]):
        run([str(CC_IOS), "-std=gnu11", "-DPAN_ARCH=13", "-O2", "-Wall", "-Wextra", "-Werror",
             "-Wno-unused-function", "-Wno-deprecated-declarations",
             *common_defs, f"-I{CSF_DIR / 'include'}", *mesa_inc,
             "-c", str(csf_src), "-o", str(csf_obj)])
    objs.append(csf_obj)

    runner_src = RUNNER_DIR / "src/nm_mali_smoke_ios27.cpp"
    runner_obj = obj_dir / "nm_mali_smoke_ios27.o"
    if needs_rebuild(runner_src, runner_obj, [
        COMP_DIR / "include/nm_mali_compiler.h",
        COMP_DIR / "include/nm_mali_test_shaders.hpp",
        CSF_DIR / "include/nm_mali_csf.h",
        CSF_DIR / "include/nm_mali_csf_bridge.hpp",
        RUNNER_DIR / "include/xring_mali_transport.hpp",
        ABI_DIR / "XringMaliCsfABI.h",
    ]):
        run([str(CXX_IOS), "-std=c++20", *opt_flags, "-Wall", "-Wextra", "-Werror",
             "-Wno-deprecated-declarations", *common_defs, *comp_inc, *mesa_inc,
             "-c", str(runner_src), "-o", str(runner_obj)])
    objs.append(runner_obj)

    # Link ONLY v13 panfrost libs + panfrost compiler + libnir + mesa_util (NO Vulkan, NO PanVK, NO libdrm)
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
    missing = [str(x) for x in mesa_libs if not x.is_file()]
    if missing:
        print("ERROR: missing arm64e Mesa static archives:", missing, file=sys.stderr)
        return 2

    out_bin = BUILD_OUT / "nm_mali_smoke_ios27"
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

    # Ad-hoc sign with ldid or codesign if available (required for iPadOS 27 execution)
    signed_with = "linker-adhoc"
    ldid = shutil.which("ldid")
    codesign = shutil.which("codesign")
    if ldid:
        run([ldid, "-S", str(out_bin)])
        signed_with = ldid
    elif codesign:
        try:
            run([codesign, "-f", "-s", "-", str(out_bin)])
            signed_with = f"{codesign} -f -s -"
        except subprocess.CalledProcessError:
            pass

    # Inspect Mach-O header, arch, and dynamic library hygiene
    file_out = run(["file", str(out_bin)]).stdout.strip()
    dylibs_out = run([str(OTOOL), "-L", str(out_bin)]).stdout if OTOOL.exists() else run([str(OBJDUMP), "--macho", "--dylibs-used", str(out_bin)]).stdout
    priv_hdr = run([str(OTOOL), "-hv", str(out_bin)]).stdout if OTOOL.exists() else run([str(OBJDUMP), "--macho", "--private-headers", str(out_bin)]).stdout
    lc_out = run([str(OBJDUMP), "--macho", "--private-headers", str(out_bin)]).stdout if OBJDUMP.exists() else priv_hdr

    if "arm64e" not in file_out.lower() and "arm64e" not in priv_hdr.lower() and "arm64e" not in lc_out.lower():
        print(f"ERROR: output binary is not arm64e Mach-O!\nfile: {file_out}\nhdr: {priv_hdr}", file=sys.stderr)
        return 3

    forbidden = ("vulkan", "panvk", "panfrost", "metal2vulkan", "freedreno", "ir3", "libllvm", "libdrm")
    for line in dylibs_out.splitlines():
        low = line.lower()
        for bad in forbidden:
            if bad in low:
                print(f"HYGIENE FAIL: forbidden dylib '{bad}' in: {line}", file=sys.stderr)
                return 3

    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    (ARCHIVE_DIR / "macho-file.txt").write_text(file_out + "\n" + priv_hdr, encoding="utf-8")
    (ARCHIVE_DIR / "macho-dylibs.txt").write_text(dylibs_out, encoding="utf-8")
    (ARCHIVE_DIR / "macho-headers.txt").write_text(lc_out, encoding="utf-8")

    summary = {
        "phase": "stage10-phase2-ios27-arm64e-runner",
        "binary_path_wsl": str(out_bin),
        "binary_bytes": out_bin.stat().st_size,
        "file_output": file_out,
        "signed_with": signed_with,
        "dylibs_used": [l.strip() for l in dylibs_out.splitlines() if l.strip() and not l.strip().endswith(":")],
        "zero_vulkan_panvk_llvm_drm_deps": True,
        "status": "BUILT_AND_VERIFIED_OFFLINE",
    }
    (ARCHIVE_DIR / "phase2-ios27-summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== ARM64E IOS27 RUNNER BUILD & HYGIENE PASS ===")
    print(f"Binary: {out_bin} ({out_bin.stat().st_size} bytes)")
    print(f"File:   {file_out}")
    print(f"Signed: {signed_with}")
    print("Dylibs:\n" + dylibs_out.strip())
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except subprocess.CalledProcessError as exc:
        print(f"COMMAND FAILED (exit {exc.returncode}): {exc.cmd}", file=sys.stderr)
        if exc.stdout:
            print("--- STDOUT ---\n" + exc.stdout, file=sys.stderr)
        if exc.stderr:
            print("--- STDERR ---\n" + exc.stderr, file=sys.stderr)
        raise SystemExit(exc.returncode)

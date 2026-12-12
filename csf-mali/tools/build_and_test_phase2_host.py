#!/usr/bin/env python3
"""Stage-10 NativeMaliMetal Phase 2 Host Gate:
Build and verify pure C11 csf-mali-v13 emitter + Phase 1 AIR->Valhall v13 compiler
against Mesa official libpan-arch-v13.a & libpandecode-arch-v13.a under
-Wall -Wextra -Werror -fsanitize=address,undefined (ZERO Vulkan/PanVK/metal2vulkan/LLVM/ir3).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
CSF_DIR = HERE.parent
NMM_DIR = CSF_DIR.parent
COMP_DIR = NMM_DIR / "compiler"
ROOT = NMM_DIR.parents[1]
ARCHIVE_DIR = ROOT / "outputs/stage10-native-mali-metal/phase2-csf-mali-v13"

NM_UPSTREAM = Path(os.environ.get("UNIXNU_OUT_DIR", "./out"))
MESA_SRC = Path(os.environ.get("UNIXNU_OUT_DIR", "./out"))
MESA_BUILD = Path(os.environ.get("UNIXNU_OUT_DIR", "./out"))
PHASE1_OUT = Path(os.environ.get("UNIXNU_OUT_DIR", "./out"))
BUILD_OUT = Path(os.environ.get("UNIXNU_OUT_DIR", "./out"))


def run(cmd: list[str], env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, check=True, text=True, capture_output=True, env=env)


def needs_rebuild(src: Path, obj: Path, deps: list[Path]) -> bool:
    if not obj.exists():
        return True
    omtime = obj.stat().st_mtime
    if src.stat().st_mtime > omtime:
        return True
    return any(d.exists() and d.stat().st_mtime > omtime for d in deps)


def main() -> int:
    for p in (NM_UPSTREAM, MESA_SRC, MESA_BUILD):
        if not p.exists():
            print(f"ERROR: missing prerequisite directory: {p}", file=sys.stderr)
            return 2

    cc = shutil.which("gcc")
    cxx = shutil.which("g++")
    if not cc or not cxx:
        print("ERROR: gcc/g++ not found", file=sys.stderr)
        return 2

    BUILD_OUT.mkdir(parents=True, exist_ok=True)
    obj_dir = BUILD_OUT / "obj_gcc"
    obj_dir.mkdir(parents=True, exist_ok=True)
    dump_dir = BUILD_OUT / "pandecode"
    if dump_dir.exists():
        shutil.rmtree(dump_dir)
    dump_dir.mkdir(parents=True, exist_ok=True)

    mesa_inc = [
        "-isystem", str(MESA_BUILD / "include"),
        "-isystem", str(MESA_SRC / "include"),
        "-isystem", str(MESA_SRC / "include/drm-uapi"),
        "-isystem", str(MESA_BUILD / "src"),
        "-isystem", str(MESA_SRC / "src"),
        "-isystem", str(MESA_BUILD / "src/compiler"),
        "-isystem", str(MESA_SRC / "src/compiler"),
        "-isystem", str(MESA_BUILD / "src/compiler/nir"),
        "-isystem", str(MESA_SRC / "src/compiler/nir"),
        "-isystem", str(MESA_BUILD / "src/panfrost"),
        "-isystem", str(MESA_SRC / "src/panfrost"),
        "-isystem", str(MESA_BUILD / "src/panfrost/lib"),
        "-isystem", str(MESA_SRC / "src/panfrost/lib"),
        "-isystem", str(MESA_BUILD / "src/panfrost/genxml"),
        "-isystem", str(MESA_SRC / "src/panfrost/genxml"),
        "-isystem", str(MESA_BUILD / "src/panfrost/compiler"),
        "-isystem", str(MESA_SRC / "src/panfrost/compiler"),
        "-isystem", str(MESA_BUILD / "src/panfrost/compiler/bifrost"),
        "-isystem", str(MESA_SRC / "src/panfrost/compiler/bifrost"),
        "-isystem", str(MESA_BUILD / "src/panfrost/model"),
        "-isystem", str(MESA_SRC / "src/panfrost/model"),
        "-isystem", str(MESA_BUILD / "src/util"),
        "-isystem", str(MESA_BUILD / "src/util/format"),
    ]
    common_defs = [
        "-DNM_AIR_HAS_MESA=1",
        "-DNDEBUG",
        "-D_GNU_SOURCE",
        "-DMESA_DEBUG=0",
        "-DUTIL_ARCH_LITTLE_ENDIAN=1",
        "-DUTIL_ARCH_BIG_ENDIAN=0",
        "-DHAVE_ENDIAN_H=1",
        "-DHAVE_TIMESPEC_GET=1",
        "-DHAVE_PTHREAD=1",
        "-DHAVE_STRUCT_TIMESPEC=1",
        "-DHAVE_FUNC_ATTRIBUTE_PACKED=1",
        "-DHAVE_FUNC_ATTRIBUTE_UNUSED=1",
        "-D__STDC_CONSTANT_MACROS",
        "-D__STDC_FORMAT_MACROS",
        "-D__STDC_LIMIT_MACROS",
    ]
    san_flags = ["-g", "-O1", "-fno-omit-frame-pointer", "-fsanitize=address,undefined"]

    # Reuse unmodified upstream air-to-nir .o files from Phase 1 if built with g++, else compile here
    p1_obj = PHASE1_OUT / "obj_gpp"
    gen_dir = BUILD_OUT / "gen"
    gen_dir.mkdir(parents=True, exist_ok=True)
    staged_air_to_nir = gen_dir / "air_to_nir.cpp"
    src_air_to_nir = NM_UPSTREAM / "src/air_to_nir.cpp"
    if not staged_air_to_nir.exists() or src_air_to_nir.stat().st_mtime > staged_air_to_nir.stat().st_mtime:
        shutil.copy2(src_air_to_nir, staged_air_to_nir)
    sys.path.insert(0, str(COMP_DIR / "tools"))
    from stage_bitcode_reader import stage_bitcode_reader
    staged_bc = stage_bitcode_reader(NM_UPSTREAM / "src/bitcode_reader.cpp", gen_dir)

    upstream_cpp_sources = [
        ("bitcode_reader", staged_bc),
        ("air_metadata", NM_UPSTREAM / "src/air_metadata.cpp"),
        ("mtlb_parser", NM_UPSTREAM / "src/mtlb_parser.cpp"),
        ("air_to_nir", staged_air_to_nir),
    ]
    objs: list[Path] = []
    comp_inc = [
        f"-I{COMP_DIR / 'src/shim_inc'}",
        f"-I{COMP_DIR / 'include'}",
        f"-I{CSF_DIR / 'include'}",
        f"-I{NM_UPSTREAM / 'include'}",
    ]

    for name, src in upstream_cpp_sources:
        p1_cached = p1_obj / f"{name}.o"
        obj = obj_dir / f"{name}.o"
        if p1_cached.exists() and not obj.exists():
            shutil.copy2(p1_cached, obj)
        if needs_rebuild(src, obj, [COMP_DIR / "src/shim_inc/air_to_nir_internal.hpp"]):
            run([cxx, "-std=c++20", *san_flags, "-Wno-unused-parameter", "-Wno-missing-field-initializers",
                 *common_defs, *comp_inc, *mesa_inc, "-c", str(src), "-o", str(obj)])
        objs.append(obj)

    # Strict Phase 1 compiler pipeline (updated with fau_imms + IDVS reflection)
    p1_pipeline_src = COMP_DIR / "src/mali_valhall_pipeline.cpp"
    p1_pipeline_obj = obj_dir / "mali_valhall_pipeline.o"
    if needs_rebuild(p1_pipeline_src, p1_pipeline_obj, [COMP_DIR / "include/nm_mali_compiler.h"]):
        run([cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", *san_flags,
             *common_defs, *comp_inc, *mesa_inc, "-c", str(p1_pipeline_src), "-o", str(p1_pipeline_obj)])
    objs.append(p1_pipeline_obj)

    # Strict Pure C11 Phase 2 csf_mali_v13.c
    csf_src = CSF_DIR / "src/csf_mali_v13.c"
    csf_obj = obj_dir / "csf_mali_v13.o"
    if needs_rebuild(csf_src, csf_obj, [CSF_DIR / "include/nm_mali_csf.h"]):
        run([cc, "-std=gnu11", "-DPAN_ARCH=13", "-Wall", "-Wextra", "-Werror",
             "-Wno-unused-function", *san_flags,
             *common_defs, f"-I{CSF_DIR / 'include'}", *mesa_inc,
             "-c", str(csf_src), "-o", str(csf_obj)])
    objs.append(csf_obj)

    # Strict C++20 Phase 2 host pandecode test suite
    test_src = CSF_DIR / "tests/test_csf_mali_v13.cpp"
    test_obj = obj_dir / "test_csf_mali_v13.o"
    if needs_rebuild(test_src, test_obj, [
        COMP_DIR / "include/nm_mali_compiler.h",
        COMP_DIR / "include/nm_mali_test_shaders.hpp",
        CSF_DIR / "include/nm_mali_csf.h",
        CSF_DIR / "include/nm_mali_csf_bridge.hpp",
        CSF_DIR / "include/nm_mali_blit_kernels.hpp",
    ]):
        run([cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", *san_flags,
             *common_defs, *comp_inc, *mesa_inc, "-c", str(test_src), "-o", str(test_obj)])
    objs.append(test_obj)

    mesa_libs = [
        *sorted((MESA_BUILD / "src/panfrost/genxml").glob("libpandecode-arch-v*.a")),
        MESA_BUILD / "src/panfrost/genxml/libpanfrost_decode.a",
        *sorted((MESA_BUILD / "src/panfrost/lib").glob("libpan-arch-v*.a")),
        *sorted((MESA_BUILD / "src/panfrost/lib").glob("libpan-format-v*.a")),
        MESA_BUILD / "src/panfrost/lib/libpanfrost_lib.a",
        MESA_BUILD / "src/panfrost/shared/libpanfrost_shared.a",
        MESA_BUILD / "src/panfrost/compiler/libpanfrost_compiler.a",
        MESA_BUILD / "src/panfrost/compiler/bifrost/libpanfrost_bifrost.a",
        MESA_BUILD / "src/panfrost/compiler/bifrost/libpanfrost_bifrost_disasm.a",
        MESA_BUILD / "src/panfrost/compiler/bifrost/valhall/libpanfrost_valhall_disasm.a",
        MESA_BUILD / "src/panfrost/compiler/midgard/libpanfrost_midgard.a",
        MESA_BUILD / "src/panfrost/compiler/midgard/libpanfrost_midgard_disasm.a",
        MESA_BUILD / "src/panfrost/model/libpanfrost_model_lib.a",
        MESA_BUILD / "src/compiler/nir/libnir.a",
        MESA_BUILD / "src/compiler/libcompiler.a",
        MESA_BUILD / "src/util/format/libmesa_format.a",
        MESA_BUILD / "src/util/libmesa_util.a",
        MESA_BUILD / "src/util/libmesa_util_simd.a",
        MESA_BUILD / "src/util/libmesa_util_clflush.a",
        MESA_BUILD / "src/util/libmesa_util_clflushopt.a",
        MESA_BUILD / "src/util/blake3/libblake3.a",
        MESA_BUILD / "src/c11/impl/libmesa_util_c11.a",
    ]
    existing_libs = [str(lib) for lib in mesa_libs if lib.exists()]

    test_bin = BUILD_OUT / "test_csf_mali_v13"
    run([cxx, *san_flags, "-o", str(test_bin), *[str(o) for o in objs],
         "-Wl,--start-group", *existing_libs, "-Wl,--end-group",
         "-lpthread", "-lm", "-ldl", "-lz"])

    ldd_res = run(["ldd", str(test_bin)])
    forbidden = ("vulkan", "panvk", "metal2vulkan", "freedreno", "ir3", "libLLVM", "llvm")
    for line in ldd_res.stdout.splitlines():
        low = line.lower()
        for bad in forbidden:
            if bad in low:
                print(f"HYGIENE FAIL: forbidden runtime dependency '{bad}' in: {line}", file=sys.stderr)
                return 3

    env = os.environ.copy()
    env["ASAN_OPTIONS"] = "detect_leaks=0:halt_on_error=1:abort_on_error=1"
    env["UBSAN_OPTIONS"] = "print_stacktrace=1:halt_on_error=1"
    test_res = run([str(test_bin), str(dump_dir)], env=env)
    print(test_res.stdout, end="", flush=True)
    if test_res.stderr:
        print(test_res.stderr, file=sys.stderr, end="", flush=True)

    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    (ARCHIVE_DIR / "test-output.log").write_text(test_res.stdout, encoding="utf-8")
    (ARCHIVE_DIR / "ldd-hygiene.txt").write_text(ldd_res.stdout, encoding="utf-8")
    dumps = sorted(p.name for p in dump_dir.glob("*.pandecode.txt"))
    for p in dump_dir.glob("*.pandecode.txt"):
        shutil.copy2(p, ARCHIVE_DIR / p.name)

    summary = {
        "phase": "stage10-phase2-csf-mali-v13-host",
        "cc": cc,
        "cxx": cxx,
        "target_gpu_id": "0xd8300015",
        "target_arch": 13,
        "target_model": "G925-Immortalis",
        "sanitizers": ["address", "undefined"],
        "zero_vulkan_llvm_ir3_deps": True,
        "pandecode_dumps": dumps,
        "status": "PASS",
    }
    (ARCHIVE_DIR / "phase2-host-summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Archived Phase 2 host pandecode evidence to: {ARCHIVE_DIR}", flush=True)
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

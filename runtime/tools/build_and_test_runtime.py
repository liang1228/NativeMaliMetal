#!/usr/bin/env python3
"""Stage-10 NativeMaliMetal Phase 3: Build & test Pure C++20 Metal 3 Runtime + SimPandecodeBackend
under GCC 15.2 -Wall -Wextra -Werror -fsanitize=address,undefined + Mesa libpandecode-arch-v13.a."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
RT_DIR = HERE.parent
NMM_DIR = RT_DIR.parent
COMP_DIR = NMM_DIR / "compiler"
CSF_DIR = NMM_DIR / "csf-mali"
CACHE_DIR = NMM_DIR / "cache"
NM_UPSTREAM = Path(os.environ.get("UNIXNU_OUT_DIR", "./out"))
MESA_SRC = Path(os.environ.get("UNIXNU_OUT_DIR", "./out"))
MESA_BUILD = Path(os.environ.get("UNIXNU_OUT_DIR", "./out"))
PHASE2_OBJ = Path(os.environ.get("UNIXNU_OUT_DIR", "./out"))
CACHE_OBJ = Path(os.environ.get("UNIXNU_OUT_DIR", "./out"))
BUILD_OUT = Path(os.environ.get("UNIXNU_OUT_DIR", "./out"))


def run(cmd: list[str], env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, check=True, text=True, capture_output=True, env=env)


def needs_rebuild(src: Path, obj: Path, deps: list[Path]) -> bool:
    if not obj.exists():
        return True
    om = obj.stat().st_mtime
    if src.stat().st_mtime > om:
        return True
    return any(d.exists() and d.stat().st_mtime > om for d in deps)


def main() -> int:
    cxx = shutil.which("g++")
    if not cxx:
        print("ERROR: g++ not found", file=sys.stderr)
        return 2

    BUILD_OUT.mkdir(parents=True, exist_ok=True)
    obj_dir = BUILD_OUT / "obj_gcc"
    obj_dir.mkdir(parents=True, exist_ok=True)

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
        "-isystem", str(MESA_BUILD / "src/panfrost/model"),
        "-isystem", str(MESA_SRC / "src/panfrost/model"),
        "-isystem", str(MESA_BUILD / "src/util"),
        "-isystem", str(MESA_BUILD / "src/util/format"),
    ]
    common_defs = [
        "-DNM_AIR_HAS_MESA=1", "-DNDEBUG", "-D_GNU_SOURCE", "-DMESA_DEBUG=0",
        "-DUTIL_ARCH_LITTLE_ENDIAN=1", "-DUTIL_ARCH_BIG_ENDIAN=0",
        "-DHAVE_ENDIAN_H=1", "-DHAVE_TIMESPEC_GET=1", "-DHAVE_PTHREAD=1",
        "-DHAVE_STRUCT_TIMESPEC=1", "-DHAVE_FUNC_ATTRIBUTE_PACKED=1",
        "-DHAVE_FUNC_ATTRIBUTE_UNUSED=1", "-D__STDC_CONSTANT_MACROS",
        "-D__STDC_FORMAT_MACROS", "-D__STDC_LIMIT_MACROS",
    ]
    san_flags = ["-g", "-O1", "-fno-omit-frame-pointer", "-fsanitize=address,undefined"]
    inc_flags = [
        f"-I{COMP_DIR / 'src/shim_inc'}",
        f"-I{COMP_DIR / 'include'}",
        f"-I{CSF_DIR / 'include'}",
        f"-I{CACHE_DIR / 'include'}",
        f"-I{RT_DIR / 'include'}",
        f"-I{NM_UPSTREAM / 'include'}",
    ]

    objs: list[Path] = []
    for name in ("bitcode_reader", "air_metadata", "mtlb_parser", "air_to_nir", "mali_valhall_pipeline", "csf_mali_v13"):
        o = PHASE2_OBJ / f"{name}.o"
        if not o.exists():
            print(f"ERROR: missing {o}", file=sys.stderr)
            return 2
        objs.append(o)
    cache_src = CACHE_DIR / "src/nm_valhall_cache.cpp"
    cache_o = obj_dir / "nm_valhall_cache.o"
    if needs_rebuild(cache_src, cache_o, [CACHE_DIR / "include/nm_valhall_cache.hpp", COMP_DIR / "include/nm_mali_compiler.h"]):
        run([cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", *san_flags,
             *common_defs, *inc_flags, *mesa_inc, "-c", str(cache_src), "-o", str(cache_o)])
    objs.append(cache_o)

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
        run([cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", *san_flags,
             *common_defs, *inc_flags, *mesa_inc, "-c", str(rt_src), "-o", str(rt_obj)])
    objs.append(rt_obj)

    test_src = RT_DIR / "tests/test_nm_mali_runtime.cpp"
    test_obj = obj_dir / "test_nm_mali_runtime.o"
    if needs_rebuild(test_src, test_obj, rt_deps + [COMP_DIR / "include/nm_mali_test_shaders.hpp"]):
        run([cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", *san_flags,
             *common_defs, *inc_flags, *mesa_inc, "-c", str(test_src), "-o", str(test_obj)])
    objs.append(test_obj)

    mesa_libs = [
        *sorted((MESA_BUILD / "src/panfrost/genxml").glob("libpandecode-arch-v*.a")),
        MESA_BUILD / "src/panfrost/genxml/libpanfrost_decode.a",
        *sorted((MESA_BUILD / "src/panfrost/lib").glob("libpan-arch-v*.a")),
        *sorted((MESA_BUILD / "src/panfrost/lib").glob("libpan-format-v*.a")),
        MESA_BUILD / "src/panfrost/lib/libpanfrost_lib.a",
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
    existing_libs = [str(x) for x in mesa_libs if x.exists()]
    test_bin = BUILD_OUT / "test_nm_mali_runtime"
    run([cxx, *san_flags, "-o", str(test_bin), *[str(o) for o in objs],
         "-Wl,--start-group", *existing_libs, "-Wl,--end-group",
         "-lpthread", "-lm", "-ldl", "-lz"])

    ldd_res = run(["ldd", str(test_bin)])
    for line in ldd_res.stdout.splitlines():
        low = line.lower()
        for bad in ("vulkan", "panvk", "metal2vulkan", "freedreno", "ir3", "libllvm", "llvm"):
            if bad in low:
                print(f"HYGIENE FAIL: forbidden runtime dep '{bad}' in {line}", file=sys.stderr)
                return 3

    dump_dir = BUILD_OUT / "pandecode"
    cache_dir = BUILD_OUT / "cache_store"
    for d in (dump_dir, cache_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["ASAN_OPTIONS"] = "detect_leaks=0:halt_on_error=1:abort_on_error=1"
    env["UBSAN_OPTIONS"] = "print_stacktrace=1:halt_on_error=1"
    res = run([str(test_bin), str(dump_dir), str(cache_dir)], env=env)
    print(res.stdout, end="", flush=True)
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

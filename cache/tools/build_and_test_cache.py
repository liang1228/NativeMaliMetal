#!/usr/bin/env python3
"""Stage-10 NativeMaliMetal Phase 3: Build & test .nmvalhall disk shader cache under ASan+UBSan -Werror."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
CACHE_DIR = HERE.parent
NMM_DIR = CACHE_DIR.parent
COMP_DIR = NMM_DIR / "compiler"
NM_UPSTREAM = Path(os.environ.get("UNIXNU_OUT_DIR", "./out"))
MESA_SRC = Path(os.environ.get("UNIXNU_OUT_DIR", "./out"))
MESA_ASSERTS_BUILD = Path(os.environ.get("UNIXNU_OUT_DIR", "./out"))
MESA_DEFAULT_BUILD = (
    MESA_ASSERTS_BUILD
    if MESA_ASSERTS_BUILD.exists()
    else Path(os.environ.get("UNIXNU_OUT_DIR", "./out"))
)
MESA_BUILD = Path(os.environ.get("NM_MESA_BUILD", str(MESA_DEFAULT_BUILD)))
PHASE2_OBJ = Path(os.environ.get("UNIXNU_OUT_DIR", "./out"))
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
    mesa_tag = "_asserts" if "asserts" in MESA_BUILD.name else ""
    obj_dir = BUILD_OUT / ("obj_gcc" + mesa_tag)
    obj_dir.mkdir(parents=True, exist_ok=True)

    mesa_inc = [
        "-isystem", str(MESA_BUILD / "include"),
        "-isystem", str(MESA_SRC / "include"),
        "-isystem", str(MESA_BUILD / "src"),
        "-isystem", str(MESA_SRC / "src"),
        "-isystem", str(MESA_BUILD / "src/compiler"),
        "-isystem", str(MESA_SRC / "src/compiler"),
        "-isystem", str(MESA_BUILD / "src/compiler/nir"),
        "-isystem", str(MESA_SRC / "src/compiler/nir"),
        "-isystem", str(MESA_BUILD / "src/panfrost"),
        "-isystem", str(MESA_SRC / "src/panfrost"),
        "-isystem", str(MESA_BUILD / "src/panfrost/compiler"),
        "-isystem", str(MESA_SRC / "src/panfrost/compiler"),
        "-isystem", str(MESA_BUILD / "src/panfrost/model"),
        "-isystem", str(MESA_SRC / "src/panfrost/model"),
        "-isystem", str(MESA_BUILD / "src/util"),
    ]
    common_defs = [
        # Keep assertions ENABLED (NO -DNDEBUG!) to match mesa-host-asserts (-Db_ndebug=false -DMESA_DEBUG=0).
        "-DNM_AIR_HAS_MESA=1", "-D_GNU_SOURCE", "-DMESA_DEBUG=0",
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
        f"-I{CACHE_DIR / 'include'}",
        f"-I{NM_UPSTREAM / 'include'}",
    ]

    objs: list[Path] = []
    p1_obj = Path(os.environ.get("UNIXNU_OUT_DIR", "./out")) / ("obj_gpp" + mesa_tag)
    for name in ("bitcode_reader", "air_metadata", "mtlb_parser", "air_to_nir"):
        cand = p1_obj / f"{name}.o"
        if not cand.exists() and not mesa_tag:
            cand = PHASE2_OBJ / f"{name}.o"
        if not cand.exists():
            print(f"ERROR: missing {cand}, run Phase 1 host build first", file=sys.stderr)
            return 2
        objs.append(cand)

    pipe_src = COMP_DIR / "src/mali_valhall_pipeline.cpp"
    pipe_obj = obj_dir / "mali_valhall_pipeline.o"
    if needs_rebuild(pipe_src, pipe_obj, [COMP_DIR / "include/nm_mali_compiler.h"]):
        run([cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", *san_flags,
             *common_defs, *inc_flags, *mesa_inc, "-c", str(pipe_src), "-o", str(pipe_obj)])
    objs.append(pipe_obj)

    cache_src = CACHE_DIR / "src/nm_valhall_cache.cpp"
    cache_obj = obj_dir / "nm_valhall_cache.o"
    if needs_rebuild(cache_src, cache_obj, [CACHE_DIR / "include/nm_valhall_cache.hpp", COMP_DIR / "include/nm_mali_compiler.h"]):
        run([cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", *san_flags,
             *common_defs, *inc_flags, *mesa_inc, "-c", str(cache_src), "-o", str(cache_obj)])
    objs.append(cache_obj)

    test_src = CACHE_DIR / "tests/test_nm_valhall_cache.cpp"
    test_obj = obj_dir / "test_nm_valhall_cache.o"
    if needs_rebuild(test_src, test_obj, [CACHE_DIR / "include/nm_valhall_cache.hpp", COMP_DIR / "include/nm_mali_compiler.h", COMP_DIR / "include/nm_mali_test_shaders.hpp"]):
        run([cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", *san_flags,
             *common_defs, *inc_flags, *mesa_inc, "-c", str(test_src), "-o", str(test_obj)])
    objs.append(test_obj)

    mesa_libs = [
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
    test_bin = BUILD_OUT / "test_nm_valhall_cache"
    run([cxx, *san_flags, "-o", str(test_bin), *[str(o) for o in objs],
         "-Wl,--start-group", *existing_libs, "-Wl,--end-group",
         "-lpthread", "-lm", "-ldl", "-lz"])

    cache_tmp = BUILD_OUT / "cache_store"
    if cache_tmp.exists():
        shutil.rmtree(cache_tmp)
    env = os.environ.copy()
    env["ASAN_OPTIONS"] = "detect_leaks=0:halt_on_error=1:abort_on_error=1"
    env["UBSAN_OPTIONS"] = "print_stacktrace=1:halt_on_error=1"
    res = run([str(test_bin), str(cache_tmp)], env=env)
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

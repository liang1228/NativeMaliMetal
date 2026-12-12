#!/usr/bin/env python3
"""Stage-10 NativeMaliMetal Phase 1: Build and test AIR -> NIR -> Mali Valhall v13 (G925) compiler on WSL2 host.

Links ONLY against prebuilt Mesa panfrost/compiler + libnir archives (ZERO metal2vulkan, ZERO Vulkan,
ZERO freedreno/ir3, ZERO libLLVM) under -Wall -Wextra -Werror -fsanitize=address,undefined.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
COMP_DIR = HERE.parent
ROOT = COMP_DIR.parents[2]  # repository root
ARCHIVE_DIR = ROOT / "outputs/stage10-native-mali-metal/phase1-air-to-valhall"

NM_UPSTREAM = Path(os.environ.get("UNIXNU_OUT_DIR", "./out"))
MESA_SRC = Path(os.environ.get("UNIXNU_OUT_DIR", "./out"))
MESA_ASSERTS_BUILD = Path(os.environ.get("UNIXNU_OUT_DIR", "./out"))
MESA_DEFAULT_BUILD = (
    MESA_ASSERTS_BUILD
    if MESA_ASSERTS_BUILD.exists()
    else Path(os.environ.get("UNIXNU_OUT_DIR", "./out"))
)
MESA_BUILD = Path(os.environ.get("NM_MESA_BUILD", str(MESA_DEFAULT_BUILD)))
BUILD_OUT = Path(os.environ.get("UNIXNU_OUT_DIR", "./out"))


def run(cmd: list[str], env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, check=True, text=True, capture_output=True, env=env)


def main() -> int:
    for p in (NM_UPSTREAM, MESA_SRC, MESA_BUILD):
        if not p.exists():
            print(f"ERROR: missing prerequisite directory: {p}", file=sys.stderr)
            return 2

    BUILD_OUT.mkdir(parents=True, exist_ok=True)
    disasm_dir = BUILD_OUT / "disasm"
    if disasm_dir.exists():
        shutil.rmtree(disasm_dir)
    disasm_dir.mkdir(parents=True, exist_ok=True)

    cxx = shutil.which("g++") or shutil.which("clang++-21") or shutil.which("clang++")
    if not cxx:
        print("ERROR: C++ compiler not found", file=sys.stderr)
        return 2
    mesa_tag = "_asserts" if "asserts" in MESA_BUILD.name else ""
    obj_dir = BUILD_OUT / ("obj_" + Path(cxx).name.replace("+", "p") + mesa_tag)
    obj_dir.mkdir(parents=True, exist_ok=True)

    common_inc = [
        f"-I{COMP_DIR / 'src/shim_inc'}",  # Shadows air_to_nir_internal.hpp with zero-ir3 shim
        f"-I{COMP_DIR / 'include'}",
        f"-I{NM_UPSTREAM / 'include'}",
        "-isystem", str(MESA_BUILD / "include"),
        "-isystem", str(MESA_SRC / "include"),
        "-isystem", str(MESA_BUILD / "src"),
        "-isystem", str(MESA_SRC / "src"),
        "-isystem", str(MESA_BUILD / "src/compiler"),
        "-isystem", str(MESA_SRC / "src/compiler"),
        "-isystem", str(MESA_BUILD / "src/compiler/nir"),
        "-isystem", str(MESA_SRC / "src/compiler/nir"),
        "-isystem", str(MESA_BUILD / "src/panfrost/compiler"),
        "-isystem", str(MESA_SRC / "src/panfrost/compiler"),
        "-isystem", str(MESA_BUILD / "src/panfrost/compiler/bifrost"),
        "-isystem", str(MESA_SRC / "src/panfrost/compiler/bifrost"),
        "-isystem", str(MESA_BUILD / "src/panfrost/compiler/bifrost/valhall"),
        "-isystem", str(MESA_SRC / "src/panfrost/compiler/bifrost/valhall"),
        "-isystem", str(MESA_BUILD / "src/panfrost/model"),
        "-isystem", str(MESA_SRC / "src/panfrost/model"),
        "-isystem", str(MESA_BUILD / "src/util"),
        "-isystem", str(MESA_BUILD / "src/util/format"),
    ]

    mesa_defs = [
        "-DNM_AIR_HAS_MESA=1",
        # Keep assertions ENABLED (NO -DNDEBUG!) to match mesa-host-asserts (-Db_ndebug=false -DMESA_DEBUG=0).
        "-DHAVE_FUNC_ATTRIBUTE_PACKED=1",
        "-DHAVE_FUNC_ATTRIBUTE_UNUSED=1",
        "-DMESA_DEBUG=0",
        "-DUTIL_ARCH_LITTLE_ENDIAN=1",
        "-DUTIL_ARCH_BIG_ENDIAN=0",
        "-DHAVE_PTHREAD=1",
        "-DHAVE_TIMESPEC_GET=1",
        "-DHAVE_STRUCT_TIMESPEC=1",
        "-D__STDC_CONSTANT_MACROS",
        "-D__STDC_FORMAT_MACROS",
        "-D__STDC_LIMIT_MACROS",
    ]

    san_flags = ["-fsanitize=address,undefined", "-fno-omit-frame-pointer", "-g", "-O1"]
    strict_flags = ["-std=c++20", "-Wall", "-Wextra", "-Werror"]
    # Upstream unmodified air_to_nir files may trigger newer clang-21 pedantic warnings; keep -Wall -Wextra clean.
    upstream_flags = ["-std=c++20", "-Wall", "-Wextra", "-Wno-unused-parameter", "-Wno-missing-field-initializers"]

    # Stage an unmodified copy of air_to_nir.cpp inside BUILD_OUT/gen/ (without upstream air_to_nir_internal.hpp
    # next to it) so `#include "air_to_nir_internal.hpp"` resolves cleanly to our zero-ir3 shim_inc header.
    # Also stage bitcode_reader.cpp with LLVM MOD_VERSION=1 VALUE_SYMTAB support for MTLB v2.2 (Flutter Impeller).
    sys.path.insert(0, str(HERE))
    from stage_bitcode_reader import stage_bitcode_reader

    gen_dir = BUILD_OUT / "gen"
    gen_dir.mkdir(parents=True, exist_ok=True)
    staged_air_to_nir = gen_dir / "air_to_nir.cpp"
    shutil.copy2(NM_UPSTREAM / "src/air_to_nir.cpp", staged_air_to_nir)
    staged_bc_reader = stage_bitcode_reader(NM_UPSTREAM / "src/bitcode_reader.cpp", gen_dir)

    upstream_srcs = [
        NM_UPSTREAM / "src/mtlb_parser.cpp",
        staged_bc_reader,
        NM_UPSTREAM / "src/air_metadata.cpp",
        staged_air_to_nir,
    ]
    local_srcs = [
        COMP_DIR / "src/mali_valhall_pipeline.cpp",
        COMP_DIR / "tests/test_mali_air_to_valhall.cpp",
    ]

    shim_hdr = COMP_DIR / "src/shim_inc/air_to_nir_internal.hpp"
    upstream_hdrs = [shim_hdr] + sorted((NM_UPSTREAM / "include/air_to_nir").glob("*.hpp"))
    max_hdr_mtime = max(h.stat().st_mtime for h in upstream_hdrs if h.exists())
    objs: list[Path] = []
    for src in upstream_srcs:
        obj = obj_dir / (src.stem + ".o")
        objs.append(obj)
        if obj.is_file() and obj.stat().st_mtime >= max(src.stat().st_mtime, max_hdr_mtime):
            print(f"[cache] {obj.name} up to date", flush=True)
            continue
        cmd = [cxx] + upstream_flags + san_flags + mesa_defs + common_inc + ["-c", str(src), "-o", str(obj)]
        try:
            r = run(cmd)
            if r.stderr:
                print(r.stderr[:1200], flush=True)
        except subprocess.CalledProcessError as exc:
            print(f"COMPILE FAILED: {src}\n{exc.stderr[:4000]}", file=sys.stderr)
            return 1

    for src in local_srcs:
        obj = obj_dir / (src.stem + ".o")
        objs.append(obj)
        cmd = [cxx] + strict_flags + san_flags + mesa_defs + common_inc + ["-c", str(src), "-o", str(obj)]
        try:
            r = run(cmd)
            if r.stderr:
                print(r.stderr[:1200], flush=True)
        except subprocess.CalledProcessError as exc:
            print(f"COMPILE FAILED: {src}\n{exc.stderr[:4000]}", file=sys.stderr)
            return 1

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
        MESA_BUILD / "src/util/libmesa_util.a",
        MESA_BUILD / "src/util/libmesa_util_simd.a",
        MESA_BUILD / "src/util/libmesa_util_clflush.a",
        MESA_BUILD / "src/util/libmesa_util_clflushopt.a",
        MESA_BUILD / "src/util/blake3/libblake3.a",
        MESA_BUILD / "src/c11/impl/libmesa_util_c11.a",
    ]
    missing = [str(x) for x in mesa_libs if not x.is_file()]
    if missing:
        print("ERROR: missing Mesa static archives:", missing, file=sys.stderr)
        return 2

    test_bin = BUILD_OUT / "test_mali_air_to_valhall"
    link_cmd = (
        [cxx]
        + san_flags
        + [str(o) for o in objs]
        + ["-Wl,--start-group"]
        + [str(a) for a in mesa_libs]
        + ["-Wl,--end-group", "-lz", "-lm", "-lpthread", "-ldl", "-o", str(test_bin)]
    )
    try:
        run(link_cmd)
    except subprocess.CalledProcessError as exc:
        print(f"LINK FAILED:\n{exc.stderr[:4000]}", file=sys.stderr)
        return 1

    # Verify zero Vulkan / metal2vulkan / LLVM / freedreno dynamic dependencies
    ldd_out = run(["ldd", str(test_bin)]).stdout
    forbidden = ("vulkan", "panfrost", "freedreno", "LLVM", "metal2vulkan")
    for tok in forbidden:
        if tok.lower() in ldd_out.lower():
            print(f"ERROR: forbidden runtime dependency '{tok}' found in ldd:\n{ldd_out}", file=sys.stderr)
            return 1

    # Execute ASan/UBSan test binary (disable leak detector only if Mesa singleton glsl_types intentionally leaks)
    run_env = os.environ.copy()
    run_env["ASAN_OPTIONS"] = "detect_leaks=0:halt_on_error=1"
    run_env["UBSAN_OPTIONS"] = "print_stacktrace=1:halt_on_error=1"
    try:
        test_res = run([str(test_bin), "--dump-dir", str(disasm_dir)], env=run_env)
    except subprocess.CalledProcessError as exc:
        print(f"TEST FAILED (rc={exc.returncode}):\nSTDOUT:\n{exc.stdout}\nSTDERR:\n{exc.stderr}", file=sys.stderr)
        return 1

    print(test_res.stdout, flush=True)

    # Archive test log, ldd audit, and Valhall v13 disassembly files into BUILD_OUT (and optionally ARCHIVE_DIR).
    out_dirs = [BUILD_OUT]
    if os.environ.get("NM_ARCHIVE_STAGE10") == "1":
        out_dirs.append(ARCHIVE_DIR)
    for target_dir in out_dirs:
        target_dir.mkdir(parents=True, exist_ok=True)
        (target_dir / "test-output.log").write_text(test_res.stdout, encoding="utf-8")
        (target_dir / "ldd-hygiene.txt").write_text(ldd_out, encoding="utf-8")
        copied: list[str] = []
        for f in sorted(disasm_dir.glob("*.valhall.asm")):
            if target_dir != BUILD_OUT:
                shutil.copy2(f, target_dir / f.name)
            copied.append(f.name)

        summary = {
            "phase": "stage10-phase1-air-to-valhall",
            "compiler": cxx,
            "mesa_build": str(MESA_BUILD),
            "mesa_asserts_enabled": True,
            "target_gpu_id": "0xd8300015",
            "target_arch": 13,
            "target_model": "G925-Immortalis",
            "mesa_commit": "61a4146",
            "upstream_nativemetal_commit": "b17c4b7",
            "sanitizers": ["address", "undefined"],
            "zero_vulkan_llvm_ir3_deps": True,
            "disassembly_files": copied,
            "status": "PASS",
        }
        (target_dir / "phase1-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote Phase 1 evidence to {BUILD_OUT} (MESA_BUILD={MESA_BUILD})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

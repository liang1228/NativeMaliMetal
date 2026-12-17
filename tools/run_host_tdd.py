#!/usr/bin/env python3
"""Parameterized Host TDD runner for NativeMaliMetal (Mesa Asserts-ON + ASan/UBSan + libpandecode-arch-v13).

Required environment variables (or CLI flags):
  MESA_SRC_DIR   : path to Mesa source tree (with panfrost/valhall compiler headers)
  MESA_BUILD_DIR : path to host Mesa static build (with asserts enabled & pandecode-arch-v13)
Optional:
  BUILD_OUT_DIR  : scratch build directory (default: /tmp/native-mali-metal-tdd)
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

SRC_ROOT = Path(__file__).resolve().parents[1]

COMMON_DEFS = [
    "-DNM_AIR_HAS_MESA=1",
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


def run_cmd(cmd: list[str], env: dict[str, str] | None = None) -> tuple[int, str, str, float]:
    t0 = time.monotonic()
    p = subprocess.run(cmd, env=env, text=True, capture_output=True)
    return p.returncode, p.stdout, p.stderr, time.monotonic() - t0


def mesa_inc_flags(mesa_src: Path, mesa_bld: Path) -> list[str]:
    rels = [
        "include", "src", "src/compiler", "src/compiler/nir", "src/util",
        "src/panfrost", "src/panfrost/genxml", "src/panfrost/lib",
        "src/panfrost/compiler", "src/panfrost/model",
    ]
    out: list[str] = []
    for r in rels:
        out.extend(["-isystem", str(mesa_bld / r), "-isystem", str(mesa_src / r)])
    out.extend(["-isystem", str(mesa_src / "include/drm-uapi")])
    return out


def project_inc_flags() -> list[str]:
    dirs = [
        SRC_ROOT / "compiler/src/shim_inc",
        SRC_ROOT / "compiler/include",
        SRC_ROOT / "csf-mali/include",
        SRC_ROOT / "cache/include",
        SRC_ROOT / "runtime/include",
        SRC_ROOT / "runner-ios/include",
        SRC_ROOT / "air-to-nir/include",
        SRC_ROOT / "compiler/tests",
        SRC_ROOT / "runtime/tests",
    ]
    out: list[str] = []
    for d in dirs:
        out.extend(["-isystem", str(d)])
    return out


def mesa_libs(mesa_bld: Path, with_decode: bool) -> list[str]:
    libs = [
        mesa_bld / "src/panfrost/lib/libpan-arch-v13.a",
        mesa_bld / "src/panfrost/lib/libpan-format-v13.a",
        mesa_bld / "src/panfrost/lib/libpanfrost_lib.a",
        mesa_bld / "src/panfrost/compiler/libpanfrost_compiler.a",
        mesa_bld / "src/panfrost/compiler/bifrost/libpanfrost_bifrost.a",
        mesa_bld / "src/panfrost/compiler/bifrost/libpanfrost_bifrost_disasm.a",
        mesa_bld / "src/panfrost/compiler/bifrost/valhall/libpanfrost_valhall_disasm.a",
        mesa_bld / "src/panfrost/compiler/midgard/libpanfrost_midgard.a",
        mesa_bld / "src/panfrost/compiler/midgard/libpanfrost_midgard_disasm.a",
        mesa_bld / "src/panfrost/model/libpanfrost_model_lib.a",
        mesa_bld / "src/compiler/nir/libnir.a",
        mesa_bld / "src/compiler/libcompiler.a",
        mesa_bld / "src/util/libmesa_util.a",
        mesa_bld / "src/util/libmesa_util_simd.a",
        mesa_bld / "src/util/blake3/libblake3.a",
        mesa_bld / "src/c11/impl/libmesa_util_c11.a",
    ]
    if with_decode:
        for dec in (
            "libpanfrost_decode.a", "libpandecode-arch-v9.a", "libpandecode-arch-v7.a",
            "libpandecode-arch-v6.a", "libpandecode-arch-v5.a", "libpandecode-arch-v4.a",
            "libpandecode-arch-v14.a", "libpandecode-arch-v13.a", "libpandecode-arch-v12.a",
            "libpandecode-arch-v11.a", "libpandecode-arch-v10.a",
        ):
            libs.insert(0, mesa_bld / "src/panfrost/genxml" / dec)
    return [str(p) for p in libs]


def audit_bin(bin_path: Path) -> dict[str, object]:
    rc1, nm_out, _, _ = run_cmd(["nm", "-u", str(bin_path)])
    has_assert = (rc1 == 0 and "__assert_fail" in nm_out)
    rc2, ldd_out, _, _ = run_cmd(["ldd", str(bin_path)])
    bad_toks = ("vulkan", "panvk", "panfrost", "metal2vulkan", "freedreno", "ir3", "libllvm", "llvm")
    forb = [ln.strip() for ln in ldd_out.splitlines() if any(t in ln.lower() for t in bad_toks)]
    return {"has_assert_fail": has_assert, "forbidden_ldd": forb}


def main() -> int:
    ap = argparse.ArgumentParser(description="Run NativeMaliMetal Host TDD suites")
    ap.add_argument("--mesa-src", default=os.environ.get("MESA_SRC_DIR", ""))
    ap.add_argument("--mesa-build", default=os.environ.get("MESA_BUILD_DIR", ""))
    ap.add_argument("--out-dir", default=os.environ.get("BUILD_OUT_DIR", "/tmp/native-mali-metal-tdd"))
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    if not args.mesa_src or not args.mesa_build:
        sys.exit("Set MESA_SRC_DIR and MESA_BUILD_DIR (or pass --mesa-src / --mesa-build).")
    mesa_src = Path(args.mesa_src)
    mesa_bld = Path(args.mesa_build)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    gen_dir = out_dir / "gen-air"
    gen_dir.mkdir(parents=True, exist_ok=True)
    spec = importlib.util.spec_from_file_location("sbr", SRC_ROOT / "compiler/tools/stage_bitcode_reader.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    staged_bc = mod.stage_bitcode_reader(SRC_ROOT / "air-to-nir/src/bitcode_reader.cpp", gen_dir)
    staged_air = gen_dir / "air_to_nir.cpp"
    shutil.copy2(SRC_ROOT / "air-to-nir/src/air_to_nir.cpp", staged_air)

    san = ["-g", "-O1", "-fno-omit-frame-pointer", "-fsanitize=address,undefined"]
    incs = project_inc_flags() + mesa_inc_flags(mesa_src, mesa_bld)

    def compile_one(src: Path, obj: Path, is_c: bool, werror: bool, defs: list[str]) -> None:
        obj.parent.mkdir(parents=True, exist_ok=True)
        if obj.exists() and obj.stat().st_mtime >= src.stat().st_mtime:
            return
        cc = "gcc" if is_c else "g++"
        std = "-std=gnu11" if is_c else "-std=c++20"
        warn = ["-Wall", "-Wextra", "-Werror"] if werror else ["-Wall", "-Wextra"]
        cmd = [cc, std, *san, *warn, *COMMON_DEFS, *defs, *incs, "-c", str(src), "-o", str(obj)]
        rc, out, err, _ = run_cmd(cmd)
        if rc != 0:
            raise RuntimeError(f"Compile failed ({src.name}):\n{out}\n{err}")

    units = [
        ("bitcode_reader", staged_bc, False, False, []),
        ("mtlb_parser", SRC_ROOT / "air-to-nir/src/mtlb_parser.cpp", False, False, []),
        ("air_metadata", SRC_ROOT / "air-to-nir/src/air_metadata.cpp", False, False, []),
        ("air_to_nir", staged_air, False, False, []),
        ("mali_valhall_pipeline", SRC_ROOT / "compiler/src/mali_valhall_pipeline.cpp", False, True, []),
        ("csf_mali_v13", SRC_ROOT / "csf-mali/src/csf_mali_v13.c", True, True, ["-DPAN_ARCH=13"]),
        ("nm_valhall_cache", SRC_ROOT / "cache/src/nm_valhall_cache.cpp", False, True, []),
        ("nm_mali_runtime", SRC_ROOT / "runtime/src/nm_mali_runtime.cpp", False, True, []),
    ]
    objs: dict[str, Path] = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = []
        for name, src, is_c, werr, defs in units:
            obj = out_dir / "objs" / f"{name}.o"
            objs[name] = obj
            futs.append(ex.submit(compile_one, src, obj, is_c, werr, defs))
        for f in futs:
            f.result()

    comp_o = [objs["bitcode_reader"], objs["mtlb_parser"], objs["air_metadata"], objs["air_to_nir"], objs["mali_valhall_pipeline"]]
    csf_o = comp_o + [objs["csf_mali_v13"]]
    cache_o = comp_o + [objs["nm_valhall_cache"]]
    rt_o = csf_o + [objs["nm_valhall_cache"], objs["nm_mali_runtime"]]

    dumps = out_dir / "dumps"
    if dumps.exists():
        shutil.rmtree(dumps)
    for d in ("compiler", "cache", "csf", "runtime-cache", "runtime-pandecode", "snapopt-cache", "snapopt-pandecode", "v2-cache", "v2-pandecode", "v3-cache", "v3-pandecode", "w29q-cache", "w29q-pandecode", "w30c-cache", "w30c-pandecode", "w30e-cache", "w30e-pandecode", "w30h-cache", "w30h-pandecode"):
        (dumps / d).mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["ASAN_OPTIONS"] = "detect_leaks=0:abort_on_error=1:halt_on_error=1"
    env["UBSAN_OPTIONS"] = "print_stacktrace=1:halt_on_error=1"

    suites_spec = [
        ("test_mali_air_to_valhall", SRC_ROOT / "compiler/tests/test_mali_air_to_valhall.cpp", comp_o, False, ["--dump-dir", str(dumps / "compiler")], []),
        ("test_nm_valhall_cache", SRC_ROOT / "cache/tests/test_nm_valhall_cache.cpp", cache_o, False, [str(dumps / "cache")], []),
        ("test_csf_mali_v13", SRC_ROOT / "csf-mali/tests/test_csf_mali_v13.cpp", csf_o, True, [str(dumps / "csf")], ["-DPAN_ARCH=13"]),
        ("test_nm_mali_runtime", SRC_ROOT / "runtime/tests/test_nm_mali_runtime.cpp", rt_o, True, [str(dumps / "runtime-pandecode"), str(dumps / "runtime-cache")], ["-DPAN_ARCH=13"]),
        ("test_snapopt_unit", SRC_ROOT / "bench/test_snapopt_unit.cpp", rt_o, True, [str(dumps / "snapopt-cache"), str(dumps / "snapopt-pandecode")], ["-DPAN_ARCH=13"]),
        ("test_metal_opt_v2", SRC_ROOT / "bench/test_metal_opt_v2.cpp", rt_o, True, [str(dumps / "v2-cache"), str(dumps / "v2-pandecode")], ["-DPAN_ARCH=13"]),
        ("test_metal_opt_v32", SRC_ROOT / "bench/test_metal_opt_v32.cpp", rt_o, True, [str(dumps / "v3-cache"), str(dumps / "v3-pandecode")], ["-DPAN_ARCH=13"]),
        ("test_wave29q_mali_portrait", SRC_ROOT / "bench/test_wave29q_mali_portrait.cpp", rt_o, True, [str(dumps / "w29q-cache"), str(dumps / "w29q-pandecode")], ["-DPAN_ARCH=13"]),
        ("test_wave30c_metal_smooth", SRC_ROOT / "bench/test_wave30c_metal_smooth.cpp", rt_o, True, [str(dumps / "w30c-cache"), str(dumps / "w30c-pandecode")], ["-DPAN_ARCH=13"]),
        ("test_wave30e_metal_queue_sync", SRC_ROOT / "bench/test_wave30e_metal_queue_sync.cpp", rt_o, True, [str(dumps / "w30e-cache"), str(dumps / "w30e-pandecode")], ["-DPAN_ARCH=13"]),
        ("test_wave30h_metal_opt", SRC_ROOT / "bench/test_wave30h_metal_opt.cpp", rt_o, True, [str(dumps / "w30h-cache"), str(dumps / "w30h-pandecode")], ["-DPAN_ARCH=13"]),
    ]

    results: dict[str, object] = {}
    for name, cpp, base_o, decode, targs, defs in suites_spec:
        tobj = out_dir / "objs" / f"{name}.o"
        compile_one(cpp, tobj, False, True, defs)
        tbin = out_dir / name
        lcmd = ["g++", *san, "-o", str(tbin), *[str(o) for o in (base_o + [tobj])], "-Wl,--start-group", *mesa_libs(mesa_bld, decode), "-Wl,--end-group", "-lpthread", "-lm", "-ldl", "-lz"]
        rc, out, err, _ = run_cmd(lcmd)
        if rc != 0:
            raise RuntimeError(f"Link failed ({name}):\n{out}\n{err}")
        aud = audit_bin(tbin)
        rc, out, err, dt = run_cmd([str(tbin), *targs], env=env)
        passed = (rc == 0 and aud["has_assert_fail"] and len(aud["forbidden_ldd"]) == 0)
        print(f"  [{"PASS" if passed else "FAIL"}] {name} ({dt:.2f}s, assert_fail={aud['has_assert_fail']}, forb_ldd={len(aud['forbidden_ldd'])})", flush=True)
        if not passed:
            print(out[-1500:], err[-1500:], file=sys.stderr)
        results[name] = {"passed": passed, "rc": rc, "duration_s": round(dt, 3), "audit": aud}

    ok = all(v["passed"] for v in results.values())
    if args.out_json:
        Path(args.out_json).write_text(json.dumps({"all_pass": ok, "suites": results}, indent=2) + "\n", encoding="utf-8")
    print(f"[NativeMaliMetal] HOST TDD SUMMARY: {sum(1 for v in results.values() if v["passed"])}/{len(results)} PASS")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

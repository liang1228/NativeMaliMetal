#!/usr/bin/env python3
"""Real Flutter Impeller MTLB v2.2 (Kazumi 2.4.7) Corpus Compiler Gate for Stage-10 NativeMaliMetalV2.

Extracts all embedded pre-2.7 MTLB v2.2 shader libraries directly from read-only
`ipa/Kazumi_ios_2.4.7_no_sign.ipa` (`Payload/Runner.app/Frameworks/Flutter.framework/Flutter`)
and compiles EVERY function through the Stage-10 AIR -> NIR -> Mali Valhall v13 compiler
under ASan+UBSan, verifying:
  1. Native C++ `nm::air::parse_mtlb(..., verify_sha256=true)` parses all 3 MTLB v2.2
     libraries cleanly WITHOUT needing `"ENDT"` extended-header insertion.
  2. All 64/64 Flutter Impeller shaders parse AIR bitcode/metadata and compile cleanly to
     Mali Valhall v13 (Immortalis-G925 MC16) machine code with 0 failures and 0 ASan/UBSan errors.
  3. Captures deterministic per-library compile timings for `perf-baseline-v1.json`.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import zipfile

HERE = Path(__file__).resolve().parent
COMP_DIR = HERE.parent
ROOT = COMP_DIR.parents[2]
IPA_PATH = ROOT / "ipa/Kazumi_ios_2.4.7_no_sign.ipa"
ARCHIVE_DIR = ROOT / "outputs/stage10-native-mali-metal/phase6-combo-3d"
BUILD_OUT = Path(os.environ.get("UNIXNU_OUT_DIR", "./out"))
P1_OUT = Path(os.environ.get("UNIXNU_OUT_DIR", "./out"))
NM_UPSTREAM = Path(os.environ.get("UNIXNU_OUT_DIR", "./out"))
MESA_SRC = Path(os.environ.get("UNIXNU_OUT_DIR", "./out"))
MESA_ASSERTS_BUILD = Path(os.environ.get("UNIXNU_OUT_DIR", "./out"))
MESA_DEFAULT_BUILD = (
    MESA_ASSERTS_BUILD
    if MESA_ASSERTS_BUILD.exists()
    else Path(os.environ.get("UNIXNU_OUT_DIR", "./out"))
)
MESA_BUILD = Path(os.environ.get("NM_MESA_BUILD", str(MESA_DEFAULT_BUILD)))

CPP_SOURCE = r"""
#include "nm_mali_compiler.h"
#include "air_to_nir/mtlb_parser.hpp"
#include "air_to_nir/bitcode_reader.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static bool read_file(const char *path, std::vector<uint8_t> &out) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return false;
    auto sz = ifs.tellg();
    if (sz <= 0) return false;
    out.resize((size_t)sz);
    ifs.seekg(0);
    return (bool)ifs.read((char *)out.data(), sz);
}

static std::string json_escape(const std::string &s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        if (c == '\\' || c == '"') { out.push_back('\\'); out.push_back((char)c); }
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c < 0x20) {
            char buf[8];
            snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
            out += buf;
        } else {
            out.push_back((char)c);
        }
    }
    return out;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <mtlb1> [mtlb2 ...]\n", argv[0]);
        return 2;
    }

    int grand_total = 0;
    int grand_ok = 0;
    int grand_fail = 0;
    double grand_ms = 0.0;

    printf("{\n  \"libraries\": [\n");
    for (int a = 1; a < argc; ++a) {
        std::string path(argv[a]);
        std::vector<uint8_t> bytes;
        if (!read_file(path.c_str(), bytes)) {
            fprintf(stderr, "ERROR: cannot read %s\n", path.c_str());
            return 2;
        }
        nm::air::MtlbArchive lib{};
        std::string perr;
        auto t_lib0 = std::chrono::steady_clock::now();
        std::vector<nm::mali::NmMaliLibraryFunctionInfo> inspected;
        std::string ierr;
        bool inspected_ok = nm::mali::nm_mali_inspect_air_library(bytes.data(), bytes.size(), inspected, ierr);
        bool parsed = nm::air::parse_mtlb(bytes.data(), bytes.size(), true /* verify_sha256 */, lib, perr);
        int total = 0, ok = 0, ok_vs = 0, ok_fs = 0, ok_cs = 0, fail = 0;
        std::vector<std::string> errors;
        if (!inspected_ok) {
            ++fail;
            errors.push_back("inspect_air_library: " + ierr);
        }
        if (!parsed) {
            ++fail;
            errors.push_back("parse_mtlb: " + perr);
        } else {
            if (inspected_ok && inspected.size() != lib.functions.size()) {
                ++fail;
                errors.push_back("inspect count mismatch");
            }
            for (const auto &fn : lib.functions) {
                ++total;
                if (!fn.has_bitcode || !fn.bitcode_ptr || fn.bitcode_size == 0) {
                    ++fail;
                    errors.push_back(fn.name + ": missing bitcode");
                    continue;
                }
                nm::air::AirModule mod{};
                std::string berr, merr;
                if (!nm::air::parse_air_bitcode(fn.bitcode_ptr, fn.bitcode_size, mod, berr) ||
                    !nm::air::parse_air_metadata(mod, merr)) {
                    ++fail;
                    errors.push_back(fn.name + ": parse_air failed: " + berr + merr);
                    continue;
                }
                const nm::air::AirEntryPointMeta *ep = nullptr;
                for (const auto &e : mod.entries) {
                    if (e.func_name == fn.name) { ep = &e; break; }
                }
                if (!ep) {
                    ++fail;
                    errors.push_back(fn.name + ": missing AirEntryPointMeta");
                    continue;
                }
                nm::mali::NmMaliCompileOptions opts{};
                opts.zero_unspecified_func_constants = true;
                opts.capture_stats = false;
                opts.capture_nir = false;
                opts.capture_disasm = false;
                auto r = nm::mali::nm_mali_compile_air_module(mod, *ep, opts);
                if (r.status == nm::mali::NM_MALI_OK && !r.valhall_bytes.empty()) {
                    ++ok;
                    if (ep->stage == nm::air::AirStage::Vertex) ++ok_vs;
                    else if (ep->stage == nm::air::AirStage::Fragment) ++ok_fs;
                    else if (ep->stage == nm::air::AirStage::Compute) ++ok_cs;
                } else {
                    ++fail;
                    errors.push_back(fn.name + ": " + r.error_detail);
                }
            }
        }
        double lib_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_lib0).count();
        grand_total += total;
        grand_ok += ok;
        grand_fail += fail;
        grand_ms += lib_ms;

        size_t slash = path.find_last_of('/');
        std::string bname = (slash == std::string::npos) ? path : path.substr(slash + 1);
        printf("    {\"name\": \"%s\", \"bytes\": %zu, \"version\": \"%u.%u\", \"parsed\": %s, "
               "\"total\": %d, \"ok\": %d, \"vs\": %d, \"fs\": %d, \"cs\": %d, \"fail\": %d, "
               "\"compile_ms\": %.2f, \"errors\": [",
               json_escape(bname).c_str(), bytes.size(),
               (unsigned)lib.version_major, (unsigned)lib.version_minor,
               parsed ? "true" : "false",
               total, ok, ok_vs, ok_fs, ok_cs, fail, lib_ms);
        for (size_t i = 0; i < errors.size(); ++i) {
            printf("%s\"%s\"", (i ? ", " : ""), json_escape(errors[i]).c_str());
        }
        printf("]}%s\n", (a + 1 < argc) ? "," : "");
        fflush(stdout);
    }
    printf("  ],\n");
    printf("  \"total_functions\": %d,\n", grand_total);
    printf("  \"ok_functions\": %d,\n", grand_ok);
    printf("  \"fail_functions\": %d,\n", grand_fail);
    printf("  \"total_compile_ms\": %.2f,\n", grand_ms);
    printf("  \"pass\": %s\n", (grand_fail == 0 && grand_total >= 64 && grand_ok == grand_total) ? "true" : "false");
    printf("}\n");
    return (grand_fail == 0 && grand_total >= 64 && grand_ok == grand_total) ? 0 : 1;
}
"""


def extract_flutter_mtlbs(ipa_path: Path, out_dir: Path) -> list[dict]:
    assert ipa_path.is_file(), f"Missing IPA: {ipa_path}"
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ipa_path, "r") as zf:
        blob = zf.read("Payload/Runner.app/Frameworks/Flutter.framework/Flutter")

    extracted: list[dict] = []
    pos = 0
    n = len(blob)
    while True:
        idx = blob.find(b"MTLB", pos)
        if idx < 0:
            break
        pos = idx + 4
        if idx + 88 > n:
            continue
        ver_major, ver_minor = struct.unpack_from("<HH", blob, idx + 6)
        file_type = blob[idx + 10]
        file_size, fl_off, fl_sz, pub_off, pub_sz, priv_off, priv_sz, bc_off, bc_sz = struct.unpack_from(
            "<9Q", blob, idx + 16
        )
        if ver_major not in (1, 2) or file_type > 2:
            continue
        if file_size < 88 or idx + file_size > n:
            continue
        if fl_off < 88 or fl_off + 4 + fl_sz > file_size:
            continue
        if pub_off + pub_sz > file_size or priv_off + priv_sz > file_size or bc_off + bc_sz > file_size:
            continue
        entries_end = fl_off + 4 + fl_sz
        is_pre27_no_endt = (pub_off == entries_end)
        raw = blob[idx : idx + file_size]
        tag = f"flutter_impeller_{len(extracted)}_v{ver_major}_{ver_minor}_{file_size}B.metallib"
        dst = out_dir / tag
        dst.write_bytes(raw)
        extracted.append({
            "file": str(dst),
            "name": tag,
            "offset_in_flutter": idx,
            "bytes": file_size,
            "version": f"{ver_major}.{ver_minor}",
            "pre27_no_endt": is_pre27_no_endt,
        })
        pos = idx + file_size
    assert len(extracted) >= 3, f"Expected >= 3 MTLB v2.2 slices in Flutter.framework, found {len(extracted)}"
    return extracted


def main() -> int:
    cxx = shutil.which("g++") or shutil.which("clang++-21") or shutil.which("clang++")
    assert cxx, "No host C++ compiler found"
    mesa_tag = "_asserts" if "asserts" in MESA_BUILD.name else ""
    obj_dir = P1_OUT / ("obj_" + Path(cxx).name.replace("+", "p") + mesa_tag)
    objs = [obj_dir / f"{n}.o" for n in ("mtlb_parser", "bitcode_reader", "air_metadata", "air_to_nir", "mali_valhall_pipeline")]
    if any(not o.is_file() for o in objs):
        subprocess.run([sys.executable, "-B", str(HERE / "build_and_test_phase1.py")], check=True)

    extracted = extract_flutter_mtlbs(IPA_PATH, BUILD_OUT / "mtlbs")
    print(f"Extracted {len(extracted)} MTLB slices from Kazumi Flutter.framework:", flush=True)
    for item in extracted:
        print(f"  - {item['name']} (ver={item['version']}, pre27_no_endt={item['pre27_no_endt']})", flush=True)

    src_path = BUILD_OUT / "test_flutter_mtlb_v22_corpus.cpp"
    src_path.write_text(CPP_SOURCE, encoding="utf-8")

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
    bin_path = BUILD_OUT / "test_flutter_mtlb_v22_corpus"
    cmd = [
        cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror",
        "-fsanitize=address,undefined", "-fno-omit-frame-pointer", "-g", "-O1",
        "-DNM_AIR_HAS_MESA=1", "-DMESA_DEBUG=0",
        f"-I{COMP_DIR / 'src/shim_inc'}", f"-I{COMP_DIR / 'include'}", f"-I{NM_UPSTREAM / 'include'}",
        "-isystem", str(MESA_BUILD / "include"), "-isystem", str(MESA_SRC / "include"),
        "-isystem", str(MESA_BUILD / "src"), "-isystem", str(MESA_SRC / "src"),
        "-isystem", str(MESA_BUILD / "src/compiler"), "-isystem", str(MESA_SRC / "src/compiler"),
        "-isystem", str(MESA_BUILD / "src/compiler/nir"), "-isystem", str(MESA_SRC / "src/compiler/nir"),
        "-isystem", str(MESA_BUILD / "src/panfrost/compiler"), "-isystem", str(MESA_SRC / "src/panfrost/compiler"),
        "-isystem", str(MESA_BUILD / "src/util"), "-isystem", str(MESA_BUILD / "src/util/format"),
        str(src_path), *[str(o) for o in objs],
        "-Wl,--start-group", *[str(a) for a in mesa_libs], "-Wl,--end-group",
        "-lz", "-lm", "-lpthread", "-ldl", "-o", str(bin_path),
    ]
    subprocess.run(cmd, check=True)

    env = os.environ.copy()
    env["ASAN_OPTIONS"] = "detect_leaks=0:halt_on_error=1"
    env["UBSAN_OPTIONS"] = "print_stacktrace=1:halt_on_error=1"
    res = subprocess.run(
        [str(bin_path), *[item["file"] for item in extracted]],
        env=env, text=True, capture_output=True,
    )
    if res.stderr:
        print(res.stderr[:2000], file=sys.stderr, flush=True)
    data = json.loads(res.stdout)
    data["source_ipa"] = str(IPA_PATH)
    data["extracted"] = [{k: v for k, v in item.items() if k != "file"} for item in extracted]
    out_json = BUILD_OUT / "flutter-mtlb-v22-corpus.json"
    out_json.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    if os.environ.get("NM_ARCHIVE_STAGE10") == "1":
        ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
        (ARCHIVE_DIR / "flutter-mtlb-v22-corpus.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(data, indent=2), flush=True)
    return res.returncode


if __name__ == "__main__":
    raise SystemExit(main())

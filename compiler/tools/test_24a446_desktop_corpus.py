#!/usr/bin/env python3
"""Stage-10 Task 4.1b-2 Gate G1: Real iPadOS 27 (24A446) Desktop .metallib Corpus Compiler Gate.

Compiles real Apple 24A446 QuartzCore, CoreImage, and RenderBox .metallib libraries through
the Stage-10 AIR -> NIR -> Mali Valhall v13 (Immortalis-G925) compiler under ASan+UBSan,
verifying:
  1. CoreImage_default.metallib: 60/60 (100%) compute kernels -> Valhall v13 (incl. image_store!)
  2. QuartzCore_default.metallib: 203/203 (100%) non-imageblock VS/FS/CS -> Valhall v13
  3. RenderBox_default.metallib: 74/74 (100%) non-linked VS/FS -> Valhall v13
  4. Native Mali Valhall LD_TILE disassembly on real QuartzCore fb_fetch fragment shaders
  5. Linked VS -> FS pan_varying_layout + noperspective_varyings bitmask handoff
  6. ZERO crashes, ZERO ASan/UBSan errors across the entire real Apple desktop corpus!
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
ROOT = COMP_DIR.parents[2]
ARCHIVE_DIR = ROOT / "outputs/stage10-native-mali-metal/phase4b-desktop-takeover"
CORPUS_DIR = Path(os.environ.get("UNIXNU_OUT_DIR", "./out"))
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

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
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

struct CorpusResult {
    int total = 0;
    int ok = 0;
    int ok_vs = 0, ok_fs = 0, ok_cs = 0;
    int skip_non_vfc = 0;
    int skip_imageblock = 0;
    int skip_linked = 0;
    int fail_other = 0;
    int ld_tile_verified = 0;
    int inline_smp_shaders = 0;
    int linked_pairs_ok = 0;
    std::string first_error;
};

static CorpusResult test_metallib(const std::string &path, bool verify_linked_pairs) {
    CorpusResult cr{};
    std::vector<uint8_t> bytes;
    if (!read_file(path.c_str(), bytes)) {
        cr.fail_other = 1;
        cr.first_error = "cannot read " + path;
        return cr;
    }

    nm::air::MtlbArchive lib{};
    std::string perr;
    if (!nm::air::parse_mtlb(bytes.data(), bytes.size(), false, lib, perr)) {
        cr.fail_other = 1;
        cr.first_error = "parse_mtlb failed: " + perr;
        return cr;
    }

    std::map<std::string, std::vector<uint8_t>> vs_layouts;
    std::map<std::string, const nm::air::MtlbFunctionEntry *> fs_entries;

    for (const auto &fn : lib.functions) {
        ++cr.total;
        if (!fn.has_bitcode || !fn.bitcode_ptr || fn.bitcode_size == 0) {
            ++cr.fail_other;
            if (cr.first_error.empty()) cr.first_error = "no bitcode: " + fn.name;
            continue;
        }
        nm::air::AirModule mod{};
        std::string berr, merr;
        if (!nm::air::parse_air_bitcode(fn.bitcode_ptr, fn.bitcode_size, mod, berr) ||
            !nm::air::parse_air_metadata(mod, merr)) {
            ++cr.fail_other;
            if (cr.first_error.empty()) cr.first_error = "parse fail: " + fn.name + " " + berr + merr;
            continue;
        }
        const nm::air::AirEntryPointMeta *ep = nullptr;
        for (const auto &e : mod.entries) {
            if (e.func_name == fn.name) { ep = &e; break; }
        }
        if (!ep) {
            ++cr.skip_non_vfc;
            continue;
        }
        if (ep->stage != nm::air::AirStage::Vertex &&
            ep->stage != nm::air::AirStage::Fragment &&
            ep->stage != nm::air::AirStage::Compute) {
            ++cr.skip_non_vfc;
            continue;
        }

        nm::mali::NmMaliCompileOptions opts{};
        opts.zero_unspecified_func_constants = true;
        opts.capture_stats = false;
        opts.capture_nir = false;
        opts.capture_disasm = (ep->stage == nm::air::AirStage::Fragment && cr.ld_tile_verified < 3);

        auto t0 = std::chrono::steady_clock::now();
        auto r = nm::mali::nm_mali_compile_air_module(mod, *ep, opts);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (ms > 2000.0) {
            fprintf(stderr, "[SLOW] %s: %.0f ms (status=%d)\n", fn.name.c_str(), ms, (int)r.status);
            fflush(stderr);
        }
        if (r.status == nm::mali::NM_MALI_OK) {
            ++cr.ok;
            if (ep->stage == nm::air::AirStage::Vertex) {
                ++cr.ok_vs;
                if (verify_linked_pairs && !r.reflection.varying_layout_bytes.empty()) {
                    vs_layouts[fn.name] = r.reflection.varying_layout_bytes;
                }
            } else if (ep->stage == nm::air::AirStage::Fragment) {
                ++cr.ok_fs;
                if (verify_linked_pairs) fs_entries[fn.name] = &fn;
                if (r.reflection.fs_fb_fetch_mask != 0u && !r.disasm_text.empty() &&
                    r.disasm_text.find("LD_TILE") != std::string::npos) {
                    ++cr.ld_tile_verified;
                }
            } else {
                ++cr.ok_cs;
            }
            if (!r.reflection.inline_samplers.empty()) ++cr.inline_smp_shaders;
        } else if (r.error_detail.find("arg 0 (block)") != std::string::npos) {
            ++cr.skip_imageblock;
        } else if (r.error_detail.find("MTL_VISIBLE_FN_REF") != std::string::npos) {
            ++cr.skip_linked;
        } else {
            ++cr.fail_other;
            if (cr.first_error.empty()) {
                cr.first_error = fn.name + ": " + r.error_detail;
            }
        }
    }

    if (verify_linked_pairs) {
        /* Test real QuartzCore VS -> FS linked varying_layout compilation across matching pairs */
        for (const auto &kv : vs_layouts) {
            std::string fname = kv.first;
            size_t pos = fname.find("_vert_");
            if (pos == std::string::npos) continue;
            fname.replace(pos, 6, "_frag_");
            auto fit = fs_entries.find(fname);
            if (fit == fs_entries.end()) continue;
            const auto *fne = fit->second;
            nm::air::AirModule fmod{};
            std::string e1, e2;
            if (!nm::air::parse_air_bitcode(fne->bitcode_ptr, fne->bitcode_size, fmod, e1) ||
                !nm::air::parse_air_metadata(fmod, e2)) continue;
            const nm::air::AirEntryPointMeta *fep = nullptr;
            for (const auto &e : fmod.entries) if (e.func_name == fne->name) { fep = &e; break; }
            if (!fep) continue;
            nm::mali::NmMaliCompileOptions fopts{};
            fopts.zero_unspecified_func_constants = true;
            fopts.capture_disasm = false;
            fopts.capture_stats = false;
            fopts.linked_vs_varying_layout = kv.second.data();
            fopts.linked_vs_varying_layout_size = kv.second.size();
            auto fr = nm::mali::nm_mali_compile_air_module(fmod, *fep, fopts);
            if (fr.status == nm::mali::NM_MALI_OK) {
                ++cr.linked_pairs_ok;
            } else {
                ++cr.fail_other;
                if (cr.first_error.empty()) {
                    cr.first_error = "linked pair " + kv.first + "->" + fname + ": " + fr.error_detail;
                }
            }
        }
    }
    return cr;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <corpus_dir>\n", argv[0]); return 2; }
    std::string dir(argv[1]);

    auto ci = test_metallib(dir + "/CoreImage_default.metallib", false);
    printf("[CORPUS] CoreImage:  ok=%d/%d (CS=%d) fail=%d %s\n",
           ci.ok, ci.total - ci.skip_non_vfc, ci.ok_cs, ci.fail_other, ci.first_error.c_str());
    fflush(stdout);
    auto rb = test_metallib(dir + "/RenderBox_default.metallib", false);
    printf("[CORPUS] RenderBox:  ok=%d/%d (VS=%d,FS=%d) skip_linked=%d skip_vis=%d fail=%d %s\n",
           rb.ok, rb.total - rb.skip_non_vfc - rb.skip_linked, rb.ok_vs, rb.ok_fs,
           rb.skip_linked, rb.skip_non_vfc, rb.fail_other, rb.first_error.c_str());
    fflush(stdout);
    auto qc = test_metallib(dir + "/QuartzCore_default.metallib", true);
    printf("[CORPUS] QuartzCore: ok=%d/%d (VS=%d,FS=%d,CS=%d) skip_imgblk=%d inline_smp=%d ld_tile_verified=%d linked_pairs=%d fail=%d %s\n",
           qc.ok, qc.total - qc.skip_imageblock, qc.ok_vs, qc.ok_fs, qc.ok_cs,
           qc.skip_imageblock, qc.inline_smp_shaders, qc.ld_tile_verified, qc.linked_pairs_ok,
           qc.fail_other, qc.first_error.c_str());
    fflush(stdout);

    bool pass = (ci.fail_other == 0 && ci.ok >= 60) &&
                (rb.fail_other == 0 && rb.ok >= 74) &&
                (qc.fail_other == 0 && qc.ok >= 203 && qc.ld_tile_verified >= 1 && qc.linked_pairs_ok >= 10);
    printf("CORPUS_GATE=%s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
"""


def main() -> int:
    if not (CORPUS_DIR / "QuartzCore_default.metallib").is_file():
        print(f"ERROR: missing 24A446 corpus in {CORPUS_DIR}", file=sys.stderr)
        return 2

    BUILD_OUT.mkdir(parents=True, exist_ok=True)
    src_path = BUILD_OUT / "test_24a446_corpus_gate.cpp"
    src_path.write_text(CPP_SOURCE, encoding="utf-8")

    cxx = shutil.which("g++") or shutil.which("clang++-21") or shutil.which("clang++")
    mesa_tag = "_asserts" if "asserts" in MESA_BUILD.name else ""
    obj_dir = P1_OUT / ("obj_" + Path(cxx).name.replace("+", "p") + mesa_tag)
    objs = [obj_dir / f"{n}.o" for n in ("mtlb_parser", "bitcode_reader", "air_metadata", "air_to_nir", "mali_valhall_pipeline")]
    for o in objs:
        if not o.is_file():
            print(f"ERROR: missing Phase 1 obj {o} (run build_and_test_phase1.py first)", file=sys.stderr)
            return 2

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
    bin_path = BUILD_OUT / "test_24a446_corpus_gate"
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
    res = subprocess.run([str(bin_path), str(CORPUS_DIR)], env=env, text=True, capture_output=True)
    print(res.stdout, end="", flush=True)
    if res.stderr:
        print(res.stderr[:2000], file=sys.stderr, flush=True)
    (BUILD_OUT / "gate-g1-24a446-corpus.log").write_text(res.stdout + res.stderr, encoding="utf-8")
    if os.environ.get("NM_ARCHIVE_STAGE10") == "1":
        ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
        (ARCHIVE_DIR / "gate-g1-24a446-corpus.log").write_text(res.stdout + res.stderr, encoding="utf-8")
    return res.returncode


if __name__ == "__main__":
    raise SystemExit(main())

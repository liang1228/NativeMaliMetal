#!/usr/bin/env python3
"""Stage a read-only upstream `bitcode_reader.cpp` with LLVM MOD_VERSION=1 VALUE_SYMTAB support.

Zero edits to `<build-out-dir>`.
Writes the staged source to `<gen_dir>/bitcode_reader.cpp` only when changed so mtime caching
works cleanly across compiler/csf/runtime/objc/bench build scripts.

Why:
  Apple `MTLB v2.2` shader libraries (e.g. Flutter 3.29+ Impeller's embedded shaders in
  `Kazumi`) use LLVM Bitcode `MOD_VERSION == 1`, where `MOD_FUNCTION` and `MOD_GLOBALVAR`
  omit `STRTAB` slices and store ALL function/global/intrinsic (`air.*`) names in the
  module-level `BLK_VALUE_SYMTAB (14)` (`VST_CODE_ENTRY=1`, `VST_CODE_FNENTRY=3`).
"""
from __future__ import annotations

from pathlib import Path

SYMTAB_HELPER = r"""
    bool parse_value_symtab_block(unsigned abbrev_w, size_t end_pos, std::string &err) {
        return walk_block(
            BLK_VALUE_SYMTAB, abbrev_w, end_pos,
            [&](uint32_t, unsigned, size_t, std::string &) { return true; },
            [&](const Record &rec, std::string &) {
                /* LLVM ValueSymtabCodes: 1=VST_CODE_ENTRY [vid, chars...], 3=VST_CODE_FNENTRY [vid, off, chars...] */
                size_t name_start = 0u;
                if (rec.code == 1u) {
                    name_start = 1u;
                } else if (rec.code == 3u) {
                    name_start = 2u;
                } else {
                    return true;
                }
                if (rec.vals.size() < name_start) return true;
                const uint64_t vid = rec.vals[0];
                if (vid >= mod_.values.size()) return true;
                std::string name;
                if (rec.blob_ptr && rec.blob_len > 0u) {
                    name.assign(reinterpret_cast<const char *>(rec.blob_ptr), rec.blob_len);
                } else if (rec.vals.size() > name_start) {
                    name.reserve(rec.vals.size() - name_start);
                    for (size_t i = name_start; i < rec.vals.size(); ++i) {
                        name.push_back(static_cast<char>(rec.vals[i] & 0xFFu));
                    }
                }
                if (name.empty()) return true;
                const AirValueRef &ve = mod_.values[static_cast<size_t>(vid)];
                if (ve.kind == ValueKind::Function && ve.index < mod_.functions.size()) {
                    if (mod_.functions[ve.index].name.empty()) {
                        mod_.functions[ve.index].name = std::move(name);
                    }
                } else if (ve.kind == ValueKind::GlobalVar && ve.index < mod_.globals.size()) {
                    if (mod_.globals[ve.index].name.empty()) {
                        mod_.globals[ve.index].name = std::move(name);
                    }
                }
                return true;
            },
            err);
    }
"""

ANCHOR_STRTAB_END = """                if (rec.code == 1 && rec.blob_ptr) {
                    mod_.strtab.assign(reinterpret_cast<const char *>(rec.blob_ptr), rec.blob_len);
                }
                return true;
            },
            err);
    }
"""

ANCHOR_SWITCH = """                    case BLK_FUNCTION:
                        return parse_function_block(saw, sub_end, e);
                    default:
                        // PARAMATTR, PARAMATTR_GROUP, VALUE_SYMTAB, METADATA_ATTACHMENT, USELIST"""

REPLACED_SWITCH = """                    case BLK_FUNCTION:
                        return parse_function_block(saw, sub_end, e);
                    case BLK_VALUE_SYMTAB:
                        return parse_value_symtab_block(saw, sub_end, e);
                    default:
                        // PARAMATTR, PARAMATTR_GROUP, METADATA_ATTACHMENT, USELIST"""


def stage_bitcode_reader(upstream_src: Path, gen_dir: Path) -> Path:
    raw = upstream_src.read_text(encoding="utf-8")
    assert raw.count(ANCHOR_STRTAB_END) == 1, "Failed to match parse_strtab_block end anchor"
    assert raw.count(ANCHOR_SWITCH) == 1, "Failed to match parse_module_block switch anchor"
    patched = raw.replace(ANCHOR_STRTAB_END, ANCHOR_STRTAB_END + SYMTAB_HELPER, 1)
    patched = patched.replace(ANCHOR_SWITCH, REPLACED_SWITCH, 1)
    gen_dir.mkdir(parents=True, exist_ok=True)
    dst = gen_dir / "bitcode_reader.cpp"
    if not dst.is_file() or dst.read_text(encoding="utf-8") != patched:
        dst.write_text(patched, encoding="utf-8")
    return dst

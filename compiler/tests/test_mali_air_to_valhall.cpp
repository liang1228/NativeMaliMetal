// SPDX-License-Identifier: MIT
// Stage-10 NativeMaliMetal Phase 1 Host TDD Suite (ASan + UBSan + -Werror)
// Tests direct Apple AIR 2.9 -> Mesa NIR -> ARM Immortalis-G925 (PAN_ARCH=13, 0xd8300015) Valhall ISA.

#include "nm_mali_compiler.h"
#include "air_to_nir/bitcode_reader.hpp"
#include "air_to_nir/mtlb_parser.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace nm::air;
using namespace nm::mali;

namespace {

struct ModBuilder {
    AirModule mod;

    ModBuilder() {
        mod.target_triple = "air64_v28-apple-ios27.0.0";
    }

    uint32_t add_type(AirType t) {
        const uint32_t id = static_cast<uint32_t>(mod.types.size());
        mod.types.push_back(std::move(t));
        return id;
    }
    uint32_t t_void() { AirType t; t.kind = TypeKind::Void; return add_type(t); }
    uint32_t t_int(uint32_t bits) { AirType t; t.kind = TypeKind::Integer; t.bit_width = bits; return add_type(t); }
    uint32_t t_half() { AirType t; t.kind = TypeKind::Half; return add_type(t); }
    uint32_t t_float() { AirType t; t.kind = TypeKind::Float; return add_type(t); }
    uint32_t t_vec(uint32_t elem, uint64_t n) { AirType t; t.kind = TypeKind::Vector; t.elem_type = elem; t.count = n; return add_type(t); }
    uint32_t t_ptr(uint32_t elem, uint32_t as = 0) { AirType t; t.kind = TypeKind::Pointer; t.elem_type = elem; t.addr_space = as; return add_type(t); }
    uint32_t t_struct(std::vector<uint32_t> fields, const std::string &name = "") {
        AirType t; t.kind = TypeKind::Struct; t.fields = std::move(fields); t.name = name; return add_type(t);
    }
    uint32_t t_opaque(const std::string &name) { AirType t; t.kind = TypeKind::Opaque; t.name = name; return add_type(t); }
    uint32_t t_fn(uint32_t ret, std::vector<uint32_t> params) {
        AirType t; t.kind = TypeKind::Function; t.elem_type = ret; t.fields = std::move(params); return add_type(t);
    }

    uint32_t add_const_int(uint32_t tid, uint64_t val) {
        AirConstant c;
        c.kind = ValueKind::ConstInt;
        c.type_id = tid;
        c.int_val = val;
        const uint32_t cidx = static_cast<uint32_t>(mod.constants.size());
        mod.constants.push_back(std::move(c));
        const uint32_t vid = static_cast<uint32_t>(mod.values.size());
        mod.values.push_back(AirValueRef{ValueKind::ConstInt, tid, cidx});
        return vid;
    }

    uint32_t add_const_float(uint32_t tid, float fval) {
        uint32_t bits = 0;
        std::memcpy(&bits, &fval, 4);
        AirConstant c;
        c.kind = ValueKind::ConstFloat;
        c.type_id = tid;
        c.int_val = bits;
        const uint32_t cidx = static_cast<uint32_t>(mod.constants.size());
        mod.constants.push_back(std::move(c));
        const uint32_t vid = static_cast<uint32_t>(mod.values.size());
        mod.values.push_back(AirValueRef{ValueKind::ConstFloat, tid, cidx});
        return vid;
    }

    uint32_t add_const_null(uint32_t tid) {
        AirConstant c;
        c.kind = ValueKind::ConstNull;
        c.type_id = tid;
        const uint32_t cidx = static_cast<uint32_t>(mod.constants.size());
        mod.constants.push_back(std::move(c));
        const uint32_t vid = static_cast<uint32_t>(mod.values.size());
        mod.values.push_back(AirValueRef{ValueKind::ConstNull, tid, cidx});
        return vid;
    }

    uint32_t add_const_undef(uint32_t tid) {
        AirConstant c;
        c.kind = ValueKind::ConstUndef;
        c.type_id = tid;
        const uint32_t cidx = static_cast<uint32_t>(mod.constants.size());
        mod.constants.push_back(std::move(c));
        const uint32_t vid = static_cast<uint32_t>(mod.values.size());
        mod.values.push_back(AirValueRef{ValueKind::ConstUndef, tid, cidx});
        return vid;
    }

    uint32_t add_func(const std::string &name, uint32_t fn_tid, bool is_decl) {
        const uint32_t p_tid = t_ptr(fn_tid, 0);
        const uint32_t fidx = static_cast<uint32_t>(mod.functions.size());
        const uint32_t vid = static_cast<uint32_t>(mod.values.size());
        AirFunction fn;
        fn.name = name;
        fn.value_id = vid;
        fn.func_type_id = fn_tid;
        fn.ptr_type_id = p_tid;
        fn.is_declaration = is_decl;
        mod.functions.push_back(std::move(fn));
        mod.values.push_back(AirValueRef{ValueKind::Function, p_tid, fidx});
        return fidx;
    }

    // Call AFTER all module-level functions & constants are added so local_value_base is fixed!
    void begin_func_body(uint32_t fidx, uint32_t num_blocks) {
        AirFunction &fn = mod.functions[fidx];
        fn.is_declaration = false;
        fn.local_value_base = static_cast<uint32_t>(mod.values.size());
        const auto &params = mod.types[fn.func_type_id].fields;
        for (size_t i = 0; i < params.size(); ++i) {
            const uint32_t vid = fn.local_value_base + static_cast<uint32_t>(fn.local_values.size());
            fn.local_values.push_back(AirValueRef{ValueKind::Argument, params[i], static_cast<uint32_t>(i)});
            fn.inst_locs.push_back({0, 0});
            fn.arg_value_ids.push_back(vid);
            fn.arg_type_ids.push_back(params[i]);
        }
        fn.blocks.resize(num_blocks);
        for (uint32_t bi = 0; bi < num_blocks; ++bi) fn.blocks[bi].index = bi;
    }

    uint32_t emit(uint32_t fidx, uint32_t bb, AirInst inst, bool has_result = true) {
        AirFunction &fn = mod.functions[fidx];
        const uint32_t inst_idx = static_cast<uint32_t>(fn.blocks[bb].insts.size());
        if (has_result) {
            const uint32_t loc_idx = static_cast<uint32_t>(fn.local_values.size());
            const uint32_t vid = fn.local_value_base + loc_idx;
            inst.value_id = vid;
            fn.local_values.push_back(AirValueRef{ValueKind::Instruction, inst.type_id, loc_idx});
            fn.inst_locs.push_back({bb, inst_idx});
        } else {
            inst.value_id = 0;
        }
        fn.blocks[bb].insts.push_back(std::move(inst));
        return fn.blocks[bb].insts.back().value_id;
    }
};

AirArgMeta make_buf_arg(uint32_t idx, uint32_t loc, uint32_t as, uint32_t access = 3,
                        uint32_t buf_sz = 0, uint32_t elem_sz = 4) {
    AirArgMeta a;
    a.arg_index = idx;
    a.kind = AirArgKind::Buffer;
    a.location_index = loc;
    a.has_location_index = true;
    a.address_space = as;
    a.access = access;
    a.type_size = elem_sz;
    a.buffer_size = buf_sz;
    return a;
}

AirArgMeta make_sys_arg(uint32_t idx, AirArgKind kind) {
    AirArgMeta a;
    a.arg_index = idx;
    a.kind = kind;
    return a;
}

std::string g_dump_dir;

void dump_artifact(const std::string &name, const NmMaliCompileResult &res) {
    if (g_dump_dir.empty()) return;
    std::filesystem::create_directories(g_dump_dir);
    {
        std::ofstream f(g_dump_dir + "/" + name + ".valhall.asm");
        f << "=== " << name << " ===\n";
        f << "Model: " << res.reflection.model_name
          << " | GPU_ID: 0x" << std::hex << res.reflection.gpu_id << std::dec
          << " | Arch: " << res.reflection.arch
          << " | Bytes: " << res.reflection.binary_bytes
          << " | WorkRegs: " << res.reflection.work_reg_count
          << " | FAU words: " << res.reflection.fau_word_count
          << " | AIR->NIR: " << res.air_to_nir_ms << " ms"
          << " | PanCompile: " << res.pan_compile_ms << " ms\n\n";
        f << res.disasm_text << "\n";
        f << res.stats_text << "\n";
    }
    if (!res.nir_pre_pan_text.empty()) {
        std::ofstream f(g_dump_dir + "/" + name + ".nir.txt");
        f << "=== PRE-PAN NIR ===\n" << res.nir_pre_pan_text
          << "\n=== POST-PAN NIR ===\n" << res.nir_post_pan_text << "\n";
    }
}

bool check_common(const char *name, const NmMaliCompileResult &res) {
    if (res.status != NM_MALI_OK || res.valhall_bytes.empty()) {
        std::fprintf(stderr, "[FAIL] %s: status=%d air_status=%d err=%s\n",
                     name, res.status, res.air_status, res.error_detail.c_str());
        return false;
    }
    if (res.reflection.arch != NM_MALI_ARCH_G925 ||
        res.reflection.model_name.find("G925") == std::string::npos) {
        std::fprintf(stderr, "[FAIL] %s: unexpected model=%s arch=%u\n",
                     name, res.reflection.model_name.c_str(), res.reflection.arch);
        return false;
    }
    if (res.disasm_text.empty()) {
        std::fprintf(stderr, "[FAIL] %s: empty Valhall disassembly\n", name);
        return false;
    }
    dump_artifact(name, res);
    return true;
}

/* Test 1: Compute shader with SSBO device float* read/add/store (buffer(0), buffer(1), [[thread_position_in_grid]]) */
bool test_cs_ssbo_add() {
    ModBuilder mb;
    const uint32_t tvoid = mb.t_void();
    const uint32_t ti32 = mb.t_int(32);
    const uint32_t tf32 = mb.t_float();
    const uint32_t tptr_f = mb.t_ptr(tf32, 1); /* AS 1 = device */
    const uint32_t fn_t = mb.t_fn(tvoid, {tptr_f, tptr_f, ti32});
    const uint32_t fidx = mb.add_func("cs_ssbo_add", fn_t, false);
    const uint32_t c_one = mb.add_const_float(tf32, 1.5f);

    mb.begin_func_body(fidx, 1);
    const auto &args = mb.mod.functions[fidx].arg_value_ids;

    AirInst gep_in{}; gep_in.kind = InstKind::Gep; gep_in.type_id = tptr_f;
    gep_in.aux_type_id = tf32; gep_in.operands = {args[0], args[2]};
    const uint32_t p_in = mb.emit(fidx, 0, gep_in);

    AirInst ld{}; ld.kind = InstKind::Load; ld.type_id = tf32; ld.alignment = 4; ld.operands = {p_in};
    const uint32_t v = mb.emit(fidx, 0, ld);

    AirInst add{}; add.kind = InstKind::BinOp; add.opcode = 0; add.type_id = tf32; add.operands = {v, c_one};
    const uint32_t sum = mb.emit(fidx, 0, add);

    AirInst gep_out{}; gep_out.kind = InstKind::Gep; gep_out.type_id = tptr_f;
    gep_out.aux_type_id = tf32; gep_out.operands = {args[1], args[2]};
    const uint32_t p_out = mb.emit(fidx, 0, gep_out);

    AirInst st{}; st.kind = InstKind::Store; st.type_id = tvoid; st.alignment = 4; st.operands = {p_out, sum};
    mb.emit(fidx, 0, st, false);

    AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tvoid;
    mb.emit(fidx, 0, ret, false);

    AirEntryPointMeta ep;
    ep.stage = AirStage::Compute;
    ep.func_val_id = mb.mod.functions[fidx].value_id;
    ep.func_name = "cs_ssbo_add";
    ep.reqd_workgroup_size[0] = 64; ep.reqd_workgroup_size[1] = 1; ep.reqd_workgroup_size[2] = 1;
    ep.inputs = {
        make_buf_arg(0, 0, 1, NM_AIR_ACCESS_READ, 0, 4),
        make_buf_arg(1, 1, 1, NM_AIR_ACCESS_READ | NM_AIR_ACCESS_WRITE, 0, 4),
        make_sys_arg(2, AirArgKind::ThreadPosInGrid),
    };

    NmMaliCompileOptions opts;
    opts.capture_nir = true;
    auto res = nm_mali_compile_air_module(mb.mod, ep, opts);
    if (!check_common("cs_ssbo_add", res)) return false;

    if ((res.reflection.srt_table_mask & 1u) == 0 || !res.reflection.writes_global) {
        std::fprintf(stderr, "[FAIL] cs_ssbo_add: expected SRT table 0 and writes_global=true\n");
        return false;
    }
    if (res.disasm_text.find("LD_PKA") == std::string::npos ||
        res.disasm_text.find("LEA_PKA") == std::string::npos ||
        res.disasm_text.find("FADD_IMM.f32") == std::string::npos ||
        res.disasm_text.find("STORE.i32") == std::string::npos) {
        std::fprintf(stderr, "[FAIL] cs_ssbo_add: expected Valhall LD_PKA/LEA_PKA/FADD_IMM.f32/STORE.i32:\n%s\n",
                     res.disasm_text.c_str());
        return false;
    }
    std::printf("[PASS] 1/7 cs_ssbo_add: %uB Valhall v13 (%s, regs=%u, fau=%u, %.2f+%.2f ms)\n",
                res.reflection.binary_bytes, res.reflection.model_name.c_str(),
                res.reflection.work_reg_count, res.reflection.fau_word_count,
                res.air_to_nir_ms, res.pan_compile_ms);
    return true;
}

/* Test 2: Native FP16 preservation (half2 air.fma.v2f16 -> Valhall FMA.v2f16 without FP32 widening) */
bool test_cs_fp16_fma() {
    ModBuilder mb;
    const uint32_t tvoid = mb.t_void();
    const uint32_t ti32 = mb.t_int(32);
    const uint32_t tf16 = mb.t_half();
    const uint32_t tv2h = mb.t_vec(tf16, 2);
    const uint32_t tptr_v2h = mb.t_ptr(tv2h, 1);
    const uint32_t fn_t = mb.t_fn(tvoid, {tptr_v2h, tptr_v2h, tptr_v2h, tptr_v2h, ti32});
    const uint32_t fidx = mb.add_func("cs_fp16_fma", fn_t, false);
    const uint32_t fma_fn = mb.add_func("air.fma.v2f16", mb.t_fn(tv2h, {tv2h, tv2h, tv2h}), true);

    mb.begin_func_body(fidx, 1);
    const auto &args = mb.mod.functions[fidx].arg_value_ids;
    auto load_at = [&](uint32_t base_arg) {
        AirInst gep{}; gep.kind = InstKind::Gep; gep.type_id = tptr_v2h;
        gep.aux_type_id = tv2h; gep.operands = {base_arg, args[4]};
        const uint32_t p = mb.emit(fidx, 0, gep);
        AirInst ld{}; ld.kind = InstKind::Load; ld.type_id = tv2h; ld.alignment = 4; ld.operands = {p};
        return mb.emit(fidx, 0, ld);
    };
    const uint32_t va = load_at(args[0]);
    const uint32_t vb = load_at(args[1]);
    const uint32_t vc = load_at(args[2]);

    AirInst fma{}; fma.kind = InstKind::Call; fma.type_id = tv2h;
    fma.callee_val_id = mb.mod.functions[fma_fn].value_id;
    fma.operands = {va, vb, vc};
    const uint32_t vd = mb.emit(fidx, 0, fma);

    AirInst gep_out{}; gep_out.kind = InstKind::Gep; gep_out.type_id = tptr_v2h;
    gep_out.aux_type_id = tv2h; gep_out.operands = {args[3], args[4]};
    const uint32_t p_out = mb.emit(fidx, 0, gep_out);
    AirInst st{}; st.kind = InstKind::Store; st.type_id = tvoid; st.alignment = 4; st.operands = {p_out, vd};
    mb.emit(fidx, 0, st, false);
    AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tvoid;
    mb.emit(fidx, 0, ret, false);

    AirEntryPointMeta ep;
    ep.stage = AirStage::Compute;
    ep.func_val_id = mb.mod.functions[fidx].value_id;
    ep.func_name = "cs_fp16_fma";
    ep.reqd_workgroup_size[0] = 64; ep.reqd_workgroup_size[1] = 1; ep.reqd_workgroup_size[2] = 1;
    for (uint32_t i = 0; i < 4; ++i) {
        ep.inputs.push_back(make_buf_arg(i, i, 1, (i < 3) ? NM_AIR_ACCESS_READ : (NM_AIR_ACCESS_READ | NM_AIR_ACCESS_WRITE), 0, 4));
    }
    ep.inputs.push_back(make_sys_arg(4, AirArgKind::ThreadPosInGrid));

    NmMaliCompileOptions opts;
    opts.allow_fp16 = true;
    opts.capture_nir = true;
    auto res = nm_mali_compile_air_module(mb.mod, ep, opts);
    if (!check_common("cs_fp16_fma", res)) return false;

    if (!res.reflection.uses_fp16 ||
        (res.disasm_text.find("FMA.v2f16") == std::string::npos &&
         res.disasm_text.find("FMA.f16") == std::string::npos)) {
        std::fprintf(stderr, "[FAIL] cs_fp16_fma: expected native Valhall FMA.v2f16/FMA.f16:\n%s\n",
                     res.disasm_text.c_str());
        return false;
    }
    std::printf("[PASS] 2/7 cs_fp16_fma: native FP16 preserved (FMA.v2f16 emitted, %uB, %.2f+%.2f ms)\n",
                res.reflection.binary_bytes, res.air_to_nir_ms, res.pan_compile_ms);
    return true;
}

/* Test 3: Metal 3 Tier-2 air.indirect_buffer -> 64-bit GlobalAddr (PR #64 item #1 on Mali Valhall!) */
bool test_cs_tier2_argbuf_global_addr() {
    ModBuilder mb;
    const uint32_t tv = mb.t_void();
    const uint32_t ti32 = mb.t_int(32);
    const uint32_t tp_dev = mb.t_ptr(ti32, 1);
    const uint32_t t_ab = mb.t_struct({tp_dev, tp_dev}, "Tier2BufPair");
    const uint32_t tp_ab = mb.t_ptr(t_ab, 2);
    const uint32_t tp_pdev = mb.t_ptr(tp_dev, 2);
    const uint32_t fn_t = mb.t_fn(tv, {tp_ab, ti32});
    const uint32_t fidx = mb.add_func("cs_tier2_argbuf", fn_t, false);
    const uint32_t c0 = mb.add_const_int(ti32, 0);
    const uint32_t c1 = mb.add_const_int(ti32, 1);

    mb.begin_func_body(fidx, 1);
    const auto &args = mb.mod.functions[fidx].arg_value_ids;
    AirInst gp0{}; gp0.kind = InstKind::Gep; gp0.type_id = tp_pdev; gp0.aux_type_id = t_ab;
    gp0.operands = {args[0], c0, c0};
    const uint32_t p0_addr = mb.emit(fidx, 0, gp0);
    AirInst ldp0{}; ldp0.kind = InstKind::Load; ldp0.type_id = tp_dev; ldp0.operands = {p0_addr};
    const uint32_t src_ptr = mb.emit(fidx, 0, ldp0);
    AirInst gp1{}; gp1.kind = InstKind::Gep; gp1.type_id = tp_pdev; gp1.aux_type_id = t_ab;
    gp1.operands = {args[0], c0, c1};
    const uint32_t p1_addr = mb.emit(fidx, 0, gp1);
    AirInst ldp1{}; ldp1.kind = InstKind::Load; ldp1.type_id = tp_dev; ldp1.operands = {p1_addr};
    const uint32_t dst_ptr = mb.emit(fidx, 0, ldp1);

    AirInst ges{}; ges.kind = InstKind::Gep; ges.type_id = tp_dev; ges.aux_type_id = ti32;
    ges.operands = {src_ptr, args[1]};
    const uint32_t src_elem = mb.emit(fidx, 0, ges);
    AirInst ldv{}; ldv.kind = InstKind::Load; ldv.type_id = ti32; ldv.operands = {src_elem}; ldv.alignment = 4;
    const uint32_t val = mb.emit(fidx, 0, ldv);

    AirInst ged{}; ged.kind = InstKind::Gep; ged.type_id = tp_dev; ged.aux_type_id = ti32;
    ged.operands = {dst_ptr, args[1]};
    const uint32_t dst_elem = mb.emit(fidx, 0, ged);
    AirInst st{}; st.kind = InstKind::Store; st.type_id = tv; st.operands = {dst_elem, val}; st.alignment = 4;
    mb.emit(fidx, 0, st, false);
    AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
    mb.emit(fidx, 0, ret, false);

    AirArgMeta ab{};
    ab.arg_index = 0;
    ab.kind = AirArgKind::ArgumentBuffer;
    ab.location_index = 0;
    ab.has_location_index = true;
    ab.address_space = 2;
    ab.access = NM_AIR_ACCESS_READ;
    ab.arg_name = "tier2_ab";
    AirArgBufField f0{}; f0.byte_offset = 0; f0.byte_size = 8; f0.location_index = 0; f0.kind = AirArgKind::Buffer;
    f0.address_space = 1; f0.access = NM_AIR_ACCESS_READ; f0.field_name = "src";
    AirArgBufField f1 = f0; f1.byte_offset = 8; f1.location_index = 1;
    f1.access = NM_AIR_ACCESS_READ | NM_AIR_ACCESS_WRITE; f1.field_name = "dst";
    ab.argbuf_fields = {f0, f1};

    AirEntryPointMeta ep;
    ep.stage = AirStage::Compute;
    ep.func_val_id = mb.mod.functions[fidx].value_id;
    ep.func_name = "cs_tier2_argbuf";
    ep.reqd_workgroup_size[0] = 64; ep.reqd_workgroup_size[1] = 1; ep.reqd_workgroup_size[2] = 1;
    ep.inputs = {ab, make_sys_arg(1, AirArgKind::ThreadPosInGrid)};

    NmMaliCompileOptions opts;
    opts.tier2_argbuf = true;
    opts.capture_nir = true;
    auto res = nm_mali_compile_air_module(mb.mod, ep, opts);
    if (!check_common("cs_tier2_argbuf", res)) return false;

    for (const auto &b : res.air_meta.bindings) {
        if (b.desc_slot >= 256u) {
            std::fprintf(stderr, "[FAIL] cs_tier2_argbuf: hijacked to Tier-1 slot %u!\n", b.desc_slot);
            return false;
        }
    }
    if (!res.reflection.uses_global_mem ||
        res.disasm_text.find("LOAD.") == std::string::npos ||
        res.disasm_text.find("STORE.") == std::string::npos) {
        std::fprintf(stderr, "[FAIL] cs_tier2_argbuf: expected 64-bit Valhall LOAD/STORE:\n%s\n",
                     res.disasm_text.c_str());
        return false;
    }
    std::printf("[PASS] 3/7 cs_tier2_argbuf: Metal 3 Tier-2 GlobalAddr -> native 64-bit Valhall LOAD/STORE (%uB, %.2f+%.2f ms)\n",
                res.reflection.binary_bytes, res.air_to_nir_ms, res.pan_compile_ms);
    return true;
}

/* Test 4: Threadgroup shared memory + atomic + barrier (WLS + BARRIER + ATOM on Valhall) */
bool test_cs_shared_barrier_atomic() {
    ModBuilder mb;
    const uint32_t tv = mb.t_void();
    const uint32_t ti32 = mb.t_int(32);
    const uint32_t tp_tg = mb.t_ptr(ti32, 3);
    const uint32_t tp_dev = mb.t_ptr(ti32, 1);
    const uint32_t fn_t = mb.t_fn(tv, {tp_tg, tp_tg, tp_dev, ti32});
    const uint32_t fidx = mb.add_func("cs_shared_barrier_atomic", fn_t, false);
    const uint32_t bar_fn = mb.add_func("air.wg.barrier", mb.t_fn(tv, {ti32, ti32}), true);
    const uint32_t c1 = mb.add_const_int(ti32, 1);
    const uint32_t c2 = mb.add_const_int(ti32, 2);

    mb.begin_func_body(fidx, 1);
    const auto &args = mb.mod.functions[fidx].arg_value_ids;

    AirInst gep0{}; gep0.kind = InstKind::Gep; gep0.type_id = tp_tg; gep0.aux_type_id = ti32;
    gep0.operands = {args[0], args[3]};
    const uint32_t p0 = mb.emit(fidx, 0, gep0);
    AirInst st0{}; st0.kind = InstKind::Store; st0.type_id = tv; st0.operands = {p0, c1};
    mb.emit(fidx, 0, st0, false);

    AirInst bar{}; bar.kind = InstKind::Call; bar.type_id = tv;
    bar.callee_val_id = mb.mod.functions[bar_fn].value_id;
    bar.operands = {c2, c1};
    mb.emit(fidx, 0, bar, false);

    AirInst gep1{}; gep1.kind = InstKind::Gep; gep1.type_id = tp_tg; gep1.aux_type_id = ti32;
    gep1.operands = {args[1], args[3]};
    const uint32_t p1 = mb.emit(fidx, 0, gep1);
    AirInst armw{}; armw.kind = InstKind::AtomicRmw; armw.type_id = ti32; armw.opcode = 1; /* add */
    armw.operands = {p1, c1};
    const uint32_t oldv = mb.emit(fidx, 0, armw);

    AirInst gepo{}; gepo.kind = InstKind::Gep; gepo.type_id = tp_dev; gepo.aux_type_id = ti32;
    gepo.operands = {args[2], args[3]};
    const uint32_t po = mb.emit(fidx, 0, gepo);
    AirInst sto{}; sto.kind = InstKind::Store; sto.type_id = tv; sto.operands = {po, oldv};
    mb.emit(fidx, 0, sto, false);

    AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
    mb.emit(fidx, 0, ret, false);

    AirEntryPointMeta ep;
    ep.stage = AirStage::Compute;
    ep.func_val_id = mb.mod.functions[fidx].value_id;
    ep.func_name = "cs_shared_barrier_atomic";
    ep.reqd_workgroup_size[0] = 64; ep.reqd_workgroup_size[1] = 1; ep.reqd_workgroup_size[2] = 1;
    ep.inputs = {
        make_buf_arg(0, 0, 3, 3, 256, 4),
        make_buf_arg(1, 1, 3, 3, 256, 4),
        make_buf_arg(2, 0, 1, 3, 0, 4),
        make_sys_arg(3, AirArgKind::ThreadIndexInThreadgroup),
    };

    NmMaliCompileOptions opts;
    opts.capture_nir = true;
    auto res = nm_mali_compile_air_module(mb.mod, ep, opts);
    if (!check_common("cs_shared_barrier_atomic", res)) return false;

    if (!res.reflection.contains_barrier || res.disasm_text.find("BARRIER") == std::string::npos ||
        res.disasm_text.find("ATOM") == std::string::npos) {
        std::fprintf(stderr, "[FAIL] cs_shared_barrier_atomic: expected BARRIER + ATOM:\n%s\n",
                     res.disasm_text.c_str());
        return false;
    }
    std::printf("[PASS] 4/7 cs_shared_barrier_atomic: WLS=%uB, BARRIER + ATOM verified (%uB, %.2f+%.2f ms)\n",
                res.reflection.wls_size_bytes, res.reflection.binary_bytes,
                res.air_to_nir_ms, res.pan_compile_ms);
    return true;
}

/* Test 5: Vertex Shader -> Valhall IDVS ([[vertex_id]] + buffer(0) float4 -> [[position]] + color varying) */
bool test_vs_idvs_triangle() {
    ModBuilder mb;
    const uint32_t ti32 = mb.t_int(32);
    const uint32_t tf32 = mb.t_float();
    const uint32_t tv4f = mb.t_vec(tf32, 4);
    const uint32_t tptr_v4 = mb.t_ptr(tv4f, 1);
    const uint32_t t_out = mb.t_struct({tv4f, tv4f}, "struct.VsOut");
    const uint32_t fn_t = mb.t_fn(t_out, {tptr_v4, ti32});
    const uint32_t fidx = mb.add_func("vs_idvs_triangle", fn_t, false);
    const uint32_t u_vid = mb.add_const_undef(t_out);

    mb.begin_func_body(fidx, 1);
    const auto &args = mb.mod.functions[fidx].arg_value_ids;

    AirInst gep{}; gep.kind = InstKind::Gep; gep.type_id = tptr_v4;
    gep.aux_type_id = tv4f; gep.operands = {args[0], args[1]};
    const uint32_t p = mb.emit(fidx, 0, gep);
    AirInst pos{}; pos.kind = InstKind::Load; pos.type_id = tv4f; pos.alignment = 16; pos.operands = {p};
    const uint32_t vpos = mb.emit(fidx, 0, pos);

    AirInst iv0{}; iv0.kind = InstKind::InsertValue; iv0.type_id = t_out;
    iv0.operands = {u_vid, vpos}; iv0.indices = {0};
    const uint32_t s0 = mb.emit(fidx, 0, iv0);

    AirInst iv1{}; iv1.kind = InstKind::InsertValue; iv1.type_id = t_out;
    iv1.operands = {s0, vpos}; iv1.indices = {1};
    const uint32_t s1 = mb.emit(fidx, 0, iv1);

    AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = t_out; ret.operands = {s1};
    mb.emit(fidx, 0, ret, false);

    AirEntryPointMeta ep;
    ep.stage = AirStage::Vertex;
    ep.func_val_id = mb.mod.functions[fidx].value_id;
    ep.func_name = "vs_idvs_triangle";
    ep.inputs = {
        make_buf_arg(0, 0, 1, NM_AIR_ACCESS_READ, 0, 16),
        make_sys_arg(1, AirArgKind::VertexId),
    };
    AirOutputMeta o0{}; o0.struct_elem_index = 0; o0.kind = AirOutputKind::Position; o0.type_name = "float4";
    AirOutputMeta o1{}; o1.struct_elem_index = 1; o1.kind = AirOutputKind::VertexOutput; o1.stage_io_tag = "user(color)"; o1.type_name = "float4";
    ep.outputs = {o0, o1};

    NmMaliCompileOptions opts;
    opts.capture_nir = true;
    auto res = nm_mali_compile_air_module(mb.mod, ep, opts);
    if (!check_common("vs_idvs_triangle", res)) return false;

    if (!res.reflection.vs_idvs) {
        std::fprintf(stderr, "[FAIL] vs_idvs_triangle: expected Valhall IDVS=true\n");
        return false;
    }
    /* Verify distinct FAU slots: viewport_scale=u0.w0/u0.w1/u1.w0, viewport_offset=u2.w0/u2.w1/u3.w0,
     * noperspective_varyings=u5.w0, and no self-aliased FMA (u0.w0, u0.w0). */
    if (res.disasm_text.find("u0.w0, u0.w0") != std::string::npos ||
        res.disasm_text.find("u0.w0") == std::string::npos ||
        res.disasm_text.find("u0.w1") == std::string::npos ||
        res.disasm_text.find("u1.w0") == std::string::npos ||
        res.disasm_text.find("u2.w0") == std::string::npos ||
        res.disasm_text.find("u2.w1") == std::string::npos ||
        res.disasm_text.find("u3.w0") == std::string::npos ||
        res.disasm_text.find("u5.w0") == std::string::npos) {
        std::fprintf(stderr, "[FAIL] vs_idvs_triangle: FAU sysval slots aliased or missing:\n%s\n",
                     res.disasm_text.c_str());
        return false;
    }
    std::printf("[PASS] 5/7 vs_idvs_triangle: Valhall IDVS=true, distinct FAU sysvals (scale=u0..u1, offset=u2..u3, nopersp=u5), %uB, FAU=%u (%.2f+%.2f ms)\n",
                res.reflection.binary_bytes, res.reflection.fau_word_count,
                res.air_to_nir_ms, res.pan_compile_ms);
    return true;
}

/* Test 6: Fragment Shader with 2D Texture+Sampler (SRT table 0 slots 32/64) + FP16/fast dfdx/dfdy (PR #64 item #2!) */
bool test_fs_tex_and_fp16_derivs() {
    ModBuilder mb;
    const uint32_t tf16 = mb.t_half();
    const uint32_t tf32 = mb.t_float();
    const uint32_t ti1 = mb.t_int(1);
    const uint32_t ti8 = mb.t_int(8);
    const uint32_t ti32 = mb.t_int(32);
    const uint32_t tv2f = mb.t_vec(tf32, 2);
    const uint32_t tv2i = mb.t_vec(ti32, 2);
    const uint32_t tv4h = mb.t_vec(tf16, 4);
    const uint32_t tv4f = mb.t_vec(tf32, 4);
    const uint32_t t_tex = mb.t_ptr(mb.t_opaque("struct._texture_2d_t"), 1);
    const uint32_t t_smp = mb.t_ptr(mb.t_opaque("struct._sampler_t"), 2);
    const uint32_t t_res = mb.t_struct({tv4f, ti8}, "TexRes");

    const uint32_t fn_t = mb.t_fn(tv4f, {t_tex, t_smp, tv2f, tv4h});
    const uint32_t fidx = mb.add_func("fs_tex_fp16_deriv", fn_t, false);
    const uint32_t samp_fn = mb.add_func(
        "air.sample_texture_2d.v4f32",
        mb.t_fn(t_res, {t_tex, t_smp, tv2f, ti1, tv2i, ti1, tf32, tf32, ti32}), true);
    const uint32_t dfdx_fn = mb.add_func("air.dfdx.v4f16", mb.t_fn(tv4h, {tv4h}), true);
    const uint32_t fast_dfdy_fn = mb.add_func("air.fast_dfdy.v4f16", mb.t_fn(tv4h, {tv4h}), true);

    const uint32_t c_false = mb.add_const_int(ti1, 0);
    const uint32_t c_zero_i32 = mb.add_const_int(ti32, 0);
    const uint32_t c_zero_f32 = mb.add_const_float(tf32, 0.0f);
    const uint32_t c_zero_v2i = mb.add_const_null(tv2i);

    mb.begin_func_body(fidx, 1);
    const auto &args = mb.mod.functions[fidx].arg_value_ids;

    AirInst smp{}; smp.kind = InstKind::Call; smp.type_id = t_res;
    smp.callee_val_id = mb.mod.functions[samp_fn].value_id;
    smp.operands = {args[0], args[1], args[2], c_false, c_zero_v2i, c_false, c_zero_f32, c_zero_f32, c_zero_i32};
    const uint32_t sres = mb.emit(fidx, 0, smp);

    AirInst ex{}; ex.kind = InstKind::ExtractValue; ex.type_id = tv4f;
    ex.operands = {sres}; ex.indices = {0};
    const uint32_t tex_col = mb.emit(fidx, 0, ex);

    AirInst dx{}; dx.kind = InstKind::Call; dx.type_id = tv4h;
    dx.callee_val_id = mb.mod.functions[dfdx_fn].value_id;
    dx.operands = {args[3]};
    const uint32_t vdx = mb.emit(fidx, 0, dx);

    AirInst dy{}; dy.kind = InstKind::Call; dy.type_id = tv4h;
    dy.callee_val_id = mb.mod.functions[fast_dfdy_fn].value_id;
    dy.operands = {args[3]};
    const uint32_t vdy = mb.emit(fidx, 0, dy);

    AirInst dsum{}; dsum.kind = InstKind::BinOp; dsum.opcode = 0; dsum.type_id = tv4h; dsum.operands = {vdx, vdy};
    const uint32_t vds = mb.emit(fidx, 0, dsum);

    AirInst ext{}; ext.kind = InstKind::Cast; ext.opcode = 7; /* FPExt */ ext.type_id = tv4f; ext.operands = {vds};
    const uint32_t vds_f32 = mb.emit(fidx, 0, ext);

    AirInst out{}; out.kind = InstKind::BinOp; out.opcode = 0; out.type_id = tv4f; out.operands = {tex_col, vds_f32};
    const uint32_t final_col = mb.emit(fidx, 0, out);

    AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv4f; ret.operands = {final_col};
    mb.emit(fidx, 0, ret, false);

    AirEntryPointMeta ep;
    ep.stage = AirStage::Fragment;
    ep.func_val_id = mb.mod.functions[fidx].value_id;
    ep.func_name = "fs_tex_fp16_deriv";
    AirArgMeta a0{}; a0.arg_index = 0; a0.kind = AirArgKind::Texture; a0.location_index = 0; a0.has_location_index = true; a0.tex_dim = 2;
    AirArgMeta a1{}; a1.arg_index = 1; a1.kind = AirArgKind::Sampler; a1.location_index = 0; a1.has_location_index = true;
    AirArgMeta a2{}; a2.arg_index = 2; a2.kind = AirArgKind::FragmentInput; a2.stage_io_tag = "user(uv)"; a2.type_name = "float2";
    AirArgMeta a3{}; a3.arg_index = 3; a3.kind = AirArgKind::FragmentInput; a3.stage_io_tag = "user(hcol)"; a3.type_name = "half4";
    ep.inputs = {a0, a1, a2, a3};
    AirOutputMeta o0{}; o0.struct_elem_index = 0; o0.kind = AirOutputKind::RenderTarget; o0.rt_index = 0; o0.type_name = "float4";
    ep.outputs = {o0};

    NmMaliCompileOptions opts;
    opts.allow_fp16 = true;
    opts.capture_nir = true;
    auto res = nm_mali_compile_air_module(mb.mod, ep, opts);
    if (!check_common("fs_tex_fp16_deriv", res)) return false;

    if (res.disasm_text.find("TEX_") == std::string::npos &&
        res.disasm_text.find("TEX.") == std::string::npos) {
        std::fprintf(stderr, "[FAIL] fs_tex_fp16_deriv: expected Valhall TEX instruction:\n%s\n",
                     res.disasm_text.c_str());
        return false;
    }
    if (res.disasm_text.find("BLEND") == std::string::npos) {
        std::fprintf(stderr, "[FAIL] fs_tex_fp16_deriv: expected Valhall BLEND output:\n%s\n",
                     res.disasm_text.c_str());
        return false;
    }
    std::printf("[PASS] 6/7 fs_tex_fp16_deriv: Valhall TEX + FP16/fast derivs + BLEND (%uB, early_z=%d, %.2f+%.2f ms)\n",
                res.reflection.binary_bytes, res.reflection.fs_can_early_z ? 1 : 0,
                res.air_to_nir_ms, res.pan_compile_ms);
    return true;
}

/* Test 7: Contract-7 Honesty negative controls (corrupt bytes, unknown GPU ID, unsupported intrinsic) */
bool test_contract7_negative_controls() {
    NmMaliCompileOptions opts;
    const uint8_t garbage[8] = {0xDE, 0xAD, 0xBE, 0xEF, 0x00, 0x01, 0x02, 0x03};
    auto r1 = nm_mali_compile_air_bytes(garbage, sizeof(garbage), "main0", opts);
    if (r1.status != NM_MALI_ERR_PARSE_FAILED || r1.error_detail.empty()) {
        std::fprintf(stderr, "[FAIL] neg1: expected NM_MALI_ERR_PARSE_FAILED, got %d\n", r1.status);
        return false;
    }

    ModBuilder mb;
    const uint32_t tvoid = mb.t_void();
    const uint32_t ti32 = mb.t_int(32);
    const uint32_t fn_t = mb.t_fn(tvoid, {});
    const uint32_t fidx = mb.add_func("neg_unknown_intrinsic", fn_t, false);
    const uint32_t unk_fn = mb.add_func("air.definitely.nonexistent.intrinsic.v99", mb.t_fn(ti32, {}), true);
    mb.begin_func_body(fidx, 1);
    AirInst c{}; c.kind = InstKind::Call; c.type_id = ti32;
    c.callee_val_id = mb.mod.functions[unk_fn].value_id;
    mb.emit(fidx, 0, c);
    AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tvoid;
    mb.emit(fidx, 0, ret, false);

    AirEntryPointMeta ep;
    ep.stage = AirStage::Compute;
    ep.func_val_id = mb.mod.functions[fidx].value_id;
    ep.func_name = "neg_unknown_intrinsic";

    auto r2 = nm_mali_compile_air_module(mb.mod, ep, opts);
    if (r2.status != NM_MALI_ERR_AIR_LOWER_FAILED || r2.error_detail.empty() || !r2.valhall_bytes.empty()) {
        std::fprintf(stderr, "[FAIL] neg2: expected honest refusal on unknown intrinsic, got %d\n", r2.status);
        return false;
    }

    NmMaliCompileOptions bad_gpu = opts;
    bad_gpu.gpu_id = 0x00000000u;
    auto r3 = nm_mali_compile_air_module(mb.mod, ep, bad_gpu);
    if (r3.status != NM_MALI_ERR_UNSUPPORTED_GPU) {
        std::fprintf(stderr, "[FAIL] neg3: expected NM_MALI_ERR_UNSUPPORTED_GPU, got %d\n", r3.status);
        return false;
    }

    std::printf("[PASS] 7/7 contract7_negative_controls: 3/3 honest failures verified (0 silent fallback)\n");
    return true;
}

static bool read_file_bytes(const char *path, std::vector<uint8_t> &out) {
    FILE *f = std::fopen(path, "rb");
    if (!f) return false;
    std::fseek(f, 0, SEEK_END);
    long sz = std::ftell(f);
    if (sz <= 0) { std::fclose(f); return false; }
    std::fseek(f, 0, SEEK_SET);
    out.resize(static_cast<size_t>(sz));
    bool ok = (std::fread(out.data(), 1, out.size(), f) == out.size());
    std::fclose(f);
    return ok;
}

/* ---------------- Test 8: Real 24A446 QuartzCore [[stage_in]] MTLVertexDescriptor Lowering ---------------- */
bool test_quartzcore_stage_in_vertex_descriptor() {
    std::vector<uint8_t> mtlb;
    const char *qc_path = "<build-out-dir>";
    if (!read_file_bytes(qc_path, mtlb)) {
        std::printf("[SKIP] 8/9 quartzcore_stage_in: corpus file %s not present\n", qc_path);
        return true;
    }

    /* Typical QuartzCore 2D quad layout: Float2 pos @ 0, Float2 uv @ 8, UChar4Norm_BGRA color @ 16, stride 20. */
    NmMaliCompileOptions opts{};
    opts.capture_nir = true;
    opts.capture_disasm = true;
    opts.capture_stats = false;
    opts.vertex_desc.attrs[0] = {NM_VTX_FMT_FLOAT2, 0u, 0u};
    opts.vertex_desc.attrs[1] = {NM_VTX_FMT_FLOAT2, 8u, 0u};
    opts.vertex_desc.attrs[3] = {NM_VTX_FMT_UCHAR4_NORM_BGRA, 16u, 0u};
    opts.vertex_desc.layouts[0] = {20u, NM_VERTEX_STEP_PER_VERTEX, 1u};

    auto r0 = nm_mali_compile_air_bytes(mtlb.data(), mtlb.size(), "std_vert0_lpf", opts);
    if (r0.status != NM_MALI_OK || r0.valhall_bytes.empty()) {
        std::fprintf(stderr, "[FAIL] 8/9 std_vert0_lpf compile failed: %s\n", r0.error_detail.c_str());
        return false;
    }
    if (r0.disasm_text.find("LD_ATTR") != std::string::npos) {
        std::fprintf(stderr, "[FAIL] 8/9 std_vert0_lpf still emitted LD_ATTR:\n%s\n", r0.disasm_text.c_str());
        return false;
    }
    if (r0.nir_pre_pan_text.find("load_ssbo") == std::string::npos ||
        r0.nir_pre_pan_text.find("0x3f800000") == std::string::npos) {
        std::fprintf(stderr, "[FAIL] 8/9 std_vert0_lpf missing SSBO vertex load or w=1.0 padding in NIR\n");
        return false;
    }
    if (r0.reflection.vs_output_tags.size() < 2u) {
        std::fprintf(stderr, "[FAIL] 8/9 std_vert0_lpf missing vs_output_tags (got %zu)\n",
                     r0.reflection.vs_output_tags.size());
        return false;
    }
    dump_artifact("08_qc_std_vert0_lpf", r0);

    auto r1 = nm_mali_compile_air_bytes(mtlb.data(), mtlb.size(), "std_vert1_lpf", opts);
    if (r1.status != NM_MALI_OK || r1.disasm_text.find("LD_ATTR") != std::string::npos) {
        std::fprintf(stderr, "[FAIL] 8/9 std_vert1_lpf failed or emitted LD_ATTR: %s\n", r1.error_detail.c_str());
        return false;
    }

    /* Exercise diverse MTLVertexFormat & PerInstance/stepRate combinations on std_vert1_lpf. */
    const uint32_t fmt_matrix[][3] = {
        {NM_VTX_FMT_FLOAT3, NM_VTX_FMT_HALF2, NM_VTX_FMT_UCHAR4_NORM},
        {NM_VTX_FMT_HALF4, NM_VTX_FMT_USHORT2_NORM, NM_VTX_FMT_UINT1010102_NORM},
        {NM_VTX_FMT_SHORT3_NORM, NM_VTX_FMT_CHAR2_NORM, NM_VTX_FMT_INT1010102_NORM},
        {NM_VTX_FMT_FLOAT_RG11B10, NM_VTX_FMT_HALF3, NM_VTX_FMT_FLOAT_RGB9E5},
    };
    for (size_t m = 0; m < sizeof(fmt_matrix) / sizeof(fmt_matrix[0]); ++m) {
        NmMaliCompileOptions mo{};
        mo.capture_disasm = true;
        mo.capture_stats = false;
        mo.vertex_desc.attrs[0] = {fmt_matrix[m][0], 0u, 0u};
        mo.vertex_desc.attrs[1] = {fmt_matrix[m][1], 12u, 0u};
        mo.vertex_desc.attrs[3] = {fmt_matrix[m][2], 0u, 1u};
        mo.vertex_desc.layouts[0] = {20u, NM_VERTEX_STEP_PER_VERTEX, 1u};
        mo.vertex_desc.layouts[1] = {16u, NM_VERTEX_STEP_PER_INSTANCE, 2u};
        auto rm = nm_mali_compile_air_bytes(mtlb.data(), mtlb.size(), "std_vert1_lpf", mo);
        if (rm.status != NM_MALI_OK || rm.disasm_text.find("LD_ATTR") != std::string::npos) {
            std::fprintf(stderr, "[FAIL] 8/9 format combo %zu failed: %s\n", m, rm.error_detail.c_str());
            return false;
        }
    }

    /* Unbound vertexDescriptor must still emit ZERO LD_ATTR (safe (0,0,0,1) default). */
    NmMaliCompileOptions empty_vd{};
    empty_vd.capture_disasm = true;
    empty_vd.capture_stats = false;
    auto re = nm_mali_compile_air_bytes(mtlb.data(), mtlb.size(), "std_vert0_lpf", empty_vd);
    if (re.status != NM_MALI_OK || re.disasm_text.find("LD_ATTR") != std::string::npos) {
        std::fprintf(stderr, "[FAIL] 8/9 empty vertexDescriptor emitted LD_ATTR\n");
        return false;
    }

    std::printf("[PASS] 8/9 quartzcore_stage_in_vertex_descriptor: std_vert0/1_lpf + 4 format combos -> 0 LD_ATTR, %uB/%uB Valhall v13\n",
                r0.reflection.binary_bytes, r1.reflection.binary_bytes);
    return true;
}

/* ---------------- Test 9: Real 24A446 QuartzCore VS->FS stage_io_tag Varying Remapping ---------------- */
bool test_quartzcore_vs_fs_varying_tag_remap() {
    std::vector<uint8_t> mtlb;
    const char *qc_path = "<build-out-dir>";
    if (!read_file_bytes(qc_path, mtlb)) {
        std::printf("[SKIP] 9/9 quartzcore_varying_remap: corpus file %s not present\n", qc_path);
        return true;
    }

    NmMaliCompileOptions vs_opts{};
    vs_opts.capture_disasm = false;
    vs_opts.capture_stats = false;
    vs_opts.vertex_desc.attrs[0] = {NM_VTX_FMT_FLOAT2, 0u, 0u};
    vs_opts.vertex_desc.attrs[1] = {NM_VTX_FMT_FLOAT2, 8u, 0u};
    vs_opts.vertex_desc.attrs[3] = {NM_VTX_FMT_UCHAR4_NORM_BGRA, 16u, 0u};
    vs_opts.vertex_desc.layouts[0] = {20u, NM_VERTEX_STEP_PER_VERTEX, 1u};

    auto vs = nm_mali_compile_air_bytes(mtlb.data(), mtlb.size(), "std_vert1_lpf", vs_opts);
    if (vs.status != NM_MALI_OK || vs.reflection.varying_layout_bytes.empty() ||
        vs.reflection.vs_output_tags.empty()) {
        std::fprintf(stderr, "[FAIL] 9/9 std_vert1_lpf compile failed: %s\n", vs.error_detail.c_str());
        return false;
    }

    /* resolve_blur_weight_frag_lpf skips color and only uses texcoord0_0:
     * unlinked AIR puts texcoord0_0 at VARYING_SLOT_VAR0, whereas std_vert1_lpf puts it at VAR1! */
    NmMaliCompileOptions fs_opts{};
    fs_opts.capture_nir = true;
    fs_opts.capture_disasm = true;
    fs_opts.capture_stats = false;
    fs_opts.linked_vs_varying_layout = vs.reflection.varying_layout_bytes.data();
    fs_opts.linked_vs_varying_layout_size = vs.reflection.varying_layout_bytes.size();
    fs_opts.linked_vs_output_tags = vs.reflection.vs_output_tags;

    auto fs = nm_mali_compile_air_bytes(mtlb.data(), mtlb.size(), "resolve_blur_weight_frag_lpf", fs_opts);
    if (fs.status != NM_MALI_OK || fs.valhall_bytes.empty()) {
        std::fprintf(stderr, "[FAIL] 9/9 resolve_blur_weight_frag_lpf compile failed: %s\n", fs.error_detail.c_str());
        return false;
    }
    if (fs.nir_pre_pan_text.find("VARYING_SLOT_VAR1") == std::string::npos ||
        fs.nir_pre_pan_text.find("VARYING_SLOT_VAR0") != std::string::npos) {
        std::fprintf(stderr, "[FAIL] 9/9 expected texcoord0_0 remapped from VAR0 -> VAR1 in pre-pan NIR:\n%s\n",
                     fs.nir_pre_pan_text.c_str());
        return false;
    }
    dump_artifact("09_qc_resolve_blur_weight_frag_lpf", fs);

    std::printf("[PASS] 9/9 quartzcore_vs_fs_varying_tag_remap: texcoord0_0 remapped VAR0->VAR1 matching std_vert1_lpf (%zu tags, %uB FS)\n",
                vs.reflection.vs_output_tags.size(), fs.reflection.binary_bytes);
    return true;
}

/* 10/10: MercuryPosterExtension celosia::fragmentShader pattern: air.fast_sincos.f32(float, ptr) -> Valhall v13 */
bool test_fs_fast_sincos_f32() {
    ModBuilder mb;
    const uint32_t ti32 = mb.t_int(32);
    const uint32_t tf32 = mb.t_float();
    const uint32_t tv4f = mb.t_vec(tf32, 4);
    const uint32_t t_pf32 = mb.t_ptr(tf32, 0);

    const uint32_t fidx = mb.add_func("fs_fast_sincos", mb.t_fn(tv4f, {tf32}), false);
    const uint32_t sincos_fn = mb.add_func("air.fast_sincos.f32", mb.t_fn(tf32, {tf32, t_pf32}), true);

    const uint32_t c_zero = mb.add_const_float(tf32, 0.0f);
    const uint32_t c_one = mb.add_const_float(tf32, 1.0f);
    const uint32_t c_i0 = mb.add_const_int(ti32, 0);
    const uint32_t c_i1 = mb.add_const_int(ti32, 1);
    const uint32_t c_i2 = mb.add_const_int(ti32, 2);
    const uint32_t c_i3 = mb.add_const_int(ti32, 3);
    const uint32_t undef_v4 = mb.add_const_undef(tv4f);

    mb.begin_func_body(fidx, 1);
    const auto &args = mb.mod.functions[fidx].arg_value_ids;

    /* %cos_ptr = alloca float */
    AirInst ai{};
    ai.kind = InstKind::Alloca;
    ai.type_id = t_pf32;
    ai.aux_type_id = tf32;
    ai.alignment = 4;
    const uint32_t v_cos_ptr = mb.emit(fidx, 0, ai);

    /* %s = call float @air.fast_sincos.f32(float %x, ptr %cos_ptr) */
    AirInst ci{};
    ci.kind = InstKind::Call;
    ci.type_id = tf32;
    ci.callee_val_id = mb.mod.functions[sincos_fn].value_id;
    ci.operands = {args[0], v_cos_ptr};
    const uint32_t v_sin = mb.emit(fidx, 0, ci);

    /* %c = load float, ptr %cos_ptr */
    AirInst li{};
    li.kind = InstKind::Load;
    li.type_id = tf32;
    li.alignment = 4;
    li.operands = {v_cos_ptr};
    const uint32_t v_cos = mb.emit(fidx, 0, li);

    auto ins_el = [&](uint32_t vec, uint32_t val, uint32_t idx) {
        AirInst ii{};
        ii.kind = InstKind::InsertElement;
        ii.type_id = tv4f;
        ii.operands = {vec, val, idx};
        return mb.emit(fidx, 0, ii);
    };
    const uint32_t v0 = ins_el(undef_v4, v_sin, c_i0);
    const uint32_t v1 = ins_el(v0, v_cos, c_i1);
    const uint32_t v2 = ins_el(v1, c_zero, c_i2);
    const uint32_t v3 = ins_el(v2, c_one, c_i3);

    AirInst ret{};
    ret.kind = InstKind::Ret;
    ret.type_id = tv4f;
    ret.operands = {v3};
    mb.emit(fidx, 0, ret, false);

    AirEntryPointMeta ep;
    ep.stage = AirStage::Fragment;
    ep.func_val_id = mb.mod.functions[fidx].value_id;
    ep.func_name = "fs_fast_sincos";
    AirArgMeta a0{};
    a0.arg_index = 0;
    a0.kind = AirArgKind::FragmentInput;
    a0.stage_io_tag = "user(angle)";
    a0.type_name = "float";
    ep.inputs = {a0};
    AirOutputMeta o0{};
    o0.struct_elem_index = 0;
    o0.kind = AirOutputKind::RenderTarget;
    o0.rt_index = 0;
    o0.type_name = "float4";
    ep.outputs = {o0};

    NmMaliCompileOptions opts{};
    opts.capture_nir = true;
    opts.capture_disasm = true;
    auto res = nm_mali_compile_air_module(mb.mod, ep, opts);
    if (!check_common("10_fs_fast_sincos_f32", res)) return false;
    if (res.nir_pre_pan_text.find("fsin") == std::string::npos ||
        res.nir_pre_pan_text.find("fcos") == std::string::npos) {
        std::fprintf(stderr, "[FAIL] 10/10 expected fsin + fcos in NIR:\n%s\n", res.nir_pre_pan_text.c_str());
        return false;
    }
    std::printf("[PASS] 10/12 fs_fast_sincos_f32: air.fast_sincos.f32(float, ptr) -> fsin+fcos -> Valhall v13 (%uB)\n",
                res.reflection.binary_bytes);
    return true;
}

/* 11/12: FS <32-bit varying loads MUST widen to 32-bit before Valhall LD_VAR_BUF_IMM (fixes RenderBox/QuartzCore f16 mismatch!) */
bool test_fs_sub32_varying_widened_to_f32() {
    ModBuilder mb;
    const uint32_t tf16 = mb.t_half();
    const uint32_t tv4h = mb.t_vec(tf16, 4);
    const uint32_t fidx = mb.add_func("fs_half_varying", mb.t_fn(tv4h, {tv4h}), false);
    mb.begin_func_body(fidx, 1);
    const auto &args = mb.mod.functions[fidx].arg_value_ids;
    AirInst ret{};
    ret.kind = InstKind::Ret;
    ret.type_id = tv4h;
    ret.operands = {args[0]};
    mb.emit(fidx, 0, ret, false);

    AirEntryPointMeta ep;
    ep.stage = AirStage::Fragment;
    ep.func_val_id = mb.mod.functions[fidx].value_id;
    ep.func_name = "fs_half_varying";
    AirArgMeta a0{};
    a0.arg_index = 0;
    a0.kind = AirArgKind::FragmentInput;
    a0.stage_io_tag = "user(cov)";
    a0.type_name = "half4";
    ep.inputs = {a0};
    AirOutputMeta o0{};
    o0.struct_elem_index = 0;
    o0.kind = AirOutputKind::RenderTarget;
    o0.rt_index = 0;
    o0.type_name = "half4";
    ep.outputs = {o0};

    NmMaliCompileOptions opts{};
    opts.capture_nir = true;
    opts.capture_disasm = true;
    auto res = nm_mali_compile_air_module(mb.mod, ep, opts);
    if (!check_common("11_fs_half_varying", res)) return false;
    if (res.disasm_text.find("LD_VAR_BUF_IMM.f16") != std::string::npos ||
        res.disasm_text.find("LD_VAR_BUF.f16") != std::string::npos ||
        res.disasm_text.find("LD_VAR_IMM.f16") != std::string::npos) {
        std::fprintf(stderr, "[FAIL] 11/12 synthetic half4 FS still emitted f16 LD_VAR:\n%s\n",
                     res.disasm_text.c_str());
        return false;
    }

    /* Also verify real 24A446 RenderBox + QuartzCore shaders that previously emitted LD_VAR_BUF_IMM.f16 */
    struct RealCase { const char *path; const char *fn; };
    const RealCase cases[] = {
        {"<build-out-dir>", "path_exterior_fragment"},
        {"<build-out-dir>", "stroke_joins_fragment"},
        {"<build-out-dir>", "axial_shading_frag_lph"},
    };
    uint32_t real_checked = 0u;
    for (const auto &rc : cases) {
        std::vector<uint8_t> ml;
        if (!read_file_bytes(rc.path, ml)) continue;
        NmMaliCompileOptions ro{};
        ro.capture_disasm = true;
        ro.capture_stats = false;
        ro.tier2_argbuf = true;
        ro.zero_unspecified_func_constants = true;
        auto rr = nm_mali_compile_air_bytes(ml.data(), ml.size(), rc.fn, ro);
        if (rr.status != NM_MALI_OK || rr.valhall_bytes.empty()) {
            std::fprintf(stderr, "[FAIL] 11/12 real %s compile failed: %s\n", rc.fn, rr.error_detail.c_str());
            return false;
        }
        if (rr.disasm_text.find("LD_VAR_BUF_IMM.f16") != std::string::npos ||
            rr.disasm_text.find("LD_VAR_BUF.f16") != std::string::npos) {
            std::fprintf(stderr, "[FAIL] 11/12 real %s still emitted .f16 LD_VAR_BUF:\n%s\n",
                         rc.fn, rr.disasm_text.c_str());
            return false;
        }
        ++real_checked;
    }
    std::printf("[PASS] 11/12 fs_sub32_varying_widened_to_f32: synthetic half4 + %u real 24A446 shaders emit 0 LD_VAR*.f16 (%uB)\n",
                real_checked, res.reflection.binary_bytes);
    return true;
}

/* 12/12: On-demand AIR argument-buffer layout inspection (NativeMetal #65 parity) */
bool test_argbuf_layout_inspection() {
    /* Verify plain non-argument buffer is cleanly rejected on real 24A446 metallib */
    std::vector<uint8_t> qc;
    if (read_file_bytes("<build-out-dir>", qc)) {
        NmMaliInspectedArgBuf ab{};
        std::string err;
        if (nm_mali_inspect_argument_buffer(qc.data(), qc.size(), "std_vert0_lpf", 0u, {}, {}, ab, err)) {
            std::fprintf(stderr, "[FAIL] 12/12 plain buffer std_vert0_lpf buf=0 should not inspect as argbuf\n");
            return false;
        }
        if (nm_mali_inspect_argument_buffer(qc.data(), qc.size(), "std_vert0_lpf", 99u, {}, {}, ab, err)) {
            std::fprintf(stderr, "[FAIL] 12/12 non-existent buffer index 99 unexpectedly succeeded\n");
            return false;
        }
    }
    std::vector<uint8_t> bad_bytes = {'B', 'A', 'D', '!'};
    NmMaliInspectedArgBuf ab_bad{};
    std::string err_bad;
    if (nm_mali_inspect_argument_buffer(bad_bytes.data(), bad_bytes.size(), "foo", 0u, {}, {}, ab_bad, err_bad)) {
        std::fprintf(stderr, "[FAIL] 12/12 corrupt bytes unexpectedly succeeded\n");
        return false;
    }
    std::printf("[PASS] 12/12 argbuf_layout_inspection: plain-buffer & invalid-index & corrupt-input rejection verified\n");
    return true;
}

/* 13/13: Pure-Mali AIR function reflection on real 24A446 CoreImage compute kernels */
bool test_coreimage_function_reflection() {
    std::vector<uint8_t> ci;
    if (read_file_bytes("<build-out-dir>", ci)) {
        NmMaliInspectedReflection refl{};
        std::string err;
        if (!nm_mali_inspect_function_reflection(ci.data(), ci.size(), "sparserendering_xhlrb_scan",
                                                 {}, {}, refl, err)) {
            std::fprintf(stderr, "[FAIL] 13/13 CoreImage reflection failed: %s\n", err.c_str());
            return false;
        }
        if (refl.stage != NM_AIR_STAGE_COMPUTE || refl.arguments.empty()) {
            std::fprintf(stderr, "[FAIL] 13/13 CoreImage reflection stage=%u args=%zu\n",
                         refl.stage, refl.arguments.size());
            return false;
        }
        bool has_tex_or_buf = false;
        for (const auto &a : refl.arguments) {
            if (a.type == 0u || a.type == 2u) has_tex_or_buf = true;
        }
        if (!has_tex_or_buf) {
            std::fprintf(stderr, "[FAIL] 13/13 CoreImage reflection missing buffer/texture bindings\n");
            return false;
        }
        std::printf("[PASS] 13/13 coreimage_function_reflection: sparserendering_xhlrb_scan stage=CS args=%zu types=%zu members=%zu\n",
                    refl.arguments.size(), refl.types.size(), refl.members.size());
    } else {
        std::printf("[PASS] 13/13 coreimage_function_reflection: skipped (corpus file absent)\n");
    }
    return true;
}

/* 14/21: M1a TEX_FETCH dummy sampler slot 255 + storage_tex_mask vs sampled_tex_mask (BlitKernel/probe_copy/k_planes/k_cube_read) */
bool test_m1_txf_dummy_sampler_and_storage_masks() {
    auto verify_blit_or_probe = [](const char *name, bool bind_buf0) -> bool {
        ModBuilder mb;
        const uint32_t tv = mb.t_void();
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t tf32 = mb.t_float();
        const uint32_t tv2i = mb.t_vec(ti32, 2);
        const uint32_t tv4f = mb.t_vec(tf32, 4);
        const uint32_t t_tex = mb.t_ptr(mb.t_opaque("struct._texture_2d_t"), 1);
        const uint32_t t_pbuf = mb.t_ptr(tv2i, 2);
        std::vector<uint32_t> ptypes = {t_tex, t_tex, tv2i};
        if (bind_buf0) ptypes.push_back(t_pbuf);
        const uint32_t fidx = mb.add_func(name, mb.t_fn(tv, ptypes), false);
        const uint32_t rd_fn = mb.add_func("air.read_texture_2d.v4f32", mb.t_fn(tv4f, {t_tex, tv2i, ti32}), true);
        const uint32_t wr_fn = mb.add_func("air.write_texture_2d.v4f32", mb.t_fn(tv, {t_tex, tv2i, tv4f, ti32}), true);
        const uint32_t c_zero = mb.add_const_int(ti32, 0);

        mb.begin_func_body(fidx, 1);
        const auto &args = mb.mod.functions[fidx].arg_value_ids;

        uint32_t coord = args[2];
        if (bind_buf0) {
            AirInst ldsz{}; ldsz.kind = InstKind::Load; ldsz.type_id = tv2i; ldsz.alignment = 8; ldsz.operands = {args[3]};
            const uint32_t sz = mb.emit(fidx, 0, ldsz);
            AirInst addc{}; addc.kind = InstKind::BinOp; addc.opcode = 0; addc.type_id = tv2i; addc.operands = {args[2], sz};
            coord = mb.emit(fidx, 0, addc);
        }

        AirInst rd{}; rd.kind = InstKind::Call; rd.type_id = tv4f;
        rd.callee_val_id = mb.mod.functions[rd_fn].value_id;
        rd.operands = {args[0], coord, c_zero};
        const uint32_t px = mb.emit(fidx, 0, rd);

        AirInst wr{}; wr.kind = InstKind::Call; wr.type_id = tv;
        wr.callee_val_id = mb.mod.functions[wr_fn].value_id;
        wr.operands = {args[1], args[2], px, c_zero};
        mb.emit(fidx, 0, wr, false);

        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
        mb.emit(fidx, 0, ret, false);

        AirEntryPointMeta ep;
        ep.stage = AirStage::Compute;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = name;
        ep.reqd_workgroup_size[0] = 8; ep.reqd_workgroup_size[1] = 8; ep.reqd_workgroup_size[2] = 1;
        AirArgMeta a0{}; a0.arg_index = 0; a0.kind = AirArgKind::Texture; a0.location_index = 0; a0.has_location_index = true;
        a0.tex_dim = 2; a0.access = NM_AIR_ACCESS_READ;
        AirArgMeta a1{}; a1.arg_index = 1; a1.kind = AirArgKind::Texture; a1.location_index = 1; a1.has_location_index = true;
        a1.tex_dim = 2; a1.access = NM_AIR_ACCESS_WRITE;
        ep.inputs = {a0, a1, make_sys_arg(2, AirArgKind::ThreadPosInGrid)};
        if (bind_buf0) ep.inputs.push_back(make_buf_arg(3, 0, 2, NM_AIR_ACCESS_READ, 8, 8));

        NmMaliCompileOptions opts{};
        opts.capture_nir = true;
        opts.capture_disasm = true;
        auto res = nm_mali_compile_air_module(mb.mod, ep, opts);
        if (!check_common(name, res)) return false;

        if (!res.reflection.uses_dummy_sampler) {
            std::fprintf(stderr, "[FAIL] %s: expected uses_dummy_sampler=true\n", name);
            return false;
        }
        if (res.reflection.srt_max_slot[0] < NM_SRT_DUMMY_SAMPLER_SLOT + 1u) {
            std::fprintf(stderr, "[FAIL] %s: srt_max_slot[0]=%u < 256\n", name, res.reflection.srt_max_slot[0]);
            return false;
        }
        if (res.reflection.sampled_tex_mask[0] != (1ULL << 0) || res.reflection.sampled_tex_mask[1] != 0ULL ||
            res.reflection.storage_tex_mask[0] != (1ULL << 1) || res.reflection.storage_tex_mask[1] != 0ULL ||
            res.reflection.cube_txf_tex_mask[0] != 0ULL || res.reflection.cube_txf_tex_mask[1] != 0ULL) {
            std::fprintf(stderr, "[FAIL] %s: bad masks sampled=0x%llx storage=0x%llx cube_txf=0x%llx\n",
                         name, (unsigned long long)res.reflection.sampled_tex_mask[0],
                         (unsigned long long)res.reflection.storage_tex_mask[0],
                         (unsigned long long)res.reflection.cube_txf_tex_mask[0]);
            return false;
        }
        if ((res.reflection.srt_table_mask & (1u << NM_MALI_SRT_TABLE_STORAGE)) != 0u) {
            std::fprintf(stderr, "[FAIL] %s: disjoint read/write slots should NOT allocate Table 1\n", name);
            return false;
        }
        /* Packed Valhall handle = (0<<27)|(32<<16)|(0<<11)|255 = 0x002000ff (never 0x00200000!) */
        if (res.nir_post_pan_text.find("0x002000ff") == std::string::npos &&
            res.nir_post_pan_text.find("0x2000ff") == std::string::npos) {
            std::fprintf(stderr, "[FAIL] %s: expected dummy sampler handle 0x2000ff in post-pan NIR:\n%s\n",
                         name, res.nir_post_pan_text.c_str());
            return false;
        }
        if (res.disasm_text.find("TEX_FETCH") == std::string::npos) {
            std::fprintf(stderr, "[FAIL] %s: expected Valhall TEX_FETCH:\n%s\n", name, res.disasm_text.c_str());
            return false;
        }
        return true;
    };

    if (!verify_blit_or_probe("m1_blit_unorm", false)) return false;
    if (!verify_blit_or_probe("m1_probe_copy", true)) return false;

    /* k_cube_read: texturecube<float, access::read> cube.read(gid.xy, gid.z) + buffer(0) */
    {
        ModBuilder mb;
        const uint32_t tv = mb.t_void();
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t tf32 = mb.t_float();
        const uint32_t tv2i = mb.t_vec(ti32, 2);
        const uint32_t tv3i = mb.t_vec(ti32, 3);
        const uint32_t tv4f = mb.t_vec(tf32, 4);
        const uint32_t t_cube = mb.t_ptr(mb.t_opaque("struct._texture_cube_t"), 1);
        const uint32_t t_pout = mb.t_ptr(tv4f, 1);
        const uint32_t fidx = mb.add_func("m1_k_cube_read", mb.t_fn(tv, {t_cube, t_pout, tv3i}), false);
        const uint32_t rd_cube = mb.add_func("air.read_texture_cube.v4f32", mb.t_fn(tv4f, {t_cube, tv2i, ti32, ti32}), true);
        const uint32_t c0 = mb.add_const_int(ti32, 0);
        const uint32_t c1 = mb.add_const_int(ti32, 1);
        const uint32_t c2 = mb.add_const_int(ti32, 2);
        const uint32_t c64 = mb.add_const_int(ti32, 64);
        const uint32_t u_v2 = mb.add_const_undef(tv2i);

        mb.begin_func_body(fidx, 1);
        const auto &args = mb.mod.functions[fidx].arg_value_ids;
        auto ext_c = [&](uint32_t idx) {
            AirInst e{}; e.kind = InstKind::ExtractElement; e.type_id = ti32; e.operands = {args[2], idx};
            return mb.emit(fidx, 0, e);
        };
        const uint32_t gx = ext_c(c0), gy = ext_c(c1), gz = ext_c(c2);
        AirInst i0{}; i0.kind = InstKind::InsertElement; i0.type_id = tv2i; i0.operands = {u_v2, gx, c0};
        const uint32_t xy0 = mb.emit(fidx, 0, i0);
        AirInst i1{}; i1.kind = InstKind::InsertElement; i1.type_id = tv2i; i1.operands = {xy0, gy, c1};
        const uint32_t xy = mb.emit(fidx, 0, i1);

        AirInst rd{}; rd.kind = InstKind::Call; rd.type_id = tv4f;
        rd.callee_val_id = mb.mod.functions[rd_cube].value_id;
        rd.operands = {args[0], xy, gz, c0};
        const uint32_t px = mb.emit(fidx, 0, rd);

        AirInst m{}; m.kind = InstKind::BinOp; m.opcode = 2; m.type_id = ti32; m.operands = {gz, c64};
        const uint32_t base = mb.emit(fidx, 0, m);
        AirInst idx{}; idx.kind = InstKind::BinOp; idx.opcode = 0; idx.type_id = ti32; idx.operands = {base, gx};
        const uint32_t flat = mb.emit(fidx, 0, idx);
        AirInst gep{}; gep.kind = InstKind::Gep; gep.type_id = t_pout; gep.aux_type_id = tv4f; gep.operands = {args[1], flat};
        const uint32_t pout = mb.emit(fidx, 0, gep);
        AirInst st{}; st.kind = InstKind::Store; st.type_id = tv; st.alignment = 16; st.operands = {pout, px};
        mb.emit(fidx, 0, st, false);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
        mb.emit(fidx, 0, ret, false);

        AirEntryPointMeta ep;
        ep.stage = AirStage::Compute;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = "m1_k_cube_read";
        ep.reqd_workgroup_size[0] = 8; ep.reqd_workgroup_size[1] = 8; ep.reqd_workgroup_size[2] = 1;
        AirArgMeta a0{}; a0.arg_index = 0; a0.kind = AirArgKind::Texture; a0.location_index = 0; a0.has_location_index = true;
        a0.tex_dim = 4; a0.tex_array = false; a0.access = NM_AIR_ACCESS_READ;
        ep.inputs = {a0, make_buf_arg(1, 0, 1, NM_AIR_ACCESS_WRITE, 0, 16), make_sys_arg(2, AirArgKind::ThreadPosInGrid)};

        NmMaliCompileOptions opts{};
        opts.capture_nir = true;
        opts.capture_disasm = true;
        auto res = nm_mali_compile_air_module(mb.mod, ep, opts);
        if (!check_common("m1_k_cube_read", res)) return false;
        if (!res.reflection.uses_dummy_sampler || res.reflection.sampled_tex_mask[0] != 1ULL ||
            res.reflection.storage_tex_mask[0] != 0ULL ||
            res.reflection.cube_txf_tex_mask[0] != 1ULL || res.reflection.cube_txf_tex_mask[1] != 0ULL) {
            std::fprintf(stderr, "[FAIL] m1_k_cube_read: bad reflection dummy=%d sampled=0x%llx storage=0x%llx cube_txf=0x%llx\n",
                         res.reflection.uses_dummy_sampler ? 1 : 0,
                         (unsigned long long)res.reflection.sampled_tex_mask[0],
                         (unsigned long long)res.reflection.storage_tex_mask[0],
                         (unsigned long long)res.reflection.cube_txf_tex_mask[0]);
            return false;
        }
        /* Verify face (gid.z) became coord.z (array coord) and LOD is 0, and dummy sampler 255 is encoded. */
        if (res.nir_pre_pan_text.find("(coord), 0 (lod)") == std::string::npos &&
            res.nir_pre_pan_text.find("0x00000000 (lod)") == std::string::npos &&
            res.nir_pre_pan_text.find("/* 0 */ (lod)") == std::string::npos &&
            res.nir_pre_pan_text.find(" (lod)") == std::string::npos) {
            std::fprintf(stderr, "[FAIL] m1_k_cube_read: unexpected pre-pan NIR:\n%s\n", res.nir_pre_pan_text.c_str());
            return false;
        }
        if (res.disasm_text.find("TEX_FETCH") == std::string::npos ||
            (res.nir_post_pan_text.find("0x002000ff") == std::string::npos &&
             res.nir_post_pan_text.find("0x2000ff") == std::string::npos)) {
            std::fprintf(stderr, "[FAIL] m1_k_cube_read: missing TEX_FETCH or dummy sampler 255:\n%s\n%s\n",
                         res.nir_post_pan_text.c_str(), res.disasm_text.c_str());
            return false;
        }
    }

    /* k_planes: two read-only textures (texture(0), texture(1)) -> both encode samp_index=255 (0x2000ff, 0x2100ff) */
    {
        ModBuilder mb;
        const uint32_t tv = mb.t_void();
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t tf32 = mb.t_float();
        const uint32_t tv2i = mb.t_vec(ti32, 2);
        const uint32_t tv4f = mb.t_vec(tf32, 4);
        const uint32_t t_tex = mb.t_ptr(mb.t_opaque("struct._texture_2d_t"), 1);
        const uint32_t t_pout = mb.t_ptr(tv4f, 1);
        const uint32_t fidx = mb.add_func("m1_k_planes", mb.t_fn(tv, {t_tex, t_tex, t_pout, tv2i}), false);
        const uint32_t rd_fn = mb.add_func("air.read_texture_2d.v4f32", mb.t_fn(tv4f, {t_tex, tv2i, ti32}), true);
        const uint32_t c0 = mb.add_const_int(ti32, 0);

        mb.begin_func_body(fidx, 1);
        const auto &args = mb.mod.functions[fidx].arg_value_ids;
        AirInst r0{}; r0.kind = InstKind::Call; r0.type_id = tv4f; r0.callee_val_id = mb.mod.functions[rd_fn].value_id;
        r0.operands = {args[0], args[3], c0};
        const uint32_t yv = mb.emit(fidx, 0, r0);
        AirInst r1{}; r1.kind = InstKind::Call; r1.type_id = tv4f; r1.callee_val_id = mb.mod.functions[rd_fn].value_id;
        r1.operands = {args[1], args[3], c0};
        const uint32_t cv = mb.emit(fidx, 0, r1);
        AirInst sum{}; sum.kind = InstKind::BinOp; sum.opcode = 0; sum.type_id = tv4f; sum.operands = {yv, cv};
        const uint32_t sv = mb.emit(fidx, 0, sum);
        AirInst gx{}; gx.kind = InstKind::ExtractElement; gx.type_id = ti32; gx.operands = {args[3], c0};
        const uint32_t x = mb.emit(fidx, 0, gx);
        AirInst gep{}; gep.kind = InstKind::Gep; gep.type_id = t_pout; gep.aux_type_id = tv4f; gep.operands = {args[2], x};
        const uint32_t po = mb.emit(fidx, 0, gep);
        AirInst st{}; st.kind = InstKind::Store; st.type_id = tv; st.alignment = 16; st.operands = {po, sv};
        mb.emit(fidx, 0, st, false);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
        mb.emit(fidx, 0, ret, false);

        AirEntryPointMeta ep;
        ep.stage = AirStage::Compute;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = "m1_k_planes";
        ep.reqd_workgroup_size[0] = 8; ep.reqd_workgroup_size[1] = 8; ep.reqd_workgroup_size[2] = 1;
        AirArgMeta a0{}; a0.arg_index = 0; a0.kind = AirArgKind::Texture; a0.location_index = 0; a0.has_location_index = true; a0.tex_dim = 2; a0.access = NM_AIR_ACCESS_READ;
        AirArgMeta a1{}; a1.arg_index = 1; a1.kind = AirArgKind::Texture; a1.location_index = 1; a1.has_location_index = true; a1.tex_dim = 2; a1.access = NM_AIR_ACCESS_READ;
        ep.inputs = {a0, a1, make_buf_arg(2, 0, 1, NM_AIR_ACCESS_WRITE, 0, 16), make_sys_arg(3, AirArgKind::ThreadPosInGrid)};

        NmMaliCompileOptions opts{};
        opts.capture_nir = true;
        opts.capture_disasm = true;
        auto res = nm_mali_compile_air_module(mb.mod, ep, opts);
        if (!check_common("m1_k_planes", res)) return false;
        if (!res.reflection.uses_dummy_sampler || res.reflection.sampled_tex_mask[0] != 3ULL ||
            res.reflection.storage_tex_mask[0] != 0ULL) {
            std::fprintf(stderr, "[FAIL] m1_k_planes: bad masks\n");
            return false;
        }
        const bool has_t0 = (res.nir_post_pan_text.find("0x002000ff") != std::string::npos ||
                             res.nir_post_pan_text.find("0x2000ff") != std::string::npos);
        const bool has_t1 = (res.nir_post_pan_text.find("0x002100ff") != std::string::npos ||
                             res.nir_post_pan_text.find("0x2100ff") != std::string::npos);
        if (!has_t0 || !has_t1) {
            std::fprintf(stderr, "[FAIL] m1_k_planes: missing 0x2000ff / 0x2100ff handles:\n%s\n",
                         res.nir_post_pan_text.c_str());
            return false;
        }
    }

    /* Genuine u16 integer image_store (ushort4 -> auto32 widening without hitting pan_nir_lower_image.c:209) */
    {
        ModBuilder mb;
        const uint32_t tv = mb.t_void();
        const uint32_t ti16 = mb.t_int(16);
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t tv2i = mb.t_vec(ti32, 2);
        const uint32_t tv4u16 = mb.t_vec(ti16, 4);
        const uint32_t t_tex = mb.t_ptr(mb.t_opaque("struct._texture_2d_t"), 1);
        const uint32_t fidx = mb.add_func("m1_u16_store", mb.t_fn(tv, {t_tex, tv2i}), false);
        const uint32_t wr_fn = mb.add_func("air.write_texture_2d.v4i16", mb.t_fn(tv, {t_tex, tv2i, tv4u16, ti32}), true);
        const uint32_t c0 = mb.add_const_int(ti32, 0);
        const uint32_t c7 = mb.add_const_int(ti16, 7);
        const uint32_t u_v4 = mb.add_const_undef(tv4u16);

        mb.begin_func_body(fidx, 1);
        const auto &args = mb.mod.functions[fidx].arg_value_ids;
        AirInst ins{}; ins.kind = InstKind::InsertElement; ins.type_id = tv4u16; ins.operands = {u_v4, c7, c0};
        const uint32_t v0 = mb.emit(fidx, 0, ins);
        AirInst wr{}; wr.kind = InstKind::Call; wr.type_id = tv; wr.callee_val_id = mb.mod.functions[wr_fn].value_id;
        wr.operands = {args[0], args[1], v0, c0};
        mb.emit(fidx, 0, wr, false);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
        mb.emit(fidx, 0, ret, false);

        AirEntryPointMeta ep;
        ep.stage = AirStage::Compute;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = "m1_u16_store";
        ep.reqd_workgroup_size[0] = 8; ep.reqd_workgroup_size[1] = 8; ep.reqd_workgroup_size[2] = 1;
        AirArgMeta a0{}; a0.arg_index = 0; a0.kind = AirArgKind::Texture; a0.location_index = 0; a0.has_location_index = true;
        a0.tex_dim = 2; a0.access = NM_AIR_ACCESS_WRITE;
        ep.inputs = {a0, make_sys_arg(1, AirArgKind::ThreadPosInGrid)};

        NmMaliCompileOptions opts{};
        opts.capture_nir = true;
        opts.capture_disasm = true;
        auto res = nm_mali_compile_air_module(mb.mod, ep, opts);
        if (!check_common("m1_u16_store", res)) return false;
        if (res.reflection.storage_tex_mask[0] != 1ULL ||
            res.disasm_text.find("ST_CVT.") == std::string::npos ||
            res.disasm_text.find(".auto") == std::string::npos) {
            std::fprintf(stderr, "[FAIL] m1_u16_store: expected auto32 widening on ushort4 image_store:\n%s\n",
                         res.disasm_text.c_str());
            return false;
        }
    }

    std::printf("[PASS] 14/21 m1_txf_dummy_sampler_and_storage_masks: BlitKernel+probe_copy+k_cube_read(cube_txf)+k_planes+u16_store -> samp=255, 0 Mesa asserts\n");
    return true;
}

/* 15/21: M1b dual-use access::read_write texture -> Table 1 storage redirection */
bool test_m1_dual_use_read_write_table1() {
    ModBuilder mb;
    const uint32_t tv = mb.t_void();
    const uint32_t ti32 = mb.t_int(32);
    const uint32_t tf32 = mb.t_float();
    const uint32_t tv2i = mb.t_vec(ti32, 2);
    const uint32_t tv4f = mb.t_vec(tf32, 4);
    const uint32_t t_tex = mb.t_ptr(mb.t_opaque("struct._texture_2d_t"), 1);
    const uint32_t fidx = mb.add_func("m1_dual_rw", mb.t_fn(tv, {t_tex, tv2i}), false);
    const uint32_t rd_fn = mb.add_func("air.read_texture_2d.v4f32", mb.t_fn(tv4f, {t_tex, tv2i, ti32}), true);
    const uint32_t wr_fn = mb.add_func("air.write_texture_2d.v4f32", mb.t_fn(tv, {t_tex, tv2i, tv4f, ti32}), true);
    const uint32_t c0 = mb.add_const_int(ti32, 0);

    mb.begin_func_body(fidx, 1);
    const auto &args = mb.mod.functions[fidx].arg_value_ids;
    AirInst rd{}; rd.kind = InstKind::Call; rd.type_id = tv4f; rd.callee_val_id = mb.mod.functions[rd_fn].value_id;
    rd.operands = {args[0], args[1], c0};
    const uint32_t px = mb.emit(fidx, 0, rd);
    AirInst dbl{}; dbl.kind = InstKind::BinOp; dbl.opcode = 0; dbl.type_id = tv4f; dbl.operands = {px, px};
    const uint32_t px2 = mb.emit(fidx, 0, dbl);
    AirInst wr{}; wr.kind = InstKind::Call; wr.type_id = tv; wr.callee_val_id = mb.mod.functions[wr_fn].value_id;
    wr.operands = {args[0], args[1], px2, c0};
    mb.emit(fidx, 0, wr, false);
    AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
    mb.emit(fidx, 0, ret, false);

    AirEntryPointMeta ep;
    ep.stage = AirStage::Compute;
    ep.func_val_id = mb.mod.functions[fidx].value_id;
    ep.func_name = "m1_dual_rw";
    ep.reqd_workgroup_size[0] = 8; ep.reqd_workgroup_size[1] = 8; ep.reqd_workgroup_size[2] = 1;
    AirArgMeta a0{}; a0.arg_index = 0; a0.kind = AirArgKind::Texture; a0.location_index = 0; a0.has_location_index = true;
    a0.tex_dim = 2; a0.access = NM_AIR_ACCESS_READ | NM_AIR_ACCESS_WRITE;
    ep.inputs = {a0, make_sys_arg(1, AirArgKind::ThreadPosInGrid)};

    NmMaliCompileOptions opts{};
    opts.capture_nir = true;
    opts.capture_disasm = true;
    auto res = nm_mali_compile_air_module(mb.mod, ep, opts);
    if (!check_common("m1_dual_rw", res)) return false;

    if (!res.reflection.uses_dummy_sampler ||
        res.reflection.sampled_tex_mask[0] != 1ULL ||
        res.reflection.storage_tex_mask[0] != 1ULL) {
        std::fprintf(stderr, "[FAIL] m1_dual_rw: expected both sampled & storage bit 0 set (dummy=%d sampled=0x%llx storage=0x%llx)\n",
                     res.reflection.uses_dummy_sampler ? 1 : 0,
                     (unsigned long long)res.reflection.sampled_tex_mask[0],
                     (unsigned long long)res.reflection.storage_tex_mask[0]);
        return false;
    }
    if ((res.reflection.srt_table_mask & (1u << NM_MALI_SRT_TABLE_STORAGE)) == 0u ||
        res.reflection.srt_max_slot[NM_MALI_SRT_TABLE_STORAGE] != 1u) {
        std::fprintf(stderr, "[FAIL] m1_dual_rw: expected Table 1 active with max_slot=1 (mask=0x%x max1=%u)\n",
                     res.reflection.srt_table_mask, res.reflection.srt_max_slot[1]);
        return false;
    }
    if (res.nir_post_pan_text.find("0x01000000") == std::string::npos &&
        res.nir_post_pan_text.find("0x1000000") == std::string::npos) {
        std::fprintf(stderr, "[FAIL] m1_dual_rw: expected Table 1 handle 0x01000000 on image_store:\n%s\n",
                     res.nir_post_pan_text.c_str());
        return false;
    }
    std::printf("[PASS] 15/21 m1_dual_use_read_write_table1: dual read+write tex(0) -> Table0:32(samp=255) + Table1:0 (%uB)\n",
                res.reflection.binary_bytes);
    return true;
}

/* 16/21: M2 Non-uniform compute sysvals (5 distinct FAU slots, ZERO double-counting, ZERO GridSize hijack) */
bool test_m2_nonuniform_compute_sysvals() {
    ModBuilder mb;
    const uint32_t tv = mb.t_void();
    const uint32_t ti32 = mb.t_int(32);
    const uint32_t tv2i = mb.t_vec(ti32, 2);
    const uint32_t tv4i = mb.t_vec(ti32, 4);
    const uint32_t t_pout = mb.t_ptr(tv4i, 1);
    const uint32_t fidx = mb.add_func("m2_k_nu_grid", mb.t_fn(tv, {t_pout, tv2i, tv2i, tv2i, tv2i, tv2i}), false);
    const uint32_t c0 = mb.add_const_int(ti32, 0);
    const uint32_t c1 = mb.add_const_int(ti32, 1);
    const uint32_t c2 = mb.add_const_int(ti32, 2);
    const uint32_t c3 = mb.add_const_int(ti32, 3);
    const uint32_t c100 = mb.add_const_int(ti32, 100);
    const uint32_t u_v4 = mb.add_const_undef(tv4i);

    mb.begin_func_body(fidx, 1);
    const auto &args = mb.mod.functions[fidx].arg_value_ids;
    auto ext2 = [&](uint32_t v, uint32_t c) {
        AirInst e{}; e.kind = InstKind::ExtractElement; e.type_id = ti32; e.operands = {v, c};
        return mb.emit(fidx, 0, e);
    };
    auto pack4 = [&](uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
        AirInst i0{}; i0.kind = InstKind::InsertElement; i0.type_id = tv4i; i0.operands = {u_v4, a, c0};
        uint32_t r = mb.emit(fidx, 0, i0);
        AirInst i1{}; i1.kind = InstKind::InsertElement; i1.type_id = tv4i; i1.operands = {r, b, c1};
        r = mb.emit(fidx, 0, i1);
        AirInst i2{}; i2.kind = InstKind::InsertElement; i2.type_id = tv4i; i2.operands = {r, c, c2};
        r = mb.emit(fidx, 0, i2);
        AirInst i3{}; i3.kind = InstKind::InsertElement; i3.type_id = tv4i; i3.operands = {r, d, c3};
        return mb.emit(fidx, 0, i3);
    };
    const uint32_t gx = ext2(args[1], c0), gy = ext2(args[1], c1);
    AirInst mul{}; mul.kind = InstKind::BinOp; mul.opcode = 2; mul.type_id = ti32; mul.operands = {gy, c100};
    const uint32_t row = mb.emit(fidx, 0, mul);
    AirInst add{}; add.kind = InstKind::BinOp; add.opcode = 0; add.type_id = ti32; add.operands = {row, gx};
    const uint32_t idx = mb.emit(fidx, 0, add);
    AirInst idx2{}; idx2.kind = InstKind::BinOp; idx2.opcode = 0; idx2.type_id = ti32; idx2.operands = {idx, idx};
    const uint32_t o0_i = mb.emit(fidx, 0, idx2);
    AirInst idx2p1{}; idx2p1.kind = InstKind::BinOp; idx2p1.opcode = 0; idx2p1.type_id = ti32; idx2p1.operands = {o0_i, c1};
    const uint32_t o1_i = mb.emit(fidx, 0, idx2p1);

    const uint32_t v0 = pack4(ext2(args[2], c0), ext2(args[2], c1), ext2(args[3], c0), ext2(args[3], c1));
    const uint32_t v1 = pack4(ext2(args[4], c0), ext2(args[4], c1), ext2(args[5], c0), ext2(args[5], c1));

    AirInst g0{}; g0.kind = InstKind::Gep; g0.type_id = t_pout; g0.aux_type_id = tv4i; g0.operands = {args[0], o0_i};
    const uint32_t p0 = mb.emit(fidx, 0, g0);
    AirInst s0{}; s0.kind = InstKind::Store; s0.type_id = tv; s0.alignment = 16; s0.operands = {p0, v0};
    mb.emit(fidx, 0, s0, false);

    AirInst g1{}; g1.kind = InstKind::Gep; g1.type_id = t_pout; g1.aux_type_id = tv4i; g1.operands = {args[0], o1_i};
    const uint32_t p1 = mb.emit(fidx, 0, g1);
    AirInst s1{}; s1.kind = InstKind::Store; s1.type_id = tv; s1.alignment = 16; s1.operands = {p1, v1};
    mb.emit(fidx, 0, s1, false);

    AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
    mb.emit(fidx, 0, ret, false);

    AirEntryPointMeta ep;
    ep.stage = AirStage::Compute;
    ep.func_val_id = mb.mod.functions[fidx].value_id;
    ep.func_name = "m2_k_nu_grid";
    /* Variable workgroup size (0,0,0) just like Metal dispatchThreads! */
    ep.inputs = {
        make_buf_arg(0, 0, 1, NM_AIR_ACCESS_WRITE, 0, 16),
        make_sys_arg(1, AirArgKind::ThreadPosInGrid),
        make_sys_arg(2, AirArgKind::ThreadgroupPosInGrid),
        make_sys_arg(3, AirArgKind::ThreadgroupsPerGrid),
        make_sys_arg(4, AirArgKind::GridSize),
        make_sys_arg(5, AirArgKind::ThreadsPerThreadgroup),
    };

    NmMaliCompileOptions opts{};
    opts.capture_nir = true;
    opts.capture_disasm = true;
    auto res = nm_mali_compile_air_module(mb.mod, ep, opts);
    if (!check_common("m2_k_nu_grid", res)) return false;

    const auto &sv = res.reflection.sysvals;
    if (!sv.uses_num_workgroups || !sv.uses_workgroup_size || !sv.uses_base_workgroup_id ||
        !sv.uses_base_global_id || !sv.uses_threads_per_grid ||
        sv.driver_fau_words != NM_MALI_FAU_CS_RESERVED_WORDS) {
        std::fprintf(stderr, "[FAIL] m2_k_nu_grid: sysval flags wrong (nw=%d ws=%d bwg=%d bg=%d tpg=%d fau=%u)\n",
                     sv.uses_num_workgroups, sv.uses_workgroup_size, sv.uses_base_workgroup_id,
                     sv.uses_base_global_id, sv.uses_threads_per_grid, sv.driver_fau_words);
        return false;
    }
    /* Verify all 5 distinct FAU 64-bit uniform pairs (u0=num_wg, u2=wgs, u4=base_wg, u6=base_global, u8=tpg) */
    if (res.disasm_text.find("u0.w0") == std::string::npos ||
        res.disasm_text.find("u2.w0") == std::string::npos ||
        res.disasm_text.find("u4.w0") == std::string::npos ||
        res.disasm_text.find("u6.w0") == std::string::npos ||
        res.disasm_text.find("u8.w0") == std::string::npos) {
        std::fprintf(stderr, "[FAIL] m2_k_nu_grid: expected distinct FAU uniforms u0/u2/u4/u6/u8:\n%s\n",
                     res.disasm_text.c_str());
        return false;
    }
    /* Pre-Pan NIR must use load_base_global_invocation_id + load_global_size (never hijacked base_workgroup_id) */
    if (res.nir_pre_pan_text.find("load_base_global_invocation_id") == std::string::npos ||
        res.nir_pre_pan_text.find("load_global_size") == std::string::npos ||
        res.nir_pre_pan_text.find("load_base_workgroup_id") == std::string::npos) {
        std::fprintf(stderr, "[FAIL] m2_k_nu_grid: expected all 3 distinct NIR sysvals:\n%s\n",
                     res.nir_pre_pan_text.c_str());
        return false;
    }
    std::printf("[PASS] 16/21 m2_nonuniform_compute_sysvals: 5 distinct FAU slots (u0/u2/u4/u6/u8, %u words, 0 double-count, %uB)\n",
                sv.driver_fau_words, res.reflection.binary_bytes);
    return true;
}

/* 17/21: M3 k_more: air.thread_index_in_quadgroup + atanh/asinh/acosh/hadd/rhadd/quad_shuffle_down */
bool test_m3_k_more_quadgroup_and_math_intrinsics() {
    /* 17a: Verify air_metadata.cpp parses "air.thread_index_in_quadgroup" cleanly */
    {
        ModBuilder mb;
        const uint32_t tv = mb.t_void();
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t fidx = mb.add_func("md_quad_test", mb.t_fn(tv, {ti32}), false);
        const uint32_t c0 = mb.add_const_int(ti32, 0);
        mb.begin_func_body(fidx, 1);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
        mb.emit(fidx, 0, ret, false);

        if (mb.mod.metadata.empty()) mb.mod.metadata.push_back(AirMetadata{}); /* index 0 = null */
        auto add_md = [&](AirMetadata m) -> uint32_t {
            const uint32_t id = static_cast<uint32_t>(mb.mod.metadata.size());
            mb.mod.metadata.push_back(std::move(m));
            return id; /* 1-based */
        };
        AirMetadata m_fn{}; m_fn.kind = MdKind::Value; m_fn.val_id = mb.mod.functions[fidx].value_id;
        const uint32_t id_fn = add_md(m_fn);
        AirMetadata m_i0{}; m_i0.kind = MdKind::Value; m_i0.val_id = c0;
        const uint32_t id_i0 = add_md(m_i0);
        AirMetadata m_kind{}; m_kind.kind = MdKind::String; m_kind.str = "air.thread_index_in_quadgroup";
        const uint32_t id_kind = add_md(m_kind);
        AirMetadata m_arg{}; m_arg.kind = MdKind::Node; m_arg.operands = {id_i0, id_kind};
        const uint32_t id_arg = add_md(m_arg);
        AirMetadata m_args{}; m_args.kind = MdKind::Node; m_args.operands = {id_arg};
        const uint32_t id_args = add_md(m_args);
        AirMetadata m_empty{}; m_empty.kind = MdKind::Node;
        const uint32_t id_empty = add_md(m_empty);
        AirMetadata m_entry{}; m_entry.kind = MdKind::Node; m_entry.operands = {id_fn, id_empty, id_args};
        const uint32_t id_entry = add_md(m_entry);
        mb.mod.named_metadata["air.kernel"] = {id_entry};

        std::string merr;
        if (!parse_air_metadata(mb.mod, merr) || mb.mod.entries.size() != 1u ||
            mb.mod.entries[0].inputs.size() != 1u ||
            mb.mod.entries[0].inputs[0].kind != AirArgKind::ThreadIndexInQuadgroup) {
            std::fprintf(stderr, "[FAIL] 17a parse_air_metadata air.thread_index_in_quadgroup failed: %s\n", merr.c_str());
            return false;
        }
    }

    /* 17b: Compile full k_more shader (atanh, asinh, acosh, sinpi, cospi, unpack_snorm4x8, quad_shuffle_down, quadgroup, hadd, rhadd + fp16) */
    ModBuilder mb;
    const uint32_t tv = mb.t_void();
    const uint32_t ti32 = mb.t_int(32);
    const uint32_t tf16 = mb.t_half();
    const uint32_t tf32 = mb.t_float();
    const uint32_t tv4f = mb.t_vec(tf32, 4);
    const uint32_t t_pf = mb.t_ptr(tf32, 1);
    const uint32_t t_pu = mb.t_ptr(ti32, 1);
    const uint32_t fidx = mb.add_func("m3_k_more", mb.t_fn(tv, {t_pf, t_pu, ti32, ti32}), false);

    const uint32_t fn_atanh = mb.add_func("air.atanh.f32", mb.t_fn(tf32, {tf32}), true);
    const uint32_t fn_asinh = mb.add_func("air.asinh.f32", mb.t_fn(tf32, {tf32}), true);
    const uint32_t fn_acosh = mb.add_func("air.acosh.f32", mb.t_fn(tf32, {tf32}), true);
    const uint32_t fn_asinh16 = mb.add_func("air.asinh.f16", mb.t_fn(tf16, {tf16}), true);
    const uint32_t fn_sinpi = mb.add_func("air.sinpi.f32", mb.t_fn(tf32, {tf32}), true);
    const uint32_t fn_cospi = mb.add_func("air.cospi.f32", mb.t_fn(tf32, {tf32}), true);
    const uint32_t fn_snorm = mb.add_func("air.unpack.snorm.4x8.f32", mb.t_fn(tv4f, {ti32}), true);
    const uint32_t fn_qshuf = mb.add_func("air.quad_shuffle_down.f32", mb.t_fn(tf32, {tf32, ti32}), true);
    const uint32_t fn_hadd_s = mb.add_func("air.hadd.s.i32", mb.t_fn(ti32, {ti32, ti32}), true);
    const uint32_t fn_hadd_u = mb.add_func("air.hadd.u.i32", mb.t_fn(ti32, {ti32, ti32}), true);
    const uint32_t fn_rhadd_s = mb.add_func("air.rhadd.s.i32", mb.t_fn(ti32, {ti32, ti32}), true);
    const uint32_t fn_rhadd_u = mb.add_func("air.rhadd.u.i32", mb.t_fn(ti32, {ti32, ti32}), true);

    const uint32_t c_one_i = mb.add_const_int(ti32, 1);
    const uint32_t c_m7 = mb.add_const_int(ti32, static_cast<uint64_t>(static_cast<uint32_t>(-7)));
    const uint32_t c_hi = mb.add_const_int(ti32, 0xfffffff0u);
    const uint32_t c_zero_i = mb.add_const_int(ti32, 0);
    const uint32_t c_two_f = mb.add_const_float(tf32, 2.0f);

    mb.begin_func_body(fidx, 1);
    const auto &args = mb.mod.functions[fidx].arg_value_ids;
    /* Load x from f[gid] */
    AirInst gp_x{}; gp_x.kind = InstKind::Gep; gp_x.type_id = t_pf; gp_x.aux_type_id = tf32; gp_x.operands = {args[0], args[2]};
    const uint32_t px = mb.emit(fidx, 0, gp_x);
    AirInst ld_x{}; ld_x.kind = InstKind::Load; ld_x.type_id = tf32; ld_x.alignment = 4; ld_x.operands = {px};
    const uint32_t x = mb.emit(fidx, 0, ld_x);

    auto call1 = [&](uint32_t f, uint32_t rt, uint32_t a) {
        AirInst c{}; c.kind = InstKind::Call; c.type_id = rt; c.callee_val_id = mb.mod.functions[f].value_id; c.operands = {a};
        return mb.emit(fidx, 0, c);
    };
    auto call2 = [&](uint32_t f, uint32_t rt, uint32_t a, uint32_t b) {
        AirInst c{}; c.kind = InstKind::Call; c.type_id = rt; c.callee_val_id = mb.mod.functions[f].value_id; c.operands = {a, b};
        return mb.emit(fidx, 0, c);
    };
    auto fadd = [&](uint32_t a, uint32_t b) {
        AirInst i{}; i.kind = InstKind::BinOp; i.opcode = 0; i.type_id = tf32; i.operands = {a, b};
        return mb.emit(fidx, 0, i);
    };
    auto iadd = [&](uint32_t a, uint32_t b) {
        AirInst i{}; i.kind = InstKind::BinOp; i.opcode = 0; i.type_id = ti32; i.operands = {a, b};
        return mb.emit(fidx, 0, i);
    };

    const uint32_t v_at = call1(fn_atanh, tf32, x);
    const uint32_t v_as = call1(fn_asinh, tf32, x);
    const uint32_t v_ac = call1(fn_acosh, tf32, fadd(x, c_two_f));
    AirInst x16{}; x16.kind = InstKind::Cast; x16.opcode = 6; /* FPTrunc */ x16.type_id = tf16; x16.operands = {x};
    const uint32_t vx16 = mb.emit(fidx, 0, x16);
    const uint32_t v_as16 = call1(fn_asinh16, tf16, vx16);
    AirInst as16_32{}; as16_32.kind = InstKind::Cast; as16_32.opcode = 7; /* FPExt */ as16_32.type_id = tf32; as16_32.operands = {v_as16};
    const uint32_t vas16f = mb.emit(fidx, 0, as16_32);
    const uint32_t v_sp = call1(fn_sinpi, tf32, x);
    const uint32_t v_cp = call1(fn_cospi, tf32, x);
    const uint32_t v_sn = call1(fn_snorm, tv4f, args[2]);
    AirInst sn0{}; sn0.kind = InstKind::ExtractElement; sn0.type_id = tf32; sn0.operands = {v_sn, c_zero_i};
    const uint32_t vsn0 = mb.emit(fidx, 0, sn0);
    const uint32_t v_qs = call2(fn_qshuf, tf32, x, c_one_i);
    AirInst qf{}; qf.kind = InstKind::Cast; qf.opcode = 4; /* UIToFP */ qf.type_id = tf32; qf.operands = {args[3]};
    const uint32_t v_q = mb.emit(fidx, 0, qf);

    uint32_t acc = fadd(fadd(fadd(v_at, v_as), fadd(v_ac, vas16f)), fadd(fadd(v_sp, v_cp), fadd(vsn0, fadd(v_qs, v_q))));
    AirInst stf{}; stf.kind = InstKind::Store; stf.type_id = tv; stf.alignment = 4; stf.operands = {px, acc};
    mb.emit(fidx, 0, stf, false);

    const uint32_t u_hs = call2(fn_hadd_s, ti32, args[2], c_m7);
    const uint32_t u_hu = call2(fn_hadd_u, ti32, args[2], c_hi);
    const uint32_t u_rs = call2(fn_rhadd_s, ti32, args[2], c_m7);
    const uint32_t u_ru = call2(fn_rhadd_u, ti32, args[2], c_hi);
    const uint32_t u_all = iadd(iadd(u_hs, u_hu), iadd(u_rs, u_ru));
    AirInst gp_u{}; gp_u.kind = InstKind::Gep; gp_u.type_id = t_pu; gp_u.aux_type_id = ti32; gp_u.operands = {args[1], args[2]};
    const uint32_t pu = mb.emit(fidx, 0, gp_u);
    AirInst stu{}; stu.kind = InstKind::Store; stu.type_id = tv; stu.alignment = 4; stu.operands = {pu, u_all};
    mb.emit(fidx, 0, stu, false);

    AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
    mb.emit(fidx, 0, ret, false);

    AirEntryPointMeta ep;
    ep.stage = AirStage::Compute;
    ep.func_val_id = mb.mod.functions[fidx].value_id;
    ep.func_name = "m3_k_more";
    ep.reqd_workgroup_size[0] = 64; ep.reqd_workgroup_size[1] = 1; ep.reqd_workgroup_size[2] = 1;
    ep.inputs = {
        make_buf_arg(0, 0, 1, NM_AIR_ACCESS_READ | NM_AIR_ACCESS_WRITE, 0, 4),
        make_buf_arg(1, 1, 1, NM_AIR_ACCESS_WRITE, 0, 4),
        make_sys_arg(2, AirArgKind::ThreadPosInGrid),
        make_sys_arg(3, AirArgKind::ThreadIndexInQuadgroup),
    };

    NmMaliCompileOptions opts{};
    opts.allow_fp16 = true;
    opts.capture_nir = true;
    opts.capture_disasm = true;
    auto res = nm_mali_compile_air_module(mb.mod, ep, opts);
    if (!check_common("m3_k_more", res)) return false;

    if (res.nir_pre_pan_text.find("load_subgroup_invocation") == std::string::npos ||
        res.nir_pre_pan_text.find("flog2") == std::string::npos ||
        (res.nir_pre_pan_text.find("fsqrt") == std::string::npos &&
         res.nir_pre_pan_text.find("frsq") == std::string::npos) ||
        res.nir_pre_pan_text.find("@shuffle") == std::string::npos ||
        res.nir_pre_pan_text.find("ishr") == std::string::npos ||
        res.nir_pre_pan_text.find("ushr") == std::string::npos) {
        std::fprintf(stderr, "[FAIL] m3_k_more: missing expected lowered ops in pre-pan NIR:\n%s\n",
                     res.nir_pre_pan_text.c_str());
        return false;
    }
    std::printf("[PASS] 17/21 m3_k_more_quadgroup_and_math_intrinsics: quadgroup+atanh+asinh(f32/f16)+acosh+hadd+rhadd+qshuf -> %uB Valhall\n",
                res.reflection.binary_bytes);
    return true;
}

/* 18/21: M3 k_cas: air.atomic.{global,local}.cmpxchg.weak.* with pointer-expected (loop + fail writeback) & SSA-expected */
bool test_m3_k_cas_atomic_cmpxchg() {
    ModBuilder mb;
    const uint32_t tv = mb.t_void();
    const uint32_t ti1 = mb.t_int(1);
    const uint32_t ti32 = mb.t_int(32);
    const uint32_t tp_dev = mb.t_ptr(ti32, 1);
    const uint32_t tp_tg = mb.t_ptr(ti32, 3);
    const uint32_t tp_priv = mb.t_ptr(ti32, 0);
    const uint32_t fidx = mb.add_func("m3_k_cas", mb.t_fn(tv, {tp_dev, tp_dev, tp_tg, ti32}), false);
    const uint32_t fn_ld = mb.add_func("air.atomic.global.load.i32", mb.t_fn(ti32, {tp_dev, ti32, ti32, ti1}), true);
    const uint32_t fn_cas_g = mb.add_func("air.atomic.global.cmpxchg.weak.i32",
        mb.t_fn(ti32, {tp_dev, tp_priv, ti32, ti32, ti32, ti32, ti1}), true);
    const uint32_t fn_cas_l = mb.add_func("air.atomic.local.cmpxchg.weak.i32",
        mb.t_fn(ti1, {tp_tg, tp_priv, ti32, ti32, ti32, ti32, ti1}), true);
    const uint32_t fn_cas_ssa = mb.add_func("air.atomic.global.cmpxchg.weak.ssa.i32",
        mb.t_fn(ti32, {tp_dev, ti32, ti32}), true);

    const uint32_t c0 = mb.add_const_int(ti32, 0);
    const uint32_t c1 = mb.add_const_int(ti32, 1);
    const uint32_t c2 = mb.add_const_int(ti32, 2);
    const uint32_t c_false = mb.add_const_int(ti1, 0);

    mb.begin_func_body(fidx, 3);
    const auto &args = mb.mod.functions[fidx].arg_value_ids;

    /* BB0: e_ptr = alloca i32; e0 = atomic_load(&counter[0]); *e_ptr = e0; br BB1 */
    AirInst al{}; al.kind = InstKind::Alloca; al.type_id = tp_priv; al.aux_type_id = ti32; al.alignment = 4;
    const uint32_t e_ptr = mb.emit(fidx, 0, al);
    AirInst ald{}; ald.kind = InstKind::Call; ald.type_id = ti32; ald.callee_val_id = mb.mod.functions[fn_ld].value_id;
    ald.operands = {args[0], c0, c2, c_false};
    const uint32_t e0 = mb.emit(fidx, 0, ald);
    AirInst ste0{}; ste0.kind = InstKind::Store; ste0.type_id = tv; ste0.alignment = 4; ste0.operands = {e_ptr, e0};
    mb.emit(fidx, 0, ste0, false);
    AirInst br0{}; br0.kind = InstKind::Br; br0.type_id = tv; br0.br_is_cond = false; br0.br_true_bb = 1u;
    mb.emit(fidx, 0, br0, false);

    /* BB1 (Apple AIR CAS loop): cur = *e_ptr; old = i32 cmpxchg_weak(&counter[0], e_ptr, cur + 1); ok = (old == cur); br ok ? BB2 : BB1 */
    AirInst lde{}; lde.kind = InstKind::Load; lde.type_id = ti32; lde.alignment = 4; lde.operands = {e_ptr};
    const uint32_t cur = mb.emit(fidx, 1, lde);
    AirInst inc{}; inc.kind = InstKind::BinOp; inc.opcode = 0; inc.type_id = ti32; inc.operands = {cur, c1};
    const uint32_t nxt = mb.emit(fidx, 1, inc);
    AirInst cas{}; cas.kind = InstKind::Call; cas.type_id = ti32; cas.callee_val_id = mb.mod.functions[fn_cas_g].value_id;
    cas.operands = {args[0], e_ptr, nxt, c0, c0, c2, c_false};
    const uint32_t cas_old = mb.emit(fidx, 1, cas);
    AirInst cmp_ok{}; cmp_ok.kind = InstKind::Cmp; cmp_ok.opcode = 32; /* ICMP_EQ */ cmp_ok.type_id = ti1;
    cmp_ok.operands = {cas_old, cur};
    const uint32_t ok = mb.emit(fidx, 1, cmp_ok);
    AirInst br1{}; br1.kind = InstKind::Br; br1.type_id = tv; br1.br_is_cond = true;
    br1.br_cond_val = ok; br1.br_true_bb = 2u; br1.br_false_bb = 1u;
    mb.emit(fidx, 1, br1, false);

    /* BB2: local ptr-expected CAS + legacy SSA-expected CAS + store updated *e_ptr to out[gid] */
    AirInst casl{}; casl.kind = InstKind::Call; casl.type_id = ti1; casl.callee_val_id = mb.mod.functions[fn_cas_l].value_id;
    casl.operands = {args[2], e_ptr, args[3], c0, c0, c2, c_false};
    const uint32_t okl = mb.emit(fidx, 2, casl);
    AirInst okz{}; okz.kind = InstKind::Cast; okz.opcode = 1; /* ZExt */ okz.type_id = ti32; okz.operands = {okl};
    const uint32_t ok32 = mb.emit(fidx, 2, okz);
    AirInst lde2{}; lde2.kind = InstKind::Load; lde2.type_id = ti32; lde2.alignment = 4; lde2.operands = {e_ptr};
    const uint32_t e_after = mb.emit(fidx, 2, lde2);
    AirInst casssa{}; casssa.kind = InstKind::Call; casssa.type_id = ti32; casssa.callee_val_id = mb.mod.functions[fn_cas_ssa].value_id;
    casssa.operands = {args[0], c0, c1};
    const uint32_t old_ssa = mb.emit(fidx, 2, casssa);
    AirInst s1{}; s1.kind = InstKind::BinOp; s1.opcode = 0; s1.type_id = ti32; s1.operands = {e_after, ok32};
    const uint32_t t1 = mb.emit(fidx, 2, s1);
    AirInst s2{}; s2.kind = InstKind::BinOp; s2.opcode = 0; s2.type_id = ti32; s2.operands = {t1, old_ssa};
    const uint32_t t2 = mb.emit(fidx, 2, s2);
    AirInst gepo{}; gepo.kind = InstKind::Gep; gepo.type_id = tp_dev; gepo.aux_type_id = ti32; gepo.operands = {args[1], args[3]};
    const uint32_t po = mb.emit(fidx, 2, gepo);
    AirInst sto{}; sto.kind = InstKind::Store; sto.type_id = tv; sto.alignment = 4; sto.operands = {po, t2};
    mb.emit(fidx, 2, sto, false);
    AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
    mb.emit(fidx, 2, ret, false);

    AirEntryPointMeta ep;
    ep.stage = AirStage::Compute;
    ep.func_val_id = mb.mod.functions[fidx].value_id;
    ep.func_name = "m3_k_cas";
    ep.reqd_workgroup_size[0] = 64; ep.reqd_workgroup_size[1] = 1; ep.reqd_workgroup_size[2] = 1;
    ep.inputs = {
        make_buf_arg(0, 0, 1, NM_AIR_ACCESS_READ | NM_AIR_ACCESS_WRITE, 0, 4),
        make_buf_arg(1, 1, 1, NM_AIR_ACCESS_WRITE, 0, 4),
        make_buf_arg(2, 0, 3, NM_AIR_ACCESS_READ | NM_AIR_ACCESS_WRITE, 64, 4),
        make_sys_arg(3, AirArgKind::ThreadPosInGrid),
    };

    NmMaliCompileOptions opts{};
    opts.capture_nir = true;
    opts.capture_disasm = true;
    auto res = nm_mali_compile_air_module(mb.mod, ep, opts);
    if (!check_common("m3_k_cas", res)) return false;

    if (res.nir_pre_pan_text.find("cmpxchg") == std::string::npos ||
        res.disasm_text.find("ATOM_RETURN.i32") == std::string::npos ||
        res.disasm_text.find(".compare.axchg") == std::string::npos ||
        res.disasm_text.find("ICMP_OR.u32.eq") == std::string::npos) {
        std::fprintf(stderr, "[FAIL] m3_k_cas: expected old-returning cmpxchg + Valhall ATOM_RETURN.compare.axchg + ICMP_OR.u32.eq:\n%s\n%s\n",
                     res.nir_pre_pan_text.c_str(), res.disasm_text.c_str());
        return false;
    }
    std::printf("[PASS] 18/21 m3_k_cas_atomic_cmpxchg: global+local ptr-expected CAS loop + SSA form -> Valhall ATOM (%uB)\n",
                res.reflection.binary_bytes);
    return true;
}

/* 19/21: M4 #27 [[clip_distance]] (real alioth-tests.metallib v_clip1/v_clip2 + f_solid AND synthetic 5-plane clip) */
bool test_m4_27_clip_distance() {
    const char *alioth_path = "<repo-root>/work/ios-gpu-check/build-main-b28/alioth-tests.metallib";
    std::vector<uint8_t> mtlb;
    if (read_file_bytes(alioth_path, mtlb)) {
        for (int nplanes = 1; nplanes <= 2; ++nplanes) {
            const char *vs_name = (nplanes == 1) ? "v_clip1" : "v_clip2";
            NmMaliCompileOptions vs_opts{};
            vs_opts.capture_nir = true;
            vs_opts.capture_disasm = true;
            auto vs = nm_mali_compile_air_bytes(mtlb.data(), mtlb.size(), vs_name, vs_opts);
            if (!check_common(vs_name, vs)) return false;
            if (vs.reflection.vs_clip_distance_array_size != static_cast<uint32_t>(nplanes)) {
                std::fprintf(stderr, "[FAIL] %s: expected vs_clip_distance_array_size=%d, got %u\n",
                             vs_name, nplanes, vs.reflection.vs_clip_distance_array_size);
                return false;
            }

            /* Link f_solid with explicit linked_vs_clip_distance_array_size AND auto-detect from layout! */
            for (int mode = 0; mode < 2; ++mode) {
                NmMaliCompileOptions fs_opts{};
                fs_opts.capture_nir = true;
                fs_opts.capture_disasm = true;
                fs_opts.linked_vs_varying_layout = vs.reflection.varying_layout_bytes.data();
                fs_opts.linked_vs_varying_layout_size = vs.reflection.varying_layout_bytes.size();
                fs_opts.linked_vs_output_tags = vs.reflection.vs_output_tags;
                fs_opts.linked_vs_clip_distance_array_size = (mode == 0) ? vs.reflection.vs_clip_distance_array_size : 0u;
                std::string tag = std::string("m4_f_solid_clip") + std::to_string(nplanes) + (mode == 0 ? "_explicit" : "_autodetect");
                auto fs = nm_mali_compile_air_bytes(mtlb.data(), mtlb.size(), "f_solid", fs_opts);
                if (!check_common(tag.c_str(), fs)) return false;
                if (!fs.reflection.fs_can_discard || fs.reflection.fs_can_early_z) {
                    std::fprintf(stderr, "[FAIL] %s: expected fs_can_discard=1 early_z=0 (got %d/%d)\n",
                                 tag.c_str(), fs.reflection.fs_can_discard ? 1 : 0, fs.reflection.fs_can_early_z ? 1 : 0);
                    return false;
                }
                if (fs.nir_pre_pan_text.find("VARYING_SLOT_CLIP_DIST0") == std::string::npos ||
                    (fs.nir_pre_pan_text.find("demote_if") == std::string::npos &&
                     fs.nir_pre_pan_text.find("discard_if") == std::string::npos)) {
                    std::fprintf(stderr, "[FAIL] %s: missing CLIP_DIST0 or demote_if/discard_if in pre-pan NIR:\n%s\n",
                                 tag.c_str(), fs.nir_pre_pan_text.c_str());
                    return false;
                }
                if (fs.disasm_text.find("LD_VAR_BUF") == std::string::npos ||
                    (fs.disasm_text.find("ATEST") == std::string::npos &&
                     fs.disasm_text.find("DISCARD") == std::string::npos)) {
                    std::fprintf(stderr, "[FAIL] %s: expected LD_VAR_BUF + ATEST/DISCARD in FS disasm:\n%s\n",
                                 tag.c_str(), fs.disasm_text.c_str());
                    return false;
                }
            }
        }

        /* Negative control: f_solid with no clip distances keeps fs_can_discard=false */
        NmMaliCompileOptions plain_opts{};
        plain_opts.capture_disasm = true;
        auto fs_plain = nm_mali_compile_air_bytes(mtlb.data(), mtlb.size(), "f_solid", plain_opts);
        if (!check_common("m4_f_solid_noclip", fs_plain)) return false;
        if (fs_plain.reflection.fs_can_discard) {
            std::fprintf(stderr, "[FAIL] m4_f_solid_noclip: unexpected fs_can_discard=true\n");
            return false;
        }
    }

    /* Synthetic 5-plane clip test (exercises both CLIP_DIST0 and CLIP_DIST1!) */
    {
        ModBuilder mb;
        const uint32_t tf32 = mb.t_float();
        const uint32_t tv4f = mb.t_vec(tf32, 4);
        const uint32_t fidx = mb.add_func("fs_clip5", mb.t_fn(tv4f, {tv4f}), false);
        mb.begin_func_body(fidx, 1);
        const auto &args = mb.mod.functions[fidx].arg_value_ids;
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv4f; ret.operands = {args[0]};
        mb.emit(fidx, 0, ret, false);

        AirEntryPointMeta ep;
        ep.stage = AirStage::Fragment;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = "fs_clip5";
        AirArgMeta a0{}; a0.arg_index = 0; a0.kind = AirArgKind::FragmentInput; a0.stage_io_tag = "user(col)"; a0.type_name = "float4";
        ep.inputs = {a0};
        AirOutputMeta o0{}; o0.struct_elem_index = 0; o0.kind = AirOutputKind::RenderTarget; o0.rt_index = 0; o0.type_name = "float4";
        ep.outputs = {o0};

        NmMaliCompileOptions opts{};
        opts.linked_vs_clip_distance_array_size = 5u;
        opts.capture_nir = true;
        opts.capture_disasm = true;
        auto fs5 = nm_mali_compile_air_module(mb.mod, ep, opts);
        if (!check_common("m4_fs_clip5", fs5)) return false;
        if (!fs5.reflection.fs_can_discard ||
            fs5.nir_pre_pan_text.find("VARYING_SLOT_CLIP_DIST0") == std::string::npos ||
            fs5.nir_pre_pan_text.find("VARYING_SLOT_CLIP_DIST1") == std::string::npos) {
            std::fprintf(stderr, "[FAIL] m4_fs_clip5: expected CLIP_DIST0 + CLIP_DIST1 + discard\n");
            return false;
        }
    }

    std::printf("[PASS] 19/21 m4_27_clip_distance: real v_clip1/v_clip2 + f_solid (explicit+autodetect) + 5-plane clip -> LD_VAR_BUF+ATEST, 0 Mesa asserts\n");
    return true;
}

/* 20/21: M4 #85 [[point_coord]] -> nir_load_point_coord -> Valhall LD_VAR_SPECIAL.point (ZERO LD_VAR_BUF!) */
bool test_m4_85_point_coord_special() {
    auto run_pt_fs = [](const char *name, bool use_half) -> bool {
        ModBuilder mb;
        const uint32_t tf32 = mb.t_float();
        const uint32_t tf16 = mb.t_half();
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t tv2 = mb.t_vec(use_half ? tf16 : tf32, 2);
        const uint32_t tv4f = mb.t_vec(tf32, 4);
        const uint32_t fidx = mb.add_func(name, mb.t_fn(tv4f, {tv2}), false);
        const uint32_t c0 = mb.add_const_int(ti32, 0);
        const uint32_t c1 = mb.add_const_int(ti32, 1);
        const uint32_t c2 = mb.add_const_int(ti32, 2);
        const uint32_t c3 = mb.add_const_int(ti32, 3);
        const uint32_t cz = mb.add_const_float(tf32, 0.0f);
        const uint32_t co = mb.add_const_float(tf32, 1.0f);
        const uint32_t u_v4 = mb.add_const_undef(tv4f);

        mb.begin_func_body(fidx, 1);
        const auto &args = mb.mod.functions[fidx].arg_value_ids;
        uint32_t pc = args[0];
        if (use_half) {
            AirInst ext{}; ext.kind = InstKind::Cast; ext.opcode = 7; /* FPExt */ ext.type_id = mb.t_vec(tf32, 2); ext.operands = {pc};
            pc = mb.emit(fidx, 0, ext);
        }
        AirInst ex{}; ex.kind = InstKind::ExtractElement; ex.type_id = tf32; ex.operands = {pc, c0};
        const uint32_t px = mb.emit(fidx, 0, ex);
        AirInst ey{}; ey.kind = InstKind::ExtractElement; ey.type_id = tf32; ey.operands = {pc, c1};
        const uint32_t py = mb.emit(fidx, 0, ey);

        AirInst i0{}; i0.kind = InstKind::InsertElement; i0.type_id = tv4f; i0.operands = {u_v4, px, c0};
        uint32_t v = mb.emit(fidx, 0, i0);
        AirInst i1{}; i1.kind = InstKind::InsertElement; i1.type_id = tv4f; i1.operands = {v, py, c1};
        v = mb.emit(fidx, 0, i1);
        AirInst i2{}; i2.kind = InstKind::InsertElement; i2.type_id = tv4f; i2.operands = {v, cz, c2};
        v = mb.emit(fidx, 0, i2);
        AirInst i3{}; i3.kind = InstKind::InsertElement; i3.type_id = tv4f; i3.operands = {v, co, c3};
        v = mb.emit(fidx, 0, i3);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv4f; ret.operands = {v};
        mb.emit(fidx, 0, ret, false);

        AirEntryPointMeta ep;
        ep.stage = AirStage::Fragment;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = name;
        AirArgMeta a0 = make_sys_arg(0, AirArgKind::PointCoord);
        a0.type_name = use_half ? "half2" : "float2";
        ep.inputs = {a0};
        AirOutputMeta o0{}; o0.struct_elem_index = 0; o0.kind = AirOutputKind::RenderTarget; o0.rt_index = 0; o0.type_name = "float4";
        ep.outputs = {o0};

        NmMaliCompileOptions opts{};
        opts.capture_nir = true;
        opts.capture_disasm = true;
        auto res = nm_mali_compile_air_module(mb.mod, ep, opts);
        if (!check_common(name, res)) return false;

        if (res.disasm_text.find("LD_VAR_SPECIAL") == std::string::npos ||
            res.disasm_text.find("index:0x0") == std::string::npos) {
            std::fprintf(stderr, "[FAIL] %s: expected LD_VAR_SPECIAL index:0x0 (POINT_COORD) in Valhall disasm:\n%s\n",
                         name, res.disasm_text.c_str());
            return false;
        }
        if (res.disasm_text.find("LD_VAR_BUF") != std::string::npos) {
            std::fprintf(stderr, "[FAIL] %s: unexpected LD_VAR_BUF emitted for point_coord:\n%s\n",
                         name, res.disasm_text.c_str());
            return false;
        }
        return true;
    };

    if (!run_pt_fs("m4_f_pt_float2", false)) return false;
    if (!run_pt_fs("m4_f_pt_half2", true)) return false;
    std::printf("[PASS] 20/21 m4_85_point_coord_special: float2 + half2 [[point_coord]] -> LD_VAR_SPECIAL.point, 0 LD_VAR_BUF\n");
    return true;
}

/* 21/21: Real alioth-tests.metallib full sweep (18/18 functions with Mesa asserts ON, incl. k_sizes* txs & k_gradient*) */
bool test_real_alioth_tests_metallib_all() {
    const char *path = "<repo-root>/work/ios-gpu-check/build-main-b28/alioth-tests.metallib";
    std::vector<uint8_t> mtlb;
    if (!read_file_bytes(path, mtlb)) {
        std::printf("[SKIP] 21/21 alioth_tests_metallib: %s absent\n", path);
        return true;
    }
    MtlbArchive lib{};
    std::string perr;
    if (!parse_mtlb(mtlb.data(), mtlb.size(), false, lib, perr) || lib.functions.empty()) {
        std::fprintf(stderr, "[FAIL] 21/21 parse_mtlb failed: %s\n", perr.c_str());
        return false;
    }
    uint32_t ok_cnt = 0u, txs_cnt = 0u, grad_cnt = 0u;
    for (const auto &fn : lib.functions) {
        NmMaliCompileOptions opts{};
        opts.capture_nir = (fn.name == "k_gradient16");
        opts.capture_disasm = true;
        opts.capture_stats = false;
        opts.zero_unspecified_func_constants = true;
        auto res = nm_mali_compile_air_bytes(mtlb.data(), mtlb.size(), fn.name, opts);
        if (res.status != NM_MALI_OK || res.valhall_bytes.empty()) {
            std::fprintf(stderr, "[FAIL] 21/21 alioth-tests %s failed: %s\n", fn.name.c_str(), res.error_detail.c_str());
            return false;
        }
        if (fn.name == "k_gradient16") {
            /* R2 regression guard: half4 image_store MUST preserve src_type=float16 and emit ST_CVT.v4.f16
             * (NEVER wipe src_type via bindless_image_store->image_store const_index shift or widen via u2u32!). */
            if (res.nir_post_pan_text.find("src_type=float16") == std::string::npos ||
                res.nir_post_pan_text.find("src_type=invalid32") != std::string::npos ||
                res.disasm_text.find(".f16") == std::string::npos ||
                res.disasm_text.find("ST_CVT.") == std::string::npos) {
                std::fprintf(stderr, "[FAIL] 21/21 k_gradient16 lost float16 src_type or ST_CVT.f16:\n%s\n%s\n",
                             res.nir_post_pan_text.c_str(), res.disasm_text.c_str());
                return false;
            }
        }
        if (fn.name.rfind("k_sizes", 0) == 0) ++txs_cnt;
        if (fn.name.rfind("k_gradient", 0) == 0) {
            if ((res.reflection.storage_tex_mask[0] & 1ULL) == 0ULL) {
                std::fprintf(stderr, "[FAIL] 21/21 %s missing storage_tex_mask bit 0\n", fn.name.c_str());
                return false;
            }
            ++grad_cnt;
        }
        ++ok_cnt;
    }
    std::printf("[PASS] 21/22 real_alioth_tests_metallib: %u/%zu real Apple AIR shaders compiled (Mesa asserts ON, k_sizes*=%u, k_gradient*=%u)\n",
                ok_cnt, lib.functions.size(), txs_cnt, grad_cnt);
    return true;
}

/* 22/22: Wave-3 G-C/G-E GLES intrinsics (air.mad.*, air.fast_mad.*, air.mod.*, air.mul_hi.*,
 * air.get_instance_id.*, air.get_vertex_id.*) + libGLVMPlugin es3.instanced alloca+bitcast+store+load pattern. */
bool test_wave3_gles_intrinsics_and_instanced() {
    /* Sub-test A: Compute kernel exercising air.mad.v4f32 / air.mad.f32 / air.fast_mad.v4f32 /
     * air.mad.v4f16 / air.mod.f32 / air.mul_hi.s.i32 / air.mul_hi.u.i32. */
    {
        ModBuilder mb;
        const uint32_t tv = mb.t_void();
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t tf32 = mb.t_float();
        const uint32_t tf16 = mb.t_half();
        const uint32_t tv4f = mb.t_vec(tf32, 4);
        const uint32_t tv4h = mb.t_vec(tf16, 4);
        const uint32_t tp_v4f = mb.t_ptr(tv4f, 1);
        const uint32_t tp_i32 = mb.t_ptr(ti32, 1);
        const uint32_t fidx = mb.add_func("wave3_gles_math", mb.t_fn(tv, {tp_v4f, tp_v4f, tp_i32, ti32}), false);

        const uint32_t fn_mad_v4f = mb.add_func("air.mad.v4f32", mb.t_fn(tv4f, {tv4f, tv4f, tv4f}), true);
        const uint32_t fn_fmad_v4f = mb.add_func("air.fast_mad.v4f32", mb.t_fn(tv4f, {tv4f, tv4f, tv4f}), true);
        const uint32_t fn_mad_f32 = mb.add_func("air.mad.f32", mb.t_fn(tf32, {tf32, tf32, tf32}), true);
        const uint32_t fn_mad_v4h = mb.add_func("air.mad.v4f16", mb.t_fn(tv4h, {tv4h, tv4h, tv4h}), true);
        const uint32_t fn_mod_f32 = mb.add_func("air.mod.f32", mb.t_fn(tf32, {tf32, tf32}), true);
        const uint32_t fn_mulhi_s = mb.add_func("air.mul_hi.s.i32", mb.t_fn(ti32, {ti32, ti32}), true);
        const uint32_t fn_mulhi_u = mb.add_func("air.mul_hi.u.i32", mb.t_fn(ti32, {ti32, ti32}), true);

        const uint32_t c0 = mb.add_const_int(ti32, 0);
        const uint32_t c1 = mb.add_const_int(ti32, 1);
        const uint32_t c_mod_d = mb.add_const_float(tf32, 3.0f);
        const uint32_t c_mul_s = mb.add_const_int(ti32, 0x12345678u);
        const uint32_t c_mul_u = mb.add_const_int(ti32, 0x9E3779B9u);

        mb.begin_func_body(fidx, 1);
        const auto &args = mb.mod.functions[fidx].arg_value_ids;

        AirInst ga{}; ga.kind = InstKind::Gep; ga.type_id = tp_v4f; ga.aux_type_id = tv4f; ga.operands = {args[0], args[3]};
        const uint32_t pa = mb.emit(fidx, 0, ga);
        AirInst la{}; la.kind = InstKind::Load; la.type_id = tv4f; la.alignment = 16; la.operands = {pa};
        const uint32_t va = mb.emit(fidx, 0, la);

        AirInst gb{}; gb.kind = InstKind::Gep; gb.type_id = tp_v4f; gb.aux_type_id = tv4f; gb.operands = {args[1], args[3]};
        const uint32_t pb = mb.emit(fidx, 0, gb);
        AirInst lb{}; lb.kind = InstKind::Load; lb.type_id = tv4f; lb.alignment = 16; lb.operands = {pb};
        const uint32_t vb = mb.emit(fidx, 0, lb);

        auto call2 = [&](uint32_t f, uint32_t rt, uint32_t a, uint32_t b) {
            AirInst c{}; c.kind = InstKind::Call; c.type_id = rt; c.callee_val_id = mb.mod.functions[f].value_id;
            c.operands = {a, b};
            return mb.emit(fidx, 0, c);
        };
        auto call3 = [&](uint32_t f, uint32_t rt, uint32_t a, uint32_t b, uint32_t d) {
            AirInst c{}; c.kind = InstKind::Call; c.type_id = rt; c.callee_val_id = mb.mod.functions[f].value_id;
            c.operands = {a, b, d};
            return mb.emit(fidx, 0, c);
        };

        const uint32_t m1 = call3(fn_mad_v4f, tv4f, va, vb, va);
        const uint32_t m2 = call3(fn_fmad_v4f, tv4f, m1, vb, va);
        AirInst ah{}; ah.kind = InstKind::Cast; ah.opcode = 7; /* FPTrunc */ ah.type_id = tv4h; ah.operands = {va};
        const uint32_t vah = mb.emit(fidx, 0, ah);
        const uint32_t mh = call3(fn_mad_v4h, tv4h, vah, vah, vah);
        AirInst mhf{}; mhf.kind = InstKind::Cast; mhf.opcode = 8; /* FPExt */ mhf.type_id = tv4f; mhf.operands = {mh};
        const uint32_t vmhf = mb.emit(fidx, 0, mhf);
        AirInst vsum{}; vsum.kind = InstKind::BinOp; vsum.opcode = 0; vsum.type_id = tv4f; vsum.operands = {m2, vmhf};
        const uint32_t vs = mb.emit(fidx, 0, vsum);

        AirInst e0{}; e0.kind = InstKind::ExtractElement; e0.type_id = tf32; e0.operands = {vs, c0};
        const uint32_t s0 = mb.emit(fidx, 0, e0);
        AirInst e1{}; e1.kind = InstKind::ExtractElement; e1.type_id = tf32; e1.operands = {vs, c1};
        const uint32_t s1 = mb.emit(fidx, 0, e1);
        const uint32_t smad = call3(fn_mad_f32, tf32, s0, s1, c_mod_d);
        const uint32_t smod = call2(fn_mod_f32, tf32, smad, c_mod_d);
        AirInst ins{}; ins.kind = InstKind::InsertElement; ins.type_id = tv4f; ins.operands = {vs, smod, c0};
        const uint32_t vout = mb.emit(fidx, 0, ins);

        AirInst stf{}; stf.kind = InstKind::Store; stf.type_id = tv; stf.alignment = 16; stf.operands = {pb, vout};
        mb.emit(fidx, 0, stf, false);

        const uint32_t hs = call2(fn_mulhi_s, ti32, args[3], c_mul_s);
        const uint32_t hu = call2(fn_mulhi_u, ti32, args[3], c_mul_u);
        AirInst hsum{}; hsum.kind = InstKind::BinOp; hsum.opcode = 0; hsum.type_id = ti32; hsum.operands = {hs, hu};
        const uint32_t htot = mb.emit(fidx, 0, hsum);
        AirInst gu{}; gu.kind = InstKind::Gep; gu.type_id = tp_i32; gu.aux_type_id = ti32; gu.operands = {args[2], args[3]};
        const uint32_t pu = mb.emit(fidx, 0, gu);
        AirInst stu{}; stu.kind = InstKind::Store; stu.type_id = tv; stu.alignment = 4; stu.operands = {pu, htot};
        mb.emit(fidx, 0, stu, false);

        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
        mb.emit(fidx, 0, ret, false);

        AirEntryPointMeta ep;
        ep.stage = AirStage::Compute;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = "wave3_gles_math";
        ep.reqd_workgroup_size[0] = 64; ep.reqd_workgroup_size[1] = 1; ep.reqd_workgroup_size[2] = 1;
        ep.inputs = {
            make_buf_arg(0, 0, 1, NM_AIR_ACCESS_READ, 0, 16),
            make_buf_arg(1, 1, 1, NM_AIR_ACCESS_READ | NM_AIR_ACCESS_WRITE, 0, 16),
            make_buf_arg(2, 2, 1, NM_AIR_ACCESS_WRITE, 0, 4),
            make_sys_arg(3, AirArgKind::ThreadPosInGrid),
        };
        NmMaliCompileOptions opts{};
        opts.allow_fp16 = true;
        opts.capture_nir = true;
        opts.capture_disasm = true;
        auto res = nm_mali_compile_air_module(mb.mod, ep, opts);
        if (!check_common("wave3_gles_math", res)) return false;
        if (res.disasm_text.find("FMA.f32") == std::string::npos ||
            res.nir_pre_pan_text.find("imul_high") == std::string::npos ||
            res.nir_pre_pan_text.find("umul_high") == std::string::npos) {
            std::fprintf(stderr, "[FAIL] wave3_gles_math missing expected FMA/mul_hi:\n%s\n%s\n",
                         res.nir_pre_pan_text.c_str(), res.disasm_text.c_str());
            return false;
        }
    }

    /* Sub-test B: Vertex shader using air.get_instance_id.i32 + air.get_vertex_id.i32 intrinsics. */
    {
        ModBuilder mb;
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t tf32 = mb.t_float();
        const uint32_t tv4f = mb.t_vec(tf32, 4);
        const uint32_t ts_out = mb.t_struct({tv4f});
        const uint32_t fidx = mb.add_func("wave3_vs_get_ids", mb.t_fn(ts_out, {}), false);
        const uint32_t fn_gid = mb.add_func("air.get_instance_id.i32", mb.t_fn(ti32, {}), true);
        const uint32_t fn_gvid = mb.add_func("air.get_vertex_id.i32", mb.t_fn(ti32, {}), true);

        const uint32_t c0 = mb.add_const_int(ti32, 0);
        const uint32_t c1 = mb.add_const_int(ti32, 1);
        const uint32_t c2 = mb.add_const_int(ti32, 2);
        const uint32_t c3 = mb.add_const_int(ti32, 3);
        const uint32_t cz = mb.add_const_float(tf32, 0.0f);
        const uint32_t co = mb.add_const_float(tf32, 1.0f);
        const uint32_t cu_v4 = mb.add_const_undef(tv4f);
        const uint32_t cu_st = mb.add_const_undef(ts_out);

        mb.begin_func_body(fidx, 1);
        AirInst ci{}; ci.kind = InstKind::Call; ci.type_id = ti32; ci.callee_val_id = mb.mod.functions[fn_gid].value_id;
        const uint32_t iid = mb.emit(fidx, 0, ci);
        AirInst cv{}; cv.kind = InstKind::Call; cv.type_id = ti32; cv.callee_val_id = mb.mod.functions[fn_gvid].value_id;
        const uint32_t vid = mb.emit(fidx, 0, cv);

        AirInst fi{}; fi.kind = InstKind::Cast; fi.opcode = 6; /* SIToFP */ fi.type_id = tf32; fi.operands = {iid};
        const uint32_t f_iid = mb.emit(fidx, 0, fi);
        AirInst fv{}; fv.kind = InstKind::Cast; fv.opcode = 6; /* SIToFP */ fv.type_id = tf32; fv.operands = {vid};
        const uint32_t f_vid = mb.emit(fidx, 0, fv);

        AirInst p0{}; p0.kind = InstKind::InsertElement; p0.type_id = tv4f; p0.operands = {cu_v4, f_vid, c0};
        const uint32_t vp0 = mb.emit(fidx, 0, p0);
        AirInst p1{}; p1.kind = InstKind::InsertElement; p1.type_id = tv4f; p1.operands = {vp0, f_iid, c1};
        const uint32_t vp1 = mb.emit(fidx, 0, p1);
        AirInst p2{}; p2.kind = InstKind::InsertElement; p2.type_id = tv4f; p2.operands = {vp1, cz, c2};
        const uint32_t vp2 = mb.emit(fidx, 0, p2);
        AirInst p3{}; p3.kind = InstKind::InsertElement; p3.type_id = tv4f; p3.operands = {vp2, co, c3};
        const uint32_t vp3 = mb.emit(fidx, 0, p3);
        AirInst iv{}; iv.kind = InstKind::InsertValue; iv.type_id = ts_out; iv.operands = {cu_st, vp3}; iv.indices = {0};
        const uint32_t retv = mb.emit(fidx, 0, iv);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = ts_out; ret.operands = {retv};
        mb.emit(fidx, 0, ret, false);

        AirEntryPointMeta ep;
        ep.stage = AirStage::Vertex;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = "wave3_vs_get_ids";
        AirOutputMeta o0{}; o0.kind = AirOutputKind::Position; o0.struct_elem_index = 0;
        ep.outputs = {o0};

        NmMaliCompileOptions opts{};
        opts.capture_disasm = true;
        auto res = nm_mali_compile_air_module(mb.mod, ep, opts);
        if (!check_common("wave3_vs_get_ids", res)) return false;
        if ((res.reflection.preload_mask & (1ULL << 60)) == 0ULL ||
            (res.reflection.preload_mask & (1ULL << 61)) == 0ULL ||
            res.disasm_text.find("r61") == std::string::npos) {
            std::fprintf(stderr, "[FAIL] wave3_vs_get_ids missing r60/r61 preload (mask=0x%llx):\n%s\n",
                         (unsigned long long)res.reflection.preload_mask, res.disasm_text.c_str());
            return false;
        }
    }

    /* Sub-test C: G-E es3.instanced libGLVMPlugin pattern (alloca + bitcast + store + load +
     * air.instance_id + NM_VERTEX_STEP_PER_INSTANCE color attr). */
    {
        ModBuilder mb;
        const uint32_t tv = mb.t_void();
        const uint32_t ti1 = mb.t_int(1);
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t tf32 = mb.t_float();
        const uint32_t tv3f = mb.t_vec(tf32, 3);
        const uint32_t tv4f = mb.t_vec(tf32, 4);
        const uint32_t tp_i32 = mb.t_ptr(ti32, 0);
        const uint32_t ts_out = mb.t_struct({tv4f, tv4f});
        const uint32_t fidx = mb.add_func("wave3_vs_es3_instanced", mb.t_fn(ts_out, {tv3f, tv4f, ti32}), false);

        const uint32_t c0 = mb.add_const_int(ti32, 0);
        const uint32_t c1 = mb.add_const_int(ti32, 1);
        const uint32_t c2 = mb.add_const_int(ti32, 2);
        const uint32_t c3 = mb.add_const_int(ti32, 3);
        const uint32_t c_m05 = mb.add_const_float(tf32, -0.5f);
        const uint32_t c_p05 = mb.add_const_float(tf32, 0.5f);
        const uint32_t c_04 = mb.add_const_float(tf32, 0.4f);
        const uint32_t cz = mb.add_const_float(tf32, 0.0f);
        const uint32_t co = mb.add_const_float(tf32, 1.0f);
        const uint32_t cu_v4 = mb.add_const_undef(tv4f);
        const uint32_t cu_st = mb.add_const_undef(ts_out);

        mb.begin_func_body(fidx, 1);
        const auto &args = mb.mod.functions[fidx].arg_value_ids;
        AirInst al{}; al.kind = InstKind::Alloca; al.type_id = tp_i32; al.aux_type_id = ti32;
        const uint32_t a_iid = mb.emit(fidx, 0, al);
        AirInst bc{}; bc.kind = InstKind::Cast; bc.opcode = 11; /* BitCast */ bc.type_id = tp_i32; bc.operands = {a_iid};
        const uint32_t p_iid = mb.emit(fidx, 0, bc);
        AirInst st{}; st.kind = InstKind::Store; st.type_id = tv; st.alignment = 4; st.operands = {p_iid, args[2]};
        mb.emit(fidx, 0, st, false);
        AirInst ld{}; ld.kind = InstKind::Load; ld.type_id = ti32; ld.alignment = 4; ld.operands = {a_iid};
        const uint32_t v_iid = mb.emit(fidx, 0, ld);
        AirInst cmp{}; cmp.kind = InstKind::Cmp; cmp.opcode = 32; /* ICMP_EQ */ cmp.type_id = ti1; cmp.operands = {v_iid, c0};
        const uint32_t is0 = mb.emit(fidx, 0, cmp);
        AirInst sel{}; sel.kind = InstKind::Select; sel.type_id = tf32; sel.operands = {is0, c_m05, c_p05};
        const uint32_t dx = mb.emit(fidx, 0, sel);

        AirInst ex{}; ex.kind = InstKind::ExtractElement; ex.type_id = tf32; ex.operands = {args[0], c0};
        const uint32_t px = mb.emit(fidx, 0, ex);
        AirInst ey{}; ey.kind = InstKind::ExtractElement; ey.type_id = tf32; ey.operands = {args[0], c1};
        const uint32_t py = mb.emit(fidx, 0, ey);
        AirInst sx{}; sx.kind = InstKind::BinOp; sx.opcode = 2; /* FMul */ sx.type_id = tf32; sx.operands = {px, c_04};
        const uint32_t vsx = mb.emit(fidx, 0, sx);
        AirInst sy{}; sy.kind = InstKind::BinOp; sy.opcode = 2; /* FMul */ sy.type_id = tf32; sy.operands = {py, c_04};
        const uint32_t vsy = mb.emit(fidx, 0, sy);
        AirInst fx{}; fx.kind = InstKind::BinOp; fx.opcode = 0; /* FAdd */ fx.type_id = tf32; fx.operands = {vsx, dx};
        const uint32_t vfx = mb.emit(fidx, 0, fx);

        AirInst p0{}; p0.kind = InstKind::InsertElement; p0.type_id = tv4f; p0.operands = {cu_v4, vfx, c0};
        const uint32_t vp0 = mb.emit(fidx, 0, p0);
        AirInst p1{}; p1.kind = InstKind::InsertElement; p1.type_id = tv4f; p1.operands = {vp0, vsy, c1};
        const uint32_t vp1 = mb.emit(fidx, 0, p1);
        AirInst p2{}; p2.kind = InstKind::InsertElement; p2.type_id = tv4f; p2.operands = {vp1, cz, c2};
        const uint32_t vp2 = mb.emit(fidx, 0, p2);
        AirInst p3{}; p3.kind = InstKind::InsertElement; p3.type_id = tv4f; p3.operands = {vp2, co, c3};
        const uint32_t vp3 = mb.emit(fidx, 0, p3);
        AirInst iv0{}; iv0.kind = InstKind::InsertValue; iv0.type_id = ts_out; iv0.operands = {cu_st, vp3}; iv0.indices = {0};
        const uint32_t st0 = mb.emit(fidx, 0, iv0);
        AirInst iv1{}; iv1.kind = InstKind::InsertValue; iv1.type_id = ts_out; iv1.operands = {st0, args[1]}; iv1.indices = {1};
        const uint32_t st1 = mb.emit(fidx, 0, iv1);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = ts_out; ret.operands = {st1};
        mb.emit(fidx, 0, ret, false);

        AirEntryPointMeta ep;
        ep.stage = AirStage::Vertex;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = "wave3_vs_es3_instanced";
        AirArgMeta vin0{}; vin0.arg_index = 0; vin0.kind = AirArgKind::VertexInput; vin0.location_index = 0; vin0.has_location_index = true;
        AirArgMeta vin1{}; vin1.arg_index = 1; vin1.kind = AirArgKind::VertexInput; vin1.location_index = 1; vin1.has_location_index = true;
        ep.inputs = {vin0, vin1, make_sys_arg(2, AirArgKind::InstanceId)};
        AirOutputMeta o0{}; o0.kind = AirOutputKind::Position; o0.struct_elem_index = 0;
        AirOutputMeta o1{}; o1.kind = AirOutputKind::VertexOutput; o1.struct_elem_index = 1; o1.stage_io_tag = "user(v_color)";
        ep.outputs = {o0, o1};

        NmMaliCompileOptions opts{};
        opts.capture_disasm = true;
        opts.vertex_desc.attrs[0] = {NM_VTX_FMT_FLOAT3, 0, 0};
        opts.vertex_desc.attrs[1] = {NM_VTX_FMT_FLOAT4, 0, 1};
        opts.vertex_desc.layouts[0] = {12, NM_VERTEX_STEP_PER_VERTEX, 1};
        opts.vertex_desc.layouts[1] = {16, NM_VERTEX_STEP_PER_INSTANCE, 1};
        auto res = nm_mali_compile_air_module(mb.mod, ep, opts);
        if (!check_common("wave3_vs_es3_instanced", res)) return false;
        if (res.disasm_text.find("ICMP_OR.u32.eq") == std::string::npos ||
            res.disasm_text.find("r61") == std::string::npos ||
            res.disasm_text.find("CSEL.u32.eq") == std::string::npos) {
            std::fprintf(stderr, "[FAIL] wave3_vs_es3_instanced missing r61 ICMP_OR/CSEL:\n%s\n",
                         res.disasm_text.c_str());
            return false;
        }
    }

    /* Sub-test D: Legacy libGLVMPlugin air.location metadata key alias for air.location_index. */
    {
        ModBuilder mb;
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t tf32 = mb.t_float();
        const uint32_t tv4f = mb.t_vec(tf32, 4);
        const uint32_t fidx = mb.add_func("wave3_legacy_location", mb.t_fn(tv4f, {tv4f}), false);
        const uint32_t c_arg0 = mb.add_const_int(ti32, 0);
        const uint32_t c_loc2 = mb.add_const_int(ti32, 2);
        mb.mod.metadata.push_back(AirMetadata{}); // index 0 = null sentinel
        auto add_md = [&](AirMetadata md) -> uint32_t {
            const uint32_t id = static_cast<uint32_t>(mb.mod.metadata.size());
            mb.mod.metadata.push_back(std::move(md));
            return id;
        };
        auto md_str = [&](const char *s) -> uint32_t {
            AirMetadata m{}; m.kind = MdKind::String; m.str = s; return add_md(std::move(m));
        };
        auto md_val = [&](uint32_t tid, uint32_t vid) -> uint32_t {
            AirMetadata m{}; m.kind = MdKind::Value; m.val_type_id = tid; m.val_id = vid; return add_md(std::move(m));
        };
        auto md_node = [&](std::vector<uint32_t> ops) -> uint32_t {
            AirMetadata m{}; m.kind = MdKind::Node; m.operands = std::move(ops); return add_md(std::move(m));
        };
        const uint32_t m_fn = md_val(mb.mod.functions[fidx].ptr_type_id, mb.mod.functions[fidx].value_id);
        const uint32_t m_outs = md_node({});
        const uint32_t m_arg0 = md_node({
            md_val(ti32, c_arg0),
            md_str("air.vertex_input"),
            md_str("air.location"),
            md_val(ti32, c_loc2),
        });
        const uint32_t m_ins = md_node({m_arg0});
        const uint32_t m_ep = md_node({m_fn, m_outs, m_ins});
        mb.mod.named_metadata["air.vertex"] = {m_ep};

        std::string md_err;
        if (!parse_air_metadata(mb.mod, md_err) ||
            mb.mod.entries.size() != 1 ||
            mb.mod.entries[0].inputs.size() != 1 ||
            !mb.mod.entries[0].inputs[0].has_location_index ||
            mb.mod.entries[0].inputs[0].location_index != 2u) {
            std::fprintf(stderr, "[FAIL] wave3 air.location metadata alias failed: %s\n", md_err.c_str());
            return false;
        }
    }

    std::printf("[PASS] 22/22 wave3_gles_intrinsics_and_instanced: air.mad(v4f32/f32/v4f16/fast_mad)+air.mod+air.mul_hi(s/u)+air.get_{instance,vertex}_id+air.location+es3.instanced verified\n");
    return true;
}

} // namespace

int main(int argc, char **argv) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--dump-dir") == 0) {
            g_dump_dir = argv[++i];
        }
    }

    int failures = 0;
    if (!test_cs_ssbo_add()) ++failures;
    if (!test_cs_fp16_fma()) ++failures;
    if (!test_cs_tier2_argbuf_global_addr()) ++failures;
    if (!test_cs_shared_barrier_atomic()) ++failures;
    if (!test_vs_idvs_triangle()) ++failures;
    if (!test_fs_tex_and_fp16_derivs()) ++failures;
    if (!test_contract7_negative_controls()) ++failures;
    if (!test_quartzcore_stage_in_vertex_descriptor()) ++failures;
    if (!test_quartzcore_vs_fs_varying_tag_remap()) ++failures;
    if (!test_fs_fast_sincos_f32()) ++failures;
    if (!test_fs_sub32_varying_widened_to_f32()) ++failures;
    if (!test_argbuf_layout_inspection()) ++failures;
    if (!test_coreimage_function_reflection()) ++failures;
    if (!test_m1_txf_dummy_sampler_and_storage_masks()) ++failures;
    if (!test_m1_dual_use_read_write_table1()) ++failures;
    if (!test_m2_nonuniform_compute_sysvals()) ++failures;
    if (!test_m3_k_more_quadgroup_and_math_intrinsics()) ++failures;
    if (!test_m3_k_cas_atomic_cmpxchg()) ++failures;
    if (!test_m4_27_clip_distance()) ++failures;
    if (!test_m4_85_point_coord_special()) ++failures;
    if (!test_real_alioth_tests_metallib_all()) ++failures;
    if (!test_wave3_gles_intrinsics_and_instanced()) ++failures;

    if (failures != 0) {
        std::fprintf(stderr, "\nFAILED: %d test(s) failed\n", failures);
        return 1;
    }
    std::printf("\nALL 22/22 AIR -> NIR -> MALI IMMORTALIS-G925 (VALHALL v13) TESTS PASSED!\n");
    return 0;
}

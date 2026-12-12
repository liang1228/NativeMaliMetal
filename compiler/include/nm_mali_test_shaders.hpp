// SPDX-License-Identifier: MIT
// Shared Apple AIR synthetic shader module builders for Stage-10 Phase 2
// (reused identically by host pandecode TDD and iPadOS 27 arm64e EL0 hardware smoke runner).
#pragma once

#include "nm_mali_compiler.h"

#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace nm::mali::test_shaders {

using namespace nm::air;

struct BuiltAirShader {
    AirModule mod;
    AirEntryPointMeta ep;
};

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
        AirConstant c; c.kind = ValueKind::ConstInt; c.type_id = tid; c.int_val = val;
        const uint32_t cidx = static_cast<uint32_t>(mod.constants.size());
        mod.constants.push_back(std::move(c));
        const uint32_t vid = static_cast<uint32_t>(mod.values.size());
        mod.values.push_back(AirValueRef{ValueKind::ConstInt, tid, cidx});
        return vid;
    }

    uint32_t add_const_float(uint32_t tid, float fval) {
        uint32_t bits = 0; std::memcpy(&bits, &fval, 4);
        AirConstant c; c.kind = ValueKind::ConstFloat; c.type_id = tid; c.int_val = bits;
        const uint32_t cidx = static_cast<uint32_t>(mod.constants.size());
        mod.constants.push_back(std::move(c));
        const uint32_t vid = static_cast<uint32_t>(mod.values.size());
        mod.values.push_back(AirValueRef{ValueKind::ConstFloat, tid, cidx});
        return vid;
    }

    uint32_t add_const_null(uint32_t tid) {
        AirConstant c; c.kind = ValueKind::ConstNull; c.type_id = tid;
        const uint32_t cidx = static_cast<uint32_t>(mod.constants.size());
        mod.constants.push_back(std::move(c));
        const uint32_t vid = static_cast<uint32_t>(mod.values.size());
        mod.values.push_back(AirValueRef{ValueKind::ConstNull, tid, cidx});
        return vid;
    }

    uint32_t add_const_undef(uint32_t tid) {
        AirConstant c; c.kind = ValueKind::ConstUndef; c.type_id = tid;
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

inline AirArgMeta make_buf_arg(uint32_t idx, uint32_t loc, uint32_t as, uint32_t access = 3,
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

inline AirArgMeta make_sys_arg(uint32_t idx, AirArgKind kind) {
    AirArgMeta a;
    a.arg_index = idx;
    a.kind = kind;
    return a;
}

/* Compute Kernel 1: out[tid] = in[tid] + 1.5f (SSBO buffer(0) -> buffer(1)) */
inline BuiltAirShader build_cs_ssbo_add() {
    ModBuilder mb;
    const uint32_t tv = mb.t_void();
    const uint32_t ti32 = mb.t_int(32);
    const uint32_t tf32 = mb.t_float();
    const uint32_t tptr_f32 = mb.t_ptr(tf32, 1);
    const uint32_t fn_t = mb.t_fn(tv, {tptr_f32, tptr_f32, ti32});
    const uint32_t fidx = mb.add_func("cs_ssbo_add", fn_t, false);
    const uint32_t c_1p5 = mb.add_const_float(tf32, 1.5f);

    mb.begin_func_body(fidx, 1);
    const auto &args = mb.mod.functions[fidx].arg_value_ids;

    AirInst gep_in{}; gep_in.kind = InstKind::Gep; gep_in.type_id = tptr_f32;
    gep_in.aux_type_id = tf32; gep_in.operands = {args[0], args[2]};
    const uint32_t pin = mb.emit(fidx, 0, gep_in);

    AirInst ld{}; ld.kind = InstKind::Load; ld.type_id = tf32; ld.alignment = 4; ld.operands = {pin};
    const uint32_t val = mb.emit(fidx, 0, ld);

    AirInst add{}; add.kind = InstKind::BinOp; add.opcode = 0; add.type_id = tf32; add.operands = {val, c_1p5};
    const uint32_t sum = mb.emit(fidx, 0, add);

    AirInst gep_out{}; gep_out.kind = InstKind::Gep; gep_out.type_id = tptr_f32;
    gep_out.aux_type_id = tf32; gep_out.operands = {args[1], args[2]};
    const uint32_t pout = mb.emit(fidx, 0, gep_out);

    AirInst st{}; st.kind = InstKind::Store; st.type_id = tv; st.alignment = 4; st.operands = {pout, sum};
    mb.emit(fidx, 0, st, false);
    AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
    mb.emit(fidx, 0, ret, false);

    AirEntryPointMeta ep;
    ep.stage = AirStage::Compute;
    ep.func_val_id = mb.mod.functions[fidx].value_id;
    ep.func_name = "cs_ssbo_add";
    ep.reqd_workgroup_size[0] = 64; ep.reqd_workgroup_size[1] = 1; ep.reqd_workgroup_size[2] = 1;
    ep.inputs = {
        make_buf_arg(0, 0, 1, NM_AIR_ACCESS_READ, 0, 4),
        make_buf_arg(1, 1, 1, NM_AIR_ACCESS_WRITE, 0, 4),
        make_sys_arg(2, AirArgKind::ThreadPosInGrid),
    };
    return BuiltAirShader{std::move(mb.mod), std::move(ep)};
}

/* Compute Kernel 2: Metal 3 Tier-2 ArgBuf GlobalAddr (struct { uint64_t src_va; uint64_t dst_va; }) */
inline BuiltAirShader build_cs_tier2_argbuf() {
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

    AirInst g0{}; g0.kind = InstKind::Gep; g0.type_id = tp_pdev; g0.aux_type_id = t_ab; g0.operands = {args[0], c0, c0};
    const uint32_t f0 = mb.emit(fidx, 0, g0);
    AirInst l0{}; l0.kind = InstKind::Load; l0.type_id = tp_dev; l0.alignment = 8; l0.operands = {f0};
    const uint32_t p_src = mb.emit(fidx, 0, l0);

    AirInst g1{}; g1.kind = InstKind::Gep; g1.type_id = tp_pdev; g1.aux_type_id = t_ab; g1.operands = {args[0], c0, c1};
    const uint32_t f1 = mb.emit(fidx, 0, g1);
    AirInst l1{}; l1.kind = InstKind::Load; l1.type_id = tp_dev; l1.alignment = 8; l1.operands = {f1};
    const uint32_t p_dst = mb.emit(fidx, 0, l1);

    AirInst gs{}; gs.kind = InstKind::Gep; gs.type_id = tp_dev; gs.aux_type_id = ti32; gs.operands = {p_src, args[1]};
    const uint32_t s_elem = mb.emit(fidx, 0, gs);
    AirInst lv{}; lv.kind = InstKind::Load; lv.type_id = ti32; lv.alignment = 4; lv.operands = {s_elem};
    const uint32_t v = mb.emit(fidx, 0, lv);

    AirInst gd{}; gd.kind = InstKind::Gep; gd.type_id = tp_dev; gd.aux_type_id = ti32; gd.operands = {p_dst, args[1]};
    const uint32_t d_elem = mb.emit(fidx, 0, gd);
    AirInst sv{}; sv.kind = InstKind::Store; sv.type_id = tv; sv.alignment = 4; sv.operands = {d_elem, v};
    mb.emit(fidx, 0, sv, false);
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
    AirArgBufField bf0{}; bf0.byte_offset = 0; bf0.byte_size = 8; bf0.location_index = 0; bf0.kind = AirArgKind::Buffer;
    bf0.address_space = 1; bf0.access = NM_AIR_ACCESS_READ; bf0.field_name = "src";
    AirArgBufField bf1 = bf0; bf1.byte_offset = 8; bf1.location_index = 1;
    bf1.access = NM_AIR_ACCESS_READ | NM_AIR_ACCESS_WRITE; bf1.field_name = "dst";
    ab.argbuf_fields = {bf0, bf1};

    AirEntryPointMeta ep;
    ep.stage = AirStage::Compute;
    ep.func_val_id = mb.mod.functions[fidx].value_id;
    ep.func_name = "cs_tier2_argbuf";
    ep.reqd_workgroup_size[0] = 64; ep.reqd_workgroup_size[1] = 1; ep.reqd_workgroup_size[2] = 1;
    ep.inputs = {ab, make_sys_arg(1, AirArgKind::ThreadPosInGrid)};
    return BuiltAirShader{std::move(mb.mod), std::move(ep)};
}

/* Compute Kernel 3: Threadgroup Shared (WLS=512B) + Barrier + Atomic RMW */
inline BuiltAirShader build_cs_shared_barrier_atomic() {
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

    AirInst g0{}; g0.kind = InstKind::Gep; g0.type_id = tp_tg; g0.aux_type_id = ti32; g0.operands = {args[0], args[3]};
    const uint32_t p0 = mb.emit(fidx, 0, g0);
    AirInst st0{}; st0.kind = InstKind::Store; st0.type_id = tv; st0.operands = {p0, c1};
    mb.emit(fidx, 0, st0, false);

    AirInst bar{}; bar.kind = InstKind::Call; bar.type_id = tv;
    bar.callee_val_id = mb.mod.functions[bar_fn].value_id;
    bar.operands = {c2, c1};
    mb.emit(fidx, 0, bar, false);

    AirInst g1{}; g1.kind = InstKind::Gep; g1.type_id = tp_tg; g1.aux_type_id = ti32; g1.operands = {args[1], args[3]};
    const uint32_t p1 = mb.emit(fidx, 0, g1);
    AirInst armw{}; armw.kind = InstKind::AtomicRmw; armw.type_id = ti32; armw.opcode = 1;
    armw.operands = {p1, c1};
    const uint32_t oldv = mb.emit(fidx, 0, armw);

    AirInst go{}; go.kind = InstKind::Gep; go.type_id = tp_dev; go.aux_type_id = ti32; go.operands = {args[2], args[3]};
    const uint32_t po = mb.emit(fidx, 0, go);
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
    return BuiltAirShader{std::move(mb.mod), std::move(ep)};
}

/* Vertex Shader: reads buffer(0) float4 pos[vid], buffer(1) float4 color[vid] -> [[position]] + user(color) */
inline BuiltAirShader build_vs_color_triangle() {
    ModBuilder mb;
    const uint32_t ti32 = mb.t_int(32);
    const uint32_t tf32 = mb.t_float();
    const uint32_t tv4f = mb.t_vec(tf32, 4);
    const uint32_t tptr_v4 = mb.t_ptr(tv4f, 1);
    const uint32_t t_out = mb.t_struct({tv4f, tv4f}, "struct.VsColorOut");
    const uint32_t fn_t = mb.t_fn(t_out, {tptr_v4, tptr_v4, ti32});
    const uint32_t fidx = mb.add_func("vs_color_triangle", fn_t, false);
    const uint32_t u_out = mb.add_const_undef(t_out);

    mb.begin_func_body(fidx, 1);
    const auto &args = mb.mod.functions[fidx].arg_value_ids;

    AirInst gp{}; gp.kind = InstKind::Gep; gp.type_id = tptr_v4; gp.aux_type_id = tv4f; gp.operands = {args[0], args[2]};
    const uint32_t p_pos = mb.emit(fidx, 0, gp);
    AirInst lp{}; lp.kind = InstKind::Load; lp.type_id = tv4f; lp.alignment = 16; lp.operands = {p_pos};
    const uint32_t vpos = mb.emit(fidx, 0, lp);

    AirInst gc{}; gc.kind = InstKind::Gep; gc.type_id = tptr_v4; gc.aux_type_id = tv4f; gc.operands = {args[1], args[2]};
    const uint32_t p_col = mb.emit(fidx, 0, gc);
    AirInst lc{}; lc.kind = InstKind::Load; lc.type_id = tv4f; lc.alignment = 16; lc.operands = {p_col};
    const uint32_t vcol = mb.emit(fidx, 0, lc);

    AirInst iv0{}; iv0.kind = InstKind::InsertValue; iv0.type_id = t_out; iv0.operands = {u_out, vpos}; iv0.indices = {0};
    const uint32_t s0 = mb.emit(fidx, 0, iv0);
    AirInst iv1{}; iv1.kind = InstKind::InsertValue; iv1.type_id = t_out; iv1.operands = {s0, vcol}; iv1.indices = {1};
    const uint32_t s1 = mb.emit(fidx, 0, iv1);

    AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = t_out; ret.operands = {s1};
    mb.emit(fidx, 0, ret, false);

    AirEntryPointMeta ep;
    ep.stage = AirStage::Vertex;
    ep.func_val_id = mb.mod.functions[fidx].value_id;
    ep.func_name = "vs_color_triangle";
    ep.inputs = {
        make_buf_arg(0, 0, 1, NM_AIR_ACCESS_READ, 0, 16),
        make_buf_arg(1, 1, 1, NM_AIR_ACCESS_READ, 0, 16),
        make_sys_arg(2, AirArgKind::VertexId),
    };
    AirOutputMeta o0{}; o0.struct_elem_index = 0; o0.kind = AirOutputKind::Position; o0.type_name = "float4";
    AirOutputMeta o1{}; o1.struct_elem_index = 1; o1.kind = AirOutputKind::VertexOutput; o1.stage_io_tag = "user(color)"; o1.type_name = "float4";
    ep.outputs = {o0, o1};
    return BuiltAirShader{std::move(mb.mod), std::move(ep)};
}

/* Fragment Shader: outputs interpolated user(color) float4 to RT0 */
inline BuiltAirShader build_fs_color_passthrough() {
    ModBuilder mb;
    const uint32_t tf32 = mb.t_float();
    const uint32_t tv4f = mb.t_vec(tf32, 4);
    const uint32_t fn_t = mb.t_fn(tv4f, {tv4f});
    const uint32_t fidx = mb.add_func("fs_color_passthrough", fn_t, false);

    mb.begin_func_body(fidx, 1);
    const auto &args = mb.mod.functions[fidx].arg_value_ids;
    AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv4f; ret.operands = {args[0]};
    mb.emit(fidx, 0, ret, false);

    AirEntryPointMeta ep;
    ep.stage = AirStage::Fragment;
    ep.func_val_id = mb.mod.functions[fidx].value_id;
    ep.func_name = "fs_color_passthrough";
    AirArgMeta a0{}; a0.arg_index = 0; a0.kind = AirArgKind::FragmentInput; a0.stage_io_tag = "user(color)"; a0.type_name = "float4";
    ep.inputs = {a0};
    AirOutputMeta o0{}; o0.struct_elem_index = 0; o0.kind = AirOutputKind::RenderTarget; o0.rt_index = 0; o0.type_name = "float4";
    ep.outputs = {o0};
    return BuiltAirShader{std::move(mb.mod), std::move(ep)};
}

/* Vertex Shader for Textured + FP16 Deriv Pass: outputs [[position]] + user(uv) float2 + user(hcol) half4 */
inline BuiltAirShader build_vs_tex_triangle() {
    ModBuilder mb;
    const uint32_t ti32 = mb.t_int(32);
    const uint32_t tf16 = mb.t_half();
    const uint32_t tf32 = mb.t_float();
    const uint32_t tv2f = mb.t_vec(tf32, 2);
    const uint32_t tv4f = mb.t_vec(tf32, 4);
    const uint32_t tv4h = mb.t_vec(tf16, 4);
    const uint32_t tptr_v4 = mb.t_ptr(tv4f, 1);
    const uint32_t tptr_v2 = mb.t_ptr(tv2f, 1);
    const uint32_t t_out = mb.t_struct({tv4f, tv2f, tv4h}, "struct.VsTexOut");
    const uint32_t fn_t = mb.t_fn(t_out, {tptr_v4, tptr_v2, ti32});
    const uint32_t fidx = mb.add_func("vs_tex_triangle", fn_t, false);
    const uint32_t u_out = mb.add_const_undef(t_out);

    mb.begin_func_body(fidx, 1);
    const auto &args = mb.mod.functions[fidx].arg_value_ids;

    AirInst gp{}; gp.kind = InstKind::Gep; gp.type_id = tptr_v4; gp.aux_type_id = tv4f; gp.operands = {args[0], args[2]};
    const uint32_t p_pos = mb.emit(fidx, 0, gp);
    AirInst lp{}; lp.kind = InstKind::Load; lp.type_id = tv4f; lp.alignment = 16; lp.operands = {p_pos};
    const uint32_t vpos = mb.emit(fidx, 0, lp);

    AirInst gu{}; gu.kind = InstKind::Gep; gu.type_id = tptr_v2; gu.aux_type_id = tv2f; gu.operands = {args[1], args[2]};
    const uint32_t p_uv = mb.emit(fidx, 0, gu);
    AirInst lu{}; lu.kind = InstKind::Load; lu.type_id = tv2f; lu.alignment = 8; lu.operands = {p_uv};
    const uint32_t vuv = mb.emit(fidx, 0, lu);

    AirInst tr{}; tr.kind = InstKind::Cast; tr.opcode = 6; /* FPTrunc v4f32 -> v4f16 */ tr.type_id = tv4h; tr.operands = {vpos};
    const uint32_t vhcol = mb.emit(fidx, 0, tr);

    AirInst iv0{}; iv0.kind = InstKind::InsertValue; iv0.type_id = t_out; iv0.operands = {u_out, vpos}; iv0.indices = {0};
    const uint32_t s0 = mb.emit(fidx, 0, iv0);
    AirInst iv1{}; iv1.kind = InstKind::InsertValue; iv1.type_id = t_out; iv1.operands = {s0, vuv}; iv1.indices = {1};
    const uint32_t s1 = mb.emit(fidx, 0, iv1);
    AirInst iv2{}; iv2.kind = InstKind::InsertValue; iv2.type_id = t_out; iv2.operands = {s1, vhcol}; iv2.indices = {2};
    const uint32_t s2 = mb.emit(fidx, 0, iv2);

    AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = t_out; ret.operands = {s2};
    mb.emit(fidx, 0, ret, false);

    AirEntryPointMeta ep;
    ep.stage = AirStage::Vertex;
    ep.func_val_id = mb.mod.functions[fidx].value_id;
    ep.func_name = "vs_tex_triangle";
    ep.inputs = {
        make_buf_arg(0, 0, 1, NM_AIR_ACCESS_READ, 0, 16),
        make_buf_arg(1, 1, 1, NM_AIR_ACCESS_READ, 0, 8),
        make_sys_arg(2, AirArgKind::VertexId),
    };
    AirOutputMeta o0{}; o0.struct_elem_index = 0; o0.kind = AirOutputKind::Position; o0.type_name = "float4";
    AirOutputMeta o1{}; o1.struct_elem_index = 1; o1.kind = AirOutputKind::VertexOutput; o1.stage_io_tag = "user(uv)"; o1.type_name = "float2";
    AirOutputMeta o2{}; o2.struct_elem_index = 2; o2.kind = AirOutputKind::VertexOutput; o2.stage_io_tag = "user(hcol)"; o2.type_name = "half4";
    ep.outputs = {o0, o1, o2};
    return BuiltAirShader{std::move(mb.mod), std::move(ep)};
}

/* Fragment Shader: Texture2D(0) + Sampler(0) + FP16 dfdx/fast_dfdy -> RT0 */
inline BuiltAirShader build_fs_tex_fp16_deriv() {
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

    AirInst ex{}; ex.kind = InstKind::ExtractValue; ex.type_id = tv4f; ex.operands = {sres}; ex.indices = {0};
    const uint32_t tex_col = mb.emit(fidx, 0, ex);

    AirInst dx{}; dx.kind = InstKind::Call; dx.type_id = tv4h; dx.callee_val_id = mb.mod.functions[dfdx_fn].value_id; dx.operands = {args[3]};
    const uint32_t vdx = mb.emit(fidx, 0, dx);

    AirInst dy{}; dy.kind = InstKind::Call; dy.type_id = tv4h; dy.callee_val_id = mb.mod.functions[fast_dfdy_fn].value_id; dy.operands = {args[3]};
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
    return BuiltAirShader{std::move(mb.mod), std::move(ep)};
}

} // namespace nm::mali::test_shaders

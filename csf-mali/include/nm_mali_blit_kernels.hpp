// SPDX-License-Identifier: MIT
// Stage-10 NativeMaliMetal Phase 3: Built-in Valhall v13 Compute Blit Kernels (Apple AIR IR)
// Natively implements MTLBlitCommandEncoder copies & fills + single-plane Depth32F / Stencil8 blits
// directly on Mali Valhall v13 without Vulkan or render-pass aspect limitations.
#pragma once

#include "nm_mali_test_shaders.hpp"

namespace nm::mali::blit_kernels {

using namespace nm::air;
using namespace nm::mali::test_shaders;

/* Uniform params block for buffer copy / fill (buffer(2) or buffer(1)) */
struct NmBlitCopyU32Params {
    uint32_t src_word_offset;
    uint32_t dst_word_offset;
    uint32_t word_count;
    uint32_t fill_value;
};

/* Uniform params block for 2D linear copy / single-plane Depth32F / single-plane Stencil8 blit (buffer(2)) */
struct NmBlit2DLinearParams {
    uint32_t width_elems;       /* elements per row (u32 for 4B/px or Z32F; u8 for S8/R8) */
    uint32_t height;
    uint32_t src_row_stride;    /* stride in elements */
    uint32_t dst_row_stride;    /* stride in elements */
    uint32_t src_origin_elem;   /* src_y * src_row_stride + src_x */
    uint32_t dst_origin_elem;   /* dst_y * dst_row_stride + dst_x */
    uint32_t reserved0;
    uint32_t reserved1;
};

/* Kernel 1: copyFromBuffer (32-bit word copy, 64 threads/WG)
 *   buffer(0): src u32[], buffer(1): dst u32[], buffer(2): NmBlitCopyU32Params (u32[4]) */
inline BuiltAirShader build_cs_blit_copy_u32() {
    ModBuilder mb;
    const uint32_t tv = mb.t_void();
    const uint32_t ti32 = mb.t_int(32);
    const uint32_t ti1 = mb.t_int(1);
    const uint32_t tp_dev_i32 = mb.t_ptr(ti32, 1);
    const uint32_t tfn = mb.t_fn(tv, {tp_dev_i32, tp_dev_i32, tp_dev_i32, ti32});

    const uint32_t c0 = mb.add_const_int(ti32, 0);
    const uint32_t c1 = mb.add_const_int(ti32, 1);
    const uint32_t c2 = mb.add_const_int(ti32, 2);

    const uint32_t fidx = mb.add_func("nm_blit_copy_u32", tfn, false);
    mb.begin_func_body(fidx, 3);
    const uint32_t a_src = mb.mod.functions[fidx].arg_value_ids[0];
    const uint32_t a_dst = mb.mod.functions[fidx].arg_value_ids[1];
    const uint32_t a_prm = mb.mod.functions[fidx].arg_value_ids[2];
    const uint32_t a_tid = mb.mod.functions[fidx].arg_value_ids[3];

    auto load_prm = [&](uint32_t bb, uint32_t ci) -> uint32_t {
        AirInst g; g.kind = InstKind::Gep; g.type_id = tp_dev_i32; g.aux_type_id = ti32; g.operands = {a_prm, ci};
        uint32_t p = mb.emit(fidx, bb, std::move(g), true);
        AirInst l; l.kind = InstKind::Load; l.type_id = ti32; l.operands = {p};
        return mb.emit(fidx, bb, std::move(l), true);
    };

    /* bb0: if (tid < word_count) goto bb1 else bb2 */
    const uint32_t v_cnt = load_prm(0, c2);
    { AirInst i; i.kind = InstKind::Cmp; i.type_id = ti1; i.opcode = 36; i.operands = {a_tid, v_cnt};
      uint32_t v_in = mb.emit(fidx, 0, std::move(i), true);
      AirInst br; br.kind = InstKind::Br; br.type_id = tv; br.br_is_cond = true;
      br.br_cond_val = v_in; br.br_true_bb = 1; br.br_false_bb = 2;
      mb.emit(fidx, 0, std::move(br), false); }

    /* bb1: dst[dst_off + tid] = src[src_off + tid] */
    const uint32_t v_so = load_prm(1, c0);
    const uint32_t v_do = load_prm(1, c1);
    uint32_t idx_s = 0, idx_d = 0, val = 0;
    { AirInst i; i.kind = InstKind::BinOp; i.type_id = ti32; i.opcode = 0; i.operands = {v_so, a_tid};
      idx_s = mb.emit(fidx, 1, std::move(i), true); }
    { AirInst i; i.kind = InstKind::BinOp; i.type_id = ti32; i.opcode = 0; i.operands = {v_do, a_tid};
      idx_d = mb.emit(fidx, 1, std::move(i), true); }
    { AirInst g; g.kind = InstKind::Gep; g.type_id = tp_dev_i32; g.aux_type_id = ti32; g.operands = {a_src, idx_s};
      uint32_t ps = mb.emit(fidx, 1, std::move(g), true);
      AirInst l; l.kind = InstKind::Load; l.type_id = ti32; l.operands = {ps};
      val = mb.emit(fidx, 1, std::move(l), true); }
    { AirInst g; g.kind = InstKind::Gep; g.type_id = tp_dev_i32; g.aux_type_id = ti32; g.operands = {a_dst, idx_d};
      uint32_t pd = mb.emit(fidx, 1, std::move(g), true);
      AirInst s; s.kind = InstKind::Store; s.type_id = tv; s.operands = {pd, val};
      mb.emit(fidx, 1, std::move(s), false); }
    { AirInst br; br.kind = InstKind::Br; br.type_id = tv; br.br_is_cond = false; br.br_true_bb = 2;
      mb.emit(fidx, 1, std::move(br), false); }

    /* bb2: ret void */
    { AirInst ret; ret.kind = InstKind::Ret; ret.type_id = tv; mb.emit(fidx, 2, std::move(ret), false); }

    AirEntryPointMeta ep;
    ep.stage = AirStage::Compute;
    ep.func_val_id = mb.mod.functions[fidx].value_id;
    ep.func_name = "nm_blit_copy_u32";
    ep.reqd_workgroup_size[0] = 64;
    ep.reqd_workgroup_size[1] = 1;
    ep.reqd_workgroup_size[2] = 1;
    ep.inputs = {
        make_buf_arg(0, 0, 1, 1, 0, 4),
        make_buf_arg(1, 1, 1, 2, 0, 4),
        make_buf_arg(2, 2, 1, 1, 16, 4),
        make_sys_arg(3, AirArgKind::ThreadPosInGrid),
    };
    mb.mod.entries.push_back(ep);
    mb.mod.precompute_type_layouts();
    return {std::move(mb.mod), std::move(ep)};
}

/* Kernel 2: fillBuffer (32-bit pattern fill, 64 threads/WG)
 *   buffer(0): dst u32[], buffer(1): NmBlitCopyU32Params (dst_word_offset, word_count, fill_value) */
inline BuiltAirShader build_cs_blit_fill_u32() {
    ModBuilder mb;
    const uint32_t tv = mb.t_void();
    const uint32_t ti32 = mb.t_int(32);
    const uint32_t ti1 = mb.t_int(1);
    const uint32_t tp_dev_i32 = mb.t_ptr(ti32, 1);
    const uint32_t tfn = mb.t_fn(tv, {tp_dev_i32, tp_dev_i32, ti32});

    const uint32_t c1 = mb.add_const_int(ti32, 1);
    const uint32_t c2 = mb.add_const_int(ti32, 2);
    const uint32_t c3 = mb.add_const_int(ti32, 3);

    const uint32_t fidx = mb.add_func("nm_blit_fill_u32", tfn, false);
    mb.begin_func_body(fidx, 3);
    const uint32_t a_dst = mb.mod.functions[fidx].arg_value_ids[0];
    const uint32_t a_prm = mb.mod.functions[fidx].arg_value_ids[1];
    const uint32_t a_tid = mb.mod.functions[fidx].arg_value_ids[2];

    auto load_prm = [&](uint32_t bb, uint32_t ci) -> uint32_t {
        AirInst g; g.kind = InstKind::Gep; g.type_id = tp_dev_i32; g.aux_type_id = ti32; g.operands = {a_prm, ci};
        uint32_t p = mb.emit(fidx, bb, std::move(g), true);
        AirInst l; l.kind = InstKind::Load; l.type_id = ti32; l.operands = {p};
        return mb.emit(fidx, bb, std::move(l), true);
    };

    const uint32_t v_cnt = load_prm(0, c2);
    { AirInst i; i.kind = InstKind::Cmp; i.type_id = ti1; i.opcode = 36; i.operands = {a_tid, v_cnt};
      uint32_t v_in = mb.emit(fidx, 0, std::move(i), true);
      AirInst br; br.kind = InstKind::Br; br.type_id = tv; br.br_is_cond = true;
      br.br_cond_val = v_in; br.br_true_bb = 1; br.br_false_bb = 2;
      mb.emit(fidx, 0, std::move(br), false); }

    const uint32_t v_do = load_prm(1, c1);
    const uint32_t v_fv = load_prm(1, c3);
    { AirInst i; i.kind = InstKind::BinOp; i.type_id = ti32; i.opcode = 0; i.operands = {v_do, a_tid};
      uint32_t idx_d = mb.emit(fidx, 1, std::move(i), true);
      AirInst g; g.kind = InstKind::Gep; g.type_id = tp_dev_i32; g.aux_type_id = ti32; g.operands = {a_dst, idx_d};
      uint32_t pd = mb.emit(fidx, 1, std::move(g), true);
      AirInst s; s.kind = InstKind::Store; s.type_id = tv; s.operands = {pd, v_fv};
      mb.emit(fidx, 1, std::move(s), false); }
    { AirInst br; br.kind = InstKind::Br; br.type_id = tv; br.br_is_cond = false; br.br_true_bb = 2;
      mb.emit(fidx, 1, std::move(br), false); }
    { AirInst ret; ret.kind = InstKind::Ret; ret.type_id = tv; mb.emit(fidx, 2, std::move(ret), false); }

    AirEntryPointMeta ep;
    ep.stage = AirStage::Compute;
    ep.func_val_id = mb.mod.functions[fidx].value_id;
    ep.func_name = "nm_blit_fill_u32";
    ep.reqd_workgroup_size[0] = 64;
    ep.reqd_workgroup_size[1] = 1;
    ep.reqd_workgroup_size[2] = 1;
    ep.inputs = {
        make_buf_arg(0, 0, 1, 2, 0, 4),
        make_buf_arg(1, 1, 1, 1, 16, 4),
        make_sys_arg(2, AirArgKind::ThreadPosInGrid),
    };
    mb.mod.entries.push_back(ep);
    mb.mod.precompute_type_layouts();
    return {std::move(mb.mod), std::move(ep)};
}

/* Kernel 3: 2D Linear Region Copy (Buffer<->Texture, Texture<->Texture, and Single-Plane Depth32F / Stencil8 Blit!)
 *   elem_bits == 32 -> 4B/texel (RGBA8/BGRA8/R32F/Depth32Float single-plane!)
 *   elem_bits == 8  -> 1B/texel (R8Unorm/Stencil8 single-plane!)
 *   buffer(0): src[], buffer(1): dst[], buffer(2): NmBlit2DLinearParams (u32[8]), tid: uint2 */
inline BuiltAirShader build_cs_blit_2d_linear(uint32_t elem_bits) {
    ModBuilder mb;
    const uint32_t tv = mb.t_void();
    const uint32_t ti32 = mb.t_int(32);
    const uint32_t te = mb.t_int(elem_bits);
    const uint32_t ti1 = mb.t_int(1);
    const uint32_t tv2_i32 = mb.t_vec(ti32, 2);
    const uint32_t tp_dev_e = mb.t_ptr(te, 1);
    const uint32_t tp_dev_i32 = mb.t_ptr(ti32, 1);
    const uint32_t tfn = mb.t_fn(tv, {tp_dev_e, tp_dev_e, tp_dev_i32, tv2_i32});

    const uint32_t c0 = mb.add_const_int(ti32, 0);
    const uint32_t c1 = mb.add_const_int(ti32, 1);
    const uint32_t c2 = mb.add_const_int(ti32, 2);
    const uint32_t c3 = mb.add_const_int(ti32, 3);
    const uint32_t c4 = mb.add_const_int(ti32, 4);
    const uint32_t c5 = mb.add_const_int(ti32, 5);

    const std::string kname = (elem_bits == 8u) ? "nm_blit_2d_linear_u8_stencil"
                                                : "nm_blit_2d_linear_u32_color_depth";
    const uint32_t fidx = mb.add_func(kname, tfn, false);
    mb.begin_func_body(fidx, 3);
    const uint32_t a_src = mb.mod.functions[fidx].arg_value_ids[0];
    const uint32_t a_dst = mb.mod.functions[fidx].arg_value_ids[1];
    const uint32_t a_prm = mb.mod.functions[fidx].arg_value_ids[2];
    const uint32_t a_tid = mb.mod.functions[fidx].arg_value_ids[3];

    auto load_prm = [&](uint32_t bb, uint32_t ci) -> uint32_t {
        AirInst g; g.kind = InstKind::Gep; g.type_id = tp_dev_i32; g.aux_type_id = ti32; g.operands = {a_prm, ci};
        uint32_t p = mb.emit(fidx, bb, std::move(g), true);
        AirInst l; l.kind = InstKind::Load; l.type_id = ti32; l.operands = {p};
        return mb.emit(fidx, bb, std::move(l), true);
    };

    /* bb0: extract tx, ty; check tx < width && ty < height */
    uint32_t tx = 0, ty = 0;
    { AirInst ex; ex.kind = InstKind::ExtractElement; ex.type_id = ti32; ex.operands = {a_tid, c0};
      tx = mb.emit(fidx, 0, std::move(ex), true);
      AirInst ey; ey.kind = InstKind::ExtractElement; ey.type_id = ti32; ey.operands = {a_tid, c1};
      ty = mb.emit(fidx, 0, std::move(ey), true); }
    const uint32_t v_w = load_prm(0, c0);
    const uint32_t v_h = load_prm(0, c1);
    { AirInst cx; cx.kind = InstKind::Cmp; cx.type_id = ti1; cx.opcode = 36; cx.operands = {tx, v_w};
      uint32_t ok_x = mb.emit(fidx, 0, std::move(cx), true);
      AirInst cy; cy.kind = InstKind::Cmp; cy.type_id = ti1; cy.opcode = 36; cy.operands = {ty, v_h};
      uint32_t ok_y = mb.emit(fidx, 0, std::move(cy), true);
      AirInst ok_xy; ok_xy.kind = InstKind::BinOp; ok_xy.type_id = ti1; ok_xy.opcode = 10; /* And */ ok_xy.operands = {ok_x, ok_y};
      uint32_t v_ok = mb.emit(fidx, 0, std::move(ok_xy), true);
      AirInst br; br.kind = InstKind::Br; br.type_id = tv; br.br_is_cond = true;
      br.br_cond_val = v_ok; br.br_true_bb = 1; br.br_false_bb = 2;
      mb.emit(fidx, 0, std::move(br), false); }

    /* bb1: src_idx = src_origin + ty * src_stride + tx; dst_idx = dst_origin + ty * dst_stride + tx */
    const uint32_t v_ss = load_prm(1, c2);
    const uint32_t v_ds = load_prm(1, c3);
    const uint32_t v_so = load_prm(1, c4);
    const uint32_t v_do = load_prm(1, c5);

    auto calc_idx = [&](uint32_t stride, uint32_t orig) -> uint32_t {
        AirInst m; m.kind = InstKind::BinOp; m.type_id = ti32; m.opcode = 2; m.operands = {ty, stride};
        uint32_t row = mb.emit(fidx, 1, std::move(m), true);
        AirInst a1; a1.kind = InstKind::BinOp; a1.type_id = ti32; a1.opcode = 0; a1.operands = {orig, row};
        uint32_t t = mb.emit(fidx, 1, std::move(a1), true);
        AirInst a2; a2.kind = InstKind::BinOp; a2.type_id = ti32; a2.opcode = 0; a2.operands = {t, tx};
        return mb.emit(fidx, 1, std::move(a2), true);
    };
    const uint32_t s_idx = calc_idx(v_ss, v_so);
    const uint32_t d_idx = calc_idx(v_ds, v_do);

    uint32_t val = 0;
    { AirInst gs; gs.kind = InstKind::Gep; gs.type_id = tp_dev_e; gs.aux_type_id = te; gs.operands = {a_src, s_idx};
      uint32_t ps = mb.emit(fidx, 1, std::move(gs), true);
      AirInst ls; ls.kind = InstKind::Load; ls.type_id = te; ls.operands = {ps};
      val = mb.emit(fidx, 1, std::move(ls), true); }
    { AirInst gd; gd.kind = InstKind::Gep; gd.type_id = tp_dev_e; gd.aux_type_id = te; gd.operands = {a_dst, d_idx};
      uint32_t pd = mb.emit(fidx, 1, std::move(gd), true);
      AirInst st; st.kind = InstKind::Store; st.type_id = tv; st.operands = {pd, val};
      mb.emit(fidx, 1, std::move(st), false); }
    { AirInst br; br.kind = InstKind::Br; br.type_id = tv; br.br_is_cond = false; br.br_true_bb = 2;
      mb.emit(fidx, 1, std::move(br), false); }
    { AirInst ret; ret.kind = InstKind::Ret; ret.type_id = tv; mb.emit(fidx, 2, std::move(ret), false); }

    const uint32_t elem_bytes = elem_bits / 8u;
    AirEntryPointMeta ep;
    ep.stage = AirStage::Compute;
    ep.func_val_id = mb.mod.functions[fidx].value_id;
    ep.func_name = kname;
    ep.reqd_workgroup_size[0] = 8;
    ep.reqd_workgroup_size[1] = 8;
    ep.reqd_workgroup_size[2] = 1;
    ep.inputs = {
        make_buf_arg(0, 0, 1, 1, 0, elem_bytes),
        make_buf_arg(1, 1, 1, 2, 0, elem_bytes),
        make_buf_arg(2, 2, 1, 1, 32, 4),
        make_sys_arg(3, AirArgKind::ThreadPosInGrid),
    };
    mb.mod.entries.push_back(ep);
    mb.mod.precompute_type_layouts();
    return {std::move(mb.mod), std::move(ep)};
}

/* Phase 6: Uniform params block for 2D 2x2 box-filter GPU mipmap generation (buffer(2)) */
struct NmBlitMip2DParams {
    uint32_t dst_width;
    uint32_t dst_height;
    uint32_t src_width;
    uint32_t src_height;
    uint32_t src_stride_elems; /* row stride in elements (u32 for u8x4/32b, u8 for u8) */
    uint32_t dst_stride_elems;
    uint32_t src_base_elem;    /* starting element offset for src mip/slice */
    uint32_t dst_base_elem;    /* starting element offset for dst mip/slice */
};

/* Kernel 4: GPU 2x2 Box-Filter Mipmap Generator for 4-byte 4-channel formats (RGBA8 / BGRA8 / sRGB)
 *   SWAR 4x8-bit overflow-free average: exact (p00+p01+p10+p11+2)>>2 per channel, NPOT edge-clamped!
 *   buffer(0): src u32[], buffer(1): dst u32[], buffer(2): NmBlitMip2DParams (u32[8]), tid: uint2 (8x8 WG) */
inline BuiltAirShader build_cs_mipmap_box2d_u8x4() {
    ModBuilder mb;
    const uint32_t tv = mb.t_void();
    const uint32_t ti32 = mb.t_int(32);
    const uint32_t ti1 = mb.t_int(1);
    const uint32_t tv2_i32 = mb.t_vec(ti32, 2);
    const uint32_t tp_dev_i32 = mb.t_ptr(ti32, 1);
    const uint32_t tfn = mb.t_fn(tv, {tp_dev_i32, tp_dev_i32, tp_dev_i32, tv2_i32});

    const uint32_t c0 = mb.add_const_int(ti32, 0);
    const uint32_t c1 = mb.add_const_int(ti32, 1);
    const uint32_t c2 = mb.add_const_int(ti32, 2);
    const uint32_t c3 = mb.add_const_int(ti32, 3);
    const uint32_t c4 = mb.add_const_int(ti32, 4);
    const uint32_t c5 = mb.add_const_int(ti32, 5);
    const uint32_t c6 = mb.add_const_int(ti32, 6);
    const uint32_t c7 = mb.add_const_int(ti32, 7);
    const uint32_t c8 = mb.add_const_int(ti32, 8);
    const uint32_t c16 = mb.add_const_int(ti32, 16);
    const uint32_t c24 = mb.add_const_int(ti32, 24);
    const uint32_t cff = mb.add_const_int(ti32, 0xFF);

    const uint32_t fidx = mb.add_func("nm_mipmap_box2d_u8x4", tfn, false);
    mb.begin_func_body(fidx, 3);
    const uint32_t a_src = mb.mod.functions[fidx].arg_value_ids[0];
    const uint32_t a_dst = mb.mod.functions[fidx].arg_value_ids[1];
    const uint32_t a_prm = mb.mod.functions[fidx].arg_value_ids[2];
    const uint32_t a_tid = mb.mod.functions[fidx].arg_value_ids[3];

    auto bin = [&](uint32_t bb, uint32_t op, uint32_t lhs, uint32_t rhs, uint32_t ty = 0u) -> uint32_t {
        AirInst i; i.kind = InstKind::BinOp; i.type_id = ty ? ty : ti32; i.opcode = op; i.operands = {lhs, rhs};
        return mb.emit(fidx, bb, std::move(i), true);
    };
    auto load_prm = [&](uint32_t bb, uint32_t ci) -> uint32_t {
        AirInst g; g.kind = InstKind::Gep; g.type_id = tp_dev_i32; g.aux_type_id = ti32; g.operands = {a_prm, ci};
        uint32_t p = mb.emit(fidx, bb, std::move(g), true);
        AirInst l; l.kind = InstKind::Load; l.type_id = ti32; l.operands = {p};
        return mb.emit(fidx, bb, std::move(l), true);
    };

    /* bb0: bounds check tx < dst_width && ty < dst_height */
    constexpr uint32_t kOpAdd = 0u, kOpSub = 1u, kOpMul = 2u, kOpShl = 7u, kOpLShr = 8u, kOpAnd = 10u, kOpOr = 11u;
    uint32_t tx = 0, ty = 0;
    { AirInst ex; ex.kind = InstKind::ExtractElement; ex.type_id = ti32; ex.operands = {a_tid, c0};
      tx = mb.emit(fidx, 0, std::move(ex), true);
      AirInst ey; ey.kind = InstKind::ExtractElement; ey.type_id = ti32; ey.operands = {a_tid, c1};
      ty = mb.emit(fidx, 0, std::move(ey), true); }
    const uint32_t dw = load_prm(0, c0);
    const uint32_t dh = load_prm(0, c1);
    { AirInst cx; cx.kind = InstKind::Cmp; cx.type_id = ti1; cx.opcode = 36; cx.operands = {tx, dw};
      uint32_t ok_x = mb.emit(fidx, 0, std::move(cx), true);
      AirInst cy; cy.kind = InstKind::Cmp; cy.type_id = ti1; cy.opcode = 36; cy.operands = {ty, dh};
      uint32_t ok_y = mb.emit(fidx, 0, std::move(cy), true);
      uint32_t ok = bin(0, kOpAnd, ok_x, ok_y, ti1);
      AirInst br; br.kind = InstKind::Br; br.type_id = tv; br.br_is_cond = true;
      br.br_cond_val = ok; br.br_true_bb = 1; br.br_false_bb = 2;
      mb.emit(fidx, 0, std::move(br), false); }

    /* bb1: load 2x2 neighborhood with NPOT edge clamping */
    const uint32_t sw = load_prm(1, c2);
    const uint32_t sh = load_prm(1, c3);
    const uint32_t s_str = load_prm(1, c4);
    const uint32_t d_str = load_prm(1, c5);
    const uint32_t s_base = load_prm(1, c6);
    const uint32_t d_base = load_prm(1, c7);

    const uint32_t sw_m1 = bin(1, kOpSub, sw, c1);
    const uint32_t sh_m1 = bin(1, kOpSub, sh, c1);
    const uint32_t sx0 = bin(1, kOpShl, tx, c1);
    const uint32_t sy0 = bin(1, kOpShl, ty, c1);
    const uint32_t sx1_raw = bin(1, kOpAdd, sx0, c1);
    const uint32_t sy1_raw = bin(1, kOpAdd, sy0, c1);
    uint32_t sx1 = 0, sy1 = 0;
    { AirInst cx; cx.kind = InstKind::Cmp; cx.type_id = ti1; cx.opcode = 36; cx.operands = {sx1_raw, sw_m1};
      uint32_t lt = mb.emit(fidx, 1, std::move(cx), true);
      AirInst sel; sel.kind = InstKind::Select; sel.type_id = ti32; sel.operands = {lt, sx1_raw, sw_m1};
      sx1 = mb.emit(fidx, 1, std::move(sel), true); }
    { AirInst cy; cy.kind = InstKind::Cmp; cy.type_id = ti1; cy.opcode = 36; cy.operands = {sy1_raw, sh_m1};
      uint32_t lt = mb.emit(fidx, 1, std::move(cy), true);
      AirInst sel; sel.kind = InstKind::Select; sel.type_id = ti32; sel.operands = {lt, sy1_raw, sh_m1};
      sy1 = mb.emit(fidx, 1, std::move(sel), true); }

    const uint32_t row0 = bin(1, kOpAdd, s_base, bin(1, kOpMul, sy0, s_str));
    const uint32_t row1 = bin(1, kOpAdd, s_base, bin(1, kOpMul, sy1, s_str));
    auto load_px = [&](uint32_t row, uint32_t x) -> uint32_t {
        uint32_t idx = bin(1, kOpAdd, row, x);
        AirInst g; g.kind = InstKind::Gep; g.type_id = tp_dev_i32; g.aux_type_id = ti32; g.operands = {a_src, idx};
        uint32_t p = mb.emit(fidx, 1, std::move(g), true);
        AirInst l; l.kind = InstKind::Load; l.type_id = ti32; l.operands = {p};
        return mb.emit(fidx, 1, std::move(l), true);
    };
    const uint32_t p00 = load_px(row0, sx0);
    const uint32_t p01 = load_px(row0, sx1);
    const uint32_t p10 = load_px(row1, sx0);
    const uint32_t p11 = load_px(row1, sx1);

    auto avg_chan = [&](uint32_t sh_c) -> uint32_t {
        uint32_t a0 = (sh_c == c0) ? bin(1, kOpAnd, p00, cff) : bin(1, kOpAnd, bin(1, kOpLShr, p00, sh_c), cff);
        uint32_t a1 = (sh_c == c0) ? bin(1, kOpAnd, p01, cff) : bin(1, kOpAnd, bin(1, kOpLShr, p01, sh_c), cff);
        uint32_t a2 = (sh_c == c0) ? bin(1, kOpAnd, p10, cff) : bin(1, kOpAnd, bin(1, kOpLShr, p10, sh_c), cff);
        uint32_t a3 = (sh_c == c0) ? bin(1, kOpAnd, p11, cff) : bin(1, kOpAnd, bin(1, kOpLShr, p11, sh_c), cff);
        uint32_t sum = bin(1, kOpAdd, bin(1, kOpAdd, a0, a1), bin(1, kOpAdd, a2, a3));
        uint32_t avg = bin(1, kOpLShr, bin(1, kOpAdd, sum, c2), c2); /* (sum + 2) >> 2 */
        return (sh_c == c0) ? avg : bin(1, kOpShl, avg, sh_c);
    };
    const uint32_t ch0 = avg_chan(c0);
    const uint32_t ch1 = avg_chan(c8);
    const uint32_t ch2 = avg_chan(c16);
    const uint32_t ch3 = avg_chan(c24);
    const uint32_t packed = bin(1, kOpOr, bin(1, kOpOr, ch0, ch1), bin(1, kOpOr, ch2, ch3));

    const uint32_t d_idx = bin(1, kOpAdd, bin(1, kOpAdd, d_base, bin(1, kOpMul, ty, d_str)), tx);
    { AirInst g; g.kind = InstKind::Gep; g.type_id = tp_dev_i32; g.aux_type_id = ti32; g.operands = {a_dst, d_idx};
      uint32_t pd = mb.emit(fidx, 1, std::move(g), true);
      AirInst st; st.kind = InstKind::Store; st.type_id = tv; st.operands = {pd, packed};
      mb.emit(fidx, 1, std::move(st), false); }
    { AirInst br; br.kind = InstKind::Br; br.type_id = tv; br.br_is_cond = false; br.br_true_bb = 2;
      mb.emit(fidx, 1, std::move(br), false); }
    { AirInst ret; ret.kind = InstKind::Ret; ret.type_id = tv; mb.emit(fidx, 2, std::move(ret), false); }

    AirEntryPointMeta ep;
    ep.stage = AirStage::Compute;
    ep.func_val_id = mb.mod.functions[fidx].value_id;
    ep.func_name = "nm_mipmap_box2d_u8x4";
    ep.reqd_workgroup_size[0] = 8;
    ep.reqd_workgroup_size[1] = 8;
    ep.reqd_workgroup_size[2] = 1;
    ep.inputs = {
        make_buf_arg(0, 0, 1, 1, 0, 4),
        make_buf_arg(1, 1, 1, 2, 0, 4),
        make_buf_arg(2, 2, 1, 1, 32, 4),
        make_sys_arg(3, AirArgKind::ThreadPosInGrid),
    };
    mb.mod.entries.push_back(ep);
    mb.mod.precompute_type_layouts();
    return {std::move(mb.mod), std::move(ep)};
}

/* Kernel 5: GPU 2x2 Box-Filter Mipmap Generator for 1-byte formats (R8Unorm / A8Unorm) */
inline BuiltAirShader build_cs_mipmap_box2d_u8() {
    ModBuilder mb;
    const uint32_t tv = mb.t_void();
    const uint32_t ti32 = mb.t_int(32);
    const uint32_t ti8 = mb.t_int(8);
    const uint32_t ti1 = mb.t_int(1);
    const uint32_t tv2_i32 = mb.t_vec(ti32, 2);
    const uint32_t tp_dev_i8 = mb.t_ptr(ti8, 1);
    const uint32_t tp_dev_i32 = mb.t_ptr(ti32, 1);
    const uint32_t tfn = mb.t_fn(tv, {tp_dev_i8, tp_dev_i8, tp_dev_i32, tv2_i32});

    const uint32_t c0 = mb.add_const_int(ti32, 0);
    const uint32_t c1 = mb.add_const_int(ti32, 1);
    const uint32_t c2 = mb.add_const_int(ti32, 2);
    const uint32_t c3 = mb.add_const_int(ti32, 3);
    const uint32_t c4 = mb.add_const_int(ti32, 4);
    const uint32_t c5 = mb.add_const_int(ti32, 5);
    const uint32_t c6 = mb.add_const_int(ti32, 6);
    const uint32_t c7 = mb.add_const_int(ti32, 7);

    const uint32_t fidx = mb.add_func("nm_mipmap_box2d_u8", tfn, false);
    mb.begin_func_body(fidx, 3);
    const uint32_t a_src = mb.mod.functions[fidx].arg_value_ids[0];
    const uint32_t a_dst = mb.mod.functions[fidx].arg_value_ids[1];
    const uint32_t a_prm = mb.mod.functions[fidx].arg_value_ids[2];
    const uint32_t a_tid = mb.mod.functions[fidx].arg_value_ids[3];

    auto bin = [&](uint32_t bb, uint32_t op, uint32_t lhs, uint32_t rhs, uint32_t ty = 0u) -> uint32_t {
        AirInst i; i.kind = InstKind::BinOp; i.type_id = ty ? ty : ti32; i.opcode = op; i.operands = {lhs, rhs};
        return mb.emit(fidx, bb, std::move(i), true);
    };
    auto load_prm = [&](uint32_t bb, uint32_t ci) -> uint32_t {
        AirInst g; g.kind = InstKind::Gep; g.type_id = tp_dev_i32; g.aux_type_id = ti32; g.operands = {a_prm, ci};
        uint32_t p = mb.emit(fidx, bb, std::move(g), true);
        AirInst l; l.kind = InstKind::Load; l.type_id = ti32; l.operands = {p};
        return mb.emit(fidx, bb, std::move(l), true);
    };

    constexpr uint32_t kOpAdd = 0u, kOpSub = 1u, kOpMul = 2u, kOpShl = 7u, kOpLShr = 8u, kOpAnd = 10u;
    uint32_t tx = 0, ty = 0;
    { AirInst ex; ex.kind = InstKind::ExtractElement; ex.type_id = ti32; ex.operands = {a_tid, c0};
      tx = mb.emit(fidx, 0, std::move(ex), true);
      AirInst ey; ey.kind = InstKind::ExtractElement; ey.type_id = ti32; ey.operands = {a_tid, c1};
      ty = mb.emit(fidx, 0, std::move(ey), true); }
    const uint32_t dw = load_prm(0, c0);
    const uint32_t dh = load_prm(0, c1);
    { AirInst cx; cx.kind = InstKind::Cmp; cx.type_id = ti1; cx.opcode = 36; cx.operands = {tx, dw};
      uint32_t ok_x = mb.emit(fidx, 0, std::move(cx), true);
      AirInst cy; cy.kind = InstKind::Cmp; cy.type_id = ti1; cy.opcode = 36; cy.operands = {ty, dh};
      uint32_t ok_y = mb.emit(fidx, 0, std::move(cy), true);
      uint32_t ok = bin(0, kOpAnd, ok_x, ok_y, ti1);
      AirInst br; br.kind = InstKind::Br; br.type_id = tv; br.br_is_cond = true;
      br.br_cond_val = ok; br.br_true_bb = 1; br.br_false_bb = 2;
      mb.emit(fidx, 0, std::move(br), false); }

    const uint32_t sw = load_prm(1, c2);
    const uint32_t sh = load_prm(1, c3);
    const uint32_t s_str = load_prm(1, c4);
    const uint32_t d_str = load_prm(1, c5);
    const uint32_t s_base = load_prm(1, c6);
    const uint32_t d_base = load_prm(1, c7);

    const uint32_t sw_m1 = bin(1, kOpSub, sw, c1);
    const uint32_t sh_m1 = bin(1, kOpSub, sh, c1);
    const uint32_t sx0 = bin(1, kOpShl, tx, c1);
    const uint32_t sy0 = bin(1, kOpShl, ty, c1);
    const uint32_t sx1_raw = bin(1, kOpAdd, sx0, c1);
    const uint32_t sy1_raw = bin(1, kOpAdd, sy0, c1);
    uint32_t sx1 = 0, sy1 = 0;
    { AirInst cx; cx.kind = InstKind::Cmp; cx.type_id = ti1; cx.opcode = 36; cx.operands = {sx1_raw, sw_m1};
      uint32_t lt = mb.emit(fidx, 1, std::move(cx), true);
      AirInst sel; sel.kind = InstKind::Select; sel.type_id = ti32; sel.operands = {lt, sx1_raw, sw_m1};
      sx1 = mb.emit(fidx, 1, std::move(sel), true); }
    { AirInst cy; cy.kind = InstKind::Cmp; cy.type_id = ti1; cy.opcode = 36; cy.operands = {sy1_raw, sh_m1};
      uint32_t lt = mb.emit(fidx, 1, std::move(cy), true);
      AirInst sel; sel.kind = InstKind::Select; sel.type_id = ti32; sel.operands = {lt, sy1_raw, sh_m1};
      sy1 = mb.emit(fidx, 1, std::move(sel), true); }

    const uint32_t row0 = bin(1, kOpAdd, s_base, bin(1, kOpMul, sy0, s_str));
    const uint32_t row1 = bin(1, kOpAdd, s_base, bin(1, kOpMul, sy1, s_str));
    auto load_px_zext = [&](uint32_t row, uint32_t x) -> uint32_t {
        uint32_t idx = bin(1, kOpAdd, row, x);
        AirInst g; g.kind = InstKind::Gep; g.type_id = tp_dev_i8; g.aux_type_id = ti8; g.operands = {a_src, idx};
        uint32_t p = mb.emit(fidx, 1, std::move(g), true);
        AirInst l; l.kind = InstKind::Load; l.type_id = ti8; l.operands = {p};
        uint32_t v8 = mb.emit(fidx, 1, std::move(l), true);
        AirInst z; z.kind = InstKind::Cast; z.type_id = ti32; z.opcode = 1; /* ZExt */ z.operands = {v8};
        return mb.emit(fidx, 1, std::move(z), true);
    };
    const uint32_t a0 = load_px_zext(row0, sx0);
    const uint32_t a1 = load_px_zext(row0, sx1);
    const uint32_t a2 = load_px_zext(row1, sx0);
    const uint32_t a3 = load_px_zext(row1, sx1);
    const uint32_t sum = bin(1, kOpAdd, bin(1, kOpAdd, a0, a1), bin(1, kOpAdd, a2, a3));
    const uint32_t avg32 = bin(1, kOpLShr, bin(1, kOpAdd, sum, c2), c2);
    uint32_t avg8 = 0;
    { AirInst tr; tr.kind = InstKind::Cast; tr.type_id = ti8; tr.opcode = 0; /* Trunc */ tr.operands = {avg32};
      avg8 = mb.emit(fidx, 1, std::move(tr), true); }

    const uint32_t d_idx = bin(1, kOpAdd, bin(1, kOpAdd, d_base, bin(1, kOpMul, ty, d_str)), tx);
    { AirInst g; g.kind = InstKind::Gep; g.type_id = tp_dev_i8; g.aux_type_id = ti8; g.operands = {a_dst, d_idx};
      uint32_t pd = mb.emit(fidx, 1, std::move(g), true);
      AirInst st; st.kind = InstKind::Store; st.type_id = tv; st.operands = {pd, avg8};
      mb.emit(fidx, 1, std::move(st), false); }
    { AirInst br; br.kind = InstKind::Br; br.type_id = tv; br.br_is_cond = false; br.br_true_bb = 2;
      mb.emit(fidx, 1, std::move(br), false); }
    { AirInst ret; ret.kind = InstKind::Ret; ret.type_id = tv; mb.emit(fidx, 2, std::move(ret), false); }

    AirEntryPointMeta ep;
    ep.stage = AirStage::Compute;
    ep.func_val_id = mb.mod.functions[fidx].value_id;
    ep.func_name = "nm_mipmap_box2d_u8";
    ep.reqd_workgroup_size[0] = 8;
    ep.reqd_workgroup_size[1] = 8;
    ep.reqd_workgroup_size[2] = 1;
    ep.inputs = {
        make_buf_arg(0, 0, 1, 1, 0, 1),
        make_buf_arg(1, 1, 1, 2, 0, 1),
        make_buf_arg(2, 2, 1, 1, 32, 4),
        make_sys_arg(3, AirArgKind::ThreadPosInGrid),
    };
    mb.mod.entries.push_back(ep);
    mb.mod.precompute_type_layouts();
    return {std::move(mb.mod), std::move(ep)};
}

/* Uniform params block for format-aware 2D texture-sampled mipmap downsample (buffer(0)) */
struct NmBlitMipDownsampleParams {
    uint32_t dst_w;
    uint32_t dst_h;
    float inv_dst_w;
    float inv_dst_h;
};

/* Kernel 6 (M5 #47): Format-aware Valhall v13 4-tap bilinear 2D Mipmap Downsample Kernel.
 * Samples src level via Valhall TEX unit (native sRGB->linear, BGRA swizzle, FP16/FP32/UNORM/SNORM/10b/11b10f,
 * bilinear filtering) at 4 sub-texel offsets ((dx+0.25)/dw, (dx+0.75)/dw) x ((dy+0.25)/dh, (dy+0.75)/dh),
 * averages the 4 samples, and stores into dst level via Valhall LEA_TEX+ST_CVT (native linear->sRGB,
 * BGRA component order, FP16/FP32/UNORM/SNORM/10b/11b10f conversion).
 * Handles even POT dims (exact 2x2 box) AND odd NPOT dims (symmetric 3-texel coverage) in one kernel!
 *   texture(0): src 2D view (single level lvl-1, single slice sl)
 *   texture(1): dst 2D storage view (single level lvl, single slice sl)
 *   sampler(0): linear, clamp_to_edge, normalized_coords, mip_filter=none, lod=[0,0]
 *   buffer(0):  constant NmBlitMipDownsampleParams (16 B) */
inline BuiltAirShader build_cs_mipmap_downsample_2d() {
    ModBuilder mb;
    const uint32_t tv = mb.t_void();
    const uint32_t ti1 = mb.t_int(1);
    const uint32_t ti8 = mb.t_int(8);
    const uint32_t ti32 = mb.t_int(32);
    const uint32_t tf32 = mb.t_float();
    const uint32_t tv2_i32 = mb.t_vec(ti32, 2);
    const uint32_t tv2_f32 = mb.t_vec(tf32, 2);
    const uint32_t tv4_f32 = mb.t_vec(tf32, 4);
    const uint32_t t_tex = mb.t_ptr(mb.t_opaque("struct._texture_2d_t"), 1);
    const uint32_t t_smp = mb.t_ptr(mb.t_opaque("struct._sampler_t"), 2);
    const uint32_t t_sres = mb.t_struct({tv4_f32, ti8}, "MipTexRes");
    const uint32_t t_prm = mb.t_struct({ti32, ti32, tf32, tf32}, "MipDownsamplePrm");
    const uint32_t tp_prm = mb.t_ptr(t_prm, 2);
    const uint32_t tp_prm_i32 = mb.t_ptr(ti32, 2);
    const uint32_t tp_prm_f32 = mb.t_ptr(tf32, 2);

    const uint32_t tfn = mb.t_fn(tv, {t_tex, t_tex, t_smp, tp_prm, tv2_i32});
    const uint32_t fidx = mb.add_func("nm_mipmap_downsample_2d", tfn, false);
    const uint32_t samp_fn = mb.add_func(
        "air.sample_texture_2d.v4f32",
        mb.t_fn(t_sres, {t_tex, t_smp, tv2_f32, ti1, tv2_i32, ti1, tf32, tf32, ti32}), true);
    const uint32_t write_fn = mb.add_func(
        "air.write_texture_2d.v4f32",
        mb.t_fn(tv, {t_tex, tv2_i32, tv4_f32, ti32}), true);

    const uint32_t c_false = mb.add_const_int(ti1, 0);
    const uint32_t c_true = mb.add_const_int(ti1, 1);
    const uint32_t c0 = mb.add_const_int(ti32, 0);
    const uint32_t c1 = mb.add_const_int(ti32, 1);
    const uint32_t c2 = mb.add_const_int(ti32, 2);
    const uint32_t c3 = mb.add_const_int(ti32, 3);
    const uint32_t cf_0 = mb.add_const_float(tf32, 0.0f);
    const uint32_t cf_q = mb.add_const_float(tf32, 0.25f);
    const uint32_t cf_3q = mb.add_const_float(tf32, 0.75f);
    const uint32_t c_zero_v2i = mb.add_const_null(tv2_i32);
    const uint32_t u_v2f = mb.add_const_undef(tv2_f32);
    const uint32_t u_v4f = mb.add_const_undef(tv4_f32);

    mb.begin_func_body(fidx, 3);
    const uint32_t a_src = mb.mod.functions[fidx].arg_value_ids[0];
    const uint32_t a_dst = mb.mod.functions[fidx].arg_value_ids[1];
    const uint32_t a_smp = mb.mod.functions[fidx].arg_value_ids[2];
    const uint32_t a_prm = mb.mod.functions[fidx].arg_value_ids[3];
    const uint32_t a_gid = mb.mod.functions[fidx].arg_value_ids[4];

    auto load_prm_u32 = [&](uint32_t bb, uint32_t field_ci) -> uint32_t {
        AirInst g{}; g.kind = InstKind::Gep; g.type_id = tp_prm_i32; g.aux_type_id = t_prm;
        g.operands = {a_prm, c0, field_ci};
        uint32_t p = mb.emit(fidx, bb, std::move(g), true);
        AirInst l{}; l.kind = InstKind::Load; l.type_id = ti32; l.alignment = 4; l.operands = {p};
        return mb.emit(fidx, bb, std::move(l), true);
    };
    auto load_prm_f32 = [&](uint32_t bb, uint32_t field_ci) -> uint32_t {
        AirInst g{}; g.kind = InstKind::Gep; g.type_id = tp_prm_f32; g.aux_type_id = t_prm;
        g.operands = {a_prm, c0, field_ci};
        uint32_t p = mb.emit(fidx, bb, std::move(g), true);
        AirInst l{}; l.kind = InstKind::Load; l.type_id = tf32; l.alignment = 4; l.operands = {p};
        return mb.emit(fidx, bb, std::move(l), true);
    };

    /* bb0: bounds check (dx < dst_w && dy < dst_h) */
    uint32_t dx = 0u, dy = 0u;
    { AirInst ex{}; ex.kind = InstKind::ExtractElement; ex.type_id = ti32; ex.operands = {a_gid, c0};
      dx = mb.emit(fidx, 0, std::move(ex), true);
      AirInst ey{}; ey.kind = InstKind::ExtractElement; ey.type_id = ti32; ey.operands = {a_gid, c1};
      dy = mb.emit(fidx, 0, std::move(ey), true); }
    const uint32_t dw = load_prm_u32(0, c0);
    const uint32_t dh = load_prm_u32(0, c1);
    { AirInst cx{}; cx.kind = InstKind::Cmp; cx.type_id = ti1; cx.opcode = 36; cx.operands = {dx, dw};
      uint32_t ok_x = mb.emit(fidx, 0, std::move(cx), true);
      AirInst cy{}; cy.kind = InstKind::Cmp; cy.type_id = ti1; cy.opcode = 36; cy.operands = {dy, dh};
      uint32_t ok_y = mb.emit(fidx, 0, std::move(cy), true);
      AirInst aand{}; aand.kind = InstKind::BinOp; aand.type_id = ti1; aand.opcode = 10u; aand.operands = {ok_x, ok_y};
      uint32_t ok = mb.emit(fidx, 0, std::move(aand), true);
      AirInst br{}; br.kind = InstKind::Br; br.type_id = tv; br.br_is_cond = true;
      br.br_cond_val = ok; br.br_true_bb = 1; br.br_false_bb = 2;
      mb.emit(fidx, 0, std::move(br), false); }

    /* bb1: 4-tap bilinear sample at (dx + {0.25, 0.75}) * inv_dw, (dy + {0.25, 0.75}) * inv_dh */
    const uint32_t inv_dw = load_prm_f32(1, c2);
    const uint32_t inv_dh = load_prm_f32(1, c3);
    auto u32_to_f32 = [&](uint32_t v) -> uint32_t {
        AirInst c{}; c.kind = InstKind::Cast; c.type_id = tf32; c.opcode = 5u; /* UIToFP */ c.operands = {v};
        return mb.emit(fidx, 1, std::move(c), true);
    };
    auto fbin = [&](uint32_t op, uint32_t lhs, uint32_t rhs, uint32_t ty) -> uint32_t {
        AirInst i{}; i.kind = InstKind::BinOp; i.type_id = ty; i.opcode = op; i.operands = {lhs, rhs};
        return mb.emit(fidx, 1, std::move(i), true);
    };
    const uint32_t fdx = u32_to_f32(dx);
    const uint32_t fdy = u32_to_f32(dy);
    const uint32_t u0 = fbin(2u, fbin(0u, fdx, cf_q, tf32), inv_dw, tf32);
    const uint32_t u1 = fbin(2u, fbin(0u, fdx, cf_3q, tf32), inv_dw, tf32);
    const uint32_t v0 = fbin(2u, fbin(0u, fdy, cf_q, tf32), inv_dh, tf32);
    const uint32_t v1 = fbin(2u, fbin(0u, fdy, cf_3q, tf32), inv_dh, tf32);

    auto sample_uv = [&](uint32_t u, uint32_t v) -> uint32_t {
        AirInst i0{}; i0.kind = InstKind::InsertElement; i0.type_id = tv2_f32; i0.operands = {u_v2f, u, c0};
        uint32_t uv0 = mb.emit(fidx, 1, std::move(i0), true);
        AirInst i1{}; i1.kind = InstKind::InsertElement; i1.type_id = tv2_f32; i1.operands = {uv0, v, c1};
        uint32_t uv = mb.emit(fidx, 1, std::move(i1), true);
        AirInst call{}; call.kind = InstKind::Call; call.type_id = t_sres;
        call.callee_val_id = mb.mod.functions[samp_fn].value_id;
        call.operands = {a_src, a_smp, uv, c_false, c_zero_v2i, c_true, cf_0, cf_0, c0};
        uint32_t sr = mb.emit(fidx, 1, std::move(call), true);
        AirInst ex{}; ex.kind = InstKind::ExtractValue; ex.type_id = tv4_f32; ex.operands = {sr}; ex.indices = {0};
        return mb.emit(fidx, 1, std::move(ex), true);
    };

    const uint32_t s00 = sample_uv(u0, v0);
    const uint32_t s10 = sample_uv(u1, v0);
    const uint32_t s01 = sample_uv(u0, v1);
    const uint32_t s11 = sample_uv(u1, v1);
    const uint32_t sum = fbin(0u, fbin(0u, s00, s10, tv4_f32), fbin(0u, s01, s11, tv4_f32), tv4_f32);

    uint32_t v4_q = u_v4f;
    for (uint32_t lane_ci : {c0, c1, c2, c3}) {
        AirInst ins{}; ins.kind = InstKind::InsertElement; ins.type_id = tv4_f32; ins.operands = {v4_q, cf_q, lane_ci};
        v4_q = mb.emit(fidx, 1, std::move(ins), true);
    }
    const uint32_t avg = fbin(2u, sum, v4_q, tv4_f32);

    { AirInst wr{}; wr.kind = InstKind::Call; wr.type_id = tv;
      wr.callee_val_id = mb.mod.functions[write_fn].value_id;
      wr.operands = {a_dst, a_gid, avg, c0};
      mb.emit(fidx, 1, std::move(wr), false); }
    { AirInst br{}; br.kind = InstKind::Br; br.type_id = tv; br.br_is_cond = false; br.br_true_bb = 2;
      mb.emit(fidx, 1, std::move(br), false); }

    /* bb2: ret void */
    { AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv; mb.emit(fidx, 2, std::move(ret), false); }

    AirEntryPointMeta ep;
    ep.stage = AirStage::Compute;
    ep.func_val_id = mb.mod.functions[fidx].value_id;
    ep.func_name = "nm_mipmap_downsample_2d";
    ep.reqd_workgroup_size[0] = 8;
    ep.reqd_workgroup_size[1] = 8;
    ep.reqd_workgroup_size[2] = 1;

    AirArgMeta arg_src{};
    arg_src.arg_index = 0; arg_src.kind = AirArgKind::Texture;
    arg_src.location_index = 0; arg_src.has_location_index = true;
    arg_src.tex_dim = 2; arg_src.access = NM_AIR_ACCESS_READ; arg_src.type_name = "float";

    AirArgMeta arg_dst{};
    arg_dst.arg_index = 1; arg_dst.kind = AirArgKind::Texture;
    arg_dst.location_index = 1; arg_dst.has_location_index = true;
    arg_dst.tex_dim = 2; arg_dst.access = NM_AIR_ACCESS_WRITE; arg_dst.type_name = "float";

    AirArgMeta arg_smp{};
    arg_smp.arg_index = 2; arg_smp.kind = AirArgKind::Sampler;
    arg_smp.location_index = 0; arg_smp.has_location_index = true;

    ep.inputs = {
        arg_src,
        arg_dst,
        arg_smp,
        make_buf_arg(3, 0, 2, NM_AIR_ACCESS_READ, 16, 4),
        make_sys_arg(4, AirArgKind::ThreadPosInGrid),
    };
    mb.mod.entries.push_back(ep);
    mb.mod.precompute_type_layouts();
    return {std::move(mb.mod), std::move(ep)};
}

/* Wave-3 G-B: Uniform params block for in-place 2D linear vertical Y-flip (buffer(1)) */
struct NmBlitYFlipParams {
    uint32_t width_elems;   /* row_bytes / elem_bytes (u32 words or u8 bytes) */
    uint32_t height;        /* full surface height in rows (must be >= 2) */
    uint32_t stride_elems;  /* row_stride_bytes / elem_bytes */
    uint32_t half_height;   /* height / 2u (number of disjoint top/bottom row pairs) */
};

/* Kernel 7: In-Place 2D Linear Vertical Y-Flip (GLES yInvert / colorResolve yInvert, 8x8 WG, zero temp BO).
 *   elem_bits == 32 -> 4-byte word swaps (fast path when va, row_bytes, and row_stride are 4B-aligned)
 *   elem_bits == 8  -> 1-byte swaps (exact fallback for odd row_bytes / stride / alignment)
 *   buffer(0): surface (read_write), buffer(1): NmBlitYFlipParams (u32[4]), tid: uint2 */
inline BuiltAirShader build_cs_yflip_inplace_linear(uint32_t elem_bits) {
    ModBuilder mb;
    const uint32_t tv = mb.t_void();
    const uint32_t ti32 = mb.t_int(32);
    const uint32_t te = mb.t_int(elem_bits);
    const uint32_t ti1 = mb.t_int(1);
    const uint32_t tv2_i32 = mb.t_vec(ti32, 2);
    const uint32_t tp_dev_e = mb.t_ptr(te, 1);
    const uint32_t tp_dev_i32 = mb.t_ptr(ti32, 1);
    const uint32_t tfn = mb.t_fn(tv, {tp_dev_e, tp_dev_i32, tv2_i32});

    const uint32_t c0 = mb.add_const_int(ti32, 0);
    const uint32_t c1 = mb.add_const_int(ti32, 1);
    const uint32_t c2 = mb.add_const_int(ti32, 2);
    const uint32_t c3 = mb.add_const_int(ti32, 3);

    const std::string kname = (elem_bits == 8u) ? "nm_yflip_inplace_u8"
                                                : "nm_yflip_inplace_u32";
    const uint32_t fidx = mb.add_func(kname, tfn, false);
    mb.begin_func_body(fidx, 3);
    const uint32_t a_buf = mb.mod.functions[fidx].arg_value_ids[0];
    const uint32_t a_prm = mb.mod.functions[fidx].arg_value_ids[1];
    const uint32_t a_tid = mb.mod.functions[fidx].arg_value_ids[2];

    auto bin = [&](uint32_t bb, uint32_t op, uint32_t lhs, uint32_t rhs, uint32_t ty = 0u) -> uint32_t {
        AirInst i; i.kind = InstKind::BinOp; i.type_id = ty ? ty : ti32; i.opcode = op; i.operands = {lhs, rhs};
        return mb.emit(fidx, bb, std::move(i), true);
    };
    auto load_prm = [&](uint32_t bb, uint32_t ci) -> uint32_t {
        AirInst g; g.kind = InstKind::Gep; g.type_id = tp_dev_i32; g.aux_type_id = ti32; g.operands = {a_prm, ci};
        uint32_t p = mb.emit(fidx, bb, std::move(g), true);
        AirInst l; l.kind = InstKind::Load; l.type_id = ti32; l.operands = {p};
        return mb.emit(fidx, bb, std::move(l), true);
    };

    /* bb0: extract tx, ty; check tx < width_elems && ty < half_height */
    constexpr uint32_t kOpAdd = 0u, kOpSub = 1u, kOpMul = 2u, kOpAnd = 10u;
    uint32_t tx = 0, ty = 0;
    { AirInst ex; ex.kind = InstKind::ExtractElement; ex.type_id = ti32; ex.operands = {a_tid, c0};
      tx = mb.emit(fidx, 0, std::move(ex), true);
      AirInst ey; ey.kind = InstKind::ExtractElement; ey.type_id = ti32; ey.operands = {a_tid, c1};
      ty = mb.emit(fidx, 0, std::move(ey), true); }
    const uint32_t v_w = load_prm(0, c0);
    const uint32_t v_half_h = load_prm(0, c3);
    { AirInst cx; cx.kind = InstKind::Cmp; cx.type_id = ti1; cx.opcode = 36; cx.operands = {tx, v_w};
      uint32_t ok_x = mb.emit(fidx, 0, std::move(cx), true);
      AirInst cy; cy.kind = InstKind::Cmp; cy.type_id = ti1; cy.opcode = 36; cy.operands = {ty, v_half_h};
      uint32_t ok_y = mb.emit(fidx, 0, std::move(cy), true);
      uint32_t v_ok = bin(0, kOpAnd, ok_x, ok_y, ti1);
      AirInst br; br.kind = InstKind::Br; br.type_id = tv; br.br_is_cond = true;
      br.br_cond_val = v_ok; br.br_true_bb = 1; br.br_false_bb = 2;
      mb.emit(fidx, 0, std::move(br), false); }

    /* bb1: swap buf[ty * stride + tx] <-> buf[(height - 1 - ty) * stride + tx] */
    const uint32_t v_h = load_prm(1, c1);
    const uint32_t v_str = load_prm(1, c2);
    const uint32_t h_m1 = bin(1, kOpSub, v_h, c1);
    const uint32_t opp_y = bin(1, kOpSub, h_m1, ty);
    const uint32_t idx_top = bin(1, kOpAdd, bin(1, kOpMul, ty, v_str), tx);
    const uint32_t idx_bot = bin(1, kOpAdd, bin(1, kOpMul, opp_y, v_str), tx);

    uint32_t p_top = 0, p_bot = 0, val_top = 0, val_bot = 0;
    { AirInst g; g.kind = InstKind::Gep; g.type_id = tp_dev_e; g.aux_type_id = te; g.operands = {a_buf, idx_top};
      p_top = mb.emit(fidx, 1, std::move(g), true);
      AirInst l; l.kind = InstKind::Load; l.type_id = te; l.operands = {p_top};
      val_top = mb.emit(fidx, 1, std::move(l), true); }
    { AirInst g; g.kind = InstKind::Gep; g.type_id = tp_dev_e; g.aux_type_id = te; g.operands = {a_buf, idx_bot};
      p_bot = mb.emit(fidx, 1, std::move(g), true);
      AirInst l; l.kind = InstKind::Load; l.type_id = te; l.operands = {p_bot};
      val_bot = mb.emit(fidx, 1, std::move(l), true); }
    { AirInst st0; st0.kind = InstKind::Store; st0.type_id = tv; st0.operands = {p_top, val_bot};
      mb.emit(fidx, 1, std::move(st0), false);
      AirInst st1; st1.kind = InstKind::Store; st1.type_id = tv; st1.operands = {p_bot, val_top};
      mb.emit(fidx, 1, std::move(st1), false); }
    { AirInst br; br.kind = InstKind::Br; br.type_id = tv; br.br_is_cond = false; br.br_true_bb = 2;
      mb.emit(fidx, 1, std::move(br), false); }
    { AirInst ret; ret.kind = InstKind::Ret; ret.type_id = tv; mb.emit(fidx, 2, std::move(ret), false); }

    const uint32_t elem_bytes = elem_bits / 8u;
    AirEntryPointMeta ep;
    ep.stage = AirStage::Compute;
    ep.func_val_id = mb.mod.functions[fidx].value_id;
    ep.func_name = kname;
    ep.reqd_workgroup_size[0] = 8;
    ep.reqd_workgroup_size[1] = 8;
    ep.reqd_workgroup_size[2] = 1;
    ep.inputs = {
        make_buf_arg(0, 0, 1, NM_AIR_ACCESS_READ | NM_AIR_ACCESS_WRITE, 0, elem_bytes),
        make_buf_arg(1, 1, 1, NM_AIR_ACCESS_READ, 16, 4),
        make_sys_arg(2, AirArgKind::ThreadPosInGrid),
    };
    mb.mod.entries.push_back(ep);
    mb.mod.precompute_type_layouts();
    return {std::move(mb.mod), std::move(ep)};
}

inline BuiltAirShader build_cs_yflip_inplace_u32() {
    return build_cs_yflip_inplace_linear(32u);
}

inline BuiltAirShader build_cs_yflip_inplace_u8() {
    return build_cs_yflip_inplace_linear(8u);
}

/* Wave 2.9q: Uniform params block for 2D linear IOSurface rotation blit (buffer(2))
 * Computes exact affine index: src_idx = src_origin + dx * src_step_x + dy * src_step_y
 * Covers rotation 1 (90 deg), 2 (180 deg), 3 (270 deg, QuartzCore Portrait) in BOTH
 * directions (shadow->phys and phys->shadow) with hard GPU bounds guard src_idx < src_max_elems. */
struct NmBlitRot2DParams {
    uint32_t dst_w;         /* destination width in u32 pixels */
    uint32_t dst_h;         /* destination height in u32 pixels */
    uint32_t dst_stride;    /* destination row stride in u32 elements */
    uint32_t src_origin;    /* base u32 element index for (dx=0, dy=0) */
    uint32_t src_step_x;    /* wrapping u32 delta per +1 dx */
    uint32_t src_step_y;    /* wrapping u32 delta per +1 dy */
    uint32_t src_max_elems; /* hard upper bound on src u32 element index */
    uint32_t reserved;
};

/* Pure helper computing exact affine params for MTLTextureRotation (1/2/3) in either direction.
 * Proven from 24A446 QuartzCore CA::OGL::MetalContext::get_surface / ortho projection / scissor:
 *   rotation == 3 (270 CW / 90 CCW, QuartzCore Portrait):
 *     tex[ty][tx] <-> phys[sy][sx] with tx = (tex_w - 1) - sy, ty = sx  (tex_w = phys_h, tex_h = phys_w)
 *   rotation == 1 (90 CW / 270 CCW):
 *     tex[ty][tx] <-> phys[sy][sx] with tx = sy, ty = (tex_h - 1) - sx  (tex_w = phys_h, tex_h = phys_w)
 *   rotation == 2 (180):
 *     tex[ty][tx] <-> phys[sy][sx] with tx = (tex_w - 1) - sx, ty = (tex_h - 1) - sy */
inline bool nm_mali_make_rot_2d_params(uint8_t rotation,
                                       bool to_phys,
                                       uint32_t tex_w,
                                       uint32_t tex_h,
                                       uint32_t tex_stride_elems,
                                       uint32_t phys_w,
                                       uint32_t phys_h,
                                       uint32_t phys_stride_elems,
                                       uint32_t src_max_elems,
                                       NmBlitRot2DParams &out) noexcept {
    out = NmBlitRot2DParams{};
    if (tex_w == 0u || tex_h == 0u || phys_w == 0u || phys_h == 0u ||
        tex_stride_elems < tex_w || phys_stride_elems < phys_w || src_max_elems == 0u) {
        return false;
    }
    const uint32_t neg1 = 0u - 1u;
    if (rotation == 3u) {
        if (tex_w != phys_h || tex_h != phys_w) return false;
        if (to_phys) {
            out.dst_w = phys_w;
            out.dst_h = phys_h;
            out.dst_stride = phys_stride_elems;
            out.src_origin = tex_w - 1u;
            out.src_step_x = tex_stride_elems;
            out.src_step_y = neg1;
        } else {
            out.dst_w = tex_w;
            out.dst_h = tex_h;
            out.dst_stride = tex_stride_elems;
            out.src_origin = (tex_w - 1u) * phys_stride_elems;
            out.src_step_x = 0u - phys_stride_elems;
            out.src_step_y = 1u;
        }
    } else if (rotation == 1u) {
        if (tex_w != phys_h || tex_h != phys_w) return false;
        if (to_phys) {
            out.dst_w = phys_w;
            out.dst_h = phys_h;
            out.dst_stride = phys_stride_elems;
            out.src_origin = (tex_h - 1u) * tex_stride_elems;
            out.src_step_x = 0u - tex_stride_elems;
            out.src_step_y = 1u;
        } else {
            out.dst_w = tex_w;
            out.dst_h = tex_h;
            out.dst_stride = tex_stride_elems;
            out.src_origin = tex_h - 1u;
            out.src_step_x = phys_stride_elems;
            out.src_step_y = neg1;
        }
    } else if (rotation == 2u) {
        if (tex_w != phys_w || tex_h != phys_h) return false;
        if (to_phys) {
            out.dst_w = phys_w;
            out.dst_h = phys_h;
            out.dst_stride = phys_stride_elems;
            out.src_origin = (tex_h - 1u) * tex_stride_elems + (tex_w - 1u);
            out.src_step_x = neg1;
            out.src_step_y = 0u - tex_stride_elems;
        } else {
            out.dst_w = tex_w;
            out.dst_h = tex_h;
            out.dst_stride = tex_stride_elems;
            out.src_origin = (phys_h - 1u) * phys_stride_elems + (phys_w - 1u);
            out.src_step_x = neg1;
            out.src_step_y = 0u - phys_stride_elems;
        }
    } else {
        return false;
    }
    out.src_max_elems = src_max_elems;
    out.reserved = 0u;
    return true;
}

/* Kernel 8 (Wave 2.9q): 2D Linear Rotated IOSurface Blit (4B/px u32, 8x8 WG, hardware bounds-checked).
 *   buffer(0): src u32[] (RO), buffer(1): dst u32[] (WO), buffer(2): NmBlitRot2DParams (u32[8]), tid: uint2 */
inline BuiltAirShader build_cs_rot_2d_u32() {
    ModBuilder mb;
    const uint32_t tv = mb.t_void();
    const uint32_t ti32 = mb.t_int(32);
    const uint32_t ti1 = mb.t_int(1);
    const uint32_t tv2_i32 = mb.t_vec(ti32, 2);
    const uint32_t tp_dev_i32 = mb.t_ptr(ti32, 1);
    const uint32_t tfn = mb.t_fn(tv, {tp_dev_i32, tp_dev_i32, tp_dev_i32, tv2_i32});

    const uint32_t c0 = mb.add_const_int(ti32, 0);
    const uint32_t c1 = mb.add_const_int(ti32, 1);
    const uint32_t c2 = mb.add_const_int(ti32, 2);
    const uint32_t c3 = mb.add_const_int(ti32, 3);
    const uint32_t c4 = mb.add_const_int(ti32, 4);
    const uint32_t c5 = mb.add_const_int(ti32, 5);
    const uint32_t c6 = mb.add_const_int(ti32, 6);

    const uint32_t fidx = mb.add_func("nm_rot_2d_u32", tfn, false);
    mb.begin_func_body(fidx, 3);
    const uint32_t a_src = mb.mod.functions[fidx].arg_value_ids[0];
    const uint32_t a_dst = mb.mod.functions[fidx].arg_value_ids[1];
    const uint32_t a_prm = mb.mod.functions[fidx].arg_value_ids[2];
    const uint32_t a_tid = mb.mod.functions[fidx].arg_value_ids[3];

    auto bin = [&](uint32_t bb, uint32_t op, uint32_t lhs, uint32_t rhs, uint32_t ty = 0u) -> uint32_t {
        AirInst i; i.kind = InstKind::BinOp; i.type_id = ty ? ty : ti32; i.opcode = op; i.operands = {lhs, rhs};
        return mb.emit(fidx, bb, std::move(i), true);
    };
    auto load_prm = [&](uint32_t bb, uint32_t ci) -> uint32_t {
        AirInst g; g.kind = InstKind::Gep; g.type_id = tp_dev_i32; g.aux_type_id = ti32; g.operands = {a_prm, ci};
        uint32_t p = mb.emit(fidx, bb, std::move(g), true);
        AirInst l; l.kind = InstKind::Load; l.type_id = ti32; l.operands = {p};
        return mb.emit(fidx, bb, std::move(l), true);
    };

    constexpr uint32_t kOpAdd = 0u, kOpMul = 2u, kOpAnd = 10u;

    /* Strict 3-block structured CFG (bb0 -> bb1 / bb2, bb1 -> bb2, bb2 -> ret):
     * bb0: compute dx, dy, src_idx and check dx < dst_w && dy < dst_h && src_idx < src_max_elems */
    uint32_t dx = 0, dy = 0;
    { AirInst ex; ex.kind = InstKind::ExtractElement; ex.type_id = ti32; ex.operands = {a_tid, c0};
      dx = mb.emit(fidx, 0, std::move(ex), true);
      AirInst ey; ey.kind = InstKind::ExtractElement; ey.type_id = ti32; ey.operands = {a_tid, c1};
      dy = mb.emit(fidx, 0, std::move(ey), true); }
    const uint32_t v_dw = load_prm(0, c0);
    const uint32_t v_dh = load_prm(0, c1);
    const uint32_t v_orig = load_prm(0, c3);
    const uint32_t v_sx = load_prm(0, c4);
    const uint32_t v_sy = load_prm(0, c5);
    const uint32_t v_smax = load_prm(0, c6);
    const uint32_t src_idx = bin(0, kOpAdd, bin(0, kOpAdd, v_orig, bin(0, kOpMul, dx, v_sx)),
                                 bin(0, kOpMul, dy, v_sy));
    { AirInst cx; cx.kind = InstKind::Cmp; cx.type_id = ti1; cx.opcode = 36; cx.operands = {dx, v_dw};
      uint32_t ok_x = mb.emit(fidx, 0, std::move(cx), true);
      AirInst cy; cy.kind = InstKind::Cmp; cy.type_id = ti1; cy.opcode = 36; cy.operands = {dy, v_dh};
      uint32_t ok_y = mb.emit(fidx, 0, std::move(cy), true);
      AirInst cs; cs.kind = InstKind::Cmp; cs.type_id = ti1; cs.opcode = 36; cs.operands = {src_idx, v_smax};
      uint32_t ok_s = mb.emit(fidx, 0, std::move(cs), true);
      uint32_t v_ok = bin(0, kOpAnd, bin(0, kOpAnd, ok_x, ok_y, ti1), ok_s, ti1);
      AirInst br; br.kind = InstKind::Br; br.type_id = tv; br.br_is_cond = true;
      br.br_cond_val = v_ok; br.br_true_bb = 1; br.br_false_bb = 2;
      mb.emit(fidx, 0, std::move(br), false); }

    /* bb1: dst[dy * dst_stride + dx] = src[src_idx] */
    const uint32_t v_dstr = load_prm(1, c2);
    const uint32_t dst_idx = bin(1, kOpAdd, bin(1, kOpMul, dy, v_dstr), dx);
    uint32_t val = 0;
    { AirInst g; g.kind = InstKind::Gep; g.type_id = tp_dev_i32; g.aux_type_id = ti32; g.operands = {a_src, src_idx};
      uint32_t ps = mb.emit(fidx, 1, std::move(g), true);
      AirInst l; l.kind = InstKind::Load; l.type_id = ti32; l.operands = {ps};
      val = mb.emit(fidx, 1, std::move(l), true); }
    { AirInst g; g.kind = InstKind::Gep; g.type_id = tp_dev_i32; g.aux_type_id = ti32; g.operands = {a_dst, dst_idx};
      uint32_t pd = mb.emit(fidx, 1, std::move(g), true);
      AirInst st; st.kind = InstKind::Store; st.type_id = tv; st.operands = {pd, val};
      mb.emit(fidx, 1, std::move(st), false); }
    { AirInst br; br.kind = InstKind::Br; br.type_id = tv; br.br_is_cond = false; br.br_true_bb = 2;
      mb.emit(fidx, 1, std::move(br), false); }

    /* bb2: ret void */
    { AirInst ret; ret.kind = InstKind::Ret; ret.type_id = tv; mb.emit(fidx, 2, std::move(ret), false); }

    AirEntryPointMeta ep;
    ep.stage = AirStage::Compute;
    ep.func_val_id = mb.mod.functions[fidx].value_id;
    ep.func_name = "nm_rot_2d_u32";
    ep.reqd_workgroup_size[0] = 8;
    ep.reqd_workgroup_size[1] = 8;
    ep.reqd_workgroup_size[2] = 1;
    ep.inputs = {
        make_buf_arg(0, 0, 1, NM_AIR_ACCESS_READ, 0, 4),
        make_buf_arg(1, 1, 1, NM_AIR_ACCESS_WRITE, 0, 4),
        make_buf_arg(2, 2, 1, NM_AIR_ACCESS_READ, 32, 4),
        make_sys_arg(3, AirArgKind::ThreadPosInGrid),
    };
    mb.mod.entries.push_back(ep);
    mb.mod.precompute_type_layouts();
    return {std::move(mb.mod), std::move(ep)};
}

/* Depth/Stencil-only pass empty Fragment Shader (when MTLRenderPipelineDescriptor.fragmentFunction == nil).
 * Emits zero color outputs so early-Z / stencil rasterization updates depth/stencil attachments natively. */
inline BuiltAirShader build_fs_empty_depth_only() {
    ModBuilder mb;
    const uint32_t tv = mb.t_void();
    const uint32_t tfn = mb.t_fn(tv, {});
    const uint32_t fidx = mb.add_func("nm_fs_empty_depth_only", tfn, false);
    mb.begin_func_body(fidx, 1);
    { AirInst ret; ret.kind = InstKind::Ret; ret.type_id = tv; mb.emit(fidx, 0, std::move(ret), false); }
    AirEntryPointMeta ep;
    ep.stage = AirStage::Fragment;
    ep.func_val_id = mb.mod.functions[fidx].value_id;
    ep.func_name = "nm_fs_empty_depth_only";
    mb.mod.entries.push_back(ep);
    mb.mod.precompute_type_layouts();
    return {std::move(mb.mod), std::move(ep)};
}

} // namespace nm::mali::blit_kernels

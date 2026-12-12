// SPDX-License-Identifier: MIT
// Stage-10 NativeMaliMetal Phase 1: Direct Apple AIR -> Mesa NIR -> Mali Valhall / Arm 5th Gen (PAN_ARCH=13) Pipeline
// Strictly adheres to Mesa pan_compiler.h 6-step contract:
//   1. AIR->NIR + early driver lowering & canonicalization
//   2. pan_preprocess_nir()
//   3. Mali Valhall SRT descriptor & varying/IO lowering
//   4. pan_postprocess_nir()
//   5. ONLY Mali FAU sysval lowering
//   6. pan_shader_compile() + pan_disassemble() + pan_valhall_stats_verbose()

#include "nm_mali_compiler.h"
#include "air_to_nir_internal.hpp"
#include "air_to_nir/bitcode_reader.hpp"
#include "air_to_nir/mtlb_parser.hpp"

extern "C" {
#include "panfrost/compiler/pan_compiler.h"
#include "panfrost/model/pan_model.h"
#include "util/u_dynarray.h"
uint32_t pan_nir_collect_noperspective_varyings_fs(nir_shader *nir);
}

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_set>

namespace {
std::mutex g_mesa_compiler_mu;
} // namespace

extern "C" void nm_mali_mesa_compiler_lock(void) {
    g_mesa_compiler_mu.lock();
}

extern "C" void nm_mali_mesa_compiler_unlock(void) {
    g_mesa_compiler_mu.unlock();
}

namespace nm::mali {

namespace {

std::string nir_to_string(nir_shader *s) {
    char *buf = nullptr;
    size_t len = 0;
    FILE *f = open_memstream(&buf, &len);
    if (!f) return {};
    nir_print_shader(s, f);
    std::fclose(f);
    std::string out(buf ? buf : "", len);
    std::free(buf);
    return out;
}

std::string disassemble_valhall(const void *code, size_t size, uint64_t gpu_id) {
    if (!code || size == 0) return {};
    char *buf = nullptr;
    size_t len = 0;
    FILE *f = open_memstream(&buf, &len);
    if (!f) return {};
    pan_disassemble(f, code, size, gpu_id, true);
    std::fclose(f);
    std::string out(buf ? buf : "", len);
    std::free(buf);
    return out;
}

std::string format_valhall_stats(unsigned arch,
                                 const struct pan_model *model,
                                 const struct pan_shader_info *info) {
    char *buf = nullptr;
    size_t len = 0;
    FILE *f = open_memstream(&buf, &len);
    if (!f) return {};
    const char *stage_name = "Unknown";
    switch (info->stage) {
        case MESA_SHADER_VERTEX:   stage_name = "Vertex"; break;
        case MESA_SHADER_FRAGMENT: stage_name = "Fragment"; break;
        case MESA_SHADER_COMPUTE:  stage_name = "Compute"; break;
        default: break;
    }
    pan_stats_verbose_prologue(f, stage_name, arch, model);
    pan_valhall_stats_verbose(f, &info->stats.valhall, nullptr, nullptr, info->tls_size);
    if (info->stage == MESA_SHADER_VERTEX && info->vs.idvs &&
        info->stats_idvs_varying.valhall.code_size > 0) {
        std::fprintf(f, "\n--- IDVS Varying Shader ---\n");
        pan_valhall_stats_verbose(f, &info->stats_idvs_varying.valhall, nullptr, nullptr, info->tls_size);
    }
    pan_stats_verbose_epilogue(f, info);
    std::fclose(f);
    std::string out(buf ? buf : "", len);
    std::free(buf);
    return out;
}

mesa_shader_stage air_stage_to_mesa(nm::air::AirStage st) {
    switch (st) {
        case nm::air::AirStage::Vertex:   return MESA_SHADER_VERTEX;
        case nm::air::AirStage::Fragment: return MESA_SHADER_FRAGMENT;
        case nm::air::AirStage::Compute:  return MESA_SHADER_COMPUTE;
        default:                          return MESA_SHADER_NONE;
    }
}

uint32_t air_stage_to_cabi(nm::air::AirStage st) {
    switch (st) {
        case nm::air::AirStage::Vertex:   return NM_AIR_STAGE_VERTEX;
        case nm::air::AirStage::Fragment: return NM_AIR_STAGE_FRAGMENT;
        case nm::air::AirStage::Compute:  return NM_AIR_STAGE_COMPUTE;
        case nm::air::AirStage::Visible:  return NM_AIR_STAGE_VISIBLE;
        default:                          return NM_AIR_STAGE_UNKNOWN;
    }
}

struct SrtLowerCtx {
    uint32_t table_mask = 0;
    uint32_t max_slot[4] = {0, 0, 0, 0};
    bool has_error = false;
    std::string error_detail;
};

/* Rewrites upstream air_to_nir bindless_resource_ir3(slot, desc_set) intrinsics directly into
 * Valhall pan_res_handle(table, slot) = (table << 24) | slot.
 * Constant slots fold immediately into Valhall immediate resource handles (LD_BUFFER / LEA_BUF_IMM / TEX). */
bool lower_bindless_ir3_to_valhall_srt(nir_builder *b, nir_intrinsic_instr *intr, void *data) {
    if (intr->intrinsic != nir_intrinsic_bindless_resource_ir3) return false;
    auto *ctx = static_cast<SrtLowerCtx *>(data);
    const uint32_t table = nir_intrinsic_desc_set(intr);
    if (table >= 12u && table < 60u) {
        ctx->has_error = true;
        ctx->error_detail = "SRT table " + std::to_string(table) +
                            " is outside Valhall immediate-addressable range (0..11, 60..63)";
        return false;
    }
    if (table < 32u) ctx->table_mask |= (1u << table);

    b->cursor = nir_before_instr(&intr->instr);
    nir_def *slot = intr->src[0].ssa;
    if (nir_src_is_const(intr->src[0])) {
        const uint32_t s = nir_src_as_uint(intr->src[0]);
        if (table < 4u && (s + 1u) > ctx->max_slot[table]) {
            ctx->max_slot[table] = s + 1u;
        }
        nir_def *packed = nir_imm_int(b, static_cast<int>(pan_res_handle(table, s)));
        nir_def_rewrite_uses(&intr->def, packed);
    } else {
        nir_def *masked = nir_iand_imm(b, slot, 0x00FFFFFFu);
        nir_def *packed = nir_ior_imm(b, masked, table << 24);
        nir_def_rewrite_uses(&intr->def, packed);
    }
    nir_instr_remove(&intr->instr);
    return true;
}

/* Rewrite bindless_image_{load,store,size,samples,atomic,atomic_swap} into Mali Valhall
 * image_{load,store,size,samples,atomic,atomic_swap} whose src[0] holds pan_res_handle(table, slot).
 * bifrost_postprocess_nir + pan_nir_lower_image consume image_* directly for PAN_ARCH >= 9. */
bool lower_bindless_image_to_valhall(nir_builder *b, nir_intrinsic_instr *intr, void *) {
    nir_intrinsic_op new_op = nir_num_intrinsics;
    switch (intr->intrinsic) {
        case nir_intrinsic_bindless_image_load:        new_op = nir_intrinsic_image_load; break;
        case nir_intrinsic_bindless_image_store:       new_op = nir_intrinsic_image_store; break;
        case nir_intrinsic_bindless_image_size:        new_op = nir_intrinsic_image_size; break;
        case nir_intrinsic_bindless_image_samples:     new_op = nir_intrinsic_image_samples; break;
        case nir_intrinsic_bindless_image_atomic:      new_op = nir_intrinsic_image_atomic; break;
        case nir_intrinsic_bindless_image_atomic_swap: new_op = nir_intrinsic_image_atomic_swap; break;
        default: return false;
    }
    /* Non-bindless nir_intrinsic_image_* inserts NIR_INTRINSIC_RANGE_BASE at const_index[4],
     * shifting SRC_TYPE / DEST_TYPE / ATOMIC_OP from slot 4 to slot 5. Preserve every index
     * explicitly before changing intr->intrinsic so src_type/dest_type/atomic_op are never lost! */
    const enum glsl_sampler_dim img_dim = nir_intrinsic_image_dim(intr);
    const bool img_array = nir_intrinsic_image_array(intr);
    const enum pipe_format img_fmt = nir_intrinsic_format(intr);
    const enum gl_access_qualifier img_access = nir_intrinsic_access(intr);
    const nir_alu_type old_src_type =
        (new_op == nir_intrinsic_image_store) ? nir_intrinsic_src_type(intr) : nir_type_invalid;
    const nir_alu_type old_dest_type =
        (new_op == nir_intrinsic_image_load) ? nir_intrinsic_dest_type(intr) : nir_type_invalid;
    const nir_atomic_op old_atomic_op =
        (new_op == nir_intrinsic_image_atomic || new_op == nir_intrinsic_image_atomic_swap)
            ? nir_intrinsic_atomic_op(intr)
            : nir_atomic_op_iadd;

    std::memset(intr->const_index, 0, sizeof(intr->const_index));
    intr->intrinsic = new_op;
    nir_intrinsic_set_image_dim(intr, img_dim);
    nir_intrinsic_set_image_array(intr, img_array);
    nir_intrinsic_set_format(intr, img_fmt);
    nir_intrinsic_set_access(intr, img_access);
    nir_intrinsic_set_range_base(intr, 0);
    if (new_op == nir_intrinsic_image_store) {
        nir_intrinsic_set_src_type(intr, old_src_type);
        /* Valhall pan_nir_lower_image.c:208-215 (LEA_TEX + ST_CVT) only supports f16 or
         * 32-bit auto32 register format. Keep f16 native (ST_CVT.v4.f16); widen integer
         * <32-bit image stores (u16/i16/u8/i8) to 32-bit so ST_CVT.auto32 converts exact
         * integer values without triggering the float16 assertion or bit reinterpretation. */
        nir_def *data = intr->src[3].ssa;
        const nir_alu_type orig_type = nir_intrinsic_src_type(intr);
        const nir_alu_type base = nir_alu_type_get_base_type(orig_type);
        if (data->bit_size < 32u && !(data->bit_size == 16u && base == nir_type_float)) {
            b->cursor = nir_before_instr(&intr->instr);
            nir_def *widened = nullptr;
            nir_alu_type new_type = nir_type_uint32;
            if (base == nir_type_int) {
                widened = nir_i2i32(b, data);
                new_type = nir_type_int32;
            } else if (base == nir_type_float) {
                widened = nir_f2f32(b, data);
                new_type = nir_type_float32;
            } else {
                widened = nir_u2u32(b, data);
                new_type = nir_type_uint32;
            }
            nir_src_rewrite(&intr->src[3], widened);
            nir_intrinsic_set_src_type(intr, new_type);
        }
    } else if (new_op == nir_intrinsic_image_load) {
        nir_intrinsic_set_dest_type(intr, old_dest_type);
    } else if (new_op == nir_intrinsic_image_atomic || new_op == nir_intrinsic_image_atomic_swap) {
        nir_intrinsic_set_atomic_op(intr, old_atomic_op);
    }
    if (b->shader->info.num_images == 0) {
        b->shader->info.num_images = 1;
    }
    return true;
}

struct FbFetchLowerCtx {
    uint32_t fb_fetch_mask = 0;
    uint32_t color_attachment_mask = 0xFFu;
    uint32_t effective_fb_fetch_mask = 0;
};

/* Rewrite air_to_nir's non-bindless txf(rt_idx) framebuffer fetch into nir_intrinsic_load_output
 * (FRAG_RESULT_DATA0 + rt_idx) so bifrost_nir_lower_load_output lowers it to native Valhall LD_TILE
 * directly from on-chip TBDR tilebuffer memory (zero DRAM traffic, zero pass split).
 * For color attachments not bound in the MTLRenderPipelineDescriptor (bit clear in
 * color_attachment_mask), substitute zero instead of issuing an out-of-bounds LD_TILE! */
bool lower_fb_fetch_to_valhall_tile(nir_builder *b, nir_tex_instr *tex, void *data) {
    auto *ctx = static_cast<FbFetchLowerCtx *>(data);
    if (!ctx->fb_fetch_mask) return false;
    if (tex->op != nir_texop_txf && tex->op != nir_texop_txf_ms) return false;
    for (unsigned i = 0; i < tex->num_srcs; ++i) {
        if (tex->src[i].src_type == nir_tex_src_texture_handle) return false;
    }
    const uint32_t rt_idx = tex->texture_index;
    if (rt_idx >= 8u || ((ctx->fb_fetch_mask & (1u << rt_idx)) == 0u)) return false;

    b->cursor = nir_before_instr(&tex->instr);
    if ((ctx->color_attachment_mask & (1u << rt_idx)) == 0u) {
        nir_def *zero = nir_imm_zero(b, tex->def.num_components, tex->def.bit_size);
        nir_def_rewrite_uses(&tex->def, zero);
        nir_instr_remove(&tex->instr);
        return true;
    }

    nir_intrinsic_instr *load = nir_intrinsic_instr_create(b->shader, nir_intrinsic_load_output);
    load->num_components = tex->def.num_components;
    load->src[0] = nir_src_for_ssa(nir_imm_int(b, 0));
    nir_intrinsic_set_base(load, static_cast<int>(rt_idx));
    nir_intrinsic_set_component(load, 0);
    nir_intrinsic_set_dest_type(load, tex->dest_type);
    nir_io_semantics sem{};
    sem.location = static_cast<unsigned>(FRAG_RESULT_DATA0 + rt_idx);
    sem.num_slots = 1;
    sem.fb_fetch_output = 1;
    nir_intrinsic_set_io_semantics(load, sem);
    nir_def_init(&load->instr, &load->def, tex->def.num_components, tex->def.bit_size);
    nir_builder_instr_insert(b, &load->instr);

    b->shader->info.outputs_read |= BITFIELD64_BIT(FRAG_RESULT_DATA0 + rt_idx);
    ctx->effective_fb_fetch_mask |= (1u << rt_idx);
    nir_def_rewrite_uses(&tex->def, &load->def);
    nir_instr_remove(&tex->instr);
    return true;
}

/* Prune fragment store_output instructions targeting color attachments that are unbound
 * (MTLPixelFormatInvalid) in the MTLRenderPipelineDescriptor, preventing Valhall BLEND
 * instructions from reading out-of-bounds blend_descriptor_N slots on 1-RT/2-RT passes. */
bool prune_unbound_fs_color_outputs(nir_builder *b, nir_intrinsic_instr *intr, void *data) {
    (void)b;
    if (intr->intrinsic != nir_intrinsic_store_output) return false;
    const uint32_t att_mask = *static_cast<const uint32_t *>(data);
    const unsigned loc = nir_intrinsic_io_semantics(intr).location;
    if (loc < FRAG_RESULT_DATA0 || loc >= FRAG_RESULT_DATA0 + 8u) return false;
    const uint32_t rt_idx = static_cast<uint32_t>(loc - FRAG_RESULT_DATA0);
    if ((att_mask & (1u << rt_idx)) != 0u) return false;
    nir_instr_remove(&intr->instr);
    return true;
}

struct TexNormCtx {
    bool uses_dummy_sampler = false;
    uint64_t sampled_tex_mask[2] = {0u, 0u};
    uint64_t cube_binding_mask[2] = {0u, 0u};
    uint64_t cube_txf_tex_mask[2] = {0u, 0u};
    uint64_t cube_sampled_tex_mask[2] = {0u, 0u};
    bool has_dynamic_sampled_tex = false;
    bool has_dynamic_cube_txf = false;
};

/* Ensure Valhall pan_nir_lower_tex invariants:
 *  1) When texture_handle/sampler_handle sources exist, texture_index and sampler_index must be 0.
 *  2) Valhall arch >= 9 pan_nir_lower_tex.c:79 requires EVERY handle-based nir_tex_instr (including
 *     txf/txf_ms/txf_ms_fb and txs/query_levels/texture_samples) to carry a non-NULL sampler_handle.
 *     Synthesize pan_res_handle(0, NM_SRT_DUMMY_SAMPLER_SLOT=255) whenever sampler_handle is absent
 *     so TEX_FETCH never reads SRT Table 0 Slot 0 (BUFFER or NULL_DESCRIPTOR).
 *  3) Record per-slot sampled texture usage (Metal slots 0..127 -> Table 0 slots 32..159). */
bool normalize_tex_handles_for_valhall(nir_builder *b, nir_tex_instr *tex, void *data) {
    auto *ctx = static_cast<TexNormCtx *>(data);
    nir_def *tex_h_def = nullptr;
    nir_def *samp_h_def = nullptr;
    for (unsigned i = 0; i < tex->num_srcs; ++i) {
        if (tex->src[i].src_type == nir_tex_src_texture_handle) tex_h_def = tex->src[i].src.ssa;
        if (tex->src[i].src_type == nir_tex_src_sampler_handle) samp_h_def = tex->src[i].src.ssa;
    }
    bool changed = false;
    if (tex_h_def) {
        if (tex->texture_index != 0) {
            tex->texture_index = 0;
            changed = true;
        }
        if (ctx) {
            nir_scalar s = nir_scalar_resolved(tex_h_def, 0);
            if (nir_scalar_is_const(s)) {
                const uint32_t handle = nir_scalar_as_uint(s);
                const uint32_t tbl = pan_res_handle_get_table(handle);
                const uint32_t slot = pan_res_handle_get_index(handle);
                if (tbl == NM_MALI_SRT_TABLE_STAGE0 && slot >= 32u && slot < 160u) {
                    const uint32_t k = slot - 32u;
                    const uint64_t bit = (1ULL << (k & 63u));
                    ctx->sampled_tex_mask[k >> 6] |= bit;
                    const bool is_cube = (tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE) ||
                                         ((ctx->cube_binding_mask[k >> 6] & bit) != 0ULL);
                    if (is_cube) {
                        if (tex->op == nir_texop_txf || tex->op == nir_texop_txf_ms) {
                            ctx->cube_txf_tex_mask[k >> 6] |= bit;
                        } else if (tex->op != nir_texop_txs &&
                                   tex->op != nir_texop_query_levels &&
                                   tex->op != nir_texop_texture_samples) {
                            ctx->cube_sampled_tex_mask[k >> 6] |= bit;
                        }
                    }
                }
            } else {
                ctx->has_dynamic_sampled_tex = true;
                if ((tex->op == nir_texop_txf || tex->op == nir_texop_txf_ms) &&
                    tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE) {
                    ctx->has_dynamic_cube_txf = true;
                }
            }
        }
    }
    if (samp_h_def && tex->sampler_index != 0) {
        tex->sampler_index = 0;
        changed = true;
    }
    if (tex_h_def && !samp_h_def) {
        b->cursor = nir_before_instr(&tex->instr);
        nir_def *dummy_h = nir_imm_int(
            b, static_cast<int>(pan_res_handle(NM_MALI_SRT_TABLE_STAGE0, NM_SRT_DUMMY_SAMPLER_SLOT)));
        nir_tex_instr_add_src(tex, nir_tex_src_sampler_handle, dummy_h);
        tex->sampler_index = 0;
        changed = true;
        if (ctx && tex->op != nir_texop_txs &&
            tex->op != nir_texop_query_levels &&
            tex->op != nir_texop_texture_samples) {
            ctx->uses_dummy_sampler = true;
        }
    }
    return changed;
}

bool is_storage_image_access_intrinsic(nir_intrinsic_op op) {
    switch (op) {
        case nir_intrinsic_image_store:
        case nir_intrinsic_image_load:
        case nir_intrinsic_image_atomic:
        case nir_intrinsic_image_atomic_swap:
            return true;
        default:
            return false;
    }
}

struct StorageTexCtx {
    uint64_t storage_tex_mask[2] = {0u, 0u};
    bool has_dynamic_storage_tex = false;
};

bool collect_storage_tex_usage(nir_builder *b, nir_intrinsic_instr *intr, void *data) {
    (void)b;
    if (!is_storage_image_access_intrinsic(intr->intrinsic)) return false;
    auto *ctx = static_cast<StorageTexCtx *>(data);
    nir_scalar s = nir_scalar_resolved(intr->src[0].ssa, 0);
    if (nir_scalar_is_const(s)) {
        const uint32_t handle = nir_scalar_as_uint(s);
        const uint32_t tbl = pan_res_handle_get_table(handle);
        const uint32_t slot = pan_res_handle_get_index(handle);
        if (tbl == NM_MALI_SRT_TABLE_STAGE0 && slot >= 32u && slot < 160u) {
            const uint32_t k = slot - 32u;
            ctx->storage_tex_mask[k >> 6] |= (1ULL << (k & 63u));
        }
    } else {
        ctx->has_dynamic_storage_tex = true;
    }
    return false;
}

struct DualUseRedirectCtx {
    uint64_t dual_mask[2] = {0u, 0u};
    SrtLowerCtx *srt_ctx = nullptr;
};

/* For slots used by BOTH nir_tex_instr (sampled/txf) AND image_{store,load,atomic} in the same shader
 * (e.g. Metal access::read_write), keep Table 0 slot (32+k) as pan_sampled_texture_emit and redirect
 * image_* operations to SRT Table 1 (NM_MALI_SRT_TABLE_STORAGE) slot k = pan_storage_texture_emit. */
bool redirect_dual_use_storage_to_table1(nir_builder *b, nir_intrinsic_instr *intr, void *data) {
    if (!is_storage_image_access_intrinsic(intr->intrinsic)) return false;
    auto *ctx = static_cast<DualUseRedirectCtx *>(data);
    nir_scalar s = nir_scalar_resolved(intr->src[0].ssa, 0);
    if (!nir_scalar_is_const(s)) return false;
    const uint32_t handle = nir_scalar_as_uint(s);
    const uint32_t tbl = pan_res_handle_get_table(handle);
    const uint32_t slot = pan_res_handle_get_index(handle);
    if (tbl != NM_MALI_SRT_TABLE_STAGE0 || slot < 32u || slot >= 160u) return false;
    const uint32_t k = slot - 32u;
    if ((ctx->dual_mask[k >> 6] & (1ULL << (k & 63u))) == 0ULL) return false;

    b->cursor = nir_before_instr(&intr->instr);
    nir_def *storage_h = nir_imm_int(
        b, static_cast<int>(pan_res_handle(NM_MALI_SRT_TABLE_STORAGE, k)));
    nir_src_rewrite(&intr->src[0], storage_h);
    if (ctx->srt_ctx) {
        ctx->srt_ctx->table_mask |= (1u << NM_MALI_SRT_TABLE_STORAGE);
        if (k + 1u > ctx->srt_ctx->max_slot[NM_MALI_SRT_TABLE_STORAGE]) {
            ctx->srt_ctx->max_slot[NM_MALI_SRT_TABLE_STORAGE] = k + 1u;
        }
    }
    return true;
}

/* M4 #85: Lower VARYING_SLOT_PNTC FS input loads to nir_load_point_coord so Mesa
 * pan_nir_lower_var_special_pan emits hardware LD_VAR_SPECIAL.point (zero LD_VAR_BUF). */
bool lower_fs_point_coord_to_sysval(nir_builder *b, nir_intrinsic_instr *intr, void *) {
    if (intr->intrinsic != nir_intrinsic_load_interpolated_input &&
        intr->intrinsic != nir_intrinsic_load_input) {
        return false;
    }
    const nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
    if (sem.location != VARYING_SLOT_PNTC) return false;

    b->cursor = nir_before_instr(&intr->instr);
    nir_def *pc = nir_load_point_coord(b);
    const uint32_t comp_off = nir_intrinsic_component(intr);
    const unsigned nc = intr->def.num_components;
    const unsigned bs = intr->def.bit_size;
    nir_def *ch[4] = {};
    for (unsigned i = 0u; i < nc; ++i) {
        const uint32_t c = comp_off + i;
        nir_def *v = (c < 2u) ? nir_channel(b, pc, c) : nir_imm_float(b, 0.0f);
        if (bs == 16u) v = nir_f2f16(b, v);
        ch[i] = v;
    }
    nir_def *res = (nc == 1u) ? ch[0] : nir_vec(b, ch, nc);
    nir_def_rewrite_uses(&intr->def, res);
    nir_instr_remove(&intr->instr);
    return true;
}

struct FsMaxBaseCtx {
    uint32_t max_base_plus1 = 0u;
};

bool scan_fs_max_input_base(nir_builder *b, nir_intrinsic_instr *intr, void *data) {
    (void)b;
    if (intr->intrinsic != nir_intrinsic_load_interpolated_input &&
        intr->intrinsic != nir_intrinsic_load_input) {
        return false;
    }
    auto *ctx = static_cast<FsMaxBaseCtx *>(data);
    const int base = nir_intrinsic_base(intr);
    const unsigned slots = std::max<unsigned>(1u, nir_intrinsic_io_semantics(intr).num_slots);
    if (base >= 0) {
        const uint32_t end = static_cast<uint32_t>(base) + slots;
        if (end > ctx->max_base_plus1) ctx->max_base_plus1 = end;
    }
    return false;
}

struct FsClipFixupCtx {
    uint32_t clip_cnt = 0u;
};

/* Fix up nir_lower_clip_fs() generated load_interpolated_input intrinsics for Panfrost Valhall:
 *   - Set dest_type = nir_type_float32 (required by pan_nir_resize_varying_io & pan_nir_lower_fs_inputs)
 *   - Set io_semantics.num_slots = 1, no_validate = 0 (required by pan_nir_lower_fs_inputs)
 *   - Set barycentric interp_mode = INTERP_MODE_SMOOTH if INTERP_MODE_NONE
 *   - Match exact component count of VS CLIP_DIST0 (min(4, clip_cnt)) / CLIP_DIST1 (clip_cnt - 4) */
bool fixup_fs_clip_distance_loads(nir_builder *b, nir_intrinsic_instr *intr, void *data) {
    if (intr->intrinsic != nir_intrinsic_load_interpolated_input &&
        intr->intrinsic != nir_intrinsic_load_input) {
        return false;
    }
    nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
    if (sem.location != VARYING_SLOT_CLIP_DIST0 && sem.location != VARYING_SLOT_CLIP_DIST1) {
        return false;
    }
    const auto *ctx = static_cast<const FsClipFixupCtx *>(data);
    const uint32_t want_nc = (sem.location == VARYING_SLOT_CLIP_DIST0)
                                 ? std::min<uint32_t>(4u, ctx->clip_cnt)
                                 : (ctx->clip_cnt > 4u ? std::min<uint32_t>(4u, ctx->clip_cnt - 4u) : 1u);

    if (intr->intrinsic == nir_intrinsic_load_interpolated_input) {
        nir_intrinsic_instr *bary = nir_src_as_intrinsic(intr->src[0]);
        if (bary && bary->intrinsic == nir_intrinsic_load_barycentric_pixel &&
            nir_intrinsic_interp_mode(bary) == INTERP_MODE_NONE) {
            nir_intrinsic_set_interp_mode(bary, INTERP_MODE_SMOOTH);
        }
    }

    sem.num_slots = 1;
    sem.no_validate = 0;

    if (intr->def.num_components == want_nc &&
        nir_intrinsic_dest_type(intr) == nir_type_float32 &&
        nir_intrinsic_io_semantics(intr).num_slots == 1) {
        return false;
    }

    b->cursor = nir_before_instr(&intr->instr);
    nir_intrinsic_instr *repl = nir_intrinsic_instr_create(b->shader, intr->intrinsic);
    repl->num_components = static_cast<uint8_t>(want_nc);
    const unsigned nsrcs = nir_intrinsic_infos[intr->intrinsic].num_srcs;
    for (unsigned s = 0u; s < nsrcs; ++s) {
        repl->src[s] = nir_src_for_ssa(intr->src[s].ssa);
    }
    nir_intrinsic_copy_const_indices(repl, intr);
    nir_intrinsic_set_dest_type(repl, nir_type_float32);
    nir_intrinsic_set_io_semantics(repl, sem);
    nir_def_init(&repl->instr, &repl->def, want_nc, 32u);
    nir_builder_instr_insert(b, &repl->instr);

    nir_def *padded = &repl->def;
    if (want_nc < intr->def.num_components) {
        nir_def *ch[4] = {};
        for (unsigned c = 0u; c < intr->def.num_components; ++c) {
            ch[c] = (c < want_nc) ? nir_channel(b, &repl->def, c) : nir_imm_float(b, 0.0f);
        }
        padded = nir_vec(b, ch, intr->def.num_components);
    }
    nir_def_rewrite_uses(&intr->def, padded);
    nir_instr_remove(&intr->instr);
    return true;
}

void scan_nir_features(const nir_shader *nir, bool &uses_fp16, bool &uses_global) {
    nir_foreach_function_impl(impl, nir) {
        nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
                if (instr->type == nir_instr_type_alu) {
                    const nir_alu_instr *alu = nir_instr_as_alu(instr);
                    if (alu->def.bit_size == 16) uses_fp16 = true;
                } else if (instr->type == nir_instr_type_intrinsic) {
                    const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                    switch (intr->intrinsic) {
                        case nir_intrinsic_load_global:
                        case nir_intrinsic_load_global_constant:
                        case nir_intrinsic_store_global:
                        case nir_intrinsic_global_atomic:
                        case nir_intrinsic_global_atomic_swap:
                            uses_global = true;
                            break;
                        default:
                            break;
                    }
                }
            }
        }
    }
}

struct SysvalLowerCtx {
    mesa_shader_stage stage = MESA_SHADER_NONE;
    NmMaliSysvalUsage usage{};
    bool has_error = false;
    std::string error_detail;
};

nir_def *load_fau_sysval(nir_builder *b, uint32_t word_offset, unsigned num_components, unsigned bit_size) {
    /* Mesa bifrost_compile.c:891-896 (bi_emit_load_push_constant) requires base=0, range=0
     * and reads the FAU byte offset from src[0] (word = (byte_offset >> 2) + ch -> u[word>>1].w[word&1]). */
    struct _nir_load_push_constant_indices idx{};
    idx.base = 0;
    idx.range = 0;
    idx.align_mul = 4u;
    idx.align_offset = 0u;
    return _nir_build_load_push_constant(
        b, num_components, bit_size, nir_imm_int(b, static_cast<int>(word_offset * 4u)), idx);
}

/* Mesa nir_divergence_analysis() (called inside pan_postprocess_nir) does not handle
 * nir_intrinsic_load_global_size, whereas it natively handles nir_intrinsic_load_push_constant
 * (uniform for constant byte offset). Lower load_global_size to FAU word NM_MALI_FAU_CS_THREADS_PER_GRID
 * between pan_preprocess_nir() and pan_postprocess_nir() (pan_compiler.h:74-75). */
bool lower_early_cs_global_size(nir_builder *b, nir_intrinsic_instr *intr, void *data) {
    if (intr->intrinsic != nir_intrinsic_load_global_size) return false;
    auto *used = static_cast<bool *>(data);
    *used = true;
    b->cursor = nir_before_instr(&intr->instr);
    nir_def *repl = load_fau_sysval(b, NM_MALI_FAU_CS_THREADS_PER_GRID,
                                    intr->def.num_components, intr->def.bit_size);
    nir_def_rewrite_uses(&intr->def, repl);
    nir_instr_remove(&intr->instr);
    return true;
}

/* Step 5 (ONLY SYSVAL LOWERING allowed between pan_postprocess_nir and pan_shader_compile). */
bool lower_mali_sysvals(nir_builder *b, nir_intrinsic_instr *intr, void *data) {
    auto *ctx = static_cast<SysvalLowerCtx *>(data);
    b->cursor = nir_before_instr(&intr->instr);
    const unsigned nc = intr->def.num_components;
    const unsigned bs = intr->def.bit_size;
    nir_def *val = nullptr;

    switch (intr->intrinsic) {
        case nir_intrinsic_load_num_workgroups:
            ctx->usage.uses_num_workgroups = true;
            val = load_fau_sysval(b, NM_MALI_FAU_CS_NUM_WORKGROUPS, nc, bs);
            break;
        case nir_intrinsic_load_workgroup_size:
            ctx->usage.uses_workgroup_size = true;
            val = load_fau_sysval(b, NM_MALI_FAU_CS_WORKGROUP_SIZE, nc, bs);
            break;
        case nir_intrinsic_load_base_workgroup_id:
            ctx->usage.uses_base_workgroup_id = true;
            val = load_fau_sysval(b, NM_MALI_FAU_CS_BASE_WORKGROUP_ID, nc, bs);
            break;
        case nir_intrinsic_load_base_global_invocation_id:
            ctx->usage.uses_base_global_id = true;
            val = load_fau_sysval(b, NM_MALI_FAU_CS_BASE_GLOBAL_ID, nc, bs);
            break;
        case nir_intrinsic_load_global_size:
            ctx->usage.uses_threads_per_grid = true;
            val = load_fau_sysval(b, NM_MALI_FAU_CS_THREADS_PER_GRID, nc, bs);
            break;
        case nir_intrinsic_load_viewport_scale:
            ctx->usage.uses_viewport_scale = true;
            val = load_fau_sysval(b, NM_MALI_FAU_GFX_VIEWPORT_SCALE, nc, bs);
            break;
        case nir_intrinsic_load_viewport_offset:
            ctx->usage.uses_viewport_offset = true;
            val = load_fau_sysval(b, NM_MALI_FAU_GFX_VIEWPORT_OFFSET, nc, bs);
            break;
        case nir_intrinsic_load_first_vertex:
        case nir_intrinsic_load_base_vertex:
            ctx->usage.uses_first_vertex = true;
            val = load_fau_sysval(b, NM_MALI_FAU_GFX_FIRST_VERTEX, nc, bs);
            break;
        case nir_intrinsic_load_base_instance:
            ctx->usage.uses_base_instance = true;
            val = load_fau_sysval(b, NM_MALI_FAU_GFX_BASE_INSTANCE, nc, bs);
            break;
        case nir_intrinsic_load_noperspective_varyings_pan:
            ctx->usage.uses_noperspective_varyings = true;
            val = load_fau_sysval(b, NM_MALI_FAU_GFX_NOPERSP_VARYINGS, nc, bs);
            break;
        case nir_intrinsic_load_blend_const_color_rgba:
            ctx->usage.uses_blend_const_color = true;
            val = load_fau_sysval(b, NM_MALI_FAU_GFX_BLEND_CONST_RGBA, nc, bs);
            break;
        case nir_intrinsic_load_rt_conversion_pan: {
            const uint32_t rt = static_cast<uint32_t>(nir_intrinsic_base(intr));
            if (rt >= 8u) {
                val = nir_imm_zero(b, nc, bs);
            } else {
                /* Load RT INTERNAL_CONVERSION from driver FAU instead of blend_descriptor_N.w1
                 * so LD_TILE works cleanly alongside Valhall blend shaders (which store PC in w1)
                 * and MALI_BLEND_MODE_OFF (which requires w1 == 0 per PanVK). */
                ctx->usage.uses_rt_conversion = true;
                val = load_fau_sysval(b, NM_MALI_FAU_GFX_RT_CONV + rt, nc, bs);
            }
            break;
        }
        case nir_intrinsic_load_view_index:
            val = nir_imm_zero(b, nc, bs);
            break;
        case nir_intrinsic_load_layer_id:
            if (ctx->stage == MESA_SHADER_FRAGMENT) {
                val = nir_load_frame_arg_pan(b);
                val = nir_extract_u8_imm(b, nir_u2u32(b, val), 0);
            } else {
                val = nir_imm_zero(b, nc, bs);
            }
            break;
        default:
            return false;
    }

    nir_def_rewrite_uses(&intr->def, val);
    nir_instr_remove(&intr->instr);
    return true;
}

/* Convert byte-indexed nir_load_push_constant(.base = byte_off) into Valhall FAU ubo/push
 * addressing expected by bifrost_compile (direct base in bytes, offset=0). */
uint32_t compute_reserved_fau_words(const SysvalLowerCtx &ctx) {
    if (ctx.stage == MESA_SHADER_COMPUTE) {
        if (ctx.usage.uses_threads_per_grid) return NM_MALI_FAU_CS_RESERVED_WORDS;
        if (ctx.usage.uses_base_global_id) return NM_MALI_FAU_CS_BASE_GLOBAL_ID + 4u;
        if (ctx.usage.uses_base_workgroup_id) return NM_MALI_FAU_CS_BASE_WORKGROUP_ID + 4u;
        if (ctx.usage.uses_workgroup_size) return NM_MALI_FAU_CS_WORKGROUP_SIZE + 4u;
        if (ctx.usage.uses_num_workgroups) return NM_MALI_FAU_CS_NUM_WORKGROUPS + 4u;
        return 0u;
    }
    if (ctx.usage.uses_rt_conversion) return NM_MALI_FAU_GFX_RESERVED_WORDS_RT_CONV;
    if (ctx.usage.uses_blend_const_color) return NM_MALI_FAU_GFX_RESERVED_WORDS;
    if (ctx.usage.uses_noperspective_varyings || ctx.usage.uses_base_instance ||
        ctx.usage.uses_first_vertex) {
        return 12u;
    }
    if (ctx.usage.uses_viewport_offset) return 8u;
    if (ctx.usage.uses_viewport_scale) return 4u;
    return 0u;
}

void copy_pipe_stats(NmMaliPipeStats &dst, const struct valhall_stats &src) {
    dst.code_size_bytes = src.code_size;
    dst.registers_used = src.registers_used;
    dst.uniforms_used = src.uniforms_used;
    dst.loops = src.loops;
    dst.spills = src.spills;
    dst.fills = src.fills;
    dst.alu_cycles = src.alu;
    dst.fma_cycles = src.fma;
    dst.cvt_cycles = src.cvt;
    dst.sfu_cycles = src.sfu;
    dst.ls_cycles = src.ls;
    dst.v_cycles = src.v;
    dst.t_cycles = src.t;
}

unsigned mali_glsl_type_size(const struct glsl_type *type, bool /*bindless*/) {
    return static_cast<unsigned>(glsl_count_attribute_slots(type, false));
}

void ensure_glsl_types_initialized() {
    static const bool s_inited = []() {
        glsl_type_singleton_init_or_ref();
        return true;
    }();
    (void)s_inited;
}

/* ---------------- Vertex [[stage_in]] -> Valhall LD_BUFFER Lowering ---------------- */

uint32_t max_pow2_align(uint32_t stride, uint32_t offset) {
    uint32_t a = 16u;
    while (a > 1u && (((stride & (a - 1u)) != 0u) || ((offset & (a - 1u)) != 0u))) {
        a >>= 1u;
    }
    return a;
}

nir_def *load_vtx_ssbo(nir_builder *b,
                       nir_def *buf,
                       nir_def *base_off,
                       uint32_t delta,
                       unsigned nc,
                       unsigned bs,
                       uint32_t base_align) {
    nir_def *off = (delta == 0u) ? base_off : nir_iadd_imm(b, base_off, static_cast<int>(delta));
    uint32_t a = base_align;
    while (a > 1u && ((delta & (a - 1u)) != 0u)) a >>= 1u;
    struct _nir_load_ssbo_indices idx{};
    idx.access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
    idx.align_mul = a;
    idx.align_offset = 0u;
    return _nir_build_load_ssbo(b, nc, bs, buf, off, idx);
}

nir_def *make_vtx_default_comp(nir_builder *b, uint32_t ch, bool is_float, unsigned bs) {
    if (is_float) {
        return nir_imm_floatN_t(b, (ch == 3u) ? 1.0 : 0.0, bs);
    }
    return nir_imm_intN_t(b, (ch == 3u) ? 1 : 0, bs);
}

nir_def *decode_r11g11b10_comp(nir_builder *b, nir_def *bits, unsigned mant_bits) {
    /* IEEE-754 unsigned mini-float (5-bit exponent, bias 15, mant_bits = 6 or 5). */
    nir_def *exp5 = nir_ushr_imm(b, bits, mant_bits);
    nir_def *mant = nir_iand_imm(b, bits, (1u << mant_bits) - 1u);
    nir_def *is_zero_exp = nir_ieq_imm(b, exp5, 0u);
    nir_def *is_inf_nan = nir_ieq_imm(b, exp5, 31u);
    nir_def *subnorm = nir_fmul_imm(b, nir_u2f32(b, mant), 1.0f / static_cast<float>(1u << (14u + mant_bits)));
    nir_def *f32_exp = nir_iadd_imm(b, exp5, 127 - 15);
    nir_def *norm_bits = nir_ior(b,
                                 nir_ishl_imm(b, f32_exp, 23u),
                                 nir_ishl_imm(b, mant, 23u - mant_bits));
    nir_def *inf_bits = nir_ior_imm(b, nir_ishl_imm(b, mant, 23u - mant_bits), 0x7F800000u);
    return nir_bcsel(b, is_zero_exp, subnorm, nir_bcsel(b, is_inf_nan, inf_bits, norm_bits));
}

struct VsVertexLowerCtx {
    const NmVertexDescriptor *vdesc = nullptr;
};

/* Lower every VS nir_intrinsic_load_input (VERT_ATTRIB_GENERIC0..30) into Valhall SRT Table 0
 * SSBO loads (LD_BUFFER) using MTLVertexDescriptor layout/format/stepFunction/stepRate and
 * Metal (0, 0, 0, 1) missing-component padding. Guarantees ZERO broken LD_ATTR instructions. */
bool lower_vs_vertex_attributes_to_ssbo(nir_builder *b, nir_intrinsic_instr *intr, void *data) {
    if (intr->intrinsic != nir_intrinsic_load_input) return false;
    const nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
    if (sem.location < VERT_ATTRIB_GENERIC0) return false;

    const auto *ctx = static_cast<const VsVertexLowerCtx *>(data);
    const uint32_t loc = sem.location - VERT_ATTRIB_GENERIC0;
    const uint32_t comp_off = nir_intrinsic_component(intr);
    const unsigned dst_nc = intr->def.num_components;
    const unsigned dst_bs = intr->def.bit_size;
    const nir_alu_type dst_type = nir_intrinsic_dest_type(intr);
    const bool dst_is_float = (nir_alu_type_get_base_type(dst_type) == nir_type_float);
    const bool dst_is_sint = (nir_alu_type_get_base_type(dst_type) == nir_type_int);

    b->cursor = nir_before_instr(&intr->instr);

    const bool attr_valid = ctx && ctx->vdesc &&
                            loc < NM_MALI_MAX_VERTEX_ATTRS &&
                            ctx->vdesc->attrs[loc].format != NM_VTX_FMT_INVALID &&
                            ctx->vdesc->attrs[loc].buffer_index < NM_MALI_MAX_VERTEX_BUFFERS;
    if (!attr_valid) {
        nir_def *def_ch[4] = {};
        for (unsigned c = 0u; c < dst_nc; ++c) {
            def_ch[c] = make_vtx_default_comp(b, comp_off + c, dst_is_float, dst_bs);
        }
        nir_def *vec = (dst_nc == 1u) ? def_ch[0] : nir_vec(b, def_ch, dst_nc);
        nir_def_rewrite_uses(&intr->def, vec);
        nir_instr_remove(&intr->instr);
        return true;
    }

    const NmVertexAttributeDesc &attr = ctx->vdesc->attrs[loc];
    const NmVertexBufferLayoutDesc &layout = ctx->vdesc->layouts[attr.buffer_index];

    nir_def *idx = nullptr;
    if (layout.step_function == NM_VERTEX_STEP_CONSTANT) {
        idx = nir_imm_int(b, 0);
    } else if (layout.step_function == NM_VERTEX_STEP_PER_INSTANCE) {
        if (layout.step_rate == 0u) {
            idx = nir_imm_int(b, 0);
        } else {
            nir_def *inst = nir_load_instance_id(b);
            idx = (layout.step_rate > 1u) ? nir_udiv_imm(b, inst, layout.step_rate) : inst;
        }
    } else {
        /* On Valhall v13 (malloc_idvs), raw_vertex_id = r59 = IDVS.VERTEX_OFFSET + vtx/index. */
        idx = nir_load_raw_vertex_id(b);
    }

    nir_def *byte_off = nullptr;
    if (layout.stride == 0u) {
        byte_off = nir_imm_int(b, static_cast<int>(attr.offset));
    } else {
        nir_def *scaled = (layout.stride == 1u) ? idx : nir_imul_imm(b, idx, layout.stride);
        byte_off = (attr.offset == 0u) ? scaled : nir_iadd_imm(b, scaled, static_cast<int>(attr.offset));
    }

    const uint32_t eff_align = max_pow2_align(layout.stride, attr.offset);
    struct _nir_bindless_resource_ir3_indices bidx{};
    bidx.desc_set = NM_MALI_SRT_TABLE_STAGE0;
    nir_def *buf = _nir_build_bindless_resource_ir3(
        b, 32, nir_imm_int(b, static_cast<int>(attr.buffer_index)), bidx);

    nir_def *raw_ch[4] = {};
    uint32_t fmt_nc = 0u;
    bool src_is_float = true;
    bool src_is_sint = false;

    auto load_8bit = [&](uint32_t nc, bool is_signed, bool is_norm, bool bgra_swizzle) {
        fmt_nc = nc;
        src_is_float = is_norm;
        src_is_sint = is_signed;
        nir_def *vals[4] = {};
        if (nc == 4u && eff_align >= 4u) {
            nir_def *w = load_vtx_ssbo(b, buf, byte_off, 0u, 1u, 32u, eff_align);
            for (uint32_t c = 0u; c < 4u; ++c) {
                vals[c] = is_signed ? nir_extract_i8_imm(b, w, c) : nir_extract_u8_imm(b, w, c);
            }
        } else if (nc == 2u && eff_align >= 2u) {
            nir_def *h = nir_u2u32(b, load_vtx_ssbo(b, buf, byte_off, 0u, 1u, 16u, eff_align));
            for (uint32_t c = 0u; c < 2u; ++c) {
                vals[c] = is_signed ? nir_extract_i8_imm(b, h, c) : nir_extract_u8_imm(b, h, c);
            }
        } else {
            for (uint32_t c = 0u; c < nc; ++c) {
                nir_def *b8 = load_vtx_ssbo(b, buf, byte_off, c, 1u, 8u, eff_align);
                vals[c] = is_signed ? nir_i2i32(b, b8) : nir_u2u32(b, b8);
            }
        }
        for (uint32_t c = 0u; c < nc; ++c) {
            if (is_norm) {
                if (is_signed) {
                    raw_ch[c] = nir_fmax(b, nir_fmul_imm(b, nir_i2f32(b, vals[c]), 1.0f / 127.0f),
                                         nir_imm_float(b, -1.0f));
                } else {
                    raw_ch[c] = nir_fmul_imm(b, nir_u2f32(b, vals[c]), 1.0f / 255.0f);
                }
            } else {
                raw_ch[c] = vals[c];
            }
        }
        if (bgra_swizzle && nc == 4u) {
            std::swap(raw_ch[0], raw_ch[2]);
        }
    };

    auto load_16bit = [&](uint32_t nc, bool is_half, bool is_signed, bool is_norm) {
        fmt_nc = nc;
        src_is_float = is_half || is_norm;
        src_is_sint = is_signed;
        nir_def *h16[4] = {};
        if (nc == 4u && eff_align >= 4u) {
            nir_def *v2 = load_vtx_ssbo(b, buf, byte_off, 0u, 2u, 32u, eff_align);
            nir_def *w0 = nir_channel(b, v2, 0);
            nir_def *w1 = nir_channel(b, v2, 1);
            h16[0] = nir_unpack_32_2x16_split_x(b, w0);
            h16[1] = nir_unpack_32_2x16_split_y(b, w0);
            h16[2] = nir_unpack_32_2x16_split_x(b, w1);
            h16[3] = nir_unpack_32_2x16_split_y(b, w1);
        } else if (nc == 3u && eff_align >= 4u) {
            nir_def *w0 = load_vtx_ssbo(b, buf, byte_off, 0u, 1u, 32u, eff_align);
            h16[0] = nir_unpack_32_2x16_split_x(b, w0);
            h16[1] = nir_unpack_32_2x16_split_y(b, w0);
            h16[2] = load_vtx_ssbo(b, buf, byte_off, 4u, 1u, 16u, eff_align);
        } else if (nc == 2u && eff_align >= 4u) {
            nir_def *w0 = load_vtx_ssbo(b, buf, byte_off, 0u, 1u, 32u, eff_align);
            h16[0] = nir_unpack_32_2x16_split_x(b, w0);
            h16[1] = nir_unpack_32_2x16_split_y(b, w0);
        } else {
            for (uint32_t c = 0u; c < nc; ++c) {
                h16[c] = load_vtx_ssbo(b, buf, byte_off, c * 2u, 1u, 16u, eff_align);
            }
        }
        for (uint32_t c = 0u; c < nc; ++c) {
            if (is_half) {
                raw_ch[c] = nir_f2f32(b, h16[c]);
            } else if (is_norm) {
                if (is_signed) {
                    raw_ch[c] = nir_fmax(b, nir_fmul_imm(b, nir_i2f32(b, nir_i2i32(b, h16[c])), 1.0f / 32767.0f),
                                         nir_imm_float(b, -1.0f));
                } else {
                    raw_ch[c] = nir_fmul_imm(b, nir_u2f32(b, nir_u2u32(b, h16[c])), 1.0f / 65535.0f);
                }
            } else {
                raw_ch[c] = is_signed ? nir_i2i32(b, h16[c]) : nir_u2u32(b, h16[c]);
            }
        }
    };

    auto load_32bit = [&](uint32_t nc, bool is_float, bool is_signed) {
        fmt_nc = nc;
        src_is_float = is_float;
        src_is_sint = is_signed;
        nir_def *v = load_vtx_ssbo(b, buf, byte_off, 0u, nc, 32u, eff_align);
        for (uint32_t c = 0u; c < nc; ++c) {
            raw_ch[c] = (nc == 1u) ? v : nir_channel(b, v, c);
        }
    };

    switch (attr.format) {
        case NM_VTX_FMT_UCHAR:          load_8bit(1u, false, false, false); break;
        case NM_VTX_FMT_UCHAR2:         load_8bit(2u, false, false, false); break;
        case NM_VTX_FMT_UCHAR3:         load_8bit(3u, false, false, false); break;
        case NM_VTX_FMT_UCHAR4:         load_8bit(4u, false, false, false); break;
        case NM_VTX_FMT_CHAR:           load_8bit(1u, true,  false, false); break;
        case NM_VTX_FMT_CHAR2:          load_8bit(2u, true,  false, false); break;
        case NM_VTX_FMT_CHAR3:          load_8bit(3u, true,  false, false); break;
        case NM_VTX_FMT_CHAR4:          load_8bit(4u, true,  false, false); break;
        case NM_VTX_FMT_UCHAR_NORM:     load_8bit(1u, false, true,  false); break;
        case NM_VTX_FMT_UCHAR2_NORM:    load_8bit(2u, false, true,  false); break;
        case NM_VTX_FMT_UCHAR3_NORM:    load_8bit(3u, false, true,  false); break;
        case NM_VTX_FMT_UCHAR4_NORM:    load_8bit(4u, false, true,  false); break;
        case NM_VTX_FMT_CHAR_NORM:      load_8bit(1u, true,  true,  false); break;
        case NM_VTX_FMT_CHAR2_NORM:     load_8bit(2u, true,  true,  false); break;
        case NM_VTX_FMT_CHAR3_NORM:     load_8bit(3u, true,  true,  false); break;
        case NM_VTX_FMT_CHAR4_NORM:     load_8bit(4u, true,  true,  false); break;
        case NM_VTX_FMT_UCHAR4_NORM_BGRA: load_8bit(4u, false, true, true); break;

        case NM_VTX_FMT_USHORT:         load_16bit(1u, false, false, false); break;
        case NM_VTX_FMT_USHORT2:        load_16bit(2u, false, false, false); break;
        case NM_VTX_FMT_USHORT3:        load_16bit(3u, false, false, false); break;
        case NM_VTX_FMT_USHORT4:        load_16bit(4u, false, false, false); break;
        case NM_VTX_FMT_SHORT:          load_16bit(1u, false, true,  false); break;
        case NM_VTX_FMT_SHORT2:         load_16bit(2u, false, true,  false); break;
        case NM_VTX_FMT_SHORT3:         load_16bit(3u, false, true,  false); break;
        case NM_VTX_FMT_SHORT4:         load_16bit(4u, false, true,  false); break;
        case NM_VTX_FMT_USHORT_NORM:    load_16bit(1u, false, false, true); break;
        case NM_VTX_FMT_USHORT2_NORM:   load_16bit(2u, false, false, true); break;
        case NM_VTX_FMT_USHORT3_NORM:   load_16bit(3u, false, false, true); break;
        case NM_VTX_FMT_USHORT4_NORM:   load_16bit(4u, false, false, true); break;
        case NM_VTX_FMT_SHORT_NORM:     load_16bit(1u, false, true,  true); break;
        case NM_VTX_FMT_SHORT2_NORM:    load_16bit(2u, false, true,  true); break;
        case NM_VTX_FMT_SHORT3_NORM:    load_16bit(3u, false, true,  true); break;
        case NM_VTX_FMT_SHORT4_NORM:    load_16bit(4u, false, true,  true); break;
        case NM_VTX_FMT_HALF:           load_16bit(1u, true,  false, false); break;
        case NM_VTX_FMT_HALF2:          load_16bit(2u, true,  false, false); break;
        case NM_VTX_FMT_HALF3:          load_16bit(3u, true,  false, false); break;
        case NM_VTX_FMT_HALF4:          load_16bit(4u, true,  false, false); break;

        case NM_VTX_FMT_FLOAT:          load_32bit(1u, true,  false); break;
        case NM_VTX_FMT_FLOAT2:         load_32bit(2u, true,  false); break;
        case NM_VTX_FMT_FLOAT3:         load_32bit(3u, true,  false); break;
        case NM_VTX_FMT_FLOAT4:         load_32bit(4u, true,  false); break;
        case NM_VTX_FMT_INT:            load_32bit(1u, false, true);  break;
        case NM_VTX_FMT_INT2:           load_32bit(2u, false, true);  break;
        case NM_VTX_FMT_INT3:           load_32bit(3u, false, true);  break;
        case NM_VTX_FMT_INT4:           load_32bit(4u, false, true);  break;
        case NM_VTX_FMT_UINT:           load_32bit(1u, false, false); break;
        case NM_VTX_FMT_UINT2:          load_32bit(2u, false, false); break;
        case NM_VTX_FMT_UINT3:          load_32bit(3u, false, false); break;
        case NM_VTX_FMT_UINT4:          load_32bit(4u, false, false); break;

        case NM_VTX_FMT_UINT1010102_NORM: {
            fmt_nc = 4u;
            src_is_float = true;
            nir_def *w = load_vtx_ssbo(b, buf, byte_off, 0u, 1u, 32u, eff_align);
            raw_ch[0] = nir_fmul_imm(b, nir_u2f32(b, nir_iand_imm(b, w, 0x3FFu)), 1.0f / 1023.0f);
            raw_ch[1] = nir_fmul_imm(b, nir_u2f32(b, nir_iand_imm(b, nir_ushr_imm(b, w, 10u), 0x3FFu)), 1.0f / 1023.0f);
            raw_ch[2] = nir_fmul_imm(b, nir_u2f32(b, nir_iand_imm(b, nir_ushr_imm(b, w, 20u), 0x3FFu)), 1.0f / 1023.0f);
            raw_ch[3] = nir_fmul_imm(b, nir_u2f32(b, nir_ushr_imm(b, w, 30u)), 1.0f / 3.0f);
            break;
        }
        case NM_VTX_FMT_INT1010102_NORM: {
            fmt_nc = 4u;
            src_is_float = true;
            nir_def *w = load_vtx_ssbo(b, buf, byte_off, 0u, 1u, 32u, eff_align);
            nir_def *sx = nir_ishr_imm(b, nir_ishl_imm(b, w, 22u), 22u);
            nir_def *sy = nir_ishr_imm(b, nir_ishl_imm(b, w, 12u), 22u);
            nir_def *sz = nir_ishr_imm(b, nir_ishl_imm(b, w, 2u), 22u);
            nir_def *sw = nir_ishr_imm(b, w, 30u);
            raw_ch[0] = nir_fmax(b, nir_fmul_imm(b, nir_i2f32(b, sx), 1.0f / 511.0f), nir_imm_float(b, -1.0f));
            raw_ch[1] = nir_fmax(b, nir_fmul_imm(b, nir_i2f32(b, sy), 1.0f / 511.0f), nir_imm_float(b, -1.0f));
            raw_ch[2] = nir_fmax(b, nir_fmul_imm(b, nir_i2f32(b, sz), 1.0f / 511.0f), nir_imm_float(b, -1.0f));
            raw_ch[3] = nir_fmax(b, nir_i2f32(b, sw), nir_imm_float(b, -1.0f));
            break;
        }
        case NM_VTX_FMT_FLOAT_RG11B10: {
            fmt_nc = 3u;
            src_is_float = true;
            nir_def *w = load_vtx_ssbo(b, buf, byte_off, 0u, 1u, 32u, eff_align);
            raw_ch[0] = decode_r11g11b10_comp(b, nir_iand_imm(b, w, 0x7FFu), 6u);
            raw_ch[1] = decode_r11g11b10_comp(b, nir_iand_imm(b, nir_ushr_imm(b, w, 11u), 0x7FFu), 6u);
            raw_ch[2] = decode_r11g11b10_comp(b, nir_ushr_imm(b, w, 22u), 5u);
            break;
        }
        case NM_VTX_FMT_FLOAT_RGB9E5: {
            fmt_nc = 3u;
            src_is_float = true;
            nir_def *w = load_vtx_ssbo(b, buf, byte_off, 0u, 1u, 32u, eff_align);
            nir_def *exp5 = nir_ushr_imm(b, w, 27u);
            /* scale = 2^(exp5 - 15 - 9) = 2^(exp5 - 24); in IEEE f32 exponent = exp5 + 127 - 24 = exp5 + 103. */
            nir_def *scale = nir_ishl_imm(b, nir_iadd_imm(b, exp5, 103), 23u);
            raw_ch[0] = nir_fmul(b, nir_u2f32(b, nir_iand_imm(b, w, 0x1FFu)), scale);
            raw_ch[1] = nir_fmul(b, nir_u2f32(b, nir_iand_imm(b, nir_ushr_imm(b, w, 9u), 0x1FFu)), scale);
            raw_ch[2] = nir_fmul(b, nir_u2f32(b, nir_iand_imm(b, nir_ushr_imm(b, w, 18u), 0x1FFu)), scale);
            break;
        }
        default: {
            fmt_nc = 0u;
            break;
        }
    }

    nir_def *out_ch[4] = {};
    for (unsigned i = 0u; i < dst_nc; ++i) {
        const uint32_t ch = comp_off + i;
        if (ch < fmt_nc && raw_ch[ch]) {
            nir_def *v = raw_ch[ch];
            if (dst_is_float) {
                if (!src_is_float) {
                    v = src_is_sint ? nir_i2f32(b, v) : nir_u2f32(b, v);
                }
                if (dst_bs == 16u) v = nir_f2f16(b, v);
            } else {
                if (src_is_float) {
                    v = dst_is_sint ? nir_f2i32(b, v) : nir_f2u32(b, v);
                }
                if (dst_bs == 16u) v = dst_is_sint ? nir_i2i16(b, v) : nir_u2u16(b, v);
                else if (dst_bs == 8u) v = dst_is_sint ? nir_i2i8(b, v) : nir_u2u8(b, v);
            }
            out_ch[i] = v;
        } else {
            out_ch[i] = make_vtx_default_comp(b, ch, dst_is_float, dst_bs);
        }
    }

    nir_def *res_vec = (dst_nc == 1u) ? out_ch[0] : nir_vec(b, out_ch, dst_nc);
    nir_def_rewrite_uses(&intr->def, res_vec);
    nir_instr_remove(&intr->instr);
    return true;
}

/* ---------------- FS Varying Slot Remapping by stage_io_tag ---------------- */

struct FsVaryingRemapCtx {
    const std::unordered_map<uint32_t, std::string> *fs_slot_to_tag = nullptr;
    const std::unordered_map<std::string, uint32_t> *vs_tag_to_slot = nullptr;
};

/* Remaps FS load_interpolated_input / load_input VARYING_SLOT_VARn to the exact slot emitted
 * by the linked VS for the matching AIR stage_io_tag (e.g. generated(11texcoord0_0Dv2_f)).
 * Any tagged FS varying not produced by the linked VS is replaced with zero so pan_varying_layout
 * never indexes unallocated varying memory. */
bool remap_fs_varyings_to_vs_tags(nir_builder *b, nir_intrinsic_instr *intr, void *data) {
    if (intr->intrinsic != nir_intrinsic_load_interpolated_input &&
        intr->intrinsic != nir_intrinsic_load_input) {
        return false;
    }
    nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
    if (sem.location < VARYING_SLOT_VAR0) return false;

    const auto *ctx = static_cast<const FsVaryingRemapCtx *>(data);
    if (!ctx || !ctx->fs_slot_to_tag || !ctx->vs_tag_to_slot || ctx->vs_tag_to_slot->empty()) {
        return false;
    }

    auto fit = ctx->fs_slot_to_tag->find(sem.location);
    if (fit == ctx->fs_slot_to_tag->end() || fit->second.empty()) {
        return false;
    }

    auto vit = ctx->vs_tag_to_slot->find(fit->second);
    if (vit == ctx->vs_tag_to_slot->end()) {
        b->cursor = nir_before_instr(&intr->instr);
        nir_def *z = nir_imm_zero(b, intr->def.num_components, intr->def.bit_size);
        nir_def_rewrite_uses(&intr->def, z);
        nir_instr_remove(&intr->instr);
        return true;
    }

    const uint32_t new_slot = vit->second;
    if (new_slot == sem.location) return false;

    sem.location = new_slot;
    nir_intrinsic_set_io_semantics(intr, sem);
    nir_intrinsic_set_base(intr, static_cast<int>(new_slot - VARYING_SLOT_VAR0));
    return true;
}

/* Upstream air_to_nir.cpp:6187-6200 widens ALL <32-bit VS outputs (half, half2..4, short, char, bool)
 * to 32-bit (float32/int32/uint32) before store_output, while smooth/noperspective FS inputs remain
 * 16-bit (float16) in air_to_nir.cpp:1970-1976. On Mali Valhall (PAN_ARCH=13), pan_nir_lower_fs_inputs.c:127
 * sets load_var_buf_pan.src_type = dest_type, causing LD_VAR_BUF_IMM.f16 to read the low 16 bits of a
 * 32-bit float32 varying buffer (e.g. RenderBox path_exterior_fragment VAR3 +1.0f=0x3f800000 -> 0x0000=0.0h!).
 * Widen sub-32-bit FS generic varying loads to 32-bit and narrow back immediately to match the VS layout. */
bool widen_fs_sub32_varying_loads(nir_builder *b, nir_intrinsic_instr *intr, void *) {
    if (intr->intrinsic != nir_intrinsic_load_interpolated_input &&
        intr->intrinsic != nir_intrinsic_load_input) {
        return false;
    }
    if (intr->def.bit_size >= 32u) return false;
    const nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
    if (sem.location < VARYING_SLOT_VAR0) return false;

    const unsigned orig_bs = intr->def.bit_size;
    const unsigned nc = intr->def.num_components;
    const nir_alu_type orig_ty = nir_intrinsic_dest_type(intr);
    const nir_alu_type base_ty = nir_alu_type_get_base_type(orig_ty);

    nir_alu_type wide_ty = nir_type_uint32;
    if (base_ty == nir_type_float) {
        wide_ty = nir_type_float32;
    } else if (base_ty == nir_type_int) {
        wide_ty = nir_type_int32;
    } else {
        wide_ty = nir_type_uint32;
    }

    b->cursor = nir_before_instr(&intr->instr);
    nir_intrinsic_instr *wide = nir_intrinsic_instr_create(b->shader, intr->intrinsic);
    wide->num_components = nc;
    const unsigned nsrcs = nir_intrinsic_infos[intr->intrinsic].num_srcs;
    for (unsigned s = 0u; s < nsrcs; ++s) {
        wide->src[s] = nir_src_for_ssa(intr->src[s].ssa);
    }
    nir_intrinsic_copy_const_indices(wide, intr);
    nir_intrinsic_set_dest_type(wide, wide_ty);
    nir_def_init(&wide->instr, &wide->def, nc, 32u);
    nir_builder_instr_insert(b, &wide->instr);

    nir_def *narrow = nullptr;
    if (base_ty == nir_type_float) {
        narrow = (orig_bs == 16u) ? nir_f2f16(b, &wide->def) : &wide->def;
    } else if (base_ty == nir_type_int) {
        if (orig_bs == 16u) narrow = nir_i2i16(b, &wide->def);
        else if (orig_bs == 8u) narrow = nir_i2i8(b, &wide->def);
        else if (orig_bs == 1u) narrow = nir_i2b(b, &wide->def);
        else narrow = &wide->def;
    } else {
        if (orig_bs == 16u) narrow = nir_u2u16(b, &wide->def);
        else if (orig_bs == 8u) narrow = nir_u2u8(b, &wide->def);
        else if (orig_bs == 1u) narrow = nir_i2b(b, &wide->def);
        else narrow = &wide->def;
    }

    nir_def_rewrite_uses(&intr->def, narrow);
    nir_instr_remove(&intr->instr);
    return true;
}

/* Defensive guard: if a linked VS varying_layout does not contain a generic VARYING_SLOT_VARn
 * referenced by the FS (e.g. untagged mismatched pair), replace the load with zero instead of
 * letting pan_nir_lower_fs_inputs dereference a NULL pan_varying_slot. */
bool zero_missing_fs_varyings(nir_builder *b, nir_intrinsic_instr *intr, void *data) {
    if (intr->intrinsic != nir_intrinsic_load_interpolated_input &&
        intr->intrinsic != nir_intrinsic_load_input) {
        return false;
    }
    const nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
    if (sem.location < VARYING_SLOT_VAR0) return false;
    const auto *layout = static_cast<const struct pan_varying_layout *>(data);
    if (!layout) return false;
    if (pan_varying_layout_find_slot(layout, static_cast<gl_varying_slot>(sem.location)) != nullptr) {
        return false;
    }
    b->cursor = nir_before_instr(&intr->instr);
    nir_def *z = nir_imm_zero(b, intr->def.num_components, intr->def.bit_size);
    nir_def_rewrite_uses(&intr->def, z);
    nir_instr_remove(&intr->instr);
    return true;
}

} // namespace

NmMaliCompileResult nm_mali_compile_air_module(const nm::air::AirModule &mod,
                                               const nm::air::AirEntryPointMeta &entry,
                                               const NmMaliCompileOptions &opts) {
    NmMaliCompileResult res{};
    ensure_glsl_types_initialized();

    const unsigned arch = pan_arch(opts.gpu_id);
    if (arch < 9u || arch > 14u) {
        res.status = NM_MALI_ERR_UNSUPPORTED_GPU;
        res.error_detail = "GPU ID 0x" + std::to_string(opts.gpu_id) +
                           " resolves to unsupported Mali arch " + std::to_string(arch);
        return res;
    }

    const struct pan_model *model =
        pan_get_model(opts.gpu_id, opts.gpu_variant, opts.core_count, opts.gpu_features);
    if (!model) {
        res.status = NM_MALI_ERR_UNSUPPORTED_GPU;
        res.error_detail = "pan_get_model() returned NULL for gpu_id";
        return res;
    }

    const mesa_shader_stage stage = air_stage_to_mesa(entry.stage);
    if (stage == MESA_SHADER_NONE) {
        res.status = NM_MALI_ERR_INVALID_ARG;
        res.error_detail = "Entry point stage is not Vertex/Fragment/Compute";
        return res;
    }

    const nir_shader_compiler_options *nir_opts =
        pan_get_nir_shader_compiler_options(arch, stage, false);
    if (!nir_opts) {
        res.status = NM_MALI_ERR_UNSUPPORTED_GPU;
        res.error_detail = "pan_get_nir_shader_compiler_options() returned NULL";
        return res;
    }

    /* Step 1: Apple AIR -> Mesa NIR (using upstream air_to_nir.cpp 100% unmodified via zero-ir3 shim). */
    nm::air::LoweringOptions air_opts = opts.air_opts;
    air_opts.allow_fp16 = opts.allow_fp16;
    air_opts.bindless = true;
    air_opts.fs_desc_set_1 = opts.fs_desc_set_1;
    air_opts.tier2_argbuf = opts.tier2_argbuf;
    if (!opts.named_func_constants.empty()) {
        for (const auto &nfc : opts.named_func_constants) {
            for (const auto &fc : mod.func_constants) {
                if (fc.user_name == nfc.name) {
                    nm::air::FuncConstBinding v = nfc.binding;
                    v.index = fc.index;
                    if (v.type == 0u) v.type = nm::air::encode_air_fc_type_str(fc.type_name);
                    air_opts.func_constants[fc.index] = v;
                }
            }
        }
    }
    if (opts.zero_unspecified_func_constants) {
        for (const auto &fc : mod.func_constants) {
            if (air_opts.func_constants.find(fc.index) == air_opts.func_constants.end()) {
                nm::air::FuncConstBinding v{};
                v.index = fc.index;
                v.type = nm::air::encode_air_fc_type_str(fc.type_name);
                v.size = 16u;
                air_opts.func_constants[fc.index] = v;
            }
        }
    }

    /* Serialize Mesa NIR + Panfrost Valhall compiler calls across threads (matches panvk compiler_lock). */
    std::lock_guard<std::mutex> mesa_compiler_guard(g_mesa_compiler_mu);

    struct ir3_compiler shim_compiler{nir_opts};
    const auto t0 = std::chrono::steady_clock::now();
    nm::air::NirBuildOutput built = nm::air::lower_air_to_nir(&shim_compiler, mod, entry, air_opts);
    const auto t1 = std::chrono::steady_clock::now();
    res.air_to_nir_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    res.air_status = built.status;
    res.air_meta = std::move(built.meta);

    if (built.status != NM_AIR_OK || !built.nir) {
        res.status = NM_MALI_ERR_AIR_LOWER_FAILED;
        res.error_detail = built.error_detail.empty()
                               ? ("AIR->NIR lowering failed with status " + std::to_string(built.status))
                               : built.error_detail;
        if (built.nir) ralloc_free(built.nir);
        return res;
    }

    nir_shader *nir = built.nir;
    const auto t2 = std::chrono::steady_clock::now();

    /* Step 1b: Early driver canonicalization & SSA promotion (before pan_preprocess_nir). */
    nir_opt_deref(nir);
    nir_opt_copy_prop_vars(nir);
    nir_opt_dead_write_vars(nir);
    nir_split_var_copies(nir);
    nir_lower_var_copies(nir);
    nir_opt_combine_stores(nir, nir_var_all);
    nir_lower_vars_to_ssa(nir);
    nir_remove_dead_variables(nir, nir_var_function_temp, nullptr);

    if (stage == MESA_SHADER_VERTEX || stage == MESA_SHADER_FRAGMENT) {
        nir_lower_io_vars_to_temporaries(nir, nir_shader_get_entrypoint(nir), nir_var_shader_out);
        nir_lower_global_vars_to_local(nir);
        nir_split_var_copies(nir);
        nir_lower_var_copies(nir);
        nir_lower_vars_to_ssa(nir);
    }

    nir_lower_system_values(nir);
    if (stage == MESA_SHADER_COMPUTE) {
        nir_lower_compute_system_values_options cs_opts{};
        cs_opts.has_base_workgroup_id = true;
        cs_opts.has_base_global_invocation_id = true;
        cs_opts.has_global_size = true;
        nir_lower_compute_system_values(nir, &cs_opts);
    }
    if (stage == MESA_SHADER_FRAGMENT) {
        nir_lower_wpos_center(nir);
    }

    for (int iter = 0; iter < 6; ++iter) {
        bool progress = false;
        progress |= nir_opt_copy_prop(nir);
        progress |= nir_opt_constant_folding(nir);
        progress |= nir_opt_algebraic(nir);
        progress |= nir_opt_intrinsics(nir);
        progress |= nir_opt_dce(nir);
        progress |= nir_opt_cse(nir);
        progress |= nir_opt_dead_cf(nir);
        progress |= nir_opt_if(nir, nir_opt_if_optimize_phi_true_false);
        progress |= nir_opt_remove_phis(nir);
        progress |= nir_opt_undef(nir);
        if (!progress) break;
    }

    if (!exec_list_is_empty(&nir_shader_get_entrypoint(nir)->locals)) {
        nir_lower_indirect_derefs_to_if_else_trees(nir, nir_var_function_temp, 128);
        nir_lower_vars_to_ssa(nir);
        nir_remove_dead_variables(nir, nir_var_function_temp, nullptr);
    }

    if (stage == MESA_SHADER_VERTEX || stage == MESA_SHADER_FRAGMENT) {
        nir_lower_io(nir, static_cast<nir_variable_mode>(nir_var_shader_in | nir_var_shader_out),
                     mali_glsl_type_size, nir_lower_io_use_interpolated_input_intrinsics);
        if (stage == MESA_SHADER_VERTEX) {
            VsVertexLowerCtx vctx{&opts.vertex_desc};
            nir_shader_intrinsics_pass(nir, lower_vs_vertex_attributes_to_ssbo,
                                       nir_metadata_control_flow, &vctx);
        } else if (stage == MESA_SHADER_FRAGMENT) {
            if (!opts.linked_vs_output_tags.empty()) {
                std::unordered_map<std::string, uint32_t> vs_tag_to_slot;
                vs_tag_to_slot.reserve(opts.linked_vs_output_tags.size());
                for (const auto &vt : opts.linked_vs_output_tags) {
                    if (!vt.tag.empty() && vt.slot >= VARYING_SLOT_VAR0) {
                        vs_tag_to_slot[vt.tag] = vt.slot;
                    }
                }
                FsVaryingRemapCtx fctx{&res.air_meta.input_name_by_slot, &vs_tag_to_slot};
                nir_shader_intrinsics_pass(nir, remap_fs_varyings_to_vs_tags,
                                           nir_metadata_control_flow, &fctx);
            }
            nir_shader_intrinsics_pass(nir, widen_fs_sub32_varying_loads,
                                       nir_metadata_control_flow, nullptr);
            /* M4 #85: Lower [[point_coord]] (VARYING_SLOT_PNTC) to nir_load_point_coord -> LD_VAR_SPECIAL.point. */
            nir_shader_intrinsics_pass(nir, lower_fs_point_coord_to_sysval,
                                       nir_metadata_control_flow, nullptr);

            /* M4 #27: Lower VS [[clip_distance]] planes via nir_lower_clip_fs (Valhall has no HW clip planes). */
            uint32_t fs_clip_cnt = std::min<uint32_t>(opts.linked_vs_clip_distance_array_size, 8u);
            if (fs_clip_cnt == 0u &&
                opts.linked_vs_varying_layout &&
                opts.linked_vs_varying_layout_size == sizeof(struct pan_varying_layout)) {
                struct pan_varying_layout tmp_vl{};
                std::memcpy(&tmp_vl, opts.linked_vs_varying_layout, sizeof(tmp_vl));
                const struct pan_varying_slot *c1 =
                    pan_varying_layout_find_slot(&tmp_vl, VARYING_SLOT_CLIP_DIST1);
                const struct pan_varying_slot *c0 =
                    pan_varying_layout_find_slot(&tmp_vl, VARYING_SLOT_CLIP_DIST0);
                if (c1 && c1->ncomps > 0u) {
                    fs_clip_cnt = 4u + std::min<uint32_t>(4u, c1->ncomps);
                } else if (c0 && c0->ncomps > 0u) {
                    fs_clip_cnt = std::min<uint32_t>(4u, c0->ncomps);
                }
            }
            if (fs_clip_cnt > 0u) {
                FsMaxBaseCtx base_ctx{};
                nir_shader_intrinsics_pass(nir, scan_fs_max_input_base,
                                           nir_metadata_all, &base_ctx);
                if (base_ctx.max_base_plus1 > nir->num_inputs) {
                    nir->num_inputs = base_ctx.max_base_plus1;
                }
                const uint32_t ucp_mask = (1u << fs_clip_cnt) - 1u;
                nir_lower_clip_fs(nir, ucp_mask, /*use_clipdist_array=*/false, /*use_load_interp=*/true);
                FsClipFixupCtx clip_fix{fs_clip_cnt};
                nir_shader_intrinsics_pass(nir, fixup_fs_clip_distance_loads,
                                           nir_metadata_control_flow, &clip_fix);
            }
        }
        nir_opt_copy_prop(nir);
        nir_opt_constant_folding(nir);
        nir_opt_dce(nir);
    }

    nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
    nir_validate_shader(nir, "after_air_to_nir_early");

    if (opts.capture_nir) {
        res.nir_pre_pan_text = nir_to_string(nir);
    }

    /* Step 2: pan_preprocess_nir() */
    pan_preprocess_nir(nir, arch);

    /* Step 3: Mali Valhall SRT descriptor lowering (bindless_resource_ir3 -> pan_res_handle),
     * bindless_image_* -> Valhall image_*, and native LD_TILE framebuffer fetch lowering. */
    for (const auto &is : res.air_meta.inline_samplers) {
        if (is.desc_slot >= NM_SRT_DUMMY_SAMPLER_SLOT) {
            res.status = NM_MALI_ERR_DESCRIPTOR_LOWER_FAILED;
            res.error_detail = "Inline constexpr sampler slot " + std::to_string(is.desc_slot) +
                               " collides with reserved dummy sampler slot " +
                               std::to_string(NM_SRT_DUMMY_SAMPLER_SLOT);
            ralloc_free(nir);
            return res;
        }
    }
    SrtLowerCtx srt_ctx{};
    nir_shader_intrinsics_pass(nir, lower_bindless_ir3_to_valhall_srt,
                               nir_metadata_control_flow, &srt_ctx);
    if (srt_ctx.has_error) {
        res.status = NM_MALI_ERR_DESCRIPTOR_LOWER_FAILED;
        res.error_detail = srt_ctx.error_detail;
        ralloc_free(nir);
        return res;
    }
    nir_shader_intrinsics_pass(nir, lower_bindless_image_to_valhall,
                               nir_metadata_control_flow, nullptr);
    uint32_t effective_fb_fetch_mask = 0u;
    if (stage == MESA_SHADER_FRAGMENT && res.air_meta.fb_fetch_mask != 0u) {
        FbFetchLowerCtx fb_ctx{res.air_meta.fb_fetch_mask, opts.fs_color_attachment_mask, 0u};
        nir_shader_tex_pass(nir, lower_fb_fetch_to_valhall_tile,
                            nir_metadata_control_flow, &fb_ctx);
        effective_fb_fetch_mask = fb_ctx.effective_fb_fetch_mask;
    }
    if (stage == MESA_SHADER_FRAGMENT && (opts.fs_color_attachment_mask & 0xFFu) != 0xFFu) {
        uint32_t att_mask = opts.fs_color_attachment_mask;
        nir_shader_intrinsics_pass(nir, prune_unbound_fs_color_outputs,
                                   nir_metadata_control_flow, &att_mask);
    }
    TexNormCtx tex_norm_ctx{};
    for (const auto &binfo : res.air_meta.bindings) {
        if (binfo.kind == NM_AIR_BIND_TEXTURE && binfo.tex_dim == 4u && binfo.metal_index < 128u) {
            tex_norm_ctx.cube_binding_mask[binfo.metal_index >> 6] |= (1ULL << (binfo.metal_index & 63u));
        }
    }
    nir_shader_tex_pass(nir, normalize_tex_handles_for_valhall,
                        nir_metadata_control_flow, &tex_norm_ctx);
    if (tex_norm_ctx.has_dynamic_cube_txf) {
        tex_norm_ctx.cube_txf_tex_mask[0] |= tex_norm_ctx.cube_binding_mask[0];
        tex_norm_ctx.cube_txf_tex_mask[1] |= tex_norm_ctx.cube_binding_mask[1];
    }
    if (tex_norm_ctx.uses_dummy_sampler) {
        srt_ctx.table_mask |= (1u << NM_MALI_SRT_TABLE_STAGE0);
        if (srt_ctx.max_slot[NM_MALI_SRT_TABLE_STAGE0] < NM_SRT_DUMMY_SAMPLER_SLOT + 1u) {
            srt_ctx.max_slot[NM_MALI_SRT_TABLE_STAGE0] = NM_SRT_DUMMY_SAMPLER_SLOT + 1u;
        }
    }

    StorageTexCtx storage_tex_ctx{};
    nir_shader_intrinsics_pass(nir, collect_storage_tex_usage,
                               nir_metadata_all, &storage_tex_ctx);
    if (storage_tex_ctx.has_dynamic_storage_tex || tex_norm_ctx.has_dynamic_sampled_tex) {
        for (const auto &binfo : res.air_meta.bindings) {
            if (binfo.kind != NM_AIR_BIND_TEXTURE) continue;
            const uint32_t k = binfo.metal_index;
            if (k >= 128u) continue;
            if (storage_tex_ctx.has_dynamic_storage_tex &&
                (binfo.access & NM_AIR_ACCESS_WRITE) != 0u) {
                storage_tex_ctx.storage_tex_mask[k >> 6] |= (1ULL << (k & 63u));
            }
            if (tex_norm_ctx.has_dynamic_sampled_tex &&
                (binfo.access & NM_AIR_ACCESS_READ) != 0u) {
                tex_norm_ctx.sampled_tex_mask[k >> 6] |= (1ULL << (k & 63u));
            }
        }
    }
    const uint64_t dual_mask0 = storage_tex_ctx.storage_tex_mask[0] & tex_norm_ctx.sampled_tex_mask[0];
    const uint64_t dual_mask1 = storage_tex_ctx.storage_tex_mask[1] & tex_norm_ctx.sampled_tex_mask[1];
    if ((dual_mask0 | dual_mask1) != 0ULL && !opts.fs_desc_set_1) {
        DualUseRedirectCtx dual_ctx{{dual_mask0, dual_mask1}, &srt_ctx};
        nir_shader_intrinsics_pass(nir, redirect_dual_use_storage_to_table1,
                                   nir_metadata_control_flow, &dual_ctx);
    }

    bool early_uses_threads_per_grid = false;
    if (stage == MESA_SHADER_COMPUTE) {
        nir_shader_intrinsics_pass(nir, lower_early_cs_global_size,
                                   nir_metadata_control_flow, &early_uses_threads_per_grid);
    }

    nir_opt_copy_prop(nir);
    nir_opt_constant_folding(nir);
    nir_opt_dce(nir);
    nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

    bool nir_uses_fp16 = false;
    bool nir_uses_global = false;
    scan_nir_features(nir, nir_uses_fp16, nir_uses_global);

    uint32_t fs_nopersp_mask = 0u;
    if (stage == MESA_SHADER_FRAGMENT) {
        fs_nopersp_mask = pan_nir_collect_noperspective_varyings_fs(nir);
    }

    /* Build pan_compile_inputs (using linked VS varying_layout on FS when supplied, else compact layout). */
    struct pan_compile_inputs pan_inputs{};
    pan_inputs.arch = arch;
    pan_inputs.model = model;
    pan_inputs.no_idvs = opts.no_idvs;
    pan_inputs.fau.promote_immediates = true;

    struct pan_varying_layout varying_layout{};
    if (stage == MESA_SHADER_VERTEX) {
        pan_varying_collect_formats(&varying_layout, nir, arch, false);
        pan_build_varying_layout_compact(&varying_layout, nir, arch);
        pan_inputs.varying_layout = &varying_layout;
    } else if (stage == MESA_SHADER_FRAGMENT) {
        if (opts.linked_vs_varying_layout &&
            opts.linked_vs_varying_layout_size == sizeof(struct pan_varying_layout)) {
            std::memcpy(&varying_layout, opts.linked_vs_varying_layout, sizeof(struct pan_varying_layout));
            if (nir_shader_intrinsics_pass(nir, zero_missing_fs_varyings,
                                           nir_metadata_control_flow, &varying_layout)) {
                nir_opt_dce(nir);
                nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
                fs_nopersp_mask = pan_nir_collect_noperspective_varyings_fs(nir);
            }
            pan_inputs.varying_layout = &varying_layout;
        } else {
            pan_varying_collect_formats(&varying_layout, nir, arch, false);
            pan_build_varying_layout_compact(&varying_layout, nir, arch);
            pan_inputs.varying_layout = &varying_layout;
        }
    }

    const uint32_t vs_clip_distance_array_size =
        (stage == MESA_SHADER_VERTEX)
            ? std::min<uint32_t>(nir->info.clip_distance_array_size, 8u)
            : 0u;

    /* Step 4: pan_postprocess_nir() */
    struct pan_shader_info pan_info{};
    pan_postprocess_nir(nir, &pan_inputs, &pan_info);

    /* Step 5: ONLY SYSVAL LOWERING between pan_postprocess_nir() and pan_shader_compile(). */
    SysvalLowerCtx sysval_ctx{};
    sysval_ctx.stage = stage;
    sysval_ctx.usage.uses_threads_per_grid = early_uses_threads_per_grid;
    nir_shader_intrinsics_pass(nir, lower_mali_sysvals,
                               nir_metadata_control_flow, &sysval_ctx);
    if (sysval_ctx.has_error) {
        res.status = NM_MALI_ERR_SYSVAL_LOWER_FAILED;
        res.error_detail = sysval_ctx.error_detail;
        ralloc_free(nir);
        return res;
    }
    sysval_ctx.usage.driver_fau_words = compute_reserved_fau_words(sysval_ctx);
    pan_inputs.fau.reserved = sysval_ctx.usage.driver_fau_words;

    if (opts.capture_nir) {
        res.nir_post_pan_text = nir_to_string(nir);
    }

    /* Step 6: pan_shader_compile() -> ARM 5th Gen Valhall machine code!
     * Round-11: Keep FAU 64-bit slot count strictly < 64 (<= 126 words) on Mali v13 / G925
     * so IDVS.FRAGMENT_FAU[63:56] never emits Count=0x40 (64). If immediate promotion fills
     * all 64 FAU slots (e.g. RenderBox uber_fragment), recompile with promote_immediates=false. */
    nir_shader *nir_retry = pan_inputs.fau.promote_immediates ? nir_shader_clone(nullptr, nir) : nullptr;
    struct pan_shader_info pan_info_retry = pan_info;
    struct util_dynarray binary{};
    util_dynarray_init(&binary, nullptr);
    pan_shader_compile(nir, &pan_inputs, &binary, &pan_info);

    if (nir_retry && pan_info.fau.count >= 127u) {
        util_dynarray_fini(&binary);
        util_dynarray_init(&binary, nullptr);
        pan_inputs.fau.promote_immediates = false;
        pan_info = pan_info_retry;
        pan_shader_compile(nir_retry, &pan_inputs, &binary, &pan_info);
        ralloc_free(nir);
        nir = nir_retry;
        nir_retry = nullptr;
    } else if (nir_retry) {
        ralloc_free(nir_retry);
        nir_retry = nullptr;
    }

    const size_t bin_size = util_dynarray_num_elements(&binary, uint8_t);
    const auto t3 = std::chrono::steady_clock::now();
    res.pan_compile_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();

    if (bin_size == 0) {
        util_dynarray_fini(&binary);
        ralloc_free(nir);
        res.status = NM_MALI_ERR_VALHALL_COMPILE_FAILED;
        res.error_detail = "pan_shader_compile produced empty Valhall binary";
        return res;
    }

    res.valhall_bytes.resize(bin_size);
    std::memcpy(res.valhall_bytes.data(), util_dynarray_element(&binary, uint8_t, 0), bin_size);
    util_dynarray_fini(&binary);
    ralloc_free(nir);

    nm::air::sha256_bytes(res.valhall_bytes.data(), res.valhall_bytes.size(), res.binary_sha256);

    /* Populate Mali Valhall v13 hardware reflection. */
    NmMaliReflection &refl = res.reflection;
    refl.gpu_id = opts.gpu_id;
    refl.arch = arch;
    refl.stage = air_stage_to_cabi(entry.stage);
    refl.model_name = model->name ? model->name : "Unknown";
    refl.binary_bytes = static_cast<uint32_t>(bin_size);
    refl.work_reg_count = pan_info.work_reg_count;
    refl.tls_size_bytes = pan_info.tls_size;
    refl.wls_size_bytes = pan_info.wls_size;
    refl.fau_word_count = pan_info.fau.count;
    pan_fau_foreach_imm(&pan_info.fau, i) {
        ++refl.fau_imm_count;
        refl.fau_imms.push_back(NmMaliFauImm{static_cast<uint32_t>(i), pan_info.fau.words[i].constant});
    }
    pan_fau_foreach_reloc(&pan_info.fau, i) { (void)i; ++refl.fau_reloc_count; }
    refl.preload_mask = pan_info.preload;
    refl.outputs_written = pan_info.outputs_written;
    refl.local_size[0] = res.air_meta.local_size[0];
    refl.local_size[1] = res.air_meta.local_size[1];
    refl.local_size[2] = res.air_meta.local_size[2];
    refl.srt_table_mask = srt_ctx.table_mask;
    for (int i = 0; i < 4; ++i) refl.srt_max_slot[i] = srt_ctx.max_slot[i];
    refl.storage_tex_mask[0] = storage_tex_ctx.storage_tex_mask[0];
    refl.storage_tex_mask[1] = storage_tex_ctx.storage_tex_mask[1];
    refl.sampled_tex_mask[0] = tex_norm_ctx.sampled_tex_mask[0];
    refl.sampled_tex_mask[1] = tex_norm_ctx.sampled_tex_mask[1];
    refl.cube_txf_tex_mask[0] = tex_norm_ctx.cube_txf_tex_mask[0] & ~tex_norm_ctx.cube_sampled_tex_mask[0];
    refl.cube_txf_tex_mask[1] = tex_norm_ctx.cube_txf_tex_mask[1] & ~tex_norm_ctx.cube_sampled_tex_mask[1];

    refl.uses_fp16 = nir_uses_fp16;
    refl.uses_bindless = res.air_meta.uses_bindless || (srt_ctx.table_mask != 0);
    refl.uses_dummy_sampler = tex_norm_ctx.uses_dummy_sampler;
    refl.uses_global_mem = nir_uses_global;
    refl.writes_global = pan_info.writes_global;
    refl.contains_barrier = pan_info.contains_barrier;
    refl.ftz_fp16 = pan_info.ftz_fp16;
    refl.ftz_fp32 = pan_info.ftz_fp32;
    refl.fs_noperspective_varyings = fs_nopersp_mask;
    refl.fs_fb_fetch_mask = effective_fb_fetch_mask;
    refl.inline_samplers = res.air_meta.inline_samplers;
    refl.sysvals = sysval_ctx.usage;

    if (stage == MESA_SHADER_COMPUTE) {
        refl.cs_allow_merging_workgroups = pan_info.cs.allow_merging_workgroups;
    } else if (stage == MESA_SHADER_VERTEX) {
        refl.vs_idvs = pan_info.vs.idvs;
        refl.vs_secondary_enable = pan_info.vs.secondary_enable;
        refl.vs_writes_point_size = pan_info.vs.writes_point_size;
        refl.vs_needs_extended_fifo = pan_info.vs.needs_extended_fifo;
        refl.vs_no_psiz_offset = pan_info.vs.no_psiz_offset;
        refl.vs_varyings_generic_size_B = pan_info.varyings.formats.generic_size_B;
        refl.vs_clip_distance_array_size = vs_clip_distance_array_size;
        refl.varying_layout_bytes.resize(sizeof(struct pan_varying_layout));
        std::memcpy(refl.varying_layout_bytes.data(), &pan_info.varyings.formats,
                    sizeof(struct pan_varying_layout));
        refl.vs_output_tags.clear();
        for (const auto &kv : res.air_meta.output_name_by_slot) {
            if (kv.first >= VARYING_SLOT_VAR0 && !kv.second.empty()) {
                refl.vs_output_tags.push_back(NmMaliVaryingTag{kv.first, kv.second});
            }
        }
        std::sort(refl.vs_output_tags.begin(), refl.vs_output_tags.end(),
                  [](const NmMaliVaryingTag &a, const NmMaliVaryingTag &b) {
                      return a.slot < b.slot;
                  });
    } else if (stage == MESA_SHADER_FRAGMENT) {
        refl.fs_can_early_z = pan_info.fs.can_early_z;
        refl.fs_can_fpk = pan_info.fs.can_fpk;
        refl.fs_can_discard = pan_info.fs.can_discard;
        refl.fs_writes_depth = pan_info.fs.writes_depth;
        refl.fs_writes_stencil = pan_info.fs.writes_stencil;
        refl.fs_writes_coverage = pan_info.fs.writes_coverage;
        refl.fs_reads_primitive_id = pan_info.fs.reads_primitive_id;
        refl.fs_sidefx = pan_info.fs.sidefx;
        refl.fs_uses_ld_var = pan_info.bifrost.uses_ld_var;
        refl.fs_uses_flat_shading = pan_info.bifrost.uses_flat_shading;
        refl.fs_reads_frag_coord = pan_info.fs.reads_frag_coord;
        for (int ri = 0; ri < 8; ++ri) {
            refl.fs_blend_src_type[ri] = static_cast<uint16_t>(pan_info.bifrost.blend[ri].type);
        }
        refl.fs_blend_src1_type = static_cast<uint16_t>(pan_info.bifrost.blend_src1_type);
    }

    copy_pipe_stats(refl.stats, pan_info.stats.valhall);
    if (stage == MESA_SHADER_VERTEX && pan_info.vs.idvs) {
        copy_pipe_stats(refl.stats_idvs_varying, pan_info.stats_idvs_varying.valhall);
    }

    if (opts.capture_disasm) {
        res.disasm_text = disassemble_valhall(res.valhall_bytes.data(), res.valhall_bytes.size(), opts.gpu_id);
    }
    if (opts.capture_stats) {
        res.stats_text = format_valhall_stats(arch, model, &pan_info);
    }

    res.status = NM_MALI_OK;
    return res;
}

NmMaliCompileResult nm_mali_compile_air_bytes(const uint8_t *bytes,
                                              size_t size,
                                              const std::string &entry_name,
                                              const NmMaliCompileOptions &opts) {
    NmMaliCompileResult res{};
    if (!bytes || size < 4u || entry_name.empty()) {
        res.status = NM_MALI_ERR_INVALID_ARG;
        res.error_detail = "Null/empty AIR bytes or empty entry_name";
        return res;
    }

    const uint8_t *bc_ptr = bytes;
    size_t bc_len = size;
    nm::air::MtlbArchive lib{};
    bool parsed_mtlb = false;
    if (size >= 4u && (std::memcmp(bytes, "MTLB", 4) == 0 ||
                       (bytes[0] == 0xCA && bytes[1] == 0xFE && bytes[2] == 0xBA && bytes[3] == 0xBE))) {
        std::string perr;
        if (!nm::air::parse_mtlb(bytes, size, opts.verify_mtlb_sha256, lib, perr)) {
            res.status = NM_MALI_ERR_PARSE_FAILED;
            res.error_detail = "MTLB parse failed: " + perr;
            return res;
        }
        parsed_mtlb = true;
    }

    if (parsed_mtlb) {
        const nm::air::MtlbFunctionEntry *found = lib.find_function(entry_name);
        if (!found || !found->has_bitcode || !found->bitcode_ptr || found->bitcode_size == 0) {
            res.status = NM_MALI_ERR_PARSE_FAILED;
            res.error_detail = "Entry function bitcode not found in MTLB: " + entry_name;
            return res;
        }
        bc_ptr = found->bitcode_ptr;
        bc_len = found->bitcode_size;
    }

    nm::air::AirModule mod{};
    std::string berr;
    if (!nm::air::parse_air_bitcode(bc_ptr, bc_len, mod, berr)) {
        res.status = NM_MALI_ERR_PARSE_FAILED;
        res.error_detail = "AIR bitcode parse failed: " + berr;
        return res;
    }
    std::string merr;
    if (!nm::air::parse_air_metadata(mod, merr)) {
        res.status = NM_MALI_ERR_PARSE_FAILED;
        res.error_detail = "AIR metadata parse failed: " + merr;
        return res;
    }

    const nm::air::AirEntryPointMeta *target = nullptr;
    for (const auto &ep : mod.entries) {
        if (ep.func_name == entry_name) {
            target = &ep;
            break;
        }
    }
    if (!target) {
        res.status = NM_MALI_ERR_PARSE_FAILED;
        res.error_detail = "Entry point metadata not found for: " + entry_name;
        return res;
    }
    return nm_mali_compile_air_module(mod, *target, opts);
}

bool nm_mali_inspect_air_library(const uint8_t *bytes,
                                 size_t size,
                                 std::vector<NmMaliLibraryFunctionInfo> &out_functions,
                                 std::string &out_err) {
    out_functions.clear();
    if (!bytes || size < 4u) {
        out_err = "null or empty library bytes";
        return false;
    }
    if (std::memcmp(bytes, "MTLB", 4) == 0 ||
        (bytes[0] == 0xCA && bytes[1] == 0xFE && bytes[2] == 0xBA && bytes[3] == 0xBE)) {
        nm::air::MtlbArchive lib{};
        if (!nm::air::parse_mtlb(bytes, size, false, lib, out_err)) {
            return false;
        }
        out_functions.reserve(lib.functions.size());
        for (const auto &fn : lib.functions) {
            NmMaliLibraryFunctionInfo info{};
            info.name = fn.name;
            switch (fn.type) {
                case 0u: info.stage = NM_AIR_STAGE_VERTEX; break;
                case 1u: info.stage = NM_AIR_STAGE_FRAGMENT; break;
                case 2u: info.stage = NM_AIR_STAGE_COMPUTE; break;
                case 4u:
                case 5u: info.stage = NM_AIR_STAGE_VISIBLE; break;
                default: info.stage = NM_AIR_STAGE_UNKNOWN; break;
            }
            out_functions.push_back(std::move(info));
        }
        return true;
    }
    /* Raw AIR bitcode module */
    nm::air::AirModule mod{};
    if (!nm::air::parse_air_bitcode(bytes, size, mod, out_err)) return false;
    if (!nm::air::parse_air_metadata(mod, out_err)) return false;
    for (const auto &ep : mod.entries) {
        NmMaliLibraryFunctionInfo info{};
        info.name = ep.func_name;
        info.stage = air_stage_to_cabi(ep.stage);
        for (const auto &fc : mod.func_constants) {
            NmAirFuncConstInfo fci{};
            fci.index = fc.index;
            fci.type = nm::air::encode_air_fc_type_str(fc.type_name);
            fci.required = fc.required ? 1u : 0u;
            std::snprintf(fci.name, sizeof(fci.name), "%s", fc.user_name.c_str());
            info.func_constants.push_back(fci);
        }
        out_functions.push_back(std::move(info));
    }
    return !out_functions.empty();
}

bool nm_mali_parse_air_linked_function(
    const uint8_t *bytes,
    size_t size,
    const std::string &requested_name,
    const std::unordered_map<uint32_t, nm::air::FuncConstBinding> &indexed_fcs,
    const std::vector<NmNamedFuncConst> &named_fcs,
    std::shared_ptr<nm::air::AirModule> &out_module,
    std::string &out_actual_entry_name,
    std::unordered_map<uint32_t, nm::air::FuncConstBinding> &out_resolved_fcs,
    uint8_t out_bitcode_sha256[32],
    std::string &out_err) {
    out_module.reset();
    out_actual_entry_name.clear();
    out_resolved_fcs = indexed_fcs;
    if (out_bitcode_sha256) std::memset(out_bitcode_sha256, 0, 32u);
    if (!bytes || size < 4u || requested_name.empty()) {
        out_err = "linked function: null bytes or empty name";
        return false;
    }

    const uint8_t *bc_ptr = bytes;
    size_t bc_len = size;
    nm::air::MtlbArchive lib{};
    if (size >= 4u && (std::memcmp(bytes, "MTLB", 4) == 0 ||
                       (bytes[0] == 0xCA && bytes[1] == 0xFE && bytes[2] == 0xBA && bytes[3] == 0xBE))) {
        std::string perr;
        if (!nm::air::parse_mtlb(bytes, size, false, lib, perr)) {
            out_err = "linked function MTLB parse failed: " + perr;
            return false;
        }
        const nm::air::MtlbFunctionEntry *found = lib.find_function(requested_name);
        if (!found || !found->has_bitcode || !found->bitcode_ptr || found->bitcode_size == 0u) {
            out_err = "linked function bitcode not found in MTLB: " + requested_name;
            return false;
        }
        bc_ptr = found->bitcode_ptr;
        bc_len = found->bitcode_size;
    }

    if (out_bitcode_sha256) {
        nm::air::sha256_bytes(bc_ptr, bc_len, out_bitcode_sha256);
    }

    auto mod = std::make_shared<nm::air::AirModule>();
    std::string berr;
    if (!nm::air::parse_air_bitcode(bc_ptr, bc_len, *mod, berr)) {
        out_err = "linked function AIR bitcode parse failed: " + berr;
        return false;
    }
    std::string merr;
    if (!nm::air::parse_air_metadata(*mod, merr)) {
        out_err = "linked function AIR metadata parse failed: " + merr;
        return false;
    }

    /* Resolve named function constants against this linked module's !air.function_constants metadata. */
    if (!named_fcs.empty() && !mod->func_constants.empty()) {
        for (const auto &nfc : named_fcs) {
            if (nfc.name.empty()) continue;
            for (const auto &meta_fc : mod->func_constants) {
                if (meta_fc.user_name == nfc.name) {
                    nm::air::FuncConstBinding b = nfc.binding;
                    b.index = meta_fc.index;
                    out_resolved_fcs[b.index] = b;
                    break;
                }
            }
        }
    }

    /* Resolve actual non-declaration AirFunction symbol name (supports exact, unmangled base, or single-def). */
    const nm::air::AirFunction *exact = mod->find_function_by_name(requested_name);
    if (exact && !exact->is_declaration) {
        out_actual_entry_name = exact->name;
    } else {
        const std::string req_base = nm::air::extract_itanium_base_name(requested_name);
        for (const auto &fn : mod->functions) {
            if (fn.is_declaration) continue;
            if (fn.name == requested_name) {
                out_actual_entry_name = fn.name;
                break;
            }
            const std::string fn_base = nm::air::extract_itanium_base_name(fn.name);
            if ((!fn_base.empty() && fn_base == requested_name) ||
                (!req_base.empty() && (fn.name == req_base || fn_base == req_base))) {
                out_actual_entry_name = fn.name;
                break;
            }
        }
        if (out_actual_entry_name.empty()) {
            const nm::air::AirFunction *single_def = nullptr;
            uint32_t def_count = 0u;
            for (const auto &fn : mod->functions) {
                if (!fn.is_declaration) {
                    single_def = &fn;
                    ++def_count;
                }
            }
            if (def_count == 1u && single_def) {
                out_actual_entry_name = single_def->name;
            } else if (!mod->entries.empty()) {
                out_actual_entry_name = mod->entries[0].func_name;
            }
        }
    }
    if (out_actual_entry_name.empty()) {
        out_err = "linked function definition not found in parsed AIR module: " + requested_name;
        return false;
    }
    out_module = std::move(mod);
    return true;
}

namespace {

struct MaliArgBufLayoutBuilder {
    const nm::air::AirModule &mod;
    const std::unordered_map<uint32_t, nm::air::FuncConstBinding> &fc_map;
    std::vector<NmMaliArgBufLayout> layouts;
    std::vector<NmMaliArgBufSlot> slots;
    std::unordered_set<uint32_t> active_md;

    const nm::air::AirMetadata *get_md(uint32_t id) const {
        if (id == 0u || id >= mod.metadata.size()) return nullptr;
        return &mod.metadata[id];
    }
    bool md_str(uint32_t id, std::string &out) const {
        const auto *m = get_md(id);
        if (!m || m->kind != nm::air::MdKind::String) return false;
        out = m->str;
        return true;
    }
    bool md_u64_or_fc(uint32_t id, uint64_t &out) const {
        const auto *m = get_md(id);
        if (!m || m->kind != nm::air::MdKind::Value) return false;
        if (const auto *c = mod.lookup_constant(nullptr, m->val_id)) {
            if (c->kind == nm::air::ValueKind::ConstInt) { out = c->int_val; return true; }
            if (c->kind == nm::air::ValueKind::ConstNull) { out = 0u; return true; }
        }
        if (auto fcit = mod.global_to_fc_index.find(m->val_id); fcit != mod.global_to_fc_index.end()) {
            auto it = fc_map.find(fcit->second);
            if (it == fc_map.end()) { out = 0u; return true; }
            uint64_t raw = 0u;
            const size_t n = std::min<size_t>(
                sizeof(raw), (it->second.size > 0u && it->second.size <= sizeof(it->second.data))
                                 ? static_cast<size_t>(it->second.size)
                                 : sizeof(it->second.data));
            if (n > 0u) std::memcpy(&raw, it->second.data, n);
            out = raw;
            return true;
        }
        return false;
    }

    bool decode_struct(uint32_t md_id,
                       int depth,
                       std::vector<NmMaliArgBufSlot> &out_slots,
                       uint32_t &out_id_span,
                       uint32_t &out_max_end) {
        out_slots.clear();
        out_id_span = 0u;
        out_max_end = 0u;
        if (depth > 16) return false;
        const auto *sti = get_md(md_id);
        if (!sti || sti->kind != nm::air::MdKind::Node) return false;
        if (!active_md.insert(md_id).second) return false;
        struct ScopeGuard {
            std::unordered_set<uint32_t> &s;
            uint32_t id;
            ~ScopeGuard() { s.erase(id); }
        } guard{active_md, md_id};

        const auto &ops = sti->operands;
        size_t j = 0u;
        while (j < ops.size()) {
            uint32_t prefix_struct_md = 0u;
            std::string prefix_tag;
            if (j + 1u < ops.size() && md_str(ops[j], prefix_tag) &&
                prefix_tag == "air.struct_type_info") {
                prefix_struct_md = ops[j + 1u];
                j += 2u;
            }
            uint64_t bo64 = 0u, bs64 = 0u, al64 = 0u;
            std::string tn, fn;
            if (!(j + 4u < ops.size() &&
                  md_u64_or_fc(ops[j], bo64) &&
                  md_u64_or_fc(ops[j + 1u], bs64) &&
                  md_u64_or_fc(ops[j + 2u], al64) &&
                  md_str(ops[j + 3u], tn) &&
                  md_str(ops[j + 4u], fn))) {
                return false;
            }
            j += 5u;
            if (bo64 > UINT32_MAX || bs64 > UINT32_MAX || al64 > UINT32_MAX) return false;
            const uint32_t bo = static_cast<uint32_t>(bo64);
            const uint32_t bs = static_cast<uint32_t>(bs64);
            const uint32_t arr_len = static_cast<uint32_t>(al64);
            const uint32_t outer = std::max<uint32_t>(1u, arr_len);
            if (bs > 0u && outer > (UINT32_MAX - bo) / bs) return false;
            out_max_end = std::max<uint32_t>(out_max_end, bo + outer * bs);

            uint32_t indirect_md = 0u;
            bool has_indirect = false;
            while (j < ops.size()) {
                std::string tag;
                if (!md_str(ops[j], tag)) break;
                if (tag == "air.struct_type_info") break;
                if (tag == "air.indirect_argument" && j + 1u < ops.size()) {
                    if (has_indirect) return false;
                    has_indirect = true;
                    indirect_md = ops[j + 1u];
                    j += 2u;
                } else if ((tag == "air.render_target" || tag == "air.raster_order_group" ||
                            tag == "air.array_type_info") && j + 1u < ops.size()) {
                    j += 2u;
                } else {
                    ++j;
                }
            }

            if (has_indirect) {
                uint64_t first_id64 = 0u;
                const auto *imd = get_md(indirect_md);
                if (imd && imd->kind == nm::air::MdKind::Node) {
                    bool have_kind = false;
                    uint32_t kind = NM_MALI_ARGBUF_CONSTANT;
                    bool is_argbuf = false;
                    bool have_id = false;
                    uint32_t id = 0u;
                    uint32_t per_slot = 1u;
                    uint32_t nested_struct_md = prefix_struct_md;
                    uint32_t nested_size = 0u;
                    uint32_t nested_align = 1u;
                    for (size_t k = 0u; k < imd->operands.size(); ++k) {
                        std::string ik;
                        if (!md_str(imd->operands[k], ik)) continue;
                        uint64_t iv = 0u;
                        if (ik == "air.buffer") {
                            kind = NM_MALI_ARGBUF_BUFFER; have_kind = true;
                        } else if (ik == "air.indirect_buffer") {
                            kind = NM_MALI_ARGBUF_BUFFER; have_kind = true; is_argbuf = true;
                        } else if (ik == "air.texture") {
                            kind = NM_MALI_ARGBUF_TEXTURE; have_kind = true;
                        } else if (ik == "air.sampler") {
                            kind = NM_MALI_ARGBUF_SAMPLER; have_kind = true;
                        } else if (ik == "air.visible_function_table") {
                            kind = NM_MALI_ARGBUF_VFT; have_kind = true;
                        } else if (ik == "air.indirect_constant") {
                            kind = NM_MALI_ARGBUF_CONSTANT; have_kind = true;
                        } else if (ik == "air.location_index" && k + 1u < imd->operands.size() &&
                                   md_u64_or_fc(imd->operands[k + 1u], iv)) {
                            if (iv > UINT32_MAX) return false;
                            id = static_cast<uint32_t>(iv);
                            have_id = true;
                            ++k;
                            uint64_t cnt = 0u;
                            if (k + 1u < imd->operands.size() && md_u64_or_fc(imd->operands[k + 1u], cnt)) {
                                if (cnt > UINT32_MAX) return false;
                                per_slot = std::max<uint32_t>(1u, static_cast<uint32_t>(cnt));
                                ++k;
                            }
                        } else if (ik == "air.arg_type_size" && k + 1u < imd->operands.size() &&
                                   md_u64_or_fc(imd->operands[k + 1u], iv)) {
                            if (iv > UINT32_MAX) return false;
                            nested_size = static_cast<uint32_t>(iv);
                            ++k;
                        } else if (ik == "air.arg_type_align_size" && k + 1u < imd->operands.size() &&
                                   md_u64_or_fc(imd->operands[k + 1u], iv)) {
                            if (iv > UINT32_MAX) return false;
                            nested_align = std::max<uint32_t>(1u, static_cast<uint32_t>(iv));
                            ++k;
                        } else if (ik == "air.struct_type_info" && k + 1u < imd->operands.size()) {
                            if (nested_struct_md == 0u) nested_struct_md = imd->operands[k + 1u];
                            ++k;
                        }
                    }
                    if (!have_kind || !have_id) return false;
                    if (arr_len > 0u && per_slot > 1u) return false;
                    if (bs == 0u || (bs % per_slot) != 0u) return false;
                    const uint32_t elem_size = bs / per_slot;
                    if (kind != NM_MALI_ARGBUF_CONSTANT && elem_size != 8u) return false;
                    if (outer > UINT32_MAX / per_slot) return false;
                    const uint32_t total_count = outer * per_slot;
                    uint32_t nested_idx = UINT32_MAX;
                    if (is_argbuf && nested_struct_md != 0u) {
                        if (!build_layout(nested_struct_md, nested_size, nested_align, depth + 1, nested_idx)) {
                            return false;
                        }
                    }
                    for (uint32_t q = 0u; q < total_count; ++q) {
                        NmMaliArgBufSlot slot{};
                        slot.argument_index = id + q;
                        slot.kind = kind;
                        slot.byte_offset = bo + q * elem_size;
                        slot.byte_size = elem_size;
                        slot.nested_layout = nested_idx;
                        out_slots.push_back(slot);
                    }
                    if (id > UINT32_MAX - total_count) return false;
                    out_id_span = std::max(out_id_span, id + total_count);
                } else if (md_u64_or_fc(indirect_md, first_id64)) {
                    if (first_id64 > UINT32_MAX || prefix_struct_md == 0u) return false;
                    const uint32_t first_id = static_cast<uint32_t>(first_id64);
                    std::vector<NmMaliArgBufSlot> inner_slots;
                    uint32_t inner_span = 0u, inner_end = 0u;
                    if (!decode_struct(prefix_struct_md, depth + 1, inner_slots, inner_span, inner_end)) {
                        return false;
                    }
                    if (inner_end > bs) return false;
                    for (uint32_t e = 0u; e < outer; ++e) {
                        const uint32_t elem_off = bo + e * bs;
                        const uint32_t elem_id_base = first_id + e * inner_span;
                        for (const auto &is : inner_slots) {
                            NmMaliArgBufSlot s = is;
                            s.argument_index += elem_id_base;
                            s.byte_offset += elem_off;
                            out_slots.push_back(s);
                        }
                    }
                    if (inner_span > 0u && outer > (UINT32_MAX - first_id) / inner_span) return false;
                    out_id_span = std::max(out_id_span, first_id + outer * inner_span);
                } else {
                    return false;
                }
            } else if (prefix_struct_md != 0u) {
                std::vector<NmMaliArgBufSlot> inner_slots;
                uint32_t inner_span = 0u, inner_end = 0u;
                if (!decode_struct(prefix_struct_md, depth + 1, inner_slots, inner_span, inner_end)) {
                    return false;
                }
                if (inner_end > bs) return false;
                if (!inner_slots.empty()) {
                    if (arr_len > 1u) return false;
                    for (const auto &is : inner_slots) {
                        NmMaliArgBufSlot s = is;
                        s.byte_offset += bo;
                        out_slots.push_back(s);
                    }
                    out_id_span = std::max(out_id_span, inner_span);
                }
            }
        }
        return true;
    }

    bool build_layout(uint32_t struct_md_id,
                      uint32_t encoded_len,
                      uint32_t alignment,
                      int depth,
                      uint32_t &out_layout_idx) {
        if (depth > 16 || struct_md_id == 0u) return false;
        const uint32_t idx = static_cast<uint32_t>(layouts.size());
        layouts.push_back(NmMaliArgBufLayout{encoded_len, std::max<uint32_t>(1u, alignment), 0u, 0u});
        std::vector<NmMaliArgBufSlot> local_slots;
        uint32_t span = 0u, max_end = 0u;
        if (!decode_struct(struct_md_id, depth, local_slots, span, max_end)) {
            return false;
        }
        if (layouts[idx].encoded_length == 0u) {
            const uint32_t al = layouts[idx].alignment;
            layouts[idx].encoded_length = (max_end + al - 1u) & ~(al - 1u);
        }
        for (const auto &s : local_slots) {
            if (s.byte_offset > layouts[idx].encoded_length ||
                s.byte_size > layouts[idx].encoded_length - s.byte_offset) {
                return false;
            }
        }
        layouts[idx].slot_start = static_cast<uint32_t>(slots.size());
        layouts[idx].slot_count = static_cast<uint32_t>(local_slots.size());
        slots.insert(slots.end(), local_slots.begin(), local_slots.end());
        out_layout_idx = idx;
        return true;
    }
};

bool eval_argbuf_fc_global_u32(
    const nm::air::AirModule &mod,
    const std::unordered_map<uint32_t, nm::air::FuncConstBinding> &fc_map,
    uint32_t gvid,
    uint32_t &out_v) {
    if (gvid == UINT32_MAX) return false;
    if (auto fcit = mod.global_to_fc_index.find(gvid); fcit != mod.global_to_fc_index.end()) {
        auto it = fc_map.find(fcit->second);
        if (it == fc_map.end()) { out_v = 0u; return true; }
        uint32_t raw = 0u;
        const size_t n = std::min<size_t>(
            sizeof(raw), (it->second.size > 0u && it->second.size <= sizeof(it->second.data))
                             ? static_cast<size_t>(it->second.size)
                             : sizeof(it->second.data));
        if (n > 0u) std::memcpy(&raw, it->second.data, n);
        out_v = raw;
        return true;
    }
    return false;
}

} // namespace

bool nm_mali_inspect_argument_buffer(
    const uint8_t *bytes,
    size_t size,
    const std::string &function_name,
    uint32_t buffer_index,
    const std::unordered_map<uint32_t, nm::air::FuncConstBinding> &indexed_fcs,
    const std::vector<NmNamedFuncConst> &named_fcs,
    NmMaliInspectedArgBuf &out_argbuf,
    std::string &out_err) {
    out_argbuf.layouts.clear();
    out_argbuf.slots.clear();
    if (!bytes || size < 4u) {
        out_err = "inspect_argument_buffer: empty bytes";
        return false;
    }

    const uint8_t *bc_ptr = bytes;
    size_t bc_len = size;
    nm::air::MtlbArchive lib{};
    std::string target_fn = function_name;
    if (std::memcmp(bytes, "MTLB", 4) == 0 ||
        (bytes[0] == 0xCA && bytes[1] == 0xFE && bytes[2] == 0xBA && bytes[3] == 0xBE)) {
        std::string perr;
        if (!nm::air::parse_mtlb(bytes, size, false, lib, perr)) {
            out_err = "inspect_argument_buffer: MTLB parse failed: " + perr;
            return false;
        }
        const nm::air::MtlbFunctionEntry *found = nullptr;
        if (!target_fn.empty()) {
            found = lib.find_function(target_fn);
        } else if (lib.functions.size() == 1u) {
            found = &lib.functions[0];
            target_fn = found->name;
        }
        if (!found || !found->has_bitcode || !found->bitcode_ptr || found->bitcode_size == 0u) {
            out_err = "inspect_argument_buffer: function bitcode not found: " + target_fn;
            return false;
        }
        bc_ptr = found->bitcode_ptr;
        bc_len = found->bitcode_size;
    }

    nm::air::AirModule mod{};
    std::string berr, merr;
    if (!nm::air::parse_air_bitcode(bc_ptr, bc_len, mod, berr) ||
        !nm::air::parse_air_metadata(mod, merr)) {
        out_err = "inspect_argument_buffer: AIR parse failed: " + (berr.empty() ? merr : berr);
        return false;
    }

    const nm::air::AirEntryPointMeta *entry = nullptr;
    if (!target_fn.empty()) {
        for (const auto &ep : mod.entries) {
            if (ep.func_name == target_fn) { entry = &ep; break; }
        }
    } else if (mod.entries.size() == 1u) {
        entry = &mod.entries[0];
    }
    if (!entry) {
        out_err = "inspect_argument_buffer: entry point not found: " + target_fn;
        return false;
    }

    std::unordered_map<uint32_t, nm::air::FuncConstBinding> fc_map = indexed_fcs;
    if (!named_fcs.empty() && !mod.func_constants.empty()) {
        for (const auto &nfc : named_fcs) {
            if (nfc.name.empty()) continue;
            for (const auto &meta_fc : mod.func_constants) {
                if (meta_fc.user_name == nfc.name) {
                    nm::air::FuncConstBinding b = nfc.binding;
                    b.index = meta_fc.index;
                    fc_map[b.index] = b;
                    break;
                }
            }
        }
    }

    const nm::air::AirFunction *afn = mod.lookup_function(entry->func_val_id);
    if (!afn) afn = mod.find_function_by_name(entry->func_name);

    const nm::air::AirArgMeta *found_arg = nullptr;
    for (const auto &raw_a : entry->inputs) {
        if (raw_a.kind != nm::air::AirArgKind::ArgumentBuffer &&
            raw_a.kind != nm::air::AirArgKind::Buffer) {
            continue;
        }
        uint32_t loc = raw_a.location_index;
        (void)eval_argbuf_fc_global_u32(mod, fc_map, raw_a.location_index_global_val_id, loc);
        if (loc != buffer_index) continue;

        bool active = !raw_a.unused;
        uint32_t pred_v = 1u;
        if (active && eval_argbuf_fc_global_u32(mod, fc_map, raw_a.fc_pred_global_val_id, pred_v) && pred_v == 0u) {
            active = false;
        }
        if (!active) continue;
        if (found_arg != nullptr) {
            out_err = "inspect_argument_buffer: duplicate active buffer at index " + std::to_string(buffer_index);
            return false;
        }
        found_arg = &raw_a;
    }
    if (!found_arg || found_arg->kind != nm::air::AirArgKind::ArgumentBuffer ||
        found_arg->struct_type_info_md_id == 0u) {
        out_err = "inspect_argument_buffer: buffer index " + std::to_string(buffer_index) + " is not an argument buffer";
        return false;
    }

    uint32_t pointee_tid = UINT32_MAX;
    if (afn && found_arg->arg_index < afn->arg_type_ids.size()) {
        const uint32_t atid = afn->arg_type_ids[found_arg->arg_index];
        if (atid < mod.types.size() && mod.types[atid].kind == nm::air::TypeKind::Pointer) {
            pointee_tid = mod.types[atid].elem_type;
        }
    }
    uint32_t align = found_arg->type_align;
    uint32_t sz = found_arg->type_size ? found_arg->type_size : found_arg->buffer_size;
    if (pointee_tid < mod.types.size()) {
        if (align == 0u) align = mod.type_align_bytes(pointee_tid);
        if (sz == 0u) sz = mod.type_size_bytes(pointee_tid);
    }
    align = std::max<uint32_t>(1u, align);

    MaliArgBufLayoutBuilder builder{mod, fc_map, {}, {}, {}};
    uint32_t root_idx = UINT32_MAX;
    if (!builder.build_layout(found_arg->struct_type_info_md_id, sz, align, 0, root_idx) ||
        root_idx != 0u || builder.layouts.empty()) {
        out_err = "inspect_argument_buffer: failed to decode air.struct_type_info";
        return false;
    }

    out_argbuf.layouts = std::move(builder.layouts);
    out_argbuf.slots = std::move(builder.slots);
    return true;
}

namespace {

constexpr uint32_t kReflMtlArgBuffer               = 0u;
constexpr uint32_t kReflMtlArgThreadgroupMemory    = 1u;
constexpr uint32_t kReflMtlArgTexture              = 2u;
constexpr uint32_t kReflMtlArgSampler              = 3u;
constexpr uint32_t kReflMtlArgVisibleFunctionTable = 24u;

constexpr uint32_t kReflMtlAccessReadOnly          = 0u;
constexpr uint32_t kReflMtlAccessReadWrite         = 1u;
constexpr uint32_t kReflMtlAccessWriteOnly         = 2u;

constexpr uint32_t kReflMtlDataNone                = 0u;
constexpr uint32_t kReflMtlDataStruct              = 1u;
constexpr uint32_t kReflMtlDataArray               = 2u;
constexpr uint32_t kReflMtlDataFloat               = 3u;
constexpr uint32_t kReflMtlDataFloat2x2            = 7u;
constexpr uint32_t kReflMtlDataHalf                = 16u;
constexpr uint32_t kReflMtlDataHalf2x2             = 20u;
constexpr uint32_t kReflMtlDataInt                 = 29u;
constexpr uint32_t kReflMtlDataUInt                = 33u;
constexpr uint32_t kReflMtlDataShort               = 37u;
constexpr uint32_t kReflMtlDataUShort              = 41u;
constexpr uint32_t kReflMtlDataChar                = 45u;
constexpr uint32_t kReflMtlDataUChar               = 49u;
constexpr uint32_t kReflMtlDataBool                = 53u;
constexpr uint32_t kReflMtlDataTexture             = 58u;
constexpr uint32_t kReflMtlDataSampler             = 59u;
constexpr uint32_t kReflMtlDataPointer             = 60u;
constexpr uint32_t kReflMtlDataLong                = 103u;
constexpr uint32_t kReflMtlDataULong               = 107u;
constexpr uint32_t kReflMtlDataVft                 = 115u;

uint32_t map_air_access_to_mtl_refl(uint32_t air_access) {
    if (air_access == 2u) return kReflMtlAccessWriteOnly;
    if (air_access == 3u) return kReflMtlAccessReadWrite;
    return kReflMtlAccessReadOnly;
}

uint32_t map_air_tex_to_mtl_type_refl(uint32_t tex_dim, bool tex_array) {
    switch (tex_dim) {
        case 1u: return tex_array ? 1u : 0u;
        case 2u: return tex_array ? 3u : 2u;
        case 3u: return 7u;
        case 4u: return tex_array ? 6u : 5u;
        case 5u: return 9u;
        case 6u: return tex_array ? 8u : 4u;
        default: return 2u;
    }
}

uint32_t parse_mtl_tex_data_type_refl(const std::string &tn) {
    const size_t lt = tn.find('<');
    if (lt == std::string::npos) return kReflMtlDataFloat;
    const size_t gt = tn.find_first_of(",>", lt + 1u);
    std::string inner = tn.substr(lt + 1u, (gt == std::string::npos) ? std::string::npos : (gt - lt - 1u));
    while (!inner.empty() && (inner.front() == ' ' || inner.front() == '\t')) inner.erase(inner.begin());
    while (!inner.empty() && (inner.back() == ' ' || inner.back() == '\t')) inner.pop_back();
    if (inner == "half" || inner == "_Float16") return kReflMtlDataHalf;
    if (inner == "int" || inner == "int32_t") return kReflMtlDataInt;
    if (inner == "uint" || inner == "unsigned int" || inner == "uint32_t") return kReflMtlDataUInt;
    if (inner == "short" || inner == "int16_t") return kReflMtlDataShort;
    if (inner == "ushort" || inner == "unsigned short" || inner == "uint16_t") return kReflMtlDataUShort;
    return kReflMtlDataFloat;
}

void parse_tex_info_from_name_refl(const std::string &tn,
                                   uint32_t &out_tex_type,
                                   uint32_t &out_tex_data_type,
                                   uint32_t &out_is_depth,
                                   uint32_t &out_is_ms) {
    const bool is_depth = (tn.find("depth") != std::string::npos);
    const bool is_array = (tn.find("_array") != std::string::npos);
    uint32_t dim = 2u;
    if (tn.find("texture_buffer") != std::string::npos) dim = 5u;
    else if (tn.find("2d_ms") != std::string::npos) dim = 6u;
    else if (tn.find("cube") != std::string::npos) dim = 4u;
    else if (tn.find("3d") != std::string::npos) dim = 3u;
    else if (tn.find("1d") != std::string::npos) dim = 1u;
    out_tex_type = map_air_tex_to_mtl_type_refl(dim, is_array);
    out_tex_data_type = is_depth ? kReflMtlDataFloat : parse_mtl_tex_data_type_refl(tn);
    out_is_depth = is_depth ? 1u : 0u;
    out_is_ms = (dim == 6u) ? 1u : 0u;
}

uint32_t parse_mtl_data_type_name_refl(const std::string &raw) {
    std::string s = raw;
    auto trim = [](std::string &str) {
        while (!str.empty() && (str.front() == ' ' || str.front() == '\t')) str.erase(str.begin());
        while (!str.empty() && (str.back() == ' ' || str.back() == '\t')) str.pop_back();
    };
    trim(s);
    static const char *const kPrefixes[] = {
        "const ", "volatile ", "device ", "constant ", "threadgroup ", "thread ", "struct ", "class ", "metal::", "packed_",
    };
    bool stripped = true;
    while (stripped) {
        stripped = false;
        for (const char *p : kPrefixes) {
            const size_t pl = std::strlen(p);
            if (s.size() > pl && s.compare(0, pl, p) == 0) {
                s.erase(0, pl);
                trim(s);
                stripped = true;
            }
        }
    }
    while (!s.empty() && (s.back() == '*' || s.back() == '&' || s.back() == ' ')) s.pop_back();
    trim(s);
    if (s.empty()) return kReflMtlDataNone;
    if (s.find("texture") != std::string::npos || s.find("depth") != std::string::npos) return kReflMtlDataTexture;
    if (s == "sampler") return kReflMtlDataSampler;
    if (s.find("visible_function_table") != std::string::npos) return kReflMtlDataVft;

    auto match_mat = [](const std::string &n, const char *base, uint32_t base_id) -> uint32_t {
        const size_t bl = std::strlen(base);
        if (n.size() != bl + 3u || n.compare(0, bl, base) != 0 || n[bl + 1u] != 'x') return 0u;
        const char cols = n[bl], rows = n[bl + 2u];
        if (cols < '2' || cols > '4' || rows < '2' || rows > '4') return 0u;
        return base_id + static_cast<uint32_t>((cols - '2') * 3 + (rows - '2'));
    };
    if (uint32_t m = match_mat(s, "float", kReflMtlDataFloat2x2)) return m;
    if (uint32_t m = match_mat(s, "half", kReflMtlDataHalf2x2)) return m;

    auto match_vec = [](const std::string &n, const char *base, uint32_t base_id) -> uint32_t {
        const size_t bl = std::strlen(base);
        if (n == base) return base_id;
        if (n.size() == bl + 1u && n.compare(0, bl, base) == 0 && n[bl] >= '2' && n[bl] <= '4') {
            return base_id + static_cast<uint32_t>(n[bl] - '1');
        }
        return 0u;
    };
    if (uint32_t v = match_vec(s, "float", kReflMtlDataFloat)) return v;
    if (uint32_t v = match_vec(s, "half", kReflMtlDataHalf)) return v;
    if (s == "_Float16") return kReflMtlDataHalf;
    if (uint32_t v = match_vec(s, "int", kReflMtlDataInt)) return v;
    if (s == "int32_t") return kReflMtlDataInt;
    if (uint32_t v = match_vec(s, "uint", kReflMtlDataUInt)) return v;
    if (s == "unsigned int" || s == "uint32_t") return kReflMtlDataUInt;
    if (uint32_t v = match_vec(s, "short", kReflMtlDataShort)) return v;
    if (s == "int16_t") return kReflMtlDataShort;
    if (uint32_t v = match_vec(s, "ushort", kReflMtlDataUShort)) return v;
    if (s == "unsigned short" || s == "uint16_t") return kReflMtlDataUShort;
    if (uint32_t v = match_vec(s, "char", kReflMtlDataChar)) return v;
    if (s == "signed char" || s == "int8_t") return kReflMtlDataChar;
    if (uint32_t v = match_vec(s, "uchar", kReflMtlDataUChar)) return v;
    if (s == "unsigned char" || s == "uint8_t") return kReflMtlDataUChar;
    if (uint32_t v = match_vec(s, "bool", kReflMtlDataBool)) return v;
    if (uint32_t v = match_vec(s, "long", kReflMtlDataLong)) return v;
    if (s == "int64_t") return kReflMtlDataLong;
    if (uint32_t v = match_vec(s, "ulong", kReflMtlDataULong)) return v;
    if (s == "unsigned long" || s == "uint64_t") return kReflMtlDataULong;
    return kReflMtlDataNone;
}

uint32_t infer_mtl_data_type_from_air_type_refl(const nm::air::AirModule &mod, uint32_t tid) {
    if (tid >= mod.types.size()) return kReflMtlDataNone;
    const nm::air::AirType &t = mod.types[tid];
    switch (t.kind) {
        case nm::air::TypeKind::Float:  return kReflMtlDataFloat;
        case nm::air::TypeKind::Half:   return kReflMtlDataHalf;
        case nm::air::TypeKind::Integer:
            if (t.bit_width == 1u) return kReflMtlDataBool;
            if (t.bit_width <= 8u) return kReflMtlDataUChar;
            if (t.bit_width <= 16u) return kReflMtlDataUShort;
            if (t.bit_width <= 32u) return kReflMtlDataUInt;
            return kReflMtlDataULong;
        case nm::air::TypeKind::Vector: {
            const uint32_t elem = infer_mtl_data_type_from_air_type_refl(mod, t.elem_type);
            if (t.count >= 2u && t.count <= 4u &&
                (elem == kReflMtlDataFloat || elem == kReflMtlDataHalf || elem == kReflMtlDataInt ||
                 elem == kReflMtlDataUInt || elem == kReflMtlDataShort || elem == kReflMtlDataUShort ||
                 elem == kReflMtlDataChar || elem == kReflMtlDataUChar || elem == kReflMtlDataBool ||
                 elem == kReflMtlDataLong || elem == kReflMtlDataULong)) {
                return elem + static_cast<uint32_t>(t.count - 1u);
            }
            return elem;
        }
        case nm::air::TypeKind::Struct:  return kReflMtlDataStruct;
        case nm::air::TypeKind::Array:   return kReflMtlDataArray;
        case nm::air::TypeKind::Pointer: return kReflMtlDataPointer;
        case nm::air::TypeKind::Opaque:
            if (t.name.find("texture") != std::string::npos || t.name.find("depth") != std::string::npos) {
                return kReflMtlDataTexture;
            }
            if (t.name.find("sampler") != std::string::npos) return kReflMtlDataSampler;
            return kReflMtlDataNone;
        default:
            return kReflMtlDataNone;
    }
}

struct MaliReflArenaBuilder {
    const nm::air::AirModule &mod;
    std::vector<NmMaliReflTypeNode> types;
    std::vector<NmMaliReflStructMember> members;

    const nm::air::AirMetadata *get_md(uint32_t id) const {
        if (id == 0u || id >= mod.metadata.size()) return nullptr;
        return &mod.metadata[id];
    }
    bool md_str(uint32_t id, std::string &out) const {
        const auto *m = get_md(id);
        if (!m || m->kind != nm::air::MdKind::String) return false;
        out = m->str;
        return true;
    }
    bool md_u64(uint32_t id, uint64_t &out) const {
        const auto *m = get_md(id);
        if (!m || m->kind != nm::air::MdKind::Value) return false;
        const auto *c = mod.lookup_constant(nullptr, m->val_id);
        if (!c) return false;
        if (c->kind == nm::air::ValueKind::ConstInt) { out = c->int_val; return true; }
        if (c->kind == nm::air::ValueKind::ConstNull) { out = 0u; return true; }
        return false;
    }

    uint32_t push_node(const NmMaliReflTypeNode &n) {
        const uint32_t idx = static_cast<uint32_t>(types.size());
        types.push_back(n);
        return idx;
    }

    static NmMaliReflTypeNode make_empty_node(uint32_t dt) {
        NmMaliReflTypeNode n{};
        n.data_type = dt;
        n.element_type_idx = UINT32_MAX;
        return n;
    }

    uint32_t build_from_air_type(uint32_t tid, int depth) {
        if (depth > 16 || tid >= mod.types.size()) return UINT32_MAX;
        const nm::air::AirType &t = mod.types[tid];
        if (t.kind == nm::air::TypeKind::Struct) {
            std::vector<NmMaliReflStructMember> local_m;
            local_m.reserve(t.fields.size());
            for (size_t fi = 0; fi < t.fields.size(); ++fi) {
                const uint32_t ftid = t.fields[fi];
                NmMaliReflStructMember sm{};
                sm.name = "field_" + std::to_string(fi);
                sm.offset = mod.struct_field_offset(tid, static_cast<uint32_t>(fi));
                sm.data_type = infer_mtl_data_type_from_air_type_refl(mod, ftid);
                if (sm.data_type == kReflMtlDataStruct || sm.data_type == kReflMtlDataArray ||
                    sm.data_type == kReflMtlDataPointer || sm.data_type == kReflMtlDataTexture) {
                    sm.type_idx = build_from_air_type(ftid, depth + 1);
                }
                local_m.push_back(std::move(sm));
            }
            NmMaliReflTypeNode sn = make_empty_node(kReflMtlDataStruct);
            sn.member_start = static_cast<uint32_t>(members.size());
            sn.member_count = static_cast<uint32_t>(local_m.size());
            sn.data_size = mod.type_size_bytes(tid);
            members.insert(members.end(),
                           std::make_move_iterator(local_m.begin()),
                           std::make_move_iterator(local_m.end()));
            return push_node(sn);
        }
        if (t.kind == nm::air::TypeKind::Array) {
            const uint32_t elem_idx = build_from_air_type(t.elem_type, depth + 1);
            NmMaliReflTypeNode an = make_empty_node(kReflMtlDataArray);
            an.element_type_idx = elem_idx;
            an.array_length = static_cast<uint32_t>(t.count);
            an.array_stride = mod.type_size_bytes(t.elem_type);
            an.data_size = mod.type_size_bytes(tid);
            return push_node(an);
        }
        if (t.kind == nm::air::TypeKind::Pointer) {
            const uint32_t elem_idx = build_from_air_type(t.elem_type, depth + 1);
            NmMaliReflTypeNode pn = make_empty_node(kReflMtlDataPointer);
            pn.element_type_idx = elem_idx;
            pn.alignment = std::max<uint32_t>(1u, mod.type_align_bytes(t.elem_type));
            pn.data_size = mod.type_size_bytes(t.elem_type);
            pn.access = (t.addr_space == 2u) ? kReflMtlAccessReadOnly : kReflMtlAccessReadWrite;
            return push_node(pn);
        }
        if (t.kind == nm::air::TypeKind::Opaque &&
            (t.name.find("texture") != std::string::npos || t.name.find("depth") != std::string::npos)) {
            NmMaliReflTypeNode tn = make_empty_node(kReflMtlDataTexture);
            uint32_t is_ms = 0u;
            parse_tex_info_from_name_refl(t.name, tn.texture_type, tn.texture_data_type, tn.is_depth_texture, is_ms);
            tn.access = kReflMtlAccessReadOnly;
            return push_node(tn);
        }
        NmMaliReflTypeNode sn = make_empty_node(infer_mtl_data_type_from_air_type_refl(mod, tid));
        sn.data_size = mod.type_size_bytes(tid);
        return push_node(sn);
    }

    uint32_t build_from_array_md(uint32_t md_id, uint32_t hint_size, int depth) {
        if (depth > 16) return UINT32_MAX;
        const auto *amd = get_md(md_id);
        if (!amd || amd->kind != nm::air::MdKind::Node || amd->operands.empty()) return UINT32_MAX;
        const auto &ops = amd->operands;
        uint64_t len = 0u, stride = 0u, arg_stride = 0u;
        std::string elem_tn;
        size_t j = 0u;
        if (j < ops.size() && md_u64(ops[j], len)) ++j;
        if (j < ops.size() && md_u64(ops[j], stride)) ++j;
        if (j < ops.size() && md_str(ops[j], elem_tn)) {
            ++j;
        } else {
            if (j < ops.size() && md_u64(ops[j], arg_stride)) ++j;
            if (j < ops.size() && md_str(ops[j], elem_tn)) ++j;
        }
        uint32_t elem_idx = UINT32_MAX;
        while (j < ops.size()) {
            std::string tag;
            if (!md_str(ops[j], tag)) { ++j; continue; }
            if (tag == "air.struct_type_info" && j + 1u < ops.size()) {
                elem_idx = build_from_struct_md(ops[j + 1u], static_cast<uint32_t>(stride), depth + 1);
                j += 2u;
            } else if (tag == "air.array_type_info" && j + 1u < ops.size()) {
                elem_idx = build_from_array_md(ops[j + 1u], static_cast<uint32_t>(stride), depth + 1);
                j += 2u;
            } else {
                ++j;
            }
        }
        if (elem_idx == UINT32_MAX) {
            const uint32_t edt = parse_mtl_data_type_name_refl(elem_tn);
            NmMaliReflTypeNode en = make_empty_node(edt);
            en.data_size = static_cast<uint32_t>(stride);
            if (edt == kReflMtlDataTexture) {
                uint32_t is_ms = 0u;
                parse_tex_info_from_name_refl(elem_tn, en.texture_type, en.texture_data_type, en.is_depth_texture, is_ms);
            }
            elem_idx = push_node(en);
        }
        NmMaliReflTypeNode an = make_empty_node(kReflMtlDataArray);
        an.element_type_idx = elem_idx;
        an.array_length = static_cast<uint32_t>(len);
        an.array_stride = static_cast<uint32_t>(stride);
        an.arg_index_stride = static_cast<uint32_t>(arg_stride);
        an.data_size = hint_size ? hint_size : static_cast<uint32_t>(len * stride);
        return push_node(an);
    }

    uint32_t build_from_struct_md(uint32_t md_id, uint32_t hint_size, int depth) {
        if (depth > 16) return UINT32_MAX;
        const auto *sti = get_md(md_id);
        if (!sti || sti->kind != nm::air::MdKind::Node) return UINT32_MAX;
        const auto &ops = sti->operands;
        std::vector<NmMaliReflStructMember> local_m;
        uint32_t max_end = 0u;
        size_t j = 0u;
        while (j < ops.size()) {
            uint64_t bo = 0u, bs = 0u, fl = 0u;
            std::string tn, fn;
            if (j + 4u < ops.size() &&
                md_u64(ops[j], bo) &&
                md_u64(ops[j + 1u], bs) &&
                md_u64(ops[j + 2u], fl) &&
                md_str(ops[j + 3u], tn) &&
                md_str(ops[j + 4u], fn)) {
                j += 5u;
                NmMaliReflStructMember sm{};
                sm.name = fn;
                sm.offset = static_cast<uint32_t>(bo);
                sm.data_type = parse_mtl_data_type_name_refl(tn);
                max_end = std::max<uint32_t>(max_end, static_cast<uint32_t>(bo + bs));

                uint32_t child_struct_md = 0u;
                uint32_t child_array_md = 0u;
                uint32_t indirect_md = 0u;
                while (j < ops.size()) {
                    std::string tag;
                    if (!md_str(ops[j], tag)) break;
                    if (tag == "air.indirect_argument" && j + 1u < ops.size()) {
                        indirect_md = ops[j + 1u];
                        j += 2u;
                    } else if (tag == "air.struct_type_info" && j + 1u < ops.size()) {
                        child_struct_md = ops[j + 1u];
                        j += 2u;
                    } else if (tag == "air.array_type_info" && j + 1u < ops.size()) {
                        child_array_md = ops[j + 1u];
                        j += 2u;
                    } else {
                        ++j;
                    }
                }

                uint32_t ind_access = kReflMtlAccessReadOnly;
                uint32_t ind_buf_align = 1u;
                uint32_t ind_buf_size = static_cast<uint32_t>(bs);
                bool ind_is_buf = false, ind_is_tex = false, ind_is_smp = false;
                if (indirect_md != 0u) {
                    const auto *imd = get_md(indirect_md);
                    if (imd && imd->kind == nm::air::MdKind::Node) {
                        for (size_t k = 0u; k < imd->operands.size(); ++k) {
                            std::string ik;
                            if (!md_str(imd->operands[k], ik)) continue;
                            uint64_t iv = 0u;
                            if (ik == "air.location_index" && k + 1u < imd->operands.size() && md_u64(imd->operands[k + 1u], iv)) {
                                sm.argument_index = static_cast<uint32_t>(iv);
                            } else if (ik == "air.buffer" || ik == "air.indirect_buffer") {
                                ind_is_buf = true;
                            } else if (ik == "air.texture") {
                                ind_is_tex = true;
                            } else if (ik == "air.sampler") {
                                ind_is_smp = true;
                            } else if (ik == "air.read") {
                                ind_access = kReflMtlAccessReadOnly;
                            } else if (ik == "air.write") {
                                ind_access = kReflMtlAccessWriteOnly;
                            } else if (ik == "air.read_write") {
                                ind_access = kReflMtlAccessReadWrite;
                            } else if (ik == "air.arg_type_align_size" && k + 1u < imd->operands.size() && md_u64(imd->operands[k + 1u], iv)) {
                                ind_buf_align = std::max<uint32_t>(1u, static_cast<uint32_t>(iv));
                            } else if (ik == "air.arg_type_size" && k + 1u < imd->operands.size() && md_u64(imd->operands[k + 1u], iv)) {
                                ind_buf_size = static_cast<uint32_t>(iv);
                            } else if (ik == "air.struct_type_info" && k + 1u < imd->operands.size() && child_struct_md == 0u) {
                                child_struct_md = imd->operands[k + 1u];
                            } else if (ik == "air.array_type_info" && k + 1u < imd->operands.size() && child_array_md == 0u) {
                                child_array_md = imd->operands[k + 1u];
                            }
                        }
                    }
                }

                if (ind_is_tex || sm.data_type == kReflMtlDataTexture) {
                    sm.data_type = kReflMtlDataTexture;
                    NmMaliReflTypeNode tx = make_empty_node(kReflMtlDataTexture);
                    uint32_t is_ms = 0u;
                    parse_tex_info_from_name_refl(tn, tx.texture_type, tx.texture_data_type, tx.is_depth_texture, is_ms);
                    tx.access = ind_access;
                    sm.type_idx = push_node(tx);
                } else if (ind_is_smp || sm.data_type == kReflMtlDataSampler) {
                    sm.data_type = kReflMtlDataSampler;
                } else if (ind_is_buf) {
                    sm.data_type = kReflMtlDataPointer;
                    uint32_t elem_idx = UINT32_MAX;
                    if (child_struct_md != 0u) {
                        elem_idx = build_from_struct_md(child_struct_md, ind_buf_size, depth + 1);
                    } else if (child_array_md != 0u) {
                        elem_idx = build_from_array_md(child_array_md, ind_buf_size, depth + 1);
                    } else {
                        NmMaliReflTypeNode en = make_empty_node(parse_mtl_data_type_name_refl(tn));
                        en.data_size = ind_buf_size;
                        elem_idx = push_node(en);
                    }
                    NmMaliReflTypeNode pn = make_empty_node(kReflMtlDataPointer);
                    pn.element_type_idx = elem_idx;
                    pn.alignment = ind_buf_align;
                    pn.data_size = ind_buf_size;
                    pn.access = ind_access;
                    sm.type_idx = push_node(pn);
                } else if (child_struct_md != 0u) {
                    sm.data_type = kReflMtlDataStruct;
                    sm.type_idx = build_from_struct_md(child_struct_md, static_cast<uint32_t>(bs), depth + 1);
                } else if (child_array_md != 0u) {
                    sm.data_type = kReflMtlDataArray;
                    sm.type_idx = build_from_array_md(child_array_md, static_cast<uint32_t>(bs), depth + 1);
                }
                local_m.push_back(std::move(sm));
            } else {
                ++j;
            }
        }
        NmMaliReflTypeNode sn = make_empty_node(kReflMtlDataStruct);
        sn.member_start = static_cast<uint32_t>(members.size());
        sn.member_count = static_cast<uint32_t>(local_m.size());
        sn.data_size = hint_size ? hint_size : max_end;
        members.insert(members.end(),
                       std::make_move_iterator(local_m.begin()),
                       std::make_move_iterator(local_m.end()));
        return push_node(sn);
    }
};

} // namespace

bool nm_mali_inspect_function_reflection(
    const uint8_t *bytes,
    size_t size,
    const std::string &function_name,
    const std::unordered_map<uint32_t, nm::air::FuncConstBinding> &indexed_fcs,
    const std::vector<NmNamedFuncConst> &named_fcs,
    NmMaliInspectedReflection &out_refl,
    std::string &out_err) {
    out_refl = {};
    if (!bytes || size < 4u) {
        out_err = "inspect_function_reflection: null or empty bytes";
        return false;
    }

    const uint8_t *bc_ptr = bytes;
    size_t bc_len = size;
    std::string target_fn = function_name;
    nm::air::MtlbArchive lib{};
    std::string perr;
    if (nm::air::parse_mtlb(bytes, size, false, lib, perr)) {
        const nm::air::MtlbFunctionEntry *found = nullptr;
        if (!target_fn.empty()) {
            found = lib.find_function(target_fn);
        } else if (lib.functions.size() == 1u) {
            found = &lib.functions[0];
            target_fn = found->name;
        }
        if (!found || !found->has_bitcode || !found->bitcode_ptr || found->bitcode_size == 0u) {
            out_err = "inspect_function_reflection: function bitcode not found: " + target_fn;
            return false;
        }
        bc_ptr = found->bitcode_ptr;
        bc_len = found->bitcode_size;
    } else if (!nm::air::unwrap_bitcode(bytes, size, bc_ptr, bc_len, perr)) {
        out_err = "inspect_function_reflection: invalid MTLB/bitcode: " + perr;
        return false;
    }

    nm::air::AirModule mod{};
    std::string berr, merr;
    if (!nm::air::parse_air_bitcode(bc_ptr, bc_len, mod, berr) ||
        !nm::air::parse_air_metadata(mod, merr)) {
        out_err = "inspect_function_reflection: AIR parse failed: " + (berr.empty() ? merr : berr);
        return false;
    }

    const nm::air::AirEntryPointMeta *entry = nullptr;
    if (!target_fn.empty()) {
        for (const auto &ep : mod.entries) {
            if (ep.func_name == target_fn) { entry = &ep; break; }
        }
    } else if (mod.entries.size() == 1u) {
        entry = &mod.entries[0];
    }
    if (!entry) {
        out_err = "inspect_function_reflection: entry point not found: " + target_fn;
        return false;
    }

    std::unordered_map<uint32_t, nm::air::FuncConstBinding> fc_map = indexed_fcs;
    if (!named_fcs.empty() && !mod.func_constants.empty()) {
        for (const auto &nfc : named_fcs) {
            if (nfc.name.empty()) continue;
            for (const auto &meta_fc : mod.func_constants) {
                if (meta_fc.user_name == nfc.name) {
                    nm::air::FuncConstBinding b = nfc.binding;
                    b.index = meta_fc.index;
                    fc_map[b.index] = b;
                    break;
                }
            }
        }
    }

    const nm::air::AirFunction *afn = mod.lookup_function(entry->func_val_id);
    if (!afn) afn = mod.find_function_by_name(entry->func_name);

    MaliReflArenaBuilder arena{mod, {}, {}};
    out_refl.arguments.reserve(entry->inputs.size());

    for (const auto &raw_a : entry->inputs) {
        if (raw_a.kind != nm::air::AirArgKind::Buffer &&
            raw_a.kind != nm::air::AirArgKind::ArgumentBuffer &&
            raw_a.kind != nm::air::AirArgKind::Texture &&
            raw_a.kind != nm::air::AirArgKind::Sampler &&
            raw_a.kind != nm::air::AirArgKind::VisibleFunctionTable) {
            continue;
        }

        NmMaliReflArgument ra{};
        ra.name = raw_a.arg_name;
        ra.index = raw_a.location_index;
        uint32_t dyn_idx = 0u;
        if (eval_argbuf_fc_global_u32(mod, fc_map, raw_a.location_index_global_val_id, dyn_idx)) {
            ra.index = dyn_idx;
        }

        uint32_t arr_len = raw_a.array_length;
        uint32_t dyn_al = 0u;
        if (eval_argbuf_fc_global_u32(mod, fc_map, raw_a.array_length_global_val_id, dyn_al)) {
            arr_len = dyn_al;
        }
        ra.array_length = (arr_len > 1u) ? arr_len : 0u;

        bool active = !raw_a.unused;
        uint32_t pred_v = 1u;
        if (active && eval_argbuf_fc_global_u32(mod, fc_map, raw_a.fc_pred_global_val_id, pred_v) && pred_v == 0u) {
            active = false;
        }
        ra.active = active;

        uint32_t pointee_tid = UINT32_MAX;
        if (afn && raw_a.arg_index < afn->arg_type_ids.size()) {
            const uint32_t atid = afn->arg_type_ids[raw_a.arg_index];
            if (atid < mod.types.size() && mod.types[atid].kind == nm::air::TypeKind::Pointer) {
                pointee_tid = mod.types[atid].elem_type;
            }
        }

        if (raw_a.kind == nm::air::AirArgKind::Buffer && raw_a.address_space == 3u) {
            ra.type = kReflMtlArgThreadgroupMemory;
            ra.access = raw_a.access ? map_air_access_to_mtl_refl(raw_a.access) : kReflMtlAccessReadWrite;
            uint32_t align = raw_a.type_align;
            uint32_t sz = raw_a.type_size;
            if (pointee_tid < mod.types.size()) {
                if (align == 0u) align = mod.type_align_bytes(pointee_tid);
                if (sz == 0u) sz = mod.type_size_bytes(pointee_tid);
            }
            ra.threadgroup_alignment = std::max<uint32_t>(1u, align);
            ra.threadgroup_data_size = sz;
        } else if (raw_a.kind == nm::air::AirArgKind::Buffer ||
                   raw_a.kind == nm::air::AirArgKind::ArgumentBuffer) {
            ra.type = kReflMtlArgBuffer;
            ra.access = (raw_a.address_space == 2u) ? kReflMtlAccessReadOnly : map_air_access_to_mtl_refl(raw_a.access);
            uint32_t align = raw_a.type_align;
            uint32_t sz = raw_a.type_size ? raw_a.type_size : raw_a.buffer_size;
            if (pointee_tid < mod.types.size()) {
                if (align == 0u) align = mod.type_align_bytes(pointee_tid);
                if (sz == 0u) sz = mod.type_size_bytes(pointee_tid);
            }
            ra.buffer_alignment = std::max<uint32_t>(1u, align);

            uint32_t pt_idx = UINT32_MAX;
            if (raw_a.struct_type_info_md_id != 0u) {
                pt_idx = arena.build_from_struct_md(raw_a.struct_type_info_md_id, sz, 0);
            } else if (raw_a.array_type_info_md_id != 0u) {
                pt_idx = arena.build_from_array_md(raw_a.array_type_info_md_id, sz, 0);
            } else if (pointee_tid < mod.types.size() &&
                       (mod.types[pointee_tid].kind == nm::air::TypeKind::Struct ||
                        mod.types[pointee_tid].kind == nm::air::TypeKind::Array)) {
                pt_idx = arena.build_from_air_type(pointee_tid, 0);
            }

            if (pt_idx != UINT32_MAX) {
                ra.buffer_type_idx = pt_idx;
                ra.buffer_data_type = arena.types[pt_idx].data_type;
                if (sz == 0u) sz = arena.types[pt_idx].data_size;
            } else {
                uint32_t dt = parse_mtl_data_type_name_refl(raw_a.type_name);
                if (dt == kReflMtlDataNone && pointee_tid < mod.types.size()) {
                    dt = infer_mtl_data_type_from_air_type_refl(mod, pointee_tid);
                }
                ra.buffer_data_type = dt;
                NmMaliReflTypeNode en = MaliReflArenaBuilder::make_empty_node(dt);
                en.data_size = sz;
                pt_idx = arena.push_node(en);
            }
            ra.buffer_data_size = sz;

            NmMaliReflTypeNode pn = MaliReflArenaBuilder::make_empty_node(kReflMtlDataPointer);
            pn.element_type_idx = pt_idx;
            pn.alignment = ra.buffer_alignment;
            pn.data_size = ra.buffer_data_size;
            pn.access = ra.access;
            pn.is_argument_buffer = (raw_a.kind == nm::air::AirArgKind::ArgumentBuffer) ? 1u : 0u;
            ra.pointer_type_idx = arena.push_node(pn);
        } else if (raw_a.kind == nm::air::AirArgKind::Texture) {
            ra.type = kReflMtlArgTexture;
            ra.access = map_air_access_to_mtl_refl(raw_a.access);
            uint32_t is_depth = 0u, is_ms = 0u;
            if (!raw_a.type_name.empty()) {
                parse_tex_info_from_name_refl(raw_a.type_name, ra.texture_type, ra.texture_data_type,
                                              is_depth, is_ms);
            } else {
                ra.texture_type = map_air_tex_to_mtl_type_refl(raw_a.tex_dim, raw_a.tex_array);
                ra.texture_data_type = kReflMtlDataFloat;
                is_depth = raw_a.tex_depth ? 1u : 0u;
                is_ms = (raw_a.tex_dim == 6u) ? 1u : 0u;
            }
            ra.is_depth_texture = (is_depth != 0u);
            ra.is_multisampled = (is_ms != 0u);
        } else if (raw_a.kind == nm::air::AirArgKind::Sampler) {
            ra.type = kReflMtlArgSampler;
            ra.access = kReflMtlAccessReadOnly;
        } else if (raw_a.kind == nm::air::AirArgKind::VisibleFunctionTable) {
            ra.type = kReflMtlArgVisibleFunctionTable;
            ra.access = kReflMtlAccessReadOnly;
        }

        out_refl.arguments.push_back(std::move(ra));
    }

    switch (entry->stage) {
        case nm::air::AirStage::Vertex:   out_refl.stage = NM_AIR_STAGE_VERTEX; break;
        case nm::air::AirStage::Fragment: out_refl.stage = NM_AIR_STAGE_FRAGMENT; break;
        case nm::air::AirStage::Compute:  out_refl.stage = NM_AIR_STAGE_COMPUTE; break;
        default:                          out_refl.stage = NM_AIR_STAGE_UNKNOWN; break;
    }
    out_refl.types = std::move(arena.types);
    out_refl.members = std::move(arena.members);
    return true;
}

} // namespace nm::mali

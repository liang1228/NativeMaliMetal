// SPDX-License-Identifier: MIT
/*
 * Stage-10 NativeMaliMetal Phase 2–4: Pure C11 Mali CSF v13 (Immortalis-G925 / PAN_ARCH=13)
 * Hardware Descriptor & Command Stream Emitter.
 *
 * Uses Mesa panfrost genxml v13 (v13_pack.h, cs_builder.h) and libpan-arch-v13.a directly.
 * Supports:
 *   - Compute dispatches (SSBO, WLS, TLS, Tier-2 GlobalAddr, native Valhall Blit kernels)
 *   - Zero-copy linear texture-over-buffer views AND AFBC 16x16 sampled textures
 *   - 3D IDVS2 + Fragment passes: 1–4 MRTs, BGRA8_SRGB/RGBA8_SRGB/RGBA16_FLOAT, AFBC 16x16 RTs
 *   - Native NoAttachmentPass (dummy PIPE_FORMAT_NONE RT0, MALI_BLEND_MODE_OFF)
 *   - TBDR Memoryless (on-chip 64 KiB color + 64 KiB Z tilebuffer only, 0 DRAM BO/writeback)
 *   - Mali v13 Hardware HSR Prepass (Hidden Surface Removal)
 *   - Dual-plane Depth32Float & Stencil8 (ZS_CRC_EXTENSION + DEPTH_STENCIL state)
 *   - Fixed-function alpha blending + Indexed draws (UINT16/UINT32) + Multi-Draw single-FBD batching
 * Zero Vulkan, zero PanVK, zero metal2vulkan.
 */

#ifndef PAN_ARCH
#define PAN_ARCH 13
#endif

#include "nm_mali_csf.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "drm-uapi/drm_fourcc.h"
#include "compiler/nir/nir_builder.h"
#include "panfrost/compiler/pan_compiler.h"
#include "panfrost/compiler/pan_nir.h"
#include "util/bitscan.h"
#include "util/macros.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"

#include "genxml/gen_macros.h"
#include "genxml/cs_builder.h"

#include "model/pan_model.h"
#include "pan_afbc.h"
#include "pan_blend.h"
#include "pan_desc.h"
#include "pan_earlyzs.h"
#include "pan_encoder.h"
#include "pan_fb.h"
#include "pan_format.h"
#include "pan_image.h"
#include "pan_layout.h"
#include "pan_mod.h"
#include "pan_props.h"
#include "pan_samples.h"
#include "pan_shader.h"
#include "pan_texture.h"

/* Process-wide Mesa NIR + Valhall compiler lock (defined in mali_valhall_pipeline.cpp). */
extern void nm_mali_mesa_compiler_lock(void);
extern void nm_mali_mesa_compiler_unlock(void);

/* Scoreboard slot layout matching PanVK v13 & XringMaliCsf kernel submit packet (r124..r127 reserved). */
enum {
    NM_SB_LS             = 0,
    NM_SB_DEFERRED_SYNC  = 1,
    NM_SB_DEFERRED_FLUSH = 2,
    NM_SB_ITER_0         = 3,
};

#define NM_SB_WAIT_ITER_0   BITFIELD_BIT(NM_SB_ITER_0)
#define NM_SRT_TABLE_ALIGN  4u /* MALI_RESOURCE_TABLE_SIZE_ALIGNMENT */
#define NM_SRT_TEX_BASE     32u
#define NM_SRT_SAMPLER_BASE 160u
#define NM_SRT_DUMMY_SAMPLER_SLOT 255u

/* Driver FAU word offsets (must match nm_mali_compiler.h exactly). */
enum {
    NM_FAU_CS_NUM_WORKGROUPS     = 0u,
    NM_FAU_CS_WORKGROUP_SIZE     = 4u,
    NM_FAU_CS_BASE_WORKGROUP_ID  = 8u,
    NM_FAU_CS_BASE_GLOBAL_ID     = 12u,
    NM_FAU_CS_THREADS_PER_GRID   = 16u,

    NM_FAU_GFX_VIEWPORT_SCALE    = 0u,
    NM_FAU_GFX_VIEWPORT_OFFSET   = 4u,
    NM_FAU_GFX_FIRST_VERTEX      = 8u,
    NM_FAU_GFX_BASE_INSTANCE     = 9u,
    NM_FAU_GFX_NOPERSP_VARYINGS  = 10u,
    NM_FAU_GFX_BLEND_CONST_RGBA  = 12u,
    NM_FAU_GFX_RT_CONV           = 16u,
};

static _Thread_local char g_csf_last_err[64] = "";

static inline int32_t csf_fail(int32_t rc, const char *why) {
    if (why) {
        size_t n = strlen(why);
        if (n >= sizeof(g_csf_last_err)) n = sizeof(g_csf_last_err) - 1u;
        memcpy(g_csf_last_err, why, n);
        g_csf_last_err[n] = '\0';
    }
    return rc;
}

const char *nm_mali_csf_last_error(void) {
    return g_csf_last_err;
}

static inline bool is_pow2_u64(uint64_t x) {
    return x != 0u && (x & (x - 1u)) == 0u;
}

static inline uint32_t f32_to_u32(float f) {
    uint32_t u = 0;
    memcpy(&u, &f, sizeof(u));
    return u;
}

void nm_mali_csf_hw_props_violin_g925(NmMaliCsfHwProps *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    out->gpu_id = NM_MALI_CSF_GPU_ID_VIOLIN_G925;
    out->gpu_variant = NM_MALI_CSF_VARIANT_VIOLIN_G925;
    out->core_count = 16u;
    out->max_threads_per_wg = 1024u;
    out->max_threads_per_core = 2048u;
    out->max_tasks_per_core = 16u;
    out->tiler_max_levels = 8u;
    out->tiler_chunk_size = 2u * 1024u * 1024u;
    out->cs_reg_count = NM_MALI_CSF_REG_COUNT_V13;
    out->unpreserved_cs_reg_count = NM_MALI_CSF_KERN_REG_COUNT_V13;
    out->core_id_range = 27u; /* util_last_bit64(0x5770677) = 27 on violin Immortalis-G925 MC16 */
}

uint32_t nm_mali_csf_format_bpp(uint32_t fmt) {
    switch (fmt) {
    case NM_MALI_CSF_FMT_R8_UNORM:
    case NM_MALI_CSF_FMT_R8_SRGB:
    case NM_MALI_CSF_FMT_A8_UNORM:
    case NM_MALI_CSF_FMT_R8_SNORM:
    case NM_MALI_CSF_FMT_R8_UINT:
    case NM_MALI_CSF_FMT_R8_SINT:
    case NM_MALI_CSF_FMT_STENCIL8:
    case NM_MALI_CSF_FMT_X32_STENCIL8:
        return 1u;
    case NM_MALI_CSF_FMT_R16_UNORM:
    case NM_MALI_CSF_FMT_R16_SNORM:
    case NM_MALI_CSF_FMT_R16_FLOAT:
    case NM_MALI_CSF_FMT_R16_UINT:
    case NM_MALI_CSF_FMT_R16_SINT:
    case NM_MALI_CSF_FMT_RG8_UNORM:
    case NM_MALI_CSF_FMT_RG8_SRGB:
    case NM_MALI_CSF_FMT_RG8_SNORM:
    case NM_MALI_CSF_FMT_RG8_UINT:
    case NM_MALI_CSF_FMT_RG8_SINT:
    case NM_MALI_CSF_FMT_DEPTH16_UNORM:
    case NM_MALI_CSF_FMT_B5G6R5_UNORM:
    case NM_MALI_CSF_FMT_ABGR4_UNORM:
    case NM_MALI_CSF_FMT_BGR5A1_UNORM:
    case NM_MALI_CSF_FMT_A1BGR5_UNORM:
        return 2u;
    case NM_MALI_CSF_FMT_RGBA8_UNORM:
    case NM_MALI_CSF_FMT_BGRA8_UNORM:
    case NM_MALI_CSF_FMT_BGRA8_SRGB:
    case NM_MALI_CSF_FMT_RGBA8_SRGB:
    case NM_MALI_CSF_FMT_RGBA8_SNORM:
    case NM_MALI_CSF_FMT_RGBA8_UINT:
    case NM_MALI_CSF_FMT_RGBA8_SINT:
    case NM_MALI_CSF_FMT_RG16_FLOAT:
    case NM_MALI_CSF_FMT_RG16_UNORM:
    case NM_MALI_CSF_FMT_RG16_SNORM:
    case NM_MALI_CSF_FMT_RG16_UINT:
    case NM_MALI_CSF_FMT_RG16_SINT:
    case NM_MALI_CSF_FMT_RGB10A2_UNORM:
    case NM_MALI_CSF_FMT_RGB10A2_UINT:
    case NM_MALI_CSF_FMT_BGR10A2_UNORM:
    case NM_MALI_CSF_FMT_RG11B10_FLOAT:
    case NM_MALI_CSF_FMT_RGB9E5_FLOAT:
    case NM_MALI_CSF_FMT_R32_FLOAT:
    case NM_MALI_CSF_FMT_R32_UINT:
    case NM_MALI_CSF_FMT_R32_SINT:
    case NM_MALI_CSF_FMT_DEPTH32_FLOAT:
        return 4u;
    case NM_MALI_CSF_FMT_RGBA16_FLOAT:
    case NM_MALI_CSF_FMT_RGBA16_UNORM:
    case NM_MALI_CSF_FMT_RGBA16_SNORM:
    case NM_MALI_CSF_FMT_RGBA16_UINT:
    case NM_MALI_CSF_FMT_RGBA16_SINT:
    case NM_MALI_CSF_FMT_RG32_FLOAT:
    case NM_MALI_CSF_FMT_RG32_UINT:
    case NM_MALI_CSF_FMT_RG32_SINT:
        return 8u;
    case NM_MALI_CSF_FMT_RGBA32_FLOAT:
    case NM_MALI_CSF_FMT_RGBA32_UINT:
    case NM_MALI_CSF_FMT_RGBA32_SINT:
        return 16u;
    default:
        return 0u;
    }
}

static enum pipe_format nm_format_to_pipe(uint32_t fmt) {
    switch (fmt) {
    case NM_MALI_CSF_FMT_RGBA8_UNORM:    return PIPE_FORMAT_R8G8B8A8_UNORM;
    case NM_MALI_CSF_FMT_BGRA8_UNORM:    return PIPE_FORMAT_B8G8R8A8_UNORM;
    case NM_MALI_CSF_FMT_BGRA8_SRGB:     return PIPE_FORMAT_B8G8R8A8_SRGB;
    case NM_MALI_CSF_FMT_RGBA16_FLOAT:   return PIPE_FORMAT_R16G16B16A16_FLOAT;
    case NM_MALI_CSF_FMT_RGBA8_SRGB:     return PIPE_FORMAT_R8G8B8A8_SRGB;
    case NM_MALI_CSF_FMT_R8_UNORM:       return PIPE_FORMAT_R8_UNORM;
    case NM_MALI_CSF_FMT_R32_FLOAT:      return PIPE_FORMAT_R32_FLOAT;
    case NM_MALI_CSF_FMT_R32_UINT:       return PIPE_FORMAT_R32_UINT;
    case NM_MALI_CSF_FMT_DEPTH32_FLOAT:  return PIPE_FORMAT_Z32_FLOAT;
    case NM_MALI_CSF_FMT_STENCIL8:       return PIPE_FORMAT_S8_UINT;
    case NM_MALI_CSF_FMT_X32_STENCIL8:   return PIPE_FORMAT_S8_UINT;
    case NM_MALI_CSF_FMT_A8_UNORM:       return PIPE_FORMAT_A8_UNORM;
    case NM_MALI_CSF_FMT_R8_SNORM:       return PIPE_FORMAT_R8_SNORM;
    case NM_MALI_CSF_FMT_R8_UINT:        return PIPE_FORMAT_R8_UINT;
    case NM_MALI_CSF_FMT_R8_SINT:        return PIPE_FORMAT_R8_SINT;
    case NM_MALI_CSF_FMT_R16_UNORM:      return PIPE_FORMAT_R16_UNORM;
    case NM_MALI_CSF_FMT_R16_SNORM:      return PIPE_FORMAT_R16_SNORM;
    case NM_MALI_CSF_FMT_R16_FLOAT:      return PIPE_FORMAT_R16_FLOAT;
    case NM_MALI_CSF_FMT_R16_UINT:       return PIPE_FORMAT_R16_UINT;
    case NM_MALI_CSF_FMT_R16_SINT:       return PIPE_FORMAT_R16_SINT;
    case NM_MALI_CSF_FMT_RG8_UNORM:      return PIPE_FORMAT_R8G8_UNORM;
    case NM_MALI_CSF_FMT_RG8_SNORM:      return PIPE_FORMAT_R8G8_SNORM;
    case NM_MALI_CSF_FMT_RG8_UINT:       return PIPE_FORMAT_R8G8_UINT;
    case NM_MALI_CSF_FMT_RG8_SINT:       return PIPE_FORMAT_R8G8_SINT;
    case NM_MALI_CSF_FMT_RG16_FLOAT:     return PIPE_FORMAT_R16G16_FLOAT;
    case NM_MALI_CSF_FMT_RG16_UNORM:     return PIPE_FORMAT_R16G16_UNORM;
    case NM_MALI_CSF_FMT_RG16_SNORM:     return PIPE_FORMAT_R16G16_SNORM;
    case NM_MALI_CSF_FMT_RG16_UINT:      return PIPE_FORMAT_R16G16_UINT;
    case NM_MALI_CSF_FMT_RG16_SINT:      return PIPE_FORMAT_R16G16_SINT;
    case NM_MALI_CSF_FMT_RGB10A2_UNORM:  return PIPE_FORMAT_R10G10B10A2_UNORM;
    case NM_MALI_CSF_FMT_BGR10A2_UNORM:  return PIPE_FORMAT_B10G10R10A2_UNORM;
    case NM_MALI_CSF_FMT_RG11B10_FLOAT:  return PIPE_FORMAT_R11G11B10_FLOAT;
    case NM_MALI_CSF_FMT_RGB9E5_FLOAT:   return PIPE_FORMAT_R9G9B9E5_FLOAT;
    case NM_MALI_CSF_FMT_RGBA8_SNORM:    return PIPE_FORMAT_R8G8B8A8_SNORM;
    case NM_MALI_CSF_FMT_RGBA8_UINT:     return PIPE_FORMAT_R8G8B8A8_UINT;
    case NM_MALI_CSF_FMT_RGBA8_SINT:     return PIPE_FORMAT_R8G8B8A8_SINT;
    case NM_MALI_CSF_FMT_R32_SINT:       return PIPE_FORMAT_R32_SINT;
    case NM_MALI_CSF_FMT_RG32_FLOAT:     return PIPE_FORMAT_R32G32_FLOAT;
    case NM_MALI_CSF_FMT_RG32_UINT:      return PIPE_FORMAT_R32G32_UINT;
    case NM_MALI_CSF_FMT_RG32_SINT:      return PIPE_FORMAT_R32G32_SINT;
    case NM_MALI_CSF_FMT_RGBA16_UNORM:   return PIPE_FORMAT_R16G16B16A16_UNORM;
    case NM_MALI_CSF_FMT_RGBA16_SNORM:   return PIPE_FORMAT_R16G16B16A16_SNORM;
    case NM_MALI_CSF_FMT_RGBA16_UINT:    return PIPE_FORMAT_R16G16B16A16_UINT;
    case NM_MALI_CSF_FMT_RGBA16_SINT:    return PIPE_FORMAT_R16G16B16A16_SINT;
    case NM_MALI_CSF_FMT_RGBA32_FLOAT:   return PIPE_FORMAT_R32G32B32A32_FLOAT;
    case NM_MALI_CSF_FMT_RGBA32_UINT:    return PIPE_FORMAT_R32G32B32A32_UINT;
    case NM_MALI_CSF_FMT_RGBA32_SINT:    return PIPE_FORMAT_R32G32B32A32_SINT;
    case NM_MALI_CSF_FMT_DEPTH16_UNORM:  return PIPE_FORMAT_Z16_UNORM;
    case NM_MALI_CSF_FMT_B5G6R5_UNORM:   return PIPE_FORMAT_B5G6R5_UNORM;
    /* ASTC 2D LDR / sRGB */
    case NM_MALI_CSF_FMT_ASTC_4X4_LDR:    return PIPE_FORMAT_ASTC_4x4;
    case NM_MALI_CSF_FMT_ASTC_4X4_SRGB:   return PIPE_FORMAT_ASTC_4x4_SRGB;
    case NM_MALI_CSF_FMT_ASTC_5X5_LDR:    return PIPE_FORMAT_ASTC_5x5;
    case NM_MALI_CSF_FMT_ASTC_5X5_SRGB:   return PIPE_FORMAT_ASTC_5x5_SRGB;
    case NM_MALI_CSF_FMT_ASTC_6X6_LDR:    return PIPE_FORMAT_ASTC_6x6;
    case NM_MALI_CSF_FMT_ASTC_6X6_SRGB:   return PIPE_FORMAT_ASTC_6x6_SRGB;
    case NM_MALI_CSF_FMT_ASTC_8X8_LDR:    return PIPE_FORMAT_ASTC_8x8;
    case NM_MALI_CSF_FMT_ASTC_8X8_SRGB:   return PIPE_FORMAT_ASTC_8x8_SRGB;
    case NM_MALI_CSF_FMT_ASTC_10X10_LDR:  return PIPE_FORMAT_ASTC_10x10;
    case NM_MALI_CSF_FMT_ASTC_10X10_SRGB: return PIPE_FORMAT_ASTC_10x10_SRGB;
    case NM_MALI_CSF_FMT_ASTC_12X12_LDR:  return PIPE_FORMAT_ASTC_12x12;
    case NM_MALI_CSF_FMT_ASTC_12X12_SRGB: return PIPE_FORMAT_ASTC_12x12_SRGB;
    /* ETC2 / EAC */
    case NM_MALI_CSF_FMT_EAC_R11_UNORM:   return PIPE_FORMAT_ETC2_R11_UNORM;
    case NM_MALI_CSF_FMT_EAC_R11_SNORM:   return PIPE_FORMAT_ETC2_R11_SNORM;
    case NM_MALI_CSF_FMT_EAC_RG11_UNORM:  return PIPE_FORMAT_ETC2_RG11_UNORM;
    case NM_MALI_CSF_FMT_EAC_RG11_SNORM:  return PIPE_FORMAT_ETC2_RG11_SNORM;
    case NM_MALI_CSF_FMT_ETC2_RGB8:       return PIPE_FORMAT_ETC2_RGB8;
    case NM_MALI_CSF_FMT_ETC2_RGB8_SRGB:  return PIPE_FORMAT_ETC2_SRGB8;
    case NM_MALI_CSF_FMT_ETC2_RGB8A1:     return PIPE_FORMAT_ETC2_RGB8A1;
    case NM_MALI_CSF_FMT_ETC2_RGB8A1_SRGB:return PIPE_FORMAT_ETC2_SRGB8A1;
    case NM_MALI_CSF_FMT_EAC_RGBA8:       return PIPE_FORMAT_ETC2_RGBA8;
    case NM_MALI_CSF_FMT_EAC_RGBA8_SRGB:  return PIPE_FORMAT_ETC2_SRGBA8;
    /* BC1 / BC3 / BC5 / BC7 */
    case NM_MALI_CSF_FMT_BC1_RGBA:        return PIPE_FORMAT_DXT1_RGBA;
    case NM_MALI_CSF_FMT_BC1_RGBA_SRGB:   return PIPE_FORMAT_DXT1_SRGBA;
    case NM_MALI_CSF_FMT_BC3_RGBA:        return PIPE_FORMAT_DXT5_RGBA;
    case NM_MALI_CSF_FMT_BC3_RGBA_SRGB:   return PIPE_FORMAT_DXT5_SRGBA;
    case NM_MALI_CSF_FMT_BC5_RG_UNORM:    return PIPE_FORMAT_RGTC2_UNORM;
    case NM_MALI_CSF_FMT_BC7_RGBA:        return PIPE_FORMAT_BPTC_RGBA_UNORM;
    case NM_MALI_CSF_FMT_BC7_RGBA_SRGB:   return PIPE_FORMAT_BPTC_SRGBA;
    case NM_MALI_CSF_FMT_R8_SRGB:         return PIPE_FORMAT_R8_SRGB;
    case NM_MALI_CSF_FMT_RG8_SRGB:        return PIPE_FORMAT_R8G8_SRGB;
    case NM_MALI_CSF_FMT_ABGR4_UNORM:     return PIPE_FORMAT_A4B4G4R4_UNORM;
    case NM_MALI_CSF_FMT_BGR5A1_UNORM:    return PIPE_FORMAT_B5G5R5A1_UNORM;
    case NM_MALI_CSF_FMT_A1BGR5_UNORM:    return PIPE_FORMAT_R5G5B5A1_UNORM;
    case NM_MALI_CSF_FMT_RGB10A2_UINT:    return PIPE_FORMAT_R10G10B10A2_UINT;
    /* Full ASTC 2D non-square LDR/sRGB + ASTC 4x4 HDR + BC2/BC4/BC5_SNORM/BC6H */
    case NM_MALI_CSF_FMT_ASTC_5X4_LDR:    return PIPE_FORMAT_ASTC_5x4;
    case NM_MALI_CSF_FMT_ASTC_5X4_SRGB:   return PIPE_FORMAT_ASTC_5x4_SRGB;
    case NM_MALI_CSF_FMT_ASTC_6X5_LDR:    return PIPE_FORMAT_ASTC_6x5;
    case NM_MALI_CSF_FMT_ASTC_6X5_SRGB:   return PIPE_FORMAT_ASTC_6x5_SRGB;
    case NM_MALI_CSF_FMT_ASTC_8X5_LDR:    return PIPE_FORMAT_ASTC_8x5;
    case NM_MALI_CSF_FMT_ASTC_8X5_SRGB:   return PIPE_FORMAT_ASTC_8x5_SRGB;
    case NM_MALI_CSF_FMT_ASTC_8X6_LDR:    return PIPE_FORMAT_ASTC_8x6;
    case NM_MALI_CSF_FMT_ASTC_8X6_SRGB:   return PIPE_FORMAT_ASTC_8x6_SRGB;
    case NM_MALI_CSF_FMT_ASTC_10X5_LDR:   return PIPE_FORMAT_ASTC_10x5;
    case NM_MALI_CSF_FMT_ASTC_10X5_SRGB:  return PIPE_FORMAT_ASTC_10x5_SRGB;
    case NM_MALI_CSF_FMT_ASTC_10X6_LDR:   return PIPE_FORMAT_ASTC_10x6;
    case NM_MALI_CSF_FMT_ASTC_10X6_SRGB:  return PIPE_FORMAT_ASTC_10x6_SRGB;
    case NM_MALI_CSF_FMT_ASTC_10X8_LDR:   return PIPE_FORMAT_ASTC_10x8;
    case NM_MALI_CSF_FMT_ASTC_10X8_SRGB:  return PIPE_FORMAT_ASTC_10x8_SRGB;
    case NM_MALI_CSF_FMT_ASTC_12X10_LDR:  return PIPE_FORMAT_ASTC_12x10;
    case NM_MALI_CSF_FMT_ASTC_12X10_SRGB: return PIPE_FORMAT_ASTC_12x10_SRGB;
    case NM_MALI_CSF_FMT_ASTC_4X4_HDR:    return PIPE_FORMAT_ASTC_4x4_FLOAT;
    case NM_MALI_CSF_FMT_BC2_RGBA:        return PIPE_FORMAT_DXT3_RGBA;
    case NM_MALI_CSF_FMT_BC2_RGBA_SRGB:   return PIPE_FORMAT_DXT3_SRGBA;
    case NM_MALI_CSF_FMT_BC4_R_UNORM:     return PIPE_FORMAT_RGTC1_UNORM;
    case NM_MALI_CSF_FMT_BC4_R_SNORM:     return PIPE_FORMAT_RGTC1_SNORM;
    case NM_MALI_CSF_FMT_BC5_RG_SNORM:    return PIPE_FORMAT_RGTC2_SNORM;
    case NM_MALI_CSF_FMT_BC6H_RGB_FLOAT:  return PIPE_FORMAT_BPTC_RGB_FLOAT;
    case NM_MALI_CSF_FMT_BC6H_RGB_UFLOAT: return PIPE_FORMAT_BPTC_RGB_UFLOAT;
    default:                              return PIPE_FORMAT_NONE;
    }
}

bool nm_mali_csf_format_is_compressed(uint32_t fmt) {
    enum pipe_format pfmt = nm_format_to_pipe(fmt);
    if (pfmt == PIPE_FORMAT_NONE) return false;
    return util_format_is_compressed(pfmt);
}

bool nm_mali_csf_format_block_info(uint32_t fmt, uint32_t *out_bw, uint32_t *out_bh, uint32_t *out_block_bytes) {
    enum pipe_format pfmt = nm_format_to_pipe(fmt);
    if (pfmt == PIPE_FORMAT_NONE) return false;
    if (out_bw) *out_bw = util_format_get_blockwidth(pfmt);
    if (out_bh) *out_bh = util_format_get_blockheight(pfmt);
    if (out_block_bytes) *out_block_bytes = util_format_get_blocksize(pfmt);
    return true;
}

static bool nm_tex_dim_to_mali(uint32_t tex_dim, enum mali_texture_dimension *out) {
    switch (tex_dim) {
    case NM_MALI_CSF_TEX_2D:
    case NM_MALI_CSF_TEX_2D_ARRAY:
    case NM_MALI_CSF_TEX_2D_MS:
        *out = MALI_TEXTURE_DIMENSION_2D;
        return true;
    case NM_MALI_CSF_TEX_1D:
        *out = MALI_TEXTURE_DIMENSION_1D;
        return true;
    case NM_MALI_CSF_TEX_3D:
        *out = MALI_TEXTURE_DIMENSION_3D;
        return true;
    case NM_MALI_CSF_TEX_CUBE:
        *out = MALI_TEXTURE_DIMENSION_CUBE;
        return true;
    default:
        return false;
    }
}

static uint64_t nm_afbc_modifier_for_pipe(enum pipe_format pfmt) {
    uint64_t flags = AFBC_FORMAT_MOD_BLOCK_SIZE_16x16 | AFBC_FORMAT_MOD_SPARSE;
    if (pan_afbc_can_ytr(pfmt)) {
        flags |= AFBC_FORMAT_MOD_YTR;
    }
    return DRM_FORMAT_MOD_ARM_AFBC(flags);
}

bool nm_mali_csf_format_supports_afbc(uint32_t fmt) {
    if (fmt == NM_MALI_CSF_FMT_A1BGR5_UNORM) return false;
    enum pipe_format pfmt = nm_format_to_pipe(fmt);
    if (pfmt == PIPE_FORMAT_NONE) return false;
    return pan_afbc_supports_format(PAN_ARCH, pfmt);
}

int32_t nm_mali_csf_query_image_layout_ex(uint32_t format, uint32_t tex_dim,
                                          uint32_t width, uint32_t height, uint32_t depth,
                                          uint32_t mip_levels, uint32_t array_size,
                                          uint32_t sample_count, uint32_t tiling,
                                          NmMaliCsfImageLayoutEx *out) {
    if (!out || width == 0u || width > 16384u || height == 0u || height > 16384u) {
        return NM_MALI_CSF_ERR_INVALID_ARG;
    }
    memset(out, 0, sizeof(*out));
    enum pipe_format pfmt = nm_format_to_pipe(format);
    if (pfmt == PIPE_FORMAT_NONE) return NM_MALI_CSF_ERR_UNSUPPORTED;

    enum mali_texture_dimension mdim = MALI_TEXTURE_DIMENSION_2D;
    if (!nm_tex_dim_to_mali(tex_dim, &mdim)) return NM_MALI_CSF_ERR_UNSUPPORTED;

    const uint32_t eff_depth = (tex_dim == NM_MALI_CSF_TEX_3D) ? (depth ? depth : 1u) : 1u;
    if (eff_depth == 0u || eff_depth > 2048u) return NM_MALI_CSF_ERR_INVALID_ARG;
    if (tex_dim == NM_MALI_CSF_TEX_1D && height != 1u) return NM_MALI_CSF_ERR_INVALID_ARG;

    const uint32_t eff_mips = mip_levels ? mip_levels : 1u;
    if (eff_mips > NM_MALI_CSF_MAX_MIP_LEVELS) return NM_MALI_CSF_ERR_INVALID_ARG;

    uint32_t eff_arr = array_size ? array_size : ((tex_dim == NM_MALI_CSF_TEX_CUBE) ? 6u : 1u);
    if (tex_dim == NM_MALI_CSF_TEX_CUBE && (eff_arr % 6u) != 0u) return NM_MALI_CSF_ERR_INVALID_ARG;
    if (tex_dim == NM_MALI_CSF_TEX_3D && eff_arr != 1u) return NM_MALI_CSF_ERR_INVALID_ARG;
    if (eff_arr > 2048u) return NM_MALI_CSF_ERR_INVALID_ARG;

    const uint32_t eff_samples = sample_count ? sample_count : 1u;
    if (eff_samples != 1u && eff_samples != 4u) return NM_MALI_CSF_ERR_UNSUPPORTED;
    if (eff_samples > 1u && (tex_dim == NM_MALI_CSF_TEX_3D || tex_dim == NM_MALI_CSF_TEX_1D ||
                             eff_mips > 1u || util_format_is_compressed(pfmt))) {
        return NM_MALI_CSF_ERR_UNSUPPORTED;
    }

    uint64_t mod = DRM_FORMAT_MOD_LINEAR;
    if (tiling == NM_MALI_CSF_TILING_AFBC_16X16) {
        if (format == NM_MALI_CSF_FMT_A1BGR5_UNORM ||
            util_format_is_compressed(pfmt) || tex_dim == NM_MALI_CSF_TEX_1D ||
            !pan_afbc_supports_format(PAN_ARCH, pfmt)) {
            return NM_MALI_CSF_ERR_UNSUPPORTED;
        }
        mod = nm_afbc_modifier_for_pipe(pfmt);
    } else if (tiling != NM_MALI_CSF_TILING_LINEAR) {
        return NM_MALI_CSF_ERR_UNSUPPORTED;
    }

    const struct pan_mod_handler *mod_h = GENX(pan_mod_get_handler)(mod);
    if (!mod_h) return NM_MALI_CSF_ERR_UNSUPPORTED;

    struct pan_image img;
    struct pan_image_plane plane;
    memset(&img, 0, sizeof(img));
    memset(&plane, 0, sizeof(plane));
    img.props = (struct pan_image_props){
        .modifier = mod,
        .format = pfmt,
        .extent_px = { .width = width, .height = height, .depth = eff_depth },
        .nr_samples = eff_samples,
        .dim = mdim,
        .nr_slices = eff_mips,
        .array_size = eff_arr,
        .crc = false,
    };
    img.mod_handler = mod_h;
    img.planes[0] = &plane;
    plane.base = 0x10000000ULL;

    if (!pan_image_layout_init(PAN_ARCH, &img, 0u, NULL)) {
        return NM_MALI_CSF_ERR_UNSUPPORTED;
    }

    out->tiling = tiling;
    out->drm_modifier = mod;
    out->total_bytes = plane.layout.data_size_B;
    out->array_stride_bytes = plane.layout.array_stride_B;
    out->mip_levels = eff_mips;
    out->array_size = eff_arr;
    out->block_width = util_format_get_blockwidth(pfmt);
    out->block_height = util_format_get_blockheight(pfmt);
    out->block_bytes = util_format_get_blocksize(pfmt);

    for (uint32_t l = 0u; l < eff_mips; ++l) {
        const struct pan_image_slice_layout *sl = &plane.layout.slices[l];
        out->mips[l].offset_bytes = sl->offset_B;
        out->mips[l].size_bytes = sl->size_B;
        if (tiling == NM_MALI_CSF_TILING_AFBC_16X16) {
            out->mips[l].row_stride_bytes = sl->afbc.header.row_stride_B;
            out->mips[l].surface_stride_bytes = sl->afbc.surface_stride_B;
        } else {
            out->mips[l].row_stride_bytes = sl->tiled_or_linear.row_stride_B;
            out->mips[l].surface_stride_bytes = sl->tiled_or_linear.surface_stride_B;
        }
    }
    if (tiling == NM_MALI_CSF_TILING_AFBC_16X16) {
        const struct pan_image_slice_layout *sl0 = &plane.layout.slices[0];
        out->afbc_header_bytes = sl0->afbc.header.surface_size_B;
        out->afbc_body_offset = pan_afbc_body_offset(PAN_ARCH, mod, sl0->afbc.header.surface_size_B);
    }
    return NM_MALI_CSF_OK;
}

int32_t nm_mali_csf_query_image_layout(uint32_t format, uint32_t width, uint32_t height,
                                       uint32_t tiling, NmMaliCsfImageLayoutInfo *out) {
    if (!out) return NM_MALI_CSF_ERR_INVALID_ARG;
    memset(out, 0, sizeof(*out));
    NmMaliCsfImageLayoutEx ex;
    int32_t rc = nm_mali_csf_query_image_layout_ex(format, NM_MALI_CSF_TEX_2D, width, height, 1u,
                                                   1u, 1u, 1u, tiling, &ex);
    if (rc != NM_MALI_CSF_OK) return rc;
    out->tiling = ex.tiling;
    out->drm_modifier = ex.drm_modifier;
    out->total_bytes = ex.mips[0].size_bytes;
    out->row_stride_bytes = ex.mips[0].row_stride_bytes;
    out->afbc_header_bytes = ex.afbc_header_bytes;
    out->afbc_body_offset = ex.afbc_body_offset;
    return NM_MALI_CSF_OK;
}

int32_t nm_mali_arena_init(NmMaliGpuArena *arena, uint8_t *cpu_base,
                           uint64_t gpu_va_base, uint64_t capacity) {
    if (!arena || !cpu_base || gpu_va_base == 0u || capacity < 4096u) {
        return NM_MALI_CSF_ERR_INVALID_ARG;
    }
    if ((gpu_va_base & 63ULL) != 0ULL) {
        return NM_MALI_CSF_ERR_UNALIGNED;
    }
    memset(arena, 0, sizeof(*arena));
    arena->cpu_base = cpu_base;
    arena->gpu_va_base = gpu_va_base;
    arena->capacity = capacity;
    arena->dirty_start = capacity;
    arena->dirty_end = 0u;
    return NM_MALI_CSF_OK;
}

void nm_mali_arena_reset(NmMaliGpuArena *arena) {
    if (!arena) return;
    arena->used = 0u;
    arena->dirty_start = arena->capacity;
    arena->dirty_end = 0u;
}

static int32_t nm_mali_arena_alloc_impl(NmMaliGpuArena *arena, uint64_t size, uint64_t align,
                                        bool zero_init, void **out_cpu, uint64_t *out_gpu_va) {
    if (!arena || !arena->cpu_base || size == 0u || !is_pow2_u64(align)) {
        return NM_MALI_CSF_ERR_INVALID_ARG;
    }
    uint64_t mask = align - 1u;
    if (arena->used > UINT64_MAX - mask) return NM_MALI_CSF_ERR_OOM;
    uint64_t off = (arena->used + mask) & ~mask;
    if (off > arena->capacity || size > arena->capacity - off) {
        return NM_MALI_CSF_ERR_OOM;
    }
    void *ptr = arena->cpu_base + off;
    if (zero_init) {
        memset(ptr, 0, (size_t)size);
    }
    arena->used = off + size;
    if (off < arena->dirty_start) arena->dirty_start = off;
    if (arena->used > arena->dirty_end) arena->dirty_end = arena->used;
    if (out_cpu) *out_cpu = ptr;
    if (out_gpu_va) *out_gpu_va = arena->gpu_va_base + off;
    return NM_MALI_CSF_OK;
}

int32_t nm_mali_arena_alloc(NmMaliGpuArena *arena, uint64_t size, uint64_t align,
                            void **out_cpu, uint64_t *out_gpu_va) {
    return nm_mali_arena_alloc_impl(arena, size, align, true, out_cpu, out_gpu_va);
}

int32_t nm_mali_arena_upload(NmMaliGpuArena *arena, const void *src, uint64_t size,
                             uint64_t align, uint64_t *out_gpu_va) {
    if (!src || !out_gpu_va) return NM_MALI_CSF_ERR_INVALID_ARG;
    void *dst = NULL;
    uint64_t va = 0;
    /* Wave 3.0c P1-2: skip redundant memset(0) because memcpy overwrites 100% of [off, off + size). */
    int32_t rc = nm_mali_arena_alloc_impl(arena, size, align, false, &dst, &va);
    if (rc != NM_MALI_CSF_OK) return rc;
    memcpy(dst, src, (size_t)size);
    *out_gpu_va = va;
    return NM_MALI_CSF_OK;
}

static bool nm_format_is_color_renderable(uint32_t fmt) {
    switch (fmt) {
    case NM_MALI_CSF_FMT_RGBA8_UNORM:
    case NM_MALI_CSF_FMT_BGRA8_UNORM:
    case NM_MALI_CSF_FMT_BGRA8_SRGB:
    case NM_MALI_CSF_FMT_RGBA16_FLOAT:
    case NM_MALI_CSF_FMT_RGBA8_SRGB:
    case NM_MALI_CSF_FMT_R8_UNORM:
    case NM_MALI_CSF_FMT_A8_UNORM:
    case NM_MALI_CSF_FMT_R8_SNORM:
    case NM_MALI_CSF_FMT_R8_UINT:
    case NM_MALI_CSF_FMT_R8_SINT:
    case NM_MALI_CSF_FMT_R16_UNORM:
    case NM_MALI_CSF_FMT_R16_SNORM:
    case NM_MALI_CSF_FMT_R16_FLOAT:
    case NM_MALI_CSF_FMT_R16_UINT:
    case NM_MALI_CSF_FMT_R16_SINT:
    case NM_MALI_CSF_FMT_RG8_UNORM:
    case NM_MALI_CSF_FMT_RG8_SNORM:
    case NM_MALI_CSF_FMT_RG8_UINT:
    case NM_MALI_CSF_FMT_RG8_SINT:
    case NM_MALI_CSF_FMT_RG16_FLOAT:
    case NM_MALI_CSF_FMT_RG16_UNORM:
    case NM_MALI_CSF_FMT_RG16_SNORM:
    case NM_MALI_CSF_FMT_RG16_UINT:
    case NM_MALI_CSF_FMT_RG16_SINT:
    case NM_MALI_CSF_FMT_RGB10A2_UNORM:
    case NM_MALI_CSF_FMT_BGR10A2_UNORM:
    case NM_MALI_CSF_FMT_RG11B10_FLOAT:
    case NM_MALI_CSF_FMT_RGBA8_SNORM:
    case NM_MALI_CSF_FMT_RGBA8_UINT:
    case NM_MALI_CSF_FMT_RGBA8_SINT:
    case NM_MALI_CSF_FMT_R32_FLOAT:
    case NM_MALI_CSF_FMT_R32_UINT:
    case NM_MALI_CSF_FMT_R32_SINT:
    case NM_MALI_CSF_FMT_RG32_FLOAT:
    case NM_MALI_CSF_FMT_RG32_UINT:
    case NM_MALI_CSF_FMT_RG32_SINT:
    case NM_MALI_CSF_FMT_RGBA16_UNORM:
    case NM_MALI_CSF_FMT_RGBA16_SNORM:
    case NM_MALI_CSF_FMT_RGBA16_UINT:
    case NM_MALI_CSF_FMT_RGBA16_SINT:
    case NM_MALI_CSF_FMT_RGBA32_FLOAT:
    case NM_MALI_CSF_FMT_RGBA32_UINT:
    case NM_MALI_CSF_FMT_RGBA32_SINT:
    case NM_MALI_CSF_FMT_B5G6R5_UNORM:
    case NM_MALI_CSF_FMT_R8_SRGB:
    case NM_MALI_CSF_FMT_RG8_SRGB:
    case NM_MALI_CSF_FMT_ABGR4_UNORM:
    case NM_MALI_CSF_FMT_BGR5A1_UNORM:
    case NM_MALI_CSF_FMT_RGB10A2_UINT:
        return true;
    default:
        return false;
    }
}

static enum mali_draw_mode nm_prim_to_mali(uint32_t prim) {
    switch (prim) {
    case NM_MALI_CSF_PRIM_TRIANGLES:      return MALI_DRAW_MODE_TRIANGLES;
    case NM_MALI_CSF_PRIM_TRIANGLE_STRIP: return MALI_DRAW_MODE_TRIANGLE_STRIP;
    case NM_MALI_CSF_PRIM_POINTS:         return MALI_DRAW_MODE_POINTS;
    case NM_MALI_CSF_PRIM_LINES:          return MALI_DRAW_MODE_LINES;
    case NM_MALI_CSF_PRIM_LINE_STRIP:     return MALI_DRAW_MODE_LINE_STRIP;
    default:                              return MALI_DRAW_MODE_NONE;
    }
}

static bool nm_index_type_to_mali(uint32_t idx_type, enum mali_index_type *out) {
    switch (idx_type) {
    case NM_MALI_CSF_INDEX_NONE:   *out = MALI_INDEX_TYPE_NONE; return true;
    case NM_MALI_CSF_INDEX_UINT16: *out = MALI_INDEX_TYPE_UINT16; return true;
    case NM_MALI_CSF_INDEX_UINT32: *out = MALI_INDEX_TYPE_UINT32; return true;
    default:                       return false;
    }
}

static bool nm_cmp_to_mali(uint32_t cmp, enum mali_func *out) {
    switch (cmp) {
    case NM_MALI_CSF_CMP_NEVER:         *out = MALI_FUNC_NEVER; return true;
    case NM_MALI_CSF_CMP_LESS:          *out = MALI_FUNC_LESS; return true;
    case NM_MALI_CSF_CMP_EQUAL:         *out = MALI_FUNC_EQUAL; return true;
    case NM_MALI_CSF_CMP_LESS_EQUAL:    *out = MALI_FUNC_LEQUAL; return true;
    case NM_MALI_CSF_CMP_GREATER:       *out = MALI_FUNC_GREATER; return true;
    case NM_MALI_CSF_CMP_NOT_EQUAL:     *out = MALI_FUNC_NOT_EQUAL; return true;
    case NM_MALI_CSF_CMP_GREATER_EQUAL: *out = MALI_FUNC_GEQUAL; return true;
    case NM_MALI_CSF_CMP_ALWAYS:        *out = MALI_FUNC_ALWAYS; return true;
    default:                            return false;
    }
}

static bool nm_stencil_op_to_mali(uint32_t op, enum mali_stencil_op *out) {
    switch (op) {
    case NM_MALI_CSF_STENCIL_KEEP:      *out = MALI_STENCIL_OP_KEEP; return true;
    case NM_MALI_CSF_STENCIL_REPLACE:   *out = MALI_STENCIL_OP_REPLACE; return true;
    case NM_MALI_CSF_STENCIL_ZERO:      *out = MALI_STENCIL_OP_ZERO; return true;
    case NM_MALI_CSF_STENCIL_INVERT:    *out = MALI_STENCIL_OP_INVERT; return true;
    case NM_MALI_CSF_STENCIL_INCR_WRAP: *out = MALI_STENCIL_OP_INCR_WRAP; return true;
    case NM_MALI_CSF_STENCIL_DECR_WRAP: *out = MALI_STENCIL_OP_DECR_WRAP; return true;
    case NM_MALI_CSF_STENCIL_INCR_SAT:  *out = MALI_STENCIL_OP_INCR_SAT; return true;
    case NM_MALI_CSF_STENCIL_DECR_SAT:  *out = MALI_STENCIL_OP_DECR_SAT; return true;
    default:                            return false;
    }
}

static enum pipe_blend_func nm_bop_to_pipe(uint32_t op) {
    switch (op) {
    case NM_MALI_CSF_BOP_ADD:              return PIPE_BLEND_ADD;
    case NM_MALI_CSF_BOP_SUBTRACT:         return PIPE_BLEND_SUBTRACT;
    case NM_MALI_CSF_BOP_REVERSE_SUBTRACT: return PIPE_BLEND_REVERSE_SUBTRACT;
    case NM_MALI_CSF_BOP_MIN:              return PIPE_BLEND_MIN;
    case NM_MALI_CSF_BOP_MAX:              return PIPE_BLEND_MAX;
    default:                               return PIPE_BLEND_ADD;
    }
}

static enum pipe_blendfactor nm_bf_to_pipe(uint32_t f) {
    switch (f) {
    case NM_MALI_CSF_BF_ZERO:                  return PIPE_BLENDFACTOR_ZERO;
    case NM_MALI_CSF_BF_ONE:                   return PIPE_BLENDFACTOR_ONE;
    case NM_MALI_CSF_BF_SRC_ALPHA:             return PIPE_BLENDFACTOR_SRC_ALPHA;
    case NM_MALI_CSF_BF_ONE_MINUS_SRC_ALPHA:   return PIPE_BLENDFACTOR_INV_SRC_ALPHA;
    case NM_MALI_CSF_BF_DST_ALPHA:             return PIPE_BLENDFACTOR_DST_ALPHA;
    case NM_MALI_CSF_BF_ONE_MINUS_DST_ALPHA:   return PIPE_BLENDFACTOR_INV_DST_ALPHA;
    case NM_MALI_CSF_BF_SRC_COLOR:             return PIPE_BLENDFACTOR_SRC_COLOR;
    case NM_MALI_CSF_BF_ONE_MINUS_SRC_COLOR:   return PIPE_BLENDFACTOR_INV_SRC_COLOR;
    case NM_MALI_CSF_BF_DST_COLOR:             return PIPE_BLENDFACTOR_DST_COLOR;
    case NM_MALI_CSF_BF_ONE_MINUS_DST_COLOR:   return PIPE_BLENDFACTOR_INV_DST_COLOR;
    case NM_MALI_CSF_BF_SRC_ALPHA_SATURATED:   return PIPE_BLENDFACTOR_SRC_ALPHA_SATURATE;
    case NM_MALI_CSF_BF_BLEND_COLOR:           return PIPE_BLENDFACTOR_CONST_COLOR;
    case NM_MALI_CSF_BF_ONE_MINUS_BLEND_COLOR: return PIPE_BLENDFACTOR_INV_CONST_COLOR;
    case NM_MALI_CSF_BF_BLEND_ALPHA:           return PIPE_BLENDFACTOR_CONST_ALPHA;
    case NM_MALI_CSF_BF_ONE_MINUS_BLEND_ALPHA: return PIPE_BLENDFACTOR_INV_CONST_ALPHA;
    case NM_MALI_CSF_BF_SRC1_COLOR:            return PIPE_BLENDFACTOR_SRC1_COLOR;
    case NM_MALI_CSF_BF_ONE_MINUS_SRC1_COLOR:  return PIPE_BLENDFACTOR_INV_SRC1_COLOR;
    case NM_MALI_CSF_BF_SRC1_ALPHA:            return PIPE_BLENDFACTOR_SRC1_ALPHA;
    case NM_MALI_CSF_BF_ONE_MINUS_SRC1_ALPHA:  return PIPE_BLENDFACTOR_INV_SRC1_ALPHA;
    default:                                   return PIPE_BLENDFACTOR_ONE;
    }
}

static enum mali_wrap_mode nm_addr_to_mali_wrap(uint32_t addr) {
    switch (addr) {
    case 0u: return MALI_WRAP_MODE_CLAMP_TO_BORDER;
    case 1u: return MALI_WRAP_MODE_CLAMP_TO_EDGE;
    case 2u: return MALI_WRAP_MODE_REPEAT;
    case 3u: return MALI_WRAP_MODE_MIRRORED_REPEAT;
    default: return MALI_WRAP_MODE_CLAMP_TO_EDGE;
    }
}

static enum mali_mipmap_mode nm_mip_to_mali(uint32_t mip) {
    switch (mip) {
    case 0u: return MALI_MIPMAP_MODE_NONE;
    case 1u: return MALI_MIPMAP_MODE_NEAREST;
    case 2u: return MALI_MIPMAP_MODE_TRILINEAR;
    default: return MALI_MIPMAP_MODE_NONE;
    }
}

static enum mali_func nm_air_cmp_to_mali(uint32_t cmp) {
    /* AIR/Metal inline sampler compare_func: 8=none, 0=never, 1=less, 2=leq, 3=gt, 4=geq, 5=eq, 6=neq, 7=always */
    switch (cmp) {
    case 0u: return MALI_FUNC_NEVER;
    case 1u: return MALI_FUNC_LESS;
    case 2u: return MALI_FUNC_LEQUAL;
    case 3u: return MALI_FUNC_GREATER;
    case 4u: return MALI_FUNC_GEQUAL;
    case 5u: return MALI_FUNC_EQUAL;
    case 6u: return MALI_FUNC_NOT_EQUAL;
    case 7u: return MALI_FUNC_ALWAYS;
    default: return MALI_FUNC_NEVER;
    }
}

static inline uint8_t nm_compute_ep_limit(const NmMaliCsfHwProps *hw) {
    uint32_t lim = (hw && hw->max_tasks_per_core) ? hw->max_tasks_per_core : 16u;
    return (uint8_t)MIN2(lim, 255u);
}

static bool nm_oq_mode_to_mali(uint32_t mode, enum mali_occlusion_mode *out) {
    switch (mode) {
    case NM_MALI_CSF_OQ_DISABLED:  *out = MALI_OCCLUSION_MODE_DISABLED; return true;
    case NM_MALI_CSF_OQ_PREDICATE: *out = MALI_OCCLUSION_MODE_PREDICATE; return true;
    case NM_MALI_CSF_OQ_COUNTER:   *out = MALI_OCCLUSION_MODE_COUNTER; return true;
    default:                       return false;
    }
}

static void pack_mali_dummy_sampler(void *dst) {
    pan_cast_and_pack(dst, SAMPLER, cfg) {
        cfg.type = MALI_DESCRIPTOR_TYPE_SAMPLER;
        cfg.wrap_mode_s = MALI_WRAP_MODE_CLAMP_TO_EDGE;
        cfg.wrap_mode_t = MALI_WRAP_MODE_CLAMP_TO_EDGE;
        cfg.wrap_mode_r = MALI_WRAP_MODE_CLAMP_TO_EDGE;
        cfg.normalized_coordinates = false;
        cfg.clamp_integer_array_indices = false;
        cfg.minify_nearest = true;
        cfg.magnify_nearest = true;
        cfg.mipmap_mode = MALI_MIPMAP_MODE_NONE;
        cfg.minimum_lod = 0.0f;
        cfg.maximum_lod = 31.0f;
        cfg.lod_bias = 0.0f;
        cfg.maximum_anisotropy = 1u;
        cfg.lod_algorithm = MALI_LOD_ALGORITHM_ISOTROPIC;
        cfg.compare_function = MALI_FUNC_NEVER;
    }
}

static void pack_mali_sampler_full(void *dst,
                                   uint32_t addr_s, uint32_t addr_t, uint32_t addr_r,
                                   uint32_t min_filter, uint32_t mag_filter, uint32_t mip_filter,
                                   bool normalized_coords, uint32_t compare_func,
                                   uint32_t max_aniso, uint32_t border_color,
                                   float lod_min, float lod_max) {
    float bc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (border_color == 1u) {
        bc[3] = 1.0f;
    } else if (border_color == 2u) {
        bc[0] = bc[1] = bc[2] = bc[3] = 1.0f;
    }
    float cl_min = fminf(fmaxf(lod_min, 0.0f), 31.0f);
    float cl_max = fminf(fmaxf(lod_max, cl_min), 31.0f);
    uint32_t aniso = (max_aniso >= 1u && max_aniso <= 16u) ? max_aniso : 1u;

    pan_cast_and_pack(dst, SAMPLER, cfg) {
        cfg.type = MALI_DESCRIPTOR_TYPE_SAMPLER;
        cfg.wrap_mode_s = nm_addr_to_mali_wrap(addr_s);
        cfg.wrap_mode_t = nm_addr_to_mali_wrap(addr_t);
        cfg.wrap_mode_r = nm_addr_to_mali_wrap(addr_r);
        cfg.normalized_coordinates = normalized_coords;
        cfg.minify_nearest = (min_filter == 0u);
        cfg.magnify_nearest = (mag_filter == 0u);
        cfg.mipmap_mode = nm_mip_to_mali(mip_filter);
        cfg.minimum_lod = cl_min;
        cfg.maximum_lod = cl_max;
        cfg.lod_bias = 0.0f;
        cfg.compare_function = nm_air_cmp_to_mali(compare_func);
        cfg.maximum_anisotropy = aniso;
        cfg.lod_algorithm = (aniso > 1u) ? MALI_LOD_ALGORITHM_ANISOTROPIC : MALI_LOD_ALGORITHM_ISOTROPIC;
        cfg.border_color_r = f32_to_u32(bc[0]);
        cfg.border_color_g = f32_to_u32(bc[1]);
        cfg.border_color_b = f32_to_u32(bc[2]);
        cfg.border_color_a = f32_to_u32(bc[3]);
    }
}

static enum mali_flush_to_zero_mode shader_ftz_mode(const NmMaliCsfShaderDesc *s) {
    if (s->ftz_fp16 && s->ftz_fp32) return MALI_FLUSH_TO_ZERO_MODE_ALWAYS;
    if (s->ftz_fp16) return MALI_FLUSH_TO_ZERO_MODE_DX11;
    return MALI_FLUSH_TO_ZERO_MODE_PRESERVE_SUBNORMALS;
}

static enum mali_shader_stage nm_stage_to_mali(uint32_t stage) {
    switch (stage) {
    case NM_MALI_CSF_STAGE_VERTEX:   return MALI_SHADER_STAGE_VERTEX;
    case NM_MALI_CSF_STAGE_FRAGMENT: return MALI_SHADER_STAGE_FRAGMENT;
    case NM_MALI_CSF_STAGE_COMPUTE:  return MALI_SHADER_STAGE_COMPUTE;
    default:                         return MALI_SHADER_STAGE_COMPUTE;
    }
}

static bool init_image_ex(enum pipe_format pfmt, enum pipe_format view_pfmt,
                          uint32_t tex_dim, bool view_dim_override, uint32_t view_dim,
                          uint64_t gpu_va, uint64_t byte_offset,
                          uint32_t width, uint32_t height, uint32_t depth,
                          uint32_t mipmap_levels, uint32_t array_size,
                          uint32_t first_level, uint32_t level_count,
                          uint32_t first_layer, uint32_t layer_count,
                          uint32_t nr_samples, uint32_t row_stride, uint32_t tiling,
                          struct pan_image *img, struct pan_image_plane *plane,
                          struct pan_image_view *iview) {
    if (pfmt == PIPE_FORMAT_NONE || gpu_va == 0u || width == 0u || height == 0u) {
        return false;
    }
    if (view_pfmt == PIPE_FORMAT_NONE) view_pfmt = pfmt;
    if (byte_offset > UINT64_MAX - gpu_va) return false;
    uint64_t eff_va = gpu_va + byte_offset;

    enum mali_texture_dimension mdim = MALI_TEXTURE_DIMENSION_2D;
    if (!nm_tex_dim_to_mali(tex_dim, &mdim)) return false;
    enum mali_texture_dimension vdim = mdim;
    if (view_dim_override && !nm_tex_dim_to_mali(view_dim, &vdim)) return false;

    const uint32_t eff_depth = (tex_dim == NM_MALI_CSF_TEX_3D) ? (depth ? depth : 1u) : 1u;
    if (eff_depth == 0u || eff_depth > 2048u) return false;
    if (tex_dim == NM_MALI_CSF_TEX_1D && height != 1u) return false;

    const uint32_t eff_mips = mipmap_levels ? mipmap_levels : 1u;
    if (eff_mips > NM_MALI_CSF_MAX_MIP_LEVELS) return false;

    const uint32_t eff_arr = array_size ? array_size : ((tex_dim == NM_MALI_CSF_TEX_CUBE) ? 6u : 1u);
    if (tex_dim == NM_MALI_CSF_TEX_CUBE && (eff_arr % 6u) != 0u) return false;
    if (tex_dim == NM_MALI_CSF_TEX_3D && eff_arr != 1u) return false;

    const uint32_t eff_samples = nr_samples ? nr_samples : 1u;
    if (eff_samples != 1u && eff_samples != 4u) return false;
    if (eff_samples > 1u && (eff_depth > 1u || eff_mips > 1u || util_format_is_compressed(pfmt))) {
        return false;
    }

    if (first_level >= eff_mips) return false;
    const uint32_t eff_level_cnt = level_count ? level_count : (eff_mips - first_level);
    if (eff_level_cnt == 0u || first_level + eff_level_cnt > eff_mips) return false;

    const uint32_t max_slices = (tex_dim == NM_MALI_CSF_TEX_3D) ? eff_depth : eff_arr;
    if (first_layer >= max_slices) return false;
    const uint32_t eff_layer_cnt = layer_count ? layer_count : (max_slices - first_layer);
    if (eff_layer_cnt == 0u || first_layer + eff_layer_cnt > max_slices) return false;
    if (vdim == MALI_TEXTURE_DIMENSION_CUBE && ((first_layer % 6u) != 0u || (eff_layer_cnt % 6u) != 0u)) {
        return false;
    }

    uint64_t mod = DRM_FORMAT_MOD_LINEAR;
    if (tiling == NM_MALI_CSF_TILING_AFBC_16X16) {
        if (byte_offset != 0u || util_format_is_compressed(pfmt) || tex_dim == NM_MALI_CSF_TEX_1D ||
            !pan_afbc_supports_format(PAN_ARCH, pfmt)) {
            return false;
        }
        if ((eff_va & 63ULL) != 0ULL) return false;
        mod = nm_afbc_modifier_for_pipe(pfmt);
    } else if (tiling == NM_MALI_CSF_TILING_LINEAR) {
        if ((eff_va & 63ULL) != 0ULL || (row_stride & 63u) != 0u) return false;
    } else {
        return false;
    }

    const struct pan_mod_handler *mod_h = GENX(pan_mod_get_handler)(mod);
    if (!mod_h) return false;

    memset(img, 0, sizeof(*img));
    memset(plane, 0, sizeof(*plane));
    memset(iview, 0, sizeof(*iview));

    img->props = (struct pan_image_props){
        .modifier = mod,
        .format = pfmt,
        .extent_px = { .width = width, .height = height, .depth = eff_depth },
        .nr_samples = eff_samples,
        .dim = mdim,
        .nr_slices = eff_mips,
        .array_size = eff_arr,
        .crc = false,
    };
    img->mod_handler = mod_h;
    img->planes[0] = plane;
    /* Place byte_offset directly into plane->base so native multi-mip/3D/Cube AND explicit 2D linear
     * (including '420f' Plane 1 at +6.8 MiB) share one clean 64-bit aligned base address! */
    plane->base = eff_va;

    const bool use_explicit_row_stride =
        (tiling == NM_MALI_CSF_TILING_LINEAR) && (row_stride != 0u) &&
        (mdim == MALI_TEXTURE_DIMENSION_2D) && (eff_depth == 1u) &&
        (eff_mips == 1u) && (eff_arr == 1u) && (eff_samples == 1u);

    if (use_explicit_row_stride) {
        struct pan_image_layout_constraints lc = {
            .offset_B = 0u,
            .wsi_row_pitch_B = row_stride,
        };
        if (!pan_image_layout_init(PAN_ARCH, img, 0u, &lc)) {
            return false;
        }
    } else {
        if (!pan_image_layout_init(PAN_ARCH, img, 0u, NULL)) {
            return false;
        }
    }

    iview->format = view_pfmt;
    iview->dim = vdim;
    iview->first_level = first_level;
    iview->last_level = first_level + eff_level_cnt - 1u;
    iview->first_layer_or_z_slice = first_layer;
    iview->last_layer_or_z_slice = first_layer + eff_layer_cnt - 1u;
    iview->min_lod = 0.0f;
    iview->swizzle[0] = PIPE_SWIZZLE_X;
    iview->swizzle[1] = PIPE_SWIZZLE_Y;
    iview->swizzle[2] = PIPE_SWIZZLE_Z;
    iview->swizzle[3] = PIPE_SWIZZLE_W;
    iview->planes[0].image = img;
    iview->planes[0].plane_idx = 0u;
    iview->nr_samples = eff_samples;
    return true;
}

static void patch_mali_texture_format_override(struct mali_texture_packed *desc, uint32_t eff_fmt) {
    if (!desc || eff_fmt != NM_MALI_CSF_FMT_A1BGR5_UNORM) return;
    /* Valhall v13 MALI_TEXTURE word 0 bits [31:10] hold the 22-bit Pixel Format.
     * Prebuilt libpan-arch-v13.a omits PIPE_FORMAT_A1B5G5R5_UNORM from its format table,
     * so linear 16bpp layout uses PIPE_FORMAT_R5G5B5A1_UNORM and we patch Format to native
     * MALI_A1_BGR5_UNORM (66) with RGBA component order (0): Valhall's asymmetric [1,5,5,5]
     * hardware twin already maps LSB->MSB A[0], B[5:1], G[10:6], R[15:11] under RGBA (0)
     * (pairing ABGR=12 is an illegal Valhall format encoding that samples (0,0,0,0)). */
    const uint32_t fmt22 = MALI_PACK_FMT(A1_BGR5_UNORM, RGBA, L);
    desc->opaque[0] = (desc->opaque[0] & 0x3FFu) | ((fmt22 & 0x3FFFFFu) << 10u);
}

static bool init_image_2d(enum pipe_format pfmt, uint64_t gpu_va, uint64_t byte_offset,
                          uint32_t width, uint32_t height, uint32_t row_stride,
                          uint32_t tiling, uint32_t nr_samples,
                          struct pan_image *img, struct pan_image_plane *plane,
                          struct pan_image_view *iview) {
    return init_image_ex(pfmt, pfmt,
                         (nr_samples > 1u) ? NM_MALI_CSF_TEX_2D_MS : NM_MALI_CSF_TEX_2D,
                         false, 0u, gpu_va, byte_offset,
                         width, height, 1u, 1u, 1u, 0u, 1u, 0u, 1u,
                         nr_samples, row_stride, tiling,
                         img, plane, iview);
}

static int32_t emit_shader_program_desc(NmMaliGpuArena *arena,
                                        const NmMaliCsfShaderDesc *s,
                                        bool is_points,
                                        uint64_t *out_spd_gpu) {
    if (!s || s->code_gpu_va == 0u || (s->code_gpu_va & 63ULL) != 0ULL) {
        return NM_MALI_CSF_ERR_INVALID_ARG;
    }
    void *cpu = NULL;
    uint64_t gpu = 0u;
    int32_t rc = nm_mali_arena_alloc(arena, pan_size(SHADER_PROGRAM), pan_alignment(SHADER_PROGRAM),
                                     &cpu, &gpu);
    if (rc != NM_MALI_CSF_OK) return rc;

    uint64_t bin_addr = s->code_gpu_va;
    if (s->stage == NM_MALI_CSF_STAGE_VERTEX && !is_points) {
        bin_addr += s->vs_no_psiz_offset;
    }

    pan_cast_and_pack(cpu, SHADER_PROGRAM, cfg) {
        cfg.stage = nm_stage_to_mali(s->stage);
        if (cfg.stage == MALI_SHADER_STAGE_FRAGMENT) {
            cfg.fragment_coverage_bitmask_type = MALI_COVERAGE_BITMASK_TYPE_GL;
            cfg.requires_helper_threads = s->contains_barrier;
        }
        cfg.register_allocation = pan_register_allocation(s->work_reg_count);
        cfg.binary = bin_addr;
        cfg.preload.r48_r63 = (uint32_t)(s->preload_mask >> 48u);
        cfg.flush_to_zero_mode = shader_ftz_mode(s);
    }

    *out_spd_gpu = gpu;
    return NM_MALI_CSF_OK;
}

static int32_t emit_local_storage_desc(NmMaliGpuArena *arena,
                                       uint32_t tls_size, uint64_t tls_ptr,
                                       uint32_t wls_size, uint32_t wls_instances, uint64_t wls_ptr,
                                       uint64_t *out_tsd_gpu) {
    void *cpu = NULL;
    uint64_t gpu = 0u;
    int32_t rc = nm_mali_arena_alloc(arena, pan_size(LOCAL_STORAGE), pan_alignment(LOCAL_STORAGE),
                                     &cpu, &gpu);
    if (rc != NM_MALI_CSF_OK) return rc;

    struct pan_tls_info tls_info = {
        .tls = { .ptr = tls_ptr, .size = tls_size },
        .wls = { .instances = wls_instances, .ptr = wls_ptr, .size = wls_size },
    };
    GENX(pan_emit_tls)(&tls_info, cpu);
    *out_tsd_gpu = gpu;
    return NM_MALI_CSF_OK;
}

static int32_t emit_srt_table0(NmMaliGpuArena *arena,
                               const NmMaliCsfResourceBindings *b,
                               const NmMaliCsfShaderDesc *shader,
                               uint64_t *out_srt_tagged_gpu) {
    uint32_t max_slot_plus1 = 0u;
    uint32_t max_slot1_plus1 = 0u;

    for (uint32_t i = 0; i < b->buffer_count; ++i) {
        if (b->buffers[i].slot > 30u || b->buffers[i].gpu_va == 0u || b->buffers[i].size_bytes == 0u) {
            return NM_MALI_CSF_ERR_INVALID_ARG;
        }
        if (b->buffers[i].slot + 1u > max_slot_plus1) max_slot_plus1 = b->buffers[i].slot + 1u;
    }
    for (uint32_t i = 0; i < b->texture_count; ++i) {
        const NmMaliCsfTextureBinding *tb = &b->textures[i];
        if (tb->tex_index >= 128u || tb->gpu_va == 0u || tb->width == 0u || tb->height == 0u) {
            return NM_MALI_CSF_ERR_INVALID_ARG;
        }
        if (tb->byte_offset > UINT64_MAX - tb->gpu_va) {
            return NM_MALI_CSF_ERR_INVALID_ARG;
        }
        const bool needs_storage = tb->is_storage || tb->also_storage_table1;
        if (tb->tiling == NM_MALI_CSF_TILING_LINEAR) {
            if (((tb->gpu_va + tb->byte_offset) & 63ULL) != 0ULL || (tb->row_stride_bytes & 63u) != 0u) {
                return NM_MALI_CSF_ERR_UNALIGNED;
            }
        } else if (tb->tiling == NM_MALI_CSF_TILING_AFBC_16X16) {
            if (tb->byte_offset != 0u || (tb->gpu_va & 63ULL) != 0ULL) {
                return NM_MALI_CSF_ERR_UNALIGNED;
            }
            if (needs_storage) {
                return NM_MALI_CSF_ERR_UNSUPPORTED;
            }
        } else {
            return NM_MALI_CSF_ERR_UNSUPPORTED;
        }
        if (needs_storage && nm_mali_csf_format_is_compressed(tb->format)) {
            return NM_MALI_CSF_ERR_UNSUPPORTED;
        }
        uint32_t slot = NM_SRT_TEX_BASE + tb->tex_index;
        if (slot + 1u > max_slot_plus1) max_slot_plus1 = slot + 1u;
        if (tb->also_storage_table1 && tb->tex_index + 1u > max_slot1_plus1) {
            max_slot1_plus1 = tb->tex_index + 1u;
        }
    }
    for (uint32_t i = 0; i < b->sampler_count; ++i) {
        if (b->samplers[i].sampler_index >= 16u) {
            return NM_MALI_CSF_ERR_INVALID_ARG;
        }
        uint32_t slot = NM_SRT_SAMPLER_BASE + b->samplers[i].sampler_index;
        if (slot + 1u > max_slot_plus1) max_slot_plus1 = slot + 1u;
    }
    if (shader && shader->inline_samplers && shader->inline_sampler_count > 0u) {
        for (uint32_t i = 0; i < shader->inline_sampler_count; ++i) {
            uint32_t slot = shader->inline_samplers[i].desc_slot;
            if (slot < 176u || slot >= NM_SRT_DUMMY_SAMPLER_SLOT) {
                return NM_MALI_CSF_ERR_INVALID_ARG;
            }
            if (slot + 1u > max_slot_plus1) max_slot_plus1 = slot + 1u;
        }
    }
    if (shader && shader->uses_dummy_sampler) {
        if (NM_SRT_DUMMY_SAMPLER_SLOT + 1u > max_slot_plus1) {
            max_slot_plus1 = NM_SRT_DUMMY_SAMPLER_SLOT + 1u;
        }
    }
    if (shader && shader->srt_max_slot0 > max_slot_plus1 && shader->srt_max_slot0 <= 256u) {
        max_slot_plus1 = shader->srt_max_slot0;
    }
    if (shader && shader->srt_max_slot1 > max_slot1_plus1 && shader->srt_max_slot1 <= 128u) {
        max_slot1_plus1 = shader->srt_max_slot1;
    }

    if (max_slot_plus1 == 0u) max_slot_plus1 = 1u;

    STATIC_ASSERT(MALI_BUFFER_LENGTH == 32);
    STATIC_ASSERT(MALI_TEXTURE_LENGTH == 32);
    STATIC_ASSERT(MALI_SAMPLER_LENGTH == 32);

    const uint64_t table0_bytes = (uint64_t)max_slot_plus1 * 32u;
    void *table0_cpu = NULL;
    uint64_t table0_gpu = 0u;
    int32_t rc = nm_mali_arena_alloc(arena, table0_bytes, 64u, &table0_cpu, &table0_gpu);
    if (rc != NM_MALI_CSF_OK) return rc;

    uint8_t *slots = (uint8_t *)table0_cpu;
    for (uint32_t s = 0; s < max_slot_plus1; ++s) {
        pan_cast_and_pack(slots + (size_t)s * 32u, NULL_DESCRIPTOR, cfg) {
            (void)cfg;
        }
    }

    uint64_t table1_bytes = 0u;
    void *table1_cpu = NULL;
    uint64_t table1_gpu = 0u;
    uint8_t *slots1 = NULL;
    if (max_slot1_plus1 > 0u) {
        table1_bytes = (uint64_t)max_slot1_plus1 * 32u;
        rc = nm_mali_arena_alloc(arena, table1_bytes, 64u, &table1_cpu, &table1_gpu);
        if (rc != NM_MALI_CSF_OK) return rc;
        slots1 = (uint8_t *)table1_cpu;
        for (uint32_t s = 0; s < max_slot1_plus1; ++s) {
            pan_cast_and_pack(slots1 + (size_t)s * 32u, NULL_DESCRIPTOR, cfg) {
                (void)cfg;
            }
        }
    }

    for (uint32_t i = 0; i < b->buffer_count; ++i) {
        const NmMaliCsfBufferBinding *buf = &b->buffers[i];
        pan_cast_and_pack(slots + (size_t)buf->slot * 32u, BUFFER, cfg) {
            cfg.type = MALI_DESCRIPTOR_TYPE_BUFFER;
            cfg.buffer_type = MALI_BUFFER_TYPE_SIMPLE;
            cfg.address = buf->gpu_va;
            cfg.size = buf->size_bytes & BITFIELD_MASK(32);
            cfg.size_hi = buf->size_bytes >> 32u;
        }
    }

    for (uint32_t i = 0; i < b->texture_count; ++i) {
        const NmMaliCsfTextureBinding *tb = &b->textures[i];
        const uint32_t eff_fmt = tb->view_format ? tb->view_format : tb->format;
        if (tb->tiling == NM_MALI_CSF_TILING_AFBC_16X16 &&
            (tb->format == NM_MALI_CSF_FMT_A1BGR5_UNORM || eff_fmt == NM_MALI_CSF_FMT_A1BGR5_UNORM)) {
            return NM_MALI_CSF_ERR_UNSUPPORTED;
        }
        enum pipe_format pfmt = nm_format_to_pipe(tb->format);
        enum pipe_format view_pfmt = tb->view_format ? nm_format_to_pipe(tb->view_format) : pfmt;
        if (pfmt == PIPE_FORMAT_NONE || view_pfmt == PIPE_FORMAT_NONE) {
            return NM_MALI_CSF_ERR_UNSUPPORTED;
        }
        struct pan_image img;
        struct pan_image_plane plane;
        struct pan_image_view iview;
        if (!init_image_ex(pfmt, view_pfmt,
                           tb->tex_dim, tb->view_dim_override, tb->view_dim,
                           tb->gpu_va, tb->byte_offset,
                           tb->width, tb->height, tb->depth,
                           tb->mipmap_levels, tb->array_size,
                           tb->first_level, tb->level_count,
                           tb->first_layer, tb->layer_count,
                           tb->nr_samples, tb->row_stride_bytes, tb->tiling,
                           &img, &plane, &iview)) {
            return NM_MALI_CSF_ERR_INVALID_ARG;
        }
        if (tb->has_swizzle) {
            for (int c = 0; c < 4; ++c) {
                switch (tb->swizzle[c]) {
                case NM_MALI_CSF_SWIZZLE_ZERO: iview.swizzle[c] = PIPE_SWIZZLE_0; break;
                case NM_MALI_CSF_SWIZZLE_ONE:  iview.swizzle[c] = PIPE_SWIZZLE_1; break;
                case NM_MALI_CSF_SWIZZLE_R:    iview.swizzle[c] = PIPE_SWIZZLE_X; break;
                case NM_MALI_CSF_SWIZZLE_G:    iview.swizzle[c] = PIPE_SWIZZLE_Y; break;
                case NM_MALI_CSF_SWIZZLE_B:    iview.swizzle[c] = PIPE_SWIZZLE_Z; break;
                case NM_MALI_CSF_SWIZZLE_A:    iview.swizzle[c] = PIPE_SWIZZLE_W; break;
                default:                       iview.swizzle[c] = (unsigned char)c; break;
                }
            }
        }

        unsigned payload_sz = GENX(pan_texture_estimate_payload_size)(&iview);
        unsigned payload_align = GENX(pan_texture_get_payload_alignment)(&iview);
        if (payload_align < 64u) payload_align = 64u;
        void *payload_cpu = NULL;
        uint64_t payload_gpu = 0u;
        rc = nm_mali_arena_alloc(arena, payload_sz, payload_align, &payload_cpu, &payload_gpu);
        if (rc != NM_MALI_CSF_OK) return rc;

        struct pan_ptr payload_ptr = { .cpu = payload_cpu, .gpu = payload_gpu };
        uint32_t slot = NM_SRT_TEX_BASE + tb->tex_index;
        if (tb->also_storage_table1 && slots1 != NULL && tb->tex_index < max_slot1_plus1 &&
            tb->tiling == NM_MALI_CSF_TILING_LINEAR) {
            /* Dual-use read_write slot: Table 0 (32+idx) gets sampled view; Table 1 (idx) gets storage view. */
            struct mali_texture_packed *td0 = (struct mali_texture_packed *)(slots + (size_t)slot * 32u);
            GENX(pan_sampled_texture_emit)(&iview, td0, &payload_ptr);
            patch_mali_texture_format_override(td0, eff_fmt);
            void *st_payload_cpu = NULL;
            uint64_t st_payload_gpu = 0u;
            rc = nm_mali_arena_alloc(arena, payload_sz, payload_align, &st_payload_cpu, &st_payload_gpu);
            if (rc != NM_MALI_CSF_OK) return rc;
            struct pan_ptr st_payload_ptr = { .cpu = st_payload_cpu, .gpu = st_payload_gpu };
            struct mali_texture_packed *td1 = (struct mali_texture_packed *)(slots1 + (size_t)tb->tex_index * 32u);
            GENX(pan_storage_texture_emit)(&iview, td1, &st_payload_ptr);
            patch_mali_texture_format_override(td1, eff_fmt);
        } else if (tb->is_storage && tb->tiling == NM_MALI_CSF_TILING_LINEAR) {
            struct mali_texture_packed *td = (struct mali_texture_packed *)(slots + (size_t)slot * 32u);
            GENX(pan_storage_texture_emit)(&iview, td, &payload_ptr);
            patch_mali_texture_format_override(td, eff_fmt);
        } else {
            struct mali_texture_packed *td = (struct mali_texture_packed *)(slots + (size_t)slot * 32u);
            GENX(pan_sampled_texture_emit)(&iview, td, &payload_ptr);
            patch_mali_texture_format_override(td, eff_fmt);
        }
    }

    for (uint32_t i = 0; i < b->sampler_count; ++i) {
        const NmMaliCsfSamplerBinding *sb = &b->samplers[i];
        uint32_t slot = NM_SRT_SAMPLER_BASE + sb->sampler_index;
        if (sb->use_extended) {
            pack_mali_sampler_full(
                slots + (size_t)slot * 32u,
                sb->address_s, sb->address_t, sb->address_r,
                sb->min_filter, sb->mag_filter, sb->mip_filter,
                sb->normalized_coords, sb->compare_func,
                sb->max_anisotropy, sb->border_color,
                sb->lod_min, sb->lod_max);
        } else {
            uint32_t addr = sb->clamp_to_edge ? 1u : 2u;
            uint32_t flt = sb->linear_filter ? 1u : 0u;
            pack_mali_sampler_full(
                slots + (size_t)slot * 32u,
                addr, addr, addr, flt, flt, 1u,
                sb->normalized_coords, 8u, 1u, 0u, 0.0f, 0.0f);
        }
    }

    if (shader && shader->inline_samplers && shader->inline_sampler_count > 0u) {
        for (uint32_t i = 0; i < shader->inline_sampler_count; ++i) {
            const NmMaliCsfInlineSamplerDesc *is = &shader->inline_samplers[i];
            pack_mali_sampler_full(
                slots + (size_t)is->desc_slot * 32u,
                is->address_s, is->address_t, is->address_r,
                is->min_filter, is->mag_filter, is->mip_filter,
                is->unnormalized_coords == 0u, is->compare_func,
                is->max_anisotropy, is->border_color,
                is->lod_min, is->lod_max);
        }
    }

    if (shader && shader->uses_dummy_sampler) {
        pack_mali_dummy_sampler(slots + (size_t)NM_SRT_DUMMY_SAMPLER_SLOT * 32u);
    }

    const uint32_t res_count = NM_SRT_TABLE_ALIGN;
    if ((b->bindless_tex_table_gpu_va & 63ULL) != 0ULL ||
        (b->bindless_sampler_table_gpu_va & 63ULL) != 0ULL) {
        return NM_MALI_CSF_ERR_UNALIGNED;
    }
    void *res_cpu = NULL;
    uint64_t res_gpu = 0u;
    rc = nm_mali_arena_alloc(arena, (uint64_t)res_count * pan_size(RESOURCE), 64u, &res_cpu, &res_gpu);
    if (rc != NM_MALI_CSF_OK) return rc;

    struct mali_resource_packed *res_entries = (struct mali_resource_packed *)res_cpu;
    pan_pack(&res_entries[0], RESOURCE, cfg) {
        cfg.address = table0_gpu;
        cfg.size = (uint32_t)table0_bytes;
        cfg.contains_descriptors = true;
    }
    pan_pack(&res_entries[1], RESOURCE, cfg) {
        if (table1_gpu != 0u && table1_bytes > 0u) {
            cfg.address = table1_gpu;
            cfg.size = (uint32_t)table1_bytes;
            cfg.contains_descriptors = true;
        } else {
            cfg.address = 0u;
            cfg.size = 0u;
            cfg.contains_descriptors = false;
        }
    }
    pan_pack(&res_entries[2], RESOURCE, cfg) {
        if (b->bindless_tex_table_gpu_va != 0u && b->bindless_tex_table_size_bytes > 0u) {
            cfg.address = b->bindless_tex_table_gpu_va;
            cfg.size = b->bindless_tex_table_size_bytes;
            cfg.contains_descriptors = true;
        } else {
            cfg.address = 0u;
            cfg.size = 0u;
            cfg.contains_descriptors = false;
        }
    }
    pan_pack(&res_entries[3], RESOURCE, cfg) {
        if (b->bindless_sampler_table_gpu_va != 0u && b->bindless_sampler_table_size_bytes > 0u) {
            cfg.address = b->bindless_sampler_table_gpu_va;
            cfg.size = b->bindless_sampler_table_size_bytes;
            cfg.contains_descriptors = true;
        } else {
            cfg.address = 0u;
            cfg.size = 0u;
            cfg.contains_descriptors = false;
        }
    }

    *out_srt_tagged_gpu = res_gpu | (uint64_t)res_count;
    return NM_MALI_CSF_OK;
}

void nm_mali_csf_pack_null_desc(void *desc_32b_cpu) {
    if (!desc_32b_cpu) return;
    pan_cast_and_pack(desc_32b_cpu, NULL_DESCRIPTOR, cfg) {
        (void)cfg;
    }
}

void nm_mali_csf_pack_sampler_desc(const NmMaliCsfSamplerBinding *sb, void *desc_32b_cpu) {
    if (!desc_32b_cpu) return;
    if (!sb) {
        nm_mali_csf_pack_null_desc(desc_32b_cpu);
        return;
    }
    if (sb->use_extended) {
        pack_mali_sampler_full(
            desc_32b_cpu,
            sb->address_s, sb->address_t, sb->address_r,
            sb->min_filter, sb->mag_filter, sb->mip_filter,
            sb->normalized_coords, sb->compare_func,
            sb->max_anisotropy, sb->border_color,
            sb->lod_min, sb->lod_max);
    } else {
        uint32_t addr = sb->clamp_to_edge ? 1u : 2u;
        uint32_t flt = sb->linear_filter ? 1u : 0u;
        pack_mali_sampler_full(
            desc_32b_cpu,
            addr, addr, addr, flt, flt, 1u,
            sb->normalized_coords, 8u, 1u, 0u, 0.0f, 0.0f);
    }
}

int32_t nm_mali_csf_pack_texture_desc(const NmMaliCsfTextureBinding *tb,
                                      void *desc_32b_cpu,
                                      void *payload_cpu,
                                      uint64_t payload_gpu_va,
                                      uint32_t payload_capacity_bytes) {
    if (!tb || !desc_32b_cpu || !payload_cpu || payload_gpu_va == 0u ||
        tb->gpu_va == 0u || tb->width == 0u || tb->height == 0u) {
        return NM_MALI_CSF_ERR_INVALID_ARG;
    }
    if ((payload_gpu_va & 63ULL) != 0ULL) {
        return NM_MALI_CSF_ERR_UNALIGNED;
    }
    if (tb->byte_offset > UINT64_MAX - tb->gpu_va) {
        return NM_MALI_CSF_ERR_INVALID_ARG;
    }
    if (tb->tiling == NM_MALI_CSF_TILING_LINEAR) {
        if (((tb->gpu_va + tb->byte_offset) & 63ULL) != 0ULL || (tb->row_stride_bytes & 63u) != 0u) {
            return NM_MALI_CSF_ERR_UNALIGNED;
        }
    } else if (tb->tiling == NM_MALI_CSF_TILING_AFBC_16X16) {
        if (tb->byte_offset != 0u || (tb->gpu_va & 63ULL) != 0ULL) {
            return NM_MALI_CSF_ERR_UNALIGNED;
        }
        if (tb->is_storage ||
            tb->format == NM_MALI_CSF_FMT_A1BGR5_UNORM ||
            tb->view_format == NM_MALI_CSF_FMT_A1BGR5_UNORM) {
            return NM_MALI_CSF_ERR_UNSUPPORTED;
        }
    } else {
        return NM_MALI_CSF_ERR_UNSUPPORTED;
    }
    if (tb->is_storage && nm_mali_csf_format_is_compressed(tb->format)) {
        return NM_MALI_CSF_ERR_UNSUPPORTED;
    }
    enum pipe_format pfmt = nm_format_to_pipe(tb->format);
    enum pipe_format view_pfmt = tb->view_format ? nm_format_to_pipe(tb->view_format) : pfmt;
    if (pfmt == PIPE_FORMAT_NONE || view_pfmt == PIPE_FORMAT_NONE) {
        return NM_MALI_CSF_ERR_UNSUPPORTED;
    }
    struct pan_image img;
    struct pan_image_plane plane;
    struct pan_image_view iview;
    if (!init_image_ex(pfmt, view_pfmt,
                       tb->tex_dim, tb->view_dim_override, tb->view_dim,
                       tb->gpu_va, tb->byte_offset,
                       tb->width, tb->height, tb->depth,
                       tb->mipmap_levels, tb->array_size,
                       tb->first_level, tb->level_count,
                       tb->first_layer, tb->layer_count,
                       tb->nr_samples, tb->row_stride_bytes, tb->tiling,
                       &img, &plane, &iview)) {
        return NM_MALI_CSF_ERR_INVALID_ARG;
    }
    if (tb->has_swizzle) {
        for (int c = 0; c < 4; ++c) {
            switch (tb->swizzle[c]) {
            case NM_MALI_CSF_SWIZZLE_ZERO: iview.swizzle[c] = PIPE_SWIZZLE_0; break;
            case NM_MALI_CSF_SWIZZLE_ONE:  iview.swizzle[c] = PIPE_SWIZZLE_1; break;
            case NM_MALI_CSF_SWIZZLE_R:    iview.swizzle[c] = PIPE_SWIZZLE_X; break;
            case NM_MALI_CSF_SWIZZLE_G:    iview.swizzle[c] = PIPE_SWIZZLE_Y; break;
            case NM_MALI_CSF_SWIZZLE_B:    iview.swizzle[c] = PIPE_SWIZZLE_Z; break;
            case NM_MALI_CSF_SWIZZLE_A:    iview.swizzle[c] = PIPE_SWIZZLE_W; break;
            default:                       iview.swizzle[c] = (unsigned char)c; break;
            }
        }
    }
    unsigned payload_sz = GENX(pan_texture_estimate_payload_size)(&iview);
    if (payload_sz > payload_capacity_bytes) {
        return NM_MALI_CSF_ERR_OOM;
    }
    memset(payload_cpu, 0, payload_sz);
    struct pan_ptr payload_ptr = { .cpu = payload_cpu, .gpu = payload_gpu_va };
    const uint32_t eff_fmt = tb->view_format ? tb->view_format : tb->format;
    struct mali_texture_packed *td = (struct mali_texture_packed *)desc_32b_cpu;
    if (tb->is_storage && tb->tiling == NM_MALI_CSF_TILING_LINEAR) {
        GENX(pan_storage_texture_emit)(&iview, td, &payload_ptr);
    } else {
        GENX(pan_sampled_texture_emit)(&iview, td, &payload_ptr);
    }
    patch_mali_texture_format_override(td, eff_fmt);
    return NM_MALI_CSF_OK;
}

static int32_t emit_fau_buffer(NmMaliGpuArena *arena,
                               const NmMaliCsfShaderDesc *s,
                               const uint32_t *driver_words,
                               uint32_t driver_word_count,
                               uint64_t *out_fau_tagged_gpu) {
    if (!s) return NM_MALI_CSF_ERR_INVALID_ARG;
    if (s->fau_word_count == 0u) {
        *out_fau_tagged_gpu = 0u;
        return NM_MALI_CSF_OK;
    }
    if (s->fau_word_count > 128u) {
        return NM_MALI_CSF_ERR_UNSUPPORTED;
    }
    const uint32_t slots64 = DIV_ROUND_UP(s->fau_word_count, 2u);
    void *fau_cpu = NULL;
    uint64_t fau_gpu = 0u;
    int32_t rc = nm_mali_arena_alloc(arena, (uint64_t)slots64 * 8u, 64u, &fau_cpu, &fau_gpu);
    if (rc != NM_MALI_CSF_OK) return rc;

    uint32_t *words = (uint32_t *)fau_cpu;
    uint32_t copy_n = MIN2(driver_word_count, s->fau_word_count);
    if (driver_words && copy_n > 0u) {
        memcpy(words, driver_words, (size_t)copy_n * sizeof(uint32_t));
    }

    for (uint32_t i = 0; i < s->fau_imm_count; ++i) {
        uint32_t idx = s->fau_imms[i].word_index;
        if (idx >= s->fau_word_count) {
            return NM_MALI_CSF_ERR_INVALID_ARG;
        }
        words[idx] = s->fau_imms[i].value;
    }

    *out_fau_tagged_gpu = fau_gpu | ((uint64_t)slots64 << 56u);
    return NM_MALI_CSF_OK;
}

static void emit_v13_scoreboard_init(struct cs_builder *b) {
    cs_set_state_imm32(b, MALI_CS_SET_STATE_TYPE_SB_SEL_ENDPOINT, NM_SB_ITER_0);
    cs_set_state_imm32(b, MALI_CS_SET_STATE_TYPE_SB_MASK_WAIT, NM_SB_WAIT_ITER_0);
    cs_set_state_imm32(b, MALI_CS_SET_STATE_TYPE_SB_SEL_OTHER, NM_SB_LS);
    cs_set_state_imm32(b, MALI_CS_SET_STATE_TYPE_SB_SEL_DEFERRED, NM_SB_DEFERRED_SYNC);
    cs_set_state_imm32(b, MALI_CS_SET_STATE_TYPE_SB_MASK_STREAM, 0u);
}

uint64_t nm_mali_csf_calc_wls_bytes_ex(const NmMaliCsfHwProps *hw,
                                       const NmMaliCsfShaderDesc *shader,
                                       uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                                       uint32_t local_x, uint32_t local_y, uint32_t local_z,
                                       uint32_t dynamic_wls_bytes,
                                       uint32_t *out_wls_instances) {
    if (out_wls_instances) *out_wls_instances = 0u;
    if (!hw || !shader) return 0u;
    uint64_t eff_wls = (uint64_t)shader->wls_size_bytes + (uint64_t)dynamic_wls_bytes;
    if (eff_wls == 0u) return 0u;
    if (eff_wls > UINT32_MAX) eff_wls = UINT32_MAX;

    struct pan_kmod_dev_props kprops = {
        .max_threads_per_wg = hw->max_threads_per_wg ? hw->max_threads_per_wg : 1024u,
        .max_threads_per_core = hw->max_threads_per_core ? hw->max_threads_per_core : 2048u,
        .max_tasks_per_core = hw->max_tasks_per_core ? hw->max_tasks_per_core : 16u,
    };
    struct pan_compute_dim local_dim = {
        local_x ? local_x : (shader->local_size[0] ? shader->local_size[0] : 1u),
        local_y ? local_y : (shader->local_size[1] ? shader->local_size[1] : 1u),
        local_z ? local_z : (shader->local_size[2] ? shader->local_size[2] : 1u),
    };
    struct pan_compute_dim grid_dim = {
        grid_x ? grid_x : 1u,
        grid_y ? grid_y : 1u,
        grid_z ? grid_z : 1u,
    };

    unsigned instances = pan_calc_wls_instances(&local_dim, &kprops, &grid_dim);
    if (out_wls_instances) *out_wls_instances = instances;
    /* Match Mesa pan_query_core_id_range(): util_last_bit64(shader_present) = 27 on violin G925 (sh=0x5770677). */
    unsigned core_range = hw->core_id_range ? hw->core_id_range : MAX2(hw->core_count ? hw->core_count : 16u, 27u);
    return (uint64_t)pan_calc_total_wls_size((uint32_t)eff_wls, instances, core_range);
}

uint64_t nm_mali_csf_calc_wls_bytes(const NmMaliCsfHwProps *hw,
                                    const NmMaliCsfShaderDesc *shader,
                                    uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                                    uint32_t *out_wls_instances) {
    return nm_mali_csf_calc_wls_bytes_ex(hw, shader, grid_x, grid_y, grid_z,
                                         0u, 0u, 0u, 0u, out_wls_instances);
}

uint64_t nm_mali_csf_calc_tls_bytes(const NmMaliCsfHwProps *hw, uint32_t tls_size_bytes) {
    if (!hw || tls_size_bytes == 0u) return 0u;
    unsigned threads_per_core = hw->max_threads_per_core ? hw->max_threads_per_core : 2048u;
    /* Match Mesa pan_query_core_id_range(): util_last_bit64(shader_present) = 27 on violin G925 (sh=0x5770677). */
    unsigned core_range = hw->core_id_range ? hw->core_id_range : MAX2(hw->core_count ? hw->core_count : 16u, 27u);
    return (uint64_t)pan_get_total_stack_size(tls_size_bytes, threads_per_core, core_range);
}

int32_t nm_mali_csf_emit_sample_positions(NmMaliGpuArena *arena, uint64_t *out_gpu_va) {
    if (!arena || !out_gpu_va) return NM_MALI_CSF_ERR_INVALID_ARG;
    unsigned sz = pan_sample_positions_buffer_size();
    void *cpu = NULL;
    uint64_t gpu = 0u;
    int32_t rc = nm_mali_arena_alloc(arena, sz, 64u, &cpu, &gpu);
    if (rc != NM_MALI_CSF_OK) return rc;
    pan_upload_sample_positions(cpu);
    *out_gpu_va = gpu;
    return NM_MALI_CSF_OK;
}

int32_t nm_mali_csf_emit_tiler_heap_desc(NmMaliGpuArena *arena,
                                         uint64_t first_heap_chunk_gpu_va,
                                         uint32_t chunk_size,
                                         uint64_t *out_gpu_va) {
    if (!arena || !out_gpu_va || first_heap_chunk_gpu_va == 0u ||
        (first_heap_chunk_gpu_va & 4095ULL) != 0ULL ||
        chunk_size < (128u * 1024u) || (chunk_size & 4095u) != 0u) {
        return NM_MALI_CSF_ERR_INVALID_ARG;
    }
    void *cpu = NULL;
    uint64_t gpu = 0u;
    int32_t rc = nm_mali_arena_alloc(arena, pan_size(TILER_HEAP), pan_alignment(TILER_HEAP), &cpu, &gpu);
    if (rc != NM_MALI_CSF_OK) return rc;
    pan_cast_and_pack(cpu, TILER_HEAP, cfg) {
        cfg.size = chunk_size;
        cfg.base = first_heap_chunk_gpu_va;
        cfg.bottom = cfg.base + 64ULL;
        cfg.top = cfg.base + (uint64_t)chunk_size;
    }
    *out_gpu_va = gpu;
    return NM_MALI_CSF_OK;
}

static int32_t emit_compute_into_cs(NmMaliGpuArena *arena,
                                    const NmMaliCsfHwProps *hw,
                                    const NmMaliCsfComputeDispatch *params,
                                    struct cs_builder *b,
                                    NmMaliCsfStreamOut *out_meta) {
    if (!params || !params->shader) {
        return NM_MALI_CSF_ERR_INVALID_ARG;
    }
    const NmMaliCsfShaderDesc *s = params->shader;
    if (s->stage != NM_MALI_CSF_STAGE_COMPUTE) {
        return NM_MALI_CSF_ERR_INVALID_ARG;
    }
    if (params->grid_x == 0u || params->grid_y == 0u || params->grid_z == 0u) {
        return NM_MALI_CSF_ERR_INVALID_ARG;
    }
    const uint32_t lx = params->local_size_x ? params->local_size_x : (s->local_size[0] ? s->local_size[0] : 1u);
    const uint32_t ly = params->local_size_y ? params->local_size_y : (s->local_size[1] ? s->local_size[1] : 1u);
    const uint32_t lz = params->local_size_z ? params->local_size_z : (s->local_size[2] ? s->local_size[2] : 1u);
    const uint32_t max_wg = hw->max_threads_per_wg ? hw->max_threads_per_wg : 1024u;
    if ((uint64_t)lx * ly * lz > max_wg) {
        return NM_MALI_CSF_ERR_INVALID_ARG;
    }

    uint32_t wls_instances = 0u;
    uint64_t eff_wls64 = (uint64_t)s->wls_size_bytes + (uint64_t)params->dynamic_wls_bytes;
    uint32_t eff_wls = (eff_wls64 > UINT32_MAX) ? UINT32_MAX : (uint32_t)eff_wls64;
    uint64_t wls_needed = nm_mali_csf_calc_wls_bytes_ex(hw, s, params->grid_x, params->grid_y,
                                                        params->grid_z, lx, ly, lz,
                                                        params->dynamic_wls_bytes, &wls_instances);
    if (wls_needed > 0u) {
        if (params->wls_gpu_va == 0u || params->wls_size_bytes < wls_needed) {
            return NM_MALI_CSF_ERR_INVALID_ARG;
        }
    }
    if (s->tls_size_bytes > 0u && params->tls_gpu_va == 0u) {
        return NM_MALI_CSF_ERR_INVALID_ARG;
    }

    uint64_t spd_gpu = 0u, tsd_gpu = 0u, srt_tagged = 0u, fau_tagged = 0u;
    int32_t rc = emit_shader_program_desc(arena, s, false, &spd_gpu);
    if (rc != NM_MALI_CSF_OK) return rc;

    rc = emit_local_storage_desc(arena, s->tls_size_bytes, params->tls_gpu_va,
                                 eff_wls, wls_instances, params->wls_gpu_va,
                                 &tsd_gpu);
    if (rc != NM_MALI_CSF_OK) return rc;

    rc = emit_srt_table0(arena, &params->bindings, s, &srt_tagged);
    if (rc != NM_MALI_CSF_OK) return rc;

    const uint32_t total_gx = params->total_grid_x ? params->total_grid_x : params->grid_x;
    const uint32_t total_gy = params->total_grid_y ? params->total_grid_y : params->grid_y;
    const uint32_t total_gz = params->total_grid_z ? params->total_grid_z : params->grid_z;
    const uint32_t tpg_x = params->threads_per_grid_x ? params->threads_per_grid_x : (total_gx * lx);
    const uint32_t tpg_y = params->threads_per_grid_y ? params->threads_per_grid_y : (total_gy * ly);
    const uint32_t tpg_z = params->threads_per_grid_z ? params->threads_per_grid_z : (total_gz * lz);

    uint32_t cs_fau[20] = {0};
    cs_fau[NM_FAU_CS_NUM_WORKGROUPS + 0]    = total_gx;
    cs_fau[NM_FAU_CS_NUM_WORKGROUPS + 1]    = total_gy;
    cs_fau[NM_FAU_CS_NUM_WORKGROUPS + 2]    = total_gz;
    cs_fau[NM_FAU_CS_WORKGROUP_SIZE + 0]    = lx;
    cs_fau[NM_FAU_CS_WORKGROUP_SIZE + 1]    = ly;
    cs_fau[NM_FAU_CS_WORKGROUP_SIZE + 2]    = lz;
    cs_fau[NM_FAU_CS_BASE_WORKGROUP_ID + 0] = params->base_wg_x;
    cs_fau[NM_FAU_CS_BASE_WORKGROUP_ID + 1] = params->base_wg_y;
    cs_fau[NM_FAU_CS_BASE_WORKGROUP_ID + 2] = params->base_wg_z;
    cs_fau[NM_FAU_CS_BASE_GLOBAL_ID + 0]    = params->base_global_x;
    cs_fau[NM_FAU_CS_BASE_GLOBAL_ID + 1]    = params->base_global_y;
    cs_fau[NM_FAU_CS_BASE_GLOBAL_ID + 2]    = params->base_global_z;
    cs_fau[NM_FAU_CS_THREADS_PER_GRID + 0]  = tpg_x;
    cs_fau[NM_FAU_CS_THREADS_PER_GRID + 1]  = tpg_y;
    cs_fau[NM_FAU_CS_THREADS_PER_GRID + 2]  = tpg_z;

    rc = emit_fau_buffer(arena, s, cs_fau, MIN2(s->driver_fau_words, 20u), &fau_tagged);
    if (rc != NM_MALI_CSF_OK) return rc;

    cs_move64_to(b, cs_sr_reg64(b, COMPUTE, SRT_0), srt_tagged);
    cs_move64_to(b, cs_sr_reg64(b, COMPUTE, FAU_0), fau_tagged);
    cs_move64_to(b, cs_sr_reg64(b, COMPUTE, SPD_0), spd_gpu);
    cs_move64_to(b, cs_sr_reg64(b, COMPUTE, TSD_0), tsd_gpu);
    cs_move32_to(b, cs_sr_reg32(b, COMPUTE, GLOBAL_ATTRIBUTE_OFFSET), 0u);

    struct mali_compute_size_workgroup_packed wg_size;
    pan_pack(&wg_size, COMPUTE_SIZE_WORKGROUP, cfg) {
        cfg.workgroup_size_x = lx;
        cfg.workgroup_size_y = ly;
        cfg.workgroup_size_z = lz;
        cfg.allow_merging_workgroups = s->cs_allow_merging_workgroups;
    }
    cs_move32_to(b, cs_sr_reg32(b, COMPUTE, WG_SIZE), wg_size.opaque[0]);
    cs_move32_to(b, cs_sr_reg32(b, COMPUTE, JOB_OFFSET_X), 0u);
    cs_move32_to(b, cs_sr_reg32(b, COMPUTE, JOB_OFFSET_Y), 0u);
    cs_move32_to(b, cs_sr_reg32(b, COMPUTE, JOB_OFFSET_Z), 0u);
    cs_move32_to(b, cs_sr_reg32(b, COMPUTE, JOB_SIZE_X), params->grid_x);
    cs_move32_to(b, cs_sr_reg32(b, COMPUTE, JOB_SIZE_Y), params->grid_y);
    cs_move32_to(b, cs_sr_reg32(b, COMPUTE, JOB_SIZE_Z), params->grid_z);

    struct pan_kmod_dev_props kprops = {
        .max_threads_per_wg = max_wg,
        .max_threads_per_core = hw->max_threads_per_core ? hw->max_threads_per_core : 2048u,
        .max_tasks_per_core = hw->max_tasks_per_core ? hw->max_tasks_per_core : 16u,
    };
    struct pan_compute_dim local_dim = { lx, ly, lz };
    unsigned task_inc = pan_calc_workgroups_per_task(&local_dim, &kprops);
    if (task_inc == 0u) task_inc = 1u;
    if (task_inc > 63u) task_inc = 63u;

    const uint32_t repeats = params->repeat_count ? params->repeat_count : 1u;
    for (uint32_t r = 0; r < repeats; ++r) {
        cs_run_compute(b, task_inc, MALI_TASK_AXIS_X, cs_shader_res_sel(0, 0, 0, 0));
        if (params->barrier_between_repeats && (r + 1u) < repeats) {
            cs_wait_slot(b, NM_SB_ITER_0);
        }
    }

    cs_wait_slot(b, NM_SB_ITER_0);
    if (out_meta) {
        out_meta->spd_gpu_va = spd_gpu;
        out_meta->tsd_gpu_va = tsd_gpu;
        out_meta->srt_tagged_gpu_va = srt_tagged;
        out_meta->fau_tagged_gpu_va = fau_tagged;
    }
    return NM_MALI_CSF_OK;
}

int32_t nm_mali_csf_emit_compute_cs(NmMaliGpuArena *arena,
                                    const NmMaliCsfHwProps *hw,
                                    const NmMaliCsfComputeDispatch *params,
                                    NmMaliCsfStreamOut *out) {
    if (!arena || !hw || !params || !params->shader || !out) {
        return NM_MALI_CSF_ERR_INVALID_ARG;
    }
    memset(out, 0, sizeof(*out));

    const uint32_t repeats = params->repeat_count ? params->repeat_count : 1u;
    const uint32_t cap_qwords = 64u + repeats * 4u;
    void *cs_cpu = NULL;
    uint64_t cs_gpu = 0u;
    int32_t rc = nm_mali_arena_alloc(arena, (uint64_t)cap_qwords * sizeof(uint64_t), 64u, &cs_cpu, &cs_gpu);
    if (rc != NM_MALI_CSF_OK) return rc;

    struct cs_buffer root_cs = {
        .cpu = (uint64_t *)cs_cpu,
        .gpu = cs_gpu,
        .capacity = cap_qwords,
    };
    struct cs_builder_conf conf = {
        .nr_registers = (uint8_t)(hw->cs_reg_count ? hw->cs_reg_count : NM_MALI_CSF_REG_COUNT_V13),
        .nr_kernel_registers = (uint8_t)MAX2(hw->unpreserved_cs_reg_count, 4u),
        .compute_ep_limit = nm_compute_ep_limit(hw),
        .ls_sb_slot = NM_SB_LS,
    };

    struct cs_builder b;
    cs_builder_init(&b, &conf, root_cs);

    if (params->emit_scoreboard_init) {
        emit_v13_scoreboard_init(&b);
    }
    /* Mali CSF v13 requires explicit REQ_RESOURCE before executing RUN_COMPUTE endpoints. */
    cs_req_res(&b, CS_COMPUTE_RES);

    rc = emit_compute_into_cs(arena, hw, params, &b, out);
    if (rc != NM_MALI_CSF_OK) {
        cs_builder_fini(&b);
        return rc;
    }

    cs_req_res(&b, 0u);
    cs_end(&b);
    bool valid = cs_is_valid(&b);
    uint32_t cs_bytes = cs_root_chunk_size(&b);
    cs_builder_fini(&b);
    if (!valid || cs_bytes == 0u || (cs_bytes & 7u) != 0u) {
        return NM_MALI_CSF_ERR_CS_INVALID;
    }

    out->cs_gpu_va = cs_gpu;
    out->cs_bytes = cs_bytes;
    return NM_MALI_CSF_OK;
}

static void build_optimized_blend_eq(enum pipe_format pfmt,
                                     const NmMaliCsfBlendState *bs,
                                     const float *blend_const_rgba,
                                     struct pan_blend_equation *out_eq,
                                     uint8_t *out_mask) {
    static const float kZeroConst[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const float *eff_const = blend_const_rgba ? blend_const_rgba : kZeroConst;
    const uint8_t mask = (bs && (bs->color_write_mask != 0u || bs->color_write_mask_explicit))
                             ? (bs->color_write_mask & 0xFu)
                             : 0xFu;
    *out_mask = mask;
    memset(out_eq, 0, sizeof(*out_eq));
    const struct util_format_description *fdesc = util_format_description(pfmt);
    out_eq->is_float = (fdesc != NULL && fdesc->channel[0].type == UTIL_FORMAT_TYPE_FLOAT);
    out_eq->color_mask = mask;
    if (bs && bs->blend_enable) {
        out_eq->blend_enable = 1u;
        out_eq->rgb_func = nm_bop_to_pipe(bs->rgb_op);
        out_eq->rgb_src_factor = nm_bf_to_pipe(bs->rgb_src_factor);
        out_eq->rgb_dst_factor = nm_bf_to_pipe(bs->rgb_dst_factor);
        out_eq->alpha_func = nm_bop_to_pipe(bs->alpha_op);
        out_eq->alpha_src_factor = nm_bf_to_pipe(bs->alpha_src_factor);
        out_eq->alpha_dst_factor = nm_bf_to_pipe(bs->alpha_dst_factor);
        pan_blend_optimize_equation(out_eq, pfmt, eff_const);
    } else {
        out_eq->blend_enable = 0u;
        out_eq->rgb_func = PIPE_BLEND_ADD;
        out_eq->rgb_src_factor = PIPE_BLENDFACTOR_ONE;
        out_eq->rgb_dst_factor = PIPE_BLENDFACTOR_ZERO;
        out_eq->alpha_func = PIPE_BLEND_ADD;
        out_eq->alpha_src_factor = PIPE_BLENDFACTOR_ONE;
        out_eq->alpha_dst_factor = PIPE_BLENDFACTOR_ZERO;
        if (fdesc != NULL) {
            unsigned comp_mask = util_format_colormask(fdesc);
            if (!((~out_eq->color_mask) & comp_mask)) out_eq->color_mask = 0xFu;
        }
    }
}

uint32_t nm_mali_csf_format_to_pipe_u32(uint32_t format) {
    return (uint32_t)nm_format_to_pipe(format);
}

bool nm_mali_csf_blend_needs_shader(uint32_t color_format,
                                    const NmMaliCsfBlendState *bs,
                                    const float blend_const_rgba[4]) {
    enum pipe_format pfmt = nm_format_to_pipe(color_format);
    if (pfmt == PIPE_FORMAT_NONE) return false;
    struct pan_blend_equation eq;
    uint8_t mask = 0xFu;
    build_optimized_blend_eq(pfmt, bs, blend_const_rgba, &eq, &mask);
    if (mask == 0u) return false;
    if (pan_blend_is_opaque(eq)) return false;
    if (!GENX(pan_format_supports_hw_blend)(pfmt)) return true;
    if (!pan_blend_can_fixed_function(PAN_ARCH, eq, pan_blend_supports_2src(PAN_ARCH))) return true;
    unsigned cmask = pan_blend_constant_mask(eq);
    if (cmask != 0u) {
        static const float kZeroConst[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const float *eff_const = blend_const_rgba ? blend_const_rgba : kZeroConst;
        if (!pan_blend_is_homogenous_constant(cmask, eff_const)) return true;
    }
    return false;
}

static bool lower_blend_const_to_imm(nir_builder *b, nir_instr *instr, void *data) {
    if (instr->type != nir_instr_type_intrinsic) return false;
    nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
    if (intr->intrinsic != nir_intrinsic_load_blend_const_color_rgba) return false;
    const float *c = (const float *)data;
    b->cursor = nir_before_instr(instr);
    const unsigned nc = intr->def.num_components;
    const unsigned bs = intr->def.bit_size;
    nir_def *ch[4];
    for (unsigned i = 0; i < nc && i < 4u; ++i) {
        ch[i] = nir_imm_floatN_t(b, c ? c[i] : 0.0f, bs);
    }
    nir_def *vec = (nc == 1u) ? ch[0] : nir_vec(b, ch, nc);
    nir_def_rewrite_uses(&intr->def, vec);
    nir_instr_remove(instr);
    return true;
}

int32_t nm_mali_csf_compile_blend_shader_ex(const NmMaliCsfHwProps *hw,
                                            uint32_t color_format,
                                            uint32_t rt_idx,
                                            uint32_t nr_samples,
                                            uint16_t src0_nir_type,
                                            uint16_t src1_nir_type,
                                            const NmMaliCsfBlendState *bs,
                                            const float blend_const_rgba[4],
                                            uint8_t **out_bytes,
                                            uint32_t *out_size) {
    if (!hw || !bs || !out_bytes || !out_size || rt_idx >= NM_MALI_CSF_MAX_RTS) {
        return csf_fail(NM_MALI_CSF_ERR_INVALID_ARG, "blend_compile_invalid_arg");
    }
    *out_bytes = NULL;
    *out_size = 0u;

    enum pipe_format pfmt = nm_format_to_pipe(color_format);
    if (pfmt == PIPE_FORMAT_NONE) {
        return csf_fail(NM_MALI_CSF_ERR_UNSUPPORTED, "blend_compile_bad_fmt");
    }

    const struct pan_model *model = pan_get_model(
        hw->gpu_id, hw->gpu_variant, hw->core_count ? hw->core_count : 16u, 0xFu);
    if (!model) {
        return csf_fail(NM_MALI_CSF_ERR_UNSUPPORTED, "blend_compile_no_model");
    }

    static const float kZeroConst[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const float *eff_const = blend_const_rgba ? blend_const_rgba : kZeroConst;

    struct pan_blend_equation eq;
    uint8_t mask = 0xFu;
    build_optimized_blend_eq(pfmt, bs, eff_const, &eq, &mask);
    if (mask == 0u) {
        return csf_fail(NM_MALI_CSF_ERR_INVALID_ARG, "blend_compile_zero_mask");
    }

    struct pan_blend_state state;
    memset(&state, 0, sizeof(state));
    state.rt_count = rt_idx + 1u;
    for (int i = 0; i < 4; ++i) state.constants[i] = eff_const[i];
    state.rts[rt_idx].format = pfmt;
    state.rts[rt_idx].nr_samples = nr_samples ? nr_samples : 1u;
    state.rts[rt_idx].equation = eq;

    nir_alu_type s0 = src0_nir_type ? (nir_alu_type)src0_nir_type : nir_type_float32;
    nir_alu_type s1 = src1_nir_type ? (nir_alu_type)src1_nir_type : nir_type_invalid;
    nm_mali_mesa_compiler_lock();
    nir_shader *nir = GENX(pan_blend_create_shader)(&state, s0, s1, rt_idx);
    if (!nir) {
        nm_mali_mesa_compiler_unlock();
        return csf_fail(NM_MALI_CSF_ERR_UNSUPPORTED, "blend_create_nir_failed");
    }

    nir_shader_instructions_pass(nir, lower_blend_const_to_imm,
                                 nir_metadata_control_flow, (void *)eff_const);

    struct pan_compile_inputs inputs;
    memset(&inputs, 0, sizeof(inputs));
    inputs.arch = PAN_ARCH;
    inputs.model = model;
    inputs.is_blend = true;
    /* Blend shaders share the fragment shader's FAU table: never promote blend immediates to FAU! */
    inputs.fau.promote_immediates = false;
    inputs.fau.reserved = 0u;

    struct pan_shader_info sinfo;
    memset(&sinfo, 0, sizeof(sinfo));

    pan_preprocess_nir(nir, PAN_ARCH);
    pan_postprocess_nir(nir, &inputs, &sinfo);

    struct util_dynarray binary;
    util_dynarray_init(&binary, NULL);
    pan_shader_compile(nir, &inputs, &binary, &sinfo);
    ralloc_free(nir);
    nm_mali_mesa_compiler_unlock();

    const uint32_t bin_size = (uint32_t)util_dynarray_num_elements(&binary, uint8_t);
    if (bin_size == 0u) {
        util_dynarray_fini(&binary);
        return csf_fail(NM_MALI_CSF_ERR_UNSUPPORTED, "blend_compile_empty_bin");
    }

    uint8_t *copy = (uint8_t *)malloc(bin_size);
    if (!copy) {
        util_dynarray_fini(&binary);
        return csf_fail(NM_MALI_CSF_ERR_OOM, "blend_compile_oom");
    }
    memcpy(copy, util_dynarray_element(&binary, uint8_t, 0), bin_size);
    util_dynarray_fini(&binary);

    *out_bytes = copy;
    *out_size = bin_size;
    return NM_MALI_CSF_OK;
}

int32_t nm_mali_csf_compile_blend_shader(const NmMaliCsfHwProps *hw,
                                         uint32_t color_format,
                                         uint32_t rt_idx,
                                         uint32_t nr_samples,
                                         uint16_t src0_nir_type,
                                         const NmMaliCsfBlendState *bs,
                                         const float blend_const_rgba[4],
                                         uint8_t **out_bytes,
                                         uint32_t *out_size) {
    return nm_mali_csf_compile_blend_shader_ex(
        hw, color_format, rt_idx, nr_samples, src0_nir_type, 0u, bs,
        blend_const_rgba, out_bytes, out_size);
}

void nm_mali_csf_free_blend_shader_bytes(uint8_t *bytes) {
    free(bytes);
}

/* ---------------- Round-7 Native Mali v13 Pre-Frame Load Shaders (MTLLoadActionLoad) ---------------- */
/* Exact PanVK v13 parity (panvk_vX_cmd_frame_shaders.c + Mesa pan_fb_nir.c):
 * Mali Valhall v13 has NO fixed-function framebuffer load; MTLLoadActionLoad (PAN_FB_LOAD_IMAGE)
 * MUST run a pre_frame_0 (color) and/or pre_frame_1 (Z/S) fragment shader to load existing DRAM
 * pixels into the on-chip TBDR tilebuffer before drawing/blending. */

typedef struct NmFbPreloadSysvals {
    struct pan_fb_bbox render_area_px;
    float clear_depth;
    uint8_t clear_stencil;
    uint8_t _pad;
    uint16_t layer_id;
} __attribute__((aligned(8))) NmFbPreloadSysvals;

_Static_assert(sizeof(NmFbPreloadSysvals) == 16u, "NmFbPreloadSysvals must be 16 bytes");
_Static_assert(sizeof(struct pan_fb_shader_key) <= 48u, "pan_fb_shader_key must fit in 48 bytes");

static uint32_t fb_preload_locations_written(const struct pan_fb_shader_key *key) {
    uint32_t locs = 0u;
    for (unsigned rt = 0u; rt < PAN_MAX_RTS; ++rt) {
        if (pan_fb_shader_key_target_written(&key->rts[rt])) {
            locs |= BITFIELD_BIT(FRAG_RESULT_DATA0 + rt);
        }
    }
    if (pan_fb_shader_key_target_written(&key->z)) locs |= BITFIELD_BIT(FRAG_RESULT_DEPTH);
    if (pan_fb_shader_key_target_written(&key->s)) locs |= BITFIELD_BIT(FRAG_RESULT_STENCIL);
    return locs;
}

static uint32_t fb_preload_tex_index_for_loc(gl_frag_result loc, uint32_t locations_written) {
    return (uint32_t)util_bitcount(locations_written & BITFIELD_MASK((unsigned)loc));
}

static bool lower_fb_preload_instr(nir_builder *b, nir_instr *instr, void *cb_data) {
    const struct pan_fb_shader_key *key = (const struct pan_fb_shader_key *)cb_data;
    if (instr->type == nir_instr_type_tex) {
        nir_tex_instr *tex = nir_instr_as_tex(instr);
        const uint32_t locs = fb_preload_locations_written(key);
        const uint32_t tex_idx = fb_preload_tex_index_for_loc((gl_frag_result)tex->texture_index, locs);
        b->cursor = nir_before_instr(&tex->instr);
        tex->texture_index = 0u;
        nir_tex_instr_add_src(tex, nir_tex_src_sampler_handle, pan_nir_res_handle(b, 0, 0, NULL));
        nir_tex_instr_add_src(tex, nir_tex_src_texture_handle, pan_nir_res_handle(b, 0, tex_idx + 1u, NULL));
        return true;
    }
    if (instr->type == nir_instr_type_intrinsic) {
        nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
        b->cursor = nir_before_instr(&intr->instr);
        nir_def *val = NULL;
        switch (intr->intrinsic) {
        case nir_intrinsic_load_fb_render_area_pan:
            val = nir_load_push_constant(b, 4, 16, nir_imm_int(b, (int)offsetof(NmFbPreloadSysvals, render_area_px)));
            break;
        case nir_intrinsic_load_clear_value_pan:
            if (nir_intrinsic_io_semantics(intr).location == FRAG_RESULT_DEPTH) {
                val = nir_load_push_constant(b, 1, 32, nir_imm_int(b, (int)offsetof(NmFbPreloadSysvals, clear_depth)));
            } else if (nir_intrinsic_io_semantics(intr).location == FRAG_RESULT_STENCIL) {
                val = nir_u2u32(b, nir_load_push_constant(b, 1, 8, nir_imm_int(b, (int)offsetof(NmFbPreloadSysvals, clear_stencil))));
            } else {
                return false;
            }
            break;
        case nir_intrinsic_load_layer_id:
            val = nir_extract_u8_imm(b, nir_u2u32(b, nir_load_frame_arg_pan(b)), 0);
            break;
        default:
            return false;
        }
        nir_def_replace(&intr->def, val);
        return true;
    }
    return false;
}

int32_t nm_mali_csf_compile_fb_load_shader(const NmMaliCsfHwProps *hw,
                                           const NmMaliCsfFbLoadShaderKey *key,
                                           uint8_t **out_bytes,
                                           uint32_t *out_size,
                                           uint32_t *out_work_reg_count,
                                           uint64_t *out_preload_mask,
                                           bool *out_sample_shading) {
    if (!hw || !key || key->size != sizeof(struct pan_fb_shader_key) ||
        !out_bytes || !out_size || !out_work_reg_count || !out_preload_mask || !out_sample_shading) {
        return csf_fail(NM_MALI_CSF_ERR_INVALID_ARG, "fb_load_compile_invalid_arg");
    }
    *out_bytes = NULL;
    *out_size = 0u;
    *out_work_reg_count = 0u;
    *out_preload_mask = 0u;
    *out_sample_shading = false;

    const struct pan_model *model = pan_get_model(
        hw->gpu_id, hw->gpu_variant, hw->core_count ? hw->core_count : 16u, 0xFu);
    if (!model) {
        return csf_fail(NM_MALI_CSF_ERR_UNSUPPORTED, "fb_load_compile_no_model");
    }

    struct pan_fb_shader_key pan_key;
    memcpy(&pan_key, key->bytes, sizeof(pan_key));

    nm_mali_mesa_compiler_lock();
    const struct nir_shader_compiler_options *nir_opts =
        pan_get_nir_shader_compiler_options(PAN_ARCH, MESA_SHADER_FRAGMENT, false);
    nir_shader *nir = GENX(pan_get_fb_shader)(&pan_key, nir_opts);
    if (!nir) {
        nm_mali_mesa_compiler_unlock();
        return csf_fail(NM_MALI_CSF_ERR_UNSUPPORTED, "fb_load_create_nir_failed");
    }

    nir_shader_instructions_pass(nir, lower_fb_preload_instr, nir_metadata_control_flow, &pan_key);
    nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

    struct pan_compile_inputs inputs;
    memset(&inputs, 0, sizeof(inputs));
    inputs.arch = PAN_ARCH;
    inputs.model = model;
    inputs.is_blit = true;
    inputs.fau.reserved = DIV_ROUND_UP(sizeof(NmFbPreloadSysvals), 4u);

    struct pan_shader_info sinfo;
    memset(&sinfo, 0, sizeof(sinfo));

    pan_preprocess_nir(nir, PAN_ARCH);
    pan_postprocess_nir(nir, &inputs, &sinfo);

    struct util_dynarray binary;
    util_dynarray_init(&binary, NULL);
    pan_shader_compile(nir, &inputs, &binary, &sinfo);
    ralloc_free(nir);
    nm_mali_mesa_compiler_unlock();

    const uint32_t bin_size = (uint32_t)util_dynarray_num_elements(&binary, uint8_t);
    if (bin_size == 0u) {
        util_dynarray_fini(&binary);
        return csf_fail(NM_MALI_CSF_ERR_UNSUPPORTED, "fb_load_compile_empty_bin");
    }
    uint8_t *copy = (uint8_t *)malloc(bin_size);
    if (!copy) {
        util_dynarray_fini(&binary);
        return csf_fail(NM_MALI_CSF_ERR_OOM, "fb_load_compile_oom");
    }
    memcpy(copy, util_dynarray_element(&binary, uint8_t, 0), bin_size);
    util_dynarray_fini(&binary);

    *out_bytes = copy;
    *out_size = bin_size;
    *out_work_reg_count = sinfo.work_reg_count;
    *out_preload_mask = sinfo.preload;
    *out_sample_shading = sinfo.fs.sample_shading;
    return NM_MALI_CSF_OK;
}

static int32_t emit_fb_load_dcd(NmMaliGpuArena *arena,
                                const struct pan_fb_layout *fb,
                                const struct pan_fb_load *load,
                                const struct pan_fb_shader_key *key,
                                const NmMaliCsfFbLoadShader *sh,
                                uint32_t active_color_mask,
                                const uint32_t rt_nm_fmts[NM_MALI_CSF_MAX_RTS],
                                struct mali_draw_packed *out_dcd) {
    if (!sh || sh->code_gpu_va == 0u || (sh->code_gpu_va & 63ULL) != 0ULL) {
        return csf_fail(NM_MALI_CSF_ERR_INVALID_ARG, "fb_load_dcd_no_shader");
    }
    const uint32_t locations = fb_preload_locations_written(key);
    const bool preload_color = (locations & BITFIELD_RANGE(FRAG_RESULT_DATA0, PAN_MAX_RTS)) != 0u;
    const bool preload_z = (locations & BITFIELD_BIT(FRAG_RESULT_DEPTH)) != 0u;
    const bool preload_s = (locations & BITFIELD_BIT(FRAG_RESULT_STENCIL)) != 0u;
    const uint32_t rt_written = (locations >> FRAG_RESULT_DATA0) & BITFIELD_MASK(PAN_MAX_RTS);

    /* Sampler (slot 0) + loaded attachment textures (slots 1..tex_count) */
    const uint32_t tex_count = (uint32_t)util_bitcount(locations);
    const uint32_t desc_count = tex_count + 1u;
    void *descs_cpu = NULL;
    uint64_t descs_gpu = 0u;
    int32_t rc = nm_mali_arena_alloc(arena, (uint64_t)desc_count * 32u, 64u, &descs_cpu, &descs_gpu);
    if (rc != NM_MALI_CSF_OK) return rc;

    pan_cast_and_pack(descs_cpu, SAMPLER, cfg) {
        cfg.type = MALI_DESCRIPTOR_TYPE_SAMPLER;
        cfg.seamless_cube_map = false;
        cfg.normalized_coordinates = false;
        cfg.clamp_integer_array_indices = false;
        cfg.minify_nearest = true;
        cfg.magnify_nearest = true;
    }

    uint32_t idx = 0u;
    uint32_t loc_bits = locations;
    while (loc_bits != 0u) {
        const unsigned loc = (unsigned)u_bit_scan(&loc_bits);
        const struct pan_image_view *iview = NULL;
        if (loc == FRAG_RESULT_DEPTH) iview = load->z.iview;
        else if (loc == FRAG_RESULT_STENCIL) iview = load->s.iview;
        else if (loc >= FRAG_RESULT_DATA0 && (loc - FRAG_RESULT_DATA0) < PAN_MAX_RTS) {
            iview = load->rts[loc - FRAG_RESULT_DATA0].iview;
        }
        struct mali_texture_packed *tdst =
            (struct mali_texture_packed *)((uint8_t *)descs_cpu + (size_t)(idx + 1u) * 32u);
        if (!iview) {
            pan_cast_and_pack(tdst, NULL_DESCRIPTOR, cfg) { (void)cfg; }
            idx++;
            continue;
        }
        struct pan_image_view pview = *iview;
        if (loc == FRAG_RESULT_DEPTH) pview.format = util_format_get_depth_only(pview.format);
        else if (loc == FRAG_RESULT_STENCIL) pview.format = util_format_stencil_only(pview.format);

        const unsigned payload_sz = GENX(pan_texture_estimate_payload_size)(&pview);
        unsigned payload_align = GENX(pan_texture_get_payload_alignment)(&pview);
        if (payload_align < 64u) payload_align = 64u;
        void *payload_cpu = NULL;
        uint64_t payload_gpu = 0u;
        rc = nm_mali_arena_alloc(arena, payload_sz, payload_align, &payload_cpu, &payload_gpu);
        if (rc != NM_MALI_CSF_OK) return rc;
        struct pan_ptr payload_ptr = { .cpu = payload_cpu, .gpu = payload_gpu };
        GENX(pan_sampled_texture_emit)(&pview, tdst, &payload_ptr);
        if (rt_nm_fmts && loc >= FRAG_RESULT_DATA0 && (loc - FRAG_RESULT_DATA0) < NM_MALI_CSF_MAX_RTS) {
            patch_mali_texture_format_override(tdst, rt_nm_fmts[loc - FRAG_RESULT_DATA0]);
        }
        idx++;
    }

    void *res_cpu = NULL;
    uint64_t res_gpu = 0u;
    rc = nm_mali_arena_alloc(arena, (uint64_t)NM_SRT_TABLE_ALIGN * pan_size(RESOURCE), 64u, &res_cpu, &res_gpu);
    if (rc != NM_MALI_CSF_OK) return rc;
    struct mali_resource_packed *res_entries = (struct mali_resource_packed *)res_cpu;
    pan_pack(&res_entries[0], RESOURCE, cfg) {
        cfg.address = descs_gpu;
        cfg.size = desc_count * 32u;
        cfg.contains_descriptors = true;
    }
    for (uint32_t r = 1u; r < NM_SRT_TABLE_ALIGN; ++r) {
        pan_pack(&res_entries[r], RESOURCE, cfg) {
            cfg.address = 0u;
            cfg.size = 0u;
            cfg.contains_descriptors = false;
        }
    }

    uint64_t bds_gpu = 0u;
    const uint32_t bd_count = preload_color ? fb->rt_count : 0u;
    if (bd_count > 0u) {
        void *bds_cpu = NULL;
        rc = nm_mali_arena_alloc(arena, (uint64_t)bd_count * pan_size(BLEND), pan_alignment(BLEND), &bds_cpu, &bds_gpu);
        if (rc != NM_MALI_CSF_OK) return rc;
        struct mali_blend_packed *bds = (struct mali_blend_packed *)bds_cpu;
        for (uint32_t i = 0u; i < bd_count; ++i) {
            pan_pack(&bds[i], BLEND, cfg) {
                if (!pan_fb_shader_key_target_written(&key->rts[i]) || fb->rt_formats[i] == PIPE_FORMAT_NONE) {
                    cfg.enable = false;
                    cfg.internal.mode = MALI_BLEND_MODE_OFF;
                } else {
                    cfg.enable = true;
                    cfg.round_to_fb_precision = true;
                    cfg.srgb = util_format_is_srgb(fb->rt_formats[i]);
                    cfg.internal.mode = MALI_BLEND_MODE_OPAQUE;
                    cfg.equation.rgb.a = MALI_BLEND_OPERAND_A_SRC;
                    cfg.equation.rgb.b = MALI_BLEND_OPERAND_B_SRC;
                    cfg.equation.rgb.c = MALI_BLEND_OPERAND_C_ZERO;
                    cfg.equation.alpha.a = MALI_BLEND_OPERAND_A_SRC;
                    cfg.equation.alpha.b = MALI_BLEND_OPERAND_B_SRC;
                    cfg.equation.alpha.c = MALI_BLEND_OPERAND_C_ZERO;
                    cfg.equation.color_mask = 0xFu;
                    cfg.internal.fixed_function.num_comps = 4u;
                    cfg.internal.fixed_function.conversion.memory_format =
                        GENX(pan_dithered_format_from_pipe_format)(fb->rt_formats[i], false);
                    cfg.internal.fixed_function.rt = i;
                }
            }
        }
    }

    void *zsd_cpu = NULL;
    uint64_t zsd_gpu = 0u;
    rc = nm_mali_arena_alloc(arena, pan_size(DEPTH_STENCIL), pan_alignment(DEPTH_STENCIL), &zsd_cpu, &zsd_gpu);
    if (rc != NM_MALI_CSF_OK) return rc;
    pan_cast_and_pack(zsd_cpu, DEPTH_STENCIL, cfg) {
        cfg.depth_function = MALI_FUNC_ALWAYS;
        cfg.depth_write_enable = preload_z;
        if (preload_z) cfg.depth_source = MALI_DEPTH_SOURCE_SHADER;
        cfg.stencil_test_enable = preload_s;
        cfg.stencil_from_shader = preload_s;
        cfg.front_compare_function = MALI_FUNC_ALWAYS;
        cfg.front_stencil_fail = MALI_STENCIL_OP_REPLACE;
        cfg.front_depth_fail = MALI_STENCIL_OP_REPLACE;
        cfg.front_depth_pass = MALI_STENCIL_OP_REPLACE;
        cfg.front_write_mask = 0xFFu;
        cfg.front_value_mask = 0xFFu;
        cfg.back_compare_function = MALI_FUNC_ALWAYS;
        cfg.back_stencil_fail = MALI_STENCIL_OP_REPLACE;
        cfg.back_depth_fail = MALI_STENCIL_OP_REPLACE;
        cfg.back_depth_pass = MALI_STENCIL_OP_REPLACE;
        cfg.back_write_mask = 0xFFu;
        cfg.back_value_mask = 0xFFu;
        cfg.depth_cull_enable = false;
    }

    void *spd_cpu = NULL;
    uint64_t spd_gpu = 0u;
    rc = nm_mali_arena_alloc(arena, pan_size(SHADER_PROGRAM), pan_alignment(SHADER_PROGRAM), &spd_cpu, &spd_gpu);
    if (rc != NM_MALI_CSF_OK) return rc;
    pan_cast_and_pack(spd_cpu, SHADER_PROGRAM, cfg) {
        cfg.stage = MALI_SHADER_STAGE_FRAGMENT;
        cfg.fragment_coverage_bitmask_type = MALI_COVERAGE_BITMASK_TYPE_GL;
        cfg.register_allocation = pan_register_allocation(sh->work_reg_count);
        cfg.binary = sh->code_gpu_va;
        cfg.preload.r48_r63 = (uint32_t)(sh->preload_mask >> 48u);
    }

    uint64_t tsd_gpu = 0u;
    rc = emit_local_storage_desc(arena, 0u, 0u, 0u, 0u, 0u, &tsd_gpu);
    if (rc != NM_MALI_CSF_OK) return rc;

    void *fau_cpu = NULL;
    uint64_t fau_gpu = 0u;
    rc = nm_mali_arena_alloc(arena, sizeof(NmFbPreloadSysvals), 16u, &fau_cpu, &fau_gpu);
    if (rc != NM_MALI_CSF_OK) return rc;
    NmFbPreloadSysvals sysvals;
    memset(&sysvals, 0, sizeof(sysvals));
    sysvals.render_area_px = fb->render_area_px;
    sysvals.clear_depth = load->z.clear.depth;
    sysvals.clear_stencil = load->s.clear.stencil;
    sysvals.layer_id = 0u;
    memcpy(fau_cpu, &sysvals, sizeof(sysvals));

    pan_pack(out_dcd, DRAW, cfg) {
        if (preload_z || preload_s) {
            cfg.flags_0.zs_update_operation = MALI_PIXEL_KILL_FORCE_LATE;
            cfg.flags_0.pixel_kill_operation = MALI_PIXEL_KILL_FORCE_LATE;
        } else {
            cfg.flags_0.zs_update_operation = MALI_PIXEL_KILL_FORCE_EARLY;
            cfg.flags_0.pixel_kill_operation = MALI_PIXEL_KILL_FORCE_EARLY;
        }
        if (preload_color) {
            cfg.blend = bds_gpu;
            cfg.blend_count = bd_count;
            cfg.flags_1.render_target_mask = active_color_mask;
        } else {
            cfg.blend_count = 0u;
        }
        cfg.flags_0.allow_forward_pixel_to_kill = preload_color;
        cfg.flags_0.allow_forward_pixel_to_be_killed = true;
        cfg.depth_stencil = zsd_gpu;
        cfg.flags_1.sample_mask = 0xFFFFu;
        cfg.flags_0.multisample_enable = (fb->sample_count > 1u);
        cfg.flags_0.evaluate_per_sample = sh->sample_shading;
        cfg.flags_0.clean_fragment_write = true;
        cfg.fragment_resources = res_gpu | (uint64_t)NM_SRT_TABLE_ALIGN;
        cfg.fragment_shader = spd_gpu;
        cfg.fragment_fau.pointer = fau_gpu;
        cfg.fragment_fau.count = (uint32_t)(sizeof(NmFbPreloadSysvals) / 8u);
        cfg.thread_storage = tsd_gpu;
        cfg.flags_2.write_mask = rt_written;
        cfg.flags_2.read_mask = 0u;
        cfg.flags_2.no_shader_depth_read = true;
        cfg.flags_2.no_shader_stencil_read = true;
    }
    return NM_MALI_CSF_OK;
}

static int32_t pack_rt_blend_desc(uint32_t rt_idx, enum pipe_format pfmt,
                                  const NmMaliCsfBlendState *bs,
                                  bool force_load_dest,
                                  const float *blend_const_rgba,
                                  uint64_t fs_code_gpu_va,
                                  struct mali_blend_packed *out_bd,
                                  bool *out_reads_dest,
                                  bool *out_uses_shader,
                                  bool *out_writes_color) {
    *out_reads_dest = false;
    if (out_uses_shader) *out_uses_shader = false;
    if (out_writes_color) *out_writes_color = false;
    if (pfmt == PIPE_FORMAT_NONE) {
        pan_pack(out_bd, BLEND, cfg) {
            cfg.enable = false;
            cfg.srgb = false;
            cfg.load_destination = false;
            cfg.round_to_fb_precision = false;
            cfg.internal.mode = MALI_BLEND_MODE_OFF;
        }
        return NM_MALI_CSF_OK;
    }

    struct pan_blend_equation eq;
    uint8_t mask = 0xFu;
    build_optimized_blend_eq(pfmt, bs, blend_const_rgba, &eq, &mask);
    if (mask == 0u) {
        pan_pack(out_bd, BLEND, cfg) {
            cfg.enable = false;
            cfg.srgb = false;
            cfg.load_destination = false;
            cfg.round_to_fb_precision = false;
            cfg.internal.mode = MALI_BLEND_MODE_OFF;
        }
        return NM_MALI_CSF_OK;
    }

    if (out_writes_color) *out_writes_color = true;

    const bool reads_dest = pan_blend_reads_dest(eq);
    const bool opaque = pan_blend_is_opaque(eq);
    *out_reads_dest = reads_dest;

    /* Native Mali Valhall v13 Blend Shader path (matches panvk_vX_blend.c bit-for-bit!) */
    if (!opaque && bs && bs->blend_shader_gpu_va != 0u) {
        if ((bs->blend_shader_gpu_va & 15u) != 0u) {
            return csf_fail(NM_MALI_CSF_ERR_UNALIGNED, "blend_shader_unaligned");
        }
        if (fs_code_gpu_va != 0u &&
            (bs->blend_shader_gpu_va >> 32) != (fs_code_gpu_va >> 32)) {
            return csf_fail(NM_MALI_CSF_ERR_UNSUPPORTED, "blend_shader_hi32_mismatch");
        }
        pan_pack(out_bd, BLEND, cfg) {
            cfg.enable = true;
            cfg.srgb = util_format_is_srgb(pfmt);
            cfg.load_destination = reads_dest || force_load_dest;
            cfg.round_to_fb_precision = true;
            cfg.blend_constant = 0u;
            cfg.internal.mode = MALI_BLEND_MODE_SHADER;
            cfg.internal.shader.pc = (uint32_t)bs->blend_shader_gpu_va;
        }
        if (out_uses_shader) *out_uses_shader = true;
        return NM_MALI_CSF_OK;
    }

    if (!opaque && (!GENX(pan_format_supports_hw_blend)(pfmt) ||
                    !pan_blend_can_fixed_function(PAN_ARCH, eq, pan_blend_supports_2src(PAN_ARCH)))) {
        return csf_fail(NM_MALI_CSF_ERR_UNSUPPORTED, "blend_needs_shader");
    }

    static const float kZeroConst[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const float *eff_const = blend_const_rgba ? blend_const_rgba : kZeroConst;
    uint16_t hw_const = 0u;
    unsigned cmask = pan_blend_constant_mask(eq);
    if (!opaque && cmask != 0u) {
        if (!pan_blend_is_homogenous_constant(cmask, eff_const)) {
            return csf_fail(NM_MALI_CSF_ERR_UNSUPPORTED, "blend_nonhomog_const");
        }
        if (!eq.is_float) {
            float cval = pan_blend_get_constant(cmask, eff_const);
            if (cval < 0.0f) cval = 0.0f;
            if (cval > 1.0f) cval = 1.0f;
            hw_const = pan_pack_blend_constant(pfmt, cval);
        }
    }

    pan_pack(out_bd, BLEND, cfg) {
        cfg.enable = true;
        cfg.srgb = util_format_is_srgb(pfmt);
        cfg.load_destination = reads_dest || force_load_dest;
        cfg.round_to_fb_precision = true;
        cfg.blend_constant = hw_const;
        cfg.internal.mode = opaque ? MALI_BLEND_MODE_OPAQUE : MALI_BLEND_MODE_FIXED_FUNCTION;
        pan_blend_to_fixed_function_equation(eq, &cfg.equation);
        cfg.internal.fixed_function.num_comps = 4u;
        cfg.internal.fixed_function.rt = rt_idx;
        cfg.internal.fixed_function.conversion.memory_format =
            GENX(pan_dithered_format_from_pipe_format)(pfmt, false);
        if (cfg.internal.mode == MALI_BLEND_MODE_FIXED_FUNCTION &&
            (cfg.internal.fixed_function.conversion.memory_format & 0xffu) ==
                MALI_RGB_COMPONENT_ORDER_RGB1) {
            cfg.internal.fixed_function.conversion.memory_format &= ~0xffu;
            cfg.internal.fixed_function.conversion.memory_format |=
                MALI_RGB_COMPONENT_ORDER_RGBA;
        }
    }
    return NM_MALI_CSF_OK;
}

static int32_t emit_depth_stencil_desc(NmMaliGpuArena *arena,
                                       const NmMaliCsfDepthStencilState *ds,
                                       bool has_depth_plane,
                                       bool has_stencil_plane,
                                       bool depth_clamp_enable,
                                       bool fs_writes_depth,
                                       bool fs_writes_stencil,
                                       uint64_t *out_zsd_gpu) {
    enum mali_func z_func = MALI_FUNC_ALWAYS;
    enum mali_func sf_cmp = MALI_FUNC_ALWAYS, sb_cmp = MALI_FUNC_ALWAYS;
    enum mali_stencil_op sf_fail = MALI_STENCIL_OP_KEEP, sf_zfail = MALI_STENCIL_OP_KEEP, sf_zpass = MALI_STENCIL_OP_KEEP;
    enum mali_stencil_op sb_fail = MALI_STENCIL_OP_KEEP, sb_zfail = MALI_STENCIL_OP_KEEP, sb_zpass = MALI_STENCIL_OP_KEEP;

    if (ds->depth_test_enable && !nm_cmp_to_mali(ds->depth_compare, &z_func)) {
        return NM_MALI_CSF_ERR_INVALID_ARG;
    }
    if (ds->stencil_test_enable) {
        if (!nm_cmp_to_mali(ds->front_compare, &sf_cmp) ||
            !nm_cmp_to_mali(ds->back_compare, &sb_cmp) ||
            !nm_stencil_op_to_mali(ds->front_fail, &sf_fail) ||
            !nm_stencil_op_to_mali(ds->front_zfail, &sf_zfail) ||
            !nm_stencil_op_to_mali(ds->front_zpass, &sf_zpass) ||
            !nm_stencil_op_to_mali(ds->back_fail, &sb_fail) ||
            !nm_stencil_op_to_mali(ds->back_zfail, &sb_zfail) ||
            !nm_stencil_op_to_mali(ds->back_zpass, &sb_zpass)) {
            return NM_MALI_CSF_ERR_INVALID_ARG;
        }
    }

    void *zsd_cpu = NULL;
    uint64_t zsd_gpu = 0u;
    int32_t rc = nm_mali_arena_alloc(arena, pan_size(DEPTH_STENCIL), pan_alignment(DEPTH_STENCIL),
                                     &zsd_cpu, &zsd_gpu);
    if (rc != NM_MALI_CSF_OK) return rc;

    pan_cast_and_pack(zsd_cpu, DEPTH_STENCIL, cfg) {
        cfg.depth_function = z_func;
        cfg.depth_write_enable = ds->depth_write_enable && has_depth_plane;
        cfg.depth_source = fs_writes_depth ? MALI_DEPTH_SOURCE_SHADER : MALI_DEPTH_SOURCE_FIXED_FUNCTION;
        cfg.stencil_from_shader = fs_writes_stencil;
        cfg.depth_cull_enable = !depth_clamp_enable;
        if (depth_clamp_enable) {
            cfg.depth_clamp_mode = MALI_DEPTH_CLAMP_MODE_BOUNDS;
        }
        cfg.depth_bias_enable = ds->depth_bias_enable;
        if (ds->depth_bias_enable) {
            cfg.depth_units = ds->depth_bias_units;
            cfg.depth_factor = ds->depth_bias_slope_scale;
            cfg.depth_bias_clamp = ds->depth_bias_clamp;
        }
        cfg.stencil_test_enable = ds->stencil_test_enable && has_stencil_plane;
        if (cfg.stencil_test_enable) {
            cfg.front_compare_function = sf_cmp;
            cfg.front_stencil_fail = sf_fail;
            cfg.front_depth_fail = sf_zfail;
            cfg.front_depth_pass = sf_zpass;
            cfg.back_compare_function = sb_cmp;
            cfg.back_stencil_fail = sb_fail;
            cfg.back_depth_fail = sb_zfail;
            cfg.back_depth_pass = sb_zpass;
            cfg.front_value_mask = ds->read_mask;
            cfg.back_value_mask = ds->has_separate_back_masks ? ds->back_read_mask : ds->read_mask;
            cfg.front_write_mask = ds->write_mask;
            cfg.back_write_mask = ds->has_separate_back_masks ? ds->back_write_mask : ds->write_mask;
            cfg.front_reference_value = ds->front_ref;
            cfg.back_reference_value = ds->back_ref;
        }
    }
    *out_zsd_gpu = zsd_gpu;
    return NM_MALI_CSF_OK;
}

static int32_t emit_blend_array_desc(NmMaliGpuArena *arena,
                                     uint32_t rt_count,
                                     const enum pipe_format *rt_pfmts,
                                     const NmMaliCsfBlendState *const *rt_blends,
                                     uint32_t fb_fetch_mask,
                                     const float *blend_const_rgba,
                                     uint64_t fs_code_gpu_va,
                                     uint64_t *out_bd_gpu,
                                     uint32_t *out_blend_read_mask,
                                     uint32_t *out_active_rt_mask,
                                     uint32_t *out_write_rt_mask,
                                     bool *out_uses_blend_shader) {
    void *bd_cpu = NULL;
    uint64_t bd_gpu = 0u;
    int32_t rc = nm_mali_arena_alloc(arena, (uint64_t)rt_count * pan_size(BLEND), pan_alignment(BLEND),
                                     &bd_cpu, &bd_gpu);
    if (rc != NM_MALI_CSF_OK) return rc;

    struct mali_blend_packed *bd_arr = (struct mali_blend_packed *)bd_cpu;
    uint32_t read_mask = 0u, active_mask = 0u, write_mask = 0u;
    bool any_shader = false;
    for (uint32_t rti = 0; rti < rt_count; ++rti) {
        bool reads_dest = false;
        bool uses_shader = false;
        bool writes_color = false;
        bool force_ld = ((fb_fetch_mask & (1u << rti)) != 0u);
        rc = pack_rt_blend_desc(rti, rt_pfmts[rti], rt_blends[rti], force_ld, blend_const_rgba,
                                fs_code_gpu_va, &bd_arr[rti], &reads_dest, &uses_shader, &writes_color);
        if (rc != NM_MALI_CSF_OK) return rc;
        if (rt_pfmts[rti] != PIPE_FORMAT_NONE) {
            active_mask |= (1u << rti);
            if (writes_color) write_mask |= (1u << rti);
            if (reads_dest || force_ld) read_mask |= (1u << rti);
            if (uses_shader) any_shader = true;
        }
    }
    *out_bd_gpu = bd_gpu;
    *out_blend_read_mask = read_mask;
    *out_active_rt_mask = active_mask;
    if (out_write_rt_mask) *out_write_rt_mask = write_mask;
    if (out_uses_blend_shader) *out_uses_blend_shader = any_shader;
    return NM_MALI_CSF_OK;
}

/* ==================== Wave 2.3 SnapOpt §4.2: Mali v13 Descriptor Pre-Baking ==================== */

static bool blend_factor_uses_const_color(uint32_t bf) {
    return bf == NM_MALI_CSF_BF_BLEND_COLOR ||
           bf == NM_MALI_CSF_BF_ONE_MINUS_BLEND_COLOR ||
           bf == NM_MALI_CSF_BF_BLEND_ALPHA ||
           bf == NM_MALI_CSF_BF_ONE_MINUS_BLEND_ALPHA;
}

static bool blend_state_uses_const_color(const NmMaliCsfBlendState *bs) {
    if (!bs || !bs->blend_enable) return false;
    return blend_factor_uses_const_color(bs->rgb_src_factor) ||
           blend_factor_uses_const_color(bs->rgb_dst_factor) ||
           blend_factor_uses_const_color(bs->alpha_src_factor) ||
           blend_factor_uses_const_color(bs->alpha_dst_factor);
}

int32_t nm_mali_csf_bake_shader_program(const NmMaliCsfShaderDesc *s,
                                        NmMaliCsfBakedShaderProgram *out) {
    if (!s || !out || s->code_gpu_va == 0u || (s->code_gpu_va & 63ULL) != 0ULL) {
        return NM_MALI_CSF_ERR_INVALID_ARG;
    }
    if (s->fau_word_count > 128u) {
        return NM_MALI_CSF_ERR_UNSUPPORTED;
    }
    memset(out, 0, sizeof(*out));
    out->stage = s->stage;
    out->code_gpu_va = s->code_gpu_va;

    const enum mali_shader_stage mstage = nm_stage_to_mali(s->stage);
    const uint32_t reg_alloc = pan_register_allocation(s->work_reg_count);
    const uint32_t preload_hi = (uint32_t)(s->preload_mask >> 48u);
    const enum mali_flush_to_zero_mode ftz = shader_ftz_mode(s);

    const uint64_t non_pts_addr = (s->stage == NM_MALI_CSF_STAGE_VERTEX)
        ? (s->code_gpu_va + s->vs_no_psiz_offset)
        : s->code_gpu_va;
    pan_cast_and_pack(out->spd_words, SHADER_PROGRAM, cfg) {
        cfg.stage = mstage;
        if (mstage == MALI_SHADER_STAGE_FRAGMENT) {
            cfg.fragment_coverage_bitmask_type = MALI_COVERAGE_BITMASK_TYPE_GL;
            cfg.requires_helper_threads = s->contains_barrier;
        }
        cfg.register_allocation = reg_alloc;
        cfg.binary = non_pts_addr;
        cfg.preload.r48_r63 = preload_hi;
        cfg.flush_to_zero_mode = ftz;
    }

    if (s->stage == NM_MALI_CSF_STAGE_VERTEX) {
        pan_cast_and_pack(out->spd_points_words, SHADER_PROGRAM, cfg) {
            cfg.stage = mstage;
            cfg.register_allocation = reg_alloc;
            cfg.binary = s->code_gpu_va;
            cfg.preload.r48_r63 = preload_hi;
            cfg.flush_to_zero_mode = ftz;
        }
        out->has_points_variant = true;
    }

    out->fau_word_count = s->fau_word_count;
    out->fau_slots64 = s->fau_word_count ? DIV_ROUND_UP(s->fau_word_count, 2u) : 0u;
    out->driver_fau_words = s->driver_fau_words;
    out->fau_imm_min_word = UINT32_MAX;
    for (uint32_t i = 0u; i < s->fau_imm_count; ++i) {
        const uint32_t idx = s->fau_imms[i].word_index;
        if (idx >= s->fau_word_count) {
            memset(out, 0, sizeof(*out));
            return NM_MALI_CSF_ERR_INVALID_ARG;
        }
        out->fau_template_words[idx] = s->fau_imms[i].value;
        if (idx < out->fau_imm_min_word) out->fau_imm_min_word = idx;
    }
    out->fau_pure_const = (s->fau_word_count > 0u && s->driver_fau_words == 0u);
    out->valid = true;
    return NM_MALI_CSF_OK;
}

int32_t nm_mali_csf_bake_depth_stencil(const NmMaliCsfDepthStencilState *ds,
                                       NmMaliCsfBakedDepthStencil *out) {
    if (!ds || !out) return NM_MALI_CSF_ERR_INVALID_ARG;
    enum mali_func z_func = MALI_FUNC_ALWAYS;
    enum mali_func sf_cmp = MALI_FUNC_ALWAYS, sb_cmp = MALI_FUNC_ALWAYS;
    enum mali_stencil_op sf_fail = MALI_STENCIL_OP_KEEP, sf_zfail = MALI_STENCIL_OP_KEEP, sf_zpass = MALI_STENCIL_OP_KEEP;
    enum mali_stencil_op sb_fail = MALI_STENCIL_OP_KEEP, sb_zfail = MALI_STENCIL_OP_KEEP, sb_zpass = MALI_STENCIL_OP_KEEP;

    if (ds->depth_test_enable && !nm_cmp_to_mali(ds->depth_compare, &z_func)) {
        return NM_MALI_CSF_ERR_INVALID_ARG;
    }
    if (ds->stencil_test_enable) {
        if (!nm_cmp_to_mali(ds->front_compare, &sf_cmp) ||
            !nm_cmp_to_mali(ds->back_compare, &sb_cmp) ||
            !nm_stencil_op_to_mali(ds->front_fail, &sf_fail) ||
            !nm_stencil_op_to_mali(ds->front_zfail, &sf_zfail) ||
            !nm_stencil_op_to_mali(ds->front_zpass, &sf_zpass) ||
            !nm_stencil_op_to_mali(ds->back_fail, &sb_fail) ||
            !nm_stencil_op_to_mali(ds->back_zfail, &sb_zfail) ||
            !nm_stencil_op_to_mali(ds->back_zpass, &sb_zpass)) {
            return NM_MALI_CSF_ERR_INVALID_ARG;
        }
    }

    memset(out, 0, sizeof(*out));
    out->depth_test_enable = ds->depth_test_enable;
    out->depth_write_enable = ds->depth_write_enable;
    out->stencil_test_enable = ds->stencil_test_enable;

    pan_cast_and_pack(out->words_no_stencil, DEPTH_STENCIL, cfg) {
        cfg.depth_function = z_func;
        cfg.depth_write_enable = false;
        cfg.depth_source = MALI_DEPTH_SOURCE_FIXED_FUNCTION;
        cfg.stencil_from_shader = false;
        cfg.depth_cull_enable = true;
        cfg.depth_clamp_mode = MALI_DEPTH_CLAMP_MODE_0_1;
        cfg.depth_bias_enable = false;
        cfg.stencil_test_enable = false;
    }

    if (ds->stencil_test_enable) {
        pan_cast_and_pack(out->words_with_stencil, DEPTH_STENCIL, cfg) {
            cfg.depth_function = z_func;
            cfg.depth_write_enable = false;
            cfg.depth_source = MALI_DEPTH_SOURCE_FIXED_FUNCTION;
            cfg.stencil_from_shader = false;
            cfg.depth_cull_enable = true;
            cfg.depth_clamp_mode = MALI_DEPTH_CLAMP_MODE_0_1;
            cfg.depth_bias_enable = false;
            cfg.stencil_test_enable = true;
            cfg.front_compare_function = sf_cmp;
            cfg.front_stencil_fail = sf_fail;
            cfg.front_depth_fail = sf_zfail;
            cfg.front_depth_pass = sf_zpass;
            cfg.back_compare_function = sb_cmp;
            cfg.back_stencil_fail = sb_fail;
            cfg.back_depth_fail = sb_zfail;
            cfg.back_depth_pass = sb_zpass;
            cfg.front_value_mask = ds->read_mask;
            cfg.back_value_mask = ds->has_separate_back_masks ? ds->back_read_mask : ds->read_mask;
            cfg.front_write_mask = ds->write_mask;
            cfg.back_write_mask = ds->has_separate_back_masks ? ds->back_write_mask : ds->write_mask;
            cfg.front_reference_value = 0u;
            cfg.back_reference_value = 0u;
        }
    } else {
        memcpy(out->words_with_stencil, out->words_no_stencil, sizeof(out->words_with_stencil));
    }

    out->valid = true;
    return NM_MALI_CSF_OK;
}

void nm_mali_csf_patch_depth_stencil_words(const NmMaliCsfBakedDepthStencil *baked,
                                           const NmMaliCsfDepthStencilState *dyn_ds,
                                           bool has_depth_plane,
                                           bool has_stencil_plane,
                                           bool depth_clamp_enable,
                                           bool fs_writes_depth,
                                           bool fs_writes_stencil,
                                           uint32_t out_words[8]) {
    const bool stencil_on = has_stencil_plane && baked->stencil_test_enable;
    const uint32_t *src = stencil_on ? baked->words_with_stencil : baked->words_no_stencil;
    memcpy(out_words, src, 8u * sizeof(uint32_t));

    if (fs_writes_stencil) {
        out_words[0] |= util_bitpack_uint(1u, 30, 30);
    }
    if (stencil_on && dyn_ds) {
        out_words[2] = util_bitpack_uint(dyn_ds->front_ref, 0, 7) |
                       util_bitpack_uint(dyn_ds->back_ref, 8, 15);
    }
    const bool db_on = (dyn_ds != NULL && dyn_ds->depth_bias_enable);
    /* Preserve depth_function (bits 29..31); patch dynamic bits 22..28 bit-identically to pan_pack. */
    out_words[4] = (out_words[4] & 0xE0000000u) |
                   util_bitpack_uint(!depth_clamp_enable, 22, 22) |
                   util_bitpack_uint(depth_clamp_enable ? MALI_DEPTH_CLAMP_MODE_BOUNDS : MALI_DEPTH_CLAMP_MODE_0_1, 23, 24) |
                   util_bitpack_uint(fs_writes_depth ? MALI_DEPTH_SOURCE_SHADER : MALI_DEPTH_SOURCE_FIXED_FUNCTION, 25, 26) |
                   util_bitpack_uint((baked->depth_write_enable && has_depth_plane) ? 1u : 0u, 27, 27) |
                   util_bitpack_uint(db_on ? 1u : 0u, 28, 28);
    if (db_on) {
        out_words[5] = f32_to_u32(dyn_ds->depth_bias_units);
        out_words[6] = f32_to_u32(dyn_ds->depth_bias_slope_scale);
        out_words[7] = f32_to_u32(dyn_ds->depth_bias_clamp);
    }
}

static int32_t emit_depth_stencil_desc_baked(NmMaliGpuArena *arena,
                                             const NmMaliCsfBakedDepthStencil *baked,
                                             const NmMaliCsfDepthStencilState *dyn_ds,
                                             bool has_depth_plane,
                                             bool has_stencil_plane,
                                             bool depth_clamp_enable,
                                             bool fs_writes_depth,
                                             bool fs_writes_stencil,
                                             uint64_t *out_zsd_gpu) {
    void *zsd_cpu = NULL;
    uint64_t zsd_gpu = 0u;
    int32_t rc = nm_mali_arena_alloc(arena, pan_size(DEPTH_STENCIL), pan_alignment(DEPTH_STENCIL),
                                     &zsd_cpu, &zsd_gpu);
    if (rc != NM_MALI_CSF_OK) return rc;
    nm_mali_csf_patch_depth_stencil_words(baked, dyn_ds, has_depth_plane, has_stencil_plane,
                                          depth_clamp_enable, fs_writes_depth, fs_writes_stencil,
                                          (uint32_t *)zsd_cpu);
    *out_zsd_gpu = zsd_gpu;
    return NM_MALI_CSF_OK;
}

static int32_t emit_fau_buffer_baked(NmMaliGpuArena *arena,
                                     const NmMaliCsfShaderDesc *s,
                                     const NmMaliCsfBakedShaderProgram *baked,
                                     const uint32_t *driver_words,
                                     uint32_t driver_word_count,
                                     uint64_t *out_fau_tagged_gpu,
                                     bool *out_used_baked) {
    if (out_used_baked) *out_used_baked = false;
    if (!baked || !baked->valid || baked->code_gpu_va != s->code_gpu_va ||
        baked->fau_word_count != s->fau_word_count) {
        return emit_fau_buffer(arena, s, driver_words, driver_word_count, out_fau_tagged_gpu);
    }
    if (baked->fau_word_count == 0u) {
        *out_fau_tagged_gpu = 0u;
        if (out_used_baked) *out_used_baked = true;
        return NM_MALI_CSF_OK;
    }
    if (baked->fau_pure_const && baked->persistent_fau_gpu_va != 0u) {
        *out_fau_tagged_gpu = baked->persistent_fau_gpu_va | ((uint64_t)baked->fau_slots64 << 56u);
        if (out_used_baked) *out_used_baked = true;
        return NM_MALI_CSF_OK;
    }
    void *fau_cpu = NULL;
    uint64_t fau_gpu = 0u;
    int32_t rc = nm_mali_arena_alloc(arena, (uint64_t)baked->fau_slots64 * 8u, 64u, &fau_cpu, &fau_gpu);
    if (rc != NM_MALI_CSF_OK) return rc;

    uint32_t *words = (uint32_t *)fau_cpu;
    memcpy(words, baked->fau_template_words, (size_t)baked->fau_slots64 * 8u);
    const uint32_t copy_n = MIN2(driver_word_count, baked->fau_word_count);
    if (driver_words && copy_n > 0u) {
        memcpy(words, driver_words, (size_t)copy_n * sizeof(uint32_t));
        if (baked->fau_imm_min_word < copy_n) {
            for (uint32_t i = 0u; i < s->fau_imm_count; ++i) {
                const uint32_t idx = s->fau_imms[i].word_index;
                if (idx < copy_n) words[idx] = s->fau_imms[i].value;
            }
        }
    }
    *out_fau_tagged_gpu = fau_gpu | ((uint64_t)baked->fau_slots64 << 56u);
    if (out_used_baked) *out_used_baked = true;
    return NM_MALI_CSF_OK;
}

int32_t nm_mali_csf_bake_render_pipeline(const NmMaliCsfShaderDesc *vs,
                                         const NmMaliCsfShaderDesc *fs,
                                         uint32_t color_count,
                                         const uint32_t *color_formats,
                                         const NmMaliCsfBlendState *color_blends,
                                         bool alpha_to_coverage,
                                         NmMaliCsfBakedRenderPipeline *out) {
    if (!vs || !fs || !out ||
        vs->stage != NM_MALI_CSF_STAGE_VERTEX ||
        fs->stage != NM_MALI_CSF_STAGE_FRAGMENT) {
        return NM_MALI_CSF_ERR_INVALID_ARG;
    }
    memset(out, 0, sizeof(*out));
    int32_t rc = nm_mali_csf_bake_shader_program(vs, &out->vs);
    if (rc != NM_MALI_CSF_OK) return rc;
    rc = nm_mali_csf_bake_shader_program(fs, &out->fs);
    if (rc != NM_MALI_CSF_OK) return rc;

    out->alpha_to_coverage = alpha_to_coverage;
    out->shader_writes_zs = fs->fs_writes_depth || fs->fs_writes_stencil;
    out->shader_modifies_coverage = fs->fs_writes_coverage || fs->fs_can_discard || alpha_to_coverage;
    out->late_pixel_kill = out->shader_writes_zs || fs->writes_global;
    out->fs_out_mask_base = fs->fs_rt_written_mask;

    struct mali_primitive_flags_packed pf_non_pts, pf_pts;
    pan_pack(&pf_non_pts, PRIMITIVE_FLAGS, cfg) {
        cfg.draw_mode = MALI_DRAW_MODE_NONE;
        cfg.primitive_index_enable = fs->fs_reads_primitive_id;
        cfg.primitive_index_override = false;
        cfg.layer_index_enable = false;
        cfg.position_fifo_format = vs->vs_needs_extended_fifo
            ? MALI_FIFO_FORMAT_EXTENDED : MALI_FIFO_FORMAT_BASIC;
        cfg.low_depth_cull = false;
        cfg.high_depth_cull = false;
        cfg.secondary_shader = vs->vs_secondary_enable;
        cfg.primitive_restart = false;
        cfg.view_mask = 0u;
    }
    pan_pack(&pf_pts, PRIMITIVE_FLAGS, cfg) {
        cfg.draw_mode = MALI_DRAW_MODE_NONE;
        cfg.primitive_index_enable = fs->fs_reads_primitive_id;
        cfg.primitive_index_override = false;
        cfg.layer_index_enable = false;
        cfg.position_fifo_format = (vs->vs_needs_extended_fifo || vs->vs_writes_point_size)
            ? MALI_FIFO_FORMAT_EXTENDED : MALI_FIFO_FORMAT_BASIC;
        cfg.low_depth_cull = false;
        cfg.high_depth_cull = false;
        cfg.secondary_shader = vs->vs_secondary_enable;
        cfg.primitive_restart = false;
        cfg.view_mask = 0u;
    }
    out->base_tiler_flags_non_points = pf_non_pts.opaque[0];
    out->base_tiler_flags_points = pf_pts.opaque[0];

    /* Pre-bake static MALI_BLEND array whenever none of the RTs depend on dynamic blend_const_rgba */
    uint32_t bd_count = (color_count > NM_MALI_CSF_MAX_RTS) ? NM_MALI_CSF_MAX_RTS : color_count;
    uint32_t ref_mask = (fs->fs_rt_written_mask | fs->fs_fb_fetch_mask) & ((1u << NM_MALI_CSF_MAX_RTS) - 1u);
    if (ref_mask != 0u) {
        uint32_t top = 32u - (uint32_t)__builtin_clz(ref_mask);
        if (top > bd_count) bd_count = top;
    }
    if (bd_count > NM_MALI_CSF_MAX_RTS) bd_count = NM_MALI_CSF_MAX_RTS;

    if (bd_count > 0u && color_formats != NULL) {
        bool can_bake_blend = true;
        uint32_t read_mask = 0u, active_mask = 0u, write_mask = 0u;
        bool any_shader = false;
        for (uint32_t rti = 0u; rti < bd_count; ++rti) {
            const uint32_t cfmt = (rti < color_count) ? color_formats[rti] : NM_MALI_CSF_FMT_NONE;
            const enum pipe_format pfmt = (cfmt != NM_MALI_CSF_FMT_NONE)
                ? (enum pipe_format)nm_mali_csf_format_to_pipe_u32(cfmt) : PIPE_FORMAT_NONE;
            const NmMaliCsfBlendState *bs = (color_blends != NULL && rti < color_count) ? &color_blends[rti] : NULL;
            if (blend_state_uses_const_color(bs)) {
                can_bake_blend = false;
                break;
            }
            bool reads_dest = false, uses_shader = false, writes_color = false;
            const bool force_ld = ((fs->fs_fb_fetch_mask & (1u << rti)) != 0u);
            struct mali_blend_packed packed_b;
            if (pack_rt_blend_desc(rti, pfmt, bs, force_ld, NULL, fs->code_gpu_va,
                                   &packed_b, &reads_dest, &uses_shader, &writes_color) != NM_MALI_CSF_OK) {
                can_bake_blend = false;
                break;
            }
            memcpy(out->baked_blend_words[rti], &packed_b, sizeof(out->baked_blend_words[rti]));
            out->baked_blend_rt_formats[rti] = (uint32_t)pfmt;
            if (pfmt != PIPE_FORMAT_NONE) {
                active_mask |= (1u << rti);
                if (writes_color) write_mask |= (1u << rti);
                if (reads_dest || force_ld) read_mask |= (1u << rti);
                if (uses_shader) any_shader = true;
            }
        }
        if (can_bake_blend) {
            out->baked_blend_valid = true;
            out->baked_blend_rt_count = bd_count;
            out->baked_blend_read_mask = read_mask;
            out->baked_active_rt_mask = active_mask;
            out->baked_write_rt_mask = write_mask;
            out->baked_blend_uses_shader = any_shader;
        }
    }

    out->valid = true;
    return NM_MALI_CSF_OK;
}

/* ==================== Wave 2.3 SnapOpt §4.3 P1: XR10 Format Validation Helpers ==================== */

bool nm_mali_csf_query_xr10_format_info(uint32_t mtl_pixel_format, NmMaliCsfXr10FormatInfo *out) {
    if (!out) return false;
    memset(out, 0, sizeof(*out));
    out->mtl_pixel_format = mtl_pixel_format;
    out->bits_per_channel = 10u;
    out->mali_v13_native_hw_support = false; /* Mali G925 lacks biased XR10 [-0.753, 1.251] HW transfer */
    out->xr10_bias = 384;
    out->xr10_scale = 510;
    switch (mtl_pixel_format) {
    case 552u: /* MTLPixelFormatBGRA10_XR */
        out->name = "BGRA10_XR";
        out->bytes_per_pixel = 8u;
        out->is_srgb = false;
        out->has_alpha = true;
        out->storage_compat_csf_fmt = NM_MALI_CSF_FMT_RGBA16_UNORM;
        return true;
    case 553u: /* MTLPixelFormatBGRA10_XR_sRGB */
        out->name = "BGRA10_XR_sRGB";
        out->bytes_per_pixel = 8u;
        out->is_srgb = true;
        out->has_alpha = true;
        out->storage_compat_csf_fmt = NM_MALI_CSF_FMT_RGBA16_UNORM;
        return true;
    case 554u: /* MTLPixelFormatBGR10_XR */
        out->name = "BGR10_XR";
        out->bytes_per_pixel = 4u;
        out->is_srgb = false;
        out->has_alpha = false;
        out->storage_compat_csf_fmt = NM_MALI_CSF_FMT_BGR10A2_UNORM;
        return true;
    case 555u: /* MTLPixelFormatBGR10_XR_sRGB */
        out->name = "BGR10_XR_sRGB";
        out->bytes_per_pixel = 4u;
        out->is_srgb = true;
        out->has_alpha = false;
        out->storage_compat_csf_fmt = NM_MALI_CSF_FMT_BGR10A2_UNORM;
        return true;
    default:
        return false;
    }
}

static uint32_t xr10_encode_chan(float v) {
    const float scaled = v * 510.0f + 384.0f;
    if (scaled <= 0.0f) return 0u;
    if (scaled >= 1023.0f) return 1023u;
    return (uint32_t)(scaled + 0.5f);
}

static float xr10_decode_chan(uint32_t q) {
    return ((float)((int32_t)(q & 0x3FFu) - 384)) / 510.0f;
}

uint32_t nm_mali_csf_pack_bgr10_xr(float r, float g, float b) {
    const uint32_t qb = xr10_encode_chan(b);
    const uint32_t qg = xr10_encode_chan(g);
    const uint32_t qr = xr10_encode_chan(r);
    return (qb & 0x3FFu) | ((qg & 0x3FFu) << 10u) | ((qr & 0x3FFu) << 20u);
}

void nm_mali_csf_unpack_bgr10_xr(uint32_t packed, float *out_r, float *out_g, float *out_b) {
    if (out_b) *out_b = xr10_decode_chan(packed & 0x3FFu);
    if (out_g) *out_g = xr10_decode_chan((packed >> 10u) & 0x3FFu);
    if (out_r) *out_r = xr10_decode_chan((packed >> 20u) & 0x3FFu);
}

uint64_t nm_mali_csf_pack_bgra10_xr(float r, float g, float b, float a) {
    const uint64_t lb = (uint64_t)(xr10_encode_chan(b) << 6u);
    const uint64_t lg = (uint64_t)(xr10_encode_chan(g) << 6u);
    const uint64_t lr = (uint64_t)(xr10_encode_chan(r) << 6u);
    const uint64_t la = (uint64_t)(xr10_encode_chan(a) << 6u);
    return lb | (lg << 16u) | (lr << 32u) | (la << 48u);
}

void nm_mali_csf_unpack_bgra10_xr(uint64_t packed, float *out_r, float *out_g, float *out_b, float *out_a) {
    if (out_b) *out_b = xr10_decode_chan((uint32_t)((packed >> 6u) & 0x3FFu));
    if (out_g) *out_g = xr10_decode_chan((uint32_t)((packed >> 22u) & 0x3FFu));
    if (out_r) *out_r = xr10_decode_chan((uint32_t)((packed >> 38u) & 0x3FFu));
    if (out_a) *out_a = xr10_decode_chan((uint32_t)((packed >> 54u) & 0x3FFu));
}

typedef struct NmDrawDescCache {
    bool valid;
    const NmMaliCsfShaderDesc *vs;
    bool vs_is_points;
    uint64_t vs_spd_gpu;
    uint32_t vs_tls_bytes;
    uint64_t vs_tls_va;
    uint64_t vs_tsd_gpu;

    const NmMaliCsfShaderDesc *fs;
    uint64_t fs_spd_gpu;
    uint32_t fs_tls_bytes;
    uint64_t fs_tls_va;
    uint64_t fs_tsd_gpu;

    NmMaliCsfDepthStencilState zsd_key;
    bool zsd_depth_clamp;
    bool zsd_fs_writes_depth;
    bool zsd_fs_writes_stencil;
    uint64_t zsd_gpu;

    uint32_t blend_rt_count;
    uint32_t blend_fb_fetch_mask;
    bool blend_has_const;
    uint32_t blend_const_bits[4];
    NmMaliCsfBlendState blend_key[NM_MALI_CSF_MAX_RTS];
    uint64_t blend_gpu;
    uint32_t blend_read_mask;
    uint32_t active_rt_mask;
    uint32_t write_rt_mask;
    bool blend_uses_shader;

    uint64_t vp_words[2];
    uint64_t scissor_u64;
    uint64_t oq_va;
    uint32_t vary_size;
    uint32_t dcd0;
    uint32_t dcd1;
    uint32_t dcd2;
    uint32_t tiler_flags;
    uint32_t tiler_flags2;

    /* Wave 2.3 SnapOpt §4.1: SRT, FAU, VP/Scissor & Draw-Arg register persistence cache */
    bool has_vs_srt;
    const NmMaliCsfShaderDesc *vs_for_srt;
    uint64_t vs_srt_gpu;
    uint64_t vs_bindless_tex_va;
    uint64_t vs_bindless_smp_va;

    bool has_fs_srt;
    const NmMaliCsfShaderDesc *fs_for_srt;
    uint64_t fs_srt_gpu;
    uint64_t fs_bindless_tex_va;
    uint64_t fs_bindless_smp_va;

    bool has_vs_fau;
    const NmMaliCsfShaderDesc *vs_for_fau;
    uint64_t vs_fau_gpu;
    uint32_t vs_fau_driver_n;
    uint32_t vs_fau_driver_words[16];

    bool has_fs_fau;
    const NmMaliCsfShaderDesc *fs_for_fau;
    uint64_t fs_fau_gpu;
    uint32_t fs_fau_driver_n;
    uint32_t fs_fau_driver_words[24];

    bool vp_disable_xform;
    enum mali_index_type last_idx_type;
    bool has_ib;
    uint64_t last_ib_va;
    uint32_t last_ib_size;
    uint32_t last_index_count;
    uint32_t last_instance_count;
    uint32_t last_index_offset;
    uint32_t last_first_vertex;
    uint32_t last_base_instance;

    uint32_t dedup_hits;
    uint32_t srt_dedup_hits;
    uint32_t fau_dedup_hits;
    uint32_t baked_desc_hits;
} NmDrawDescCache;

static bool ds_state_equal(const NmMaliCsfDepthStencilState *a, const NmMaliCsfDepthStencilState *b) {
    return a->depth_test_enable == b->depth_test_enable &&
           a->depth_write_enable == b->depth_write_enable &&
           a->depth_compare == b->depth_compare &&
           a->stencil_test_enable == b->stencil_test_enable &&
           a->front_compare == b->front_compare &&
           a->front_fail == b->front_fail &&
           a->front_zfail == b->front_zfail &&
           a->front_zpass == b->front_zpass &&
           a->back_compare == b->back_compare &&
           a->back_fail == b->back_fail &&
           a->back_zfail == b->back_zfail &&
           a->back_zpass == b->back_zpass &&
           a->read_mask == b->read_mask &&
           a->write_mask == b->write_mask &&
           a->front_ref == b->front_ref &&
           a->back_ref == b->back_ref &&
           a->has_separate_back_masks == b->has_separate_back_masks &&
           a->back_read_mask == b->back_read_mask &&
           a->back_write_mask == b->back_write_mask &&
           a->depth_bias_enable == b->depth_bias_enable &&
           f32_to_u32(a->depth_bias_units) == f32_to_u32(b->depth_bias_units) &&
           f32_to_u32(a->depth_bias_slope_scale) == f32_to_u32(b->depth_bias_slope_scale) &&
           f32_to_u32(a->depth_bias_clamp) == f32_to_u32(b->depth_bias_clamp);
}

static bool blend_state_equal(const NmMaliCsfBlendState *a, const NmMaliCsfBlendState *b) {
    if (!a && !b) return true;
    if (!a || !b) return false;
    return a->blend_enable == b->blend_enable &&
           a->color_write_mask == b->color_write_mask &&
           a->color_write_mask_explicit == b->color_write_mask_explicit &&
           a->rgb_op == b->rgb_op &&
           a->rgb_src_factor == b->rgb_src_factor &&
           a->rgb_dst_factor == b->rgb_dst_factor &&
           a->alpha_op == b->alpha_op &&
           a->alpha_src_factor == b->alpha_src_factor &&
           a->alpha_dst_factor == b->alpha_dst_factor &&
           a->blend_shader_gpu_va == b->blend_shader_gpu_va;
}

static bool blend_cache_match(const NmDrawDescCache *cache,
                              uint32_t rt_count,
                              const NmMaliCsfBlendState *const *eff_blends,
                              uint32_t fb_fetch_mask,
                              bool has_const,
                              const float *blend_const_rgba,
                              uint64_t fs_code_gpu_va) {
    if (!cache->valid || cache->blend_rt_count != rt_count ||
        cache->blend_fb_fetch_mask != fb_fetch_mask ||
        cache->blend_has_const != has_const) {
        return false;
    }
    if (cache->blend_uses_shader &&
        (!cache->fs || (cache->fs->code_gpu_va >> 32u) != (fs_code_gpu_va >> 32u))) {
        return false;
    }
    if (has_const) {
        for (int c = 0; c < 4; ++c) {
            if (cache->blend_const_bits[c] != f32_to_u32(blend_const_rgba[c])) return false;
        }
    }
    for (uint32_t i = 0; i < rt_count; ++i) {
        NmMaliCsfBlendState cur;
        memset(&cur, 0, sizeof(cur));
        if (eff_blends[i]) cur = *eff_blends[i];
        if (!blend_state_equal(&cache->blend_key[i], &cur)) return false;
    }
    return true;
}

static int32_t emit_single_idvs_draw(NmMaliGpuArena *arena,
                                     struct cs_builder *vtb,
                                     const NmMaliCsfRenderPass *params,
                                     const NmMaliCsfDrawCall *dc,
                                     uint32_t rt_count,
                                     const enum pipe_format *rt_pfmts,
                                     const NmMaliCsfBlendState *const *pass_rt_blends,
                                     bool has_depth_plane,
                                     bool has_stencil_plane,
                                     bool hsr_active,
                                     uint32_t sample_count,
                                     uint32_t repeat_n,
                                     NmDrawDescCache *cache,
                                     NmMaliCsfRenderPassOut *out_first_meta) {
    const NmMaliCsfShaderDesc *vs = dc->vs;
    const NmMaliCsfShaderDesc *fs = dc->fs;
    if (!vs || !fs || vs->stage != NM_MALI_CSF_STAGE_VERTEX || fs->stage != NM_MALI_CSF_STAGE_FRAGMENT) {
        return NM_MALI_CSF_ERR_INVALID_ARG;
    }
    if (dc->vertex_count == 0u || dc->instance_count == 0u) {
        return NM_MALI_CSF_ERR_INVALID_ARG;
    }

    enum mali_draw_mode draw_mode = nm_prim_to_mali(dc->primitive);
    enum mali_index_type idx_type = MALI_INDEX_TYPE_NONE;
    if (draw_mode == MALI_DRAW_MODE_NONE || !nm_index_type_to_mali(dc->index_type, &idx_type)) {
        return NM_MALI_CSF_ERR_UNSUPPORTED;
    }
    enum mali_occlusion_mode mali_oq_mode = MALI_OCCLUSION_MODE_DISABLED;
    if (!nm_oq_mode_to_mali(dc->occlusion_mode, &mali_oq_mode)) {
        return NM_MALI_CSF_ERR_INVALID_ARG;
    }
    uint64_t eff_oq_va = 0ULL;
    if (mali_oq_mode != MALI_OCCLUSION_MODE_DISABLED) {
        if (dc->occlusion_query_va == 0ULL) {
            return NM_MALI_CSF_ERR_INVALID_ARG;
        }
        if ((dc->occlusion_query_va & 7ULL) != 0ULL) {
            return NM_MALI_CSF_ERR_UNALIGNED;
        }
        eff_oq_va = dc->occlusion_query_va;
    }
    const bool oq_active = (mali_oq_mode != MALI_OCCLUSION_MODE_DISABLED && eff_oq_va != 0ULL);
    if (idx_type != MALI_INDEX_TYPE_NONE) {
        if (dc->index_buffer_gpu_va == 0u || dc->index_buffer_size_bytes == 0u) {
            return NM_MALI_CSF_ERR_INVALID_ARG;
        }
        uint32_t idx_align = (idx_type == MALI_INDEX_TYPE_UINT32) ? 4u : 2u;
        if ((dc->index_buffer_gpu_va & (idx_align - 1u)) != 0u) {
            return NM_MALI_CSF_ERR_UNALIGNED;
        }
    }

    const bool is_points = (dc->primitive == NM_MALI_CSF_PRIM_POINTS);
    const bool first_draw = !cache || !cache->valid;
    const uint32_t shared_tls_bytes = MAX2(vs->tls_size_bytes, fs->tls_size_bytes);
    if (shared_tls_bytes > 0u && params->tls_gpu_va == 0u) {
        return NM_MALI_CSF_ERR_INVALID_ARG;
    }
    const uint64_t shared_tls_va = shared_tls_bytes ? params->tls_gpu_va : 0u;

    const bool use_dirty = (dc->dirty_mask & NM_MALI_DIRTY_VALID) != 0u;
    const uint32_t dm = use_dirty ? dc->dirty_mask : NM_MALI_DIRTY_ALL_STATE;
    const NmMaliCsfBakedRenderPipeline *bp = (dc->baked_pipeline && dc->baked_pipeline->valid &&
        dc->baked_pipeline->vs.code_gpu_va == vs->code_gpu_va &&
        dc->baked_pipeline->fs.code_gpu_va == fs->code_gpu_va)
        ? dc->baked_pipeline : NULL;

    int32_t rc = NM_MALI_CSF_OK;
    uint64_t vs_spd = 0u, fs_spd = 0u, shared_tsd = 0u;
    bool vs_spd_reused = false, fs_spd_reused = false, tsd_reused = false;

    if (!first_draw && cache->vs == vs && cache->vs_is_points == is_points) {
        vs_spd = cache->vs_spd_gpu;
        vs_spd_reused = true;
        cache->dedup_hits++;
    } else if (bp && bp->vs.valid) {
        const uint64_t p_va = is_points ? bp->vs.persistent_spd_points_gpu_va : bp->vs.persistent_spd_gpu_va;
        if (p_va != 0u) {
            vs_spd = p_va;
        } else {
            void *cpu = NULL;
            rc = nm_mali_arena_alloc(arena, pan_size(SHADER_PROGRAM), pan_alignment(SHADER_PROGRAM), &cpu, &vs_spd);
            if (rc != NM_MALI_CSF_OK) return rc;
            memcpy(cpu, is_points ? bp->vs.spd_points_words : bp->vs.spd_words, pan_size(SHADER_PROGRAM));
        }
        if (cache) cache->baked_desc_hits++;
    } else {
        rc = emit_shader_program_desc(arena, vs, is_points, &vs_spd);
        if (rc != NM_MALI_CSF_OK) return rc;
    }

    if (!first_draw && cache->fs == fs) {
        fs_spd = cache->fs_spd_gpu;
        fs_spd_reused = true;
        cache->dedup_hits++;
    } else if (bp && bp->fs.valid) {
        if (bp->fs.persistent_spd_gpu_va != 0u) {
            fs_spd = bp->fs.persistent_spd_gpu_va;
        } else {
            void *cpu = NULL;
            rc = nm_mali_arena_alloc(arena, pan_size(SHADER_PROGRAM), pan_alignment(SHADER_PROGRAM), &cpu, &fs_spd);
            if (rc != NM_MALI_CSF_OK) return rc;
            memcpy(cpu, bp->fs.spd_words, pan_size(SHADER_PROGRAM));
        }
        if (cache) cache->baked_desc_hits++;
    } else {
        rc = emit_shader_program_desc(arena, fs, false, &fs_spd);
        if (rc != NM_MALI_CSF_OK) return rc;
    }

    /* Match panvk_vX_cmd_draw.c:1045-1070: share ONE LOCAL_STORAGE descriptor (MAX(vs_tls, fs_tls))
     * across both IDVS.VERTEX_TSD and IDVS.FRAGMENT_TSD on PAN_ARCH >= 12. */
    if (!first_draw && cache->vs_tls_bytes == shared_tls_bytes && cache->vs_tls_va == shared_tls_va) {
        shared_tsd = cache->vs_tsd_gpu;
        tsd_reused = true;
        cache->dedup_hits += 2u;
    } else {
        rc = emit_local_storage_desc(arena, shared_tls_bytes, shared_tls_va, 0u, 0u, 0u, &shared_tsd);
        if (rc != NM_MALI_CSF_OK) return rc;
    }
    const uint64_t vs_tsd = shared_tsd;
    const uint64_t fs_tsd = shared_tsd;
    const bool vs_tsd_reused = tsd_reused;
    const bool fs_tsd_reused = tsd_reused;
    const uint64_t vs_tls_va = shared_tls_va;
    const uint64_t fs_tls_va = shared_tls_va;

    /* Wave 2.3 SnapOpt §4.1: Skip VS/FS SRT repacking when dirty bits are clear & shader/bindless match */
    uint64_t vs_srt = 0u, fs_srt = 0u, vs_fau = 0u, fs_fau = 0u;
    bool vs_srt_reused = false, fs_srt_reused = false;
    const uint32_t kVsSrtDirty = NM_MALI_DIRTY_PIPELINE | NM_MALI_DIRTY_VS_BUFFERS |
                                 NM_MALI_DIRTY_VS_TEXTURES | NM_MALI_DIRTY_VS_SAMPLERS | NM_MALI_DIRTY_VS_INLINE;
    const uint32_t kFsSrtDirty = NM_MALI_DIRTY_PIPELINE | NM_MALI_DIRTY_FS_BUFFERS |
                                 NM_MALI_DIRTY_FS_TEXTURES | NM_MALI_DIRTY_FS_SAMPLERS | NM_MALI_DIRTY_FS_INLINE;
    if (use_dirty && !first_draw && cache->has_vs_srt && cache->vs_for_srt == vs &&
        (dm & kVsSrtDirty) == 0u &&
        cache->vs_bindless_tex_va == dc->vs_bindings.bindless_tex_table_gpu_va &&
        cache->vs_bindless_smp_va == dc->vs_bindings.bindless_sampler_table_gpu_va) {
        vs_srt = cache->vs_srt_gpu;
        vs_srt_reused = true;
        cache->srt_dedup_hits++;
    } else {
        rc = emit_srt_table0(arena, &dc->vs_bindings, vs, &vs_srt);
        if (rc != NM_MALI_CSF_OK) return rc;
    }

    if (use_dirty && !first_draw && cache->has_fs_srt && cache->fs_for_srt == fs &&
        (dm & kFsSrtDirty) == 0u &&
        cache->fs_bindless_tex_va == dc->fs_bindings.bindless_tex_table_gpu_va &&
        cache->fs_bindless_smp_va == dc->fs_bindings.bindless_sampler_table_gpu_va) {
        fs_srt = cache->fs_srt_gpu;
        fs_srt_reused = true;
        cache->srt_dedup_hits++;
    } else {
        rc = emit_srt_table0(arena, &dc->fs_bindings, fs, &fs_srt);
        if (rc != NM_MALI_CSF_OK) return rc;
    }

    float vp_ox = 0.0f, vp_oy = 0.0f;
    float vp_w = (float)params->width, vp_h = (float)params->height;
    float vp_zn = 0.0f, vp_zf = 1.0f;
    if (!dc->disable_viewport_transform &&
        dc->use_custom_viewport && dc->vp_width != 0.0f && dc->vp_height != 0.0f) {
        vp_ox = dc->vp_origin_x;
        vp_oy = dc->vp_origin_y;
        vp_w = dc->vp_width;
        vp_h = dc->vp_height;
        vp_zn = dc->vp_znear;
        vp_zf = dc->vp_zfar;
    }

    /* Compute FAU driver words & deduplicate VS/FS FAU buffers across consecutive draws */
    uint32_t gfx_fau[24] = {0};
    const uint32_t vs_drv_n = MIN2(vs->driver_fau_words, 16u);
    const uint32_t fs_drv_n = MIN2(fs->driver_fau_words, 24u);
    bool vs_fau_reused = false, fs_fau_reused = false;
    const bool vp_dirty = !use_dirty || first_draw ||
                          ((dm & (NM_MALI_DIRTY_VIEWPORT | NM_MALI_DIRTY_GLES_STATE)) != 0u) ||
                          (cache->vp_disable_xform != dc->disable_viewport_transform);

    if (vs_drv_n > 0u || fs_drv_n > 0u) {
        if (dc->disable_viewport_transform) {
            /* G1 glBlitFramebuffer (setViewportTransformEnabled:NO): VS outputs window coords directly. */
            gfx_fau[NM_FAU_GFX_VIEWPORT_SCALE + 0]  = f32_to_u32(1.0f);
            gfx_fau[NM_FAU_GFX_VIEWPORT_SCALE + 1]  = f32_to_u32(1.0f);
            gfx_fau[NM_FAU_GFX_VIEWPORT_SCALE + 2]  = f32_to_u32(1.0f);
            gfx_fau[NM_FAU_GFX_VIEWPORT_OFFSET + 0] = f32_to_u32(0.0f);
            gfx_fau[NM_FAU_GFX_VIEWPORT_OFFSET + 1] = f32_to_u32(0.0f);
            gfx_fau[NM_FAU_GFX_VIEWPORT_OFFSET + 2] = f32_to_u32(0.0f);
        } else {
            const float half_w = 0.5f * vp_w;
            const float half_h = 0.5f * vp_h;
            gfx_fau[NM_FAU_GFX_VIEWPORT_SCALE + 0]  = f32_to_u32(half_w);
            gfx_fau[NM_FAU_GFX_VIEWPORT_SCALE + 1]  = f32_to_u32(params->flip_viewport_y ? -half_h : half_h);
            gfx_fau[NM_FAU_GFX_VIEWPORT_SCALE + 2]  = f32_to_u32(vp_zf - vp_zn);
            gfx_fau[NM_FAU_GFX_VIEWPORT_OFFSET + 0] = f32_to_u32(vp_ox + half_w);
            gfx_fau[NM_FAU_GFX_VIEWPORT_OFFSET + 1] = f32_to_u32(vp_oy + half_h);
            gfx_fau[NM_FAU_GFX_VIEWPORT_OFFSET + 2] = f32_to_u32(vp_zn);
        }
        gfx_fau[NM_FAU_GFX_FIRST_VERTEX]        = dc->first_vertex;
        gfx_fau[NM_FAU_GFX_BASE_INSTANCE]       = dc->base_instance;
        gfx_fau[NM_FAU_GFX_NOPERSP_VARYINGS]    = fs->fs_noperspective_varyings;
        if (dc->has_blend_const) {
            for (int c = 0; c < 4; ++c) {
                gfx_fau[NM_FAU_GFX_BLEND_CONST_RGBA + c] = f32_to_u32(dc->blend_const_rgba[c]);
            }
        }
        if (fs->driver_fau_words > NM_FAU_GFX_RT_CONV) {
            for (uint32_t rti = 0u; rti < rt_count && rti < NM_MALI_CSF_MAX_RTS; ++rti) {
                if (rt_pfmts[rti] != PIPE_FORMAT_NONE) {
                    struct mali_internal_conversion_packed conv;
                    pan_pack(&conv, INTERNAL_CONVERSION, cfg) {
                        cfg.memory_format = GENX(pan_dithered_format_from_pipe_format)(rt_pfmts[rti], false);
                    }
                    gfx_fau[NM_FAU_GFX_RT_CONV + rti] = conv.opaque[0];
                }
            }
        }
    }

    if (!first_draw && cache->has_vs_fau && cache->vs_for_fau == vs &&
        cache->vs_fau_driver_n == vs_drv_n &&
        (vs_drv_n == 0u || memcmp(cache->vs_fau_driver_words, gfx_fau, (size_t)vs_drv_n * sizeof(uint32_t)) == 0)) {
        vs_fau = cache->vs_fau_gpu;
        vs_fau_reused = true;
        cache->fau_dedup_hits++;
    } else {
        bool used_baked = false;
        rc = emit_fau_buffer_baked(arena, vs, bp ? &bp->vs : NULL, gfx_fau, vs_drv_n, &vs_fau, &used_baked);
        if (rc != NM_MALI_CSF_OK) return rc;
        if (used_baked && cache) cache->baked_desc_hits++;
    }

    if (!first_draw && cache->has_fs_fau && cache->fs_for_fau == fs &&
        cache->fs_fau_driver_n == fs_drv_n &&
        (fs_drv_n == 0u || memcmp(cache->fs_fau_driver_words, gfx_fau, (size_t)fs_drv_n * sizeof(uint32_t)) == 0)) {
        fs_fau = cache->fs_fau_gpu;
        fs_fau_reused = true;
        cache->fau_dedup_hits++;
    } else {
        bool used_baked = false;
        rc = emit_fau_buffer_baked(arena, fs, bp ? &bp->fs : NULL, gfx_fau, fs_drv_n, &fs_fau, &used_baked);
        if (rc != NM_MALI_CSF_OK) return rc;
        if (used_baked && cache) cache->baked_desc_hits++;
    }

    const NmMaliCsfDepthStencilState *eff_ds = dc->has_ds_state ? &dc->ds_state : &params->ds_state;
    const uint32_t kZsdDirty = NM_MALI_DIRTY_PIPELINE | NM_MALI_DIRTY_DEPTH_STENCIL |
                               NM_MALI_DIRTY_STENCIL_REF | NM_MALI_DIRTY_DEPTH_CLIP | NM_MALI_DIRTY_DEPTH_BIAS;
    uint64_t zsd_gpu = 0u;
    bool zsd_reused = false;
    if (!first_draw &&
        ((use_dirty && (dm & kZsdDirty) == 0u) ||
         (ds_state_equal(&cache->zsd_key, eff_ds) &&
          cache->zsd_depth_clamp == dc->depth_clamp_enable &&
          cache->zsd_fs_writes_depth == fs->fs_writes_depth &&
          cache->zsd_fs_writes_stencil == fs->fs_writes_stencil))) {
        zsd_gpu = cache->zsd_gpu;
        zsd_reused = true;
        cache->dedup_hits++;
    } else if (dc->baked_ds && dc->baked_ds->valid) {
        rc = emit_depth_stencil_desc_baked(arena, dc->baked_ds, eff_ds, has_depth_plane, has_stencil_plane,
                                           dc->depth_clamp_enable, fs->fs_writes_depth, fs->fs_writes_stencil,
                                           &zsd_gpu);
        if (rc != NM_MALI_CSF_OK) return rc;
        if (cache) cache->baked_desc_hits++;
    } else {
        rc = emit_depth_stencil_desc(arena, eff_ds, has_depth_plane, has_stencil_plane,
                                     dc->depth_clamp_enable, fs->fs_writes_depth, fs->fs_writes_stencil,
                                     &zsd_gpu);
        if (rc != NM_MALI_CSF_OK) return rc;
    }

    const NmMaliCsfBlendState *eff_blends[NM_MALI_CSF_MAX_RTS];
    for (uint32_t i = 0; i < NM_MALI_CSF_MAX_RTS; ++i) {
        eff_blends[i] = dc->has_custom_blends ? &dc->color_blends[i] : pass_rt_blends[i];
    }
    /* Never let BLEND/LD_TILE index out of bounds of IDVS.BLEND_DESC if an FS
     * references an RT slot >= rt_count: pad trailing slots with MALI_BLEND_MODE_OFF. */
    uint32_t bd_count = rt_count;
    {
        uint32_t ref_mask = (fs->fs_rt_written_mask | fs->fs_fb_fetch_mask) & ((1u << NM_MALI_CSF_MAX_RTS) - 1u);
        if (ref_mask != 0u) {
            uint32_t top = 32u - (uint32_t)__builtin_clz(ref_mask);
            if (top > bd_count) bd_count = top;
        }
        if (bd_count > NM_MALI_CSF_MAX_RTS) bd_count = NM_MALI_CSF_MAX_RTS;
    }
    const uint32_t kBlendDirty = NM_MALI_DIRTY_PIPELINE | NM_MALI_DIRTY_BLEND_COLOR;
    uint64_t bd_gpu = 0u;
    uint32_t blend_read_mask = 0u, active_rt_mask = 0u, write_rt_mask = 0u;
    bool blend_uses_shader = false;
    bool blend_reused = false;
    if (!first_draw &&
        ((use_dirty && (dm & kBlendDirty) == 0u && cache->blend_rt_count == bd_count) ||
         blend_cache_match(cache, bd_count, eff_blends, fs->fs_fb_fetch_mask,
                           dc->has_blend_const, dc->blend_const_rgba, fs->code_gpu_va))) {
        bd_gpu = cache->blend_gpu;
        blend_read_mask = cache->blend_read_mask;
        active_rt_mask = cache->active_rt_mask;
        write_rt_mask = cache->write_rt_mask;
        blend_uses_shader = cache->blend_uses_shader;
        blend_reused = true;
        cache->dedup_hits++;
    } else {
        bool used_baked_blend = false;
        if (bp && bp->baked_blend_valid && !dc->has_blend_const &&
            (!dc->has_custom_blends || dc->blends_match_baked_pipeline) &&
            bp->baked_blend_rt_count == bd_count) {
            bool fmts_match = true;
            for (uint32_t i = 0u; i < bd_count; ++i) {
                if (bp->baked_blend_rt_formats[i] != (uint32_t)rt_pfmts[i]) {
                    fmts_match = false;
                    break;
                }
            }
            if (fmts_match) {
                if (bp->persistent_blend_gpu_va != 0u) {
                    bd_gpu = bp->persistent_blend_gpu_va;
                } else {
                    void *bd_cpu = NULL;
                    rc = nm_mali_arena_alloc(arena, (uint64_t)bd_count * pan_size(BLEND), pan_alignment(BLEND),
                                             &bd_cpu, &bd_gpu);
                    if (rc != NM_MALI_CSF_OK) return rc;
                    memcpy(bd_cpu, bp->baked_blend_words, (size_t)bd_count * pan_size(BLEND));
                }
                blend_read_mask = bp->baked_blend_read_mask;
                active_rt_mask = bp->baked_active_rt_mask;
                write_rt_mask = bp->baked_write_rt_mask;
                blend_uses_shader = bp->baked_blend_uses_shader;
                used_baked_blend = true;
                if (cache) cache->baked_desc_hits++;
            }
        }
        if (!used_baked_blend) {
            rc = emit_blend_array_desc(arena, bd_count, rt_pfmts, eff_blends,
                                       fs->fs_fb_fetch_mask,
                                       dc->has_blend_const ? dc->blend_const_rgba : NULL,
                                       fs->code_gpu_va,
                                       &bd_gpu, &blend_read_mask, &active_rt_mask, &write_rt_mask, &blend_uses_shader);
            if (rc != NM_MALI_CSF_OK) return rc;
        }
    }

    /* Per-draw dynamic MALI_VIEWPORT emission (skipped completely when dirty bit is clear!) */
    uint64_t draw_vp_words[2] = {0, 0};
    if (!vp_dirty) {
        draw_vp_words[0] = cache->vp_words[0];
        draw_vp_words[1] = cache->vp_words[1];
    } else {
        const float vp_x0 = fminf(vp_ox, vp_ox + vp_w);
        const float vp_x1 = fmaxf(vp_ox, vp_ox + vp_w);
        const float vp_y0 = fminf(vp_oy, vp_oy + vp_h);
        const float vp_y1 = fmaxf(vp_oy, vp_oy + vp_h);
        int32_t vp_min_x = (int32_t)floorf(vp_x0);
        int32_t vp_min_y = (int32_t)floorf(vp_y0);
        int32_t vp_max_x = (int32_t)ceilf(vp_x1) - 1;
        int32_t vp_max_y = (int32_t)ceilf(vp_y1) - 1;
        if (vp_min_x < 0) vp_min_x = 0;
        if (vp_min_y < 0) vp_min_y = 0;
        if (vp_max_x < vp_min_x) vp_max_x = vp_min_x;
        if (vp_max_y < vp_min_y) vp_max_y = vp_min_y;
        if (vp_min_x >= (int32_t)params->width) vp_min_x = (int32_t)params->width - 1;
        if (vp_min_y >= (int32_t)params->height) vp_min_y = (int32_t)params->height - 1;
        if (vp_max_x >= (int32_t)params->width) vp_max_x = (int32_t)params->width - 1;
        if (vp_max_y >= (int32_t)params->height) vp_max_y = (int32_t)params->height - 1;
        const float z_lo = (params->opengl_mode_enabled && !dc->disable_viewport_transform)
            ? fminf(1.0f, fmaxf(0.0f, 2.0f * vp_zn - vp_zf))
            : vp_zn;
        struct mali_viewport_packed draw_vp;
        pan_pack(&draw_vp, VIEWPORT, cfg) {
            cfg.min_x = (uint32_t)vp_min_x;
            cfg.min_y = (uint32_t)vp_min_y;
            cfg.max_x = (uint32_t)vp_max_x;
            cfg.max_y = (uint32_t)vp_max_y;
            cfg.min_depth = fminf(z_lo, vp_zf);
            cfg.max_depth = fmaxf(z_lo, vp_zf);
        }
        memcpy(draw_vp_words, &draw_vp, sizeof(draw_vp_words));
        if (first_draw || cache->vp_words[0] != draw_vp_words[0] || cache->vp_words[1] != draw_vp_words[1]) {
            cs_move64_to(vtb, cs_sr_reg64(vtb, IDVS, VIEWPORT_HIGH), draw_vp_words[0]);
            cs_move64_to(vtb, cs_sr_reg64(vtb, IDVS, VIEWPORT_LOW), draw_vp_words[1]);
        }
    }

    if (out_first_meta && out_first_meta->vs_spd_gpu_va == 0u) {
        out_first_meta->vs_spd_gpu_va = vs_spd;
        out_first_meta->fs_spd_gpu_va = fs_spd;
        out_first_meta->vs_srt_tagged_gpu_va = vs_srt;
        out_first_meta->fs_srt_tagged_gpu_va = fs_srt;
        out_first_meta->vs_fau_tagged_gpu_va = vs_fau;
        out_first_meta->fs_fau_tagged_gpu_va = fs_fau;
        out_first_meta->blend_desc_gpu_va = bd_gpu;
        out_first_meta->zsd_gpu_va = zsd_gpu;
    }

    if (!vs_srt_reused) cs_move64_to(vtb, cs_sr_reg64(vtb, IDVS, VERTEX_SRT), vs_srt);
    if (!vs_fau_reused) cs_move64_to(vtb, cs_sr_reg64(vtb, IDVS, VERTEX_FAU), vs_fau);
    if (!vs_spd_reused) cs_move64_to(vtb, cs_sr_reg64(vtb, IDVS, VERTEX_SPD), vs_spd);
    if (!vs_tsd_reused) cs_move64_to(vtb, cs_sr_reg64(vtb, IDVS, VERTEX_TSD), vs_tsd);

    if (!fs_srt_reused) cs_move64_to(vtb, cs_sr_reg64(vtb, IDVS, FRAGMENT_SRT), fs_srt);
    if (!fs_fau_reused) cs_move64_to(vtb, cs_sr_reg64(vtb, IDVS, FRAGMENT_FAU), fs_fau);
    if (!fs_spd_reused) cs_move64_to(vtb, cs_sr_reg64(vtb, IDVS, FRAGMENT_SPD), fs_spd);
    if (!fs_tsd_reused) cs_move64_to(vtb, cs_sr_reg64(vtb, IDVS, FRAGMENT_TSD), fs_tsd);

    if (!zsd_reused) cs_move64_to(vtb, cs_sr_reg64(vtb, IDVS, ZSD), zsd_gpu);
    if (!blend_reused) cs_move64_to(vtb, cs_sr_reg64(vtb, IDVS, BLEND_DESC), bd_gpu | (uint64_t)bd_count);
    if (first_draw || cache->oq_va != eff_oq_va) {
        cs_move64_to(vtb, cs_sr_reg64(vtb, IDVS, OQ), eff_oq_va);
    }
    if (first_draw) {
        cs_move32_to(vtb, cs_sr_reg32(vtb, IDVS, LINE_WIDTH), f32_to_u32(1.0f));
        cs_move32_to(vtb, cs_sr_reg32(vtb, IDVS, GLOBAL_ATTRIBUTE_OFFSET), 0u);
    }
    if (first_draw || cache->vary_size != vs->vs_varyings_generic_size_B) {
        cs_move32_to(vtb, cs_sr_reg32(vtb, IDVS, VARY_SIZE), vs->vs_varyings_generic_size_B);
    }

    uint64_t scissor_u64 = 0u;
    if (use_dirty && !first_draw && (dm & NM_MALI_DIRTY_SCISSOR) == 0u) {
        scissor_u64 = cache->scissor_u64;
    } else {
        uint32_t sc_min_x = 0u, sc_min_y = 0u;
        uint32_t sc_max_x = params->width - 1u, sc_max_y = params->height - 1u;
        if (dc->use_custom_scissor && dc->scissor_w > 0u && dc->scissor_h > 0u) {
            sc_min_x = MIN2(dc->scissor_x, params->width - 1u);
            sc_min_y = MIN2(dc->scissor_y, params->height - 1u);
            sc_max_x = MIN2(dc->scissor_x + dc->scissor_w - 1u, params->width - 1u);
            sc_max_y = MIN2(dc->scissor_y + dc->scissor_h - 1u, params->height - 1u);
        }
        struct mali_scissor_packed scissor_box;
        pan_pack(&scissor_box, SCISSOR, cfg) {
            cfg.scissor_minimum_x = sc_min_x;
            cfg.scissor_minimum_y = sc_min_y;
            cfg.scissor_maximum_x = sc_max_x;
            cfg.scissor_maximum_y = sc_max_y;
        }
        memcpy(&scissor_u64, &scissor_box, sizeof(scissor_u64));
        if (first_draw || cache->scissor_u64 != scissor_u64) {
            cs_move64_to(vtb, cs_sr_reg64(vtb, IDVS, SCISSOR_BOX), scissor_u64);
        }
    }

    const uint32_t kDcdDirty = NM_MALI_DIRTY_PIPELINE | NM_MALI_DIRTY_DEPTH_STENCIL |
                               NM_MALI_DIRTY_CULL_WINDING | NM_MALI_DIRTY_VISIBILITY |
                               NM_MALI_DIRTY_BLEND_COLOR | NM_MALI_DIRTY_PRIMITIVE;
    uint32_t dcd0_u32 = 0u, dcd1_u32 = 0u, dcd2_u32 = 0u;
    if (use_dirty && !first_draw && zsd_reused && blend_reused && (dm & kDcdDirty) == 0u) {
        dcd0_u32 = cache->dcd0;
        dcd1_u32 = cache->dcd1;
        dcd2_u32 = cache->dcd2;
    } else {
        /* Match PanVK color_attachment_written_mask() (panvk_cmd_draw.h:545 + panvk_vX_cmd_draw.c:2871):
         * DCD_FLAGS_1.render_target_mask and DCD_FLAGS_2.write_mask MUST reflect the bound color
         * attachments written by the fragment shader (NOT masked by colorWriteMask; colorWriteMask==0
         * is handled via MALI_BLEND_MODE_OFF in BLEND descriptors). FPK and HSR culling still require
         * write_rt_mask so a masked-off RT never forward-kills earlier draws. */
        const uint32_t fs_out_mask = fs->fs_rt_written_mask_valid
            ? fs->fs_rt_written_mask
            : (fs->fs_rt_written_mask ? fs->fs_rt_written_mask : active_rt_mask);
        const uint32_t rt_written_mask = params->no_color_attachments
            ? 0u
            : (fs_out_mask & active_rt_mask);
        const uint32_t rt_mask = rt_written_mask & write_rt_mask;
        const bool z_or_s_write = (eff_ds->depth_write_enable && has_depth_plane) ||
                                  (eff_ds->stencil_test_enable && has_stencil_plane);
        const bool shader_writes_zs = bp ? bp->shader_writes_zs : (fs->fs_writes_depth || fs->fs_writes_stencil);
        const bool shader_modifies_coverage = (bp && bp->alpha_to_coverage == dc->alpha_to_coverage)
            ? bp->shader_modifies_coverage
            : (fs->fs_writes_coverage || fs->fs_can_discard || dc->alpha_to_coverage);
        const bool late_zs_update = shader_writes_zs || dc->alpha_to_coverage ||
                                    (shader_modifies_coverage && (z_or_s_write || oq_active));
        const bool late_pixel_kill = bp ? bp->late_pixel_kill : (shader_writes_zs || fs->writes_global);
        const bool can_hsr_cull = hsr_active && (rt_mask != 0u) && !blend_read_mask &&
                                  !fs->fs_fb_fetch_mask && !shader_modifies_coverage;
        const bool can_hsr_be_culled = hsr_active && !fs->fs_sidefx && !fs->writes_global &&
                                       !fs->fs_fb_fetch_mask && !oq_active &&
                                       (!shader_modifies_coverage || !z_or_s_write || late_zs_update);

        const bool is_polygon = (dc->primitive == NM_MALI_CSF_PRIM_TRIANGLES ||
                                 dc->primitive == NM_MALI_CSF_PRIM_TRIANGLE_STRIP);
        struct mali_dcd_flags_0_packed dcd0;
        pan_pack(&dcd0, DCD_FLAGS_0, cfg) {
            cfg.allow_forward_pixel_to_kill = fs->fs_can_fpk && !fs->writes_global && !blend_read_mask &&
                                              !fs->fs_fb_fetch_mask && !(active_rt_mask & ~rt_mask) &&
                                              !dc->alpha_to_coverage && !shader_modifies_coverage;
            cfg.allow_forward_pixel_to_be_killed = !fs->writes_global && !fs->fs_sidefx && !oq_active;
            cfg.zs_update_operation = late_zs_update ? MALI_PIXEL_KILL_FORCE_LATE : MALI_PIXEL_KILL_FORCE_EARLY;
            cfg.pixel_kill_operation = late_pixel_kill ? MALI_PIXEL_KILL_FORCE_LATE : MALI_PIXEL_KILL_FORCE_EARLY;
            cfg.shader_modifies_coverage = shader_modifies_coverage;
            cfg.alpha_to_coverage = dc->alpha_to_coverage;
            cfg.occlusion_query = mali_oq_mode;
            cfg.front_face_ccw = !dc->front_face_cw;
            cfg.cull_front_face = is_polygon && dc->cull_front;
            cfg.cull_back_face = is_polygon && dc->cull_back;
            cfg.scissor_to_bounding_box = true;
            cfg.cull_zero_area = true;
            cfg.multisample_enable = (sample_count > 1u);
            cfg.evaluate_per_sample = (blend_uses_shader && sample_count > 1u);
        }
        struct mali_dcd_flags_1_packed dcd1;
        pan_pack(&dcd1, DCD_FLAGS_1, cfg) {
            cfg.sample_mask = 0xFFFFu;
            cfg.render_target_mask = rt_written_mask;
        }
        struct mali_dcd_flags_2_packed dcd2;
        pan_pack(&dcd2, DCD_FLAGS_2, cfg) {
            cfg.read_mask = blend_read_mask;
            cfg.write_mask = rt_written_mask;
            cfg.no_shader_depth_read = true;
            cfg.no_shader_stencil_read = true;
            cfg.hsr_can_cull = can_hsr_cull;
            cfg.hsr_can_be_culled = can_hsr_be_culled;
            cfg.z_write_or_stencil = z_or_s_write;
            cfg.enable_varying_shading_in_pre_pass = false;
            cfg.hsr_update_operation = (shader_modifies_coverage || late_zs_update)
                ? MALI_HSR_UPDATE_LATE : MALI_HSR_UPDATE_EARLY;
            cfg.hsr_prepass_kill_operation = MALI_HSR_PREPASS_KILL_FOLLOW_HSR_UPDATE;
        }
        dcd0_u32 = dcd0.opaque[0];
        dcd1_u32 = dcd1.opaque[0];
        dcd2_u32 = dcd2.opaque[0];
        if (first_draw || cache->dcd0 != dcd0_u32) cs_move32_to(vtb, cs_sr_reg32(vtb, IDVS, DCD0), dcd0_u32);
        if (first_draw || cache->dcd1 != dcd1_u32) cs_move32_to(vtb, cs_sr_reg32(vtb, IDVS, DCD1), dcd1_u32);
        if (first_draw || cache->dcd2 != dcd2_u32) cs_move32_to(vtb, cs_sr_reg32(vtb, IDVS, DCD2), dcd2_u32);
    }

    const uint32_t kPrimDirty = NM_MALI_DIRTY_PIPELINE | NM_MALI_DIRTY_DEPTH_CLIP |
                                NM_MALI_DIRTY_PRIMITIVE | NM_MALI_DIRTY_GLES_STATE;
    uint32_t tiler_flags_u32 = 0u, tiler_flags2_u32 = 0u;
    if (use_dirty && !first_draw && (dm & kPrimDirty) == 0u && cache->last_idx_type == idx_type) {
        tiler_flags_u32 = cache->tiler_flags;
        tiler_flags2_u32 = cache->tiler_flags2;
    } else {
        if (bp) {
            const uint32_t base_pf = is_points ? bp->base_tiler_flags_points : bp->base_tiler_flags_non_points;
            const bool prim_restart = (idx_type != MALI_INDEX_TYPE_NONE) && !dc->disable_primitive_restart;
            tiler_flags_u32 = base_pf |
                              util_bitpack_uint(draw_mode, 0, 3) |
                              util_bitpack_uint(!dc->depth_clamp_enable, 16, 16) |
                              util_bitpack_uint(!dc->depth_clamp_enable, 17, 17) |
                              util_bitpack_uint(prim_restart ? 1u : 0u, 19, 19);
            tiler_flags2_u32 = 0u;
        } else {
            struct mali_primitive_flags_packed tiler_flags;
            pan_pack(&tiler_flags, PRIMITIVE_FLAGS, cfg) {
                cfg.draw_mode = draw_mode;
                cfg.primitive_index_enable = fs->fs_reads_primitive_id;
                cfg.primitive_index_override = false;
                cfg.layer_index_enable = false;
                cfg.position_fifo_format = (vs->vs_needs_extended_fifo || (is_points && vs->vs_writes_point_size))
                    ? MALI_FIFO_FORMAT_EXTENDED
                    : MALI_FIFO_FORMAT_BASIC;
                cfg.low_depth_cull = !dc->depth_clamp_enable;
                cfg.high_depth_cull = !dc->depth_clamp_enable;
                cfg.secondary_shader = vs->vs_secondary_enable;
                cfg.primitive_restart = (idx_type != MALI_INDEX_TYPE_NONE) && !dc->disable_primitive_restart;
                cfg.view_mask = 0u;
            }
            struct mali_primitive_flags_2_packed tiler_flags2;
            pan_pack(&tiler_flags2, PRIMITIVE_FLAGS_2, cfg) {
                (void)cfg;
            }
            tiler_flags_u32 = tiler_flags.opaque[0];
            tiler_flags2_u32 = tiler_flags2.opaque[0];
        }
        if (first_draw || cache->tiler_flags != tiler_flags_u32) {
            cs_move32_to(vtb, cs_sr_reg32(vtb, IDVS, TILER_FLAGS), tiler_flags_u32);
        }
        if (first_draw || cache->tiler_flags2 != tiler_flags2_u32) {
            cs_move32_to(vtb, cs_sr_reg32(vtb, IDVS, TILER_FLAGS2), tiler_flags2_u32);
        }
    }

    if (idx_type != MALI_INDEX_TYPE_NONE) {
        if (first_draw || !cache->has_ib ||
            cache->last_ib_va != dc->index_buffer_gpu_va ||
            cache->last_ib_size != dc->index_buffer_size_bytes) {
            cs_move64_to(vtb, cs_sr_reg64(vtb, IDVS, INDEX_BUFFER), dc->index_buffer_gpu_va);
            cs_move32_to(vtb, cs_sr_reg32(vtb, IDVS, INDEX_BUFFER_SIZE), dc->index_buffer_size_bytes);
        }
    }

    if (first_draw || cache->last_index_count != dc->vertex_count) {
        cs_move32_to(vtb, cs_sr_reg32(vtb, IDVS, INDEX_COUNT), dc->vertex_count);
    }
    if (first_draw || cache->last_instance_count != dc->instance_count) {
        cs_move32_to(vtb, cs_sr_reg32(vtb, IDVS, INSTANCE_COUNT), dc->instance_count);
    }
    if (first_draw || cache->last_index_offset != dc->index_offset) {
        cs_move32_to(vtb, cs_sr_reg32(vtb, IDVS, INDEX_OFFSET), dc->index_offset);
    }
    if (first_draw || cache->last_first_vertex != dc->first_vertex) {
        cs_move32_to(vtb, cs_sr_reg32(vtb, IDVS, VERTEX_OFFSET), dc->first_vertex);
    }
    if (first_draw || cache->last_base_instance != dc->base_instance) {
        cs_move32_to(vtb, cs_sr_reg32(vtb, IDVS, INSTANCE_OFFSET), dc->base_instance);
    }

    if (cache) {
        cache->valid = true;
        cache->vs = vs;
        cache->vs_is_points = is_points;
        cache->vs_spd_gpu = vs_spd;
        cache->vs_tls_bytes = shared_tls_bytes;
        cache->vs_tls_va = vs_tls_va;
        cache->vs_tsd_gpu = vs_tsd;
        cache->fs = fs;
        cache->fs_spd_gpu = fs_spd;
        cache->fs_tls_bytes = shared_tls_bytes;
        cache->fs_tls_va = fs_tls_va;
        cache->fs_tsd_gpu = fs_tsd;
        if (!zsd_reused) {
            cache->zsd_key = *eff_ds;
            cache->zsd_depth_clamp = dc->depth_clamp_enable;
            cache->zsd_fs_writes_depth = fs->fs_writes_depth;
            cache->zsd_fs_writes_stencil = fs->fs_writes_stencil;
            cache->zsd_gpu = zsd_gpu;
        }
        if (!blend_reused) {
            cache->blend_rt_count = bd_count;
            cache->blend_fb_fetch_mask = fs->fs_fb_fetch_mask;
            cache->blend_has_const = dc->has_blend_const;
            for (int c = 0; c < 4; ++c) {
                cache->blend_const_bits[c] = dc->has_blend_const ? f32_to_u32(dc->blend_const_rgba[c]) : 0u;
            }
            for (uint32_t i = 0; i < bd_count; ++i) {
                memset(&cache->blend_key[i], 0, sizeof(cache->blend_key[i]));
                if (eff_blends[i]) cache->blend_key[i] = *eff_blends[i];
            }
            cache->blend_gpu = bd_gpu;
            cache->blend_read_mask = blend_read_mask;
            cache->active_rt_mask = active_rt_mask;
            cache->write_rt_mask = write_rt_mask;
            cache->blend_uses_shader = blend_uses_shader;
        }
        if (!vs_srt_reused) {
            cache->has_vs_srt = true;
            cache->vs_for_srt = vs;
            cache->vs_srt_gpu = vs_srt;
            cache->vs_bindless_tex_va = dc->vs_bindings.bindless_tex_table_gpu_va;
            cache->vs_bindless_smp_va = dc->vs_bindings.bindless_sampler_table_gpu_va;
        }
        if (!fs_srt_reused) {
            cache->has_fs_srt = true;
            cache->fs_for_srt = fs;
            cache->fs_srt_gpu = fs_srt;
            cache->fs_bindless_tex_va = dc->fs_bindings.bindless_tex_table_gpu_va;
            cache->fs_bindless_smp_va = dc->fs_bindings.bindless_sampler_table_gpu_va;
        }
        if (!vs_fau_reused) {
            cache->has_vs_fau = true;
            cache->vs_for_fau = vs;
            cache->vs_fau_gpu = vs_fau;
            cache->vs_fau_driver_n = vs_drv_n;
            if (vs_drv_n > 0u) memcpy(cache->vs_fau_driver_words, gfx_fau, (size_t)vs_drv_n * sizeof(uint32_t));
        }
        if (!fs_fau_reused) {
            cache->has_fs_fau = true;
            cache->fs_for_fau = fs;
            cache->fs_fau_gpu = fs_fau;
            cache->fs_fau_driver_n = fs_drv_n;
            if (fs_drv_n > 0u) memcpy(cache->fs_fau_driver_words, gfx_fau, (size_t)fs_drv_n * sizeof(uint32_t));
        }
        cache->vp_words[0] = draw_vp_words[0];
        cache->vp_words[1] = draw_vp_words[1];
        cache->vp_disable_xform = dc->disable_viewport_transform;
        cache->scissor_u64 = scissor_u64;
        cache->oq_va = eff_oq_va;
        cache->vary_size = vs->vs_varyings_generic_size_B;
        cache->dcd0 = dcd0_u32;
        cache->dcd1 = dcd1_u32;
        cache->dcd2 = dcd2_u32;
        cache->tiler_flags = tiler_flags_u32;
        cache->tiler_flags2 = tiler_flags2_u32;
        cache->last_idx_type = idx_type;
        if (idx_type != MALI_INDEX_TYPE_NONE) {
            cache->has_ib = true;
            cache->last_ib_va = dc->index_buffer_gpu_va;
            cache->last_ib_size = dc->index_buffer_size_bytes;
        }
        cache->last_index_count = dc->vertex_count;
        cache->last_instance_count = dc->instance_count;
        cache->last_index_offset = dc->index_offset;
        cache->last_first_vertex = dc->first_vertex;
        cache->last_base_instance = dc->base_instance;
    }

    struct mali_primitive_flags_packed flags_override;
    pan_pack_nodefaults(&flags_override, PRIMITIVE_FLAGS, cfg) {
        cfg.index_type = idx_type;
    }

    const uint32_t reps = repeat_n ? repeat_n : 1u;
    for (uint32_t d = 0; d < reps; ++d) {
        cs_run_idvs2(vtb, flags_override.opaque[0], true, cs_undef(), MALI_IDVS_SHADING_MODE_EARLY);
    }
    return NM_MALI_CSF_OK;
}

typedef struct NmPreparedRenderPass {
    bool zero_draw_pass;
    bool use_multi_draw;
    uint32_t total_draws;
    uint32_t width;
    uint32_t height;
    uint32_t rt_count;
    enum pipe_format rt_pfmts[NM_MALI_CSF_MAX_RTS];
    const NmMaliCsfBlendState *rt_blends[NM_MALI_CSF_MAX_RTS];
    bool has_depth_plane;
    bool has_stencil_plane;
    bool hsr_active;
    bool has_zs_crc;
    uint32_t sample_count;
    bool msaa_resolve_active;
    uint32_t effective_tile_size;
    uint32_t bbox_min_x;
    uint32_t bbox_min_y;
    uint32_t bbox_max_x;
    uint32_t bbox_max_y;
    bool     partial_bbox_active;
    uint32_t bbox_tile_count;
    uint32_t full_fb_tile_count;
    uint64_t tiler_gpu;
    uint64_t fbd_tagged_gpu;
    /* M4 #87: distinct targeted occlusion query result VAs to zero once before RUN_FRAGMENT */
    uint64_t oq_clear_vas_inline[64];
    uint64_t *oq_clear_vas;
    uint32_t oq_clear_count;
    uint32_t oq_clear_cap;
} NmPreparedRenderPass;

static void prepared_render_pass_fini(NmPreparedRenderPass *prep) {
    if (prep && prep->oq_clear_vas && prep->oq_clear_vas != prep->oq_clear_vas_inline) {
        free(prep->oq_clear_vas);
    }
    if (prep) {
        prep->oq_clear_vas = NULL;
        prep->oq_clear_count = 0u;
        prep->oq_clear_cap = 0u;
    }
}

static int32_t prepared_render_pass_add_oq_va(NmPreparedRenderPass *prep, uint64_t va) {
    if (va == 0ULL) return NM_MALI_CSF_OK;
    if (!prep->oq_clear_vas) {
        prep->oq_clear_vas = prep->oq_clear_vas_inline;
        prep->oq_clear_cap = 64u;
    }
    for (uint32_t i = 0u; i < prep->oq_clear_count; ++i) {
        if (prep->oq_clear_vas[i] == va) return NM_MALI_CSF_OK;
    }
    if (prep->oq_clear_count >= prep->oq_clear_cap) {
        uint32_t new_cap = prep->oq_clear_cap * 2u;
        uint64_t *nbuf = (uint64_t *)malloc((size_t)new_cap * sizeof(uint64_t));
        if (!nbuf) return NM_MALI_CSF_ERR_OOM;
        memcpy(nbuf, prep->oq_clear_vas, (size_t)prep->oq_clear_count * sizeof(uint64_t));
        if (prep->oq_clear_vas != prep->oq_clear_vas_inline) free(prep->oq_clear_vas);
        prep->oq_clear_vas = nbuf;
        prep->oq_clear_cap = new_cap;
    }
    prep->oq_clear_vas[prep->oq_clear_count++] = va;
    return NM_MALI_CSF_OK;
}

static bool fb_load_key_always(const struct pan_fb_load *load, const struct pan_fb_shader_key *key) {
    for (unsigned rt = 0u; rt < PAN_MAX_RTS; ++rt) {
        if (pan_fb_shader_key_target_written(&key->rts[rt]) && load->rts[rt].always) return true;
    }
    return (pan_fb_shader_key_target_written(&key->z) && load->z.always) ||
           (pan_fb_shader_key_target_written(&key->s) && load->s.always);
}

/* Wave 2.4 Smoothness v2: Compute tile-aligned union scissor bounding box for partial-damage
 * MTLLoadActionLoad passes (no clear, no MSAA resolve, all draws scissored). */
/* Mesa pan_fb_layout.tile_size_px is tile AREA in pixels (e.g. 256 -> 16x16, 1024 -> 32x32, 64 -> 8x8). */
static inline void nm_tile_dims_from_area(uint32_t tile_area_px, uint32_t *out_tw, uint32_t *out_th) {
    uint32_t tw = 16u, th = 16u;
    switch (tile_area_px) {
    case 16u:   tw = 4u;  th = 4u;  break;
    case 32u:   tw = 8u;  th = 4u;  break;
    case 64u:   tw = 8u;  th = 8u;  break;
    case 128u:  tw = 16u; th = 8u;  break;
    case 256u:  tw = 16u; th = 16u; break;
    case 512u:  tw = 32u; th = 16u; break;
    case 1024u: tw = 32u; th = 32u; break;
    default: {
        uint32_t s = 4u;
        while ((s * s) < tile_area_px && s < 64u) s <<= 1u;
        tw = s; th = s;
        break;
    }
    }
    *out_tw = tw;
    *out_th = th;
}

static struct pan_fb_bbox nm_compute_effective_fb_bbox(const NmMaliCsfRenderPass *params,
                                                       uint32_t tile_area_px,
                                                       bool any_clear,
                                                       bool msaa_resolve_active,
                                                       bool *out_tightened) {
    struct pan_fb_bbox full = pan_fb_bbox_from_xywh(0u, 0u, params->width, params->height);
    if (out_tightened) *out_tightened = false;
    if (!params || params->width == 0u || params->height == 0u || tile_area_px == 0u) return full;
    if (any_clear || msaa_resolve_active || !params->draws || params->draw_count == 0u) return full;

    uint32_t min_x = params->width;
    uint32_t min_y = params->height;
    uint32_t max_x = 0u;
    uint32_t max_y = 0u;
    bool any_nonempty = false;

    for (uint32_t di = 0u; di < params->draw_count; ++di) {
        const NmMaliCsfDrawCall *dc = &params->draws[di];
        if (!dc->use_custom_scissor) {
            return full;
        }
        if (dc->scissor_w == 0u || dc->scissor_h == 0u) continue;
        if (dc->scissor_x >= params->width || dc->scissor_y >= params->height) continue;
        uint32_t x0 = dc->scissor_x;
        uint32_t y0 = dc->scissor_y;
        uint64_t x1_64 = (uint64_t)x0 + (uint64_t)dc->scissor_w - 1ULL;
        uint64_t y1_64 = (uint64_t)y0 + (uint64_t)dc->scissor_h - 1ULL;
        uint32_t x1 = (x1_64 >= params->width) ? (params->width - 1u) : (uint32_t)x1_64;
        uint32_t y1 = (y1_64 >= params->height) ? (params->height - 1u) : (uint32_t)y1_64;
        if (x0 < min_x) min_x = x0;
        if (y0 < min_y) min_y = y0;
        if (x1 > max_x) max_x = x1;
        if (y1 > max_y) max_y = y1;
        any_nonempty = true;
    }
    if (!any_nonempty || min_x > max_x || min_y > max_y) {
        return full;
    }

    /* Align outward to hardware tile width x height (derived from tile area in pixels). */
    uint32_t tw = 16u, th = 16u;
    nm_tile_dims_from_area(tile_area_px, &tw, &th);
    const uint32_t xmask = tw - 1u;
    const uint32_t ymask = th - 1u;
    uint32_t ax0 = min_x & ~xmask;
    uint32_t ay0 = min_y & ~ymask;
    uint32_t ax1 = (max_x | xmask);
    uint32_t ay1 = (max_y | ymask);
    if (ax1 >= params->width) ax1 = params->width - 1u;
    if (ay1 >= params->height) ay1 = params->height - 1u;

    if (ax0 == 0u && ay0 == 0u && ax1 == params->width - 1u && ay1 == params->height - 1u) {
        return full;
    }

    struct pan_fb_bbox tight;
    tight.min_x = (uint16_t)ax0;
    tight.min_y = (uint16_t)ay0;
    tight.max_x = (uint16_t)ax1;
    tight.max_y = (uint16_t)ay1;
    if (out_tightened) *out_tightened = true;
    return tight;
}

bool nm_mali_csf_query_fb_load_keys(const NmMaliCsfHwProps *hw,
                                    const NmMaliCsfRenderPass *params,
                                    NmMaliCsfFbLoadShaderKey *out_color_key,
                                    NmMaliCsfFbLoadShaderKey *out_zs_key) {
    if (out_color_key) memset(out_color_key, 0, sizeof(*out_color_key));
    if (out_zs_key) memset(out_zs_key, 0, sizeof(*out_zs_key));
    if (!hw || !params || params->width == 0u || params->height == 0u) return false;

    bool any_load = (!params->no_color_attachments && params->color_format != NM_MALI_CSF_FMT_NONE && params->color0_load_existing && !params->color0_memoryless && !params->clear_color_enable) ||
                    (params->zs.enabled && params->zs.load_depth_existing && !params->zs.depth_memoryless && !params->zs.clear_depth_enable && params->zs.depth_gpu_va != 0u) ||
                    (params->zs.enabled && params->zs.load_stencil_existing && !params->zs.stencil_memoryless && !params->zs.clear_stencil_enable && params->zs.stencil_gpu_va != 0u);
    if (!any_load && !params->no_color_attachments) {
        for (uint32_t e = 0u; e < params->extra_color_count && e < (NM_MALI_CSF_MAX_RTS - 1u); ++e) {
            const NmMaliCsfColorAttachment *ca = &params->extra_colors[e];
            if (ca->format != NM_MALI_CSF_FMT_NONE && ca->load_existing && !ca->memoryless && !ca->clear_enable && ca->gpu_va != 0u) {
                any_load = true;
                break;
            }
        }
    }
    if (!any_load) return false;

    const uint32_t eff_samples = (params->sample_count == 0u) ? 1u : params->sample_count;
    if (eff_samples != 1u && eff_samples != 4u) return false;
    const uint32_t rt_count = params->no_color_attachments ? 1u : (1u + MIN2(params->extra_color_count, NM_MALI_CSF_MAX_RTS - 1u));
    enum pipe_format rt_pfmts[NM_MALI_CSF_MAX_RTS];
    for (uint32_t i = 0u; i < NM_MALI_CSF_MAX_RTS; ++i) rt_pfmts[i] = PIPE_FORMAT_NONE;

    bool rt_has_backing[NM_MALI_CSF_MAX_RTS] = {false};
    bool rt_has_resolve[NM_MALI_CSF_MAX_RTS] = {false};
    struct pan_image color_imgs[NM_MALI_CSF_MAX_RTS], resolve_imgs[NM_MALI_CSF_MAX_RTS];
    struct pan_image_plane color_planes[NM_MALI_CSF_MAX_RTS], resolve_planes[NM_MALI_CSF_MAX_RTS];
    struct pan_image_view color_iviews[NM_MALI_CSF_MAX_RTS], resolve_iviews[NM_MALI_CSF_MAX_RTS];

    if (!params->no_color_attachments) {
        if (params->color_format != NM_MALI_CSF_FMT_NONE) {
            rt_pfmts[0] = nm_format_to_pipe(params->color_format);
            if (rt_pfmts[0] == PIPE_FORMAT_NONE) return false;
            if (!params->color0_memoryless && params->color_gpu_va != 0u &&
                init_image_2d(rt_pfmts[0], params->color_gpu_va, 0u, params->width, params->height,
                              (eff_samples > 1u) ? 0u : params->color_row_stride_bytes,
                              params->color0_tiling, eff_samples,
                              &color_imgs[0], &color_planes[0], &color_iviews[0])) {
                rt_has_backing[0] = true;
            }
            if (params->color0_resolve_gpu_va != 0u && eff_samples > 1u) {
                const uint32_t res_fmt0 = params->color0_resolve_format ? params->color0_resolve_format : params->color_format;
                const enum pipe_format res_pfmt0 = nm_format_to_pipe(res_fmt0);
                if (res_pfmt0 != PIPE_FORMAT_NONE &&
                    init_image_2d(res_pfmt0, params->color0_resolve_gpu_va, 0u, params->width, params->height,
                                  params->color0_resolve_row_stride_bytes, params->color0_resolve_tiling, 1u,
                                  &resolve_imgs[0], &resolve_planes[0], &resolve_iviews[0])) {
                    rt_has_resolve[0] = true;
                }
            }
        }
        for (uint32_t e = 0u; e < params->extra_color_count && e < (NM_MALI_CSF_MAX_RTS - 1u); ++e) {
            const NmMaliCsfColorAttachment *ca = &params->extra_colors[e];
            uint32_t rti = e + 1u;
            if (ca->format == NM_MALI_CSF_FMT_NONE) continue;
            rt_pfmts[rti] = nm_format_to_pipe(ca->format);
            if (rt_pfmts[rti] == PIPE_FORMAT_NONE) return false;
            if (!ca->memoryless && ca->gpu_va != 0u &&
                init_image_2d(rt_pfmts[rti], ca->gpu_va, 0u, params->width, params->height,
                              (eff_samples > 1u) ? 0u : ca->row_stride_bytes,
                              ca->tiling, eff_samples,
                              &color_imgs[rti], &color_planes[rti], &color_iviews[rti])) {
                rt_has_backing[rti] = true;
            }
            if (ca->resolve_gpu_va != 0u && eff_samples > 1u) {
                const uint32_t res_fmt = ca->resolve_format ? ca->resolve_format : ca->format;
                const enum pipe_format res_pfmt = nm_format_to_pipe(res_fmt);
                if (res_pfmt != PIPE_FORMAT_NONE &&
                    init_image_2d(res_pfmt, ca->resolve_gpu_va, 0u, params->width, params->height,
                                  ca->resolve_row_stride_bytes, ca->resolve_tiling, 1u,
                                  &resolve_imgs[rti], &resolve_planes[rti], &resolve_iviews[rti])) {
                    rt_has_resolve[rti] = true;
                }
            }
        }
    }

    bool has_depth_plane = false, has_depth_backing = false;
    bool has_stencil_plane = false, has_stencil_backing = false;
    struct pan_image z_img, s_img;
    struct pan_image_plane z_plane, s_plane;
    struct pan_image_view z_iview, s_iview;
    if (params->zs.enabled) {
        if (params->zs.depth_memoryless) {
            has_depth_plane = true;
        } else if (params->zs.depth_gpu_va != 0u &&
                   init_image_2d(PIPE_FORMAT_Z32_FLOAT, params->zs.depth_gpu_va, 0u, params->width, params->height,
                                 (eff_samples > 1u) ? 0u : params->zs.depth_row_stride_bytes,
                                 params->zs.depth_tiling, eff_samples, &z_img, &z_plane, &z_iview)) {
            has_depth_plane = true;
            has_depth_backing = true;
        }
        if (params->zs.stencil_memoryless) {
            has_stencil_plane = true;
        } else if (params->zs.stencil_gpu_va != 0u &&
                   init_image_2d(PIPE_FORMAT_S8_UINT, params->zs.stencil_gpu_va, 0u, params->width, params->height,
                                 (eff_samples > 1u) ? 0u : params->zs.stencil_row_stride_bytes,
                                 params->zs.stencil_tiling, eff_samples, &s_img, &s_plane, &s_iview)) {
            has_stencil_plane = true;
            has_stencil_backing = true;
        }
    }

    const struct pan_model *model = pan_get_model(
        hw->gpu_id, hw->gpu_variant, hw->core_count ? hw->core_count : 16u, 0xFu);
    if (!model) return false;

    struct pan_fb_bbox fb_bbox = pan_fb_bbox_from_xywh(0u, 0u, params->width, params->height);
    struct pan_fb_layout fb_layout;
    memset(&fb_layout, 0, sizeof(fb_layout));
    fb_layout.width_px = params->width;
    fb_layout.height_px = params->height;
    fb_layout.render_area_px = fb_bbox;
    fb_layout.tiling_area_px = fb_bbox;
    fb_layout.sample_count = (uint8_t)eff_samples;
    fb_layout.rt_count = (uint8_t)rt_count;
    for (uint32_t rti = 0u; rti < rt_count; ++rti) fb_layout.rt_formats[rti] = rt_pfmts[rti];
    fb_layout.z_format = has_depth_plane ? PIPE_FORMAT_Z32_FLOAT : PIPE_FORMAT_NONE;
    fb_layout.s_format = has_stencil_plane ? PIPE_FORMAT_S8_UINT : PIPE_FORMAT_NONE;
    fb_layout.tile_rt_budget_B = pan_query_optimal_tib_size(PAN_ARCH, model);
    fb_layout.tile_z_budget_B = pan_query_optimal_z_tib_size(PAN_ARCH, model);
    GENX(pan_select_fb_tile_size)(&fb_layout);

    struct pan_fb_load fb_load;
    memset(&fb_load, 0, sizeof(fb_load));
    struct pan_fb_store fb_store;
    memset(&fb_store, 0, sizeof(fb_store));

    if (!params->no_color_attachments) {
        if (rt_pfmts[0] != PIPE_FORMAT_NONE) {
            if (params->clear_color_enable) {
                fb_load.rts[0].in_bounds_load = PAN_FB_LOAD_CLEAR;
                fb_load.rts[0].border_load = PAN_FB_LOAD_CLEAR;
                fb_load.rts[0].always = true;
            } else if (params->color0_load_existing && rt_has_backing[0]) {
                fb_load.rts[0] = pan_fb_load_iview(&color_iviews[0]);
                fb_load.rts[0].always = rt_has_resolve[0];
            }
            if (rt_has_resolve[0]) {
                fb_store.rts[0] = pan_fb_store_iview(&resolve_iviews[0]);
                fb_store.rts[0].always = params->clear_color_enable || params->color0_load_existing;
            } else if (rt_has_backing[0] && !params->color0_discard_store) {
                fb_store.rts[0] = pan_fb_store_iview(&color_iviews[0]);
                fb_store.rts[0].always = params->clear_color_enable;
            }
        }
        for (uint32_t e = 0u; e < params->extra_color_count && e < (NM_MALI_CSF_MAX_RTS - 1u); ++e) {
            const NmMaliCsfColorAttachment *ca = &params->extra_colors[e];
            uint32_t rti = e + 1u;
            if (rt_pfmts[rti] == PIPE_FORMAT_NONE) continue;
            if (ca->clear_enable) {
                fb_load.rts[rti].in_bounds_load = PAN_FB_LOAD_CLEAR;
                fb_load.rts[rti].border_load = PAN_FB_LOAD_CLEAR;
                fb_load.rts[rti].always = true;
            } else if (ca->load_existing && rt_has_backing[rti]) {
                fb_load.rts[rti] = pan_fb_load_iview(&color_iviews[rti]);
                fb_load.rts[rti].always = rt_has_resolve[rti];
            }
            if (rt_has_resolve[rti]) {
                fb_store.rts[rti] = pan_fb_store_iview(&resolve_iviews[rti]);
                fb_store.rts[rti].always = ca->clear_enable || ca->load_existing;
            } else if (rt_has_backing[rti] && !ca->discard_store) {
                fb_store.rts[rti] = pan_fb_store_iview(&color_iviews[rti]);
                fb_store.rts[rti].always = ca->clear_enable;
            }
        }
    }
    if (has_depth_plane) {
        if (params->zs.clear_depth_enable) {
            fb_load.z.in_bounds_load = PAN_FB_LOAD_CLEAR;
            fb_load.z.border_load = PAN_FB_LOAD_CLEAR;
            fb_load.z.always = true;
        } else if (params->zs.load_depth_existing && has_depth_backing) {
            fb_load.z = pan_fb_load_iview(&z_iview);
            fb_load.z.always = false;
        }
        if (has_depth_backing && params->zs.store_depth) {
            fb_store.zs = pan_fb_store_iview(&z_iview);
            fb_store.zs.always = params->zs.clear_depth_enable;
        }
    }
    if (has_stencil_plane) {
        if (params->zs.clear_stencil_enable) {
            fb_load.s.in_bounds_load = PAN_FB_LOAD_CLEAR;
            fb_load.s.border_load = PAN_FB_LOAD_CLEAR;
            fb_load.s.always = true;
        } else if (params->zs.load_stencil_existing && has_stencil_backing) {
            fb_load.s = pan_fb_load_iview(&s_iview);
            fb_load.s.always = false;
        }
        if (has_stencil_backing && params->zs.store_stencil) {
            fb_store.s = pan_fb_store_iview(&s_iview);
            fb_store.s.always = params->zs.clear_stencil_enable;
        }
    }

    {
        bool q_any_clear = params->clear_color_enable || params->zs.clear_depth_enable || params->zs.clear_stencil_enable;
        bool q_any_res = (params->color0_resolve_gpu_va != 0u);
        for (uint32_t qe = 0u; qe < params->extra_color_count && qe < (NM_MALI_CSF_MAX_RTS - 1u); ++qe) {
            if (params->extra_colors[qe].clear_enable) q_any_clear = true;
            if (params->extra_colors[qe].resolve_gpu_va != 0u) q_any_res = true;
        }
        bool q_tight = false;
        struct pan_fb_bbox eff_q = nm_compute_effective_fb_bbox(
            params, fb_layout.tile_size_px, q_any_clear, q_any_res, &q_tight);
        if (q_tight) {
            fb_layout.render_area_px = eff_q;
            fb_layout.tiling_area_px = eff_q;
        }
    }
    GENX(pan_align_fb_tiling_area)(&fb_layout, &fb_store);

    bool need = false;
    struct pan_fb_shader_key ckey;
    memset(&ckey, 0, sizeof(ckey));
    if (GENX(pan_fb_load_shader_key_fill)(&ckey, &fb_layout, &fb_load, false)) {
        if (out_color_key) {
            memcpy(out_color_key->bytes, &ckey, sizeof(ckey));
            out_color_key->size = (uint32_t)sizeof(ckey);
            out_color_key->is_zs_prepass = false;
        }
        need = true;
    }
    struct pan_fb_shader_key zkey;
    memset(&zkey, 0, sizeof(zkey));
    if (GENX(pan_fb_load_shader_key_fill)(&zkey, &fb_layout, &fb_load, true)) {
        if (out_zs_key) {
            memcpy(out_zs_key->bytes, &zkey, sizeof(zkey));
            out_zs_key->size = (uint32_t)sizeof(zkey);
            out_zs_key->is_zs_prepass = true;
        }
        need = true;
    }
    return need;
}

static int32_t prepare_render_pass_descs(NmMaliGpuArena *arena,
                                         const NmMaliCsfHwProps *hw,
                                         const NmMaliCsfRenderPass *params,
                                         NmPreparedRenderPass *prep) {
    memset(prep, 0, sizeof(*prep));
    const bool zero_draw_pass = (params->allow_zero_draws && params->draw_count == 0u && !params->vs && !params->fs);
    const bool use_multi_draw = zero_draw_pass || (params->draws != NULL && params->draw_count > 0u);
    if (!use_multi_draw && (!params->vs || !params->fs)) {
        return NM_MALI_CSF_ERR_INVALID_ARG;
    }
    if (params->width == 0u || params->width > 16384u ||
        params->height == 0u || params->height > 16384u) {
        return NM_MALI_CSF_ERR_INVALID_ARG;
    }
    if (!zero_draw_pass &&
        (params->tiler_heap_ctx_gpu_va == 0u ||
         (params->tiler_heap_desc_gpu_va == 0u && params->first_heap_chunk_gpu_va == 0u))) {
        return NM_MALI_CSF_ERR_INVALID_ARG;
    }
    if (params->extra_color_count > (NM_MALI_CSF_MAX_RTS - 1u)) {
        return NM_MALI_CSF_ERR_INVALID_ARG;
    }
    if (params->no_color_attachments && params->extra_color_count > 0u) {
        return NM_MALI_CSF_ERR_INVALID_ARG;
    }
    const uint32_t eff_samples = (params->sample_count == 0u) ? 1u : params->sample_count;
    if (eff_samples != 1u && eff_samples != 4u) {
        return NM_MALI_CSF_ERR_UNSUPPORTED;
    }

    uint32_t rt_count = params->no_color_attachments ? 1u : (1u + params->extra_color_count);
    bool rt_has_backing[NM_MALI_CSF_MAX_RTS] = {false};
    bool rt_has_resolve[NM_MALI_CSF_MAX_RTS] = {false};
    struct pan_image color_imgs[NM_MALI_CSF_MAX_RTS];
    struct pan_image_plane color_planes[NM_MALI_CSF_MAX_RTS];
    struct pan_image_view color_iviews[NM_MALI_CSF_MAX_RTS];
    struct pan_image resolve_imgs[NM_MALI_CSF_MAX_RTS];
    struct pan_image_plane resolve_planes[NM_MALI_CSF_MAX_RTS];
    struct pan_image_view resolve_iviews[NM_MALI_CSF_MAX_RTS];

    for (uint32_t i = 0; i < NM_MALI_CSF_MAX_RTS; ++i) prep->rt_pfmts[i] = PIPE_FORMAT_NONE;

    if (!params->no_color_attachments) {
        if (params->color_format == NM_MALI_CSF_FMT_NONE && params->extra_color_count == 0u) {
            return NM_MALI_CSF_ERR_UNSUPPORTED;
        }
        if (params->color_format != NM_MALI_CSF_FMT_NONE) {
            if (!nm_format_is_color_renderable(params->color_format)) {
                return NM_MALI_CSF_ERR_UNSUPPORTED;
            }
            prep->rt_pfmts[0] = nm_format_to_pipe(params->color_format);
            prep->rt_blends[0] = &params->color0_blend;

            if (!params->color0_memoryless) {
                if (params->color_gpu_va == 0u || (params->color_gpu_va & 63ULL) != 0ULL) {
                    return NM_MALI_CSF_ERR_INVALID_ARG;
                }
                if (params->color0_tiling == NM_MALI_CSF_TILING_LINEAR) {
                    if (eff_samples == 1u) {
                        uint32_t bpp0 = util_format_get_blocksize(prep->rt_pfmts[0]);
                        if (params->color_row_stride_bytes < params->width * bpp0 ||
                            (params->color_row_stride_bytes & 63u) != 0u) {
                            return NM_MALI_CSF_ERR_UNALIGNED;
                        }
                    } else if ((params->color_row_stride_bytes & 63u) != 0u) {
                        return NM_MALI_CSF_ERR_UNALIGNED;
                    }
                } else if (params->color0_tiling == NM_MALI_CSF_TILING_AFBC_16X16) {
                    if (!pan_afbc_supports_format(PAN_ARCH, prep->rt_pfmts[0])) return NM_MALI_CSF_ERR_UNSUPPORTED;
                } else {
                    return NM_MALI_CSF_ERR_UNSUPPORTED;
                }
                if (!init_image_2d(prep->rt_pfmts[0], params->color_gpu_va, 0u,
                                   params->width, params->height,
                                   (eff_samples > 1u) ? 0u : params->color_row_stride_bytes,
                                   params->color0_tiling, eff_samples,
                                   &color_imgs[0], &color_planes[0], &color_iviews[0])) {
                    return NM_MALI_CSF_ERR_INVALID_ARG;
                }
                rt_has_backing[0] = true;
            }

            if (params->color0_resolve_gpu_va != 0u) {
                if (eff_samples == 1u) return NM_MALI_CSF_ERR_INVALID_ARG;
                if ((params->color0_resolve_gpu_va & 63ULL) != 0ULL) return NM_MALI_CSF_ERR_UNALIGNED;
                const uint32_t res_fmt0 = params->color0_resolve_format ? params->color0_resolve_format : params->color_format;
                if (!nm_format_is_color_renderable(res_fmt0)) return NM_MALI_CSF_ERR_UNSUPPORTED;
                const enum pipe_format res_pfmt0 = nm_format_to_pipe(res_fmt0);
                if (res_pfmt0 == PIPE_FORMAT_NONE) return NM_MALI_CSF_ERR_UNSUPPORTED;
                if (params->color0_resolve_tiling == NM_MALI_CSF_TILING_LINEAR) {
                    uint32_t bpp0 = util_format_get_blocksize(res_pfmt0);
                    if (params->color0_resolve_row_stride_bytes < params->width * bpp0 ||
                        (params->color0_resolve_row_stride_bytes & 63u) != 0u) {
                        return NM_MALI_CSF_ERR_UNALIGNED;
                    }
                } else if (params->color0_resolve_tiling == NM_MALI_CSF_TILING_AFBC_16X16) {
                    if (!pan_afbc_supports_format(PAN_ARCH, res_pfmt0)) return NM_MALI_CSF_ERR_UNSUPPORTED;
                } else {
                    return NM_MALI_CSF_ERR_UNSUPPORTED;
                }
                if (!init_image_2d(res_pfmt0, params->color0_resolve_gpu_va, 0u,
                                   params->width, params->height, params->color0_resolve_row_stride_bytes,
                                   params->color0_resolve_tiling, 1u,
                                   &resolve_imgs[0], &resolve_planes[0], &resolve_iviews[0])) {
                    return NM_MALI_CSF_ERR_INVALID_ARG;
                }
                rt_has_resolve[0] = true;
            }
        }

        for (uint32_t e = 0; e < params->extra_color_count; ++e) {
            const NmMaliCsfColorAttachment *ca = &params->extra_colors[e];
            uint32_t rti = e + 1u;
            if (ca->format == NM_MALI_CSF_FMT_NONE) continue;
            if (!nm_format_is_color_renderable(ca->format)) {
                return NM_MALI_CSF_ERR_UNSUPPORTED;
            }
            prep->rt_pfmts[rti] = nm_format_to_pipe(ca->format);
            prep->rt_blends[rti] = &ca->blend;
            if (!ca->memoryless) {
                if (ca->gpu_va == 0u || (ca->gpu_va & 63ULL) != 0ULL) {
                    return NM_MALI_CSF_ERR_INVALID_ARG;
                }
                if (ca->tiling == NM_MALI_CSF_TILING_LINEAR) {
                    if (eff_samples == 1u) {
                        uint32_t bpp = util_format_get_blocksize(prep->rt_pfmts[rti]);
                        if (ca->row_stride_bytes < params->width * bpp || (ca->row_stride_bytes & 63u) != 0u) {
                            return NM_MALI_CSF_ERR_UNALIGNED;
                        }
                    } else if ((ca->row_stride_bytes & 63u) != 0u) {
                        return NM_MALI_CSF_ERR_UNALIGNED;
                    }
                } else if (ca->tiling == NM_MALI_CSF_TILING_AFBC_16X16) {
                    if (!pan_afbc_supports_format(PAN_ARCH, prep->rt_pfmts[rti])) return NM_MALI_CSF_ERR_UNSUPPORTED;
                } else {
                    return NM_MALI_CSF_ERR_UNSUPPORTED;
                }
                if (!init_image_2d(prep->rt_pfmts[rti], ca->gpu_va, 0u,
                                   params->width, params->height,
                                   (eff_samples > 1u) ? 0u : ca->row_stride_bytes,
                                   ca->tiling, eff_samples,
                                   &color_imgs[rti], &color_planes[rti], &color_iviews[rti])) {
                    return NM_MALI_CSF_ERR_INVALID_ARG;
                }
                rt_has_backing[rti] = true;
            }
            if (ca->resolve_gpu_va != 0u) {
                if (eff_samples == 1u) return NM_MALI_CSF_ERR_INVALID_ARG;
                if ((ca->resolve_gpu_va & 63ULL) != 0ULL) return NM_MALI_CSF_ERR_UNALIGNED;
                const uint32_t res_fmt = ca->resolve_format ? ca->resolve_format : ca->format;
                if (!nm_format_is_color_renderable(res_fmt)) return NM_MALI_CSF_ERR_UNSUPPORTED;
                const enum pipe_format res_pfmt = nm_format_to_pipe(res_fmt);
                if (res_pfmt == PIPE_FORMAT_NONE) return NM_MALI_CSF_ERR_UNSUPPORTED;
                if (ca->resolve_tiling == NM_MALI_CSF_TILING_LINEAR) {
                    uint32_t bpp = util_format_get_blocksize(res_pfmt);
                    if (ca->resolve_row_stride_bytes < params->width * bpp ||
                        (ca->resolve_row_stride_bytes & 63u) != 0u) {
                        return NM_MALI_CSF_ERR_UNALIGNED;
                    }
                } else if (ca->resolve_tiling == NM_MALI_CSF_TILING_AFBC_16X16) {
                    if (!pan_afbc_supports_format(PAN_ARCH, res_pfmt)) return NM_MALI_CSF_ERR_UNSUPPORTED;
                } else {
                    return NM_MALI_CSF_ERR_UNSUPPORTED;
                }
                if (!init_image_2d(res_pfmt, ca->resolve_gpu_va, 0u,
                                   params->width, params->height, ca->resolve_row_stride_bytes,
                                   ca->resolve_tiling, 1u,
                                   &resolve_imgs[rti], &resolve_planes[rti], &resolve_iviews[rti])) {
                    return NM_MALI_CSF_ERR_INVALID_ARG;
                }
                rt_has_resolve[rti] = true;
            }
        }
    }

    bool has_depth_plane = false, has_depth_backing = false;
    bool has_stencil_plane = false, has_stencil_backing = false;
    struct pan_image z_img, s_img;
    struct pan_image_plane z_plane, s_plane;
    struct pan_image_view z_iview, s_iview;

    if (params->zs.enabled) {
        if (params->zs.depth_memoryless) {
            has_depth_plane = true;
        } else if (params->zs.depth_gpu_va != 0u) {
            if ((params->zs.depth_gpu_va & 63ULL) != 0ULL) return NM_MALI_CSF_ERR_UNALIGNED;
            if (params->zs.depth_tiling == NM_MALI_CSF_TILING_LINEAR && eff_samples == 1u &&
                (params->zs.depth_row_stride_bytes < params->width * 4u ||
                 (params->zs.depth_row_stride_bytes & 63u) != 0u)) {
                return NM_MALI_CSF_ERR_UNALIGNED;
            }
            if (!init_image_2d(PIPE_FORMAT_Z32_FLOAT, params->zs.depth_gpu_va, 0u,
                               params->width, params->height,
                               (eff_samples > 1u) ? 0u : params->zs.depth_row_stride_bytes,
                               params->zs.depth_tiling, eff_samples, &z_img, &z_plane, &z_iview)) {
                return NM_MALI_CSF_ERR_INVALID_ARG;
            }
            has_depth_plane = true;
            has_depth_backing = true;
        }

        if (params->zs.stencil_memoryless) {
            has_stencil_plane = true;
        } else if (params->zs.stencil_gpu_va != 0u) {
            if ((params->zs.stencil_gpu_va & 63ULL) != 0ULL) return NM_MALI_CSF_ERR_UNALIGNED;
            if (params->zs.stencil_tiling == NM_MALI_CSF_TILING_LINEAR && eff_samples == 1u &&
                (params->zs.stencil_row_stride_bytes < params->width ||
                 (params->zs.stencil_row_stride_bytes & 63u) != 0u)) {
                return NM_MALI_CSF_ERR_UNALIGNED;
            }
            if (!init_image_2d(PIPE_FORMAT_S8_UINT, params->zs.stencil_gpu_va, 0u,
                               params->width, params->height,
                               (eff_samples > 1u) ? 0u : params->zs.stencil_row_stride_bytes,
                               params->zs.stencil_tiling, eff_samples, &s_img, &s_plane, &s_iview)) {
                return NM_MALI_CSF_ERR_INVALID_ARG;
            }
            has_stencil_plane = true;
            has_stencil_backing = true;
        }
    }

    const struct pan_model *model = pan_get_model(
        hw->gpu_id, hw->gpu_variant, hw->core_count ? hw->core_count : 16u, 0xFu);
    if (!model) return NM_MALI_CSF_ERR_UNSUPPORTED;

    uint64_t sample_pos_base = params->sample_positions_gpu_va;
    int32_t rc = NM_MALI_CSF_OK;
    if (sample_pos_base == 0u) {
        rc = nm_mali_csf_emit_sample_positions(arena, &sample_pos_base);
        if (rc != NM_MALI_CSF_OK) return rc;
    }
    const enum mali_sample_pattern sample_pattern = (eff_samples == 4u)
        ? MALI_SAMPLE_PATTERN_ROTATED_4X_GRID
        : MALI_SAMPLE_PATTERN_SINGLE_SAMPLED;
    uint64_t sample_pos_ptr = sample_pos_base + pan_sample_positions_offset(sample_pattern);

    struct pan_fb_bbox fb_bbox = pan_fb_bbox_from_xywh(0u, 0u, params->width, params->height);
    struct pan_fb_layout fb_layout;
    memset(&fb_layout, 0, sizeof(fb_layout));
    fb_layout.width_px = params->width;
    fb_layout.height_px = params->height;
    fb_layout.render_area_px = fb_bbox;
    fb_layout.tiling_area_px = fb_bbox;
    fb_layout.sample_count = (uint8_t)eff_samples;
    fb_layout.rt_count = (uint8_t)rt_count;
    for (uint32_t rti = 0; rti < rt_count; ++rti) {
        fb_layout.rt_formats[rti] = prep->rt_pfmts[rti];
    }
    fb_layout.z_format = has_depth_plane ? PIPE_FORMAT_Z32_FLOAT : PIPE_FORMAT_NONE;
    fb_layout.s_format = has_stencil_plane ? PIPE_FORMAT_S8_UINT : PIPE_FORMAT_NONE;
    fb_layout.tile_rt_budget_B = pan_query_optimal_tib_size(PAN_ARCH, model);
    fb_layout.tile_z_budget_B = pan_query_optimal_z_tib_size(PAN_ARCH, model);
    GENX(pan_select_fb_tile_size)(&fb_layout);

    const bool hsr_active = params->enable_hsr_prepass && pan_fb_can_pipeline_zs(&fb_layout);

    struct pan_fb_load fb_load;
    memset(&fb_load, 0, sizeof(fb_load));
    struct pan_fb_store fb_store;
    memset(&fb_store, 0, sizeof(fb_store));

    bool msaa_resolve_active = false;
    if (!params->no_color_attachments) {
        if (prep->rt_pfmts[0] != PIPE_FORMAT_NONE) {
            if (params->clear_color_enable) {
                fb_load.rts[0].in_bounds_load = PAN_FB_LOAD_CLEAR;
                fb_load.rts[0].border_load = PAN_FB_LOAD_CLEAR;
                fb_load.rts[0].always = true;
                for (int c = 0; c < 4; ++c) fb_load.rts[0].clear.color.f[c] = params->clear_rgba[c];
            } else if (params->color0_load_existing && rt_has_backing[0]) {
                fb_load.rts[0] = pan_fb_load_iview(&color_iviews[0]);
                fb_load.rts[0].always = rt_has_resolve[0];
            }
            if (rt_has_resolve[0]) {
                fb_store.rts[0] = pan_fb_store_iview(&resolve_iviews[0]);
                bool can_avg = (GENX(pan_blendable_format_from_pipe_format)(prep->rt_pfmts[0])->internal != 0u);
                fb_store.rts[0].msaa = can_avg ? PAN_FB_MSAA_COPY_AVERAGE : PAN_FB_MSAA_COPY_SAMPLE_0;
                fb_store.rts[0].always = params->clear_color_enable || params->color0_load_existing;
                msaa_resolve_active = true;
            } else if (rt_has_backing[0] && !params->color0_discard_store) {
                fb_store.rts[0] = pan_fb_store_iview(&color_iviews[0]);
                fb_store.rts[0].msaa = PAN_FB_MSAA_COPY_ALL;
                fb_store.rts[0].always = params->clear_color_enable;
            }
        }
        for (uint32_t e = 0; e < params->extra_color_count; ++e) {
            const NmMaliCsfColorAttachment *ca = &params->extra_colors[e];
            uint32_t rti = e + 1u;
            if (prep->rt_pfmts[rti] == PIPE_FORMAT_NONE) continue;
            if (ca->clear_enable) {
                fb_load.rts[rti].in_bounds_load = PAN_FB_LOAD_CLEAR;
                fb_load.rts[rti].border_load = PAN_FB_LOAD_CLEAR;
                fb_load.rts[rti].always = true;
                for (int c = 0; c < 4; ++c) fb_load.rts[rti].clear.color.f[c] = ca->clear_rgba[c];
            } else if (ca->load_existing && rt_has_backing[rti]) {
                fb_load.rts[rti] = pan_fb_load_iview(&color_iviews[rti]);
                fb_load.rts[rti].always = rt_has_resolve[rti];
            }
            if (rt_has_resolve[rti]) {
                fb_store.rts[rti] = pan_fb_store_iview(&resolve_iviews[rti]);
                bool can_avg = (GENX(pan_blendable_format_from_pipe_format)(prep->rt_pfmts[rti])->internal != 0u);
                fb_store.rts[rti].msaa = can_avg ? PAN_FB_MSAA_COPY_AVERAGE : PAN_FB_MSAA_COPY_SAMPLE_0;
                fb_store.rts[rti].always = ca->clear_enable || ca->load_existing;
                msaa_resolve_active = true;
            } else if (rt_has_backing[rti] && !ca->discard_store) {
                fb_store.rts[rti] = pan_fb_store_iview(&color_iviews[rti]);
                fb_store.rts[rti].msaa = PAN_FB_MSAA_COPY_ALL;
                fb_store.rts[rti].always = ca->clear_enable;
            }
        }
    }

    if (has_depth_plane) {
        if (params->zs.clear_depth_enable) {
            fb_load.z.in_bounds_load = PAN_FB_LOAD_CLEAR;
            fb_load.z.border_load = PAN_FB_LOAD_CLEAR;
            fb_load.z.always = true;
            fb_load.z.clear.depth = params->zs.clear_depth;
        } else if (params->zs.load_depth_existing && has_depth_backing) {
            fb_load.z = pan_fb_load_iview(&z_iview);
            fb_load.z.always = false;
        }
        if (has_depth_backing && params->zs.store_depth) {
            fb_store.zs = pan_fb_store_iview(&z_iview);
            fb_store.zs.msaa = PAN_FB_MSAA_COPY_ALL;
            fb_store.zs.always = params->zs.clear_depth_enable;
        }
    }
    if (has_stencil_plane) {
        if (params->zs.clear_stencil_enable) {
            fb_load.s.in_bounds_load = PAN_FB_LOAD_CLEAR;
            fb_load.s.border_load = PAN_FB_LOAD_CLEAR;
            fb_load.s.always = true;
            fb_load.s.clear.stencil = params->zs.clear_stencil;
        } else if (params->zs.load_stencil_existing && has_stencil_backing) {
            fb_load.s = pan_fb_load_iview(&s_iview);
            fb_load.s.always = false;
        }
        if (has_stencil_backing && params->zs.store_stencil) {
            fb_store.s = pan_fb_store_iview(&s_iview);
            fb_store.s.msaa = PAN_FB_MSAA_COPY_ALL;
            fb_store.s.always = params->zs.clear_stencil_enable;
        }
    }

    bool partial_bbox_active = false;
    {
        bool p_any_clear = params->clear_color_enable || params->zs.clear_depth_enable || params->zs.clear_stencil_enable;
        for (uint32_t pe = 0u; pe < params->extra_color_count && pe < (NM_MALI_CSF_MAX_RTS - 1u); ++pe) {
            if (params->extra_colors[pe].clear_enable) p_any_clear = true;
        }
        if (!zero_draw_pass && use_multi_draw) {
            struct pan_fb_bbox eff_p = nm_compute_effective_fb_bbox(
                params, fb_layout.tile_size_px, p_any_clear, msaa_resolve_active, &partial_bbox_active);
            if (partial_bbox_active) {
                fb_layout.render_area_px = eff_p;
                fb_layout.tiling_area_px = eff_p;
            }
        }
    }
    GENX(pan_align_fb_tiling_area)(&fb_layout, &fb_store);
    /* Clamp tiling_area_px max bounds to valid pixel indices after AFBC alignment */
    if (fb_layout.tiling_area_px.max_x >= params->width) {
        fb_layout.tiling_area_px.max_x = (uint16_t)(params->width - 1u);
    }
    if (fb_layout.tiling_area_px.max_y >= params->height) {
        fb_layout.tiling_area_px.max_y = (uint16_t)(params->height - 1u);
    }
    if (fb_layout.tiling_area_px.min_x == 0u && fb_layout.tiling_area_px.min_y == 0u &&
        fb_layout.tiling_area_px.max_x == params->width - 1u &&
        fb_layout.tiling_area_px.max_y == params->height - 1u) {
        partial_bbox_active = false;
    }

    /* Round-7: Emit native Mali v13 pre_frame_0 (color) & pre_frame_1 (Z/S) preload DCDs for MTLLoadActionLoad! */
    struct pan_fb_frame_shaders frame_shaders;
    memset(&frame_shaders, 0, sizeof(frame_shaders));
    {
        struct pan_fb_shader_key ckey;
        memset(&ckey, 0, sizeof(ckey));
        const bool need_color_preload =
            (params->preload_color_shader.code_gpu_va != 0u) &&
            GENX(pan_fb_load_shader_key_fill)(&ckey, &fb_layout, &fb_load, false);
        struct pan_fb_shader_key zkey;
        memset(&zkey, 0, sizeof(zkey));
        const bool need_zs_preload =
            (params->preload_zs_shader.code_gpu_va != 0u) &&
            GENX(pan_fb_load_shader_key_fill)(&zkey, &fb_layout, &fb_load, true);

        if (need_color_preload || need_zs_preload) {
            void *dcds_cpu = NULL;
            uint64_t dcds_gpu = 0u;
            rc = nm_mali_arena_alloc(arena, 3u * pan_size(DRAW), pan_alignment(DRAW), &dcds_cpu, &dcds_gpu);
            if (rc != NM_MALI_CSF_OK) return rc;
            struct mali_draw_packed *dcds = (struct mali_draw_packed *)dcds_cpu;
            frame_shaders.dcd_pointer = dcds_gpu;

            uint32_t active_color_mask = 0u;
            uint32_t rt_nm_fmts[NM_MALI_CSF_MAX_RTS] = {0};
            if (!params->no_color_attachments) {
                rt_nm_fmts[0] = params->color_format;
                for (uint32_t e = 0u; e < params->extra_color_count && (e + 1u) < NM_MALI_CSF_MAX_RTS; ++e) {
                    rt_nm_fmts[e + 1u] = params->extra_colors[e].format;
                }
                for (uint32_t rti = 0u; rti < rt_count; ++rti) {
                    if (prep->rt_pfmts[rti] != PIPE_FORMAT_NONE) active_color_mask |= (1u << rti);
                }
            }
            if (need_color_preload) {
                rc = emit_fb_load_dcd(arena, &fb_layout, &fb_load, &ckey,
                                      &params->preload_color_shader, active_color_mask, rt_nm_fmts, &dcds[0]);
                if (rc != NM_MALI_CSF_OK) return rc;
                frame_shaders.modes[0] = fb_load_key_always(&fb_load, &ckey)
                    ? MALI_PRE_POST_FRAME_SHADER_MODE_ALWAYS
                    : MALI_PRE_POST_FRAME_SHADER_MODE_INTERSECT;
            }
            if (need_zs_preload) {
                rc = emit_fb_load_dcd(arena, &fb_layout, &fb_load, &zkey,
                                      &params->preload_zs_shader, active_color_mask, rt_nm_fmts, &dcds[1]);
                if (rc != NM_MALI_CSF_OK) return rc;
                frame_shaders.modes[1] = MALI_PRE_POST_FRAME_SHADER_MODE_PREPASS_ALWAYS;
            }
        }
    }

    uint64_t tiler_gpu = 0u;
    if (!zero_draw_pass) {
        const uint32_t chunk_sz = params->tiler_chunk_size
            ? params->tiler_chunk_size
            : (hw->tiler_chunk_size ? hw->tiler_chunk_size : (2u * 1024u * 1024u));
        uint64_t tiler_heap_desc_gpu = params->tiler_heap_desc_gpu_va;
        if (tiler_heap_desc_gpu == 0u) {
            void *thd_cpu = NULL;
            rc = nm_mali_arena_alloc(arena, pan_size(TILER_HEAP), pan_alignment(TILER_HEAP),
                                     &thd_cpu, &tiler_heap_desc_gpu);
            if (rc != NM_MALI_CSF_OK) return rc;
            pan_cast_and_pack(thd_cpu, TILER_HEAP, cfg) {
                cfg.size = chunk_sz;
                cfg.base = params->first_heap_chunk_gpu_va;
                cfg.bottom = cfg.base + 64ULL;
                cfg.top = cfg.base + (uint64_t)chunk_sz;
            }
        }
        uint64_t geom_buf_gpu = params->geom_buf_gpu_va;
        if (geom_buf_gpu == 0u) {
            void *gb_cpu = NULL;
            rc = nm_mali_arena_alloc(arena, 64u * 1024u, 4096u, &gb_cpu, &geom_buf_gpu);
            if (rc != NM_MALI_CSF_OK) return rc;
        }

        void *tiler_cpu = NULL;
        rc = nm_mali_arena_alloc(arena, pan_size(TILER_CONTEXT), 64u, &tiler_cpu, &tiler_gpu);
        if (rc != NM_MALI_CSF_OK) return rc;

        uint32_t tiler_budget = (chunk_sz > 64u) ? (chunk_sz - 64u) : (2u * 1024u * 1024u - 64u);
        unsigned hier_mask = GENX(pan_select_tiler_hierarchy_mask)(
            fb_layout.width_px, fb_layout.height_px,
            hw->tiler_max_levels ? hw->tiler_max_levels : 8u,
            fb_layout.tile_size_px, tiler_budget);

        pan_cast_and_pack(tiler_cpu, TILER_CONTEXT, cfg) {
            cfg.hierarchy_mask = hier_mask;
            cfg.fb_width = fb_layout.width_px;
            cfg.fb_height = fb_layout.height_px;
            cfg.effective_tile_size = fb_layout.tile_size_px;
            cfg.sample_pattern = sample_pattern;
            cfg.first_provoking_vertex = !params->provoking_vertex_last;
            cfg.layer_count = 1u;
            cfg.layer_offset = 0u;
            cfg.heap = tiler_heap_desc_gpu;
            cfg.geometry_buffer = geom_buf_gpu;
            cfg.geometry_buffer_size = 64u * 1024u;
        }
    }

    struct pan_tiler_context tiler_ref = { .valhall = { .desc = tiler_gpu, .layer_offset = 0u } };
    struct pan_fb_desc_info fbd_info = {
        .fb = &fb_layout,
        .load = &fb_load,
        .store = &fb_store,
        .frame_shaders = frame_shaders,
        .sample_pos_array_pointer = sample_pos_ptr,
        .sprite_coord_origin_max_y = params->point_coord_y_flip,
        .provoking_vertex_first = !params->provoking_vertex_last,
        .allow_hsr_prepass = hsr_active,
        .force_zs_crc_ext = false,
        .layer = 0u,
        .tiler_ctx = &tiler_ref,
    };

    const bool has_zs_crc = GENX(pan_fb_needs_zs_crc_ext)(&fbd_info);
    const uint64_t zs_ext_bytes = has_zs_crc ? pan_size(ZS_CRC_EXTENSION) : 0u;
    const uint64_t fbd_block_bytes =
        pan_size(FRAMEBUFFER) + zs_ext_bytes + (uint64_t)rt_count * pan_size(RENDER_TARGET);
    void *fbd_cpu = NULL;
    uint64_t fbd_gpu = 0u;
    rc = nm_mali_arena_alloc(arena, fbd_block_bytes, 64u, &fbd_cpu, &fbd_gpu);
    if (rc != NM_MALI_CSF_OK) return rc;

    struct pan_fb_descs fb_descs = {
        .fbd = (struct mali_framebuffer_packed *)fbd_cpu,
        .zs_crc = has_zs_crc
            ? (struct mali_zs_crc_extension_packed *)((uint8_t *)fbd_cpu + pan_size(FRAMEBUFFER))
            : NULL,
        .rts = (struct mali_rgb_render_target_packed *)((uint8_t *)fbd_cpu + pan_size(FRAMEBUFFER) + zs_ext_bytes),
    };
    uint32_t fbd_flags = GENX(pan_emit_fb_desc)(&fbd_info, &fb_descs);

    prep->zero_draw_pass = zero_draw_pass;
    prep->use_multi_draw = use_multi_draw;
    prep->total_draws = use_multi_draw
        ? params->draw_count
        : (params->draw_repeat_count ? params->draw_repeat_count : 1u);
    prep->width = params->width;
    prep->height = params->height;
    prep->rt_count = rt_count;
    prep->has_depth_plane = has_depth_plane;
    prep->has_stencil_plane = has_stencil_plane;
    prep->hsr_active = hsr_active;
    prep->has_zs_crc = has_zs_crc;
    prep->sample_count = eff_samples;
    prep->msaa_resolve_active = msaa_resolve_active;
    prep->effective_tile_size = fb_layout.tile_size_px;
    prep->bbox_min_x = fb_layout.tiling_area_px.min_x;
    prep->bbox_min_y = fb_layout.tiling_area_px.min_y;
    prep->bbox_max_x = fb_layout.tiling_area_px.max_x;
    prep->bbox_max_y = fb_layout.tiling_area_px.max_y;
    prep->partial_bbox_active = partial_bbox_active;
    {
        uint32_t tw = 16u, th = 16u;
        nm_tile_dims_from_area(fb_layout.tile_size_px ? fb_layout.tile_size_px : 256u, &tw, &th);
        const uint32_t full_tx = (params->width + tw - 1u) / tw;
        const uint32_t full_ty = (params->height + th - 1u) / th;
        const uint32_t bw = (prep->bbox_max_x >= prep->bbox_min_x) ? (prep->bbox_max_x - prep->bbox_min_x + 1u) : 0u;
        const uint32_t bh = (prep->bbox_max_y >= prep->bbox_min_y) ? (prep->bbox_max_y - prep->bbox_min_y + 1u) : 0u;
        const uint32_t b_tx = (bw + tw - 1u) / tw;
        const uint32_t b_ty = (bh + th - 1u) / th;
        prep->full_fb_tile_count = full_tx * full_ty;
        prep->bbox_tile_count = b_tx * b_ty;
    }
    prep->tiler_gpu = tiler_gpu;
    prep->fbd_tagged_gpu = fbd_gpu | (uint64_t)fbd_flags;

    if (!zero_draw_pass) {
        if (use_multi_draw) {
            for (uint32_t di = 0u; di < params->draw_count; ++di) {
                const NmMaliCsfDrawCall *dc = &params->draws[di];
                enum mali_occlusion_mode m = MALI_OCCLUSION_MODE_DISABLED;
                if (!nm_oq_mode_to_mali(dc->occlusion_mode, &m)) {
                    prepared_render_pass_fini(prep);
                    return NM_MALI_CSF_ERR_INVALID_ARG;
                }
                if (m != MALI_OCCLUSION_MODE_DISABLED) {
                    if (dc->occlusion_query_va == 0ULL) {
                        prepared_render_pass_fini(prep);
                        return NM_MALI_CSF_ERR_INVALID_ARG;
                    }
                    if ((dc->occlusion_query_va & 7ULL) != 0ULL) {
                        prepared_render_pass_fini(prep);
                        return NM_MALI_CSF_ERR_UNALIGNED;
                    }
                    rc = prepared_render_pass_add_oq_va(prep, dc->occlusion_query_va);
                    if (rc != NM_MALI_CSF_OK) {
                        prepared_render_pass_fini(prep);
                        return rc;
                    }
                }
            }
        } else {
            enum mali_occlusion_mode m = MALI_OCCLUSION_MODE_DISABLED;
            if (!nm_oq_mode_to_mali(params->occlusion_mode, &m)) {
                prepared_render_pass_fini(prep);
                return NM_MALI_CSF_ERR_INVALID_ARG;
            }
            if (m != MALI_OCCLUSION_MODE_DISABLED) {
                if (params->occlusion_query_va == 0ULL) {
                    prepared_render_pass_fini(prep);
                    return NM_MALI_CSF_ERR_INVALID_ARG;
                }
                if ((params->occlusion_query_va & 7ULL) != 0ULL) {
                    prepared_render_pass_fini(prep);
                    return NM_MALI_CSF_ERR_UNALIGNED;
                }
                rc = prepared_render_pass_add_oq_va(prep, params->occlusion_query_va);
                if (rc != NM_MALI_CSF_OK) {
                    prepared_render_pass_fini(prep);
                    return rc;
                }
            }
        }
    }
    return NM_MALI_CSF_OK;
}

static int32_t emit_render_pass_vt_into_cs(NmMaliGpuArena *arena,
                                           const NmMaliCsfRenderPass *params,
                                           const NmPreparedRenderPass *prep,
                                           struct cs_builder *vtb,
                                           NmMaliCsfRenderPassOut *out_meta,
                                           uint32_t *out_dedup_hits,
                                           uint32_t *out_srt_dedup_hits,
                                           uint32_t *out_fau_dedup_hits,
                                           uint32_t *out_baked_desc_hits) {
    /* Match panvk_vX_cmd_draw.c:4740: clear-only zero-draw passes skip tiler completely! */
    if (prep->zero_draw_pass) {
        return NM_MALI_CSF_OK;
    }

    cs_move64_to(vtb, cs_sr_reg64(vtb, IDVS, TILER_CTX), prep->tiler_gpu);
    /* Match panvk_vX_cmd_draw.c:1712: pair vt_start with vt_end & finish_fragment on the tiler heap! */
    cs_vt_start(vtb, cs_now());

    NmDrawDescCache draw_cache;
    memset(&draw_cache, 0, sizeof(draw_cache));
    int32_t rc = NM_MALI_CSF_OK;

    if (prep->use_multi_draw) {
        for (uint32_t di = 0; di < params->draw_count; ++di) {
            rc = emit_single_idvs_draw(arena, vtb, params, &params->draws[di],
                                       prep->rt_count, prep->rt_pfmts, prep->rt_blends,
                                       prep->has_depth_plane, prep->has_stencil_plane,
                                       prep->hsr_active, prep->sample_count, 1u, &draw_cache, out_meta);
            if (rc != NM_MALI_CSF_OK) return rc;
        }
    } else {
        NmMaliCsfDrawCall single;
        memset(&single, 0, sizeof(single));
        single.vs = params->vs;
        single.fs = params->fs;
        single.vs_bindings = params->vs_bindings;
        single.fs_bindings = params->fs_bindings;
        single.primitive = params->primitive;
        single.vertex_count = params->vertex_count;
        single.instance_count = params->instance_count;
        single.first_vertex = params->first_vertex;
        single.base_instance = params->base_instance;
        single.index_type = params->index_type;
        single.index_buffer_gpu_va = params->index_buffer_gpu_va;
        single.index_buffer_size_bytes = params->index_buffer_size_bytes;
        single.index_offset = params->index_offset;
        single.cull_front = params->cull_front;
        single.cull_back = params->cull_back;
        single.front_face_cw = params->front_face_cw;
        single.use_custom_scissor = params->use_custom_scissor;
        single.scissor_x = params->scissor_x;
        single.scissor_y = params->scissor_y;
        single.scissor_w = params->scissor_w;
        single.scissor_h = params->scissor_h;
        single.use_custom_viewport = params->use_custom_viewport;
        single.vp_origin_x = params->vp_origin_x;
        single.vp_origin_y = params->vp_origin_y;
        single.vp_width = params->vp_width;
        single.vp_height = params->vp_height;
        single.vp_znear = params->vp_znear;
        single.vp_zfar = params->vp_zfar;
        single.has_blend_const = params->has_blend_const;
        for (int c = 0; c < 4; ++c) single.blend_const_rgba[c] = params->blend_const_rgba[c];
        single.occlusion_mode = params->occlusion_mode;
        single.occlusion_query_va = params->occlusion_query_va;
        rc = emit_single_idvs_draw(arena, vtb, params, &single,
                                   prep->rt_count, prep->rt_pfmts, prep->rt_blends,
                                   prep->has_depth_plane, prep->has_stencil_plane,
                                   prep->hsr_active, prep->sample_count, prep->total_draws, &draw_cache, out_meta);
        if (rc != NM_MALI_CSF_OK) return rc;
    }

    cs_finish_tiling(vtb);
    cs_vt_end(vtb, cs_defer_indirect());
    cs_wait_slot(vtb, NM_SB_ITER_0);
    cs_wait_slot(vtb, NM_SB_DEFERRED_SYNC);
    if (out_dedup_hits) *out_dedup_hits += draw_cache.dedup_hits;
    if (out_srt_dedup_hits) *out_srt_dedup_hits += draw_cache.srt_dedup_hits;
    if (out_fau_dedup_hits) *out_fau_dedup_hits += draw_cache.fau_dedup_hits;
    if (out_baked_desc_hits) *out_baked_desc_hits += draw_cache.baked_desc_hits;
    return NM_MALI_CSF_OK;
}

static void emit_host_visible_cache_flush(struct cs_builder *b);
static void emit_intra_batch_cache_flush(struct cs_builder *b);

static void emit_render_pass_frag_into_cs(const NmPreparedRenderPass *prep,
                                          struct cs_builder *fb_cs) {
    /* M4 #87: Zero each distinct targeted occlusion query slot ONCE before RUN_FRAGMENT
     * (leaving untouched offsets in the visibilityResultBuffer completely intact). */
    if (!prep->zero_draw_pass && prep->oq_clear_count > 0u) {
        struct cs_index oq_zero = cs_reg64(fb_cs, 72);
        struct cs_index oq_addr = cs_reg64(fb_cs, 74);
        cs_move64_to(fb_cs, oq_zero, 0ULL);
        for (uint32_t oi = 0u; oi < prep->oq_clear_count; ++oi) {
            cs_move64_to(fb_cs, oq_addr, prep->oq_clear_vas[oi]);
            cs_store64(fb_cs, oq_zero, oq_addr, 0);
        }
        cs_flush_stores(fb_cs);
    }

    struct mali_scissor_packed fb_bbox_packed;
    pan_pack(&fb_bbox_packed, SCISSOR, cfg) {
        cfg.scissor_minimum_x = prep->bbox_min_x;
        cfg.scissor_minimum_y = prep->bbox_min_y;
        cfg.scissor_maximum_x = prep->bbox_max_x;
        cfg.scissor_maximum_y = prep->bbox_max_y;
    }

    cs_move64_to(fb_cs, cs_sr_reg64(fb_cs, FRAGMENT, FBD_POINTER), prep->fbd_tagged_gpu);
    cs_move32_to(fb_cs, cs_sr_reg32(fb_cs, FRAGMENT, BBOX_MIN), fb_bbox_packed.opaque[0]);
    cs_move32_to(fb_cs, cs_sr_reg32(fb_cs, FRAGMENT, BBOX_MAX), fb_bbox_packed.opaque[1]);

    cs_run_fragment(fb_cs, false, MALI_TILE_RENDER_ORDER_Z_ORDER);

    /* Match panvk_vX_cmd_draw.c:5187: zero-draw clear-only passes have td_count == 0 -> NO finish_fragment! */
    if (prep->zero_draw_pass) {
        cs_wait_slot(fb_cs, NM_SB_ITER_0);
        return;
    }

    struct cs_index tiler_ptr = cs_reg64(fb_cs, 58);
    struct cs_index completed_all = cs_reg_tuple(fb_cs, 68, 4);
    struct cs_index completed_top = cs_reg64(fb_cs, 68);
    struct cs_index completed_bot = cs_reg64(fb_cs, 70);
    cs_move64_to(fb_cs, tiler_ptr, prep->tiler_gpu);
    cs_load_to(fb_cs, completed_all, tiler_ptr, BITFIELD_MASK(4), 40);
    cs_flush_loads(fb_cs);
    cs_finish_fragment(fb_cs, true, completed_top, completed_bot, cs_defer_indirect());
    cs_wait_slot(fb_cs, NM_SB_ITER_0);
    cs_wait_slot(fb_cs, NM_SB_DEFERRED_SYNC);

    /* Flush LSC/L2 so hardware OQ accumulations are visible in DRAM for COHERENCY_NONE CPU readback. */
    if (prep->oq_clear_count > 0u) {
        emit_host_visible_cache_flush(fb_cs);
    }
}

static int g_nm_intra_l2_flush_override = -1;
static int g_nm_intra_l2_flush_env_cached = -1;

void nm_mali_csf_set_intra_l2_flush_override(int mode) {
    __atomic_store_n(&g_nm_intra_l2_flush_override, mode, __ATOMIC_RELEASE);
    if (mode < 0) {
        __atomic_store_n(&g_nm_intra_l2_flush_env_cached, -1, __ATOMIC_RELEASE);
    }
}

static bool nm_mali_intra_l2_flush_enabled(void) {
    const int ov = __atomic_load_n(&g_nm_intra_l2_flush_override, __ATOMIC_ACQUIRE);
    if (ov >= 0) return ov != 0;
    int cached = __atomic_load_n(&g_nm_intra_l2_flush_env_cached, __ATOMIC_ACQUIRE);
    if (cached < 0) {
        const char *env = getenv("NM_MALI_INTRA_L2_FLUSH");
        cached = (env && env[0] == '1') ? 1 : 0;
        __atomic_store_n(&g_nm_intra_l2_flush_env_cached, cached, __ATOMIC_RELEASE);
    }
    return cached != 0;
}

static void emit_host_visible_cache_flush(struct cs_builder *b) {
    struct cs_index flush_id_reg = cs_reg32(b, 64);
    cs_move32_to(b, flush_id_reg, 0u);
    cs_flush_caches(b,
                    MALI_CS_FLUSH_MODE_CLEAN_AND_INVALIDATE,
                    MALI_CS_FLUSH_MODE_CLEAN_AND_INVALIDATE,
                    MALI_CS_OTHER_FLUSH_MODE_INVALIDATE,
                    flush_id_reg,
                    cs_defer(0u, NM_SB_DEFERRED_FLUSH));
    cs_wait_slot(b, NM_SB_DEFERRED_FLUSH);
}

/* Wave 3.0c P1-4 (official Mesa PanVK panvk_vX_cmd_buffer.c:345-391):
 * Unified L2 is coherent across all Valhall v13 GPU cores/tiler/tilebuffer; intra-batch
 * GPU->GPU barriers flush LSC + invalidate RO L1 caches (OTHER) while keeping the 4 MB L2 hot.
 * Escape hatch: NM_MALI_INTRA_L2_FLUSH=1 restores full L2 CLEAN_AND_INVALIDATE.
 * Host visibility at batch end remains guaranteed by KMD pre/post-submit L2+LSC flushes. */
static void emit_intra_batch_cache_flush(struct cs_builder *b) {
    if (nm_mali_intra_l2_flush_enabled()) {
        emit_host_visible_cache_flush(b);
        return;
    }
    struct cs_index flush_id_reg = cs_reg32(b, 64);
    cs_move32_to(b, flush_id_reg, 0u);
    cs_flush_caches(b,
                    MALI_CS_FLUSH_MODE_NONE,
                    MALI_CS_FLUSH_MODE_CLEAN_AND_INVALIDATE,
                    MALI_CS_OTHER_FLUSH_MODE_INVALIDATE,
                    flush_id_reg,
                    cs_defer(0u, NM_SB_DEFERRED_FLUSH));
    cs_wait_slot(b, NM_SB_DEFERRED_FLUSH);
}

int32_t nm_mali_csf_emit_render_pass_cs(NmMaliGpuArena *arena,
                                        const NmMaliCsfHwProps *hw,
                                        const NmMaliCsfRenderPass *params,
                                        NmMaliCsfRenderPassOut *out) {
    g_csf_last_err[0] = '\0';
    if (!arena || !hw || !params || !out) {
        return NM_MALI_CSF_ERR_INVALID_ARG;
    }
    memset(out, 0, sizeof(*out));

    NmPreparedRenderPass prep;
    int32_t rc = prepare_render_pass_descs(arena, hw, params, &prep);
    if (rc != NM_MALI_CSF_OK) return rc;

    const uint32_t vt_cap_qwords = prep.use_multi_draw
        ? (64u + params->draw_count * 84u)
        : (148u + prep.total_draws * 4u);
    void *vt_cs_cpu = NULL;
    uint64_t vt_cs_gpu = 0u;
    rc = nm_mali_arena_alloc(arena, (uint64_t)vt_cap_qwords * sizeof(uint64_t), 64u, &vt_cs_cpu, &vt_cs_gpu);
    if (rc != NM_MALI_CSF_OK) {
        prepared_render_pass_fini(&prep);
        return rc;
    }

    struct cs_builder_conf cs_conf = {
        .nr_registers = (uint8_t)(hw->cs_reg_count ? hw->cs_reg_count : NM_MALI_CSF_REG_COUNT_V13),
        .nr_kernel_registers = (uint8_t)MAX2(hw->unpreserved_cs_reg_count, 4u),
        .compute_ep_limit = nm_compute_ep_limit(hw),
        .ls_sb_slot = NM_SB_LS,
    };
    struct cs_buffer vt_buf = { .cpu = (uint64_t *)vt_cs_cpu, .gpu = vt_cs_gpu, .capacity = vt_cap_qwords };
    struct cs_builder vtb;
    cs_builder_init(&vtb, &cs_conf, vt_buf);

    if (params->emit_scoreboard_init) {
        emit_v13_scoreboard_init(&vtb);
    }
    uint32_t dedup_hits = 0u, srt_dedup_hits = 0u, fau_dedup_hits = 0u, baked_desc_hits = 0u;
    if (!prep.zero_draw_pass) {
        cs_req_res(&vtb, CS_IDVS_RES | CS_TILER_RES);

        struct cs_index heap_reg = cs_reg64(&vtb, 66);
        cs_move64_to(&vtb, heap_reg, params->tiler_heap_ctx_gpu_va);
        cs_heap_set(&vtb, heap_reg);

        rc = emit_render_pass_vt_into_cs(arena, params, &prep, &vtb, out,
                                         &dedup_hits, &srt_dedup_hits, &fau_dedup_hits, &baked_desc_hits);
        if (rc != NM_MALI_CSF_OK) {
            cs_builder_fini(&vtb);
            prepared_render_pass_fini(&prep);
            return rc;
        }
    }
    cs_req_res(&vtb, 0u);
    cs_end(&vtb);

    bool vt_valid = cs_is_valid(&vtb);
    uint32_t vt_bytes = cs_root_chunk_size(&vtb);
    cs_builder_fini(&vtb);
    if (!vt_valid || vt_bytes == 0u || (vt_bytes & 7u) != 0u) {
        prepared_render_pass_fini(&prep);
        return NM_MALI_CSF_ERR_CS_INVALID;
    }

    const uint32_t frag_cap_qwords = 64u + (prep.oq_clear_count ? (16u + prep.oq_clear_count * 4u) : 0u);
    void *frag_cs_cpu = NULL;
    uint64_t frag_cs_gpu = 0u;
    rc = nm_mali_arena_alloc(arena, (uint64_t)frag_cap_qwords * sizeof(uint64_t), 64u, &frag_cs_cpu, &frag_cs_gpu);
    if (rc != NM_MALI_CSF_OK) {
        prepared_render_pass_fini(&prep);
        return rc;
    }

    struct cs_buffer frag_buf = { .cpu = (uint64_t *)frag_cs_cpu, .gpu = frag_cs_gpu, .capacity = frag_cap_qwords };
    struct cs_builder fb_cs;
    cs_builder_init(&fb_cs, &cs_conf, frag_buf);

    if (params->emit_scoreboard_init) {
        emit_v13_scoreboard_init(&fb_cs);
    }
    cs_req_res(&fb_cs, CS_FRAG_RES);

    if (!prep.zero_draw_pass) {
        struct cs_index frag_heap_reg = cs_reg64(&fb_cs, 66);
        cs_move64_to(&fb_cs, frag_heap_reg, params->tiler_heap_ctx_gpu_va);
        cs_heap_set(&fb_cs, frag_heap_reg);
    }

    emit_render_pass_frag_into_cs(&prep, &fb_cs);
    cs_req_res(&fb_cs, 0u);
    cs_end(&fb_cs);

    bool frag_valid = cs_is_valid(&fb_cs);
    uint32_t frag_bytes = cs_root_chunk_size(&fb_cs);
    cs_builder_fini(&fb_cs);
    if (!frag_valid || frag_bytes == 0u || (frag_bytes & 7u) != 0u) {
        prepared_render_pass_fini(&prep);
        return NM_MALI_CSF_ERR_CS_INVALID;
    }

    out->vt_cs_gpu_va = vt_cs_gpu;
    out->vt_cs_bytes = vt_bytes;
    out->frag_cs_gpu_va = frag_cs_gpu;
    out->frag_cs_bytes = frag_bytes;
    out->tiler_ctx_gpu_va = prep.tiler_gpu;
    out->fbd_tagged_gpu_va = prep.fbd_tagged_gpu;
    out->effective_tile_size = prep.effective_tile_size;
    out->rt_count = prep.rt_count;
    out->has_zs_crc_ext = prep.has_zs_crc;
    out->emitted_draw_count = prep.total_draws;
    out->hsr_prepass_active = prep.hsr_active;
    out->dedup_desc_hits = dedup_hits;
    out->srt_dedup_hits = srt_dedup_hits;
    out->fau_dedup_hits = fau_dedup_hits;
    out->baked_desc_hits = baked_desc_hits;
    out->sample_count = prep.sample_count;
    out->msaa_resolve_active = prep.msaa_resolve_active;
    out->partial_bbox_active = prep.partial_bbox_active;
    out->bbox_tile_count = prep.bbox_tile_count;
    out->full_fb_tile_count = prep.full_fb_tile_count;
    prepared_render_pass_fini(&prep);
    return NM_MALI_CSF_OK;
}

int32_t nm_mali_csf_emit_batch_cs(NmMaliGpuArena *arena,
                                  const NmMaliCsfHwProps *hw,
                                  const NmMaliCsfBatchParams *params,
                                  NmMaliCsfBatchOut *out) {
    g_csf_last_err[0] = '\0';
    if (!arena || !hw || !params || !out || !params->ops || params->op_count == 0u) {
        return NM_MALI_CSF_ERR_INVALID_ARG;
    }
    memset(out, 0, sizeof(*out));

    bool has_non_zero_render = false;
    uint64_t initial_heap_ctx = params->tiler_heap_ctx_gpu_va;
    uint64_t total_qwords = 64u; /* prologue + scoreboard init + epilogue + REQ_RESOURCE(0) */

    for (uint32_t i = 0u; i < params->op_count; ++i) {
        const NmMaliCsfBatchOp *op = &params->ops[i];
        if (i > 0u) total_qwords += 8u; /* intra-batch FLUSH_CACHE2 + WAIT */
        if (op->kind == NM_MALI_CSF_BATCH_COMPUTE) {
            if (!op->u.compute || !op->u.compute->shader) return NM_MALI_CSF_ERR_INVALID_ARG;
            const uint32_t reps = op->u.compute->repeat_count ? op->u.compute->repeat_count : 1u;
            total_qwords += 52u + (uint64_t)reps * 4u;
        } else if (op->kind == NM_MALI_CSF_BATCH_RENDER_PASS) {
            const NmMaliCsfRenderPass *rp = op->u.render_pass;
            if (!rp) return NM_MALI_CSF_ERR_INVALID_ARG;
            const bool zero_draw = (rp->allow_zero_draws && rp->draw_count == 0u && !rp->vs && !rp->fs);
            if (!zero_draw) {
                has_non_zero_render = true;
                if (initial_heap_ctx == 0u) initial_heap_ctx = rp->tiler_heap_ctx_gpu_va;
            }
            const bool multi = zero_draw || (rp->draws != NULL && rp->draw_count > 0u);
            const uint32_t draws = multi ? rp->draw_count : (rp->draw_repeat_count ? rp->draw_repeat_count : 1u);
            uint32_t oq_active_draws = 0u;
            if (!zero_draw) {
                if (multi) {
                    for (uint32_t di = 0u; di < rp->draw_count; ++di) {
                        if (rp->draws[di].occlusion_mode != NM_MALI_CSF_OQ_DISABLED) ++oq_active_draws;
                    }
                } else if (rp->occlusion_mode != NM_MALI_CSF_OQ_DISABLED) {
                    oq_active_draws = 1u;
                }
            }
            const uint64_t oq_extra = oq_active_draws ? (16u + (uint64_t)oq_active_draws * 4u) : 0u;
            /* Per-phase REQ_RESOURCE + VT draws + vt_start/FINISH_TILING/VT_END + OQ clear/flush + Fragment + HEAP_SET */
            total_qwords += (multi ? (144u + (uint64_t)draws * 84u) : (212u + (uint64_t)draws * 4u)) + oq_extra;
        } else {
            return NM_MALI_CSF_ERR_INVALID_ARG;
        }
    }

    if (has_non_zero_render && initial_heap_ctx == 0u) {
        return NM_MALI_CSF_ERR_INVALID_ARG;
    }
    if (total_qwords > (UINT32_MAX / sizeof(uint64_t))) {
        return NM_MALI_CSF_ERR_OOM;
    }

    void *cs_cpu = NULL;
    uint64_t cs_gpu = 0u;
    int32_t rc = nm_mali_arena_alloc(arena, total_qwords * sizeof(uint64_t), 64u, &cs_cpu, &cs_gpu);
    if (rc != NM_MALI_CSF_OK) return rc;

    struct cs_builder_conf cs_conf = {
        .nr_registers = (uint8_t)(hw->cs_reg_count ? hw->cs_reg_count : NM_MALI_CSF_REG_COUNT_V13),
        .nr_kernel_registers = (uint8_t)MAX2(hw->unpreserved_cs_reg_count, 4u),
        .compute_ep_limit = nm_compute_ep_limit(hw),
        .ls_sb_slot = NM_SB_LS,
    };
    struct cs_buffer root_cs = {
        .cpu = (uint64_t *)cs_cpu,
        .gpu = cs_gpu,
        .capacity = (uint32_t)total_qwords,
    };
    struct cs_builder b;
    cs_builder_init(&b, &cs_conf, root_cs);

    if (params->emit_scoreboard_init) {
        emit_v13_scoreboard_init(&b);
    }

    /* Deadlock-free per-phase endpoint acquisition:
     * NEVER hold multiple disjoint endpoint classes (Compute vs IDVS|Tiler vs Fragment) at once,
     * and ALWAYS release with cs_req_res(&b, 0u) before cs_end so concurrent resident CSGs on
     * XringMaliCsfOpt cannot Coffman-deadlock on blk=0x5 (CS_STATUS_BLOCKED_REASON_REASON_RESOURCE). */
    uint32_t cur_res_mask = 0u;
    uint64_t cur_heap_ctx = 0u;

    for (uint32_t i = 0u; i < params->op_count; ++i) {
        const NmMaliCsfBatchOp *op = &params->ops[i];
        if (i > 0u && !op->skip_pre_flush) {
            emit_intra_batch_cache_flush(&b);
            out->intra_flush_count++;
        }

        if (op->kind == NM_MALI_CSF_BATCH_COMPUTE) {
            if (cur_res_mask != CS_COMPUTE_RES) {
                cs_req_res(&b, CS_COMPUTE_RES);
                cur_res_mask = CS_COMPUTE_RES;
            }
            rc = emit_compute_into_cs(arena, hw, op->u.compute, &b, NULL);
            if (rc != NM_MALI_CSF_OK) {
                cs_builder_fini(&b);
                return rc;
            }
            out->compute_op_count++;
        } else {
            const NmMaliCsfRenderPass *rp = op->u.render_pass;
            NmPreparedRenderPass prep;
            rc = prepare_render_pass_descs(arena, hw, rp, &prep);
            if (rc != NM_MALI_CSF_OK) {
                cs_builder_fini(&b);
                return rc;
            }
            if (!prep.zero_draw_pass) {
                const uint32_t vt_res = CS_IDVS_RES | CS_TILER_RES;
                if (cur_res_mask != vt_res) {
                    cs_req_res(&b, vt_res);
                    cur_res_mask = vt_res;
                }
                const uint64_t eff_heap = rp->tiler_heap_ctx_gpu_va ? rp->tiler_heap_ctx_gpu_va : initial_heap_ctx;
                if (eff_heap != 0u && eff_heap != cur_heap_ctx) {
                    struct cs_index heap_reg = cs_reg64(&b, 66);
                    cs_move64_to(&b, heap_reg, eff_heap);
                    cs_heap_set(&b, heap_reg);
                    cur_heap_ctx = eff_heap;
                }
                rc = emit_render_pass_vt_into_cs(arena, rp, &prep, &b, NULL, &out->dedup_desc_hits, &out->srt_dedup_hits, &out->fau_dedup_hits, &out->baked_desc_hits);
                if (rc != NM_MALI_CSF_OK) {
                    prepared_render_pass_fini(&prep);
                    cs_builder_fini(&b);
                    return rc;
                }
            }
            if (cur_res_mask != CS_FRAG_RES) {
                cs_req_res(&b, CS_FRAG_RES);
                cur_res_mask = CS_FRAG_RES;
            }
            emit_render_pass_frag_into_cs(&prep, &b);

            out->render_pass_count++;
            out->total_draw_count += prep.total_draws;
            if (prep.hsr_active) out->hsr_pass_count++;
            if (rp->no_color_attachments) out->no_attachment_pass_count++;
            if (prep.partial_bbox_active) {
                out->partial_bbox_pass_count++;
                if (prep.full_fb_tile_count > prep.bbox_tile_count) {
                    out->partial_bbox_tiles_saved += (uint64_t)(prep.full_fb_tile_count - prep.bbox_tile_count);
                }
            }
            prepared_render_pass_fini(&prep);
        }
    }

    if (cur_res_mask != 0u) {
        cs_req_res(&b, 0u);
    }
    cs_end(&b);
    bool valid = cs_is_valid(&b);
    uint32_t cs_bytes = cs_root_chunk_size(&b);
    cs_builder_fini(&b);
    if (!valid || cs_bytes == 0u || (cs_bytes & 7u) != 0u) {
        return NM_MALI_CSF_ERR_CS_INVALID;
    }

    out->cs_gpu_va = cs_gpu;
    out->cs_bytes = cs_bytes;
    return NM_MALI_CSF_OK;
}

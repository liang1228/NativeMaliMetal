// SPDX-License-Identifier: MIT
/*
 * Stage-10 NativeMaliMetal Phase 2–4: Native Mali CSF v13 (Immortalis-G925 / PAN_ARCH=13)
 * Hardware Descriptor & Command Stream Emitter Public C11/C++20 ABI.
 *
 * Pure C11 core directly backed by Mesa panfrost genxml v13 (v13_pack.h, cs_builder.h,
 * libpan-arch-v13.a). Zero Vulkan, zero PanVK, zero metal2vulkan, zero Rust FFI.
 */
#ifndef NM_MALI_CSF_H
#define NM_MALI_CSF_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NM_MALI_CSF_GPU_ID_VIOLIN_G925   0xD8300015u
#define NM_MALI_CSF_VARIANT_VIOLIN_G925  4u
#define NM_MALI_CSF_ARCH_G925            13u
#define NM_MALI_CSF_REG_COUNT_V13        128u
#define NM_MALI_CSF_KERN_REG_COUNT_V13   4u
#define NM_MALI_CSF_MAX_RTS              4u
#define NM_MALI_CSF_SRT_DUMMY_SAMPLER_SLOT 255u

/* Stage enum matching NM_AIR_STAGE_* (air_to_nir_cabi.h) */
enum NmMaliCsfStage {
    NM_MALI_CSF_STAGE_VERTEX   = 0,
    NM_MALI_CSF_STAGE_FRAGMENT = 1,
    NM_MALI_CSF_STAGE_COMPUTE  = 2,
    NM_MALI_CSF_STAGE_UNKNOWN  = 255,
};

/* Pixel format enum for linear/AFBC textures, render targets, and depth/stencil planes */
enum NmMaliCsfFormat {
    NM_MALI_CSF_FMT_NONE                   = 0,
    NM_MALI_CSF_FMT_RGBA8_UNORM            = 1,
    NM_MALI_CSF_FMT_BGRA8_UNORM            = 2,
    NM_MALI_CSF_FMT_BGRA8_SRGB             = 3,
    NM_MALI_CSF_FMT_RGBA16_FLOAT           = 4,
    NM_MALI_CSF_FMT_RGBA8_SRGB             = 5,
    NM_MALI_CSF_FMT_R8_UNORM               = 6,
    NM_MALI_CSF_FMT_R32_FLOAT              = 7,
    NM_MALI_CSF_FMT_R32_UINT               = 8,
    NM_MALI_CSF_FMT_DEPTH32_FLOAT          = 9,
    NM_MALI_CSF_FMT_STENCIL8               = 10,
    NM_MALI_CSF_FMT_DEPTH32_FLOAT_STENCIL8 = 11, /* Dual-plane on Valhall v13: Z32F + S8 */
    /* Phase 4b desktop formats (QuartzCore / CoreImage / RenderBox / CoreUI / IconRendering) */
    NM_MALI_CSF_FMT_A8_UNORM               = 12,
    NM_MALI_CSF_FMT_R8_SNORM               = 13,
    NM_MALI_CSF_FMT_R8_UINT                = 14,
    NM_MALI_CSF_FMT_R8_SINT                = 15,
    NM_MALI_CSF_FMT_R16_UNORM              = 16,
    NM_MALI_CSF_FMT_R16_FLOAT              = 17,
    NM_MALI_CSF_FMT_R16_UINT               = 18,
    NM_MALI_CSF_FMT_R16_SINT               = 19,
    NM_MALI_CSF_FMT_RG8_UNORM              = 20,
    NM_MALI_CSF_FMT_RG8_SNORM              = 21,
    NM_MALI_CSF_FMT_RG8_UINT               = 22,
    NM_MALI_CSF_FMT_RG8_SINT               = 23,
    NM_MALI_CSF_FMT_RG16_FLOAT             = 24,
    NM_MALI_CSF_FMT_RG16_UNORM             = 25,
    NM_MALI_CSF_FMT_RGB10A2_UNORM          = 26,
    NM_MALI_CSF_FMT_BGR10A2_UNORM          = 27,
    NM_MALI_CSF_FMT_RG11B10_FLOAT          = 28,
    NM_MALI_CSF_FMT_RGBA8_SNORM            = 29,
    NM_MALI_CSF_FMT_RGBA8_UINT             = 30,
    NM_MALI_CSF_FMT_RGBA8_SINT             = 31,
    NM_MALI_CSF_FMT_R32_SINT               = 32,
    NM_MALI_CSF_FMT_RG32_FLOAT             = 33,
    NM_MALI_CSF_FMT_RGBA16_UNORM           = 34,
    NM_MALI_CSF_FMT_RGBA32_FLOAT           = 35,
    NM_MALI_CSF_FMT_RGBA32_UINT            = 36,
    NM_MALI_CSF_FMT_DEPTH16_UNORM          = 37,
    NM_MALI_CSF_FMT_B5G6R5_UNORM           = 38,
    /* Phase 6 3D & game formats (HDR, 16/32b SNORM/UINT/SINT, D24S8/X32S8, ASTC, ETC2/EAC, BC1-7) */
    NM_MALI_CSF_FMT_RGB9E5_FLOAT           = 39,
    NM_MALI_CSF_FMT_R16_SNORM              = 40,
    NM_MALI_CSF_FMT_RG16_SNORM             = 41,
    NM_MALI_CSF_FMT_RG16_UINT              = 42,
    NM_MALI_CSF_FMT_RG16_SINT              = 43,
    NM_MALI_CSF_FMT_RG32_UINT              = 44,
    NM_MALI_CSF_FMT_RG32_SINT              = 45,
    NM_MALI_CSF_FMT_RGBA16_SNORM           = 46,
    NM_MALI_CSF_FMT_RGBA16_UINT            = 47,
    NM_MALI_CSF_FMT_RGBA16_SINT            = 48,
    NM_MALI_CSF_FMT_RGBA32_SINT            = 49,
    NM_MALI_CSF_FMT_DEPTH24_UNORM_STENCIL8 = 50, /* Dual-plane Z32F + S8 on Valhall v13 */
    NM_MALI_CSF_FMT_X32_STENCIL8           = 51, /* Stencil8 view of combined Depth/Stencil */
    NM_MALI_CSF_FMT_ASTC_4X4_LDR           = 52,
    NM_MALI_CSF_FMT_ASTC_4X4_SRGB          = 53,
    NM_MALI_CSF_FMT_ASTC_5X5_LDR           = 54,
    NM_MALI_CSF_FMT_ASTC_5X5_SRGB          = 55,
    NM_MALI_CSF_FMT_ASTC_6X6_LDR           = 56,
    NM_MALI_CSF_FMT_ASTC_6X6_SRGB          = 57,
    NM_MALI_CSF_FMT_ASTC_8X8_LDR           = 58,
    NM_MALI_CSF_FMT_ASTC_8X8_SRGB          = 59,
    NM_MALI_CSF_FMT_ASTC_10X10_LDR         = 60,
    NM_MALI_CSF_FMT_ASTC_10X10_SRGB        = 61,
    NM_MALI_CSF_FMT_ASTC_12X12_LDR         = 62,
    NM_MALI_CSF_FMT_ASTC_12X12_SRGB        = 63,
    NM_MALI_CSF_FMT_EAC_R11_UNORM          = 64,
    NM_MALI_CSF_FMT_EAC_R11_SNORM          = 65,
    NM_MALI_CSF_FMT_EAC_RG11_UNORM         = 66,
    NM_MALI_CSF_FMT_EAC_RG11_SNORM         = 67,
    NM_MALI_CSF_FMT_ETC2_RGB8              = 68,
    NM_MALI_CSF_FMT_ETC2_RGB8_SRGB         = 69,
    NM_MALI_CSF_FMT_ETC2_RGB8A1            = 70,
    NM_MALI_CSF_FMT_ETC2_RGB8A1_SRGB       = 71,
    NM_MALI_CSF_FMT_EAC_RGBA8              = 72,
    NM_MALI_CSF_FMT_EAC_RGBA8_SRGB         = 73,
    NM_MALI_CSF_FMT_BC1_RGBA               = 74,
    NM_MALI_CSF_FMT_BC1_RGBA_SRGB          = 75,
    NM_MALI_CSF_FMT_BC3_RGBA               = 76,
    NM_MALI_CSF_FMT_BC3_RGBA_SRGB          = 77,
    NM_MALI_CSF_FMT_BC5_RG_UNORM           = 78,
    NM_MALI_CSF_FMT_BC7_RGBA               = 79,
    NM_MALI_CSF_FMT_BC7_RGBA_SRGB          = 80,
    NM_MALI_CSF_FMT_R8_SRGB                = 81,
    NM_MALI_CSF_FMT_RG8_SRGB               = 82,
    NM_MALI_CSF_FMT_ABGR4_UNORM            = 83,
    NM_MALI_CSF_FMT_BGR5A1_UNORM           = 84,
    NM_MALI_CSF_FMT_RGB10A2_UINT           = 85,
    /* Full ASTC 2D non-square LDR/sRGB + ASTC 4x4 HDR + BC2/BC4/BC5_SNORM/BC6H for ImageIO ATX & MTLTextureLayout */
    NM_MALI_CSF_FMT_ASTC_5X4_LDR           = 86,
    NM_MALI_CSF_FMT_ASTC_5X4_SRGB          = 87,
    NM_MALI_CSF_FMT_ASTC_6X5_LDR           = 88,
    NM_MALI_CSF_FMT_ASTC_6X5_SRGB          = 89,
    NM_MALI_CSF_FMT_ASTC_8X5_LDR           = 90,
    NM_MALI_CSF_FMT_ASTC_8X5_SRGB          = 91,
    NM_MALI_CSF_FMT_ASTC_8X6_LDR           = 92,
    NM_MALI_CSF_FMT_ASTC_8X6_SRGB          = 93,
    NM_MALI_CSF_FMT_ASTC_10X5_LDR          = 94,
    NM_MALI_CSF_FMT_ASTC_10X5_SRGB         = 95,
    NM_MALI_CSF_FMT_ASTC_10X6_LDR          = 96,
    NM_MALI_CSF_FMT_ASTC_10X6_SRGB         = 97,
    NM_MALI_CSF_FMT_ASTC_10X8_LDR          = 98,
    NM_MALI_CSF_FMT_ASTC_10X8_SRGB         = 99,
    NM_MALI_CSF_FMT_ASTC_12X10_LDR         = 100,
    NM_MALI_CSF_FMT_ASTC_12X10_SRGB        = 101,
    NM_MALI_CSF_FMT_ASTC_4X4_HDR           = 102,
    NM_MALI_CSF_FMT_BC2_RGBA               = 103,
    NM_MALI_CSF_FMT_BC2_RGBA_SRGB          = 104,
    NM_MALI_CSF_FMT_BC4_R_UNORM            = 105,
    NM_MALI_CSF_FMT_BC4_R_SNORM            = 106,
    NM_MALI_CSF_FMT_BC5_RG_SNORM           = 107,
    NM_MALI_CSF_FMT_BC6H_RGB_FLOAT         = 108,
    NM_MALI_CSF_FMT_BC6H_RGB_UFLOAT        = 109,
    NM_MALI_CSF_FMT_A1BGR5_UNORM           = 110,
};

/* Texture view channel swizzle values matching Apple MTLTextureSwizzle (0..5). */
enum NmMaliCsfSwizzle {
    NM_MALI_CSF_SWIZZLE_ZERO = 0,
    NM_MALI_CSF_SWIZZLE_ONE  = 1,
    NM_MALI_CSF_SWIZZLE_R    = 2,
    NM_MALI_CSF_SWIZZLE_G    = 3,
    NM_MALI_CSF_SWIZZLE_B    = 4,
    NM_MALI_CSF_SWIZZLE_A    = 5,
};

/* Texture dimensionality (zero-init => 2D) */
enum NmMaliCsfTexDim {
    NM_MALI_CSF_TEX_2D       = 0,
    NM_MALI_CSF_TEX_1D       = 1,
    NM_MALI_CSF_TEX_3D       = 2,
    NM_MALI_CSF_TEX_CUBE     = 3,
    NM_MALI_CSF_TEX_2D_ARRAY = 4,
    NM_MALI_CSF_TEX_2D_MS    = 5,
};

#define NM_MALI_CSF_MAX_MIP_LEVELS 16u

/* Image storage tiling/compression mode (Phase 4 native AFBC 16x16 support) */
enum NmMaliCsfTiling {
    NM_MALI_CSF_TILING_LINEAR     = 0,
    NM_MALI_CSF_TILING_AFBC_16X16 = 1, /* 16x16 superblock, SPARSE (+ YTR for RGB(A)) */
};

enum NmMaliCsfPrimitive {
    NM_MALI_CSF_PRIM_TRIANGLES      = 1,
    NM_MALI_CSF_PRIM_TRIANGLE_STRIP = 2,
    NM_MALI_CSF_PRIM_POINTS         = 3,
    NM_MALI_CSF_PRIM_LINES          = 4,
    NM_MALI_CSF_PRIM_LINE_STRIP     = 5,
};

enum NmMaliCsfIndexType {
    NM_MALI_CSF_INDEX_NONE   = 0,
    NM_MALI_CSF_INDEX_UINT16 = 1,
    NM_MALI_CSF_INDEX_UINT32 = 2,
};

/* Occlusion query hardware mode (maps to Mali v13 MALI_OCCLUSION_MODE_*) */
enum NmMaliCsfOcclusionMode {
    NM_MALI_CSF_OQ_DISABLED  = 0,
    NM_MALI_CSF_OQ_PREDICATE = 1, /* Metal MTLVisibilityResultModeBoolean */
    NM_MALI_CSF_OQ_COUNTER   = 2, /* Metal MTLVisibilityResultModeCounting */
};

enum NmMaliCsfCompareFunc {
    NM_MALI_CSF_CMP_NEVER         = 0,
    NM_MALI_CSF_CMP_LESS          = 1,
    NM_MALI_CSF_CMP_EQUAL         = 2,
    NM_MALI_CSF_CMP_LESS_EQUAL    = 3,
    NM_MALI_CSF_CMP_GREATER       = 4,
    NM_MALI_CSF_CMP_NOT_EQUAL     = 5,
    NM_MALI_CSF_CMP_GREATER_EQUAL = 6,
    NM_MALI_CSF_CMP_ALWAYS        = 7,
};

enum NmMaliCsfStencilOp {
    NM_MALI_CSF_STENCIL_KEEP      = 0,
    NM_MALI_CSF_STENCIL_REPLACE   = 1,
    NM_MALI_CSF_STENCIL_ZERO      = 2,
    NM_MALI_CSF_STENCIL_INVERT    = 3,
    NM_MALI_CSF_STENCIL_INCR_WRAP = 4,
    NM_MALI_CSF_STENCIL_DECR_WRAP = 5,
    NM_MALI_CSF_STENCIL_INCR_SAT  = 6,
    NM_MALI_CSF_STENCIL_DECR_SAT  = 7,
};

enum NmMaliCsfBlendFactor {
    NM_MALI_CSF_BF_ZERO                  = 0,
    NM_MALI_CSF_BF_ONE                   = 1,
    NM_MALI_CSF_BF_SRC_ALPHA             = 2,
    NM_MALI_CSF_BF_ONE_MINUS_SRC_ALPHA   = 3,
    NM_MALI_CSF_BF_DST_ALPHA             = 4,
    NM_MALI_CSF_BF_ONE_MINUS_DST_ALPHA   = 5,
    NM_MALI_CSF_BF_SRC_COLOR             = 6,
    NM_MALI_CSF_BF_ONE_MINUS_SRC_COLOR   = 7,
    NM_MALI_CSF_BF_DST_COLOR             = 8,
    NM_MALI_CSF_BF_ONE_MINUS_DST_COLOR   = 9,
    NM_MALI_CSF_BF_SRC_ALPHA_SATURATED   = 10,
    NM_MALI_CSF_BF_BLEND_COLOR           = 11,
    NM_MALI_CSF_BF_ONE_MINUS_BLEND_COLOR = 12,
    NM_MALI_CSF_BF_BLEND_ALPHA           = 13,
    NM_MALI_CSF_BF_ONE_MINUS_BLEND_ALPHA = 14,
    NM_MALI_CSF_BF_SRC1_COLOR            = 15,
    NM_MALI_CSF_BF_ONE_MINUS_SRC1_COLOR  = 16,
    NM_MALI_CSF_BF_SRC1_ALPHA            = 17,
    NM_MALI_CSF_BF_ONE_MINUS_SRC1_ALPHA  = 18,
};

enum NmMaliCsfBlendOp {
    NM_MALI_CSF_BOP_ADD              = 0,
    NM_MALI_CSF_BOP_SUBTRACT         = 1,
    NM_MALI_CSF_BOP_REVERSE_SUBTRACT = 2,
    NM_MALI_CSF_BOP_MIN              = 3,
    NM_MALI_CSF_BOP_MAX              = 4,
};

enum NmMaliCsfStatus {
    NM_MALI_CSF_OK              = 0,
    NM_MALI_CSF_ERR_INVALID_ARG = -1,
    NM_MALI_CSF_ERR_UNALIGNED   = -2,
    NM_MALI_CSF_ERR_OOM         = -3,
    NM_MALI_CSF_ERR_UNSUPPORTED = -4,
    NM_MALI_CSF_ERR_CS_INVALID  = -5,
};

/* Queried hardware image memory layout (Linear or AFBC 16x16) */
typedef struct NmMaliCsfImageLayoutInfo {
    uint32_t tiling;           /* enum NmMaliCsfTiling */
    uint64_t drm_modifier;
    uint64_t total_bytes;
    uint32_t row_stride_bytes; /* Linear row stride or AFBC header row stride */
    uint32_t afbc_header_bytes;
    uint32_t afbc_body_offset;
} NmMaliCsfImageLayoutInfo;

/* Phase 6 per-mip hardware layout info for multi-dim, mipmap, compressed & MSAA textures */
typedef struct NmMaliCsfMipSliceLayout {
    uint64_t offset_bytes;
    uint64_t size_bytes;
    uint32_t row_stride_bytes;
    uint64_t surface_stride_bytes; /* 3D Z-slice stride or MSAA sample stride */
} NmMaliCsfMipSliceLayout;

typedef struct NmMaliCsfImageLayoutEx {
    uint32_t tiling;
    uint64_t drm_modifier;
    uint64_t total_bytes;
    uint64_t array_stride_bytes;
    uint32_t mip_levels;
    uint32_t array_size;
    uint32_t block_width;
    uint32_t block_height;
    uint32_t block_bytes;
    uint32_t afbc_header_bytes;
    uint32_t afbc_body_offset;
    NmMaliCsfMipSliceLayout mips[NM_MALI_CSF_MAX_MIP_LEVELS];
} NmMaliCsfImageLayoutEx;

/* Linear bump allocator over a GPU-mapped memory arena (host mmap or XringMaliCsf WC BO). */
typedef struct NmMaliGpuArena {
    uint8_t *cpu_base;
    uint64_t gpu_va_base;
    uint64_t capacity;
    uint64_t used;
    uint64_t dirty_start;
    uint64_t dirty_end;
} NmMaliGpuArena;

/* Compiler-promoted 32-bit FAU immediate */
typedef struct NmMaliCsfFauImm {
    uint32_t word_index;
    uint32_t value;
} NmMaliCsfFauImm;

/* Shader-embedded Apple AIR constexpr sampler mapped to SRT Table 0 slots 176..254 (slot 255 reserved for dummy sampler) */
typedef struct NmMaliCsfInlineSamplerDesc {
    uint32_t desc_slot;           /* 176..254 in Stage Table 0 */
    uint32_t address_s;           /* 0=clamp_border, 1=clamp_edge, 2=repeat, 3=mirror_repeat */
    uint32_t address_t;
    uint32_t address_r;
    uint32_t mag_filter;          /* 0=nearest, 1=linear */
    uint32_t min_filter;          /* 0=nearest, 1=linear */
    uint32_t mip_filter;          /* 0=none, 1=nearest, 2=linear */
    uint32_t unnormalized_coords; /* 0=normalized, 1=pixel */
    uint32_t compare_func;        /* 8=none, 0=never, 1=less, 2=leq, 3=gt, 4=geq, 5=eq, 6=neq, 7=always */
    uint32_t max_anisotropy;      /* 1..16 */
    uint32_t border_color;        /* 0=trans_black, 1=opaque_black, 2=opaque_white */
    float lod_min;
    float lod_max;
} NmMaliCsfInlineSamplerDesc;

/* Compiled Mali Valhall v13 shader metadata + uploaded executable GPU VA */
typedef struct NmMaliCsfShaderDesc {
    uint32_t stage; /* enum NmMaliCsfStage */
    uint64_t code_gpu_va;
    uint32_t code_bytes;
    uint32_t work_reg_count;
    uint32_t tls_size_bytes;
    uint32_t wls_size_bytes;
    uint64_t preload_mask;
    uint32_t fau_word_count;
    uint32_t driver_fau_words;
    const NmMaliCsfFauImm *fau_imms;
    uint32_t fau_imm_count;
    uint32_t local_size[3];
    uint32_t vs_no_psiz_offset;
    uint32_t vs_varyings_generic_size_B;
    bool contains_barrier;
    bool writes_global;
    bool ftz_fp16;
    bool ftz_fp32;
    bool cs_allow_merging_workgroups;
    bool vs_idvs;
    bool vs_secondary_enable;
    bool vs_writes_point_size;
    bool vs_needs_extended_fifo;
    bool fs_can_early_z;
    bool fs_can_fpk;
    bool fs_can_discard;
    bool fs_writes_depth;
    bool fs_writes_stencil;
    bool fs_writes_coverage;
    bool fs_reads_primitive_id;
    bool fs_sidefx;
    uint32_t fs_rt_written_mask; /* bitmask of color RTs written (default 0x1 if 0 and !fs_rt_written_mask_valid) */
    bool fs_rt_written_mask_valid; /* When true, fs_rt_written_mask==0 genuinely means 0 color outputs */
    uint32_t fs_noperspective_varyings; /* bitmask fed into VS FAU word 10 */
    uint32_t fs_fb_fetch_mask;          /* color RTs read via Valhall native LD_TILE */
    const NmMaliCsfInlineSamplerDesc *inline_samplers;
    uint32_t inline_sampler_count;
    uint32_t srt_max_slot0; /* Max SRT Table 0 slot+1 referenced by shader (0 -> infer from bindings) */
    bool uses_dummy_sampler; /* True -> emit MALI_DESCRIPTOR_TYPE_SAMPLER at SRT Table 0 slot 255 */
    uint32_t srt_max_slot1;  /* Max SRT Table 1 slot+1 referenced for dual-use storage textures */
} NmMaliCsfShaderDesc;

/* Bound buffer in Stage Table 0 slot 0..30 */
typedef struct NmMaliCsfBufferBinding {
    uint32_t slot; /* 0..30 */
    uint64_t gpu_va;
    uint64_t size_bytes;
} NmMaliCsfBufferBinding;

/* Bound texture in Stage Table 0 slot (32 + tex_index).
 * Supports zero-copy linear texture-over-buffer via (gpu_va + byte_offset), AFBC 16x16,
 * compressed ASTC/ETC2/BC, 1D/2D/2DArray/Cube/3D, mipmaps, texture views, and 4x MSAA! */
typedef struct NmMaliCsfTextureBinding {
    uint32_t tex_index; /* 0..127 -> Table 0 slot 32 + tex_index */
    uint64_t gpu_va;
    uint32_t width;
    uint32_t height;
    uint32_t row_stride_bytes; /* Required for single-mip 2D LINEAR; 0 -> native Mesa layout */
    uint32_t format;           /* enum NmMaliCsfFormat */
    uint64_t byte_offset;      /* Optional buffer/plane sub-offset (LINEAR only) */
    uint32_t tiling;           /* enum NmMaliCsfTiling (0 = LINEAR default) */
    bool is_storage;           /* True for shader_write / LEA_TEX+ST_CVT storage texture */
    /* Phase 6 multi-dim, mipmap, texture-view & MSAA fields (zero-init safe => 2D 1-mip 1-layer 1x) */
    uint32_t tex_dim;          /* enum NmMaliCsfTexDim (0 = 2D) */
    uint32_t depth;            /* 0 or 1 for non-3D; >=1 for 3D */
    uint32_t array_size;       /* 0 or 1 for non-array; multiple of 6 (0->6) for CUBE */
    uint32_t mipmap_levels;    /* 0 or 1 -> single mip; 1..16 -> mipchain */
    uint32_t view_format;      /* 0 -> same as format */
    bool view_dim_override;    /* True -> use view_dim instead of tex_dim */
    uint32_t view_dim;         /* enum NmMaliCsfTexDim when view_dim_override == true */
    uint32_t first_level;      /* Mip range start (default 0) */
    uint32_t level_count;      /* 0 -> mipmap_levels - first_level */
    uint32_t first_layer;      /* Array layer / cube face / 3D Z slice start */
    uint32_t layer_count;      /* 0 -> remaining layers */
    uint32_t nr_samples;       /* 0 or 1 -> single-sampled; 4 -> 4x MSAA */
    bool has_swizzle;          /* True -> apply swizzle[0..3] (enum NmMaliCsfSwizzle) */
    uint8_t swizzle[4];        /* Channel swizzle for R,G,B,A when has_swizzle == true */
    bool also_storage_table1;  /* True -> dual-use read_write: sampled in Table 0 (32+idx) AND storage in Table 1 (idx) */
} NmMaliCsfTextureBinding;

/* Bound sampler in Stage Table 0 slot (160 + sampler_index) */
typedef struct NmMaliCsfSamplerBinding {
    uint32_t sampler_index; /* 0..15 -> Table 0 slot 160 + sampler_index */
    bool linear_filter;
    bool clamp_to_edge;
    bool normalized_coords;
    /* Phase 4b extended sampler fields (zero-init safe when use_extended == false) */
    bool use_extended;
    uint32_t mag_filter;          /* 0=nearest, 1=linear */
    uint32_t min_filter;          /* 0=nearest, 1=linear */
    uint32_t mip_filter;          /* 0=none, 1=nearest, 2=linear */
    uint32_t address_s;           /* 0=border, 1=clamp_edge, 2=repeat, 3=mirror_repeat */
    uint32_t address_t;
    uint32_t address_r;
    uint32_t compare_func;        /* 8=none, 0..7 */
    uint32_t max_anisotropy;      /* 1..16 */
    uint32_t border_color;        /* 0=trans_black, 1=opaque_black, 2=opaque_white */
    float lod_min;
    float lod_max;
} NmMaliCsfSamplerBinding;

typedef struct NmMaliCsfResourceBindings {
    const NmMaliCsfBufferBinding *buffers;
    uint32_t buffer_count;
    const NmMaliCsfTextureBinding *textures;
    uint32_t texture_count;
    const NmMaliCsfSamplerBinding *samplers;
    uint32_t sampler_count;
    /* Optional Tier-2 bindless descriptor tables (SRT Table 2 textures, Table 3 samplers). */
    uint64_t bindless_tex_table_gpu_va;
    uint32_t bindless_tex_table_size_bytes;
    uint64_t bindless_sampler_table_gpu_va;
    uint32_t bindless_sampler_table_size_bytes;
} NmMaliCsfResourceBindings;

typedef struct NmMaliCsfHwProps {
    uint32_t gpu_id;
    uint32_t gpu_variant;
    uint32_t core_count;
    uint32_t max_threads_per_wg;
    uint32_t max_threads_per_core;
    uint32_t max_tasks_per_core;
    uint32_t tiler_max_levels;
    uint32_t tiler_chunk_size;
    uint32_t cs_reg_count;
    uint32_t unpreserved_cs_reg_count;
    uint32_t core_id_range; /* util_last_bit64(shader_present): 27 on violin G925 (0x5770677) */
} NmMaliCsfHwProps;

/* Compute dispatch emission parameters */
typedef struct NmMaliCsfComputeDispatch {
    const NmMaliCsfShaderDesc *shader;
    NmMaliCsfResourceBindings bindings;
    uint32_t grid_x;
    uint32_t grid_y;
    uint32_t grid_z;
    uint32_t base_wg_x;
    uint32_t base_wg_y;
    uint32_t base_wg_z;
    uint32_t repeat_count; /* 0 or 1 -> single dispatch; >1 -> batched N dispatches */
    bool barrier_between_repeats;
    bool emit_scoreboard_init;
    uint64_t wls_gpu_va;    /* Required when shader->wls_size_bytes > 0 */
    uint64_t wls_size_bytes;/* Capacity of wls_gpu_va allocation */
    uint64_t tls_gpu_va;    /* Required when shader->tls_size_bytes > 0 */
    uint32_t local_size_x;  /* Optional runtime threadsPerThreadgroup (0 -> use shader->local_size) */
    uint32_t local_size_y;
    uint32_t local_size_z;
    uint32_t dynamic_wls_bytes; /* Runtime Metal setThreadgroupMemoryLength:atIndex: bytes added to shader->wls_size_bytes */
    /* M2 non-uniform dispatch FAU metadata (0 -> uniform defaults: grid, 0, grid*local) */
    uint32_t total_grid_x;
    uint32_t total_grid_y;
    uint32_t total_grid_z;
    uint32_t base_global_x;
    uint32_t base_global_y;
    uint32_t base_global_z;
    uint32_t threads_per_grid_x;
    uint32_t threads_per_grid_y;
    uint32_t threads_per_grid_z;
} NmMaliCsfComputeDispatch;

typedef struct NmMaliCsfStreamOut {
    uint64_t cs_gpu_va;
    uint32_t cs_bytes;
    uint64_t spd_gpu_va;
    uint64_t tsd_gpu_va;
    uint64_t srt_tagged_gpu_va;
    uint64_t fau_tagged_gpu_va;
} NmMaliCsfStreamOut;

/* Fixed-function blend state for a single render target (zero-init => opaque RGBA write) */
typedef struct NmMaliCsfBlendState {
    bool blend_enable;
    uint8_t color_write_mask;       /* 0 => default 0xF unless color_write_mask_explicit is true */
    bool color_write_mask_explicit; /* When true, color_write_mask==0 disables color writes (MTLColorWriteMaskNone) */
    uint32_t rgb_op;          /* enum NmMaliCsfBlendOp */
    uint32_t rgb_src_factor;  /* enum NmMaliCsfBlendFactor */
    uint32_t rgb_dst_factor;  /* enum NmMaliCsfBlendFactor */
    uint32_t alpha_op;        /* enum NmMaliCsfBlendOp */
    uint32_t alpha_src_factor;/* enum NmMaliCsfBlendFactor */
    uint32_t alpha_dst_factor;/* enum NmMaliCsfBlendFactor */
    uint64_t blend_shader_gpu_va; /* 0 = fixed-function/opaque; non-zero = 16B-aligned Valhall v13 blend shader VA in FS 4G region */
} NmMaliCsfBlendState;

/* Additional MRT color attachment (RT1..RT3) */
typedef struct NmMaliCsfColorAttachment {
    uint64_t gpu_va;           /* 0 permitted when memoryless == true */
    uint32_t row_stride_bytes; /* Required for LINEAR; ignored for AFBC/memoryless */
    uint32_t format;           /* enum NmMaliCsfFormat */
    bool clear_enable;
    float clear_rgba[4];
    bool discard_store;
    NmMaliCsfBlendState blend;
    uint32_t tiling;           /* enum NmMaliCsfTiling */
    bool memoryless;           /* TBDR on-chip tile memory only: zero DRAM backing/store */
    bool load_existing;        /* True for MTLLoadActionLoad (preserve existing surface in TBDR tile) */
    /* Phase 6 4x MSAA hardware resolve target (zero-init safe) */
    uint64_t resolve_gpu_va;
    uint32_t resolve_row_stride_bytes;
    uint32_t resolve_tiling;
    uint32_t resolve_format;   /* enum NmMaliCsfFormat (0 -> default to format) */
} NmMaliCsfColorAttachment;

/* Depth / Stencil attachment planes (Mali Valhall v13 uses separate Z32F & S8 planes) */
typedef struct NmMaliCsfDepthStencilAttachment {
    bool enabled;
    uint64_t depth_gpu_va;         /* 0 if no depth plane OR depth_memoryless == true */
    uint32_t depth_row_stride_bytes;
    bool clear_depth_enable;
    float clear_depth;
    bool store_depth;

    uint64_t stencil_gpu_va;       /* 0 if no stencil plane OR stencil_memoryless == true */
    uint32_t stencil_row_stride_bytes;
    bool clear_stencil_enable;
    uint8_t clear_stencil;
    bool store_stencil;

    /* Phase 4: AFBC & TBDR Memoryless Depth/Stencil */
    uint32_t depth_tiling;         /* enum NmMaliCsfTiling */
    uint32_t stencil_tiling;       /* enum NmMaliCsfTiling */
    bool depth_memoryless;         /* True: on-chip 64 KiB Z tilebuffer only (0 DRAM BO!) */
    bool stencil_memoryless;       /* True: on-chip S tilebuffer only (0 DRAM BO!) */
    bool load_depth_existing;      /* True for MTLLoadActionLoad on depth plane */
    bool load_stencil_existing;    /* True for MTLLoadActionLoad on stencil plane */
} NmMaliCsfDepthStencilAttachment;

/* Depth / Stencil fixed-function pipeline test state (zero-init => ALWAYS, no write, no stencil) */
typedef struct NmMaliCsfDepthStencilState {
    bool depth_test_enable;
    bool depth_write_enable;
    uint32_t depth_compare;        /* enum NmMaliCsfCompareFunc */
    bool stencil_test_enable;
    uint32_t front_compare;        /* enum NmMaliCsfCompareFunc */
    uint32_t front_fail;           /* enum NmMaliCsfStencilOp */
    uint32_t front_zfail;          /* enum NmMaliCsfStencilOp */
    uint32_t front_zpass;          /* enum NmMaliCsfStencilOp */
    uint32_t back_compare;         /* enum NmMaliCsfCompareFunc */
    uint32_t back_fail;            /* enum NmMaliCsfStencilOp */
    uint32_t back_zfail;           /* enum NmMaliCsfStencilOp */
    uint32_t back_zpass;           /* enum NmMaliCsfStencilOp */
    uint8_t read_mask;
    uint8_t write_mask;
    uint8_t front_ref;
    uint8_t back_ref;
    uint8_t back_read_mask;
    uint8_t back_write_mask;
    bool has_separate_back_masks;
    /* Phase 6 hardware depth bias (MALI_DEPTH_STENCIL, zero-init safe) */
    bool depth_bias_enable;
    float depth_bias_units;
    float depth_bias_slope_scale;
    float depth_bias_clamp;
} NmMaliCsfDepthStencilState;

/* Wave 2.3 SnapOpt §4.1: 32-bit lock-free dirty-state bitmask for RenderCommandEncoder -> CSF.
 * When NM_MALI_DIRTY_VALID is clear (e.g. legacy zero-initialized NmMaliCsfDrawCall), csf_mali_v13
 * treats all state as dirty (100% backward compatible). */
#define NM_MALI_DIRTY_PIPELINE       (1u << 0)
#define NM_MALI_DIRTY_DEPTH_STENCIL  (1u << 1)
#define NM_MALI_DIRTY_STENCIL_REF    (1u << 2)
#define NM_MALI_DIRTY_CULL_WINDING   (1u << 3)
#define NM_MALI_DIRTY_DEPTH_CLIP     (1u << 4)
#define NM_MALI_DIRTY_DEPTH_BIAS     (1u << 5)
#define NM_MALI_DIRTY_VIEWPORT       (1u << 6)
#define NM_MALI_DIRTY_SCISSOR        (1u << 7)
#define NM_MALI_DIRTY_BLEND_COLOR    (1u << 8)
#define NM_MALI_DIRTY_VS_BUFFERS     (1u << 9)
#define NM_MALI_DIRTY_VS_TEXTURES    (1u << 10)
#define NM_MALI_DIRTY_VS_SAMPLERS    (1u << 11)
#define NM_MALI_DIRTY_FS_BUFFERS     (1u << 12)
#define NM_MALI_DIRTY_FS_TEXTURES    (1u << 13)
#define NM_MALI_DIRTY_FS_SAMPLERS    (1u << 14)
#define NM_MALI_DIRTY_VISIBILITY     (1u << 15)
#define NM_MALI_DIRTY_GLES_STATE     (1u << 16)
#define NM_MALI_DIRTY_VS_INLINE      (1u << 17)
#define NM_MALI_DIRTY_FS_INLINE      (1u << 18)
#define NM_MALI_DIRTY_PRIMITIVE      (1u << 19)
#define NM_MALI_DIRTY_VALID          (1u << 31)
#define NM_MALI_DIRTY_ALL_STATE      (0x000FFFFFu | NM_MALI_DIRTY_VALID)

/* Wave 2.3 SnapOpt §4.2: Pre-baked immutable Mali Valhall v13 hardware descriptor templates.
 * Baked ONCE at MTLRenderPipelineState / MTLDepthStencilState creation time. */
typedef struct NmMaliCsfBakedShaderProgram {
    bool valid;
    bool has_points_variant;
    uint32_t stage;
    uint64_t code_gpu_va;
    uint32_t spd_words[8];              /* 32B MALI_SHADER_PROGRAM (non-points / FS / CS) */
    uint32_t spd_points_words[8];       /* 32B MALI_SHADER_PROGRAM (VS points variant) */
    uint32_t fau_word_count;
    uint32_t fau_slots64;
    uint32_t driver_fau_words;
    uint32_t fau_imm_min_word;          /* Min word_index across fau_imms, or UINT32_MAX */
    uint32_t fau_template_words[128];   /* Pre-baked constant FAU immediate words */
    bool fau_pure_const;                /* driver_fau_words == 0 && fau_word_count > 0 */
    uint64_t persistent_spd_gpu_va;         /* Optional resident GPUVA in device PSO desc slab */
    uint64_t persistent_spd_points_gpu_va;  /* Optional resident GPUVA for VS points variant */
    uint64_t persistent_fau_gpu_va;         /* Optional resident GPUVA when fau_pure_const */
} NmMaliCsfBakedShaderProgram;

typedef struct NmMaliCsfBakedDepthStencil {
    bool valid;
    bool depth_test_enable;
    bool depth_write_enable;
    bool stencil_test_enable;
    uint32_t words_with_stencil[8];     /* 32B MALI_DEPTH_STENCIL with stencil ops & masks baked */
    uint32_t words_no_stencil[8];       /* 32B MALI_DEPTH_STENCIL with stencil_test_enable=false */
} NmMaliCsfBakedDepthStencil;

typedef struct NmMaliCsfBakedRenderPipeline {
    bool valid;
    NmMaliCsfBakedShaderProgram vs;
    NmMaliCsfBakedShaderProgram fs;
    /* Pre-baked static MALI_BLEND array (valid when no RT uses dynamic blend_const_rgba) */
    bool baked_blend_valid;
    uint32_t baked_blend_rt_count;
    uint32_t baked_blend_rt_formats[NM_MALI_CSF_MAX_RTS]; /* NmMaliCsfFormat */
    uint32_t baked_blend_words[NM_MALI_CSF_MAX_RTS][4];   /* 16B MALI_BLEND each */
    uint32_t baked_blend_read_mask;
    uint32_t baked_active_rt_mask;
    uint32_t baked_write_rt_mask;
    bool baked_blend_uses_shader;
    uint64_t persistent_blend_gpu_va;   /* Optional resident GPUVA in device PSO desc slab */
    /* Pre-baked static pipeline DCD / PRIMITIVE_FLAGS invariants */
    bool alpha_to_coverage;
    bool shader_writes_zs;
    bool shader_modifies_coverage;
    bool late_pixel_kill;
    uint32_t fs_out_mask_base;
    uint32_t base_tiler_flags_non_points;
    uint32_t base_tiler_flags_points;
} NmMaliCsfBakedRenderPipeline;

/* Wave 2.3 SnapOpt §4.3 P1: Extended-range XR10 format metadata & Mali v13 compatibility audit */
typedef struct NmMaliCsfXr10FormatInfo {
    uint32_t mtl_pixel_format;          /* 552=BGRA10_XR, 553=BGRA10_XR_sRGB, 554=BGR10_XR, 555=BGR10_XR_sRGB */
    const char *name;
    uint32_t bytes_per_pixel;           /* 8 for BGRA10_XR*, 4 for BGR10_XR* */
    uint32_t bits_per_channel;          /* 10 */
    bool is_srgb;
    bool has_alpha;
    bool mali_v13_native_hw_support;    /* false on Mali G925: lacks biased [-0.753, 1.251] HW decode */
    uint32_t storage_compat_csf_fmt;    /* Closest raw-storage Mali format (byte width & layout) */
    int32_t xr10_bias;                  /* 384 */
    int32_t xr10_scale;                 /* 510 */
} NmMaliCsfXr10FormatInfo;

/* Single draw call inside a batched Phase 4 multi-draw single-FBD render pass */
typedef struct NmMaliCsfDrawCall {
    const NmMaliCsfShaderDesc *vs;
    const NmMaliCsfShaderDesc *fs;
    NmMaliCsfResourceBindings vs_bindings;
    NmMaliCsfResourceBindings fs_bindings;
    uint32_t primitive;            /* enum NmMaliCsfPrimitive */
    uint32_t vertex_count;         /* Vertex count (non-indexed) or index count (indexed) */
    uint32_t instance_count;
    uint32_t first_vertex;         /* First vertex (non-indexed) or base vertex (indexed) */
    uint32_t base_instance;
    uint32_t index_type;           /* enum NmMaliCsfIndexType */
    uint64_t index_buffer_gpu_va;  /* Required when index_type != NONE */
    uint32_t index_buffer_size_bytes;
    uint32_t index_offset;         /* Starting index offset */
    bool cull_front;
    bool cull_back;
    bool front_face_cw;
    bool use_custom_scissor;
    uint32_t scissor_x;
    uint32_t scissor_y;
    uint32_t scissor_w;
    uint32_t scissor_h;
    bool has_ds_state;
    NmMaliCsfDepthStencilState ds_state;
    bool has_custom_blends;
    NmMaliCsfBlendState color_blends[NM_MALI_CSF_MAX_RTS];
    /* Phase 4b dynamic per-draw viewport & blend constant color (zero-init safe) */
    bool use_custom_viewport;
    float vp_origin_x;
    float vp_origin_y;
    float vp_width;
    float vp_height;
    float vp_znear;
    float vp_zfar;
    bool has_blend_const;
    float blend_const_rgba[4];
    bool depth_clamp_enable;
    bool alpha_to_coverage;
    /* M4 #87 per-draw occlusion query mode & 8B-aligned target GPU VA */
    uint32_t occlusion_mode;     /* enum NmMaliCsfOcclusionMode */
    uint64_t occlusion_query_va; /* 8B-aligned GPU VA (0 when DISABLED) */
    /* G1 OpenGL ES per-draw hooks (zero-init preserves Metal defaults!) */
    bool disable_viewport_transform; /* True -> identity scale=(1,1,1), offset=(0,0,0) (glBlitFramebuffer) */
    bool disable_primitive_restart;  /* True -> disable implicit primitive restart on indexed draws */
    /* Wave 2.3 SnapOpt §4.1 & §4.2 extensions (zero-init safe -> 100% backward compatible!) */
    uint32_t dirty_mask;
    const NmMaliCsfBakedRenderPipeline *baked_pipeline;
    const NmMaliCsfBakedDepthStencil *baked_ds;
    bool blends_match_baked_pipeline;
} NmMaliCsfDrawCall;

/* Opaque Mali v13 pre-frame load shader cache key (holds struct pan_fb_shader_key). */
typedef struct NmMaliCsfFbLoadShaderKey {
    uint8_t bytes[48];
    uint32_t size;
    bool is_zs_prepass;
} NmMaliCsfFbLoadShaderKey;

/* Compiled Mali v13 pre-frame load shader uploaded to executable GPU memory (MTLLoadActionLoad). */
typedef struct NmMaliCsfFbLoadShader {
    uint64_t code_gpu_va;       /* 64B-aligned compiled Valhall v13 fragment shader binary VA */
    uint32_t work_reg_count;    /* pan_shader_info.work_reg_count */
    uint64_t preload_mask;      /* pan_shader_info.preload */
    bool sample_shading;        /* pan_shader_info.fs.sample_shading */
} NmMaliCsfFbLoadShader;

/* 3D IDVS + Fragment Render Pass emission parameters */
typedef struct NmMaliCsfRenderPass {
    const NmMaliCsfShaderDesc *vs;
    const NmMaliCsfShaderDesc *fs;
    NmMaliCsfResourceBindings vs_bindings;
    NmMaliCsfResourceBindings fs_bindings;
    uint64_t tiler_heap_ctx_gpu_va;
    uint64_t first_heap_chunk_gpu_va; /* Required for MALI_TILER_HEAP descriptor (from TILER_HEAP_CREATE) */
    uint32_t tiler_chunk_size;        /* 0 -> use hw->tiler_chunk_size (default 2 MiB) */
    uint64_t tiler_heap_desc_gpu_va;  /* Optional: 0 -> allocate & pack MALI_TILER_HEAP from arena */
    uint64_t geom_buf_gpu_va;         /* Optional: 0 -> allocate 64 KiB geometry buffer from arena */
    uint64_t sample_positions_gpu_va; /* Optional: 0 -> allocate automatically from arena */

    /* Color Attachment 0 (ignored when no_color_attachments == true) */
    uint64_t color_gpu_va;            /* 0 permitted when color0_memoryless == true */
    uint32_t width;
    uint32_t height;
    uint32_t color_row_stride_bytes;  /* Required for LINEAR; ignored for AFBC/memoryless */
    uint32_t color_format;            /* enum NmMaliCsfFormat */
    bool clear_color_enable;
    float clear_rgba[4];

    /* Single-draw parameters (used when draws == NULL || draw_count == 0) */
    uint32_t primitive;               /* enum NmMaliCsfPrimitive */
    uint32_t vertex_count;
    uint32_t instance_count;
    uint32_t first_vertex;
    uint32_t base_instance;
    uint32_t draw_repeat_count;       /* 0 or 1 -> 1 draw; >1 -> N draws in same pass */
    bool emit_scoreboard_init;
    bool flip_viewport_y;             /* true: Metal top-left origin (+Y down in framebuffer) */

    /* Phase 3 extensions (zero-init safe -> 100% Phase 2 backward compatible) */
    bool no_color_attachments;        /* True for Metal NoAttachmentPass / depth-only pass */
    bool color0_discard_store;        /* True if RT0 storeAction == MTLStoreActionDontCare */
    NmMaliCsfBlendState color0_blend;
    NmMaliCsfColorAttachment extra_colors[NM_MALI_CSF_MAX_RTS - 1u];
    uint32_t extra_color_count;       /* 0..3 -> total RTs = 1 + extra_color_count */
    NmMaliCsfDepthStencilAttachment zs;
    NmMaliCsfDepthStencilState ds_state;
    bool cull_front;
    bool cull_back;
    bool front_face_cw;
    bool use_custom_scissor;
    uint32_t scissor_x;
    uint32_t scissor_y;
    uint32_t scissor_w;
    uint32_t scissor_h;

    /* Phase 4 extensions (zero-init safe -> 100% Phase 2/3 backward compatible) */
    uint32_t color0_tiling;           /* enum NmMaliCsfTiling (0=LINEAR, 1=AFBC_16X16) */
    bool color0_memoryless;           /* True: on-chip tilebuffer only (0 DRAM BO/store) */
    bool enable_hsr_prepass;          /* True: enable Mali v13 hardware HSR prepass */
    uint32_t index_type;              /* Single-draw index type (enum NmMaliCsfIndexType) */
    uint64_t index_buffer_gpu_va;     /* Single-draw index buffer GPU VA */
    uint32_t index_buffer_size_bytes; /* Single-draw index buffer size in bytes */
    uint32_t index_offset;            /* Single-draw starting index offset */
    const NmMaliCsfDrawCall *draws;   /* Optional Phase 4 multi-draw array in ONE FBD/Tiler pass! */
    uint32_t draw_count;              /* >0 overrides single-draw fields above */
    /* Phase 4b desktop render pass extensions (zero-init safe) */
    bool color0_load_existing;        /* True for MTLLoadActionLoad on RT0 */
    bool use_custom_viewport;
    float vp_origin_x;
    float vp_origin_y;
    float vp_width;
    float vp_height;
    float vp_znear;
    float vp_zfar;
    bool has_blend_const;
    float blend_const_rgba[4];
    uint64_t tls_gpu_va;              /* Required when any VS/FS in this pass has tls_size_bytes > 0 */
    /* Phase 6 4x MSAA + hardware MALI_MSAA_AVERAGE resolve (zero-init safe => 1x) */
    uint32_t sample_count;            /* 0 or 1 -> 1x; 4 -> 4x MSAA TBDR */
    uint64_t color0_resolve_gpu_va;   /* Optional 1x resolve destination when sample_count == 4 */
    uint32_t color0_resolve_row_stride_bytes;
    uint32_t color0_resolve_tiling;   /* enum NmMaliCsfTiling */
    uint32_t color0_resolve_format;   /* enum NmMaliCsfFormat (0 -> default to color_format) */
    bool allow_zero_draws;            /* True -> emit clear/load/store-only FBD pass when draw_count == 0 */
    /* Round-7 native Mali v13 pre-frame load shaders (pre_frame_0 color / pre_frame_1 ZS) for MTLLoadActionLoad */
    NmMaliCsfFbLoadShader preload_color_shader;
    NmMaliCsfFbLoadShader preload_zs_shader;
    /* M4 #87 single-draw occlusion query mode & 8B-aligned target GPU VA */
    uint32_t occlusion_mode;     /* enum NmMaliCsfOcclusionMode */
    uint64_t occlusion_query_va; /* 8B-aligned GPU VA (0 when DISABLED) */
    /* G1 OpenGL ES pass-level hardware state (zero-init preserves Metal defaults!) */
    bool point_coord_y_flip;     /* False -> Metal top-left (0,0); True -> GLES bottom-left (0,0) */
    bool provoking_vertex_last;  /* False -> Metal first vertex; True -> GLES last vertex */
    bool opengl_mode_enabled;    /* G-A: OpenGL NDC z in [-1,+1] -> z_lo = clamp(2*vp_zn - vp_zf, 0, 1) */
} NmMaliCsfRenderPass;

typedef struct NmMaliCsfRenderPassOut {
    uint64_t vt_cs_gpu_va;
    uint32_t vt_cs_bytes;
    uint64_t frag_cs_gpu_va;
    uint32_t frag_cs_bytes;
    uint64_t tiler_ctx_gpu_va;
    uint64_t fbd_tagged_gpu_va;
    uint64_t vs_spd_gpu_va;
    uint64_t fs_spd_gpu_va;
    uint64_t vs_srt_tagged_gpu_va;
    uint64_t fs_srt_tagged_gpu_va;
    uint64_t vs_fau_tagged_gpu_va;
    uint64_t fs_fau_tagged_gpu_va;
    uint64_t blend_desc_gpu_va;
    uint64_t zsd_gpu_va;
    uint32_t effective_tile_size;
    uint32_t rt_count;
    bool has_zs_crc_ext;
    uint32_t emitted_draw_count;
    bool hsr_prepass_active;
    uint32_t dedup_desc_hits;         /* Phase 5: reused SPD/TSD/ZSD/BLEND descriptors across draws */
    uint32_t sample_count;            /* Phase 6: effective MSAA sample count (1 or 4) */
    bool msaa_resolve_active;         /* Phase 6: true when hardware MALI_MSAA_AVERAGE resolve emitted */
    uint32_t srt_dedup_hits;          /* Wave 2.3 SnapOpt: skipped VS/FS SRT repacks */
    uint32_t fau_dedup_hits;          /* Wave 2.3 SnapOpt: skipped VS/FS FAU repacks */
    uint32_t baked_desc_hits;         /* Wave 2.3 SnapOpt: pre-baked SPD/ZSD/BLEND/FAU fast hits */
    /* Wave 2.4 Smoothness v2: 3.2K partial-scissor tile bounding-box tightening telemetry */
    bool     partial_bbox_active;
    uint32_t bbox_tile_count;
    uint32_t full_fb_tile_count;
} NmMaliCsfRenderPassOut;

/* Phase 5: Unified single-stream CommandBuffer batching (Compute + RenderPass on subqueue 0) */
typedef enum NmMaliCsfBatchOpKind {
    NM_MALI_CSF_BATCH_COMPUTE     = 1,
    NM_MALI_CSF_BATCH_RENDER_PASS = 2,
} NmMaliCsfBatchOpKind;

typedef struct NmMaliCsfBatchOp {
    NmMaliCsfBatchOpKind kind;
    union {
        const NmMaliCsfComputeDispatch *compute;
        const NmMaliCsfRenderPass *render_pass;
    } u;
    bool skip_pre_flush; /* M2: skip redundant FLUSH_CACHE2 between disjoint sub-grid pieces */
} NmMaliCsfBatchOp;

typedef struct NmMaliCsfBatchParams {
    const NmMaliCsfBatchOp *ops;
    uint32_t op_count;
    uint64_t tiler_heap_ctx_gpu_va;   /* Required when any op is NM_MALI_CSF_BATCH_RENDER_PASS */
    bool emit_scoreboard_init;
} NmMaliCsfBatchParams;

typedef struct NmMaliCsfBatchOut {
    uint64_t cs_gpu_va;
    uint32_t cs_bytes;
    uint32_t compute_op_count;
    uint32_t render_pass_count;
    uint32_t total_draw_count;
    uint32_t intra_flush_count;
    uint32_t dedup_desc_hits;
    uint32_t hsr_pass_count;
    uint32_t no_attachment_pass_count;
    uint32_t srt_dedup_hits;
    uint32_t fau_dedup_hits;
    uint32_t baked_desc_hits;
    /* Wave 2.4 Smoothness v2: partial-scissor tile tightening stats across batch */
    uint32_t partial_bbox_pass_count;
    uint64_t partial_bbox_tiles_saved;
} NmMaliCsfBatchOut;

/* Default hardware properties for Xiaomi Pad 7S Pro (violin / Immortalis-G925 MC16 / v13). */
void nm_mali_csf_hw_props_violin_g925(NmMaliCsfHwProps *out);

/* Query pixel format bytes-per-pixel for uncompressed single-plane formats (returns 0 if unknown/dual-plane/compressed). */
uint32_t nm_mali_csf_format_bpp(uint32_t fmt);

/* Phase 6: Query whether format is block-compressed (ASTC / ETC2 / EAC / BC). */
bool nm_mali_csf_format_is_compressed(uint32_t fmt);

/* Phase 6: Query texel/compression block dimensions and bytes-per-block (works for all single-plane formats). */
bool nm_mali_csf_format_block_info(uint32_t fmt, uint32_t *out_bw, uint32_t *out_bh, uint32_t *out_block_bytes);

/* Query whether a single-plane format supports AFBC 16x16 on Mali Valhall v13. */
bool nm_mali_csf_format_supports_afbc(uint32_t fmt);

/* Query exact hardware image layout & allocation size for LINEAR or AFBC_16X16 on Mali v13. */
int32_t nm_mali_csf_query_image_layout(uint32_t format, uint32_t width, uint32_t height,
                                       uint32_t tiling, NmMaliCsfImageLayoutInfo *out);

/* Phase 6: Extended hardware image layout query supporting 1D/2D/2DArray/Cube/3D, mipmaps, compressed & 4x MSAA. */
int32_t nm_mali_csf_query_image_layout_ex(uint32_t format, uint32_t tex_dim,
                                          uint32_t width, uint32_t height, uint32_t depth,
                                          uint32_t mip_levels, uint32_t array_size,
                                          uint32_t sample_count, uint32_t tiling,
                                          NmMaliCsfImageLayoutEx *out);

/* Arena allocator API */
int32_t nm_mali_arena_init(NmMaliGpuArena *arena, uint8_t *cpu_base, uint64_t gpu_va_base, uint64_t capacity);
void nm_mali_arena_reset(NmMaliGpuArena *arena);
int32_t nm_mali_arena_alloc(NmMaliGpuArena *arena, uint64_t size, uint64_t align,
                            void **out_cpu, uint64_t *out_gpu_va);

/* Upload raw bytes (e.g. compiled Valhall v13 shader code) into the GPU arena */
int32_t nm_mali_arena_upload(NmMaliGpuArena *arena, const void *src, uint64_t size, uint64_t align,
                             uint64_t *out_gpu_va);

/* Compute required WLS buffer size in bytes for a compute shader + dispatch grid (with optional runtime local size & dynamic threadgroup bytes). */
uint64_t nm_mali_csf_calc_wls_bytes_ex(const NmMaliCsfHwProps *hw,
                                       const NmMaliCsfShaderDesc *shader,
                                       uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                                       uint32_t local_x, uint32_t local_y, uint32_t local_z,
                                       uint32_t dynamic_wls_bytes,
                                       uint32_t *out_wls_instances);

uint64_t nm_mali_csf_calc_wls_bytes(const NmMaliCsfHwProps *hw,
                                    const NmMaliCsfShaderDesc *shader,
                                    uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                                    uint32_t *out_wls_instances);

/* Compute required total TLS scratch stack buffer size in bytes across all Mali shader cores. */
uint64_t nm_mali_csf_calc_tls_bytes(const NmMaliCsfHwProps *hw, uint32_t tls_size_bytes);

/* Emit static Mali sample positions LUT buffer into arena. */
int32_t nm_mali_csf_emit_sample_positions(NmMaliGpuArena *arena, uint64_t *out_gpu_va);

/* Emit a persistent Mali v13 TILER_HEAP descriptor initialized ONCE per kernel tiler heap.
 * Mali CSF hardware mutates this descriptor in-place across render passes and recycles
 * completed chunks via tiler_heap_ctx_gpu_va (matches PanVK panvk_vX_gpu_queue.c:772). */
int32_t nm_mali_csf_emit_tiler_heap_desc(NmMaliGpuArena *arena,
                                         uint64_t first_heap_chunk_gpu_va,
                                         uint32_t chunk_size,
                                         uint64_t *out_gpu_va);

/* Emit complete Compute Dispatch descriptors + CSF v13 command stream. */
int32_t nm_mali_csf_emit_compute_cs(NmMaliGpuArena *arena,
                                    const NmMaliCsfHwProps *hw,
                                    const NmMaliCsfComputeDispatch *params,
                                    NmMaliCsfStreamOut *out);

/* Emit complete 3D IDVS + Fragment Render Pass (single or multi-draw, Linear/AFBC, HSR, Memoryless). */
int32_t nm_mali_csf_emit_render_pass_cs(NmMaliGpuArena *arena,
                                        const NmMaliCsfHwProps *hw,
                                        const NmMaliCsfRenderPass *params,
                                        NmMaliCsfRenderPassOut *out);

/* Query whether a render-target blend equation requires a compiled Valhall v13 blend shader
 * (non-opaque float factors, asymmetric Porter-Duff, MIN/MAX, non-blendable format, or non-homogeneous constant). */
bool nm_mali_csf_blend_needs_shader(uint32_t color_format,
                                    const NmMaliCsfBlendState *bs,
                                    const float blend_const_rgba[4]);

/* Compile a native Valhall v13 blend shader binary via Mesa pan_blend_create_shader_v13 + pan_shader_compile.
 * Caller releases *out_bytes with nm_mali_csf_free_blend_shader_bytes(). */
int32_t nm_mali_csf_compile_blend_shader_ex(const NmMaliCsfHwProps *hw,
                                            uint32_t color_format,
                                            uint32_t rt_idx,
                                            uint32_t nr_samples,
                                            uint16_t src0_nir_type,
                                            uint16_t src1_nir_type,
                                            const NmMaliCsfBlendState *bs,
                                            const float blend_const_rgba[4],
                                            uint8_t **out_bytes,
                                            uint32_t *out_size);
int32_t nm_mali_csf_compile_blend_shader(const NmMaliCsfHwProps *hw,
                                         uint32_t color_format,
                                         uint32_t rt_idx,
                                         uint32_t nr_samples,
                                         uint16_t src0_nir_type,
                                         const NmMaliCsfBlendState *bs,
                                         const float blend_const_rgba[4],
                                         uint8_t **out_bytes,
                                         uint32_t *out_size);
void nm_mali_csf_free_blend_shader_bytes(uint8_t *bytes);

/* Map NmMaliCsfFormat enum to Mesa enum pipe_format (as uint32_t) for runtime blend-shader compilation. */
uint32_t nm_mali_csf_format_to_pipe_u32(uint32_t format);

/* Query whether a render pass with MTLLoadActionLoad requires Mali v13 pre-frame load shader(s).
 * Returns true if at least one of out_color_key / out_zs_key has size > 0. */
bool nm_mali_csf_query_fb_load_keys(const NmMaliCsfHwProps *hw,
                                    const NmMaliCsfRenderPass *params,
                                    NmMaliCsfFbLoadShaderKey *out_color_key,
                                    NmMaliCsfFbLoadShaderKey *out_zs_key);

/* Compile a native Mali Valhall v13 pre-frame load shader from a key returned by nm_mali_csf_query_fb_load_keys().
 * Caller releases *out_bytes with nm_mali_csf_free_blend_shader_bytes(). */
int32_t nm_mali_csf_compile_fb_load_shader(const NmMaliCsfHwProps *hw,
                                           const NmMaliCsfFbLoadShaderKey *key,
                                           uint8_t **out_bytes,
                                           uint32_t *out_size,
                                           uint32_t *out_work_reg_count,
                                           uint64_t *out_preload_mask,
                                           bool *out_sample_shading);

/* Thread-local short diagnostic reason for the most recent non-OK nm_mali_csf_* return. */
const char *nm_mali_csf_last_error(void);

/* Phase 5: Emit a unified single-subqueue CSF v13 command stream chaining Compute + RenderPass ops
 * with GPU-side FLUSH_CACHE2 + scoreboard synchronization between ops (1 GROUP_SUBMIT per batch!). */
int32_t nm_mali_csf_emit_batch_cs(NmMaliGpuArena *arena,
                                  const NmMaliCsfHwProps *hw,
                                  const NmMaliCsfBatchParams *params,
                                  NmMaliCsfBatchOut *out);

/* Tier-2 bindless descriptor packing helpers (32B MALI_TEXTURE / MALI_SAMPLER / NULL_DESCRIPTOR). */
int32_t nm_mali_csf_pack_texture_desc(const NmMaliCsfTextureBinding *tb,
                                      void *desc_32b_cpu,
                                      void *payload_cpu,
                                      uint64_t payload_gpu_va,
                                      uint32_t payload_capacity_bytes);
void nm_mali_csf_pack_sampler_desc(const NmMaliCsfSamplerBinding *sb,
                                   void *desc_32b_cpu);
void nm_mali_csf_pack_null_desc(void *desc_32b_cpu);

/* Wave 2.3 SnapOpt §4.2: Pipeline & DepthStencil Mali v13 immutable descriptor pre-baking APIs */
int32_t nm_mali_csf_bake_shader_program(const NmMaliCsfShaderDesc *s,
                                        NmMaliCsfBakedShaderProgram *out);
int32_t nm_mali_csf_bake_depth_stencil(const NmMaliCsfDepthStencilState *ds,
                                       NmMaliCsfBakedDepthStencil *out);
void nm_mali_csf_patch_depth_stencil_words(const NmMaliCsfBakedDepthStencil *baked,
                                           const NmMaliCsfDepthStencilState *dyn_ds,
                                           bool has_depth_plane,
                                           bool has_stencil_plane,
                                           bool depth_clamp_enable,
                                           bool fs_writes_depth,
                                           bool fs_writes_stencil,
                                           uint32_t out_words[8]);
int32_t nm_mali_csf_bake_render_pipeline(const NmMaliCsfShaderDesc *vs,
                                         const NmMaliCsfShaderDesc *fs,
                                         uint32_t color_count,
                                         const uint32_t *color_formats,
                                         const NmMaliCsfBlendState *color_blends,
                                         bool alpha_to_coverage,
                                         NmMaliCsfBakedRenderPipeline *out);

/* Wave 2.3 SnapOpt §4.3 P1: Extended-range XR10 format metadata & exact Apple Metal packing helpers */
bool nm_mali_csf_query_xr10_format_info(uint32_t mtl_pixel_format, NmMaliCsfXr10FormatInfo *out);
uint32_t nm_mali_csf_pack_bgr10_xr(float r, float g, float b);
void nm_mali_csf_unpack_bgr10_xr(uint32_t packed, float *out_r, float *out_g, float *out_b);
uint64_t nm_mali_csf_pack_bgra10_xr(float r, float g, float b, float a);
void nm_mali_csf_unpack_bgra10_xr(uint64_t packed, float *out_r, float *out_g, float *out_b, float *out_a);

/* Wave 3.0c P1-4: Intra-batch L2 flush mode control (-1 = NM_MALI_INTRA_L2_FLUSH env,
 * 0 = PanVK GPU->GPU L2=NONE + LSC=CLEAN_AND_INV + OTHER=INV, 1 = full L2=CLEAN_AND_INV). */
void nm_mali_csf_set_intra_l2_flush_override(int mode);

#ifdef __cplusplus
}
#endif

#endif /* NM_MALI_CSF_H */

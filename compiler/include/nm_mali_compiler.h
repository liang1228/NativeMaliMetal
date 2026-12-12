// SPDX-License-Identifier: MIT
// Stage-10 NativeMaliMetal Phase 1: Direct Apple AIR -> Mesa NIR -> Mali Valhall / Arm 5th Gen (PAN_ARCH=13) Compiler
// Zero metal2vulkan, zero SPIR-V, zero Vulkan/PanVK, zero freedreno/ir3, zero libLLVM.
#pragma once

#include "air_to_nir/air_to_nir.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace nm::mali {

static constexpr uint32_t NM_MALI_GPU_ID_VIOLIN_G925   = 0xD8300015u; /* Arch 13.8.3, r0p1 status 5 */
static constexpr uint32_t NM_MALI_VARIANT_VIOLIN_G925  = 4u;          /* G925-Immortalis variant */
static constexpr uint32_t NM_MALI_ARCH_G925            = 13u;
static constexpr uint32_t NM_MALI_CORES_VIOLIN_G925    = 16u;
static constexpr uint64_t NM_MALI_FEATURES_VIOLIN_G925 = 0xFu;

/* Mali Valhall Shader Resource Table (SRT) ABI (tables 0..11 and 60..63 are immediate-addressable) */
static constexpr uint32_t NM_MALI_SRT_TABLE_STAGE0     = 0u; /* Buffers 0..30, VA tbl 31, Tex 32..159, Smp 160..175, Inline 176..254, DummySmp 255 */
static constexpr uint32_t NM_MALI_SRT_TABLE_STORAGE    = 1u; /* Dual-use (read_write) storage textures at slot tex_index (0..127) when !fs_desc_set_1 */
static constexpr uint32_t NM_MALI_SRT_TABLE_FS         = 1u; /* Separate FS SRT when fs_desc_set_1=true */
static constexpr uint32_t NM_MALI_SRT_TABLE_BINDLESS   = 2u; /* Tier-2 dynamic texture/sampler heap */
static constexpr uint32_t NM_SRT_DUMMY_SAMPLER_SLOT    = 255u; /* Reserved Table 0 slot for Valhall TEX_FETCH dummy sampler */

/* Driver-reserved FAU (Fast Access Uniform) 32-bit word offsets (64-bit aligned pairs where noted) */
static constexpr uint32_t NM_MALI_FAU_CS_NUM_WORKGROUPS    = 0u;  /* uvec3: words 0..2 (total threadgroups_per_grid) */
static constexpr uint32_t NM_MALI_FAU_CS_WORKGROUP_SIZE    = 4u;  /* uvec3: words 4..6 (exact piece threads_per_threadgroup) */
static constexpr uint32_t NM_MALI_FAU_CS_BASE_WORKGROUP_ID = 8u;  /* uvec3: words 8..10 (piece base_wg_id) */
static constexpr uint32_t NM_MALI_FAU_CS_BASE_GLOBAL_ID    = 12u; /* uvec3: words 12..14 (piece base_global_id) */
static constexpr uint32_t NM_MALI_FAU_CS_THREADS_PER_GRID  = 16u; /* uvec3: words 16..18 (total threads_per_grid) */
static constexpr uint32_t NM_MALI_FAU_CS_RESERVED_WORDS    = 20u; /* 10 FAU 64-bit slots = 80 B */

static constexpr uint32_t NM_MALI_FAU_GFX_VIEWPORT_SCALE   = 0u;  /* vec3: words 0..2 */
static constexpr uint32_t NM_MALI_FAU_GFX_VIEWPORT_OFFSET  = 4u;  /* vec3: words 4..6 */
static constexpr uint32_t NM_MALI_FAU_GFX_FIRST_VERTEX     = 8u;  /* u32:  word 8 */
static constexpr uint32_t NM_MALI_FAU_GFX_BASE_INSTANCE    = 9u;  /* u32:  word 9 */
static constexpr uint32_t NM_MALI_FAU_GFX_NOPERSP_VARYINGS = 10u; /* u32:  word 10 */
static constexpr uint32_t NM_MALI_FAU_GFX_BLEND_CONST_RGBA = 12u; /* vec4: words 12..15 */
static constexpr uint32_t NM_MALI_FAU_GFX_RESERVED_WORDS   = 16u; /* 8 FAU 64-bit slots = 64 B */
static constexpr uint32_t NM_MALI_FAU_GFX_RT_CONV          = 16u; /* u32[8]: words 16..23 (INTERNAL_CONVERSION for LD_TILE) */
static constexpr uint32_t NM_MALI_FAU_GFX_RESERVED_WORDS_RT_CONV = 24u; /* 12 FAU 64-bit slots = 96 B */

enum NmMaliAirStatus : int32_t {
    NM_MALI_OK = 0,
    NM_MALI_ERR_INVALID_ARG = -1,
    NM_MALI_ERR_UNSUPPORTED_GPU = -2,
    NM_MALI_ERR_PARSE_FAILED = -3,
    NM_MALI_ERR_AIR_LOWER_FAILED = -4,
    NM_MALI_ERR_NIR_VALIDATE_FAILED = -5,
    NM_MALI_ERR_DESCRIPTOR_LOWER_FAILED = -6,
    NM_MALI_ERR_SYSVAL_LOWER_FAILED = -7,
    NM_MALI_ERR_VALHALL_COMPILE_FAILED = -8,
};

static constexpr uint32_t NM_MALI_MAX_VERTEX_ATTRS   = 31u;
static constexpr uint32_t NM_MALI_MAX_VERTEX_BUFFERS = 31u;

/* Exact Apple Metal MTLVertexFormat numeric values (MTLVertexDescriptor.h). */
enum NmVertexFormat : uint32_t {
    NM_VTX_FMT_INVALID                  = 0u,
    NM_VTX_FMT_UCHAR2                   = 1u,
    NM_VTX_FMT_UCHAR3                   = 2u,
    NM_VTX_FMT_UCHAR4                   = 3u,
    NM_VTX_FMT_CHAR2                    = 4u,
    NM_VTX_FMT_CHAR3                    = 5u,
    NM_VTX_FMT_CHAR4                    = 6u,
    NM_VTX_FMT_UCHAR2_NORM              = 7u,
    NM_VTX_FMT_UCHAR3_NORM              = 8u,
    NM_VTX_FMT_UCHAR4_NORM              = 9u,
    NM_VTX_FMT_CHAR2_NORM               = 10u,
    NM_VTX_FMT_CHAR3_NORM               = 11u,
    NM_VTX_FMT_CHAR4_NORM               = 12u,
    NM_VTX_FMT_USHORT2                  = 13u,
    NM_VTX_FMT_USHORT3                  = 14u,
    NM_VTX_FMT_USHORT4                  = 15u,
    NM_VTX_FMT_SHORT2                   = 16u,
    NM_VTX_FMT_SHORT3                   = 17u,
    NM_VTX_FMT_SHORT4                   = 18u,
    NM_VTX_FMT_USHORT2_NORM             = 19u,
    NM_VTX_FMT_USHORT3_NORM             = 20u,
    NM_VTX_FMT_USHORT4_NORM             = 21u,
    NM_VTX_FMT_SHORT2_NORM              = 22u,
    NM_VTX_FMT_SHORT3_NORM              = 23u,
    NM_VTX_FMT_SHORT4_NORM              = 24u,
    NM_VTX_FMT_HALF2                    = 25u,
    NM_VTX_FMT_HALF3                    = 26u,
    NM_VTX_FMT_HALF4                    = 27u,
    NM_VTX_FMT_FLOAT                    = 28u,
    NM_VTX_FMT_FLOAT2                   = 29u,
    NM_VTX_FMT_FLOAT3                   = 30u,
    NM_VTX_FMT_FLOAT4                   = 31u,
    NM_VTX_FMT_INT                      = 32u,
    NM_VTX_FMT_INT2                     = 33u,
    NM_VTX_FMT_INT3                     = 34u,
    NM_VTX_FMT_INT4                     = 35u,
    NM_VTX_FMT_UINT                     = 36u,
    NM_VTX_FMT_UINT2                    = 37u,
    NM_VTX_FMT_UINT3                    = 38u,
    NM_VTX_FMT_UINT4                    = 39u,
    NM_VTX_FMT_INT1010102_NORM          = 40u,
    NM_VTX_FMT_UINT1010102_NORM         = 41u,
    NM_VTX_FMT_UCHAR4_NORM_BGRA         = 42u,
    NM_VTX_FMT_UCHAR                    = 45u,
    NM_VTX_FMT_CHAR                     = 46u,
    NM_VTX_FMT_UCHAR_NORM               = 47u,
    NM_VTX_FMT_CHAR_NORM                = 48u,
    NM_VTX_FMT_USHORT                   = 49u,
    NM_VTX_FMT_SHORT                    = 50u,
    NM_VTX_FMT_USHORT_NORM              = 51u,
    NM_VTX_FMT_SHORT_NORM               = 52u,
    NM_VTX_FMT_HALF                     = 53u,
    NM_VTX_FMT_FLOAT_RG11B10            = 54u,
    NM_VTX_FMT_FLOAT_RGB9E5             = 55u,
};

/* Exact Apple Metal MTLVertexStepFunction numeric values. */
enum NmVertexStepFunction : uint32_t {
    NM_VERTEX_STEP_CONSTANT     = 0u,
    NM_VERTEX_STEP_PER_VERTEX   = 1u,
    NM_VERTEX_STEP_PER_INSTANCE = 2u,
};

struct NmVertexAttributeDesc {
    uint32_t format = NM_VTX_FMT_INVALID;
    uint32_t offset = 0u;
    uint32_t buffer_index = 0u;
};

struct NmVertexBufferLayoutDesc {
    uint32_t stride = 0u;
    uint32_t step_function = NM_VERTEX_STEP_PER_VERTEX;
    uint32_t step_rate = 1u;
};

struct NmVertexDescriptor {
    NmVertexAttributeDesc attrs[NM_MALI_MAX_VERTEX_ATTRS]{};
    NmVertexBufferLayoutDesc layouts[NM_MALI_MAX_VERTEX_BUFFERS]{};

    uint32_t active_attribute_count() const {
        uint32_t n = 0u;
        for (uint32_t i = 0u; i < NM_MALI_MAX_VERTEX_ATTRS; ++i) {
            if (attrs[i].format != NM_VTX_FMT_INVALID) ++n;
        }
        return n;
    }
};

struct NmMaliVaryingTag {
    uint32_t slot = 0u; /* NIR VARYING_SLOT_VAR0 + loc */
    std::string tag;    /* AIR stage_io_tag: "generated(...)" or "user(...)" */
};

struct NmNamedFuncConst {
    std::string name;
    nm::air::FuncConstBinding binding{};
};

struct NmLinkedFunctionCacheEntry {
    std::string symbol_key;
    std::string entry_name;
    uint8_t bitcode_sha256[32] = {};
    std::vector<nm::air::FuncConstBinding> func_constants;
};

struct NmMaliCompileOptions {
    uint32_t gpu_id = NM_MALI_GPU_ID_VIOLIN_G925;
    uint32_t gpu_variant = NM_MALI_VARIANT_VIOLIN_G925;
    uint32_t core_count = NM_MALI_CORES_VIOLIN_G925;
    uint64_t gpu_features = NM_MALI_FEATURES_VIOLIN_G925;
    bool allow_fp16 = true;
    bool fs_desc_set_1 = false;
    bool tier2_argbuf = false;
    bool no_idvs = false;
    bool verify_mtlb_sha256 = false;
    bool zero_unspecified_func_constants = false;
    uint32_t fs_color_attachment_mask = 0xFFu; /* Active RT bitmask for FS LD_TILE / store_output pruning */
    bool capture_nir = false;
    bool capture_disasm = true;
    bool capture_stats = true;
    /* Optional Metal MTLVertexDescriptor for lowering VS [[stage_in]] load_input to Valhall LD_BUFFER. */
    NmVertexDescriptor vertex_desc{};
    /* Optional opaque struct pan_varying_layout copied from the linked Vertex Shader reflection. */
    const uint8_t *linked_vs_varying_layout = nullptr;
    size_t linked_vs_varying_layout_size = 0u;
    /* Optional linked VS output varying tags (slot -> stage_io_tag) for FS varying slot remapping. */
    std::vector<NmMaliVaryingTag> linked_vs_output_tags;
    /* Optional linked VS clip_distance_array_size (0..8) for FS nir_lower_clip_fs lowering. */
    uint32_t linked_vs_clip_distance_array_size = 0u;
    /* Optional named Metal function constants resolved against AirModule::func_constants by user_name. */
    std::vector<NmNamedFuncConst> named_func_constants;
    /* Optional deterministic cache identity for air_opts.linked_functions (symbol, entry, bitcode SHA-256, FCs). */
    std::vector<NmLinkedFunctionCacheEntry> linked_function_hashes;
    nm::air::LoweringOptions air_opts{};
};

struct NmMaliSysvalUsage {
    bool uses_num_workgroups = false;
    bool uses_workgroup_size = false;
    bool uses_base_workgroup_id = false;
    bool uses_base_global_id = false;
    bool uses_threads_per_grid = false;
    bool uses_viewport_scale = false;
    bool uses_viewport_offset = false;
    bool uses_first_vertex = false;
    bool uses_base_instance = false;
    bool uses_noperspective_varyings = false;
    bool uses_blend_const_color = false;
    bool uses_rt_conversion = false;
    uint32_t driver_fau_words = 0; /* 32-bit words reserved for sysvals */
};

struct NmMaliPipeStats {
    uint32_t code_size_bytes = 0;
    uint32_t registers_used = 0;
    uint32_t uniforms_used = 0;
    uint32_t loops = 0;
    uint32_t spills = 0;
    uint32_t fills = 0;
    float alu_cycles = 0.0f;
    float fma_cycles = 0.0f;
    float cvt_cycles = 0.0f;
    float sfu_cycles = 0.0f;
    float ls_cycles = 0.0f;
    float v_cycles = 0.0f;
    float t_cycles = 0.0f;
};

struct NmMaliFauImm {
    uint32_t word_index = 0; /* 32-bit FAU word index */
    uint32_t value = 0;      /* Compiler-promoted 32-bit immediate value */
};

struct NmMaliReflection {
    uint32_t gpu_id = 0;
    uint32_t arch = 0;
    uint32_t stage = NM_AIR_STAGE_UNKNOWN;
    std::string model_name;

    uint32_t binary_bytes = 0;
    uint32_t work_reg_count = 0;
    uint32_t tls_size_bytes = 0;
    uint32_t wls_size_bytes = 0;
    uint32_t fau_word_count = 0;      /* Total 32-bit FAU words (sysvals + promoted imms/UBOs) */
    uint32_t fau_imm_count = 0;
    uint32_t fau_reloc_count = 0;
    std::vector<NmMaliFauImm> fau_imms;
    uint64_t preload_mask = 0;
    uint64_t outputs_written = 0;
    uint32_t local_size[3] = {0, 0, 0};

    uint32_t srt_table_mask = 0;      /* Bitmask of Valhall SRT tables (0..31) referenced */
    uint32_t srt_max_slot[4] = {0, 0, 0, 0}; /* Max index+1 in tables 0..3 */
    uint64_t storage_tex_mask[2] = {0u, 0u}; /* Bitmask of Metal texture slots 0..127 used by image_{store,load,atomic} */
    uint64_t sampled_tex_mask[2] = {0u, 0u}; /* Bitmask of Metal texture slots 0..127 used by nir_tex_instr */
    uint64_t cube_txf_tex_mask[2] = {0u, 0u}; /* Bitmask of Metal texture slots 0..127 using txf on CUBE without 3D sample (needs 2D_ARRAY dim=2D, array_size=6*N) */

    uint32_t vs_no_psiz_offset = 0;
    uint32_t vs_varyings_generic_size_B = 0;
    uint32_t vs_clip_distance_array_size = 0; /* VS clip_distance count (0..8) for linked FS nir_lower_clip_fs */

    bool uses_fp16 = false;
    bool uses_bindless = false;
    bool uses_dummy_sampler = false;
    bool uses_global_mem = false;
    bool writes_global = false;
    bool contains_barrier = false;
    bool cs_allow_merging_workgroups = false;
    bool vs_idvs = false;
    bool vs_secondary_enable = false;
    bool vs_writes_point_size = false;
    bool vs_needs_extended_fifo = false;
    bool fs_can_early_z = false;
    bool fs_can_fpk = false;
    bool fs_can_discard = false;
    bool fs_writes_depth = false;
    bool fs_writes_stencil = false;
    bool fs_writes_coverage = false;
    bool fs_reads_primitive_id = false;
    bool fs_sidefx = false;
    bool fs_uses_ld_var = false;
    bool fs_uses_flat_shading = false;
    bool fs_reads_frag_coord = false;
    bool ftz_fp16 = false;
    bool ftz_fp32 = false;

    uint32_t fs_noperspective_varyings = 0; /* Bitmask passed to VS NM_MALI_FAU_GFX_NOPERSP_VARYINGS */
    uint32_t fs_fb_fetch_mask = 0;          /* Color attachment bitmask read via Valhall native LD_TILE */
    uint16_t fs_blend_src_type[8] = {};     /* Mesa nir_alu_type per RT output for Valhall blend shaders */
    uint16_t fs_blend_src1_type = 0;        /* Mesa nir_alu_type for dual-source blend src1 (index(1)) */
    std::vector<uint8_t> varying_layout_bytes; /* Opaque struct pan_varying_layout for VS->FS linkage */
    std::vector<NmMaliVaryingTag> vs_output_tags; /* VS output VARYING_SLOT_VARn -> stage_io_tag map */
    std::vector<NmAirInlineSamplerInfo> inline_samplers; /* AIR constexpr samplers mapped to SRT 176..191 */

    NmMaliSysvalUsage sysvals{};
    NmMaliPipeStats stats{};
    NmMaliPipeStats stats_idvs_varying{};
};

struct NmMaliCompileResult {
    NmMaliAirStatus status = NM_MALI_OK;
    NmAirStatus air_status = NM_AIR_OK;
    std::string error_detail;
    std::vector<uint8_t> valhall_bytes;
    uint8_t binary_sha256[32] = {};
    NmMaliReflection reflection{};
    nm::air::LoweredReflectionMeta air_meta{};
    std::string nir_pre_pan_text;
    std::string nir_post_pan_text;
    std::string disasm_text;
    std::string stats_text;
    double air_to_nir_ms = 0.0;
    double pan_compile_ms = 0.0;
};

/* Compiles a parsed AirModule entry directly to Mali Valhall / 5th Gen (PAN_ARCH=13) machine code. */
NmMaliCompileResult nm_mali_compile_air_module(const nm::air::AirModule &mod,
                                               const nm::air::AirEntryPointMeta &entry,
                                               const NmMaliCompileOptions &opts);

/* Compiles raw Apple AIR bitcode or MTLB bytes by function name directly to Mali Valhall machine code. */
NmMaliCompileResult nm_mali_compile_air_bytes(const uint8_t *bytes,
                                              size_t size,
                                              const std::string &entry_name,
                                              const NmMaliCompileOptions &opts);

struct NmMaliLibraryFunctionInfo {
    std::string name;
    uint32_t stage = NM_AIR_STAGE_UNKNOWN; /* NmAirShaderStage */
    std::vector<NmAirFuncConstInfo> func_constants;
};

/* Inspects an Apple MTLB / universal fat metallib or raw AIR bitcode buffer without compiling it. */
bool nm_mali_inspect_air_library(const uint8_t *bytes,
                                 size_t size,
                                 std::vector<NmMaliLibraryFunctionInfo> &out_functions,
                                 std::string &out_err);

/* Parses a visible/linked Apple AIR function from an MTLB or raw AIR bitcode buffer for inlining. */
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
    std::string &out_err);

/* On-demand metadata-only Tier-2 argument-buffer layout inspection (aligned with NativeMetal PR #65)
 * for -[MTLFunction newArgumentEncoderWithBufferIndex:] and
 * -[MTLArgumentEncoder newArgumentEncoderForBufferAtIndex:]. */
enum NmMaliArgBufFieldKind : uint32_t {
    NM_MALI_ARGBUF_CONSTANT = 0u,
    NM_MALI_ARGBUF_BUFFER   = 1u,
    NM_MALI_ARGBUF_TEXTURE  = 2u,
    NM_MALI_ARGBUF_SAMPLER  = 3u,
    NM_MALI_ARGBUF_VFT      = 4u,
};

struct NmMaliArgBufSlot {
    uint32_t argument_index = 0u;      /* Flattened Metal [[id(N)]] index */
    uint32_t kind = NM_MALI_ARGBUF_CONSTANT;
    uint32_t byte_offset = 0u;         /* Byte offset from start of this argument buffer */
    uint32_t byte_size = 0u;           /* Byte size (8 for resource handles; exact size for constants) */
    uint32_t nested_layout = UINT32_MAX; /* Index into layouts[] for nested air.indirect_buffer, or UINT32_MAX */
};

struct NmMaliArgBufLayout {
    uint32_t encoded_length = 0u;
    uint32_t alignment = 1u;
    uint32_t slot_start = 0u;
    uint32_t slot_count = 0u;
};

struct NmMaliInspectedArgBuf {
    std::vector<NmMaliArgBufLayout> layouts; /* layouts[0] is the root argument buffer */
    std::vector<NmMaliArgBufSlot> slots;
};

bool nm_mali_inspect_argument_buffer(
    const uint8_t *bytes,
    size_t size,
    const std::string &function_name,
    uint32_t buffer_index,
    const std::unordered_map<uint32_t, nm::air::FuncConstBinding> &indexed_fcs,
    const std::vector<NmNamedFuncConst> &named_fcs,
    NmMaliInspectedArgBuf &out_argbuf,
    std::string &out_err);

/* Metadata-only AIR argument & type reflection for MTLComputePipelineReflection /
 * MTLRenderPipelineReflection / -[MTLFunction reflectionWithOptions:] (CoreImage & Metal SPI).
 * Pure AIR metadata parsing — ZERO ir3 / Vulkan / LLVM dependencies. */
struct NmMaliReflTypeNode {
    uint32_t data_type = 0u;              /* MTLDataType */
    uint32_t access = 0u;                 /* MTLBindingAccess (0=RO, 1=RW, 2=WO) */
    uint32_t alignment = 0u;
    uint32_t data_size = 0u;
    uint32_t element_type_idx = UINT32_MAX;
    uint32_t member_start = 0u;
    uint32_t member_count = 0u;
    uint32_t array_length = 0u;
    uint32_t array_stride = 0u;
    uint32_t arg_index_stride = 0u;
    uint32_t texture_type = 0u;           /* MTLTextureType */
    uint32_t texture_data_type = 0u;      /* MTLDataType */
    uint32_t is_depth_texture = 0u;
    uint32_t is_argument_buffer = 0u;
};

struct NmMaliReflStructMember {
    std::string name;
    uint32_t offset = 0u;
    uint32_t data_type = 0u;              /* MTLDataType */
    uint32_t type_idx = UINT32_MAX;
    uint32_t argument_index = UINT32_MAX;
};

struct NmMaliReflArgument {
    std::string name;
    uint32_t type = 0u;                   /* MTLArgumentType / MTLBindingType */
    uint32_t access = 0u;                 /* MTLBindingAccess */
    uint32_t index = 0u;
    bool active = true;
    uint32_t array_length = 0u;
    uint32_t buffer_alignment = 0u;
    uint32_t buffer_data_size = 0u;
    uint32_t buffer_data_type = 0u;
    uint32_t buffer_type_idx = UINT32_MAX;
    uint32_t pointer_type_idx = UINT32_MAX;
    uint32_t threadgroup_alignment = 0u;
    uint32_t threadgroup_data_size = 0u;
    uint32_t texture_type = 0u;
    uint32_t texture_data_type = 0u;
    bool is_depth_texture = false;
    bool is_multisampled = false;
};

struct NmMaliInspectedReflection {
    uint32_t stage = NM_AIR_STAGE_UNKNOWN;
    std::vector<NmMaliReflArgument> arguments;
    std::vector<NmMaliReflTypeNode> types;
    std::vector<NmMaliReflStructMember> members;
};

bool nm_mali_inspect_function_reflection(
    const uint8_t *bytes,
    size_t size,
    const std::string &function_name,
    const std::unordered_map<uint32_t, nm::air::FuncConstBinding> &indexed_fcs,
    const std::vector<NmNamedFuncConst> &named_fcs,
    NmMaliInspectedReflection &out_refl,
    std::string &out_err);

} // namespace nm::mali

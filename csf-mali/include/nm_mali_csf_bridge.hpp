// SPDX-License-Identifier: MIT
// Inline C++20 bridge: Phase 1 NmMaliCompileResult -> Phase 2 NmMaliCsfShaderDesc (zero FFI overhead).
#pragma once

#include "nm_mali_compiler.h"
#include "nm_mali_csf.h"

#include <vector>

namespace nm::mali {

static_assert(static_cast<uint32_t>(NM_MALI_CSF_STAGE_VERTEX) == static_cast<uint32_t>(NM_AIR_STAGE_VERTEX),
              "Stage enum ABI mismatch (VERTEX)");
static_assert(static_cast<uint32_t>(NM_MALI_CSF_STAGE_FRAGMENT) == static_cast<uint32_t>(NM_AIR_STAGE_FRAGMENT),
              "Stage enum ABI mismatch (FRAGMENT)");
static_assert(static_cast<uint32_t>(NM_MALI_CSF_STAGE_COMPUTE) == static_cast<uint32_t>(NM_AIR_STAGE_COMPUTE),
              "Stage enum ABI mismatch (COMPUTE)");

struct UploadedShader {
    NmMaliCsfShaderDesc desc{};
    std::vector<NmMaliCsfFauImm> fau_imms_storage;
    std::vector<NmMaliCsfInlineSamplerDesc> inline_samplers_storage;
};

inline int32_t upload_compiled_shader(NmMaliGpuArena *arena,
                                      const NmMaliCompileResult &compiled,
                                      UploadedShader &out) {
    out = UploadedShader{};
    if (!arena || compiled.status != NM_MALI_OK || compiled.valhall_bytes.empty()) {
        return NM_MALI_CSF_ERR_INVALID_ARG;
    }

    uint64_t code_va = 0;
    int32_t rc = nm_mali_arena_upload(arena, compiled.valhall_bytes.data(),
                                      compiled.valhall_bytes.size(), 64u, &code_va);
    if (rc != NM_MALI_CSF_OK) return rc;

    const NmMaliReflection &r = compiled.reflection;
    out.fau_imms_storage.reserve(r.fau_imms.size());
    for (const auto &imm : r.fau_imms) {
        out.fau_imms_storage.push_back(NmMaliCsfFauImm{imm.word_index, imm.value});
    }
    out.inline_samplers_storage.reserve(r.inline_samplers.size());
    for (const auto &is : r.inline_samplers) {
        NmMaliCsfInlineSamplerDesc c{};
        c.desc_slot = is.desc_slot;
        c.address_s = is.address_s;
        c.address_t = is.address_t;
        c.address_r = is.address_r;
        c.mag_filter = is.mag_filter;
        c.min_filter = is.min_filter;
        c.mip_filter = is.mip_filter;
        c.unnormalized_coords = is.unnormalized_coords;
        c.compare_func = is.compare_func;
        c.max_anisotropy = is.max_anisotropy;
        c.border_color = is.border_color;
        c.lod_min = is.lod_min;
        c.lod_max = is.lod_max;
        out.inline_samplers_storage.push_back(c);
    }

    NmMaliCsfShaderDesc &d = out.desc;
    d.stage = r.stage;
    d.code_gpu_va = code_va;
    d.code_bytes = r.binary_bytes;
    d.work_reg_count = r.work_reg_count;
    d.tls_size_bytes = r.tls_size_bytes;
    d.wls_size_bytes = r.wls_size_bytes;
    d.preload_mask = r.preload_mask;
    d.fau_word_count = r.fau_word_count;
    d.driver_fau_words = r.sysvals.driver_fau_words;
    d.fau_imms = out.fau_imms_storage.empty() ? nullptr : out.fau_imms_storage.data();
    d.fau_imm_count = static_cast<uint32_t>(out.fau_imms_storage.size());
    d.local_size[0] = r.local_size[0];
    d.local_size[1] = r.local_size[1];
    d.local_size[2] = r.local_size[2];
    d.vs_no_psiz_offset = r.vs_no_psiz_offset;
    d.vs_varyings_generic_size_B = r.vs_varyings_generic_size_B;
    d.contains_barrier = r.contains_barrier;
    d.writes_global = r.writes_global;
    d.ftz_fp16 = r.ftz_fp16;
    d.ftz_fp32 = r.ftz_fp32;
    d.cs_allow_merging_workgroups = r.cs_allow_merging_workgroups;
    d.vs_idvs = r.vs_idvs;
    d.vs_secondary_enable = r.vs_secondary_enable;
    d.vs_writes_point_size = r.vs_writes_point_size;
    d.vs_needs_extended_fifo = r.vs_needs_extended_fifo;
    d.fs_can_early_z = r.fs_can_early_z;
    d.fs_can_fpk = r.fs_can_fpk;
    d.fs_can_discard = r.fs_can_discard;
    d.fs_writes_depth = r.fs_writes_depth;
    d.fs_writes_stencil = r.fs_writes_stencil;
    d.fs_writes_coverage = r.fs_writes_coverage;
    d.fs_reads_primitive_id = r.fs_reads_primitive_id;
    d.fs_sidefx = r.fs_sidefx;
    d.fs_rt_written_mask = (r.stage == NM_AIR_STAGE_FRAGMENT)
        ? static_cast<uint32_t>((r.outputs_written >> 4u) & 0xFFu) /* FRAG_RESULT_DATA0 == 4 */
        : 0u;
    d.fs_rt_written_mask_valid = (r.stage == NM_AIR_STAGE_FRAGMENT);
    d.fs_noperspective_varyings = r.fs_noperspective_varyings;
    d.fs_fb_fetch_mask = r.fs_fb_fetch_mask;
    d.inline_samplers = out.inline_samplers_storage.empty() ? nullptr : out.inline_samplers_storage.data();
    d.inline_sampler_count = static_cast<uint32_t>(out.inline_samplers_storage.size());
    d.srt_max_slot0 = r.srt_max_slot[0];
    d.uses_dummy_sampler = r.uses_dummy_sampler;
    d.srt_max_slot1 = r.srt_max_slot[1];
    return NM_MALI_CSF_OK;
}

} // namespace nm::mali

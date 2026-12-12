// SPDX-License-Identifier: MIT
// Stage-10 NativeMaliMetal Phase 3: Reboot-Persistent .nmvalhall Disk Shader & Pipeline Cache
#include "nm_valhall_cache.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <CommonCrypto/CommonDigest.h>
#endif

namespace nm::mali {

namespace {

/* ---------------- FIPS 180-4 SHA-256 (self-contained, endian-safe) ---------------- */

struct Sha256Ctx {
    uint32_t h[8];
    uint64_t bit_len;
    uint8_t buf[64];
    size_t buf_len;
};

static constexpr uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

inline uint32_t rotr32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

void sha256_init(Sha256Ctx &c) {
    c.h[0] = 0x6a09e667u;
    c.h[1] = 0xbb67ae85u;
    c.h[2] = 0x3c6ef372u;
    c.h[3] = 0xa54ff53au;
    c.h[4] = 0x510e527fu;
    c.h[5] = 0x9b05688cu;
    c.h[6] = 0x1f83d9abu;
    c.h[7] = 0x5be0cd19u;
    c.bit_len = 0u;
    c.buf_len = 0u;
}

void sha256_compress(Sha256Ctx &c, const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = (uint32_t(block[i * 4 + 0]) << 24u) |
               (uint32_t(block[i * 4 + 1]) << 16u) |
               (uint32_t(block[i * 4 + 2]) << 8u) |
               uint32_t(block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = rotr32(w[i - 15], 7u) ^ rotr32(w[i - 15], 18u) ^ (w[i - 15] >> 3u);
        uint32_t s1 = rotr32(w[i - 2], 17u) ^ rotr32(w[i - 2], 19u) ^ (w[i - 2] >> 10u);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = c.h[0], b = c.h[1], cc = c.h[2], d = c.h[3];
    uint32_t e = c.h[4], f = c.h[5], g = c.h[6], hh = c.h[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = hh + S1 + ch + kSha256K[i] + w[i];
        uint32_t S0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
        uint32_t maj = (a & b) ^ (a & cc) ^ (b & cc);
        uint32_t t2 = S0 + maj;

        hh = g;
        g = f;
        f = e;
        e = d + t1;
        d = cc;
        cc = b;
        b = a;
        a = t1 + t2;
    }
    c.h[0] += a; c.h[1] += b; c.h[2] += cc; c.h[3] += d;
    c.h[4] += e; c.h[5] += f; c.h[6] += g;  c.h[7] += hh;
}

void sha256_update(Sha256Ctx &c, const void *data, size_t len) {
    if (!data || len == 0u) return;
    const uint8_t *p = static_cast<const uint8_t *>(data);
    c.bit_len += uint64_t(len) * 8u;
    while (len > 0u) {
        size_t take = 64u - c.buf_len;
        if (take > len) take = len;
        std::memcpy(c.buf + c.buf_len, p, take);
        c.buf_len += take;
        p += take;
        len -= take;
        if (c.buf_len == 64u) {
            sha256_compress(c, c.buf);
            c.buf_len = 0u;
        }
    }
}

void sha256_final(Sha256Ctx &c, uint8_t out[32]) {
    c.buf[c.buf_len++] = 0x80u;
    if (c.buf_len > 56u) {
        std::memset(c.buf + c.buf_len, 0, 64u - c.buf_len);
        sha256_compress(c, c.buf);
        c.buf_len = 0u;
    }
    std::memset(c.buf + c.buf_len, 0, 56u - c.buf_len);
    for (int i = 0; i < 8; ++i) {
        c.buf[56 + i] = static_cast<uint8_t>((c.bit_len >> (56u - 8u * i)) & 0xFFu);
    }
    sha256_compress(c, c.buf);
    for (int i = 0; i < 8; ++i) {
        out[i * 4 + 0] = static_cast<uint8_t>((c.h[i] >> 24u) & 0xFFu);
        out[i * 4 + 1] = static_cast<uint8_t>((c.h[i] >> 16u) & 0xFFu);
        out[i * 4 + 2] = static_cast<uint8_t>((c.h[i] >> 8u) & 0xFFu);
        out[i * 4 + 3] = static_cast<uint8_t>(c.h[i] & 0xFFu);
    }
}

template <typename T>
void hash_pod(Sha256Ctx &c, const T &v) {
    sha256_update(c, &v, sizeof(T));
}

void hash_str(Sha256Ctx &c, const std::string &s) {
    uint32_t n = static_cast<uint32_t>(s.size());
    hash_pod(c, n);
    if (n > 0u) sha256_update(c, s.data(), n);
}

/* ---------------- Fixed-layout On-Disk Binary Format (.nmvalhall v1) ---------------- */

struct NmValhallDiskHeader {
    uint8_t  magic[4];            /* "NMVH" */
    uint32_t format_version;
    uint32_t abi_version;
    uint32_t gpu_id;
    uint32_t gpu_variant;
    uint32_t arch;
    uint32_t core_count;
    uint32_t valhall_bytes_len;
    uint32_t fau_imm_count;
    uint32_t model_name_len;
    uint32_t reflection_blob_len;
    uint32_t reserved;
    uint8_t  key_sha256[32];
    uint8_t  binary_sha256[32];
    uint8_t  file_sha256[32];     /* SHA-256 over [0..offsetof(file_sha256)) + full body */
};
static_assert(sizeof(NmValhallDiskHeader) == 144u, "NmValhallDiskHeader size drift");

struct NmValhallSerializedPipeStats {
    uint32_t code_size_bytes;
    uint32_t registers_used;
    uint32_t uniforms_used;
    uint32_t loops;
    uint32_t spills;
    uint32_t fills;
    float alu_cycles;
    float fma_cycles;
    float cvt_cycles;
    float sfu_cycles;
    float ls_cycles;
    float v_cycles;
    float t_cycles;
};

struct NmValhallSerializedReflection {
    uint32_t gpu_id;
    uint32_t arch;
    uint32_t stage;
    uint32_t binary_bytes;
    uint32_t work_reg_count;
    uint32_t tls_size_bytes;
    uint32_t wls_size_bytes;
    uint32_t fau_word_count;
    uint32_t fau_imm_count;
    uint32_t fau_reloc_count;
    uint64_t preload_mask;
    uint64_t outputs_written;
    uint32_t local_size[3];
    uint32_t srt_table_mask;
    uint32_t srt_max_slot[4];
    uint64_t storage_tex_mask[2];
    uint64_t sampled_tex_mask[2];
    uint64_t cube_txf_tex_mask[2];
    uint32_t vs_no_psiz_offset;
    uint32_t vs_varyings_generic_size_B;
    uint32_t vs_clip_distance_array_size;
    uint32_t driver_fau_words;
    uint32_t bool_flags;          /* packed reflection booleans */
    uint32_t sysval_flags;        /* packed sysval usage booleans */
    uint32_t fs_noperspective_varyings;
    uint32_t fs_fb_fetch_mask;
    uint32_t varying_layout_len;
    uint32_t inline_sampler_count;
    uint32_t vs_output_tags_blob_len;
    uint16_t fs_blend_src1_type;
    uint16_t reserved_pad16;
    uint16_t fs_blend_src_type[8];
    double   original_compile_ms;
    NmValhallSerializedPipeStats stats;
    NmValhallSerializedPipeStats stats_idvs_varying;
};

static std::vector<uint8_t> encode_varying_tags(const std::vector<NmMaliVaryingTag> &tags) {
    if (tags.empty()) return {};
    std::vector<uint8_t> out;
    const uint32_t count = static_cast<uint32_t>(tags.size());
    out.resize(sizeof(uint32_t));
    std::memcpy(out.data(), &count, sizeof(uint32_t));
    for (const auto &t : tags) {
        const uint32_t sl = t.slot;
        const uint32_t len = static_cast<uint32_t>(t.tag.size());
        const size_t pos = out.size();
        out.resize(pos + 2u * sizeof(uint32_t) + len);
        std::memcpy(out.data() + pos, &sl, sizeof(uint32_t));
        std::memcpy(out.data() + pos + sizeof(uint32_t), &len, sizeof(uint32_t));
        if (len > 0u) {
            std::memcpy(out.data() + pos + 2u * sizeof(uint32_t), t.tag.data(), len);
        }
    }
    return out;
}

static bool decode_varying_tags(const uint8_t *data, size_t len, std::vector<NmMaliVaryingTag> &out) {
    out.clear();
    if (len == 0u) return true;
    if (!data || len < sizeof(uint32_t)) return false;
    uint32_t count = 0u;
    std::memcpy(&count, data, sizeof(uint32_t));
    if (count > 64u) return false;
    size_t off = sizeof(uint32_t);
    out.reserve(count);
    for (uint32_t i = 0u; i < count; ++i) {
        if (off + 2u * sizeof(uint32_t) > len) return false;
        uint32_t sl = 0u, slen = 0u;
        std::memcpy(&sl, data + off, sizeof(uint32_t));
        std::memcpy(&slen, data + off + sizeof(uint32_t), sizeof(uint32_t));
        off += 2u * sizeof(uint32_t);
        if (slen > 512u || off + slen > len) return false;
        NmMaliVaryingTag vt{};
        vt.slot = sl;
        vt.tag.assign(reinterpret_cast<const char *>(data + off), slen);
        off += slen;
        out.push_back(std::move(vt));
    }
    return off == len;
}

struct NmValhallDiskFauImm {
    uint32_t word_index;
    uint32_t value;
};
static_assert(sizeof(NmValhallDiskFauImm) == 8u, "NmValhallDiskFauImm size drift");

NmValhallSerializedPipeStats pack_stats(const NmMaliPipeStats &s) {
    return NmValhallSerializedPipeStats{
        s.code_size_bytes, s.registers_used, s.uniforms_used, s.loops, s.spills, s.fills,
        s.alu_cycles, s.fma_cycles, s.cvt_cycles, s.sfu_cycles, s.ls_cycles, s.v_cycles, s.t_cycles,
    };
}

NmMaliPipeStats unpack_stats(const NmValhallSerializedPipeStats &s) {
    NmMaliPipeStats out{};
    out.code_size_bytes = s.code_size_bytes;
    out.registers_used = s.registers_used;
    out.uniforms_used = s.uniforms_used;
    out.loops = s.loops;
    out.spills = s.spills;
    out.fills = s.fills;
    out.alu_cycles = s.alu_cycles;
    out.fma_cycles = s.fma_cycles;
    out.cvt_cycles = s.cvt_cycles;
    out.sfu_cycles = s.sfu_cycles;
    out.ls_cycles = s.ls_cycles;
    out.v_cycles = s.v_cycles;
    out.t_cycles = s.t_cycles;
    return out;
}

NmValhallSerializedReflection pack_reflection(const NmMaliReflection &r,
                                              double orig_ms,
                                              uint32_t vs_tags_blob_len) {
    NmValhallSerializedReflection out{};
    out.gpu_id = r.gpu_id;
    out.arch = r.arch;
    out.stage = r.stage;
    out.binary_bytes = r.binary_bytes;
    out.work_reg_count = r.work_reg_count;
    out.tls_size_bytes = r.tls_size_bytes;
    out.wls_size_bytes = r.wls_size_bytes;
    out.fau_word_count = r.fau_word_count;
    out.fau_imm_count = static_cast<uint32_t>(r.fau_imms.size());
    out.fau_reloc_count = r.fau_reloc_count;
    out.preload_mask = r.preload_mask;
    out.outputs_written = r.outputs_written;
    for (int i = 0; i < 3; ++i) out.local_size[i] = r.local_size[i];
    out.srt_table_mask = r.srt_table_mask;
    for (int i = 0; i < 4; ++i) out.srt_max_slot[i] = r.srt_max_slot[i];
    out.storage_tex_mask[0] = r.storage_tex_mask[0];
    out.storage_tex_mask[1] = r.storage_tex_mask[1];
    out.sampled_tex_mask[0] = r.sampled_tex_mask[0];
    out.sampled_tex_mask[1] = r.sampled_tex_mask[1];
    out.cube_txf_tex_mask[0] = r.cube_txf_tex_mask[0];
    out.cube_txf_tex_mask[1] = r.cube_txf_tex_mask[1];
    out.vs_no_psiz_offset = r.vs_no_psiz_offset;
    out.vs_varyings_generic_size_B = r.vs_varyings_generic_size_B;
    out.vs_clip_distance_array_size = r.vs_clip_distance_array_size;
    out.driver_fau_words = r.sysvals.driver_fau_words;

    uint32_t bf = 0u;
    if (r.uses_fp16)                   bf |= (1u << 0);
    if (r.uses_bindless)               bf |= (1u << 1);
    if (r.uses_global_mem)             bf |= (1u << 2);
    if (r.writes_global)               bf |= (1u << 3);
    if (r.contains_barrier)            bf |= (1u << 4);
    if (r.cs_allow_merging_workgroups) bf |= (1u << 5);
    if (r.vs_idvs)                     bf |= (1u << 6);
    if (r.vs_secondary_enable)         bf |= (1u << 7);
    if (r.vs_writes_point_size)        bf |= (1u << 8);
    if (r.vs_needs_extended_fifo)      bf |= (1u << 9);
    if (r.fs_can_early_z)              bf |= (1u << 10);
    if (r.fs_can_fpk)                  bf |= (1u << 11);
    if (r.fs_can_discard)              bf |= (1u << 12);
    if (r.fs_writes_depth)             bf |= (1u << 13);
    if (r.fs_writes_stencil)           bf |= (1u << 14);
    if (r.fs_writes_coverage)          bf |= (1u << 15);
    if (r.fs_reads_primitive_id)       bf |= (1u << 16);
    if (r.fs_sidefx)                   bf |= (1u << 17);
    if (r.fs_uses_ld_var)              bf |= (1u << 18);
    if (r.fs_uses_flat_shading)        bf |= (1u << 19);
    if (r.fs_reads_frag_coord)         bf |= (1u << 20);
    if (r.ftz_fp16)                    bf |= (1u << 21);
    if (r.ftz_fp32)                    bf |= (1u << 22);
    if (r.uses_dummy_sampler)          bf |= (1u << 23);
    out.bool_flags = bf;

    uint32_t sf = 0u;
    if (r.sysvals.uses_num_workgroups)       sf |= (1u << 0);
    if (r.sysvals.uses_workgroup_size)       sf |= (1u << 1);
    if (r.sysvals.uses_base_workgroup_id)    sf |= (1u << 2);
    if (r.sysvals.uses_viewport_scale)       sf |= (1u << 3);
    if (r.sysvals.uses_viewport_offset)      sf |= (1u << 4);
    if (r.sysvals.uses_first_vertex)         sf |= (1u << 5);
    if (r.sysvals.uses_base_instance)        sf |= (1u << 6);
    if (r.sysvals.uses_noperspective_varyings) sf |= (1u << 7);
    if (r.sysvals.uses_blend_const_color)    sf |= (1u << 8);
    if (r.sysvals.uses_rt_conversion)        sf |= (1u << 9);
    if (r.sysvals.uses_base_global_id)       sf |= (1u << 10);
    if (r.sysvals.uses_threads_per_grid)     sf |= (1u << 11);
    out.sysval_flags = sf;
    out.fs_noperspective_varyings = r.fs_noperspective_varyings;
    out.fs_fb_fetch_mask = r.fs_fb_fetch_mask;
    out.varying_layout_len = static_cast<uint32_t>(r.varying_layout_bytes.size());
    out.inline_sampler_count = static_cast<uint32_t>(r.inline_samplers.size());
    out.vs_output_tags_blob_len = vs_tags_blob_len;
    out.fs_blend_src1_type = r.fs_blend_src1_type;
    out.reserved_pad16 = 0u;
    for (int i = 0; i < 8; ++i) out.fs_blend_src_type[i] = r.fs_blend_src_type[i];

    out.original_compile_ms = orig_ms;
    out.stats = pack_stats(r.stats);
    out.stats_idvs_varying = pack_stats(r.stats_idvs_varying);
    return out;
}

NmMaliReflection unpack_reflection(const NmValhallSerializedReflection &in,
                                   const std::string &model_name,
                                   const std::vector<NmMaliFauImm> &fau_imms,
                                   std::vector<uint8_t> varying_bytes,
                                   std::vector<NmAirInlineSamplerInfo> inline_smps,
                                   std::vector<NmMaliVaryingTag> vs_output_tags) {
    NmMaliReflection r{};
    r.gpu_id = in.gpu_id;
    r.arch = in.arch;
    r.stage = in.stage;
    r.model_name = model_name;
    r.binary_bytes = in.binary_bytes;
    r.work_reg_count = in.work_reg_count;
    r.tls_size_bytes = in.tls_size_bytes;
    r.wls_size_bytes = in.wls_size_bytes;
    r.fau_word_count = in.fau_word_count;
    r.fau_imm_count = in.fau_imm_count;
    r.fau_reloc_count = in.fau_reloc_count;
    r.fau_imms = fau_imms;
    r.preload_mask = in.preload_mask;
    r.outputs_written = in.outputs_written;
    for (int i = 0; i < 3; ++i) r.local_size[i] = in.local_size[i];
    r.srt_table_mask = in.srt_table_mask;
    for (int i = 0; i < 4; ++i) r.srt_max_slot[i] = in.srt_max_slot[i];
    r.storage_tex_mask[0] = in.storage_tex_mask[0];
    r.storage_tex_mask[1] = in.storage_tex_mask[1];
    r.sampled_tex_mask[0] = in.sampled_tex_mask[0];
    r.sampled_tex_mask[1] = in.sampled_tex_mask[1];
    r.cube_txf_tex_mask[0] = in.cube_txf_tex_mask[0];
    r.cube_txf_tex_mask[1] = in.cube_txf_tex_mask[1];
    r.vs_no_psiz_offset = in.vs_no_psiz_offset;
    r.vs_varyings_generic_size_B = in.vs_varyings_generic_size_B;
    r.vs_clip_distance_array_size = in.vs_clip_distance_array_size;

    const uint32_t bf = in.bool_flags;
    r.uses_fp16                   = (bf & (1u << 0)) != 0u;
    r.uses_bindless               = (bf & (1u << 1)) != 0u;
    r.uses_global_mem             = (bf & (1u << 2)) != 0u;
    r.writes_global               = (bf & (1u << 3)) != 0u;
    r.contains_barrier            = (bf & (1u << 4)) != 0u;
    r.cs_allow_merging_workgroups = (bf & (1u << 5)) != 0u;
    r.vs_idvs                     = (bf & (1u << 6)) != 0u;
    r.vs_secondary_enable         = (bf & (1u << 7)) != 0u;
    r.vs_writes_point_size        = (bf & (1u << 8)) != 0u;
    r.vs_needs_extended_fifo      = (bf & (1u << 9)) != 0u;
    r.fs_can_early_z              = (bf & (1u << 10)) != 0u;
    r.fs_can_fpk                  = (bf & (1u << 11)) != 0u;
    r.fs_can_discard              = (bf & (1u << 12)) != 0u;
    r.fs_writes_depth             = (bf & (1u << 13)) != 0u;
    r.fs_writes_stencil           = (bf & (1u << 14)) != 0u;
    r.fs_writes_coverage          = (bf & (1u << 15)) != 0u;
    r.fs_reads_primitive_id       = (bf & (1u << 16)) != 0u;
    r.fs_sidefx                   = (bf & (1u << 17)) != 0u;
    r.fs_uses_ld_var              = (bf & (1u << 18)) != 0u;
    r.fs_uses_flat_shading        = (bf & (1u << 19)) != 0u;
    r.fs_reads_frag_coord         = (bf & (1u << 20)) != 0u;
    r.ftz_fp16                    = (bf & (1u << 21)) != 0u;
    r.ftz_fp32                    = (bf & (1u << 22)) != 0u;
    r.uses_dummy_sampler          = (bf & (1u << 23)) != 0u;

    const uint32_t sf = in.sysval_flags;
    r.sysvals.uses_num_workgroups         = (sf & (1u << 0)) != 0u;
    r.sysvals.uses_workgroup_size         = (sf & (1u << 1)) != 0u;
    r.sysvals.uses_base_workgroup_id      = (sf & (1u << 2)) != 0u;
    r.sysvals.uses_viewport_scale         = (sf & (1u << 3)) != 0u;
    r.sysvals.uses_viewport_offset        = (sf & (1u << 4)) != 0u;
    r.sysvals.uses_first_vertex           = (sf & (1u << 5)) != 0u;
    r.sysvals.uses_base_instance          = (sf & (1u << 6)) != 0u;
    r.sysvals.uses_noperspective_varyings = (sf & (1u << 7)) != 0u;
    r.sysvals.uses_blend_const_color      = (sf & (1u << 8)) != 0u;
    r.sysvals.uses_rt_conversion          = (sf & (1u << 9)) != 0u;
    r.sysvals.uses_base_global_id         = (sf & (1u << 10)) != 0u;
    r.sysvals.uses_threads_per_grid       = (sf & (1u << 11)) != 0u;
    r.sysvals.driver_fau_words = in.driver_fau_words;
    r.fs_noperspective_varyings = in.fs_noperspective_varyings;
    r.fs_fb_fetch_mask = in.fs_fb_fetch_mask;
    for (int i = 0; i < 8; ++i) r.fs_blend_src_type[i] = in.fs_blend_src_type[i];
    r.fs_blend_src1_type = in.fs_blend_src1_type;
    r.varying_layout_bytes = std::move(varying_bytes);
    r.inline_samplers = std::move(inline_smps);
    r.vs_output_tags = std::move(vs_output_tags);

    r.stats = unpack_stats(in.stats);
    r.stats_idvs_varying = unpack_stats(in.stats_idvs_varying);
    return r;
}

uint64_t pack_compile_flags(const NmMaliCompileOptions &opts) {
    uint64_t f = 0u;
    if (opts.allow_fp16)                 f |= (1ULL << 0);
    if (opts.fs_desc_set_1)              f |= (1ULL << 1);
    if (opts.tier2_argbuf)               f |= (1ULL << 2);
    if (opts.no_idvs)                    f |= (1ULL << 3);
    if (opts.air_opts.allow_fp16)        f |= (1ULL << 4);
    if (opts.air_opts.bindless)          f |= (1ULL << 5);
    if (opts.air_opts.fs_desc_set_1)     f |= (1ULL << 6);
    if (opts.air_opts.single_sample)     f |= (1ULL << 7);
    if (opts.air_opts.tier2_argbuf)      f |= (1ULL << 8);
    if (opts.zero_unspecified_func_constants) f |= (1ULL << 9);
    f |= (static_cast<uint64_t>(opts.air_opts.raster_sample_count & 0xFFu) << 16u);
    f |= (static_cast<uint64_t>(opts.fs_color_attachment_mask & 0xFFu) << 24u);
    f |= (static_cast<uint64_t>(std::min<uint32_t>(opts.linked_vs_clip_distance_array_size, 8u) & 0xFu) << 32u);
    return f;
}

void hash_specialization(const NmMaliCompileOptions &opts, uint8_t out[32]) {
    Sha256Ctx c;
    sha256_init(c);
    hash_pod(c, opts.air_opts.local_size_override[0]);
    hash_pod(c, opts.air_opts.local_size_override[1]);
    hash_pod(c, opts.air_opts.local_size_override[2]);
    hash_pod(c, opts.linked_vs_clip_distance_array_size);
    const uint32_t vl_len = (opts.linked_vs_varying_layout && opts.linked_vs_varying_layout_size > 0u)
                                ? static_cast<uint32_t>(opts.linked_vs_varying_layout_size)
                                : 0u;
    hash_pod(c, vl_len);
    if (vl_len > 0u) {
        sha256_update(c, opts.linked_vs_varying_layout, vl_len);
    }
    /* Wave 2.4 v2: Zero-heap stack-inline sorting for <= 32 function constants & bulk vertex_desc hashing
     * (100% bit-exact SHA-256 key parity with Format v7 / ABI v11!). */
    const uint32_t fc_n = static_cast<uint32_t>(opts.air_opts.func_constants.size());
    hash_pod(c, fc_n);
    if (fc_n > 0u) {
        uint32_t fc_stack[32];
        std::vector<uint32_t> fc_heap;
        uint32_t *fc_ptr = fc_stack;
        if (fc_n > 32u) {
            fc_heap.resize(fc_n);
            fc_ptr = fc_heap.data();
        }
        size_t fi = 0u;
        for (const auto &kv : opts.air_opts.func_constants) fc_ptr[fi++] = kv.first;
        std::sort(fc_ptr, fc_ptr + fc_n);
        for (uint32_t i = 0u; i < fc_n; ++i) {
            const auto &fc = opts.air_opts.func_constants.at(fc_ptr[i]);
            hash_pod(c, fc.index);
            hash_pod(c, fc.type);
            hash_pod(c, fc.size);
            sha256_update(c, fc.data, sizeof(fc.data));
        }
    }
    const uint32_t nfc_n = static_cast<uint32_t>(opts.named_func_constants.size());
    hash_pod(c, nfc_n);
    if (nfc_n > 0u) {
        size_t nfc_stack[32];
        std::vector<size_t> nfc_heap;
        size_t *nfc_ptr = nfc_stack;
        if (nfc_n > 32u) {
            nfc_heap.resize(nfc_n);
            nfc_ptr = nfc_heap.data();
        }
        for (size_t i = 0u; i < nfc_n; ++i) nfc_ptr[i] = i;
        std::sort(nfc_ptr, nfc_ptr + nfc_n, [&](size_t a, size_t b) {
            return opts.named_func_constants[a].name < opts.named_func_constants[b].name;
        });
        for (uint32_t i = 0u; i < nfc_n; ++i) {
            const auto &nfc = opts.named_func_constants[nfc_ptr[i]];
            hash_str(c, nfc.name);
            hash_pod(c, nfc.binding.type);
            hash_pod(c, nfc.binding.size);
            sha256_update(c, nfc.binding.data, sizeof(nfc.binding.data));
        }
    }
    /* Bulk-pack Metal MTLVertexDescriptor (exact byte stream as per-field hash_pod loops). */
    {
        uint32_t vd_words[(NM_MALI_MAX_VERTEX_ATTRS + NM_MALI_MAX_VERTEX_BUFFERS) * 3u];
        size_t wi = 0u;
        for (uint32_t i = 0u; i < NM_MALI_MAX_VERTEX_ATTRS; ++i) {
            const auto &a = opts.vertex_desc.attrs[i];
            vd_words[wi++] = a.format;
            vd_words[wi++] = a.offset;
            vd_words[wi++] = a.buffer_index;
        }
        for (uint32_t i = 0u; i < NM_MALI_MAX_VERTEX_BUFFERS; ++i) {
            const auto &l = opts.vertex_desc.layouts[i];
            vd_words[wi++] = l.stride;
            vd_words[wi++] = l.step_function;
            vd_words[wi++] = l.step_rate;
        }
        sha256_update(c, vd_words, sizeof(vd_words));
    }
    /* Hash linked VS output varying tags (for FS varying slot remapping). */
    const uint32_t vtag_n = static_cast<uint32_t>(opts.linked_vs_output_tags.size());
    hash_pod(c, vtag_n);
    for (const auto &vt : opts.linked_vs_output_tags) {
        hash_pod(c, vt.slot);
        hash_str(c, vt.tag);
    }
    /* Hash linked visible functions (RenderBox custom_fn / custom_blend & compute linkedFunctions). */
    if (!opts.linked_function_hashes.empty()) {
        std::vector<size_t> lf_idx(opts.linked_function_hashes.size());
        for (size_t i = 0u; i < lf_idx.size(); ++i) lf_idx[i] = i;
        std::sort(lf_idx.begin(), lf_idx.end(), [&](size_t a, size_t b) {
            return opts.linked_function_hashes[a].symbol_key < opts.linked_function_hashes[b].symbol_key;
        });
        const uint32_t lf_n = static_cast<uint32_t>(lf_idx.size());
        hash_pod(c, lf_n);
        for (size_t idx : lf_idx) {
            const auto &lf = opts.linked_function_hashes[idx];
            hash_str(c, lf.symbol_key);
            hash_str(c, lf.entry_name);
            sha256_update(c, lf.bitcode_sha256, 32u);
            std::vector<size_t> fci(lf.func_constants.size());
            for (size_t j = 0u; j < fci.size(); ++j) fci[j] = j;
            std::sort(fci.begin(), fci.end(), [&](size_t a, size_t b) {
                return lf.func_constants[a].index < lf.func_constants[b].index;
            });
            const uint32_t lfc_n = static_cast<uint32_t>(fci.size());
            hash_pod(c, lfc_n);
            for (size_t j : fci) {
                const auto &fc = lf.func_constants[j];
                hash_pod(c, fc.index);
                hash_pod(c, fc.type);
                hash_pod(c, fc.size);
                sha256_update(c, fc.data, sizeof(fc.data));
            }
        }
    } else if (opts.air_opts.linked_functions.empty()) {
        const uint32_t lf_n = 0u;
        hash_pod(c, lf_n);
    } else {
        std::vector<std::string> lk_keys;
        lk_keys.reserve(opts.air_opts.linked_functions.size());
        for (const auto &kv : opts.air_opts.linked_functions) lk_keys.push_back(kv.first);
        std::sort(lk_keys.begin(), lk_keys.end());
        const uint32_t lf_n = static_cast<uint32_t>(lk_keys.size());
        hash_pod(c, lf_n);
        for (const auto &k : lk_keys) {
            const auto &t = opts.air_opts.linked_functions.at(k);
            hash_str(c, k);
            hash_str(c, t.entry_name);
            std::vector<uint32_t> tfks;
            tfks.reserve(t.func_constants.size());
            for (const auto &kv : t.func_constants) tfks.push_back(kv.first);
            std::sort(tfks.begin(), tfks.end());
            const uint32_t lfc_n = static_cast<uint32_t>(tfks.size());
            hash_pod(c, lfc_n);
            for (uint32_t fki : tfks) {
                const auto &fc = t.func_constants.at(fki);
                hash_pod(c, fc.index);
                hash_pod(c, fc.type);
                hash_pod(c, fc.size);
                sha256_update(c, fc.data, sizeof(fc.data));
            }
        }
    }
    sha256_final(c, out);
}

bool mkdir_p(const std::string &path) {
    if (path.empty()) return false;
    std::string cur;
    size_t i = 0;
    if (path[0] == '/') {
        cur = "/";
        i = 1;
    }
    while (i <= path.size()) {
        size_t slash = path.find('/', i);
        std::string part = (slash == std::string::npos) ? path.substr(i) : path.substr(i, slash - i);
        if (!part.empty()) {
            if (!cur.empty() && cur.back() != '/') cur.push_back('/');
            cur += part;
            /* Check stat() before mkdir(): on sealed read-only APFS root mounts (iPadOS 27 '/private'),
             * mkdir() on an existing directory returns EROFS/EACCES instead of EEXIST! */
            struct stat st{};
            if (::stat(cur.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) {
                /* Already exists */
            } else if (::mkdir(cur.c_str(), 0755) != 0 && errno != EEXIST) {
                return false;
            }
        }
        if (slash == std::string::npos) break;
        i = slash + 1;
    }
    return true;
}

bool write_all(int fd, const uint8_t *buf, size_t len) {
    size_t written = 0u;
    while (written < len) {
        ssize_t n = ::write(fd, buf + written, len - written);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        written += static_cast<size_t>(n);
    }
    return true;
}

std::atomic<uint64_t> gTmpSeq{1u};

} // namespace

void nm_sha256(const void *data, size_t len, uint8_t out[32]) {
#if defined(__APPLE__)
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    const uint8_t *p = static_cast<const uint8_t *>(data);
    while (len > 0u) {
        const CC_LONG chunk = (len > 0x40000000u) ? 0x40000000u : static_cast<CC_LONG>(len);
        CC_SHA256_Update(&ctx, p, chunk);
        p += chunk;
        len -= chunk;
    }
    CC_SHA256_Final(out, &ctx);
#else
    Sha256Ctx c;
    sha256_init(c);
    sha256_update(c, data, len);
    sha256_final(c, out);
#endif
}

std::string nm_sha256_hex(const uint8_t digest[32]) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(64u, '0');
    for (int i = 0; i < 32; ++i) {
        out[size_t(i) * 2u + 0u] = kHex[(digest[i] >> 4u) & 0xFu];
        out[size_t(i) * 2u + 1u] = kHex[digest[i] & 0xFu];
    }
    return out;
}

NmValhallCacheKey nm_valhall_make_cache_key(const NmValhallCacheKeyInput &in) {
    Sha256Ctx c;
    sha256_init(c);
    const char domain[] = "NMVH-KEY-V7";
    sha256_update(c, domain, sizeof(domain) - 1u);
    uint32_t fmt_v = NM_VALHALL_CACHE_FORMAT_VERSION;
    uint32_t abi_v = NM_VALHALL_CACHE_ABI_VERSION;
    hash_pod(c, fmt_v);
    hash_pod(c, abi_v);
    hash_pod(c, in.gpu_id);
    hash_pod(c, in.gpu_variant);
    hash_pod(c, in.arch);
    hash_pod(c, in.core_count);
    hash_pod(c, in.gpu_features);
    sha256_update(c, in.air_sha256, 32u);
    hash_str(c, in.entry_name);
    hash_pod(c, in.compile_flags);
    sha256_update(c, in.specialization_sha256, 32u);

    NmValhallCacheKey key{};
    sha256_final(c, key.digest);
    key.hex = nm_sha256_hex(key.digest);
    return key;
}

NmValhallCacheKeyInput nm_valhall_key_input_from_hash(
    const uint8_t air_sha256[32],
    const std::string &entry_name,
    const NmMaliCompileOptions &opts) {
    NmValhallCacheKeyInput in{};
    in.gpu_id = opts.gpu_id;
    in.gpu_variant = opts.gpu_variant;
    in.arch = NM_MALI_ARCH_G925;
    in.core_count = opts.core_count;
    in.gpu_features = opts.gpu_features;
    if (air_sha256) {
        std::memcpy(in.air_sha256, air_sha256, 32u);
    }
    in.entry_name = entry_name;
    in.compile_flags = pack_compile_flags(opts);
    hash_specialization(opts, in.specialization_sha256);
    return in;
}

NmValhallCacheKeyInput nm_valhall_key_input_from_bytes(
    const uint8_t *air_bytes,
    size_t air_size,
    const std::string &entry_name,
    const NmMaliCompileOptions &opts) {
    uint8_t digest[32] = {};
    if (air_bytes && air_size > 0u) {
        nm_sha256(air_bytes, air_size, digest);
    }
    return nm_valhall_key_input_from_hash(digest, entry_name, opts);
}

NmValhallCacheKeyInput nm_valhall_key_input_from_module(
    const nm::air::AirModule &mod,
    const nm::air::AirEntryPointMeta &entry,
    const NmMaliCompileOptions &opts) {
    Sha256Ctx c;
    sha256_init(c);
    const char tag[] = "NMVH-MOD-V1";
    sha256_update(c, tag, sizeof(tag) - 1u);
    hash_str(c, entry.func_name);
    hash_pod(c, entry.stage);
    hash_pod(c, entry.reqd_workgroup_size[0]);
    hash_pod(c, entry.reqd_workgroup_size[1]);
    hash_pod(c, entry.reqd_workgroup_size[2]);

    uint32_t tn = static_cast<uint32_t>(mod.types.size());
    hash_pod(c, tn);
    for (const auto &t : mod.types) {
        hash_pod(c, t.kind);
        hash_pod(c, t.bit_width);
        hash_pod(c, t.count);
        hash_pod(c, t.elem_type);
        hash_pod(c, t.addr_space);
        hash_str(c, t.name);
        uint32_t fn = static_cast<uint32_t>(t.fields.size());
        hash_pod(c, fn);
        for (uint32_t f : t.fields) hash_pod(c, f);
    }
    uint32_t cn = static_cast<uint32_t>(mod.constants.size());
    hash_pod(c, cn);
    for (const auto &k : mod.constants) {
        hash_pod(c, k.kind);
        hash_pod(c, k.type_id);
        hash_pod(c, k.int_val);
        hash_pod(c, k.opcode);
        uint32_t en = static_cast<uint32_t>(k.elems.size());
        hash_pod(c, en);
        for (uint32_t e : k.elems) hash_pod(c, e);
    }
    uint32_t gn = static_cast<uint32_t>(mod.globals.size());
    hash_pod(c, gn);
    for (const auto &g : mod.globals) {
        hash_str(c, g.name);
        hash_pod(c, g.ptr_type_id);
        hash_pod(c, g.value_type_id);
        hash_pod(c, g.addr_space);
    }
    uint32_t fn_n = static_cast<uint32_t>(mod.functions.size());
    hash_pod(c, fn_n);
    for (const auto &fn : mod.functions) {
        hash_str(c, fn.name);
        hash_pod(c, fn.is_declaration);
        hash_pod(c, fn.func_type_id);
        uint32_t pn = static_cast<uint32_t>(fn.arg_type_ids.size());
        hash_pod(c, pn);
        for (uint32_t pt : fn.arg_type_ids) hash_pod(c, pt);
        uint32_t bbn = static_cast<uint32_t>(fn.blocks.size());
        hash_pod(c, bbn);
        for (const auto &bb : fn.blocks) {
            uint32_t in_n = static_cast<uint32_t>(bb.insts.size());
            hash_pod(c, in_n);
            for (const auto &inst : bb.insts) {
                hash_pod(c, inst.kind);
                hash_pod(c, inst.value_id);
                hash_pod(c, inst.type_id);
                hash_pod(c, inst.opcode);
                hash_pod(c, inst.callee_val_id);
                hash_pod(c, inst.flags);
                uint32_t opn = static_cast<uint32_t>(inst.operands.size());
                hash_pod(c, opn);
                for (uint32_t o : inst.operands) hash_pod(c, o);
                uint32_t idxn = static_cast<uint32_t>(inst.indices.size());
                hash_pod(c, idxn);
                for (uint32_t idx : inst.indices) hash_pod(c, idx);
            }
        }
    }
    uint32_t an = static_cast<uint32_t>(entry.inputs.size());
    hash_pod(c, an);
    for (const auto &a : entry.inputs) {
        hash_pod(c, a.arg_index);
        hash_pod(c, a.kind);
        hash_pod(c, a.location_index);
        hash_pod(c, a.access);
        hash_pod(c, a.address_space);
        hash_str(c, a.arg_name);
        hash_str(c, a.stage_io_tag);
    }
    uint32_t on = static_cast<uint32_t>(entry.outputs.size());
    hash_pod(c, on);
    for (const auto &o : entry.outputs) {
        hash_pod(c, o.struct_elem_index);
        hash_pod(c, o.kind);
        hash_pod(c, o.rt_index);
        hash_str(c, o.stage_io_tag);
    }

    NmValhallCacheKeyInput in{};
    in.gpu_id = opts.gpu_id;
    in.gpu_variant = opts.gpu_variant;
    in.arch = NM_MALI_ARCH_G925;
    in.core_count = opts.core_count;
    in.gpu_features = opts.gpu_features;
    sha256_final(c, in.air_sha256);
    in.entry_name = entry.func_name;
    in.compile_flags = pack_compile_flags(opts);
    hash_specialization(opts, in.specialization_sha256);
    return in;
}

NmValhallDiskCache::NmValhallDiskCache(std::string cache_dir,
                                       uint32_t expected_gpu_id,
                                       uint32_t expected_gpu_variant,
                                       uint32_t expected_arch,
                                       size_t max_mem_entries)
    : cache_dir_(std::move(cache_dir)),
      expected_gpu_id_(expected_gpu_id),
      expected_gpu_variant_(expected_gpu_variant),
      expected_arch_(expected_arch),
      max_mem_entries_(max_mem_entries ? max_mem_entries : 64u) {
    if (!cache_dir_.empty()) {
        while (cache_dir_.size() > 1u && cache_dir_.back() == '/') {
            cache_dir_.pop_back();
        }
        (void)mkdir_p(cache_dir_);
    }
}

void NmValhallDiskCache::set_system_cache_dir(std::string readonly_dir) {
    std::lock_guard<std::mutex> lock(mu_);
    system_cache_dir_ = std::move(readonly_dir);
    while (system_cache_dir_.size() > 1u && system_cache_dir_.back() == '/') {
        system_cache_dir_.pop_back();
    }
}

std::string NmValhallDiskCache::entry_path(const NmValhallCacheKey &key) const {
    if (cache_dir_.empty() || key.hex.size() < 2u) return {};
    return cache_dir_ + "/" + key.hex.substr(0, 2) + "/" + key.hex + ".nmvalhall";
}

void NmValhallDiskCache::insert_mem_unlocked(const std::string &hex,
                                             std::shared_ptr<const NmValhallCachedProgram> prog) {
    auto it = lru_map_.find(hex);
    if (it != lru_map_.end()) {
        it->second->second = std::move(prog);
        lru_list_.splice(lru_list_.begin(), lru_list_, it->second);
        return;
    }
    lru_list_.emplace_front(hex, std::move(prog));
    lru_map_[hex] = lru_list_.begin();
    while (lru_list_.size() > max_mem_entries_) {
        auto last = std::prev(lru_list_.end());
        lru_map_.erase(last->first);
        lru_list_.erase(last);
    }
}

bool NmValhallDiskCache::load_from_path_unlocked(const std::string &path,
                                                 bool unlink_if_corrupt,
                                                 const NmValhallCacheKey &key,
                                                 NmValhallCachedProgram &out,
                                                 bool &out_corrupt,
                                                 bool &out_mismatch) {
    out_corrupt = false;
    out_mismatch = false;
    if (path.empty()) return false;

    /* Single ::open() without a redundant ::stat() syscall; ENOENT is a normal cache miss. */
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        return false;
    }

    auto mark_corrupt = [&]() {
        out_corrupt = true;
        if (unlink_if_corrupt) ::unlink(path.c_str());
        return false;
    };

    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(NmValhallDiskHeader)) ||
        static_cast<uint64_t>(st.st_size) > (NM_VALHALL_CACHE_MAX_BIN_BYTES + 65536u)) {
        ::close(fd);
        return mark_corrupt();
    }
    std::vector<uint8_t> raw(static_cast<size_t>(st.st_size));
    size_t got = 0u;
    while (got < raw.size()) {
        ssize_t n = ::read(fd, raw.data() + got, raw.size() - got);
        if (n < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            return mark_corrupt();
        }
        if (n == 0) break;
        got += static_cast<size_t>(n);
    }
    ::close(fd);
    if (got != raw.size()) {
        return mark_corrupt();
    }

    NmValhallDiskHeader hdr{};
    std::memcpy(&hdr, raw.data(), sizeof(hdr));
    if (hdr.magic[0] != 'N' || hdr.magic[1] != 'M' ||
        hdr.magic[2] != 'V' || hdr.magic[3] != 'H') {
        return mark_corrupt();
    }

    /* Verify full-file integrity SHA-256 before trusting any body fields (HW CC_SHA256 on Apple). */
    uint8_t calc_file_sha[32] = {};
#if defined(__APPLE__)
    {
        CC_SHA256_CTX ic;
        CC_SHA256_Init(&ic);
        CC_SHA256_Update(&ic, raw.data(), static_cast<CC_LONG>(offsetof(NmValhallDiskHeader, file_sha256)));
        if (raw.size() > sizeof(NmValhallDiskHeader)) {
            CC_SHA256_Update(&ic, raw.data() + sizeof(NmValhallDiskHeader),
                             static_cast<CC_LONG>(raw.size() - sizeof(NmValhallDiskHeader)));
        }
        CC_SHA256_Final(calc_file_sha, &ic);
    }
#else
    {
        Sha256Ctx ic;
        sha256_init(ic);
        sha256_update(ic, raw.data(), offsetof(NmValhallDiskHeader, file_sha256));
        if (raw.size() > sizeof(NmValhallDiskHeader)) {
            sha256_update(ic, raw.data() + sizeof(NmValhallDiskHeader),
                          raw.size() - sizeof(NmValhallDiskHeader));
        }
        sha256_final(ic, calc_file_sha);
    }
#endif
    if (std::memcmp(calc_file_sha, hdr.file_sha256, 32u) != 0) {
        return mark_corrupt();
    }

    /* Check version / target GPU / key compatibility. */
    if (hdr.format_version != NM_VALHALL_CACHE_FORMAT_VERSION ||
        hdr.abi_version != NM_VALHALL_CACHE_ABI_VERSION ||
        hdr.gpu_id != expected_gpu_id_ ||
        hdr.gpu_variant != expected_gpu_variant_ ||
        hdr.arch != expected_arch_ ||
        std::memcmp(hdr.key_sha256, key.digest, 32u) != 0) {
        out_mismatch = true;
        return false;
    }

    if (hdr.reflection_blob_len != sizeof(NmValhallSerializedReflection) ||
        hdr.valhall_bytes_len == 0u ||
        hdr.valhall_bytes_len > NM_VALHALL_CACHE_MAX_BIN_BYTES ||
        hdr.fau_imm_count > NM_VALHALL_CACHE_MAX_FAU_IMMS ||
        hdr.model_name_len > NM_VALHALL_CACHE_MAX_MODEL_NAME) {
        return mark_corrupt();
    }

    if (raw.size() < sizeof(NmValhallDiskHeader) + sizeof(NmValhallSerializedReflection)) {
        return mark_corrupt();
    }

    size_t off = sizeof(NmValhallDiskHeader);
    NmValhallSerializedReflection sref{};
    std::memcpy(&sref, raw.data() + off, sizeof(sref));
    off += sizeof(sref);

    if (sref.varying_layout_len > NM_VALHALL_CACHE_MAX_VARYING_BYTES ||
        sref.inline_sampler_count > NM_VALHALL_CACHE_MAX_INLINE_SMPS ||
        sref.vs_output_tags_blob_len > NM_VALHALL_CACHE_MAX_VARYING_TAGS_BYTES) {
        return mark_corrupt();
    }

    const size_t expected_size = sizeof(NmValhallDiskHeader) +
                                 size_t(hdr.reflection_blob_len) +
                                 size_t(hdr.model_name_len) +
                                 size_t(hdr.fau_imm_count) * sizeof(NmValhallDiskFauImm) +
                                 size_t(sref.varying_layout_len) +
                                 size_t(sref.inline_sampler_count) * sizeof(NmAirInlineSamplerInfo) +
                                 size_t(sref.vs_output_tags_blob_len) +
                                 size_t(hdr.valhall_bytes_len);
    if (raw.size() != expected_size) {
        return mark_corrupt();
    }

    std::string model_name(reinterpret_cast<const char *>(raw.data() + off), hdr.model_name_len);
    off += hdr.model_name_len;

    std::vector<NmMaliFauImm> fau_imms;
    fau_imms.reserve(hdr.fau_imm_count);
    for (uint32_t i = 0; i < hdr.fau_imm_count; ++i) {
        NmValhallDiskFauImm di{};
        std::memcpy(&di, raw.data() + off, sizeof(di));
        off += sizeof(di);
        fau_imms.push_back(NmMaliFauImm{di.word_index, di.value});
    }

    std::vector<uint8_t> varying_bytes;
    if (sref.varying_layout_len > 0u) {
        varying_bytes.assign(raw.data() + off, raw.data() + off + sref.varying_layout_len);
        off += sref.varying_layout_len;
    }

    std::vector<NmAirInlineSamplerInfo> inline_smps;
    if (sref.inline_sampler_count > 0u) {
        inline_smps.resize(sref.inline_sampler_count);
        std::memcpy(inline_smps.data(), raw.data() + off,
                    sref.inline_sampler_count * sizeof(NmAirInlineSamplerInfo));
        off += sref.inline_sampler_count * sizeof(NmAirInlineSamplerInfo);
    }

    std::vector<NmMaliVaryingTag> vs_output_tags;
    if (sref.vs_output_tags_blob_len > 0u) {
        if (!decode_varying_tags(raw.data() + off, sref.vs_output_tags_blob_len, vs_output_tags)) {
            return mark_corrupt();
        }
        off += sref.vs_output_tags_blob_len;
    }

    std::vector<uint8_t> bin(raw.begin() + static_cast<ptrdiff_t>(off), raw.end());
    uint8_t bin_sha[32] = {};
    nm_sha256(bin.data(), bin.size(), bin_sha);
    if (std::memcmp(bin_sha, hdr.binary_sha256, 32u) != 0) {
        return mark_corrupt();
    }

    out = NmValhallCachedProgram{};
    out.valhall_bytes = std::move(bin);
    std::memcpy(out.binary_sha256, hdr.binary_sha256, 32u);
    out.reflection = unpack_reflection(sref, model_name, fau_imms,
                                       std::move(varying_bytes), std::move(inline_smps),
                                       std::move(vs_output_tags));
    out.original_compile_ms = sref.original_compile_ms;
    return true;
}

bool NmValhallDiskCache::load_from_disk_unlocked(const NmValhallCacheKey &key,
                                                 NmValhallCachedProgram &out,
                                                 bool &out_corrupt,
                                                 bool &out_mismatch) {
    if (!cache_dir_.empty()) {
        if (load_from_path_unlocked(entry_path(key), true, key, out, out_corrupt, out_mismatch)) {
            return true;
        }
        if (out_corrupt || out_mismatch) return false;
    }
    if (!system_cache_dir_.empty() && key.hex.size() >= 2u) {
        std::string sp = system_cache_dir_ + "/" + key.hex.substr(0, 2) + "/" + key.hex + ".nmvalhall";
        bool sc = false, sm = false;
        if (load_from_path_unlocked(sp, false, key, out, sc, sm)) {
            return true;
        }
    }
    return false;
}

bool NmValhallDiskCache::write_to_disk(const NmValhallCacheKey &key,
                                       const NmValhallCachedProgram &prog) {
    if (cache_dir_.empty()) return true;
    const std::vector<uint8_t> vs_tags_blob = encode_varying_tags(prog.reflection.vs_output_tags);
    if (prog.valhall_bytes.empty() ||
        prog.valhall_bytes.size() > NM_VALHALL_CACHE_MAX_BIN_BYTES ||
        prog.reflection.fau_imms.size() > NM_VALHALL_CACHE_MAX_FAU_IMMS ||
        prog.reflection.model_name.size() > NM_VALHALL_CACHE_MAX_MODEL_NAME ||
        prog.reflection.varying_layout_bytes.size() > NM_VALHALL_CACHE_MAX_VARYING_BYTES ||
        prog.reflection.inline_samplers.size() > NM_VALHALL_CACHE_MAX_INLINE_SMPS ||
        vs_tags_blob.size() > NM_VALHALL_CACHE_MAX_VARYING_TAGS_BYTES) {
        return false;
    }

    std::string shard_dir = cache_dir_ + "/" + key.hex.substr(0, 2);
    if (!mkdir_p(shard_dir)) return false;
    if (world_readable_) (void)::chmod(shard_dir.c_str(), 0777);

    NmValhallSerializedReflection sref = pack_reflection(
        prog.reflection, prog.original_compile_ms, static_cast<uint32_t>(vs_tags_blob.size()));

    NmValhallDiskHeader hdr{};
    hdr.magic[0] = 'N'; hdr.magic[1] = 'M'; hdr.magic[2] = 'V'; hdr.magic[3] = 'H';
    hdr.format_version = NM_VALHALL_CACHE_FORMAT_VERSION;
    hdr.abi_version = NM_VALHALL_CACHE_ABI_VERSION;
    hdr.gpu_id = expected_gpu_id_;
    hdr.gpu_variant = expected_gpu_variant_;
    hdr.arch = expected_arch_;
    hdr.core_count = NM_MALI_CORES_VIOLIN_G925;
    hdr.valhall_bytes_len = static_cast<uint32_t>(prog.valhall_bytes.size());
    hdr.fau_imm_count = static_cast<uint32_t>(prog.reflection.fau_imms.size());
    hdr.model_name_len = static_cast<uint32_t>(prog.reflection.model_name.size());
    hdr.reflection_blob_len = sizeof(NmValhallSerializedReflection);
    hdr.reserved = 0u;
    std::memcpy(hdr.key_sha256, key.digest, 32u);
    nm_sha256(prog.valhall_bytes.data(), prog.valhall_bytes.size(), hdr.binary_sha256);

    const size_t body_len = sizeof(sref) +
                            prog.reflection.model_name.size() +
                            prog.reflection.fau_imms.size() * sizeof(NmValhallDiskFauImm) +
                            prog.reflection.varying_layout_bytes.size() +
                            prog.reflection.inline_samplers.size() * sizeof(NmAirInlineSamplerInfo) +
                            vs_tags_blob.size() +
                            prog.valhall_bytes.size();
    std::vector<uint8_t> buf(sizeof(hdr) + body_len);
    size_t off = sizeof(hdr);
    std::memcpy(buf.data() + off, &sref, sizeof(sref));
    off += sizeof(sref);
    if (!prog.reflection.model_name.empty()) {
        std::memcpy(buf.data() + off, prog.reflection.model_name.data(), prog.reflection.model_name.size());
        off += prog.reflection.model_name.size();
    }
    for (const auto &imm : prog.reflection.fau_imms) {
        NmValhallDiskFauImm di{imm.word_index, imm.value};
        std::memcpy(buf.data() + off, &di, sizeof(di));
        off += sizeof(di);
    }
    if (!prog.reflection.varying_layout_bytes.empty()) {
        std::memcpy(buf.data() + off, prog.reflection.varying_layout_bytes.data(),
                    prog.reflection.varying_layout_bytes.size());
        off += prog.reflection.varying_layout_bytes.size();
    }
    if (!prog.reflection.inline_samplers.empty()) {
        std::memcpy(buf.data() + off, prog.reflection.inline_samplers.data(),
                    prog.reflection.inline_samplers.size() * sizeof(NmAirInlineSamplerInfo));
        off += prog.reflection.inline_samplers.size() * sizeof(NmAirInlineSamplerInfo);
    }
    if (!vs_tags_blob.empty()) {
        std::memcpy(buf.data() + off, vs_tags_blob.data(), vs_tags_blob.size());
        off += vs_tags_blob.size();
    }
    std::memcpy(buf.data() + off, prog.valhall_bytes.data(), prog.valhall_bytes.size());

    /* Compute whole-file integrity SHA-256 (header prefix + entire body, HW CC_SHA256 on Apple). */
#if defined(__APPLE__)
    {
        CC_SHA256_CTX ic;
        CC_SHA256_Init(&ic);
        CC_SHA256_Update(&ic, &hdr, static_cast<CC_LONG>(offsetof(NmValhallDiskHeader, file_sha256)));
        CC_SHA256_Update(&ic, buf.data() + sizeof(hdr), static_cast<CC_LONG>(body_len));
        CC_SHA256_Final(hdr.file_sha256, &ic);
    }
#else
    {
        Sha256Ctx ic;
        sha256_init(ic);
        sha256_update(ic, &hdr, offsetof(NmValhallDiskHeader, file_sha256));
        sha256_update(ic, buf.data() + sizeof(hdr), body_len);
        sha256_final(ic, hdr.file_sha256);
    }
#endif
    std::memcpy(buf.data(), &hdr, sizeof(hdr));

    std::string final_path = entry_path(key);
    uint64_t seq = gTmpSeq.fetch_add(1u, std::memory_order_relaxed);
    std::string tmp_path = final_path + ".tmp." + std::to_string(::getpid()) + "." + std::to_string(seq);

    int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0644);
    if (fd < 0) return false;
    if (world_readable_) (void)::fchmod(fd, 0644);
    bool ok = write_all(fd, buf.data(), buf.size());
    ::close(fd);
    if (!ok) {
        ::unlink(tmp_path.c_str());
        return false;
    }
    if (::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
        ::unlink(tmp_path.c_str());
        return false;
    }
    return true;
}

bool NmValhallDiskCache::lookup(const NmValhallCacheKey &key,
                                NmValhallCachedProgram &out,
                                NmValhallCacheLookupSource *out_source) {
    std::string primary_path, sys_path;
    std::shared_ptr<const NmValhallCachedProgram> mem_hit;
    {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = lru_map_.find(key.hex);
        if (it != lru_map_.end() && it->second->second) {
            lru_list_.splice(lru_list_.begin(), lru_list_, it->second);
            mem_hit = it->second->second;
            stats_.mem_hits++;
            stats_.saved_compile_ms += mem_hit->original_compile_ms;
        } else {
            if (!cache_dir_.empty()) primary_path = entry_path(key);
            if (!system_cache_dir_.empty() && key.hex.size() >= 2u) {
                sys_path = system_cache_dir_ + "/" + key.hex.substr(0, 2) + "/" + key.hex + ".nmvalhall";
            }
        }
    }
    if (mem_hit) {
        /* Copy outside mu_ so concurrent threads never stall on vector copies! */
        out = *mem_hit;
        if (out_source) *out_source = NmValhallCacheLookupSource::MemoryHit;
        return true;
    }

    /* Perform disk I/O + SHA-256 verification OUTSIDE mu_ so parallel pipeline lookups never serialize! */
    bool corrupt = false, mismatch = false;
    bool loaded = false;
    if (!primary_path.empty()) {
        loaded = load_from_path_unlocked(primary_path, true, key, out, corrupt, mismatch);
    }
    if (!loaded && !corrupt && !mismatch && !sys_path.empty()) {
        bool sc = false, sm = false;
        loaded = load_from_path_unlocked(sys_path, false, key, out, sc, sm);
    }

    std::shared_ptr<const NmValhallCachedProgram> shared_out;
    if (loaded) {
        shared_out = std::make_shared<NmValhallCachedProgram>(out);
    }
    std::lock_guard<std::mutex> lock(mu_);
    if (loaded) {
        insert_mem_unlocked(key.hex, std::move(shared_out));
        stats_.disk_hits++;
        stats_.saved_compile_ms += out.original_compile_ms;
        if (out_source) *out_source = NmValhallCacheLookupSource::DiskHit;
        return true;
    }
    if (corrupt) stats_.corrupt_rejections++;
    if (mismatch) stats_.mismatch_rejections++;
    stats_.misses++;
    if (out_source) *out_source = NmValhallCacheLookupSource::Miss;
    return false;
}

bool NmValhallDiskCache::store(const NmValhallCacheKey &key, const NmValhallCachedProgram &prog) {
    bool disk_ok = write_to_disk(key, prog);
    auto sp = std::make_shared<NmValhallCachedProgram>(prog);
    std::lock_guard<std::mutex> lock(mu_);
    insert_mem_unlocked(key.hex, std::move(sp));
    if (disk_ok) {
        stats_.stores++;
    } else {
        stats_.store_errors++;
    }
    return disk_ok;
}

void NmValhallDiskCache::clear_memory() {
    std::lock_guard<std::mutex> lock(mu_);
    lru_map_.clear();
    lru_list_.clear();
}

NmMaliCompileResult NmValhallDiskCache::compile_or_load_module(
    const nm::air::AirModule &mod,
    const nm::air::AirEntryPointMeta &entry,
    const NmMaliCompileOptions &opts,
    NmValhallCacheLookupSource *out_source) {
    NmValhallCacheKey key = nm_valhall_make_cache_key(
        nm_valhall_key_input_from_module(mod, entry, opts));

    auto to_result = [](const NmValhallCachedProgram &cached) -> NmMaliCompileResult {
        NmMaliCompileResult res{};
        res.status = NM_MALI_OK;
        res.air_status = NM_AIR_OK;
        res.valhall_bytes = cached.valhall_bytes;
        std::memcpy(res.binary_sha256, cached.binary_sha256, 32u);
        res.reflection = cached.reflection;
        return res;
    };

    NmValhallCachedProgram cached{};
    NmValhallCacheLookupSource src = NmValhallCacheLookupSource::Miss;
    if (lookup(key, cached, &src)) {
        if (out_source) *out_source = src;
        return to_result(cached);
    }

    /* Wave 2.4 v2: Single-flight compile deduplication across concurrent PSO worker threads! */
    std::shared_ptr<InFlightCompile> flight;
    bool is_leader = false;
    {
        std::lock_guard<std::mutex> lock(mu_);
        auto lru_it = lru_map_.find(key.hex);
        if (lru_it != lru_map_.end() && lru_it->second->second) {
            lru_list_.splice(lru_list_.begin(), lru_list_, lru_it->second);
            auto hit = lru_it->second->second;
            if (stats_.misses > 0u) stats_.misses--;
            stats_.mem_hits++;
            stats_.saved_compile_ms += hit->original_compile_ms;
            if (out_source) *out_source = NmValhallCacheLookupSource::MemoryHit;
            return to_result(*hit);
        }
        auto fit = in_flight_.find(key.hex);
        if (fit != in_flight_.end()) {
            flight = fit->second;
            if (stats_.misses > 0u) stats_.misses--;
            stats_.singleflight_waits++;
        } else {
            flight = std::make_shared<InFlightCompile>();
            in_flight_[key.hex] = flight;
            is_leader = true;
        }
    }

    if (!is_leader) {
        std::unique_lock<std::mutex> flk(flight->mu);
        flight->cv.wait(flk, [&]() { return flight->done; });
        if (flight->ok && flight->prog) {
            if (out_source) *out_source = NmValhallCacheLookupSource::MemoryHit;
            return to_result(*flight->prog);
        }
        if (out_source) *out_source = NmValhallCacheLookupSource::Miss;
        return nm_mali_compile_air_module(mod, entry, opts);
    }

    if (out_source) *out_source = NmValhallCacheLookupSource::Miss;
    NmMaliCompileResult compiled = nm_mali_compile_air_module(mod, entry, opts);
    std::shared_ptr<NmValhallCachedProgram> stored_prog;
    if (compiled.status == NM_MALI_OK && !compiled.valhall_bytes.empty()) {
        stored_prog = std::make_shared<NmValhallCachedProgram>();
        stored_prog->valhall_bytes = compiled.valhall_bytes;
        std::memcpy(stored_prog->binary_sha256, compiled.binary_sha256, 32u);
        stored_prog->reflection = compiled.reflection;
        stored_prog->original_compile_ms = compiled.air_to_nir_ms + compiled.pan_compile_ms;
        (void)store(key, *stored_prog);
    }
    {
        std::lock_guard<std::mutex> lock(mu_);
        in_flight_.erase(key.hex);
    }
    {
        std::lock_guard<std::mutex> flk(flight->mu);
        flight->ok = (stored_prog != nullptr);
        flight->prog = stored_prog;
        flight->done = true;
    }
    flight->cv.notify_all();
    return compiled;
}

NmMaliCompileResult NmValhallDiskCache::compile_or_load_bytes_with_hash(
    const uint8_t *air_bytes,
    size_t air_size,
    const uint8_t air_sha256[32],
    const std::string &entry_name,
    const NmMaliCompileOptions &opts,
    NmValhallCacheLookupSource *out_source) {
    NmValhallCacheKey key = nm_valhall_make_cache_key(
        nm_valhall_key_input_from_hash(air_sha256, entry_name, opts));

    auto to_result = [](const NmValhallCachedProgram &cached) -> NmMaliCompileResult {
        NmMaliCompileResult res{};
        res.status = NM_MALI_OK;
        res.air_status = NM_AIR_OK;
        res.valhall_bytes = cached.valhall_bytes;
        std::memcpy(res.binary_sha256, cached.binary_sha256, 32u);
        res.reflection = cached.reflection;
        return res;
    };

    NmValhallCachedProgram cached{};
    NmValhallCacheLookupSource src = NmValhallCacheLookupSource::Miss;
    if (lookup(key, cached, &src)) {
        if (out_source) *out_source = src;
        return to_result(cached);
    }

    std::shared_ptr<InFlightCompile> flight;
    bool is_leader = false;
    {
        std::lock_guard<std::mutex> lock(mu_);
        auto lru_it = lru_map_.find(key.hex);
        if (lru_it != lru_map_.end() && lru_it->second->second) {
            lru_list_.splice(lru_list_.begin(), lru_list_, lru_it->second);
            auto hit = lru_it->second->second;
            if (stats_.misses > 0u) stats_.misses--;
            stats_.mem_hits++;
            stats_.saved_compile_ms += hit->original_compile_ms;
            if (out_source) *out_source = NmValhallCacheLookupSource::MemoryHit;
            return to_result(*hit);
        }
        auto fit = in_flight_.find(key.hex);
        if (fit != in_flight_.end()) {
            flight = fit->second;
            if (stats_.misses > 0u) stats_.misses--;
            stats_.singleflight_waits++;
        } else {
            flight = std::make_shared<InFlightCompile>();
            in_flight_[key.hex] = flight;
            is_leader = true;
        }
    }

    if (!is_leader) {
        std::unique_lock<std::mutex> flk(flight->mu);
        flight->cv.wait(flk, [&]() { return flight->done; });
        if (flight->ok && flight->prog) {
            if (out_source) *out_source = NmValhallCacheLookupSource::MemoryHit;
            return to_result(*flight->prog);
        }
        if (out_source) *out_source = NmValhallCacheLookupSource::Miss;
        return nm_mali_compile_air_bytes(air_bytes, air_size, entry_name, opts);
    }

    if (out_source) *out_source = NmValhallCacheLookupSource::Miss;
    NmMaliCompileResult compiled = nm_mali_compile_air_bytes(air_bytes, air_size, entry_name, opts);
    std::shared_ptr<NmValhallCachedProgram> stored_prog;
    if (compiled.status == NM_MALI_OK && !compiled.valhall_bytes.empty()) {
        stored_prog = std::make_shared<NmValhallCachedProgram>();
        stored_prog->valhall_bytes = compiled.valhall_bytes;
        std::memcpy(stored_prog->binary_sha256, compiled.binary_sha256, 32u);
        stored_prog->reflection = compiled.reflection;
        stored_prog->original_compile_ms = compiled.air_to_nir_ms + compiled.pan_compile_ms;
        (void)store(key, *stored_prog);
    }
    {
        std::lock_guard<std::mutex> lock(mu_);
        in_flight_.erase(key.hex);
    }
    {
        std::lock_guard<std::mutex> flk(flight->mu);
        flight->ok = (stored_prog != nullptr);
        flight->prog = stored_prog;
        flight->done = true;
    }
    flight->cv.notify_all();
    return compiled;
}

NmMaliCompileResult NmValhallDiskCache::compile_or_load_bytes(
    const uint8_t *air_bytes,
    size_t air_size,
    const std::string &entry_name,
    const NmMaliCompileOptions &opts,
    NmValhallCacheLookupSource *out_source) {
    uint8_t digest[32] = {};
    if (air_bytes && air_size > 0u) {
        nm_sha256(air_bytes, air_size, digest);
    }
    return compile_or_load_bytes_with_hash(air_bytes, air_size, digest, entry_name, opts, out_source);
}

NmValhallCacheStats NmValhallDiskCache::stats() const {
    std::lock_guard<std::mutex> lock(mu_);
    return stats_;
}

} // namespace nm::mali

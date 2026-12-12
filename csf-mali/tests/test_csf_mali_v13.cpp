// SPDX-License-Identifier: MIT
// Stage-10 NativeMaliMetal Phase 2 Host TDD Suite (ASan + UBSan + -Werror)
// End-to-End: Apple AIR -> Phase 1 Valhall v13 ISA -> Phase 2 csf-mali-v13 -> Mesa libpandecode-arch-v13!

#include "nm_mali_compiler.h"
#include "nm_mali_csf.h"
#include "nm_mali_csf_bridge.hpp"
#include "nm_mali_blit_kernels.hpp"
#include "nm_mali_test_shaders.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <vector>

#include "util/rb_tree.h"
#include "util/simple_mtx.h"
#include "util/u_dynarray.h"

extern "C" {
#include "panfrost/lib/wrap.h"
void pan_disassemble(FILE *fp, const void *code, size_t size, uint64_t gpu_id, bool verbose);
}

/* Minimal view of pandecode_context prefix (matches src/panfrost/genxml/decode.h:18-24) to set dump_stream. */
struct pandecode_context {
    int id;
    FILE *dump_stream;
};

using namespace nm::mali;
using namespace nm::mali::test_shaders;

namespace {

std::filesystem::path g_dump_dir;

struct MmapArena {
    void *mem = nullptr;
    size_t size = 0;
    uint64_t gpu_va = 0;
    NmMaliGpuArena arena{};

    bool init(uint64_t va_base, size_t bytes) {
        mem = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (mem == MAP_FAILED) {
            mem = nullptr;
            return false;
        }
        size = bytes;
        gpu_va = va_base;
        return nm_mali_arena_init(&arena, static_cast<uint8_t *>(mem), va_base, bytes) == NM_MALI_CSF_OK;
    }

    void make_rw() {
        if (mem) mprotect(mem, size, PROT_READ | PROT_WRITE);
    }

    ~MmapArena() {
        if (mem) {
            mprotect(mem, size, PROT_READ | PROT_WRITE);
            munmap(mem, size);
        }
    }
};

std::string decode_cs_v13(MmapArena &sim,
                          uint64_t extra_va, void *extra_cpu, size_t extra_sz, const char *extra_name,
                          uint64_t cs_gpu_va, uint32_t cs_bytes,
                          const std::string &dump_name,
                          uint32_t regs_out[128]) {
    struct pandecode_context *ctx = pandecode_create_context(false);
    if (!ctx) return "ERROR: pandecode_create_context failed";
    pandecode_set_disassemble(ctx, pan_disassemble);

    std::filesystem::path out_path = g_dump_dir / (dump_name + ".pandecode.txt");
    ctx->dump_stream = std::fopen(out_path.c_str(), "w");
    if (!ctx->dump_stream) {
        pandecode_destroy_context(ctx);
        return "ERROR: failed to open dump file";
    }

    pandecode_inject_mmap(ctx, sim.gpu_va, sim.mem, static_cast<unsigned>(sim.size), "arena");
    if (extra_va && extra_cpu && extra_sz) {
        pandecode_inject_mmap(ctx, extra_va, extra_cpu, static_cast<unsigned>(extra_sz), extra_name);
    }

    std::memset(regs_out, 0, sizeof(uint32_t) * 128);
    /* Pre-seed kernel-reserved registers r124..r127 with sentinel values to prove our CS never touches them! */
    regs_out[124] = 0xCAFE0124u;
    regs_out[125] = 0xCAFE0125u;
    regs_out[126] = 0xCAFE0126u;
    regs_out[127] = 0xCAFE0127u;

    pandecode_interpret_cs(ctx, cs_gpu_va, cs_bytes, NM_MALI_CSF_GPU_ID_VIOLIN_G925, regs_out);
    pandecode_next_frame(ctx); /* closes dump_stream cleanly */
    pandecode_destroy_context(ctx);

    sim.make_rw();
    if (extra_cpu && extra_sz) mprotect(extra_cpu, extra_sz, PROT_READ | PROT_WRITE);

    std::ifstream ifs(out_path);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

bool check_clean_decode(const char *name, const std::string &txt, const uint32_t regs[128]) {
    if (txt.empty() || txt.find("ERROR:") != std::string::npos ||
        txt.find("// XXX:") != std::string::npos ||
        txt.find("unknown memory") != std::string::npos ||
        txt.find("buffer overrun") != std::string::npos) {
        std::fprintf(stderr, "[FAIL] %s: pandecode reported error/invalid field:\n%s\n", name, txt.c_str());
        return false;
    }
    if (regs[124] != 0xCAFE0124u || regs[125] != 0xCAFE0125u ||
        regs[126] != 0xCAFE0126u || regs[127] != 0xCAFE0127u) {
        std::fprintf(stderr, "[FAIL] %s: userspace CS clobbered kernel-reserved registers r124..r127!\n", name);
        return false;
    }
    return true;
}

bool require_substrings(const char *name, const std::string &txt, const std::vector<const char *> &needles) {
    for (const char *n : needles) {
        if (txt.find(n) == std::string::npos) {
            std::fprintf(stderr, "[FAIL] %s: missing expected pandecode token '%s'\n", name, n);
            return false;
        }
    }
    return true;
}

NmMaliCsfTextureBinding make_tex_2d(uint32_t tex_index, uint64_t gpu_va,
                                    uint32_t width, uint32_t height,
                                    uint32_t row_stride, uint32_t format,
                                    uint64_t byte_offset = 0u,
                                    uint32_t tiling = NM_MALI_CSF_TILING_LINEAR,
                                    bool is_storage = false) {
    NmMaliCsfTextureBinding tb{};
    tb.tex_index = tex_index;
    tb.gpu_va = gpu_va;
    tb.width = width;
    tb.height = height;
    tb.row_stride_bytes = row_stride;
    tb.format = format;
    tb.byte_offset = byte_offset;
    tb.tiling = tiling;
    tb.is_storage = is_storage;
    return tb;
}

/* Test 1: End-to-End Compute SSBO Add -> CSF v13 -> pandecode_interpret_cs_v13 */
bool test_compute_ssbo_add() {
    auto air = build_cs_ssbo_add();
    NmMaliCompileOptions copts;
    auto compiled = nm_mali_compile_air_module(air.mod, air.ep, copts);
    if (compiled.status != NM_MALI_OK) {
        std::fprintf(stderr, "[FAIL] test_compute_ssbo_add: compile failed: %s\n", compiled.error_detail.c_str());
        return false;
    }
    if (compiled.reflection.fau_imm_count == 0 || compiled.reflection.fau_imms.empty()) {
        std::fprintf(stderr, "[FAIL] test_compute_ssbo_add: expected compiler-promoted FAU immediate for slot 1\n");
        return false;
    }

    MmapArena sim;
    if (!sim.init(0x10000000ULL, 1024u * 1024u)) return false;

    void *in_cpu = nullptr, *out_cpu = nullptr;
    uint64_t in_va = 0, out_va = 0;
    if (nm_mali_arena_alloc(&sim.arena, 1024u, 64u, &in_cpu, &in_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 1024u, 64u, &out_cpu, &out_va) != NM_MALI_CSF_OK) {
        return false;
    }

    UploadedShader sh;
    if (upload_compiled_shader(&sim.arena, compiled, sh) != NM_MALI_CSF_OK) return false;

    NmMaliCsfHwProps hw{};
    nm_mali_csf_hw_props_violin_g925(&hw);

    NmMaliCsfBufferBinding bufs[2] = {
        {0u, in_va, 1024u},
        {1u, out_va, 1024u},
    };
    NmMaliCsfComputeDispatch disp{};
    disp.shader = &sh.desc;
    disp.bindings.buffers = bufs;
    disp.bindings.buffer_count = 2u;
    disp.grid_x = 4u; disp.grid_y = 1u; disp.grid_z = 1u;
    disp.repeat_count = 1u;
    disp.emit_scoreboard_init = true;

    NmMaliCsfStreamOut cs_out{};
    int32_t erc = nm_mali_csf_emit_compute_cs(&sim.arena, &hw, &disp, &cs_out);
    if (erc != NM_MALI_CSF_OK) {
        std::fprintf(stderr, "[FAIL] test_compute_ssbo_add: emit_compute_cs failed rc=%d (fau_wc=%u, imm=%u)\n",
                     erc, sh.desc.fau_word_count, sh.desc.fau_imm_count);
        return false;
    }

    uint32_t regs[128];
    std::string decoded = decode_cs_v13(sim, 0, nullptr, 0, nullptr,
                                        cs_out.cs_gpu_va, cs_out.cs_bytes,
                                        "01_cs_ssbo_add", regs);
    if (!check_clean_decode("01_cs_ssbo_add", decoded, regs)) return false;
    if (!require_substrings("01_cs_ssbo_add", decoded, {
            "RUN_COMPUTE.x_axis.srt0.spd0.tsd0.fau0",
            "Stage: Compute",
            "LD_PKA.i32",
            "LEA_PKA",
            "FADD_IMM.f32",
            "STORE.i32",
            "FAU @",
            "00000001", /* compiler-promoted Table 0 slot 1 handle in u0.w0 */
            "Type: Buffer",
            "Workgroup size X: 64",
            "Job size X: 4",
            "WAIT",
        })) {
        return false;
    }

    std::printf("[PASS] 1/5 cs_ssbo_add: %uB CSF v13 decoded clean (FAU imm=0x%08x, 2x MALI_BUFFER, Valhall ISA verified)\n",
                cs_out.cs_bytes, compiled.reflection.fau_imms[0].value);
    return true;
}

/* Test 2: Tier-2 ArgBuf GlobalAddr + Shared/Barrier/Atomic WLS Compute -> CSF v13 -> pandecode_v13 */
bool test_compute_tier2_and_wls() {
    NmMaliCsfHwProps hw{};
    nm_mali_csf_hw_props_violin_g925(&hw);

    /* 2a: Metal 3 Tier-2 ArgBuf */
    {
        auto air = build_cs_tier2_argbuf();
        NmMaliCompileOptions copts;
        copts.tier2_argbuf = true;
        auto compiled = nm_mali_compile_air_module(air.mod, air.ep, copts);
        if (compiled.status != NM_MALI_OK) return false;

        MmapArena sim;
        if (!sim.init(0x20000000ULL, 1024u * 1024u)) return false;
        void *ab_cpu = nullptr; uint64_t ab_va = 0;
        if (nm_mali_arena_alloc(&sim.arena, 64u, 64u, &ab_cpu, &ab_va) != NM_MALI_CSF_OK) return false;

        UploadedShader sh;
        if (upload_compiled_shader(&sim.arena, compiled, sh) != NM_MALI_CSF_OK) return false;

        NmMaliCsfBufferBinding ab_bind{0u, ab_va, 64u};
        NmMaliCsfComputeDispatch disp{};
        disp.shader = &sh.desc;
        disp.bindings.buffers = &ab_bind;
        disp.bindings.buffer_count = 1u;
        disp.grid_x = 2u; disp.grid_y = 1u; disp.grid_z = 1u;
        disp.emit_scoreboard_init = true;

        NmMaliCsfStreamOut cs_out{};
        if (nm_mali_csf_emit_compute_cs(&sim.arena, &hw, &disp, &cs_out) != NM_MALI_CSF_OK) return false;

        uint32_t regs[128];
        std::string decoded = decode_cs_v13(sim, 0, nullptr, 0, nullptr,
                                            cs_out.cs_gpu_va, cs_out.cs_bytes,
                                            "02a_cs_tier2_argbuf", regs);
        if (!check_clean_decode("02a_cs_tier2_argbuf", decoded, regs)) return false;
        if (!require_substrings("02a_cs_tier2_argbuf", decoded, {
                "RUN_COMPUTE.x_axis",
                "LD_PKA.i128",
                "SHADDX.s64",
                "LOAD.i32",
                "STORE.i32",
            })) {
            return false;
        }
    }

    /* 2b: Shared WLS + Barrier + Atomic */
    {
        auto air = build_cs_shared_barrier_atomic();
        NmMaliCompileOptions copts;
        auto compiled = nm_mali_compile_air_module(air.mod, air.ep, copts);
        if (compiled.status != NM_MALI_OK || compiled.reflection.wls_size_bytes == 0) return false;

        MmapArena sim;
        if (!sim.init(0x21000000ULL, 4u * 1024u * 1024u)) return false;

        UploadedShader sh;
        if (upload_compiled_shader(&sim.arena, compiled, sh) != NM_MALI_CSF_OK) return false;

        uint32_t wls_inst = 0;
        uint64_t wls_bytes = nm_mali_csf_calc_wls_bytes(&hw, &sh.desc, 2u, 1u, 1u, &wls_inst);
        if (wls_bytes == 0 || wls_inst == 0) return false;

        void *buf_cpu = nullptr, *wls_cpu = nullptr;
        uint64_t buf_va = 0, wls_va = 0;
        if (nm_mali_arena_alloc(&sim.arena, 256u, 64u, &buf_cpu, &buf_va) != NM_MALI_CSF_OK ||
            nm_mali_arena_alloc(&sim.arena, wls_bytes, 4096u, &wls_cpu, &wls_va) != NM_MALI_CSF_OK) {
            return false;
        }

        NmMaliCsfBufferBinding b0{0u, buf_va, 256u};
        NmMaliCsfComputeDispatch disp{};
        disp.shader = &sh.desc;
        disp.bindings.buffers = &b0;
        disp.bindings.buffer_count = 1u;
        disp.grid_x = 2u; disp.grid_y = 1u; disp.grid_z = 1u;
        disp.emit_scoreboard_init = true;
        disp.wls_gpu_va = wls_va;
        disp.wls_size_bytes = wls_bytes;

        NmMaliCsfStreamOut cs_out{};
        if (nm_mali_csf_emit_compute_cs(&sim.arena, &hw, &disp, &cs_out) != NM_MALI_CSF_OK) return false;

        uint32_t regs[128];
        std::string decoded = decode_cs_v13(sim, 0, nullptr, 0, nullptr,
                                            cs_out.cs_gpu_va, cs_out.cs_bytes,
                                            "02b_cs_wls_barrier_atomic", regs);
        if (!check_clean_decode("02b_cs_wls_barrier_atomic", decoded, regs)) return false;
        if (!require_substrings("02b_cs_wls_barrier_atomic", decoded, {
                "Local Storage @",
                "WLS Instances: 2",
                "WLS Base Pointer:",
                "BARRIER",
                "ATOM1_RETURN",
            })) {
            return false;
        }

        std::printf("[PASS] 2/5 cs_tier2_argbuf + cs_wls_barrier_atomic: decoded clean (WLS=%lluB, instances=%u)\n",
                    static_cast<unsigned long long>(wls_bytes), wls_inst);
    }
    return true;
}

/* Test 3: Full 3D IDVS2 + Fragment Render Pass (Textured + FP16 derivs + Native BGRA8_SRGB RT!) */
bool test_render_3d_idvs_and_fragment() {
    auto vs_air = build_vs_tex_triangle();
    auto fs_air = build_fs_tex_fp16_deriv();

    NmMaliCompileOptions copts;
    copts.allow_fp16 = true;
    auto vs_comp = nm_mali_compile_air_module(vs_air.mod, vs_air.ep, copts);
    auto fs_comp = nm_mali_compile_air_module(fs_air.mod, fs_air.ep, copts);
    if (vs_comp.status != NM_MALI_OK || fs_comp.status != NM_MALI_OK) {
        std::fprintf(stderr, "[FAIL] test_render_3d: compile failed: vs='%s' fs='%s'\n",
                     vs_comp.error_detail.c_str(), fs_comp.error_detail.c_str());
        return false;
    }

    MmapArena sim;
    if (!sim.init(0x30000000ULL, 4u * 1024u * 1024u)) return false;

    UploadedShader vs_sh, fs_sh;
    if (upload_compiled_shader(&sim.arena, vs_comp, vs_sh) != NM_MALI_CSF_OK ||
        upload_compiled_shader(&sim.arena, fs_comp, fs_sh) != NM_MALI_CSF_OK) {
        return false;
    }

    /* Allocate simulated vertex buffers, 64x64 RGBA8 source texture, 256x256 BGRA8_SRGB color RT, and tiler heap ctx */
    void *vb_pos_cpu = nullptr, *vb_uv_cpu = nullptr, *tex_cpu = nullptr, *rt_cpu = nullptr, *heap_cpu = nullptr;
    uint64_t vb_pos_va = 0, vb_uv_va = 0, tex_va = 0, rt_va = 0, heap_va = 0;
    if (nm_mali_arena_alloc(&sim.arena, 64u, 64u, &vb_pos_cpu, &vb_pos_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 64u, 64u, &vb_uv_cpu, &vb_uv_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 64u * 64u * 4u, 64u, &tex_cpu, &tex_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 256u * 256u * 4u, 4096u, &rt_cpu, &rt_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 4096u, 4096u, &heap_cpu, &heap_va) != NM_MALI_CSF_OK) {
        return false;
    }

    NmMaliCsfHwProps hw{};
    nm_mali_csf_hw_props_violin_g925(&hw);

    NmMaliCsfBufferBinding vs_bufs[2] = {
        {0u, vb_pos_va, 64u},
        {1u, vb_uv_va, 64u},
    };
    NmMaliCsfTextureBinding fs_tex = make_tex_2d(0u, tex_va, 64u, 64u, 256u, NM_MALI_CSF_FMT_RGBA8_UNORM);
    NmMaliCsfSamplerBinding fs_smp{};
    fs_smp.sampler_index = 0u; fs_smp.linear_filter = true; fs_smp.clamp_to_edge = true; fs_smp.normalized_coords = true;

    NmMaliCsfRenderPass rp{};
    rp.vs = &vs_sh.desc;
    rp.fs = &fs_sh.desc;
    rp.vs_bindings.buffers = vs_bufs;
    rp.vs_bindings.buffer_count = 2u;
    rp.fs_bindings.textures = &fs_tex;
    rp.fs_bindings.texture_count = 1u;
    rp.fs_bindings.samplers = &fs_smp;
    rp.fs_bindings.sampler_count = 1u;
    rp.tiler_heap_ctx_gpu_va = heap_va;
    rp.first_heap_chunk_gpu_va = 0x38000000ULL;
    rp.tiler_chunk_size = 2u * 1024u * 1024u;
    rp.color_gpu_va = rt_va;
    rp.width = 256u;
    rp.height = 256u;
    rp.color_row_stride_bytes = 256u * 4u;
    rp.color_format = NM_MALI_CSF_FMT_BGRA8_SRGB; /* Explicitly verifies native sRGB RT! */
    rp.clear_color_enable = true;
    rp.clear_rgba[0] = 0.1f; rp.clear_rgba[1] = 0.2f; rp.clear_rgba[2] = 0.3f; rp.clear_rgba[3] = 1.0f;
    rp.primitive = NM_MALI_CSF_PRIM_TRIANGLES;
    rp.vertex_count = 3u;
    rp.instance_count = 1u;
    rp.draw_repeat_count = 1u;
    rp.emit_scoreboard_init = true;
    rp.flip_viewport_y = true;

    NmMaliCsfRenderPassOut rp_out{};
    int32_t rrc = nm_mali_csf_emit_render_pass_cs(&sim.arena, &hw, &rp, &rp_out);
    if (rrc != NM_MALI_CSF_OK) {
        std::fprintf(stderr, "[FAIL] test_render_3d: emit_render_pass_cs failed rc=%d\n", rrc);
        return false;
    }

    uint32_t vt_regs[128];
    std::string vt_txt = decode_cs_v13(sim, 0, nullptr, 0, nullptr,
                                       rp_out.vt_cs_gpu_va, rp_out.vt_cs_bytes,
                                       "03a_render3d_vt_idvs2", vt_regs);
    if (!check_clean_decode("03a_render3d_vt_idvs2", vt_txt, vt_regs)) return false;
    if (!require_substrings("03a_render3d_vt_idvs2", vt_txt, {
            "HEAP_SET",
            "RUN_IDVS2.early",
            "Vertex shader",
            "Stage: Vertex",
            "Fragment shader",
            "Stage: Fragment",
            "TEX_SINGLE",
            "CLPER.i32.subgroup4.xor",
            "Type: Texture",
            "Type: Sampler",
            "Blend",
            "sRGB: true",
            "Depth/stencil",
            "Tiler Context @",
            "FB Width: 256",
            "FB Height: 256",
            "Per-vertex varying size: 32",
            "FINISH_TILING",
        })) {
        return false;
    }

    uint32_t frag_regs[128];
    std::string frag_txt = decode_cs_v13(sim, 0, nullptr, 0, nullptr,
                                         rp_out.frag_cs_gpu_va, rp_out.frag_cs_bytes,
                                         "03b_render3d_fragment", frag_regs);
    if (!check_clean_decode("03b_render3d_fragment", frag_txt, frag_regs)) return false;
    if (!require_substrings("03b_render3d_fragment", frag_txt, {
            "HEAP_SET",
            "RUN_FRAGMENT.tile_order=zorder",
            "Framebuffer",
            "Width: 256",
            "Height: 256",
            "Linear RGB Color Render Target 0:",
            "sRGB: true",
            "Swizzle: 1546 (BGRA)",
            "FINISH_FRAGMENT",
        })) {
        return false;
    }
    if (frag_txt.find("Heap: 0x0\n") != std::string::npos ||
        frag_txt.find("Geometry buffer: 0x0\n") != std::string::npos) {
        std::fprintf(stderr, "[FAIL] 03b_render3d_fragment: TILER_CONTEXT Heap or Geometry buffer is 0x0!\n");
        return false;
    }

    std::printf("[PASS] 3/5 render_3d_idvs_fragment: VT=%uB + Frag=%uB CSF v13 decoded clean (256x256 BGRA8_SRGB, tile=%u, TEX+CLPER+BLEND verified)\n",
                rp_out.vt_cs_bytes, rp_out.frag_cs_bytes, rp_out.effective_tile_size);
    return true;
}

/* Test 4: Batched 64x Compute + 64x IDVS2 Draw Emission Throughput & Register Guard */
bool test_batched_microbench_and_guard() {
    auto cs_air = build_cs_ssbo_add();
    auto vs_air = build_vs_color_triangle();
    auto fs_air = build_fs_color_passthrough();

    NmMaliCompileOptions copts;
    copts.capture_disasm = false;
    copts.capture_stats = false;
    auto cs_comp = nm_mali_compile_air_module(cs_air.mod, cs_air.ep, copts);
    auto vs_comp = nm_mali_compile_air_module(vs_air.mod, vs_air.ep, copts);
    auto fs_comp = nm_mali_compile_air_module(fs_air.mod, fs_air.ep, copts);
    if (cs_comp.status != NM_MALI_OK || vs_comp.status != NM_MALI_OK || fs_comp.status != NM_MALI_OK) return false;

    MmapArena sim;
    if (!sim.init(0x40000000ULL, 4u * 1024u * 1024u)) return false;
    UploadedShader cs_sh, vs_sh, fs_sh;
    if (upload_compiled_shader(&sim.arena, cs_comp, cs_sh) != NM_MALI_CSF_OK ||
        upload_compiled_shader(&sim.arena, vs_comp, vs_sh) != NM_MALI_CSF_OK ||
        upload_compiled_shader(&sim.arena, fs_comp, fs_sh) != NM_MALI_CSF_OK) return false;

    void *b0_cpu = nullptr, *b1_cpu = nullptr, *rt_cpu = nullptr, *heap_cpu = nullptr;
    uint64_t b0_va = 0, b1_va = 0, rt_va = 0, heap_va = 0;
    if (nm_mali_arena_alloc(&sim.arena, 1024u, 64u, &b0_cpu, &b0_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 1024u, 64u, &b1_cpu, &b1_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 128u * 128u * 4u, 4096u, &rt_cpu, &rt_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 4096u, 4096u, &heap_cpu, &heap_va) != NM_MALI_CSF_OK) return false;

    NmMaliCsfHwProps hw{};
    nm_mali_csf_hw_props_violin_g925(&hw);

    NmMaliCsfBufferBinding bufs[2] = {{0u, b0_va, 1024u}, {1u, b1_va, 1024u}};
    NmMaliCsfComputeDispatch disp{};
    disp.shader = &cs_sh.desc;
    disp.bindings.buffers = bufs;
    disp.bindings.buffer_count = 2u;
    disp.grid_x = 4u; disp.grid_y = 1u; disp.grid_z = 1u;
    disp.repeat_count = 64u;
    disp.barrier_between_repeats = true;
    disp.emit_scoreboard_init = true;

    const auto t0 = std::chrono::steady_clock::now();
    NmMaliCsfStreamOut cs_out{};
    if (nm_mali_csf_emit_compute_cs(&sim.arena, &hw, &disp, &cs_out) != NM_MALI_CSF_OK) return false;
    const auto t1 = std::chrono::steady_clock::now();

    NmMaliCsfRenderPass rp{};
    rp.vs = &vs_sh.desc;
    rp.fs = &fs_sh.desc;
    rp.vs_bindings.buffers = bufs;
    rp.vs_bindings.buffer_count = 2u;
    rp.tiler_heap_ctx_gpu_va = heap_va;
    rp.first_heap_chunk_gpu_va = 0x38000000ULL;
    rp.tiler_chunk_size = 2u * 1024u * 1024u;
    rp.color_gpu_va = rt_va;
    rp.width = 128u; rp.height = 128u; rp.color_row_stride_bytes = 128u * 4u;
    rp.color_format = NM_MALI_CSF_FMT_RGBA8_UNORM;
    rp.clear_color_enable = true;
    rp.primitive = NM_MALI_CSF_PRIM_TRIANGLES;
    rp.vertex_count = 3u; rp.instance_count = 1u; rp.draw_repeat_count = 64u;
    rp.emit_scoreboard_init = true;

    const auto t2 = std::chrono::steady_clock::now();
    NmMaliCsfRenderPassOut rp_out{};
    if (nm_mali_csf_emit_render_pass_cs(&sim.arena, &hw, &rp, &rp_out) != NM_MALI_CSF_OK) return false;
    const auto t3 = std::chrono::steady_clock::now();

    uint32_t regs[128];
    std::string cs_txt = decode_cs_v13(sim, 0, nullptr, 0, nullptr,
                                       cs_out.cs_gpu_va, cs_out.cs_bytes, "04a_batch64_compute", regs);
    if (!check_clean_decode("04a_batch64_compute", cs_txt, regs)) return false;

    std::string vt_txt = decode_cs_v13(sim, 0, nullptr, 0, nullptr,
                                       rp_out.vt_cs_gpu_va, rp_out.vt_cs_bytes, "04b_batch64_idvs2", regs);
    if (!check_clean_decode("04b_batch64_idvs2", vt_txt, regs)) return false;

    const double cs_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    const double rp_us = std::chrono::duration<double, std::micro>(t3 - t2).count();
    std::printf("[PASS] 4/5 batched_microbench: 64x Compute=%uB (%.1f us total, %.2f us/disp), 64x IDVS2=%uB (%.1f us total, %.2f us/draw), r124..r127 untouched\n",
                cs_out.cs_bytes, cs_us, cs_us / 64.0,
                rp_out.vt_cs_bytes, rp_us, rp_us / 64.0);
    return true;
}

/* Test 5: Contract-7 Negative Controls (zero silent fallback) */
bool test_contract7_negative_controls() {
    NmMaliCsfHwProps hw{};
    nm_mali_csf_hw_props_violin_g925(&hw);

    uint8_t tiny[4096];
    NmMaliGpuArena bad_arena{};
    /* 1. Unaligned GPU VA */
    if (nm_mali_arena_init(&bad_arena, tiny, 0x10000004ULL, sizeof(tiny)) != NM_MALI_CSF_ERR_UNALIGNED) {
        std::fprintf(stderr, "[FAIL] contract7: unaligned arena VA accepted\n");
        return false;
    }
    /* 2. OOM allocation */
    if (nm_mali_arena_init(&bad_arena, tiny, 0x10000000ULL, sizeof(tiny)) != NM_MALI_CSF_OK) return false;
    void *p = nullptr; uint64_t va = 0;
    if (nm_mali_arena_alloc(&bad_arena, 8192u, 64u, &p, &va) != NM_MALI_CSF_ERR_OOM) {
        std::fprintf(stderr, "[FAIL] contract7: OOM alloc accepted\n");
        return false;
    }
    /* 3. Compute dispatch with missing WLS buffer */
    NmMaliCsfShaderDesc wls_sh{};
    wls_sh.stage = NM_MALI_CSF_STAGE_COMPUTE;
    wls_sh.code_gpu_va = 0x10000040ULL;
    wls_sh.code_bytes = 128u;
    wls_sh.work_reg_count = 32u;
    wls_sh.wls_size_bytes = 512u;
    wls_sh.local_size[0] = 64u; wls_sh.local_size[1] = 1u; wls_sh.local_size[2] = 1u;
    NmMaliCsfComputeDispatch disp{};
    disp.shader = &wls_sh;
    disp.grid_x = 1u; disp.grid_y = 1u; disp.grid_z = 1u;
    NmMaliCsfStreamOut cs_out{};
    if (nm_mali_csf_emit_compute_cs(&bad_arena, &hw, &disp, &cs_out) != NM_MALI_CSF_ERR_INVALID_ARG) {
        std::fprintf(stderr, "[FAIL] contract7: missing WLS buffer accepted\n");
        return false;
    }
    /* 4. Stage mismatch (Fragment shader passed to Compute dispatch) */
    NmMaliCsfShaderDesc wrong_stage = wls_sh;
    wrong_stage.stage = NM_MALI_CSF_STAGE_FRAGMENT;
    wrong_stage.wls_size_bytes = 0u;
    disp.shader = &wrong_stage;
    if (nm_mali_csf_emit_compute_cs(&bad_arena, &hw, &disp, &cs_out) != NM_MALI_CSF_ERR_INVALID_ARG) {
        std::fprintf(stderr, "[FAIL] contract7: fragment shader accepted in compute dispatch\n");
        return false;
    }
    /* 5. Unaligned render target row stride */
    NmMaliCsfShaderDesc vs_s{}, fs_s{};
    vs_s.stage = NM_MALI_CSF_STAGE_VERTEX; vs_s.code_gpu_va = 0x10000040ULL; vs_s.work_reg_count = 32u;
    fs_s.stage = NM_MALI_CSF_STAGE_FRAGMENT; fs_s.code_gpu_va = 0x10000100ULL; fs_s.work_reg_count = 32u;
    NmMaliCsfRenderPass rp{};
    rp.vs = &vs_s; rp.fs = &fs_s;
    rp.tiler_heap_ctx_gpu_va = 0x10002000ULL;
    rp.first_heap_chunk_gpu_va = 0x18000000ULL;
    rp.color_gpu_va = 0x10004000ULL;
    rp.width = 64u; rp.height = 64u;
    rp.color_row_stride_bytes = 260u; /* Not 64B aligned! */
    rp.color_format = NM_MALI_CSF_FMT_RGBA8_UNORM;
    rp.primitive = NM_MALI_CSF_PRIM_TRIANGLES;
    rp.vertex_count = 3u; rp.instance_count = 1u;
    NmMaliCsfRenderPassOut rp_out{};
    if (nm_mali_csf_emit_render_pass_cs(&bad_arena, &hw, &rp, &rp_out) != NM_MALI_CSF_ERR_UNALIGNED) {
        std::fprintf(stderr, "[FAIL] contract7: unaligned RT row stride accepted\n");
        return false;
    }

    std::printf("[PASS] 5/10 contract7_negative_controls: 5/5 honest failures verified (0 silent fallback)\n");
    return true;
}

/* Test 6: Zero-copy Texture-over-Buffer (byte_offset=4096 inside MTLBuffer) */
bool test_texture_over_buffer_alias() {
    auto vs_air = build_vs_tex_triangle();
    auto fs_air = build_fs_tex_fp16_deriv();
    NmMaliCompileOptions copts{};
    auto vs_comp = nm_mali_compile_air_module(vs_air.mod, vs_air.ep, copts);
    auto fs_comp = nm_mali_compile_air_module(fs_air.mod, fs_air.ep, copts);
    if (vs_comp.status != NM_MALI_OK || fs_comp.status != NM_MALI_OK) return false;

    MmapArena sim;
    if (!sim.init(0x50000000ULL, 4u * 1024u * 1024u)) return false;

    UploadedShader vs_sh, fs_sh;
    if (upload_compiled_shader(&sim.arena, vs_comp, vs_sh) != NM_MALI_CSF_OK ||
        upload_compiled_shader(&sim.arena, fs_comp, fs_sh) != NM_MALI_CSF_OK) return false;

    void *vb0 = nullptr, *vb1 = nullptr, *backing_buf = nullptr, *rt = nullptr, *heap = nullptr;
    uint64_t vb0_va = 0, vb1_va = 0, backing_va = 0, rt_va = 0, heap_va = 0;
    if (nm_mali_arena_alloc(&sim.arena, 64u, 64u, &vb0, &vb0_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 64u, 64u, &vb1, &vb1_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 65536u, 4096u, &backing_buf, &backing_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 128u * 128u * 4u, 4096u, &rt, &rt_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 4096u, 4096u, &heap, &heap_va) != NM_MALI_CSF_OK) return false;

    NmMaliCsfHwProps hw{};
    nm_mali_csf_hw_props_violin_g925(&hw);

    NmMaliCsfBufferBinding vs_bufs[2] = {{0u, vb0_va, 64u}, {1u, vb1_va, 64u}};
    /* Alias linear 64x64 RGBA8 texture directly at backing_va + 4096 (zero-copy!) */
    NmMaliCsfTextureBinding fs_tex = make_tex_2d(0u, backing_va, 64u, 64u, 256u, NM_MALI_CSF_FMT_RGBA8_UNORM, 4096u);
    NmMaliCsfSamplerBinding fs_smp{};
    fs_smp.sampler_index = 0u; fs_smp.linear_filter = true; fs_smp.clamp_to_edge = true; fs_smp.normalized_coords = true;

    NmMaliCsfRenderPass rp{};
    rp.vs = &vs_sh.desc;
    rp.fs = &fs_sh.desc;
    rp.vs_bindings.buffers = vs_bufs; rp.vs_bindings.buffer_count = 2u;
    rp.fs_bindings.textures = &fs_tex; rp.fs_bindings.texture_count = 1u;
    rp.fs_bindings.samplers = &fs_smp; rp.fs_bindings.sampler_count = 1u;
    rp.tiler_heap_ctx_gpu_va = heap_va;
    rp.first_heap_chunk_gpu_va = 0x58000000ULL;
    rp.color_gpu_va = rt_va;
    rp.width = 128u; rp.height = 128u;
    rp.color_row_stride_bytes = 128u * 4u;
    rp.color_format = NM_MALI_CSF_FMT_RGBA8_UNORM;
    rp.primitive = NM_MALI_CSF_PRIM_TRIANGLES;
    rp.vertex_count = 3u; rp.instance_count = 1u;
    rp.emit_scoreboard_init = true;

    NmMaliCsfRenderPassOut rp_out{};
    if (nm_mali_csf_emit_render_pass_cs(&sim.arena, &hw, &rp, &rp_out) != NM_MALI_CSF_OK) return false;

    uint32_t regs[128];
    std::string vt_txt = decode_cs_v13(sim, 0, nullptr, 0, nullptr,
                                       rp_out.vt_cs_gpu_va, rp_out.vt_cs_bytes,
                                       "06_texture_over_buffer_vt", regs);
    if (!check_clean_decode("06_texture_over_buffer_vt", vt_txt, regs)) return false;

    char expected_va[32];
    std::snprintf(expected_va, sizeof(expected_va), "0x%llx",
                  static_cast<unsigned long long>(backing_va + 4096u));
    if (!require_substrings("06_texture_over_buffer_vt", vt_txt, {
            "Type: Texture",
            "Width: 64",
            "Height: 64",
            expected_va,
        })) return false;

    std::printf("[PASS] 6/10 texture_over_buffer_alias: zero-copy MALI_TEXTURE @ %s decoded clean\n",
                expected_va);
    return true;
}

/* Test 7: Native NoAttachmentPass (0 color targets, 0 ZS targets -> dummy PIPE_FORMAT_NONE RT0) */
bool test_no_attachment_pass() {
    auto vs_air = build_vs_color_triangle();
    auto fs_air = build_fs_color_passthrough();
    NmMaliCompileOptions copts{};
    auto vs_comp = nm_mali_compile_air_module(vs_air.mod, vs_air.ep, copts);
    auto fs_comp = nm_mali_compile_air_module(fs_air.mod, fs_air.ep, copts);
    if (vs_comp.status != NM_MALI_OK || fs_comp.status != NM_MALI_OK) return false;

    MmapArena sim;
    if (!sim.init(0x52000000ULL, 4u * 1024u * 1024u)) return false;

    UploadedShader vs_sh, fs_sh;
    if (upload_compiled_shader(&sim.arena, vs_comp, vs_sh) != NM_MALI_CSF_OK ||
        upload_compiled_shader(&sim.arena, fs_comp, fs_sh) != NM_MALI_CSF_OK) return false;

    void *vb0 = nullptr, *vb1 = nullptr, *heap = nullptr;
    uint64_t vb0_va = 0, vb1_va = 0, heap_va = 0;
    if (nm_mali_arena_alloc(&sim.arena, 64u, 64u, &vb0, &vb0_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 64u, 64u, &vb1, &vb1_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 4096u, 4096u, &heap, &heap_va) != NM_MALI_CSF_OK) return false;

    NmMaliCsfHwProps hw{};
    nm_mali_csf_hw_props_violin_g925(&hw);
    NmMaliCsfBufferBinding vs_bufs[2] = {{0u, vb0_va, 64u}, {1u, vb1_va, 64u}};

    NmMaliCsfRenderPass rp{};
    rp.vs = &vs_sh.desc;
    rp.fs = &fs_sh.desc;
    rp.vs_bindings.buffers = vs_bufs; rp.vs_bindings.buffer_count = 2u;
    rp.tiler_heap_ctx_gpu_va = heap_va;
    rp.first_heap_chunk_gpu_va = 0x5A000000ULL;
    rp.no_color_attachments = true;
    rp.width = 64u; rp.height = 64u;
    rp.primitive = NM_MALI_CSF_PRIM_TRIANGLES;
    rp.vertex_count = 3u; rp.instance_count = 1u;
    rp.emit_scoreboard_init = true;

    NmMaliCsfRenderPassOut rp_out{};
    int32_t rc = nm_mali_csf_emit_render_pass_cs(&sim.arena, &hw, &rp, &rp_out);
    if (rc != NM_MALI_CSF_OK) {
        std::fprintf(stderr, "[FAIL] test_no_attachment_pass: emit failed rc=%d\n", rc);
        return false;
    }

    uint32_t vt_regs[128], frag_regs[128];
    std::string vt_txt = decode_cs_v13(sim, 0, nullptr, 0, nullptr,
                                       rp_out.vt_cs_gpu_va, rp_out.vt_cs_bytes,
                                       "07a_no_attachment_pass_vt", vt_regs);
    std::string frag_txt = decode_cs_v13(sim, 0, nullptr, 0, nullptr,
                                         rp_out.frag_cs_gpu_va, rp_out.frag_cs_bytes,
                                         "07b_no_attachment_pass_frag", frag_regs);
    if (!check_clean_decode("07a_no_attachment_pass_vt", vt_txt, vt_regs)) return false;
    if (!check_clean_decode("07b_no_attachment_pass_frag", frag_txt, frag_regs)) return false;
    if (!require_substrings("07a_no_attachment_pass_vt", vt_txt, {"RUN_IDVS2.early", "Mode: Off"})) return false;
    if (!require_substrings("07b_no_attachment_pass_frag", frag_txt, {
            "RUN_FRAGMENT.tile_order=zorder",
            "Write Enable: false",
            "FINISH_FRAGMENT",
        })) return false;

    std::printf("[PASS] 7/10 no_attachment_pass: native Freeform NoAttachmentPass decoded clean\n");
    return true;
}

/* Test 8: 2x MRT (BGRA8_SRGB + RGBA16_FLOAT) + Depth32Float + Stencil8 (ZS_CRC_EXTENSION) + Alpha Blend */
bool test_mrt_depth_stencil_and_alpha_blend() {
    auto vs_air = build_vs_color_triangle();
    auto fs_air = build_fs_color_passthrough();
    NmMaliCompileOptions copts{};
    auto vs_comp = nm_mali_compile_air_module(vs_air.mod, vs_air.ep, copts);
    auto fs_comp = nm_mali_compile_air_module(fs_air.mod, fs_air.ep, copts);
    if (vs_comp.status != NM_MALI_OK || fs_comp.status != NM_MALI_OK) return false;

    MmapArena sim;
    if (!sim.init(0x54000000ULL, 4u * 1024u * 1024u)) return false;

    UploadedShader vs_sh, fs_sh;
    if (upload_compiled_shader(&sim.arena, vs_comp, vs_sh) != NM_MALI_CSF_OK ||
        upload_compiled_shader(&sim.arena, fs_comp, fs_sh) != NM_MALI_CSF_OK) return false;
    fs_sh.desc.fs_rt_written_mask = 0x3u;

    void *vb0 = nullptr, *vb1 = nullptr, *rt0 = nullptr, *rt1 = nullptr, *zbuf = nullptr, *sbuf = nullptr, *heap = nullptr;
    uint64_t vb0_va = 0, vb1_va = 0, rt0_va = 0, rt1_va = 0, z_va = 0, s_va = 0, heap_va = 0;
    if (nm_mali_arena_alloc(&sim.arena, 64u, 64u, &vb0, &vb0_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 64u, 64u, &vb1, &vb1_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 128u * 128u * 4u, 4096u, &rt0, &rt0_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 128u * 128u * 8u, 4096u, &rt1, &rt1_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 128u * 128u * 4u, 4096u, &zbuf, &z_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 128u * 128u * 1u, 4096u, &sbuf, &s_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 4096u, 4096u, &heap, &heap_va) != NM_MALI_CSF_OK) return false;

    NmMaliCsfHwProps hw{};
    nm_mali_csf_hw_props_violin_g925(&hw);
    NmMaliCsfBufferBinding vs_bufs[2] = {{0u, vb0_va, 64u}, {1u, vb1_va, 64u}};

    NmMaliCsfRenderPass rp{};
    rp.vs = &vs_sh.desc;
    rp.fs = &fs_sh.desc;
    rp.vs_bindings.buffers = vs_bufs; rp.vs_bindings.buffer_count = 2u;
    rp.tiler_heap_ctx_gpu_va = heap_va;
    rp.first_heap_chunk_gpu_va = 0x5C000000ULL;
    rp.width = 128u; rp.height = 128u;
    rp.color_gpu_va = rt0_va;
    rp.color_row_stride_bytes = 128u * 4u;
    rp.color_format = NM_MALI_CSF_FMT_RGBA8_SRGB;
    rp.clear_color_enable = true;
    rp.clear_rgba[3] = 1.0f;
    rp.color0_blend.blend_enable = true;
    rp.color0_blend.color_write_mask = 0xFu;
    rp.color0_blend.rgb_op = NM_MALI_CSF_BOP_ADD;
    rp.color0_blend.rgb_src_factor = NM_MALI_CSF_BF_SRC_ALPHA;
    rp.color0_blend.rgb_dst_factor = NM_MALI_CSF_BF_ONE_MINUS_SRC_ALPHA;
    rp.color0_blend.alpha_op = NM_MALI_CSF_BOP_ADD;
    rp.color0_blend.alpha_src_factor = NM_MALI_CSF_BF_ONE;
    rp.color0_blend.alpha_dst_factor = NM_MALI_CSF_BF_ONE_MINUS_SRC_ALPHA;

    rp.extra_color_count = 1u;
    rp.extra_colors[0].gpu_va = rt1_va;
    rp.extra_colors[0].row_stride_bytes = 128u * 8u;
    rp.extra_colors[0].format = NM_MALI_CSF_FMT_RGBA16_FLOAT;
    rp.extra_colors[0].clear_enable = true;

    rp.zs.enabled = true;
    rp.zs.depth_gpu_va = z_va;
    rp.zs.depth_row_stride_bytes = 128u * 4u;
    rp.zs.clear_depth_enable = true;
    rp.zs.clear_depth = 1.0f;
    rp.zs.store_depth = true;
    rp.zs.stencil_gpu_va = s_va;
    rp.zs.stencil_row_stride_bytes = 128u;
    rp.zs.clear_stencil_enable = true;
    rp.zs.clear_stencil = 0x5Au;
    rp.zs.store_stencil = true;

    rp.ds_state.depth_test_enable = true;
    rp.ds_state.depth_write_enable = true;
    rp.ds_state.depth_compare = NM_MALI_CSF_CMP_LESS;
    rp.ds_state.stencil_test_enable = true;
    rp.ds_state.front_compare = NM_MALI_CSF_CMP_ALWAYS;
    rp.ds_state.front_fail = NM_MALI_CSF_STENCIL_KEEP;
    rp.ds_state.front_zfail = NM_MALI_CSF_STENCIL_KEEP;
    rp.ds_state.front_zpass = NM_MALI_CSF_STENCIL_REPLACE;
    rp.ds_state.back_compare = NM_MALI_CSF_CMP_ALWAYS;
    rp.ds_state.back_fail = NM_MALI_CSF_STENCIL_KEEP;
    rp.ds_state.back_zfail = NM_MALI_CSF_STENCIL_KEEP;
    rp.ds_state.back_zpass = NM_MALI_CSF_STENCIL_REPLACE;
    rp.ds_state.read_mask = 0xFFu;
    rp.ds_state.write_mask = 0xFFu;
    rp.ds_state.front_ref = 1u;
    rp.ds_state.back_ref = 1u;

    rp.primitive = NM_MALI_CSF_PRIM_TRIANGLES;
    rp.vertex_count = 3u; rp.instance_count = 1u;
    rp.emit_scoreboard_init = true;
    rp.cull_back = true;

    NmMaliCsfRenderPassOut rp_out{};
    int32_t rc = nm_mali_csf_emit_render_pass_cs(&sim.arena, &hw, &rp, &rp_out);
    if (rc != NM_MALI_CSF_OK || !rp_out.has_zs_crc_ext || rp_out.rt_count != 2u) {
        std::fprintf(stderr, "[FAIL] test_mrt_depth_stencil_and_alpha_blend: emit rc=%d zs=%d rts=%u\n",
                     rc, (int)rp_out.has_zs_crc_ext, rp_out.rt_count);
        return false;
    }

    uint32_t vt_regs[128], frag_regs[128];
    std::string vt_txt = decode_cs_v13(sim, 0, nullptr, 0, nullptr,
                                       rp_out.vt_cs_gpu_va, rp_out.vt_cs_bytes,
                                       "08a_mrt_zs_blend_vt", vt_regs);
    std::string frag_txt = decode_cs_v13(sim, 0, nullptr, 0, nullptr,
                                         rp_out.frag_cs_gpu_va, rp_out.frag_cs_bytes,
                                         "08b_mrt_zs_blend_frag", frag_regs);
    if (!check_clean_decode("08a_mrt_zs_blend_vt", vt_txt, vt_regs)) return false;
    if (!check_clean_decode("08b_mrt_zs_blend_frag", frag_txt, frag_regs)) return false;
    if (!require_substrings("08a_mrt_zs_blend_vt", vt_txt, {
            "Load Destination: true",
            "Mode: Fixed-Function",
            "Depth write enable: true",
            "Depth function: Less",
            "Stencil test enable: true",
        })) return false;
    if (!require_substrings("08b_mrt_zs_blend_frag", frag_txt, {
            "Has ZS CRC Extension: true",
            "Render Target Count: 2",
            "Linear RGB Color Render Target 0:",
            "Linear RGB Color Render Target 1:",
            "Z Write Enable: true",
            "S Write Enable: true",
        })) return false;

    std::printf("[PASS] 8/10 mrt_zs_alpha_blend: 2x MRT (RGBA8_SRGB+RGBA16F) + Z32F + S8 + SrcAlpha blend decoded clean\n");
    return true;
}

/* Test 9: Built-in Native Valhall v13 Blit Compute Kernels (CopyBuf, FillBuf, Single-Plane Depth & Stencil Blits) */
bool test_native_blit_kernels_v13() {
    using namespace nm::mali::blit_kernels;
    struct BlitCase {
        const char *name;
        BuiltAirShader air;
        uint32_t gx, gy;
        uint32_t num_bufs;
    };
    BlitCase cases[4] = {
        {"09a_blit_copy_u32", build_cs_blit_copy_u32(), 4u, 1u, 3u},
        {"09b_blit_fill_u32", build_cs_blit_fill_u32(), 4u, 1u, 2u},
        {"09c_blit_2d_depth32f_single_plane", build_cs_blit_2d_linear(32u), 8u, 8u, 3u},
        {"09d_blit_2d_stencil8_single_plane", build_cs_blit_2d_linear(8u), 8u, 8u, 3u},
    };

    NmMaliCsfHwProps hw{};
    nm_mali_csf_hw_props_violin_g925(&hw);
    NmMaliCompileOptions copts{};

    for (const auto &bc : cases) {
        auto comp = nm_mali_compile_air_module(bc.air.mod, bc.air.ep, copts);
        if (comp.status != NM_MALI_OK || comp.valhall_bytes.empty()) {
            std::fprintf(stderr, "[FAIL] %s: compile failed: %s\n", bc.name, comp.error_detail.c_str());
            return false;
        }
        MmapArena sim;
        if (!sim.init(0x56000000ULL, 2u * 1024u * 1024u)) return false;
        UploadedShader sh;
        if (upload_compiled_shader(&sim.arena, comp, sh) != NM_MALI_CSF_OK) return false;

        void *b_cpu[3] = {};
        uint64_t b_va[3] = {};
        NmMaliCsfBufferBinding binds[3] = {};
        for (uint32_t i = 0; i < bc.num_bufs; ++i) {
            if (nm_mali_arena_alloc(&sim.arena, 16384u, 64u, &b_cpu[i], &b_va[i]) != NM_MALI_CSF_OK) return false;
            binds[i] = {i, b_va[i], 16384u};
        }
        NmMaliCsfComputeDispatch disp{};
        disp.shader = &sh.desc;
        disp.bindings.buffers = binds;
        disp.bindings.buffer_count = bc.num_bufs;
        disp.grid_x = bc.gx; disp.grid_y = bc.gy; disp.grid_z = 1u;
        disp.emit_scoreboard_init = true;

        NmMaliCsfStreamOut cs_out{};
        if (nm_mali_csf_emit_compute_cs(&sim.arena, &hw, &disp, &cs_out) != NM_MALI_CSF_OK) return false;
        uint32_t regs[128];
        std::string txt = decode_cs_v13(sim, 0, nullptr, 0, nullptr,
                                        cs_out.cs_gpu_va, cs_out.cs_bytes, bc.name, regs);
        if (!check_clean_decode(bc.name, txt, regs)) return false;
        if (!require_substrings(bc.name, txt, {"RUN_COMPUTE.x_axis", "STORE."})) return false;
    }

    std::printf("[PASS] 9/10 native_blit_kernels_v13: 4/4 (copy_u32, fill_u32, depth32f, stencil8) compiled & pandecoded clean\n");
    return true;
}

/* Test 10: Phase 3 Negative Controls (unaligned tex-over-buf offset, unaligned Z VA, MRT>4, bad compare) */
bool test_phase3_negative_controls() {
    NmMaliCsfHwProps hw{};
    nm_mali_csf_hw_props_violin_g925(&hw);
    MmapArena sim;
    if (!sim.init(0x58000000ULL, 1024u * 1024u)) return false;

    NmMaliCsfShaderDesc vs_s{}, fs_s{};
    vs_s.stage = NM_MALI_CSF_STAGE_VERTEX; vs_s.code_gpu_va = 0x58000040ULL; vs_s.work_reg_count = 32u;
    fs_s.stage = NM_MALI_CSF_STAGE_FRAGMENT; fs_s.code_gpu_va = 0x58000100ULL; fs_s.work_reg_count = 32u;

    /* 1. Unaligned texture-over-buffer byte_offset = 12 -> ERR_UNALIGNED */
    NmMaliCsfTextureBinding bad_tex = make_tex_2d(0u, 0x58010000ULL, 64u, 64u, 256u, NM_MALI_CSF_FMT_RGBA8_UNORM, 12u);
    NmMaliCsfRenderPass rp{};
    rp.vs = &vs_s; rp.fs = &fs_s;
    rp.fs_bindings.textures = &bad_tex; rp.fs_bindings.texture_count = 1u;
    rp.tiler_heap_ctx_gpu_va = 0x58002000ULL;
    rp.first_heap_chunk_gpu_va = 0x59000000ULL;
    rp.color_gpu_va = 0x58020000ULL;
    rp.width = 64u; rp.height = 64u;
    rp.color_row_stride_bytes = 256u;
    rp.color_format = NM_MALI_CSF_FMT_RGBA8_UNORM;
    rp.primitive = NM_MALI_CSF_PRIM_TRIANGLES;
    rp.vertex_count = 3u; rp.instance_count = 1u;
    NmMaliCsfRenderPassOut rp_out{};
    if (nm_mali_csf_emit_render_pass_cs(&sim.arena, &hw, &rp, &rp_out) != NM_MALI_CSF_ERR_UNALIGNED) {
        std::fprintf(stderr, "[FAIL] p3_neg: unaligned tex-over-buf offset accepted\n");
        return false;
    }

    /* 2. Unaligned Depth32Float GPU VA -> ERR_UNALIGNED */
    rp.fs_bindings.textures = nullptr; rp.fs_bindings.texture_count = 0u;
    rp.zs.enabled = true;
    rp.zs.depth_gpu_va = 0x58030008ULL;
    rp.zs.depth_row_stride_bytes = 256u;
    if (nm_mali_csf_emit_render_pass_cs(&sim.arena, &hw, &rp, &rp_out) != NM_MALI_CSF_ERR_UNALIGNED) {
        std::fprintf(stderr, "[FAIL] p3_neg: unaligned depth VA accepted\n");
        return false;
    }

    /* 3. extra_color_count > 3 -> ERR_INVALID_ARG */
    rp.zs.enabled = false;
    rp.extra_color_count = 4u;
    if (nm_mali_csf_emit_render_pass_cs(&sim.arena, &hw, &rp, &rp_out) != NM_MALI_CSF_ERR_INVALID_ARG) {
        std::fprintf(stderr, "[FAIL] p3_neg: MRT count > 4 accepted\n");
        return false;
    }

    /* 4. Invalid depth compare enum -> ERR_INVALID_ARG */
    rp.extra_color_count = 0u;
    rp.ds_state.depth_test_enable = true;
    rp.ds_state.depth_compare = 99u;
    if (nm_mali_csf_emit_render_pass_cs(&sim.arena, &hw, &rp, &rp_out) != NM_MALI_CSF_ERR_INVALID_ARG) {
        std::fprintf(stderr, "[FAIL] p3_neg: invalid depth compare accepted\n");
        return false;
    }

    std::printf("[PASS] 10/15 phase3_negative_controls: 4/4 Contract-7 rejections verified\n");
    return true;
}

/* Test 11: Phase 4 AFBC 16x16 (SPARSE + conditional YTR) Sampled Texture & Render Target */
bool test_afbc_16x16_rt_and_sampled_tex() {
    if (!nm_mali_csf_format_supports_afbc(NM_MALI_CSF_FMT_RGBA8_UNORM) ||
        !nm_mali_csf_format_supports_afbc(NM_MALI_CSF_FMT_BGRA8_SRGB)) {
        std::fprintf(stderr, "[FAIL] test_afbc_16x16: RGBA8/BGRA8_SRGB unexpectedly reported no AFBC support\n");
        return false;
    }

    NmMaliCsfImageLayoutInfo tex_layout{}, rt_layout{};
    if (nm_mali_csf_query_image_layout(NM_MALI_CSF_FMT_RGBA8_UNORM, 128u, 128u,
                                       NM_MALI_CSF_TILING_AFBC_16X16, &tex_layout) != NM_MALI_CSF_OK ||
        nm_mali_csf_query_image_layout(NM_MALI_CSF_FMT_BGRA8_SRGB, 256u, 256u,
                                       NM_MALI_CSF_TILING_AFBC_16X16, &rt_layout) != NM_MALI_CSF_OK) {
        std::fprintf(stderr, "[FAIL] test_afbc_16x16: nm_mali_csf_query_image_layout failed\n");
        return false;
    }
    if (tex_layout.total_bytes == 0u || tex_layout.afbc_header_bytes == 0u ||
        rt_layout.total_bytes == 0u || rt_layout.afbc_body_offset == 0u) {
        std::fprintf(stderr, "[FAIL] test_afbc_16x16: invalid layout metrics\n");
        return false;
    }

    auto vs_air = build_vs_tex_triangle();
    auto fs_air = build_fs_tex_fp16_deriv();
    NmMaliCompileOptions copts{};
    auto vs_comp = nm_mali_compile_air_module(vs_air.mod, vs_air.ep, copts);
    auto fs_comp = nm_mali_compile_air_module(fs_air.mod, fs_air.ep, copts);
    if (vs_comp.status != NM_MALI_OK || fs_comp.status != NM_MALI_OK) return false;

    MmapArena sim;
    if (!sim.init(0x5A000000ULL, 4u * 1024u * 1024u)) return false;

    UploadedShader vs_sh, fs_sh;
    if (upload_compiled_shader(&sim.arena, vs_comp, vs_sh) != NM_MALI_CSF_OK ||
        upload_compiled_shader(&sim.arena, fs_comp, fs_sh) != NM_MALI_CSF_OK) return false;

    void *vb0 = nullptr, *vb1 = nullptr, *tex = nullptr, *rt = nullptr, *heap = nullptr;
    uint64_t vb0_va = 0, vb1_va = 0, tex_va = 0, rt_va = 0, heap_va = 0;
    if (nm_mali_arena_alloc(&sim.arena, 64u, 64u, &vb0, &vb0_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 64u, 64u, &vb1, &vb1_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, tex_layout.total_bytes, 4096u, &tex, &tex_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, rt_layout.total_bytes, 4096u, &rt, &rt_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 4096u, 4096u, &heap, &heap_va) != NM_MALI_CSF_OK) return false;

    NmMaliCsfHwProps hw{};
    nm_mali_csf_hw_props_violin_g925(&hw);

    NmMaliCsfBufferBinding vs_bufs[2] = {{0u, vb0_va, 64u}, {1u, vb1_va, 64u}};
    NmMaliCsfTextureBinding fs_tex = make_tex_2d(0u, tex_va, 128u, 128u, 0u, NM_MALI_CSF_FMT_RGBA8_UNORM, 0u, NM_MALI_CSF_TILING_AFBC_16X16);
    NmMaliCsfSamplerBinding fs_smp{};
    fs_smp.sampler_index = 0u; fs_smp.linear_filter = true; fs_smp.clamp_to_edge = true; fs_smp.normalized_coords = true;

    NmMaliCsfRenderPass rp{};
    rp.vs = &vs_sh.desc;
    rp.fs = &fs_sh.desc;
    rp.vs_bindings.buffers = vs_bufs; rp.vs_bindings.buffer_count = 2u;
    rp.fs_bindings.textures = &fs_tex; rp.fs_bindings.texture_count = 1u;
    rp.fs_bindings.samplers = &fs_smp; rp.fs_bindings.sampler_count = 1u;
    rp.tiler_heap_ctx_gpu_va = heap_va;
    rp.first_heap_chunk_gpu_va = 0x5B000000ULL;
    rp.color_gpu_va = rt_va;
    rp.width = 256u; rp.height = 256u;
    rp.color_format = NM_MALI_CSF_FMT_BGRA8_SRGB;
    rp.color0_tiling = NM_MALI_CSF_TILING_AFBC_16X16;
    rp.clear_color_enable = true;
    rp.clear_rgba[0] = 0.05f; rp.clear_rgba[1] = 0.1f; rp.clear_rgba[2] = 0.15f; rp.clear_rgba[3] = 1.0f;
    rp.primitive = NM_MALI_CSF_PRIM_TRIANGLES;
    rp.vertex_count = 3u; rp.instance_count = 1u;
    rp.emit_scoreboard_init = true;

    NmMaliCsfRenderPassOut rp_out{};
    int32_t rc = nm_mali_csf_emit_render_pass_cs(&sim.arena, &hw, &rp, &rp_out);
    if (rc != NM_MALI_CSF_OK) {
        std::fprintf(stderr, "[FAIL] test_afbc_16x16: emit rc=%d\n", rc);
        return false;
    }

    uint32_t vt_regs[128], frag_regs[128];
    std::string vt_txt = decode_cs_v13(sim, 0, nullptr, 0, nullptr,
                                       rp_out.vt_cs_gpu_va, rp_out.vt_cs_bytes,
                                       "11a_afbc16x16_vt", vt_regs);
    std::string frag_txt = decode_cs_v13(sim, 0, nullptr, 0, nullptr,
                                         rp_out.frag_cs_gpu_va, rp_out.frag_cs_bytes,
                                         "11b_afbc16x16_frag", frag_regs);
    if (!check_clean_decode("11a_afbc16x16_vt", vt_txt, vt_regs)) return false;
    if (!check_clean_decode("11b_afbc16x16_frag", frag_txt, frag_regs)) return false;
    if (!require_substrings("11a_afbc16x16_vt", vt_txt, {
            "Type: Texture",
            "AFBC",
            "Width: 128",
            "Height: 128",
        })) return false;
    if (!require_substrings("11b_afbc16x16_frag", frag_txt, {
            "AFBC",
            "Width: 256",
            "Height: 256",
        })) return false;

    std::printf("[PASS] 11/15 afbc_16x16_rt_and_sampled_tex: RGBA8 tex=%lluB (hdr=%uB) + BGRA8_SRGB RT=%lluB (body_off=%uB) decoded clean\n",
                static_cast<unsigned long long>(tex_layout.total_bytes), tex_layout.afbc_header_bytes,
                static_cast<unsigned long long>(rt_layout.total_bytes), rt_layout.afbc_body_offset);
    return true;
}

/* Test 12: Phase 4 Mali v13 Hardware HSR Prepass (Hidden Surface Removal) */
bool test_hsr_prepass_v13() {
    auto vs_air = build_vs_color_triangle();
    auto fs_air = build_fs_color_passthrough();
    NmMaliCompileOptions copts{};
    auto vs_comp = nm_mali_compile_air_module(vs_air.mod, vs_air.ep, copts);
    auto fs_comp = nm_mali_compile_air_module(fs_air.mod, fs_air.ep, copts);
    if (vs_comp.status != NM_MALI_OK || fs_comp.status != NM_MALI_OK) return false;

    MmapArena sim;
    if (!sim.init(0x5C000000ULL, 4u * 1024u * 1024u)) return false;
    UploadedShader vs_sh, fs_sh;
    if (upload_compiled_shader(&sim.arena, vs_comp, vs_sh) != NM_MALI_CSF_OK ||
        upload_compiled_shader(&sim.arena, fs_comp, fs_sh) != NM_MALI_CSF_OK) return false;

    void *vb0 = nullptr, *vb1 = nullptr, *rt = nullptr, *z = nullptr, *heap = nullptr;
    uint64_t vb0_va = 0, vb1_va = 0, rt_va = 0, z_va = 0, heap_va = 0;
    if (nm_mali_arena_alloc(&sim.arena, 64u, 64u, &vb0, &vb0_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 64u, 64u, &vb1, &vb1_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 128u * 128u * 4u, 4096u, &rt, &rt_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 128u * 128u * 4u, 4096u, &z, &z_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 4096u, 4096u, &heap, &heap_va) != NM_MALI_CSF_OK) return false;

    NmMaliCsfHwProps hw{};
    nm_mali_csf_hw_props_violin_g925(&hw);
    NmMaliCsfBufferBinding vs_bufs[2] = {{0u, vb0_va, 64u}, {1u, vb1_va, 64u}};

    NmMaliCsfRenderPass rp{};
    rp.vs = &vs_sh.desc; rp.fs = &fs_sh.desc;
    rp.vs_bindings.buffers = vs_bufs; rp.vs_bindings.buffer_count = 2u;
    rp.tiler_heap_ctx_gpu_va = heap_va;
    rp.first_heap_chunk_gpu_va = 0x5D000000ULL;
    rp.color_gpu_va = rt_va;
    rp.width = 128u; rp.height = 128u;
    rp.color_row_stride_bytes = 128u * 4u;
    rp.color_format = NM_MALI_CSF_FMT_BGRA8_SRGB;
    rp.clear_color_enable = true;
    rp.zs.enabled = true;
    rp.zs.depth_gpu_va = z_va;
    rp.zs.depth_row_stride_bytes = 128u * 4u;
    rp.zs.clear_depth_enable = true;
    rp.zs.clear_depth = 1.0f;
    rp.zs.store_depth = true;
    rp.ds_state.depth_test_enable = true;
    rp.ds_state.depth_write_enable = true;
    rp.ds_state.depth_compare = NM_MALI_CSF_CMP_LESS;
    rp.enable_hsr_prepass = true;
    rp.primitive = NM_MALI_CSF_PRIM_TRIANGLES;
    rp.vertex_count = 3u; rp.instance_count = 1u;
    rp.emit_scoreboard_init = true;

    NmMaliCsfRenderPassOut rp_out{};
    int32_t rc = nm_mali_csf_emit_render_pass_cs(&sim.arena, &hw, &rp, &rp_out);
    if (rc != NM_MALI_CSF_OK || !rp_out.hsr_prepass_active) {
        std::fprintf(stderr, "[FAIL] test_hsr_prepass_v13: rc=%d hsr_active=%d\n", rc, (int)rp_out.hsr_prepass_active);
        return false;
    }

    uint32_t vt_regs[128], frag_regs[128];
    std::string vt_txt = decode_cs_v13(sim, 0, nullptr, 0, nullptr,
                                       rp_out.vt_cs_gpu_va, rp_out.vt_cs_bytes,
                                       "12a_hsr_prepass_vt", vt_regs);
    std::string frag_txt = decode_cs_v13(sim, 0, nullptr, 0, nullptr,
                                         rp_out.frag_cs_gpu_va, rp_out.frag_cs_bytes,
                                         "12b_hsr_prepass_frag", frag_regs);
    if (!check_clean_decode("12a_hsr_prepass_vt", vt_txt, vt_regs)) return false;
    if (!check_clean_decode("12b_hsr_prepass_frag", frag_txt, frag_regs)) return false;
    if (!require_substrings("12b_hsr_prepass_frag", frag_txt, {
            "HSR",
            "Z Write Enable: true",
        })) return false;

    std::printf("[PASS] 12/15 hsr_prepass_v13: Hardware HSR Prepass active & DCD_FLAGS_2 cull bits decoded clean\n");
    return true;
}

/* Test 13: Phase 4 TBDR Memoryless Color & Depth (0 DRAM BO / 0 DRAM writeback) */
bool test_tbdr_memoryless_color_and_depth() {
    auto vs_air = build_vs_color_triangle();
    auto fs_air = build_fs_color_passthrough();
    NmMaliCompileOptions copts{};
    auto vs_comp = nm_mali_compile_air_module(vs_air.mod, vs_air.ep, copts);
    auto fs_comp = nm_mali_compile_air_module(fs_air.mod, fs_air.ep, copts);
    if (vs_comp.status != NM_MALI_OK || fs_comp.status != NM_MALI_OK) return false;

    MmapArena sim;
    if (!sim.init(0x5E000000ULL, 4u * 1024u * 1024u)) return false;
    UploadedShader vs_sh, fs_sh;
    if (upload_compiled_shader(&sim.arena, vs_comp, vs_sh) != NM_MALI_CSF_OK ||
        upload_compiled_shader(&sim.arena, fs_comp, fs_sh) != NM_MALI_CSF_OK) return false;

    void *vb0 = nullptr, *vb1 = nullptr, *rt1 = nullptr, *heap = nullptr;
    uint64_t vb0_va = 0, vb1_va = 0, rt1_va = 0, heap_va = 0;
    if (nm_mali_arena_alloc(&sim.arena, 64u, 64u, &vb0, &vb0_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 64u, 64u, &vb1, &vb1_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 128u * 128u * 4u, 4096u, &rt1, &rt1_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 4096u, 4096u, &heap, &heap_va) != NM_MALI_CSF_OK) return false;

    NmMaliCsfHwProps hw{};
    nm_mali_csf_hw_props_violin_g925(&hw);
    NmMaliCsfBufferBinding vs_bufs[2] = {{0u, vb0_va, 64u}, {1u, vb1_va, 64u}};

    /* RT0 = TBDR Memoryless RGBA8 (gpu_va=0!), Depth = TBDR Memoryless Z32F (gpu_va=0!), RT1 = Linear BGRA8_SRGB */
    NmMaliCsfRenderPass rp{};
    rp.vs = &vs_sh.desc; rp.fs = &fs_sh.desc;
    rp.vs_bindings.buffers = vs_bufs; rp.vs_bindings.buffer_count = 2u;
    rp.tiler_heap_ctx_gpu_va = heap_va;
    rp.first_heap_chunk_gpu_va = 0x5F000000ULL;
    rp.width = 128u; rp.height = 128u;
    rp.color_gpu_va = 0u;
    rp.color_format = NM_MALI_CSF_FMT_RGBA8_UNORM;
    rp.color0_memoryless = true;
    rp.clear_color_enable = true;

    rp.extra_color_count = 1u;
    rp.extra_colors[0].gpu_va = rt1_va;
    rp.extra_colors[0].row_stride_bytes = 128u * 4u;
    rp.extra_colors[0].format = NM_MALI_CSF_FMT_BGRA8_SRGB;
    rp.extra_colors[0].clear_enable = true;

    rp.zs.enabled = true;
    rp.zs.depth_gpu_va = 0u;
    rp.zs.depth_memoryless = true;
    rp.zs.clear_depth_enable = true;
    rp.zs.clear_depth = 1.0f;
    rp.zs.store_depth = false;
    rp.ds_state.depth_test_enable = true;
    rp.ds_state.depth_write_enable = true;
    rp.ds_state.depth_compare = NM_MALI_CSF_CMP_LESS;
    rp.enable_hsr_prepass = true;

    rp.primitive = NM_MALI_CSF_PRIM_TRIANGLES;
    rp.vertex_count = 3u; rp.instance_count = 1u;
    rp.emit_scoreboard_init = true;

    NmMaliCsfRenderPassOut rp_out{};
    int32_t rc = nm_mali_csf_emit_render_pass_cs(&sim.arena, &hw, &rp, &rp_out);
    if (rc != NM_MALI_CSF_OK || rp_out.rt_count != 2u) {
        std::fprintf(stderr, "[FAIL] test_tbdr_memoryless: emit rc=%d rt_count=%u\n", rc, rp_out.rt_count);
        return false;
    }

    uint32_t vt_regs[128], frag_regs[128];
    std::string vt_txt = decode_cs_v13(sim, 0, nullptr, 0, nullptr,
                                       rp_out.vt_cs_gpu_va, rp_out.vt_cs_bytes,
                                       "13a_memoryless_vt", vt_regs);
    std::string frag_txt = decode_cs_v13(sim, 0, nullptr, 0, nullptr,
                                         rp_out.frag_cs_gpu_va, rp_out.frag_cs_bytes,
                                         "13b_memoryless_frag", frag_regs);
    if (!check_clean_decode("13a_memoryless_vt", vt_txt, vt_regs)) return false;
    if (!check_clean_decode("13b_memoryless_frag", frag_txt, frag_regs)) return false;
    if (!require_substrings("13b_memoryless_frag", frag_txt, {
            "Render Target Count: 2",
            "Write Enable: false",
            "Linear RGB Color Render Target 1:",
        })) return false;

    std::printf("[PASS] 13/15 tbdr_memoryless_color_and_depth: RT0+Z32F on-chip tilebuffer only (0 DRAM BO, Write Enable=false) decoded clean\n");
    return true;
}

/* Test 14: Phase 4 Indexed Draws (UINT16 + UINT32) & Multi-Draw Single-FBD Batching */
bool test_indexed_draws_and_multi_draw_single_fbd() {
    auto vs_air = build_vs_color_triangle();
    auto fs_air = build_fs_color_passthrough();
    NmMaliCompileOptions copts{};
    auto vs_comp = nm_mali_compile_air_module(vs_air.mod, vs_air.ep, copts);
    auto fs_comp = nm_mali_compile_air_module(fs_air.mod, fs_air.ep, copts);
    if (vs_comp.status != NM_MALI_OK || fs_comp.status != NM_MALI_OK) return false;

    MmapArena sim;
    if (!sim.init(0x60000000ULL, 4u * 1024u * 1024u)) return false;
    UploadedShader vs_sh, fs_sh;
    if (upload_compiled_shader(&sim.arena, vs_comp, vs_sh) != NM_MALI_CSF_OK ||
        upload_compiled_shader(&sim.arena, fs_comp, fs_sh) != NM_MALI_CSF_OK) return false;

    void *vb0 = nullptr, *vb1 = nullptr, *ib16 = nullptr, *ib32 = nullptr, *rt = nullptr, *heap = nullptr;
    uint64_t vb0_va = 0, vb1_va = 0, ib16_va = 0, ib32_va = 0, rt_va = 0, heap_va = 0;
    if (nm_mali_arena_alloc(&sim.arena, 128u, 64u, &vb0, &vb0_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 128u, 64u, &vb1, &vb1_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 64u, 64u, &ib16, &ib16_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 64u, 64u, &ib32, &ib32_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 256u * 256u * 4u, 4096u, &rt, &rt_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 4096u, 4096u, &heap, &heap_va) != NM_MALI_CSF_OK) return false;

    NmMaliCsfHwProps hw{};
    nm_mali_csf_hw_props_violin_g925(&hw);
    NmMaliCsfBufferBinding vs_bufs[2] = {{0u, vb0_va, 128u}, {1u, vb1_va, 128u}};

    NmMaliCsfDrawCall draws[3] = {};
    /* Draw 0: Non-indexed triangles */
    draws[0].vs = &vs_sh.desc; draws[0].fs = &fs_sh.desc;
    draws[0].vs_bindings.buffers = vs_bufs; draws[0].vs_bindings.buffer_count = 2u;
    draws[0].primitive = NM_MALI_CSF_PRIM_TRIANGLES;
    draws[0].vertex_count = 3u; draws[0].instance_count = 1u;
    draws[0].index_type = NM_MALI_CSF_INDEX_NONE;

    /* Draw 1: UINT16 indexed triangles */
    draws[1].vs = &vs_sh.desc; draws[1].fs = &fs_sh.desc;
    draws[1].vs_bindings.buffers = vs_bufs; draws[1].vs_bindings.buffer_count = 2u;
    draws[1].primitive = NM_MALI_CSF_PRIM_TRIANGLES;
    draws[1].vertex_count = 6u; draws[1].instance_count = 2u;
    draws[1].index_type = NM_MALI_CSF_INDEX_UINT16;
    draws[1].index_buffer_gpu_va = ib16_va;
    draws[1].index_buffer_size_bytes = 64u;
    draws[1].index_offset = 0u;

    /* Draw 2: UINT32 indexed triangles with custom scissor */
    draws[2].vs = &vs_sh.desc; draws[2].fs = &fs_sh.desc;
    draws[2].vs_bindings.buffers = vs_bufs; draws[2].vs_bindings.buffer_count = 2u;
    draws[2].primitive = NM_MALI_CSF_PRIM_TRIANGLES;
    draws[2].vertex_count = 6u; draws[2].instance_count = 1u;
    draws[2].first_vertex = 1u;
    draws[2].index_type = NM_MALI_CSF_INDEX_UINT32;
    draws[2].index_buffer_gpu_va = ib32_va;
    draws[2].index_buffer_size_bytes = 64u;
    draws[2].use_custom_scissor = true;
    draws[2].scissor_x = 16u; draws[2].scissor_y = 16u; draws[2].scissor_w = 128u; draws[2].scissor_h = 128u;

    NmMaliCsfRenderPass rp{};
    rp.tiler_heap_ctx_gpu_va = heap_va;
    rp.first_heap_chunk_gpu_va = 0x61000000ULL;
    rp.color_gpu_va = rt_va;
    rp.width = 256u; rp.height = 256u;
    rp.color_row_stride_bytes = 256u * 4u;
    rp.color_format = NM_MALI_CSF_FMT_BGRA8_SRGB;
    rp.clear_color_enable = true;
    rp.draws = draws;
    rp.draw_count = 3u;
    rp.emit_scoreboard_init = true;

    NmMaliCsfRenderPassOut rp_out{};
    int32_t rc = nm_mali_csf_emit_render_pass_cs(&sim.arena, &hw, &rp, &rp_out);
    if (rc != NM_MALI_CSF_OK || rp_out.emitted_draw_count != 3u) {
        std::fprintf(stderr, "[FAIL] test_multi_draw_indexed: emit rc=%d draws=%u\n", rc, rp_out.emitted_draw_count);
        return false;
    }

    uint32_t vt_regs[128], frag_regs[128];
    std::string vt_txt = decode_cs_v13(sim, 0, nullptr, 0, nullptr,
                                       rp_out.vt_cs_gpu_va, rp_out.vt_cs_bytes,
                                       "14a_multidraw_indexed_vt", vt_regs);
    std::string frag_txt = decode_cs_v13(sim, 0, nullptr, 0, nullptr,
                                         rp_out.frag_cs_gpu_va, rp_out.frag_cs_bytes,
                                         "14b_multidraw_indexed_frag", frag_regs);
    if (!check_clean_decode("14a_multidraw_indexed_vt", vt_txt, vt_regs)) return false;
    if (!check_clean_decode("14b_multidraw_indexed_frag", frag_txt, frag_regs)) return false;

    /* Count RUN_IDVS2 in VT stream == 3 and RUN_FRAGMENT in Frag stream == 1 */
    size_t idvs_cnt = 0, pos = 0;
    while ((pos = vt_txt.find("RUN_IDVS2", pos)) != std::string::npos) { ++idvs_cnt; pos += 9; }
    size_t frag_cnt = 0; pos = 0;
    while ((pos = frag_txt.find("RUN_FRAGMENT", pos)) != std::string::npos) { ++frag_cnt; pos += 12; }
    if (idvs_cnt != 3u || frag_cnt != 1u) {
        std::fprintf(stderr, "[FAIL] test_multi_draw_indexed: expected 3 RUN_IDVS2 & 1 RUN_FRAGMENT, got %zu & %zu\n",
                     idvs_cnt, frag_cnt);
        return false;
    }
    if (!require_substrings("14a_multidraw_indexed_vt", vt_txt, {
            "FINISH_TILING",
        })) return false;

    std::printf("[PASS] 14/15 indexed_and_multi_draw_single_fbd: 3 draws (NonIdx+U16+U32) batched into 1 TILER_CONTEXT + 1 FBD + 1 RUN_FRAGMENT\n");
    return true;
}

/* Test 15: Phase 4 Negative Controls (unaligned U32 index VA, empty index buffer, AFBC non-zero offset, bad tiling) */
bool test_phase4_negative_controls() {
    NmMaliCsfHwProps hw{};
    nm_mali_csf_hw_props_violin_g925(&hw);
    MmapArena sim;
    if (!sim.init(0x62000000ULL, 1024u * 1024u)) return false;

    NmMaliCsfShaderDesc vs_s{}, fs_s{};
    vs_s.stage = NM_MALI_CSF_STAGE_VERTEX; vs_s.code_gpu_va = 0x62000040ULL; vs_s.work_reg_count = 32u;
    fs_s.stage = NM_MALI_CSF_STAGE_FRAGMENT; fs_s.code_gpu_va = 0x62000100ULL; fs_s.work_reg_count = 32u;

    NmMaliCsfRenderPass rp{};
    rp.vs = &vs_s; rp.fs = &fs_s;
    rp.tiler_heap_ctx_gpu_va = 0x62002000ULL;
    rp.first_heap_chunk_gpu_va = 0x63000000ULL;
    rp.color_gpu_va = 0x62020000ULL;
    rp.width = 64u; rp.height = 64u;
    rp.color_row_stride_bytes = 256u;
    rp.color_format = NM_MALI_CSF_FMT_RGBA8_UNORM;
    rp.primitive = NM_MALI_CSF_PRIM_TRIANGLES;
    rp.vertex_count = 3u; rp.instance_count = 1u;

    NmMaliCsfRenderPassOut rp_out{};

    /* 1. Unaligned UINT32 index buffer VA -> ERR_UNALIGNED */
    rp.index_type = NM_MALI_CSF_INDEX_UINT32;
    rp.index_buffer_gpu_va = 0x62030002ULL;
    rp.index_buffer_size_bytes = 64u;
    if (nm_mali_csf_emit_render_pass_cs(&sim.arena, &hw, &rp, &rp_out) != NM_MALI_CSF_ERR_UNALIGNED) {
        std::fprintf(stderr, "[FAIL] p4_neg: unaligned U32 index buffer VA accepted\n");
        return false;
    }

    /* 2. Zero index buffer size with UINT16 -> ERR_INVALID_ARG */
    rp.index_type = NM_MALI_CSF_INDEX_UINT16;
    rp.index_buffer_gpu_va = 0x62030000ULL;
    rp.index_buffer_size_bytes = 0u;
    if (nm_mali_csf_emit_render_pass_cs(&sim.arena, &hw, &rp, &rp_out) != NM_MALI_CSF_ERR_INVALID_ARG) {
        std::fprintf(stderr, "[FAIL] p4_neg: empty index buffer size accepted\n");
        return false;
    }

    /* 3. AFBC texture with non-zero byte_offset -> ERR_UNALIGNED */
    rp.index_type = NM_MALI_CSF_INDEX_NONE;
    NmMaliCsfTextureBinding bad_afbc = make_tex_2d(0u, 0x62040000ULL, 64u, 64u, 0u, NM_MALI_CSF_FMT_RGBA8_UNORM, 64u, NM_MALI_CSF_TILING_AFBC_16X16);
    rp.fs_bindings.textures = &bad_afbc; rp.fs_bindings.texture_count = 1u;
    if (nm_mali_csf_emit_render_pass_cs(&sim.arena, &hw, &rp, &rp_out) != NM_MALI_CSF_ERR_UNALIGNED) {
        std::fprintf(stderr, "[FAIL] p4_neg: AFBC texture with non-zero byte_offset accepted\n");
        return false;
    }

    /* 4. Unsupported tiling enum on query_image_layout -> ERR_UNSUPPORTED */
    NmMaliCsfImageLayoutInfo info{};
    if (nm_mali_csf_query_image_layout(NM_MALI_CSF_FMT_RGBA8_UNORM, 64u, 64u, 99u, &info) != NM_MALI_CSF_ERR_UNSUPPORTED) {
        std::fprintf(stderr, "[FAIL] p4_neg: invalid tiling enum accepted\n");
        return false;
    }

    std::printf("[PASS] 15/15 phase4_negative_controls: 4/4 Phase 4 Contract-7 rejections verified\n");
    return true;
}

/* Test 16: Phase 4b Desktop Compositor Capabilities (Inline Samplers SRT 176..191, Dynamic Viewport,
 * MTLLoadActionLoad, fb_fetch LD_TILE read_mask + load_destination, Desktop Formats A8/RG8/BGR10A2/RGBA16) */
bool test_desktop_inline_sampler_viewport_load_fb_fetch() {
    /* Verify desktop pixel format bpp + layout queries */
    const uint32_t desktop_fmts[] = {
        NM_MALI_CSF_FMT_A8_UNORM, NM_MALI_CSF_FMT_RG8_UNORM, NM_MALI_CSF_FMT_R16_FLOAT,
        NM_MALI_CSF_FMT_RG16_FLOAT, NM_MALI_CSF_FMT_BGR10A2_UNORM, NM_MALI_CSF_FMT_RGB10A2_UNORM,
        NM_MALI_CSF_FMT_RG11B10_FLOAT, NM_MALI_CSF_FMT_RGBA16_UNORM, NM_MALI_CSF_FMT_RGBA32_FLOAT,
    };
    for (uint32_t f : desktop_fmts) {
        NmMaliCsfImageLayoutInfo li{};
        if (nm_mali_csf_format_bpp(f) == 0u ||
            nm_mali_csf_query_image_layout(f, 64u, 64u, NM_MALI_CSF_TILING_LINEAR, &li) != NM_MALI_CSF_OK ||
            li.total_bytes == 0u) {
            std::fprintf(stderr, "[FAIL] test_16: desktop format %u layout query failed\n", f);
            return false;
        }
    }

    auto vs_air = build_vs_tex_triangle();
    auto fs_air = build_fs_tex_fp16_deriv();
    NmMaliCompileOptions copts{};
    auto vs_comp = nm_mali_compile_air_module(vs_air.mod, vs_air.ep, copts);
    auto fs_comp = nm_mali_compile_air_module(fs_air.mod, fs_air.ep, copts);
    if (vs_comp.status != NM_MALI_OK || fs_comp.status != NM_MALI_OK) return false;

    MmapArena sim;
    if (!sim.init(0x64000000ULL, 4u * 1024u * 1024u)) return false;
    UploadedShader vs_sh, fs_sh;
    if (upload_compiled_shader(&sim.arena, vs_comp, vs_sh) != NM_MALI_CSF_OK ||
        upload_compiled_shader(&sim.arena, fs_comp, fs_sh) != NM_MALI_CSF_OK) return false;

    /* Inject inline constexpr sampler at SRT Table 0 slot 176 + fb_fetch_mask + nopersp */
    NmMaliCsfInlineSamplerDesc inline_smp{};
    inline_smp.desc_slot = 176u;
    inline_smp.address_s = 1u; inline_smp.address_t = 1u; inline_smp.address_r = 1u;
    inline_smp.mag_filter = 1u; inline_smp.min_filter = 1u; inline_smp.mip_filter = 0u;
    inline_smp.unnormalized_coords = 0u; inline_smp.compare_func = 8u;
    inline_smp.max_anisotropy = 1u; inline_smp.border_color = 0u;
    fs_sh.desc.inline_samplers = &inline_smp;
    fs_sh.desc.inline_sampler_count = 1u;
    fs_sh.desc.fs_fb_fetch_mask = 0x1u;
    fs_sh.desc.fs_noperspective_varyings = 0x3u;

    void *vb0 = nullptr, *vb1 = nullptr, *tex = nullptr, *rt = nullptr, *heap = nullptr;
    uint64_t vb0_va = 0, vb1_va = 0, tex_va = 0, rt_va = 0, heap_va = 0;
    if (nm_mali_arena_alloc(&sim.arena, 64u, 64u, &vb0, &vb0_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 64u, 64u, &vb1, &vb1_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 64u * 64u, 4096u, &tex, &tex_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 256u * 256u * 4u, 4096u, &rt, &rt_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 4096u, 4096u, &heap, &heap_va) != NM_MALI_CSF_OK) return false;

    NmMaliCsfHwProps hw{};
    nm_mali_csf_hw_props_violin_g925(&hw);
    NmMaliCsfBufferBinding vs_bufs[2] = {{0u, vb0_va, 64u}, {1u, vb1_va, 64u}};
    NmMaliCsfTextureBinding fs_tex = make_tex_2d(0u, tex_va, 64u, 64u, 64u, NM_MALI_CSF_FMT_A8_UNORM);

    NmMaliCsfRenderPass rp{};
    rp.vs = &vs_sh.desc; rp.fs = &fs_sh.desc;
    rp.vs_bindings.buffers = vs_bufs; rp.vs_bindings.buffer_count = 2u;
    rp.fs_bindings.textures = &fs_tex; rp.fs_bindings.texture_count = 1u;
    rp.tiler_heap_ctx_gpu_va = heap_va;
    rp.first_heap_chunk_gpu_va = 0x65000000ULL;
    rp.color_gpu_va = rt_va;
    rp.width = 256u; rp.height = 256u;
    rp.color_row_stride_bytes = 256u * 4u;
    rp.color_format = NM_MALI_CSF_FMT_BGR10A2_UNORM;
    rp.clear_color_enable = false;
    rp.color0_load_existing = true; /* MTLLoadActionLoad */
    rp.use_custom_viewport = true;
    rp.vp_origin_x = 16.0f; rp.vp_origin_y = 32.0f;
    rp.vp_width = 128.0f; rp.vp_height = 96.0f;
    rp.vp_znear = 0.0f; rp.vp_zfar = 1.0f;
    rp.has_blend_const = true;
    rp.blend_const_rgba[0] = 0.25f; rp.blend_const_rgba[1] = 0.5f;
    rp.blend_const_rgba[2] = 0.75f; rp.blend_const_rgba[3] = 0.5f;
    rp.primitive = NM_MALI_CSF_PRIM_TRIANGLES;
    rp.vertex_count = 3u; rp.instance_count = 1u;
    rp.emit_scoreboard_init = true;

    NmMaliCsfRenderPassOut rp_out{};
    int32_t rc = nm_mali_csf_emit_render_pass_cs(&sim.arena, &hw, &rp, &rp_out);
    if (rc != NM_MALI_CSF_OK) {
        std::fprintf(stderr, "[FAIL] test_16: emit rc=%d\n", rc);
        return false;
    }

    uint32_t vt_regs[128], frag_regs[128];
    std::string vt_txt = decode_cs_v13(sim, 0, nullptr, 0, nullptr,
                                       rp_out.vt_cs_gpu_va, rp_out.vt_cs_bytes,
                                       "16a_desktop_inline_vp_fbfetch_vt", vt_regs);
    std::string frag_txt = decode_cs_v13(sim, 0, nullptr, 0, nullptr,
                                         rp_out.frag_cs_gpu_va, rp_out.frag_cs_bytes,
                                         "16b_desktop_inline_vp_fbfetch_frag", frag_regs);
    if (!check_clean_decode("16a_desktop_inline_vp_fbfetch_vt", vt_txt, vt_regs)) return false;
    if (!check_clean_decode("16b_desktop_inline_vp_fbfetch_frag", frag_txt, frag_regs)) return false;
    if (!require_substrings("16a_desktop_inline_vp_fbfetch_vt", vt_txt, {
            "Type: Sampler",
            "Load Destination: true",
            "Min X: 16",
            "Min Y: 32",
            "Max X: 143",
            "Max Y: 127",
        })) return false;

    std::printf("[PASS] 16/20 desktop_inline_sampler_vp_load_fbfetch: 9 desktop formats + SRT[176] inline sampler + dynamic viewport [16,32..143,127] + MTLLoadActionLoad + fb_fetch LD_TILE decoded clean\n");
    return true;
}

/* Test 17: Phase 5 Unified Single-Subqueue Chained Batch (Compute -> RP1[4 draws dedup] -> RP2[AFBC+MemZ+HSR] -> Compute) */
bool test_phase5_unified_chained_batch() {
    auto cs_air = build_cs_ssbo_add();
    auto vs_air = build_vs_tex_triangle();
    auto fs_air = build_fs_tex_fp16_deriv();
    NmMaliCompileOptions copts{};
    auto cs_comp = nm_mali_compile_air_module(cs_air.mod, cs_air.ep, copts);
    auto vs_comp = nm_mali_compile_air_module(vs_air.mod, vs_air.ep, copts);
    auto fs_comp = nm_mali_compile_air_module(fs_air.mod, fs_air.ep, copts);
    if (cs_comp.status != NM_MALI_OK || vs_comp.status != NM_MALI_OK || fs_comp.status != NM_MALI_OK) return false;

    MmapArena sim;
    if (!sim.init(0x66000000ULL, 4u * 1024u * 1024u)) return false;

    UploadedShader cs_sh, vs_sh, fs_sh;
    if (upload_compiled_shader(&sim.arena, cs_comp, cs_sh) != NM_MALI_CSF_OK ||
        upload_compiled_shader(&sim.arena, vs_comp, vs_sh) != NM_MALI_CSF_OK ||
        upload_compiled_shader(&sim.arena, fs_comp, fs_sh) != NM_MALI_CSF_OK) return false;

    void *b0 = nullptr, *b1 = nullptr, *tex = nullptr, *rt1 = nullptr, *rt2 = nullptr;
    void *heap = nullptr, *geom = nullptr;
    uint64_t b0_va = 0, b1_va = 0, tex_va = 0, rt1_va = 0, rt2_va = 0;
    uint64_t heap_va = 0, geom_va = 0, spos_va = 0;
    NmMaliCsfImageLayoutInfo afbc_lay{};
    if (nm_mali_csf_query_image_layout(NM_MALI_CSF_FMT_BGRA8_SRGB, 256u, 256u,
                                       NM_MALI_CSF_TILING_AFBC_16X16, &afbc_lay) != NM_MALI_CSF_OK) return false;
    if (nm_mali_arena_alloc(&sim.arena, 1024u, 64u, &b0, &b0_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 1024u, 64u, &b1, &b1_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 64u * 64u * 4u, 64u, &tex, &tex_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 256u * 256u * 4u, 4096u, &rt1, &rt1_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, afbc_lay.total_bytes, 4096u, &rt2, &rt2_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 4096u, 4096u, &heap, &heap_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 64u * 1024u, 4096u, &geom, &geom_va) != NM_MALI_CSF_OK ||
        nm_mali_csf_emit_sample_positions(&sim.arena, &spos_va) != NM_MALI_CSF_OK) return false;

    NmMaliCsfHwProps hw{};
    nm_mali_csf_hw_props_violin_g925(&hw);

    NmMaliCsfBufferBinding cs_bufs[2] = {{0u, b0_va, 1024u}, {1u, b1_va, 1024u}};
    NmMaliCsfComputeDispatch disp0{};
    disp0.shader = &cs_sh.desc;
    disp0.bindings.buffers = cs_bufs;
    disp0.bindings.buffer_count = 2u;
    disp0.grid_x = 4u; disp0.grid_y = 1u; disp0.grid_z = 1u;

    NmMaliCsfTextureBinding fs_tex = make_tex_2d(0u, tex_va, 64u, 64u, 256u, NM_MALI_CSF_FMT_RGBA8_UNORM);
    NmMaliCsfSamplerBinding fs_smp{};
    fs_smp.sampler_index = 0u; fs_smp.linear_filter = true; fs_smp.clamp_to_edge = true; fs_smp.normalized_coords = true;

    NmMaliCsfDrawCall rp1_draws[4];
    for (int i = 0; i < 4; ++i) {
        std::memset(&rp1_draws[i], 0, sizeof(rp1_draws[i]));
        rp1_draws[i].vs = &vs_sh.desc;
        rp1_draws[i].fs = &fs_sh.desc;
        rp1_draws[i].vs_bindings.buffers = cs_bufs;
        rp1_draws[i].vs_bindings.buffer_count = 2u;
        rp1_draws[i].fs_bindings.textures = &fs_tex;
        rp1_draws[i].fs_bindings.texture_count = 1u;
        rp1_draws[i].fs_bindings.samplers = &fs_smp;
        rp1_draws[i].fs_bindings.sampler_count = 1u;
        rp1_draws[i].primitive = NM_MALI_CSF_PRIM_TRIANGLES;
        rp1_draws[i].vertex_count = 3u;
        rp1_draws[i].instance_count = 1u;
        rp1_draws[i].first_vertex = static_cast<uint32_t>(i * 3);
    }

    NmMaliCsfRenderPass rp1{};
    rp1.tiler_heap_ctx_gpu_va = heap_va;
    rp1.first_heap_chunk_gpu_va = 0x68000000ULL;
    rp1.geom_buf_gpu_va = geom_va;
    rp1.sample_positions_gpu_va = spos_va;
    rp1.color_gpu_va = rt1_va;
    rp1.width = 256u; rp1.height = 256u;
    rp1.color_row_stride_bytes = 256u * 4u;
    rp1.color_format = NM_MALI_CSF_FMT_BGRA8_SRGB;
    rp1.clear_color_enable = true;
    rp1.clear_rgba[3] = 1.0f;
    rp1.draws = rp1_draws;
    rp1.draw_count = 4u;

    NmMaliCsfTextureBinding rp1_as_tex = make_tex_2d(0u, rt1_va, 256u, 256u, 256u * 4u, NM_MALI_CSF_FMT_BGRA8_SRGB);
    NmMaliCsfRenderPass rp2{};
    rp2.vs = &vs_sh.desc;
    rp2.fs = &fs_sh.desc;
    rp2.vs_bindings.buffers = cs_bufs;
    rp2.vs_bindings.buffer_count = 2u;
    rp2.fs_bindings.textures = &rp1_as_tex;
    rp2.fs_bindings.texture_count = 1u;
    rp2.fs_bindings.samplers = &fs_smp;
    rp2.fs_bindings.sampler_count = 1u;
    rp2.tiler_heap_ctx_gpu_va = heap_va;
    rp2.first_heap_chunk_gpu_va = 0x68000000ULL;
    rp2.geom_buf_gpu_va = geom_va;
    rp2.sample_positions_gpu_va = spos_va;
    rp2.color_gpu_va = rt2_va;
    rp2.width = 256u; rp2.height = 256u;
    rp2.color_format = NM_MALI_CSF_FMT_BGRA8_SRGB;
    rp2.color0_tiling = NM_MALI_CSF_TILING_AFBC_16X16;
    rp2.clear_color_enable = true;
    rp2.clear_rgba[3] = 1.0f;
    rp2.zs.enabled = true;
    rp2.zs.depth_memoryless = true;
    rp2.zs.clear_depth_enable = true;
    rp2.zs.clear_depth = 1.0f;
    rp2.ds_state.depth_test_enable = true;
    rp2.ds_state.depth_write_enable = true;
    rp2.ds_state.depth_compare = NM_MALI_CSF_CMP_LESS;
    rp2.enable_hsr_prepass = true;
    rp2.primitive = NM_MALI_CSF_PRIM_TRIANGLES;
    rp2.vertex_count = 3u; rp2.instance_count = 1u;

    NmMaliCsfBatchOp ops[4];
    std::memset(ops, 0, sizeof(ops));
    ops[0].kind = NM_MALI_CSF_BATCH_COMPUTE;     ops[0].u.compute = &disp0;
    ops[1].kind = NM_MALI_CSF_BATCH_RENDER_PASS; ops[1].u.render_pass = &rp1;
    ops[2].kind = NM_MALI_CSF_BATCH_RENDER_PASS; ops[2].u.render_pass = &rp2;
    ops[3].kind = NM_MALI_CSF_BATCH_COMPUTE;     ops[3].u.compute = &disp0;

    NmMaliCsfBatchParams bp{};
    bp.ops = ops;
    bp.op_count = 4u;
    bp.tiler_heap_ctx_gpu_va = heap_va;
    bp.emit_scoreboard_init = true;

    NmMaliCsfBatchOut bout{};
    int32_t rc = nm_mali_csf_emit_batch_cs(&sim.arena, &hw, &bp, &bout);
    if (rc != NM_MALI_CSF_OK) {
        std::fprintf(stderr, "[FAIL] test_17: emit_batch_cs rc=%d\n", rc);
        return false;
    }
    if (bout.compute_op_count != 2u || bout.render_pass_count != 2u ||
        bout.total_draw_count != 5u || bout.intra_flush_count != 3u ||
        bout.hsr_pass_count != 1u || bout.dedup_desc_hits < 18u) {
        std::fprintf(stderr, "[FAIL] test_17: unexpected batch stats c=%u r=%u d=%u fl=%u hsr=%u dedup=%u\n",
                     bout.compute_op_count, bout.render_pass_count, bout.total_draw_count,
                     bout.intra_flush_count, bout.hsr_pass_count, bout.dedup_desc_hits);
        return false;
    }

    uint32_t regs[128];
    std::string txt = decode_cs_v13(sim, 0, nullptr, 0, nullptr,
                                    bout.cs_gpu_va, bout.cs_bytes,
                                    "17_phase5_unified_chained_batch", regs);
    if (!check_clean_decode("17_phase5_unified_chained_batch", txt, regs)) return false;
    if (!require_substrings("17_phase5_unified_chained_batch", txt, {
            "REQ_RESOURCE.compute",
            "REQ_RESOURCE.tiler.idvs",
            "REQ_RESOURCE.fragment",
            "HEAP_SET",
            "RUN_COMPUTE.x_axis",
            "FLUSH_CACHE2.clean_invalidate_l2.clean_invalidate_lsc.invalidate_other",
            "HEAP_OPERATION.vt_start",
            "RUN_IDVS2.early",
            "FINISH_TILING",
            "HEAP_OPERATION.vt_end",
            "RUN_FRAGMENT.tile_order=zorder",
            "FINISH_FRAGMENT.frag_end",
            "AFBC RGB Color Render Target 0:",
            "HSR Prepass Enable: true",
        })) return false;

    std::printf("[PASS] 17/20 phase5_unified_chained_batch: 4 ops (2 Compute + 2 RenderPass, 5 draws) -> 1 unified CS (%uB, 3 FLUSH_CACHE2, dedup=%u) decoded clean\n",
                bout.cs_bytes, bout.dedup_desc_hits);
    return true;
}

/* Test 18: Phase 5 Persistent geom_buf + sample_positions Arena Savings */
bool test_phase5_persistent_geom_and_sample_pos_savings() {
    auto vs_air = build_vs_color_triangle();
    auto fs_air = build_fs_color_passthrough();
    NmMaliCompileOptions copts{};
    auto vs_comp = nm_mali_compile_air_module(vs_air.mod, vs_air.ep, copts);
    auto fs_comp = nm_mali_compile_air_module(fs_air.mod, fs_air.ep, copts);
    if (vs_comp.status != NM_MALI_OK || fs_comp.status != NM_MALI_OK) return false;

    NmMaliCsfHwProps hw{};
    nm_mali_csf_hw_props_violin_g925(&hw);

    auto measure = [&](bool use_persistent, uint64_t &used_bytes) -> bool {
        MmapArena sim;
        if (!sim.init(0x69000000ULL, 4u * 1024u * 1024u)) return false;
        UploadedShader vs_sh, fs_sh;
        if (upload_compiled_shader(&sim.arena, vs_comp, vs_sh) != NM_MALI_CSF_OK ||
            upload_compiled_shader(&sim.arena, fs_comp, fs_sh) != NM_MALI_CSF_OK) return false;

        void *vb0 = nullptr, *vb1 = nullptr, *rt = nullptr, *heap = nullptr, *geom = nullptr;
        uint64_t vb0_va = 0, vb1_va = 0, rt_va = 0, heap_va = 0, geom_va = 0, spos_va = 0;
        if (nm_mali_arena_alloc(&sim.arena, 64u, 64u, &vb0, &vb0_va) != NM_MALI_CSF_OK ||
            nm_mali_arena_alloc(&sim.arena, 64u, 64u, &vb1, &vb1_va) != NM_MALI_CSF_OK ||
            nm_mali_arena_alloc(&sim.arena, 128u * 128u * 4u, 4096u, &rt, &rt_va) != NM_MALI_CSF_OK ||
            nm_mali_arena_alloc(&sim.arena, 4096u, 4096u, &heap, &heap_va) != NM_MALI_CSF_OK ||
            nm_mali_arena_alloc(&sim.arena, 64u * 1024u, 4096u, &geom, &geom_va) != NM_MALI_CSF_OK ||
            nm_mali_csf_emit_sample_positions(&sim.arena, &spos_va) != NM_MALI_CSF_OK) return false;

        const uint64_t start_off = sim.arena.used;
        NmMaliCsfBufferBinding vs_bufs[2] = {{0u, vb0_va, 64u}, {1u, vb1_va, 64u}};
        NmMaliCsfRenderPass rps[4];
        NmMaliCsfBatchOp ops[4] = {};
        for (int i = 0; i < 4; ++i) {
            std::memset(&rps[i], 0, sizeof(rps[i]));
            rps[i].vs = &vs_sh.desc; rps[i].fs = &fs_sh.desc;
            rps[i].vs_bindings.buffers = vs_bufs; rps[i].vs_bindings.buffer_count = 2u;
            rps[i].tiler_heap_ctx_gpu_va = heap_va;
            rps[i].first_heap_chunk_gpu_va = 0x6B000000ULL;
            if (use_persistent) {
                rps[i].geom_buf_gpu_va = geom_va;
                rps[i].sample_positions_gpu_va = spos_va;
            }
            rps[i].color_gpu_va = rt_va;
            rps[i].width = 128u; rps[i].height = 128u;
            rps[i].color_row_stride_bytes = 128u * 4u;
            rps[i].color_format = NM_MALI_CSF_FMT_RGBA8_UNORM;
            rps[i].clear_color_enable = true;
            rps[i].primitive = NM_MALI_CSF_PRIM_TRIANGLES;
            rps[i].vertex_count = 3u; rps[i].instance_count = 1u;
            ops[i].kind = NM_MALI_CSF_BATCH_RENDER_PASS;
            ops[i].u.render_pass = &rps[i];
        }
        NmMaliCsfBatchParams bp{ops, 4u, heap_va, true};
        NmMaliCsfBatchOut bout{};
        if (nm_mali_csf_emit_batch_cs(&sim.arena, &hw, &bp, &bout) != NM_MALI_CSF_OK) return false;
        used_bytes = sim.arena.used - start_off;

        uint32_t regs[128];
        std::string txt = decode_cs_v13(sim, 0, nullptr, 0, nullptr, bout.cs_gpu_va, bout.cs_bytes,
                                        use_persistent ? "18b_phase5_persist_geom" : "18a_phase5_alloc_geom", regs);
        return check_clean_decode(use_persistent ? "18b_phase5_persist_geom" : "18a_phase5_alloc_geom", txt, regs);
    };

    uint64_t bytes_alloc = 0u, bytes_persist = 0u;
    if (!measure(false, bytes_alloc) || !measure(true, bytes_persist)) return false;
    if (bytes_alloc <= bytes_persist || (bytes_alloc - bytes_persist) < 4u * 64u * 1024u) {
        std::fprintf(stderr, "[FAIL] test_18: expected >= 256 KiB arena saving (alloc=%llu, persist=%llu)\n",
                     static_cast<unsigned long long>(bytes_alloc), static_cast<unsigned long long>(bytes_persist));
        return false;
    }

    std::printf("[PASS] 18/20 phase5_persistent_geom_sample_pos: 4 RPs arena %lluB -> %lluB (saved %llu KiB WC memset/pass)\n",
                static_cast<unsigned long long>(bytes_alloc),
                static_cast<unsigned long long>(bytes_persist),
                static_cast<unsigned long long>((bytes_alloc - bytes_persist) / 1024u));
    return true;
}

/* Test 19: Phase 5 Multi-Draw Descriptor Dedup Across Dynamic State Transitions */
bool test_phase5_multidraw_dedup_state_changes() {
    auto vs_air = build_vs_color_triangle();
    auto fs_air = build_fs_color_passthrough();
    NmMaliCompileOptions copts{};
    auto vs_comp = nm_mali_compile_air_module(vs_air.mod, vs_air.ep, copts);
    auto fs_comp = nm_mali_compile_air_module(fs_air.mod, fs_air.ep, copts);
    if (vs_comp.status != NM_MALI_OK || fs_comp.status != NM_MALI_OK) return false;

    MmapArena sim;
    if (!sim.init(0x6C000000ULL, 4u * 1024u * 1024u)) return false;
    UploadedShader vs_sh, fs_sh;
    if (upload_compiled_shader(&sim.arena, vs_comp, vs_sh) != NM_MALI_CSF_OK ||
        upload_compiled_shader(&sim.arena, fs_comp, fs_sh) != NM_MALI_CSF_OK) return false;

    void *vb0 = nullptr, *vb1 = nullptr, *rt = nullptr, *zbuf = nullptr, *heap = nullptr;
    uint64_t vb0_va = 0, vb1_va = 0, rt_va = 0, z_va = 0, heap_va = 0;
    if (nm_mali_arena_alloc(&sim.arena, 64u, 64u, &vb0, &vb0_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 64u, 64u, &vb1, &vb1_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 128u * 128u * 4u, 4096u, &rt, &rt_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 128u * 128u * 4u, 4096u, &zbuf, &z_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 4096u, 4096u, &heap, &heap_va) != NM_MALI_CSF_OK) return false;

    NmMaliCsfHwProps hw{};
    nm_mali_csf_hw_props_violin_g925(&hw);
    NmMaliCsfBufferBinding vs_bufs[2] = {{0u, vb0_va, 64u}, {1u, vb1_va, 64u}};

    NmMaliCsfDrawCall draws[6];
    for (int i = 0; i < 6; ++i) {
        std::memset(&draws[i], 0, sizeof(draws[i]));
        draws[i].vs = &vs_sh.desc;
        draws[i].fs = &fs_sh.desc;
        draws[i].vs_bindings.buffers = vs_bufs;
        draws[i].vs_bindings.buffer_count = 2u;
        draws[i].primitive = NM_MALI_CSF_PRIM_TRIANGLES;
        draws[i].vertex_count = 3u;
        draws[i].instance_count = 1u;
        draws[i].has_ds_state = true;
        draws[i].ds_state.depth_test_enable = (i >= 4);
        draws[i].ds_state.depth_write_enable = (i >= 4);
        draws[i].ds_state.depth_compare = NM_MALI_CSF_CMP_LESS;
        if (i == 3) {
            draws[i].use_custom_scissor = true;
            draws[i].scissor_x = 8u; draws[i].scissor_y = 8u;
            draws[i].scissor_w = 64u; draws[i].scissor_h = 64u;
            draws[i].has_blend_const = true;
            draws[i].blend_const_rgba[0] = 0.5f;
            draws[i].blend_const_rgba[3] = 0.5f;
        }
    }

    NmMaliCsfRenderPass rp{};
    rp.tiler_heap_ctx_gpu_va = heap_va;
    rp.first_heap_chunk_gpu_va = 0x6E000000ULL;
    rp.color_gpu_va = rt_va;
    rp.width = 128u; rp.height = 128u;
    rp.color_row_stride_bytes = 128u * 4u;
    rp.color_format = NM_MALI_CSF_FMT_RGBA8_UNORM;
    rp.clear_color_enable = true;
    rp.zs.enabled = true;
    rp.zs.depth_gpu_va = z_va;
    rp.zs.depth_row_stride_bytes = 128u * 4u;
    rp.zs.clear_depth_enable = true;
    rp.zs.clear_depth = 1.0f;
    rp.zs.store_depth = true;
    rp.draws = draws;
    rp.draw_count = 6u;
    rp.emit_scoreboard_init = true;

    NmMaliCsfRenderPassOut rp_out{};
    if (nm_mali_csf_emit_render_pass_cs(&sim.arena, &hw, &rp, &rp_out) != NM_MALI_CSF_OK) return false;
    /* Expected dedup hits across 5 follow-up draws (each has 6 cached slots: vs_spd, fs_spd, vs_tsd, fs_tsd, zsd, blend):
     * draw1: 6, draw2: 6, draw3 (blend_const changed): 5, draw4 (ds + blend_const changed): 4, draw5 (matches draw4): 6 -> total 27! */
    if (rp_out.dedup_desc_hits != 27u) {
        std::fprintf(stderr, "[FAIL] test_19: expected 27 dedup hits, got %u\n", rp_out.dedup_desc_hits);
        return false;
    }

    uint32_t regs[128];
    std::string vt_txt = decode_cs_v13(sim, 0, nullptr, 0, nullptr,
                                       rp_out.vt_cs_gpu_va, rp_out.vt_cs_bytes,
                                       "19_phase5_dedup_state_changes_vt", regs);
    if (!check_clean_decode("19_phase5_dedup_state_changes_vt", vt_txt, regs)) return false;

    std::printf("[PASS] 19/20 phase5_multidraw_dedup_state_changes: 6 mixed-state draws achieved exact 27/30 descriptor dedup hits, pandecoded clean\n");
    return true;
}

/* Test 20: Phase 5 Batch Negative Controls (Contract-7) */
bool test_phase5_batch_negative_controls() {
    NmMaliCsfHwProps hw{};
    nm_mali_csf_hw_props_violin_g925(&hw);
    uint8_t tiny[4096];
    NmMaliGpuArena arena{};
    if (nm_mali_arena_init(&arena, tiny, 0x70000000ULL, sizeof(tiny)) != NM_MALI_CSF_OK) return false;

    NmMaliCsfBatchParams bp{};
    NmMaliCsfBatchOut bout{};
    if (nm_mali_csf_emit_batch_cs(&arena, &hw, &bp, &bout) != NM_MALI_CSF_ERR_INVALID_ARG) return false;

    NmMaliCsfBatchOp bad_op{};
    bad_op.kind = static_cast<NmMaliCsfBatchOpKind>(99);
    bp.ops = &bad_op;
    bp.op_count = 1u;
    if (nm_mali_csf_emit_batch_cs(&arena, &hw, &bp, &bout) != NM_MALI_CSF_ERR_INVALID_ARG) return false;

    NmMaliCsfRenderPass rp_noheap{};
    rp_noheap.width = 64u; rp_noheap.height = 64u;
    NmMaliCsfBatchOp rp_op{};
    rp_op.kind = NM_MALI_CSF_BATCH_RENDER_PASS;
    rp_op.u.render_pass = &rp_noheap;
    bp.ops = &rp_op;
    bp.op_count = 1u;
    bp.tiler_heap_ctx_gpu_va = 0u;
    if (nm_mali_csf_emit_batch_cs(&arena, &hw, &bp, &bout) != NM_MALI_CSF_ERR_INVALID_ARG) return false;

    /* Missing compute shader pointer */
    NmMaliCsfBatchOp cs_null{};
    cs_null.kind = NM_MALI_CSF_BATCH_COMPUTE;
    cs_null.u.compute = nullptr;
    bp.ops = &cs_null;
    if (nm_mali_csf_emit_batch_cs(&arena, &hw, &bp, &bout) != NM_MALI_CSF_ERR_INVALID_ARG) return false;

    std::printf("[PASS] 20/26 phase5_batch_negative_controls: 4/4 Contract-7 rejections verified\n");
    return true;
}

/* Test 21: Phase 6 Compressed & HDR 3D Formats (ASTC, ETC2/EAC, BC1-7, RGB9E5, SNORM/UINT/SINT) */
bool test_phase6_compressed_and_hdr_formats() {
    const uint32_t comp_fmts[] = {
        NM_MALI_CSF_FMT_ASTC_4X4_LDR, NM_MALI_CSF_FMT_ASTC_4X4_SRGB,
        NM_MALI_CSF_FMT_ASTC_6X6_LDR, NM_MALI_CSF_FMT_ASTC_8X8_SRGB,
        NM_MALI_CSF_FMT_ASTC_12X12_LDR,
        NM_MALI_CSF_FMT_EAC_R11_UNORM, NM_MALI_CSF_FMT_EAC_RG11_SNORM,
        NM_MALI_CSF_FMT_ETC2_RGB8, NM_MALI_CSF_FMT_ETC2_RGB8_SRGB,
        NM_MALI_CSF_FMT_ETC2_RGB8A1, NM_MALI_CSF_FMT_EAC_RGBA8_SRGB,
        NM_MALI_CSF_FMT_BC1_RGBA, NM_MALI_CSF_FMT_BC3_RGBA_SRGB,
        NM_MALI_CSF_FMT_BC5_RG_UNORM, NM_MALI_CSF_FMT_BC7_RGBA_SRGB,
    };
    for (uint32_t f : comp_fmts) {
        uint32_t bw = 0, bh = 0, bb = 0;
        NmMaliCsfImageLayoutEx ex{};
        if (!nm_mali_csf_format_is_compressed(f) ||
            !nm_mali_csf_format_block_info(f, &bw, &bh, &bb) || bw < 4u || bh < 4u || bb < 8u ||
            nm_mali_csf_query_image_layout_ex(f, NM_MALI_CSF_TEX_2D, 128u, 128u, 1u, 4u, 1u, 1u,
                                              NM_MALI_CSF_TILING_LINEAR, &ex) != NM_MALI_CSF_OK ||
            ex.total_bytes == 0u || ex.mip_levels != 4u) {
            std::fprintf(stderr, "[FAIL] test_21: compressed format %u query failed\n", f);
            return false;
        }
    }

    const uint32_t hdr_int_fmts[] = {
        NM_MALI_CSF_FMT_RGB9E5_FLOAT, NM_MALI_CSF_FMT_R16_SNORM,
        NM_MALI_CSF_FMT_RG16_SNORM, NM_MALI_CSF_FMT_RG16_UINT, NM_MALI_CSF_FMT_RG16_SINT,
        NM_MALI_CSF_FMT_RG32_UINT, NM_MALI_CSF_FMT_RG32_SINT,
        NM_MALI_CSF_FMT_RGBA16_SNORM, NM_MALI_CSF_FMT_RGBA16_UINT, NM_MALI_CSF_FMT_RGBA16_SINT,
        NM_MALI_CSF_FMT_RGBA32_SINT, NM_MALI_CSF_FMT_X32_STENCIL8,
    };
    for (uint32_t f : hdr_int_fmts) {
        NmMaliCsfImageLayoutEx ex{};
        if (nm_mali_csf_format_is_compressed(f) || nm_mali_csf_format_bpp(f) == 0u ||
            nm_mali_csf_query_image_layout_ex(f, NM_MALI_CSF_TEX_2D, 64u, 64u, 1u, 1u, 1u, 1u,
                                              NM_MALI_CSF_TILING_LINEAR, &ex) != NM_MALI_CSF_OK ||
            ex.total_bytes == 0u) {
            std::fprintf(stderr, "[FAIL] test_21: hdr/int format %u query failed\n", f);
            return false;
        }
    }

    /* Emit 4 sampled textures (ASTC 4x4 LDR, ETC2 RGB8 sRGB, BC7 sRGB, RGB9E5) in one RP and pandecode! */
    auto vs_air = build_vs_tex_triangle();
    auto fs_air = build_fs_tex_fp16_deriv();
    NmMaliCompileOptions copts{};
    auto vs_comp = nm_mali_compile_air_module(vs_air.mod, vs_air.ep, copts);
    auto fs_comp = nm_mali_compile_air_module(fs_air.mod, fs_air.ep, copts);
    if (vs_comp.status != NM_MALI_OK || fs_comp.status != NM_MALI_OK) return false;

    MmapArena sim;
    if (!sim.init(0x71000000ULL, 4u * 1024u * 1024u)) return false;
    UploadedShader vs_sh, fs_sh;
    if (upload_compiled_shader(&sim.arena, vs_comp, vs_sh) != NM_MALI_CSF_OK ||
        upload_compiled_shader(&sim.arena, fs_comp, fs_sh) != NM_MALI_CSF_OK) return false;

    void *vb0 = nullptr, *vb1 = nullptr, *t_astc = nullptr, *t_etc2 = nullptr, *t_bc7 = nullptr, *t_hdr = nullptr, *rt = nullptr, *heap = nullptr;
    uint64_t vb0_va = 0, vb1_va = 0, astc_va = 0, etc2_va = 0, bc7_va = 0, hdr_va = 0, rt_va = 0, heap_va = 0;
    NmMaliCsfImageLayoutEx l_astc{}, l_etc2{}, l_bc7{}, l_hdr{};
    if (nm_mali_csf_query_image_layout_ex(NM_MALI_CSF_FMT_ASTC_4X4_LDR, NM_MALI_CSF_TEX_2D, 128u, 128u, 1u, 3u, 1u, 1u, NM_MALI_CSF_TILING_LINEAR, &l_astc) != NM_MALI_CSF_OK ||
        nm_mali_csf_query_image_layout_ex(NM_MALI_CSF_FMT_ETC2_RGB8_SRGB, NM_MALI_CSF_TEX_2D, 64u, 64u, 1u, 1u, 1u, 1u, NM_MALI_CSF_TILING_LINEAR, &l_etc2) != NM_MALI_CSF_OK ||
        nm_mali_csf_query_image_layout_ex(NM_MALI_CSF_FMT_BC7_RGBA_SRGB, NM_MALI_CSF_TEX_2D, 64u, 64u, 1u, 1u, 1u, 1u, NM_MALI_CSF_TILING_LINEAR, &l_bc7) != NM_MALI_CSF_OK ||
        nm_mali_csf_query_image_layout_ex(NM_MALI_CSF_FMT_RGB9E5_FLOAT, NM_MALI_CSF_TEX_2D, 64u, 64u, 1u, 1u, 1u, 1u, NM_MALI_CSF_TILING_LINEAR, &l_hdr) != NM_MALI_CSF_OK) return false;
    if (nm_mali_arena_alloc(&sim.arena, 64u, 64u, &vb0, &vb0_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 64u, 64u, &vb1, &vb1_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, l_astc.total_bytes, 4096u, &t_astc, &astc_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, l_etc2.total_bytes, 4096u, &t_etc2, &etc2_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, l_bc7.total_bytes, 4096u, &t_bc7, &bc7_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, l_hdr.total_bytes, 4096u, &t_hdr, &hdr_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 128u * 128u * 8u, 4096u, &rt, &rt_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 4096u, 4096u, &heap, &heap_va) != NM_MALI_CSF_OK) return false;

    NmMaliCsfTextureBinding texs[4] = {};
    texs[0] = make_tex_2d(0u, astc_va, 128u, 128u, 0u, NM_MALI_CSF_FMT_ASTC_4X4_LDR);
    texs[0].mipmap_levels = 3u;
    texs[1] = make_tex_2d(1u, etc2_va, 64u, 64u, 0u, NM_MALI_CSF_FMT_ETC2_RGB8_SRGB);
    texs[2] = make_tex_2d(2u, bc7_va, 64u, 64u, 0u, NM_MALI_CSF_FMT_BC7_RGBA_SRGB);
    texs[3] = make_tex_2d(3u, hdr_va, 64u, 64u, 0u, NM_MALI_CSF_FMT_RGB9E5_FLOAT);
    NmMaliCsfSamplerBinding smp{};
    smp.sampler_index = 0u; smp.linear_filter = true; smp.clamp_to_edge = true; smp.normalized_coords = true;

    NmMaliCsfHwProps hw{};
    nm_mali_csf_hw_props_violin_g925(&hw);
    NmMaliCsfBufferBinding vs_bufs[2] = {{0u, vb0_va, 64u}, {1u, vb1_va, 64u}};
    NmMaliCsfRenderPass rp{};
    rp.vs = &vs_sh.desc; rp.fs = &fs_sh.desc;
    rp.vs_bindings.buffers = vs_bufs; rp.vs_bindings.buffer_count = 2u;
    rp.fs_bindings.textures = texs; rp.fs_bindings.texture_count = 4u;
    rp.fs_bindings.samplers = &smp; rp.fs_bindings.sampler_count = 1u;
    rp.tiler_heap_ctx_gpu_va = heap_va;
    rp.first_heap_chunk_gpu_va = 0x72000000ULL;
    rp.color_gpu_va = rt_va;
    rp.width = 128u; rp.height = 128u;
    rp.color_row_stride_bytes = 128u * 8u;
    rp.color_format = NM_MALI_CSF_FMT_RGBA16_SNORM;
    rp.clear_color_enable = true;
    rp.primitive = NM_MALI_CSF_PRIM_TRIANGLES;
    rp.vertex_count = 3u; rp.instance_count = 1u;
    rp.emit_scoreboard_init = true;

    NmMaliCsfRenderPassOut rp_out{};
    int32_t rc = nm_mali_csf_emit_render_pass_cs(&sim.arena, &hw, &rp, &rp_out);
    if (rc != NM_MALI_CSF_OK) {
        std::fprintf(stderr, "[FAIL] test_21: emit rc=%d\n", rc);
        return false;
    }

    uint32_t vt_regs[128], frag_regs[128];
    std::string vt_txt = decode_cs_v13(sim, 0, nullptr, 0, nullptr, rp_out.vt_cs_gpu_va, rp_out.vt_cs_bytes, "21a_phase6_compressed_hdr_vt", vt_regs);
    std::string frag_txt = decode_cs_v13(sim, 0, nullptr, 0, nullptr, rp_out.frag_cs_gpu_va, rp_out.frag_cs_bytes, "21b_phase6_compressed_hdr_frag", frag_regs);
    if (!check_clean_decode("21a_phase6_compressed_hdr_vt", vt_txt, vt_regs)) return false;
    if (!check_clean_decode("21b_phase6_compressed_hdr_frag", frag_txt, frag_regs)) return false;
    if (!require_substrings("21a_phase6_compressed_hdr_vt", vt_txt, {
            "ASTC",
            "Levels: 3",
            "ETC2",
            "BC7",
            "R9F G9F B9F E5F",
        })) return false;

    std::printf("[PASS] 21/26 phase6_compressed_and_hdr_formats: 15 compressed (ASTC/ETC2/EAC/BC1-7) + 12 HDR/SNORM/INT formats & RGBA16_SNORM RT decoded clean\n");
    return true;
}

/* Test 22: Phase 6 Multi-Dim Textures (1D, 2DArray, Cube, 3D) + Multi-Mip + Subrange Texture View */
bool test_phase6_multidim_mipmaps_and_views() {
    auto vs_air = build_vs_tex_triangle();
    auto fs_air = build_fs_tex_fp16_deriv();
    NmMaliCompileOptions copts{};
    auto vs_comp = nm_mali_compile_air_module(vs_air.mod, vs_air.ep, copts);
    auto fs_comp = nm_mali_compile_air_module(fs_air.mod, fs_air.ep, copts);
    if (vs_comp.status != NM_MALI_OK || fs_comp.status != NM_MALI_OK) return false;

    MmapArena sim;
    if (!sim.init(0x73000000ULL, 8u * 1024u * 1024u)) return false;
    UploadedShader vs_sh, fs_sh;
    if (upload_compiled_shader(&sim.arena, vs_comp, vs_sh) != NM_MALI_CSF_OK ||
        upload_compiled_shader(&sim.arena, fs_comp, fs_sh) != NM_MALI_CSF_OK) return false;

    NmMaliCsfImageLayoutEx l_1d{}, l_arr{}, l_cube{}, l_3d{};
    if (nm_mali_csf_query_image_layout_ex(NM_MALI_CSF_FMT_RGBA8_UNORM, NM_MALI_CSF_TEX_1D, 64u, 1u, 1u, 3u, 1u, 1u, NM_MALI_CSF_TILING_LINEAR, &l_1d) != NM_MALI_CSF_OK ||
        nm_mali_csf_query_image_layout_ex(NM_MALI_CSF_FMT_RGBA8_UNORM, NM_MALI_CSF_TEX_2D_ARRAY, 64u, 64u, 1u, 4u, 4u, 1u, NM_MALI_CSF_TILING_LINEAR, &l_arr) != NM_MALI_CSF_OK ||
        nm_mali_csf_query_image_layout_ex(NM_MALI_CSF_FMT_RGBA16_FLOAT, NM_MALI_CSF_TEX_CUBE, 32u, 32u, 1u, 3u, 6u, 1u, NM_MALI_CSF_TILING_LINEAR, &l_cube) != NM_MALI_CSF_OK ||
        nm_mali_csf_query_image_layout_ex(NM_MALI_CSF_FMT_R8_UNORM, NM_MALI_CSF_TEX_3D, 32u, 32u, 16u, 3u, 1u, 1u, NM_MALI_CSF_TILING_LINEAR, &l_3d) != NM_MALI_CSF_OK) {
        std::fprintf(stderr, "[FAIL] test_22: multi-dim layout query failed\n");
        return false;
    }

    void *vb0 = nullptr, *vb1 = nullptr, *t1d = nullptr, *tarr = nullptr, *tcube = nullptr, *t3d = nullptr, *rt = nullptr, *heap = nullptr;
    uint64_t vb0_va = 0, vb1_va = 0, t1d_va = 0, tarr_va = 0, tcube_va = 0, t3d_va = 0, rt_va = 0, heap_va = 0;
    if (nm_mali_arena_alloc(&sim.arena, 64u, 64u, &vb0, &vb0_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 64u, 64u, &vb1, &vb1_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, l_1d.total_bytes, 4096u, &t1d, &t1d_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, l_arr.total_bytes, 4096u, &tarr, &tarr_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, l_cube.total_bytes, 4096u, &tcube, &tcube_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, l_3d.total_bytes, 4096u, &t3d, &t3d_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 128u * 128u * 4u, 4096u, &rt, &rt_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 4096u, 4096u, &heap, &heap_va) != NM_MALI_CSF_OK) return false;

    NmMaliCsfTextureBinding texs[4] = {};
    texs[0].tex_index = 0u; texs[0].gpu_va = t1d_va; texs[0].width = 64u; texs[0].height = 1u;
    texs[0].format = NM_MALI_CSF_FMT_RGBA8_UNORM; texs[0].tex_dim = NM_MALI_CSF_TEX_1D; texs[0].mipmap_levels = 3u;

    /* 2DArray texture view reinterpreting as RGBA8_SRGB over levels [1..2] and layers [1..2] */
    texs[1].tex_index = 1u; texs[1].gpu_va = tarr_va; texs[1].width = 64u; texs[1].height = 64u;
    texs[1].format = NM_MALI_CSF_FMT_RGBA8_UNORM; texs[1].view_format = NM_MALI_CSF_FMT_RGBA8_SRGB;
    texs[1].tex_dim = NM_MALI_CSF_TEX_2D_ARRAY; texs[1].mipmap_levels = 4u; texs[1].array_size = 4u;
    texs[1].first_level = 1u; texs[1].level_count = 2u; texs[1].first_layer = 1u; texs[1].layer_count = 2u;

    texs[2].tex_index = 2u; texs[2].gpu_va = tcube_va; texs[2].width = 32u; texs[2].height = 32u;
    texs[2].format = NM_MALI_CSF_FMT_RGBA16_FLOAT; texs[2].tex_dim = NM_MALI_CSF_TEX_CUBE;
    texs[2].mipmap_levels = 3u; texs[2].array_size = 6u;

    texs[3].tex_index = 3u; texs[3].gpu_va = t3d_va; texs[3].width = 32u; texs[3].height = 32u; texs[3].depth = 16u;
    texs[3].format = NM_MALI_CSF_FMT_R8_UNORM; texs[3].tex_dim = NM_MALI_CSF_TEX_3D; texs[3].mipmap_levels = 3u;

    NmMaliCsfHwProps hw{};
    nm_mali_csf_hw_props_violin_g925(&hw);
    NmMaliCsfBufferBinding vs_bufs[2] = {{0u, vb0_va, 64u}, {1u, vb1_va, 64u}};
    NmMaliCsfRenderPass rp{};
    rp.vs = &vs_sh.desc; rp.fs = &fs_sh.desc;
    rp.vs_bindings.buffers = vs_bufs; rp.vs_bindings.buffer_count = 2u;
    rp.fs_bindings.textures = texs; rp.fs_bindings.texture_count = 4u;
    rp.tiler_heap_ctx_gpu_va = heap_va;
    rp.first_heap_chunk_gpu_va = 0x74000000ULL;
    rp.color_gpu_va = rt_va;
    rp.width = 128u; rp.height = 128u; rp.color_row_stride_bytes = 128u * 4u;
    rp.color_format = NM_MALI_CSF_FMT_RGBA8_UNORM;
    rp.clear_color_enable = true;
    rp.primitive = NM_MALI_CSF_PRIM_TRIANGLES;
    rp.vertex_count = 3u; rp.instance_count = 1u;
    rp.emit_scoreboard_init = true;

    NmMaliCsfRenderPassOut rp_out{};
    if (nm_mali_csf_emit_render_pass_cs(&sim.arena, &hw, &rp, &rp_out) != NM_MALI_CSF_OK) return false;
    uint32_t regs[128];
    std::string vt_txt = decode_cs_v13(sim, 0, nullptr, 0, nullptr, rp_out.vt_cs_gpu_va, rp_out.vt_cs_bytes, "22_phase6_multidim_views_vt", regs);
    if (!check_clean_decode("22_phase6_multidim_views_vt", vt_txt, regs)) return false;
    if (!require_substrings("22_phase6_multidim_views_vt", vt_txt, {
            "Dimension: 1D",
            "Dimension: 2D",
            "Dimension: Cube",
            "Dimension: 3D",
            "Depth: 16",
            "Array size: 2",
            "Levels: 2",
        })) return false;

    std::printf("[PASS] 22/26 phase6_multidim_mipmaps_and_views: 1D(3mip) + 2DArray View(lvl 1..2, layer 1..2, sRGB) + Cube(6x3mip) + 3D(32x32x16x3mip) decoded clean\n");
    return true;
}

/* Test 23: Phase 6 LINE_STRIP + Hardware Depth Bias (Shadow Map) & Dedup Invalidation */
bool test_phase6_line_strip_and_depth_bias() {
    auto vs_air = build_vs_color_triangle();
    auto fs_air = build_fs_color_passthrough();
    NmMaliCompileOptions copts{};
    auto vs_comp = nm_mali_compile_air_module(vs_air.mod, vs_air.ep, copts);
    auto fs_comp = nm_mali_compile_air_module(fs_air.mod, fs_air.ep, copts);
    if (vs_comp.status != NM_MALI_OK || fs_comp.status != NM_MALI_OK) return false;

    MmapArena sim;
    if (!sim.init(0x75000000ULL, 4u * 1024u * 1024u)) return false;
    UploadedShader vs_sh, fs_sh;
    if (upload_compiled_shader(&sim.arena, vs_comp, vs_sh) != NM_MALI_CSF_OK ||
        upload_compiled_shader(&sim.arena, fs_comp, fs_sh) != NM_MALI_CSF_OK) return false;

    void *vb0 = nullptr, *vb1 = nullptr, *zbuf = nullptr, *heap = nullptr;
    uint64_t vb0_va = 0, vb1_va = 0, z_va = 0, heap_va = 0;
    if (nm_mali_arena_alloc(&sim.arena, 64u, 64u, &vb0, &vb0_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 64u, 64u, &vb1, &vb1_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 256u * 256u * 4u, 4096u, &zbuf, &z_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 4096u, 4096u, &heap, &heap_va) != NM_MALI_CSF_OK) return false;

    NmMaliCsfHwProps hw{};
    nm_mali_csf_hw_props_violin_g925(&hw);
    NmMaliCsfBufferBinding vs_bufs[2] = {{0u, vb0_va, 64u}, {1u, vb1_va, 64u}};

    NmMaliCsfDrawCall draws[2] = {};
    /* Draw 0: Depth-only shadow caster with hardware Depth Bias */
    draws[0].vs = &vs_sh.desc; draws[0].fs = &fs_sh.desc;
    draws[0].vs_bindings.buffers = vs_bufs; draws[0].vs_bindings.buffer_count = 2u;
    draws[0].primitive = NM_MALI_CSF_PRIM_TRIANGLES;
    draws[0].vertex_count = 3u; draws[0].instance_count = 1u;
    draws[0].has_ds_state = true;
    draws[0].ds_state.depth_test_enable = true;
    draws[0].ds_state.depth_write_enable = true;
    draws[0].ds_state.depth_compare = NM_MALI_CSF_CMP_LESS;
    draws[0].ds_state.depth_bias_enable = true;
    draws[0].ds_state.depth_bias_units = 2.0f;
    draws[0].ds_state.depth_bias_slope_scale = 1.5f;
    draws[0].ds_state.depth_bias_clamp = 0.05f;

    /* Draw 1: LINE_STRIP wireframe with updated Depth Bias -> must invalidate ZSD dedup! */
    draws[1] = draws[0];
    draws[1].primitive = NM_MALI_CSF_PRIM_LINE_STRIP;
    draws[1].vertex_count = 4u;
    draws[1].ds_state.depth_bias_units = 4.0f;

    NmMaliCsfRenderPass rp{};
    rp.tiler_heap_ctx_gpu_va = heap_va;
    rp.first_heap_chunk_gpu_va = 0x76000000ULL;
    rp.no_color_attachments = true;
    rp.width = 256u; rp.height = 256u;
    rp.zs.enabled = true;
    rp.zs.depth_gpu_va = z_va;
    rp.zs.depth_row_stride_bytes = 256u * 4u;
    rp.zs.clear_depth_enable = true;
    rp.zs.clear_depth = 1.0f;
    rp.zs.store_depth = true;
    rp.draws = draws;
    rp.draw_count = 2u;
    rp.emit_scoreboard_init = true;

    NmMaliCsfRenderPassOut rp_out{};
    if (nm_mali_csf_emit_render_pass_cs(&sim.arena, &hw, &rp, &rp_out) != NM_MALI_CSF_OK) return false;
    /* Draw 1 reuses vs_spd, fs_spd, vs_tsd, fs_tsd, blend (5/6), NOT zsd (depth_bias_units changed!) */
    if (rp_out.dedup_desc_hits != 5u) {
        std::fprintf(stderr, "[FAIL] test_23: expected 5 dedup hits (zsd invalidated by depth bias), got %u\n", rp_out.dedup_desc_hits);
        return false;
    }

    uint32_t regs[128];
    std::string vt_txt = decode_cs_v13(sim, 0, nullptr, 0, nullptr, rp_out.vt_cs_gpu_va, rp_out.vt_cs_bytes, "23_phase6_linestrip_depthbias_vt", regs);
    if (!check_clean_decode("23_phase6_linestrip_depthbias_vt", vt_txt, regs)) return false;
    if (!require_substrings("23_phase6_linestrip_depthbias_vt", vt_txt, {
            "Depth bias enable: true",
            "Depth units: 2.0",
            "Depth units: 4.0",
            "Depth factor: 1.5",
            "Line strip",
        })) return false;

    std::printf("[PASS] 23/26 phase6_line_strip_and_depth_bias: Shadow Depth32F + DepthBias(2.0/4.0, slope=1.5) + LINE_STRIP decoded clean\n");
    return true;
}

/* Test 24: Phase 6 Mali TBDR 4x MSAA Memoryless + Hardware MALI_MSAA_AVERAGE Resolve */
bool test_phase6_msaa4x_memoryless_hardware_resolve() {
    auto vs_air = build_vs_color_triangle();
    auto fs_air = build_fs_color_passthrough();
    NmMaliCompileOptions copts{};
    auto vs_comp = nm_mali_compile_air_module(vs_air.mod, vs_air.ep, copts);
    auto fs_comp = nm_mali_compile_air_module(fs_air.mod, fs_air.ep, copts);
    if (vs_comp.status != NM_MALI_OK || fs_comp.status != NM_MALI_OK) return false;

    MmapArena sim;
    if (!sim.init(0x77000000ULL, 4u * 1024u * 1024u)) return false;
    UploadedShader vs_sh, fs_sh;
    if (upload_compiled_shader(&sim.arena, vs_comp, vs_sh) != NM_MALI_CSF_OK ||
        upload_compiled_shader(&sim.arena, fs_comp, fs_sh) != NM_MALI_CSF_OK) return false;

    void *vb0 = nullptr, *vb1 = nullptr, *resolve_rt = nullptr, *heap = nullptr;
    uint64_t vb0_va = 0, vb1_va = 0, resolve_va = 0, heap_va = 0;
    if (nm_mali_arena_alloc(&sim.arena, 64u, 64u, &vb0, &vb0_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 64u, 64u, &vb1, &vb1_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 256u * 256u * 4u, 4096u, &resolve_rt, &resolve_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 4096u, 4096u, &heap, &heap_va) != NM_MALI_CSF_OK) return false;

    NmMaliCsfHwProps hw{};
    nm_mali_csf_hw_props_violin_g925(&hw);
    NmMaliCsfBufferBinding vs_bufs[2] = {{0u, vb0_va, 64u}, {1u, vb1_va, 64u}};

    /* 4x MSAA Color (Memoryless, 0 DRAM BO!) + 4x MSAA Depth (Memoryless) -> Hardware Average Resolve to 1x BGRA8_SRGB! */
    NmMaliCsfRenderPass rp{};
    rp.vs = &vs_sh.desc; rp.fs = &fs_sh.desc;
    rp.vs_bindings.buffers = vs_bufs; rp.vs_bindings.buffer_count = 2u;
    rp.tiler_heap_ctx_gpu_va = heap_va;
    rp.first_heap_chunk_gpu_va = 0x78000000ULL;
    rp.width = 256u; rp.height = 256u;
    rp.sample_count = 4u;
    rp.color_gpu_va = 0u;
    rp.color0_memoryless = true;
    rp.color_format = NM_MALI_CSF_FMT_BGRA8_SRGB;
    rp.clear_color_enable = true;
    rp.clear_rgba[0] = 0.0f; rp.clear_rgba[1] = 0.2f; rp.clear_rgba[2] = 0.4f; rp.clear_rgba[3] = 1.0f;
    rp.color0_resolve_gpu_va = resolve_va;
    rp.color0_resolve_row_stride_bytes = 256u * 4u;
    rp.color0_resolve_tiling = NM_MALI_CSF_TILING_LINEAR;
    rp.zs.enabled = true;
    rp.zs.depth_memoryless = true;
    rp.zs.clear_depth_enable = true;
    rp.zs.clear_depth = 1.0f;
    rp.ds_state.depth_test_enable = true;
    rp.ds_state.depth_write_enable = true;
    rp.ds_state.depth_compare = NM_MALI_CSF_CMP_LESS;
    rp.primitive = NM_MALI_CSF_PRIM_TRIANGLES;
    rp.vertex_count = 3u; rp.instance_count = 1u;
    rp.emit_scoreboard_init = true;

    NmMaliCsfRenderPassOut rp_out{};
    int32_t rc = nm_mali_csf_emit_render_pass_cs(&sim.arena, &hw, &rp, &rp_out);
    if (rc != NM_MALI_CSF_OK || rp_out.sample_count != 4u || !rp_out.msaa_resolve_active) {
        std::fprintf(stderr, "[FAIL] test_24: emit rc=%d samples=%u resolve=%d\n", rc, rp_out.sample_count, (int)rp_out.msaa_resolve_active);
        return false;
    }

    uint32_t vt_regs[128], frag_regs[128];
    std::string vt_txt = decode_cs_v13(sim, 0, nullptr, 0, nullptr, rp_out.vt_cs_gpu_va, rp_out.vt_cs_bytes, "24a_phase6_msaa4x_resolve_vt", vt_regs);
    std::string frag_txt = decode_cs_v13(sim, 0, nullptr, 0, nullptr, rp_out.frag_cs_gpu_va, rp_out.frag_cs_bytes, "24b_phase6_msaa4x_resolve_frag", frag_regs);
    if (!check_clean_decode("24a_phase6_msaa4x_resolve_vt", vt_txt, vt_regs)) return false;
    if (!check_clean_decode("24b_phase6_msaa4x_resolve_frag", frag_txt, frag_regs)) return false;
    if (!require_substrings("24a_phase6_msaa4x_resolve_vt", vt_txt, {
            "Sample Pattern: Rotated 4x Grid",
            "Multisample Enable: true",
        })) return false;
    if (!require_substrings("24b_phase6_msaa4x_resolve_frag", frag_txt, {
            "Sample Count: 4",
            "Sample Pattern: Rotated 4x Grid",
            "Writeback MSAA: Average",
            "Write Enable: true",
        })) return false;

    std::printf("[PASS] 24/26 phase6_msaa4x_memoryless_hardware_resolve: 4x MSAA TBDR Memoryless Color+Z -> MALI_MSAA_AVERAGE 1x BGRA8_SRGB decoded clean\n");
    return true;
}

/* Test 25: Phase 6 Non-Zero Plane Offset Linear Storage Texture ('420f' Plane 0 Y + Plane 1 CbCr @ +6,835,200 B) */
bool test_phase6_biplanar_420f_storage_offset() {
    auto cs_air = build_cs_ssbo_add();
    NmMaliCompileOptions copts{};
    auto cs_comp = nm_mali_compile_air_module(cs_air.mod, cs_air.ep, copts);
    if (cs_comp.status != NM_MALI_OK) return false;

    MmapArena sim;
    if (!sim.init(0x79000000ULL, 12u * 1024u * 1024u)) return false;
    UploadedShader cs_sh;
    if (upload_compiled_shader(&sim.arena, cs_comp, cs_sh) != NM_MALI_CSF_OK) return false;

    /* Unified root BO simulating 3200x2136 '420f' NV12 IOSurface:
     *   Plane 0 (Y):    3200x2136 R8Unorm  @ offset 0         (stride 3200 = 50*64B)
     *   Plane 1 (CbCr): 1600x1068 RG8Unorm @ offset 6,835,200 (stride 3200 = 50*64B, offset 6835200 % 64 == 0!) */
    const uint64_t plane0_bytes = 3200ULL * 2136ULL;
    const uint64_t plane1_bytes = 1600ULL * 1068ULL * 2ULL;
    void *yuv_cpu = nullptr, *src_cpu = nullptr;
    uint64_t yuv_va = 0, src_va = 0;
    if (nm_mali_arena_alloc(&sim.arena, plane0_bytes + plane1_bytes, 4096u, &yuv_cpu, &yuv_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 1024u, 64u, &src_cpu, &src_va) != NM_MALI_CSF_OK) return false;

    NmMaliCsfBufferBinding buf0{0u, src_va, 1024u};
    NmMaliCsfTextureBinding planes[2] = {};
    planes[0] = make_tex_2d(2u, yuv_va, 3200u, 2136u, 3200u, NM_MALI_CSF_FMT_R8_UNORM, 0u, NM_MALI_CSF_TILING_LINEAR, true);
    planes[1] = make_tex_2d(3u, yuv_va, 1600u, 1068u, 3200u, NM_MALI_CSF_FMT_RG8_UNORM, plane0_bytes, NM_MALI_CSF_TILING_LINEAR, true);

    NmMaliCsfHwProps hw{};
    nm_mali_csf_hw_props_violin_g925(&hw);
    NmMaliCsfComputeDispatch disp{};
    disp.shader = &cs_sh.desc;
    disp.bindings.buffers = &buf0; disp.bindings.buffer_count = 1u;
    disp.bindings.textures = planes; disp.bindings.texture_count = 2u;
    disp.grid_x = 1u; disp.grid_y = 1u; disp.grid_z = 1u;
    disp.emit_scoreboard_init = true;

    NmMaliCsfStreamOut out{};
    if (nm_mali_csf_emit_compute_cs(&sim.arena, &hw, &disp, &out) != NM_MALI_CSF_OK) return false;

    uint32_t regs[128];
    std::string txt = decode_cs_v13(sim, 0, nullptr, 0, nullptr, out.cs_gpu_va, out.cs_bytes, "25_phase6_biplanar_420f_storage", regs);
    if (!check_clean_decode("25_phase6_biplanar_420f_storage", txt, regs)) return false;

    char p1_va_str[32];
    std::snprintf(p1_va_str, sizeof(p1_va_str), "0x%llx", static_cast<unsigned long long>(yuv_va + plane0_bytes));
    if (!require_substrings("25_phase6_biplanar_420f_storage", txt, {
            "Width: 3200",
            "Height: 2136",
            "Width: 1600",
            "Height: 1068",
            p1_va_str,
        })) return false;

    std::printf("[PASS] 25/26 phase6_biplanar_420f_storage_offset: 3200x2136 '420f' Plane 0 (R8) + Plane 1 (RG8 @ %s) storage textures decoded clean\n", p1_va_str);
    return true;
}

/* Test 26: Phase 6 Contract-7 Negative Controls (MSAA=8, Resolve on 1x, Compressed Storage, Bad Cube/1D) */
bool test_phase6_negative_controls() {
    NmMaliCsfHwProps hw{};
    nm_mali_csf_hw_props_violin_g925(&hw);
    MmapArena sim;
    if (!sim.init(0x7B000000ULL, 1024u * 1024u)) return false;

    NmMaliCsfShaderDesc vs_s{}, fs_s{};
    vs_s.stage = NM_MALI_CSF_STAGE_VERTEX; vs_s.code_gpu_va = 0x7B000040ULL; vs_s.work_reg_count = 32u;
    fs_s.stage = NM_MALI_CSF_STAGE_FRAGMENT; fs_s.code_gpu_va = 0x7B000100ULL; fs_s.work_reg_count = 32u;

    NmMaliCsfRenderPass rp{};
    rp.vs = &vs_s; rp.fs = &fs_s;
    rp.tiler_heap_ctx_gpu_va = 0x7B002000ULL;
    rp.first_heap_chunk_gpu_va = 0x7C000000ULL;
    rp.color_gpu_va = 0x7B020000ULL;
    rp.width = 64u; rp.height = 64u;
    rp.color_row_stride_bytes = 256u;
    rp.color_format = NM_MALI_CSF_FMT_RGBA8_UNORM;
    rp.primitive = NM_MALI_CSF_PRIM_TRIANGLES;
    rp.vertex_count = 3u; rp.instance_count = 1u;

    NmMaliCsfRenderPassOut rp_out{};

    /* 1. Unsupported sample_count = 8 -> ERR_UNSUPPORTED */
    rp.sample_count = 8u;
    if (nm_mali_csf_emit_render_pass_cs(&sim.arena, &hw, &rp, &rp_out) != NM_MALI_CSF_ERR_UNSUPPORTED) return false;

    /* 2. Resolve target on 1x render pass -> ERR_INVALID_ARG */
    rp.sample_count = 1u;
    rp.color0_resolve_gpu_va = 0x7B040000ULL;
    rp.color0_resolve_row_stride_bytes = 256u;
    if (nm_mali_csf_emit_render_pass_cs(&sim.arena, &hw, &rp, &rp_out) != NM_MALI_CSF_ERR_INVALID_ARG) return false;

    /* 3. Compressed ASTC format bound as storage texture -> ERR_UNSUPPORTED */
    rp.color0_resolve_gpu_va = 0u;
    NmMaliCsfTextureBinding bad_st = make_tex_2d(0u, 0x7B060000ULL, 64u, 64u, 0u, NM_MALI_CSF_FMT_ASTC_4X4_LDR, 0u, NM_MALI_CSF_TILING_LINEAR, true);
    rp.fs_bindings.textures = &bad_st; rp.fs_bindings.texture_count = 1u;
    if (nm_mali_csf_emit_render_pass_cs(&sim.arena, &hw, &rp, &rp_out) != NM_MALI_CSF_ERR_UNSUPPORTED) return false;

    /* 4. Cube texture with non-multiple-of-6 array_size=4 -> ERR_INVALID_ARG */
    NmMaliCsfImageLayoutEx ex{};
    if (nm_mali_csf_query_image_layout_ex(NM_MALI_CSF_FMT_RGBA8_UNORM, NM_MALI_CSF_TEX_CUBE, 32u, 32u, 1u, 1u, 4u, 1u, NM_MALI_CSF_TILING_LINEAR, &ex) != NM_MALI_CSF_ERR_INVALID_ARG) return false;

    /* 5. 1D texture with height > 1 -> ERR_INVALID_ARG */
    if (nm_mali_csf_query_image_layout_ex(NM_MALI_CSF_FMT_RGBA8_UNORM, NM_MALI_CSF_TEX_1D, 64u, 4u, 1u, 1u, 1u, 1u, NM_MALI_CSF_TILING_LINEAR, &ex) != NM_MALI_CSF_ERR_INVALID_ARG) return false;

    std::printf("[PASS] 26/27 phase6_negative_controls: 5/5 Phase 6 Contract-7 rejections verified\n");
    return true;
}

/* Test 27: Desktop regression suite — 5 new formats (R8_SRGB/RG8_SRGB/ABGR4/BGR5A1/RGB10A2_UINT),
 * texture view swizzle (000R), pan_blend_optimize_equation (alpha SRC_COLOR + float), clear-only RP. */
bool test_desktop_formats_swizzle_blend_and_clear_only() {
    NmMaliCsfHwProps hw{};
    nm_mali_csf_hw_props_violin_g925(&hw);
    MmapArena sim;
    if (!sim.init(0x7C000000ULL, 16u * 1024u * 1024u)) return false;

    const uint32_t new_fmts[5] = {
        NM_MALI_CSF_FMT_R8_SRGB,
        NM_MALI_CSF_FMT_RG8_SRGB,
        NM_MALI_CSF_FMT_ABGR4_UNORM,
        NM_MALI_CSF_FMT_BGR5A1_UNORM,
        NM_MALI_CSF_FMT_RGB10A2_UINT,
    };
    const uint32_t exp_bpp[5] = {1u, 2u, 2u, 2u, 4u};
    for (int i = 0; i < 5; ++i) {
        if (nm_mali_csf_format_bpp(new_fmts[i]) != exp_bpp[i]) return false;
        NmMaliCsfImageLayoutEx ex{};
        if (nm_mali_csf_query_image_layout_ex(new_fmts[i], NM_MALI_CSF_TEX_2D, 64u, 64u, 1u,
                                              1u, 1u, 1u, NM_MALI_CSF_TILING_LINEAR, &ex) != NM_MALI_CSF_OK) {
            return false;
        }
    }

    /* 1. Clear-only zero-draw RenderPass with allow_zero_draws == true */
    {
        NmMaliCsfRenderPass rp{};
        rp.tiler_heap_ctx_gpu_va = 0x7C002000ULL;
        rp.first_heap_chunk_gpu_va = 0x7D000000ULL;
        rp.color_gpu_va = 0x7C040000ULL;
        rp.width = 128u; rp.height = 128u;
        rp.color_row_stride_bytes = 512u;
        rp.color_format = NM_MALI_CSF_FMT_BGRA8_UNORM;
        rp.clear_color_enable = true;
        rp.clear_rgba[0] = 0.25f; rp.clear_rgba[1] = 0.5f; rp.clear_rgba[2] = 0.75f; rp.clear_rgba[3] = 1.0f;
        rp.emit_scoreboard_init = true;
        rp.allow_zero_draws = true;
        NmMaliCsfRenderPassOut out{};
        if (nm_mali_csf_emit_render_pass_cs(&sim.arena, &hw, &rp, &out) != NM_MALI_CSF_OK) return false;
        if (out.emitted_draw_count != 0u) return false;
        uint32_t vt_regs[128] = {}, fg_regs[128] = {};
        std::string vt_txt = decode_cs_v13(sim, 0, nullptr, 0, nullptr, out.vt_cs_gpu_va, out.vt_cs_bytes, "27a_clear_only_vt", vt_regs);
        std::string fg_txt = decode_cs_v13(sim, 0, nullptr, 0, nullptr, out.frag_cs_gpu_va, out.frag_cs_bytes, "27b_clear_only_frag", fg_regs);
        if (!check_clean_decode("27a_clear_only_vt", vt_txt, vt_regs)) return false;
        if (!check_clean_decode("27b_clear_only_frag", fg_txt, fg_regs)) return false;
        /* Match PanVK v13: zero-draw clear-only passes skip FINISH_TILING, vt_end, and FINISH_FRAGMENT! */
        if (vt_txt.find("FINISH_TILING") != std::string::npos ||
            vt_txt.find("vt_end") != std::string::npos ||
            fg_txt.find("RUN_FRAGMENT") == std::string::npos ||
            fg_txt.find("FINISH_FRAGMENT") != std::string::npos) {
            std::fprintf(stderr, "[FAIL] 27a/27b zero-draw clear-only emitted unexpected tiler/finish ops\n");
            return false;
        }
    }

    /* 2. Texture swizzle (R8_UNORM -> 0,0,0,R) + normalized alpha SRC_COLOR blend on BGRA8_UNORM */
    {
        auto vs_air = build_vs_tex_triangle();
        auto fs_air = build_fs_tex_fp16_deriv();
        NmMaliCompileOptions copts{};
        auto vs_comp = nm_mali_compile_air_module(vs_air.mod, vs_air.ep, copts);
        auto fs_comp = nm_mali_compile_air_module(fs_air.mod, fs_air.ep, copts);
        if (vs_comp.status != NM_MALI_OK || fs_comp.status != NM_MALI_OK) return false;
        UploadedShader vs_u, fs_u;
        if (upload_compiled_shader(&sim.arena, vs_comp, vs_u) != NM_MALI_CSF_OK ||
            upload_compiled_shader(&sim.arena, fs_comp, fs_u) != NM_MALI_CSF_OK) return false;

        NmMaliCsfTextureBinding tex = make_tex_2d(0u, 0x7C080000ULL, 64u, 64u, 64u,
                                                  NM_MALI_CSF_FMT_R8_UNORM, 0u, NM_MALI_CSF_TILING_LINEAR, false);
        tex.has_swizzle = true;
        tex.swizzle[0] = NM_MALI_CSF_SWIZZLE_ZERO;
        tex.swizzle[1] = NM_MALI_CSF_SWIZZLE_ZERO;
        tex.swizzle[2] = NM_MALI_CSF_SWIZZLE_ZERO;
        tex.swizzle[3] = NM_MALI_CSF_SWIZZLE_R;
        NmMaliCsfSamplerBinding smp{};
        smp.sampler_index = 0u; smp.linear_filter = true; smp.clamp_to_edge = true; smp.normalized_coords = true;

        NmMaliCsfRenderPass rp{};
        rp.vs = &vs_u.desc; rp.fs = &fs_u.desc;
        rp.fs_bindings.textures = &tex; rp.fs_bindings.texture_count = 1u;
        rp.fs_bindings.samplers = &smp; rp.fs_bindings.sampler_count = 1u;
        rp.tiler_heap_ctx_gpu_va = 0x7C002000ULL;
        rp.first_heap_chunk_gpu_va = 0x7D000000ULL;
        rp.color_gpu_va = 0x7C0C0000ULL;
        rp.width = 64u; rp.height = 64u;
        rp.color_row_stride_bytes = 256u;
        rp.color_format = NM_MALI_CSF_FMT_BGRA8_UNORM;
        rp.primitive = NM_MALI_CSF_PRIM_TRIANGLES;
        rp.vertex_count = 3u; rp.instance_count = 1u;
        rp.emit_scoreboard_init = true;
        rp.color0_blend.blend_enable = true;
        rp.color0_blend.color_write_mask = 0xFu;
        rp.color0_blend.color_write_mask_explicit = true;
        rp.color0_blend.rgb_op = NM_MALI_CSF_BOP_ADD;
        rp.color0_blend.rgb_src_factor = NM_MALI_CSF_BF_ONE;
        rp.color0_blend.rgb_dst_factor = NM_MALI_CSF_BF_ONE_MINUS_SRC_ALPHA;
        rp.color0_blend.alpha_op = NM_MALI_CSF_BOP_ADD;
        /* Metal callers frequently pass SRC_COLOR for alpha factor; pan_blend_optimize_equation normalizes it! */
        rp.color0_blend.alpha_src_factor = NM_MALI_CSF_BF_SRC_COLOR;
        rp.color0_blend.alpha_dst_factor = NM_MALI_CSF_BF_ONE_MINUS_SRC_ALPHA;

        NmMaliCsfRenderPassOut out{};
        if (nm_mali_csf_emit_render_pass_cs(&sim.arena, &hw, &rp, &out) != NM_MALI_CSF_OK) return false;
        uint32_t vt_regs[128] = {}, fg_regs[128] = {};
        std::string vt_txt = decode_cs_v13(sim, 0, nullptr, 0, nullptr, out.vt_cs_gpu_va, out.vt_cs_bytes, "27c_swizzle_blend_vt", vt_regs);
        std::string fg_txt = decode_cs_v13(sim, 0, nullptr, 0, nullptr, out.frag_cs_gpu_va, out.frag_cs_bytes, "27d_swizzle_blend_frag", fg_regs);
        if (!check_clean_decode("27c_swizzle_blend_vt", vt_txt, vt_regs)) return false;
        if (!check_clean_decode("27d_swizzle_blend_frag", fg_txt, fg_regs)) return false;

        /* 3. Native Valhall v13 Blend Shader on RGBA16_FLOAT with DST_ALPHA + ONE_MINUS_SRC_ALPHA */
        NmMaliCsfBlendState float_bs{};
        float_bs.blend_enable = true;
        float_bs.color_write_mask = 0xFu;
        float_bs.color_write_mask_explicit = true;
        float_bs.rgb_op = NM_MALI_CSF_BOP_ADD;
        float_bs.rgb_src_factor = NM_MALI_CSF_BF_DST_ALPHA;
        float_bs.rgb_dst_factor = NM_MALI_CSF_BF_ONE_MINUS_SRC_ALPHA;
        float_bs.alpha_op = NM_MALI_CSF_BOP_ADD;
        float_bs.alpha_src_factor = NM_MALI_CSF_BF_ONE;
        float_bs.alpha_dst_factor = NM_MALI_CSF_BF_ONE_MINUS_SRC_ALPHA;
        if (!nm_mali_csf_blend_needs_shader(NM_MALI_CSF_FMT_RGBA16_FLOAT, &float_bs, nullptr)) return false;

        uint8_t *bsh_bytes = nullptr;
        uint32_t bsh_size = 0u;
        if (nm_mali_csf_compile_blend_shader(&hw, NM_MALI_CSF_FMT_RGBA16_FLOAT, 0u, 1u,
                                             fs_comp.reflection.fs_blend_src_type[0],
                                             &float_bs, nullptr, &bsh_bytes, &bsh_size) != NM_MALI_CSF_OK ||
            !bsh_bytes || bsh_size == 0u) {
            nm_mali_csf_free_blend_shader_bytes(bsh_bytes);
            return false;
        }
        uint64_t bsh_va = 0u;
        int32_t urc = nm_mali_arena_upload(&sim.arena, bsh_bytes, bsh_size, 64u, &bsh_va);
        nm_mali_csf_free_blend_shader_bytes(bsh_bytes);
        if (urc != NM_MALI_CSF_OK || bsh_va == 0u) return false;
        float_bs.blend_shader_gpu_va = bsh_va;

        rp.color_format = NM_MALI_CSF_FMT_RGBA16_FLOAT;
        rp.color_row_stride_bytes = 512u;
        rp.color0_blend = float_bs;
        NmMaliCsfRenderPassOut bsh_out{};
        if (nm_mali_csf_emit_render_pass_cs(&sim.arena, &hw, &rp, &bsh_out) != NM_MALI_CSF_OK) return false;
        uint32_t bvt_regs[128] = {}, bfg_regs[128] = {};
        std::string bvt_txt = decode_cs_v13(sim, 0, nullptr, 0, nullptr, bsh_out.vt_cs_gpu_va, bsh_out.vt_cs_bytes, "27e_blend_shader_vt", bvt_regs);
        std::string bfg_txt = decode_cs_v13(sim, 0, nullptr, 0, nullptr, bsh_out.frag_cs_gpu_va, bsh_out.frag_cs_bytes, "27f_blend_shader_frag", bfg_regs);
        if (!check_clean_decode("27e_blend_shader_vt", bvt_txt, bvt_regs)) return false;
        if (!check_clean_decode("27f_blend_shader_frag", bfg_txt, bfg_regs)) return false;
        if (bvt_txt.find("Mode: Shader") == std::string::npos) return false;
    }

    std::printf("[PASS] 27/28 desktop_formats_swizzle_blend_clear_only: 5 formats + swizzle(000R) + normalized alpha SRC_COLOR + Valhall v13 Blend Shader + clear-only RP verified\n");
    return true;
}

bool test_round8_dual_src_earlyzs_sparse_rt_fb_fetch() {
    NmMaliCsfHwProps hw{};
    nm_mali_csf_hw_props_violin_g925(&hw);
    MmapArena sim;
    if (!sim.init(0x7E000000ULL, 16u * 1024u * 1024u)) return false;

    /* 1. Dual-source blending (MTLBlendFactorOneMinusSource1Color) compiles native Valhall v13 blend shader */
    NmMaliCsfBlendState dual_bs{};
    dual_bs.blend_enable = true;
    dual_bs.color_write_mask = 0xFu;
    dual_bs.color_write_mask_explicit = true;
    dual_bs.rgb_op = NM_MALI_CSF_BOP_ADD;
    dual_bs.rgb_src_factor = NM_MALI_CSF_BF_ONE;
    dual_bs.rgb_dst_factor = NM_MALI_CSF_BF_ONE_MINUS_SRC1_COLOR;
    dual_bs.alpha_op = NM_MALI_CSF_BOP_ADD;
    dual_bs.alpha_src_factor = NM_MALI_CSF_BF_ONE;
    dual_bs.alpha_dst_factor = NM_MALI_CSF_BF_ONE_MINUS_SRC1_ALPHA;
    if (!nm_mali_csf_blend_needs_shader(NM_MALI_CSF_FMT_BGRA8_UNORM, &dual_bs, nullptr)) {
        std::fprintf(stderr, "[FAIL] 28a: dual-source blend expected blend shader\n");
        return false;
    }
    uint8_t *bsh_bytes = nullptr;
    uint32_t bsh_size = 0u;
    const uint16_t kNirFloat32 = 0x00A0u;
    if (nm_mali_csf_compile_blend_shader_ex(&hw, NM_MALI_CSF_FMT_BGRA8_UNORM, 0u, 1u,
                                            kNirFloat32, kNirFloat32, &dual_bs, nullptr,
                                            &bsh_bytes, &bsh_size) != NM_MALI_CSF_OK ||
        !bsh_bytes || bsh_size == 0u) {
        std::fprintf(stderr, "[FAIL] 28a: dual-source blend shader compile failed: %s\n", nm_mali_csf_last_error());
        nm_mali_csf_free_blend_shader_bytes(bsh_bytes);
        return false;
    }
    uint64_t bsh_va = 0u;
    int32_t urc = nm_mali_arena_upload(&sim.arena, bsh_bytes, bsh_size, 64u, &bsh_va);
    nm_mali_csf_free_blend_shader_bytes(bsh_bytes);
    if (urc != NM_MALI_CSF_OK || bsh_va == 0u) return false;

    /* Compile simple VS/FS pair for descriptor checks */
    auto vs_src = build_vs_tex_triangle();
    auto fs_src = build_fs_tex_fp16_deriv();
    NmMaliCompileOptions copts{};
    auto vs_comp = nm_mali_compile_air_module(vs_src.mod, vs_src.ep, copts);
    auto fs_comp = nm_mali_compile_air_module(fs_src.mod, fs_src.ep, copts);
    if (vs_comp.status != NM_MALI_OK || fs_comp.status != NM_MALI_OK) return false;
    UploadedShader vs_u, fs_u;
    if (upload_compiled_shader(&sim.arena, vs_comp, vs_u) != NM_MALI_CSF_OK ||
        upload_compiled_shader(&sim.arena, fs_comp, fs_u) != NM_MALI_CSF_OK) return false;

    /* 2. Discard FS + stencil write MUST emit Force Late ZS update + shader_modifies_coverage */
    NmMaliCsfShaderDesc fs_disc = fs_u.desc;
    fs_disc.fs_can_discard = true;
    NmMaliCsfRenderPass rp{};
    rp.vs = &vs_u.desc;
    rp.fs = &fs_disc;
    rp.tiler_heap_ctx_gpu_va = 0x7E002000ULL;
    rp.first_heap_chunk_gpu_va = 0x7F000000ULL;
    rp.color_gpu_va = 0x7E080000ULL;
    rp.width = 64u; rp.height = 64u;
    rp.color_row_stride_bytes = 256u;
    rp.color_format = NM_MALI_CSF_FMT_BGRA8_UNORM;
    rp.primitive = NM_MALI_CSF_PRIM_TRIANGLES;
    rp.vertex_count = 3u; rp.instance_count = 1u;
    rp.emit_scoreboard_init = true;
    rp.zs.enabled = true;
    rp.zs.stencil_memoryless = true;
    rp.zs.clear_stencil_enable = true;
    rp.ds_state.stencil_test_enable = true;
    rp.ds_state.front_compare = NM_MALI_CSF_CMP_ALWAYS;
    rp.ds_state.front_zpass = NM_MALI_CSF_STENCIL_REPLACE;
    rp.ds_state.read_mask = 0xFFu;
    rp.ds_state.write_mask = 0xFFu;
    rp.ds_state.front_ref = 1u;

    NmMaliCsfRenderPassOut disc_out{};
    if (nm_mali_csf_emit_render_pass_cs(&sim.arena, &hw, &rp, &disc_out) != NM_MALI_CSF_OK) {
        std::fprintf(stderr, "[FAIL] 28b: discard+stencil emit failed: %s\n", nm_mali_csf_last_error());
        return false;
    }
    uint32_t dvt_regs[128] = {}, dfg_regs[128] = {};
    std::string dvt_txt = decode_cs_v13(sim, 0, nullptr, 0, nullptr, disc_out.vt_cs_gpu_va, disc_out.vt_cs_bytes, "28b_discard_earlyzs_vt", dvt_regs);
    std::string dfg_txt = decode_cs_v13(sim, 0, nullptr, 0, nullptr, disc_out.frag_cs_gpu_va, disc_out.frag_cs_bytes, "28b_discard_earlyzs_frag", dfg_regs);
    if (!check_clean_decode("28b_discard_earlyzs_vt", dvt_txt, dvt_regs)) return false;
    if (!check_clean_decode("28b_discard_earlyzs_frag", dfg_txt, dfg_regs)) return false;
    if (dvt_txt.find("Force late") == std::string::npos &&
        dvt_txt.find("Force Late") == std::string::npos) {
        std::fprintf(stderr, "[FAIL] 28b: expected Force late ZS update for discard+stencil\n");
        return false;
    }

    /* 3. Sparse color attachment (RT0=NONE, RT1=BGRA8) with RT1-only FS mask (RenderBox mask_accumulate_fragment) */
    NmMaliCsfShaderDesc fs_rt1 = fs_u.desc;
    fs_rt1.fs_rt_written_mask = 0x2u;
    fs_rt1.fs_rt_written_mask_valid = true;
    NmMaliCsfRenderPass sparse_rp{};
    sparse_rp.vs = &vs_u.desc;
    sparse_rp.fs = &fs_rt1;
    sparse_rp.tiler_heap_ctx_gpu_va = 0x7E002000ULL;
    sparse_rp.first_heap_chunk_gpu_va = 0x7F000000ULL;
    sparse_rp.width = 64u; sparse_rp.height = 64u;
    sparse_rp.color_format = NM_MALI_CSF_FMT_NONE;
    sparse_rp.extra_color_count = 1u;
    sparse_rp.extra_colors[0].gpu_va = 0x7E0C0000ULL;
    sparse_rp.extra_colors[0].row_stride_bytes = 256u;
    sparse_rp.extra_colors[0].format = NM_MALI_CSF_FMT_BGRA8_UNORM;
    sparse_rp.extra_colors[0].clear_enable = true;
    sparse_rp.primitive = NM_MALI_CSF_PRIM_TRIANGLES;
    sparse_rp.vertex_count = 3u; sparse_rp.instance_count = 1u;
    sparse_rp.emit_scoreboard_init = true;

    NmMaliCsfRenderPassOut sp_out{};
    if (nm_mali_csf_emit_render_pass_cs(&sim.arena, &hw, &sparse_rp, &sp_out) != NM_MALI_CSF_OK) {
        std::fprintf(stderr, "[FAIL] 28c: sparse RT0=NONE RT1=BGRA8 emit failed: %s\n", nm_mali_csf_last_error());
        return false;
    }
    uint32_t svt_regs[128] = {}, sfg_regs[128] = {};
    std::string svt_txt = decode_cs_v13(sim, 0, nullptr, 0, nullptr, sp_out.vt_cs_gpu_va, sp_out.vt_cs_bytes, "28c_sparse_rt1_vt", svt_regs);
    std::string sfg_txt = decode_cs_v13(sim, 0, nullptr, 0, nullptr, sp_out.frag_cs_gpu_va, sp_out.frag_cs_bytes, "28c_sparse_rt1_frag", sfg_regs);
    if (!check_clean_decode("28c_sparse_rt1_vt", svt_txt, svt_regs)) return false;
    if (!check_clean_decode("28c_sparse_rt1_frag", sfg_txt, sfg_regs)) return false;

    /* 4. Read-only fb_fetch (write_mask=0 explicit, fs_fb_fetch_mask=0x1) keeps conversion format in bd[0].opaque[3] */
    NmMaliCsfShaderDesc fs_fbf = fs_u.desc;
    fs_fbf.fs_fb_fetch_mask = 0x1u;
    fs_fbf.fs_rt_written_mask = 0x0u;
    fs_fbf.fs_rt_written_mask_valid = true;
    fs_fbf.driver_fau_words = 24u;
    fs_fbf.fau_word_count = 24u;
    NmMaliCsfRenderPass fbf_rp{};
    fbf_rp.vs = &vs_u.desc;
    fbf_rp.fs = &fs_fbf;
    fbf_rp.tiler_heap_ctx_gpu_va = 0x7E002000ULL;
    fbf_rp.first_heap_chunk_gpu_va = 0x7F000000ULL;
    fbf_rp.color_gpu_va = 0x7E080000ULL;
    fbf_rp.width = 64u; fbf_rp.height = 64u;
    fbf_rp.color_row_stride_bytes = 256u;
    fbf_rp.color_format = NM_MALI_CSF_FMT_BGRA8_UNORM;
    fbf_rp.color0_blend.color_write_mask = 0u;
    fbf_rp.color0_blend.color_write_mask_explicit = true;
    fbf_rp.primitive = NM_MALI_CSF_PRIM_TRIANGLES;
    fbf_rp.vertex_count = 3u; fbf_rp.instance_count = 1u;
    fbf_rp.emit_scoreboard_init = true;

    NmMaliCsfRenderPassOut fbf_out{};
    if (nm_mali_csf_emit_render_pass_cs(&sim.arena, &hw, &fbf_rp, &fbf_out) != NM_MALI_CSF_OK ||
        fbf_out.blend_desc_gpu_va == 0u || fbf_out.fs_fau_tagged_gpu_va == 0u) {
        std::fprintf(stderr, "[FAIL] 28d: readonly fb_fetch emit failed: %s\n", nm_mali_csf_last_error());
        return false;
    }
    const uint32_t *bd_words = reinterpret_cast<const uint32_t *>(
        static_cast<const uint8_t *>(sim.mem) + (fbf_out.blend_desc_gpu_va - sim.gpu_va));
    if (!bd_words || bd_words[3] != 0u) {
        std::fprintf(stderr, "[FAIL] 28d: MALI_BLEND_MODE_OFF bd[0].opaque[3] must be 0 (PanVK parity), got 0x%x!\n",
                     bd_words ? bd_words[3] : 0u);
        return false;
    }
    const uint64_t fau_base = fbf_out.fs_fau_tagged_gpu_va & 0x00FFFFFFFFFFFFFFULL;
    const uint32_t *fau_words = reinterpret_cast<const uint32_t *>(
        static_cast<const uint8_t *>(sim.mem) + (fau_base - sim.gpu_va));
    if (!fau_words || fau_words[16] == 0u) {
        std::fprintf(stderr, "[FAIL] 28d: driver FAU RT_CONV[0] conversion word is 0!\n");
        return false;
    }

    /* 5. Round-15 PanVK v13 parity: RT0 masked off (color_write_mask=0, MALI_BLEND_MODE_OFF),
     * RT1 enabled (memoryless), depth+stencil test enabled -> DCD_FLAGS_1.render_target_mask and
     * DCD_FLAGS_2.write_mask MUST stay 0x3 (shader outputs), no_shader_depth/stencil_read MUST be true,
     * and scissor_to_bounding_box MUST be true! */
    NmMaliCsfShaderDesc fs_mrt = fs_u.desc;
    fs_mrt.fs_rt_written_mask = 0x3u;
    fs_mrt.fs_rt_written_mask_valid = true;
    NmMaliCsfRenderPass mrt_rp{};
    mrt_rp.vs = &vs_u.desc;
    mrt_rp.fs = &fs_mrt;
    mrt_rp.tiler_heap_ctx_gpu_va = 0x7E002000ULL;
    mrt_rp.first_heap_chunk_gpu_va = 0x7F000000ULL;
    mrt_rp.color_gpu_va = 0x7E080000ULL;
    mrt_rp.width = 160u; mrt_rp.height = 160u;
    mrt_rp.color_row_stride_bytes = 640u;
    mrt_rp.color_format = NM_MALI_CSF_FMT_BGRA8_UNORM;
    mrt_rp.color0_blend.color_write_mask = 0u;
    mrt_rp.color0_blend.color_write_mask_explicit = true;
    mrt_rp.extra_color_count = 1u;
    mrt_rp.extra_colors[0].format = NM_MALI_CSF_FMT_RGBA16_FLOAT;
    mrt_rp.extra_colors[0].memoryless = true;
    mrt_rp.extra_colors[0].clear_enable = true;
    mrt_rp.extra_colors[0].blend.color_write_mask = 0xFu;
    mrt_rp.extra_colors[0].blend.color_write_mask_explicit = true;
    mrt_rp.zs.enabled = true;
    mrt_rp.zs.depth_memoryless = true;
    mrt_rp.zs.stencil_memoryless = true;
    mrt_rp.zs.clear_depth_enable = true;
    mrt_rp.zs.clear_depth = 1.0f;
    mrt_rp.zs.clear_stencil_enable = true;
    mrt_rp.ds_state.depth_test_enable = true;
    mrt_rp.ds_state.depth_write_enable = true;
    mrt_rp.ds_state.depth_compare = NM_MALI_CSF_CMP_LESS_EQUAL;
    mrt_rp.ds_state.stencil_test_enable = true;
    mrt_rp.ds_state.front_compare = NM_MALI_CSF_CMP_EQUAL;
    mrt_rp.ds_state.back_compare = NM_MALI_CSF_CMP_EQUAL;
    mrt_rp.ds_state.read_mask = 0xFFu;
    mrt_rp.ds_state.write_mask = 0xFFu;
    mrt_rp.primitive = NM_MALI_CSF_PRIM_TRIANGLE_STRIP;
    mrt_rp.vertex_count = 4u; mrt_rp.instance_count = 1u;
    mrt_rp.emit_scoreboard_init = true;

    NmMaliCsfRenderPassOut mrt_out{};
    if (nm_mali_csf_emit_render_pass_cs(&sim.arena, &hw, &mrt_rp, &mrt_out) != NM_MALI_CSF_OK) {
        std::fprintf(stderr, "[FAIL] 28e: masked-RT0 + active-RT1 + Z/S emit failed: %s\n", nm_mali_csf_last_error());
        return false;
    }
    uint32_t mrt_regs[128] = {};
    const std::string dec_mrt = decode_cs_v13(sim, 0u, nullptr, 0u, nullptr,
                                              mrt_out.vt_cs_gpu_va, mrt_out.vt_cs_bytes,
                                              "28e_masked_rt0_zs", mrt_regs);
    if (dec_mrt.find("Render Target Mask: 0x3") == std::string::npos ||
        dec_mrt.find("Write Mask: 0x3") == std::string::npos ||
        dec_mrt.find("No Shader Depth Read: true") == std::string::npos ||
        dec_mrt.find("No Shader Stencil Read: true") == std::string::npos ||
        dec_mrt.find("Scissor To Bounding Box: true") == std::string::npos ||
        dec_mrt.find("Allow Forward Pixel To Kill: false") == std::string::npos) {
        std::fprintf(stderr, "[FAIL] 28e: DCD_FLAGS PanVK v13 parity mismatch in pandecode!\n%s\n", dec_mrt.c_str());
        return false;
    }

    std::printf("[PASS] 28/29 round8_dual_src_earlyzs_sparse_rt_fb_fetch: dual-src blend shader (%u B) + Force-Late earlyzs + sparse RT1 + FAU RT_CONV[0] (0x%x) + PanVK masked-RT0 DCD parity verified\n",
                bsh_size, fau_words[16]);
    return true;
}

/* Test 29: Indexed Primitive Restart (Metal implicit 0xFFFF/0xFFFFFFFF), Non-Polygon Culling Guard,
 * and Tier-2 Bindless SRT Tables 2 (Textures) & 3 (Samplers) + Descriptor Pack Helpers */
bool test_primitive_restart_line_cull_and_bindless_srt() {
    auto vs_air = build_vs_color_triangle();
    auto fs_air = build_fs_color_passthrough();
    NmMaliCompileOptions copts{};
    auto vs_comp = nm_mali_compile_air_module(vs_air.mod, vs_air.ep, copts);
    auto fs_comp = nm_mali_compile_air_module(fs_air.mod, fs_air.ep, copts);
    if (vs_comp.status != NM_MALI_OK || fs_comp.status != NM_MALI_OK) return false;

    MmapArena sim;
    if (!sim.init(0x7A000000ULL, 4u * 1024u * 1024u)) return false;
    UploadedShader vs_sh, fs_sh;
    if (upload_compiled_shader(&sim.arena, vs_comp, vs_sh) != NM_MALI_CSF_OK ||
        upload_compiled_shader(&sim.arena, fs_comp, fs_sh) != NM_MALI_CSF_OK) return false;

    void *vb0 = nullptr, *vb1 = nullptr, *ib16 = nullptr, *rt = nullptr, *heap = nullptr;
    void *tex_mem = nullptr, *bl_tex_tbl = nullptr, *bl_tex_pay = nullptr, *bl_smp_tbl = nullptr;
    uint64_t vb0_va = 0, vb1_va = 0, ib16_va = 0, rt_va = 0, heap_va = 0;
    uint64_t tex_va = 0, bl_tex_tbl_va = 0, bl_tex_pay_va = 0, bl_smp_tbl_va = 0;
    if (nm_mali_arena_alloc(&sim.arena, 128u, 64u, &vb0, &vb0_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 128u, 64u, &vb1, &vb1_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 64u, 64u, &ib16, &ib16_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 64u * 64u * 4u, 4096u, &rt, &rt_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 4096u, 4096u, &heap, &heap_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 64u * 64u * 4u, 64u, &tex_mem, &tex_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 64u, 64u, &bl_tex_tbl, &bl_tex_tbl_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 512u, 64u, &bl_tex_pay, &bl_tex_pay_va) != NM_MALI_CSF_OK ||
        nm_mali_arena_alloc(&sim.arena, 64u, 64u, &bl_smp_tbl, &bl_smp_tbl_va) != NM_MALI_CSF_OK) {
        return false;
    }

    /* Pack slot 0 = NULL, slot 1 = valid texture / sampler into Tier-2 bindless tables 2 & 3 */
    nm_mali_csf_pack_null_desc(bl_tex_tbl);
    NmMaliCsfTextureBinding tb = make_tex_2d(0u, tex_va, 64u, 64u, 256u, NM_MALI_CSF_FMT_RGBA8_UNORM);
    if (nm_mali_csf_pack_texture_desc(&tb, static_cast<uint8_t *>(bl_tex_tbl) + 32u,
                                      bl_tex_pay, bl_tex_pay_va, 512u) != NM_MALI_CSF_OK) {
        std::fprintf(stderr, "[FAIL] 29: nm_mali_csf_pack_texture_desc failed\n");
        return false;
    }
    nm_mali_csf_pack_null_desc(bl_smp_tbl);
    NmMaliCsfSamplerBinding sb{};
    sb.linear_filter = true;
    sb.clamp_to_edge = true;
    sb.normalized_coords = true;
    nm_mali_csf_pack_sampler_desc(&sb, static_cast<uint8_t *>(bl_smp_tbl) + 32u);

    NmMaliCsfHwProps hw{};
    nm_mali_csf_hw_props_violin_g925(&hw);
    NmMaliCsfBufferBinding vs_bufs[2] = {{0u, vb0_va, 128u}, {1u, vb1_va, 128u}};

    NmMaliCsfDrawCall draws[2] = {};
    /* Draw 0: Indexed TRIANGLE_STRIP -> Primitive Restart MUST be true; bindless SRT tables 2 & 3 attached */
    draws[0].vs = &vs_sh.desc; draws[0].fs = &fs_sh.desc;
    draws[0].vs_bindings.buffers = vs_bufs; draws[0].vs_bindings.buffer_count = 2u;
    draws[0].fs_bindings.bindless_tex_table_gpu_va = bl_tex_tbl_va;
    draws[0].fs_bindings.bindless_tex_table_size_bytes = 64u;
    draws[0].fs_bindings.bindless_sampler_table_gpu_va = bl_smp_tbl_va;
    draws[0].fs_bindings.bindless_sampler_table_size_bytes = 64u;
    draws[0].primitive = NM_MALI_CSF_PRIM_TRIANGLE_STRIP;
    draws[0].vertex_count = 5u; draws[0].instance_count = 1u;
    draws[0].index_type = NM_MALI_CSF_INDEX_UINT16;
    draws[0].index_buffer_gpu_va = ib16_va;
    draws[0].index_buffer_size_bytes = 64u;

    /* Draw 1: Non-indexed LINES with cull_front=cull_back=true -> Primitive Restart false & culling disabled! */
    draws[1].vs = &vs_sh.desc; draws[1].fs = &fs_sh.desc;
    draws[1].vs_bindings.buffers = vs_bufs; draws[1].vs_bindings.buffer_count = 2u;
    draws[1].primitive = NM_MALI_CSF_PRIM_LINES;
    draws[1].vertex_count = 4u; draws[1].instance_count = 1u;
    draws[1].index_type = NM_MALI_CSF_INDEX_NONE;
    draws[1].cull_front = true;
    draws[1].cull_back = true;

    NmMaliCsfRenderPass rp{};
    rp.tiler_heap_ctx_gpu_va = heap_va;
    rp.first_heap_chunk_gpu_va = 0x7B000000ULL;
    rp.color_gpu_va = rt_va;
    rp.width = 64u; rp.height = 64u;
    rp.color_row_stride_bytes = 256u;
    rp.color_format = NM_MALI_CSF_FMT_BGRA8_UNORM;
    rp.clear_color_enable = true;
    rp.draws = draws;
    rp.draw_count = 2u;
    rp.emit_scoreboard_init = true;

    NmMaliCsfRenderPassOut rp_out{};
    int32_t rc = nm_mali_csf_emit_render_pass_cs(&sim.arena, &hw, &rp, &rp_out);
    if (rc != NM_MALI_CSF_OK || rp_out.emitted_draw_count != 2u) {
        std::fprintf(stderr, "[FAIL] 29: emit rc=%d\n", rc);
        return false;
    }

    uint32_t vt_regs[128] = {};
    const std::string dec = decode_cs_v13(sim, 0u, nullptr, 0u, nullptr,
                                          rp_out.vt_cs_gpu_va, rp_out.vt_cs_bytes,
                                          "29_prim_restart_bindless", vt_regs);
    if (!check_clean_decode("29_prim_restart_bindless", dec, vt_regs)) return false;
    if (dec.find("Primitive restart: true") == std::string::npos ||
        dec.find("Primitive restart: false") == std::string::npos ||
        dec.find("Cull Front Face: true") != std::string::npos ||
        dec.find("Cull Back Face: true") != std::string::npos) {
        std::fprintf(stderr, "[FAIL] 29: primitive_restart or non-polygon cull guard mismatch in pandecode!\n%s\n",
                     dec.c_str());
        return false;
    }

    std::printf("[PASS] 29/30 primitive_restart_line_cull_and_bindless_srt: Indexed restart=true, NonIdx LINES cull=false, SRT Tables 2+3 packed & decoded clean\n");
    return true;
}

bool test_tls_core_id_range_v13() {
    NmMaliCsfHwProps hw{};
    nm_mali_csf_hw_props_violin_g925(&hw);
    if (hw.core_id_range != 27u) {
        std::fprintf(stderr, "[FAIL] 30: expected violin G925 core_id_range=27, got %u\n", hw.core_id_range);
        return false;
    }
    /* 4096 B/thread * 2048 threads/core * 27 core_id_range = 226,492,416 B (216 MiB, <= 256 MiB!) */
    const uint64_t tls_4k = nm_mali_csf_calc_tls_bytes(&hw, 4096u);
    const uint64_t exp_4k = 4096ULL * 2048ULL * 27ULL;
    if (tls_4k != exp_4k) {
        std::fprintf(stderr, "[FAIL] 30: calc_tls_bytes(4096) expected %llu, got %llu\n",
                     static_cast<unsigned long long>(exp_4k), static_cast<unsigned long long>(tls_4k));
        return false;
    }
    hw.core_id_range = 16u;
    if (nm_mali_csf_calc_tls_bytes(&hw, 512u) != 512ULL * 2048ULL * 16ULL) {
        std::fprintf(stderr, "[FAIL] 30: custom core_id_range=16 mismatch\n");
        return false;
    }
    std::printf("[PASS] 30/30 tls_core_id_range_v13: core_id_range=27 -> 4KiB TLS = %llu MiB (saved 40 MiB vs 32)\n",
                static_cast<unsigned long long>(tls_4k >> 20));
    return true;
}

bool test_m1_dummy_sampler_dual_srt_and_ep_limit() {
    MmapArena sim;
    if (!sim.init(0x7C000000ULL, 2u * 1024u * 1024u)) return false;

    NmMaliCsfHwProps hw{};
    nm_mali_csf_hw_props_violin_g925(&hw);

    /* Dummy executable code block (64B aligned, 64B zeroed Valhall NOPs/padding) */
    uint64_t code_va = 0u;
    uint8_t dummy_code[64] = {};
    if (nm_mali_arena_upload(&sim.arena, dummy_code, sizeof(dummy_code), 64u, &code_va) != NM_MALI_CSF_OK) return false;

    /* 1. Inline sampler at slot 255 MUST be rejected (slot 255 reserved for dummy sampler). */
    NmMaliCsfInlineSamplerDesc bad_is{};
    bad_is.desc_slot = NM_MALI_CSF_SRT_DUMMY_SAMPLER_SLOT;
    bad_is.max_anisotropy = 1u;
    NmMaliCsfShaderDesc bad_sh{};
    bad_sh.stage = NM_MALI_CSF_STAGE_COMPUTE;
    bad_sh.code_gpu_va = code_va;
    bad_sh.code_bytes = 64u;
    bad_sh.work_reg_count = 16u;
    bad_sh.local_size[0] = 64u; bad_sh.local_size[1] = 1u; bad_sh.local_size[2] = 1u;
    bad_sh.inline_samplers = &bad_is;
    bad_sh.inline_sampler_count = 1u;

    NmMaliCsfComputeDispatch bad_disp{};
    bad_disp.shader = &bad_sh;
    bad_disp.grid_x = 1u; bad_disp.grid_y = 1u; bad_disp.grid_z = 1u;
    NmMaliCsfStreamOut bad_out{};
    if (nm_mali_csf_emit_compute_cs(&sim.arena, &hw, &bad_disp, &bad_out) != NM_MALI_CSF_ERR_INVALID_ARG) {
        std::fprintf(stderr, "[FAIL] 31: inline sampler at slot 255 was not rejected!\n");
        return false;
    }

    /* 2. Dummy sampler at slot 255 + buffer(0) at slot 0 + inline sampler at slot 254 +
     *    BGRA8 sampled (slot 0), BGRA8 storage (slot 1), BGRA8 dual-use Table 0+Table 1 (slot 2). */
    NmMaliCsfInlineSamplerDesc ok_is{};
    ok_is.desc_slot = 254u;
    ok_is.address_s = 1u; ok_is.address_t = 1u; ok_is.address_r = 1u;
    ok_is.min_filter = 1u; ok_is.mag_filter = 1u; ok_is.mip_filter = 0u;
    ok_is.compare_func = 8u; ok_is.max_anisotropy = 1u; ok_is.lod_min = 0.0f; ok_is.lod_max = 16.0f;

    NmMaliCsfShaderDesc sh{};
    sh.stage = NM_MALI_CSF_STAGE_COMPUTE;
    sh.code_gpu_va = code_va;
    sh.code_bytes = 64u;
    sh.work_reg_count = 16u;
    sh.local_size[0] = 8u; sh.local_size[1] = 8u; sh.local_size[2] = 1u;
    sh.inline_samplers = &ok_is;
    sh.inline_sampler_count = 1u;
    sh.uses_dummy_sampler = true;
    sh.srt_max_slot1 = 3u;

    NmMaliCsfBufferBinding buf0{0u, 0x7C100000ULL, 4096u};
    NmMaliCsfTextureBinding texs[3] = {};
    texs[0] = make_tex_2d(0u, 0x7C120000ULL, 64u, 64u, 256u, NM_MALI_CSF_FMT_BGRA8_UNORM, 0u, NM_MALI_CSF_TILING_LINEAR, false);
    texs[1] = make_tex_2d(1u, 0x7C140000ULL, 64u, 64u, 256u, NM_MALI_CSF_FMT_BGRA8_UNORM, 0u, NM_MALI_CSF_TILING_LINEAR, true);
    texs[2] = make_tex_2d(2u, 0x7C160000ULL, 64u, 64u, 256u, NM_MALI_CSF_FMT_BGRA8_UNORM, 0u, NM_MALI_CSF_TILING_LINEAR, false);
    texs[2].also_storage_table1 = true;

    NmMaliCsfComputeDispatch disp{};
    disp.shader = &sh;
    disp.bindings.buffers = &buf0;
    disp.bindings.buffer_count = 1u;
    disp.bindings.textures = texs;
    disp.bindings.texture_count = 3u;
    disp.grid_x = 8u; disp.grid_y = 8u; disp.grid_z = 1u;
    disp.emit_scoreboard_init = true;

    NmMaliCsfStreamOut out{};
    int32_t rc = nm_mali_csf_emit_compute_cs(&sim.arena, &hw, &disp, &out);
    if (rc != NM_MALI_CSF_OK) {
        std::fprintf(stderr, "[FAIL] 31: emit_compute_cs rc=%d (%s)\n", rc, nm_mali_csf_last_error());
        return false;
    }

    uint32_t regs[128] = {};
    const std::string dec = decode_cs_v13(sim, 0u, nullptr, 0u, nullptr,
                                          out.cs_gpu_va, out.cs_bytes,
                                          "31_m1_dummy_sampler_dual_srt_ep_limit", regs);
    if (!check_clean_decode("31_m1_dummy_sampler_dual_srt_ep_limit", dec, regs)) return false;

    /* Verify:
     *  - RUN_COMPUTE encodes ep_limit = 16 (", #16")
     *  - Slot 0 still has Buffer (NOT clobbered by dummy sampler)
     *  - Slot 255 has Sampler with Normalized coordinates: false, Clamp integer array indices: false,
     *    Minify nearest: true, Magnify nearest: true, Mipmap mode: None, Maximum LOD: 31.000000
     *  - Table 1 emitted with storage texture descriptor (non-zero size in res_entries[1]) */
    if (!require_substrings("31_m1_dummy_sampler_dual_srt_ep_limit", dec, {
            "RUN_COMPUTE.x_axis.srt0.spd0.tsd0.fau0",
            ", #16",
            "Normalized Coordinates: false",
            "Clamp integer array indices: false",
            "Minify nearest: true",
            "Magnify nearest: true",
            "Mipmap Mode: None",
            "Maximum LOD: 31.000000",
        })) {
        return false;
    }

    /* Inspect Table 0 slot 0 (BUFFER), slot 255 (SAMPLER), and res_entries[1] (Table 1 non-null) directly in arena. */
    const uint64_t res_va = out.srt_tagged_gpu_va & ~0xFULL;
    const uint32_t *res_words = reinterpret_cast<const uint32_t *>(
        static_cast<const uint8_t *>(sim.mem) + (res_va - sim.gpu_va));
    /* Resource entry is 16 bytes (4 u32s): opaque[0..1]=address(0..55)|contains_desc(56), opaque[2..3]=size */
    const uint64_t tbl0_va = ((uint64_t(res_words[1] & 0xFFFFFFu)) << 32) | res_words[0];
    const uint32_t tbl0_sz = res_words[2];
    const uint64_t tbl1_va = ((uint64_t(res_words[5] & 0xFFFFFFu)) << 32) | res_words[4];
    const uint32_t tbl1_sz = res_words[6];
    const bool tbl0_has_desc = ((res_words[1] >> 24u) & 1u) != 0u;
    const bool tbl1_has_desc = ((res_words[5] >> 24u) & 1u) != 0u;
    if (!tbl0_has_desc || !tbl1_has_desc || tbl0_sz != 256u * 32u || tbl1_va == 0u || tbl1_sz != 3u * 32u) {
        std::fprintf(stderr, "[FAIL] 31: SRT table sizing mismatch: tbl0_sz=%u (exp 8192) tbl1_va=0x%llx tbl1_sz=%u (exp 96)\n",
                     tbl0_sz, static_cast<unsigned long long>(tbl1_va), tbl1_sz);
        return false;
    }
    const uint32_t *tbl0 = reinterpret_cast<const uint32_t *>(
        static_cast<const uint8_t *>(sim.mem) + (tbl0_va - sim.gpu_va));
    const uint32_t *tbl1 = reinterpret_cast<const uint32_t *>(
        static_cast<const uint8_t *>(sim.mem) + (tbl1_va - sim.gpu_va));
    const uint32_t slot0_type = tbl0[0] & 0xFu;          /* MALI_DESCRIPTOR_TYPE_BUFFER == 14 */
    const uint32_t slot255_type = tbl0[255u * 8u] & 0xFu; /* MALI_DESCRIPTOR_TYPE_SAMPLER == 1 */
    const uint32_t tbl1_slot2_type = tbl1[2u * 8u] & 0xFu;/* MALI_DESCRIPTOR_TYPE_TEXTURE == 2 */
    if (slot0_type == 0u || slot0_type == slot255_type || slot255_type != 1u || tbl1_slot2_type != 2u) {
        std::fprintf(stderr, "[FAIL] 31: unexpected descriptor types: slot0=%u slot255=%u tbl1_slot2=%u\n",
                     slot0_type, slot255_type, tbl1_slot2_type);
        return false;
    }

    std::printf("[PASS] 31/36 m1_dummy_sampler_dual_srt_and_ep_limit: Slot255 dummy sampler + Table1 dual storage + ep_limit=16 verified\n");
    return true;
}

bool test_m2_nonuniform_compute_fau_20_words() {
    MmapArena sim;
    if (!sim.init(0x7D000000ULL, 1024u * 1024u)) return false;

    NmMaliCsfHwProps hw{};
    nm_mali_csf_hw_props_violin_g925(&hw);

    uint64_t code_va = 0u;
    uint8_t dummy_code[64] = {};
    if (nm_mali_arena_upload(&sim.arena, dummy_code, sizeof(dummy_code), 64u, &code_va) != NM_MALI_CSF_OK) return false;

    NmMaliCsfShaderDesc sh{};
    sh.stage = NM_MALI_CSF_STAGE_COMPUTE;
    sh.code_gpu_va = code_va;
    sh.code_bytes = 64u;
    sh.work_reg_count = 16u;
    sh.fau_word_count = 20u;
    sh.driver_fau_words = 20u;
    sh.local_size[0] = 16u; sh.local_size[1] = 16u; sh.local_size[2] = 1u;

    /* Non-uniform remainder piece of a 1000x37x1 grid with 16x16x1 nominal local size */
    NmMaliCsfComputeDispatch disp{};
    disp.shader = &sh;
    disp.grid_x = 1u; disp.grid_y = 1u; disp.grid_z = 1u;
    disp.local_size_x = 8u; disp.local_size_y = 5u; disp.local_size_z = 1u;
    disp.base_wg_x = 62u; disp.base_wg_y = 2u; disp.base_wg_z = 0u;
    disp.total_grid_x = 63u; disp.total_grid_y = 3u; disp.total_grid_z = 1u;
    disp.base_global_x = 992u; disp.base_global_y = 32u; disp.base_global_z = 0u;
    disp.threads_per_grid_x = 1000u; disp.threads_per_grid_y = 37u; disp.threads_per_grid_z = 1u;
    disp.emit_scoreboard_init = true;

    NmMaliCsfStreamOut out{};
    if (nm_mali_csf_emit_compute_cs(&sim.arena, &hw, &disp, &out) != NM_MALI_CSF_OK) {
        std::fprintf(stderr, "[FAIL] 32: emit non-uniform compute failed\n");
        return false;
    }

    const uint64_t fau_slots64 = out.fau_tagged_gpu_va >> 56u;
    const uint64_t fau_va = out.fau_tagged_gpu_va & ((1ULL << 56u) - 1ULL);
    if (fau_slots64 != 10u || fau_va < sim.gpu_va) {
        std::fprintf(stderr, "[FAIL] 32: expected 10 FAU 64b slots, got %llu\n",
                     static_cast<unsigned long long>(fau_slots64));
        return false;
    }
    const uint32_t *w = reinterpret_cast<const uint32_t *>(
        static_cast<const uint8_t *>(sim.mem) + (fau_va - sim.gpu_va));
    const bool ok_nonuniform =
        (w[0] == 63u && w[1] == 3u && w[2] == 1u) &&        /* NUM_WORKGROUPS (total) */
        (w[4] == 8u && w[5] == 5u && w[6] == 1u) &&         /* WORKGROUP_SIZE (piece exact) */
        (w[8] == 62u && w[9] == 2u && w[10] == 0u) &&       /* BASE_WORKGROUP_ID */
        (w[12] == 992u && w[13] == 32u && w[14] == 0u) &&   /* BASE_GLOBAL_ID */
        (w[16] == 1000u && w[17] == 37u && w[18] == 1u);    /* THREADS_PER_GRID */
    if (!ok_nonuniform) {
        std::fprintf(stderr, "[FAIL] 32: FAU 20-word mismatch: [%u,%u,%u] [%u,%u,%u] [%u,%u,%u] [%u,%u,%u] [%u,%u,%u]\n",
                     w[0], w[1], w[2], w[4], w[5], w[6], w[8], w[9], w[10], w[12], w[13], w[14], w[16], w[17], w[18]);
        return false;
    }

    /* Uniform zero-default backward compatibility check */
    NmMaliCsfComputeDispatch uni{};
    uni.shader = &sh;
    uni.grid_x = 4u; uni.grid_y = 2u; uni.grid_z = 3u;
    uni.emit_scoreboard_init = true;
    NmMaliCsfStreamOut uout{};
    if (nm_mali_csf_emit_compute_cs(&sim.arena, &hw, &uni, &uout) != NM_MALI_CSF_OK) return false;
    const uint64_t ufau_va = uout.fau_tagged_gpu_va & ((1ULL << 56u) - 1ULL);
    const uint32_t *uw = reinterpret_cast<const uint32_t *>(
        static_cast<const uint8_t *>(sim.mem) + (ufau_va - sim.gpu_va));
    if (uw[0] != 4u || uw[1] != 2u || uw[2] != 3u ||
        uw[12] != 0u || uw[13] != 0u || uw[14] != 0u ||
        uw[16] != 64u || uw[17] != 32u || uw[18] != 3u) {
        std::fprintf(stderr, "[FAIL] 32: uniform 0-default FAU fallback mismatch: tpg=(%u,%u,%u)\n",
                     uw[16], uw[17], uw[18]);
        return false;
    }

    uint32_t regs[128] = {};
    const std::string dec = decode_cs_v13(sim, 0u, nullptr, 0u, nullptr,
                                          out.cs_gpu_va, out.cs_bytes,
                                          "32_m2_nonuniform_fau20", regs);
    if (!check_clean_decode("32_m2_nonuniform_fau20", dec, regs)) return false;

    std::printf("[PASS] 32/36 m2_nonuniform_compute_fau_20_words: 20-word FAU layout + uniform fallback verified\n");
    return true;
}

bool test_m4_lod_clamp_and_point_sprite_origin() {
    MmapArena sim;
    if (!sim.init(0x7E000000ULL, 2u * 1024u * 1024u)) return false;

    NmMaliCsfHwProps hw{};
    nm_mali_csf_hw_props_violin_g925(&hw);

    uint64_t code_va = 0u;
    uint8_t dummy_code[64] = {};
    if (nm_mali_arena_upload(&sim.arena, dummy_code, sizeof(dummy_code), 64u, &code_va) != NM_MALI_CSF_OK) return false;

    NmMaliCsfShaderDesc vs{}, fs{};
    vs.stage = NM_MALI_CSF_STAGE_VERTEX; vs.code_gpu_va = code_va; vs.code_bytes = 64u;
    vs.work_reg_count = 16u; vs.vs_idvs = true; vs.vs_writes_point_size = true;
    fs.stage = NM_MALI_CSF_STAGE_FRAGMENT; fs.code_gpu_va = code_va; fs.code_bytes = 64u;
    fs.work_reg_count = 16u; fs.fs_rt_written_mask = 1u; fs.fs_rt_written_mask_valid = true;

    NmMaliCsfSamplerBinding smp{};
    smp.sampler_index = 0u;
    smp.use_extended = true;
    smp.normalized_coords = true;
    smp.min_filter = 1u; smp.mag_filter = 1u; smp.mip_filter = 1u;
    smp.address_s = 1u; smp.address_t = 1u; smp.address_r = 1u;
    smp.compare_func = 8u; smp.max_anisotropy = 1u;
    smp.lod_min = 0.0f;
    smp.lod_max = 1.0f;

    NmMaliCsfRenderPass rp{};
    rp.vs = &vs;
    rp.fs = &fs;
    rp.fs_bindings.samplers = &smp;
    rp.fs_bindings.sampler_count = 1u;
    rp.tiler_heap_ctx_gpu_va = 0x7E100000ULL;
    rp.first_heap_chunk_gpu_va = 0x7E120000ULL;
    rp.color_gpu_va = 0x7E180000ULL;
    rp.width = 64u; rp.height = 64u;
    rp.color_row_stride_bytes = 256u;
    rp.color_format = NM_MALI_CSF_FMT_RGBA8_UNORM;
    rp.clear_color_enable = true;
    rp.primitive = NM_MALI_CSF_PRIM_POINTS;
    rp.vertex_count = 1u; rp.instance_count = 1u;
    rp.flip_viewport_y = true;
    rp.emit_scoreboard_init = true;

    NmMaliCsfRenderPassOut out{};
    if (nm_mali_csf_emit_render_pass_cs(&sim.arena, &hw, &rp, &out) != NM_MALI_CSF_OK) return false;

    uint32_t vt_regs[128] = {}, frag_regs[128] = {};
    const std::string vt_dec = decode_cs_v13(sim, 0u, nullptr, 0u, nullptr,
                                             out.vt_cs_gpu_va, out.vt_cs_bytes,
                                             "33_lod_clamp_vt", vt_regs);
    const std::string fb_dec = decode_cs_v13(sim, 0u, nullptr, 0u, nullptr,
                                             out.frag_cs_gpu_va, out.frag_cs_bytes,
                                             "33_point_origin_fb", frag_regs);
    if (!check_clean_decode("33_lod_clamp_vt", vt_dec, vt_regs)) return false;
    if (!check_clean_decode("33_point_origin_fb", fb_dec, frag_regs)) return false;
    if (!require_substrings("33_lod_clamp_vt", vt_dec, {"Minimum LOD: 0.000000", "Maximum LOD: 1.000000"})) return false;
    if (!require_substrings("33_point_origin_fb", fb_dec, {"Point sprite coord origin max Y: false"})) return false;

    std::printf("[PASS] 33/36 m4_lod_clamp_and_point_sprite_origin: LOD [0,1] + PointSpriteOriginMaxY=false verified\n");
    return true;
}

bool test_m4_occlusion_query_multidraw_v13() {
    MmapArena sim;
    if (!sim.init(0x7F000000ULL, 2u * 1024u * 1024u)) return false;

    NmMaliCsfHwProps hw{};
    nm_mali_csf_hw_props_violin_g925(&hw);

    uint64_t code_va = 0u;
    uint8_t dummy_code[64] = {};
    if (nm_mali_arena_upload(&sim.arena, dummy_code, sizeof(dummy_code), 64u, &code_va) != NM_MALI_CSF_OK) return false;

    NmMaliCsfShaderDesc vs{}, fs{}, fs_discard{};
    vs.stage = NM_MALI_CSF_STAGE_VERTEX; vs.code_gpu_va = code_va; vs.code_bytes = 64u;
    vs.work_reg_count = 16u; vs.vs_idvs = true;
    fs.stage = NM_MALI_CSF_STAGE_FRAGMENT; fs.code_gpu_va = code_va; fs.code_bytes = 64u;
    fs.work_reg_count = 16u; fs.fs_can_fpk = true; fs.fs_rt_written_mask = 1u; fs.fs_rt_written_mask_valid = true;
    fs_discard = fs;
    fs_discard.fs_can_discard = true;

    const uint64_t oq_base = 0x7F140000ULL;
    /* Negative controls: unaligned OQ VA, zero VA with active mode, invalid mode */
    {
        NmMaliCsfDrawCall bad_d{};
        bad_d.vs = &vs; bad_d.fs = &fs;
        bad_d.primitive = NM_MALI_CSF_PRIM_TRIANGLES; bad_d.vertex_count = 3u; bad_d.instance_count = 1u;
        bad_d.occlusion_mode = NM_MALI_CSF_OQ_COUNTER;
        bad_d.occlusion_query_va = oq_base + 4ULL; /* Unaligned! */

        NmMaliCsfRenderPass brp{};
        brp.tiler_heap_ctx_gpu_va = 0x7F100000ULL;
        brp.first_heap_chunk_gpu_va = 0x7F120000ULL;
        brp.color_gpu_va = 0x7F180000ULL;
        brp.width = 64u; brp.height = 64u; brp.color_row_stride_bytes = 256u;
        brp.color_format = NM_MALI_CSF_FMT_RGBA8_UNORM;
        brp.draws = &bad_d; brp.draw_count = 1u;
        NmMaliCsfRenderPassOut bout{};
        if (nm_mali_csf_emit_render_pass_cs(&sim.arena, &hw, &brp, &bout) != NM_MALI_CSF_ERR_UNALIGNED) {
            std::fprintf(stderr, "[FAIL] 34: unaligned OQ VA not rejected\n");
            return false;
        }
        bad_d.occlusion_query_va = 0ULL;
        if (nm_mali_csf_emit_render_pass_cs(&sim.arena, &hw, &brp, &bout) != NM_MALI_CSF_ERR_INVALID_ARG) {
            std::fprintf(stderr, "[FAIL] 34: zero OQ VA with COUNTER mode not rejected\n");
            return false;
        }
        bad_d.occlusion_mode = 99u;
        bad_d.occlusion_query_va = oq_base;
        if (nm_mali_csf_emit_render_pass_cs(&sim.arena, &hw, &brp, &bout) != NM_MALI_CSF_ERR_INVALID_ARG) {
            std::fprintf(stderr, "[FAIL] 34: invalid OQ mode not rejected\n");
            return false;
        }
    }

    /* 6 draws:
     *  0: COUNTER @ +0
     *  1: COUNTER @ +8
     *  2: PREDICATE @ +16
     *  3: COUNTER @ +0 (reuses +0 -> MUST NOT duplicate cs_store64 zero!)
     *  4: DISABLED @ 0
     *  5: COUNTER @ +8 with fs_discard (verifies ZS Update Operation: Force late when discard + OQ!) */
    NmMaliCsfDrawCall draws[6] = {};
    for (int i = 0; i < 6; ++i) {
        draws[i].vs = &vs;
        draws[i].fs = (i == 5) ? &fs_discard : &fs;
        draws[i].primitive = NM_MALI_CSF_PRIM_TRIANGLES;
        draws[i].vertex_count = 3u;
        draws[i].instance_count = 1u;
    }
    draws[0].occlusion_mode = NM_MALI_CSF_OQ_COUNTER;   draws[0].occlusion_query_va = oq_base + 0u;
    draws[1].occlusion_mode = NM_MALI_CSF_OQ_COUNTER;   draws[1].occlusion_query_va = oq_base + 8u;
    draws[2].occlusion_mode = NM_MALI_CSF_OQ_PREDICATE; draws[2].occlusion_query_va = oq_base + 16u;
    draws[3].occlusion_mode = NM_MALI_CSF_OQ_COUNTER;   draws[3].occlusion_query_va = oq_base + 0u;
    draws[4].occlusion_mode = NM_MALI_CSF_OQ_DISABLED;  draws[4].occlusion_query_va = 0u;
    draws[5].occlusion_mode = NM_MALI_CSF_OQ_COUNTER;   draws[5].occlusion_query_va = oq_base + 8u;

    NmMaliCsfRenderPass rp{};
    rp.tiler_heap_ctx_gpu_va = 0x7F100000ULL;
    rp.first_heap_chunk_gpu_va = 0x7F120000ULL;
    rp.color_gpu_va = 0x7F180000ULL;
    rp.width = 64u; rp.height = 64u;
    rp.color_row_stride_bytes = 256u;
    rp.color_format = NM_MALI_CSF_FMT_RGBA8_UNORM;
    rp.clear_color_enable = true;
    rp.draws = draws;
    rp.draw_count = 6u;
    rp.emit_scoreboard_init = true;

    NmMaliCsfRenderPassOut out{};
    int32_t rc = nm_mali_csf_emit_render_pass_cs(&sim.arena, &hw, &rp, &out);
    if (rc != NM_MALI_CSF_OK) {
        std::fprintf(stderr, "[FAIL] 34: emit_render_pass_cs failed rc=%d\n", rc);
        return false;
    }

    uint32_t vt_regs[128] = {}, fb_regs[128] = {};
    const std::string vt_dec = decode_cs_v13(sim, 0u, nullptr, 0u, nullptr,
                                             out.vt_cs_gpu_va, out.vt_cs_bytes,
                                             "34_oq_vt", vt_regs);
    const std::string fb_dec = decode_cs_v13(sim, 0u, nullptr, 0u, nullptr,
                                             out.frag_cs_gpu_va, out.frag_cs_bytes,
                                             "34_oq_fb", fb_regs);
    if (!check_clean_decode("34_oq_vt", vt_dec, vt_regs)) return false;
    if (!check_clean_decode("34_oq_fb", fb_dec, fb_regs)) return false;

    if (!require_substrings("34_oq_vt", vt_dec, {
            "Occlusion Query: Counter",
            "Occlusion Query: Predicate",
            "Occlusion Query: Disabled",
            "Occlusion: 7f140000",
            "Occlusion: 7f140008",
            "Occlusion: 7f140010",
            "Occlusion: 0\n",
            "ZS Update Operation: Force Late",
            "Allow Forward Pixel To Be Killed: false",
        })) {
        return false;
    }

    /* Count STORE_MULTIPLE in frag_cs: MUST be exactly 3 (distinct +0, +8, +16) before RUN_FRAGMENT,
     * followed by post-pass FLUSH_CACHE2! */
    auto count_substr = [](const std::string &hay, const char *needle) -> size_t {
        size_t cnt = 0u, pos = 0u;
        const size_t nlen = std::strlen(needle);
        while ((pos = hay.find(needle, pos)) != std::string::npos) {
            ++cnt;
            pos += nlen;
        }
        return cnt;
    };
    const size_t store_cnt = count_substr(fb_dec, "STORE_MULTIPLE");
    const size_t run_frag_pos = fb_dec.find("RUN_FRAGMENT");
    const size_t last_store_pos = fb_dec.rfind("STORE_MULTIPLE");
    const size_t flush_pos = fb_dec.find("FLUSH_CACHE2.clean_invalidate_l2.clean_invalidate_lsc.invalidate_other");
    if (store_cnt != 3u || run_frag_pos == std::string::npos || last_store_pos == std::string::npos ||
        last_store_pos > run_frag_pos || flush_pos == std::string::npos || flush_pos < run_frag_pos) {
        std::fprintf(stderr, "[FAIL] 34: frag OQ clear/flush ordering failed: store_cnt=%zu last_store=%zu run_frag=%zu flush=%zu\n%s\n",
                     store_cnt, last_store_pos, run_frag_pos, flush_pos, fb_dec.c_str());
        return false;
    }

    /* Also verify unified batch CS with OQ decodes cleanly */
    NmMaliCsfBatchOp bop{};
    bop.kind = NM_MALI_CSF_BATCH_RENDER_PASS;
    bop.u.render_pass = &rp;
    NmMaliCsfBatchParams bp{};
    bp.ops = &bop; bp.op_count = 1u;
    bp.tiler_heap_ctx_gpu_va = rp.tiler_heap_ctx_gpu_va;
    bp.emit_scoreboard_init = true;
    NmMaliCsfBatchOut bout{};
    if (nm_mali_csf_emit_batch_cs(&sim.arena, &hw, &bp, &bout) != NM_MALI_CSF_OK) return false;
    uint32_t b_regs[128] = {};
    const std::string b_dec = decode_cs_v13(sim, 0u, nullptr, 0u, nullptr,
                                            bout.cs_gpu_va, bout.cs_bytes,
                                            "34_oq_batch", b_regs);
    if (!check_clean_decode("34_oq_batch", b_dec, b_regs)) return false;
    if (count_substr(b_dec, "STORE_MULTIPLE") != 3u ||
        b_dec.find("FLUSH_CACHE2.clean_invalidate_l2.clean_invalidate_lsc.invalidate_other") == std::string::npos) {
        std::fprintf(stderr, "[FAIL] 34: batch OQ clear/flush mismatch\n");
        return false;
    }

    std::printf("[PASS] 34/36 m4_occlusion_query_multidraw_v13: 3 distinct cs_store64 clears + IDVS.OQ + Counter/Predicate/Disabled + lateZS + post-flush verified\n");
    return true;
}

bool test_m5_skip_pre_flush_and_mipmap_descriptors() {
    MmapArena sim;
    if (!sim.init(0x80000000ULL, 2u * 1024u * 1024u)) return false;

    NmMaliCsfHwProps hw{};
    nm_mali_csf_hw_props_violin_g925(&hw);

    uint64_t code_va = 0u;
    uint8_t dummy_code[64] = {};
    if (nm_mali_arena_upload(&sim.arena, dummy_code, sizeof(dummy_code), 64u, &code_va) != NM_MALI_CSF_OK) return false;

    NmMaliCsfShaderDesc sh{};
    sh.stage = NM_MALI_CSF_STAGE_COMPUTE;
    sh.code_gpu_va = code_va; sh.code_bytes = 64u;
    sh.work_reg_count = 16u;
    sh.local_size[0] = 8u; sh.local_size[1] = 8u; sh.local_size[2] = 1u;

    /* 1. Batch skip_pre_flush: 4 sibling sub-grid pieces -> intra_flush_count == 0;
     *    followed by 1 dependent mip-level op (skip_pre_flush=false) -> intra_flush_count == 1! */
    NmMaliCsfComputeDispatch disps[5] = {};
    NmMaliCsfBatchOp bops[5] = {};
    for (int i = 0; i < 5; ++i) {
        disps[i].shader = &sh;
        disps[i].grid_x = 2u; disps[i].grid_y = 2u; disps[i].grid_z = 1u;
        bops[i].kind = NM_MALI_CSF_BATCH_COMPUTE;
        bops[i].u.compute = &disps[i];
        bops[i].skip_pre_flush = (i >= 1 && i <= 3);
    }
    NmMaliCsfBatchParams bp{};
    bp.ops = bops; bp.op_count = 5u; bp.emit_scoreboard_init = true;
    NmMaliCsfBatchOut bout{};
    if (nm_mali_csf_emit_batch_cs(&sim.arena, &hw, &bp, &bout) != NM_MALI_CSF_OK) return false;
    if (bout.compute_op_count != 5u || bout.intra_flush_count != 1u) {
        std::fprintf(stderr, "[FAIL] 35: skip_pre_flush expected 1 flush, got %u\n", bout.intra_flush_count);
        return false;
    }
    uint32_t regs[128] = {};
    const std::string dec0 = decode_cs_v13(sim, 0u, nullptr, 0u, nullptr,
                                           bout.cs_gpu_va, bout.cs_bytes,
                                           "35_skip_pre_flush", regs);
    if (!check_clean_decode("35_skip_pre_flush", dec0, regs)) return false;

    /* 2. Mipmap single-level/single-slice 2D sampled + storage descriptors across RGBA8, RGBA8_sRGB,
     *    BGRA8, RGBA16_FLOAT, R32_FLOAT, NPOT 33x17, and Cube 6 faces (view_dim_override=2D). */
    const uint32_t fmts[] = {
        NM_MALI_CSF_FMT_RGBA8_UNORM,
        NM_MALI_CSF_FMT_RGBA8_SRGB,
        NM_MALI_CSF_FMT_BGRA8_UNORM,
        NM_MALI_CSF_FMT_RGBA16_FLOAT,
        NM_MALI_CSF_FMT_R32_FLOAT,
    };
    NmMaliCsfSamplerBinding smp{};
    smp.sampler_index = 0u;
    smp.use_extended = true;
    smp.normalized_coords = true;
    smp.min_filter = 1u; smp.mag_filter = 1u; smp.mip_filter = 0u;
    smp.address_s = 1u; smp.address_t = 1u; smp.address_r = 1u;
    smp.compare_func = 8u; smp.max_anisotropy = 1u;
    smp.lod_min = 0.0f; smp.lod_max = 0.0f;

    for (uint32_t fi = 0u; fi < 5u; ++fi) {
        const bool is_cube = (fi == 4u);
        const uint32_t w = (fi == 3u) ? 33u : 32u;
        const uint32_t h = (fi == 3u) ? 17u : 32u;
        const uint32_t dim = is_cube ? NM_MALI_CSF_TEX_CUBE : NM_MALI_CSF_TEX_2D;
        const uint32_t arr = is_cube ? 6u : 1u;
        const uint32_t face = is_cube ? 5u : 0u;

        NmMaliCsfTextureBinding tbs[2] = {};
        for (int k = 0; k < 2; ++k) {
            tbs[k].tex_index = static_cast<uint32_t>(k);
            tbs[k].gpu_va = 0x80100000ULL;
            tbs[k].width = w; tbs[k].height = h;
            tbs[k].format = fmts[fi];
            tbs[k].tiling = NM_MALI_CSF_TILING_LINEAR;
            tbs[k].is_storage = (k == 1);
            tbs[k].tex_dim = dim;
            tbs[k].array_size = arr;
            tbs[k].mipmap_levels = 4u;
            tbs[k].view_dim_override = true;
            tbs[k].view_dim = NM_MALI_CSF_TEX_2D;
            tbs[k].first_level = static_cast<uint32_t>(k); /* src=lvl 0, dst=lvl 1 */
            tbs[k].level_count = 1u;
            tbs[k].first_layer = face;
            tbs[k].layer_count = 1u;
        }
        NmMaliCsfComputeDispatch md{};
        md.shader = &sh;
        md.bindings.textures = tbs; md.bindings.texture_count = 2u;
        md.bindings.samplers = &smp; md.bindings.sampler_count = 1u;
        md.grid_x = 4u; md.grid_y = 4u; md.grid_z = 1u;
        md.emit_scoreboard_init = true;
        NmMaliCsfStreamOut mout{};
        int32_t mrc = nm_mali_csf_emit_compute_cs(&sim.arena, &hw, &md, &mout);
        if (mrc != NM_MALI_CSF_OK) {
            std::fprintf(stderr, "[FAIL] 35: mipmap desc fmt idx=%u failed rc=%d (%s)\n",
                         fi, mrc, nm_mali_csf_last_error());
            return false;
        }
        uint32_t mregs[128] = {};
        const std::string mdec = decode_cs_v13(sim, 0u, nullptr, 0u, nullptr,
                                               mout.cs_gpu_va, mout.cs_bytes,
                                               "35_mip_fmt_" + std::to_string(fi), mregs);
        if (!check_clean_decode("35_mip_fmt", mdec, mregs)) return false;
    }

    std::printf("[PASS] 35/36 m5_skip_pre_flush_and_mipmap_descriptors: skip_pre_flush + RGBA8/sRGB/BGRA8/RGBA16F(NPOT)/R32F(Cube face 5) mip descriptors verified\n");
    return true;
}

bool test_m5_mipmap_downsample_2d_kernel_compile_and_pandecode() {
    MmapArena sim;
    if (!sim.init(0x81000000ULL, 2u * 1024u * 1024u)) return false;

    NmMaliCsfHwProps hw{};
    nm_mali_csf_hw_props_violin_g925(&hw);

    auto built = nm::mali::blit_kernels::build_cs_mipmap_downsample_2d();
    NmMaliCompileOptions copts{};
    NmMaliCompileResult comp = nm_mali_compile_air_module(built.mod, built.ep, copts);
    if (comp.status != NM_MALI_OK || comp.valhall_bytes.empty()) {
        std::fprintf(stderr, "[FAIL] 36: build_cs_mipmap_downsample_2d compile failed status=%d err=%s\n",
                     comp.status, comp.error_detail.c_str());
        return false;
    }
    if ((comp.reflection.sampled_tex_mask[0] & (1ULL << 0)) == 0ULL ||
        (comp.reflection.storage_tex_mask[0] & (1ULL << 1)) == 0ULL ||
        (comp.reflection.storage_tex_mask[0] & (1ULL << 0)) != 0ULL) {
        std::fprintf(stderr, "[FAIL] 36: unexpected reflection tex masks sampled=0x%llx storage=0x%llx\n",
                     static_cast<unsigned long long>(comp.reflection.sampled_tex_mask[0]),
                     static_cast<unsigned long long>(comp.reflection.storage_tex_mask[0]));
        return false;
    }

    UploadedShader sh{};
    if (upload_compiled_shader(&sim.arena, comp, sh) != NM_MALI_CSF_OK) return false;

    nm::mali::blit_kernels::NmBlitMipDownsampleParams prm{16u, 8u, 1.0f / 16.0f, 1.0f / 8.0f};
    uint64_t prm_va = 0u;
    if (nm_mali_arena_upload(&sim.arena, &prm, sizeof(prm), 64u, &prm_va) != NM_MALI_CSF_OK) return false;

    NmMaliCsfBufferBinding buf0{0u, prm_va, sizeof(prm)};
    NmMaliCsfTextureBinding tbs[2] = {};
    for (int k = 0; k < 2; ++k) {
        tbs[k].tex_index = static_cast<uint32_t>(k);
        tbs[k].gpu_va = 0x81100000ULL;
        tbs[k].width = 33u; tbs[k].height = 17u;
        tbs[k].format = NM_MALI_CSF_FMT_RGBA16_FLOAT;
        tbs[k].tiling = NM_MALI_CSF_TILING_LINEAR;
        tbs[k].is_storage = (k == 1);
        tbs[k].tex_dim = NM_MALI_CSF_TEX_2D;
        tbs[k].array_size = 1u;
        tbs[k].mipmap_levels = 5u;
        tbs[k].view_dim_override = true;
        tbs[k].view_dim = NM_MALI_CSF_TEX_2D;
        tbs[k].first_level = static_cast<uint32_t>(k);
        tbs[k].level_count = 1u;
        tbs[k].first_layer = 0u;
        tbs[k].layer_count = 1u;
    }
    NmMaliCsfSamplerBinding smp{};
    smp.sampler_index = 0u;
    smp.use_extended = true;
    smp.normalized_coords = true;
    smp.min_filter = 1u; smp.mag_filter = 1u; smp.mip_filter = 0u;
    smp.address_s = 1u; smp.address_t = 1u; smp.address_r = 1u;
    smp.compare_func = 8u; smp.max_anisotropy = 1u;
    smp.lod_min = 0.0f; smp.lod_max = 0.0f;

    NmMaliCsfComputeDispatch disp{};
    disp.shader = &sh.desc;
    disp.bindings.buffers = &buf0; disp.bindings.buffer_count = 1u;
    disp.bindings.textures = tbs; disp.bindings.texture_count = 2u;
    disp.bindings.samplers = &smp; disp.bindings.sampler_count = 1u;
    disp.grid_x = 2u; disp.grid_y = 1u; disp.grid_z = 1u;
    disp.emit_scoreboard_init = true;

    NmMaliCsfStreamOut out{};
    int32_t rc = nm_mali_csf_emit_compute_cs(&sim.arena, &hw, &disp, &out);
    if (rc != NM_MALI_CSF_OK) {
        std::fprintf(stderr, "[FAIL] 36: emit_compute_cs rc=%d\n", rc);
        return false;
    }

    uint32_t regs[128] = {};
    const std::string dec = decode_cs_v13(sim, 0u, nullptr, 0u, nullptr,
                                          out.cs_gpu_va, out.cs_bytes,
                                          "36_mipmap_downsample_2d", regs);
    if (!check_clean_decode("36_mipmap_downsample_2d", dec, regs)) return false;
    if (!require_substrings("36_mipmap_downsample_2d", dec, {"TEX_SINGLE", "LEA_TEX", "ST_CVT"})) {
        return false;
    }

    std::printf("[PASS] 36/37 m5_mipmap_downsample_2d_kernel: AIR->Valhall (%uB, TEX_SINGLE+LEA_TEX+ST_CVT) RGBA16F NPOT 33x17 pandecoded clean\n",
                comp.reflection.binary_bytes);
    return true;
}

static bool test_g1_gles_viewport_origin_provoking_restart() {
    MmapArena sim;
    if (!sim.init(0x82000000ULL, 16u * 1024u * 1024u)) return false;

    NmMaliCsfHwProps hw{};
    nm_mali_csf_hw_props_violin_g925(&hw);
    auto vs_src = build_vs_tex_triangle();
    auto fs_src = build_fs_tex_fp16_deriv();
    NmMaliCompileOptions copts{};
    auto vs_comp = nm_mali_compile_air_module(vs_src.mod, vs_src.ep, copts);
    auto fs_comp = nm_mali_compile_air_module(fs_src.mod, fs_src.ep, copts);
    if (vs_comp.status != NM_MALI_OK || fs_comp.status != NM_MALI_OK) return false;
    UploadedShader vs_u, fs_u;
    if (upload_compiled_shader(&sim.arena, vs_comp, vs_u) != NM_MALI_CSF_OK ||
        upload_compiled_shader(&sim.arena, fs_comp, fs_u) != NM_MALI_CSF_OK) return false;
    vs_u.desc.driver_fau_words = 16u;
    vs_u.desc.fau_word_count = 16u;

    uint16_t indices[3] = {0u, 1u, 2u};
    uint64_t ib_va = 0u;
    if (nm_mali_arena_upload(&sim.arena, indices, sizeof(indices), 64u, &ib_va) != NM_MALI_CSF_OK) return false;

    /* Pass 1: negative vp_height = -128, vp_oy = 128 + point_coord_y_flip=true + provoking_vertex_last=true + disable_primitive_restart=true */
    NmMaliCsfDrawCall draws[2] = {};
    draws[0].vs = &vs_u.desc;
    draws[0].fs = &fs_u.desc;
    draws[0].primitive = NM_MALI_CSF_PRIM_TRIANGLES;
    draws[0].vertex_count = 3u;
    draws[0].instance_count = 1u;
    draws[0].index_type = NM_MALI_CSF_INDEX_UINT16;
    draws[0].index_buffer_gpu_va = ib_va;
    draws[0].index_buffer_size_bytes = sizeof(indices);
    draws[0].use_custom_viewport = true;
    draws[0].vp_origin_x = 0.0f;
    draws[0].vp_origin_y = 128.0f;
    draws[0].vp_width = 128.0f;
    draws[0].vp_height = -128.0f;
    draws[0].vp_znear = 0.0f;
    draws[0].vp_zfar = 1.0f;
    draws[0].disable_primitive_restart = true;

    /* Draw 1: disable_viewport_transform=true (glBlitFramebuffer) + default primitive restart ON */
    draws[1] = draws[0];
    draws[1].disable_viewport_transform = true;
    draws[1].disable_primitive_restart = false;

    NmMaliCsfRenderPass rp{};
    rp.tiler_heap_ctx_gpu_va = 0x7E002000ULL;
    rp.first_heap_chunk_gpu_va = 0x7F000000ULL;
    rp.color_gpu_va = 0x7E080000ULL;
    rp.width = 128u; rp.height = 128u;
    rp.color_row_stride_bytes = 512u;
    rp.color_format = NM_MALI_CSF_FMT_BGRA8_UNORM;
    rp.clear_color_enable = true;
    rp.flip_viewport_y = true;
    rp.point_coord_y_flip = true;
    rp.provoking_vertex_last = true;
    rp.draws = draws;
    rp.draw_count = 2u;
    rp.emit_scoreboard_init = true;

    NmMaliCsfRenderPassOut out{};
    if (nm_mali_csf_emit_render_pass_cs(&sim.arena, &hw, &rp, &out) != NM_MALI_CSF_OK) {
        std::fprintf(stderr, "[FAIL] 37: G1 render pass emit failed: %s\n", nm_mali_csf_last_error());
        return false;
    }

    /* Check Draw 0 VS FAU: flip_viewport_y=true + vp_h=-128 -> scale=(+64, +64, 1), offset=(+64, +64, 0) */
    const uint64_t fau0_va = out.vs_fau_tagged_gpu_va & 0x00FFFFFFFFFFFFFFULL;
    const float *fau0 = reinterpret_cast<const float *>(
        static_cast<const uint8_t *>(sim.mem) + (fau0_va - sim.gpu_va));
    if (std::fabs(fau0[0] - 64.0f) > 1e-4f || std::fabs(fau0[1] - 64.0f) > 1e-4f ||
        std::fabs(fau0[2] - 1.0f) > 1e-4f || std::fabs(fau0[4] - 64.0f) > 1e-4f ||
        std::fabs(fau0[5] - 64.0f) > 1e-4f || std::fabs(fau0[6] - 0.0f) > 1e-4f) {
        std::fprintf(stderr, "[FAIL] 37: negative vp_height FAU mismatch: scale=(%.2f,%.2f,%.2f) off=(%.2f,%.2f,%.2f)\n",
                     fau0[0], fau0[1], fau0[2], fau0[4], fau0[5], fau0[6]);
        return false;
    }

    /* Check Draw 1 VS FAU separately with single-draw disable_viewport_transform=true */
    NmMaliCsfRenderPass rp_id = rp;
    rp_id.draws = &draws[1];
    rp_id.draw_count = 1u;
    NmMaliCsfRenderPassOut out_id{};
    if (nm_mali_csf_emit_render_pass_cs(&sim.arena, &hw, &rp_id, &out_id) != NM_MALI_CSF_OK) {
        std::fprintf(stderr, "[FAIL] 37: identity viewport emit failed\n");
        return false;
    }
    const uint64_t fau1_va = out_id.vs_fau_tagged_gpu_va & 0x00FFFFFFFFFFFFFFULL;
    const float *fau1 = reinterpret_cast<const float *>(
        static_cast<const uint8_t *>(sim.mem) + (fau1_va - sim.gpu_va));
    if (std::fabs(fau1[0] - 1.0f) > 1e-4f || std::fabs(fau1[1] - 1.0f) > 1e-4f ||
        std::fabs(fau1[2] - 1.0f) > 1e-4f || std::fabs(fau1[4] - 0.0f) > 1e-4f ||
        std::fabs(fau1[5] - 0.0f) > 1e-4f || std::fabs(fau1[6] - 0.0f) > 1e-4f) {
        std::fprintf(stderr, "[FAIL] 37: disable_viewport_transform FAU mismatch: scale=(%.2f,%.2f,%.2f) off=(%.2f,%.2f,%.2f)\n",
                     fau1[0], fau1[1], fau1[2], fau1[4], fau1[5], fau1[6]);
        return false;
    }

    uint32_t vt_regs[128] = {}, fg_regs[128] = {};
    const std::string vt_dec = decode_cs_v13(sim, 0u, nullptr, 0u, nullptr,
                                             out.vt_cs_gpu_va, out.vt_cs_bytes, "37_g1_vt", vt_regs);
    const std::string fg_dec = decode_cs_v13(sim, 0u, nullptr, 0u, nullptr,
                                             out.frag_cs_gpu_va, out.frag_cs_bytes, "37_g1_frag", fg_regs);
    if (!check_clean_decode("37_g1_vt", vt_dec, vt_regs)) return false;
    if (!check_clean_decode("37_g1_frag", fg_dec, fg_regs)) return false;
    if (!require_substrings("37_g1_vt", vt_dec, {
            "First provoking vertex: false",
            "Primitive restart: false",
            "Primitive restart: true"})) return false;
    if (!require_substrings("37_g1_frag", fg_dec, {
            "Point sprite coord origin max Y: true",
            "First provoking vertex: false"})) return false;
    /* Verify MALI_VIEWPORT clip box is [0,127]x[0,127] (NOT inverted or dropped!) */
    if (vt_dec.find("Minimum Y: 0") == std::string::npos ||
        vt_dec.find("Maximum Y: 127") == std::string::npos) {
        std::fprintf(stderr, "[FAIL] 37: negative vp_height MALI_VIEWPORT clip box not [0..127]\n");
        return false;
    }

    std::printf("[PASS] 37/38 g1_gles_viewport_origin_provoking_restart: negative vp_height (+64/+64, [0..127]) + identity vp + point_coord_y_flip + provoking_vertex_last + primitive_restart toggle verified\n");
    return true;
}

/* Test 38: Wave-3 G-A (opengl_mode_enabled depth bounds), G-B (in-place Y-flip u32/u8 kernels),
 * and G-D (NM_MALI_CSF_FMT_A1BGR5_UNORM layout + MALI_A1_BGR5_UNORM ABGR descriptor packing) */
static bool test_wave3_gles_depth_bounds_yflip_and_a1bgr5() {
    MmapArena sim;
    if (!sim.init(0x83000000ULL, 16u * 1024u * 1024u)) return false;

    NmMaliCsfHwProps hw{};
    nm_mali_csf_hw_props_violin_g925(&hw);

    /* 38a. G-D: NM_MALI_CSF_FMT_A1BGR5_UNORM bpp, non-AFBC guard, layout_ex, bindless + SRT descriptor */
    if (nm_mali_csf_format_bpp(NM_MALI_CSF_FMT_A1BGR5_UNORM) != 2u) {
        std::fprintf(stderr, "[FAIL] 38a: A1BGR5_UNORM bpp != 2\n");
        return false;
    }
    if (nm_mali_csf_format_supports_afbc(NM_MALI_CSF_FMT_A1BGR5_UNORM)) {
        std::fprintf(stderr, "[FAIL] 38a: A1BGR5_UNORM must not claim AFBC support\n");
        return false;
    }
    NmMaliCsfImageLayoutEx a1_ex{};
    if (nm_mali_csf_query_image_layout_ex(NM_MALI_CSF_FMT_A1BGR5_UNORM, NM_MALI_CSF_TEX_2D,
                                          4u, 4u, 1u, 1u, 1u, 1u, NM_MALI_CSF_TILING_LINEAR, &a1_ex) != NM_MALI_CSF_OK ||
        a1_ex.block_bytes != 2u || a1_ex.mips[0].row_stride_bytes < 8u || a1_ex.total_bytes < 32u) {
        std::fprintf(stderr, "[FAIL] 38a: A1BGR5_UNORM linear layout_ex invalid\n");
        return false;
    }
    NmMaliCsfImageLayoutEx a1_afbc{};
    if (nm_mali_csf_query_image_layout_ex(NM_MALI_CSF_FMT_A1BGR5_UNORM, NM_MALI_CSF_TEX_2D,
                                          64u, 64u, 1u, 1u, 1u, 1u, NM_MALI_CSF_TILING_AFBC_16X16, &a1_afbc) != NM_MALI_CSF_ERR_UNSUPPORTED) {
        std::fprintf(stderr, "[FAIL] 38a: A1BGR5_UNORM AFBC must be rejected\n");
        return false;
    }

    uint32_t bindless_desc[8] = {};
    uint8_t bindless_pay[256] = {};
    NmMaliCsfTextureBinding a1_tb = make_tex_2d(0u, 0x83100000ULL, 4u, 4u, a1_ex.mips[0].row_stride_bytes,
                                                NM_MALI_CSF_FMT_A1BGR5_UNORM, 0u, NM_MALI_CSF_TILING_LINEAR, false);
    if (nm_mali_csf_pack_texture_desc(&a1_tb, bindless_desc, bindless_pay, 0x83180000ULL, sizeof(bindless_pay)) != NM_MALI_CSF_OK) {
        std::fprintf(stderr, "[FAIL] 38a: bindless pack_texture_desc for A1BGR5_UNORM failed\n");
        return false;
    }
    const uint32_t expected_fmt22 = 0u | (66u << 12u); /* MALI_RGB_COMPONENT_ORDER_RGBA | (MALI_A1_BGR5_UNORM << 12) */
    const uint32_t packed_fmt22 = (bindless_desc[0] >> 10u) & 0x3FFFFFu;
    if (packed_fmt22 != expected_fmt22) {
        std::fprintf(stderr, "[FAIL] 38a: bindless A1BGR5 word0 fmt22=0x%x != expected 0x%x\n",
                     packed_fmt22, expected_fmt22);
        return false;
    }

    /* 38b. G-A + G-D in render pass: opengl_mode_enabled depth bounds across all 5 cases + A1BGR5 sampled tex */
    auto vs_src = build_vs_tex_triangle();
    auto fs_src = build_fs_tex_fp16_deriv();
    NmMaliCompileOptions copts{};
    auto vs_comp = nm_mali_compile_air_module(vs_src.mod, vs_src.ep, copts);
    auto fs_comp = nm_mali_compile_air_module(fs_src.mod, fs_src.ep, copts);
    if (vs_comp.status != NM_MALI_OK || fs_comp.status != NM_MALI_OK) return false;
    UploadedShader vs_u, fs_u;
    if (upload_compiled_shader(&sim.arena, vs_comp, vs_u) != NM_MALI_CSF_OK ||
        upload_compiled_shader(&sim.arena, fs_comp, fs_u) != NM_MALI_CSF_OK) return false;
    vs_u.desc.driver_fau_words = 16u;
    vs_u.desc.fau_word_count = 16u;

    NmMaliCsfSamplerBinding smp{};
    smp.sampler_index = 0u; smp.linear_filter = false; smp.clamp_to_edge = true; smp.normalized_coords = true;

    struct DepthCase {
        const char *tag;
        bool gl_mode;
        float zn;
        float zf;
        const char *want_min;
        const char *want_max;
    };
    const DepthCase cases[] = {
        {"38b_gl_std",      true,  0.5f, 1.0f, "Min Depth: 0.000000", "Max Depth: 1.000000"},
        {"38b_gl_sub",      true,  0.5f, 0.8f, "Min Depth: 0.200000", "Max Depth: 0.800000"},
        {"38b_gl_rev",      true,  0.5f, 0.0f, "Min Depth: 0.000000", "Max Depth: 1.000000"},
        {"38b_gl_clear",    true,  0.0f, 1.0f, "Min Depth: 0.000000", "Max Depth: 1.000000"},
        {"38b_gl_revclear", true,  1.0f, 0.0f, "Min Depth: 0.000000", "Max Depth: 1.000000"},
        {"38b_mtl_default", false, 0.5f, 1.0f, "Min Depth: 0.500000", "Max Depth: 1.000000"},
    };
    for (const auto &c : cases) {
        NmMaliCsfDrawCall dc{};
        dc.vs = &vs_u.desc;
        dc.fs = &fs_u.desc;
        dc.fs_bindings.textures = &a1_tb;
        dc.fs_bindings.texture_count = 1u;
        dc.fs_bindings.samplers = &smp;
        dc.fs_bindings.sampler_count = 1u;
        dc.primitive = NM_MALI_CSF_PRIM_TRIANGLES;
        dc.vertex_count = 3u;
        dc.instance_count = 1u;
        dc.use_custom_viewport = true;
        dc.vp_origin_x = 0.0f; dc.vp_origin_y = 64.0f;
        dc.vp_width = 64.0f; dc.vp_height = -64.0f;
        dc.vp_znear = c.zn; dc.vp_zfar = c.zf;

        NmMaliCsfRenderPass rp{};
        rp.tiler_heap_ctx_gpu_va = 0x83002000ULL;
        rp.first_heap_chunk_gpu_va = 0x84000000ULL;
        rp.color_gpu_va = 0x83080000ULL;
        rp.width = 64u; rp.height = 64u;
        rp.color_row_stride_bytes = 256u;
        rp.color_format = NM_MALI_CSF_FMT_BGRA8_UNORM;
        rp.clear_color_enable = true;
        rp.flip_viewport_y = true;
        rp.opengl_mode_enabled = c.gl_mode;
        rp.draws = &dc;
        rp.draw_count = 1u;
        rp.emit_scoreboard_init = true;

        NmMaliCsfRenderPassOut out{};
        if (nm_mali_csf_emit_render_pass_cs(&sim.arena, &hw, &rp, &out) != NM_MALI_CSF_OK) {
            std::fprintf(stderr, "[FAIL] %s: emit_render_pass_cs failed: %s\n", c.tag, nm_mali_csf_last_error());
            return false;
        }
        uint32_t vt_regs[128] = {}, fg_regs[128] = {};
        const std::string vt_dec = decode_cs_v13(sim, 0u, nullptr, 0u, nullptr,
                                                 out.vt_cs_gpu_va, out.vt_cs_bytes, c.tag, vt_regs);
        const std::string fg_tag = std::string(c.tag) + "_frag";
        const std::string fg_dec = decode_cs_v13(sim, 0u, nullptr, 0u, nullptr,
                                                 out.frag_cs_gpu_va, out.frag_cs_bytes, fg_tag.c_str(), fg_regs);
        if (!check_clean_decode(c.tag, vt_dec, vt_regs)) return false;
        if (!check_clean_decode(fg_tag.c_str(), fg_dec, fg_regs)) return false;
        if (!require_substrings(c.tag, vt_dec, {c.want_min, c.want_max, "Format (v7): A1 BGR5 UNORM RGBA"})) {
            return false;
        }
    }

    /* 38c. G-B: Compile & pandecode build_cs_yflip_inplace_u32() and build_cs_yflip_inplace_u8() */
    for (int mode = 0; mode < 2; ++mode) {
        auto built = (mode == 0) ? nm::mali::blit_kernels::build_cs_yflip_inplace_u32()
                                 : nm::mali::blit_kernels::build_cs_yflip_inplace_u8();
        NmMaliCompileResult comp = nm_mali_compile_air_module(built.mod, built.ep, copts);
        if (comp.status != NM_MALI_OK || comp.valhall_bytes.empty()) {
            std::fprintf(stderr, "[FAIL] 38c: yflip kernel mode=%d compile failed: %s\n",
                         mode, comp.error_detail.c_str());
            return false;
        }
        UploadedShader sh{};
        if (upload_compiled_shader(&sim.arena, comp, sh) != NM_MALI_CSF_OK) return false;
        nm::mali::blit_kernels::NmBlitYFlipParams prm{
            mode == 0 ? 64u : 5u,
            64u,
            mode == 0 ? 64u : 64u,
            32u,
        };
        uint64_t prm_va = 0u;
        if (nm_mali_arena_upload(&sim.arena, &prm, sizeof(prm), 64u, &prm_va) != NM_MALI_CSF_OK) return false;
        NmMaliCsfBufferBinding bufs[2] = {
            {0u, 0x83200000ULL, 64u * 256u},
            {1u, prm_va, sizeof(prm)},
        };
        NmMaliCsfComputeDispatch disp{};
        disp.shader = &sh.desc;
        disp.bindings.buffers = bufs;
        disp.bindings.buffer_count = 2u;
        disp.grid_x = (prm.width_elems + 7u) / 8u;
        disp.grid_y = (prm.half_height + 7u) / 8u;
        disp.grid_z = 1u;
        disp.emit_scoreboard_init = true;

        NmMaliCsfStreamOut out{};
        if (nm_mali_csf_emit_compute_cs(&sim.arena, &hw, &disp, &out) != NM_MALI_CSF_OK) {
            std::fprintf(stderr, "[FAIL] 38c: yflip emit_compute_cs mode=%d failed\n", mode);
            return false;
        }
        uint32_t regs[128] = {};
        const char *tag = (mode == 0) ? "38c_yflip_u32" : "38c_yflip_u8";
        const std::string dec = decode_cs_v13(sim, 0u, nullptr, 0u, nullptr,
                                              out.cs_gpu_va, out.cs_bytes, tag, regs);
        if (!check_clean_decode(tag, dec, regs)) return false;
        if (!require_substrings(tag, dec, {"RUN_COMPUTE"})) return false;
    }

    std::printf("[PASS] 38/39 wave3_gles_depth_bounds_yflip_and_a1bgr5: G-A depth bounds (6 cases) + G-B yflip_u32/u8 Valhall v13 + W4-2 A1_BGR5_UNORM RGBA (0x42000) pandecoded clean\n");
    return true;
}

/* Test 39: Wave-4 W4-1 MSAA cross-format resolve (4x RGBA8_UNORM -> 1x BGRA8_UNORM on RT0 + extra_colors[0],
 * vs default resolve_format==0 -> RGBA writeback swizzle) */
static bool test_wave4_msaa_cross_format_resolve() {
    MmapArena sim;
    if (!sim.init(0x84000000ULL, 16u * 1024u * 1024u)) return false;

    NmMaliCsfHwProps hw{};
    nm_mali_csf_hw_props_violin_g925(&hw);

    auto vs_src = build_vs_tex_triangle();
    auto fs_src = build_fs_tex_fp16_deriv();
    NmMaliCompileOptions copts{};
    auto vs_comp = nm_mali_compile_air_module(vs_src.mod, vs_src.ep, copts);
    auto fs_comp = nm_mali_compile_air_module(fs_src.mod, fs_src.ep, copts);
    if (vs_comp.status != NM_MALI_OK || fs_comp.status != NM_MALI_OK) return false;
    UploadedShader vs_u, fs_u;
    if (upload_compiled_shader(&sim.arena, vs_comp, vs_u) != NM_MALI_CSF_OK ||
        upload_compiled_shader(&sim.arena, fs_comp, fs_u) != NM_MALI_CSF_OK) return false;

    /* 39a. 4x MSAA RGBA8_UNORM memoryless RT0 + extra_colors[0] resolving into BGRA8_UNORM */
    NmMaliCsfRenderPass rp{};
    rp.vs = &vs_u.desc;
    rp.fs = &fs_u.desc;
    rp.tiler_heap_ctx_gpu_va = 0x84002000ULL;
    rp.first_heap_chunk_gpu_va = 0x85000000ULL;
    rp.width = 64u; rp.height = 64u;
    rp.sample_count = 4u;
    rp.color_format = NM_MALI_CSF_FMT_RGBA8_UNORM;
    rp.color0_memoryless = true;
    rp.clear_color_enable = true;
    rp.color0_resolve_gpu_va = 0x84100000ULL;
    rp.color0_resolve_row_stride_bytes = 256u;
    rp.color0_resolve_tiling = NM_MALI_CSF_TILING_LINEAR;
    rp.color0_resolve_format = NM_MALI_CSF_FMT_BGRA8_UNORM;
    rp.extra_color_count = 1u;
    rp.extra_colors[0].format = NM_MALI_CSF_FMT_RGBA8_UNORM;
    rp.extra_colors[0].memoryless = true;
    rp.extra_colors[0].clear_enable = true;
    rp.extra_colors[0].resolve_gpu_va = 0x84140000ULL;
    rp.extra_colors[0].resolve_row_stride_bytes = 256u;
    rp.extra_colors[0].resolve_tiling = NM_MALI_CSF_TILING_LINEAR;
    rp.extra_colors[0].resolve_format = NM_MALI_CSF_FMT_BGRA8_UNORM;
    rp.primitive = NM_MALI_CSF_PRIM_TRIANGLES;
    rp.vertex_count = 3u; rp.instance_count = 1u;
    rp.emit_scoreboard_init = true;

    /* Also exercise nm_mali_csf_query_fb_load_keys (legacy/preload path) with cross-format resolve_format */
    NmMaliCsfFbLoadShaderKey ckey{}, zkey{};
    (void)nm_mali_csf_query_fb_load_keys(&hw, &rp, &ckey, &zkey);

    NmMaliCsfRenderPassOut out{};
    if (nm_mali_csf_emit_render_pass_cs(&sim.arena, &hw, &rp, &out) != NM_MALI_CSF_OK || !out.msaa_resolve_active) {
        std::fprintf(stderr, "[FAIL] 39a: cross-format MSAA resolve emit failed: %s\n", nm_mali_csf_last_error());
        return false;
    }
    uint32_t fg_regs[128] = {};
    const std::string fg_dec = decode_cs_v13(sim, 0u, nullptr, 0u, nullptr,
                                             out.frag_cs_gpu_va, out.frag_cs_bytes, "39a_msaa_rgba_to_bgra", fg_regs);
    if (!check_clean_decode("39a_msaa_rgba_to_bgra", fg_dec, fg_regs)) return false;
    /* Both RT0 and RT1 must carry (BGRA) writeback swizzle and Average MSAA! */
    size_t p0 = fg_dec.find("(BGRA)");
    size_t p1 = (p0 != std::string::npos) ? fg_dec.find("(BGRA)", p0 + 6u) : std::string::npos;
    if (p0 == std::string::npos || p1 == std::string::npos ||
        fg_dec.find("Writeback MSAA: Average") == std::string::npos) {
        std::fprintf(stderr, "[FAIL] 39a: expected 2x (BGRA) + Writeback MSAA: Average in pandecode!\n");
        return false;
    }

    /* 39b. Control: resolve_format == 0 defaults to color_format (RGBA8_UNORM -> (RGBA) writeback swizzle) */
    NmMaliCsfRenderPass rp_def = rp;
    rp_def.extra_color_count = 0u;
    rp_def.color0_resolve_format = NM_MALI_CSF_FMT_NONE;
    NmMaliCsfRenderPassOut out_def{};
    if (nm_mali_csf_emit_render_pass_cs(&sim.arena, &hw, &rp_def, &out_def) != NM_MALI_CSF_OK) return false;
    uint32_t def_regs[128] = {};
    const std::string def_dec = decode_cs_v13(sim, 0u, nullptr, 0u, nullptr,
                                              out_def.frag_cs_gpu_va, out_def.frag_cs_bytes, "39b_msaa_default_rgba", def_regs);
    if (!check_clean_decode("39b_msaa_default_rgba", def_dec, def_regs)) return false;
    if (def_dec.find("(RGBA)") == std::string::npos || def_dec.find("(BGRA)") != std::string::npos) {
        std::fprintf(stderr, "[FAIL] 39b: default resolve_format==0 must emit (RGBA), not (BGRA)!\n");
        return false;
    }

    /* 39c. Negative control: non-renderable resolve_format (A1BGR5_UNORM) must be rejected cleanly */
    NmMaliCsfRenderPass rp_bad = rp_def;
    rp_bad.color0_resolve_format = NM_MALI_CSF_FMT_A1BGR5_UNORM;
    NmMaliCsfRenderPassOut out_bad{};
    if (nm_mali_csf_emit_render_pass_cs(&sim.arena, &hw, &rp_bad, &out_bad) != NM_MALI_CSF_ERR_UNSUPPORTED) {
        std::fprintf(stderr, "[FAIL] 39c: non-renderable resolve_format must return ERR_UNSUPPORTED\n");
        return false;
    }

    std::printf("[PASS] 39/39 wave4_msaa_cross_format_resolve: 4x RGBA8 -> 1x BGRA8 RT0+RT1 (BGRA) + default (RGBA) + non-renderable reject verified\n");
    return true;
}

} // namespace

int main(int argc, char **argv) {
    g_dump_dir = (argc >= 2 && argv[1][0] != '\0')
        ? std::filesystem::path(argv[1])
        : std::filesystem::path("/tmp/nm-phase2-pandecode");
    std::filesystem::create_directories(g_dump_dir);

    bool ok = true;
    ok &= test_compute_ssbo_add();
    ok &= test_compute_tier2_and_wls();
    ok &= test_render_3d_idvs_and_fragment();
    ok &= test_batched_microbench_and_guard();
    ok &= test_contract7_negative_controls();
    ok &= test_texture_over_buffer_alias();
    ok &= test_no_attachment_pass();
    ok &= test_mrt_depth_stencil_and_alpha_blend();
    ok &= test_native_blit_kernels_v13();
    ok &= test_phase3_negative_controls();
    ok &= test_afbc_16x16_rt_and_sampled_tex();
    ok &= test_hsr_prepass_v13();
    ok &= test_tbdr_memoryless_color_and_depth();
    ok &= test_indexed_draws_and_multi_draw_single_fbd();
    ok &= test_phase4_negative_controls();
    ok &= test_desktop_inline_sampler_viewport_load_fb_fetch();
    ok &= test_phase5_unified_chained_batch();
    ok &= test_phase5_persistent_geom_and_sample_pos_savings();
    ok &= test_phase5_multidraw_dedup_state_changes();
    ok &= test_phase5_batch_negative_controls();
    ok &= test_phase6_compressed_and_hdr_formats();
    ok &= test_phase6_multidim_mipmaps_and_views();
    ok &= test_phase6_line_strip_and_depth_bias();
    ok &= test_phase6_msaa4x_memoryless_hardware_resolve();
    ok &= test_phase6_biplanar_420f_storage_offset();
    ok &= test_phase6_negative_controls();
    ok &= test_desktop_formats_swizzle_blend_and_clear_only();
    ok &= test_round8_dual_src_earlyzs_sparse_rt_fb_fetch();
    ok &= test_primitive_restart_line_cull_and_bindless_srt();
    ok &= test_tls_core_id_range_v13();
    ok &= test_m1_dummy_sampler_dual_srt_and_ep_limit();
    ok &= test_m2_nonuniform_compute_fau_20_words();
    ok &= test_m4_lod_clamp_and_point_sprite_origin();
    ok &= test_m4_occlusion_query_multidraw_v13();
    ok &= test_m5_skip_pre_flush_and_mipmap_descriptors();
    ok &= test_m5_mipmap_downsample_2d_kernel_compile_and_pandecode();
    ok &= test_g1_gles_viewport_origin_provoking_restart();
    ok &= test_wave3_gles_depth_bounds_yflip_and_a1bgr5();
    ok &= test_wave4_msaa_cross_format_resolve();

    if (!ok) {
        std::fprintf(stderr, "\nPHASE 2+3+4+4b+5+6+M1-M5+G1+W3+W4 HOST PANDECODE SUITE FAILED!\n");
        return 1;
    }
    std::printf("\nALL 39/39 PHASE 2+3+4+4b+5+6+M1-M5+G1+W3+W4 CSF-MALI-V13 + LIBPANDECODE-ARCH-V13 TESTS PASSED!\n");
    return 0;
}

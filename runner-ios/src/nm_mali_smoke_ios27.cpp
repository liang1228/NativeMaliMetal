// SPDX-License-Identifier: MIT
// Stage-10 NativeMaliMetal Phase 2: Standalone iPadOS 27 arm64e EL0 Hardware Smoke & Microbench Runner.
// Executes full zero-Vulkan pipeline directly on Xiaomi Pad 7S Pro Immortalis-G925 MC16 (PAN_ARCH=13):
//   Apple AIR -> air_to_nir -> Mesa panfrost/compiler (v13) -> csf-mali-v13 -> XringMaliCsf v2 -> G925 Silicon.

#include "nm_mali_compiler.h"
#include "nm_mali_csf.h"
#include "nm_mali_csf_bridge.hpp"
#include "nm_mali_test_shaders.hpp"
#include "xring_mali_transport.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace nm::mali;
using namespace nm::mali::ios;
using namespace nm::mali::test_shaders;

namespace {

static constexpr uint64_t kWaitTimeoutNs = 5ULL * 1000ULL * 1000ULL * 1000ULL;

double elapsed_us(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
    return std::chrono::duration<double, std::micro>(b - a).count();
}

void write_ppm_bgra8(const char *path, const uint8_t *bgra, uint32_t w, uint32_t h, uint32_t stride) {
    FILE *f = std::fopen(path, "wb");
    if (!f) return;
    std::fprintf(f, "P6\n%u %u\n255\n", w, h);
    for (uint32_t y = 0; y < h; ++y) {
        const uint8_t *row = bgra + static_cast<size_t>(y) * stride;
        for (uint32_t x = 0; x < w; ++x) {
            uint8_t rgb[3] = { row[x * 4 + 2], row[x * 4 + 1], row[x * 4 + 0] };
            std::fwrite(rgb, 1, 3, f);
        }
    }
    std::fclose(f);
}

int run_compile_only_bench() {
    NmMaliCompileOptions opts;
    opts.capture_disasm = false;
    opts.capture_stats = false;

    auto s_add = build_cs_ssbo_add();
    auto s_t2  = build_cs_tier2_argbuf();
    auto s_vs  = build_vs_color_triangle();
    auto s_fs  = build_fs_color_passthrough();

    auto r1_cold = nm_mali_compile_air_module(s_add.mod, s_add.ep, opts);
    auto r1_warm = nm_mali_compile_air_module(s_add.mod, s_add.ep, opts);
    opts.tier2_argbuf = true;
    auto r2 = nm_mali_compile_air_module(s_t2.mod, s_t2.ep, opts);
    opts.tier2_argbuf = false;
    auto r3 = nm_mali_compile_air_module(s_vs.mod, s_vs.ep, opts);
    auto r4 = nm_mali_compile_air_module(s_fs.mod, s_fs.ep, opts);

    if (r1_cold.status != NM_MALI_OK || r1_warm.status != NM_MALI_OK ||
        r2.status != NM_MALI_OK || r3.status != NM_MALI_OK || r4.status != NM_MALI_OK) {
        std::fprintf(stderr, "[FAIL] compile-only failed\n");
        return 1;
    }
    std::printf("[PASS] arm64e on-device compile-only:\n");
    std::printf("  cs_ssbo_add (cold): %uB (%.2f + %.2f ms)\n", r1_cold.reflection.binary_bytes, r1_cold.air_to_nir_ms, r1_cold.pan_compile_ms);
    std::printf("  cs_ssbo_add (warm): %uB (%.2f + %.2f ms)\n", r1_warm.reflection.binary_bytes, r1_warm.air_to_nir_ms, r1_warm.pan_compile_ms);
    std::printf("  cs_tier2_argbuf:    %uB (%.2f + %.2f ms)\n", r2.reflection.binary_bytes, r2.air_to_nir_ms, r2.pan_compile_ms);
    std::printf("  vs_color_triangle:  %uB (%.2f + %.2f ms)\n", r3.reflection.binary_bytes, r3.air_to_nir_ms, r3.pan_compile_ms);
    std::printf("  fs_color_passthru:  %uB (%.2f + %.2f ms)\n", r4.reflection.binary_bytes, r4.air_to_nir_ms, r4.pan_compile_ms);
    return 0;
}

} // namespace

int main(int argc, char **argv) {
    bool compile_only = false;
    const char *ppm_path = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--compile-only") == 0) {
            compile_only = true;
        } else if (std::strcmp(argv[i], "--dump-ppm") == 0 && (i + 1) < argc) {
            ppm_path = argv[++i];
        }
    }

    if (compile_only) {
        return run_compile_only_bench();
    }

    XringMaliTransport gpu;
    const char *err = nullptr;
    if (!gpu.open(&err)) {
        std::fprintf(stderr, "[FAIL] XringMaliTransport::open failed: %s\n", err ? err : "unknown");
        return 2;
    }

    const XringMaliAbiDeviceInfo &di = gpu.device_info();
    std::printf("[INFO] Connected to %s (tunnel=%s sel=%u) | gpu_id=0x%08x core_feat=0x%x shader_present=0x%llx cs_regs=%u flags=0x%x\n",
                gpu.service_name(), gpu.using_tunnel() ? "yes" : "no", gpu.tunnel_selector(),
                di.gpu_id, di.core_features, static_cast<unsigned long long>(di.shader_present),
                di.cs_reg_count, di.flags);

    if (!gpu.create_group(2u)) {
        std::fprintf(stderr, "[FAIL] GROUP_CREATE(2 subqueues) failed\n");
        return 2;
    }
    if (!gpu.create_tiler_heap(2u * 1024u * 1024u, 8u, 16u)) {
        std::fprintf(stderr, "[FAIL] TILER_HEAP_CREATE failed\n");
        return 2;
    }

    XringMaliAbiStatus st_before{};
    gpu.get_status(st_before);

    /* Separate EXEC BO for compiled Valhall v13 shader code and RW WC BO for descriptors/CS/data */
    XringMaliBo code_bo{}, desc_bo{}, data_bo{};
    if (!gpu.alloc_bo(256u * 1024u, true, code_bo) ||
        !gpu.alloc_bo(1024u * 1024u, false, desc_bo) ||
        !gpu.alloc_bo(1024u * 1024u, false, data_bo)) {
        std::fprintf(stderr, "[FAIL] BO allocation failed\n");
        return 2;
    }

    NmMaliGpuArena code_arena{}, desc_arena{}, data_arena{};
    if (nm_mali_arena_init(&code_arena, code_bo.cpu_ptr, code_bo.gpu_va, code_bo.bytes) != NM_MALI_CSF_OK ||
        nm_mali_arena_init(&desc_arena, desc_bo.cpu_ptr, desc_bo.gpu_va, desc_bo.bytes) != NM_MALI_CSF_OK ||
        nm_mali_arena_init(&data_arena, data_bo.cpu_ptr, data_bo.gpu_va, data_bo.bytes) != NM_MALI_CSF_OK) {
        std::fprintf(stderr, "[FAIL] Arena init failed\n");
        return 2;
    }

    NmMaliCsfHwProps hw = gpu.make_hw_props();
    NmMaliCompileOptions copts;
    copts.gpu_id = hw.gpu_id;
    copts.gpu_variant = hw.gpu_variant;
    copts.core_count = hw.core_count;
    copts.capture_disasm = false;
    copts.capture_stats = false;

    /* ==================== SMOKE 1: Compute SSBO Add (256 floats) ==================== */
    UploadedShader sh_ssbo{};
    {
        auto air = build_cs_ssbo_add();
        auto comp = nm_mali_compile_air_module(air.mod, air.ep, copts);
        if (comp.status != NM_MALI_OK || upload_compiled_shader(&code_arena, comp, sh_ssbo) != NM_MALI_CSF_OK) {
            std::fprintf(stderr, "[FAIL] Smoke 1 compile/upload failed: %s\n", comp.error_detail.c_str());
            return 3;
        }
        auto comp_warm = nm_mali_compile_air_module(air.mod, air.ep, copts);

        void *in_cpu = nullptr, *out_cpu = nullptr;
        uint64_t in_va = 0, out_va = 0;
        if (nm_mali_arena_alloc(&data_arena, 256u * 4u, 64u, &in_cpu, &in_va) != NM_MALI_CSF_OK ||
            nm_mali_arena_alloc(&data_arena, 256u * 4u, 64u, &out_cpu, &out_va) != NM_MALI_CSF_OK) {
            return 3;
        }
        auto *fin = static_cast<float *>(in_cpu);
        auto *fout = static_cast<float *>(out_cpu);
        for (uint32_t i = 0; i < 256u; ++i) {
            fin[i] = static_cast<float>(i) * 0.25f;
            fout[i] = -999.0f;
        }

        NmMaliCsfBufferBinding bufs[2] = { {0u, in_va, 1024u}, {1u, out_va, 1024u} };
        NmMaliCsfComputeDispatch disp{};
        disp.shader = &sh_ssbo.desc;
        disp.bindings.buffers = bufs;
        disp.bindings.buffer_count = 2u;
        disp.grid_x = 4u; disp.grid_y = 1u; disp.grid_z = 1u;
        disp.repeat_count = 1u;
        disp.emit_scoreboard_init = true;

        NmMaliCsfStreamOut cs_out{};
        const auto t0 = std::chrono::steady_clock::now();
        if (nm_mali_csf_emit_compute_cs(&desc_arena, &hw, &disp, &cs_out) != NM_MALI_CSF_OK) {
            std::fprintf(stderr, "[FAIL] Smoke 1 emit_compute_cs failed\n");
            return 3;
        }
        const auto t1 = std::chrono::steady_clock::now();

        uint64_t exec_us = 0;
        uint32_t gstate = 0;
        if (!gpu.submit_and_wait(0u, cs_out.cs_gpu_va, cs_out.cs_bytes, kWaitTimeoutNs, exec_us, gstate)) {
            std::fprintf(stderr, "[FAIL] Smoke 1 GPU submit/wait failed\n");
            return 3;
        }

        uint32_t mismatches = 0;
        for (uint32_t i = 0; i < 256u; ++i) {
            const float expected = static_cast<float>(i) * 0.25f + 1.5f;
            if (std::fabs(fout[i] - expected) > 1e-5f) {
                if (mismatches < 4u) {
                    std::fprintf(stderr, "  mismatch[%u]: got=%.6f expected=%.6f\n", i, fout[i], expected);
                }
                ++mismatches;
            }
        }
        if (mismatches != 0u) {
            std::fprintf(stderr, "[FAIL] Smoke 1 cs_ssbo_add: %u/256 mismatched floats!\n", mismatches);
            return 3;
        }
        std::printf("[PASS] 1/4 cs_ssbo_add: 256/256 exact floats (cold=%.2f+%.2f ms, warm=%.2f+%.2f ms, encode=%.1f us, gpu=%llu us)\n",
                    comp.air_to_nir_ms, comp.pan_compile_ms,
                    comp_warm.air_to_nir_ms, comp_warm.pan_compile_ms,
                    elapsed_us(t0, t1), static_cast<unsigned long long>(exec_us));
    }

    /* ==================== SMOKE 2: Compute Tier-2 ArgBuf GlobalAddr (128 u32s) ==================== */
    {
        auto air = build_cs_tier2_argbuf();
        NmMaliCompileOptions t2_opts = copts;
        t2_opts.tier2_argbuf = true;
        auto comp = nm_mali_compile_air_module(air.mod, air.ep, t2_opts);
        UploadedShader sh_t2{};
        if (comp.status != NM_MALI_OK || upload_compiled_shader(&code_arena, comp, sh_t2) != NM_MALI_CSF_OK) {
            std::fprintf(stderr, "[FAIL] Smoke 2 compile/upload failed: %s\n", comp.error_detail.c_str());
            return 4;
        }

        void *ab_cpu = nullptr, *src_cpu = nullptr, *dst_cpu = nullptr;
        uint64_t ab_va = 0, src_va = 0, dst_va = 0;
        if (nm_mali_arena_alloc(&data_arena, 64u, 64u, &ab_cpu, &ab_va) != NM_MALI_CSF_OK ||
            nm_mali_arena_alloc(&data_arena, 512u, 64u, &src_cpu, &src_va) != NM_MALI_CSF_OK ||
            nm_mali_arena_alloc(&data_arena, 512u, 64u, &dst_cpu, &dst_va) != NM_MALI_CSF_OK) {
            return 4;
        }
        auto *ab_ptrs = static_cast<uint64_t *>(ab_cpu);
        ab_ptrs[0] = src_va;
        ab_ptrs[1] = dst_va;

        auto *usrc = static_cast<uint32_t *>(src_cpu);
        auto *udst = static_cast<uint32_t *>(dst_cpu);
        for (uint32_t i = 0; i < 128u; ++i) {
            usrc[i] = 0xA5000000u ^ (i * 0x010101u);
            udst[i] = 0xDEAD0000u;
        }

        NmMaliCsfBufferBinding ab_bind{ 0u, ab_va, 64u };
        NmMaliCsfComputeDispatch disp{};
        disp.shader = &sh_t2.desc;
        disp.bindings.buffers = &ab_bind;
        disp.bindings.buffer_count = 1u;
        disp.grid_x = 2u; disp.grid_y = 1u; disp.grid_z = 1u;
        disp.repeat_count = 1u;
        disp.emit_scoreboard_init = true;

        NmMaliCsfStreamOut cs_out{};
        if (nm_mali_csf_emit_compute_cs(&desc_arena, &hw, &disp, &cs_out) != NM_MALI_CSF_OK) {
            std::fprintf(stderr, "[FAIL] Smoke 2 emit_compute_cs failed\n");
            return 4;
        }
        uint64_t exec_us = 0; uint32_t gstate = 0;
        if (!gpu.submit_and_wait(0u, cs_out.cs_gpu_va, cs_out.cs_bytes, kWaitTimeoutNs, exec_us, gstate)) {
            std::fprintf(stderr, "[FAIL] Smoke 2 GPU submit/wait failed\n");
            return 4;
        }
        uint32_t mismatches = 0;
        for (uint32_t i = 0; i < 128u; ++i) {
            if (udst[i] != usrc[i]) {
                if (mismatches < 4u) {
                    std::fprintf(stderr, "  mismatch[%u]: got=0x%08x expected=0x%08x\n", i, udst[i], usrc[i]);
                }
                ++mismatches;
            }
        }
        if (mismatches != 0u) {
            std::fprintf(stderr, "[FAIL] Smoke 2 cs_tier2_argbuf: %u/128 mismatched u32s!\n", mismatches);
            return 4;
        }
        std::printf("[PASS] 2/4 cs_tier2_argbuf: 128/128 exact 64-bit GlobalAddr u32s (gpu=%llu us)\n",
                    static_cast<unsigned long long>(exec_us));
    }

    /* ==================== SMOKE 3: 3D IDVS2 + Fragment Color Triangle (128x128 BGRA8_SRGB) ==================== */
    UploadedShader sh_vs{}, sh_fs{};
    uint64_t vb_pos_va = 0, vb_col_va = 0, rt_va = 0;
    uint8_t *rt_cpu = nullptr;
    {
        auto vs_air = build_vs_color_triangle();
        auto fs_air = build_fs_color_passthrough();
        auto vs_comp = nm_mali_compile_air_module(vs_air.mod, vs_air.ep, copts);
        auto fs_comp = nm_mali_compile_air_module(fs_air.mod, fs_air.ep, copts);
        if (vs_comp.status != NM_MALI_OK || fs_comp.status != NM_MALI_OK ||
            upload_compiled_shader(&code_arena, vs_comp, sh_vs) != NM_MALI_CSF_OK ||
            upload_compiled_shader(&code_arena, fs_comp, sh_fs) != NM_MALI_CSF_OK) {
            std::fprintf(stderr, "[FAIL] Smoke 3 VS/FS compile/upload failed\n");
            return 5;
        }

        void *vp_cpu = nullptr, *vc_cpu = nullptr, *rt_raw = nullptr;
        if (nm_mali_arena_alloc(&data_arena, 64u, 64u, &vp_cpu, &vb_pos_va) != NM_MALI_CSF_OK ||
            nm_mali_arena_alloc(&data_arena, 64u, 64u, &vc_cpu, &vb_col_va) != NM_MALI_CSF_OK ||
            nm_mali_arena_alloc(&data_arena, 128u * 128u * 4u, 4096u, &rt_raw, &rt_va) != NM_MALI_CSF_OK) {
            return 5;
        }
        rt_cpu = static_cast<uint8_t *>(rt_raw);
        std::memset(rt_cpu, 0xCC, 128u * 128u * 4u);

        const float positions[12] = {
            -0.75f, -0.75f, 0.0f, 1.0f,
             0.75f, -0.75f, 0.0f, 1.0f,
             0.00f,  0.75f, 0.0f, 1.0f,
        };
        const float colors[12] = {
            1.0f, 0.0f, 0.0f, 1.0f,
            0.0f, 1.0f, 0.0f, 1.0f,
            0.0f, 0.0f, 1.0f, 1.0f,
        };
        std::memcpy(vp_cpu, positions, sizeof(positions));
        std::memcpy(vc_cpu, colors, sizeof(colors));

        NmMaliCsfBufferBinding vs_bufs[2] = { {0u, vb_pos_va, 64u}, {1u, vb_col_va, 64u} };
        NmMaliCsfRenderPass rp{};
        rp.vs = &sh_vs.desc;
        rp.fs = &sh_fs.desc;
        rp.vs_bindings.buffers = vs_bufs;
        rp.vs_bindings.buffer_count = 2u;
        rp.tiler_heap_ctx_gpu_va = gpu.tiler_heap().ctx_gpu_va;
        rp.first_heap_chunk_gpu_va = gpu.tiler_heap().first_chunk_gpu_va;
        rp.tiler_chunk_size = gpu.tiler_heap().chunk_size;
        rp.color_gpu_va = rt_va;
        rp.width = 128u;
        rp.height = 128u;
        rp.color_row_stride_bytes = 128u * 4u;
        rp.color_format = NM_MALI_CSF_FMT_BGRA8_SRGB;
        rp.clear_color_enable = true;
        rp.clear_rgba[0] = 0.1f; rp.clear_rgba[1] = 0.2f; rp.clear_rgba[2] = 0.3f; rp.clear_rgba[3] = 1.0f;
        rp.primitive = NM_MALI_CSF_PRIM_TRIANGLES;
        rp.vertex_count = 3u;
        rp.instance_count = 1u;
        rp.draw_repeat_count = 1u;
        rp.emit_scoreboard_init = true;
        rp.flip_viewport_y = true;

        NmMaliCsfRenderPassOut rp_out{};
        const auto t0 = std::chrono::steady_clock::now();
        if (nm_mali_csf_emit_render_pass_cs(&desc_arena, &hw, &rp, &rp_out) != NM_MALI_CSF_OK) {
            std::fprintf(stderr, "[FAIL] Smoke 3 emit_render_pass_cs failed\n");
            return 5;
        }
        const auto t1 = std::chrono::steady_clock::now();

        uint64_t vt_us = 0, frag_us = 0;
        uint32_t gstate = 0;
        if (!gpu.submit_and_wait(0u, rp_out.vt_cs_gpu_va, rp_out.vt_cs_bytes, kWaitTimeoutNs, vt_us, gstate) ||
            !gpu.submit_and_wait(1u, rp_out.frag_cs_gpu_va, rp_out.frag_cs_bytes, kWaitTimeoutNs, frag_us, gstate)) {
            std::fprintf(stderr, "[FAIL] Smoke 3 3D VT/Frag GPU submit failed\n");
            return 5;
        }

        if (ppm_path) {
            write_ppm_bgra8(ppm_path, rt_cpu, 128u, 128u, 128u * 4u);
        }

        /* Read corner (2, 2) = clear pixel and center (64, 64) = interior triangle pixel (BGRA8_SRGB) */
        const uint8_t *p_corner = rt_cpu + (2u * 128u + 2u) * 4u;
        const uint8_t *p_center = rt_cpu + (64u * 128u + 64u) * 4u;
        bool corner_cleared = (p_corner[3] == 255u) && (p_corner[0] != 0xCCu);
        bool center_different = (p_center[0] != p_corner[0] || p_center[1] != p_corner[1] || p_center[2] != p_corner[2]);
        bool center_alpha_ok = (p_center[3] == 255u);
        if (!corner_cleared || !center_different || !center_alpha_ok) {
            std::fprintf(stderr, "[FAIL] Smoke 3 pixel check failed: corner BGRA=(%u,%u,%u,%u) center BGRA=(%u,%u,%u,%u)\n",
                         p_corner[0], p_corner[1], p_corner[2], p_corner[3],
                         p_center[0], p_center[1], p_center[2], p_center[3]);
            return 5;
        }
        std::printf("[PASS] 3/4 render_3d_bgra8_srgb: corner=(%u,%u,%u,%u) center=(%u,%u,%u,%u) (encode=%.1f us, vt=%llu us, frag=%llu us)\n",
                    p_corner[0], p_corner[1], p_corner[2], p_corner[3],
                    p_center[0], p_center[1], p_center[2], p_center[3],
                    elapsed_us(t0, t1), static_cast<unsigned long long>(vt_us),
                    static_cast<unsigned long long>(frag_us));
    }

    /* ==================== SMOKE 4: Batched 64x Compute & 64x IDVS2 Microbench ==================== */
    {
        nm_mali_arena_reset(&desc_arena);
        NmMaliCsfBufferBinding bufs[2] = { {0u, vb_pos_va, 64u}, {1u, vb_col_va, 64u} };
        NmMaliCsfComputeDispatch disp{};
        disp.shader = &sh_ssbo.desc;
        disp.bindings.buffers = bufs;
        disp.bindings.buffer_count = 2u;
        disp.grid_x = 1u; disp.grid_y = 1u; disp.grid_z = 1u;
        disp.repeat_count = 64u;
        disp.barrier_between_repeats = false;
        disp.emit_scoreboard_init = true;

        NmMaliCsfStreamOut cs_out{};
        const auto c0 = std::chrono::steady_clock::now();
        if (nm_mali_csf_emit_compute_cs(&desc_arena, &hw, &disp, &cs_out) != NM_MALI_CSF_OK) return 6;
        const auto c1 = std::chrono::steady_clock::now();
        uint64_t cs_exec_us = 0; uint32_t gstate = 0;
        if (!gpu.submit_and_wait(0u, cs_out.cs_gpu_va, cs_out.cs_bytes, kWaitTimeoutNs, cs_exec_us, gstate)) return 6;

        NmMaliCsfRenderPass rp{};
        rp.vs = &sh_vs.desc;
        rp.fs = &sh_fs.desc;
        rp.vs_bindings.buffers = bufs;
        rp.vs_bindings.buffer_count = 2u;
        rp.tiler_heap_ctx_gpu_va = gpu.tiler_heap().ctx_gpu_va;
        rp.first_heap_chunk_gpu_va = gpu.tiler_heap().first_chunk_gpu_va;
        rp.tiler_chunk_size = gpu.tiler_heap().chunk_size;
        rp.color_gpu_va = rt_va;
        rp.width = 128u; rp.height = 128u; rp.color_row_stride_bytes = 128u * 4u;
        rp.color_format = NM_MALI_CSF_FMT_BGRA8_SRGB;
        rp.clear_color_enable = true;
        rp.primitive = NM_MALI_CSF_PRIM_TRIANGLES;
        rp.vertex_count = 3u; rp.instance_count = 1u; rp.draw_repeat_count = 64u;
        rp.emit_scoreboard_init = true;
        rp.flip_viewport_y = true;

        NmMaliCsfRenderPassOut rp_out{};
        const auto r0 = std::chrono::steady_clock::now();
        if (nm_mali_csf_emit_render_pass_cs(&desc_arena, &hw, &rp, &rp_out) != NM_MALI_CSF_OK) return 6;
        const auto r1 = std::chrono::steady_clock::now();
        uint64_t vt_us = 0, frag_us = 0;
        if (!gpu.submit_and_wait(0u, rp_out.vt_cs_gpu_va, rp_out.vt_cs_bytes, kWaitTimeoutNs, vt_us, gstate) ||
            !gpu.submit_and_wait(1u, rp_out.frag_cs_gpu_va, rp_out.frag_cs_bytes, kWaitTimeoutNs, frag_us, gstate)) {
            return 6;
        }

        XringMaliAbiStatus st_after{};
        gpu.get_status(st_after);
        const uint64_t fault_delta = st_after.faults - st_before.faults;
        if (fault_delta != 0u) {
            std::fprintf(stderr, "[FAIL] Smoke 4 detected %llu GPU faults during run!\n",
                         static_cast<unsigned long long>(fault_delta));
            return 6;
        }

        std::printf("[PASS] 4/4 microbench_64x: compute(encode=%.2f us/disp, gpu=%llu us) | 3d_idvs2(encode=%.2f us/draw, vt=%llu us, frag=%llu us) | faults_delta=0\n",
                    elapsed_us(c0, c1) / 64.0, static_cast<unsigned long long>(cs_exec_us),
                    elapsed_us(r0, r1) / 64.0, static_cast<unsigned long long>(vt_us),
                    static_cast<unsigned long long>(frag_us));
    }

    std::printf("\nALL 4/4 NATIVE MALI METAL (G925 / VALHALL v13 / ZERO-VULKAN) HARDWARE TESTS PASSED!\n");
    return 0;
}

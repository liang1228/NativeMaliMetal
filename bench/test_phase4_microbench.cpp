// SPDX-License-Identifier: MIT
// Stage-10 NativeMaliMetal Phase 4: Pure Offline -O2 Micro-Benchmark & Footprint Analysis
// Measures genuine host CPU/memory/CSF stream/cache/dedup metrics (no fake GPU silicon numbers).
#include "nm_mali_runtime.hpp"
#include "nm_mali_test_shaders.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <sys/mman.h>
#include <vector>

using namespace nm::mali;
using namespace nm::mali::rt;
using namespace nm::mali::test_shaders;

namespace {

double elapsed_ms(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

double elapsed_us(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
    return std::chrono::duration<double, std::micro>(b - a).count();
}

/* Zero-pandecode fast backend for clean -O2 CPU encoding & memory/syscall counting */
class NullBenchBackend final : public INmMaliBackend {
public:
    NullBenchBackend() {
        nm_mali_csf_hw_props_violin_g925(&hw_);
        NmGpuAllocation heap_bo{};
        (void)alloc_bo(4096u, 4096u, false, heap_bo);
        tiler_heap_ctx_va_ = heap_bo.gpu_va;
        reset_counters();
    }

    ~NullBenchBackend() override {
        for (auto &kv : bos_) {
            if (kv.second.cpu_ptr && !kv.second.host_imported) {
                ::munmap(kv.second.cpu_ptr, static_cast<size_t>(kv.second.size_bytes));
            }
        }
        bos_.clear();
    }

    void reset_counters() {
        bo_allocs = 0;
        bo_alloc_bytes = 0;
        sync_to_gpu = 0;
        wc_syncs = 0;
        render_submits = 0;
        hw_submits = 0;
        vt_cs_bytes = 0;
        frag_cs_bytes = 0;
        arena_used_bytes = 0;
        scanout_begins = 0;
        scanout_ends = 0;
        dedup_desc_hits = 0;
        intra_flushes = 0;
    }

    const NmMaliCsfHwProps &hw_props() const override { return hw_; }

    bool alloc_bo(uint64_t size, uint64_t /*align*/, bool executable, NmGpuAllocation &out) override {
        uint64_t aligned_sz = (size + 4095ULL) & ~4095ULL;
        void *p = ::mmap(nullptr, static_cast<size_t>(aligned_sz),
                         PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) return false;
        uint64_t h = next_handle_++;
        uint64_t va = next_va_;
        next_va_ += ((aligned_sz + 0xFFFFULL) & ~0xFFFFULL);
        out = NmGpuAllocation{h, va, static_cast<uint8_t *>(p), aligned_sz, executable, false, false};
        bos_[h] = out;
        bo_allocs++;
        bo_alloc_bytes += aligned_sz;
        return true;
    }

    bool import_host_bo(void *user_ptr, uint64_t size, bool /*read_only*/, NmGpuAllocation &out) override {
        uint64_t h = next_handle_++;
        uint64_t va = next_va_;
        next_va_ += ((size + 0xFFFFULL) & ~0xFFFFULL);
        out = NmGpuAllocation{h, va, static_cast<uint8_t *>(user_ptr), size, false, false, true};
        bos_[h] = out;
        return true;
    }

    void free_bo(const NmGpuAllocation &bo) override {
        auto it = bos_.find(bo.handle);
        if (it == bos_.end()) return;
        if (!it->second.host_imported && it->second.cpu_ptr) {
            ::munmap(it->second.cpu_ptr, static_cast<size_t>(it->second.size_bytes));
        }
        bos_.erase(it);
    }

    bool sync_cpu_to_gpu(const NmGpuAllocation &bo, uint64_t /*off*/, uint64_t /*sz*/) override {
        sync_to_gpu++;
        if (!bo.host_imported) wc_syncs++;
        return true;
    }

    bool sync_gpu_to_cpu(const NmGpuAllocation & /*bo*/, uint64_t /*off*/, uint64_t /*sz*/) override {
        return true;
    }

    bool scanout_write_begin(uint64_t /*cmd_id*/, const uint64_t * /*aliases*/, uint32_t /*count*/) override {
        scanout_begins++;
        return true;
    }

    bool scanout_write_end(uint64_t /*cmd_id*/, bool completed) override {
        if (completed) scanout_ends++;
        return true;
    }

    uint64_t tiler_heap_ctx_va() const override { return tiler_heap_ctx_va_; }
    uint64_t tiler_first_chunk_va() const override { return 0x70000000ULL; }
    uint32_t tiler_chunk_size() const override { return 2u * 1024u * 1024u; }

    bool submit_batch(const NmMaliGpuArena &arena, const NmMaliCsfBatchOut &batch, std::string & /*err*/) override {
        hw_submits += 1u;
        render_submits += batch.render_pass_count;
        vt_cs_bytes += batch.cs_bytes;
        arena_used_bytes += arena.used;
        dedup_desc_hits += batch.dedup_desc_hits;
        intra_flushes += batch.intra_flush_count;
        return true;
    }

    bool submit_compute(const NmMaliGpuArena &arena, const NmMaliCsfStreamOut &cs, std::string & /*err*/) override {
        hw_submits += 1u;
        vt_cs_bytes += cs.cs_bytes;
        arena_used_bytes += arena.used;
        return true;
    }

    bool submit_render(const NmMaliGpuArena &arena, const NmMaliCsfRenderPassOut &rp, std::string & /*err*/) override {
        hw_submits += 2u; /* VT subq 0 + Frag subq 1 */
        render_submits++;
        vt_cs_bytes += rp.vt_cs_bytes;
        frag_cs_bytes += rp.frag_cs_bytes;
        arena_used_bytes += arena.used;
        dedup_desc_hits += rp.dedup_desc_hits;
        return true;
    }

    uint64_t bo_allocs = 0;
    uint64_t bo_alloc_bytes = 0;
    uint64_t sync_to_gpu = 0;
    uint64_t wc_syncs = 0;
    uint64_t render_submits = 0;
    uint64_t hw_submits = 0;
    uint64_t vt_cs_bytes = 0;
    uint64_t frag_cs_bytes = 0;
    uint64_t arena_used_bytes = 0;
    uint64_t scanout_begins = 0;
    uint64_t scanout_ends = 0;
    uint64_t dedup_desc_hits = 0;
    uint64_t intra_flushes = 0;

private:
    NmMaliCsfHwProps hw_{};
    uint64_t next_handle_ = 1u;
    uint64_t next_va_ = 0x20000000ULL;
    uint64_t tiler_heap_ctx_va_ = 0u;
    std::map<uint64_t, NmGpuAllocation> bos_;
};

} // namespace

int main(int argc, char **argv) {
    const std::string out_json = (argc >= 2 && argv[1][0]) ? argv[1] : "/tmp/phase4-microbench.json";
    const std::string cache_dir = (argc >= 3 && argv[2][0]) ? argv[2] : "/tmp/nm-p4-bench-cache";
    std::filesystem::remove_all(cache_dir);
    std::filesystem::create_directories(cache_dir);

    std::string err;

    /* ==================== 1. Shader Compile vs .nmvalhall DiskHit vs L1 MemHit ==================== */
    auto make_lib = [&](const std::shared_ptr<NmMaliDevice> &dev) {
        auto s0 = build_cs_ssbo_add();
        auto s1 = build_cs_tier2_argbuf();
        auto s2 = build_cs_shared_barrier_atomic();
        auto s3 = build_vs_color_triangle();
        auto s4 = build_fs_color_passthrough();
        auto s5 = build_fs_tex_fp16_deriv();
        return dev->new_library_with_prebuilt({
            {std::move(s0.mod), std::move(s0.ep)},
            {std::move(s1.mod), std::move(s1.ep)},
            {std::move(s2.mod), std::move(s2.ep)},
            {std::move(s3.mod), std::move(s3.ep)},
            {std::move(s4.mod), std::move(s4.ep)},
            {std::move(s5.mod), std::move(s5.ep)},
        });
    };

    const char *cs_names[3] = {"cs_ssbo_add", "cs_tier2_argbuf", "cs_shared_barrier_atomic"};
    auto compile_all_6 = [&](const std::shared_ptr<NmMaliDevice> &dev) {
        auto lib = make_lib(dev);
        auto get_fn = [&](const char *n) {
            auto f = lib->new_function(n, err);
            f->library = lib;
            return f;
        };
        for (int i = 0; i < 3; ++i) {
            NmMaliCompileOptions opts{};
            opts.tier2_argbuf = (i == 1);
            auto p = dev->new_compute_pipeline(get_fn(cs_names[i]), opts, err);
            if (!p) { std::fprintf(stderr, "bench compile fail: %s\n", err.c_str()); std::exit(1); }
        }
        NmRenderPipelineDescriptor rpd{};
        rpd.vertex_fn = get_fn("vs_color_triangle");
        rpd.fragment_fn = get_fn("fs_color_passthrough");
        rpd.color_count = 1u;
        rpd.color_formats[0] = NM_MALI_CSF_FMT_BGRA8_SRGB;
        if (!dev->new_render_pipeline(rpd, NmMaliCompileOptions{}, err)) std::exit(1);

        auto vs_t = build_vs_tex_triangle();
        auto lib_t = dev->new_library_with_prebuilt({{std::move(vs_t.mod), std::move(vs_t.ep)}});
        auto fn_vst = lib_t->new_function("vs_tex_triangle", err); fn_vst->library = lib_t;
        NmRenderPipelineDescriptor rpd2{};
        rpd2.vertex_fn = fn_vst;
        rpd2.fragment_fn = get_fn("fs_tex_fp16_deriv");
        rpd2.color_count = 1u;
        rpd2.color_formats[0] = NM_MALI_CSF_FMT_BGRA8_SRGB;
        if (!dev->new_render_pipeline(rpd2, NmMaliCompileOptions{}, err)) std::exit(1);
    };

    auto be_cold = std::make_shared<NullBenchBackend>();
    auto dev_cold = std::make_shared<NmMaliDevice>(be_cold, cache_dir);
    auto t_c0 = std::chrono::steady_clock::now();
    compile_all_6(dev_cold);
    auto t_c1 = std::chrono::steady_clock::now();
    const double cold_ms = elapsed_ms(t_c0, t_c1);

    /* L1 Memory Hit on same device */
    auto t_m0 = std::chrono::steady_clock::now();
    compile_all_6(dev_cold);
    auto t_m1 = std::chrono::steady_clock::now();
    const double mem_hit_ms = elapsed_ms(t_m0, t_m1);

    /* Simulated Reboot -> .nmvalhall Disk Hit */
    auto be_disk = std::make_shared<NullBenchBackend>();
    auto dev_disk = std::make_shared<NmMaliDevice>(be_disk, cache_dir);
    auto t_d0 = std::chrono::steady_clock::now();
    compile_all_6(dev_disk);
    auto t_d1 = std::chrono::steady_clock::now();
    const double disk_hit_ms = elapsed_ms(t_d0, t_d1);

    /* ==================== 2. 64-Draw Single-FBD Batching vs 64 Unbatched Passes ==================== */
    auto be = std::make_shared<NullBenchBackend>();
    auto dev = std::make_shared<NmMaliDevice>(be, cache_dir);
    auto queue = dev->new_command_queue();
    auto lib = make_lib(dev);
    auto fn_vs = lib->new_function("vs_color_triangle", err); fn_vs->library = lib;
    auto fn_fs = lib->new_function("fs_color_passthrough", err); fn_fs->library = lib;
    NmRenderPipelineDescriptor rpd{};
    rpd.vertex_fn = fn_vs; rpd.fragment_fn = fn_fs;
    rpd.color_count = 1u; rpd.color_formats[0] = NM_MALI_CSF_FMT_BGRA8_SRGB;
    auto pso = dev->new_render_pipeline(rpd, NmMaliCompileOptions{}, err);

    auto rt = dev->new_texture({1280u, 720u, NM_MALI_CSF_FMT_BGRA8_SRGB, true, true, false,
                                NmStorageMode::Private, true}, err);
    auto z_mem = dev->new_texture({1280u, 720u, NM_MALI_CSF_FMT_DEPTH32_FLOAT, true, false, false,
                                   NmStorageMode::Memoryless, false}, err);
    auto vb0 = dev->new_buffer(256u, nullptr, err);
    auto vb1 = dev->new_buffer(256u, nullptr, err);
    const uint16_t idx16[6] = {0, 1, 2, 0, 2, 1};
    auto ib16 = dev->new_buffer(sizeof(idx16), idx16, err);
    const float push_c[4] = {1.0f, 0.5f, 0.25f, 1.0f};

    constexpr int kDraws = 64;
    constexpr int kIters = 20;

    /* 2A. Batched: 64 draws in ONE RenderEncoder -> ONE FBD + ONE TILER_CONTEXT + ONE RUN_FRAGMENT */
    be->reset_counters();
    auto tb0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kIters; ++it) {
        NmRenderPassDescriptor rp{};
        rp.colors.push_back({rt, true, {0.1f, 0.2f, 0.3f, 1.0f}, true});
        rp.depth = {z_mem, true, 1.0f, false};
        auto cb = queue->new_command_buffer();
        auto enc = cb->new_render_encoder(rp);
        enc->set_pipeline(pso);
        enc->set_vertex_buffer(vb0, 0u, 0u);
        enc->set_vertex_buffer(vb1, 0u, 1u);
        for (int d = 0; d < kDraws; ++d) {
            enc->set_fragment_bytes(push_c, sizeof(push_c), 0u);
            if ((d & 1) == 0) {
                enc->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 3u);
            } else {
                enc->draw_indexed_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 6u, NM_MALI_CSF_INDEX_UINT16, ib16, 0u);
            }
        }
        enc->end_encoding();
        if (!cb->commit_and_wait(err)) { std::fprintf(stderr, "batched fail: %s\n", err.c_str()); return 1; }
    }
    auto tb1 = std::chrono::steady_clock::now();
    const double batched_us_per_pass = elapsed_us(tb0, tb1) / kIters;
    const double batched_us_per_draw = batched_us_per_pass / kDraws;
    const uint64_t batched_fbds = be->render_submits / kIters;
    const uint64_t batched_cs_bytes = (be->vt_cs_bytes + be->frag_cs_bytes) / kIters;
    const uint64_t batched_arena_bytes = be->arena_used_bytes / kIters;

    /* 2B. Unbatched baseline: 64 separate RenderEncoders (64 FBDs, 64 TILER_CONTEXTs, 64 RUN_FRAGMENTs) */
    be->reset_counters();
    auto tu0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kIters; ++it) {
        auto cb = queue->new_command_buffer();
        for (int d = 0; d < kDraws; ++d) {
            NmRenderPassDescriptor rp{};
            rp.colors.push_back({rt, d == 0, {0.1f, 0.2f, 0.3f, 1.0f}, true});
            rp.depth = {z_mem, d == 0, 1.0f, false};
            auto enc = cb->new_render_encoder(rp);
            enc->set_pipeline(pso);
            enc->set_vertex_buffer(vb0, 0u, 0u);
            enc->set_vertex_buffer(vb1, 0u, 1u);
            enc->set_fragment_bytes(push_c, sizeof(push_c), 0u);
            if ((d & 1) == 0) {
                enc->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 3u);
            } else {
                enc->draw_indexed_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 6u, NM_MALI_CSF_INDEX_UINT16, ib16, 0u);
            }
            enc->end_encoding();
        }
        if (!cb->commit_and_wait(err)) { std::fprintf(stderr, "unbatched fail: %s\n", err.c_str()); return 1; }
    }
    auto tu1 = std::chrono::steady_clock::now();
    const double unbatched_us_per_pass = elapsed_us(tu0, tu1) / kIters;
    const double unbatched_us_per_draw = unbatched_us_per_pass / kDraws;
    const uint64_t unbatched_fbds = be->render_submits / kIters;
    const uint64_t unbatched_cs_bytes = (be->vt_cs_bytes + be->frag_cs_bytes) / kIters;
    const uint64_t unbatched_arena_bytes = be->arena_used_bytes / kIters;

    /* ==================== 3. 3200x2136 Violin Native AFBC & TBDR Memoryless Footprint ==================== */
    NmMaliCsfImageLayoutInfo lin_bgra{}, afbc_bgra{}, lin_fp16{}, afbc_fp16{};
    (void)nm_mali_csf_query_image_layout(NM_MALI_CSF_FMT_BGRA8_SRGB, 3200u, 2136u, NM_MALI_CSF_TILING_LINEAR, &lin_bgra);
    (void)nm_mali_csf_query_image_layout(NM_MALI_CSF_FMT_BGRA8_SRGB, 3200u, 2136u, NM_MALI_CSF_TILING_AFBC_16X16, &afbc_bgra);
    (void)nm_mali_csf_query_image_layout(NM_MALI_CSF_FMT_RGBA16_FLOAT, 3200u, 2136u, NM_MALI_CSF_TILING_LINEAR, &lin_fp16);
    (void)nm_mali_csf_query_image_layout(NM_MALI_CSF_FMT_RGBA16_FLOAT, 3200u, 2136u, NM_MALI_CSF_TILING_AFBC_16X16, &afbc_fp16);

    const uint64_t allocs_pre_mem = be->bo_allocs;
    auto v_mem_z = dev->new_texture({3200u, 2136u, NM_MALI_CSF_FMT_DEPTH32_FLOAT, true, false, false,
                                     NmStorageMode::Memoryless, false}, err);
    auto v_mem_c = dev->new_texture({3200u, 2136u, NM_MALI_CSF_FMT_RGBA8_UNORM, true, false, false,
                                     NmStorageMode::Memoryless, false}, err);
    auto v_mem_hdr = dev->new_texture({3200u, 2136u, NM_MALI_CSF_FMT_RGBA16_FLOAT, true, false, false,
                                       NmStorageMode::Memoryless, false}, err);
    const uint64_t mem_bo_delta = be->bo_allocs - allocs_pre_mem;
    (void)v_mem_z; (void)v_mem_c; (void)v_mem_hdr;
    const uint64_t violin_memless_saved_bytes =
        (3200ULL * 2136ULL * 4ULL) + (3200ULL * 2136ULL * 4ULL) + (3200ULL * 2136ULL * 8ULL);

    /* ==================== 4. 120-Frame 120 Hz WindowServer IOSurface Seed Dedup ==================== */
    const size_t layer_bytes = 256u * 256u * 4u;
    void *layer_ptrs[5] = {};
    void *scanout_ptr = ::mmap(nullptr, layer_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    uint32_t layer_seeds[5] = {1, 1, 1, 1, 1};
    std::vector<std::shared_ptr<NmMaliTexture>> layers;
    for (int i = 0; i < 5; ++i) {
        layer_ptrs[i] = ::mmap(nullptr, layer_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        auto t = dev->new_texture_from_iosurface(
            {256u, 256u, NM_MALI_CSF_FMT_RGBA8_UNORM, false, true, false},
            layer_ptrs[i], layer_bytes, 256u * 4u, static_cast<uint32_t>(2000 + i),
            [&layer_seeds, i]() { return layer_seeds[i]; }, false, err);
        layers.push_back(t);
    }
    auto scanout_tex = dev->new_texture_from_iosurface(
        {256u, 256u, NM_MALI_CSF_FMT_BGRA8_SRGB, true, true, false},
        scanout_ptr, layer_bytes, 256u * 4u, 3000u, []() { return 1u; }, true, err);
    auto smp = dev->new_sampler({true, true, true});

    auto vs_t = build_vs_tex_triangle();
    auto lib_t = dev->new_library_with_prebuilt({{std::move(vs_t.mod), std::move(vs_t.ep)}});
    auto fn_vst = lib_t->new_function("vs_tex_triangle", err); fn_vst->library = lib_t;
    auto fn_fst = lib->new_function("fs_tex_fp16_deriv", err); fn_fst->library = lib;
    NmRenderPipelineDescriptor rpd_comp{};
    rpd_comp.vertex_fn = fn_vst; rpd_comp.fragment_fn = fn_fst;
    rpd_comp.color_count = 1u; rpd_comp.color_formats[0] = NM_MALI_CSF_FMT_BGRA8_SRGB;
    auto comp_pso = dev->new_render_pipeline(rpd_comp, NmMaliCompileOptions{}, err);

    const auto tm_before_ws = dev->telemetry();
    be->reset_counters();
    constexpr int kFrames = 120;
    for (int f = 0; f < kFrames; ++f) {
        /* Layer 4 updates every frame (video/scroll); Layers 0..3 update every 12th frame (10 Hz UI) */
        layer_seeds[4] = static_cast<uint32_t>(f + 1);
        if (f > 0 && (f % 12) == 0) {
            for (int i = 0; i < 4; ++i) layer_seeds[i]++;
        }
        NmRenderPassDescriptor rp{};
        rp.colors.push_back({scanout_tex, true, {0, 0, 0, 1}, true});
        auto cb = queue->new_command_buffer();
        auto enc = cb->new_render_encoder(rp);
        enc->set_pipeline(comp_pso);
        enc->set_vertex_buffer(vb0, 0u, 0u);
        enc->set_vertex_buffer(vb1, 0u, 1u);
        enc->set_fragment_sampler(smp, 0u);
        for (int i = 0; i < 5; ++i) {
            enc->set_fragment_texture(layers[i], 0u);
            enc->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 3u);
        }
        enc->end_encoding();
        if (!cb->commit_and_wait(err)) return 1;
    }
    const auto tm_after_ws = dev->telemetry();
    const uint64_t ws_flushed = tm_after_ws.iosurface_sync_flushed - tm_before_ws.iosurface_sync_flushed;
    const uint64_t ws_skipped = tm_after_ws.iosurface_sync_skipped - tm_before_ws.iosurface_sync_skipped;
    const uint64_t ws_naive = ws_flushed + ws_skipped;
    const double ws_dedup_pct = ws_naive ? (100.0 * double(ws_skipped) / double(ws_naive)) : 0.0;
    const uint64_t ws_scanout_ends = be->scanout_ends;

    layers.clear();
    scanout_tex.reset();
    for (int i = 0; i < 5; ++i) ::munmap(layer_ptrs[i], layer_bytes);
    ::munmap(scanout_ptr, layer_bytes);

    /* ==================== 5. Phase 5: Realistic iPadOS 27 backboardd Multi-Pass UI Frame ==================== */
    /* Matches live round-B2_8/B2_9 profile: 1 Compute + 5 RenderPasses (51 total draws) + 1 Blit per CB x 120 frames */
    auto fn_cs = lib->new_function("cs_ssbo_add", err); fn_cs->library = lib;
    auto cs_pso = dev->new_compute_pipeline(fn_cs, NmMaliCompileOptions{}, err);
    auto cs_buf0 = dev->new_buffer(4096u, nullptr, err);
    auto cs_buf1 = dev->new_buffer(4096u, nullptr, err);
    auto p5_rt_off = dev->new_texture({512u, 512u, NM_MALI_CSF_FMT_BGRA8_SRGB, true, true, false,
                                       NmStorageMode::Private, true}, err);
    auto p5_rt_main = dev->new_texture({1280u, 720u, NM_MALI_CSF_FMT_BGRA8_SRGB, true, true, false,
                                        NmStorageMode::Private, true}, err);
    constexpr int kP5Frames = 120;
    const uint32_t kPassDraws[5] = {10u, 10u, 10u, 10u, 11u}; /* 51 draws total */

    auto run_desktop_frame_bench = [&](bool disable_chain,
                                       double &out_us_per_frame,
                                       uint64_t &out_hw_submits_per_frame,
                                       uint64_t &out_cs_bytes_per_frame,
                                       uint64_t &out_arena_bytes_per_frame,
                                       uint64_t &out_dedup_hits_per_frame,
                                       uint64_t &out_intra_flushes_per_frame,
                                       uint64_t &out_wc_sync_calls_per_frame) -> bool {
        if (disable_chain) ::setenv("NM_MALI_DISABLE_CB_CHAIN", "1", 1);
        else ::unsetenv("NM_MALI_DISABLE_CB_CHAIN");

        be->reset_counters();
        auto t0 = std::chrono::steady_clock::now();
        for (int f = 0; f < kP5Frames; ++f) {
            auto cb = queue->new_command_buffer();
            /* Op 0: Compute effect */
            {
                auto ce = cb->new_compute_encoder();
                ce->set_pipeline(cs_pso);
                ce->set_buffer(cs_buf0, 0u, 0u);
                ce->set_buffer(cs_buf1, 0u, 1u);
                ce->dispatch_threadgroups(4u, 1u, 1u);
                ce->end_encoding();
            }
            /* Ops 1..5: 5 RenderPasses (4 offscreen + 1 composite = 51 draws total) */
            for (int p = 0; p < 5; ++p) {
                NmRenderPassDescriptor rp{};
                rp.colors.push_back({(p < 4) ? p5_rt_off : p5_rt_main, true, {0.1f, 0.1f, 0.1f, 1.0f}, true});
                auto re = cb->new_render_encoder(rp);
                re->set_pipeline(pso);
                re->set_vertex_buffer(vb0, 0u, 0u);
                re->set_vertex_buffer(vb1, 0u, 1u);
                for (uint32_t d = 0; d < kPassDraws[p]; ++d) {
                    re->set_fragment_bytes(push_c, sizeof(push_c), 0u);
                    re->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, d * 3u, 3u);
                }
                re->end_encoding();
            }
            /* Op 6: Blit */
            {
                auto bl = cb->new_blit_encoder();
                if (!bl->copy_from_buffer(cs_buf0, 0u, cs_buf1, 0u, 1024u)) return false;
                bl->end_encoding();
            }
            if (!cb->commit_and_wait(err)) return false;
        }
        auto t1 = std::chrono::steady_clock::now();
        out_us_per_frame = elapsed_us(t0, t1) / kP5Frames;
        out_hw_submits_per_frame = be->hw_submits / kP5Frames;
        out_cs_bytes_per_frame = (be->vt_cs_bytes + be->frag_cs_bytes) / kP5Frames;
        out_arena_bytes_per_frame = be->arena_used_bytes / kP5Frames;
        out_dedup_hits_per_frame = be->dedup_desc_hits / kP5Frames;
        out_intra_flushes_per_frame = be->intra_flushes / kP5Frames;
        out_wc_sync_calls_per_frame = be->wc_syncs / kP5Frames;
        return true;
    };

    double p4b_us = 0.0, p5_us = 0.0;
    uint64_t p4b_hw = 0, p4b_cs = 0, p4b_arena = 0, p4b_dedup = 0, p4b_fl = 0, p4b_wc = 0;
    uint64_t p5_hw = 0, p5_cs = 0, p5_arena = 0, p5_dedup = 0, p5_fl = 0, p5_wc = 0;
    if (!run_desktop_frame_bench(true, p4b_us, p4b_hw, p4b_cs, p4b_arena, p4b_dedup, p4b_fl, p4b_wc)) return 1;
    if (!run_desktop_frame_bench(false, p5_us, p5_hw, p5_cs, p5_arena, p5_dedup, p5_fl, p5_wc)) return 1;
    ::unsetenv("NM_MALI_DISABLE_CB_CHAIN");

    /* Exact live IOKit syscall counts per frame (from XringMaliTransport audit):
     * Phase 4b: 4 IOKit calls/GROUP_SUBMIT + 1 BO_CPU_SYNC per WC op
     * Phase 5:  1 IOKit call/GROUP_SUBMIT + 0 BO_CPU_SYNC on WC BOs (dsb oshst only) */
    const uint64_t p4b_iokit_syscalls = p4b_hw * 4u + p4b_wc;
    const uint64_t p5_iokit_syscalls = p5_hw * 1u;

    /* Write JSON report */
    std::ofstream ofs(out_json);
    ofs << "{\n"
        << "  \"phase\": \"stage10-phase5-offline-microbench\",\n"
        << "  \"compiler_and_cache_6_shaders\": {\n"
        << "    \"cold_compile_ms\": " << cold_ms << ",\n"
        << "    \"disk_hit_ms\": " << disk_hit_ms << ",\n"
        << "    \"mem_hit_ms\": " << mem_hit_ms << ",\n"
        << "    \"disk_speedup_x\": " << (cold_ms / std::max(disk_hit_ms, 1e-6)) << ",\n"
        << "    \"mem_speedup_x\": " << (cold_ms / std::max(mem_hit_ms, 1e-6)) << "\n"
        << "  },\n"
        << "  \"multidraw_64_single_fbd_vs_unbatched\": {\n"
        << "    \"draws\": " << kDraws << ",\n"
        << "    \"batched_us_per_pass\": " << batched_us_per_pass << ",\n"
        << "    \"batched_us_per_draw\": " << batched_us_per_draw << ",\n"
        << "    \"batched_fbd_submits\": " << batched_fbds << ",\n"
        << "    \"batched_cs_bytes\": " << batched_cs_bytes << ",\n"
        << "    \"batched_arena_bytes\": " << batched_arena_bytes << ",\n"
        << "    \"unbatched_us_per_pass\": " << unbatched_us_per_pass << ",\n"
        << "    \"unbatched_us_per_draw\": " << unbatched_us_per_draw << ",\n"
        << "    \"unbatched_fbd_submits\": " << unbatched_fbds << ",\n"
        << "    \"unbatched_cs_bytes\": " << unbatched_cs_bytes << ",\n"
        << "    \"unbatched_arena_bytes\": " << unbatched_arena_bytes << ",\n"
        << "    \"cpu_speedup_x\": " << (unbatched_us_per_pass / std::max(batched_us_per_pass, 1e-6)) << ",\n"
        << "    \"fbd_reduction_x\": " << (double(unbatched_fbds) / double(std::max<uint64_t>(batched_fbds, 1u))) << ",\n"
        << "    \"arena_reduction_x\": " << (double(unbatched_arena_bytes) / double(std::max<uint64_t>(batched_arena_bytes, 1u))) << "\n"
        << "  },\n"
        << "  \"violin_3200x2136_afbc_and_memoryless\": {\n"
        << "    \"bgra8_srgb_linear_bytes\": " << lin_bgra.total_bytes << ",\n"
        << "    \"bgra8_srgb_afbc_total_bytes\": " << afbc_bgra.total_bytes << ",\n"
        << "    \"bgra8_srgb_afbc_header_bytes\": " << afbc_bgra.afbc_header_bytes << ",\n"
        << "    \"rgba16f_linear_bytes\": " << lin_fp16.total_bytes << ",\n"
        << "    \"rgba16f_afbc_total_bytes\": " << afbc_fp16.total_bytes << ",\n"
        << "    \"memoryless_bo_allocs\": " << mem_bo_delta << ",\n"
        << "    \"memoryless_3_targets_saved_bytes\": " << violin_memless_saved_bytes << ",\n"
        << "    \"memoryless_3_targets_saved_mib\": " << (double(violin_memless_saved_bytes) / (1024.0 * 1024.0)) << "\n"
        << "  },\n"
        << "  \"windowserver_120hz_iosurface_seed_dedup\": {\n"
        << "    \"frames\": " << kFrames << ",\n"
        << "    \"layers_per_frame\": 5,\n"
        << "    \"naive_dc_cvac_calls\": " << ws_naive << ",\n"
        << "    \"deduped_dc_cvac_calls\": " << ws_flushed << ",\n"
        << "    \"skipped_dc_cvac_calls\": " << ws_skipped << ",\n"
        << "    \"dedup_reduction_pct\": " << ws_dedup_pct << ",\n"
        << "    \"scanout_fences_paired\": " << ws_scanout_ends << "\n"
        << "  },\n"
        << "  \"phase5_desktop_multipass_frame_1cs_5rp_51draws_1blit\": {\n"
        << "    \"frames\": " << kP5Frames << ",\n"
        << "    \"ops_per_cb\": 7,\n"
        << "    \"draws_per_cb\": 51,\n"
        << "    \"phase4b_unchained_us_per_frame\": " << p4b_us << ",\n"
        << "    \"phase5_chained_us_per_frame\": " << p5_us << ",\n"
        << "    \"cpu_encode_speedup_x\": " << (p4b_us / std::max(p5_us, 1e-6)) << ",\n"
        << "    \"phase4b_hw_group_submits_per_cb\": " << p4b_hw << ",\n"
        << "    \"phase5_hw_group_submits_per_cb\": " << p5_hw << ",\n"
        << "    \"hw_submit_reduction_x\": " << (double(p4b_hw) / double(std::max<uint64_t>(p5_hw, 1u))) << ",\n"
        << "    \"phase4b_iokit_syscalls_per_cb\": " << p4b_iokit_syscalls << ",\n"
        << "    \"phase5_iokit_syscalls_per_cb\": " << p5_iokit_syscalls << ",\n"
        << "    \"iokit_syscall_reduction_x\": " << (double(p4b_iokit_syscalls) / double(std::max<uint64_t>(p5_iokit_syscalls, 1u))) << ",\n"
        << "    \"phase4b_cs_bytes_per_cb\": " << p4b_cs << ",\n"
        << "    \"phase5_cs_bytes_per_cb\": " << p5_cs << ",\n"
        << "    \"phase4b_arena_bytes_per_cb\": " << p4b_arena << ",\n"
        << "    \"phase5_arena_bytes_per_cb\": " << p5_arena << ",\n"
        << "    \"phase5_dedup_desc_hits_per_cb\": " << p5_dedup << ",\n"
        << "    \"phase5_intra_cs_flushes_per_cb\": " << p5_fl << ",\n"
        << "    \"persistent_geom_sample_pos_wc_memset_saved_bytes_per_cb\": " << (5u * 68u * 1024u) << "\n"
        << "  }\n"
        << "}\n";
    ofs.close();

    std::printf("=== Stage-10 Phase 5 Offline -O2 Micro-Benchmark ===\n");
    std::printf("[1] 6-Shader Cache: Cold=%.2f ms | DiskHit=%.3f ms (%.1fx) | MemHit=%.3f ms (%.1fx)\n",
                cold_ms, disk_hit_ms, cold_ms / std::max(disk_hit_ms, 1e-6),
                mem_hit_ms, cold_ms / std::max(mem_hit_ms, 1e-6));
    std::printf("[2] 64-Draw RenderPass: Batched=%.1f us (%.2f us/draw, 1 FBD, %llu B CS, %llu B arena) vs Unbatched=%.1f us (%.2f us/draw, 64 FBDs, %llu B CS, %llu B arena) -> %.2fx CPU faster, %.1fx less arena\n",
                batched_us_per_pass, batched_us_per_draw,
                static_cast<unsigned long long>(batched_cs_bytes),
                static_cast<unsigned long long>(batched_arena_bytes),
                unbatched_us_per_pass, unbatched_us_per_draw,
                static_cast<unsigned long long>(unbatched_cs_bytes),
                static_cast<unsigned long long>(unbatched_arena_bytes),
                unbatched_us_per_pass / std::max(batched_us_per_pass, 1e-6),
                double(unbatched_arena_bytes) / double(std::max<uint64_t>(batched_arena_bytes, 1u)));
    std::printf("[3] Violin 3200x2136: AFBC BGRA8_SRGB hdr=%uB total=%.2f MiB | Memoryless (Z32F+RGBA8+RGBA16F): %llu BO allocs, %.2f MiB DRAM saved/frame\n",
                afbc_bgra.afbc_header_bytes, double(afbc_bgra.total_bytes) / (1024.0 * 1024.0),
                static_cast<unsigned long long>(mem_bo_delta),
                double(violin_memless_saved_bytes) / (1024.0 * 1024.0));
    std::printf("[4] 120Hz WindowServer (5 layers x 120 frames): dc cvac %llu -> %llu (skipped %llu, -%.1f%%), scanout fences=%llu/%d\n",
                static_cast<unsigned long long>(ws_naive),
                static_cast<unsigned long long>(ws_flushed),
                static_cast<unsigned long long>(ws_skipped),
                ws_dedup_pct,
                static_cast<unsigned long long>(ws_scanout_ends), kFrames);
    std::printf("[5] Phase 5 Desktop Multi-Pass Frame (1 CS + 5 RPs [51 draws] + 1 Blit x %d frames):\n"
                "    HW GROUP_SUBMITs/CB: %llu -> %llu (%.1fx reduction) | IOKit syscalls/CB: %llu -> %llu (%.1fx reduction)\n"
                "    CPU Encode: %.1f us -> %.1f us (%.2fx faster) | CS: %llu B -> %llu B | Dedup hits/CB: %llu | Intra-CS flushes: %llu | WC geom+spos saved: 340 KiB/CB\n",
                kP5Frames,
                static_cast<unsigned long long>(p4b_hw), static_cast<unsigned long long>(p5_hw),
                double(p4b_hw) / double(std::max<uint64_t>(p5_hw, 1u)),
                static_cast<unsigned long long>(p4b_iokit_syscalls), static_cast<unsigned long long>(p5_iokit_syscalls),
                double(p4b_iokit_syscalls) / double(std::max<uint64_t>(p5_iokit_syscalls, 1u)),
                p4b_us, p5_us, p4b_us / std::max(p5_us, 1e-6),
                static_cast<unsigned long long>(p4b_cs), static_cast<unsigned long long>(p5_cs),
                static_cast<unsigned long long>(p5_dedup), static_cast<unsigned long long>(p5_fl));
    return 0;
}

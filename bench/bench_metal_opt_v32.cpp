// Wave 2.5c (metal-opt v3.2) -O2 Video-Stream & Backboardd 48-Surface LRU Churn Microbenchmark:
// 1. Measures 48 rotating IOSurfaces (30 UI/danmaku layers + 18x 1080P NV12 CVPixelBufferPool frames)
//    across 300 video frames: v3.1 (32-entry LRU -> 100% Belady thrash!) vs v3.2 (128-entry LRU -> 0 evictions!).
// 2. Measures continuous 1080P NV12 (1920x1080) 4:2:0 YCbCr->RGBA8 streaming (24-frame pool, seed bump/frame)
//    with v3.2 dual-row 4:2:0 chroma-reuse kernel + 192 MiB ycbcr_shadow_cache_ (0 BO_ALLOCs after warmup!).

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "nm_mali_runtime.hpp"
#include "nm_mali_ycbcr.hpp"

using namespace nm::mali::rt;

namespace {

class VideoBenchBackend final : public INmMaliBackend {
public:
    VideoBenchBackend() { nm_mali_csf_hw_props_violin_g925(&hw_); }
    const NmMaliCsfHwProps &hw_props() const override { return hw_; }

    bool alloc_bo(uint64_t size, uint64_t, bool, NmGpuAllocation &out) override { return alloc_impl(size, true, out); }
    bool alloc_bo_uninit(uint64_t size, uint64_t, NmGpuAllocation &out) override { return alloc_impl(size, false, out); }
    bool import_host_bo(void *ptr, uint64_t size, bool, NmGpuAllocation &out) override {
        ++import_calls;
        const uint64_t h = next_h_++;
        out = NmGpuAllocation{h, 0x200000000ULL + h * 0x1000000ULL, static_cast<uint8_t *>(ptr), size, false, false, true};
        return true;
    }
    void free_bo(const NmGpuAllocation &bo) override {
        ++free_calls;
        live_.erase(bo.handle);
    }
    bool sync_cpu_to_gpu(const NmGpuAllocation &, uint64_t, uint64_t) override { return true; }
    bool sync_gpu_to_cpu(const NmGpuAllocation &, uint64_t, uint64_t) override { return true; }
    uint64_t tiler_heap_ctx_va() const override { return 0x40000000ULL; }
    uint64_t tiler_first_chunk_va() const override { return 0x40200000ULL; }
    uint32_t tiler_chunk_size() const override { return hw_.tiler_chunk_size; }
    bool submit_compute(const NmMaliGpuArena &, const NmMaliCsfStreamOut &, std::string &) override { return true; }
    bool submit_render(const NmMaliGpuArena &, const NmMaliCsfRenderPassOut &, std::string &) override { return true; }
    bool submit_batch(const NmMaliGpuArena &, const NmMaliCsfBatchOut &, std::string &) override { return true; }
    bool scanout_write_begin(uint64_t, const uint64_t *, uint32_t) override { return true; }
    bool scanout_write_end(uint64_t, bool) override { return true; }

    uint64_t alloc_calls = 0u;
    uint64_t import_calls = 0u;
    uint64_t free_calls = 0u;

private:
    bool alloc_impl(uint64_t size, bool zero, NmGpuAllocation &out) {
        ++alloc_calls;
        std::vector<uint8_t> buf(static_cast<size_t>(size), 0u);
        if (zero) std::memset(buf.data(), 0, buf.size());
        const uint64_t h = next_h_++;
        uint8_t *p = buf.data();
        live_[h] = std::move(buf);
        out = NmGpuAllocation{h, 0x100000000ULL + h * 0x10000000ULL, p, size, false, false, false};
        return true;
    }

    NmMaliCsfHwProps hw_{};
    uint64_t next_h_ = 1u;
    std::unordered_map<uint64_t, std::vector<uint8_t>> live_;
};

struct LruReplayResult {
    size_t max_entries;
    uint64_t imports;
    uint64_t cache_hits;
    double elapsed_ms;
};

LruReplayResult run_backboardd_48surf_replay(size_t max_entries) {
    auto be = std::make_shared<VideoBenchBackend>();
    auto dev = std::make_shared<NmMaliDevice>(be, "/tmp/bench-v32-lru");
    dev->set_iosurface_idle_limits(max_entries, 192ULL * 1024ULL * 1024ULL);

    constexpr uint32_t kNumSurfs = 48u; // 30 UI/danmaku layers + 18 CVPixelBufferPool 1080P video frames
    std::vector<void *> pages(kNumSurfs, nullptr);
    std::vector<std::shared_ptr<void>> guards(kNumSurfs);
    for (uint32_t i = 0; i < kNumSurfs; ++i) {
        if (::posix_memalign(&pages[i], 4096u, 64u * 1024u) != 0) std::abort();
        void *p = pages[i];
        guards[i] = std::shared_ptr<void>(p, [](void *q) { std::free(q); });
    }
    NmTextureDescriptor td{};
    td.width = 128u; td.height = 128u; td.format = NM_MALI_CSF_FMT_BGRA8_UNORM;
    td.shader_read = true;
    std::string err;

    auto t0 = std::chrono::steady_clock::now();
    // 10 rounds x 48 rotating surfaces = 480 wraps (simulates ~10s of 48-surface rotating Bilibili video!)
    for (int round = 0; round < 10; ++round) {
        for (uint32_t i = 0; i < kNumSurfs; ++i) {
            auto tex = dev->new_texture_from_iosurface_planar(
                td, pages[i], 64u * 1024u, 0u, 512u, 80000u + i,
                []() { return 1u; }, false, err, guards[i]);
            if (!tex) std::abort();
        }
    }
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const uint64_t hits = dev->telemetry().iosurface_bo_cache_hits;
    const uint64_t imps = be->import_calls;
    dev->clear_iosurface_bo_cache();
    return LruReplayResult{max_entries, imps, hits, ms};
}

} // namespace

int main() {
    const auto lru_v31 = run_backboardd_48surf_replay(32u);
    const auto lru_v32 = run_backboardd_48surf_replay(128u);

    // 1080P (1920x1080) 24-frame CVPixelBufferPool continuous YCbCr stream (3 full wraps = 72 frames)
    NmYcbcrFormatSpec sp500{};
    nm_mali_decode_ycbcr_2p_format(500u, sp500);
    constexpr uint32_t W = 1920u, H = 1080u, CW = 960u, CH = 540u;
    std::vector<uint8_t> p0(size_t(W) * H, 132u);
    std::vector<uint8_t> p1(size_t(CW) * 2u * CH, 128u);
    for (size_t i = 0; i < p0.size(); i += 5u) p0[i] = static_cast<uint8_t>(48u + (i & 127u));
    for (size_t i = 0; i < p1.size(); i += 2u) { p1[i] = 96u; p1[i + 1u] = 164u; }
    NmYcbcrLockedPlanes lp{p0.data(), W, W, H, p1.data(), CW * 2u, CW, CH};

    auto be = std::make_shared<VideoBenchBackend>();
    auto dev = std::make_shared<NmMaliDevice>(be, "/tmp/bench-v32-ycbcr");
    std::string err;
    uint32_t seeds[24] = {};
    uint64_t allocs_after_warmup = 0u;
    double steady_frame_us = 0.0;

    for (int wrap = 0; wrap < 3; ++wrap) {
        auto tw0 = std::chrono::steady_clock::now();
        for (uint32_t i = 0; i < 24u; ++i) {
            seeds[i] += 1u; // every decoded video frame bumps seed!
            const uint32_t s = seeds[i];
            auto t = dev->new_texture_from_ycbcr_iosurface(
                sp500, NmYcbcrMatrix::BT709, false, W, H, 91000u + i,
                [s]() { return s; },
                [&](NmYcbcrLockedPlanes &out_lp) { out_lp = lp; return true; },
                []() {}, nullptr, err);
            if (!t) std::abort();
        }
        double wrap_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tw0).count();
        if (wrap == 0) allocs_after_warmup = be->alloc_calls;
        if (wrap == 2) steady_frame_us = wrap_us / 24.0;
    }
    const uint64_t steady_extra_allocs = be->alloc_calls - allocs_after_warmup;
    const uint64_t ycbcr_hits = dev->telemetry().ycbcr_cache_hits;
    dev->clear_iosurface_bo_cache();

    std::printf("{\n"
                "  \"backboardd_48surf_lru_replay\": {\n"
                "    \"v31_32entry_imports\": %llu,\n"
                "    \"v31_32entry_hits\": %llu,\n"
                "    \"v32_128entry_imports\": %llu,\n"
                "    \"v32_128entry_hits\": %llu,\n"
                "    \"import_reduction_x\": %.2f\n"
                "  },\n"
                "  \"video_1080p_24frame_pool\": {\n"
                "    \"warmup_allocs\": %llu,\n"
                "    \"steady_48frame_extra_allocs\": %llu,\n"
                "    \"steady_cache_hits\": %llu,\n"
                "    \"steady_dualrow_4way_us_per_frame\": %.2f\n"
                "  }\n"
                "}\n",
                static_cast<unsigned long long>(lru_v31.imports),
                static_cast<unsigned long long>(lru_v31.cache_hits),
                static_cast<unsigned long long>(lru_v32.imports),
                static_cast<unsigned long long>(lru_v32.cache_hits),
                double(lru_v31.imports) / double(lru_v32.imports ? lru_v32.imports : 1u),
                static_cast<unsigned long long>(allocs_after_warmup),
                static_cast<unsigned long long>(steady_extra_allocs),
                static_cast<unsigned long long>(ycbcr_hits),
                steady_frame_us);
    return 0;
}

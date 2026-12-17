// SPDX-License-Identifier: MIT
// Wave 3.0h -O2 Before-vs-After Host Microbenchmark:
// Quantifies:
//   1. Small-Buffer Churn (2,000 rounds x 32 buffers 64B..16KiB): backend BO syscalls,
//      heap allocs (global operator new), and CPU time (us/round & us/buf).
//   2. Per-CB Synchronous Dispatch Submit (BENCH_DISPATCH_SUBMIT equivalent: 2,000 CBs):
//      heap allocs/CB and CPU time (us/submit).
//   3. Batched Compute Dispatches (BENCH_DISPATCH_RAW / INDEP equivalent: 2,000 dispatches):
//      heap allocs and CPU time (us/dispatch).
//
// Compiles identically against BOTH wave3.0e baseline and wave3.0h optimized trees!

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <unordered_map>
#include <vector>

#include "nm_mali_runtime.hpp"
#include "nm_mali_test_shaders.hpp"

using namespace nm::mali::rt;
using namespace nm::mali;
using namespace nm::mali::test_shaders;

namespace {

std::atomic<uint64_t> g_heap_allocs{0u};
std::atomic<uint64_t> g_heap_bytes{0u};
std::atomic<bool> g_count_heap{false};

} // namespace

__attribute__((noinline)) void *operator new(std::size_t sz) {
    if (g_count_heap.load(std::memory_order_relaxed)) {
        g_heap_allocs.fetch_add(1u, std::memory_order_relaxed);
        g_heap_bytes.fetch_add(sz, std::memory_order_relaxed);
    }
    void *p = std::malloc(sz ? sz : 1u);
    if (!p) throw std::bad_alloc();
    return p;
}

__attribute__((noinline)) void *operator new[](std::size_t sz) {
    return ::operator new(sz);
}

__attribute__((noinline)) void operator delete(void *p) noexcept { std::free(p); }
__attribute__((noinline)) void operator delete(void *p, std::size_t) noexcept { std::free(p); }
__attribute__((noinline)) void operator delete[](void *p) noexcept { std::free(p); }
__attribute__((noinline)) void operator delete[](void *p, std::size_t) noexcept { std::free(p); }

namespace {

// Lightweight mock backend modeling real XringMaliLiveBackend BO allocation overhead
// (4 KiB-aligned backing store allocation + mutex + VA map tracking, no pandecode).
class BenchMockBackend final : public INmMaliBackend {
public:
    BenchMockBackend() {
        nm_mali_csf_hw_props_violin_g925(&hw_);
        NmGpuAllocation heap_bo{};
        (void)alloc_impl(4096u, false, heap_bo);
        tiler_heap_ctx_va_ = heap_bo.gpu_va;
        reset_stats();
    }

    ~BenchMockBackend() override {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto &kv : bos_) {
            std::free(kv.second.ptr);
        }
        bos_.clear();
    }

    void reset_stats() {
        std::lock_guard<std::mutex> lk(mu_);
        alloc_calls = 0u;
        free_calls = 0u;
        sync_calls = 0u;
        submit_calls = 0u;
        alloc_bytes = 0u;
    }

    const NmMaliCsfHwProps &hw_props() const override { return hw_; }

    bool alloc_bo(uint64_t size, uint64_t, bool, NmGpuAllocation &out) override {
        return alloc_impl(size, true, out);
    }

    bool alloc_bo_uninit(uint64_t size, uint64_t, NmGpuAllocation &out) override {
        return alloc_impl(size, false, out);
    }

    bool import_host_bo(void *ptr, uint64_t size, bool, NmGpuAllocation &out) override {
        std::lock_guard<std::mutex> lk(mu_);
        const uint64_t h = next_h_++;
        out = NmGpuAllocation{h, 0x200000000ULL + h * 0x1000000ULL, static_cast<uint8_t *>(ptr), size, false, false, true};
        return true;
    }

    void free_bo(const NmGpuAllocation &bo) override {
        std::lock_guard<std::mutex> lk(mu_);
        ++free_calls;
        auto it = bos_.find(bo.handle);
        if (it != bos_.end()) {
            std::free(it->second.ptr);
            bos_.erase(it);
        }
    }

    bool sync_cpu_to_gpu(const NmGpuAllocation &, uint64_t, uint64_t) override {
        sync_calls.fetch_add(1u, std::memory_order_relaxed);
        return true;
    }

    bool sync_gpu_to_cpu(const NmGpuAllocation &, uint64_t, uint64_t) override {
        sync_calls.fetch_add(1u, std::memory_order_relaxed);
        return true;
    }

    bool scanout_write_begin(uint64_t, const uint64_t *, uint32_t) override { return true; }
    bool scanout_write_end(uint64_t, bool) override { return true; }
    uint64_t tiler_heap_ctx_va() const override { return tiler_heap_ctx_va_; }
    uint64_t tiler_first_chunk_va() const override { return 0x40200000ULL; }
    uint32_t tiler_chunk_size() const override { return hw_.tiler_chunk_size; }
    bool submit_compute(const NmMaliGpuArena &, const NmMaliCsfStreamOut &, std::string &) override {
        submit_calls.fetch_add(1u, std::memory_order_relaxed);
        return true;
    }
    bool submit_render(const NmMaliGpuArena &, const NmMaliCsfRenderPassOut &, std::string &) override {
        submit_calls.fetch_add(1u, std::memory_order_relaxed);
        return true;
    }
    bool submit_batch(const NmMaliGpuArena &, const NmMaliCsfBatchOut &, std::string &) override {
        submit_calls.fetch_add(1u, std::memory_order_relaxed);
        return true;
    }

    uint64_t alloc_calls = 0u;
    uint64_t free_calls = 0u;
    uint64_t alloc_bytes = 0u;
    std::atomic<uint64_t> sync_calls{0u};
    std::atomic<uint64_t> submit_calls{0u};

private:
    struct BoEntry { void *ptr = nullptr; uint64_t sz = 0u; };

    bool alloc_impl(uint64_t size, bool zero, NmGpuAllocation &out) {
        std::lock_guard<std::mutex> lk(mu_);
        // Mirror iPadOS 16 KiB minimum BO allocation quantum
        uint64_t aligned_sz = (size + 16383u) & ~uint64_t(16383u);
        if (aligned_sz < 16384u) aligned_sz = 16384u;
        void *p = nullptr;
        if (::posix_memalign(&p, 4096u, static_cast<size_t>(aligned_sz)) != 0 || !p) return false;
        if (zero) std::memset(p, 0, static_cast<size_t>(aligned_sz));
        const uint64_t h = next_h_++;
        const uint64_t va = next_va_;
        next_va_ += ((aligned_sz + 0xFFFFULL) & ~0xFFFFULL);
        bos_[h] = BoEntry{p, aligned_sz};
        ++alloc_calls;
        alloc_bytes += aligned_sz;
        out = NmGpuAllocation{h, va, static_cast<uint8_t *>(p), aligned_sz, false, false, false};
        return true;
    }

    NmMaliCsfHwProps hw_{};
    mutable std::mutex mu_;
    uint64_t next_h_ = 1u;
    uint64_t next_va_ = 0x100000000ULL;
    uint64_t tiler_heap_ctx_va_ = 0u;
    std::unordered_map<uint64_t, BoEntry> bos_;
};

static double elapsed_us(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
}

} // namespace

int main(int argc, char **argv) {
    const std::string cache_dir = (argc >= 2) ? argv[1] : "/tmp/bench-w30h-cache";
    const std::string label = (argc >= 3) ? argv[2] : "unknown";

    auto be = std::make_shared<BenchMockBackend>();
    auto dev = std::make_shared<NmMaliDevice>(be, cache_dir);
    auto q = dev->new_command_queue();
    std::string err;

    auto cs_built = build_cs_ssbo_add();
    auto lib = dev->new_library_with_prebuilt({{std::move(cs_built.mod), std::move(cs_built.ep)}});
    auto fn = lib->new_function("cs_ssbo_add", err);
    fn->library = lib;
    auto cs_pso = dev->new_compute_pipeline(fn, NmMaliCompileOptions{}, err);
    if (!cs_pso) {
        std::fprintf(stderr, "PSO compile failed: %s\n", err.c_str());
        return 1;
    }

    // Warmup queue worker thread + arena_bo + arena_shadow_buf
    {
        auto b0 = dev->new_buffer(4096u, nullptr, err);
        auto b1 = dev->new_buffer(4096u, nullptr, err);
        for (int i = 0; i < 10; ++i) {
            auto cb = q->new_command_buffer();
            auto enc = cb->new_compute_encoder();
            enc->set_pipeline(cs_pso);
            enc->set_buffer(b0, 0u, 0u);
            enc->set_buffer(b1, 0u, 1u);
            enc->dispatch_threadgroups(1u, 1u, 1u, 64u, 1u, 1u);
            enc->end_encoding();
            if (!cb->commit_and_wait(err)) return 1;
        }
    }

    // ---- Benchmark 1: Small-Buffer Churn (1,000 frames x 96 live transient buffers 64B..4KiB) ----
    // Exceeds the 64-entry backend BO pool so it stresses real KMD BO_ALLOC/BO_FREE churn!
    uint64_t sb_bo_allocs = 0u, sb_bo_frees = 0u, sb_bo_bytes = 0u, sb_heap_allocs = 0u;
    double sb_total_us = 0.0;
    {
        constexpr int kFrames = 500;
        constexpr int kBufsPerFrame = 96;
        const uint64_t sizes[8] = {64u, 128u, 256u, 512u, 1024u, 2048u, 4096u, 8192u};
        std::vector<uint8_t> init_payload(8192u, 0x42u);
        std::vector<std::shared_ptr<NmMaliBuffer>> live(kBufsPerFrame);

        be->reset_stats();
        g_heap_allocs.store(0u, std::memory_order_relaxed);
        g_count_heap.store(true, std::memory_order_relaxed);
        auto t0 = std::chrono::steady_clock::now();

        for (int f = 0; f < kFrames; ++f) {
            for (int i = 0; i < kBufsPerFrame; ++i) {
                const uint64_t sz = sizes[i & 7];
                const void *init = (i & 1) ? init_payload.data() : nullptr;
                live[static_cast<size_t>(i)] = dev->new_buffer(sz, init, err);
                if (!live[static_cast<size_t>(i)]) std::abort();
            }
            // Drop all 96 buffers at frame end
            for (int i = 0; i < kBufsPerFrame; ++i) {
                live[static_cast<size_t>(i)].reset();
            }
        }

        sb_total_us = elapsed_us(t0);
        g_count_heap.store(false, std::memory_order_relaxed);
        sb_heap_allocs = g_heap_allocs.load(std::memory_order_relaxed);
        sb_bo_allocs = be->alloc_calls;
        sb_bo_frees = be->free_calls;
        sb_bo_bytes = be->alloc_bytes;
    }

    // ---- Benchmark 2: Per-CB Synchronous Dispatch Submit (BENCH_DISPATCH_SUBMIT: 2,000 submits) ----
    uint64_t sub_heap_allocs = 0u;
    double sub_us_per_cb = 0.0;
    {
        constexpr int kSubmits = 2000;
        auto b0 = dev->new_buffer(4096u, nullptr, err);
        auto b1 = dev->new_buffer(4096u, nullptr, err);
        // Warmup 16 submits
        for (int i = 0; i < 16; ++i) {
            auto cb = q->new_command_buffer();
            auto enc = cb->new_compute_encoder();
            enc->set_pipeline(cs_pso);
            enc->set_buffer(b0, 0u, 0u);
            enc->set_buffer(b1, 0u, 1u);
            enc->dispatch_threadgroups(1u, 1u, 1u, 64u, 1u, 1u);
            enc->end_encoding();
            if (!cb->commit_and_wait(err)) std::abort();
        }
        be->reset_stats();
        g_heap_allocs.store(0u, std::memory_order_relaxed);
        g_count_heap.store(true, std::memory_order_relaxed);
        auto t0 = std::chrono::steady_clock::now();

        for (int i = 0; i < kSubmits; ++i) {
            auto cb = q->new_command_buffer();
            auto enc = cb->new_compute_encoder();
            enc->set_pipeline(cs_pso);
            enc->set_buffer(b0, 0u, 0u);
            enc->set_buffer(b1, 0u, 1u);
            enc->dispatch_threadgroups(1u, 1u, 1u, 64u, 1u, 1u);
            enc->end_encoding();
            if (!cb->commit_and_wait(err)) std::abort();
        }

        const double dt = elapsed_us(t0);
        g_count_heap.store(false, std::memory_order_relaxed);
        sub_heap_allocs = g_heap_allocs.load(std::memory_order_relaxed);
        sub_us_per_cb = dt / double(kSubmits);
    }

    // ---- Benchmark 3: Batched Compute Dispatches (BENCH_DISPATCH_INDEP: 50 CBs x 128 dispatches) ----
    uint64_t disp_heap_allocs = 0u;
    double disp_us_per_op = 0.0;
    {
        constexpr int kBatches = 50;
        constexpr int kDisps = 128;
        std::shared_ptr<NmMaliBuffer> bufs[8];
        for (int i = 0; i < 8; ++i) bufs[i] = dev->new_buffer(4096u, nullptr, err);
        auto out_b = dev->new_buffer(4096u, nullptr, err);

        // Warmup 2 batches so queue worker scratch/arena reaches steady state
        for (int w = 0; w < 2; ++w) {
            auto cb = q->new_command_buffer();
            auto enc = cb->new_compute_encoder();
            enc->set_pipeline(cs_pso);
            enc->set_buffer(out_b, 0u, 1u);
            for (int d = 0; d < kDisps; ++d) {
                enc->set_buffer(bufs[d & 7], 0u, 0u);
                enc->dispatch_threadgroups(1u, 1u, 1u, 64u, 1u, 1u);
            }
            enc->end_encoding();
            if (!cb->commit_and_wait(err)) std::abort();
        }

        be->reset_stats();
        g_heap_allocs.store(0u, std::memory_order_relaxed);
        g_count_heap.store(true, std::memory_order_relaxed);
        auto t0 = std::chrono::steady_clock::now();

        for (int b = 0; b < kBatches; ++b) {
            auto cb = q->new_command_buffer();
            auto enc = cb->new_compute_encoder();
            enc->set_pipeline(cs_pso);
            enc->set_buffer(out_b, 0u, 1u);
            for (int d = 0; d < kDisps; ++d) {
                enc->set_buffer(bufs[d & 7], 0u, 0u);
                enc->dispatch_threadgroups(1u, 1u, 1u, 64u, 1u, 1u);
            }
            enc->end_encoding();
            if (!cb->commit_and_wait(err)) std::abort();
        }

        const double dt = elapsed_us(t0);
        g_count_heap.store(false, std::memory_order_relaxed);
        disp_heap_allocs = g_heap_allocs.load(std::memory_order_relaxed);
        disp_us_per_op = dt / double(kBatches * kDisps);
    }

    std::printf("{\n"
                "  \"label\": \"%s\",\n"
                "  \"small_buf_churn_48000_bufs\": {\n"
                "    \"bo_alloc_calls\": %llu,\n"
                "    \"bo_free_calls\": %llu,\n"
                "    \"bo_alloc_bytes\": %llu,\n"
                "    \"heap_allocs\": %llu,\n"
                "    \"total_ms\": %.3f,\n"
                "    \"us_per_buf\": %.4f\n"
                "  },\n"
                "  \"dispatch_submit_2000_cbs\": {\n"
                "    \"heap_allocs\": %llu,\n"
                "    \"heap_allocs_per_cb\": %.2f,\n"
                "    \"us_per_submit\": %.3f\n"
                "  },\n"
                "  \"batched_dispatch_6400_ops\": {\n"
                "    \"heap_allocs\": %llu,\n"
                "    \"heap_allocs_per_dispatch\": %.2f,\n"
                "    \"us_per_dispatch\": %.4f\n"
                "  }\n"
                "}\n",
                label.c_str(),
                static_cast<unsigned long long>(sb_bo_allocs),
                static_cast<unsigned long long>(sb_bo_frees),
                static_cast<unsigned long long>(sb_bo_bytes),
                static_cast<unsigned long long>(sb_heap_allocs),
                sb_total_us / 1000.0,
                sb_total_us / 48000.0,
                static_cast<unsigned long long>(sub_heap_allocs),
                double(sub_heap_allocs) / 2000.0,
                sub_us_per_cb,
                static_cast<unsigned long long>(disp_heap_allocs),
                double(disp_heap_allocs) / 6400.0,
                disp_us_per_op);
    return 0;
}

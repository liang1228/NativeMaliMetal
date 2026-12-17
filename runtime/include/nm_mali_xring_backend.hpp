// SPDX-License-Identifier: MIT
// Stage-10 NativeMaliMetal Phase 3: Live iPadOS 27 arm64e Backend over XringMaliCsfABI.h v2
// Pure C++20 direct IOKit transport (zero Vulkan, zero PanVK, zero metal2vulkan, zero Rust FFI).
#pragma once

#include "nm_mali_runtime.hpp"
#include "xring_mali_transport.hpp"

#include <atomic>
#include <chrono>
#include <cstring>
#include <array>
#include <deque>
#include <vector>
#include <mutex>
#include <string>

namespace nm::mali::rt {

struct XringMaliBackendProf {
    uint64_t sub_cnt = 0u;
    uint64_t sub_wall_us = 0u;
    uint64_t sub_exec_us = 0u;
    uint64_t lock_wait_us = 0u;
    uint64_t alloc_cnt = 0u;
    uint64_t alloc_us = 0u;
    uint64_t imp_cnt = 0u;
    uint64_t imp_us = 0u;
    uint64_t free_cnt = 0u;
    uint64_t free_us = 0u;
    uint64_t sync_cnt = 0u;
    uint64_t sync_us = 0u;
    uint64_t pool_hits = 0u;
};

class XringMaliLiveBackend final : public INmMaliBackend {
public:
    static inline uint64_t now_us() {
        return static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count());
    }

    XringMaliBackendProf prof_snapshot() const {
        return XringMaliBackendProf{
            prof_sub_cnt_.load(std::memory_order_relaxed),
            prof_sub_wall_us_.load(std::memory_order_relaxed),
            prof_sub_exec_us_.load(std::memory_order_relaxed),
            prof_lock_wait_us_.load(std::memory_order_relaxed),
            prof_alloc_cnt_.load(std::memory_order_relaxed),
            prof_alloc_us_.load(std::memory_order_relaxed),
            prof_imp_cnt_.load(std::memory_order_relaxed),
            prof_imp_us_.load(std::memory_order_relaxed),
            prof_free_cnt_.load(std::memory_order_relaxed),
            prof_free_us_.load(std::memory_order_relaxed),
            prof_sync_cnt_.load(std::memory_order_relaxed),
            prof_sync_us_.load(std::memory_order_relaxed),
            prof_pool_hits_.load(std::memory_order_relaxed),
        };
    }

    XringMaliLiveBackend() {
        nm_mali_csf_hw_props_violin_g925(&hw_);
    }

    ~XringMaliLiveBackend() override {
        shutdown();
    }

    bool open_device(std::string &err, uint32_t accel_service_port = 0u) {
        std::scoped_lock lk(bo_mu_, submit_mu_);
        if (opened_) return true;
        const char *c_err = nullptr;
        if (!transport_.open_service(accel_service_port, &c_err)) {
            err = c_err ? c_err : "XringMaliTransport::open failed";
            return false;
        }
        hw_ = transport_.make_hw_props();

        /* Create 2-queue CSF group (queue 0: Compute / Vertex+Tiler, queue 1: Fragment) */
        if (!transport_.create_group(2u)) {
            err = "XringMaliTransport::create_group(2) failed";
            transport_.close();
            return false;
        }
        if (!transport_.create_tiler_heap(2u * 1024u * 1024u, 8u, 16u)) {
            err = "XringMaliTransport::create_tiler_heap failed";
            transport_.close();
            return false;
        }
        opened_.store(true, std::memory_order_release);
        return true;
    }

    void shutdown() {
        std::scoped_lock lk(bo_mu_, submit_mu_);
        if (!opened_) return;
        opened_.store(false, std::memory_order_release);
        for (auto &b : bo_buckets_) b.clear();
        bo_pool_entries_ = 0u;
        bo_pool_bytes_ = 0u;
        large_bo_pool_.clear();
        large_pool_bytes_ = 0u;
        transport_.close();
    }

    bool is_open() const { return opened_.load(std::memory_order_acquire); }
    const XringMaliAbiDeviceInfo &abi_device_info() const { return transport_.device_info(); }

    const NmMaliCsfHwProps &hw_props() const override { return hw_; }

    bool alloc_bo(uint64_t size, uint64_t align, bool executable, NmGpuAllocation &out) override {
        return alloc_bo_impl(size, align, executable, true /* zero_on_reuse */, out);
    }

    bool alloc_bo_uninit(uint64_t size, uint64_t align, NmGpuAllocation &out) override {
        return alloc_bo_impl(size, align, false /* executable */, false /* zero_on_reuse */, out);
    }

    bool alloc_bo_impl(uint64_t size, uint64_t /*align*/, bool executable, bool zero_on_reuse, NmGpuAllocation &out) {
        const uint64_t tw0 = now_us();
        uint64_t req_bytes = size ? size : kPoolMinBytes;
        const uint64_t zero_bytes = req_bytes;
        bool hit_pool = false;
        uint64_t t0 = tw0;
        {
            std::lock_guard<std::mutex> lk(bo_mu_);
            t0 = now_us();
            prof_lock_wait_us_.fetch_add(t0 - tw0, std::memory_order_relaxed);
            if (!opened_.load(std::memory_order_acquire)) return false;

            /* Wave 2.4 v2: O(1) size-classed LIFO BO recycle pool (16 KiB .. 4 MiB). */
            if (!executable && req_bytes <= kPoolMaxBoBytes) {
                const uint32_t bidx = bucket_index_for(req_bytes);
                const uint64_t bucket = kPoolMinBytes << bidx;
                auto &vec = bo_buckets_[bidx];
                if (!vec.empty()) {
                    out = vec.back();
                    vec.pop_back();
                    bo_pool_entries_--;
                    bo_pool_bytes_ -= out.size_bytes;
                    hit_pool = true;
                } else {
                    req_bytes = bucket;
                }
            } else if (!executable && req_bytes <= kLargePoolMaxBoBytes && !large_bo_pool_.empty()) {
                /* Wave 3.0c P1-3: Best-fit recycle for 4 MiB < size <= 32 MiB (<= 25% slack).
                 * Eliminates kernel BO_ALLOC/SMMU churn on 1080p/2K/3.2K textures & RTs across ALL apps! */
                const uint64_t max_ok = req_bytes + (req_bytes >> 2u);
                size_t best_idx = large_bo_pool_.size();
                uint64_t best_sz = UINT64_MAX;
                for (size_t i = 0u; i < large_bo_pool_.size(); ++i) {
                    const uint64_t csz = large_bo_pool_[i].size_bytes;
                    if (csz >= req_bytes && csz <= max_ok && csz < best_sz) {
                        best_sz = csz;
                        best_idx = i;
                    }
                }
                if (best_idx < large_bo_pool_.size()) {
                    out = large_bo_pool_[best_idx];
                    large_pool_bytes_ -= out.size_bytes;
                    large_bo_pool_.erase(large_bo_pool_.begin() + static_cast<ptrdiff_t>(best_idx));
                    hit_pool = true;
                }
            }
            if (!hit_pool) {
                ios::XringMaliBo xbo{};
                /* DEC-024: EXEC BOs get EXEC|WC; data BOs get WC; all CPU maps pass 0x401u inside transport. */
                bool ok = transport_.alloc_bo(req_bytes, executable, xbo);
                if (!ok && (bo_pool_entries_ > 0u || !large_bo_pool_.empty())) {
                    /* Wave 2.4 v2 + v3.1: Jetsam/OOM drain-and-retry prevents arena/texture BO failures! */
                    drain_pool_locked();
                    ok = transport_.alloc_bo(req_bytes, executable, xbo);
                }
                prof_alloc_cnt_.fetch_add(1u, std::memory_order_relaxed);
                prof_alloc_us_.fetch_add(now_us() - t0, std::memory_order_relaxed);
                if (!ok) {
                    return false;
                }
                out = NmGpuAllocation{
                    xbo.handle, xbo.gpu_va, xbo.cpu_ptr,
                    xbo.bytes, executable, false, false
                };
                return true;
            }
        }
        /* Perform WC zero-fill OUTSIDE bo_mu_ only when caller requires zeroed contents (skip on full overwrite!). */
        if (zero_on_reuse && out.cpu_ptr) {
            std::memset(out.cpu_ptr, 0, static_cast<size_t>(std::min<uint64_t>(zero_bytes, out.size_bytes)));
            ios::arm64_dsb_oshst();
        }
        prof_pool_hits_.fetch_add(1u, std::memory_order_relaxed);
        prof_alloc_cnt_.fetch_add(1u, std::memory_order_relaxed);
        prof_alloc_us_.fetch_add(now_us() - t0, std::memory_order_relaxed);
        return true;
    }

    bool alloc_bo_gpu_only(uint64_t size, uint64_t /*align*/, NmGpuAllocation &out) override {
        const uint64_t tw0 = now_us();
        std::lock_guard<std::mutex> lk(bo_mu_);
        const uint64_t t0 = now_us();
        prof_lock_wait_us_.fetch_add(t0 - tw0, std::memory_order_relaxed);
        if (!opened_.load(std::memory_order_acquire)) return false;
        ios::XringMaliBo xbo{};
        bool ok = transport_.alloc_bo_gpu_only(size, xbo);
        if (!ok && (bo_pool_entries_ > 0u || !large_bo_pool_.empty())) {
            drain_pool_locked();
            ok = transport_.alloc_bo_gpu_only(size, xbo);
        }
        prof_alloc_cnt_.fetch_add(1u, std::memory_order_relaxed);
        prof_alloc_us_.fetch_add(now_us() - t0, std::memory_order_relaxed);
        if (!ok) {
            return false;
        }
        out = NmGpuAllocation{
            xbo.handle, xbo.gpu_va, nullptr,
            xbo.bytes, false, false, false
        };
        return true;
    }

    std::string last_alloc_error() const override {
        std::lock_guard<std::mutex> lk(bo_mu_);
        return transport_.last_error();
    }

    bool import_host_bo(void *user_ptr, uint64_t size, bool read_only, NmGpuAllocation &out) override {
        return import_host_bo_ex(user_ptr, size, read_only, false, out);
    }

    bool import_host_bo_ex(void *user_ptr, uint64_t size, bool read_only,
                           bool seed_tracked, NmGpuAllocation &out) override {
        const uint64_t tw0 = now_us();
        std::lock_guard<std::mutex> lk(bo_mu_);
        const uint64_t t0 = now_us();
        prof_lock_wait_us_.fetch_add(t0 - tw0, std::memory_order_relaxed);
        if (!opened_.load(std::memory_order_acquire)) return false;
        ios::XringMaliBo xbo{};
        const bool ok = transport_.import_bo(user_ptr, size, read_only, xbo, seed_tracked);
        prof_imp_cnt_.fetch_add(1u, std::memory_order_relaxed);
        prof_imp_us_.fetch_add(now_us() - t0, std::memory_order_relaxed);
        if (!ok) {
            return false;
        }
        out = NmGpuAllocation{
            xbo.handle, xbo.gpu_va, xbo.cpu_ptr,
            xbo.bytes, false, false, true
        };
        return true;
    }

    void free_bo(const NmGpuAllocation &bo) override {
        const uint64_t tw0 = now_us();
        std::lock_guard<std::mutex> lk(bo_mu_);
        const uint64_t t0 = now_us();
        prof_lock_wait_us_.fetch_add(t0 - tw0, std::memory_order_relaxed);
        if (!opened_.load(std::memory_order_acquire) || bo.handle == 0u) return;
        if (!bo.executable && !bo.host_imported && !bo.external && bo.cpu_ptr != nullptr &&
            bo.size_bytes >= kPoolMinBytes && bo.size_bytes <= kPoolMaxBoBytes &&
            (bo.size_bytes & (bo.size_bytes - 1u)) == 0u) {
            while (bo_pool_entries_ > 0u &&
                   (bo_pool_entries_ >= kPoolMaxEntries || bo_pool_bytes_ + bo.size_bytes > kPoolMaxTotalBytes)) {
                /* Evict largest idle bucket first under byte pressure, or oldest non-empty bucket */
                bool evicted = false;
                for (int bi = int(kPoolBucketCount) - 1; bi >= 0; --bi) {
                    auto &bv = bo_buckets_[static_cast<size_t>(bi)];
                    if (!bv.empty()) {
                        const NmGpuAllocation evict = bv.front();
                        bv.erase(bv.begin());
                        bo_pool_entries_--;
                        bo_pool_bytes_ -= evict.size_bytes;
                        (void)transport_.free_bo(evict.handle);
                        evicted = true;
                        break;
                    }
                }
                if (!evicted) break;
            }
            if (bo_pool_entries_ < kPoolMaxEntries && bo_pool_bytes_ + bo.size_bytes <= kPoolMaxTotalBytes) {
                const uint32_t bidx = bucket_index_for(bo.size_bytes);
                bo_buckets_[bidx].push_back(bo);
                bo_pool_entries_++;
                bo_pool_bytes_ += bo.size_bytes;
                prof_free_cnt_.fetch_add(1u, std::memory_order_relaxed);
                prof_free_us_.fetch_add(now_us() - t0, std::memory_order_relaxed);
                return;
            }
        }
        if (!bo.executable && !bo.host_imported && !bo.external && bo.cpu_ptr != nullptr &&
            bo.size_bytes > kPoolMaxBoBytes && bo.size_bytes <= kLargePoolMaxBoBytes) {
            while (!large_bo_pool_.empty() &&
                   (large_bo_pool_.size() >= kLargePoolMaxEntries ||
                    large_pool_bytes_ + bo.size_bytes > kLargePoolMaxTotalBytes)) {
                const NmGpuAllocation evict = large_bo_pool_.front();
                large_bo_pool_.erase(large_bo_pool_.begin());
                large_pool_bytes_ -= evict.size_bytes;
                (void)transport_.free_bo(evict.handle);
            }
            if (large_bo_pool_.size() < kLargePoolMaxEntries &&
                large_pool_bytes_ + bo.size_bytes <= kLargePoolMaxTotalBytes) {
                large_bo_pool_.push_back(bo);
                large_pool_bytes_ += bo.size_bytes;
                prof_free_cnt_.fetch_add(1u, std::memory_order_relaxed);
                prof_free_us_.fetch_add(now_us() - t0, std::memory_order_relaxed);
                return;
            }
        }
        (void)transport_.free_bo(bo.handle);
        prof_free_cnt_.fetch_add(1u, std::memory_order_relaxed);
        prof_free_us_.fetch_add(now_us() - t0, std::memory_order_relaxed);
    }

    bool scanout_write_begin(uint64_t cmd_id, const uint64_t *aliases, uint32_t count) override {
        if (!opened_.load(std::memory_order_acquire)) return false;
        return transport_.scanout_write_begin(cmd_id, aliases, count);
    }

    bool scanout_write_end(uint64_t cmd_id, bool completed) override {
        if (!opened_.load(std::memory_order_acquire)) return false;
        return transport_.scanout_write_end(cmd_id, completed ? 4u : 5u);
    }

    bool sync_written_aliases(const uint64_t *aliases, uint32_t count) override {
        if (!opened_.load(std::memory_order_acquire)) return false;
        const uint64_t t0 = now_us();
        const bool ok = transport_.sync_written_aliases(aliases, count);
        prof_sync_cnt_.fetch_add(1u, std::memory_order_relaxed);
        prof_sync_us_.fetch_add(now_us() - t0, std::memory_order_relaxed);
        return ok;
    }

    bool sync_dirty_aliases(const uint64_t *aliases, uint32_t count) override {
        if (!opened_.load(std::memory_order_acquire)) return false;
        const uint64_t t0 = now_us();
        const bool ok = transport_.sync_dirty_aliases(aliases, count);
        prof_sync_cnt_.fetch_add(1u, std::memory_order_relaxed);
        prof_sync_us_.fetch_add(now_us() - t0, std::memory_order_relaxed);
        return ok;
    }

    bool backend_handles_iosurface_pre_sync() const override { return true; }
    uint64_t wc_sync_skipped() const override { return wc_sync_skipped_.load(std::memory_order_relaxed); }
    uint64_t iokit_calls_saved() const override { return transport_.iokit_calls_saved(); }

    bool sync_cpu_to_gpu(const NmGpuAllocation &bo, uint64_t offset, uint64_t size) override {
        if (!opened_.load(std::memory_order_acquire) || bo.handle == 0u) return false;
        ios::arm64_dsb_oshst();
        /* Phase 5 P5-3: All alloc_bo() buffers are Write-Combine (0x401u kIOMapWriteCombineCache).
         * On ARM64, WC writes bypass CPU D-cache; dsb oshst drains WC buffers with ZERO IOKit syscall!
         * Only host-imported Write-Back BOs ever require kernel BO_CPU_SYNC (dc cvac/civac). */
        if (!bo.host_imported) {
            wc_sync_skipped_.fetch_add(1u, std::memory_order_relaxed);
            return true;
        }
        return transport_.bo_cpu_sync(bo.handle, offset, size, XRING_MALI_SYNC_TO_DEVICE);
    }

    bool sync_gpu_to_cpu(const NmGpuAllocation &bo, uint64_t offset, uint64_t size) override {
        if (!opened_.load(std::memory_order_acquire) || bo.handle == 0u) return false;
        if (!bo.host_imported) {
            ios::arm64_dmb_osh();
            wc_sync_skipped_.fetch_add(1u, std::memory_order_relaxed);
            return true;
        }
        bool ok = transport_.bo_cpu_sync(bo.handle, offset, size, XRING_MALI_SYNC_FROM_DEVICE);
        ios::arm64_dmb_osh();
        return ok;
    }

    uint64_t tiler_heap_ctx_va() const override { return transport_.tiler_heap().ctx_gpu_va; }
    uint64_t tiler_first_chunk_va() const override { return transport_.tiler_heap().first_chunk_gpu_va; }
    uint32_t tiler_chunk_size() const override {
        uint32_t sz = transport_.tiler_heap().chunk_size;
        return sz ? sz : (2u * 1024u * 1024u);
    }

    bool submit_batch(const NmMaliGpuArena & /*arena*/, const NmMaliCsfBatchOut &batch, std::string &err) override {
        const uint64_t tw0 = now_us();
        std::lock_guard<std::mutex> lk(submit_mu_);
        const uint64_t t0 = now_us();
        prof_lock_wait_us_.fetch_add(t0 - tw0, std::memory_order_relaxed);
        if (!opened_.load(std::memory_order_acquire)) { err = "XringMaliLiveBackend: device not open"; return false; }
        uint64_t exec_us = 0u;
        uint32_t state = 0u;
        const bool ok = transport_.submit_and_wait(0u, batch.cs_gpu_va, batch.cs_bytes, 5000000000ULL, exec_us, state);
        prof_sub_cnt_.fetch_add(1u, std::memory_order_relaxed);
        prof_sub_wall_us_.fetch_add(now_us() - t0, std::memory_order_relaxed);
        prof_sub_exec_us_.fetch_add(exec_us, std::memory_order_relaxed);
        if (!ok) {
            err = "XringMaliLiveBackend: unified batch submit_and_wait failed (state=" + std::to_string(state) + ")";
            return false;
        }
        return true;
    }

    bool submit_compute(const NmMaliGpuArena & /*arena*/, const NmMaliCsfStreamOut &cs, std::string &err) override {
        const uint64_t tw0 = now_us();
        std::lock_guard<std::mutex> lk(submit_mu_);
        const uint64_t t0 = now_us();
        prof_lock_wait_us_.fetch_add(t0 - tw0, std::memory_order_relaxed);
        if (!opened_.load(std::memory_order_acquire)) { err = "XringMaliLiveBackend: device not open"; return false; }
        uint64_t exec_us = 0u;
        uint32_t state = 0u;
        const bool ok = transport_.submit_and_wait(0u, cs.cs_gpu_va, cs.cs_bytes, 5000000000ULL, exec_us, state);
        prof_sub_cnt_.fetch_add(1u, std::memory_order_relaxed);
        prof_sub_wall_us_.fetch_add(now_us() - t0, std::memory_order_relaxed);
        prof_sub_exec_us_.fetch_add(exec_us, std::memory_order_relaxed);
        if (!ok) {
            err = "XringMaliLiveBackend: compute submit_and_wait failed (state=" + std::to_string(state) + ")";
            return false;
        }
        return true;
    }

    bool submit_render(const NmMaliGpuArena & /*arena*/, const NmMaliCsfRenderPassOut &rp, std::string &err) override {
        const uint64_t tw0 = now_us();
        std::lock_guard<std::mutex> lk(submit_mu_);
        const uint64_t t0 = now_us();
        prof_lock_wait_us_.fetch_add(t0 - tw0, std::memory_order_relaxed);
        if (!opened_.load(std::memory_order_acquire)) { err = "XringMaliLiveBackend: device not open"; return false; }
        uint64_t exec_us = 0u;
        uint32_t state = 0u;
        if (!transport_.submit_and_wait(0u, rp.vt_cs_gpu_va, rp.vt_cs_bytes, 5000000000ULL, exec_us, state)) {
            err = "XringMaliLiveBackend: render VT submit_and_wait failed (state=" + std::to_string(state) + ")";
            return false;
        }
        uint64_t exec_us2 = 0u;
        if (!transport_.submit_and_wait(1u, rp.frag_cs_gpu_va, rp.frag_cs_bytes, 5000000000ULL, exec_us2, state)) {
            err = "XringMaliLiveBackend: render Fragment submit_and_wait failed (state=" + std::to_string(state) + ")";
            return false;
        }
        prof_sub_cnt_.fetch_add(2u, std::memory_order_relaxed);
        prof_sub_wall_us_.fetch_add(now_us() - t0, std::memory_order_relaxed);
        prof_sub_exec_us_.fetch_add(exec_us + exec_us2, std::memory_order_relaxed);
        return true;
    }

private:
    static constexpr uint64_t kPoolMinBytes      = 16ULL * 1024ULL;
    static constexpr uint64_t kPoolMaxBoBytes    = 4ULL * 1024ULL * 1024ULL;
    static constexpr uint64_t kPoolMaxTotalBytes = 32ULL * 1024ULL * 1024ULL;
    static constexpr size_t   kPoolMaxEntries    = 64u;
    static constexpr size_t   kPoolBucketCount   = 9u; /* 16K, 32K, 64K, 128K, 256K, 512K, 1M, 2M, 4M */

    static uint32_t bucket_index_for(uint64_t sz) {
        uint32_t idx = 0u;
        uint64_t b = kPoolMinBytes;
        while (b < sz && idx + 1u < kPoolBucketCount) {
            b <<= 1u;
            ++idx;
        }
        return idx;
    }

    void drain_pool_locked() {
        for (auto &bv : bo_buckets_) {
            for (const auto &evict : bv) {
                (void)transport_.free_bo(evict.handle);
            }
            bv.clear();
        }
        for (const auto &bo : large_bo_pool_) {
            if (bo.handle != 0u) (void)transport_.free_bo(bo.handle);
        }
        large_bo_pool_.clear();
        large_pool_bytes_ = 0u;
        bo_pool_entries_ = 0u;
        bo_pool_bytes_ = 0u;
        prof_oom_drains_.fetch_add(1u, std::memory_order_relaxed);
    }

    NmMaliCsfHwProps hw_{};
    ios::XringMaliTransport transport_;
    std::atomic<bool> opened_{false};
    std::atomic<uint64_t> wc_sync_skipped_{0u};
    std::atomic<uint64_t> prof_sub_cnt_{0u};
    std::atomic<uint64_t> prof_sub_wall_us_{0u};
    std::atomic<uint64_t> prof_sub_exec_us_{0u};
    std::atomic<uint64_t> prof_lock_wait_us_{0u};
    std::atomic<uint64_t> prof_alloc_cnt_{0u};
    std::atomic<uint64_t> prof_alloc_us_{0u};
    std::atomic<uint64_t> prof_imp_cnt_{0u};
    std::atomic<uint64_t> prof_imp_us_{0u};
    std::atomic<uint64_t> prof_free_cnt_{0u};
    std::atomic<uint64_t> prof_free_us_{0u};
    std::atomic<uint64_t> prof_sync_cnt_{0u};
    std::atomic<uint64_t> prof_sync_us_{0u};
    std::atomic<uint64_t> prof_pool_hits_{0u};
    /* Wave 3.0h: Expanded large-BO pool (48 MiB single / 160 MiB cap, 100% OOM-drained on pressure) */
    static constexpr uint64_t kLargePoolMaxBoBytes    = 48ULL * 1024ULL * 1024ULL;
    static constexpr uint64_t kLargePoolMaxTotalBytes = 160ULL * 1024ULL * 1024ULL;
    static constexpr size_t   kLargePoolMaxEntries    = 12u;
    std::array<std::vector<NmGpuAllocation>, kPoolBucketCount> bo_buckets_;
    size_t bo_pool_entries_ = 0u;
    uint64_t bo_pool_bytes_ = 0u;
    std::vector<NmGpuAllocation> large_bo_pool_;
    uint64_t large_pool_bytes_ = 0u;
    std::atomic<uint64_t> prof_oom_drains_{0u};
    mutable std::mutex bo_mu_;
    mutable std::mutex submit_mu_;
};

} // namespace nm::mali::rt

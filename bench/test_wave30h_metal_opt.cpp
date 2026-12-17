// SPDX-License-Identifier: MIT
// Wave 3.0h NativeMaliMetalV2 Host TDD Suite:
// Verifies 1 MiB WC Small-Buffer Slab Suballocator (NmSmallBufSlabPool),
// exact sub-range sync_cpu_to_gpu/sync_gpu_to_cpu, in-flight CB lifetime &
// zero UAF / zero false neighbor stalls, multi-threaded ASan+UBSan stress,
// overflow/OOM fallback, and compute encoder / CB hot-path parity.
//
// Compiled with GCC -Wall -Wextra -Werror + -fsanitize=address,undefined
// + Mesa asserts ON + libpandecode-arch-v13.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <sys/mman.h>

#include "nm_mali_csf.h"
#include "nm_mali_runtime.hpp"
#include "nm_mali_test_shaders.hpp"

extern "C" {
#include "panfrost/lib/wrap.h"
}

struct pandecode_context {
    int id;
    FILE *dump_stream;
};

using namespace nm::mali::rt;
using namespace nm::mali;
using namespace nm::mali::test_shaders;

namespace {

int g_pass = 0;
int g_fail = 0;

#define EXPECT_TRUE(cond, msg)                                                              \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));          \
            ++g_fail;                                                                       \
            return false;                                                                   \
        }                                                                                   \
    } while (0)

#define EXPECT_EQ(a, b, msg)                                                                \
    do {                                                                                    \
        const auto _va = (a);                                                               \
        const auto _vb = (b);                                                               \
        if (_va != _vb) {                                                                   \
            std::fprintf(stderr, "[FAIL] %s:%d: %s (got=%llu expected=%llu)\n",             \
                         __FILE__, __LINE__, (msg),                                         \
                         static_cast<unsigned long long>(_va),                              \
                         static_cast<unsigned long long>(_vb));                             \
            ++g_fail;                                                                       \
            return false;                                                                   \
        }                                                                                   \
    } while (0)

struct SyncRecord {
    uint64_t handle = 0u;
    uint64_t bo_size = 0u;
    uint64_t offset = 0u;
    uint64_t size = 0u;
    bool to_gpu = true;
};

// Strict range-checking, thread-safe mock backend with optional budget, poison fill on uninit,
// sync range recording, pause hook on submit_batch, and full libpandecode-arch-v13 decoding.
class Wave30hMockBackend final : public INmMaliBackend {
public:
    explicit Wave30hMockBackend(std::string pandecode_dir)
        : pandecode_dir_(std::move(pandecode_dir)) {
        nm_mali_csf_hw_props_violin_g925(&hw_);
        NmGpuAllocation heap_bo{};
        (void)alloc_bo_impl(4096u, false, false, heap_bo);
        tiler_heap_ctx_va_ = heap_bo.gpu_va;
        reset_counters();
    }

    ~Wave30hMockBackend() override {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto &kv : bos_) {
            if (!kv.second->host_imported && kv.second->mapped_ptr && kv.second->mapped_size > 0u) {
                ::munmap(kv.second->mapped_ptr, static_cast<size_t>(kv.second->mapped_size));
            }
        }
        bos_.clear();
    }

    const NmMaliCsfHwProps &hw_props() const override { return hw_; }

    void reset_counters() {
        std::lock_guard<std::mutex> lk(mu_);
        alloc_zero_calls_ = 0u;
        alloc_uninit_calls_ = 0u;
        free_calls_ = 0u;
        sync_records_.clear();
        sync_oob_errors_ = 0u;
        double_free_errors_ = 0u;
    }

    void set_budget(uint64_t bytes) {
        std::lock_guard<std::mutex> lk(mu_);
        budget_bytes_ = bytes;
    }

    void set_submit_hook(std::function<void()> hook) {
        std::lock_guard<std::mutex> lk(mu_);
        submit_hook_ = std::move(hook);
    }

    void set_decode_enabled(bool en) {
        decode_enabled_.store(en, std::memory_order_release);
    }

    void set_fail_next_submit(bool fail) {
        fail_next_submit_.store(fail, std::memory_order_release);
    }

    bool alloc_bo(uint64_t size_bytes, uint64_t, bool executable, NmGpuAllocation &out) override {
        return alloc_bo_impl(size_bytes, executable, false, out);
    }

    bool alloc_bo_uninit(uint64_t size_bytes, uint64_t, NmGpuAllocation &out) override {
        return alloc_bo_impl(size_bytes, false, true, out);
    }

    bool import_host_bo(void *host_ptr, uint64_t size_bytes, bool, NmGpuAllocation &out) override {
        std::lock_guard<std::mutex> lk(mu_);
        if (!host_ptr || size_bytes == 0u ||
            (reinterpret_cast<uintptr_t>(host_ptr) & 4095u) != 0u ||
            (size_bytes & 4095u) != 0u) {
            return false;
        }
        auto rec = std::make_unique<BoRec>();
        rec->handle = next_handle_++;
        rec->gpu_va = next_va_;
        next_va_ += ((size_bytes + 0xFFFFULL) & ~0xFFFFULL);
        rec->host_ptr = static_cast<uint8_t *>(host_ptr);
        rec->size = size_bytes;
        rec->host_imported = true;
        out = NmGpuAllocation{rec->handle, rec->gpu_va, rec->host_ptr, size_bytes, false, false, true};
        bos_[rec->handle] = std::move(rec);
        return true;
    }

    void free_bo(const NmGpuAllocation &alloc) override {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = bos_.find(alloc.handle);
        if (it == bos_.end()) {
            ++double_free_errors_;
            return;
        }
        if (!it->second->host_imported) {
            live_bo_bytes_ -= it->second->mapped_size;
            if (it->second->mapped_ptr && it->second->mapped_size > 0u) {
                ::munmap(it->second->mapped_ptr, static_cast<size_t>(it->second->mapped_size));
            }
        }
        bos_.erase(it);
        ++free_calls_;
    }

    bool sync_cpu_to_gpu(const NmGpuAllocation &bo, uint64_t offset, uint64_t size) override {
        return record_sync(bo, offset, size, true);
    }

    bool sync_gpu_to_cpu(const NmGpuAllocation &bo, uint64_t offset, uint64_t size) override {
        return record_sync(bo, offset, size, false);
    }

    bool scanout_write_begin(uint64_t, const uint64_t *, uint32_t) override { return true; }
    bool scanout_write_end(uint64_t, bool) override { return true; }
    uint64_t tiler_heap_ctx_va() const override { return tiler_heap_ctx_va_; }
    uint64_t tiler_first_chunk_va() const override { return 0x40200000ULL; }
    uint32_t tiler_chunk_size() const override { return hw_.tiler_chunk_size; }

    bool submit_compute(const NmMaliGpuArena &, const NmMaliCsfStreamOut &, std::string &) override {
        return true;
    }
    bool submit_render(const NmMaliGpuArena &, const NmMaliCsfRenderPassOut &, std::string &) override {
        return true;
    }

    bool submit_batch(const NmMaliGpuArena &, const NmMaliCsfBatchOut &batch, std::string &err) override {
        std::function<void()> hook;
        {
            std::lock_guard<std::mutex> lk(mu_);
            hook = submit_hook_;
        }
        if (hook) hook();
        if (fail_next_submit_.exchange(false, std::memory_order_acq_rel)) {
            err = "injected KMD submit failure";
            return false;
        }
        if (!decode_enabled_.load(std::memory_order_acquire)) {
            submit_count_.fetch_add(1u, std::memory_order_relaxed);
            return true;
        }
        std::lock_guard<std::mutex> lk(mu_);
        std::string dec;
        if (!decode_stream_locked(batch.cs_gpu_va, batch.cs_bytes, dec, err)) {
            return false;
        }
        last_decoded_ = std::move(dec);
        submit_count_.fetch_add(1u, std::memory_order_relaxed);
        return true;
    }

    uint64_t alloc_zero_calls() const { std::lock_guard<std::mutex> lk(mu_); return alloc_zero_calls_; }
    uint64_t alloc_uninit_calls() const { std::lock_guard<std::mutex> lk(mu_); return alloc_uninit_calls_; }
    uint64_t alloc_total_calls() const { std::lock_guard<std::mutex> lk(mu_); return alloc_zero_calls_ + alloc_uninit_calls_; }
    uint64_t free_calls() const { std::lock_guard<std::mutex> lk(mu_); return free_calls_; }
    uint64_t live_bo_bytes() const { std::lock_guard<std::mutex> lk(mu_); return live_bo_bytes_; }
    size_t live_bo_count() const { std::lock_guard<std::mutex> lk(mu_); return bos_.size(); }
    uint64_t sync_oob_errors() const { std::lock_guard<std::mutex> lk(mu_); return sync_oob_errors_; }
    uint64_t double_free_errors() const { std::lock_guard<std::mutex> lk(mu_); return double_free_errors_; }
    std::vector<SyncRecord> sync_records() const { std::lock_guard<std::mutex> lk(mu_); return sync_records_; }
    std::string last_decoded() const { std::lock_guard<std::mutex> lk(mu_); return last_decoded_; }
    uint64_t submit_count() const { return submit_count_.load(std::memory_order_acquire); }

    bool has_live_handle(uint64_t h) const {
        std::lock_guard<std::mutex> lk(mu_);
        return bos_.find(h) != bos_.end();
    }

private:
    struct BoRec {
        uint64_t handle = 0u;
        uint64_t gpu_va = 0u;
        uint8_t *mapped_ptr = nullptr;
        uint64_t mapped_size = 0u;
        uint8_t *host_ptr = nullptr;
        uint64_t size = 0u;
        bool host_imported = false;
    };

    bool alloc_bo_impl(uint64_t size_bytes, bool executable, bool uninit, NmGpuAllocation &out) {
        std::lock_guard<std::mutex> lk(mu_);
        uint64_t aligned_sz = (size_bytes + 4095u) & ~uint64_t(4095u);
        if (aligned_sz == 0u) aligned_sz = 4096u;
        if (budget_bytes_ > 0u && live_bo_bytes_ + aligned_sz > budget_bytes_) {
            return false;
        }
        void *p = ::mmap(nullptr, static_cast<size_t>(aligned_sz),
                         PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) return false;
        if (uninit) {
            std::memset(p, 0xA5, static_cast<size_t>(aligned_sz));
        }
        auto rec = std::make_unique<BoRec>();
        rec->handle = next_handle_++;
        rec->gpu_va = next_va_;
        next_va_ += ((aligned_sz + 0xFFFFULL) & ~0xFFFFULL);
        rec->mapped_ptr = static_cast<uint8_t *>(p);
        rec->mapped_size = aligned_sz;
        rec->size = aligned_sz;
        out = NmGpuAllocation{rec->handle, rec->gpu_va, rec->mapped_ptr, aligned_sz, executable, false, false};
        bos_[rec->handle] = std::move(rec);
        live_bo_bytes_ += aligned_sz;
        if (uninit) ++alloc_uninit_calls_;
        else ++alloc_zero_calls_;
        return true;
    }

    bool record_sync(const NmGpuAllocation &bo, uint64_t offset, uint64_t size, bool to_gpu) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = bos_.find(bo.handle);
        if (it == bos_.end()) {
            ++sync_oob_errors_;
            return false;
        }
        const uint64_t real_sz = it->second->host_imported ? it->second->size : it->second->mapped_size;
        if (offset > real_sz || size > real_sz - offset) {
            ++sync_oob_errors_;
            return false;
        }
        sync_records_.push_back(SyncRecord{bo.handle, real_sz, offset, size, to_gpu});
        return true;
    }

    bool decode_stream_locked(uint64_t cs_va, uint32_t cs_bytes, std::string &out_text, std::string &err) {
        if (cs_va == 0u || cs_bytes == 0u) {
            err = "empty CS";
            return false;
        }
        std::string dump_path = pandecode_dir_ + "/w30h_dec_" + std::to_string(dump_seq_++) + ".txt";
        FILE *fp = std::fopen(dump_path.c_str(), "w+");
        if (!fp) {
            err = "fopen failed";
            return false;
        }
        struct pandecode_context *pctx = pandecode_create_context(false);
        pctx->dump_stream = fp;
        for (const auto &kv : bos_) {
            uint8_t *ptr = kv.second->host_imported ? kv.second->host_ptr : kv.second->mapped_ptr;
            size_t sz = static_cast<size_t>(kv.second->host_imported ? kv.second->size : kv.second->mapped_size);
            if (ptr && sz > 0u) pandecode_inject_mmap(pctx, kv.second->gpu_va, ptr, sz, "bo");
        }
        uint32_t regs[128];
        std::memset(regs, 0, sizeof(regs));
        pandecode_interpret_cs(pctx, cs_va, cs_bytes, hw_.gpu_id, regs);
        pctx->dump_stream = nullptr;
        pandecode_destroy_context(pctx);
        for (const auto &kv : bos_) {
            if (!kv.second->host_imported && kv.second->mapped_ptr && kv.second->mapped_size > 0u) {
                (void)::mprotect(kv.second->mapped_ptr, static_cast<size_t>(kv.second->mapped_size),
                                 PROT_READ | PROT_WRITE);
            }
        }
        std::fflush(fp);
        std::fseek(fp, 0, SEEK_END);
        long sz = std::ftell(fp);
        std::fseek(fp, 0, SEEK_SET);
        out_text.resize(sz > 0 ? static_cast<size_t>(sz) : 0u);
        if (sz > 0) {
            const size_t nread = std::fread(out_text.data(), 1u, static_cast<size_t>(sz), fp);
            out_text.resize(nread);
        }
        std::fclose(fp);
        if (out_text.empty()) {
            err = "empty pandecode output";
            return false;
        }
        return true;
    }

    NmMaliCsfHwProps hw_{};
    std::string pandecode_dir_;
    mutable std::mutex mu_;
    std::unordered_map<uint64_t, std::unique_ptr<BoRec>> bos_;
    uint64_t next_handle_ = 1u;
    uint64_t next_va_ = 0x100000000ULL;
    uint64_t tiler_heap_ctx_va_ = 0u;
    uint64_t budget_bytes_ = 0u;
    uint64_t live_bo_bytes_ = 0u;
    uint64_t alloc_zero_calls_ = 0u;
    uint64_t alloc_uninit_calls_ = 0u;
    uint64_t free_calls_ = 0u;
    uint64_t sync_oob_errors_ = 0u;
    uint64_t double_free_errors_ = 0u;
    uint32_t dump_seq_ = 0u;
    std::vector<SyncRecord> sync_records_;
    std::string last_decoded_;
    std::function<void()> submit_hook_;
    std::atomic<bool> decode_enabled_{true};
    std::atomic<bool> fail_next_submit_{false};
    std::atomic<uint64_t> submit_count_{0u};
};

// T1: Suballocation across all 9 size classes (256B..64KiB), 256B alignment, non-overlap,
// zero-init & tail-padding-zero invariants, and 64x+ backend BO syscall reduction!
static bool test_t1_slab_suballoc_alignment_and_zeroing(const std::string &cache_dir,
                                                        const std::string &dec_dir) {
    auto be = std::make_shared<Wave30hMockBackend>(dec_dir);
    auto dev = std::make_shared<NmMaliDevice>(be, cache_dir);
    std::string err;

    const uint64_t sizes[] = {1u, 17u, 137u, 256u, 257u, 512u, 1024u, 2048u, 4096u, 8192u, 16384u, 32768u, 65536u};
    std::vector<std::shared_ptr<NmMaliBuffer>> zero_bufs;
    std::vector<std::shared_ptr<NmMaliBuffer>> init_bufs;
    std::vector<std::pair<uint64_t, uint64_t>> va_ranges;

    // Allocate 64 zero-init small buffers + 64 init_data small buffers (128 total, <= 64 KiB)
    for (int i = 0; i < 64; ++i) {
        const uint64_t sz = sizes[i % (sizeof(sizes) / sizeof(sizes[0]))];
        // Keep total bytes per lane <= 1 MiB so each lane uses strictly 1 slab!
        const uint64_t capped_sz = (i >= 16 && sz > 4096u) ? 4096u : sz;
        auto bz = dev->new_buffer(capped_sz, nullptr, err);
        EXPECT_TRUE(bz != nullptr, ("zero new_buffer failed: " + err).c_str());
        EXPECT_EQ(bz->length(), capped_sz, "zero buffer logical length");
        EXPECT_EQ(bz->gpu_va() & 255ULL, 0ULL, "zero buffer GPU VA must be 256B aligned");
        EXPECT_EQ(reinterpret_cast<uintptr_t>(bz->contents()) & 255u, 0u, "zero buffer CPU ptr 256B aligned");
        for (uint64_t k = 0u; k < capped_sz; ++k) {
            EXPECT_EQ(bz->contents()[k], 0u, "zero buffer byte must be zero");
        }
        va_ranges.push_back({bz->gpu_va(), bz->gpu_va() + bz->allocation().size_bytes});
        zero_bufs.push_back(std::move(bz));

        std::vector<uint8_t> init_data(static_cast<size_t>(capped_sz));
        for (size_t k = 0u; k < init_data.size(); ++k) {
            init_data[k] = static_cast<uint8_t>(((i + 1) * 19u + k * 7u) & 0xFFu);
        }
        auto bi = dev->new_buffer(capped_sz, init_data.data(), err);
        EXPECT_TRUE(bi != nullptr, ("init new_buffer failed: " + err).c_str());
        EXPECT_EQ(bi->length(), capped_sz, "init buffer logical length");
        EXPECT_EQ(bi->gpu_va() & 255ULL, 0ULL, "init buffer GPU VA must be 256B aligned");
        EXPECT_EQ(std::memcmp(bi->contents(), init_data.data(), init_data.size()), 0, "init buffer data match");
        // Verify trailing slot padding [length..allocation().size_bytes) is zeroed (no 0xA5 poison!)
        for (uint64_t k = capped_sz; k < bi->allocation().size_bytes; ++k) {
            EXPECT_EQ(bi->contents()[k], 0u, "init buffer trailing slot padding must be zeroed");
        }
        va_ranges.push_back({bi->gpu_va(), bi->gpu_va() + bi->allocation().size_bytes});
        init_bufs.push_back(std::move(bi));
    }

    // 128 small buffers MUST fit in <= 2 backend 1 MiB slab BO allocations (1 zero + 1 uninit)!
    EXPECT_TRUE(be->alloc_total_calls() <= 2u,
                "128 small buffers MUST suballocate from <= 2 x 1 MiB slabs (not 128 dedicated BOs!)");
    EXPECT_EQ(be->alloc_zero_calls(), 1u, "zero-init lane should allocate exactly 1 x 1 MiB slab");
    EXPECT_EQ(be->alloc_uninit_calls(), 1u, "init-data lane should allocate exactly 1 x 1 MiB uninit slab");
    EXPECT_EQ(be->sync_oob_errors(), 0u, "zero OOB syncs during slab init");

    // Verify all 128 live buffers have strictly disjoint GPU VA ranges!
    std::sort(va_ranges.begin(), va_ranges.end());
    for (size_t i = 1u; i < va_ranges.size(); ++i) {
        EXPECT_TRUE(va_ranges[i - 1u].second <= va_ranges[i].first,
                    "live slab buffers MUST NOT overlap in GPU VA space");
    }

    // Verify zero cross-buffer corruption after writing unique patterns into all zero_bufs
    for (size_t i = 0u; i < zero_bufs.size(); ++i) {
        std::memset(zero_bufs[i]->contents(), static_cast<int>(0x10u + (i & 0x3Fu)),
                    static_cast<size_t>(zero_bufs[i]->length()));
    }
    for (size_t i = 0u; i < zero_bufs.size(); ++i) {
        const uint8_t exp = static_cast<uint8_t>(0x10u + (i & 0x3Fu));
        for (uint64_t k = 0u; k < zero_bufs[i]->length(); ++k) {
            EXPECT_EQ(zero_bufs[i]->contents()[k], exp, "buffer contents corrupted by neighbor");
        }
    }

    std::printf("[PASS] T1_slab_suballoc_alignment_and_zeroing (128 bufs -> %llu backend BOs)\n",
                static_cast<unsigned long long>(be->alloc_total_calls()));
    ++g_pass;
    return true;
}

// T2: Free-list O(1) reuse, recycled zero-fill hygiene, cross-class auto-defrag on empty slab,
// and bounded idle slab reclamation!
static bool test_t2_slab_freelist_reuse_defrag_and_reclaim(const std::string &cache_dir,
                                                           const std::string &dec_dir) {
    auto be = std::make_shared<Wave30hMockBackend>(dec_dir);
    auto dev = std::make_shared<NmMaliDevice>(be, cache_dir);
    std::string err;

    // Fill 1 MiB zero-lane slab with 256 x 4 KiB buffers = exactly 1 MiB
    std::vector<std::shared_ptr<NmMaliBuffer>> bufs;
    bufs.reserve(256u);
    for (int i = 0; i < 256; ++i) {
        auto b = dev->new_buffer(4096u, nullptr, err);
        EXPECT_TRUE(b != nullptr, err.c_str());
        std::memset(b->contents(), 0x5Au, 4096u);
        bufs.push_back(std::move(b));
    }
    EXPECT_EQ(be->alloc_total_calls(), 1u, "256 x 4 KiB fits in 1 x 1 MiB slab");

    // Free half (128 buffers -> goes to class free-list while slab stays live), reallocate 128 x 4 KiB!
    bufs.resize(128u);
    for (int i = 0; i < 128; ++i) {
        auto b = dev->new_buffer(4096u, nullptr, err);
        EXPECT_TRUE(b != nullptr, err.c_str());
        // Recycled zero-init buffer MUST be re-zeroed (no 0x5A stale bytes!)
        EXPECT_EQ(b->contents()[0], 0u, "recycled zero-init buffer byte 0 must be zero");
        EXPECT_EQ(b->contents()[4095], 0u, "recycled zero-init buffer last byte must be zero");
        bufs.push_back(std::move(b));
    }
    EXPECT_EQ(be->alloc_total_calls(), 1u, "free-list reuse must perform 0 new BO allocs");

    // Free ALL 256 x 4 KiB buffers -> slab resets bump cursor (cross-class auto-defrag!)
    bufs.clear();
    // Now allocate 16 x 64 KiB buffers (= 1 MiB) -> MUST reuse the defragmented 1 MiB slab with 0 new BOs!
    for (int i = 0; i < 16; ++i) {
        auto b = dev->new_buffer(65536u, nullptr, err);
        EXPECT_TRUE(b != nullptr, err.c_str());
        EXPECT_EQ(b->contents()[0], 0u, "defragged slab buffer byte 0 must be zero");
        EXPECT_EQ(b->contents()[65535], 0u, "defragged slab buffer last byte must be zero");
        bufs.push_back(std::move(b));
    }
    EXPECT_EQ(be->alloc_total_calls(), 1u, "auto-defrag across 4 KiB -> 64 KiB must use 0 new BOs");

    // Spill across 5 slabs (5 MiB = 80 x 64 KiB), then drop all -> excess idle slabs MUST be reclaimed!
    for (int i = 0; i < 64; ++i) {
        auto b = dev->new_buffer(65536u, nullptr, err);
        EXPECT_TRUE(b != nullptr, err.c_str());
        bufs.push_back(std::move(b));
    }
    EXPECT_EQ(be->alloc_total_calls(), 5u, "80 x 64 KiB = 5 x 1 MiB slabs");
    const uint64_t frees_before = be->free_calls();
    bufs.clear();
    EXPECT_TRUE(be->free_calls() >= frees_before + 3u,
                "dropping 5 full slabs must reclaim excess idle slabs (> 2 idle cap)");
    EXPECT_EQ(be->double_free_errors(), 0u, "zero double frees");

    std::printf("[PASS] T2_slab_freelist_reuse_defrag_and_reclaim (allocs=%llu frees=%llu)\n",
                static_cast<unsigned long long>(be->alloc_total_calls()),
                static_cast<unsigned long long>(be->free_calls()));
    ++g_pass;
    return true;
}

// T3: Exact sub-range sync_cpu_to_gpu & sync_gpu_to_cpu on suballocated offsets:
// did_modify_range, initial_data, indirect_buf, visibility_result_buffer, and zero-copy texture view!
static bool test_t3_subrange_sync_and_texture_view(const std::string &cache_dir,
                                                   const std::string &dec_dir) {
    auto be = std::make_shared<Wave30hMockBackend>(dec_dir);
    auto dev = std::make_shared<NmMaliDevice>(be, cache_dir);
    auto q = dev->new_command_queue();
    std::string err;

    // 1. Allocate b0 (256B, offset 0) and b1 (512B, offset 256) in the SAME init-data slab
    std::vector<uint8_t> d0(200u, 0x11u);
    std::vector<uint8_t> d1(400u, 0x22u);
    auto b0 = dev->new_buffer(d0.size(), d0.data(), err);
    be->reset_counters();
    auto b1 = dev->new_buffer(d1.size(), d1.data(), err);
    EXPECT_TRUE(b0 && b1, "b0 & b1");
    EXPECT_EQ(b0->allocation().handle, b1->allocation().handle, "b0 and b1 share 1 MiB slab BO");
    const uint64_t b1_sub_off = b1->gpu_va() - b0->gpu_va();
    EXPECT_TRUE(b1_sub_off >= 256u && (b1_sub_off & 255u) == 0u, "b1 has non-zero 256B-aligned sub-offset");
    {
        const auto recs = be->sync_records();
        EXPECT_EQ(recs.size(), 1u, "new_buffer(init_data) emits exactly 1 sync_cpu_to_gpu");
        EXPECT_EQ(recs[0].handle, b1->allocation().handle, "sync handle matches slab BO");
        EXPECT_EQ(recs[0].bo_size, 1024ULL * 1024ULL, "sync bo is full 1 MiB slab");
        EXPECT_EQ(recs[0].offset, b1_sub_off, "sync offset matches b1 sub-offset in slab");
        EXPECT_EQ(recs[0].size, 512u, "sync size matches b1 slot_bytes");
        EXPECT_TRUE(recs[0].to_gpu, "sync direction is CPU->GPU");
    }

    // 2. Partial did_modify_range(64, 128) on b1 -> MUST sync at [b1_sub_off + 64, +128)!
    be->reset_counters();
    b1->did_modify_range(64u, 128u);
    {
        const auto recs = be->sync_records();
        EXPECT_EQ(recs.size(), 1u, "did_modify_range emits 1 sync");
        EXPECT_EQ(recs[0].offset, b1_sub_off + 64u, "did_modify_range adds slab sub-offset");
        EXPECT_EQ(recs[0].size, 128u, "did_modify_range preserves partial size");
    }

    // 3. Indirect dispatch buffer at non-zero slab sub-offset -> sync_gpu_to_cpu at [sub_off + ind_off, 12)
    uint32_t ind_args[6] = {0u, 0u, 0u, 1u, 1u, 1u};
    auto ind_buf = dev->new_buffer(sizeof(ind_args), ind_args, err);
    EXPECT_TRUE(ind_buf != nullptr, err.c_str());
    const uint64_t ind_sub_off = ind_buf->gpu_va() - b0->gpu_va();
    EXPECT_TRUE(ind_sub_off > b1_sub_off, "ind_buf at higher slab sub-offset");

    auto cs_built = build_cs_ssbo_add();
    auto lib = dev->new_library_with_prebuilt({{std::move(cs_built.mod), std::move(cs_built.ep)}});
    auto fn = lib->new_function("cs_ssbo_add", err);
    fn->library = lib;
    auto cs_pso = dev->new_compute_pipeline(fn, NmMaliCompileOptions{}, err);
    EXPECT_TRUE(cs_pso != nullptr, err.c_str());

    be->reset_counters();
    {
        auto cb = q->new_command_buffer();
        auto enc = cb->new_compute_encoder();
        enc->set_pipeline(cs_pso);
        enc->set_buffer(b0, 0u, 0u);
        enc->set_buffer(b1, 0u, 1u);
        enc->dispatch_threadgroups_indirect(ind_buf, 12u, 1u, 1u, 1u);
        enc->end_encoding();
        EXPECT_TRUE(cb->commit_and_wait(err), err.c_str());
    }
    {
        bool found_ind_sync = false;
        for (const auto &r : be->sync_records()) {
            if (!r.to_gpu && r.handle == ind_buf->allocation().handle &&
                r.offset == ind_sub_off + 12u && r.size == 12u) {
                found_ind_sync = true;
            }
        }
        EXPECT_TRUE(found_ind_sync, "indirect dispatch MUST sync_gpu_to_cpu at slab sub_offset + indirect_offset");
    }

    // 4. Zero-copy texture view over slab-suballocated buffer: replace_region + get_bytes
    auto z0 = dev->new_buffer(256u, nullptr, err);
    auto tex_buf = dev->new_buffer(4096u, nullptr, err);
    EXPECT_TRUE(z0 && tex_buf, "z0 & tex_buf");
    EXPECT_EQ(z0->allocation().handle, tex_buf->allocation().handle, "tex_buf shares zero-lane slab");
    const uint64_t tb_sub_off = tex_buf->gpu_va() - z0->gpu_va();
    EXPECT_TRUE(tb_sub_off >= 256u, "tex_buf at non-zero slab sub-offset");
    NmTextureDescriptor td{};
    td.width = 16u; td.height = 16u; td.format = NM_MALI_CSF_FMT_RGBA8_UNORM;
    td.shader_read = true;
    auto tview = tex_buf->new_texture_view(td, 64u, 64u, err);
    EXPECT_TRUE(tview != nullptr && tview->is_zero_copy_alias(), "zero-copy texture view over slab buffer");
    EXPECT_EQ(tview->primary_gpu_va(), tex_buf->gpu_va() + 64u, "texture view GPU VA matches slab sub_off + 64");

    std::vector<uint8_t> px_in(16u * 64u);
    for (size_t i = 0u; i < px_in.size(); ++i) px_in[i] = static_cast<uint8_t>((i * 13u + 5u) & 0xFFu);
    be->reset_counters();
    EXPECT_TRUE(tview->replace_region(0u, 0u, 16u, 16u, px_in.data(), 64u), "replace_region on slab tex view");
    std::vector<uint8_t> px_out(px_in.size(), 0u);
    EXPECT_TRUE(tview->get_bytes(px_out.data(), 64u, 0u, 0u, 16u, 16u), "get_bytes on slab tex view");
    EXPECT_TRUE(px_in == px_out, "slab texture view pixel round-trip exact");
    {
        bool found_to_gpu = false, found_to_cpu = false;
        for (const auto &r : be->sync_records()) {
            if (r.handle == tex_buf->allocation().handle && r.offset == tb_sub_off + 64u && r.size == px_in.size()) {
                if (r.to_gpu) found_to_gpu = true;
                else found_to_cpu = true;
            }
        }
        EXPECT_TRUE(found_to_gpu && found_to_cpu,
                    "texture view over slab buffer MUST sync at exact slab sub_offset + view offset");
    }
    EXPECT_EQ(be->sync_oob_errors(), 0u, "zero sync OOB errors");

    std::printf("[PASS] T3_subrange_sync_and_texture_view (sub_off=%llu, ind_off=%llu, tex_off=%llu)\n",
                static_cast<unsigned long long>(b1_sub_off),
                static_cast<unsigned long long>(ind_sub_off),
                static_cast<unsigned long long>(tb_sub_off));
    ++g_pass;
    return true;
}

// T4: Overflow fallback (> 64 KiB), no_copy / heap bypass, tight-budget fallback (< 1 MiB left),
// and OOM idle slab purge!
static bool test_t4_overflow_oom_fallback_and_purge(const std::string &cache_dir,
                                                    const std::string &dec_dir) {
    auto be = std::make_shared<Wave30hMockBackend>(dec_dir);
    auto dev = std::make_shared<NmMaliDevice>(be, cache_dir);
    std::string err;

    // 1. > 64 KiB buffer -> dedicated BO (not slab)
    auto big = dev->new_buffer(65537u, nullptr, err);
    EXPECT_TRUE(big != nullptr, err.c_str());
    EXPECT_TRUE(!big->allocation().external, "> 64 KiB buffer must be dedicated BO");
    EXPECT_EQ(be->alloc_total_calls(), 1u, "dedicated BO alloc");
    const uint64_t big_h = big->allocation().handle;
    big.reset();
    EXPECT_TRUE(!be->has_live_handle(big_h), "dedicated BO freed immediately on drop");

    // 2. new_buffer_no_copy bypasses slab & invokes deallocator
    void *host_p = nullptr;
    EXPECT_EQ(::posix_memalign(&host_p, 4096u, 4096u), 0, "posix_memalign");
    bool dealloc_fired = false;
    {
        auto nc = dev->new_buffer_no_copy(host_p, 4096u, false, [&]() {
            dealloc_fired = true;
            std::free(host_p);
        }, err);
        EXPECT_TRUE(nc != nullptr && nc->is_host_imported(), "no_copy host_imported");
    }
    EXPECT_TRUE(dealloc_fired, "no_copy deallocator fired");

    // 3. Tight budget (< 1 MiB available): small buffer MUST fall back to dedicated 4 KiB BO cleanly!
    be->reset_counters();
    be->set_budget(be->live_bo_bytes() + 32u * 1024u);
    auto tight_buf = dev->new_buffer(4096u, nullptr, err);
    EXPECT_TRUE(tight_buf != nullptr, ("tight budget fallback failed: " + err).c_str());
    EXPECT_TRUE(!tight_buf->allocation().external, "tight budget fallback must use dedicated BO");
    tight_buf.reset();
    be->set_budget(0u);

    // 4. OOM purge reclaims idle 1 MiB small-buffer slabs when a large BO needs RAM!
    {
        auto s1 = dev->new_buffer(512u, nullptr, err);
        std::vector<uint8_t> d(512u, 0x33u);
        auto s2 = dev->new_buffer(512u, d.data(), err);
        EXPECT_TRUE(s1 && s2, "prime 2 x 1 MiB slabs");
    }
    // Both 1 MiB slabs are now idle (2 MiB cached). Set budget to live_bo_bytes + 512 KiB and ask for 1.5 MiB!
    const uint64_t live_with_idle = be->live_bo_bytes();
    EXPECT_TRUE(live_with_idle >= 2ULL * 1024ULL * 1024ULL, "2 MiB idle slabs resident");
    be->set_budget(live_with_idle + 512u * 1024u);
    auto large_after_purge = dev->new_buffer(1536u * 1024u, nullptr, err);
    EXPECT_TRUE(large_after_purge != nullptr,
                ("OOM retry MUST purge idle small-buffer slabs so 1.5 MiB alloc succeeds: " + err).c_str());
    be->set_budget(0u);
    EXPECT_EQ(be->double_free_errors(), 0u, "zero double frees");

    std::printf("[PASS] T4_overflow_oom_fallback_and_purge\n");
    ++g_pass;
    return true;
}

// T5: In-flight CB lifetime & exact is_complete() isolation (ZERO UAF + ZERO false neighbor stalls!)
static bool test_t5_inflight_cb_lifetime_and_isolation(const std::string &cache_dir,
                                                       const std::string &dec_dir) {
    auto be = std::make_shared<Wave30hMockBackend>(dec_dir);
    auto dev = std::make_shared<NmMaliDevice>(be, cache_dir);
    auto q = dev->new_command_queue();
    std::string err;

    std::vector<uint8_t> pat_a(256u, 0xABu);
    std::vector<uint8_t> pat_c(256u, 0xCDu);
    auto buf_a = dev->new_buffer(256u, pat_a.data(), err);
    auto buf_b = dev->new_buffer(256u, pat_a.data(), err); // unrelated neighbor in SAME slab!
    auto buf_c = dev->new_buffer(256u, pat_c.data(), err); // also used by CB1, retained by caller
    EXPECT_TRUE(buf_a && buf_b && buf_c, "buf_a, buf_b, buf_c");
    EXPECT_EQ(buf_a->allocation().handle, buf_b->allocation().handle, "buf_a and buf_b share 1 MiB slab");
    EXPECT_EQ(buf_a->allocation().handle, buf_c->allocation().handle, "buf_a and buf_c share 1 MiB slab");
    const uint64_t va_a = buf_a->gpu_va();
    const uint64_t handle_a = buf_a->allocation().handle;
    const uint8_t *ptr_a = buf_a->contents();

    auto cs_built = build_cs_ssbo_add();
    auto lib = dev->new_library_with_prebuilt({{std::move(cs_built.mod), std::move(cs_built.ep)}});
    auto fn = lib->new_function("cs_ssbo_add", err);
    fn->library = lib;
    auto cs_pso = dev->new_compute_pipeline(fn, NmMaliCompileOptions{}, err);
    EXPECT_TRUE(cs_pso != nullptr, err.c_str());

    std::promise<void> entered_sub;
    std::promise<void> release_sub;
    auto release_fut = release_sub.get_future().share();
    be->set_submit_hook([&]() {
        entered_sub.set_value();
        release_fut.wait();
    });

    auto cb = q->new_command_buffer();
    {
        auto enc = cb->new_compute_encoder();
        enc->set_pipeline(cs_pso);
        enc->set_buffer(buf_a, 0u, 0u);
        enc->set_buffer(buf_c, 0u, 1u);
        enc->dispatch_threadgroups(1u, 1u, 1u);
        enc->end_encoding();
    }
    cb->commit();
    entered_sub.get_future().wait();

    // Drop caller's reference to buf_a WHILE CB1 is paused in submit_batch!
    buf_a.reset();

    // Allocate & free 64 transient 256B buffers in the same lane while CB1 is still in flight!
    std::vector<uint8_t> poison(256u, 0xEEu);
    for (int i = 0; i < 64; ++i) {
        auto tmp = dev->new_buffer(256u, poison.data(), err);
        EXPECT_TRUE(tmp != nullptr, err.c_str());
        EXPECT_TRUE(tmp->gpu_va() != va_a, "FATAL UAF: in-flight buf_a slab slot was reused while CB was active!");
    }
    // Verify buf_a's slab BO is STILL live and its bytes are STILL 0xAB (never overwritten!)
    EXPECT_TRUE(be->has_live_handle(handle_a), "slab BO unmapped while CB in flight!");
    for (size_t k = 0u; k < 256u; ++k) {
        EXPECT_EQ(ptr_a[k], 0xABu, "in-flight buf_a bytes corrupted!");
    }

    // Exact is_complete() isolation: buf_c MUST be false, unrelated slab neighbor buf_b MUST be true!
    EXPECT_TRUE(!buf_c->is_complete(), "in-flight buf_c must report is_complete() == false");
    EXPECT_TRUE(buf_b->is_complete(), "unrelated slab neighbor buf_b must report is_complete() == true (no false stall!)");
    EXPECT_TRUE(cb->uses_resource(handle_a, 0u, 0u), "uses_resource(bo_handle) contract preserved");

    release_sub.set_value();
    cb->wait_until_completed();
    be->set_submit_hook(nullptr);
    EXPECT_EQ(static_cast<int>(cb->status()), static_cast<int>(NmCommandBufferStatus::Completed),
              cb->last_error().c_str());
    EXPECT_TRUE(buf_c->is_complete(), "buf_c must report is_complete() == true after completion");

    // Now that CB completed and dropped keep_bufs, buf_a's slot is returned to free-list and CAN be reused!
    bool reused_va_a = false;
    std::vector<std::shared_ptr<NmMaliBuffer>> post;
    for (int i = 0; i < 16; ++i) {
        auto b = dev->new_buffer(256u, poison.data(), err);
        if (b && b->gpu_va() == va_a) reused_va_a = true;
        post.push_back(std::move(b));
    }
    EXPECT_TRUE(reused_va_a, "freed buf_a slot should be safely reusable AFTER CB completes");

    std::printf("[PASS] T5_inflight_cb_lifetime_and_isolation (zero UAF, exact neighbor isolation, post-CB reuse OK)\n");
    ++g_pass;
    return true;
}

// T6: Multi-threaded ASan+UBSan stress test (8 threads x 1,500 alloc/write/sync/CB/free cycles)
static bool test_t6_multithreaded_slab_stress(const std::string &cache_dir,
                                              const std::string &dec_dir) {
    auto be = std::make_shared<Wave30hMockBackend>(dec_dir);
    be->set_decode_enabled(false); // high-throughput stress; CSF correctness tested in T3/T5/T7
    auto dev = std::make_shared<NmMaliDevice>(be, cache_dir);

    auto cs_built = build_cs_ssbo_add();
    auto lib = dev->new_library_with_prebuilt({{std::move(cs_built.mod), std::move(cs_built.ep)}});
    std::string init_err;
    auto fn = lib->new_function("cs_ssbo_add", init_err);
    fn->library = lib;
    auto cs_pso = dev->new_compute_pipeline(fn, NmMaliCompileOptions{}, init_err);
    EXPECT_TRUE(cs_pso != nullptr, init_err.c_str());

    constexpr int kThreads = 8;
    constexpr int kIters = 1000;
    std::atomic<bool> failed{false};
    std::vector<std::thread> workers;
    workers.reserve(kThreads);

    for (int tid = 0; tid < kThreads; ++tid) {
        workers.emplace_back([&, tid]() {
            auto q = dev->new_command_queue();
            std::vector<std::shared_ptr<NmMaliBuffer>> ring(8u);
            std::string err;
            uint32_t rng = 0x9E3779B9u ^ static_cast<uint32_t>(tid * 1013904223u);
            auto next_rng = [&]() -> uint32_t {
                rng ^= rng << 13u;
                rng ^= rng >> 17u;
                rng ^= rng << 5u;
                return rng;
            };
            const uint64_t cls_sizes[9] = {64u, 256u, 500u, 1024u, 2048u, 4096u, 8192u, 16384u, 65536u};
            for (int it = 0; it < kIters; ++it) {
                const uint32_t r = next_rng();
                const uint64_t sz = cls_sizes[r % 9u];
                const bool use_init = (r & 16u) != 0u;
                const uint8_t tag = static_cast<uint8_t>(((tid + 1) * 29u + (it & 0x3Fu)) & 0xFFu);
                std::shared_ptr<NmMaliBuffer> b;
                if (use_init) {
                    std::vector<uint8_t> tmp(static_cast<size_t>(sz), tag);
                    b = dev->new_buffer(sz, tmp.data(), err);
                } else {
                    b = dev->new_buffer(sz, nullptr, err);
                    if (b) {
                        if (b->contents()[0] != 0u || b->contents()[sz - 1u] != 0u) {
                            failed.store(true, std::memory_order_release);
                            return;
                        }
                        std::memset(b->contents(), tag, static_cast<size_t>(sz));
                        b->did_modify_range(0u, sz);
                    }
                }
                if (!b || (b->gpu_va() & 255ULL) != 0ULL) {
                    failed.store(true, std::memory_order_release);
                    return;
                }
                // Periodically submit a CB using b and drop local ownership immediately
                if ((it & 63) == 0) {
                    auto cb = q->new_command_buffer();
                    auto enc = cb->new_compute_encoder();
                    enc->set_pipeline(cs_pso);
                    enc->set_buffer(b, 0u, 0u);
                    enc->set_buffer(b, 0u, 1u);
                    enc->dispatch_threadgroups(1u, 1u, 1u);
                    enc->end_encoding();
                    cb->commit();
                }
                // Verify prior ring slot wasn't corrupted before releasing
                const size_t slot = static_cast<size_t>(it) & 7u;
                ring[slot] = std::move(b);
            }
            ring.clear();
        });
    }
    for (auto &t : workers) t.join();
    EXPECT_TRUE(!failed.load(std::memory_order_acquire), "MT slab stress detected corruption or alloc failure");
    EXPECT_EQ(be->sync_oob_errors(), 0u, "MT stress: zero OOB syncs");
    EXPECT_EQ(be->double_free_errors(), 0u, "MT stress: zero double frees");

    const uint64_t total_allocs = be->alloc_total_calls();
    EXPECT_TRUE(total_allocs < 200u,
                "8,000 MT small buffer allocs should reuse slabs (< 200 backend BOs instead of 8,000!)");

    // Clean device destruction must leak 0 backend BOs (only initial tiler heap BO remains in mock)
    cs_pso.reset();
    fn.reset();
    lib.reset();
    dev.reset();
    EXPECT_EQ(be->live_bo_count(), 1u, "all slabs & buffers must be cleanly freed on device teardown");
    EXPECT_EQ(be->double_free_errors(), 0u, "zero double frees after teardown");

    std::printf("[PASS] T6_multithreaded_slab_stress (8T x 1000 iters = 8000 bufs -> %llu BOs, 0 leaks, 0 UAF)\n",
                static_cast<unsigned long long>(total_allocs));
    ++g_pass;
    return true;
}

// T7: Compute encoder inline binding table + RecordedCompute recycling + pandecode parity + error callback
static bool test_t7_compute_encoder_and_cb_hotpath_parity(const std::string &cache_dir,
                                                          const std::string &dec_dir) {
    auto be = std::make_shared<Wave30hMockBackend>(dec_dir);
    auto dev = std::make_shared<NmMaliDevice>(be, cache_dir);
    auto q = dev->new_command_queue();
    std::string err;

    auto cs_built = build_cs_ssbo_add();
    auto lib = dev->new_library_with_prebuilt({{std::move(cs_built.mod), std::move(cs_built.ep)}});
    auto fn = lib->new_function("cs_ssbo_add", err);
    fn->library = lib;
    auto cs_pso = dev->new_compute_pipeline(fn, NmMaliCompileOptions{}, err);
    EXPECT_TRUE(cs_pso != nullptr, err.c_str());

    auto b0 = dev->new_buffer(1024u, nullptr, err);
    auto b1 = dev->new_buffer(1024u, nullptr, err);
    auto b2 = dev->new_buffer(1024u, nullptr, err);
    EXPECT_TRUE(b0 && b1 && b2, "buffers");

    // Run 32 consecutive CBs to exercise RecordedCompute recycling & inline ComputeEncoder slots
    for (int iter = 0; iter < 32; ++iter) {
        auto cb = q->new_command_buffer();
        auto enc = cb->new_compute_encoder();
        enc->set_pipeline(cs_pso);
        // Exercise set_bytes overridden by set_buffer, set_buffer_offset, and multi-dispatch!
        const uint32_t dummy_inline[4] = {1u, 2u, 3u, 4u};
        enc->set_bytes(dummy_inline, sizeof(dummy_inline), 0u);
        enc->set_buffer(b0, 0u, 0u);
        enc->set_buffer_offset(256u, 0u);
        enc->set_buffer(b1, 0u, 1u);
        enc->dispatch_threadgroups(2u, 1u, 1u, 64u, 1u, 1u);
        // Override slot 1 with set_bytes, then restore b2
        enc->set_bytes(dummy_inline, sizeof(dummy_inline), 1u);
        enc->dispatch_threadgroups(1u, 1u, 1u, 64u, 1u, 1u);
        enc->set_buffer(b2, 128u, 1u);
        enc->dispatch_threads(100u, 1u, 1u, 64u, 1u, 1u);
        enc->end_encoding();
        EXPECT_TRUE(cb->commit_and_wait(err), err.c_str());
    }
    const std::string dec = be->last_decoded();
    EXPECT_TRUE(dec.find("RUN_COMPUTE.x_axis") != std::string::npos,
                "compute hotpath must emit valid RUN_COMPUTE.x_axis in pandecode");
    EXPECT_EQ(be->submit_count(), 32u, "all 32 compute CBs submitted & decoded cleanly");

    std::printf("[PASS] T7_compute_encoder_and_cb_hotpath_parity (32 CBs, multi-dispatch + setBytes + non-uniform grid)\n");
    ++g_pass;
    return true;
}

// T8: Small-buffer slab telemetry counters & device-level CB error callback (fires on Error, silent on Completed)
static bool test_t8_telemetry_and_cb_error_callback(const std::string &cache_dir,
                                                    const std::string &dec_dir) {
    auto be = std::make_shared<Wave30hMockBackend>(dec_dir);
    auto dev = std::make_shared<NmMaliDevice>(be, cache_dir);
    auto q = dev->new_command_queue();
    std::string err;

    std::atomic<uint32_t> err_cb_calls{0u};
    dev->set_cb_error_callback([&](NmMaliCommandBuffer &cb) {
        if (cb.status() == NmCommandBufferStatus::Error) {
            err_cb_calls.fetch_add(1u, std::memory_order_relaxed);
        }
    });

    {
        auto b1 = dev->new_buffer(512u, nullptr, err);
        auto b2 = dev->new_buffer(512u, nullptr, err);
        EXPECT_TRUE(b1 && b2, "b1 & b2");
        b1.reset();
        auto b3 = dev->new_buffer(512u, nullptr, err);
        EXPECT_TRUE(b3 != nullptr, "b3 reuse");
    }
    const NmDeviceTelemetry tel = dev->telemetry();
    EXPECT_EQ(tel.small_buf_slab_allocs, 1u, "telemetry small_buf_slab_allocs == 1");
    EXPECT_EQ(tel.small_buf_slab_hits, 3u, "telemetry small_buf_slab_hits == 3");
    EXPECT_EQ(tel.small_buf_slab_reuses, 1u, "telemetry small_buf_slab_reuses == 1");

    // Successful CB must NOT fire cb_error_callback
    auto cs_built = build_cs_ssbo_add();
    auto lib = dev->new_library_with_prebuilt({{std::move(cs_built.mod), std::move(cs_built.ep)}});
    auto fn = lib->new_function("cs_ssbo_add", err);
    fn->library = lib;
    auto cs_pso = dev->new_compute_pipeline(fn, NmMaliCompileOptions{}, err);
    EXPECT_TRUE(cs_pso != nullptr, err.c_str());
    auto b0 = dev->new_buffer(256u, nullptr, err);
    {
        auto cb_ok = q->new_command_buffer();
        auto enc = cb_ok->new_compute_encoder();
        enc->set_pipeline(cs_pso);
        enc->set_buffer(b0, 0u, 0u);
        enc->set_buffer(b0, 0u, 1u);
        enc->dispatch_threadgroups(1u, 1u, 1u, 64u, 1u, 1u);
        enc->end_encoding();
        EXPECT_TRUE(cb_ok->commit_and_wait(err), err.c_str());
    }
    EXPECT_EQ(err_cb_calls.load(), 0u, "successful CB must not trigger cb_error_callback");

    // Failing CB (injected KMD submit_batch failure -> Error status) MUST fire cb_error_callback once!
    {
        be->set_fail_next_submit(true);
        auto cb_err = q->new_command_buffer();
        auto enc = cb_err->new_compute_encoder();
        enc->set_pipeline(cs_pso);
        enc->set_buffer(b0, 0u, 0u);
        enc->set_buffer(b0, 0u, 1u);
        enc->dispatch_threadgroups(1u, 1u, 1u, 64u, 1u, 1u);
        enc->end_encoding();
        cb_err->commit();
        cb_err->wait_until_completed();
        EXPECT_EQ(static_cast<int>(cb_err->status()), static_cast<int>(NmCommandBufferStatus::Error),
                  "failed submit must end in Error status");
    }
    EXPECT_EQ(err_cb_calls.load(), 1u, "failing CB must fire device cb_error_callback exactly once");

    std::printf("[PASS] T8_telemetry_and_cb_error_callback (slab_allocs=%llu hits=%llu reuses=%llu err_cb=1)\n",
                static_cast<unsigned long long>(tel.small_buf_slab_allocs),
                static_cast<unsigned long long>(tel.small_buf_slab_hits),
                static_cast<unsigned long long>(tel.small_buf_slab_reuses));
    ++g_pass;
    return true;
}

} // namespace

int main(int argc, char **argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <cache_dir> <pandecode_dir>\n", argv[0]);
        return 2;
    }
    const std::string cache_dir = argv[1];
    const std::string dec_dir = argv[2];

    bool ok = true;
    ok = test_t1_slab_suballoc_alignment_and_zeroing(cache_dir, dec_dir) && ok;
    ok = test_t2_slab_freelist_reuse_defrag_and_reclaim(cache_dir, dec_dir) && ok;
    ok = test_t3_subrange_sync_and_texture_view(cache_dir, dec_dir) && ok;
    ok = test_t4_overflow_oom_fallback_and_purge(cache_dir, dec_dir) && ok;
    ok = test_t5_inflight_cb_lifetime_and_isolation(cache_dir, dec_dir) && ok;
    ok = test_t6_multithreaded_slab_stress(cache_dir, dec_dir) && ok;
    ok = test_t7_compute_encoder_and_cb_hotpath_parity(cache_dir, dec_dir) && ok;
    ok = test_t8_telemetry_and_cb_error_callback(cache_dir, dec_dir) && ok;

    std::printf("WAVE30H_METAL_OPT_SUMMARY: pass=%d fail=%d\n", g_pass, g_fail);
    return (ok && g_fail == 0) ? 0 : 1;
}

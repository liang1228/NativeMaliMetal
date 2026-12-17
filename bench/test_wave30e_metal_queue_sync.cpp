// SPDX-License-Identifier: BSD-2-Clause-Patent
// Wave 3.0e Defect A2 Host TDD Suite (T8):
// Reproduces the exact ~NmMaliCommandQueue() + concurrent run_sync commit_slot() race
// where a queue worker thread is blocked inside submit_batch() executing from queue-owned
// arena_bo while a second command buffer commits synchronously after stop=true with a
// larger arena requirement (would have called free_bo(arena_bo) -> VM_UNMAP out from under
// active GPU descriptor fetch!).
//
// Compiled with GCC -Wall -Wextra -Werror + -fsanitize=address,undefined + Mesa asserts ON
// + libpandecode-arch-v13.
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <sys/mman.h>

#include "nm_mali_csf.h"
#include "nm_mali_runtime.hpp"

extern "C" {
#include "panfrost/lib/wrap.h"
}

struct pandecode_context {
    int id;
    FILE *dump_stream;
};

using namespace nm::mali::rt;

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

// Thread-safe mock backend that intentionally pauses the FIRST submit_batch (worker CB1)
// while allowing a concurrent run_sync CB2 to allocate/submit/free concurrently, and asserts
// that CB1's live arena_bo is NEVER freed or overwritten while CB1 is in flight!
class QueueRaceMockBackend final : public INmMaliBackend {
public:
    explicit QueueRaceMockBackend(std::string pandecode_dir)
        : pandecode_dir_(std::move(pandecode_dir)) {
        nm_mali_csf_hw_props_violin_g925(&hw_);
        NmGpuAllocation heap_bo{};
        (void)alloc_bo(4096u, 4096u, false, heap_bo);
        tiler_heap_ctx_va_ = heap_bo.gpu_va;
    }

    ~QueueRaceMockBackend() override {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto &kv : bos_) {
            if (!kv.second->host_imported && kv.second->mapped_ptr && kv.second->mapped_size > 0u) {
                ::munmap(kv.second->mapped_ptr, static_cast<size_t>(kv.second->mapped_size));
            }
        }
        bos_.clear();
    }

    const NmMaliCsfHwProps &hw_props() const override { return hw_; }

    bool alloc_bo_impl(uint64_t size_bytes, bool uninit, NmGpuAllocation &out) {
        std::lock_guard<std::mutex> lk(mu_);
        uint64_t aligned_sz = (size_bytes + 4095u) & ~uint64_t(4095u);
        if (aligned_sz == 0u) aligned_sz = 4096u;
        void *p = ::mmap(nullptr, static_cast<size_t>(aligned_sz),
                         PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) return false;
        if (uninit) std::memset(p, 0xA5, static_cast<size_t>(aligned_sz));
        auto rec = std::make_unique<BoRec>();
        rec->handle = next_handle_++;
        rec->gpu_va = next_va_;
        next_va_ += ((aligned_sz + 0xFFFFULL) & ~0xFFFFULL);
        rec->mapped_ptr = static_cast<uint8_t *>(p);
        rec->mapped_size = aligned_sz;
        rec->size = aligned_sz;
        out = NmGpuAllocation{rec->handle, rec->gpu_va, rec->mapped_ptr, aligned_sz, false, false, false};
        bos_[rec->handle] = std::move(rec);
        total_allocs_++;
        return true;
    }

    bool alloc_bo(uint64_t size_bytes, uint64_t, bool, NmGpuAllocation &out) override {
        return alloc_bo_impl(size_bytes, false, out);
    }

    bool alloc_bo_uninit(uint64_t size_bytes, uint64_t, NmGpuAllocation &out) override {
        return alloc_bo_impl(size_bytes, true, out);
    }

    bool import_host_bo(void *host_ptr, uint64_t size_bytes, bool, NmGpuAllocation &out) override {
        std::lock_guard<std::mutex> lk(mu_);
        if (!host_ptr || size_bytes == 0u) return false;
        auto rec = std::make_unique<BoRec>();
        rec->handle = next_handle_++;
        rec->gpu_va = next_va_;
        next_va_ += ((size_bytes + 4095u) & ~uint64_t(4095u)) + 4096u;
        rec->host_ptr = static_cast<uint8_t *>(host_ptr);
        rec->size = size_bytes;
        rec->host_imported = true;
        out = NmGpuAllocation{rec->handle, rec->gpu_va, rec->host_ptr, size_bytes, false, false, true};
        bos_[rec->handle] = std::move(rec);
        return true;
    }

    void free_bo(const NmGpuAllocation &alloc) override {
        std::lock_guard<std::mutex> lk(mu_);
        if (inflight_worker_arena_va_ != 0u && alloc.gpu_va == inflight_worker_arena_va_) {
            /* FATAL DEFECT A2 REPRODUCED: live worker arena_bo unmapped while GPU is executing! */
            freed_inflight_worker_arena_.fetch_add(1u, std::memory_order_release);
        }
        auto it = bos_.find(alloc.handle);
        if (it != bos_.end()) {
            if (!it->second->host_imported && it->second->mapped_ptr && it->second->mapped_size > 0u) {
                ::munmap(it->second->mapped_ptr, static_cast<size_t>(it->second->mapped_size));
            }
            bos_.erase(it);
            total_frees_++;
        }
    }

    bool sync_cpu_to_gpu(const NmGpuAllocation &, uint64_t, uint64_t) override { return true; }
    bool sync_gpu_to_cpu(const NmGpuAllocation &, uint64_t, uint64_t) override { return true; }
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

    bool submit_batch(const NmMaliGpuArena &arena, const NmMaliCsfBatchOut &batch, std::string &err) override {
        const uint32_t seq = submit_seq_.fetch_add(1u, std::memory_order_acq_rel);
        if (seq == 0u && arm_worker_pause_.load(std::memory_order_acquire)) {
            std::vector<uint8_t> snapshot;
            {
                std::lock_guard<std::mutex> lk(mu_);
                inflight_worker_arena_va_ = arena.gpu_va_base;
                const BoRec *rec = find_bo_by_va_locked(arena.gpu_va_base);
                if (!rec || !rec->mapped_ptr) {
                    err = "worker arena_bo missing before pause";
                    return false;
                }
                const size_t len = static_cast<size_t>(arena.dirty_end - arena.dirty_start);
                snapshot.assign(rec->mapped_ptr + arena.dirty_start,
                                rec->mapped_ptr + arena.dirty_start + len);
            }
            {
                std::lock_guard<std::mutex> glk(gate_mu_);
                worker_paused_ = true;
            }
            gate_cv_.notify_all();

            /* Wait until main thread finishes concurrent run_sync CB2 */
            {
                std::unique_lock<std::mutex> glk(gate_mu_);
                gate_cv_.wait(glk, [&] { return release_worker_; });
            }

            /* Verify live worker arena_bo is STILL mapped and byte-for-byte uncorrupted! */
            {
                std::lock_guard<std::mutex> lk(mu_);
                const BoRec *rec = find_bo_by_va_locked(arena.gpu_va_base);
                if (!rec || !rec->mapped_ptr) {
                    err = "DEFECT A2: worker arena_bo was unmapped while GPU batch was in flight!";
                    inflight_worker_arena_va_ = 0u;
                    return false;
                }
                if (std::memcmp(rec->mapped_ptr + arena.dirty_start, snapshot.data(), snapshot.size()) != 0) {
                    err = "DEFECT A2: worker arena_bo bytes were corrupted while GPU batch was in flight!";
                    inflight_worker_arena_va_ = 0u;
                    return false;
                }
                if (!decode_stream_locked(batch.cs_gpu_va, batch.cs_bytes)) {
                    err = "pandecode failed on worker batch";
                    inflight_worker_arena_va_ = 0u;
                    return false;
                }
                inflight_worker_arena_va_ = 0u;
            }
            worker_completed_clean_.store(true, std::memory_order_release);
            return true;
        }

        /* Concurrent run_sync CB2 submission */
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (inflight_worker_arena_va_ != 0u && arena.gpu_va_base == inflight_worker_arena_va_) {
                shared_arena_collision_.fetch_add(1u, std::memory_order_release);
                err = "DEFECT A2: run_sync CB2 reused worker's live arena_bo VA!";
                return false;
            }
            if (!decode_stream_locked(batch.cs_gpu_va, batch.cs_bytes)) {
                err = "pandecode failed on run_sync CB2";
                return false;
            }
            run_sync_arena_va_ = arena.gpu_va_base;
        }
        return true;
    }

    void arm_pause() { arm_worker_pause_.store(true, std::memory_order_release); }
    void wait_worker_paused() {
        std::unique_lock<std::mutex> glk(gate_mu_);
        gate_cv_.wait(glk, [&] { return worker_paused_; });
    }
    void release_worker() {
        {
            std::lock_guard<std::mutex> glk(gate_mu_);
            release_worker_ = true;
        }
        gate_cv_.notify_all();
    }

    uint32_t freed_inflight_worker_arena() const { return freed_inflight_worker_arena_.load(std::memory_order_acquire); }
    uint32_t shared_arena_collision() const { return shared_arena_collision_.load(std::memory_order_acquire); }
    bool worker_completed_clean() const { return worker_completed_clean_.load(std::memory_order_acquire); }
    uint64_t run_sync_arena_va() const { std::lock_guard<std::mutex> lk(mu_); return run_sync_arena_va_; }
    uint32_t submit_count() const { return submit_seq_.load(std::memory_order_acquire); }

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

    const BoRec *find_bo_by_va_locked(uint64_t va) const {
        for (const auto &kv : bos_) {
            if (kv.second->gpu_va == va) return kv.second.get();
        }
        return nullptr;
    }

    bool decode_stream_locked(uint64_t cs_va, uint32_t cs_bytes) {
        if (cs_va == 0u || cs_bytes == 0u) return false;
        std::string dump_path = pandecode_dir_ + "/w30e_t8_decode_" + std::to_string(dump_seq_++) + ".txt";
        FILE *fp = std::fopen(dump_path.c_str(), "w+");
        if (!fp) return false;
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
        std::fclose(fp);
        return sz > 0;
    }

    NmMaliCsfHwProps hw_{};
    std::string pandecode_dir_;
    mutable std::mutex mu_;
    std::unordered_map<uint64_t, std::unique_ptr<BoRec>> bos_;
    uint64_t next_handle_ = 1u;
    uint64_t next_va_ = 0x100000000ULL;
    uint64_t tiler_heap_ctx_va_ = 0u;
    uint64_t inflight_worker_arena_va_ = 0u;
    uint64_t run_sync_arena_va_ = 0u;
    uint64_t total_allocs_ = 0u;
    uint64_t total_frees_ = 0u;
    uint32_t dump_seq_ = 0u;
    std::atomic<uint32_t> submit_seq_{0u};
    std::atomic<bool> arm_worker_pause_{false};
    std::atomic<uint32_t> freed_inflight_worker_arena_{0u};
    std::atomic<uint32_t> shared_arena_collision_{0u};
    std::atomic<bool> worker_completed_clean_{false};

    std::mutex gate_mu_;
    std::condition_variable gate_cv_;
    bool worker_paused_ = false;
    bool release_worker_ = false;
};

static bool test_t8_run_sync_no_worker_arena_uaf(const std::string &cache_dir,
                                                 const std::string &decode_dir) {
    auto be = std::make_shared<QueueRaceMockBackend>(decode_dir);
    auto dev = std::make_shared<NmMaliDevice>(be, cache_dir);
    std::string err;

    /* Create a tiny destination buffer for blit fill ops (guaranteed unified batch CS!) */
    auto buf1 = dev->new_buffer(4096u, nullptr, err);
    EXPECT_TRUE(buf1 != nullptr, "new_buffer buf1 failed");
    auto buf2 = dev->new_buffer(4096u, nullptr, err);
    EXPECT_TRUE(buf2 != nullptr, "new_buffer buf2 failed");

    auto queue = dev->new_command_queue();
    EXPECT_TRUE(queue != nullptr, "new_command_queue failed");

    /* CB1: small 1-op batch -> allocates 2 MiB worker arena_bo and pauses inside submit_batch() */
    auto cb1 = queue->new_command_buffer();
    {
        auto blit = cb1->new_blit_encoder();
        EXPECT_TRUE(blit->fill_buffer(buf1, 0u, 256u, 0x33u), "cb1 fill_buffer");
        blit->end_encoding();
    }

    /* CB2: created BEFORE queue teardown with 128 blit ops -> requires > 2 MiB arena_bytes
     * (1 MiB + 128 * 16 KiB = 3 MiB > worker's 2 MiB arena_bo!).
     * Under buggy `queue_state_.lock()`, CB2 took `run_sync=true` during ~NmMaliCommandQueue(),
     * locked the live worker's NmMaliQueueState, and called `be.free_bo(arena_bo)` -> VM_UNMAP! */
    auto cb2 = queue->new_command_buffer();
    {
        auto blit = cb2->new_blit_encoder();
        for (uint32_t i = 0u; i < 128u; ++i) {
            EXPECT_TRUE(blit->fill_buffer(buf2, (i & 15u) * 256u, 256u, static_cast<uint8_t>(i)), "cb2 fill");
        }
        blit->end_encoding();
    }

    be->arm_pause();
    cb1->commit();
    be->wait_worker_paused();

    /* Destroy NmMaliCommandQueue on a helper thread (sets state_->stop = true and blocks in worker.join()) */
    std::thread destroy_thr([q = std::move(queue)]() mutable {
        q.reset();
    });

    /* Give destroy_thr a moment to acquire state_->mu, set stop=true, and enter worker.join() */
    std::this_thread::sleep_for(std::chrono::milliseconds(30));

    /* Now commit CB2 synchronously! Because state_->stop == true, commit_slot() takes run_sync=true
     * and calls cb2->execute_on_queue_thread(nullptr) while CB1's worker is STILL paused in submit_batch! */
    cb2->commit();
    cb2->wait_until_completed();
    EXPECT_TRUE(cb2->status() == NmCommandBufferStatus::Completed,
                ("cb2 failed: " + cb2->last_error()).c_str());

    /* Release worker CB1 and join teardown */
    be->release_worker();
    cb1->wait_until_completed();
    destroy_thr.join();

    EXPECT_TRUE(cb1->status() == NmCommandBufferStatus::Completed,
                ("cb1 failed: " + cb1->last_error()).c_str());
    EXPECT_TRUE(be->worker_completed_clean(), "worker CB1 did not complete cleanly");
    EXPECT_TRUE(be->freed_inflight_worker_arena() == 0u,
                "DEFECT A2: worker live arena_bo was freed during concurrent run_sync!");
    EXPECT_TRUE(be->shared_arena_collision() == 0u,
                "DEFECT A2: run_sync CB2 collided with worker live arena_bo!");
    EXPECT_TRUE(be->run_sync_arena_va() != 0u, "run_sync CB2 did not allocate temp_arena_bo");
    EXPECT_TRUE(be->submit_count() == 2u, "expected exactly 2 batch submissions");

    ++g_pass;
    std::printf("[PASS] T8_metalv2_run_sync_no_arena_uaf (worker_clean=1, freed_inflight=0, collisions=0, submits=%u)\n",
                be->submit_count());
    return true;
}

} // namespace

int main(int argc, char **argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <cache_dir> <pandecode_dir>\n", argv[0]);
        return 2;
    }
    const bool ok = test_t8_run_sync_no_worker_arena_uaf(argv[1], argv[2]);
    std::printf("WAVE30E_METAL_T8_SUMMARY: pass=%d fail=%d\n", g_pass, g_fail);
    return (ok && g_fail == 0) ? 0 : 1;
}

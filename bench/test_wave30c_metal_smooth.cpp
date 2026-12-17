// Wave 3.0c NativeMaliMetalV2 Smoothness Host TDD Suite (P1-1 .. P1-4)
// Compiled with GCC -Wall -Wextra -Werror + -fsanitize=address,undefined + Mesa asserts ON + libpandecode-arch-v13.
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include <sys/mman.h>
#include <unistd.h>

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

#define EXPECT_EQ(a, b, msg)                                                                \
    do {                                                                                    \
        const auto _va = (a);                                                               \
        const auto _vb = (b);                                                               \
        if (!(_va == _vb)) {                                                                \
            std::fprintf(stderr, "[FAIL] %s:%d: %s (got=%lld expected=%lld)\n",             \
                         __FILE__, __LINE__, (msg),                                         \
                         static_cast<long long>(_va), static_cast<long long>(_vb));         \
            ++g_fail;                                                                       \
            return false;                                                                   \
        }                                                                                   \
    } while (0)

class SmoothMockBackend final : public INmMaliBackend {
public:
    explicit SmoothMockBackend(std::string pandecode_dir) : pandecode_dir_(std::move(pandecode_dir)) {
        nm_mali_csf_hw_props_violin_g925(&hw_);
        NmGpuAllocation heap_bo{};
        (void)alloc_bo(4096u, 4096u, false, heap_bo);
        tiler_heap_ctx_va_ = heap_bo.gpu_va;
        reset_counters();
    }

    ~SmoothMockBackend() override {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto &kv : bos_) {
            if (!kv.second->host_imported && kv.second->mapped_ptr && kv.second->mapped_size > 0u) {
                ::munmap(kv.second->mapped_ptr, static_cast<size_t>(kv.second->mapped_size));
            }
        }
        bos_.clear();
    }

    void reset_counters() {
        std::lock_guard<std::mutex> lk(mu_);
        alloc_zero_calls_ = 0u;
        alloc_uninit_calls_ = 0u;
        import_calls_ = 0u;
        import_seed_tracked_true_ = 0u;
        import_seed_tracked_false_ = 0u;
        last_import_seed_tracked_ = false;
        sync_cpu_calls_ = 0u;
        dirty_aliases_.clear();
        arena_shadow_parity_checked_ = 0u;
        arena_shadow_was_separate_ = false;
        arena_wc_bytes_matched_shadow_ = false;
        sync_saw_populated_wc_ = false;
    }

    const NmMaliCsfHwProps &hw_props() const override { return hw_; }

    bool alloc_bo_impl(uint64_t size_bytes, bool poison_uninit, NmGpuAllocation &out) {
        std::lock_guard<std::mutex> lk(mu_);
        uint64_t aligned_sz = (size_bytes + 4095u) & ~uint64_t(4095u);
        if (aligned_sz == 0u) aligned_sz = 4096u;
        void *p = ::mmap(nullptr, static_cast<size_t>(aligned_sz),
                         PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) return false;
        if (poison_uninit) {
            std::memset(p, 0xA5, static_cast<size_t>(aligned_sz));
            alloc_uninit_calls_++;
        } else {
            alloc_zero_calls_++;
        }
        auto rec = std::make_unique<BoRec>();
        rec->handle = next_handle_++;
        rec->gpu_va = next_va_;
        next_va_ += ((aligned_sz + 0xFFFFULL) & ~0xFFFFULL);
        rec->mapped_ptr = static_cast<uint8_t *>(p);
        rec->mapped_size = aligned_sz;
        rec->size = aligned_sz;
        rec->host_imported = false;
        out = NmGpuAllocation{rec->handle, rec->gpu_va, rec->mapped_ptr, aligned_sz, false, false, false};
        bos_[rec->handle] = std::move(rec);
        return true;
    }

    bool alloc_bo(uint64_t size_bytes, uint64_t /*align*/, bool /*exec*/, NmGpuAllocation &out) override {
        return alloc_bo_impl(size_bytes, false, out);
    }

    bool alloc_bo_uninit(uint64_t size_bytes, uint64_t /*align*/, NmGpuAllocation &out) override {
        return alloc_bo_impl(size_bytes, true, out);
    }

    bool import_host_bo(void *host_ptr, uint64_t size_bytes, bool read_only, NmGpuAllocation &out) override {
        return import_host_bo_ex(host_ptr, size_bytes, read_only, false, out);
    }

    bool import_host_bo_ex(void *host_ptr, uint64_t size_bytes, bool /*read_only*/,
                           bool seed_tracked, NmGpuAllocation &out) override {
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
        import_calls_++;
        last_import_seed_tracked_ = seed_tracked;
        if (seed_tracked) import_seed_tracked_true_++;
        else import_seed_tracked_false_++;
        return true;
    }

    void free_bo(const NmGpuAllocation &alloc) override {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = bos_.find(alloc.handle);
        if (it != bos_.end()) {
            if (!it->second->host_imported && it->second->mapped_ptr && it->second->mapped_size > 0u) {
                ::munmap(it->second->mapped_ptr, static_cast<size_t>(it->second->mapped_size));
            }
            bos_.erase(it);
        }
    }

    bool sync_cpu_to_gpu(const NmGpuAllocation &bo, uint64_t offset, uint64_t size) override {
        std::lock_guard<std::mutex> lk(mu_);
        sync_cpu_calls_++;
        last_sync_handle_ = bo.handle;
        last_sync_off_ = offset;
        last_sync_size_ = size;
        if (bo.cpu_ptr && size > 0u && offset + size <= bo.size_bytes) {
            /* Verify WC buffer is no longer filled with uninitialized 0xA5 poison at sync time! */
            bool all_poison = true;
            for (uint64_t i = 0u; i < std::min<uint64_t>(size, 64u); ++i) {
                if (bo.cpu_ptr[offset + i] != 0xA5u) {
                    all_poison = false;
                    break;
                }
            }
            if (!all_poison) sync_saw_populated_wc_ = true;
        }
        return true;
    }

    bool sync_gpu_to_cpu(const NmGpuAllocation &, uint64_t, uint64_t) override { return true; }
    bool backend_handles_iosurface_pre_sync() const override { return true; }
    bool sync_dirty_aliases(const uint64_t *aliases, uint32_t count) override {
        std::lock_guard<std::mutex> lk(mu_);
        for (uint32_t i = 0u; i < count; ++i) dirty_aliases_.push_back(aliases[i]);
        return true;
    }
    bool scanout_write_begin(uint64_t, const uint64_t *, uint32_t) override { return true; }
    bool scanout_write_end(uint64_t, bool) override { return true; }
    uint64_t tiler_heap_ctx_va() const override { return tiler_heap_ctx_va_; }
    uint64_t tiler_first_chunk_va() const override { return 0x40200000ULL; }
    uint32_t tiler_chunk_size() const override { return hw_.tiler_chunk_size; }

    bool verify_arena_shadow_to_wc(const NmMaliGpuArena &arena, std::string &err) {
        std::lock_guard<std::mutex> lk(mu_);
        BoRec *wc_bo = nullptr;
        for (auto &kv : bos_) {
            if (kv.second->gpu_va == arena.gpu_va_base) {
                wc_bo = kv.second.get();
                break;
            }
        }
        if (!wc_bo || !wc_bo->mapped_ptr) {
            err = "arena gpu_va_base not found in backend BO table";
            return false;
        }
        arena_shadow_parity_checked_++;
        arena_shadow_was_separate_ = (arena.cpu_base != wc_bo->mapped_ptr);
        if (!arena_shadow_was_separate_) {
            err = "P1-2 expected arena.cpu_base to point to cached WB shadow, not WC arena_bo";
            return false;
        }
        if (arena.dirty_end <= arena.dirty_start || arena.dirty_end > wc_bo->mapped_size) {
            err = "invalid arena dirty range at submit";
            return false;
        }
        const size_t dirty_len = static_cast<size_t>(arena.dirty_end - arena.dirty_start);
        if (std::memcmp(wc_bo->mapped_ptr + arena.dirty_start,
                        arena.cpu_base + arena.dirty_start, dirty_len) != 0) {
            err = "P1-2 WC arena_bo bytes do not match WB shadow [dirty_start, dirty_end)!";
            return false;
        }
        arena_wc_bytes_matched_shadow_ = true;
        return true;
    }

    bool submit_compute(const NmMaliGpuArena &arena, const NmMaliCsfStreamOut &cs, std::string &err) override {
        if (!verify_arena_shadow_to_wc(arena, err)) return false;
        if (cs.cs_gpu_va && cs.cs_bytes) run_pandecode_from_wc(arena.gpu_va_base, cs.cs_gpu_va, cs.cs_bytes);
        return true;
    }
    bool submit_render(const NmMaliGpuArena &arena, const NmMaliCsfRenderPassOut &rp, std::string &err) override {
        if (!verify_arena_shadow_to_wc(arena, err)) return false;
        if (rp.vt_cs_gpu_va && rp.vt_cs_bytes) run_pandecode_from_wc(arena.gpu_va_base, rp.vt_cs_gpu_va, rp.vt_cs_bytes);
        return true;
    }
    bool submit_batch(const NmMaliGpuArena &arena, const NmMaliCsfBatchOut &batch, std::string &err) override {
        if (!verify_arena_shadow_to_wc(arena, err)) return false;
        if (batch.cs_gpu_va && batch.cs_bytes) run_pandecode_from_wc(arena.gpu_va_base, batch.cs_gpu_va, batch.cs_bytes);
        return true;
    }

    uint64_t alloc_zero_calls() const { std::lock_guard<std::mutex> lk(mu_); return alloc_zero_calls_; }
    uint64_t alloc_uninit_calls() const { std::lock_guard<std::mutex> lk(mu_); return alloc_uninit_calls_; }
    uint64_t import_calls() const { std::lock_guard<std::mutex> lk(mu_); return import_calls_; }
    uint64_t import_seed_tracked_true() const { std::lock_guard<std::mutex> lk(mu_); return import_seed_tracked_true_; }
    uint64_t import_seed_tracked_false() const { std::lock_guard<std::mutex> lk(mu_); return import_seed_tracked_false_; }
    bool last_import_seed_tracked() const { std::lock_guard<std::mutex> lk(mu_); return last_import_seed_tracked_; }
    std::vector<uint64_t> take_dirty_aliases() {
        std::lock_guard<std::mutex> lk(mu_);
        auto v = std::move(dirty_aliases_);
        dirty_aliases_.clear();
        return v;
    }
    uint64_t arena_shadow_parity_checked() const { std::lock_guard<std::mutex> lk(mu_); return arena_shadow_parity_checked_; }
    bool arena_shadow_was_separate() const { std::lock_guard<std::mutex> lk(mu_); return arena_shadow_was_separate_; }
    bool arena_wc_bytes_matched_shadow() const { std::lock_guard<std::mutex> lk(mu_); return arena_wc_bytes_matched_shadow_; }
    bool sync_saw_populated_wc() const { std::lock_guard<std::mutex> lk(mu_); return sync_saw_populated_wc_; }
    std::string last_pandecode() const { std::lock_guard<std::mutex> lk(mu_); return last_pandecode_; }

private:
    /* Crucially pandecode directly from the WC arena BO mapping (NOT arena.cpu_base) to prove
     * the GPU hardware reads a 100% valid, decoded CSF stream from WC memory! */
    void run_pandecode_from_wc(uint64_t /*arena_va*/, uint64_t cs_va, uint32_t cs_bytes) {
        std::string dump_path = pandecode_dir_ + "/w30c_pandecode_" + std::to_string(dump_seq_++) + ".txt";
        FILE *fp = std::fopen(dump_path.c_str(), "w+");
        if (!fp) return;
        struct pandecode_context *pctx = pandecode_create_context(false);
        pctx->dump_stream = fp;
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (const auto &kv : bos_) {
                uint8_t *ptr = kv.second->host_imported ? kv.second->host_ptr : kv.second->mapped_ptr;
                size_t map_sz = kv.second->host_imported ? static_cast<size_t>(kv.second->size)
                                                         : static_cast<size_t>(kv.second->mapped_size);
                if (ptr && map_sz > 0u) {
                    pandecode_inject_mmap(pctx, kv.second->gpu_va, ptr, map_sz, nullptr);
                }
            }
        }
        uint32_t regs[128];
        std::memset(regs, 0, sizeof(regs));
        pandecode_interpret_cs(pctx, cs_va, cs_bytes, hw_.gpu_id, regs);
        pctx->dump_stream = nullptr;
        pandecode_destroy_context(pctx);
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (const auto &kv : bos_) {
                if (!kv.second->host_imported && kv.second->mapped_ptr && kv.second->mapped_size > 0u) {
                    (void)::mprotect(kv.second->mapped_ptr, static_cast<size_t>(kv.second->mapped_size),
                                     PROT_READ | PROT_WRITE);
                }
            }
        }
        std::fflush(fp);
        std::fseek(fp, 0, SEEK_END);
        long sz = std::ftell(fp);
        std::string text;
        if (sz > 0) {
            text.resize(static_cast<size_t>(sz));
            std::fseek(fp, 0, SEEK_SET);
            size_t nread = std::fread(text.data(), 1u, text.size(), fp);
            text.resize(nread);
        }
        std::fclose(fp);
        std::lock_guard<std::mutex> lk(mu_);
        last_pandecode_ = std::move(text);
    }

    struct BoRec {
        uint64_t handle = 0u;
        uint64_t gpu_va = 0u;
        uint64_t size = 0u;
        uint64_t mapped_size = 0u;
        bool host_imported = false;
        uint8_t *host_ptr = nullptr;
        uint8_t *mapped_ptr = nullptr;
    };

    NmMaliCsfHwProps hw_{};
    uint64_t tiler_heap_ctx_va_ = 0u;
    std::string pandecode_dir_;
    mutable std::mutex mu_;
    std::unordered_map<uint64_t, std::unique_ptr<BoRec>> bos_;
    uint64_t next_handle_ = 100u;
    uint64_t next_va_ = 0x200000000ULL;
    uint64_t alloc_zero_calls_ = 0u;
    uint64_t alloc_uninit_calls_ = 0u;
    uint64_t import_calls_ = 0u;
    uint64_t import_seed_tracked_true_ = 0u;
    uint64_t import_seed_tracked_false_ = 0u;
    bool last_import_seed_tracked_ = false;
    uint64_t sync_cpu_calls_ = 0u;
    uint64_t last_sync_handle_ = 0u;
    uint64_t last_sync_off_ = 0u;
    uint64_t last_sync_size_ = 0u;
    bool sync_saw_populated_wc_ = false;
    std::vector<uint64_t> dirty_aliases_;
    uint64_t arena_shadow_parity_checked_ = 0u;
    bool arena_shadow_was_separate_ = false;
    bool arena_wc_bytes_matched_shadow_ = false;
    uint32_t dump_seq_ = 0u;
    std::string last_pandecode_;
};

static bool test_p1_1_seed_tracked_import_and_bindless_sync(const std::string &cache_dir,
                                                            const std::string &dec_dir) {
    auto be = std::make_shared<SmoothMockBackend>(dec_dir);
    auto dev = std::make_shared<NmMaliDevice>(be, cache_dir);
    EXPECT_TRUE(dev != nullptr, "device create");
    be->reset_counters();

    void *host_a = ::mmap(nullptr, 65536u, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    void *host_b = ::mmap(nullptr, 65536u, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    EXPECT_TRUE(host_a != MAP_FAILED && host_b != MAP_FAILED, "mmap host surfaces");

    std::atomic<uint32_t> seed{1u};
    NmTextureDescriptor td{};
    td.width = 64u;
    td.height = 64u;
    td.format = NM_MALI_CSF_FMT_BGRA8_UNORM;
    td.shader_read = true;
    td.render_target = false;

    std::string err;
    auto tex_tracked = dev->new_texture_from_iosurface(
        td, host_a, 65536u, 256u, 7001u,
        [&]() { return seed.load(std::memory_order_acquire); },
        false, err);
    EXPECT_TRUE(tex_tracked != nullptr, err.c_str());
    EXPECT_EQ(be->import_seed_tracked_true(), 1u, "seed_reader != null must set seed_tracked=true");
    EXPECT_EQ(be->import_seed_tracked_false(), 0u, "no untracked import yet");

    /* Untracked IOSurface import on DIFFERENT id must set seed_tracked=false */
    auto tex_untracked = dev->new_texture_from_iosurface(
        td, host_b, 65536u, 256u, 7002u, nullptr, false, err);
    EXPECT_TRUE(tex_untracked != nullptr, err.c_str());
    EXPECT_EQ(be->import_seed_tracked_false(), 1u, "seed_reader == null must set seed_tracked=false");

    /* Untracked import on SAME iosurface_id=7001 must NOT reuse the seed_tracked=true BO! */
    const uint64_t imports_before = be->import_calls();
    auto tex_same_untracked = dev->new_texture_from_iosurface(
        td, host_a, 65536u, 256u, 7001u, nullptr, false, err);
    EXPECT_TRUE(tex_same_untracked != nullptr, err.c_str());
    EXPECT_EQ(be->import_calls(), imports_before + 1u, "untracked caller must not reuse seed_tracked cached BO");
    EXPECT_TRUE(!be->last_import_seed_tracked(), "re-import for untracked caller must pass seed_tracked=false");

    /* new_buffer_no_copy must keep seed_tracked=false */
    auto ro_buf = dev->new_buffer_no_copy(host_b, 4096u, true, nullptr, err);
    EXPECT_TRUE(ro_buf != nullptr, err.c_str());
    EXPECT_TRUE(!be->last_import_seed_tracked(), "new_buffer_no_copy must keep seed_tracked=false");

    /* Bindless ArgumentEncoder setTexture dirty-seed sync helper */
    (void)be->take_dirty_aliases();
    tex_tracked->sync_iosurface_for_bindless_if_dirty();
    auto d1 = be->take_dirty_aliases();
    EXPECT_EQ(d1.size(), 1u, "first bindless sync must flush dirty alias");
    EXPECT_EQ(d1[0], reinterpret_cast<uint64_t>(host_a), "dirty alias matches page base");

    /* Unchanged seed -> zero flush */
    tex_tracked->sync_iosurface_for_bindless_if_dirty();
    auto d2 = be->take_dirty_aliases();
    EXPECT_EQ(d2.size(), 0u, "unchanged seed must skip redundant bindless flush");

    /* Seed increments -> flush again */
    seed.store(2u, std::memory_order_release);
    tex_tracked->sync_iosurface_for_bindless_if_dirty();
    auto d3 = be->take_dirty_aliases();
    EXPECT_EQ(d3.size(), 1u, "incremented seed must trigger bindless flush");

    tex_tracked.reset();
    tex_untracked.reset();
    tex_same_untracked.reset();
    ro_buf.reset();
    dev->clear_iosurface_bo_cache();
    ::munmap(host_a, 65536u);
    ::munmap(host_b, 65536u);
    std::printf("[PASS] 1/4 p1_1_seed_tracked_import_and_bindless_sync\n");
    ++g_pass;
    return true;
}

static bool test_p1_2_wb_shadow_arena_and_upload_no_memset(const std::string &cache_dir,
                                                           const std::string &dec_dir) {
    /* Unit check: nm_mali_arena_upload skips redundant memset while nm_mali_arena_alloc zeroes */
    std::vector<uint8_t> raw(8192u, 0xCCu);
    NmMaliGpuArena a{};
    EXPECT_EQ(nm_mali_arena_init(&a, raw.data(), 0x10000000ULL, raw.size()), NM_MALI_CSF_OK, "arena_init");

    const uint8_t payload[16] = {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16};
    uint64_t va_up = 0u;
    EXPECT_EQ(nm_mali_arena_upload(&a, payload, sizeof(payload), 64u, &va_up), NM_MALI_CSF_OK, "arena_upload");
    EXPECT_EQ(va_up, 0x10000000ULL, "upload va");
    EXPECT_EQ(std::memcmp(raw.data(), payload, sizeof(payload)), 0, "upload payload matches");
    /* Bytes past payload[16] in alignment gap remain untouched (0xCC), proving no over-zeroing */
    EXPECT_EQ(raw[16], 0xCCu, "upload did not zero past payload");

    void *zero_cpu = nullptr;
    uint64_t va_zero = 0u;
    EXPECT_EQ(nm_mali_arena_alloc(&a, 32u, 64u, &zero_cpu, &va_zero), NM_MALI_CSF_OK, "arena_alloc");
    EXPECT_EQ(va_zero, 0x10000040ULL, "alloc va aligned 64");
    for (size_t i = 0u; i < 32u; ++i) {
        EXPECT_EQ(static_cast<const uint8_t *>(zero_cpu)[i], 0u, "arena_alloc must still zero");
    }

    /* Runtime end-to-end check: submit multi-pass render batch through queue worker AND verify
     * WB shadow != WC arena_bo, WC buffer received byte-exact copy, sync saw populated WC, and
     * libpandecode-arch-v13 decodes clean directly from WC arena_bo memory! */
    auto be = std::make_shared<SmoothMockBackend>(dec_dir);
    auto dev = std::make_shared<NmMaliDevice>(be, cache_dir);
    auto q = dev->new_command_queue();
    EXPECT_TRUE(dev && q, "dev+q");

    NmTextureDescriptor rt_desc{};
    rt_desc.width = 64u;
    rt_desc.height = 64u;
    rt_desc.format = NM_MALI_CSF_FMT_RGBA8_UNORM;
    rt_desc.render_target = true;
    rt_desc.storage_mode = NmStorageMode::Shared;
    std::string err;
    auto rt1 = dev->new_texture(rt_desc, err);
    auto rt2 = dev->new_texture(rt_desc, err);
    EXPECT_TRUE(rt1 && rt2, "rt1+rt2");

    be->reset_counters();
    auto cb = q->new_command_buffer();
    for (int pass = 0; pass < 2; ++pass) {
        NmRenderPassDescriptor rp{};
        NmRenderPassColorDesc c{};
        c.texture = (pass == 0) ? rt1 : rt2;
        c.clear_enable = true;
        c.clear_rgba[0] = 0.25f;
        c.clear_rgba[3] = 1.0f;
        c.store_enable = true;
        rp.colors.push_back(c);
        auto enc = cb->new_render_encoder(rp);
        EXPECT_TRUE(enc != nullptr, err.c_str());
        enc->end_encoding();
    }
    cb->commit();
    cb->wait_until_completed();
    EXPECT_EQ(static_cast<int>(cb->status()), static_cast<int>(NmCommandBufferStatus::Completed),
              cb->last_error().c_str());
    EXPECT_TRUE(be->arena_shadow_parity_checked() >= 1u, "submit_batch verified arena parity");
    EXPECT_TRUE(be->arena_shadow_was_separate(), "arena emitted to WB shadow, not WC BO directly");
    EXPECT_TRUE(be->arena_wc_bytes_matched_shadow(), "WC arena BO byte-identical to WB shadow");
    EXPECT_TRUE(be->sync_saw_populated_wc(), "sync_cpu_to_gpu ran AFTER WC copy");

    const std::string dec = be->last_pandecode();
    EXPECT_TRUE(dec.find("RUN_FRAGMENT.tile_order=zorder") != std::string::npos,
                "pandecode from WC arena_bo decoded RUN_FRAGMENT cleanly");
    std::printf("[PASS] 2/4 p1_2_wb_shadow_arena_and_upload_no_memset\n");
    ++g_pass;
    return true;
}

static bool test_p1_3_uninit_alloc_and_tail_padding_zero(const std::string &cache_dir,
                                                         const std::string &dec_dir) {
    auto be = std::make_shared<SmoothMockBackend>(dec_dir);
    auto dev = std::make_shared<NmMaliDevice>(be, cache_dir);
    EXPECT_TRUE(dev != nullptr, "dev");
    be->reset_counters();

    /* 1. new_buffer with initial_data: uses alloc_bo_uninit, copies [0..length), zeroes [length..size_bytes) */
    std::vector<uint8_t> init_data(137u);
    for (size_t i = 0u; i < init_data.size(); ++i) init_data[i] = static_cast<uint8_t>((i * 7u + 3u) & 0xFFu);
    std::string err;
    auto b_init = dev->new_buffer(init_data.size(), init_data.data(), err);
    EXPECT_TRUE(b_init != nullptr, err.c_str());
    EXPECT_EQ(be->alloc_uninit_calls(), 1u, "new_buffer(initial_data) must call alloc_bo_uninit");
    EXPECT_EQ(be->alloc_zero_calls(), 0u, "new_buffer(initial_data) must NOT call zeroed alloc_bo");
    EXPECT_EQ(std::memcmp(b_init->contents(), init_data.data(), init_data.size()), 0, "initial data matches");
    const uint8_t *raw_b = b_init->allocation().cpu_ptr;
    for (size_t i = init_data.size(); i < b_init->allocation().size_bytes; ++i) {
        EXPECT_EQ(raw_b[i], 0u, "trailing page padding beyond length must be zeroed (no 0xA5 leak)");
    }

    /* 2. new_buffer with nullptr initial_data: must still call zeroed alloc_bo */
    auto b_zero = dev->new_buffer(256u, nullptr, err);
    EXPECT_TRUE(b_zero != nullptr, err.c_str());
    EXPECT_EQ(be->alloc_zero_calls(), 1u, "new_buffer(nullptr) must use zeroed alloc_bo");
    for (size_t i = 0u; i < 256u; ++i) {
        EXPECT_EQ(b_zero->contents()[i], 0u, "new_buffer(nullptr) contents must be zero");
    }

    /* 3. Private linear texture -> alloc_bo_uninit; Shared linear texture -> alloc_bo */
    be->reset_counters();
    NmTextureDescriptor priv_lin{};
    priv_lin.width = 64u;
    priv_lin.height = 64u;
    priv_lin.format = NM_MALI_CSF_FMT_RGBA8_UNORM;
    priv_lin.storage_mode = NmStorageMode::Private;
    priv_lin.allow_afbc = false;
    auto t_priv_lin = dev->new_texture(priv_lin, err);
    EXPECT_TRUE(t_priv_lin != nullptr, err.c_str());
    EXPECT_EQ(be->alloc_uninit_calls(), 1u, "Private linear texture must use alloc_bo_uninit");
    EXPECT_EQ(be->alloc_zero_calls(), 0u, "Private linear texture must not zero-fill");

    NmTextureDescriptor shared_lin = priv_lin;
    shared_lin.storage_mode = NmStorageMode::Shared;
    auto t_shared_lin = dev->new_texture(shared_lin, err);
    EXPECT_TRUE(t_shared_lin != nullptr, err.c_str());
    EXPECT_EQ(be->alloc_zero_calls(), 1u, "Shared linear texture must keep zeroed alloc_bo");

    /* 4. Private dual-plane Depth32Float_Stencil8 -> alloc_bo_uninit; Shared -> alloc_bo */
    be->reset_counters();
    NmTextureDescriptor priv_ds{};
    priv_ds.width = 64u;
    priv_ds.height = 64u;
    priv_ds.format = NM_MALI_CSF_FMT_DEPTH32_FLOAT_STENCIL8;
    priv_ds.render_target = true;
    priv_ds.storage_mode = NmStorageMode::Private;
    auto t_priv_ds = dev->new_texture(priv_ds, err);
    EXPECT_TRUE(t_priv_ds != nullptr, err.c_str());
    EXPECT_EQ(be->alloc_uninit_calls(), 1u, "Private dual-plane DS must use alloc_bo_uninit");

    NmTextureDescriptor shared_ds = priv_ds;
    shared_ds.storage_mode = NmStorageMode::Shared;
    auto t_shared_ds = dev->new_texture(shared_ds, err);
    EXPECT_TRUE(t_shared_ds != nullptr, err.c_str());
    EXPECT_EQ(be->alloc_zero_calls(), 1u, "Shared dual-plane DS must keep zeroed alloc_bo");

    std::printf("[PASS] 3/4 p1_3_uninit_alloc_and_tail_padding_zero\n");
    ++g_pass;
    return true;
}

static bool test_p1_4_panvk_intra_batch_flush_and_escape_hatch(const std::string &cache_dir,
                                                               const std::string &dec_dir) {
    auto be = std::make_shared<SmoothMockBackend>(dec_dir);
    auto dev = std::make_shared<NmMaliDevice>(be, cache_dir);
    auto q = dev->new_command_queue();
    EXPECT_TRUE(dev && q, "dev+q");

    NmTextureDescriptor rt_desc{};
    rt_desc.width = 64u;
    rt_desc.height = 64u;
    rt_desc.format = NM_MALI_CSF_FMT_RGBA8_UNORM;
    rt_desc.render_target = true;
    rt_desc.storage_mode = NmStorageMode::Shared;
    std::string err;
    auto rt1 = dev->new_texture(rt_desc, err);
    auto rt2 = dev->new_texture(rt_desc, err);
    EXPECT_TRUE(rt1 && rt2, "rt1+rt2");

    auto run_two_pass_batch = [&]() -> std::string {
        auto cb = q->new_command_buffer();
        for (int pass = 0; pass < 2; ++pass) {
            NmRenderPassDescriptor rp{};
            NmRenderPassColorDesc c{};
            c.texture = (pass == 0) ? rt1 : rt2;
            c.clear_enable = true;
            c.clear_rgba[1] = 0.5f;
            c.clear_rgba[3] = 1.0f;
            c.store_enable = true;
            rp.colors.push_back(c);
            auto enc = cb->new_render_encoder(rp);
            if (!enc) return "";
            enc->end_encoding();
        }
        cb->commit();
        cb->wait_until_completed();
        return (cb->status() == NmCommandBufferStatus::Completed) ? be->last_pandecode() : "";
    };

    /* A. Default PanVK mode (L2=NONE, LSC=CLEAN_AND_INV, OTHER=INV) */
    ::unsetenv("NM_MALI_INTRA_L2_FLUSH");
    nm_mali_csf_set_intra_l2_flush_override(-1);
    const std::string dec_default = run_two_pass_batch();
    EXPECT_TRUE(!dec_default.empty(), "default 2-pass batch pandecode non-empty");
    EXPECT_TRUE(dec_default.find("FLUSH_CACHE2.nop_l2.clean_invalidate_lsc.invalidate_other") != std::string::npos,
                "default intra-batch must emit FLUSH_CACHE2.nop_l2.clean_invalidate_lsc.invalidate_other");
    EXPECT_TRUE(dec_default.find("FLUSH_CACHE2.clean_invalidate_l2.") == std::string::npos,
                "default intra-batch (no OQ) must NOT flush L2");

    /* B. Escape hatch via env NM_MALI_INTRA_L2_FLUSH=1 */
    ::setenv("NM_MALI_INTRA_L2_FLUSH", "1", 1);
    nm_mali_csf_set_intra_l2_flush_override(-1);
    const std::string dec_env = run_two_pass_batch();
    EXPECT_TRUE(dec_env.find("FLUSH_CACHE2.clean_invalidate_l2.clean_invalidate_lsc.invalidate_other") != std::string::npos,
                "NM_MALI_INTRA_L2_FLUSH=1 must restore L2 clean_invalidate");
    EXPECT_TRUE(dec_env.find("FLUSH_CACHE2.nop_l2.") == std::string::npos,
                "NM_MALI_INTRA_L2_FLUSH=1 must not emit nop_l2");

    /* C. Escape hatch off again + direct override test */
    ::unsetenv("NM_MALI_INTRA_L2_FLUSH");
    nm_mali_csf_set_intra_l2_flush_override(0);
    const std::string dec_ov0 = run_two_pass_batch();
    EXPECT_TRUE(dec_ov0.find("FLUSH_CACHE2.nop_l2.clean_invalidate_lsc.invalidate_other") != std::string::npos,
                "override=0 must emit nop_l2");

    nm_mali_csf_set_intra_l2_flush_override(1);
    const std::string dec_ov1 = run_two_pass_batch();
    EXPECT_TRUE(dec_ov1.find("FLUSH_CACHE2.clean_invalidate_l2.clean_invalidate_lsc.invalidate_other") != std::string::npos,
                "override=1 must emit clean_invalidate_l2");

    /* Restore default */
    nm_mali_csf_set_intra_l2_flush_override(-1);

    /* D. Verify OQ post-pass STILL emits L2=CLEAN_AND_INV even in default PanVK mode! */
    std::vector<uint8_t> arena_mem(256u * 1024u, 0u);
    NmMaliGpuArena direct_arena{};
    EXPECT_EQ(nm_mali_arena_init(&direct_arena, arena_mem.data(), 0x30000000ULL, arena_mem.size()),
              NM_MALI_CSF_OK, "direct arena init");
    NmMaliCsfHwProps hw{};
    nm_mali_csf_hw_props_violin_g925(&hw);
    uint64_t code_va = 0u;
    uint8_t dummy_code[64] = {};
    EXPECT_EQ(nm_mali_arena_upload(&direct_arena, dummy_code, sizeof(dummy_code), 64u, &code_va),
              NM_MALI_CSF_OK, "upload dummy shader code");
    NmMaliCsfShaderDesc vs{}, fs{};
    vs.stage = NM_MALI_CSF_STAGE_VERTEX; vs.code_gpu_va = code_va; vs.code_bytes = 64u;
    vs.work_reg_count = 16u; vs.vs_idvs = true;
    fs.stage = NM_MALI_CSF_STAGE_FRAGMENT; fs.code_gpu_va = code_va; fs.code_bytes = 64u;
    fs.work_reg_count = 16u; fs.fs_can_fpk = true; fs.fs_rt_written_mask = 1u; fs.fs_rt_written_mask_valid = true;
    NmMaliCsfDrawCall oq_draw{};
    oq_draw.vs = &vs; oq_draw.fs = &fs;
    oq_draw.primitive = NM_MALI_CSF_PRIM_TRIANGLES; oq_draw.vertex_count = 3u; oq_draw.instance_count = 1u;
    oq_draw.occlusion_mode = NM_MALI_CSF_OQ_COUNTER;
    oq_draw.occlusion_query_va = 0x30030000ULL;

    NmMaliCsfRenderPass csf_rp{};
    csf_rp.tiler_heap_ctx_gpu_va = 0x30010000ULL;
    csf_rp.first_heap_chunk_gpu_va = 0x30020000ULL;
    csf_rp.color_gpu_va = rt1->gpu_va();
    csf_rp.width = 64u; csf_rp.height = 64u;
    csf_rp.color_row_stride_bytes = rt1->row_stride_bytes();
    csf_rp.color_format = NM_MALI_CSF_FMT_RGBA8_UNORM;
    csf_rp.clear_color_enable = true;
    csf_rp.draws = &oq_draw;
    csf_rp.draw_count = 1u;
    csf_rp.emit_scoreboard_init = true;
    NmMaliCsfRenderPassOut rp_out{};
    EXPECT_EQ(nm_mali_csf_emit_render_pass_cs(&direct_arena, &hw, &csf_rp, &rp_out),
              NM_MALI_CSF_OK, "direct OQ render pass emit");

    std::string oq_dump = dec_dir + "/w30c_oq_direct.txt";
    FILE *fp = std::fopen(oq_dump.c_str(), "w+");
    EXPECT_TRUE(fp != nullptr, "open oq dump");
    struct pandecode_context *pctx = pandecode_create_context(false);
    pctx->dump_stream = fp;
    pandecode_inject_mmap(pctx, direct_arena.gpu_va_base, arena_mem.data(), arena_mem.size(), nullptr);
    uint32_t regs[128] = {};
    pandecode_interpret_cs(pctx, rp_out.frag_cs_gpu_va, rp_out.frag_cs_bytes, hw.gpu_id, regs);
    pctx->dump_stream = nullptr;
    pandecode_destroy_context(pctx);
    std::fflush(fp);
    std::fseek(fp, 0, SEEK_END);
    long sz = std::ftell(fp);
    std::string oq_txt(static_cast<size_t>(std::max<long>(0, sz)), '\0');
    std::fseek(fp, 0, SEEK_SET);
    size_t nr = std::fread(oq_txt.data(), 1u, oq_txt.size(), fp);
    oq_txt.resize(nr);
    std::fclose(fp);

    EXPECT_TRUE(oq_txt.find("FLUSH_CACHE2.clean_invalidate_l2.clean_invalidate_lsc.invalidate_other") != std::string::npos,
                "OQ post-pass MUST preserve full L2 CLEAN_AND_INVALIDATE for COHERENCY_NONE CPU readback");

    std::printf("[PASS] 4/4 p1_4_panvk_intra_batch_flush_and_escape_hatch\n");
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
    ok = test_p1_1_seed_tracked_import_and_bindless_sync(cache_dir, dec_dir) && ok;
    ok = test_p1_2_wb_shadow_arena_and_upload_no_memset(cache_dir, dec_dir) && ok;
    ok = test_p1_3_uninit_alloc_and_tail_padding_zero(cache_dir, dec_dir) && ok;
    ok = test_p1_4_panvk_intra_batch_flush_and_escape_hatch(cache_dir, dec_dir) && ok;

    std::printf("WAVE30C_METAL_SMOOTH_TDD: pass=%d fail=%d\n", g_pass, g_fail);
    return (ok && g_fail == 0) ? 0 : 1;
}

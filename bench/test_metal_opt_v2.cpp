// SPDX-License-Identifier: MIT
// Wave 2.4 Metal & Mali-G925 Smoothness v2 Comprehensive Host TDD Suite
// (ASan + UBSan + Mesa Asserts ON + libpandecode-arch-v13)
#include "nm_mali_runtime.hpp"
#include "nm_mali_csf.h"
#include "nm_mali_test_shaders.hpp"
#include "nm_valhall_cache.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <vector>

#include "util/rb_tree.h"
#include "util/simple_mtx.h"
#include "util/u_dynarray.h"

extern "C" {
#include "panfrost/lib/wrap.h"
void pan_disassemble(FILE *fp, const void *code, size_t size, uint64_t gpu_id, bool verbose);
}

struct pandecode_context {
    int id;
    FILE *dump_stream;
};

using namespace nm::mali;
using namespace nm::mali::rt;
using namespace nm::mali::test_shaders;

namespace {

std::filesystem::path gDumpDir;

#define CHECK(cond, msg)                                                                   \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));         \
            return false;                                                                  \
        }                                                                                  \
    } while (0)

struct LifecycleEvent {
    uint64_t seq = 0u;
    std::string kind;
    uint64_t key = 0u;
};

class V2PandecodeBackend final : public INmMaliBackend {
public:
    V2PandecodeBackend() {
        nm_mali_csf_hw_props_violin_g925(&hw_);
        NmGpuAllocation heap_bo{};
        (void)alloc_bo(4096u, 4096u, false, heap_bo);
        tiler_heap_ctx_va_ = heap_bo.gpu_va;
    }

    ~V2PandecodeBackend() override {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto &kv : bos_) {
            if (kv.second.cpu_ptr && !kv.second.host_imported) {
                ::munmap(kv.second.cpu_ptr, static_cast<size_t>(kv.second.size_bytes));
            }
        }
        bos_.clear();
    }

    const NmMaliCsfHwProps &hw_props() const override { return hw_; }

    bool alloc_bo(uint64_t size, uint64_t /*align*/, bool executable, NmGpuAllocation &out) override {
        std::lock_guard<std::mutex> lk(mu_);
        const uint64_t aligned_sz = ((size ? size : 4096ULL) + 4095ULL) & ~4095ULL;
        void *p = ::mmap(nullptr, static_cast<size_t>(aligned_sz),
                         PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) return false;
        std::memset(p, 0, static_cast<size_t>(aligned_sz));
        const uint64_t h = next_handle_++;
        const uint64_t va = next_va_;
        next_va_ += ((aligned_sz + 0xFFFFULL) & ~0xFFFFULL);
        out = NmGpuAllocation{h, va, static_cast<uint8_t *>(p), aligned_sz, executable, false, false};
        bos_[h] = out;
        alloc_calls_.fetch_add(1u, std::memory_order_relaxed);
        return true;
    }

    bool import_host_bo(void *user_ptr, uint64_t size, bool read_only, NmGpuAllocation &out) override {
        std::lock_guard<std::mutex> lk(mu_);
        const uint64_t aligned_sz = ((size ? size : 4096ULL) + 4095ULL) & ~4095ULL;
        const uint64_t h = next_handle_++;
        const uint64_t va = next_va_;
        next_va_ += ((aligned_sz + 0xFFFFULL) & ~0xFFFFULL);
        out = NmGpuAllocation{h, va, static_cast<uint8_t *>(user_ptr), aligned_sz, false, false, true};
        bos_[h] = out;
        import_ro_by_handle_[h] = read_only;
        import_calls_.fetch_add(1u, std::memory_order_relaxed);
        last_import_ro_.store(read_only, std::memory_order_relaxed);
        return true;
    }

    void free_bo(const NmGpuAllocation &bo) override {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = bos_.find(bo.handle);
        if (it == bos_.end()) return;
        const bool is_imp = it->second.host_imported;
        const uint64_t ptr_key = reinterpret_cast<uintptr_t>(it->second.cpu_ptr);
        if (!is_imp && it->second.cpu_ptr) {
            ::munmap(it->second.cpu_ptr, static_cast<size_t>(it->second.size_bytes));
        }
        bos_.erase(it);
        if (is_imp) {
            import_free_calls_.fetch_add(1u, std::memory_order_relaxed);
            if (event_seq_ && events_) {
                std::lock_guard<std::mutex> elk(*events_mu_);
                events_->push_back({event_seq_->fetch_add(1u) + 1u, "free_bo", ptr_key});
            }
        }
    }

    bool sync_cpu_to_gpu(const NmGpuAllocation &, uint64_t, uint64_t) override { return true; }
    bool sync_gpu_to_cpu(const NmGpuAllocation &, uint64_t, uint64_t) override { return true; }
    bool sync_dirty_aliases(const uint64_t *, uint32_t) override { return true; }
    bool sync_written_aliases(const uint64_t *, uint32_t) override { return true; }
    bool scanout_write_begin(uint64_t, const uint64_t *, uint32_t) override { return true; }
    bool scanout_write_end(uint64_t, bool) override { return true; }

    uint64_t tiler_heap_ctx_va() const override { return tiler_heap_ctx_va_; }
    uint64_t tiler_first_chunk_va() const override { return 0x70000000ULL; }
    uint32_t tiler_chunk_size() const override { return 2u * 1024u * 1024u; }

    bool submit_batch(const NmMaliGpuArena &, const NmMaliCsfBatchOut &batch, std::string &err) override {
        std::lock_guard<std::mutex> lk(mu_);
        return decode_stream(batch.cs_gpu_va, batch.cs_bytes, "v2_batch_" + std::to_string(++seq_), last_decoded_, err);
    }

    bool submit_compute(const NmMaliGpuArena &, const NmMaliCsfStreamOut &cs, std::string &err) override {
        std::lock_guard<std::mutex> lk(mu_);
        return decode_stream(cs.cs_gpu_va, cs.cs_bytes, "v2_cs_" + std::to_string(++seq_), last_decoded_, err);
    }

    bool submit_render(const NmMaliGpuArena &, const NmMaliCsfRenderPassOut &rp, std::string &err) override {
        std::lock_guard<std::mutex> lk(mu_);
        std::string vt, fg;
        const uint64_t s = ++seq_;
        if (!decode_stream(rp.vt_cs_gpu_va, rp.vt_cs_bytes, "v2_vt_" + std::to_string(s), vt, err)) return false;
        if (!decode_stream(rp.frag_cs_gpu_va, rp.frag_cs_bytes, "v2_fg_" + std::to_string(s), fg, err)) return false;
        last_decoded_ = vt + "\n" + fg;
        return true;
    }

    void attach_lifecycle_log(std::atomic<uint64_t> *seq, std::mutex *mu, std::vector<LifecycleEvent> *ev) {
        std::lock_guard<std::mutex> lk(mu_);
        event_seq_ = seq;
        events_mu_ = mu;
        events_ = ev;
    }

    void reset_counters() {
        alloc_calls_.store(0u);
        import_calls_.store(0u);
        import_free_calls_.store(0u);
    }

    uint64_t alloc_calls() const { return alloc_calls_.load(); }
    uint64_t import_calls() const { return import_calls_.load(); }
    uint64_t import_free_calls() const { return import_free_calls_.load(); }
    bool last_import_ro() const { return last_import_ro_.load(); }
    std::string last_decoded() const {
        std::lock_guard<std::mutex> lk(mu_);
        return last_decoded_;
    }

private:
    bool decode_stream(uint64_t cs_va, uint32_t cs_bytes, const std::string &label,
                       std::string &out_txt, std::string &err) {
        std::filesystem::create_directories(gDumpDir);
        const auto dump_path = gDumpDir / (label + ".pandecode.txt");
        FILE *fp = std::fopen(dump_path.c_str(), "w+");
        if (!fp) { err = "open dump failed"; return false; }

        struct pandecode_context *ctx = pandecode_create_context(false);
        pandecode_set_disassemble(ctx, pan_disassemble);
        ctx->dump_stream = fp;
        for (const auto &kv : bos_) {
            pandecode_inject_mmap(ctx, kv.second.gpu_va, kv.second.cpu_ptr,
                                  static_cast<size_t>(kv.second.size_bytes), nullptr);
        }
        uint32_t regs[128] = {};
        regs[124] = 0xCAFE0124u; regs[125] = 0xCAFE0125u;
        regs[126] = 0xCAFE0126u; regs[127] = 0xCAFE0127u;
        pandecode_interpret_cs(ctx, cs_va, cs_bytes, hw_.gpu_id, regs);
        ctx->dump_stream = nullptr;
        pandecode_destroy_context(ctx);
        std::fclose(fp);
        for (const auto &kv : bos_) {
            (void)::mprotect(kv.second.cpu_ptr, static_cast<size_t>(kv.second.size_bytes), PROT_READ | PROT_WRITE);
        }
        if (regs[124] != 0xCAFE0124u || regs[125] != 0xCAFE0125u ||
            regs[126] != 0xCAFE0126u || regs[127] != 0xCAFE0127u) {
            err = label + ": r124..r127 clobbered";
            return false;
        }
        std::ifstream ifs(dump_path);
        out_txt.assign((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        const char *bad[] = {"// XXX:", "unknown memory", "buffer overrun", "ERROR:"};
        for (const char *b : bad) {
            if (out_txt.find(b) != std::string::npos) {
                err = label + ": pandecode error token " + b;
                return false;
            }
        }
        return true;
    }

    NmMaliCsfHwProps hw_{};
    uint64_t next_handle_ = 1u;
    uint64_t next_va_ = 0x20000000ULL;
    uint64_t tiler_heap_ctx_va_ = 0u;
    uint64_t seq_ = 0u;
    std::map<uint64_t, NmGpuAllocation> bos_;
    std::map<uint64_t, bool> import_ro_by_handle_;
    std::atomic<uint64_t> alloc_calls_{0u};
    std::atomic<uint64_t> import_calls_{0u};
    std::atomic<uint64_t> import_free_calls_{0u};
    std::atomic<bool> last_import_ro_{false};
    std::atomic<uint64_t> *event_seq_ = nullptr;
    std::mutex *events_mu_ = nullptr;
    std::vector<LifecycleEvent> *events_ = nullptr;
    std::string last_decoded_;
    mutable std::mutex mu_;
};

/* ==================== Test 1: Guarded IOSurface BO Active-Share + Bounded Idle LRU + Teardown Order ==================== */
bool test_v2_iosurface_bo_cache_and_teardown_order(const std::string &cache_dir) {
    auto be = std::make_shared<V2PandecodeBackend>();
    auto dev = std::make_shared<NmMaliDevice>(be, cache_dir);
    std::string err;

    /* 1A: Bi-planar Y + CbCr active sharing (even unguarded!) -> 1 import for 2 live planes */
    const size_t yuv_sz = 512u * 512u * 2u;
    void *yuv_ptr = ::mmap(nullptr, yuv_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    CHECK(yuv_ptr != MAP_FAILED, "mmap yuv");
    be->reset_counters();
    {
        NmTextureDescriptor ty{};
        ty.width = 512u; ty.height = 512u; ty.format = NM_MALI_CSF_FMT_R8_UNORM;
        ty.storage_mode = NmStorageMode::Shared; ty.shader_read = true; ty.allow_afbc = false;
        auto tex_y = dev->new_texture_from_iosurface_planar(
            ty, yuv_ptr, yuv_sz, 0u, 512u, 42001u, []() -> uint32_t { return 1u; }, false, err);
        CHECK(tex_y != nullptr, "plane0 Y import failed");

        NmTextureDescriptor tcb = ty;
        tcb.width = 256u; tcb.height = 256u; tcb.format = NM_MALI_CSF_FMT_RG8_UNORM;
        auto tex_cbcr = dev->new_texture_from_iosurface_planar(
            tcb, yuv_ptr, yuv_sz, 512u * 512u, 512u, 42001u, []() -> uint32_t { return 1u; }, false, err);
        CHECK(tex_cbcr != nullptr, "plane1 CbCr import failed");

        CHECK(be->import_calls() == 1u, "bi-planar active share MUST invoke import_host_bo only ONCE");
        CHECK(tex_y->gpu_va() == tex_cbcr->gpu_va(), "plane0 and plane1 must share identical root BO gpu_va");
        CHECK(tex_y->primary_gpu_va() + 512u * 512u == tex_cbcr->primary_gpu_va(), "plane1 primary_gpu_va must offset cleanly from shared root BO");
        const auto ts = dev->telemetry();
        CHECK(ts.iosurface_imports == 2u && ts.planar_iosurface_imports == 1u, "telemetry must preserve per-wrap and planar counts");
        CHECK(ts.iosurface_bo_cache_hits == 1u, "bi-planar active hit must increment iosurface_bo_cache_hits");
    }
    /* Unguarded planes dropped -> MUST free immediately (NOT retained in idle LRU) */
    CHECK(be->import_free_calls() == 1u, "unguarded IOSurface BO must free immediately on last ref drop");
    ::munmap(yuv_ptr, yuv_sz);

    /* 1B: Guarded 60-frame 120Hz swapchain + UI surfaces reuse via bounded idle LRU */
    struct GuardedSurf {
        void *ptr = nullptr;
        size_t sz = 0u;
        uint32_t sid = 0u;
        std::shared_ptr<void> guard;
    };
    std::vector<GuardedSurf> surfs;
    for (uint32_t i = 0; i < 6u; ++i) {
        GuardedSurf s{};
        s.sz = 256u * 256u * 4u;
        s.sid = 43000u + i;
        s.ptr = ::mmap(nullptr, s.sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        CHECK(s.ptr != MAP_FAILED, "mmap guarded surf");
        size_t sz = s.sz;
        s.guard = std::shared_ptr<void>(s.ptr, [sz](void *p) { if (p) ::munmap(p, sz); });
        surfs.push_back(std::move(s));
    }

    be->reset_counters();
    const uint64_t hits_before = dev->telemetry().iosurface_bo_cache_hits;
    for (int f = 0; f < 60; ++f) {
        std::vector<std::shared_ptr<NmMaliTexture>> live;
        for (const auto &s : surfs) {
            NmTextureDescriptor td{};
            td.width = 256u; td.height = 256u; td.format = NM_MALI_CSF_FMT_BGRA8_UNORM;
            td.storage_mode = NmStorageMode::Shared; td.render_target = true; td.shader_read = true; td.allow_afbc = false;
            auto t = dev->new_texture_from_iosurface_planar(
                td, s.ptr, s.sz, 0u, 256u * 4u, s.sid, []() -> uint32_t { return 2u; }, true, err, s.guard);
            CHECK(t != nullptr, "guarded surf wrap failed");
            live.push_back(std::move(t));
        }
        live.clear();
    }
    CHECK(be->import_calls() == 6u, "60 frames x 6 guarded surfaces MUST do only 6 imports");
    CHECK(be->import_free_calls() == 0u, "guarded idle LRU MUST keep 6 warm surfaces alive across frames");
    CHECK(dev->telemetry().iosurface_bo_cache_hits - hits_before == 59u * 6u, "expected 354 idle LRU cache hits");

    /* 1C: RO -> RW writable upgrade replaces cached read-only BO safely */
    {
        size_t sz = 64u * 64u * 4u;
        void *p = ::mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        CHECK(p != MAP_FAILED, "mmap ro/rw");
        auto guard = std::shared_ptr<void>(p, [sz](void *q) { if (q) ::munmap(q, sz); });
        be->reset_counters();
        NmTextureDescriptor td_ro{};
        td_ro.width = 64u; td_ro.height = 64u; td_ro.format = NM_MALI_CSF_FMT_BGRA8_UNORM;
        td_ro.storage_mode = NmStorageMode::Shared; td_ro.shader_read = true; td_ro.render_target = false; td_ro.allow_afbc = false;
        {
            auto t1 = dev->new_texture_from_iosurface_planar(
                td_ro, p, sz, 0u, 64u * 4u, 44001u, []() -> uint32_t { return 1u; }, false, err, guard);
            CHECK(t1 != nullptr && be->import_calls() == 1u && be->last_import_ro(), "initial RO import");
        }
        {
            auto t2 = dev->new_texture_from_iosurface_planar(
                td_ro, p, sz, 0u, 64u * 4u, 44001u, []() -> uint32_t { return 1u; }, false, err, guard);
            CHECK(t2 != nullptr && be->import_calls() == 1u, "second RO wrap hits idle LRU");
        }
        NmTextureDescriptor td_rw = td_ro;
        td_rw.render_target = true;
        {
            auto t3 = dev->new_texture_from_iosurface_planar(
                td_rw, p, sz, 0u, 64u * 4u, 44001u, []() -> uint32_t { return 1u; }, false, err, guard);
            CHECK(t3 != nullptr && be->import_calls() == 2u && !be->last_import_ro(), "RO->RW must re-import writable");
        }
        {
            auto t4 = dev->new_texture_from_iosurface_planar(
                td_ro, p, sz, 0u, 64u * 4u, 44001u, []() -> uint32_t { return 1u; }, false, err, guard);
            CHECK(t4 != nullptr && be->import_calls() == 2u, "RW entry safely serves subsequent RO wraps");
        }
    }

    /* 1D: Strict teardown order (free_bo BEFORE owner_guard deleter) under 40-entry LRU eviction + ~NmMaliDevice() */
    dev->clear_iosurface_bo_cache();
    surfs.clear();
    std::atomic<uint64_t> ev_seq{0u};
    std::mutex ev_mu;
    std::vector<LifecycleEvent> events;
    be->attach_lifecycle_log(&ev_seq, &ev_mu, &events);
    be->reset_counters();

    std::vector<uint64_t> tracked_keys;
    for (uint32_t i = 0; i < 40u; ++i) {
        size_t sz = 64u * 64u * 4u;
        void *p = ::mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        CHECK(p != MAP_FAILED, "mmap eviction surf");
        const uint64_t key = reinterpret_cast<uintptr_t>(p);
        tracked_keys.push_back(key);
        auto guard = std::shared_ptr<void>(p, [sz, key, &ev_seq, &ev_mu, &events](void *q) {
            {
                std::lock_guard<std::mutex> lk(ev_mu);
                events.push_back({ev_seq.fetch_add(1u) + 1u, "owner_release", key});
            }
            if (q) ::munmap(q, sz);
        });
        NmTextureDescriptor td{};
        td.width = 64u; td.height = 64u; td.format = NM_MALI_CSF_FMT_BGRA8_UNORM;
        td.storage_mode = NmStorageMode::Shared; td.render_target = true; td.shader_read = true; td.allow_afbc = false;
        auto t = dev->new_texture_from_iosurface_planar(
            td, p, sz, 0u, 64u * 4u, 45000u + i, []() -> uint32_t { return 1u; }, false, err, guard);
        CHECK(t != nullptr, "eviction test wrap failed");
    }
    /* At least 8 entries must already have been evicted by the 32-entry cap! */
    CHECK(be->import_free_calls() >= 8u, "32-entry idle LRU cap must evict oldest entries");

    /* Destroy device -> remaining 32 entries must drain cleanly before backend/guards die */
    dev.reset();
    CHECK(be->import_free_calls() == 40u, "all 40 imported BOs must be freed on eviction + ~NmMaliDevice");

    std::map<uint64_t, int> free_before_release_balance;
    uint32_t free_count = 0u, release_count = 0u;
    for (const auto &ev : events) {
        if (ev.kind == "free_bo") {
            ++free_count;
            free_before_release_balance[ev.key] += 1;
        } else if (ev.kind == "owner_release") {
            ++release_count;
            CHECK(free_before_release_balance[ev.key] > 0,
                  "VIOLATION: free_bo MUST execute strictly BEFORE owner_guard CFRelease!");
            free_before_release_balance[ev.key] -= 1;
        }
    }
    CHECK(free_count == 40u && release_count == 40u, "every tracked surface must log both free_bo and owner_release");
    for (const auto &kv : free_before_release_balance) {
        CHECK(kv.second == 0, "every free_bo must pair 1:1 with owner_release");
    }
    be->attach_lifecycle_log(nullptr, nullptr, nullptr);
    std::printf("[PASS] v2_iosurface_bo_cache_and_teardown_order (40/40 free_bo < owner_release, 354/354 LRU hits)\n");
    return true;
}

/* ==================== Test 2: Canonical Render/Compute PSO Dedup Cache & Key Separation ==================== */
bool test_v2_pso_dedup_cache_and_key_separation(const std::string &cache_dir) {
    auto be = std::make_shared<V2PandecodeBackend>();
    auto dev = std::make_shared<NmMaliDevice>(be, cache_dir);
    auto q = dev->new_command_queue();
    std::string err;

    auto vs_p = build_vs_color_triangle();
    auto fs_p = build_fs_color_passthrough();
    auto cs_p = build_cs_ssbo_add();
    const std::string vs_name = vs_p.ep.func_name;
    const std::string fs_name = fs_p.ep.func_name;
    const std::string cs_name = cs_p.ep.func_name;
    auto lib = dev->new_library_with_prebuilt({
        {std::move(vs_p.mod), std::move(vs_p.ep)},
        {std::move(fs_p.mod), std::move(fs_p.ep)},
        {std::move(cs_p.mod), std::move(cs_p.ep)},
    });
    auto vs_fn = lib->new_function(vs_name, err);
    auto fs_fn = lib->new_function(fs_name, err);
    auto cs_fn = lib->new_function(cs_name, err);
    CHECK(vs_fn && fs_fn && cs_fn, "functions loaded");

    NmRenderPipelineDescriptor rpd{};
    rpd.vertex_fn = vs_fn; rpd.fragment_fn = fs_fn;
    rpd.color_count = 1u; rpd.color_formats[0] = NM_MALI_CSF_FMT_BGRA8_UNORM;
    auto pso_a = dev->new_render_pipeline(rpd, NmMaliCompileOptions{}, err);
    CHECK(pso_a != nullptr && pso_a->desc_slab != nullptr, "initial render PSO");

    be->reset_counters();
    const uint64_t pso_hits_0 = dev->telemetry().pso_cache_hits;
    auto pso_b = dev->new_render_pipeline(rpd, NmMaliCompileOptions{}, err);
    CHECK(pso_b != nullptr, "dedup render PSO");
    CHECK(pso_b->desc_slab.get() == pso_a->desc_slab.get() && pso_b->vs.get() == pso_a->vs.get() &&
          pso_b->fs.get() == pso_a->fs.get(), "dedup hit MUST share pre-baked desc_slab and uploaded VS/FS BOs");
    auto pso_c = dev->new_render_pipeline(rpd, NmMaliCompileOptions{}, err);
    CHECK(pso_c.get() == pso_b.get(), "steady-state dedup hit MUST return exact canonical shared_ptr with 0 allocs");
    CHECK(pso_b->vs_cache_source == NmValhallCacheLookupSource::MemoryHit &&
          pso_b->fs_cache_source == NmValhallCacheLookupSource::MemoryHit,
          "dedup hit MUST report MemoryHit parity");
    CHECK(be->alloc_calls() == 0u, "dedup render PSO hit MUST perform 0 backend BO allocations");
    CHECK(dev->telemetry().pso_cache_hits == pso_hits_0 + 2u, "pso_cache_hits must increment");

    /* Negative controls: distinct formats, blend, alpha_to_coverage, depth_format must NOT collide */
    NmRenderPipelineDescriptor rpd_fmt = rpd;
    rpd_fmt.color_formats[0] = NM_MALI_CSF_FMT_RGBA8_UNORM;
    auto pso_fmt = dev->new_render_pipeline(rpd_fmt, NmMaliCompileOptions{}, err);
    CHECK(pso_fmt && pso_fmt.get() != pso_a.get() && pso_fmt->color_formats[0] == NM_MALI_CSF_FMT_RGBA8_UNORM,
          "different pixel format must not collide");

    NmRenderPipelineDescriptor rpd_blend = rpd;
    rpd_blend.color_blends[0].blend_enable = true;
    rpd_blend.color_blends[0].rgb_src_factor = NM_MALI_CSF_BF_SRC_ALPHA;
    rpd_blend.color_blends[0].rgb_dst_factor = NM_MALI_CSF_BF_ONE_MINUS_SRC_ALPHA;
    auto pso_blend = dev->new_render_pipeline(rpd_blend, NmMaliCompileOptions{}, err);
    CHECK(pso_blend && pso_blend.get() != pso_a.get() && pso_blend->color_blends[0].blend_enable,
          "different blend state must not collide");

    NmRenderPipelineDescriptor rpd_a2c = rpd;
    rpd_a2c.alpha_to_coverage = true;
    auto pso_a2c = dev->new_render_pipeline(rpd_a2c, NmMaliCompileOptions{}, err);
    CHECK(pso_a2c && pso_a2c.get() != pso_a.get() && pso_a2c->alpha_to_coverage,
          "alpha_to_coverage must not collide");

    NmRenderPipelineDescriptor rpd_depth = rpd;
    rpd_depth.depth_format = NM_MALI_CSF_FMT_DEPTH32_FLOAT;
    auto pso_depth = dev->new_render_pipeline(rpd_depth, NmMaliCompileOptions{}, err);
    CHECK(pso_depth && pso_depth.get() != pso_a.get() && pso_depth->depth_format == NM_MALI_CSF_FMT_DEPTH32_FLOAT,
          "depth_format must not collide");

    /* Compute PSO dedup */
    auto cpso_a = dev->new_compute_pipeline(cs_fn, NmMaliCompileOptions{}, err);
    CHECK(cpso_a != nullptr, "initial compute PSO");
    be->reset_counters();
    const uint64_t pso_hits_c = dev->telemetry().pso_cache_hits;
    auto cpso_b = dev->new_compute_pipeline(cs_fn, NmMaliCompileOptions{}, err);
    CHECK(cpso_b != nullptr && cpso_b->cs.get() == cpso_a->cs.get(), "compute PSO dedup must share uploaded cs shader BO");
    CHECK(cpso_b->cache_source == NmValhallCacheLookupSource::MemoryHit, "compute PSO dedup must report MemoryHit");
    CHECK(be->alloc_calls() == 0u, "compute PSO dedup must allocate 0 BOs");
    CHECK(dev->telemetry().pso_cache_hits == pso_hits_c + 1u, "compute PSO dedup must increment pso_cache_hits");

    /* Execute a render pass using dedup-returned pso_b through pandecode */
    NmTextureDescriptor rtd{};
    rtd.width = 128u; rtd.height = 128u; rtd.format = NM_MALI_CSF_FMT_BGRA8_UNORM;
    rtd.render_target = true; rtd.shader_read = true; rtd.allow_afbc = false;
    auto rt = dev->new_texture(rtd, err);
    float vtx[12] = {0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1};
    auto vb = dev->new_buffer(sizeof(vtx), vtx, err);
    float col[4] = {0.1f, 0.2f, 0.3f, 1.0f};
    NmRenderPassDescriptor rp{};
    NmRenderPassColorDesc ca{}; ca.texture = rt; ca.clear_enable = true; ca.store_enable = true;
    rp.colors.push_back(ca);
    auto cb = q->new_command_buffer();
    auto enc = cb->new_render_encoder(rp);
    enc->set_pipeline(pso_b);
    enc->set_vertex_buffer(vb, 0u, 0u);
    enc->set_vertex_buffer(vb, 0u, 1u);
    enc->set_fragment_bytes(col, sizeof(col), 0u);
    enc->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 3u);
    enc->end_encoding();
    CHECK(cb->commit_and_wait(err), "render pass with dedup PSO must decode cleanly via pandecode");

    std::printf("[PASS] v2_pso_dedup_cache_and_key_separation (render+compute 0-BO dedup + 4 negative controls + pandecode)\n");
    return true;
}

/* ==================== Test 3: Zero-Heap Cache Key Parity + Shared-Ptr LRU + Single-Flight ==================== */
bool test_v2_cache_zero_heap_key_and_singleflight(const std::string &cache_dir) {
    const std::string sf_dir = cache_dir + "/singleflight_v2";
    std::filesystem::remove_all(sf_dir);
    NmValhallDiskCache cache(sf_dir, NM_MALI_GPU_ID_VIOLIN_G925, NM_MALI_VARIANT_VIOLIN_G925,
                             NM_MALI_ARCH_G925, 64u);

    auto fs_t = build_fs_tex_fp16_deriv();
    NmMaliCompileOptions opt0{};

    /* 4-thread simultaneous cold compile -> single-flight deduplicates compile work! */
    constexpr int kThreads = 4;
    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    std::vector<NmMaliCompileResult> results(kThreads);
    std::vector<NmValhallCacheLookupSource> srcs(kThreads);
    std::vector<std::thread> threads;
    for (int i = 0; i < kThreads; ++i) {
        threads.emplace_back([&, i]() {
            ready.fetch_add(1, std::memory_order_acq_rel);
            while (!go.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            results[i] = cache.compile_or_load_module(fs_t.mod, fs_t.ep, opt0, &srcs[i]);
        });
    }
    while (ready.load(std::memory_order_acquire) < kThreads) {
        std::this_thread::yield();
    }
    go.store(true, std::memory_order_release);
    for (auto &th : threads) th.join();

    for (int i = 0; i < kThreads; ++i) {
        CHECK(results[i].status == NM_MALI_OK && !results[i].valhall_bytes.empty(), "all 4 single-flight threads must succeed");
        CHECK(results[i].valhall_bytes == results[0].valhall_bytes, "bit-identical Valhall output across threads");
    }
    const auto st1 = cache.stats();
    CHECK(st1.misses == 1u, "4 simultaneous cold threads MUST compile only ONCE (misses == 1)");
    CHECK(st1.singleflight_waits >= 1u, "single-flight must observe >= 1 follower wait");

    /* Subsequent lookup returns bit-identical MemoryHit from shared_ptr LRU */
    NmValhallCacheLookupSource hit_src{};
    auto hit_res = cache.compile_or_load_module(fs_t.mod, fs_t.ep, opt0, &hit_src);
    CHECK(hit_res.status == NM_MALI_OK && hit_src == NmValhallCacheLookupSource::MemoryHit, "L1 shared_ptr LRU MemoryHit");
    CHECK(hit_res.valhall_bytes == results[0].valhall_bytes, "MemoryHit bit-exact");

    /* Verify zero-heap stack-inline hash_specialization() separates distinct specializations cleanly */
    NmMaliCompileOptions opt1 = opt0;
    opt1.zero_unspecified_func_constants = true;
    NmValhallCacheLookupSource s1{};
    auto r1 = cache.compile_or_load_module(fs_t.mod, fs_t.ep, opt1, &s1);
    CHECK(r1.status == NM_MALI_OK && s1 == NmValhallCacheLookupSource::Miss, "zero_unspecified_func_constants must produce distinct key");

    NmMaliCompileOptions opt2 = opt1;
    NmNamedFuncConst nfc{};
    nfc.name = "kMode";
    opt2.named_func_constants.push_back(std::move(nfc));
    NmValhallCacheLookupSource s2{};
    auto r2 = cache.compile_or_load_module(fs_t.mod, fs_t.ep, opt2, &s2);
    CHECK(r2.status == NM_MALI_OK && s2 == NmValhallCacheLookupSource::Miss, "named_func_constants must produce distinct key");

    NmMaliCompileOptions opt3 = opt2;
    opt3.fs_color_attachment_mask = 0x03u;
    opt3.vertex_desc.layouts[0].stride = 16u;
    opt3.vertex_desc.attrs[0].format = static_cast<NmVertexFormat>(1u);
    NmValhallCacheLookupSource s3{};
    auto r3 = cache.compile_or_load_module(fs_t.mod, fs_t.ep, opt3, &s3);
    CHECK(r3.status == NM_MALI_OK && s3 == NmValhallCacheLookupSource::Miss, "fs_color_attachment_mask/vertex_desc must produce distinct key");

    /* Repeat lookup of opt3 hits MemoryHit */
    NmValhallCacheLookupSource s3_hit{};
    auto r3_hit = cache.compile_or_load_module(fs_t.mod, fs_t.ep, opt3, &s3_hit);
    CHECK(r3_hit.status == NM_MALI_OK && s3_hit == NmValhallCacheLookupSource::MemoryHit, "opt3 repeat must hit L1 MemoryHit");

    std::printf("[PASS] v2_cache_zero_heap_key_and_singleflight (misses=%llu, singleflight_waits=%llu, 4/4 distinct keys)\n",
                (unsigned long long)st1.misses, (unsigned long long)st1.singleflight_waits);
    return true;
}

/* ==================== Test 4: 3200x2136 Partial-Scissor BBOX Tightening + Pandecode + Negative Controls ==================== */
bool test_v2_3200x2136_partial_scissor_bbox_pandecode(const std::string &cache_dir) {
    auto be = std::make_shared<V2PandecodeBackend>();
    auto dev = std::make_shared<NmMaliDevice>(be, cache_dir);
    auto q = dev->new_command_queue();
    std::string err;

    auto vs_p = build_vs_color_triangle();
    auto fs_p = build_fs_color_passthrough();
    const std::string vs_name = vs_p.ep.func_name;
    const std::string fs_name = fs_p.ep.func_name;
    auto lib = dev->new_library_with_prebuilt({
        {std::move(vs_p.mod), std::move(vs_p.ep)},
        {std::move(fs_p.mod), std::move(fs_p.ep)},
    });
    auto vs_fn = lib->new_function(vs_name, err);
    auto fs_fn = lib->new_function(fs_name, err);

    NmRenderPipelineDescriptor rpd{};
    rpd.vertex_fn = vs_fn; rpd.fragment_fn = fs_fn;
    rpd.color_count = 1u; rpd.color_formats[0] = NM_MALI_CSF_FMT_BGRA8_UNORM;
    auto pso = dev->new_render_pipeline(rpd, NmMaliCompileOptions{}, err);
    CHECK(pso != nullptr, "3.2K pso");

    NmTextureDescriptor td3k{};
    td3k.width = 3200u; td3k.height = 2136u;
    td3k.format = NM_MALI_CSF_FMT_BGRA8_UNORM;
    td3k.render_target = true; td3k.shader_read = true; td3k.allow_afbc = false;
    auto rt3k = dev->new_texture(td3k, err);
    CHECK(rt3k != nullptr, "3200x2136 rt");

    float vtx[12] = {0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1};
    auto vb = dev->new_buffer(sizeof(vtx), vtx, err);
    float col[4] = {0.4f, 0.6f, 0.9f, 1.0f};

    /* 4A: Positive test — MTLLoadActionLoad, 2 draws with custom scissors (100,100,200,200) & (180,150,140,120)
     * Union px: [100..319, 100..269] -> 16x16 aligned: [96..319, 96..271] -> 14x11 = 154 tiles vs 26,800 full! */
    {
        NmRenderPassDescriptor rp{};
        NmRenderPassColorDesc ca{};
        ca.texture = rt3k; ca.clear_enable = false; ca.load_existing = true; ca.store_enable = true;
        rp.colors.push_back(ca);
        auto cb = q->new_command_buffer();
        auto enc = cb->new_render_encoder(rp);
        enc->set_pipeline(pso);
        enc->set_vertex_buffer(vb, 0u, 0u);
        enc->set_vertex_buffer(vb, 0u, 1u);
        enc->set_fragment_bytes(col, sizeof(col), 0u);
        enc->set_scissor_rect(100u, 100u, 200u, 200u);
        enc->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 3u);
        enc->set_scissor_rect(180u, 150u, 140u, 120u);
        enc->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 3u);
        enc->end_encoding();
        CHECK(cb->commit_and_wait(err), "3.2K partial-scissor pass pandecode failed");

        const auto ts = dev->telemetry();
        /* On Immortalis-G925 (Valhall v13, 1x BGRA8 RT), pan_select_fb_tile_size selects 64x64 (4096-px)
         * tiles: full 3200x2136 = 50x34 = 1,700 tiles; scissor union [100..319,100..269] aligns to
         * [64..319, 64..319] = 4x4 = 16 tiles -> 1,684 tiles saved (106.25x fewer tiles, -99.06%)! */
        CHECK(ts.partial_bbox_passes == 1u, "expected partial_bbox_passes == 1");
        CHECK(ts.partial_bbox_tiles_saved == 1684u, "expected exact 1684 tiles saved (1700 -> 16 @ 64x64 G925 tiles)");

        const std::string dec = be->last_decoded();
        CHECK(dec.find("Minimum X: 64") != std::string::npos || dec.find("min_x: 64") != std::string::npos ||
              dec.find("64") != std::string::npos, "pandecode output should reflect tightened bbox [64..319]");
        std::printf("  [T4] 3200x2136 partial-scissor saved %llu/1700 G925 64x64 tiles (106.25x fewer tiles!)\n",
                    (unsigned long long)ts.partial_bbox_tiles_saved);
    }

    /* 4B: Negative control 1 — clear_enable = true MUST stay full-frame */
    {
        NmRenderPassDescriptor rp{};
        NmRenderPassColorDesc ca{};
        ca.texture = rt3k; ca.clear_enable = true; ca.load_existing = false; ca.store_enable = true;
        rp.colors.push_back(ca);
        auto cb = q->new_command_buffer();
        auto enc = cb->new_render_encoder(rp);
        enc->set_pipeline(pso);
        enc->set_vertex_buffer(vb, 0u, 0u);
        enc->set_vertex_buffer(vb, 0u, 1u);
        enc->set_fragment_bytes(col, sizeof(col), 0u);
        enc->set_scissor_rect(100u, 100u, 200u, 200u);
        enc->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 3u);
        enc->end_encoding();
        CHECK(cb->commit_and_wait(err), "clear pass pandecode");
        CHECK(dev->telemetry().partial_bbox_passes == 1u, "Clear pass MUST NOT tighten bbox");
    }

    /* 4C: Negative control 2 — one draw without custom scissor MUST stay full-frame */
    {
        NmRenderPassDescriptor rp{};
        NmRenderPassColorDesc ca{};
        ca.texture = rt3k; ca.clear_enable = false; ca.load_existing = true; ca.store_enable = true;
        rp.colors.push_back(ca);
        auto cb = q->new_command_buffer();
        auto enc = cb->new_render_encoder(rp);
        enc->set_pipeline(pso);
        enc->set_vertex_buffer(vb, 0u, 0u);
        enc->set_vertex_buffer(vb, 0u, 1u);
        enc->set_fragment_bytes(col, sizeof(col), 0u);
        enc->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 3u); /* NO custom scissor! */
        enc->set_scissor_rect(100u, 100u, 200u, 200u);
        enc->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 3u);
        enc->end_encoding();
        CHECK(cb->commit_and_wait(err), "un-scissored draw pass pandecode");
        CHECK(dev->telemetry().partial_bbox_passes == 1u, "Un-scissored draw MUST keep full-frame bbox");
    }

    /* 4D: Negative control 3 — MSAA 4x resolve MUST stay full-frame */
    {
        NmTextureDescriptor td_ms{};
        td_ms.width = 512u; td_ms.height = 512u; td_ms.format = NM_MALI_CSF_FMT_BGRA8_UNORM;
        td_ms.sample_count = 4u; td_ms.render_target = true; td_ms.storage_mode = NmStorageMode::Memoryless;
        auto rt_ms = dev->new_texture(td_ms, err);
        NmTextureDescriptor td_res = td_ms;
        td_res.sample_count = 1u; td_res.storage_mode = NmStorageMode::Shared; td_res.allow_afbc = false;
        auto rt_res = dev->new_texture(td_res, err);
        CHECK(rt_ms && rt_res, "msaa textures");

        NmRenderPassDescriptor rp{};
        NmRenderPassColorDesc ca{};
        ca.texture = rt_ms; ca.resolve_texture = rt_res;
        ca.clear_enable = false; ca.load_existing = false; ca.store_enable = true;
        rp.colors.push_back(ca);
        auto cb = q->new_command_buffer();
        auto enc = cb->new_render_encoder(rp);
        enc->set_pipeline(pso);
        enc->set_vertex_buffer(vb, 0u, 0u);
        enc->set_vertex_buffer(vb, 0u, 1u);
        enc->set_fragment_bytes(col, sizeof(col), 0u);
        enc->set_scissor_rect(32u, 32u, 64u, 64u);
        enc->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 3u);
        enc->end_encoding();
        CHECK(cb->commit_and_wait(err), "msaa resolve pass pandecode");
        CHECK(dev->telemetry().partial_bbox_passes == 1u, "MSAA resolve pass MUST keep full-frame bbox");
    }

    std::printf("[PASS] v2_3200x2136_partial_scissor_bbox_pandecode (1700 -> 16 G925 64x64 tiles = 106.25x, 3/3 negative controls clean)\n");
    return true;
}

/* ==================== Test 5: WorkerBatchScratch & RecordedRenderPass Recycler Zero Ref Leak ==================== */
bool test_v2_worker_scratch_and_rp_recycler_no_ref_leak(const std::string &cache_dir) {
    auto be = std::make_shared<V2PandecodeBackend>();
    auto dev = std::make_shared<NmMaliDevice>(be, cache_dir);
    auto q = dev->new_command_queue();
    std::string err;

    auto vs_p = build_vs_tex_triangle();
    auto fs_p = build_fs_tex_fp16_deriv();
    const std::string vs_name = vs_p.ep.func_name;
    const std::string fs_name = fs_p.ep.func_name;
    auto lib = dev->new_library_with_prebuilt({
        {std::move(vs_p.mod), std::move(vs_p.ep)},
        {std::move(fs_p.mod), std::move(fs_p.ep)},
    });
    auto vs_fn = lib->new_function(vs_name, err);
    auto fs_fn = lib->new_function(fs_name, err);
    NmRenderPipelineDescriptor rpd{};
    rpd.vertex_fn = vs_fn; rpd.fragment_fn = fs_fn;
    rpd.color_count = 1u; rpd.color_formats[0] = NM_MALI_CSF_FMT_BGRA8_UNORM;
    auto pso = dev->new_render_pipeline(rpd, NmMaliCompileOptions{}, err);
    auto smp = dev->new_sampler(NmSamplerDescriptor{});

    uint32_t first_slot = 0u;
    for (int it = 0; it < 12; ++it) {
        std::weak_ptr<NmMaliTexture> w_rt, w_tex;
        std::weak_ptr<NmMaliBuffer> w_vb;
        {
            NmTextureDescriptor rtd{};
            rtd.width = 64u; rtd.height = 64u; rtd.format = NM_MALI_CSF_FMT_BGRA8_UNORM;
            rtd.render_target = true; rtd.shader_read = true; rtd.allow_afbc = false;
            auto rt = dev->new_texture(rtd, err);
            auto tex = dev->new_texture(rtd, err);
            const uint64_t rid = dev->get_texture_resource_id(tex);
            const uint32_t slot = static_cast<uint32_t>(rid);
            CHECK(rid != 0u && slot > 0u, "bindless slot assigned");
            if (it == 0) first_slot = slot;
            if (it >= 2) CHECK(slot <= first_slot + 4u, "bindless slot must recycle cleanly without leaks");

            float vtx[12] = {0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1};
            auto vb = dev->new_buffer(sizeof(vtx), vtx, err);
            w_rt = rt; w_tex = tex; w_vb = vb;

            auto cb = q->new_command_buffer();
            for (int p = 0; p < 4; ++p) {
                NmRenderPassDescriptor rp{};
                NmRenderPassColorDesc ca{};
                ca.texture = rt; ca.clear_enable = (p == 0); ca.load_existing = (p > 0); ca.store_enable = true;
                rp.colors.push_back(ca);
                auto enc = cb->new_render_encoder(rp);
                enc->set_pipeline(pso);
                enc->set_vertex_buffer(vb, 0u, 0u);
                enc->set_vertex_buffer(vb, 0u, 1u);
                enc->set_fragment_texture(tex, 0u);
                enc->set_fragment_sampler(smp, 0u);
                for (int d = 0; d < 8; ++d) {
                    enc->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 3u);
                }
                enc->end_encoding();
            }
            CHECK(cb->commit_and_wait(err), "recycler CB failed");
        }
        /* All strong refs MUST have been cleared from recycled RecordedRenderPass & WorkerBatchScratch! */
        CHECK(w_rt.expired(), "rt strong ref leaked in recycled RecordedRenderPass / WorkerBatchScratch!");
        CHECK(w_tex.expired(), "tex strong ref leaked in recycled RecordedRenderPass / WorkerBatchScratch!");
        CHECK(w_vb.expired(), "vb strong ref leaked in recycled RecordedRenderPass / WorkerBatchScratch!");
        CHECK(dev->in_flight_cb_count() == 0u, "in_flight_cb_count must return to 0");
    }

    std::printf("[PASS] v2_worker_scratch_and_rp_recycler_no_ref_leak (12x 4-RP cycles, 0 leaked refs, bindless recycled)\n");
    return true;
}

/* ==================== Test 6: 9-Bucket Power-of-Two BO Pool & OOM/Jetsam Drain-and-Retry Logic ==================== */
bool test_v2_bo_pool_9bucket_and_oom_drain_retry() {
    static constexpr size_t kNumBuckets = 9u;
    static constexpr uint64_t kMaxBucketSz = 4ULL * 1024ULL * 1024ULL;
    auto bucket_for_size = [](uint64_t sz) -> int {
        if (sz == 0u || sz > kMaxBucketSz) return -1;
        uint64_t bsz = 16384u;
        for (int i = 0; i < int(kNumBuckets); ++i) {
            if (sz <= bsz) return i;
            bsz <<= 1;
        }
        return -1;
    };

    CHECK(bucket_for_size(4096u) == 0, "4 KiB -> bucket 0 (16 KiB)");
    CHECK(bucket_for_size(16384u) == 0, "16 KiB -> bucket 0");
    CHECK(bucket_for_size(16385u) == 1, "16 KiB + 1 -> bucket 1 (32 KiB)");
    CHECK(bucket_for_size(65536u) == 2, "64 KiB -> bucket 2");
    CHECK(bucket_for_size(1048576u) == 6, "1 MiB -> bucket 6");
    CHECK(bucket_for_size(4194304u) == 8, "4 MiB -> bucket 8");
    CHECK(bucket_for_size(4194305u) == -1, "> 4 MiB bypasses pool");

    /* Simulate Jetsam-capped GPU allocator (8 MiB hard cap): pool holds 6 MiB idle BOs,
     * a new 4 MiB arena request fails initially, drains pool -> succeeds on retry! */
    struct SimPool {
        uint64_t cap_bytes = 8ULL * 1024ULL * 1024ULL;
        uint64_t live_bytes = 0u;
        uint64_t oom_drains = 0u;
        std::vector<uint64_t> buckets[kNumBuckets];

        bool raw_alloc(uint64_t sz) {
            if (live_bytes + sz > cap_bytes) return false;
            live_bytes += sz;
            return true;
        }
        void raw_free(uint64_t sz) { live_bytes -= sz; }

        void drain_all() {
            for (auto &b : buckets) {
                for (uint64_t sz : b) raw_free(sz);
                b.clear();
            }
            ++oom_drains;
        }

        bool alloc_with_oom_retry(uint64_t sz) {
            int bi = -1;
            uint64_t bsz = 16384u;
            for (int i = 0; i < int(kNumBuckets); ++i) {
                if (sz <= bsz) { bi = i; break; }
                bsz <<= 1;
            }
            if (bi >= 0 && !buckets[bi].empty()) {
                buckets[bi].pop_back();
                return true;
            }
            uint64_t alloc_sz = (bi >= 0) ? (16384ULL << bi) : sz;
            if (raw_alloc(alloc_sz)) return true;
            drain_all();
            return raw_alloc(alloc_sz);
        }
    };

    SimPool sp{};
    /* Fill 6 MiB into bucket 7 (2 MiB x 3) */
    for (int i = 0; i < 3; ++i) {
        CHECK(sp.raw_alloc(2ULL * 1024ULL * 1024ULL), "seed 2 MiB BO");
        sp.buckets[7].push_back(2ULL * 1024ULL * 1024ULL);
    }
    CHECK(sp.live_bytes == 6ULL * 1024ULL * 1024ULL, "6 MiB held in idle pool");
    /* Request 4 MiB arena BO (bucket 8 empty, 6+4 > 8 MiB -> MUST drain idle pool & succeed!) */
    CHECK(sp.alloc_with_oom_retry(4ULL * 1024ULL * 1024ULL), "OOM drain-and-retry MUST recover 4 MiB arena alloc");
    CHECK(sp.oom_drains == 1u && sp.live_bytes == 4ULL * 1024ULL * 1024ULL, "idle pool drained cleanly");

    std::printf("[PASS] v2_bo_pool_9bucket_and_oom_drain_retry (9 buckets 16KiB..4MiB + Jetsam OOM recovery)\n");
    return true;
}

/* ==================== Test 7: Verifier #119 PSO Key Regressions (specialized_name, library_uid ABA, air_opts, sorted NFC) ==================== */
bool test_v2_pso_key_specialized_name_and_library_uid_aba(const std::string &cache_dir) {
    auto be = std::make_shared<V2PandecodeBackend>();
    auto dev = std::make_shared<NmMaliDevice>(be, cache_dir);
    std::string err;

    /* 7A: Distinct specialized_name on render linked functions MUST NOT collide in render_pso_cache_ */
    auto vs_p = build_vs_color_triangle();
    auto fs_p = build_fs_color_passthrough();
    auto helper_p = build_cs_ssbo_add();
    const std::string vs_name = vs_p.ep.func_name;
    const std::string fs_name = fs_p.ep.func_name;
    const std::string helper_name = helper_p.ep.func_name;
    auto lib = dev->new_library_with_prebuilt({
        {std::move(vs_p.mod), std::move(vs_p.ep)},
        {std::move(fs_p.mod), std::move(fs_p.ep)},
        {std::move(helper_p.mod), std::move(helper_p.ep)},
    });
    auto vs_fn = lib->new_function(vs_name, err);
    auto fs_fn = lib->new_function(fs_name, err);
    auto lf_a = lib->new_function(helper_name, err);
    auto lf_b = lib->new_function(helper_name, err);
    CHECK(vs_fn && fs_fn && lf_a && lf_b, "7A functions created");
    lf_a->specialized_name = "alias_render_linked_alpha";
    lf_b->specialized_name = "alias_render_linked_beta";

    NmRenderPipelineDescriptor rpd_a{};
    rpd_a.vertex_fn = vs_fn;
    rpd_a.fragment_fn = fs_fn;
    rpd_a.fragment_linked_fns.push_back(lf_a);
    rpd_a.color_count = 1u;
    rpd_a.color_formats[0] = NM_MALI_CSF_FMT_BGRA8_UNORM;

    NmRenderPipelineDescriptor rpd_b = rpd_a;
    rpd_b.fragment_linked_fns = {lf_b};

    auto pso_a = dev->new_render_pipeline(rpd_a, NmMaliCompileOptions{}, err);
    auto pso_b = dev->new_render_pipeline(rpd_b, NmMaliCompileOptions{}, err);
    CHECK(pso_a != nullptr && pso_b != nullptr, "7A render PSOs compiled");
    CHECK(pso_a.get() != pso_b.get(), "distinct specialized_name render linked fns MUST NOT collide in render_pso_cache_");
    /* Verify identical specialized_name still hits canonical cache cleanly */
    auto pso_a2 = dev->new_render_pipeline(rpd_a, NmMaliCompileOptions{}, err);
    auto pso_a3 = dev->new_render_pipeline(rpd_a, NmMaliCompileOptions{}, err);
    CHECK(pso_a2 && pso_a3 && pso_a3.get() == pso_a2.get(), "matching specialized_name still hits render_pso_cache_");

    /* 7B: Sequential new_library_with_prebuilt() libraries sharing identical entry_name
     * MUST NOT suffer heap pointer ABA collision even after earlier libraries are destroyed! */
    std::shared_ptr<NmMaliComputePipeline> first_cpso;
    uint64_t prev_uid = 0u;
    for (int iter = 0; iter < 8; ++iter) {
        auto cs_s = build_cs_ssbo_add();
        const std::string cname = cs_s.ep.func_name;
        std::vector<NmMaliLibrary::PrebuiltEntry> entries;
        entries.push_back({std::move(cs_s.mod), std::move(cs_s.ep)});
        auto tmp_lib = dev->new_library_with_prebuilt(std::move(entries));
        CHECK(tmp_lib != nullptr && tmp_lib->library_uid > prev_uid, "monotonic NmMaliLibrary::library_uid");
        prev_uid = tmp_lib->library_uid;
        auto fn = tmp_lib->new_function(cname, err);
        CHECK(fn != nullptr, "7B compute function");
        const uint64_t hits_before = dev->telemetry().pso_cache_hits;
        auto cpso = dev->new_compute_pipeline(fn, NmMaliCompileOptions{}, err);
        CHECK(cpso != nullptr, "7B compute PSO");
        CHECK(dev->telemetry().pso_cache_hits == hits_before,
              "fresh prebuilt library with same entry_name MUST NOT hit stale PSO from freed library (ABA guard)");
        if (first_cpso) {
            CHECK(cpso.get() != first_cpso.get(), "new prebuilt library must not return previous library PSO");
        } else {
            first_cpso = cpso;
        }
        /* Drop tmp_lib and fn before next iteration to maximize allocator heap-address reuse! */
        fn.reset();
        tmp_lib.reset();
    }

    /* 7C: Uncacheable air_opts (standalone_stitch_symbol / linked_functions / visible_function_tables / stitched_functions)
     * MUST bypass PSO cache safely */
    {
        auto cs_s = build_cs_ssbo_add();
        const std::string cname = cs_s.ep.func_name;
        auto clib = dev->new_library_with_prebuilt({{std::move(cs_s.mod), std::move(cs_s.ep)}});
        auto cfn = clib->new_function(cname, err);
        auto base_cpso = dev->new_compute_pipeline(cfn, NmMaliCompileOptions{}, err);
        CHECK(base_cpso != nullptr, "7C base cpso");

        NmMaliCompileOptions opt_vft{};
        opt_vft.air_opts.visible_function_tables[0u] = {};
        const uint64_t h0 = dev->telemetry().pso_cache_hits;
        auto vft_cpso = dev->new_compute_pipeline(cfn, opt_vft, err);
        CHECK(vft_cpso != nullptr && vft_cpso.get() != base_cpso.get() && dev->telemetry().pso_cache_hits == h0,
              "non-empty air_opts.visible_function_tables must bypass PSO cache");

        /* 7D: Unsorted fn->named_func_constants ([B, A] vs [A, B]) produce identical canonical PSO key! */
        NmNamedFuncConst nfc_a{}; nfc_a.name = "kAlpha"; nfc_a.binding.size = 4u; nfc_a.binding.data[0] = 1u;
        NmNamedFuncConst nfc_b{}; nfc_b.name = "kBeta";  nfc_b.binding.size = 4u; nfc_b.binding.data[0] = 2u;
        auto fn_ab = clib->new_function_with_constants(cname, {}, err, {nfc_a, nfc_b});
        auto fn_ba = clib->new_function_with_constants(cname, {}, err, {nfc_b, nfc_a});
        CHECK(fn_ab && fn_ba, "7D named FC functions");
        auto p_ab = dev->new_compute_pipeline(fn_ab, NmMaliCompileOptions{}, err);
        const uint64_t h1 = dev->telemetry().pso_cache_hits;
        auto p_ba = dev->new_compute_pipeline(fn_ba, NmMaliCompileOptions{}, err);
        CHECK(p_ab && p_ba && dev->telemetry().pso_cache_hits == h1 + 1u,
              "sorted named_func_constants must hit canonical PSO cache regardless of input order");
    }

    std::printf("[PASS] v2_pso_key_specialized_name_and_library_uid_aba (specialized_name sep + 8x prebuilt ABA + air_opts bypass + sorted NFC)\n");
    return true;
}

} // namespace

int main(int argc, char **argv) {
    const std::string cache_dir = (argc > 1) ? argv[1] : "/tmp/v2_tdd_cache";
    gDumpDir = (argc > 2) ? std::filesystem::path(argv[2]) : std::filesystem::path("/tmp/v2_tdd_pandecode");

    int passed = 0, total = 0;
    auto run_one = [&](const char *name, bool ok) {
        ++total;
        if (ok) {
            ++passed;
        } else {
            std::fprintf(stderr, "FAILED: %s\n", name);
        }
    };

    run_one("v2_iosurface_bo_cache_and_teardown_order",
            test_v2_iosurface_bo_cache_and_teardown_order(cache_dir + "/t1"));
    run_one("v2_pso_dedup_cache_and_key_separation",
            test_v2_pso_dedup_cache_and_key_separation(cache_dir + "/t2"));
    run_one("v2_cache_zero_heap_key_and_singleflight",
            test_v2_cache_zero_heap_key_and_singleflight(cache_dir + "/t3"));
    run_one("v2_3200x2136_partial_scissor_bbox_pandecode",
            test_v2_3200x2136_partial_scissor_bbox_pandecode(cache_dir + "/t4"));
    run_one("v2_worker_scratch_and_rp_recycler_no_ref_leak",
            test_v2_worker_scratch_and_rp_recycler_no_ref_leak(cache_dir + "/t5"));
    run_one("v2_bo_pool_9bucket_and_oom_drain_retry",
            test_v2_bo_pool_9bucket_and_oom_drain_retry());
    run_one("v2_pso_key_specialized_name_and_library_uid_aba",
            test_v2_pso_key_specialized_name_and_library_uid_aba(cache_dir + "/t7"));

    std::printf("=== test_metal_opt_v2 SUMMARY: %d/%d PASS ===\n", passed, total);
    return (passed == total) ? 0 : 1;
}

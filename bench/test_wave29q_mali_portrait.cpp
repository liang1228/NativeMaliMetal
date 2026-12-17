// Wave 2.9q NativeMaliMetalV2 Portrait Rotation & IOSurface Bounds-Safety Host TDD Suite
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

#include "nm_mali_blit_kernels.hpp"
#include "nm_mali_csf.h"
#include "nm_mali_runtime.hpp"
#include "nm_mali_ycbcr.hpp"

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

/* RAII guard-paged allocation: maps exactly `usable_bytes` (aligned up to pages) followed
 * immediately by a PROT_NONE guard page, with `base` positioned so `base + usable_bytes` lands
 * RIGHT on the start of the PROT_NONE page (exact live backboardd 0x137213000 fault layout!). */
struct GuardedBuf {
    uint8_t *map_base = nullptr;
    size_t map_total = 0u;
    uint8_t *ptr = nullptr; /* exact start such that ptr + exact_size == guard_page */
    size_t exact_size = 0u;
    size_t page_sz = 4096u;

    explicit GuardedBuf(size_t bytes, bool page_align_start = true) {
        page_sz = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
        if (page_sz < 4096u) page_sz = 4096u;
        exact_size = bytes;
        const size_t data_pages = (bytes + page_sz - 1u) & ~(page_sz - 1u);
        map_total = data_pages + page_sz;
        void *p = ::mmap(nullptr, map_total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) return;
        map_base = static_cast<uint8_t *>(p);
        if (::mprotect(map_base + data_pages, page_sz, PROT_NONE) != 0) {
            ::munmap(map_base, map_total);
            map_base = nullptr;
            return;
        }
        /* When page_align_start is true and bytes is page-aligned, ptr == map_base and ptr + bytes == guard page!
         * When page_align_start is false, right-align ptr so even 1 byte past exact_size faults immediately! */
        ptr = page_align_start ? map_base : (map_base + data_pages - bytes);
    }

    ~GuardedBuf() {
        if (map_base) ::munmap(map_base, map_total);
    }

    GuardedBuf(const GuardedBuf &) = delete;
    GuardedBuf &operator=(const GuardedBuf &) = delete;
};

class PortraitMockBackend final : public INmMaliBackend {
public:
    explicit PortraitMockBackend(std::string pandecode_dir) : pandecode_dir_(std::move(pandecode_dir)) {
        nm_mali_csf_hw_props_violin_g925(&hw_);
        NmGpuAllocation heap_bo{};
        (void)alloc_bo(4096u, 4096u, false, heap_bo);
        tiler_heap_ctx_va_ = heap_bo.gpu_va;
        alloc_calls_ = 0u;
    }

    ~PortraitMockBackend() override {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto &kv : bos_) {
            if (!kv.second->host_imported && kv.second->mapped_ptr && kv.second->mapped_size > 0u) {
                ::munmap(kv.second->mapped_ptr, static_cast<size_t>(kv.second->mapped_size));
            }
        }
        bos_.clear();
    }

    const NmMaliCsfHwProps &hw_props() const override { return hw_; }

    bool alloc_bo(uint64_t size_bytes, uint64_t /*align_bytes*/, bool /*executable*/,
                  NmGpuAllocation &out) override {
        std::lock_guard<std::mutex> lk(mu_);
        if (max_total_bo_bytes_ > 0u && (live_bo_bytes_ + size_bytes > max_total_bo_bytes_)) {
            last_err_ = "mock OOM budget exceeded";
            return false;
        }
        uint64_t aligned_sz = (size_bytes + 4095u) & ~uint64_t(4095u);
        if (aligned_sz == 0u) aligned_sz = 4096u;
        void *p = ::mmap(nullptr, static_cast<size_t>(aligned_sz),
                         PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) {
            last_err_ = "mmap failed";
            return false;
        }
        auto rec = std::make_unique<BoRec>();
        rec->handle = next_handle_++;
        rec->gpu_va = next_va_;
        next_va_ += ((aligned_sz + 0xFFFFULL) & ~0xFFFFULL);
        rec->mapped_ptr = static_cast<uint8_t *>(p);
        rec->mapped_size = aligned_sz;
        rec->size = size_bytes;
        rec->host_imported = false;
        out = NmGpuAllocation{rec->handle, rec->gpu_va, rec->mapped_ptr, aligned_sz, false, false, false};
        live_bo_bytes_ += size_bytes;
        alloc_calls_++;
        bos_[rec->handle] = std::move(rec);
        return true;
    }

    bool alloc_bo_uninit(uint64_t size_bytes, uint64_t align_bytes, NmGpuAllocation &out) override {
        return alloc_bo(size_bytes, align_bytes, false, out);
    }
    bool alloc_bo_gpu_only(uint64_t size_bytes, uint64_t align_bytes, NmGpuAllocation &out) override {
        return alloc_bo(size_bytes, align_bytes, false, out);
    }

    bool import_host_bo(void *host_ptr, uint64_t size_bytes, bool /*read_only*/,
                        NmGpuAllocation &out) override {
        std::lock_guard<std::mutex> lk(mu_);
        if (force_import_fail_.load(std::memory_order_acquire)) {
            last_err_ = "forced import_host_bo fail";
            return false;
        }
        if (!host_ptr || size_bytes == 0u) return false;
        if (max_import_bytes_allowed_ > 0u && size_bytes > max_import_bytes_allowed_) {
            last_err_ = "import_host_bo exceeded real mapped size (unmapped trailing pages)";
            return false;
        }
        if (max_total_bo_bytes_ > 0u && (live_bo_bytes_ + size_bytes > max_total_bo_bytes_)) {
            last_err_ = "mock import OOM budget exceeded";
            return false;
        }
        /* Touch first and last byte of [host_ptr, host_ptr + size_bytes) to mimic kernel prepare()!
         * If import_bytes were ever inflated past a PROT_NONE guard page, this immediately faults! */
        volatile uint8_t b0 = static_cast<const uint8_t *>(host_ptr)[0];
        volatile uint8_t b1 = static_cast<const uint8_t *>(host_ptr)[size_bytes - 1u];
        (void)b0; (void)b1;

        auto rec = std::make_unique<BoRec>();
        rec->handle = next_handle_++;
        rec->gpu_va = next_va_;
        next_va_ += ((size_bytes + 4095u) & ~uint64_t(4095u)) + 4096u;
        rec->host_ptr = static_cast<uint8_t *>(host_ptr);
        rec->size = size_bytes;
        rec->host_imported = true;
        out = NmGpuAllocation{rec->handle, rec->gpu_va, rec->host_ptr, size_bytes, false, false, true};
        live_bo_bytes_ += size_bytes;
        import_calls_++;
        last_import_bytes_ = size_bytes;
        bos_[rec->handle] = std::move(rec);
        return true;
    }

    void free_bo(const NmGpuAllocation &alloc) override {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = bos_.find(alloc.handle);
        if (it != bos_.end()) {
            if (!it->second->host_imported && it->second->mapped_ptr && it->second->mapped_size > 0u) {
                ::munmap(it->second->mapped_ptr, static_cast<size_t>(it->second->mapped_size));
            }
            if (live_bo_bytes_ >= it->second->size) live_bo_bytes_ -= it->second->size;
            bos_.erase(it);
        }
    }

    bool sync_cpu_to_gpu(const NmGpuAllocation &, uint64_t, uint64_t) override { return true; }
    bool sync_gpu_to_cpu(const NmGpuAllocation &, uint64_t, uint64_t) override { return true; }
    bool backend_handles_iosurface_pre_sync() const override { return true; }

    bool sync_dirty_aliases(const uint64_t *aliases, uint32_t count) override {
        std::lock_guard<std::mutex> lk(mu_);
        for (uint32_t i = 0u; i < count; ++i) dirty_aliases_seen_.push_back(aliases[i]);
        return true;
    }
    bool sync_written_aliases(const uint64_t *aliases, uint32_t count) override {
        std::lock_guard<std::mutex> lk(mu_);
        for (uint32_t i = 0u; i < count; ++i) written_aliases_seen_.push_back(aliases[i]);
        return true;
    }

    uint64_t tiler_heap_ctx_va() const override { return tiler_heap_ctx_va_; }
    uint64_t tiler_first_chunk_va() const override { return 0x40200000ULL; }
    uint32_t tiler_chunk_size() const override { return hw_.tiler_chunk_size; }
    std::string last_alloc_error() const override { std::lock_guard<std::mutex> lk(mu_); return last_err_; }

    bool submit_compute(const NmMaliGpuArena &arena, const NmMaliCsfStreamOut &cs, std::string &) override {
        if (enable_pandecode_.load(std::memory_order_acquire) && cs.cs_gpu_va && cs.cs_bytes) {
            run_pandecode(arena, cs.cs_gpu_va, cs.cs_bytes);
        }
        return true;
    }
    bool submit_render(const NmMaliGpuArena &arena, const NmMaliCsfRenderPassOut &rp, std::string &) override {
        if (enable_pandecode_.load(std::memory_order_acquire) && rp.vt_cs_gpu_va && rp.vt_cs_bytes) {
            run_pandecode(arena, rp.vt_cs_gpu_va, rp.vt_cs_bytes);
        }
        return true;
    }
    bool submit_batch(const NmMaliGpuArena &arena, const NmMaliCsfBatchOut &batch, std::string &) override {
        if (enable_pandecode_.load(std::memory_order_acquire) && batch.cs_gpu_va && batch.cs_bytes) {
            run_pandecode(arena, batch.cs_gpu_va, batch.cs_bytes);
        }
        return true;
    }

    bool scanout_write_begin(uint64_t cmd_id, const uint64_t *aliases, uint32_t count) override {
        std::lock_guard<std::mutex> lk(mu_);
        scanout_begins_++;
        last_scanout_cmd_ = cmd_id;
        last_scanout_aliases_.assign(aliases, aliases + count);
        return true;
    }
    bool scanout_write_end(uint64_t /*cmd_id*/, bool completed) override {
        std::lock_guard<std::mutex> lk(mu_);
        if (completed) scanout_ends_ok_++;
        return true;
    }

    void set_budget(uint64_t max_bytes) { std::lock_guard<std::mutex> lk(mu_); max_total_bo_bytes_ = max_bytes; }
    void set_max_import_bytes(uint64_t b) { std::lock_guard<std::mutex> lk(mu_); max_import_bytes_allowed_ = b; }
    void set_force_import_fail(bool on) { force_import_fail_.store(on, std::memory_order_release); }
    void set_enable_pandecode(bool on) { enable_pandecode_.store(on, std::memory_order_release); }
    uint64_t import_calls() const { std::lock_guard<std::mutex> lk(mu_); return import_calls_; }
    uint64_t last_import_bytes() const { std::lock_guard<std::mutex> lk(mu_); return last_import_bytes_; }
    uint64_t live_bo_bytes() const { std::lock_guard<std::mutex> lk(mu_); return live_bo_bytes_; }
    uint64_t scanout_begins() const { std::lock_guard<std::mutex> lk(mu_); return scanout_begins_; }
    uint64_t scanout_ends_ok() const { std::lock_guard<std::mutex> lk(mu_); return scanout_ends_ok_; }
    std::vector<uint64_t> last_scanout_aliases() const { std::lock_guard<std::mutex> lk(mu_); return last_scanout_aliases_; }
    std::vector<uint64_t> take_dirty_aliases() {
        std::lock_guard<std::mutex> lk(mu_);
        auto v = std::move(dirty_aliases_seen_);
        dirty_aliases_seen_.clear();
        return v;
    }
    std::vector<uint64_t> take_written_aliases() {
        std::lock_guard<std::mutex> lk(mu_);
        auto v = std::move(written_aliases_seen_);
        written_aliases_seen_.clear();
        return v;
    }
    std::string last_pandecode() const { std::lock_guard<std::mutex> lk(mu_); return last_pandecode_; }

private:
    void run_pandecode(const NmMaliGpuArena &arena, uint64_t cs_va, uint32_t cs_bytes) {
        std::string dump_path = pandecode_dir_ + "/w29q_pandecode_" + std::to_string(dump_seq_++) + ".txt";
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
        if (arena.cpu_base && arena.capacity > 0u) {
            pandecode_inject_mmap(pctx, arena.gpu_va_base, arena.cpu_base, static_cast<size_t>(arena.capacity), nullptr);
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
    uint64_t next_va_ = 0x100000000ULL;
    uint64_t live_bo_bytes_ = 0u;
    uint64_t max_total_bo_bytes_ = 0u;
    uint64_t max_import_bytes_allowed_ = 0u;
    uint64_t alloc_calls_ = 0u;
    uint64_t import_calls_ = 0u;
    uint64_t last_import_bytes_ = 0u;
    uint64_t scanout_begins_ = 0u;
    uint64_t scanout_ends_ok_ = 0u;
    uint64_t last_scanout_cmd_ = 0u;
    std::vector<uint64_t> last_scanout_aliases_;
    std::vector<uint64_t> dirty_aliases_seen_;
    std::vector<uint64_t> written_aliases_seen_;
    std::string last_err_;
    std::string last_pandecode_;
    std::atomic<uint32_t> dump_seq_{0u};
    std::atomic<bool> force_import_fail_{false};
    std::atomic<bool> enable_pandecode_{false};
};

/* Exact CPU simulation of GPU Valhall kernel nm_rot_2d_u32 for bit-exact parity proof */
void simulate_nm_rot_2d_u32(const uint32_t *src,
                            size_t src_elems,
                            uint32_t *dst,
                            size_t dst_elems,
                            const nm::mali::blit_kernels::NmBlitRot2DParams &prm) {
    for (uint32_t dy = 0u; dy < prm.dst_h; ++dy) {
        for (uint32_t dx = 0u; dx < prm.dst_w; ++dx) {
            const uint32_t src_idx = prm.src_origin + dx * prm.src_step_x + dy * prm.src_step_y;
            if (src_idx < prm.src_max_elems && src_idx < src_elems) {
                const uint32_t dst_idx = dy * prm.dst_stride + dx;
                if (dst_idx < dst_elems) {
                    dst[dst_idx] = src[src_idx];
                }
            }
        }
    }
}

bool test_1_exact_backboardd_portrait_repro_and_gpu_batch(const std::string &cache_dir,
                                                          const std::string &pandecode_dir) {
    std::printf("[Test 1] Exact Live backboardd Portrait 2136x3200 on 3200x2136 Guard-Page Repro + GPU Batch...\n");
    constexpr uint32_t kPhysW = 3200u, kPhysH = 2136u, kBpp = 4u;
    constexpr uint32_t kPhysBpr = kPhysW * kBpp; /* 12800 */
    constexpr uint64_t kAllocSz = uint64_t(kPhysBpr) * kPhysH; /* 27,340,800 (0x1A13000) */
    static_assert(kAllocSz == 27340800ULL, "exact violin framebuffer allocSize");

    GuardedBuf fb(kAllocSz, /*page_align_start=*/true);
    EXPECT_TRUE(fb.ptr != nullptr, "mmap guarded 27,340,800 B framebuffer");

    auto be = std::make_shared<PortraitMockBackend>(pandecode_dir);
    be->set_max_import_bytes(kAllocSz);
    be->set_enable_pandecode(true);
    auto dev = std::make_shared<NmMaliDevice>(be, cache_dir);
    EXPECT_TRUE(dev != nullptr, "create NmMaliDevice");

    /* 1a. Exact crash trigger WITHOUT rotation (rot=0, 2136x3200 on 3200x2136):
     * OLD v3.2 inflated import_bytes to 40,960,000, fell into shadow fallback, and SIGSEGV'd at y=2136!
     * FIXED wave29q MUST cleanly reject with nullptr and touch ZERO bytes past kAllocSz! */
    std::string err;
    {
        NmTextureDescriptor bad_td{};
        bad_td.width = 2136u;
        bad_td.height = 3200u;
        bad_td.format = NM_MALI_CSF_FMT_BGRA8_UNORM;
        bad_td.render_target = true;
        bad_td.shader_read = true;
        bad_td.rotation = 0u;
        auto bad_tex = dev->new_texture_from_iosurface_planar(
            bad_td, fb.ptr, kAllocSz, 0u, kPhysBpr, 5001u,
            []() { return 1u; }, true, err, std::make_shared<int>(1), kPhysW, kPhysH);
        EXPECT_TRUE(bad_tex == nullptr, "unrotated 2136x3200 on 3200x2136 must reject cleanly without SIGSEGV");
        EXPECT_EQ(be->import_calls(), 0u, "rejected unrotated mismatch must never call import_host_bo");
    }

    /* 1b. Exact QuartzCore Portrait call (rot=3, 2136x3200 on 3200x2136, bpr=12800, alloc=27,340,800)! */
    std::atomic<uint32_t> seed{10u};
    NmTextureDescriptor port_td{};
    port_td.width = 2136u;
    port_td.height = 3200u;
    port_td.format = NM_MALI_CSF_FMT_BGRA8_UNORM;
    port_td.render_target = true;
    port_td.shader_read = true;
    port_td.rotation = 3u; /* QuartzCore setRotation:3 */
    auto ptex = dev->new_texture_from_iosurface_planar(
        port_td, fb.ptr, kAllocSz, 0u, kPhysBpr, 5002u,
        [&]() { return seed.load(std::memory_order_acquire); },
        true /* is_scanout */, err, std::make_shared<int>(2), kPhysW, kPhysH);
    EXPECT_TRUE(ptex != nullptr, ("Portrait rot=3 wrap failed: " + err).c_str());
    EXPECT_EQ(ptex->width(), 2136u, "portrait tex width == 2136");
    EXPECT_EQ(ptex->height(), 3200u, "portrait tex height == 3200");
    EXPECT_EQ(ptex->rotation(), 3u, "portrait tex rotation == 3");
    EXPECT_EQ(ptex->row_stride_bytes(), 8576u, "portrait shadow BO stride == align_up(8544, 64) == 8576");
    EXPECT_TRUE(ptex->has_gpu_rot_backing(), "portrait scanout must use GPU Valhall rot_phys_bo");
    EXPECT_TRUE(ptex->is_scanout(), "portrait scanout preserves DPU RCH9 is_scanout=true");
    EXPECT_EQ(ptex->host_alias_va(), reinterpret_cast<uint64_t>(fb.ptr), "host_alias_va == physical fb page_base");
    EXPECT_EQ(be->last_import_bytes(), kAllocSz, "import_host_bo size must equal exact 27,340,800 B (NEVER 40,960,000!)");

    /* 1c. Render Pass Frame 1 (MTLLoadActionClear): 0 rot_in + 1 rot_out in same CSF batch + scanout fence + pandecode! */
    auto q = dev->new_command_queue();
    {
        auto cb = q->new_command_buffer();
        NmRenderPassDescriptor rp{};
        rp.colors.push_back(NmRenderPassColorDesc{ptex, /*clear=*/true, {0.1f, 0.2f, 0.3f, 1.0f}, /*store=*/true, /*load=*/false});
        auto enc = cb->new_render_encoder(rp);
        enc->end_encoding();
        EXPECT_TRUE(cb->commit_and_wait(err), ("Portrait Frame 1 commit failed: " + err).c_str());
    }
    EXPECT_EQ(dev->rotated_gpu_blits(), 1u, "Clear pass emits 0 rot_in + 1 rot_out = 1 GPU rot blit");
    EXPECT_EQ(be->scanout_begins(), 1u, "scanout_write_begin called once for rotated scanout");
    EXPECT_EQ(be->scanout_ends_ok(), 1u, "scanout_write_end completed cleanly");
    {
        auto aliases = be->last_scanout_aliases();
        EXPECT_EQ(aliases.size(), 1u, "1 scanout alias");
        EXPECT_EQ(aliases[0], reinterpret_cast<uint64_t>(fb.ptr), "scanout alias matches physical fb");
        auto written = be->take_written_aliases();
        EXPECT_EQ(written.size(), 1u, "written_aliases invalidated CPU cache for physical fb");
        EXPECT_EQ(written[0], reinterpret_cast<uint64_t>(fb.ptr), "written alias matches physical fb");
    }
    {
        const std::string pdec = be->last_pandecode();
        EXPECT_TRUE(pdec.find("RUN_COMPUTE") != std::string::npos || pdec.find("Compute") != std::string::npos,
                    "libpandecode-arch-v13 must decode appended nm_rot_2d_u32 compute dispatch");
        EXPECT_TRUE(pdec.find("RUN_FRAGMENT") != std::string::npos || pdec.find("Framebuffer") != std::string::npos,
                    "libpandecode-arch-v13 must decode render pass in same unified batch");
    }

    /* Build real Valhall v13 VS+FS PSO so LoadActionLoad passes execute actual draws & pandecode! */
    auto vs_built = nm::mali::test_shaders::build_vs_color_triangle();
    auto fs_built = nm::mali::test_shaders::build_fs_color_passthrough();
    auto rlib = dev->new_library_with_prebuilt({
        {std::move(vs_built.mod), std::move(vs_built.ep)},
        {std::move(fs_built.mod), std::move(fs_built.ep)},
    });
    auto vs_fn = rlib->new_function("vs_color_tri", err);
    auto fs_fn = rlib->new_function("fs_color_pass", err);
    if (!vs_fn || !fs_fn) {
        auto fnames = rlib->function_names();
        EXPECT_TRUE(fnames.size() >= 2u, "prebuilt triangle library must expose 2 functions");
        vs_fn = rlib->new_function(fnames[0], err);
        fs_fn = rlib->new_function(fnames[1], err);
    }
    EXPECT_TRUE(vs_fn != nullptr && fs_fn != nullptr, "lookup triangle VS/FS");
    NmRenderPipelineDescriptor rpd{};
    rpd.vertex_fn = vs_fn;
    rpd.fragment_fn = fs_fn;
    rpd.color_count = 1u;
    rpd.color_formats[0] = NM_MALI_CSF_FMT_BGRA8_UNORM;
    rpd.color_blends[0].color_write_mask = 0xFu;
    rpd.color_blends[0].color_write_mask_explicit = true;
    auto tri_pso = dev->new_render_pipeline(rpd, nm::mali::NmMaliCompileOptions{}, err);
    EXPECT_TRUE(tri_pso != nullptr, ("compile triangle PSO failed: " + err).c_str());

    /* 1d. Render Pass Frame 2 (MTLLoadActionLoad + real draw, UNCHANGED seed): 0 redundant rot_in + 1 rot_out! */
    {
        auto cb = q->new_command_buffer();
        NmRenderPassDescriptor rp{};
        rp.colors.push_back(NmRenderPassColorDesc{ptex, /*clear=*/false, {0, 0, 0, 1}, /*store=*/true, /*load=*/true});
        auto enc = cb->new_render_encoder(rp);
        enc->set_pipeline(tri_pso);
        enc->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 3u, 1u, 0u);
        enc->end_encoding();
        EXPECT_TRUE(cb->commit_and_wait(err), ("Portrait Frame 2 Load commit failed: " + err).c_str());
    }
    EXPECT_EQ(dev->rotated_gpu_blits(), 2u, "Unchanged-seed Load skips redundant rot_in (total=2)");

    /* 1e. Render Pass Frame 3 (MTLLoadActionLoad + real draw, EXTERNAL CPU SEED BUMP): 1 rot_in (+ dirty_alias) + 1 rot_out! */
    (void)be->take_dirty_aliases();
    seed.store(11u, std::memory_order_release);
    {
        auto cb = q->new_command_buffer();
        NmRenderPassDescriptor rp{};
        rp.colors.push_back(NmRenderPassColorDesc{ptex, /*clear=*/false, {0, 0, 0, 1}, /*store=*/true, /*load=*/true});
        auto enc = cb->new_render_encoder(rp);
        enc->set_pipeline(tri_pso);
        enc->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 3u, 1u, 0u);
        enc->end_encoding();
        EXPECT_TRUE(cb->commit_and_wait(err), ("Portrait Frame 3 external-seed Load failed: " + err).c_str());
    }
    EXPECT_EQ(dev->rotated_gpu_blits(), 4u, "Seed-bumped Load emits 1 rot_in + 1 rot_out (total=4)");
    {
        auto dirty = be->take_dirty_aliases();
        EXPECT_TRUE(!dirty.empty() && dirty[0] == reinterpret_cast<uint64_t>(fb.ptr),
                    "Seed-bumped rot_in must clean CPU dirty_aliases before GPU read");
    }

    /* 1f. Texture view (BGRA8_SRGB) over rotated scanout preserves rotation & GPU rot backing! */
    auto srgb_view = ptex->new_texture_view(NM_MALI_CSF_FMT_BGRA8_SRGB, NM_MALI_CSF_TEX_2D, 0u, 1u, 0u, 1u, err);
    EXPECT_TRUE(srgb_view != nullptr, ("BGRA8_SRGB view over rotated scanout failed: " + err).c_str());
    EXPECT_EQ(srgb_view->rotation(), 3u, "view preserves rotation == 3");
    EXPECT_TRUE(srgb_view->has_gpu_rot_backing(), "view preserves GPU rot backing");
    {
        auto cb = q->new_command_buffer();
        NmRenderPassDescriptor rp{};
        rp.colors.push_back(NmRenderPassColorDesc{srgb_view, /*clear=*/true, {0, 0, 0, 1}, /*store=*/true, /*load=*/false});
        auto enc = cb->new_render_encoder(rp);
        enc->end_encoding();
        EXPECT_TRUE(cb->commit_and_wait(err), ("sRGB view render failed: " + err).c_str());
    }
    EXPECT_EQ(dev->rotated_gpu_blits(), 5u, "sRGB view Clear emits 1 rot_out (total=5)");

    /* 1g. Verify legacy unchained path (NM_MALI_DISABLE_CB_CHAIN=1) too! */
    ::setenv("NM_MALI_DISABLE_CB_CHAIN", "1", 1);
    seed.store(12u, std::memory_order_release);
    {
        auto cb = q->new_command_buffer();
        NmRenderPassDescriptor rp{};
        rp.colors.push_back(NmRenderPassColorDesc{ptex, /*clear=*/false, {0, 0, 0, 1}, /*store=*/true, /*load=*/true});
        auto enc = cb->new_render_encoder(rp);
        enc->set_pipeline(tri_pso);
        enc->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 3u, 1u, 0u);
        enc->end_encoding();
        EXPECT_TRUE(cb->commit_and_wait(err), ("Legacy unchained rot commit failed: " + err).c_str());
    }
    ::unsetenv("NM_MALI_DISABLE_CB_CHAIN");
    EXPECT_EQ(dev->rotated_gpu_blits(), 7u, "Legacy path emits 1 rot_in + 1 rot_out (total=7)");

    /* 1h. Verify compiled Valhall v13 nm_rot_2d_u32 shader properties AND machine-code ISA! */
    auto rot_pso = dev->get_rot_2d_u32_pso(err);
    EXPECT_TRUE(rot_pso != nullptr && rot_pso->cs != nullptr, ("get_rot_2d_u32_pso failed: " + err).c_str());
    EXPECT_TRUE(rot_pso->cs->desc.code_gpu_va != 0u, "nm_rot_2d_u32 compiled code_gpu_va valid");
    EXPECT_EQ(rot_pso->cs->desc.tls_size_bytes, 0u, "nm_rot_2d_u32 uses zero TLS spill");
    EXPECT_EQ(rot_pso->cs->desc.wls_size_bytes, 0u, "nm_rot_2d_u32 uses zero WLS");
    {
        auto built_rot = nm::mali::blit_kernels::build_cs_rot_2d_u32();
        nm::mali::NmMaliCompileOptions copts{};
        copts.capture_disasm = true;
        auto cres = nm::mali::nm_mali_compile_air_module(built_rot.mod, built_rot.ep, copts);
        EXPECT_EQ(static_cast<int>(cres.status), static_cast<int>(nm::mali::NM_MALI_OK), "compile nm_rot_2d_u32");
        EXPECT_TRUE(cres.valhall_bytes.size() == 256u, "nm_rot_2d_u32 exact compact 256B Valhall v13 binary");
        EXPECT_TRUE(cres.disasm_text.find("STORE.i32") != std::string::npos, "Valhall ISA emits STORE.i32");
        EXPECT_TRUE(cres.disasm_text.find("LD_PKA.i128") != std::string::npos, "Valhall ISA emits vectorized LD_PKA.i128");
        EXPECT_TRUE(cres.disasm_text.find("BRANCHZ.eq.reconverge 0x0") == std::string::npos,
                    "Valhall ISA must have ZERO unconditional dead-branch CFG regressions!");
        /* Exactly 1 conditional BRANCHZ (3-block structured CFG) */
        size_t br_cnt = 0u, pos = 0u;
        while ((pos = cres.disasm_text.find("BRANCHZ", pos)) != std::string::npos) {
            ++br_cnt;
            pos += 7u;
        }
        EXPECT_EQ(br_cnt, 1u, "nm_rot_2d_u32 must compile to a single structured BRANCHZ");
    }

    ++g_pass;
    return true;
}

bool test_2_bit_exact_rotations_cpu_vs_gpu_sim_and_quartzcore_corners(const std::string &cache_dir,
                                                                      const std::string &pandecode_dir) {
    std::printf("[Test 2] Bit-Exact Rotations (rot=1,2,3) CPU Tiled vs GPU Kernel Sim + QuartzCore Corners + Multi-Bpp...\n");
    auto be = std::make_shared<PortraitMockBackend>(pandecode_dir);
    be->set_force_import_fail(true); /* Force CPU tiled shadow fallback to test CPU sync_shadow_in/out directly! */
    auto dev = std::make_shared<NmMaliDevice>(be, cache_dir);
    EXPECT_TRUE(dev != nullptr, "create dev");

    /* 2a. Non-multiple-of-16 odd dimensions (53 x 37 physical) across rot = 1, 2, 3 with padded bpr + PROT_NONE guard! */
    const uint32_t phys_w = 53u, phys_h = 37u;
    const uint32_t phys_bpr = 53u * 4u + 12u; /* 224 B (padded & non-64B aligned!) */
    const size_t exact_bytes = size_t(phys_bpr) * (phys_h - 1u) + size_t(phys_w) * 4u; /* tight last row! */

    for (uint8_t rot : {uint8_t(1u), uint8_t(2u), uint8_t(3u)}) {
        const bool transposed = (rot == 1u || rot == 3u);
        const uint32_t tex_w = transposed ? phys_h : phys_w;
        const uint32_t tex_h = transposed ? phys_w : phys_h;

        GuardedBuf phys_buf(exact_bytes, /*page_align_start=*/false); /* right-aligned against PROT_NONE! */
        EXPECT_TRUE(phys_buf.ptr != nullptr, "guarded odd-dim buffer");
        std::memset(phys_buf.ptr, 0xCC, exact_bytes);

        auto encode_px = [](uint32_t x, uint32_t y) -> uint32_t {
            return 0xFF000000u | ((y & 0xFFu) << 16u) | ((x & 0xFFu) << 8u) | (((x * 7u + y * 13u) & 0xFFu));
        };
        for (uint32_t sy = 0u; sy < phys_h; ++sy) {
            for (uint32_t sx = 0u; sx < phys_w; ++sx) {
                uint32_t px = encode_px(sx, sy);
                std::memcpy(phys_buf.ptr + size_t(sy) * phys_bpr + size_t(sx) * 4u, &px, 4u);
            }
        }
        std::vector<uint8_t> orig_phys(phys_buf.ptr, phys_buf.ptr + exact_bytes);

        NmTextureDescriptor td{};
        td.width = tex_w;
        td.height = tex_h;
        td.format = NM_MALI_CSF_FMT_BGRA8_UNORM;
        td.render_target = true;
        td.shader_read = true;
        td.rotation = rot;
        std::string err;
        auto tex = dev->new_texture_from_iosurface_planar(
            td, phys_buf.ptr, exact_bytes, 0u, phys_bpr, 6000u + rot,
            []() { return 1u; }, false, err, nullptr, phys_w, phys_h);
        EXPECT_TRUE(tex != nullptr, ("CPU rotated shadow wrap failed: " + err).c_str());
        EXPECT_EQ(tex->rotation(), rot, "rotation preserved");
        EXPECT_TRUE(!tex->has_gpu_rot_backing(), "forced CPU shadow fallback active");

        /* Read back logical texture via get_bytes and verify against BOTH QuartzCore math AND GPU kernel sim! */
        const uint32_t tex_stride = tex->row_stride_bytes();
        std::vector<uint32_t> cpu_tex((size_t(tex_stride) / 4u) * tex_h, 0u);
        EXPECT_TRUE(tex->get_bytes(cpu_tex.data(), tex_stride, 0u, 0u, tex_w, tex_h), "get_bytes rotated tex");

        /* Run exact GPU kernel parameter math simulator for rot_in! */
        nm::mali::blit_kernels::NmBlitRot2DParams prm_in{};
        EXPECT_TRUE(nm::mali::blit_kernels::nm_mali_make_rot_2d_params(
            rot, /*to_phys=*/false, tex_w, tex_h, tex_stride / 4u,
            phys_w, phys_h, phys_bpr / 4u, static_cast<uint32_t>(exact_bytes / 4u), prm_in),
            "nm_mali_make_rot_2d_params(in)");
        std::vector<uint32_t> sim_tex(cpu_tex.size(), 0u);
        std::vector<uint32_t> phys_u32(exact_bytes / 4u, 0u);
        std::memcpy(phys_u32.data(), orig_phys.data(), exact_bytes);
        simulate_nm_rot_2d_u32(phys_u32.data(), phys_u32.size(), sim_tex.data(), sim_tex.size(), prm_in);

        for (uint32_t ty = 0u; ty < tex_h; ++ty) {
            for (uint32_t tx = 0u; tx < tex_w; ++tx) {
                const uint32_t got_cpu = cpu_tex[size_t(ty) * (tex_stride / 4u) + tx];
                const uint32_t got_sim = sim_tex[size_t(ty) * (tex_stride / 4u) + tx];
                EXPECT_EQ(got_cpu, got_sim, "CPU sync_shadow_in must match GPU nm_rot_2d_u32 bit-for-bit!");
                /* Explicit QuartzCore 24A446 coordinate bijection check for rot == 3 */
                if (rot == 3u) {
                    const uint32_t sx = ty;
                    const uint32_t sy = (tex_w - 1u) - tx;
                    EXPECT_EQ(got_cpu, encode_px(sx, sy), "rot=3 exact QuartzCore (sx=ty, sy=W_tex-1-tx) mapping!");
                } else if (rot == 1u) {
                    const uint32_t sx = (tex_h - 1u) - ty;
                    const uint32_t sy = tx;
                    EXPECT_EQ(got_cpu, encode_px(sx, sy), "rot=1 exact inverse 90 mapping!");
                } else {
                    const uint32_t sx = (tex_w - 1u) - tx;
                    const uint32_t sy = (tex_h - 1u) - ty;
                    EXPECT_EQ(got_cpu, encode_px(sx, sy), "rot=2 exact 180 mapping!");
                }
            }
        }

        /* Now mutate logical texture via replace_region (which calls sync_shadow_out), and verify
         * BOTH CPU sync_shadow_out AND GPU kernel sim (rot_out) produce bit-exact round-trip to phys_buf! */
        std::memset(phys_buf.ptr, 0, exact_bytes);
        EXPECT_TRUE(tex->replace_region(0u, 0u, tex_w, tex_h, cpu_tex.data(), tex_stride), "replace_region -> sync_shadow_out");

        nm::mali::blit_kernels::NmBlitRot2DParams prm_out{};
        EXPECT_TRUE(nm::mali::blit_kernels::nm_mali_make_rot_2d_params(
            rot, /*to_phys=*/true, tex_w, tex_h, tex_stride / 4u,
            phys_w, phys_h, phys_bpr / 4u, static_cast<uint32_t>(cpu_tex.size()), prm_out),
            "nm_mali_make_rot_2d_params(out)");
        std::vector<uint32_t> sim_phys(exact_bytes / 4u, 0u);
        simulate_nm_rot_2d_u32(cpu_tex.data(), cpu_tex.size(), sim_phys.data(), sim_phys.size(), prm_out);

        for (uint32_t sy = 0u; sy < phys_h; ++sy) {
            for (uint32_t sx = 0u; sx < phys_w; ++sx) {
                uint32_t got_cpu = 0u;
                std::memcpy(&got_cpu, phys_buf.ptr + size_t(sy) * phys_bpr + size_t(sx) * 4u, 4u);
                const uint32_t got_sim = sim_phys[size_t(sy) * (phys_bpr / 4u) + sx];
                const uint32_t exp_px = encode_px(sx, sy);
                EXPECT_EQ(got_cpu, exp_px, "CPU sync_shadow_out exact round-trip");
                EXPECT_EQ(got_sim, exp_px, "GPU nm_rot_2d_u32(out) exact round-trip");
            }
        }
    }

    /* 2b. Multi-bpp CPU tiled rotation (1B R8, 2B RG8, 8B RGBA16F, 16B RGBA32F) with odd dims & guard page */
    struct FmtCase { uint32_t fmt; uint32_t bpp; };
    const FmtCase fmts[] = {
        {NM_MALI_CSF_FMT_R8_UNORM, 1u},
        {NM_MALI_CSF_FMT_RG8_UNORM, 2u},
        {NM_MALI_CSF_FMT_RGBA16_FLOAT, 8u},
        {NM_MALI_CSF_FMT_RGBA32_FLOAT, 16u},
    };
    for (const auto &fc : fmts) {
        const uint32_t pw = 23u, ph = 19u;
        const uint32_t pbpr = pw * fc.bpp + fc.bpp; /* padded non-64B stride */
        const size_t pbytes = size_t(pbpr) * (ph - 1u) + size_t(pw) * fc.bpp;
        GuardedBuf gbuf(pbytes, /*page_align_start=*/false);
        EXPECT_TRUE(gbuf.ptr != nullptr, "guarded multi-bpp buffer");
        for (size_t i = 0; i < pbytes; ++i) gbuf.ptr[i] = static_cast<uint8_t>((i * 53u + 17u) & 0xFFu);
        std::vector<uint8_t> saved(gbuf.ptr, gbuf.ptr + pbytes);

        NmTextureDescriptor td{};
        td.width = ph; td.height = pw; td.format = fc.fmt;
        td.render_target = true; td.shader_read = true; td.rotation = 3u;
        std::string err;
        auto tex = dev->new_texture_from_iosurface_planar(
            td, gbuf.ptr, pbytes, 0u, pbpr, 7000u + fc.bpp,
            []() { return 1u; }, false, err, nullptr, pw, ph);
        EXPECT_TRUE(tex != nullptr, ("multi-bpp rot=3 wrap failed: " + err).c_str());
        std::vector<uint8_t> read_tex(size_t(tex->row_stride_bytes()) * pw, 0u);
        EXPECT_TRUE(tex->get_bytes(read_tex.data(), tex->row_stride_bytes(), 0u, 0u, ph, pw), "multi-bpp get_bytes");
        std::memset(gbuf.ptr, 0, pbytes);
        EXPECT_TRUE(tex->replace_region(0u, 0u, ph, pw, read_tex.data(), tex->row_stride_bytes()), "multi-bpp replace_region");
        for (uint32_t sy = 0u; sy < ph; ++sy) {
            const uint8_t *got = gbuf.ptr + size_t(sy) * pbpr;
            const uint8_t *exp = saved.data() + size_t(sy) * pbpr;
            EXPECT_EQ(std::memcmp(got, exp, size_t(pw) * fc.bpp), 0, "multi-bpp rot=3 round-trip byte-exact");
        }
    }

    ++g_pass;
    return true;
}

bool test_3_bounds_tight_rows_nv12_p010_and_oom(const std::string &cache_dir,
                                                const std::string &pandecode_dir) {
    std::printf("[Test 3] Bounds, Tight Last-Row, Multi-Plane NV12/P010LE, Invalid Rotations & OOM Retry...\n");
    auto be = std::make_shared<PortraitMockBackend>(pandecode_dir);
    auto dev = std::make_shared<NmMaliDevice>(be, cache_dir);
    EXPECT_TRUE(dev != nullptr, "create dev");
    std::string err;

    /* 3a. Tight last-row IOSurface (padded bpr=320, width=64 -> 256 B/row, height=16):
     * min_plane_bytes = 15 * 320 + 256 = 5056 (< 16 * 320 = 5120). Must SUCCEED at 5056 and REJECT at 5055! */
    {
        const uint32_t W = 64u, H = 16u, bpr = 320u;
        const size_t tight_sz = size_t(bpr) * (H - 1u) + size_t(W) * 4u; /* 5056 */
        GuardedBuf gb(tight_sz, /*page_align_start=*/false);
        EXPECT_TRUE(gb.ptr != nullptr, "guarded tight buffer");
        for (size_t i = 0; i < tight_sz; ++i) gb.ptr[i] = static_cast<uint8_t>((i * 29u + 7u) & 0xFFu);

        NmTextureDescriptor td{};
        td.width = W; td.height = H; td.format = NM_MALI_CSF_FMT_BGRA8_UNORM;
        td.shader_read = true; td.render_target = true;
        auto ok_t = dev->new_texture_from_iosurface_planar(
            td, gb.ptr, tight_sz, 0u, bpr, 8001u, []() { return 1u; }, false, err, nullptr, W, H);
        EXPECT_TRUE(ok_t != nullptr, ("tight last-row surface must succeed: " + err).c_str());
        std::vector<uint8_t> rb(size_t(W) * 4u * H, 0u);
        EXPECT_TRUE(ok_t->get_bytes(rb.data(), W * 4u, 0u, 0u, W, H), "tight last-row get_bytes");
        EXPECT_EQ(std::memcmp(rb.data() + size_t(H - 1u) * W * 4u,
                              gb.ptr + size_t(H - 1u) * bpr, size_t(W) * 4u), 0, "tight last row exact");

        /* 1 byte too short -> MUST reject cleanly! */
        auto bad_t = dev->new_texture_from_iosurface_planar(
            td, gb.ptr, tight_sz - 1u, 0u, bpr, 8002u, []() { return 1u; }, false, err, nullptr, W, H);
        EXPECT_TRUE(bad_t == nullptr, "1-byte-short tight surface must reject");
    }

    /* 3b. Multi-plane NV12 ('420v') & P010LE ('x420') VideoToolbox IOSurfaces against PROT_NONE guard page! */
    struct PlanarCase { uint32_t fmt0; uint32_t bpp0; uint32_t fmt1; uint32_t bpp1; uint32_t w; uint32_t h; };
    const PlanarCase pcases[] = {
        {NM_MALI_CSF_FMT_R8_UNORM, 1u, NM_MALI_CSF_FMT_RG8_UNORM, 2u, 1920u, 1080u},   /* NV12 1080p */
        {NM_MALI_CSF_FMT_R16_UNORM, 2u, NM_MALI_CSF_FMT_RG16_UNORM, 4u, 1920u, 1080u}, /* P010LE 1080p */
    };
    for (const auto &pc : pcases) {
        const uint32_t bpr0 = (pc.w * pc.bpp0 + 63u) & ~63u;
        const uint32_t cw = (pc.w + 1u) / 2u, ch = (pc.h + 1u) / 2u;
        const uint32_t bpr1 = (cw * pc.bpp1 + 63u) & ~63u;
        const uint64_t p1_off = (uint64_t(bpr0) * pc.h + 4095u) & ~uint64_t(4095u);
        const uint64_t total_sz = p1_off + uint64_t(bpr1) * (ch - 1u) + uint64_t(cw) * pc.bpp1;
        GuardedBuf gbuf(static_cast<size_t>(total_sz), /*page_align_start=*/false);
        EXPECT_TRUE(gbuf.ptr != nullptr, "guarded NV12/P010 buffer");
        std::memset(gbuf.ptr, 0x5A, static_cast<size_t>(total_sz));

        NmTextureDescriptor td0{}; td0.width = pc.w; td0.height = pc.h; td0.format = pc.fmt0; td0.shader_read = true;
        NmTextureDescriptor td1{}; td1.width = cw; td1.height = ch; td1.format = pc.fmt1; td1.shader_read = true;
        auto t0 = dev->new_texture_from_iosurface_planar(
            td0, gbuf.ptr, total_sz, 0u, bpr0, 8100u + pc.bpp0, []() { return 1u; }, false, err, nullptr, pc.w, pc.h);
        auto t1 = dev->new_texture_from_iosurface_planar(
            td1, gbuf.ptr, total_sz, p1_off, bpr1, 8100u + pc.bpp0, []() { return 1u; }, false, err, nullptr, cw, ch);
        EXPECT_TRUE(t0 != nullptr && t1 != nullptr, ("NV12/P010 plane wrap failed: " + err).c_str());

        /* Truncated by 1 byte -> plane 1 MUST reject! */
        auto t1_bad = dev->new_texture_from_iosurface_planar(
            td1, gbuf.ptr, total_sz - 1u, p1_off, bpr1, 8200u + pc.bpp0, []() { return 1u; }, false, err, nullptr, cw, ch);
        EXPECT_TRUE(t1_bad == nullptr, "truncated NV12/P010 plane 1 must reject");
    }

    /* 3c. YCbCr 2-plane avail_bytes bounds check (NV12 8-bit & P010LE 10-bit) */
    {
        NmYcbcrFormatSpec sp500{}, sp505{};
        nm_mali_decode_ycbcr_2p_format(500u, sp500);
        nm_mali_decode_ycbcr_2p_format(505u, sp505);
        std::vector<uint8_t> y8(64u * 32u, 128u), uv8(64u * 16u, 128u), dst8(256u * 32u, 0u);
        NmYcbcrLockedPlanes lp_ok{y8.data(), 64u, 64u, 32u, uv8.data(), 64u, 32u, 16u, y8.size(), uv8.size()};
        EXPECT_TRUE(nm_mali_ycbcr_convert_2plane(sp500, NmYcbcrMatrix::BT709, true, 64u, 32u, lp_ok, dst8.data(), 256u),
                    "exact YCbCr8 avail_bytes passes");
        NmYcbcrLockedPlanes lp_short = lp_ok;
        lp_short.plane1_avail_bytes = uv8.size() - 1u;
        EXPECT_TRUE(!nm_mali_ycbcr_convert_2plane(sp500, NmYcbcrMatrix::BT709, true, 64u, 32u, lp_short, dst8.data(), 256u),
                    "1-byte-short YCbCr8 plane1_avail_bytes must reject");

        std::vector<uint8_t> y10(128u * 32u, 0u), uv10(128u * 16u, 0u);
        NmYcbcrLockedPlanes lp10_ok{y10.data(), 128u, 64u, 32u, uv10.data(), 128u, 32u, 16u, y10.size(), uv10.size()};
        EXPECT_TRUE(nm_mali_ycbcr_convert_2plane(sp505, NmYcbcrMatrix::BT709, false, 64u, 32u, lp10_ok, dst8.data(), 256u),
                    "exact P010LE avail_bytes passes");
        NmYcbcrLockedPlanes lp10_short = lp10_ok;
        lp10_short.plane0_avail_bytes = y10.size() - 1u;
        EXPECT_TRUE(!nm_mali_ycbcr_convert_2plane(sp505, NmYcbcrMatrix::BT709, false, 64u, 32u, lp10_short, dst8.data(), 256u),
                    "1-byte-short P010LE plane0_avail_bytes must reject");
    }

    /* 3d. Reject invalid rotations (4, 255), non-IOSurface rotations (Device/Heap/Buffer), and uint32 wrap in replace/get_bytes */
    {
        GuardedBuf gb(64u * 64u * 4u, true);
        NmTextureDescriptor td{};
        td.width = 64u; td.height = 64u; td.format = NM_MALI_CSF_FMT_BGRA8_UNORM;
        td.rotation = 4u;
        EXPECT_TRUE(dev->new_texture_from_iosurface_planar(td, gb.ptr, 64u * 64u * 4u, 0u, 256u, 8301u,
                                                           []() { return 1u; }, false, err) == nullptr,
                    "rotation=4 must reject");
        td.rotation = 255u;
        EXPECT_TRUE(dev->new_texture_from_iosurface_planar(td, gb.ptr, 64u * 64u * 4u, 0u, 256u, 8302u,
                                                           []() { return 1u; }, false, err) == nullptr,
                    "rotation=255 must reject");
        td.rotation = 3u;
        EXPECT_TRUE(dev->new_texture(td, err) == nullptr, "Device::new_texture must reject rotation != 0");
        auto heap = dev->new_heap(256u * 1024u, NmStorageMode::Shared, err);
        EXPECT_TRUE(heap != nullptr, "create heap");
        EXPECT_TRUE(heap->new_texture(td, err) == nullptr, "Heap::new_texture must reject rotation != 0");
        auto buf = dev->new_buffer(64u * 64u * 4u, nullptr, err);
        EXPECT_TRUE(buf != nullptr, "create buffer");
        EXPECT_TRUE(buf->new_texture_view(td, 0u, 256u, err) == nullptr, "Buffer::new_texture_view must reject rotation != 0");

        /* Valid plane_w/plane_h mismatch: 64x32 physical surface with rot=3 cannot satisfy 33x64 */
        NmTextureDescriptor ov{};
        ov.width = 33u; ov.height = 64u; ov.format = NM_MALI_CSF_FMT_BGRA8_UNORM; ov.rotation = 3u;
        EXPECT_TRUE(dev->new_texture_from_iosurface_planar(ov, gb.ptr, 64u * 64u * 4u, 0u, 256u, 8303u,
                                                           []() { return 1u; }, false, err, nullptr, 64u, 32u) == nullptr,
                    "rot=3 exceeding surface_plane_height must reject");

        /* uint32 overflow in replace_region / get_bytes */
        td.rotation = 0u;
        auto norm_t = dev->new_texture(td, err);
        EXPECT_TRUE(norm_t != nullptr, "create normal tex");
        uint32_t dummy = 0u;
        EXPECT_TRUE(!norm_t->replace_region(0xFFFFFFF0u, 0u, 0x20u, 1u, &dummy, 256u),
                    "replace_region must reject uint32 x+w wrap");
        EXPECT_TRUE(!norm_t->get_bytes(&dummy, 256u, 0xFFFFFFF0u, 0u, 0x20u, 1u),
                    "get_bytes must reject uint32 x+w wrap");
    }

    /* 3e. OOM-aware idle IOSurface LRU purge on rotated shadow BO allocation! */
    {
        dev->clear_iosurface_bo_cache();
        constexpr uint32_t kW = 1024u, kH = 1024u, kBpr = kW * 4u;
        constexpr uint64_t kSz = uint64_t(kBpr) * kH; /* 4 MiB */
        GuardedBuf idle_gb(kSz, true);
        GuardedBuf port_gb(kSz, true);
        NmTextureDescriptor td0{}; td0.width = kW; td0.height = kH; td0.format = NM_MALI_CSF_FMT_BGRA8_UNORM; td0.shader_read = true;
        {
            /* Wrap & release to place 4 MiB BO in idle IOSurface LRU */
            auto tmp = dev->new_texture_from_iosurface_planar(
                td0, idle_gb.ptr, kSz, 0u, kBpr, 8401u, []() { return 1u; }, false, err, std::make_shared<int>(1));
            EXPECT_TRUE(tmp != nullptr, "populate idle LRU");
        }
        const uint64_t live_now = be->live_bo_bytes();
        /* Budget fits port shadow (4 MiB) + port phys (4 MiB) ONLY if idle 4 MiB LRU entry is purged! */
        be->set_budget(live_now + kSz + 512u * 1024u);
        NmTextureDescriptor td_rot = td0; td_rot.rotation = 3u; td_rot.render_target = true;
        auto rtex = dev->new_texture_from_iosurface_planar(
            td_rot, port_gb.ptr, kSz, 0u, kBpr, 8402u, []() { return 1u; }, true, err, std::make_shared<int>(2), kW, kH);
        EXPECT_TRUE(rtex != nullptr, ("OOM retry on rotated shadow BO must succeed: " + err).c_str());
        EXPECT_TRUE(dev->telemetry().oom_iosurf_purges >= 1u, "oom_iosurf_purges incremented");
        be->set_budget(0u);
    }

    dev->clear_iosurface_bo_cache();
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
    const std::string pandecode_dir = argv[2];
    bool ok = true;
    ok = test_1_exact_backboardd_portrait_repro_and_gpu_batch(cache_dir, pandecode_dir) && ok;
    ok = test_2_bit_exact_rotations_cpu_vs_gpu_sim_and_quartzcore_corners(cache_dir, pandecode_dir) && ok;
    ok = test_3_bounds_tight_rows_nv12_p010_and_oom(cache_dir, pandecode_dir) && ok;
    std::printf("WAVE29Q_PORTRAIT_TDD: pass=%d fail=%d ok=%d\n", g_pass, g_fail, ok ? 1 : 0);
    return (ok && g_fail == 0) ? 0 : 1;
}

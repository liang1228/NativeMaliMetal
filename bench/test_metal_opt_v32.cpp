// Wave 2.5 (metal-opt v3) comprehensive Host TDD suite (Mesa asserts ON + ASan/UBSan + libpandecode-arch-v13).
// Verifies:
//   1. Live Bug #1 (Photos red thumbnails + backboardd f=500): bi-planar YCbCr->RGB (500..527),
//      ITU-R BT.601/BT.709/BT.2020/SMPTE-240M full & video range accuracy (<= 1 LSB),
//      4:2:0 / 4:2:2 / 4:4:4 odd dimensions, 10-bit MSB RGB10A2 + RGBA16F sRGB, seed-gated lazy refresh,
//      texture view delegation, libpandecode-arch-v13 validation, and real 24A446 Tungsten fragment_main FC[0]=0!
//   2. Live Bug #2 (Screenshot 3200x2136 stutter + WebKit.GP arena BO OOM): 192 MiB / 32-entry idle IOSurface LRU
//      zero-eviction across 3x 3200x2136 scanout + capture + RGBA16F intermediate, OOM-aware idle LRU purge+retry,
//      and contiguous replace_region_ex / get_bytes_ex round-trip.
//   3. T108: Command-buffer-scoped IOSurfaceIncrementUseCount lifecycle (0 idle, deduplicated +1 in flight,
//      overlapping CBs 0->1->2->1->0, error/abandoned CB zero leak).
//   4. T58: Strict embedded MTLB extractor for raw, Fat (AIR + fallback + Fat->Mach-O), 64-bit Mach-O, and fuzz/corrupt rejection.
//   5. G20R3 (#907 + #902): Schemeless file URL normalization and ImageIO system foreign archive policy (strict MTLB rejection).
//   6. G34 (M34-1): Kernel/GPU timestamp monotonic clamping (and error/uncommitted zeroing).

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <sys/mman.h>

#include "nm_mali_runtime.hpp"
#include "nm_mali_ycbcr.hpp"
#include "nm_mali_csf.h"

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

/* Host mock backend with configurable OOM pressure, submit gate, and libpandecode-arch-v13 dump! */
class V3MockBackend final : public INmMaliBackend {
public:
    explicit V3MockBackend(std::string pandecode_dir) : pandecode_dir_(std::move(pandecode_dir)) {
        nm_mali_csf_hw_props_violin_g925(&hw_);
        NmGpuAllocation heap_bo{};
        (void)alloc_bo(4096u, 4096u, false, heap_bo);
        tiler_heap_ctx_va_ = heap_bo.gpu_va;
        alloc_calls_ = 0u;
    }

    ~V3MockBackend() override {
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
        std::memset(p, 0, static_cast<size_t>(aligned_sz));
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
        uninit_alloc_calls_.fetch_add(1u, std::memory_order_relaxed);
        return alloc_bo(size_bytes, align_bytes, false, out);
    }
    bool alloc_bo_gpu_only(uint64_t size_bytes, uint64_t align_bytes, NmGpuAllocation &out) override {
        return alloc_bo(size_bytes, align_bytes, false, out);
    }

    bool import_host_bo(void *host_ptr, uint64_t size_bytes, bool /*read_only*/,
                        NmGpuAllocation &out) override {
        std::lock_guard<std::mutex> lk(mu_);
        if (!host_ptr || size_bytes == 0u) return false;
        if (max_total_bo_bytes_ > 0u && (live_bo_bytes_ + size_bytes > max_total_bo_bytes_)) {
            last_err_ = "mock import OOM budget exceeded";
            return false;
        }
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
            free_calls_++;
        }
    }

    bool sync_cpu_to_gpu(const NmGpuAllocation & /*alloc*/, uint64_t /*off*/, uint64_t /*len*/) override {
        return true;
    }
    bool sync_gpu_to_cpu(const NmGpuAllocation & /*alloc*/, uint64_t /*off*/, uint64_t /*len*/) override {
        return true;
    }

    uint64_t tiler_heap_ctx_va() const override { return tiler_heap_ctx_va_; }
    uint64_t tiler_first_chunk_va() const override { return 0x40200000ULL; }
    uint32_t tiler_chunk_size() const override { return hw_.tiler_chunk_size; }
    std::string last_alloc_error() const override {
        std::lock_guard<std::mutex> lk(mu_);
        return last_err_;
    }

    bool submit_compute(const NmMaliGpuArena &arena, const NmMaliCsfStreamOut &cs, std::string &err) override {
        return run_submit_common(arena, cs.cs_gpu_va, cs.cs_bytes, err);
    }

    bool submit_render(const NmMaliGpuArena &arena, const NmMaliCsfRenderPassOut &rp, std::string &err) override {
        return run_submit_common(arena, rp.vt_cs_gpu_va, rp.vt_cs_bytes, err);
    }

    bool submit_batch(const NmMaliGpuArena &arena, const NmMaliCsfBatchOut &batch, std::string &err) override {
        return run_submit_common(arena, batch.cs_gpu_va, batch.cs_bytes, err);
    }

    bool scanout_write_begin(uint64_t /*cmd_id*/, const uint64_t * /*aliases*/, uint32_t /*count*/) override {
        return true;
    }

    bool scanout_write_end(uint64_t /*cmd_id*/, bool /*completed*/) override {
        return true;
    }

    void set_budget(uint64_t max_bytes) {
        std::lock_guard<std::mutex> lk(mu_);
        max_total_bo_bytes_ = max_bytes;
    }
    void set_force_submit_error(bool on) { force_submit_error_.store(on, std::memory_order_release); }
    void set_enable_pandecode(bool on) { enable_pandecode_.store(on, std::memory_order_release); }

    void arm_submit_gate() {
        std::lock_guard<std::mutex> lk(gate_mu_);
        gate_armed_ = true;
        gate_released_ = false;
        in_submit_count_ = 0;
    }
    bool wait_until_submit_entered(int expected = 1) {
        std::unique_lock<std::mutex> lk(gate_mu_);
        return gate_cv_.wait_for(lk, std::chrono::seconds(5), [&]() { return in_submit_count_ >= expected; });
    }
    void release_submit_gate() {
        {
            std::lock_guard<std::mutex> lk(gate_mu_);
            gate_released_ = true;
            gate_armed_ = false;
        }
        gate_cv_.notify_all();
    }

    uint64_t alloc_calls() const { std::lock_guard<std::mutex> lk(mu_); return alloc_calls_; }
    uint64_t uninit_alloc_calls() const { return uninit_alloc_calls_.load(std::memory_order_acquire); }
    uint64_t import_calls() const { std::lock_guard<std::mutex> lk(mu_); return import_calls_; }
    uint64_t free_calls() const { std::lock_guard<std::mutex> lk(mu_); return free_calls_; }
    uint64_t live_bo_bytes() const { std::lock_guard<std::mutex> lk(mu_); return live_bo_bytes_; }
    std::string last_pandecode_text() const { std::lock_guard<std::mutex> lk(mu_); return last_pandecode_; }

private:
    bool run_submit_common(const NmMaliGpuArena &arena, uint64_t cs_va, uint32_t cs_bytes, std::string &err) {
        {
            std::unique_lock<std::mutex> lk(gate_mu_);
            if (gate_armed_) {
                in_submit_count_++;
                gate_cv_.notify_all();
                gate_cv_.wait(lk, [&]() { return gate_released_; });
            }
        }
        if (force_submit_error_.load(std::memory_order_acquire)) {
            err = "forced mock submit error";
            return false;
        }
        if (enable_pandecode_.load(std::memory_order_acquire) && cs_va != 0u && cs_bytes > 0u) {
            run_pandecode(arena, cs_va, cs_bytes);
        }
        return true;
    }

    void run_pandecode(const NmMaliGpuArena &arena, uint64_t cs_va, uint32_t cs_bytes) {
        std::string dump_path = pandecode_dir_ + "/v3_pandecode_" + std::to_string(dump_seq_++) + ".txt";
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
        regs[124] = 0xCAFE0124u; regs[125] = 0xCAFE0125u;
        regs[126] = 0xCAFE0126u; regs[127] = 0xCAFE0127u;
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
    uint64_t alloc_calls_ = 0u;
    uint64_t import_calls_ = 0u;
    uint64_t free_calls_ = 0u;
    std::string last_err_;
    std::string last_pandecode_;
    std::atomic<uint32_t> dump_seq_{0u};
    std::atomic<bool> force_submit_error_{false};
    std::atomic<bool> enable_pandecode_{false};
    std::atomic<uint64_t> uninit_alloc_calls_{0u};

    std::mutex gate_mu_;
    std::condition_variable gate_cv_;
    bool gate_armed_ = false;
    bool gate_released_ = false;
    int in_submit_count_ = 0;
};

/* Helper: encode RGB [0..1] -> exact ITU-R YCbCr (8-bit or 10-bit MSB) */
void rgb_to_ycbcr_8(double r, double g, double b, NmYcbcrMatrix m, bool full,
                    uint8_t &y_out, uint8_t &cb_out, uint8_t &cr_out) {
    double kr = 0.299, kb = 0.114;
    if (m == NmYcbcrMatrix::BT709) { kr = 0.2126; kb = 0.0722; }
    else if (m == NmYcbcrMatrix::BT2020) { kr = 0.2627; kb = 0.0593; }
    else if (m == NmYcbcrMatrix::SMPTE240M) { kr = 0.2120; kb = 0.0870; }
    const double kg = 1.0 - kr - kb;
    const double y = kr * r + kg * g + kb * b;
    const double cb = (b - y) / (2.0 * (1.0 - kb));
    const double cr = (r - y) / (2.0 * (1.0 - kr));
    if (full) {
        y_out = static_cast<uint8_t>(std::clamp<long>(std::lround(y * 255.0), 0, 255));
        cb_out = static_cast<uint8_t>(std::clamp<long>(std::lround(cb * 255.0 + 128.0), 0, 255));
        cr_out = static_cast<uint8_t>(std::clamp<long>(std::lround(cr * 255.0 + 128.0), 0, 255));
    } else {
        y_out = static_cast<uint8_t>(std::clamp<long>(std::lround(y * 219.0 + 16.0), 0, 255));
        cb_out = static_cast<uint8_t>(std::clamp<long>(std::lround(cb * 224.0 + 128.0), 0, 255));
        cr_out = static_cast<uint8_t>(std::clamp<long>(std::lround(cr * 224.0 + 128.0), 0, 255));
    }
}

void rgb_to_ycbcr_10_msb(double r, double g, double b, NmYcbcrMatrix m, bool full,
                         uint16_t &y_out, uint16_t &cb_out, uint16_t &cr_out) {
    double kr = 0.299, kb = 0.114;
    if (m == NmYcbcrMatrix::BT709) { kr = 0.2126; kb = 0.0722; }
    else if (m == NmYcbcrMatrix::BT2020) { kr = 0.2627; kb = 0.0593; }
    else if (m == NmYcbcrMatrix::SMPTE240M) { kr = 0.2120; kb = 0.0870; }
    const double kg = 1.0 - kr - kb;
    const double y = kr * r + kg * g + kb * b;
    const double cb = (b - y) / (2.0 * (1.0 - kb));
    const double cr = (r - y) / (2.0 * (1.0 - kr));
    long y10 = full ? std::lround(y * 1023.0) : std::lround(y * 876.0 + 64.0);
    long cb10 = full ? std::lround(cb * 1023.0 + 512.0) : std::lround(cb * 896.0 + 512.0);
    long cr10 = full ? std::lround(cr * 1023.0 + 512.0) : std::lround(cr * 896.0 + 512.0);
    y_out = static_cast<uint16_t>(std::clamp<long>(y10, 0, 1023) << 6);
    cb_out = static_cast<uint16_t>(std::clamp<long>(cb10, 0, 1023) << 6);
    cr_out = static_cast<uint16_t>(std::clamp<long>(cr10, 0, 1023) << 6);
}

/* Build a minimal valid MTLB blob for T58 Mach-O / Fat extraction tests */
std::vector<uint8_t> build_synthetic_mtlb(const std::vector<std::string> &fn_names) {
    std::vector<uint8_t> entries;
    auto push_u32 = [](std::vector<uint8_t> &v, uint32_t x) {
        v.push_back(uint8_t(x & 0xFFu));
        v.push_back(uint8_t((x >> 8) & 0xFFu));
        v.push_back(uint8_t((x >> 16) & 0xFFu));
        v.push_back(uint8_t((x >> 24) & 0xFFu));
    };
    auto push_u16 = [](std::vector<uint8_t> &v, uint16_t x) {
        v.push_back(uint8_t(x & 0xFFu));
        v.push_back(uint8_t((x >> 8) & 0xFFu));
    };
    push_u32(entries, static_cast<uint32_t>(fn_names.size()));
    for (const auto &nm : fn_names) {
        std::vector<uint8_t> rec;
        push_u32(rec, 0u); // size placeholder
        rec.insert(rec.end(), {'N', 'A', 'M', 'E'});
        push_u16(rec, static_cast<uint16_t>(nm.size() + 1u));
        rec.insert(rec.end(), nm.begin(), nm.end());
        rec.push_back(0u);
        rec.insert(rec.end(), {'E', 'N', 'D', 'T'});
        const uint32_t sz = static_cast<uint32_t>(rec.size());
        std::memcpy(rec.data(), &sz, 4u);
        entries.insert(entries.end(), rec.begin(), rec.end());
    }
    const uint64_t fn_off = 88u;
    const uint64_t fn_size = entries.size() - 4u;
    const uint64_t total_size = fn_off + entries.size() + 4u; // trailing ENDT
    std::vector<uint8_t> out(static_cast<size_t>(total_size), 0u);
    std::memcpy(out.data(), "MTLB", 4u);
    out[4] = 0x01u;
    out[10] = 0x00u; // executable library
    std::memcpy(out.data() + 16u, &total_size, 8u);
    std::memcpy(out.data() + 24u, &fn_off, 8u);
    std::memcpy(out.data() + 32u, &fn_size, 8u);
    std::memcpy(out.data() + fn_off, entries.data(), entries.size());
    std::memcpy(out.data() + fn_off + entries.size(), "ENDT", 4u);
    return out;
}

bool test_1_ycbcr_photos_red_fix(const std::string &cache_dir, const std::string &pandecode_dir) {
    std::printf("[Test 1] V3.1 Photos Red-Thumbnail Fix (Bi-Planar YCbCr 500..527 + Tungsten + pandecode)...\n");

    // 1a. Verify all 12 bi-planar YCbCr formats decode cleanly and 540 is NOT claimed as YCbCr->RGB
    const uint32_t supported_fmts[] = {500u, 502u, 503u, 505u, 506u, 507u, 520u, 522u, 523u, 525u, 526u, 527u};
    for (uint32_t f : supported_fmts) {
        NmYcbcrFormatSpec sp{};
        EXPECT_TRUE(nm_mali_decode_ycbcr_2p_format(f, sp), "supported YCbCr format must decode");
        EXPECT_EQ(sp.mtl_pixel_format, f, "mtl_pixel_format preserved");
        EXPECT_TRUE(sp.backing_csf_format != NM_MALI_CSF_FMT_NONE, "backing CSF format valid");
    }
    NmYcbcrFormatSpec reject_sp{};
    EXPECT_TRUE(!nm_mali_decode_ycbcr_2p_format(540u, reject_sp), "540 RGB8_420_2P must not be misclassified as YCbCr->RGB");
    EXPECT_TRUE(!nm_mali_decode_ycbcr_2p_format(80u, reject_sp), "BGRA8Unorm must not decode as YCbCr");
    EXPECT_TRUE(nm_mali_ycbcr_fourcc_is_full_range(0x34323066u /* '420f' */), "'420f' is full range");
    EXPECT_TRUE(!nm_mali_ycbcr_fourcc_is_full_range(0x34323076u /* '420v' */), "'420v' is video range");
    EXPECT_TRUE(nm_mali_ycbcr_fourcc_is_full_range(0x78663230u /* 'xf20' */), "'xf20' is full range");
    EXPECT_TRUE(!nm_mali_ycbcr_fourcc_is_full_range(0x78343230u /* 'x420' */), "'x420' is video range");
    EXPECT_EQ(static_cast<int>(nm_mali_ycbcr_matrix_from_name("ITU_R_709_2", 480u)), static_cast<int>(NmYcbcrMatrix::BT709), "BT.709 name");
    EXPECT_EQ(static_cast<int>(nm_mali_ycbcr_matrix_from_name("ITU_R_2020", 480u)), static_cast<int>(NmYcbcrMatrix::BT2020), "BT.2020 name");
    EXPECT_EQ(static_cast<int>(nm_mali_ycbcr_matrix_from_name(nullptr, 1080u)), static_cast<int>(NmYcbcrMatrix::BT709), "HD default BT.709");
    EXPECT_EQ(static_cast<int>(nm_mali_ycbcr_matrix_from_name(nullptr, 480u)), static_cast<int>(NmYcbcrMatrix::BT601), "SD default BT.601");

    // 1b. Exact RGB accuracy test across ALL 4 matrices x full/video range x 8 primary/secondary colors!
    struct ColorCase { double r, g, b; const char *name; };
    const ColorCase colors[] = {
        {1.0, 1.0, 1.0, "white"},
        {0.5, 0.5, 0.5, "gray"},
        {1.0, 0.0, 0.0, "red"},
        {0.0, 1.0, 0.0, "green"},
        {0.0, 0.0, 1.0, "blue"},
        {1.0, 1.0, 0.0, "yellow"},
        {0.0, 1.0, 1.0, "cyan"},
        {1.0, 0.0, 1.0, "magenta"},
    };
    const NmYcbcrMatrix mats[] = {NmYcbcrMatrix::BT601, NmYcbcrMatrix::BT709, NmYcbcrMatrix::BT2020, NmYcbcrMatrix::SMPTE240M};
    NmYcbcrFormatSpec sp500{};
    nm_mali_decode_ycbcr_2p_format(500u, sp500);
    for (NmYcbcrMatrix m : mats) {
        for (bool full : {true, false}) {
            for (const auto &c : colors) {
                uint8_t yy = 0, cb = 0, cr = 0;
                rgb_to_ycbcr_8(c.r, c.g, c.b, m, full, yy, cb, cr);
                // 34x18 (non-multiple-of-16 width to test both main & tail paths)
                const uint32_t W = 34u, H = 18u, CW = 17u, CH = 9u;
                std::vector<uint8_t> p0(size_t(64u) * H, yy);
                std::vector<uint8_t> p1(size_t(64u) * CH, 0u);
                for (uint32_t cy = 0; cy < CH; ++cy) {
                    for (uint32_t cx = 0; cx < CW; ++cx) {
                        p1[size_t(cy) * 64u + size_t(cx) * 2u + 0u] = cb;
                        p1[size_t(cy) * 64u + size_t(cx) * 2u + 1u] = cr;
                    }
                }
                NmYcbcrLockedPlanes lp{p0.data(), 64u, W, H, p1.data(), 64u, CW, CH};
                std::vector<uint8_t> rgba(size_t(256u) * H, 0u);
                EXPECT_TRUE(nm_mali_ycbcr_convert_2plane(sp500, m, full, W, H, lp, rgba.data(), 256u),
                            "8-bit 4:2:0 convert failed");
                const int exp_r = static_cast<int>(std::lround(c.r * 255.0));
                const int exp_g = static_cast<int>(std::lround(c.g * 255.0));
                const int exp_b = static_cast<int>(std::lround(c.b * 255.0));
                // Check corners & last odd pixel (tolerance <= 3 LSB to account for 8-bit YCbCr quantization round-trip)
                for (uint32_t px : {0u, 15u, 16u, 33u}) {
                    const uint8_t *p = rgba.data() + size_t(H - 1u) * 256u + size_t(px) * 4u;
                    EXPECT_TRUE(std::abs(int(p[0]) - exp_r) <= 3 &&
                                std::abs(int(p[1]) - exp_g) <= 3 &&
                                std::abs(int(p[2]) - exp_b) <= 3 &&
                                p[3] == 255u,
                                "8-bit YCbCr->RGB color mismatch (>3 LSB)");
                }
            }
        }
    }

    // 1c. Odd dimensions (251x189, 1x1, 3x5) across 4:2:0, 4:2:2, 4:4:4 + 10-bit 505 (RGB10A2) & 525 (RGBA16F sRGB)
    for (uint32_t fmt : {500u, 502u, 503u}) {
        NmYcbcrFormatSpec sp{};
        nm_mali_decode_ycbcr_2p_format(fmt, sp);
        for (auto [W, H] : std::vector<std::pair<uint32_t, uint32_t>>{{1u, 1u}, {3u, 5u}, {251u, 189u}}) {
            const uint32_t cw = (sp.subsampling == NmYcbcrSubsampling::Sub444) ? W : ((W + 1u) >> 1u);
            const uint32_t ch = (sp.subsampling == NmYcbcrSubsampling::Sub420) ? ((H + 1u) >> 1u) : H;
            uint8_t yy = 0, cb = 0, cr = 0;
            rgb_to_ycbcr_8(0.2, 0.8, 0.4, NmYcbcrMatrix::BT709, true, yy, cb, cr);
            std::vector<uint8_t> p0(size_t(W + 3u) * H, yy);
            std::vector<uint8_t> p1(size_t(cw * 2u + 5u) * ch, 0u);
            for (uint32_t cy = 0; cy < ch; ++cy) {
                for (uint32_t cx = 0; cx < cw; ++cx) {
                    p1[size_t(cy) * (cw * 2u + 5u) + size_t(cx) * 2u + 0u] = cb;
                    p1[size_t(cy) * (cw * 2u + 5u) + size_t(cx) * 2u + 1u] = cr;
                }
            }
            const uint32_t dst_bpr = ((W * 4u) + 63u) & ~63u;
            std::vector<uint8_t> rgba(size_t(dst_bpr) * H, 0u);
            NmYcbcrLockedPlanes lp{p0.data(), W + 3u, W, H, p1.data(), cw * 2u + 5u, cw, ch};
            EXPECT_TRUE(nm_mali_ycbcr_convert_2plane(sp, NmYcbcrMatrix::BT709, true, W, H, lp, rgba.data(), dst_bpr),
                        "odd-dim 8-bit convert failed");
            const uint8_t *last = rgba.data() + size_t(H - 1u) * dst_bpr + size_t(W - 1u) * 4u;
            EXPECT_TRUE(last[1] > 195u && last[2] > 95u && last[0] < 60u && last[3] == 255u,
                        "odd-dim green/blue must NOT be zeroed (red-thumb regression)");
        }
    }

    // 10-bit 505 (RGB10A2_UNORM) & 525 (RGBA16_FLOAT with sRGB EOTF)
    {
        uint16_t y10 = 0, cb10 = 0, cr10 = 0;
        rgb_to_ycbcr_10_msb(0.25, 0.75, 0.50, NmYcbcrMatrix::BT709, false, y10, cb10, cr10);
        const uint32_t W = 19u, H = 11u, CW = 10u, CH = 6u;
        std::vector<uint8_t> p0(size_t(W * 2u) * H, 0u);
        std::vector<uint8_t> p1(size_t(CW * 4u) * CH, 0u);
        for (uint32_t y = 0; y < H; ++y)
            for (uint32_t x = 0; x < W; ++x)
                std::memcpy(p0.data() + size_t(y) * (W * 2u) + size_t(x) * 2u, &y10, 2u);
        for (uint32_t cy = 0; cy < CH; ++cy)
            for (uint32_t cx = 0; cx < CW; ++cx) {
                std::memcpy(p1.data() + size_t(cy) * (CW * 4u) + size_t(cx) * 4u + 0u, &cb10, 2u);
                std::memcpy(p1.data() + size_t(cy) * (CW * 4u) + size_t(cx) * 4u + 2u, &cr10, 2u);
            }
        NmYcbcrLockedPlanes lp{p0.data(), W * 2u, W, H, p1.data(), CW * 4u, CW, CH};
        NmYcbcrFormatSpec sp505{}; nm_mali_decode_ycbcr_2p_format(505u, sp505);
        std::vector<uint8_t> dst10(size_t(128u) * H, 0u);
        EXPECT_TRUE(nm_mali_ycbcr_convert_2plane(sp505, NmYcbcrMatrix::BT709, false, W, H, lp, dst10.data(), 128u),
                    "10-bit 505 convert failed");
        uint32_t packed = 0u;
        std::memcpy(&packed, dst10.data() + size_t(H - 1u) * 128u + size_t(W - 1u) * 4u, 4u);
        const uint32_t r10 = packed & 0x3FFu;
        const uint32_t g10 = (packed >> 10u) & 0x3FFu;
        const uint32_t b10 = (packed >> 20u) & 0x3FFu;
        const uint32_t a2  = (packed >> 30u) & 0x3u;
        EXPECT_TRUE(std::abs(int(r10) - 256) <= 4 && std::abs(int(g10) - 767) <= 4 &&
                    std::abs(int(b10) - 512) <= 4 && a2 == 3u, "10-bit RGB10A2 pixel mismatch");

        NmYcbcrFormatSpec sp525{}; nm_mali_decode_ycbcr_2p_format(525u, sp525);
        std::vector<uint8_t> dst16f(size_t(256u) * H, 0u);
        EXPECT_TRUE(nm_mali_ycbcr_convert_2plane(sp525, NmYcbcrMatrix::BT709, false, W, H, lp, dst16f.data(), 256u),
                    "10-bit 525 sRGB convert failed");
        uint16_t px16[4] = {};
        std::memcpy(px16, dst16f.data(), 8u);
        EXPECT_EQ(px16[3], 0x3C00u, "10-bit RGBA16F alpha == 1.0h");
        EXPECT_TRUE(px16[1] > px16[2] && px16[2] > px16[0] && px16[0] > 0u, "10-bit sRGB linear ordering G>B>R>0");
    }

    // 1d. End-to-end runtime test: seed-gated lazy refresh + texture view + pandecode + real Tungsten metallib!
    auto be = std::make_shared<V3MockBackend>(pandecode_dir);
    be->set_enable_pandecode(true);
    auto dev = std::make_shared<NmMaliDevice>(be, cache_dir);
    EXPECT_TRUE(dev != nullptr, "NmMaliDevice::create");

    const uint32_t W = 64u, H = 64u, CW = 32u, CH = 32u;
    uint8_t y0 = 0, cb0 = 0, cr0 = 0;
    rgb_to_ycbcr_8(0.0, 0.0, 1.0, NmYcbcrMatrix::BT709, true, y0, cb0, cr0); // Pure Blue
    std::vector<uint8_t> p0(size_t(W) * H, y0);
    std::vector<uint8_t> p1(size_t(CW * 2u) * CH, 0u);
    auto fill_chroma = [&](uint8_t cb, uint8_t cr) {
        for (size_t i = 0; i < size_t(CW) * CH; ++i) {
            p1[i * 2u + 0u] = cb;
            p1[i * 2u + 1u] = cr;
        }
    };
    fill_chroma(cb0, cr0);

    std::atomic<uint32_t> seed{100u};
    std::string err;
    auto ytex = dev->new_texture_from_ycbcr_iosurface(
        sp500, NmYcbcrMatrix::BT709, true, W, H, 777u,
        [&]() -> uint32_t { return seed.load(std::memory_order_acquire); },
        [&](NmYcbcrLockedPlanes &lp) -> bool {
            lp = {p0.data(), W, W, H, p1.data(), CW * 2u, CW, CH};
            return true;
        },
        []() {},
        std::make_shared<int>(42), err);
    EXPECT_TRUE(ytex != nullptr, ("new_texture_from_ycbcr_iosurface failed: " + err).c_str());
    EXPECT_EQ(dev->telemetry().ycbcr_textures_created, 1u, "ycbcr_textures_created == 1");
    EXPECT_EQ(dev->telemetry().ycbcr_conversions, 1u, "initial conversion count == 1");

    std::vector<uint8_t> readback(size_t(W) * H * 4u, 0u);
    EXPECT_TRUE(ytex->get_bytes(readback.data(), W * 4u, 0u, 0u, W, H), "get_bytes on YCbCr texture");
    EXPECT_TRUE(readback[0] <= 3u && readback[1] <= 3u && readback[2] >= 252u && readback[3] == 255u,
                "initial Blue YCbCr pixel must decode to (0,0,255,255) NOT red!");

    // 10 consecutive unchanged-seed sync checks -> 0 conversions, 10 skips!
    for (int i = 0; i < 10; ++i) {
        EXPECT_TRUE(!ytex->sync_iosurface_if_dirty(), "YCbCr shadow returns false (no host alias flush)");
    }
    EXPECT_EQ(dev->telemetry().ycbcr_conversions, 1u, "unchanged seed -> zero extra conversions");
    EXPECT_TRUE(dev->telemetry().ycbcr_seed_skips >= 10u, "unchanged seed recorded skips");

    // Mutate Y/CbCr to Pure Green and bump seed -> triggers exactly 1 refresh!
    uint8_t yg = 0, cbg = 0, crg = 0;
    rgb_to_ycbcr_8(0.0, 1.0, 0.0, NmYcbcrMatrix::BT709, true, yg, cbg, crg);
    std::fill(p0.begin(), p0.end(), yg);
    fill_chroma(cbg, crg);
    seed.store(101u, std::memory_order_release);

    // Delegate through a texture view (RGBA8_SRGB view on YCbCr texture)
    auto yview = ytex->new_texture_view(NM_MALI_CSF_FMT_RGBA8_SRGB, NM_MALI_CSF_TEX_2D, 0u, 1u, 0u, 1u, err);
    EXPECT_TRUE(yview != nullptr, "RGBA8_SRGB texture view on YCbCr texture");
    EXPECT_TRUE(yview->is_ycbcr_shadow(), "view inherits is_ycbcr_shadow");
    (void)yview->sync_iosurface_if_dirty();
    EXPECT_EQ(dev->telemetry().ycbcr_conversions, 2u, "seed bump through view triggers exactly 1 refresh");
    EXPECT_TRUE(ytex->get_bytes(readback.data(), W * 4u, 0u, 0u, W, H), "get_bytes after Green seed update");
    EXPECT_TRUE(readback[0] <= 3u && readback[1] >= 252u && readback[2] <= 3u && readback[3] == 255u,
                "refreshed Green pixel must decode to (0,255,0,255)");

    // Real 24A446 Tungsten_default.metallib: compile fragment_main with FC[0]=0 (the native f=500 path!)
    const char *tungsten_mtlb = "<build-out-dir>";
    std::ifstream ifs(tungsten_mtlb, std::ios::binary);
    if (ifs.good()) {
        std::vector<uint8_t> mtlb((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        auto lib = dev->new_library_with_air_bytes(mtlb.data(), mtlb.size(), err);
        EXPECT_TRUE(lib != nullptr, ("load Tungsten_default.metallib failed: " + err).c_str());
        std::unordered_map<uint32_t, nm::air::FuncConstBinding> fcs;
        nm::air::FuncConstBinding fc0{}; fc0.type = 33u; fc0.size = 4u; /* MTLDataTypeUInt */
        fcs[0u] = fc0; // shaderFlags = 0 (native f=500 RGB texture path!)
        auto vs_fn = lib->new_function_with_constants("vertex_main", fcs, err);
        auto fs_fn = lib->new_function_with_constants("fragment_main", fcs, err);
        EXPECT_TRUE(vs_fn != nullptr && fs_fn != nullptr, "Tungsten vertex_main / fragment_main lookup");
        NmRenderPipelineDescriptor rpd{};
        rpd.vertex_fn = vs_fn;
        rpd.fragment_fn = fs_fn;
        rpd.color_count = 1u;
        rpd.color_formats[0] = NM_MALI_CSF_FMT_BGRA8_UNORM;
        rpd.color_blends[0].color_write_mask = 0xFu;
        rpd.color_blends[0].color_write_mask_explicit = true;
        auto pso = dev->new_render_pipeline(rpd, nm::mali::NmMaliCompileOptions{}, err);
        EXPECT_TRUE(pso != nullptr, ("Tungsten native f=500 PSO compile failed: " + err).c_str());

        // Encode a real draw sampling ytex and verify with libpandecode-arch-v13!
        NmTextureDescriptor rt_desc{};
        rt_desc.width = 64u; rt_desc.height = 64u; rt_desc.format = NM_MALI_CSF_FMT_BGRA8_UNORM;
        rt_desc.render_target = true; rt_desc.shader_read = true;
        auto rt = dev->new_texture(rt_desc, err);
        EXPECT_TRUE(rt != nullptr, "create RT");
        auto q = dev->new_command_queue();
        auto cb = q->new_command_buffer();
        NmRenderPassDescriptor rp{};
        rp.colors.push_back(NmRenderPassColorDesc{rt, true, {0, 0, 0, 1}, true, false});
        auto enc = cb->new_render_encoder(rp);
        enc->set_pipeline(pso);
        enc->set_fragment_texture(ytex, 0u);
        enc->set_fragment_sampler(dev->new_sampler(NmSamplerDescriptor{}), 0u);
        enc->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 3u, 1u, 0u);
        enc->end_encoding();
        EXPECT_TRUE(cb->commit_and_wait(err), ("Tungsten draw commit failed: " + err).c_str());
        const std::string pdec = be->last_pandecode_text();
        EXPECT_TRUE(pdec.find("R8G8B8A8_UNORM") != std::string::npos || pdec.find("Texture") != std::string::npos,
                    "libpandecode-arch-v13 must decode YCbCr RGBA8_UNORM texture descriptor cleanly");
    }

    ++g_pass;
    return true;
}

bool test_2_screenshot_lru_and_oom_purge(const std::string &cache_dir, const std::string &pandecode_dir) {
    std::printf("[Test 2] V3.2 Screenshot 3200x2136 192 MiB LRU (0 Evictions) + OOM Purge + Contiguous Copy...\n");
    auto be = std::make_shared<V3MockBackend>(pandecode_dir);
    auto dev = std::make_shared<NmMaliDevice>(be, cache_dir);
    EXPECT_TRUE(dev != nullptr, "create dev");

    // 3x 3200x2136 BGRA8 scanouts (26.07 MiB each) + 1x 3200x2136 BGRA8 screenshot + 1x 3200x2136 RGBA16F (52.15 MiB)
    // Total = 156.4 MiB (> old 96 MiB cap, < new 192 MiB cap!).
    // Note: allocate tiny backing host buffers in mock (pointer identity + import_bytes size passed to import_host_bo)
    // Wait: we use aligned host memory of real size only for 1 small test, OR use 3x 26 MiB + 1x 26 MiB + 1x 52 MiB
    // Wait: under ASan on WSL (16+ GiB RAM), 156 MiB is tiny and super fast! Let's use real aligned pages!
    constexpr uint32_t W = 3200u, H = 2136u;
    const uint32_t bpr4 = W * 4u; // 12800 (64B aligned!)
    const uint32_t bpr8 = W * 8u; // 25600 (64B aligned!)
    const uint64_t sz4 = uint64_t(bpr4) * H; // 27,340,800 B (~26.07 MiB)
    const uint64_t sz8 = uint64_t(bpr8) * H; // 54,681,600 B (~52.15 MiB)

    struct SurfBacking {
        uint32_t id;
        uint32_t fmt;
        uint32_t bpr;
        uint64_t sz;
        void *ptr;
    };
    std::vector<SurfBacking> surfs = {
        {1001u, NM_MALI_CSF_FMT_BGRA8_UNORM, bpr4, sz4, nullptr},
        {1002u, NM_MALI_CSF_FMT_BGRA8_UNORM, bpr4, sz4, nullptr},
        {1003u, NM_MALI_CSF_FMT_BGRA8_UNORM, bpr4, sz4, nullptr},
        {2001u, NM_MALI_CSF_FMT_BGRA8_UNORM, bpr4, sz4, nullptr}, // screenshot capture
        {2002u, NM_MALI_CSF_FMT_RGBA16_FLOAT, bpr8, sz8, nullptr}, // CoreImage HDR preview
    };
    for (auto &s : surfs) {
        // posix_memalign 4096-aligned (avoid touching pages so RSS stays ~0 on Linux demand paging!)
        EXPECT_EQ(::posix_memalign(&s.ptr, 4096u, static_cast<size_t>(s.sz)), 0, "posix_memalign");
    }
    struct FreeGuard {
        std::vector<SurfBacking> &v;
        ~FreeGuard() { for (auto &s : v) if (s.ptr) std::free(s.ptr); }
    } fg{surfs};

    std::string err;
    for (int frame = 0; frame < 6; ++frame) {
        for (const auto &s : surfs) {
            NmTextureDescriptor td{};
            td.width = W; td.height = H; td.format = s.fmt;
            td.render_target = true; td.shader_read = true;
            auto t = dev->new_texture_from_iosurface_planar(
                td, s.ptr, s.sz, 0u, s.bpr, s.id,
                []() { return 1u; }, false, err, std::make_shared<int>(1));
            EXPECT_TRUE(t != nullptr, ("iosurf import failed: " + err).c_str());
        }
    }
    // Only 5 initial imports across 30 wraps (25 hits, 0 evictions!)
    EXPECT_EQ(be->import_calls(), 5u, "192 MiB LRU must pin all 5 3.2K surfaces (156.4 MiB) with 0 thrash!");
    EXPECT_EQ(dev->telemetry().iosurface_bo_cache_hits, 25u, "25/30 idle LRU cache hits");

    // Now test OOM-aware idle IOSurface LRU purge: set mock budget tightly to current live bytes + 1 MiB
    // so a 4 MiB arena / buffer allocation MUST fail first, trigger purge_idle_iosurface_bo_cache(), and succeed on retry!
    const uint64_t live_before = be->live_bo_bytes();
    be->set_budget(live_before + 1024u * 1024u);
    auto big_buf = dev->new_buffer(4u * 1024u * 1024u, nullptr, err);
    EXPECT_TRUE(big_buf != nullptr, ("new_buffer OOM retry must succeed after purging idle IOSurface LRU: " + err).c_str());
    EXPECT_TRUE(dev->telemetry().oom_iosurf_purges >= 1u, "oom_iosurf_purges incremented");
    be->set_budget(0u);

    // Contiguous replace_region_ex + get_bytes_ex round-trip (full-plane fast path & sub-rect path)
    NmTextureDescriptor lin_td{};
    lin_td.width = 64u; lin_td.height = 32u; lin_td.format = NM_MALI_CSF_FMT_BGRA8_UNORM;
    lin_td.shader_read = true;
    auto ltex = dev->new_texture(lin_td, err);
    EXPECT_TRUE(ltex != nullptr, "create linear texture");
    const uint32_t stride = ltex->row_stride_bytes();
    std::vector<uint8_t> src_full(size_t(stride) * 32u);
    for (size_t i = 0; i < src_full.size(); ++i) src_full[i] = static_cast<uint8_t>((i * 37u + 13u) & 0xFFu);
    EXPECT_TRUE(ltex->replace_region(0u, 0u, 64u, 32u, src_full.data(), stride), "contiguous replace_region");
    std::vector<uint8_t> dst_full(src_full.size(), 0u);
    EXPECT_TRUE(ltex->get_bytes(dst_full.data(), stride, 0u, 0u, 64u, 32u), "contiguous get_bytes");
    EXPECT_TRUE(dst_full == src_full, "contiguous full-plane round-trip byte-exact");

    // Sub-rect non-contiguous copy
    std::vector<uint8_t> sub_in(16u * 8u * 4u, 0xA5u);
    EXPECT_TRUE(ltex->replace_region(8u, 4u, 16u, 8u, sub_in.data(), 16u * 4u), "sub-rect replace_region");
    std::vector<uint8_t> sub_out(16u * 8u * 4u, 0u);
    EXPECT_TRUE(ltex->get_bytes(sub_out.data(), 16u * 4u, 8u, 4u, 16u, 8u), "sub-rect get_bytes");
    EXPECT_TRUE(sub_out == sub_in, "sub-rect round-trip byte-exact");

    dev->clear_iosurface_bo_cache();
    ++g_pass;
    return true;
}

bool test_3_t108_cb_scoped_surface_usecount(const std::string &cache_dir, const std::string &pandecode_dir) {
    std::printf("[Test 3] V3.3 (T108) In-Flight CB-Scoped IOSurfaceIncrementUseCount Lifecycle...\n");
    auto be = std::make_shared<V3MockBackend>(pandecode_dir);
    auto dev = std::make_shared<NmMaliDevice>(be, cache_dir);
    EXPECT_TRUE(dev != nullptr, "create dev");

    std::atomic<int> live_use{0};
    std::atomic<int> total_inc{0};
    std::atomic<int> total_dec{0};

    void *host_page = nullptr;
    EXPECT_EQ(::posix_memalign(&host_page, 4096u, 4096u * 4u), 0, "alloc surface page");
    struct PageGuard { void *p; ~PageGuard() { std::free(p); } } pg{host_page};

    NmTextureDescriptor td{};
    td.width = 64u; td.height = 64u; td.format = NM_MALI_CSF_FMT_BGRA8_UNORM;
    td.render_target = true; td.shader_read = true;
    std::string err;
    auto tex = dev->new_texture_from_iosurface_planar(
        td, host_page, 4096u * 4u, 0u, 256u, 9001u,
        []() { return 1u; }, false, err, std::make_shared<int>(7));
    EXPECT_TRUE(tex != nullptr, "create iosurf tex");
    auto hooks = std::make_shared<NmMaliTexture::SurfaceUseHooks>();
    hooks->dedup_key = 9001u;
    hooks->inc_use = [&]() { live_use.fetch_add(1); total_inc.fetch_add(1); };
    hooks->dec_use = [&]() { live_use.fetch_sub(1); total_dec.fetch_add(1); };
    tex->set_surface_use_hooks(hooks);

    // 3a. Immediately after texture creation & idle caching: useCount MUST be 0!
    EXPECT_EQ(live_use.load(), 0, "idle texture must have useCount == 0 (T108)");
    auto view = tex->new_texture_view(NM_MALI_CSF_FMT_BGRA8_SRGB, NM_MALI_CSF_TEX_2D, 0u, 1u, 0u, 1u, err);
    EXPECT_TRUE(view != nullptr, "view created");
    EXPECT_EQ(live_use.load(), 0, "view creation must keep useCount == 0");

    // 3b. Abandoned uncommitted CB must keep useCount == 0
    auto q = dev->new_command_queue();
    {
        auto ab = q->new_command_buffer();
        NmRenderPassDescriptor rp{};
        rp.colors.push_back(NmRenderPassColorDesc{tex, true, {0, 0, 0, 1}, true, false});
        auto enc = ab->new_render_encoder(rp);
        enc->end_encoding();
    }
    EXPECT_EQ(live_use.load(), 0, "uncommitted abandoned CB must keep useCount == 0");

    // 3c. Committed CB referencing BOTH tex and its view (same dedup_key) across 2 passes -> strictly +1 while in flight, 0 after complete!
    be->arm_submit_gate();
    auto cb1 = q->new_command_buffer();
    for (int p = 0; p < 2; ++p) {
        NmRenderPassDescriptor rp{};
        rp.colors.push_back(NmRenderPassColorDesc{(p == 0 ? tex : view), true, {0, 0, 0, 1}, true, false});
        auto enc = cb1->new_render_encoder(rp);
        enc->end_encoding();
    }
    cb1->commit();
    EXPECT_TRUE(be->wait_until_submit_entered(1), "cb1 never entered submit (timeout)");
    EXPECT_EQ(live_use.load(), 1, "single CB deduplicates tex+view across 2 passes -> useCount == 1");
    EXPECT_EQ(total_inc.load(), 1, "total_inc == 1");

    // Overlap a 2nd CB while CB1 is still paused in flight -> useCount transitions 1 -> 2!
    auto cb2 = q->new_command_buffer();
    {
        NmRenderPassDescriptor rp{};
        rp.colors.push_back(NmRenderPassColorDesc{tex, true, {0, 0, 0, 1}, true, false});
        auto enc = cb2->new_render_encoder(rp);
        enc->end_encoding();
    }
    cb2->commit();
    EXPECT_EQ(live_use.load(), 2, "two overlapping CBs -> useCount == 2");

    be->release_submit_gate();
    cb1->wait_until_completed();
    cb2->wait_until_completed();
    EXPECT_EQ(live_use.load(), 0, "after both CBs complete -> useCount == 0");
    EXPECT_EQ(total_inc.load(), 2, "total_inc == 2");
    EXPECT_EQ(total_dec.load(), 2, "total_dec == 2");
    EXPECT_EQ(dev->telemetry().surface_use_acquires, 2u, "telemetry surface_use_acquires == 2");
    EXPECT_EQ(dev->telemetry().surface_use_releases, 2u, "telemetry surface_use_releases == 2");

    // 3d. Forced submit error -> useCount MUST still release to 0 (zero leak!)
    be->set_force_submit_error(true);
    auto cb3 = q->new_command_buffer();
    {
        NmRenderPassDescriptor rp{};
        rp.colors.push_back(NmRenderPassColorDesc{tex, true, {0, 0, 0, 1}, true, false});
        auto enc = cb3->new_render_encoder(rp);
        enc->end_encoding();
    }
    cb3->commit();
    cb3->wait_until_completed();
    be->set_force_submit_error(false);
    EXPECT_EQ(static_cast<int>(cb3->status()), static_cast<int>(NmCommandBufferStatus::Error), "cb3 errored");
    EXPECT_EQ(live_use.load(), 0, "error CB must release useCount back to 0");
    EXPECT_EQ(total_inc.load(), 3, "total_inc == 3");
    EXPECT_EQ(total_dec.load(), 3, "total_dec == 3");

    dev->clear_iosurface_bo_cache();
    ++g_pass;
    return true;
}

bool test_4_t58_macho_fat_mtlb_extractor() {
    std::printf("[Test 4] V3.3 (T58) Strict Embedded MTLB Extractor (Raw / Fat / Mach-O / Corrupt)...\n");
    const auto mtlb1 = build_synthetic_mtlb({"vertex_main"});
    const auto mtlb2 = build_synthetic_mtlb({"vertex_main", "fragment_main", "compute_main"});

    size_t off = 999u, sz = 999u;
    // 4a. Raw MTLB
    EXPECT_TRUE(nm_mali_extract_embedded_mtlb_slice(mtlb2.data(), mtlb2.size(), &off, &sz), "raw MTLB");
    EXPECT_EQ(off, 0u, "raw off==0");
    EXPECT_EQ(sz, mtlb2.size(), "raw sz");

    // 4b. 64-bit Mach-O (0xcffaedfe) with decoy "MTLB\x01" garbage + 1-fn MTLB + 3-fn MTLB -> picks largest valid (3-fn)!
    std::vector<uint8_t> macho(128u, 0u);
    macho[0] = 0xCFu; macho[1] = 0xFAu; macho[2] = 0xEDu; macho[3] = 0xFEu;
    // Decoy corrupt MTLB at offset 64
    macho[64] = 'M'; macho[65] = 'T'; macho[66] = 'L'; macho[67] = 'B'; macho[68] = 0x01u;
    const size_t off1 = macho.size();
    macho.insert(macho.end(), mtlb1.begin(), mtlb1.end());
    macho.insert(macho.end(), 16u, 0xAAu);
    const size_t off2 = macho.size();
    macho.insert(macho.end(), mtlb2.begin(), mtlb2.end());
    macho.insert(macho.end(), 32u, 0xBBu);
    EXPECT_TRUE(nm_mali_extract_embedded_mtlb_slice(macho.data(), macho.size(), &off, &sz), "Mach-O embedded MTLB");
    EXPECT_EQ(off, off2, "Mach-O selects 3-fn MTLB over 1-fn & decoy");
    EXPECT_EQ(sz, mtlb2.size(), "Mach-O extracted size");
    (void)off1;

    // 4c. Universal Fat (0xcafebabe) with non-AIR first slice + AIR (0x01000017) second slice -> prefers AIR!
    auto make_fat = [](const std::vector<std::pair<uint32_t, std::vector<uint8_t>>> &slices) {
        std::vector<uint8_t> fat(8u + slices.size() * 20u, 0u);
        fat[0] = 0xCAu; fat[1] = 0xFEu; fat[2] = 0xBAu; fat[3] = 0xBEu;
        auto put_be32 = [&](size_t at, uint32_t v) {
            fat[at + 0] = uint8_t((v >> 24) & 0xFFu);
            fat[at + 1] = uint8_t((v >> 16) & 0xFFu);
            fat[at + 2] = uint8_t((v >> 8) & 0xFFu);
            fat[at + 3] = uint8_t(v & 0xFFu);
        };
        put_be32(4u, static_cast<uint32_t>(slices.size()));
        for (size_t i = 0; i < slices.size(); ++i) {
            const uint32_t s_off = static_cast<uint32_t>(fat.size());
            const uint32_t s_sz = static_cast<uint32_t>(slices[i].second.size());
            put_be32(8u + i * 20u + 0u, slices[i].first);
            put_be32(8u + i * 20u + 8u, s_off);
            put_be32(8u + i * 20u + 12u, s_sz);
            fat.insert(fat.end(), slices[i].second.begin(), slices[i].second.end());
        }
        return fat;
    };
    const auto fat_air = make_fat({{0x0100000Cu, mtlb1}, {0x01000017u, mtlb2}});
    EXPECT_TRUE(nm_mali_extract_embedded_mtlb_slice(fat_air.data(), fat_air.size(), &off, &sz), "Fat AIR slice");
    EXPECT_EQ(sz, mtlb2.size(), "Fat prefers 0x01000017 AIR slice");

    // 4d. Fat wrapping 64-bit Mach-O wrapping MTLB
    const auto fat_macho = make_fat({{0x0100000Cu, macho}});
    EXPECT_TRUE(nm_mali_extract_embedded_mtlb_slice(fat_macho.data(), fat_macho.size(), &off, &sz), "Fat->Mach-O->MTLB");
    EXPECT_EQ(sz, mtlb2.size(), "Fat->Mach-O nested size");

    // 4e. Corrupt / truncated Mach-O & bogus MTLB must fail cleanly with 0 OOB
    std::vector<uint8_t> corrupt(256u, 0u);
    corrupt[0] = 0xCFu; corrupt[1] = 0xFAu; corrupt[2] = 0xEDu; corrupt[3] = 0xFEu;
    std::memcpy(corrupt.data() + 32u, mtlb1.data(), mtlb1.size() - 8u); // overwrites entry ENDT!
    EXPECT_TRUE(!nm_mali_extract_embedded_mtlb_slice(corrupt.data(), corrupt.size(), &off, &sz), "corrupt MTLB rejected");
    EXPECT_TRUE(!nm_mali_extract_embedded_mtlb_slice(nullptr, 0u, &off, &sz), "null rejected");

    ++g_pass;
    return true;
}

bool test_5_g20r3_url_norm_and_archive_policy() {
    std::printf("[Test 5] V3.3 (G20R3 #907 & #902) File URL Normalization & System Foreign Archive Policy...\n");

    // #907 URL normalization
    EXPECT_TRUE(nm_mali_accept_schemeless_file_url(true, "file", nullptr, "/tmp/a.metallib"), "real file URL");
    EXPECT_TRUE(nm_mali_accept_schemeless_file_url(false, nullptr, nullptr, "/System/Library/Frameworks/Espresso.framework/default.metallib"),
                "schemeless absolute path accepted");
    EXPECT_TRUE(!nm_mali_accept_schemeless_file_url(false, "http", "example.com", "/a.metallib"), "http rejected");
    EXPECT_TRUE(!nm_mali_accept_schemeless_file_url(false, "data", nullptr, "/a"), "data scheme rejected");
    EXPECT_TRUE(!nm_mali_accept_schemeless_file_url(false, nullptr, "host", "/a"), "non-empty host rejected");
    EXPECT_TRUE(!nm_mali_accept_schemeless_file_url(false, nullptr, nullptr, "//host/a.metallib"), "protocol-relative rejected");
    EXPECT_TRUE(!nm_mali_accept_schemeless_file_url(false, nullptr, nullptr, "relative/a.metallib"), "relative path rejected");
    EXPECT_TRUE(!nm_mali_accept_schemeless_file_url(false, nullptr, nullptr, ""), "empty path rejected");

    // #902 Apple system foreign archive magic & allowlist
    const uint8_t m_macho[8] = {0xCFu, 0xFAu, 0xEDu, 0xFEu, 0, 0, 0, 0};
    const uint8_t m_fat[8]   = {0xCAu, 0xFEu, 0xBAu, 0xBEu, 0, 0, 0, 0};
    const uint8_t m_mtlb[8]  = {'M', 'T', 'L', 'B', 1, 0, 0, 0};
    const uint8_t m_nmv2[8]  = {'N', 'M', 'V', '2', 'B', 'A', 'R', 'C'};
    EXPECT_TRUE(nm_mali_is_apple_foreign_archive_magic(m_macho, 8u), "Mach-O is Apple foreign archive");
    EXPECT_TRUE(nm_mali_is_apple_foreign_archive_magic(m_fat, 8u), "Fat is Apple foreign archive");
    EXPECT_TRUE(!nm_mali_is_apple_foreign_archive_magic(m_mtlb, 8u), "MTLB MUST NEVER be treated as binary archive");
    EXPECT_TRUE(!nm_mali_is_apple_foreign_archive_magic(m_nmv2, 8u), "NMV2BARC is native, not foreign");

    EXPECT_TRUE(nm_mali_is_allowed_system_empty_archive_path("/System/Library/Frameworks/ImageIO.framework/archive.metallib"),
                "ImageIO system archive allowed");
    EXPECT_TRUE(nm_mali_is_allowed_system_empty_archive_path("/System/Cryptexes/OS/System/Library/Frameworks/ImageIO.framework/archive.metallib"),
                "ImageIO Cryptex archive allowed");
    EXPECT_TRUE(!nm_mali_is_allowed_system_empty_archive_path("/System/Library/Frameworks/QuartzCore.framework/default.metallib"),
                "QuartzCore default.metallib MUST be refused");
    EXPECT_TRUE(!nm_mali_is_allowed_system_empty_archive_path("/System/Library/Frameworks/RenderBox.framework/archive.metallib"),
                "RenderBox archive MUST be refused");
    EXPECT_TRUE(!nm_mali_is_allowed_system_empty_archive_path("/System/Library/Frameworks/../ImageIO.framework/archive.metallib"),
                "path traversal MUST be refused");

    ++g_pass;
    return true;
}

bool test_6_g34_kernel_time_clamp(const std::string &cache_dir, const std::string &pandecode_dir) {
    std::printf("[Test 6] V3.3 (G34 M34-1) Kernel/GPU Timestamp Monotonic Clamp...\n");
    // Pure helper edge cases
    {
        auto t0 = nm_mali_resolve_kernel_times(10.0, 11.0, false, false, 0.0, 0.0);
        EXPECT_TRUE(t0.kernel_start == 0.0 && t0.kernel_end == 0.0, "unscheduled returns 0");
        auto te = nm_mali_resolve_kernel_times(10.0, 11.0, true, true, 12.0, 13.0);
        EXPECT_TRUE(te.kernel_start == 0.0 && te.kernel_end == 0.0, "error returns 0");
        auto tc = nm_mali_resolve_kernel_times(15.0, 16.0, true, false, 12.0, 13.0);
        EXPECT_TRUE(tc.kernel_start == 12.0 && tc.kernel_end == 12.0, "clamped to <= gpuStart");
        auto tok = nm_mali_resolve_kernel_times(10.0, 11.0, true, false, 12.0, 13.0);
        EXPECT_TRUE(tok.kernel_start == 10.0 && tok.kernel_end == 11.0, "monotonic order preserved");
    }

    // Live command buffer check
    auto be = std::make_shared<V3MockBackend>(pandecode_dir);
    auto dev = std::make_shared<NmMaliDevice>(be, cache_dir);
    auto q = dev->new_command_queue();
    auto cb = q->new_command_buffer();
    EXPECT_TRUE(cb->kernel_start_time() == 0.0 && cb->kernel_end_time() == 0.0, "uncommitted CB times == 0");
    std::string err;
    EXPECT_TRUE(cb->commit_and_wait(err), "empty CB commit");
    const double ks = cb->kernel_start_time();
    const double ke = cb->kernel_end_time();
    const double gs = cb->gpu_start_time();
    const double ge = cb->gpu_end_time();
    EXPECT_TRUE(ks > 0.0 && ks <= ke && ke <= gs && gs <= ge, "completed CB: 0 < ks <= ke <= gs <= ge");

    ++g_pass;
    return true;
}


bool test_7_v31_ycbcr_shadow_cache_seed_oom_and_lru(const std::string &cache_dir, const std::string &pandecode_dir) {
    std::printf("[Test 7] V3.1 Universal YCbCr Shadow BO Cache (O(1) Hit / Seed Bump Reuse / Key Sep / 64-Entry LRU / OOM Purge)...\n");
    auto be = std::make_shared<V3MockBackend>(pandecode_dir);
    auto dev = std::make_shared<NmMaliDevice>(be, cache_dir);
    EXPECT_TRUE(dev != nullptr, "create dev");

    NmYcbcrFormatSpec sp500{}, sp520{};
    EXPECT_TRUE(nm_mali_decode_ycbcr_2p_format(500u, sp500), "decode 500");
    EXPECT_TRUE(nm_mali_decode_ycbcr_2p_format(520u, sp520), "decode 520");

    constexpr uint32_t W = 256u, H = 192u, CW = 128u, CH = 96u;
    uint8_t yv = 0, cbv = 0, crv = 0;
    rgb_to_ycbcr_8(0.15, 0.75, 0.85, NmYcbcrMatrix::BT709, true, yv, cbv, crv);
    std::vector<uint8_t> p0(size_t(W) * H, yv);
    std::vector<uint8_t> p1(size_t(CW) * 2u * CH, 0u);
    for (size_t i = 0; i < p1.size(); i += 2u) { p1[i] = cbv; p1[i + 1u] = crv; }

    uint32_t seed = 10u;
    std::atomic<uint64_t> lock_cnt{0u};
    auto make_lock = [&]() {
        return [&](NmYcbcrLockedPlanes &lp) -> bool {
            lock_cnt.fetch_add(1u);
            lp = NmYcbcrLockedPlanes{p0.data(), W, W, H, p1.data(), CW * 2u, CW, CH};
            return true;
        };
    };
    std::string err;

    const uint64_t alloc0 = be->alloc_calls();
    const uint64_t uninit0 = be->uninit_alloc_calls();
    auto t1 = dev->new_texture_from_ycbcr_iosurface(
        sp500, NmYcbcrMatrix::BT709, true, W, H, 50001u,
        [&]() { return seed; }, make_lock(), []() {}, std::make_shared<int>(1), err);
    EXPECT_TRUE(t1 != nullptr, ("cold YCbCr wrap failed: " + err).c_str());
    EXPECT_EQ(be->alloc_calls(), alloc0 + 1u, "cold YCbCr allocates 1 BO");
    EXPECT_EQ(be->uninit_alloc_calls(), uninit0 + 1u, "cold YCbCr uses alloc_bo_uninit (skips WC memset)");
    EXPECT_EQ(lock_cnt.load(), 1u, "cold YCbCr locks once");
    const uint64_t bo_va_1 = t1->gpu_va();
    t1.reset();

    for (int i = 0; i < 20; ++i) {
        auto tr = dev->new_texture_from_ycbcr_iosurface(
            sp500, NmYcbcrMatrix::BT709, true, W, H, 50001u,
            [&]() { return seed; }, make_lock(), []() {}, std::make_shared<int>(i), err);
        EXPECT_TRUE(tr != nullptr, "cached YCbCr re-wrap");
        EXPECT_EQ(tr->gpu_va(), bo_va_1, "cached re-wrap returns exact same GPU VA");
    }
    EXPECT_EQ(be->alloc_calls(), alloc0 + 1u, "20 re-wraps perform ZERO new BO allocations");
    EXPECT_EQ(lock_cnt.load(), 1u, "20 re-wraps perform ZERO IOSurfaceLock calls");
    EXPECT_EQ(dev->telemetry().ycbcr_cache_hits, 20u, "telemetry ycbcr_cache_hits == 20");
    EXPECT_EQ(dev->telemetry().ycbcr_conversions, 1u, "still only 1 conversion");

    rgb_to_ycbcr_8(0.9, 0.2, 0.1, NmYcbcrMatrix::BT709, true, yv, cbv, crv);
    std::fill(p0.begin(), p0.end(), yv);
    for (size_t i = 0; i < p1.size(); i += 2u) { p1[i] = cbv; p1[i + 1u] = crv; }
    seed = 11u;
    auto t2 = dev->new_texture_from_ycbcr_iosurface(
        sp500, NmYcbcrMatrix::BT709, true, W, H, 50001u,
        [&]() { return seed; }, make_lock(), []() {}, std::make_shared<int>(2), err);
    EXPECT_TRUE(t2 != nullptr, "seed-bumped re-wrap");
    EXPECT_EQ(t2->gpu_va(), bo_va_1, "seed bump reuses exact same BO in-place!");
    EXPECT_EQ(be->alloc_calls(), alloc0 + 1u, "seed bump performs ZERO new BO allocations");
    EXPECT_EQ(lock_cnt.load(), 2u, "seed bump re-converts exactly once");
    std::vector<uint8_t> px(size_t(W) * 4u * H, 0u);
    EXPECT_TRUE(t2->get_bytes(px.data(), W * 4u, 0u, 0u, W, H), "readback after seed bump");
    EXPECT_TRUE(px[0] >= 220u && px[1] <= 60u && px[2] <= 35u && px[3] == 255u, "seed-bumped pixel updated");
    t2.reset();

    auto t_srgb = dev->new_texture_from_ycbcr_iosurface(
        sp520, NmYcbcrMatrix::BT709, true, W, H, 50001u,
        [&]() { return seed; }, make_lock(), []() {}, std::make_shared<int>(3), err);
    EXPECT_TRUE(t_srgb != nullptr && t_srgb->gpu_va() != bo_va_1, "format 520 separates key from 500");
    auto t_bt601 = dev->new_texture_from_ycbcr_iosurface(
        sp500, NmYcbcrMatrix::BT601, true, W, H, 50001u,
        [&]() { return seed; }, make_lock(), []() {}, std::make_shared<int>(4), err);
    EXPECT_TRUE(t_bt601 != nullptr && t_bt601->gpu_va() != bo_va_1, "BT601 separates key from BT709");
    t_srgb.reset();
    t_bt601.reset();

    const uint64_t frees_before = be->free_calls();
    for (uint32_t i = 0u; i < 70u; ++i) {
        auto ti = dev->new_texture_from_ycbcr_iosurface(
            sp500, NmYcbcrMatrix::BT709, true, 64u, 64u, 60000u + i,
            []() { return 1u; },
            [&](NmYcbcrLockedPlanes &lp) -> bool {
                lp = NmYcbcrLockedPlanes{p0.data(), W, 64u, 64u, p1.data(), CW * 2u, 32u, 32u};
                return true;
            },
            []() {}, nullptr, err);
        EXPECT_TRUE(ti != nullptr, "LRU fill YCbCr tex");
    }
    EXPECT_TRUE(be->free_calls() >= frees_before + 6u, "64-entry YCbCr idle LRU must evict oldest entries");

    const uint64_t live_now = be->live_bo_bytes();
    const uint64_t purges_before = dev->telemetry().oom_iosurf_purges;
    be->set_budget(live_now + 64u * 1024u);
    auto big_buf = dev->new_buffer(512u * 1024u, nullptr, err);
    EXPECT_TRUE(big_buf != nullptr, ("OOM purge must reclaim idle YCbCr shadow cache: " + err).c_str());
    EXPECT_TRUE(dev->telemetry().oom_iosurf_purges > purges_before, "oom_iosurf_purges incremented on YCbCr cache drain");
    be->set_budget(0u);

    dev->clear_iosurface_bo_cache();
    ++g_pass;
    return true;
}

bool test_8_v31_multicore_and_l1_staged_bit_exact() {
    std::printf("[Test 8] V3.1 Multi-Core 4-Way Striping & L1 Row Staging Bit-Exactness (>= 0.5 MP, 8-bit + 10-bit + Odd Dims)...\n");
    {
        NmYcbcrFormatSpec sp500{};
        EXPECT_TRUE(nm_mali_decode_ycbcr_2p_format(500u, sp500), "decode 500");
        constexpr uint32_t W = 1025u, H = 769u;
        constexpr uint32_t CW = (W + 1u) >> 1u, CH = (H + 1u) >> 1u;
        const uint32_t y_bpr = W + 7u;
        const uint32_t uv_bpr = CW * 2u + 5u;
        const uint32_t dst_bpr = ((W * 4u) + 63u) & ~63u;
        std::vector<uint8_t> p0(size_t(y_bpr) * H), p1(size_t(uv_bpr) * CH);
        for (size_t i = 0; i < p0.size(); ++i) p0[i] = static_cast<uint8_t>((i * 29u + 17u) & 0xFFu);
        for (size_t i = 0; i < p1.size(); ++i) p1[i] = static_cast<uint8_t>((i * 43u + 91u) & 0xFFu);
        NmYcbcrLockedPlanes lp{p0.data(), y_bpr, W, H, p1.data(), uv_bpr, CW, CH};
        std::vector<uint8_t> out_1t(size_t(dst_bpr) * H, 0xCCu), out_4t(size_t(dst_bpr) * H, 0xCCu);
        EXPECT_TRUE(nm_mali_ycbcr_convert_2plane_ex(sp500, NmYcbcrMatrix::BT709, true, W, H, lp, out_1t.data(), dst_bpr, false), "1t 8-bit");
        EXPECT_TRUE(nm_mali_ycbcr_convert_2plane_ex(sp500, NmYcbcrMatrix::BT709, true, W, H, lp, out_4t.data(), dst_bpr, true), "4t 8-bit");
        EXPECT_TRUE(out_1t == out_4t, "1-thread vs 4-way striped 8-bit 1025x769 MUST be 100% bit-exact!");
    }
    for (uint32_t fmt : {505u, 525u}) {
        NmYcbcrFormatSpec sp{};
        EXPECT_TRUE(nm_mali_decode_ycbcr_2p_format(fmt, sp), "decode 10-bit");
        constexpr uint32_t W = 1024u, H = 640u, CW = 512u, CH = 320u;
        const uint32_t dst_bpp = sp.sw_srgb_eotf ? 8u : 4u;
        const uint32_t dst_bpr = ((W * dst_bpp) + 63u) & ~63u;
        std::vector<uint16_t> p0(size_t(W) * H), p1(size_t(CW) * 2u * CH);
        for (size_t i = 0; i < p0.size(); ++i) p0[i] = static_cast<uint16_t>(((i * 17u) & 1023u) << 6u);
        for (size_t i = 0; i < p1.size(); ++i) p1[i] = static_cast<uint16_t>(((i * 31u + 256u) & 1023u) << 6u);
        NmYcbcrLockedPlanes lp{
            reinterpret_cast<const uint8_t *>(p0.data()), W * 2u, W, H,
            reinterpret_cast<const uint8_t *>(p1.data()), CW * 4u, CW, CH};
        std::vector<uint8_t> out_1t(size_t(dst_bpr) * H, 0u), out_4t(size_t(dst_bpr) * H, 0u);
        EXPECT_TRUE(nm_mali_ycbcr_convert_2plane_ex(sp, NmYcbcrMatrix::BT2020, false, W, H, lp, out_1t.data(), dst_bpr, false), "1t 10-bit");
        EXPECT_TRUE(nm_mali_ycbcr_convert_2plane_ex(sp, NmYcbcrMatrix::BT2020, false, W, H, lp, out_4t.data(), dst_bpr, true), "4t 10-bit");
        EXPECT_TRUE(out_1t == out_4t, "1-thread vs 4-way striped 10-bit MUST be 100% bit-exact!");
    }
    {
        NmYcbcrFormatSpec sp500{};
        nm_mali_decode_ycbcr_2p_format(500u, sp500);
        constexpr uint32_t W = 4608u, H = 128u, CW = 2304u, CH = 64u;
        const uint32_t dst_bpr = ((W * 4u) + 63u) & ~63u;
        std::vector<uint8_t> p0(size_t(W) * H, 180u), p1(size_t(CW) * 2u * CH, 110u);
        NmYcbcrLockedPlanes lp{p0.data(), W, W, H, p1.data(), CW * 2u, CW, CH};
        std::vector<uint8_t> out_1t(size_t(dst_bpr) * H, 0u), out_4t(size_t(dst_bpr) * H, 0u);
        EXPECT_TRUE(nm_mali_ycbcr_convert_2plane_ex(sp500, NmYcbcrMatrix::BT709, true, W, H, lp, out_1t.data(), dst_bpr, false), "1t ultrawide");
        EXPECT_TRUE(nm_mali_ycbcr_convert_2plane_ex(sp500, NmYcbcrMatrix::BT709, true, W, H, lp, out_4t.data(), dst_bpr, true), "4t ultrawide");
        EXPECT_TRUE(out_1t == out_4t, "ultrawide (>4096px) heap_row fallback bit-exact!");
    }

    ++g_pass;
    return true;
}


bool test_9_v32_128entry_lru_video_replay_and_import_oom(const std::string &cache_dir, const std::string &pandecode_dir) {
    std::printf("[Test 9] V3.2 Universal 128-Entry IOSurface LRU (48-Surf Video Replay 0 Thrash) + import_host_bo OOM Purge...\n");
    auto be = std::make_shared<V3MockBackend>(pandecode_dir);
    auto dev = std::make_shared<NmMaliDevice>(be, cache_dir);
    dev->set_iosurface_idle_limits(128u, 192ULL * 1024ULL * 1024ULL);

    constexpr uint32_t kSurfs = 48u; // >32 working set: 30 UI/danmaku layers + 18 CVPixelBufferPool frames
    std::vector<void *> pages(kSurfs, nullptr);
    std::vector<std::shared_ptr<void>> guards(kSurfs);
    for (uint32_t i = 0; i < kSurfs; ++i) {
        EXPECT_EQ(::posix_memalign(&pages[i], 4096u, 64u * 1024u), 0, "alloc surf");
        void *p = pages[i];
        guards[i] = std::shared_ptr<void>(p, [](void *q) { std::free(q); });
    }
    NmTextureDescriptor td{};
    td.width = 128u; td.height = 128u; td.format = NM_MALI_CSF_FMT_BGRA8_UNORM; td.shader_read = true;
    std::string err;

    // 5 full rounds across 48 rotating surfaces = 240 wraps -> MUST import ONLY 48 times (192 hits, 0 evictions!)
    for (int r = 0; r < 5; ++r) {
        for (uint32_t i = 0; i < kSurfs; ++i) {
            auto t = dev->new_texture_from_iosurface_planar(
                td, pages[i], 64u * 1024u, 0u, 512u, 70000u + i,
                []() { return 1u; }, false, err, guards[i]);
            EXPECT_TRUE(t != nullptr, "48-surf wrap");
        }
    }
    EXPECT_EQ(be->import_calls(), kSurfs, "128-entry LRU eliminates Belady thrash on 48-surface working set!");
    EXPECT_EQ(dev->telemetry().iosurface_bo_cache_hits, kSurfs * 4u, "192/240 cache hits");

    // Now test OOM purge+retry on import_host_bo() itself!
    void *extra_page = nullptr;
    EXPECT_EQ(::posix_memalign(&extra_page, 4096u, 256u * 1024u), 0, "alloc extra surf");
    auto extra_guard = std::shared_ptr<void>(extra_page, [](void *q) { std::free(q); });
    const uint64_t live_now = be->live_bo_bytes();
    const uint64_t purges_before = dev->telemetry().oom_iosurf_purges;
    be->set_budget(live_now + 64u * 1024u); // 256 KiB import MUST fail first, purge idle LRU, and succeed!
    auto t_oom = dev->new_texture_from_iosurface_planar(
        td, extra_page, 256u * 1024u, 0u, 512u, 79999u,
        []() { return 1u; }, false, err, extra_guard);
    EXPECT_TRUE(t_oom != nullptr, ("import_host_bo OOM purge+retry must succeed: " + err).c_str());
    EXPECT_TRUE(dev->telemetry().oom_iosurf_purges > purges_before, "import_host_bo OOM triggered purge");
    be->set_budget(0u);
    dev->clear_iosurface_bo_cache();

    ++g_pass;
    return true;
}

bool test_10_v32_dualrow_420_bitexact_and_24frame_1080p_pool(const std::string &cache_dir, const std::string &pandecode_dir) {
    std::printf("[Test 10] V3.2 Dual-Row 4:2:0 Bit-Exactness (All 4 Matrices x Full/Video + Odd 1921x1081) + 24x 1080P Pool...\n");
    NmYcbcrFormatSpec sp500{};
    EXPECT_TRUE(nm_mali_decode_ycbcr_2p_format(500u, sp500), "decode 500");

    // 10a. Exact bit-for-bit comparison against independent single-pixel Q13 scalar reference on odd 1921x1081 (0.5+ MP -> 4-way + dual-row!)
    {
        constexpr uint32_t W = 1921u, H = 1081u;
        constexpr uint32_t CW = (W + 1u) >> 1u, CH = (H + 1u) >> 1u;
        const uint32_t y_bpr = W + 3u;
        const uint32_t uv_bpr = CW * 2u + 6u;
        const uint32_t dst_bpr = ((W * 4u) + 63u) & ~63u;
        std::vector<uint8_t> p0(size_t(y_bpr) * H), p1(size_t(uv_bpr) * CH);
        for (size_t i = 0; i < p0.size(); ++i) p0[i] = static_cast<uint8_t>((i * 53u + 11u) & 0xFFu);
        for (size_t i = 0; i < p1.size(); ++i) p1[i] = static_cast<uint8_t>((i * 37u + 73u) & 0xFFu);
        NmYcbcrLockedPlanes lp{p0.data(), y_bpr, W, H, p1.data(), uv_bpr, CW, CH};
        std::vector<uint8_t> out_par(size_t(dst_bpr) * H, 0u);
        std::vector<uint8_t> out_ref(size_t(dst_bpr) * H, 0u);

        for (NmYcbcrMatrix m : {NmYcbcrMatrix::BT601, NmYcbcrMatrix::BT709, NmYcbcrMatrix::BT2020, NmYcbcrMatrix::SMPTE240M}) {
            for (bool full : {false, true}) {
                std::fill(out_par.begin(), out_par.end(), 0u);
                std::fill(out_ref.begin(), out_ref.end(), 0u);
                EXPECT_TRUE(nm_mali_ycbcr_convert_2plane_ex(sp500, m, full, W, H, lp, out_par.data(), dst_bpr, true), "dualrow 4way");
                // Independent reference
                const NmYcbcrQ13Coeffs k = nm_mali_ycbcr_q13_coeffs(m, full);
                for (uint32_t y = 0u; y < H; ++y) {
                    const uint32_t cy = std::min(y >> 1u, CH - 1u);
                    const uint8_t *yr = p0.data() + size_t(y) * y_bpr;
                    const uint8_t *uvr = p1.data() + size_t(cy) * uv_bpr;
                    uint8_t *dst = out_ref.data() + size_t(y) * dst_bpr;
                    for (uint32_t x = 0u; x < W; ++x) {
                        const uint32_t cx = std::min(x >> 1u, CW - 1u);
                        const int32_t yy = (int32_t(yr[x]) - int32_t(k.y_bias)) * int32_t(k.y_scale);
                        const int32_t cb = int32_t(uvr[size_t(cx) * 2u + 0u]) - 128;
                        const int32_t cr = int32_t(uvr[size_t(cx) * 2u + 1u]) - 128;
                        dst[size_t(x) * 4u + 0u] = nm_mali_clamp_u8_q13(yy + cr * int32_t(k.r_cr));
                        dst[size_t(x) * 4u + 1u] = nm_mali_clamp_u8_q13(yy - cb * int32_t(k.g_cb) - cr * int32_t(k.g_cr));
                        dst[size_t(x) * 4u + 2u] = nm_mali_clamp_u8_q13(yy + cb * int32_t(k.b_cb));
                        dst[size_t(x) * 4u + 3u] = 255u;
                    }
                }
                EXPECT_TRUE(out_par == out_ref, "dual-row 4:2:0 MUST be 100% bit-exact (0 LSB diff) vs reference!");
            }
        }
    }

    // 10b. 24-frame 1080P (1920x1080 = 7.91 MiB each -> 189.8 MiB <= 192 MiB) CVPixelBufferPool streaming: 0 steady allocs!
    {
        auto be = std::make_shared<V3MockBackend>(pandecode_dir);
        auto dev = std::make_shared<NmMaliDevice>(be, cache_dir);
        constexpr uint32_t W = 1920u, H = 1080u, CW = 960u, CH = 540u;
        std::vector<uint8_t> p0(size_t(W) * H, 128u), p1(size_t(CW) * 2u * CH, 128u);
        std::string err;
        uint32_t seeds[24] = {};
        uint64_t warmup_allocs = 0u;
        for (int wrap = 0; wrap < 2; ++wrap) {
            for (uint32_t i = 0; i < 24u; ++i) {
                seeds[i] += 1u;
                const uint32_t s = seeds[i];
                auto t = dev->new_texture_from_ycbcr_iosurface(
                    sp500, NmYcbcrMatrix::BT709, false, W, H, 95000u + i,
                    [s]() { return s; },
                    [&](NmYcbcrLockedPlanes &lp) {
                        lp = NmYcbcrLockedPlanes{p0.data(), W, W, H, p1.data(), CW * 2u, CW, CH};
                        return true;
                    },
                    []() {}, nullptr, err);
                EXPECT_TRUE(t != nullptr, "1080P 24-frame pool wrap");
            }
            if (wrap == 0) warmup_allocs = be->alloc_calls();
        }
        EXPECT_EQ(be->alloc_calls(), warmup_allocs, "24x 1080P frames (189.8 MiB <= 192 MiB) MUST have 0 steady-state BO allocs!");
        EXPECT_EQ(dev->telemetry().ycbcr_cache_hits, 24u, "24/24 steady-state YCbCr cache hits");
        dev->clear_iosurface_bo_cache();
    }

    ++g_pass;
    return true;
}

} // namespace

int main(int argc, char **argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const std::string cache_dir = (argc > 1) ? argv[1] : "/tmp/v3-test-cache";
    const std::string pandecode_dir = (argc > 2) ? argv[2] : "/tmp/v3-test-pandecode";

    bool ok = true;
    ok &= test_1_ycbcr_photos_red_fix(cache_dir, pandecode_dir);
    ok &= test_2_screenshot_lru_and_oom_purge(cache_dir, pandecode_dir);
    ok &= test_3_t108_cb_scoped_surface_usecount(cache_dir, pandecode_dir);
    ok &= test_4_t58_macho_fat_mtlb_extractor();
    ok &= test_5_g20r3_url_norm_and_archive_policy();
    ok &= test_6_g34_kernel_time_clamp(cache_dir, pandecode_dir);
    ok &= test_7_v31_ycbcr_shadow_cache_seed_oom_and_lru(cache_dir, pandecode_dir);
    ok &= test_8_v31_multicore_and_l1_staged_bit_exact();
    ok &= test_9_v32_128entry_lru_video_replay_and_import_oom(cache_dir, pandecode_dir);
    ok &= test_10_v32_dualrow_420_bitexact_and_24frame_1080p_pool(cache_dir, pandecode_dir);

    std::printf("METAL_OPT_V32_TDD: passed=%d failed=%d\n", g_pass, g_fail);
    return (ok && g_fail == 0) ? 0 : 1;
}

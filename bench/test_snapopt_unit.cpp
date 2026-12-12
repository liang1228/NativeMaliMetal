// SPDX-License-Identifier: MIT
// Stage-10 Wave 2.3 SnapOpt Comprehensive Host TDD Suite (ASan + UBSan + Mesa Asserts ON + libpandecode-arch-v13)
#include "nm_mali_runtime.hpp"
#include "nm_mali_csf.h"
#include "nm_mali_csf_bridge.hpp"
#include "nm_mali_compiler.h"
#include "nm_mali_test_shaders.hpp"
#include "air_to_nir/air_module.hpp"
#include "air_to_nir/bitcode_reader.hpp"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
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

using namespace nm::air;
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

struct SyncRecord {
    uint64_t bo_handle = 0u;
    uint64_t off = 0u;
    uint64_t size = 0u;
};

class SnapOptPandecodeBackend final : public INmMaliBackend {
public:
    SnapOptPandecodeBackend() {
        nm_mali_csf_hw_props_violin_g925(&hw_);
        NmGpuAllocation heap_bo{};
        (void)alloc_bo(4096u, 4096u, false, heap_bo);
        tiler_heap_ctx_va_ = heap_bo.gpu_va;
    }

    ~SnapOptPandecodeBackend() override {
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
        const uint64_t aligned_sz = (size + 4095ULL) & ~4095ULL;
        void *p = ::mmap(nullptr, static_cast<size_t>(aligned_sz),
                         PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) return false;
        std::memset(p, 0, static_cast<size_t>(aligned_sz));
        const uint64_t h = next_handle_++;
        const uint64_t va = next_va_;
        next_va_ += ((aligned_sz + 0xFFFFULL) & ~0xFFFFULL);
        out = NmGpuAllocation{h, va, static_cast<uint8_t *>(p), aligned_sz, executable, false, false};
        bos_[h] = out;
        return true;
    }

    bool import_host_bo(void *user_ptr, uint64_t size, bool /*read_only*/, NmGpuAllocation &out) override {
        std::lock_guard<std::mutex> lk(mu_);
        const uint64_t h = next_handle_++;
        const uint64_t va = next_va_;
        next_va_ += ((size + 0xFFFFULL) & ~0xFFFFULL);
        out = NmGpuAllocation{h, va, static_cast<uint8_t *>(user_ptr), size, false, false, true};
        bos_[h] = out;
        return true;
    }

    void free_bo(const NmGpuAllocation &bo) override {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = bos_.find(bo.handle);
        if (it == bos_.end()) return;
        if (!it->second.host_imported && it->second.cpu_ptr) {
            ::munmap(it->second.cpu_ptr, static_cast<size_t>(it->second.size_bytes));
        }
        bos_.erase(it);
    }

    bool sync_cpu_to_gpu(const NmGpuAllocation &bo, uint64_t off, uint64_t sz) override {
        std::lock_guard<std::mutex> lk(mu_);
        sync_log_.push_back({bo.handle, off, sz});
        return true;
    }

    bool sync_gpu_to_cpu(const NmGpuAllocation &, uint64_t, uint64_t) override { return true; }
    bool scanout_write_begin(uint64_t, const uint64_t *, uint32_t) override { return true; }
    bool scanout_write_end(uint64_t, bool) override { return true; }

    uint64_t tiler_heap_ctx_va() const override { return tiler_heap_ctx_va_; }
    uint64_t tiler_first_chunk_va() const override { return 0x70000000ULL; }
    uint32_t tiler_chunk_size() const override { return 2u * 1024u * 1024u; }

    bool submit_batch(const NmMaliGpuArena &, const NmMaliCsfBatchOut &batch, std::string &err) override {
        std::lock_guard<std::mutex> lk(mu_);
        return decode_stream(batch.cs_gpu_va, batch.cs_bytes, "batch_" + std::to_string(++seq_), last_decoded_, err);
    }

    bool submit_compute(const NmMaliGpuArena &, const NmMaliCsfStreamOut &cs, std::string &err) override {
        std::lock_guard<std::mutex> lk(mu_);
        return decode_stream(cs.cs_gpu_va, cs.cs_bytes, "cs_" + std::to_string(++seq_), last_decoded_, err);
    }

    bool submit_render(const NmMaliGpuArena &, const NmMaliCsfRenderPassOut &rp, std::string &err) override {
        std::lock_guard<std::mutex> lk(mu_);
        std::string vt, fg;
        const uint64_t s = ++seq_;
        if (!decode_stream(rp.vt_cs_gpu_va, rp.vt_cs_bytes, "vt_" + std::to_string(s), vt, err)) return false;
        if (!decode_stream(rp.frag_cs_gpu_va, rp.frag_cs_bytes, "fg_" + std::to_string(s), fg, err)) return false;
        last_decoded_ = vt + "\n" + fg;
        return true;
    }

    void clear_sync_log() {
        std::lock_guard<std::mutex> lk(mu_);
        sync_log_.clear();
    }

    std::vector<SyncRecord> sync_log() const {
        std::lock_guard<std::mutex> lk(mu_);
        return sync_log_;
    }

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
    std::vector<SyncRecord> sync_log_;
    std::string last_decoded_;
    mutable std::mutex mu_;
};

/* ==================== Test 1: 32-Slot Stack-Inline SmallHandleSet ==================== */
bool test_small_handle_set(const std::string &cache_dir) {
    NmSmallHandleSet<uint64_t, 32u> s;
    CHECK(s.empty() && s.is_inline() && !s.overflowed() && s.size() == 0u, "initial empty inline");

    for (uint64_t i = 1u; i <= 32u; ++i) {
        CHECK(s.insert(i * 10u), "insert 1..32 should succeed");
        CHECK(!s.insert(i * 10u), "duplicate insert must return false");
    }
    CHECK(s.size() == 32u && s.is_inline() && !s.overflowed(), "32 items MUST stay stack-inline");
    for (uint64_t i = 1u; i <= 32u; ++i) {
        CHECK(s.contains(i * 10u) && s.data()[i - 1u] == i * 10u, "inline contiguous order");
    }

    /* 33rd..64th elements trigger lazy heap spill cleanly */
    for (uint64_t i = 33u; i <= 64u; ++i) {
        CHECK(s.insert(i * 10u), "overflow insert 33..64");
        CHECK(!s.insert(i * 10u), "overflow duplicate reject");
    }
    CHECK(s.size() == 64u && s.overflowed() && !s.is_inline(), "64 items must overflow");
    for (uint64_t i = 1u; i <= 64u; ++i) {
        CHECK(s.contains(i * 10u) && s.data()[i - 1u] == i * 10u, "overflow contiguous data()");
    }

    /* Copy & move semantics */
    NmSmallHandleSet<uint64_t, 32u> s_copy(s);
    CHECK(s_copy.size() == 64u && s_copy.contains(640u) && s_copy.contains(10u), "copy overflow");
    NmSmallHandleSet<uint64_t, 32u> s_move(std::move(s_copy));
    CHECK(s_move.size() == 64u && s_move.contains(330u), "move overflow");

    s.reset_to_inline();
    CHECK(s.empty() && s.is_inline() && s.insert(99u) && s.size() == 1u && s.is_inline(), "reset_to_inline");

    /* End-to-end CommandBuffer resource tracking with 40 distinct buffers (>32 overflow!) */
    auto be = std::make_shared<SnapOptPandecodeBackend>();
    auto dev = std::make_shared<NmMaliDevice>(be, cache_dir);
    auto q = dev->new_command_queue();
    std::string err;
    auto cs_s = build_cs_ssbo_add();
    auto lib = dev->new_library_with_prebuilt({{std::move(cs_s.mod), std::move(cs_s.ep)}});
    auto fn = lib->new_function("cs_ssbo_add", err); fn->library = lib;
    auto pso = dev->new_compute_pipeline(fn, NmMaliCompileOptions{}, err);
    CHECK(pso != nullptr, "cs_pso");

    std::vector<std::shared_ptr<NmMaliBuffer>> bufs;
    for (int i = 0; i < 40; ++i) {
        bufs.push_back(dev->new_buffer(256u, nullptr, err));
        CHECK(bufs.back() != nullptr, "buf alloc");
    }
    auto cb = q->new_command_buffer();
    auto enc = cb->new_compute_encoder();
    enc->set_pipeline(pso);
    enc->set_buffer(bufs[0], 0u, 0u);
    enc->set_buffer(bufs[1], 0u, 1u);
    for (int i = 0; i < 40; ++i) enc->use_resource_buffer(bufs[i]);
    enc->dispatch_threadgroups(1u, 1u, 1u);
    enc->end_encoding();
    CHECK(cb->commit_and_wait(err), err.c_str());
    for (int i = 0; i < 40; ++i) {
        CHECK(cb->uses_resource(bufs[i]->allocation().handle, 0u, 0u), "CB must track all 40 buffers across overflow");
    }
    std::printf("[PASS] 1/6 snapopt_small_handle_set: inline(1..32) + lazy overflow(33..64) + 40-BO CB tracking OK\n");
    return true;
}

/* ==================== Test 2: 32-Bit Dirty-Bit Tracker, Empty-Scissor Dirty Carry & Parallel Splice ==================== */
bool test_dirty_bit_tracker_and_carry(const std::string &cache_dir) {
    auto be = std::make_shared<SnapOptPandecodeBackend>();
    auto dev = std::make_shared<NmMaliDevice>(be, cache_dir);
    auto q = dev->new_command_queue();
    std::string err;

    auto vs1 = build_vs_color_triangle();
    auto fs1 = build_fs_color_passthrough();
    auto vs2 = build_vs_tex_triangle();
    auto fs2 = build_fs_tex_fp16_deriv();
    auto lib = dev->new_library_with_prebuilt({
        {std::move(vs1.mod), std::move(vs1.ep)},
        {std::move(fs1.mod), std::move(fs1.ep)},
        {std::move(vs2.mod), std::move(vs2.ep)},
        {std::move(fs2.mod), std::move(fs2.ep)},
    });
    auto get_fn = [&](const char *n) { auto f = lib->new_function(n, err); f->library = lib; return f; };

    NmRenderPipelineDescriptor rpd1{};
    rpd1.vertex_fn = get_fn("vs_color_triangle");
    rpd1.fragment_fn = get_fn("fs_color_passthrough");
    rpd1.color_count = 1u; rpd1.color_formats[0] = NM_MALI_CSF_FMT_BGRA8_SRGB;
    rpd1.depth_format = NM_MALI_CSF_FMT_DEPTH32_FLOAT_STENCIL8;
    rpd1.stencil_format = NM_MALI_CSF_FMT_DEPTH32_FLOAT_STENCIL8;
    auto pso1 = dev->new_render_pipeline(rpd1, NmMaliCompileOptions{}, err);

    NmRenderPipelineDescriptor rpd2{};
    rpd2.vertex_fn = get_fn("vs_tex_triangle");
    rpd2.fragment_fn = get_fn("fs_tex_fp16_deriv");
    rpd2.color_count = 1u; rpd2.color_formats[0] = NM_MALI_CSF_FMT_BGRA8_SRGB;
    rpd2.depth_format = NM_MALI_CSF_FMT_DEPTH32_FLOAT_STENCIL8;
    rpd2.stencil_format = NM_MALI_CSF_FMT_DEPTH32_FLOAT_STENCIL8;
    auto pso2 = dev->new_render_pipeline(rpd2, NmMaliCompileOptions{}, err);
    CHECK(pso1 && pso2, "pso1 & pso2");

    NmMaliCsfDepthStencilState ds_d{};
    ds_d.depth_test_enable = true; ds_d.depth_write_enable = true; ds_d.depth_compare = NM_MALI_CSF_CMP_LESS;
    ds_d.stencil_test_enable = true;
    ds_d.front_compare = NM_MALI_CSF_CMP_EQUAL; ds_d.front_zpass = NM_MALI_CSF_STENCIL_REPLACE;
    ds_d.back_compare = NM_MALI_CSF_CMP_EQUAL; ds_d.back_zpass = NM_MALI_CSF_STENCIL_REPLACE;
    ds_d.read_mask = 0xFFu; ds_d.write_mask = 0xFFu;
    auto dss = dev->new_depth_stencil_state(ds_d);

    auto rt = dev->new_texture({128u, 128u, NM_MALI_CSF_FMT_BGRA8_SRGB, true, true, false}, err);
    auto ds = dev->new_texture({128u, 128u, NM_MALI_CSF_FMT_DEPTH32_FLOAT_STENCIL8, true, true, false}, err);
    auto tex = dev->new_texture({64u, 64u, NM_MALI_CSF_FMT_RGBA8_UNORM, false, true, false}, err);
    auto smp = dev->new_sampler({true, true, true});
    auto vb0 = dev->new_buffer(256u, nullptr, err);
    auto vb1 = dev->new_buffer(256u, nullptr, err);
    const float c_a[4] = {1.0f, 0.2f, 0.3f, 1.0f};
    const float c_b[4] = {0.5f, 0.6f, 0.7f, 1.0f};

    const auto t0 = dev->telemetry();
    {
        NmRenderPassDescriptor rp{};
        rp.colors.push_back({rt, true, {0, 0, 0, 1}, true});
        rp.depth = {ds, true, 1.0f, true};
        rp.stencil = {ds, true, 0u, true};
        auto cb = q->new_command_buffer();
        auto enc = cb->new_render_encoder(rp);
        enc->set_pipeline(pso1);
        enc->set_depth_stencil_state(dss);
        enc->set_stencil_reference_value(0x11u);
        enc->set_vertex_buffer(vb0, 0u, 0u);
        enc->set_vertex_buffer(vb1, 0u, 1u);
        /* Draws 0..3: identical state + identical inline bytes -> SRT & FAU dedup must fire! */
        for (int i = 0; i < 4; ++i) {
            enc->set_pipeline(pso1);
            enc->set_depth_stencil_state(dss);
            enc->set_stencil_reference_value(0x11u);
            enc->set_fragment_bytes(c_a, sizeof(c_a), 0u);
            enc->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 3u);
        }
        /* Draw 4: change ONLY inline bytes -> FS SRT repacks, VS SRT stays deduped */
        enc->set_fragment_bytes(c_b, sizeof(c_b), 0u);
        enc->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 3u);

        /* Draw 5: SKIPPED empty-scissor draw that switches pipeline->pso2 & stencil_ref->0x5A (90)! */
        enc->set_pipeline(pso2);
        enc->set_stencil_reference_value(0x5Au);
        enc->set_fragment_texture(tex, 0u);
        enc->set_fragment_sampler(smp, 0u);
        enc->set_scissor_rect(0u, 0u, 0u, 0u);
        enc->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 3u);

        /* Draw 6: restores valid scissor WITHOUT re-calling set_pipeline/set_stencil_ref/set_texture!
         * Must inherit carried_dirty from skipped Draw 5 and emit pso2 + stencil_ref=90 + TEX_SINGLE! */
        enc->set_scissor_rect(4u, 4u, 64u, 64u);
        enc->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 3u);
        enc->end_encoding();
        CHECK(cb->commit_and_wait(err), err.c_str());
    }
    const auto t1 = dev->telemetry();
    const std::string dec = be->last_decoded();
    CHECK(t1.srt_dedup_hits - t0.srt_dedup_hits >= 7u, "expected >= 7 SRT dedup hits (3*2 steady + 1 VS)");
    CHECK(t1.fau_dedup_hits - t0.fau_dedup_hits >= 6u, "expected >= 6 FAU dedup hits");
    CHECK(t1.baked_desc_hits - t0.baked_desc_hits >= 4u, "expected >= 4 pre-baked descriptor hits");
    CHECK(dec.find("Front reference value: 0x11") != std::string::npos,
          "expected initial stencil_ref=0x11 in pandecode!");
    CHECK(dec.find("Front reference value: 0x5a") != std::string::npos,
          "carried_dirty failed: skipped empty-scissor draw dropped stencil_ref=0x5a!");
    CHECK(dec.find("TEX_SINGLE") != std::string::npos,
          "carried_dirty failed: skipped empty-scissor draw dropped pso2 fragment shader!");

    /* ParallelRenderCommandEncoder subordinate splice + pool rebase verification */
    {
        NmRenderPassDescriptor rp{};
        rp.colors.push_back({rt, true, {0, 0, 0, 1}, true});
        auto cb = q->new_command_buffer();
        auto penc = cb->new_parallel_render_encoder(rp);
        auto e0 = penc->new_render_encoder();
        auto e1 = penc->new_render_encoder();
        e0->set_pipeline(pso1);
        e0->set_vertex_buffer(vb0, 0u, 0u);
        e0->set_vertex_buffer(vb1, 0u, 1u);
        e0->set_fragment_bytes(c_a, sizeof(c_a), 0u);
        e0->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 3u);
        e0->end_encoding();

        e1->set_pipeline(pso2);
        e1->set_vertex_buffer(vb0, 0u, 0u);
        e1->set_vertex_buffer(vb1, 0u, 1u);
        e1->set_fragment_texture(tex, 0u);
        e1->set_fragment_sampler(smp, 0u);
        e1->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 3u);
        e1->end_encoding();
        penc->end_encoding();
        CHECK(cb->commit_and_wait(err), err.c_str());
        CHECK(be->last_decoded().find("TEX_SINGLE") != std::string::npos, "parallel splice pso2 decoded");
    }

    std::printf("[PASS] 2/6 snapopt_dirty_tracker_and_carry: srt_dedup=%llu fau_dedup=%llu baked=%llu + empty-scissor carry + parallel splice pandecoded clean\n",
                static_cast<unsigned long long>(t1.srt_dedup_hits - t0.srt_dedup_hits),
                static_cast<unsigned long long>(t1.fau_dedup_hits - t0.fau_dedup_hits),
                static_cast<unsigned long long>(t1.baked_desc_hits - t0.baked_desc_hits));
    return true;
}

/* ==================== Test 3: Bit-Exact Pre-Baked Mali v13 Descriptor Equivalence ==================== */
bool test_prebaked_descriptor_bit_exactness() {
    auto vs_air = build_vs_color_triangle();
    auto fs_air = build_fs_color_passthrough();
    auto vs_c = nm_mali_compile_air_module(vs_air.mod, vs_air.ep, NmMaliCompileOptions{});
    auto fs_c = nm_mali_compile_air_module(fs_air.mod, fs_air.ep, NmMaliCompileOptions{});
    CHECK(vs_c.status == NM_MALI_OK && fs_c.status == NM_MALI_OK, "compile vs/fs");

    auto alloc_mmap = [](size_t sz) -> uint8_t * {
        void *p = ::mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        return (p == MAP_FAILED) ? nullptr : static_cast<uint8_t *>(p);
    };
    const size_t kArenaSz = 1024u * 1024u;
    uint8_t *mem_ref = alloc_mmap(kArenaSz);
    uint8_t *mem_bak = alloc_mmap(kArenaSz);
    CHECK(mem_ref && mem_bak, "mmap arenas");

    NmMaliGpuArena a_ref{}, a_bak{};
    CHECK(nm_mali_arena_init(&a_ref, mem_ref, 0x30000000ULL, kArenaSz) == NM_MALI_CSF_OK, "init ref");
    CHECK(nm_mali_arena_init(&a_bak, mem_bak, 0x30000000ULL, kArenaSz) == NM_MALI_CSF_OK, "init bak");

    UploadedShader vs_ref, fs_ref, vs_bak, fs_bak;
    CHECK(upload_compiled_shader(&a_ref, vs_c, vs_ref) == NM_MALI_CSF_OK &&
          upload_compiled_shader(&a_ref, fs_c, fs_ref) == NM_MALI_CSF_OK, "upload ref");
    CHECK(upload_compiled_shader(&a_bak, vs_c, vs_bak) == NM_MALI_CSF_OK &&
          upload_compiled_shader(&a_bak, fs_c, fs_bak) == NM_MALI_CSF_OK, "upload bak");

    void *vb0_r, *vb1_r, *rt_r, *hp_r, *z_r, *s_r;
    uint64_t vb0_va, vb1_va, rt_va, hp_va, z_va, s_va;
    CHECK(nm_mali_arena_alloc(&a_ref, 64u, 64u, &vb0_r, &vb0_va) == NM_MALI_CSF_OK &&
          nm_mali_arena_alloc(&a_ref, 64u, 64u, &vb1_r, &vb1_va) == NM_MALI_CSF_OK &&
          nm_mali_arena_alloc(&a_ref, 64u * 64u * 4u, 4096u, &rt_r, &rt_va) == NM_MALI_CSF_OK &&
          nm_mali_arena_alloc(&a_ref, 4096u, 4096u, &hp_r, &hp_va) == NM_MALI_CSF_OK &&
          nm_mali_arena_alloc(&a_ref, 64u * 64u * 4u, 4096u, &z_r, &z_va) == NM_MALI_CSF_OK &&
          nm_mali_arena_alloc(&a_ref, 64u * 64u, 4096u, &s_r, &s_va) == NM_MALI_CSF_OK, "alloc ref res");
    /* Mirror exact same allocations in a_bak so all base VAs match identically */
    void *dmy; uint64_t dmy_va;
    CHECK(nm_mali_arena_alloc(&a_bak, 64u, 64u, &dmy, &dmy_va) == NM_MALI_CSF_OK && dmy_va == vb0_va &&
          nm_mali_arena_alloc(&a_bak, 64u, 64u, &dmy, &dmy_va) == NM_MALI_CSF_OK && dmy_va == vb1_va &&
          nm_mali_arena_alloc(&a_bak, 64u * 64u * 4u, 4096u, &dmy, &dmy_va) == NM_MALI_CSF_OK && dmy_va == rt_va &&
          nm_mali_arena_alloc(&a_bak, 4096u, 4096u, &dmy, &dmy_va) == NM_MALI_CSF_OK && dmy_va == hp_va &&
          nm_mali_arena_alloc(&a_bak, 64u * 64u * 4u, 4096u, &dmy, &dmy_va) == NM_MALI_CSF_OK && dmy_va == z_va &&
          nm_mali_arena_alloc(&a_bak, 64u * 64u, 4096u, &dmy, &dmy_va) == NM_MALI_CSF_OK && dmy_va == s_va, "mirror bak");

    const uint64_t mark_used = a_ref.used;
    NmMaliCsfHwProps hw{};
    nm_mali_csf_hw_props_violin_g925(&hw);

    /* Bake render pipeline (CPU-only baked words: persistent_gpu_va = 0 so arena layout matches 1:1!) */
    uint32_t col_fmts[NM_MALI_CSF_MAX_RTS] = {NM_MALI_CSF_FMT_BGRA8_SRGB, 0, 0, 0};
    NmMaliCsfBlendState col_blends[NM_MALI_CSF_MAX_RTS] = {};
    col_blends[0].blend_enable = true;
    col_blends[0].color_write_mask = 0xFu;
    col_blends[0].color_write_mask_explicit = true;
    col_blends[0].rgb_op = NM_MALI_CSF_BOP_ADD;
    col_blends[0].rgb_src_factor = NM_MALI_CSF_BF_SRC_ALPHA;
    col_blends[0].rgb_dst_factor = NM_MALI_CSF_BF_ONE_MINUS_SRC_ALPHA;
    col_blends[0].alpha_op = NM_MALI_CSF_BOP_ADD;
    col_blends[0].alpha_src_factor = NM_MALI_CSF_BF_ONE;
    col_blends[0].alpha_dst_factor = NM_MALI_CSF_BF_ONE_MINUS_SRC_ALPHA;

    NmMaliCsfBakedRenderPipeline baked_pso{};
    CHECK(nm_mali_csf_bake_render_pipeline(&vs_bak.desc, &fs_bak.desc, 1u, col_fmts, col_blends, false, &baked_pso) == NM_MALI_CSF_OK,
          "bake_render_pipeline");
    CHECK(baked_pso.valid && baked_pso.baked_blend_valid, "baked_pso & baked_blend valid");

    /* Matrix test across 32 DepthStencil + DepthClamp + DepthBias + FS-ZS + Primitive combinations! */
    int checked_cases = 0;
    for (int mask = 0; mask < 32; ++mask) {
        const bool z_en = (mask & 1) != 0;
        const bool z_wr = (mask & 2) != 0;
        const bool s_en = (mask & 4) != 0;
        const bool clamp = (mask & 8) != 0;
        const bool bias = (mask & 16) != 0;

        NmMaliCsfDepthStencilState ds_st{};
        ds_st.depth_test_enable = z_en;
        ds_st.depth_write_enable = z_wr;
        ds_st.depth_compare = z_en ? NM_MALI_CSF_CMP_GREATER_EQUAL : NM_MALI_CSF_CMP_ALWAYS;
        ds_st.stencil_test_enable = s_en;
        ds_st.front_compare = NM_MALI_CSF_CMP_NOT_EQUAL;
        ds_st.front_fail = NM_MALI_CSF_STENCIL_INCR_SAT;
        ds_st.front_zfail = NM_MALI_CSF_STENCIL_DECR_WRAP;
        ds_st.front_zpass = NM_MALI_CSF_STENCIL_INVERT;
        ds_st.back_compare = NM_MALI_CSF_CMP_LESS;
        ds_st.back_fail = NM_MALI_CSF_STENCIL_ZERO;
        ds_st.back_zfail = NM_MALI_CSF_STENCIL_REPLACE;
        ds_st.back_zpass = NM_MALI_CSF_STENCIL_KEEP;
        ds_st.read_mask = 0xAAu;
        ds_st.write_mask = 0x55u;
        ds_st.has_separate_back_masks = true;
        ds_st.back_read_mask = 0x0Fu;
        ds_st.back_write_mask = 0xF0u;

        NmMaliCsfBakedDepthStencil baked_ds{};
        CHECK(nm_mali_csf_bake_depth_stencil(&ds_st, &baked_ds) == NM_MALI_CSF_OK && baked_ds.valid, "bake_ds");

        /* Dynamic runtime fields applied after bake */
        ds_st.front_ref = static_cast<uint8_t>(0x30u + mask);
        ds_st.back_ref = static_cast<uint8_t>(0x90u + mask);
        ds_st.depth_bias_enable = bias;
        ds_st.depth_bias_units = bias ? 2.5f : 0.0f;
        ds_st.depth_bias_slope_scale = bias ? 1.25f : 0.0f;
        ds_st.depth_bias_clamp = bias ? 0.05f : 0.0f;

        a_ref.used = mark_used;
        a_bak.used = mark_used;

        NmMaliCsfBufferBinding vbs[2] = {{0u, vb0_va, 64u}, {1u, vb1_va, 64u}};
        NmMaliCsfDrawCall dc_ref{};
        dc_ref.vs = &vs_ref.desc; dc_ref.fs = &fs_ref.desc;
        dc_ref.vs_bindings.buffers = vbs; dc_ref.vs_bindings.buffer_count = 2u;
        dc_ref.primitive = (mask & 1) ? NM_MALI_CSF_PRIM_POINTS : NM_MALI_CSF_PRIM_TRIANGLES;
        dc_ref.vertex_count = 3u; dc_ref.instance_count = 1u;
        dc_ref.has_ds_state = true; dc_ref.ds_state = ds_st;
        dc_ref.depth_clamp_enable = clamp;
        dc_ref.has_custom_blends = true; dc_ref.color_blends[0] = col_blends[0];

        NmMaliCsfDrawCall dc_bak = dc_ref;
        dc_bak.vs = &vs_bak.desc; dc_bak.fs = &fs_bak.desc;
        dc_bak.baked_pipeline = &baked_pso;
        dc_bak.baked_ds = &baked_ds;
        dc_bak.blends_match_baked_pipeline = true;

        NmMaliCsfRenderPass rp_ref{};
        rp_ref.tiler_heap_ctx_gpu_va = hp_va;
        rp_ref.first_heap_chunk_gpu_va = 0x38000000ULL;
        rp_ref.tiler_chunk_size = 2u * 1024u * 1024u;
        rp_ref.color_gpu_va = rt_va; rp_ref.width = 64u; rp_ref.height = 64u;
        rp_ref.color_row_stride_bytes = 256u; rp_ref.color_format = NM_MALI_CSF_FMT_BGRA8_SRGB;
        rp_ref.zs.enabled = true;
        rp_ref.zs.depth_gpu_va = z_va; rp_ref.zs.depth_row_stride_bytes = 256u;
        rp_ref.zs.stencil_gpu_va = (mask & 2) ? s_va : 0u; rp_ref.zs.stencil_row_stride_bytes = 64u;
        rp_ref.draws = &dc_ref; rp_ref.draw_count = 1u; rp_ref.emit_scoreboard_init = true;

        NmMaliCsfRenderPass rp_bak = rp_ref;
        rp_bak.draws = &dc_bak;

        NmMaliCsfRenderPassOut out_ref{}, out_bak{};
        CHECK(nm_mali_csf_emit_render_pass_cs(&a_ref, &hw, &rp_ref, &out_ref) == NM_MALI_CSF_OK, "emit ref");
        CHECK(nm_mali_csf_emit_render_pass_cs(&a_bak, &hw, &rp_bak, &out_bak) == NM_MALI_CSF_OK, "emit bak");
        CHECK(out_bak.baked_desc_hits >= 4u, "expected VS_SPD + FS_SPD + ZSD + BLEND baked hits");

        /* Bit-for-bit memcmp on ZSD (32B), VS SPD (32B), FS SPD (32B), BLEND (16B) AND entire VT CS! */
        const uint8_t *z_ptr_r = mem_ref + (out_ref.zsd_gpu_va - 0x30000000ULL);
        const uint8_t *z_ptr_b = mem_bak + (out_bak.zsd_gpu_va - 0x30000000ULL);
        CHECK(std::memcmp(z_ptr_r, z_ptr_b, 32u) == 0, "MALI_DEPTH_STENCIL baked words MUST be bit-for-bit identical!");

        const uint8_t *vspd_r = mem_ref + (out_ref.vs_spd_gpu_va - 0x30000000ULL);
        const uint8_t *vspd_b = mem_bak + (out_bak.vs_spd_gpu_va - 0x30000000ULL);
        CHECK(std::memcmp(vspd_r, vspd_b, 32u) == 0, "VS MALI_SHADER_PROGRAM baked words MUST be bit-for-bit identical!");

        const uint8_t *fspd_r = mem_ref + (out_ref.fs_spd_gpu_va - 0x30000000ULL);
        const uint8_t *fspd_b = mem_bak + (out_bak.fs_spd_gpu_va - 0x30000000ULL);
        CHECK(std::memcmp(fspd_r, fspd_b, 32u) == 0, "FS MALI_SHADER_PROGRAM baked words MUST be bit-for-bit identical!");

        const uint8_t *bd_r = mem_ref + (out_ref.blend_desc_gpu_va - 0x30000000ULL);
        const uint8_t *bd_b = mem_bak + (out_bak.blend_desc_gpu_va - 0x30000000ULL);
        CHECK(std::memcmp(bd_r, bd_b, 16u) == 0, "MALI_BLEND baked words MUST be bit-for-bit identical!");

        CHECK(out_ref.vt_cs_bytes == out_bak.vt_cs_bytes, "VT CS byte length identical");
        const uint8_t *vt_r = mem_ref + (out_ref.vt_cs_gpu_va - 0x30000000ULL);
        const uint8_t *vt_b = mem_bak + (out_bak.vt_cs_gpu_va - 0x30000000ULL);
        CHECK(std::memcmp(vt_r, vt_b, out_ref.vt_cs_bytes) == 0, "Entire VT CS stream MUST be bit-for-bit identical!");
        ++checked_cases;
    }

    ::munmap(mem_ref, kArenaSz);
    ::munmap(mem_bak, kArenaSz);
    std::printf("[PASS] 3/6 snapopt_prebaked_bit_exact: %d/32 full matrix combinations (SPD+ZSD+BLEND+FAU+PRIMITIVE_FLAGS+VT_CS) memcmp==0!\n",
                checked_cases);
    return true;
}

/* ==================== Test 4: BindlessSlotGuard Anti-UAF & DirtyRange Partial Flush ==================== */
bool test_bindless_slot_guard_and_dirty_range(const std::string &cache_dir) {
    /* 4A. DirtyRange exact minimal byte flush verification */
    {
        auto be = std::make_shared<SnapOptPandecodeBackend>();
        auto dev = std::make_shared<NmMaliDevice>(be, cache_dir);
        std::string err;

        auto t0 = dev->new_texture({32u, 32u, NM_MALI_CSF_FMT_RGBA8_UNORM, false, true, false}, err);
        auto t1 = dev->new_texture({32u, 32u, NM_MALI_CSF_FMT_RGBA8_UNORM, false, true, false}, err);
        auto s0 = dev->new_sampler({true, true, true});
        auto s1 = dev->new_sampler({false, true, true});
        auto s2 = dev->new_sampler({true, false, true});
        auto s3 = dev->new_sampler({false, false, true});

        /* First registration lazily allocates pool BO + initializes NULL table */
        const uint64_t id_t0 = dev->get_texture_resource_id(t0);
        CHECK(id_t0 == 1u, "first bindless tex slot == 1");
        (void)dev->flush_bindless_dirty_ranges();

        /* Clear sync log; now register ONLY 1 sampler -> must flush EXACTLY 32 bytes! */
        be->clear_sync_log();
        const uint64_t id_s0 = dev->get_sampler_resource_id(s0);
        CHECK(id_s0 == 1u, "first bindless smp slot == 1");
        CHECK(be->sync_log().empty(), "get_sampler_resource_id should defer flush into DirtyRange!");
        const uint64_t flushed_s0 = dev->flush_bindless_dirty_ranges();
        CHECK(flushed_s0 == 32u, "single sampler flush MUST be exactly 32 bytes!");
        CHECK(be->sync_log().size() == 1u && be->sync_log()[0].size == 32u, "1 sync call of 32B");

        /* Second flush with no mutations -> 0 bytes, 0 sync calls! */
        be->clear_sync_log();
        CHECK(dev->flush_bindless_dirty_ranges() == 0u && be->sync_log().empty(), "clean table -> 0 flush");

        /* Register 3 adjacent samplers before flush -> coalesced into ONE 96-byte flush! */
        be->clear_sync_log();
        CHECK(dev->get_sampler_resource_id(s1) == 2u &&
              dev->get_sampler_resource_id(s2) == 3u &&
              dev->get_sampler_resource_id(s3) == 4u, "adjacent samplers 2..4");
        const uint64_t flushed_3s = dev->flush_bindless_dirty_ranges();
        CHECK(flushed_3s == 96u && be->sync_log().size() == 1u && be->sync_log()[0].size == 96u,
              "3 adjacent samplers MUST coalesce into 1 single 96B sync!");

        /* Register 1 texture -> flushes exact 32B desc + 512B payload = 544B (NOT 552 KiB!) */
        be->clear_sync_log();
        CHECK(dev->get_texture_resource_id(t1) == 2u, "tex slot 2");
        const uint64_t flushed_t1 = dev->flush_bindless_dirty_ranges();
        CHECK(flushed_t1 == 544u && be->sync_log().size() == 2u, "1 tex = 512B payload + 32B desc (544B total)");

        /* 4B. Anti-UAF: teardown_bindless() BEFORE texture & sampler destruction */
        dev->teardown_bindless();
        t0.reset();
        t1.reset();
        s0.reset();
        s1.reset();
        s2.reset();
        s3.reset();
    }

    /* 4C. Anti-UAF: ENTIRE NmMaliDevice destroyed BEFORE NmMaliSampler & standalone NmBindlessSlotGuard */
    {
        auto be = std::make_shared<SnapOptPandecodeBackend>();
        std::shared_ptr<NmMaliSampler> outliving_smp;
        NmBindlessSlotGuard outliving_guard;
        {
            auto dev = std::make_shared<NmMaliDevice>(be, cache_dir);
            outliving_smp = dev->new_sampler({true, true, true});
            CHECK(dev->get_sampler_resource_id(outliving_smp) == 1u, "sampler id 1");
            outliving_guard = NmBindlessSlotGuard(dev->bindless_alive_token(), dev, 2u, NmBindlessSlotGuard::Kind::Texture);
            /* dev destroyed right here while outliving_smp & outliving_guard still live! */
        }
        outliving_smp.reset();
        outliving_guard.release();
    }

    /* 4D. Concurrent teardown vs slot allocation/release stress test (ASan+UBSan race check) */
    {
        auto be = std::make_shared<SnapOptPandecodeBackend>();
        auto dev = std::make_shared<NmMaliDevice>(be, cache_dir);
        std::atomic<bool> go{false};
        std::vector<std::thread> workers;
        for (int ti = 0; ti < 4; ++ti) {
            workers.emplace_back([&, dev]() {
                while (!go.load(std::memory_order_acquire)) {}
                for (int k = 0; k < 64; ++k) {
                    auto smp = dev->new_sampler({true, true, true});
                    (void)dev->get_sampler_resource_id(smp);
                    if ((k & 7) == 0) (void)dev->flush_bindless_dirty_ranges();
                }
            });
        }
        go.store(true, std::memory_order_release);
        std::this_thread::sleep_for(std::chrono::microseconds(200));
        dev->teardown_bindless();
        for (auto &w : workers) w.join();
    }

    std::printf("[PASS] 4/6 snapopt_bindless_guard_and_dirty_range: 32B/96B/544B partial flush + teardown-before-dtor + 4-thread race ASan clean\n");
    return true;
}

/* ==================== Test 5: SIMD Shuffle/Broadcast + Quad Shuffle + quadgroup_index_in_threadgroup ==================== */
bool test_simd_quadgroup_compiler_and_pandecode(const std::string &cache_dir) {
    /* 5A. Verify air_metadata.cpp parses air.quadgroup_index_in_threadgroup / quadgroups_per_threadgroup / threads_per_quadgroup */
    {
        ModBuilder mb;
        const uint32_t tvoid = mb.t_void();
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t fn_t = mb.t_fn(tvoid, {ti32, ti32, ti32});
        const uint32_t fidx = mb.add_func("cs_qg_meta", fn_t, false);
        mb.begin_func_body(fidx, 1);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tvoid;
        mb.emit(fidx, 0, ret, false);

        /* LLVM/AIR metadata ID 0 is reserved as null; push dummy slot 0. */
        mb.mod.metadata.push_back(AirMetadata{});
        auto add_md = [&](AirMetadata m) {
            const uint32_t id = static_cast<uint32_t>(mb.mod.metadata.size());
            mb.mod.metadata.push_back(std::move(m));
            return id;
        };
        auto mk_str = [&](const char *s) { AirMetadata m{}; m.kind = MdKind::String; m.str = s; return add_md(m); };
        auto mk_u32 = [&](uint32_t v) { AirMetadata m{}; m.kind = MdKind::Value; m.val_id = mb.add_const_int(ti32, v); return add_md(m); };
        auto mk_node = [&](std::vector<uint32_t> ops) { AirMetadata m{}; m.kind = MdKind::Node; m.operands = std::move(ops); return add_md(m); };

        AirMetadata fn_m{}; fn_m.kind = MdKind::Value; fn_m.val_id = mb.mod.functions[fidx].value_id;
        const uint32_t fn_md = add_md(fn_m);
        const uint32_t a0 = mk_node({mk_u32(0), mk_str("air.quadgroup_index_in_threadgroup")});
        const uint32_t a1 = mk_node({mk_u32(1), mk_str("air.quadgroups_per_threadgroup")});
        const uint32_t a2 = mk_node({mk_u32(2), mk_str("air.threads_per_quadgroup")});
        const uint32_t args_md = mk_node({a0, a1, a2});
        const uint32_t empty_md = mk_node({});
        const uint32_t entry_md = mk_node({fn_md, empty_md, args_md});
        mb.mod.named_metadata["air.kernel"] = {entry_md};

        std::string merr;
        CHECK(nm::air::parse_air_metadata(mb.mod, merr), merr.c_str());
        CHECK(mb.mod.entries.size() == 1u && mb.mod.entries[0].inputs.size() == 3u, "3 quadgroup metadata inputs");
        CHECK(mb.mod.entries[0].inputs[0].kind == AirArgKind::QuadgroupIndexInThreadgroup, "QuadgroupIndexInThreadgroup");
        CHECK(mb.mod.entries[0].inputs[1].kind == AirArgKind::QuadgroupsPerThreadgroup, "QuadgroupsPerThreadgroup");
        CHECK(mb.mod.entries[0].inputs[2].kind == AirArgKind::ThreadsPerQuadgroup, "ThreadsPerQuadgroup");
    }

    /* 5B. Full AIR -> NIR -> Valhall v13 -> CSF v13 -> libpandecode-arch-v13 compute shader covering:
     * simd_shuffle, simd_shuffle_down, simd_shuffle_up, simd_shuffle_xor, simd_broadcast,
     * quad_shuffle (const & dynamic), quad_shuffle_xor (horiz/vert/diag), quad_shuffle_down/up,
     * quadgroup_index_in_threadgroup! */
    ModBuilder mb;
    const uint32_t tv = mb.t_void();
    const uint32_t ti32 = mb.t_int(32);
    const uint32_t tf32 = mb.t_float();
    const uint32_t tp_f = mb.t_ptr(tf32, 1);
    const uint32_t fn_t = mb.t_fn(tv, {tp_f, tp_f, ti32, ti32, ti32, ti32});
    const uint32_t fidx = mb.add_func("cs_simd_quad_all", fn_t, false);

    const uint32_t fn_ss   = mb.add_func("air.simd_shuffle.f32",      mb.t_fn(tf32, {tf32, ti32}), true);
    const uint32_t fn_ssd  = mb.add_func("air.simd_shuffle_down.f32", mb.t_fn(tf32, {tf32, ti32}), true);
    const uint32_t fn_ssu  = mb.add_func("air.simd_shuffle_up.f32",   mb.t_fn(tf32, {tf32, ti32}), true);
    const uint32_t fn_ssx  = mb.add_func("air.simd_shuffle_xor.f32",  mb.t_fn(tf32, {tf32, ti32}), true);
    const uint32_t fn_sb   = mb.add_func("air.simd_broadcast.f32",    mb.t_fn(tf32, {tf32, ti32}), true);
    const uint32_t fn_qsc  = mb.add_func("air.quad_shuffle.f32",      mb.t_fn(tf32, {tf32, ti32}), true);
    const uint32_t fn_qsx  = mb.add_func("air.quad_shuffle_xor.f32",  mb.t_fn(tf32, {tf32, ti32}), true);
    const uint32_t fn_qsd  = mb.add_func("air.quad_shuffle_down.f32", mb.t_fn(tf32, {tf32, ti32}), true);
    const uint32_t fn_qsu  = mb.add_func("air.quad_shuffle_up.f32",   mb.t_fn(tf32, {tf32, ti32}), true);

    const uint32_t c1 = mb.add_const_int(ti32, 1);
    const uint32_t c2 = mb.add_const_int(ti32, 2);
    const uint32_t c3 = mb.add_const_int(ti32, 3);

    mb.begin_func_body(fidx, 1);
    const auto &args = mb.mod.functions[fidx].arg_value_ids;
    /* args: [0]=in, [1]=out, [2]=tid, [3]=quadgroup_index_in_tg, [4]=quadgroups_per_tg, [5]=threads_per_quadgroup */
    AirInst gp_in{}; gp_in.kind = InstKind::Gep; gp_in.type_id = tp_f; gp_in.aux_type_id = tf32; gp_in.operands = {args[0], args[2]};
    const uint32_t p_in = mb.emit(fidx, 0, gp_in);
    AirInst ld{}; ld.kind = InstKind::Load; ld.type_id = tf32; ld.alignment = 4; ld.operands = {p_in};
    const uint32_t v0 = mb.emit(fidx, 0, ld);

    auto call2 = [&](uint32_t callee_idx, uint32_t a, uint32_t b) {
        AirInst c{}; c.kind = InstKind::Call; c.type_id = tf32;
        c.callee_val_id = mb.mod.functions[callee_idx].value_id;
        c.operands = {a, b};
        return mb.emit(fidx, 0, c);
    };
    auto fadd = [&](uint32_t a, uint32_t b) {
        AirInst add{}; add.kind = InstKind::BinOp; add.opcode = 0; add.type_id = tf32; add.operands = {a, b};
        return mb.emit(fidx, 0, add);
    };

    const uint32_t r1 = call2(fn_ss,  v0, args[3]); /* dynamic simd_shuffle using quadgroup_index */
    const uint32_t r2 = call2(fn_ssd, r1, c1);
    const uint32_t r3 = call2(fn_ssu, r2, c1);
    const uint32_t r4 = call2(fn_ssx, r3, c2);
    const uint32_t r5 = call2(fn_sb,  r4, c1);
    const uint32_t r6 = call2(fn_qsc, r5, c3);      /* const quad_shuffle */
    const uint32_t r7 = call2(fn_qsc, r6, args[3]); /* dynamic quad_shuffle */
    const uint32_t r8 = call2(fn_qsx, r7, c1);      /* quad_swap_horizontal */
    const uint32_t r9 = call2(fn_qsx, r8, c2);      /* quad_swap_vertical */
    const uint32_t r10 = call2(fn_qsx, r9, c3);     /* quad_swap_diagonal */
    const uint32_t r11 = call2(fn_qsd, r10, c1);    /* quad_shuffle_down */
    const uint32_t r12 = call2(fn_qsu, r11, c1);    /* quad_shuffle_up */

    AirInst i2f0{}; i2f0.kind = InstKind::Cast; i2f0.opcode = 4; /* UIToFP */ i2f0.type_id = tf32; i2f0.operands = {args[3]};
    const uint32_t f_qgi = mb.emit(fidx, 0, i2f0);
    AirInst i2f1{}; i2f1.kind = InstKind::Cast; i2f1.opcode = 4; i2f1.type_id = tf32; i2f1.operands = {args[4]};
    const uint32_t f_qgc = mb.emit(fidx, 0, i2f1);
    AirInst i2f2{}; i2f2.kind = InstKind::Cast; i2f2.opcode = 4; i2f2.type_id = tf32; i2f2.operands = {args[5]};
    const uint32_t f_tpq = mb.emit(fidx, 0, i2f2);

    const uint32_t acc = fadd(fadd(r12, f_qgi), fadd(f_qgc, f_tpq));

    AirInst gp_out{}; gp_out.kind = InstKind::Gep; gp_out.type_id = tp_f; gp_out.aux_type_id = tf32; gp_out.operands = {args[1], args[2]};
    const uint32_t p_out = mb.emit(fidx, 0, gp_out);
    AirInst st{}; st.kind = InstKind::Store; st.type_id = tv; st.alignment = 4; st.operands = {p_out, acc};
    mb.emit(fidx, 0, st, false);
    AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
    mb.emit(fidx, 0, ret, false);

    AirEntryPointMeta ep;
    ep.stage = AirStage::Compute;
    ep.func_val_id = mb.mod.functions[fidx].value_id;
    ep.func_name = "cs_simd_quad_all";
    ep.reqd_workgroup_size[0] = 64u; ep.reqd_workgroup_size[1] = 1u; ep.reqd_workgroup_size[2] = 1u;
    ep.inputs = {
        make_buf_arg(0, 0, 1, NM_AIR_ACCESS_READ, 0, 4),
        make_buf_arg(1, 1, 1, NM_AIR_ACCESS_WRITE, 0, 4),
        make_sys_arg(2, AirArgKind::ThreadPosInGrid),
        make_sys_arg(3, AirArgKind::QuadgroupIndexInThreadgroup),
        make_sys_arg(4, AirArgKind::QuadgroupsPerThreadgroup),
        make_sys_arg(5, AirArgKind::ThreadsPerQuadgroup),
    };

    NmMaliCompileOptions copts{};
    copts.capture_disasm = true;
    auto comp = nm_mali_compile_air_module(mb.mod, ep, copts);
    CHECK(comp.status == NM_MALI_OK && !comp.valhall_bytes.empty(), comp.error_detail.c_str());
    CHECK(comp.disasm_text.find("CLPER") != std::string::npos, "expected Valhall CLPER subgroup instructions");

    /* Run through NmMaliDevice -> CSF v13 -> libpandecode-arch-v13! */
    auto be = std::make_shared<SnapOptPandecodeBackend>();
    auto dev = std::make_shared<NmMaliDevice>(be, cache_dir);
    auto q = dev->new_command_queue();
    std::string err;
    auto lib = dev->new_library_with_prebuilt({{std::move(mb.mod), std::move(ep)}});
    auto fn = lib->new_function("cs_simd_quad_all", err); fn->library = lib;
    auto pso = dev->new_compute_pipeline(fn, NmMaliCompileOptions{}, err);
    CHECK(pso != nullptr, err.c_str());
    auto b0 = dev->new_buffer(256u, nullptr, err);
    auto b1 = dev->new_buffer(256u, nullptr, err);
    auto cb = q->new_command_buffer();
    auto enc = cb->new_compute_encoder();
    enc->set_pipeline(pso);
    enc->set_buffer(b0, 0u, 0u);
    enc->set_buffer(b1, 0u, 1u);
    enc->dispatch_threadgroups(2u, 1u, 1u);
    enc->end_encoding();
    CHECK(cb->commit_and_wait(err), err.c_str());
    CHECK(be->last_decoded().find("CLPER") != std::string::npos, "pandecode must disassemble Valhall CLPER");

    std::printf("[PASS] 5/6 snapopt_simd_quadgroup_e2e: simd_shuffle{,down,up,xor} + simd_broadcast + quad_shuffle{,xor,down,up} + quadgroup_index_in_threadgroup -> %uB Valhall (CLPER) pandecoded clean\n",
                comp.reflection.binary_bytes);
    return true;
}

/* ==================== Test 6: XR10 Format Mapping Audit, Packing Round-Trip & Mali v13 Pandecode ==================== */
bool test_xr10_format_mapping_and_pandecode(const std::string &cache_dir) {
    /* 6A. Validate metadata for all 4 Apple XR10 MTLPixelFormat enums */
    const uint32_t xr_fmts[4] = {552u, 553u, 554u, 555u};
    const uint32_t exp_bpp[4] = {8u, 8u, 4u, 4u};
    const bool exp_srgb[4] = {false, true, false, true};
    const bool exp_alpha[4] = {true, true, false, false};
    for (int i = 0; i < 4; ++i) {
        NmMaliCsfXr10FormatInfo info{};
        CHECK(nm_mali_csf_query_xr10_format_info(xr_fmts[i], &info), "query XR10 info");
        CHECK(info.bytes_per_pixel == exp_bpp[i] &&
              info.is_srgb == exp_srgb[i] &&
              info.has_alpha == exp_alpha[i] &&
              info.xr10_bias == 384 && info.xr10_scale == 510 &&
              !info.mali_v13_native_hw_support,
              "XR10 metadata must accurately report BPP, bias=384, scale=510, native_hw=false");
    }
    NmMaliCsfXr10FormatInfo neg{};
    CHECK(!nm_mali_csf_query_xr10_format_info(80u /* BGRA8Unorm */, &neg), "non-XR10 must return false");

    /* 6B. Exact Apple Metal XR10 extended-range [-0.752941, 1.25098] pack/unpack round-trip */
    const float samples[] = {-0.752941f, -0.5f, 0.0f, 0.25f, 0.5f, 1.0f, 1.25098f};
    for (float r : samples) {
        for (float g : samples) {
            const float b = 0.5f * (r + g);
            const float a = (r < 0.0f) ? 0.0f : 1.0f;
            const uint32_t p32 = nm_mali_csf_pack_bgr10_xr(r, g, b);
            CHECK((p32 >> 30u) == 0u, "BGR10_XR top 2 bits zero");
            float ur = 0, ug = 0, ub = 0;
            nm_mali_csf_unpack_bgr10_xr(p32, &ur, &ug, &ub);
            CHECK(std::fabs(ur - r) <= 0.002f && std::fabs(ug - g) <= 0.002f && std::fabs(ub - b) <= 0.002f,
                  "BGR10_XR round-trip accuracy <= 1/510");

            const uint64_t p64 = nm_mali_csf_pack_bgra10_xr(r, g, b, a);
            /* Verify 6 LSB zero padding in every 16-bit lane (Apple Metal spec) */
            CHECK(((p64 & 0x3FULL) == 0u) && (((p64 >> 16u) & 0x3FULL) == 0u) &&
                  (((p64 >> 32u) & 0x3FULL) == 0u) && (((p64 >> 48u) & 0x3FULL) == 0u),
                  "BGRA10_XR 6-bit LSB padding per 16-bit channel must be 0");
            float ur64 = 0, ug64 = 0, ub64 = 0, ua64 = 0;
            nm_mali_csf_unpack_bgra10_xr(p64, &ur64, &ug64, &ub64, &ua64);
            CHECK(std::fabs(ur64 - r) <= 0.002f && std::fabs(ug64 - g) <= 0.002f &&
                  std::fabs(ub64 - b) <= 0.002f && std::fabs(ua64 - a) <= 0.002f,
                  "BGRA10_XR round-trip accuracy <= 1/510");
        }
    }

    /* 6C. Verify Mali v13 libpandecode-arch-v13 clean RT + Texture packing for storage-compatible formats
     * (BGR10A2_UNORM 4Bpp, RGBA16_UNORM 8Bpp, RGBA16_FLOAT 8Bpp — the safe HDR/10-bit Mali v13 formats) */
    auto be = std::make_shared<SnapOptPandecodeBackend>();
    auto dev = std::make_shared<NmMaliDevice>(be, cache_dir);
    auto q = dev->new_command_queue();
    std::string err;

    auto vs = build_vs_tex_triangle();
    auto fs = build_fs_tex_fp16_deriv();
    auto lib = dev->new_library_with_prebuilt({{std::move(vs.mod), std::move(vs.ep)}, {std::move(fs.mod), std::move(fs.ep)}});
    auto f_vs = lib->new_function("vs_tex_triangle", err); f_vs->library = lib;
    auto f_fs = lib->new_function("fs_tex_fp16_deriv", err); f_fs->library = lib;

    const uint32_t safe_10_16_fmts[3] = {
        NM_MALI_CSF_FMT_BGR10A2_UNORM,
        NM_MALI_CSF_FMT_RGBA16_UNORM,
        NM_MALI_CSF_FMT_RGBA16_FLOAT,
    };
    auto vb0 = dev->new_buffer(256u, nullptr, err);
    auto vb1 = dev->new_buffer(256u, nullptr, err);
    auto smp = dev->new_sampler({true, true, true});

    for (uint32_t fmt : safe_10_16_fmts) {
        NmRenderPipelineDescriptor rpd{};
        rpd.vertex_fn = f_vs; rpd.fragment_fn = f_fs;
        rpd.color_count = 1u; rpd.color_formats[0] = fmt;
        auto pso = dev->new_render_pipeline(rpd, NmMaliCompileOptions{}, err);
        CHECK(pso != nullptr, err.c_str());
        auto src_t = dev->new_texture({64u, 64u, fmt, false, true, false, NmStorageMode::Shared, false}, err);
        auto dst_rt = dev->new_texture({64u, 64u, fmt, true, true, false, NmStorageMode::Shared, false}, err);
        CHECK(src_t && dst_rt, err.c_str());
        NmRenderPassDescriptor rp{};
        rp.colors.push_back({dst_rt, true, {0, 0, 0, 1}, true});
        auto cb = q->new_command_buffer();
        auto enc = cb->new_render_encoder(rp);
        enc->set_pipeline(pso);
        enc->set_vertex_buffer(vb0, 0u, 0u);
        enc->set_vertex_buffer(vb1, 0u, 1u);
        enc->set_fragment_texture(src_t, 0u);
        enc->set_fragment_sampler(smp, 0u);
        enc->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 3u);
        enc->end_encoding();
        CHECK(cb->commit_and_wait(err), err.c_str());
    }

    std::printf("[PASS] 6/6 snapopt_xr10_audit_and_pandecode: XR10 (552..555) pack/unpack round-trip (<=0.002 err) + Mali v13 BGR10A2/RGBA16U/RGBA16F pandecoded clean (supportsExtendedXR10Formats=NO verified)\n");
    return true;
}

} // namespace

int main(int argc, char **argv) {
    const std::string cache_dir = (argc >= 2 && argv[1][0]) ? argv[1] : "/tmp/nm-snapopt-unit-cache";
    gDumpDir = (argc >= 3 && argv[2][0]) ? argv[2] : "/tmp/nm-snapopt-unit-pandecode";
    std::filesystem::remove_all(cache_dir);
    std::filesystem::remove_all(gDumpDir);
    std::filesystem::create_directories(cache_dir);
    std::filesystem::create_directories(gDumpDir);

    int fails = 0;
    if (!test_small_handle_set(cache_dir + "/t1")) ++fails;
    if (!test_dirty_bit_tracker_and_carry(cache_dir + "/t2")) ++fails;
    if (!test_prebaked_descriptor_bit_exactness()) ++fails;
    if (!test_bindless_slot_guard_and_dirty_range(cache_dir + "/t4")) ++fails;
    if (!test_simd_quadgroup_compiler_and_pandecode(cache_dir + "/t5")) ++fails;
    if (!test_xr10_format_mapping_and_pandecode(cache_dir + "/t6")) ++fails;

    if (fails > 0) {
        std::fprintf(stderr, "SNAPOPT UNIT SUITE FAILED (%d failures)\n", fails);
        return 1;
    }
    std::printf("\nALL 6/6 WAVE 2.3 SNAPOPT UNIT + LIBPANDECODE-ARCH-V13 TESTS PASSED!\n");
    return 0;
}

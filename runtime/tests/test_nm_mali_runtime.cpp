// SPDX-License-Identifier: MIT
// Stage-10 NativeMaliMetal Phase 3: Pure C++20 Metal 3 Runtime Host ASan+UBSan + libpandecode-arch-v13 TDD Suite
#include "nm_mali_runtime.hpp"
#include "nm_mali_blit_kernels.hpp"
#include "nm_mali_test_shaders.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <vector>

/* Mesa pandecode headers (C++ safe: keep util outside extern "C") */
#include "util/rb_tree.h"
#include "util/simple_mtx.h"
#include "util/u_dynarray.h"

extern "C" {
#include "panfrost/lib/wrap.h"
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

/* Simulated Mali v13 backend that allocates page-aligned mmap BOs and runs Mesa's official
 * libpandecode-arch-v13.a over EVERY submitted Compute, Render (VT+Frag), and Blit CSF stream! */
class SimPandecodeBackend final : public INmMaliBackend {
public:
    SimPandecodeBackend() {
        nm_mali_csf_hw_props_violin_g925(&hw_);
        /* Reserve a simulated tiler heap ctx page */
        NmGpuAllocation heap_bo{};
        (void)alloc_bo(4096u, 4096u, false, heap_bo);
        tiler_heap_ctx_va_ = heap_bo.gpu_va;
    }

    ~SimPandecodeBackend() override {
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
        uint64_t aligned_sz = (size + 4095ULL) & ~4095ULL;
        void *p = ::mmap(nullptr, static_cast<size_t>(aligned_sz),
                         PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) return false;
        std::memset(p, 0, static_cast<size_t>(aligned_sz));

        uint64_t handle = next_handle_++;
        uint64_t va = next_va_;
        next_va_ += ((aligned_sz + 0xFFFFULL) & ~0xFFFFULL);
        out = NmGpuAllocation{handle, va, static_cast<uint8_t *>(p), aligned_sz, executable, false, false};
        bos_[handle] = out;
        bo_alloc_count_++;
        return true;
    }

    bool import_host_bo(void *user_ptr, uint64_t size, bool /*read_only*/, NmGpuAllocation &out) override {
        std::lock_guard<std::mutex> lk(mu_);
        if (!user_ptr || size == 0u || (reinterpret_cast<uintptr_t>(user_ptr) & 4095u) != 0u ||
            (size & 4095u) != 0u) {
            return false;
        }
        uint64_t handle = next_handle_++;
        uint64_t va = next_va_;
        next_va_ += ((size + 0xFFFFULL) & ~0xFFFFULL);
        out = NmGpuAllocation{handle, va, static_cast<uint8_t *>(user_ptr), size, false, false, true};
        bos_[handle] = out;
        bo_import_count_++;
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

    bool sync_cpu_to_gpu(const NmGpuAllocation & /*bo*/, uint64_t /*off*/, uint64_t /*sz*/) override {
        std::lock_guard<std::mutex> lk(mu_);
        sync_to_gpu_calls_++;
        return true;
    }

    bool sync_gpu_to_cpu(const NmGpuAllocation & /*bo*/, uint64_t /*off*/, uint64_t /*sz*/) override {
        std::lock_guard<std::mutex> lk(mu_);
        sync_to_cpu_calls_++;
        return true;
    }

    bool scanout_write_begin(uint64_t cmd_id, const uint64_t *aliases, uint32_t count) override {
        std::lock_guard<std::mutex> lk(mu_);
        scanout_begins_++;
        last_scanout_cmd_id_ = cmd_id;
        last_scanout_aliases_.assign(aliases, aliases + count);
        return true;
    }

    bool scanout_write_end(uint64_t cmd_id, bool completed) override {
        std::lock_guard<std::mutex> lk(mu_);
        if (cmd_id == last_scanout_cmd_id_ && completed) scanout_ends_ok_++;
        return true;
    }

    bool sync_written_aliases(const uint64_t *aliases, uint32_t count) override {
        std::lock_guard<std::mutex> lk(mu_);
        if (count > 0u) {
            sync_written_calls_++;
            last_written_aliases_.assign(aliases, aliases + count);
        }
        return true;
    }

    bool sync_dirty_aliases(const uint64_t *aliases, uint32_t count) override {
        std::lock_guard<std::mutex> lk(mu_);
        if (count > 0u) {
            sync_dirty_calls_++;
            last_dirty_aliases_.assign(aliases, aliases + count);
        }
        return true;
    }

    uint64_t tiler_heap_ctx_va() const override { return tiler_heap_ctx_va_; }
    uint64_t tiler_first_chunk_va() const override { return 0x70000000ULL; }
    uint32_t tiler_chunk_size() const override { return 2u * 1024u * 1024u; }

    bool submit_batch(const NmMaliGpuArena & /*arena*/, const NmMaliCsfBatchOut &batch, std::string &err) override {
        std::function<void()> hook;
        {
            std::lock_guard<std::mutex> lk(mu_);
            hook = submit_hook_;
        }
        if (hook) hook();
        std::lock_guard<std::mutex> lk(mu_);
        std::string label = "rt_sub_" + std::to_string(++submit_seq_) + "_batch";
        std::string decoded;
        if (!decode_stream(batch.cs_gpu_va, batch.cs_bytes, label, decoded, err)) return false;
        if (batch.compute_op_count > 0u && decoded.find("RUN_COMPUTE.x_axis") == std::string::npos) {
            err = label + ": missing RUN_COMPUTE.x_axis in batch pandecode";
            return false;
        }
        if (batch.render_pass_count > 0u &&
            ((batch.total_draw_count > 0u && decoded.find("RUN_IDVS2.early") == std::string::npos) ||
             decoded.find("RUN_FRAGMENT.tile_order=zorder") == std::string::npos)) {
            err = label + ": missing IDVS2 or RUN_FRAGMENT in batch pandecode";
            return false;
        }
        if (batch.intra_flush_count > 0u &&
            decoded.find("FLUSH_CACHE2.clean_invalidate_l2.clean_invalidate_lsc.invalidate_other") == std::string::npos) {
            err = label + ": missing intra-batch FLUSH_CACHE2 in batch pandecode";
            return false;
        }
        batch_submits_++;
        last_decoded_ = decoded;
        return true;
    }

    bool submit_compute(const NmMaliGpuArena & /*arena*/, const NmMaliCsfStreamOut &cs, std::string &err) override {
        std::lock_guard<std::mutex> lk(mu_);
        std::string label = "rt_sub_" + std::to_string(++submit_seq_) + "_compute";
        std::string decoded;
        if (!decode_stream(cs.cs_gpu_va, cs.cs_bytes, label, decoded, err)) return false;
        if (decoded.find("RUN_COMPUTE.x_axis") == std::string::npos) {
            err = label + ": missing RUN_COMPUTE.x_axis in pandecode";
            return false;
        }
        last_decoded_ = decoded;
        return true;
    }

    bool submit_render(const NmMaliGpuArena & /*arena*/, const NmMaliCsfRenderPassOut &rp, std::string &err) override {
        std::lock_guard<std::mutex> lk(mu_);
        uint64_t seq = ++submit_seq_;
        std::string vt_label = "rt_sub_" + std::to_string(seq) + "_render_vt";
        std::string fg_label = "rt_sub_" + std::to_string(seq) + "_render_frag";
        std::string vt_dec, fg_dec;
        if (!decode_stream(rp.vt_cs_gpu_va, rp.vt_cs_bytes, vt_label, vt_dec, err)) return false;
        if (!decode_stream(rp.frag_cs_gpu_va, rp.frag_cs_bytes, fg_label, fg_dec, err)) return false;
        if (vt_dec.find("RUN_IDVS2.early") == std::string::npos ||
            fg_dec.find("RUN_FRAGMENT.tile_order=zorder") == std::string::npos) {
            err = vt_label + ": missing IDVS2 or RUN_FRAGMENT in pandecode";
            return false;
        }
        last_decoded_ = vt_dec + "\n" + fg_dec;
        return true;
    }

    const std::string &last_decoded() const { return last_decoded_; }
    uint64_t total_decoded_streams() const { return decoded_streams_; }
    uint64_t batch_submits() const { return batch_submits_; }
    uint64_t sync_to_gpu_calls() const { return sync_to_gpu_calls_; }
    uint64_t sync_to_cpu_calls() const { return sync_to_cpu_calls_; }
    uint64_t bo_alloc_count() const { return bo_alloc_count_; }
    uint64_t bo_import_count() const { return bo_import_count_; }
    uint64_t scanout_begins() const { return scanout_begins_; }
    uint64_t scanout_ends_ok() const { return scanout_ends_ok_; }
    uint64_t sync_written_calls() const { return sync_written_calls_; }
    uint64_t sync_dirty_calls() const { return sync_dirty_calls_; }
    const std::vector<uint64_t> &last_scanout_aliases() const { return last_scanout_aliases_; }
    const std::vector<uint64_t> &last_dirty_aliases() const { return last_dirty_aliases_; }
    const std::vector<uint64_t> &last_written_aliases() const { return last_written_aliases_; }
    void set_submit_hook(std::function<void()> hook) {
        std::lock_guard<std::mutex> lk(mu_);
        submit_hook_ = std::move(hook);
    }

private:
    bool decode_stream(uint64_t cs_va, uint32_t cs_bytes, const std::string &label,
                       std::string &out_txt, std::string &err) {
        std::filesystem::path dump_path = gDumpDir / (label + ".pandecode.txt");
        FILE *fp = std::fopen(dump_path.c_str(), "w+");
        if (!fp) { err = "failed to open pandecode dump file"; return false; }

        struct pandecode_context *ctx = pandecode_create_context(false);
        ctx->dump_stream = fp;

        /* Inject every live BO so pandecode can resolve shaders, SRT, FAU, FBD, TILER_CONTEXT, etc. */
        for (const auto &kv : bos_) {
            const auto &b = kv.second;
            pandecode_inject_mmap(ctx, b.gpu_va, b.cpu_ptr, static_cast<size_t>(b.size_bytes), nullptr);
        }

        uint32_t regs[128];
        std::memset(regs, 0, sizeof(regs));
        /* Sentinel kernel registers r124..r127 */
        regs[124] = 0xCAFE0124u; regs[125] = 0xCAFE0125u;
        regs[126] = 0xCAFE0126u; regs[127] = 0xCAFE0127u;

        pandecode_interpret_cs(ctx, cs_va, cs_bytes, hw_.gpu_id, regs);
        ctx->dump_stream = nullptr;
        pandecode_destroy_context(ctx);
        std::fclose(fp);

        /* Restore PROT_READ | PROT_WRITE on all mmap BOs (pandecode_inject_mmap calls mprotect PROT_READ) */
        for (const auto &kv : bos_) {
            const auto &b = kv.second;
            (void)::mprotect(b.cpu_ptr, static_cast<size_t>(b.size_bytes), PROT_READ | PROT_WRITE);
        }

        if (regs[124] != 0xCAFE0124u || regs[125] != 0xCAFE0125u ||
            regs[126] != 0xCAFE0126u || regs[127] != 0xCAFE0127u) {
            err = label + ": kernel-reserved CS registers r124..r127 clobbered!";
            return false;
        }

        std::ifstream ifs(dump_path);
        out_txt.assign((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        const char *bad_tokens[] = {"// XXX:", "unknown memory", "buffer overrun", "ERROR:"};
        for (const char *tok : bad_tokens) {
            if (out_txt.find(tok) != std::string::npos) {
                err = label + ": pandecode reported error token '" + tok + "'";
                return false;
            }
        }
        decoded_streams_++;
        return true;
    }

    NmMaliCsfHwProps hw_{};
    uint64_t next_handle_ = 1u;
    uint64_t next_va_ = 0x20000000ULL;
    uint64_t tiler_heap_ctx_va_ = 0u;
    uint64_t submit_seq_ = 0u;
    uint64_t batch_submits_ = 0u;
    uint64_t decoded_streams_ = 0u;
    uint64_t sync_to_gpu_calls_ = 0u;
    uint64_t sync_to_cpu_calls_ = 0u;
    uint64_t bo_alloc_count_ = 0u;
    uint64_t bo_import_count_ = 0u;
    uint64_t scanout_begins_ = 0u;
    uint64_t scanout_ends_ok_ = 0u;
    uint64_t sync_written_calls_ = 0u;
    uint64_t sync_dirty_calls_ = 0u;
    uint64_t last_scanout_cmd_id_ = 0u;
    std::vector<uint64_t> last_scanout_aliases_;
    std::vector<uint64_t> last_dirty_aliases_;
    std::vector<uint64_t> last_written_aliases_;
    std::map<uint64_t, NmGpuAllocation> bos_;
    std::string last_decoded_;
    std::function<void()> submit_hook_;
    mutable std::mutex mu_;
};

#define CHECK(cond, msg)                                                                       \
    do {                                                                                       \
        if (!(cond)) {                                                                         \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));             \
            return false;                                                                      \
        }                                                                                      \
    } while (0)

bool run_full_runtime_suite(const std::string &cache_dir) {
    auto be = std::make_shared<SimPandecodeBackend>();
    auto dev = std::make_shared<NmMaliDevice>(be, cache_dir);
    auto queue = dev->new_command_queue();
    std::string err;

    /* Prepare synthetic AIR library containing VS, FS, Texture FS, and Compute SSBO */
    auto cs_s = build_cs_ssbo_add();
    auto vs_c = build_vs_color_triangle();
    auto fs_c = build_fs_color_passthrough();
    auto vs_t = build_vs_tex_triangle();
    auto fs_t = build_fs_tex_fp16_deriv();

    auto lib = dev->new_library_with_prebuilt({
        {std::move(cs_s.mod), std::move(cs_s.ep)},
        {std::move(vs_c.mod), std::move(vs_c.ep)},
        {std::move(fs_c.mod), std::move(fs_c.ep)},
        {std::move(vs_t.mod), std::move(vs_t.ep)},
        {std::move(fs_t.mod), std::move(fs_t.ep)},
    });
    auto get_fn = [&](const std::string &name) {
        auto f = lib->new_function(name, err);
        if (f) f->library = lib;
        return f;
    };

    /* 1. Compute Pipeline + Buffer + Dispatch */
    auto fn_cs = get_fn("cs_ssbo_add");
    CHECK(fn_cs != nullptr, "find cs_ssbo_add");
    auto cs_pso = dev->new_compute_pipeline(fn_cs, NmMaliCompileOptions{}, err);
    CHECK(cs_pso != nullptr && cs_pso->cache_source == NmValhallCacheLookupSource::Miss,
          "cold compute pipeline compile");

    std::vector<float> init_data(64, 3.0f);
    auto buf_in = dev->new_buffer(64u * sizeof(float), init_data.data(), err);
    auto buf_out = dev->new_buffer(64u * sizeof(float), nullptr, err);
    CHECK(buf_in && buf_out, "buffer allocation");

    {
        auto cb = queue->new_command_buffer();
        auto enc = cb->new_compute_encoder();
        enc->set_pipeline(cs_pso);
        enc->set_buffer(buf_in, 0u, 0u);
        enc->set_buffer(buf_out, 0u, 1u);
        enc->dispatch_threadgroups(1u, 1u, 1u);
        enc->end_encoding();
        bool handler_fired = false;
        cb->add_completed_handler([&](NmMaliCommandBuffer &c) {
            handler_fired = (c.status() == NmCommandBufferStatus::Completed);
        });
        CHECK(cb->commit_and_wait(err), err.c_str());
        CHECK(handler_fired, "completed handler did not fire");
    }
    std::printf("[PASS] 1/6 runtime_compute_dispatch: cold compile + pandecode + completion handler OK\n");

    /* 2. Texture-over-Buffer (Zero-Copy Aligned + Transparent Unaligned Freeform Shadow) */
    auto backing_buf = dev->new_buffer(128u * 1024u, nullptr, err);
    CHECK(backing_buf != nullptr, "backing buffer alloc");
    /* Pattern inside unaligned region (offset=20, 50x16 RGBA8, bytesPerRow=200 -> NOT 64B aligned!) */
    for (uint32_t y = 0; y < 16u; ++y) {
        for (uint32_t x = 0; x < 50u; ++x) {
            uint8_t *px = backing_buf->contents() + 20u + y * 200u + x * 4u;
            px[0] = static_cast<uint8_t>(x);
            px[1] = static_cast<uint8_t>(y);
            px[2] = 0xAAu;
            px[3] = 0xFFu;
        }
    }

    NmTextureDescriptor td_aligned{64u, 64u, NM_MALI_CSF_FMT_RGBA8_UNORM, false, true, false};
    auto tex_zero_copy = backing_buf->new_texture_view(td_aligned, 4096u, 256u, err);
    CHECK(tex_zero_copy && tex_zero_copy->is_zero_copy_alias(), "expected zero-copy buffer alias");

    NmTextureDescriptor td_unaligned{50u, 16u, NM_MALI_CSF_FMT_RGBA8_UNORM, true, true, false};
    auto tex_shadowed = backing_buf->new_texture_view(td_unaligned, 20u, 200u, err);
    CHECK(tex_shadowed && tex_shadowed->is_shadow_alias(), "expected transparent shadow alias for Freeform");

    /* Verify shadow_in copied unaligned pixels faithfully into 64B-aligned shadow texture */
    std::vector<uint8_t> readback(50u * 16u * 4u, 0u);
    CHECK(tex_shadowed->get_bytes(readback.data(), 200u, 0u, 0u, 50u, 16u), "get_bytes on shadow");
    CHECK(readback[(7u * 50u + 23u) * 4u + 0u] == 23u &&
          readback[(7u * 50u + 23u) * 4u + 1u] == 7u &&
          readback[(7u * 50u + 23u) * 4u + 2u] == 0xAAu,
          "unaligned shadow row sync-in pixel mismatch");

    /* Use BOTH buffer-aliased textures in a 3D render pass (sampling tex_zero_copy -> rendering to tex_shadowed!) */
    auto fn_vst = get_fn("vs_tex_triangle");
    auto fn_fst = get_fn("fs_tex_fp16_deriv");
    NmRenderPipelineDescriptor rpd_tex{};
    rpd_tex.vertex_fn = fn_vst;
    rpd_tex.fragment_fn = fn_fst;
    rpd_tex.color_count = 1u;
    rpd_tex.color_formats[0] = NM_MALI_CSF_FMT_RGBA8_UNORM;
    auto tex_pso = dev->new_render_pipeline(rpd_tex, NmMaliCompileOptions{}, err);
    CHECK(tex_pso != nullptr, err.c_str());

    auto vb0 = dev->new_buffer(256u, nullptr, err);
    auto vb1 = dev->new_buffer(256u, nullptr, err);
    auto smp = dev->new_sampler(NmSamplerDescriptor{true, true, true});
    {
        NmRenderPassDescriptor rp{};
        rp.colors.push_back({tex_shadowed, true, {0.2f, 0.4f, 0.6f, 1.0f}, true});
        auto cb = queue->new_command_buffer();
        auto enc = cb->new_render_encoder(rp);
        enc->set_pipeline(tex_pso);
        enc->set_vertex_buffer(vb0, 0u, 0u);
        enc->set_vertex_buffer(vb1, 0u, 1u);
        enc->set_fragment_texture(tex_zero_copy, 0u);
        enc->set_fragment_sampler(smp, 0u);
        enc->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 3u);
        enc->end_encoding();
        CHECK(cb->commit_and_wait(err), err.c_str());
    }
    std::printf("[PASS] 2/6 runtime_texture_over_buffer: zero-copy + Freeform unaligned shadow both pandecoded clean\n");

    /* 3. Native NoAttachmentPass (Freeform fix) */
    auto fn_vsc = get_fn("vs_color_triangle");
    auto fn_fsc = get_fn("fs_color_passthrough");
    NmRenderPipelineDescriptor rpd_noatt{};
    rpd_noatt.vertex_fn = fn_vsc;
    rpd_noatt.fragment_fn = fn_fsc;
    rpd_noatt.color_count = 0u;
    auto noatt_pso = dev->new_render_pipeline(rpd_noatt, NmMaliCompileOptions{}, err);
    CHECK(noatt_pso != nullptr, err.c_str());
    {
        NmRenderPassDescriptor rp{};
        rp.default_width = 64u;
        rp.default_height = 64u;
        auto cb = queue->new_command_buffer();
        auto enc = cb->new_render_encoder(rp);
        enc->set_pipeline(noatt_pso);
        enc->set_vertex_buffer(vb0, 0u, 0u);
        enc->set_vertex_buffer(vb1, 0u, 1u);
        enc->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 3u);
        enc->end_encoding();
        CHECK(cb->commit_and_wait(err), err.c_str());
        CHECK(be->last_decoded().find("Write Enable: false") != std::string::npos,
              "NoAttachmentPass missing Write Enable: false");
    }
    std::printf("[PASS] 3/6 runtime_no_attachment_pass: native Freeform NoAttachmentPass pandecoded clean\n");

    /* 4. 2x MRT (BGRA8UnormSRGB + RGBA16Float) + Dual-Plane Depth32Float_Stencil8 + Alpha Blend */
    auto rt_srgb = dev->new_texture({128u, 128u, NM_MALI_CSF_FMT_BGRA8_SRGB, true, true, false}, err);
    auto rt_fp16 = dev->new_texture({128u, 128u, NM_MALI_CSF_FMT_RGBA16_FLOAT, true, true, false}, err);
    auto ds_tex = dev->new_texture({128u, 128u, NM_MALI_CSF_FMT_DEPTH32_FLOAT_STENCIL8, true, true, false}, err);
    CHECK(rt_srgb && rt_fp16 && ds_tex && ds_tex->has_depth_plane() && ds_tex->has_stencil_plane(),
          "MRT + dual-plane D32F_S8 allocation");

    NmRenderPipelineDescriptor rpd_mrt{};
    rpd_mrt.vertex_fn = fn_vsc;
    rpd_mrt.fragment_fn = fn_fsc;
    rpd_mrt.color_count = 2u;
    rpd_mrt.color_formats[0] = NM_MALI_CSF_FMT_BGRA8_SRGB;
    rpd_mrt.color_blends[0].blend_enable = true;
    rpd_mrt.color_blends[0].color_write_mask = 0xFu;
    rpd_mrt.color_blends[0].rgb_op = NM_MALI_CSF_BOP_ADD;
    rpd_mrt.color_blends[0].rgb_src_factor = NM_MALI_CSF_BF_SRC_ALPHA;
    rpd_mrt.color_blends[0].rgb_dst_factor = NM_MALI_CSF_BF_ONE_MINUS_SRC_ALPHA;
    rpd_mrt.color_blends[0].alpha_op = NM_MALI_CSF_BOP_ADD;
    rpd_mrt.color_blends[0].alpha_src_factor = NM_MALI_CSF_BF_ONE;
    rpd_mrt.color_blends[0].alpha_dst_factor = NM_MALI_CSF_BF_ONE_MINUS_SRC_ALPHA;
    rpd_mrt.color_formats[1] = NM_MALI_CSF_FMT_RGBA16_FLOAT;
    rpd_mrt.depth_format = NM_MALI_CSF_FMT_DEPTH32_FLOAT_STENCIL8;
    rpd_mrt.stencil_format = NM_MALI_CSF_FMT_DEPTH32_FLOAT_STENCIL8;
    auto mrt_pso = dev->new_render_pipeline(rpd_mrt, NmMaliCompileOptions{}, err);
    CHECK(mrt_pso != nullptr, err.c_str());

    NmMaliCsfDepthStencilState dss_desc{};
    dss_desc.depth_test_enable = true;
    dss_desc.depth_write_enable = true;
    dss_desc.depth_compare = NM_MALI_CSF_CMP_LESS_EQUAL;
    dss_desc.stencil_test_enable = true;
    dss_desc.front_compare = NM_MALI_CSF_CMP_ALWAYS;
    dss_desc.front_zpass = NM_MALI_CSF_STENCIL_REPLACE;
    dss_desc.back_compare = NM_MALI_CSF_CMP_ALWAYS;
    dss_desc.back_zpass = NM_MALI_CSF_STENCIL_REPLACE;
    dss_desc.read_mask = 0xFFu; dss_desc.write_mask = 0xFFu;
    auto dss = dev->new_depth_stencil_state(dss_desc);

    {
        NmRenderPassDescriptor rp{};
        rp.colors.push_back({rt_srgb, true, {0.1f, 0.2f, 0.3f, 1.0f}, true});
        rp.colors.push_back({rt_fp16, true, {0.0f, 0.0f, 0.0f, 1.0f}, true});
        rp.depth = {ds_tex, true, 1.0f, true};
        rp.stencil = {ds_tex, true, 0x00u, true};

        auto cb = queue->new_command_buffer();
        auto enc = cb->new_render_encoder(rp);
        enc->set_pipeline(mrt_pso);
        enc->set_depth_stencil_state(dss);
        enc->set_stencil_reference_value(0x33u);
        enc->set_cull_mode(false, true, false);
        enc->set_scissor_rect(8u, 8u, 112u, 112u);
        enc->set_vertex_buffer(vb0, 0u, 0u);
        enc->set_vertex_buffer(vb1, 0u, 1u);
        enc->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 3u);
        enc->end_encoding();
        CHECK(cb->commit_and_wait(err), err.c_str());
        CHECK(be->last_decoded().find("Has ZS CRC Extension: true") != std::string::npos &&
              be->last_decoded().find("Mode: Fixed-Function") != std::string::npos &&
              be->last_decoded().find("Render Target Count: 2") != std::string::npos,
              "MRT/ZS/Blend pandecode verification failed");
    }
    std::printf("[PASS] 4/6 runtime_mrt_srgb_ds_blend: 2x MRT + dual-plane D32F_S8 + Alpha Blend pandecoded clean\n");

    /* 5. Full MTLBlitCommandEncoder including Single-Plane Depth & Single-Plane Stencil Blits (PR #64) */
    auto ds_tex2 = dev->new_texture({128u, 128u, NM_MALI_CSF_FMT_DEPTH32_FLOAT_STENCIL8, true, true, false}, err);
    auto staging_z = dev->new_buffer(128u * 128u * 4u, nullptr, err);
    auto staging_s = dev->new_buffer(128u * 128u * 4u, nullptr, err);
    CHECK(ds_tex2 && staging_z && staging_s, "blit staging alloc");

    {
        auto cb = queue->new_command_buffer();
        auto bl = cb->new_blit_encoder();
        CHECK(bl->fill_buffer(staging_z, 0u, 4096u, 0xABu), "fill_buffer");
        CHECK(bl->copy_from_buffer(staging_z, 0u, staging_s, 0u, 4096u), "copy_from_buffer");
        CHECK(bl->copy_from_buffer_to_texture(staging_z, 0u, 128u * 4u, rt_srgb, 0u, 0u, 128u, 128u, NmBlitAspect::Color),
              "copy_from_buffer_to_texture Color");
        /* Single-plane Depth32Float extraction from dual-plane Depth32Float_Stencil8 */
        CHECK(bl->copy_from_texture_to_buffer(ds_tex, 0u, 0u, 128u, 128u, staging_z, 0u, 128u * 4u, NmBlitAspect::DepthOnly),
              "single-plane DepthOnly blit");
        /* Single-plane Stencil8 texture-to-texture blit between two Depth32Float_Stencil8 textures */
        CHECK(bl->copy_from_texture_to_texture(ds_tex, 0u, 0u, ds_tex2, 0u, 0u, 128u, 128u, NmBlitAspect::StencilOnly),
              "single-plane StencilOnly blit");
        /* Contract-7: Color aspect on dual-plane D32F_S8 MUST be rejected */
        CHECK(!bl->copy_from_texture_to_texture(ds_tex, 0u, 0u, ds_tex2, 0u, 0u, 64u, 64u, NmBlitAspect::Color),
              "Color aspect on D32F_S8 must fail");
        bl->end_encoding();
        CHECK(cb->commit_and_wait(err), err.c_str());
    }
    auto t1 = dev->telemetry();
    CHECK(t1.submits_blit == 5u && t1.single_plane_ds_blits == 2u &&
          t1.buffer_alias_zero_copy == 1u && t1.buffer_alias_shadowed == 1u &&
          t1.no_attachment_passes == 1u,
          "runtime telemetry mismatch");
    std::printf("[PASS] 5/6 runtime_blit_and_single_plane_ds: 5/5 blits (incl. DepthOnly + StencilOnly) pandecoded clean\n");

    /* 6. Simulated Reboot: Fresh NmMaliDevice on same .nmvalhall cache dir -> 100% DiskHit + Contract-7 checks */
    {
        auto be2 = std::make_shared<SimPandecodeBackend>();
        auto dev2 = std::make_shared<NmMaliDevice>(be2, cache_dir);
        auto cs2 = build_cs_ssbo_add();
        auto lib2 = dev2->new_library_with_prebuilt({{std::move(cs2.mod), std::move(cs2.ep)}});
        auto fn2 = lib2->new_function("cs_ssbo_add", err);
        fn2->library = lib2;
        auto pso2 = dev2->new_compute_pipeline(fn2, NmMaliCompileOptions{}, err);
        CHECK(pso2 && pso2->cache_source == NmValhallCacheLookupSource::DiskHit,
              "rebooted NmMaliDevice expected DiskHit on cs_ssbo_add");
        auto blit_pso2 = dev2->get_blit_2d_u8_pso(err);
        CHECK(blit_pso2 && blit_pso2->cache_source == NmValhallCacheLookupSource::DiskHit,
              "rebooted NmMaliDevice expected DiskHit on built-in stencil blit kernel");

        /* Negative controls */
        CHECK(dev2->new_buffer(0u, nullptr, err) == nullptr, "zero-length buffer must fail");
        CHECK(lib2->new_function("does_not_exist", err) == nullptr, "missing function must fail");
        auto small_buf = dev2->new_buffer(256u, nullptr, err);
        CHECK(small_buf->new_texture_view({64u, 64u, NM_MALI_CSF_FMT_RGBA8_UNORM, false, true, false}, 0u, 256u, err) == nullptr,
              "overflowing texture-over-buffer must fail");
    }
    std::printf("[PASS] 6/10 runtime_reboot_disk_cache_and_negatives: DiskHit=100%% + 3/3 Contract-7 rejections OK\n");

    /* 7. Phase 4: AFBC 16x16 Private Sampled Texture & Render Target + Mali v13 HSR Prepass */
    {
        NmTextureDescriptor afbc_tex_d{128u, 128u, NM_MALI_CSF_FMT_RGBA8_UNORM, false, true, false,
                                       NmStorageMode::Private, true};
        NmTextureDescriptor afbc_rt_d{256u, 256u, NM_MALI_CSF_FMT_BGRA8_SRGB, true, true, false,
                                      NmStorageMode::Private, true};
        NmTextureDescriptor depth_d{256u, 256u, NM_MALI_CSF_FMT_DEPTH32_FLOAT, true, false, false,
                                    NmStorageMode::Private, false};
        auto afbc_tex = dev->new_texture(afbc_tex_d, err);
        auto afbc_rt = dev->new_texture(afbc_rt_d, err);
        auto depth_rt = dev->new_texture(depth_d, err);
        CHECK(afbc_tex && afbc_tex->is_afbc(), "Private RGBA8 must auto-select AFBC 16x16");
        CHECK(afbc_rt && afbc_rt->is_afbc(), "Private BGRA8_SRGB RT must auto-select AFBC 16x16");
        CHECK(depth_rt && depth_rt->has_depth_plane(), "Depth32Float alloc");
        uint32_t dummy_px = 0;
        CHECK(!afbc_tex->replace_region(0, 0, 1, 1, &dummy_px, 4), "Contract-7: CPU linear replace_region on AFBC must fail");

        NmMaliCsfDepthStencilState z_less{};
        z_less.depth_test_enable = true;
        z_less.depth_write_enable = true;
        z_less.depth_compare = NM_MALI_CSF_CMP_LESS;
        auto z_dss = dev->new_depth_stencil_state(z_less);

        NmRenderPassDescriptor rp{};
        rp.colors.push_back({afbc_rt, true, {0.1f, 0.2f, 0.3f, 1.0f}, true});
        rp.depth = {depth_rt, true, 1.0f, true};
        rp.enable_hsr_prepass = true;

        auto cb = queue->new_command_buffer();
        auto enc = cb->new_render_encoder(rp);
        enc->set_pipeline(tex_pso);
        enc->set_depth_stencil_state(z_dss);
        enc->set_vertex_buffer(vb0, 0u, 0u);
        enc->set_vertex_buffer(vb1, 0u, 1u);
        enc->set_fragment_texture(afbc_tex, 0u);
        enc->set_fragment_sampler(smp, 0u);
        enc->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 3u);
        enc->end_encoding();
        CHECK(cb->commit_and_wait(err), err.c_str());
        CHECK(be->last_decoded().find("Plane type: AFBC") != std::string::npos &&
              be->last_decoded().find("AFBC RGB Color Render Target 0:") != std::string::npos &&
              be->last_decoded().find("HSR Prepass Enable: true") != std::string::npos &&
              be->last_decoded().find("HSR Can Cull: true") != std::string::npos,
              "AFBC 16x16 + HSR Prepass pandecode verification failed");
    }
    std::printf("[PASS] 7/10 runtime_afbc_16x16_and_hsr_prepass: AFBC tex + AFBC RT + HSR Prepass pandecoded clean\n");

    /* 8. Phase 4: TBDR Memoryless Color & Depth (ZERO DRAM BO allocation!) */
    {
        const uint64_t allocs_before = be->bo_alloc_count();
        /* 3200x2136 (Xiaomi Pad 7S Pro native panel resolution) Memoryless Z32F + Transient Color = 54.68 MiB saved! */
        NmTextureDescriptor mem_z_big{3200u, 2136u, NM_MALI_CSF_FMT_DEPTH32_FLOAT, true, false, false,
                                      NmStorageMode::Memoryless, false};
        NmTextureDescriptor mem_c_big{3200u, 2136u, NM_MALI_CSF_FMT_RGBA8_UNORM, true, false, false,
                                      NmStorageMode::Memoryless, false};
        auto z_big = dev->new_texture(mem_z_big, err);
        auto c_big = dev->new_texture(mem_c_big, err);
        CHECK(z_big && z_big->is_memoryless() && z_big->allocated_bytes() == 0u, "Memoryless big Z32F");
        CHECK(c_big && c_big->is_memoryless() && c_big->allocated_bytes() == 0u, "Memoryless big RGBA8");
        CHECK(be->bo_alloc_count() == allocs_before, "Memoryless textures MUST NOT allocate any DRAM BO!");
        CHECK(dev->telemetry().memoryless_bytes_saved >= 52ULL * 1024ULL * 1024ULL,
              "Expected >= 52 MiB (54.68 MB) saved for 3200x2136 Memoryless Color + Depth");

        /* Render pass with Memoryless RT0 + Linear RT1 + Memoryless Depth */
        auto mem_rt0 = dev->new_texture({128u, 128u, NM_MALI_CSF_FMT_RGBA8_UNORM, true, false, false,
                                         NmStorageMode::Memoryless, false}, err);
        auto mem_z = dev->new_texture({128u, 128u, NM_MALI_CSF_FMT_DEPTH32_FLOAT, true, false, false,
                                       NmStorageMode::Memoryless, false}, err);
        CHECK(mem_rt0 && mem_z && be->bo_alloc_count() == allocs_before, "Small memoryless zero BO");

        NmRenderPassDescriptor rp{};
        rp.colors.push_back({mem_rt0, true, {0.0f, 0.0f, 0.0f, 1.0f}, false});
        rp.colors.push_back({rt_srgb, true, {0.2f, 0.2f, 0.2f, 1.0f}, true});
        rp.depth = {mem_z, true, 1.0f, false};
        auto cb = queue->new_command_buffer();
        auto enc = cb->new_render_encoder(rp);
        enc->set_pipeline(mrt_pso);
        enc->set_vertex_buffer(vb0, 0u, 0u);
        enc->set_vertex_buffer(vb1, 0u, 1u);
        enc->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 3u);
        enc->end_encoding();
        CHECK(cb->commit_and_wait(err), err.c_str());
        CHECK(be->last_decoded().find("Write Enable: false") != std::string::npos &&
              be->last_decoded().find("Z Write Enable: false") != std::string::npos,
              "TBDR Memoryless pandecode verification failed");
    }
    std::printf("[PASS] 8/10 runtime_tbdr_memoryless_zero_dram: 0 BO allocs (saved %.2f MiB at 3200x2136) pandecoded clean\n",
                double(dev->telemetry().memoryless_bytes_saved) / (1024.0 * 1024.0));

    /* 9. Phase 4: True Multi-Draw Single-FBD Batching + UINT16/UINT32 Indexed Draws + set_*_bytes */
    {
        const uint16_t idx16_data[6] = {0, 1, 2, 0, 2, 1};
        const uint32_t idx32_data[6] = {0, 1, 2, 2, 1, 0};
        auto ib16 = dev->new_buffer(sizeof(idx16_data), idx16_data, err);
        auto ib32 = dev->new_buffer(sizeof(idx32_data), idx32_data, err);
        CHECK(ib16 && ib32, "index buffer allocation");

        const uint64_t renders_before = dev->telemetry().submits_render;
        const uint64_t draws_before = dev->telemetry().batched_render_draws;
        const uint64_t idx_before = dev->telemetry().indexed_draws;

        const float inline_pos[12] = {-0.5f,-0.5f,0,1, 0.5f,-0.5f,0,1, 0,0.5f,0,1};
        const float inline_col[4] = {1.0f, 0.5f, 0.25f, 1.0f};

        NmRenderPassDescriptor rp{};
        rp.colors.push_back({rt_srgb, true, {0.0f, 0.0f, 0.0f, 1.0f}, true});
        auto cb = queue->new_command_buffer();
        auto enc = cb->new_render_encoder(rp);
        enc->set_pipeline(mrt_pso);
        /* Draw 0: Non-indexed using inline set_vertex_bytes & set_fragment_bytes! */
        enc->set_vertex_bytes(inline_pos, sizeof(inline_pos), 0u);
        enc->set_vertex_buffer(vb1, 0u, 1u);
        enc->set_fragment_bytes(inline_col, sizeof(inline_col), 0u);
        enc->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 3u);
        /* Draw 1: UINT16 indexed */
        enc->set_vertex_buffer(vb0, 0u, 0u);
        enc->draw_indexed_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 6u, NM_MALI_CSF_INDEX_UINT16, ib16, 0u, 2u, 0u, 0u);
        /* Draw 2: UINT32 indexed with custom scissor */
        enc->set_scissor_rect(4u, 4u, 64u, 64u);
        enc->draw_indexed_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 6u, NM_MALI_CSF_INDEX_UINT32, ib32, 0u, 1u, 1u, 0u);
        /* Draw 3: Non-indexed */
        enc->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 3u);
        enc->end_encoding();

        /* Also verify ComputeEncoder::set_bytes in same command buffer */
        auto cenc = cb->new_compute_encoder();
        cenc->set_pipeline(cs_pso);
        cenc->set_bytes(inline_pos, sizeof(inline_pos), 0u);
        cenc->set_buffer(buf_out, 0u, 1u);
        cenc->dispatch_threadgroups(1u, 1u, 1u);
        cenc->end_encoding();

        CHECK(cb->commit_and_wait(err), err.c_str());
        const auto tm = dev->telemetry();
        CHECK(tm.submits_render - renders_before == 1u, "4 draws in one encoder MUST batch into 1 render pass submit!");
        CHECK(tm.batched_render_draws - draws_before == 4u, "expected 4 batched draws recorded");
        CHECK(tm.indexed_draws - idx_before == 2u, "expected 2 indexed draws recorded");
    }
    std::printf("[PASS] 9/10 runtime_multidraw_single_fbd_indexed_inline: 4 draws (NonIdx+U16+U32+setBytes) -> 1 FBD submit OK\n");

    /* 10. Phase 4: Zero-Copy IOSurface Import + IOSurfaceGetSeed Dedup + Scanout Fence + Heap/SharedEvent/Fence */
    {
        /* Page-aligned host buffers simulating two IOSurfaces */
        const size_t surf_bytes = 128u * 128u * 4u;
        void *src_host = ::mmap(nullptr, surf_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        void *dst_host = ::mmap(nullptr, surf_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        CHECK(src_host != MAP_FAILED && dst_host != MAP_FAILED, "host iosurface mmap");

        uint32_t mock_seed = 42u;
        NmTextureDescriptor iso_src_d{128u, 128u, NM_MALI_CSF_FMT_RGBA8_UNORM, false, true, false};
        NmTextureDescriptor iso_dst_d{128u, 128u, NM_MALI_CSF_FMT_BGRA8_SRGB, true, true, false};
        auto iso_src = dev->new_texture_from_iosurface(iso_src_d, src_host, surf_bytes, 128u * 4u, 1001u,
                                                       [&]() { return mock_seed; }, false, err);
        auto iso_dst = dev->new_texture_from_iosurface(iso_dst_d, dst_host, surf_bytes, 128u * 4u, 1002u,
                                                       []() { return 1u; }, true /* is_scanout */, err);
        CHECK(iso_src && iso_dst && iso_src->is_iosurface() && iso_dst->is_scanout(), err.c_str());

        /* Render 3 frames: Frame 1 seed=42 (flush), Frame 2 seed=42 (SKIP!), Frame 3 seed=43 (flush) */
        for (int frame = 0; frame < 3; ++frame) {
            if (frame == 2) mock_seed = 43u;
            NmRenderPassDescriptor rp{};
            rp.colors.push_back({iso_dst, true, {0.0f, 0.0f, 0.0f, 1.0f}, true});
            auto cb = queue->new_command_buffer();
            auto enc = cb->new_render_encoder(rp);
            enc->set_pipeline(tex_pso);
            enc->set_vertex_buffer(vb0, 0u, 0u);
            enc->set_vertex_buffer(vb1, 0u, 1u);
            enc->set_fragment_texture(iso_src, 0u);
            enc->set_fragment_sampler(smp, 0u);
            enc->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 3u);
            enc->end_encoding();
            CHECK(cb->commit_and_wait(err), err.c_str());
        }
        const auto ts = dev->telemetry();
        CHECK(ts.iosurface_imports == 2u, "expected 2 zero-copy IOSurface BO_IMPORTs");
        CHECK(ts.iosurface_sync_flushed == 2u && ts.iosurface_sync_skipped == 1u,
              "IOSurfaceGetSeed dedup mismatch (expected 2 flushes + 1 skip)");
        CHECK(be->scanout_begins() == 3u && be->scanout_ends_ok() == 3u &&
              be->last_scanout_aliases().size() == 1u &&
              be->last_scanout_aliases()[0] == reinterpret_cast<uint64_t>(dst_host),
              "Scanout write begin/end fence mismatch");

        /* newBufferWithBytesNoCopy + deallocator verification */
        bool dealloc_called = false;
        {
            auto nocopy = dev->new_buffer_no_copy(src_host, 4096u, true, [&]() { dealloc_called = true; }, err);
            CHECK(nocopy && nocopy->is_host_imported() && nocopy->contents() == src_host, "new_buffer_no_copy");
        }
        CHECK(dealloc_called, "new_buffer_no_copy deallocator did not fire");

        /* MTLHeap suballocation + MTLFence + MTLSharedEvent */
        auto heap = dev->new_heap(1024u * 1024u, NmStorageMode::Private, err);
        CHECK(heap != nullptr, err.c_str());
        const uint64_t allocs_after_heap = be->bo_alloc_count();
        auto hbuf = heap->new_buffer(4096u, err);
        auto htex = heap->new_texture({128u, 128u, NM_MALI_CSF_FMT_RGBA8_UNORM, true, true, false,
                                       NmStorageMode::Private, true}, err);
        CHECK(hbuf && htex && htex->is_afbc(), "heap suballoc buffer + AFBC texture");
        CHECK(be->bo_alloc_count() == allocs_after_heap, "heap suballocations MUST NOT allocate new kernel BOs!");

        auto fence = dev->new_fence();
        auto sev = dev->new_shared_event();
        CHECK(fence && fence->fence_id() > 0u && sev && sev->signaled_value() == 0u, "fence/sharedEvent create");
        {
            auto cb = queue->new_command_buffer();
            auto enc = cb->new_compute_encoder();
            enc->wait_for_fence(fence);
            enc->update_fence(fence);
            enc->end_encoding();
            cb->encode_signal_event(sev, 7u);
            cb->encode_wait_for_event(sev, 7u);
            CHECK(cb->commit_and_wait(err), err.c_str());
        }
        CHECK(sev->wait_until_signaled(7u, 100u) && sev->signaled_value() == 7u, "SharedEvent signal/wait failed");

        iso_src.reset();
        iso_dst.reset();
        ::munmap(src_host, surf_bytes);
        ::munmap(dst_host, surf_bytes);
    }
    std::printf("[PASS] 10/12 runtime_iosurface_seed_scanout_heap_sync: zero-copy BO_IMPORT + seed dedup (2 flush / 1 skip) + 3/3 scanout fences + sel25=%llu/sel26=%llu + Heap/SharedEvent OK\n",
                static_cast<unsigned long long>(be->sync_written_calls()),
                static_cast<unsigned long long>(be->sync_dirty_calls()));
    CHECK(be->sync_written_calls() >= 3u && be->sync_dirty_calls() >= 2u,
          "Expected opt-pack-v4 selector 25 (sync_written) & 26 (sync_dirty) calls on IOSurface render");

    /* 11. Async Multi-Queue Cross-Queue SharedEvent + Scheduled/Completed Order + Error Handler Guarantee */
    {
        auto qA = dev->new_command_queue();
        auto qB = dev->new_command_queue();
        auto sev = dev->new_shared_event();
        std::atomic<int> order_seq{0};
        std::atomic<int> b_sched_ord{0}, b_comp_ord{0}, notify_val{0};
        sev->notify_at_value(42u, [&](uint64_t v) { notify_val.store(static_cast<int>(v)); });

        /* Commit waiter qB FIRST (proves genuine async queue threads — would deadlock if synchronous!) */
        auto cbB = qB->new_command_buffer();
        cbB->enqueue();
        cbB->encode_wait_for_event(sev, 42u);
        cbB->add_scheduled_handler([&](NmMaliCommandBuffer &) { b_sched_ord.store(++order_seq); });
        cbB->add_completed_handler([&](NmMaliCommandBuffer &) { b_comp_ord.store(++order_seq); });
        cbB->commit();

        /* Commit signaler qA SECOND with a real compute dispatch */
        auto cbA = qA->new_command_buffer();
        {
            auto enc = cbA->new_compute_encoder();
            enc->set_pipeline(cs_pso);
            enc->set_buffer(buf_in, 0u, 0u);
            enc->set_buffer(buf_out, 0u, 1u);
            enc->dispatch_threads(64u, 1u, 1u, 64u, 1u, 1u);
            enc->end_encoding();
        }
        cbA->encode_signal_event(sev, 42u);
        cbA->commit();

        cbB->wait_until_completed();
        cbA->wait_until_completed();
        CHECK(cbA->status() == NmCommandBufferStatus::Completed &&
              cbB->status() == NmCommandBufferStatus::Completed,
              "Async cross-queue SharedEvent CBs did not complete");
        CHECK(b_sched_ord.load() > 0 && b_comp_ord.load() > b_sched_ord.load(),
              "Scheduled handler MUST run before completed handler");
        CHECK(notify_val.load() == 42, "SharedEvent notify_at_value(42) did not fire");

        /* Error CB MUST still fire BOTH scheduled & completed handlers (FrontendChecks #10) */
        std::atomic<bool> err_sched{false}, err_comp{false};
        auto cbErr = qA->new_command_buffer();
        {
            NmRenderPassDescriptor bad_rp{};
            bad_rp.colors.push_back({nullptr, true, {0, 0, 0, 1}, true});
            auto enc = cbErr->new_render_encoder(bad_rp);
            enc->set_pipeline(tex_pso);
            enc->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 3u);
            enc->end_encoding();
        }
        cbErr->add_scheduled_handler([&](NmMaliCommandBuffer &) { err_sched.store(true); });
        cbErr->add_completed_handler([&](NmMaliCommandBuffer &) { err_comp.store(true); });
        std::string eerr;
        CHECK(!cbErr->commit_and_wait(eerr), "Null RT0 render pass MUST fail honestly");
        CHECK(cbErr->status() == NmCommandBufferStatus::Error && err_sched.load() && err_comp.load(),
              "Failed CB MUST still invoke both scheduled and completed handlers");
    }
    std::printf("[PASS] 11/12 runtime_async_multiqueue_shared_event_and_handlers: 2-queue SharedEvent + notify + sched<comp + error handler guarantee OK\n");

    /* 12. Real iPadOS 27 (24A446) QuartzCore_default.metallib Linked VS->FS + Inline Samplers + TextureView + Syscache */
    if (const char *corpus_dir = std::getenv("CORPUS_24A446_DIR"); corpus_dir && corpus_dir[0] != '\0') {
        const std::string qc_path = std::string(corpus_dir) + "/QuartzCore_default.metallib";
        std::ifstream qfs(qc_path, std::ios::binary | std::ios::ate);
        CHECK(qfs.good(), "Missing 24A446 QuartzCore_default.metallib corpus");
        auto qsz = qfs.tellg();
        std::vector<uint8_t> qc_bytes(static_cast<size_t>(qsz));
        qfs.seekg(0);
        CHECK(static_cast<bool>(qfs.read(reinterpret_cast<char *>(qc_bytes.data()), qsz)), "Read QuartzCore metallib");

        auto qc_lib = dev->new_library_with_air_bytes(qc_bytes.data(), qc_bytes.size(), err);
        CHECK(qc_lib != nullptr && qc_lib->function_names().size() >= 200u,
              "QuartzCore_default.metallib inspection failed");

        /* Find a real QuartzCore _vert_ / _frag_ pair and compile linked through NmMaliDevice */
        std::string vs_name, fs_name;
        const auto names = qc_lib->function_names();
        for (const auto &n : names) {
            size_t pos = n.find("_vert_");
            if (pos == std::string::npos) continue;
            std::string cand = n;
            cand.replace(pos, 6, "_frag_");
            if (std::find(names.begin(), names.end(), cand) != names.end()) {
                vs_name = n;
                fs_name = cand;
                break;
            }
        }
        CHECK(!vs_name.empty() && !fs_name.empty(), "No matching QuartzCore VS/FS pair found");

        auto qc_vs = qc_lib->new_function(vs_name, err);
        auto qc_fs = qc_lib->new_function(fs_name, err);
        CHECK(qc_vs && qc_fs, err.c_str());

        NmRenderPipelineDescriptor qc_rpd{};
        qc_rpd.vertex_fn = qc_vs;
        qc_rpd.fragment_fn = qc_fs;
        qc_rpd.color_count = 1u;
        qc_rpd.color_formats[0] = NM_MALI_CSF_FMT_BGRA8_UNORM;
        auto qc_pso = dev->new_render_pipeline(qc_rpd, NmMaliCompileOptions{}, err);
        CHECK(qc_pso && qc_pso->vs && qc_pso->fs, err.c_str());

        /* TextureView (BGRA8_UNORM -> BGRA8_SRGB) + MTLLoadActionLoad + dynamic viewport + blendColor */
        auto qc_rt = dev->new_texture({256u, 256u, NM_MALI_CSF_FMT_BGRA8_UNORM, true, true, false}, err);
        CHECK(qc_rt != nullptr, err.c_str());
        auto qc_rt_srgb = qc_rt->new_texture_view(NM_MALI_CSF_FMT_BGRA8_SRGB, err);
        CHECK(qc_rt_srgb != nullptr && qc_rt_srgb->format() == NM_MALI_CSF_FMT_BGRA8_SRGB, err.c_str());

        NmRenderPassDescriptor rp{};
        rp.colors.push_back({qc_rt_srgb, false /* clear */, {0, 0, 0, 1}, true /* store */, true /* load_existing */});
        auto cb = queue->new_command_buffer();
        auto enc = cb->new_render_encoder(rp);
        enc->set_pipeline(qc_pso);
        enc->set_viewport(8.0f, 16.0f, 128.0f, 96.0f, 0.0f, 1.0f);
        enc->set_blend_color(0.25f, 0.5f, 0.75f, 1.0f);
        enc->set_vertex_buffer(vb0, 0u, 0u);
        enc->set_fragment_buffer(vb1, 0u, 0u);
        enc->set_fragment_texture(qc_rt, 0u);
        enc->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 4u);
        enc->end_encoding();
        CHECK(cb->commit_and_wait(err), err.c_str());

        /* Verify read-only system cache fallback layer serves warm DiskHit to a 2nd device! */
        std::string empty_user_cache = cache_dir + "_ro_client";
        std::filesystem::create_directories(empty_user_cache);
        auto dev2 = std::make_shared<NmMaliDevice>(be, empty_user_cache);
        dev2->set_system_cache_dir(cache_dir);
        auto qc_lib2 = dev2->new_library_with_air_bytes(qc_bytes.data(), qc_bytes.size(), err);
        auto qc_vs2 = qc_lib2->new_function(vs_name, err);
        auto qc_fs2 = qc_lib2->new_function(fs_name, err);
        NmRenderPipelineDescriptor qc_rpd2 = qc_rpd;
        qc_rpd2.vertex_fn = qc_vs2;
        qc_rpd2.fragment_fn = qc_fs2;
        auto qc_pso2 = dev2->new_render_pipeline(qc_rpd2, NmMaliCompileOptions{}, err);
        CHECK(qc_pso2 != nullptr &&
              qc_pso2->vs_cache_source == NmValhallCacheLookupSource::DiskHit &&
              qc_pso2->fs_cache_source == NmValhallCacheLookupSource::DiskHit,
              "Read-only system cache fallback did not serve DiskHit for real QuartzCore shaders");
        std::printf("[PASS] 12/15 runtime_real_24a446_quartzcore_linked_and_syscache: real 24A446 QuartzCore VS->FS + TextureView + dynamic VP + syscache DiskHit pandecoded clean\n");
    } else {
        std::printf("[SKIP] 12/15 runtime_real_24a446_quartzcore_linked_and_syscache: set CORPUS_24A446_DIR for optional proprietary metallib corpus test\n");
    }

    /* 13. Phase 5: Single-CB Unified Multi-Pass Chaining (Compute + 3 RenderPasses + Blit -> 1 HW Submit!) */
    {
        auto p5_afbc_rt = dev->new_texture({128u, 128u, NM_MALI_CSF_FMT_BGRA8_SRGB, true, true, false,
                                            NmStorageMode::Private, true}, err);
        auto p5_mem_z = dev->new_texture({128u, 128u, NM_MALI_CSF_FMT_DEPTH32_FLOAT, true, false, false,
                                          NmStorageMode::Memoryless, false}, err);
        CHECK(p5_afbc_rt && p5_afbc_rt->is_afbc() && p5_mem_z && p5_mem_z->is_memoryless(), "p5 targets");

        const uint64_t batches_before = be->batch_submits();
        const auto tm_before = dev->telemetry();

        auto cb = queue->new_command_buffer();
        /* Op 0: Compute */
        {
            auto enc = cb->new_compute_encoder();
            enc->set_pipeline(cs_pso);
            enc->set_buffer(buf_in, 0u, 0u);
            enc->set_buffer(buf_out, 0u, 1u);
            enc->dispatch_threadgroups(2u, 1u, 1u);
            enc->end_encoding();
        }
        /* Op 1: RenderPass 1 (4 identical-pipeline draws -> tests intra-pass dedup!) */
        {
            NmRenderPassDescriptor rp{};
            rp.colors.push_back({rt_srgb, true, {0.1f, 0.2f, 0.3f, 1.0f}, true});
            auto enc = cb->new_render_encoder(rp);
            enc->set_pipeline(tex_pso);
            enc->set_vertex_buffer(vb0, 0u, 0u);
            enc->set_vertex_buffer(vb1, 0u, 1u);
            enc->set_fragment_texture(tex_zero_copy, 0u);
            enc->set_fragment_sampler(smp, 0u);
            for (uint32_t d = 0; d < 4u; ++d) {
                enc->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, d * 3u, 3u);
            }
            enc->end_encoding();
        }
        /* Op 2: RenderPass 2 (AFBC + Memoryless Z + HSR) */
        {
            NmRenderPassDescriptor rp{};
            rp.colors.push_back({p5_afbc_rt, true, {0, 0, 0, 1}, true});
            rp.depth = {p5_mem_z, true, 1.0f, false};
            rp.enable_hsr_prepass = true;
            auto enc = cb->new_render_encoder(rp);
            enc->set_pipeline(tex_pso);
            enc->set_depth_stencil_state(dss);
            enc->set_vertex_buffer(vb0, 0u, 0u);
            enc->set_vertex_buffer(vb1, 0u, 1u);
            enc->set_fragment_texture(rt_srgb, 0u);
            enc->set_fragment_sampler(smp, 0u);
            enc->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 3u);
            enc->end_encoding();
        }
        /* Op 3: RenderPass 3 (MTLLoadActionLoad over rt_srgb) */
        {
            NmRenderPassDescriptor rp{};
            rp.colors.push_back({rt_srgb, false, {0, 0, 0, 1}, true, true});
            auto enc = cb->new_render_encoder(rp);
            enc->set_pipeline(tex_pso);
            enc->set_vertex_buffer(vb0, 0u, 0u);
            enc->set_vertex_buffer(vb1, 0u, 1u);
            enc->set_fragment_texture(p5_afbc_rt, 0u);
            enc->set_fragment_sampler(smp, 0u);
            enc->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 3u);
            enc->end_encoding();
        }
        /* Op 4: Blit */
        {
            auto bl = cb->new_blit_encoder();
            CHECK(bl->copy_from_buffer(staging_z, 0u, staging_s, 0u, 256u), "p5 blit");
            bl->end_encoding();
        }
        CHECK(cb->commit_and_wait(err), err.c_str());

        const auto tm_after = dev->telemetry();
        CHECK(be->batch_submits() - batches_before == 1u,
              "5 ops (Compute + 3 RPs + Blit) in one CB MUST collapse into 1 single hardware batch submit!");
        CHECK(tm_after.submits_hw_batch - tm_before.submits_hw_batch == 1u, "submits_hw_batch delta == 1");
        CHECK(tm_after.chained_ops_total - tm_before.chained_ops_total == 5u, "chained_ops_total delta == 5");
        CHECK(tm_after.intra_cs_flushes - tm_before.intra_cs_flushes == 4u, "intra_cs_flushes delta == 4");
        CHECK(tm_after.dedup_desc_hits - tm_before.dedup_desc_hits >= 18u, "expected >= 18 draw dedup hits");
        CHECK(be->last_decoded().find("REQ_RESOURCE.compute") != std::string::npos &&
              be->last_decoded().find("REQ_RESOURCE.tiler.idvs") != std::string::npos &&
              be->last_decoded().find("REQ_RESOURCE.fragment") != std::string::npos,
              "Unified batch missing deadlock-free per-phase REQ_RESOURCE (.compute / .tiler.idvs / .fragment)");
        /* Round-7: Op 3 uses MTLLoadActionLoad -> MUST emit Mali v13 Pre Frame 0 preload shader DCD! */
        CHECK(be->last_decoded().find("Pre Frame 0: Intersect") != std::string::npos ||
              be->last_decoded().find("Pre Frame 0: Always") != std::string::npos,
              "MTLLoadActionLoad pass missing Mali v13 Pre Frame 0 preload shader DCD!");
    }
    std::printf("[PASS] 13/15 runtime_phase5_single_cb_unified_chaining: 5 ops (Compute+3xRP+Blit) -> 1 HW batch submit (8x->1x) pandecoded clean\n");

    /* 14. Phase 5: EventOp Boundary Splitting Preserves Strict Signal/Wait Ordering */
    {
        auto sev = dev->new_shared_event();
        const uint64_t batches_before = be->batch_submits();
        auto cb = queue->new_command_buffer();
        {
            NmRenderPassDescriptor rp{};
            rp.colors.push_back({rt_srgb, true, {0, 0, 0, 1}, true});
            auto enc = cb->new_render_encoder(rp);
            enc->set_pipeline(tex_pso);
            enc->set_vertex_buffer(vb0, 0u, 0u);
            enc->set_vertex_buffer(vb1, 0u, 1u);
            enc->set_fragment_texture(tex_zero_copy, 0u);
            enc->set_fragment_sampler(smp, 0u);
            enc->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 3u);
            enc->end_encoding();
        }
        cb->encode_signal_event(sev, 99u);
        cb->encode_wait_for_event(sev, 99u);
        {
            auto enc = cb->new_compute_encoder();
            enc->set_pipeline(cs_pso);
            enc->set_buffer(buf_in, 0u, 0u);
            enc->set_buffer(buf_out, 0u, 1u);
            enc->dispatch_threadgroups(1u, 1u, 1u);
            enc->end_encoding();
        }
        {
            NmRenderPassDescriptor rp{};
            rp.colors.push_back({rt_srgb, true, {0, 0, 0, 1}, true});
            auto enc = cb->new_render_encoder(rp);
            enc->set_pipeline(tex_pso);
            enc->set_vertex_buffer(vb0, 0u, 0u);
            enc->set_vertex_buffer(vb1, 0u, 1u);
            enc->set_fragment_texture(tex_zero_copy, 0u);
            enc->set_fragment_sampler(smp, 0u);
            enc->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 3u);
            enc->end_encoding();
        }
        CHECK(cb->commit_and_wait(err), err.c_str());
        CHECK(be->batch_submits() - batches_before == 2u,
              "EventOp MUST split CB into exactly 2 GPU batches ([RP1] and [Compute+RP2])!");
        CHECK(sev->signaled_value() == 99u, "SharedEvent signal value mismatch");
    }
    std::printf("[PASS] 14/15 runtime_phase5_event_boundary_split: [RP1 | Signal+Wait(99) | Compute+RP2] -> exact 2 HW batches OK\n");

    /* 15. Phase 5: Page-Aligned host_alias_va + Cross-View Shared IOSurfaceGetSeed + Writable Alias Registration */
    {
        const size_t raw_bytes = 128u * 128u * 4u + 4096u;
        void *src_page = ::mmap(nullptr, raw_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        void *dst_page = ::mmap(nullptr, raw_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        CHECK(src_page != MAP_FAILED && dst_page != MAP_FAILED, "p5 iosurface mmap");

        /* Simulate sub-plane 256B offset inside page (64B-aligned, NOT 4096B-aligned!) */
        void *src_sub = static_cast<uint8_t *>(src_page) + 256u;
        uint32_t src_seed = 77u;
        auto iso_src = dev->new_texture_from_iosurface(
            {128u, 128u, NM_MALI_CSF_FMT_BGRA8_UNORM, false, true, false},
            src_sub, 128u * 128u * 4u, 128u * 4u, 5501u, [&]() { return src_seed; }, false, err);
        auto iso_wr = dev->new_texture_from_iosurface(
            {128u, 128u, NM_MALI_CSF_FMT_BGRA8_SRGB, true, true, false},
            dst_page, 128u * 128u * 4u, 128u * 4u, 5502u, []() { return 1u; }, false /* non-scanout writable */, err);
        CHECK(iso_src && iso_wr, err.c_str());
        /* P5-4: host_alias_va MUST be page_base (src_page), NOT raw src_sub! */
        CHECK(iso_src->host_alias_va() == reinterpret_cast<uint64_t>(src_page),
              "IOSurface host_alias_va MUST be 4K page_base matching XringMaliCsf trackScanoutImport!");

        /* Create a pixel-format TextureView of iso_src (QuartzCore sRGB view pattern!) */
        auto iso_src_view = iso_src->new_texture_view(NM_MALI_CSF_FMT_BGRA8_SRGB, err);
        CHECK(iso_src_view && iso_src_view->host_alias_va() == reinterpret_cast<uint64_t>(src_page),
              "TextureView must preserve page-aligned host_alias_va");

        const auto tm0 = dev->telemetry();
        const uint64_t dirty_before = be->sync_dirty_calls();
        /* Frame 1: read iso_src (flushes + caches seed 77) & write iso_wr (registers writable alias once!) */
        {
            NmRenderPassDescriptor rp{};
            rp.colors.push_back({iso_wr, true, {0, 0, 0, 1}, true});
            auto cb = queue->new_command_buffer();
            auto enc = cb->new_render_encoder(rp);
            enc->set_pipeline(tex_pso);
            enc->set_vertex_buffer(vb0, 0u, 0u);
            enc->set_vertex_buffer(vb1, 0u, 1u);
            enc->set_fragment_texture(iso_src, 0u);
            enc->set_fragment_sampler(smp, 0u);
            enc->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 3u);
            enc->end_encoding();
            CHECK(cb->commit_and_wait(err), err.c_str());
        }
        CHECK(be->sync_dirty_calls() - dirty_before == 1u &&
              be->last_dirty_aliases().size() == 2u,
              "Frame 1 must send BOTH dirty src + first-seen writable dst alias in 1 selector-26 call!");

        /* Frame 2: read via iso_src_view (DIFFERENT NmMaliTexture object, SAME iosurface_id=5501 & seed=77!) -> MUST SKIP! */
        {
            NmRenderPassDescriptor rp{};
            rp.colors.push_back({iso_wr, true, {0, 0, 0, 1}, true});
            auto cb = queue->new_command_buffer();
            auto enc = cb->new_render_encoder(rp);
            enc->set_pipeline(tex_pso);
            enc->set_vertex_buffer(vb0, 0u, 0u);
            enc->set_vertex_buffer(vb1, 0u, 1u);
            enc->set_fragment_texture(iso_src_view, 0u);
            enc->set_fragment_sampler(smp, 0u);
            enc->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 3u);
            enc->end_encoding();
            CHECK(cb->commit_and_wait(err), err.c_str());
        }
        const auto tm1 = dev->telemetry();
        CHECK(tm1.iosurface_sync_flushed - tm0.iosurface_sync_flushed == 1u &&
              tm1.iosurface_sync_skipped - tm0.iosurface_sync_skipped == 1u &&
              be->sync_dirty_calls() - dirty_before == 1u,
              "Frame 2 via TextureView MUST share device-level seed (1 flush, 1 skip, 0 extra selector-26 calls)!");

        iso_src_view.reset();
        iso_src.reset();
        iso_wr.reset();
        ::munmap(src_page, raw_bytes);
        ::munmap(dst_page, raw_bytes);
    }
    std::printf("[PASS] 15/21 runtime_phase5_iosurface_page_aligned_shared_seed: page_base alias + cross-view seed share + 1-time writable seedSynced OK\n");

    /* 16. Phase 6 P6-1: Root-Base Unified Bi-Planar IOSurface Import + Unaligned Shadow Fallback */
    {
        /* 3200x2136 '420f' NV12 layout: Plane 0 Y = 6,835,200B, Plane 1 CbCr = 3,417,600B -> total 10,252,800B */
        const uint64_t p0_bytes = 3200ULL * 2136ULL;
        const uint64_t p1_bytes = 1600ULL * 1068ULL * 2ULL;
        const size_t yuv_total = static_cast<size_t>((p0_bytes + p1_bytes + 4095ULL) & ~4095ULL);
        void *yuv_root = ::mmap(nullptr, yuv_total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        CHECK(yuv_root != MAP_FAILED, "p6 yuv mmap");

        const auto tm0 = dev->telemetry();
        auto y_tex = dev->new_texture_from_iosurface_planar(
            {3200u, 2136u, NM_MALI_CSF_FMT_R8_UNORM, false, true, true},
            yuv_root, yuv_total, 0u, 3200u, 6001u, []() { return 1u; }, false, err);
        auto uv_tex = dev->new_texture_from_iosurface_planar(
            {1600u, 1068u, NM_MALI_CSF_FMT_RG8_UNORM, false, true, true},
            yuv_root, yuv_total, p0_bytes, 3200u, 6001u, []() { return 1u; }, false, err);
        CHECK(y_tex && uv_tex, err.c_str());
        CHECK(!y_tex->is_shadow_alias() && !uv_tex->is_shadow_alias(), "64B-aligned 420f planes must be zero-copy");
        CHECK(y_tex->host_alias_va() == reinterpret_cast<uint64_t>(yuv_root) &&
              uv_tex->host_alias_va() == reinterpret_cast<uint64_t>(yuv_root),
              "Plane 0 & Plane 1 MUST share ONE root-base host_alias_va_!");
        CHECK(uv_tex->primary_byte_offset() == p0_bytes, "Plane 1 primary_byte_offset must equal 6,835,200");

        /* Unaligned odd-stride IOSurface (100x100 BGRA8, bpr=400 % 64 != 0) -> transparent 64B shadow fallback! */
        const size_t odd_bytes = 4096u * 16u;
        void *odd_mem = ::mmap(nullptr, odd_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        CHECK(odd_mem != MAP_FAILED, "p6 odd iosurface mmap");
        std::memset(odd_mem, 0xAB, 400u * 100u);
        auto odd_tex = dev->new_texture_from_iosurface_planar(
            {100u, 100u, NM_MALI_CSF_FMT_BGRA8_UNORM, true, true, false},
            odd_mem, 400u * 100u, 0u, 400u, 6002u, []() { return 1u; }, false, err);
        CHECK(odd_tex && odd_tex->is_shadow_alias() && (odd_tex->row_stride_bytes() & 63u) == 0u,
              "Odd-stride IOSurface must transparently fall back to 64B-aligned shadow BO");

        const auto tm1 = dev->telemetry();
        CHECK(tm1.planar_iosurface_imports - tm0.planar_iosurface_imports == 1u &&
              tm1.shadow_iosurface_fallbacks - tm0.shadow_iosurface_fallbacks == 1u,
              "P6-1 planar/shadow IOSurface telemetry mismatch");

        odd_tex.reset();
        y_tex.reset();
        uv_tex.reset();
        ::munmap(odd_mem, odd_bytes);
        ::munmap(yuv_root, yuv_total);
    }
    std::printf("[PASS] 16/21 runtime_phase6_planar_iosurface_and_shadow_fallback: root-base shared alias (+6835200B) + odd-stride 64B shadow fallback OK\n");

    /* 17. Phase 6 P6-2: REAL 24A446 QuartzCore_default.metallib 'rgb_to_420f' End-to-End Bi-Planar NV12 Compute Writeback! */
    if (const char *corpus_dir = std::getenv("CORPUS_24A446_DIR"); corpus_dir && corpus_dir[0] != '\0') {
        const std::string qc_path = std::string(corpus_dir) + "/QuartzCore_default.metallib";
        std::ifstream qfs(qc_path, std::ios::binary | std::ios::ate);
        CHECK(qfs.good(), "Missing 24A446 QuartzCore_default.metallib for rgb_to_420f");
        auto qsz = qfs.tellg();
        std::vector<uint8_t> qc_bytes(static_cast<size_t>(qsz));
        qfs.seekg(0);
        CHECK(static_cast<bool>(qfs.read(reinterpret_cast<char *>(qc_bytes.data()), qsz)), "Read QuartzCore metallib");

        auto qc_lib = dev->new_library_with_air_bytes(qc_bytes.data(), qc_bytes.size(), err);
        auto fn_420f = qc_lib ? qc_lib->new_function("rgb_to_420f", err) : nullptr;
        CHECK(fn_420f != nullptr, "rgb_to_420f function not found in 24A446 QuartzCore_default.metallib");
        auto pso_420f = dev->new_compute_pipeline(fn_420f, NmMaliCompileOptions{}, err);
        CHECK(pso_420f != nullptr && pso_420f->cs && pso_420f->cs->desc.code_bytes >= 256u,
              "Real 24A446 rgb_to_420f Valhall v13 compilation failed");

        const uint64_t p0_bytes = 3200ULL * 2136ULL;
        const uint64_t p1_bytes = 1600ULL * 1068ULL * 2ULL;
        const size_t yuv_total = static_cast<size_t>((p0_bytes + p1_bytes + 4095ULL) & ~4095ULL);
        const size_t rgb_total = 3200u * 2136u * 4u;
        void *rgb_root = ::mmap(nullptr, rgb_total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        void *yuv_root = ::mmap(nullptr, yuv_total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        CHECK(rgb_root != MAP_FAILED && yuv_root != MAP_FAILED, "rgb_to_420f mmap");

        auto src_rgb = dev->new_texture_from_iosurface_planar(
            {3200u, 2136u, NM_MALI_CSF_FMT_BGRA8_UNORM, false, true, false},
            rgb_root, rgb_total, 0u, 3200u * 4u, 6100u, []() { return 1u; }, false, err);
        auto dst_y = dev->new_texture_from_iosurface_planar(
            {3200u, 2136u, NM_MALI_CSF_FMT_R8_UNORM, false, false, true},
            yuv_root, yuv_total, 0u, 3200u, 6101u, []() { return 1u; }, false, err);
        auto dst_cbcr = dev->new_texture_from_iosurface_planar(
            {1600u, 1068u, NM_MALI_CSF_FMT_RG8_UNORM, false, false, true},
            yuv_root, yuv_total, p0_bytes, 3200u, 6101u, []() { return 1u; }, false, err);
        CHECK(src_rgb && dst_y && dst_cbcr, err.c_str());

        /* Real 24A446 rgb_to_420f bindings: tex(1)=BGRA8 input, tex(2)=Y R8Unorm storage, tex(3)=CbCr RG8Unorm storage,
         * buffer(0)=color matrix / params uniform block! */
        uint32_t params_420f[32] = {};
        auto cb = queue->new_command_buffer();
        {
            auto enc = cb->new_compute_encoder();
            enc->set_pipeline(pso_420f);
            enc->set_bytes(params_420f, sizeof(params_420f), 0u);
            enc->set_texture(src_rgb, 1u);
            enc->set_texture(dst_y, 2u);
            enc->set_texture(dst_cbcr, 3u);
            enc->dispatch_threadgroups(200u, 134u, 1u, 8u, 8u, 1u);
            enc->end_encoding();
        }
        CHECK(cb->commit_and_wait(err), err.c_str());
        NmMaliCompileOptions dis_opts{};
        dis_opts.capture_disasm = true;
        auto dis_res = nm::mali::nm_mali_compile_air_bytes(
            qc_bytes.data(), qc_bytes.size(), "rgb_to_420f", dis_opts);
        CHECK(dis_res.status == nm::mali::NM_MALI_OK &&
                  dis_res.disasm_text.find("LEA_TEX") != std::string::npos &&
                  dis_res.disasm_text.find("ST_CVT") != std::string::npos,
              "Real rgb_to_420f Valhall ISA missing LEA_TEX + ST_CVT storage write");
        const std::string &dec = be->last_decoded();
        CHECK(dec.find("RGBA8 UNORM BGRA") != std::string::npos &&
                  dec.find("R8 UNORM") != std::string::npos &&
                  dec.find("RG8 UNORM") != std::string::npos,
              "Real rgb_to_420f pandecode missing BGRA8/R8/RG8 descriptors");
        CHECK(dec.find("Width: 3200") != std::string::npos &&
                  dec.find("Width: 1600") != std::string::npos &&
                  dec.find("Job size X: 200") != std::string::npos &&
                  dec.find("Job size Y: 134") != std::string::npos,
              "Real rgb_to_420f pandecode missing Plane 0 (3200) or Plane 1 (1600) or 200x134 dispatch");
        CHECK(be->last_written_aliases().size() == 1u &&
              be->last_written_aliases()[0] == reinterpret_cast<uint64_t>(yuv_root),
              "Bi-planar '420f' Plane 0 + Plane 1 MUST deduplicate to 1 root-base written alias for selector 25!");

        src_rgb.reset();
        dst_y.reset();
        dst_cbcr.reset();
        ::munmap(rgb_root, rgb_total);
        ::munmap(yuv_root, yuv_total);
        std::printf("[PASS] 17/21 runtime_phase6_real_24a446_rgb_to_420f_e2e: REAL 24A446 QuartzCore rgb_to_420f (3200x2136 BGRA8 -> '420f' Y+CbCr, LEA_TEX+ST_CVT, 1 dedup alias) pandecoded clean\n");
    } else {
        std::printf("[SKIP] 17/21 runtime_phase6_real_24a446_rgb_to_420f_e2e: set CORPUS_24A446_DIR for optional proprietary metallib corpus test\n");
    }

    /* 18. Phase 6 P6-3: GPU generateMipmapsForTexture: (2x2 Box-Filter Valhall Chain) + Multi-Dim TextureView */
    {
        NmTextureDescriptor td{};
        td.width = 64u; td.height = 64u; td.format = NM_MALI_CSF_FMT_RGBA8_UNORM;
        td.tex_dim = NM_MALI_CSF_TEX_2D_ARRAY; td.mipmap_levels = 4u; td.array_length = 2u;
        td.storage_mode = NmStorageMode::Shared; td.allow_afbc = false;
        auto mip_arr = dev->new_texture(td, err);
        CHECK(mip_arr && mip_arr->mipmap_level_count() == 4u && mip_arr->array_length() == 2u, err.c_str());

        std::vector<uint32_t> mip0_px(64u * 64u, 0xFF804020u);
        CHECK(mip_arr->replace_region_ex(0u, 0u, 0u, 64u, 64u, 1u, 0u, 0u, mip0_px.data(), 64u * 4u, 0u), "mip0 slice0 upload");
        CHECK(mip_arr->replace_region_ex(0u, 0u, 0u, 64u, 64u, 1u, 0u, 1u, mip0_px.data(), 64u * 4u, 0u), "mip0 slice1 upload");

        auto view_sub = mip_arr->new_texture_view(NM_MALI_CSF_FMT_RGBA8_SRGB, NM_MALI_CSF_TEX_2D_ARRAY, 1u, 2u, 0u, 2u, err);
        CHECK(view_sub && view_sub->width() == 32u && view_sub->height() == 32u &&
              view_sub->mipmap_level_count() == 2u && view_sub->parent_relative_level() == 1u,
              "Subrange mipmap TextureView properties mismatch");

        const uint64_t batches_before = be->batch_submits();
        const auto tm0 = dev->telemetry();
        auto cb = queue->new_command_buffer();
        {
            auto bl = cb->new_blit_encoder();
            CHECK(bl->generate_mipmaps(mip_arr), "generate_mipmaps(2DArray 64x64 4-mip x2) failed");
            bl->end_encoding();
        }
        {
            NmRenderPassDescriptor rp{};
            rp.colors.push_back({rt_srgb, true, {0, 0, 0, 1}, true});
            auto enc = cb->new_render_encoder(rp);
            enc->set_pipeline(tex_pso);
            enc->set_vertex_buffer(vb0, 0u, 0u);
            enc->set_vertex_buffer(vb1, 0u, 1u);
            enc->set_fragment_texture(view_sub, 0u);
            enc->set_fragment_sampler(smp, 0u);
            enc->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 3u);
            enc->end_encoding();
        }
        CHECK(cb->commit_and_wait(err), err.c_str());
        const auto tm1 = dev->telemetry();
        /* 2 slices * 3 mip transitions (6 GPU compute dispatches) + 1 RenderPass -> ALL in 1 unified HW batch! */
        CHECK(be->batch_submits() - batches_before == 1u, "6 mipgen dispatches + RenderPass must chain into 1 HW batch!");
        CHECK(tm1.mipmap_generations - tm0.mipmap_generations == 1u &&
              tm1.chained_ops_total - tm0.chained_ops_total == 7u &&
              tm1.intra_cs_flushes - tm0.intra_cs_flushes == 6u,
              "Expected 7 chained ops (6 mipgen + 1 RP) with 6 FLUSH_CACHE2 barriers");
    }
    std::printf("[PASS] 18/21 runtime_phase6_gpu_generate_mipmaps_and_view: 2DArray(2x4mip) 6 GPU box2d dispatches + subrange sRGB view RP -> 1 unified CSF batch OK\n");

    /* 19. Phase 6 P6-3: Shadow Map (DepthBias + LINE_STRIP) + 4x MSAA Memoryless -> MALI_MSAA_AVERAGE Resolve into Scanout IOSurface */
    {
        NmTextureDescriptor shadow_td{};
        shadow_td.width = 256u; shadow_td.height = 256u; shadow_td.format = NM_MALI_CSF_FMT_DEPTH32_FLOAT;
        shadow_td.render_target = true; shadow_td.shader_read = true;
        auto shadow_tex = dev->new_texture(shadow_td, err);

        NmTextureDescriptor msaa_c{};
        msaa_c.width = 256u; msaa_c.height = 256u; msaa_c.format = NM_MALI_CSF_FMT_BGRA8_SRGB;
        msaa_c.render_target = true; msaa_c.storage_mode = NmStorageMode::Memoryless; msaa_c.sample_count = 4u;
        auto msaa_color = dev->new_texture(msaa_c, err);

        NmTextureDescriptor msaa_z{};
        msaa_z.width = 256u; msaa_z.height = 256u; msaa_z.format = NM_MALI_CSF_FMT_DEPTH32_FLOAT;
        msaa_z.render_target = true; msaa_z.storage_mode = NmStorageMode::Memoryless; msaa_z.sample_count = 4u;
        auto msaa_depth = dev->new_texture(msaa_z, err);

        const size_t res_bytes = 256u * 256u * 4u;
        void *res_mem = ::mmap(nullptr, res_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        CHECK(res_mem != MAP_FAILED, "msaa resolve iosurface mmap");
        auto resolve_iso = dev->new_texture_from_iosurface_planar(
            {256u, 256u, NM_MALI_CSF_FMT_BGRA8_SRGB, true, true, false},
            res_mem, res_bytes, 0u, 256u * 4u, 6200u, []() { return 1u; }, true /* scanout */, err);
        CHECK(shadow_tex && msaa_color && msaa_depth && resolve_iso, err.c_str());
        CHECK(msaa_color->allocated_bytes() == 0u && msaa_depth->allocated_bytes() == 0u,
              "4x MSAA Memoryless color & depth MUST allocate 0 DRAM bytes!");

        const auto tm0 = dev->telemetry();
        const uint64_t batches_before = be->batch_submits();
        auto cb = queue->new_command_buffer();
        /* Pass 1: Depth-only shadow map with hardware DepthBias + LINE_STRIP wireframe */
        {
            NmRenderPassDescriptor srp{};
            srp.depth = {shadow_tex, true, 1.0f, true};
            auto enc = cb->new_render_encoder(srp);
            enc->set_pipeline(tex_pso);
            enc->set_depth_stencil_state(dss);
            enc->set_depth_bias(2.0f, 1.5f, 0.05f);
            enc->set_vertex_buffer(vb0, 0u, 0u);
            enc->set_vertex_buffer(vb1, 0u, 1u);
            enc->draw_primitives(NM_MALI_CSF_PRIM_LINE_STRIP, 0u, 4u);
            enc->end_encoding();
        }
        /* Pass 2: 4x MSAA Memoryless Color+Z sampling shadow_tex -> MALI_MSAA_AVERAGE resolve straight to scanout IOSurface! */
        {
            NmRenderPassDescriptor mrp{};
            NmRenderPassColorDesc mc{};
            mc.texture = msaa_color;
            mc.clear_enable = true;
            mc.clear_rgba[0] = 0.1f; mc.clear_rgba[1] = 0.2f; mc.clear_rgba[2] = 0.3f; mc.clear_rgba[3] = 1.0f;
            mc.store_enable = false;
            mc.resolve_texture = resolve_iso;
            mrp.colors.push_back(mc);
            mrp.depth = {msaa_depth, true, 1.0f, false};
            auto enc = cb->new_render_encoder(mrp);
            enc->set_pipeline(tex_pso);
            enc->set_depth_stencil_state(dss);
            enc->set_vertex_buffer(vb0, 0u, 0u);
            enc->set_vertex_buffer(vb1, 0u, 1u);
            enc->set_fragment_texture(shadow_tex, 0u);
            enc->set_fragment_sampler(smp, 0u);
            enc->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 3u);
            enc->end_encoding();
        }
        CHECK(cb->commit_and_wait(err), err.c_str());
        const auto tm1 = dev->telemetry();
        CHECK(be->batch_submits() - batches_before == 1u, "Shadow + 4x MSAA Resolve must chain into 1 HW batch");
        CHECK(tm1.msaa_resolve_passes - tm0.msaa_resolve_passes == 1u, "msaa_resolve_passes delta == 1");
        CHECK(tm1.scanout_fences - tm0.scanout_fences == 1u, "Resolve into scanout IOSurface must trigger DPU scanout fence");
        const std::string &dec = be->last_decoded();
        CHECK(dec.find("Depth bias enable: true") != std::string::npos &&
              dec.find("Line strip") != std::string::npos &&
              dec.find("Sample Count: 4") != std::string::npos &&
              dec.find("Writeback MSAA: Average") != std::string::npos,
              "Shadow DepthBias + LINE_STRIP + 4x MSAA Average Resolve missing expected pandecode tokens");

        resolve_iso.reset();
        ::munmap(res_mem, res_bytes);
    }
    std::printf("[PASS] 19/21 runtime_phase6_shadow_depthbias_msaa4x_resolve: Shadow(DepthBias+LINE_STRIP) + 4x MSAA Memoryless->MALI_MSAA_AVERAGE Scanout Resolve in 1 batch OK\n");

    /* 20. Phase 6 P6-3: Compressed ASTC/ETC2/BC + Cube + 3D + Depth24Unorm_Stencil8 & X32_Stencil8 View */
    {
        NmTextureDescriptor astc_td{};
        astc_td.width = 64u; astc_td.height = 64u; astc_td.format = NM_MALI_CSF_FMT_ASTC_4X4_LDR;
        astc_td.mipmap_levels = 3u; astc_td.allow_afbc = false;
        auto astc_tex = dev->new_texture(astc_td, err);
        CHECK(astc_tex != nullptr, err.c_str());

        /* Upload & readback compressed 4x4 ASTC blocks (16x16 blocks * 16B = 4096B for 64x64 mip 0) */
        std::vector<uint8_t> astc_in(16u * 16u * 16u, 0x5Cu), astc_out(16u * 16u * 16u, 0u);
        astc_in[0] = 0xDE; astc_in.back() = 0xAD;
        CHECK(astc_tex->replace_region_ex(0u, 0u, 0u, 64u, 64u, 1u, 0u, 0u, astc_in.data(), 16u * 16u, 0u), "ASTC upload");
        CHECK(astc_tex->get_bytes_ex(astc_out.data(), 16u * 16u, 0u, 0u, 0u, 0u, 64u, 64u, 1u, 0u, 0u), "ASTC readback");
        CHECK(astc_in == astc_out, "ASTC compressed block roundtrip mismatch");

        NmTextureDescriptor cube_td{};
        cube_td.width = 32u; cube_td.height = 32u; cube_td.format = NM_MALI_CSF_FMT_RGBA16_FLOAT;
        cube_td.tex_dim = NM_MALI_CSF_TEX_CUBE; cube_td.mipmap_levels = 2u; cube_td.allow_afbc = false;
        auto cube_tex = dev->new_texture(cube_td, err);

        NmTextureDescriptor tex3d_td{};
        tex3d_td.width = 16u; tex3d_td.height = 16u; tex3d_td.depth = 8u;
        tex3d_td.format = NM_MALI_CSF_FMT_RGB9E5_FLOAT; tex3d_td.tex_dim = NM_MALI_CSF_TEX_3D; tex3d_td.allow_afbc = false;
        auto tex_3d = dev->new_texture(tex3d_td, err);

        NmTextureDescriptor d24s8_td{};
        d24s8_td.width = 64u; d24s8_td.height = 64u; d24s8_td.format = NM_MALI_CSF_FMT_DEPTH24_UNORM_STENCIL8;
        d24s8_td.render_target = true; d24s8_td.allow_afbc = false;
        auto d24s8 = dev->new_texture(d24s8_td, err);
        auto x32s8_view = d24s8 ? d24s8->new_texture_view(NM_MALI_CSF_FMT_X32_STENCIL8, err) : nullptr;
        CHECK(cube_tex && cube_tex->array_length() == 6u && tex_3d && d24s8 && x32s8_view &&
              x32s8_view->primary_gpu_va() == d24s8->stencil_gpu_va(),
              "Cube/3D/D24S8/X32_Stencil8 creation failed");

        auto cb = queue->new_command_buffer();
        {
            NmRenderPassDescriptor rp{};
            rp.colors.push_back({rt_srgb, true, {0, 0, 0, 1}, true});
            auto enc = cb->new_render_encoder(rp);
            enc->set_pipeline(tex_pso);
            enc->set_vertex_buffer(vb0, 0u, 0u);
            enc->set_vertex_buffer(vb1, 0u, 1u);
            enc->set_fragment_texture(astc_tex, 0u);
            enc->set_fragment_texture(cube_tex, 1u);
            enc->set_fragment_texture(tex_3d, 2u);
            enc->set_fragment_texture(x32s8_view, 3u);
            enc->set_fragment_sampler(smp, 0u);
            enc->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 3u);
            enc->end_encoding();
        }
        CHECK(cb->commit_and_wait(err), err.c_str());
        const std::string &dec = be->last_decoded();
        CHECK(dec.find("ASTC") != std::string::npos &&
              dec.find("Dimension: Cube") != std::string::npos &&
              dec.find("Dimension: 3D") != std::string::npos &&
              dec.find("R9F G9F B9F E5F") != std::string::npos,
              "ASTC + Cube + 3D RGB9E5 + X32_Stencil8 pandecode verification failed");
    }
    std::printf("[PASS] 20/21 runtime_phase6_astc_cube_3d_d24s8_x32s8: ASTC 4x4 block roundtrip + Cube(6) + 3D RGB9E5 + D24S8/X32_Stencil8 view decoded clean\n");

    /* 21. Phase 6 P6-3: Indirect Compute Dispatch + Indirect Draw + Indirect Indexed Draw + 0-Count No-Op & Segment Split */
    {
        uint32_t ind_disp_args[3] = {4u, 2u, 1u};
        uint32_t ind_draw_args[4] = {6u, 2u, 0u, 1u}; /* vertexCount=6, instanceCount=2, firstVertex=0, baseInstance=1 */
        uint32_t ind_idx_args[5] = {6u, 1u, 0u, 0u, 0u}; /* indexCount=6, instanceCount=1, indexStart=0, baseVertex=0, baseInstance=0 */
        uint32_t ind_zero_args[4] = {0u, 1u, 0u, 0u}; /* 0-count no-op */
        uint16_t idx_data[6] = {0u, 1u, 2u, 0u, 2u, 1u};

        auto ind_disp_buf = dev->new_buffer(sizeof(ind_disp_args), ind_disp_args, err);
        auto ind_draw_buf = dev->new_buffer(sizeof(ind_draw_args) + sizeof(ind_zero_args), nullptr, err);
        std::memcpy(ind_draw_buf->contents(), ind_draw_args, sizeof(ind_draw_args));
        std::memcpy(ind_draw_buf->contents() + sizeof(ind_draw_args), ind_zero_args, sizeof(ind_zero_args));
        auto ind_idx_buf = dev->new_buffer(sizeof(ind_idx_args), ind_idx_args, err);
        auto ib16 = dev->new_buffer(sizeof(idx_data), idx_data, err);
        CHECK(ind_disp_buf && ind_draw_buf && ind_idx_buf && ib16, err.c_str());

        const auto tm0 = dev->telemetry();
        const uint64_t batches_before = be->batch_submits();
        auto cb = queue->new_command_buffer();
        /* Preceding compute op (e.g. GPU culling) -> MUST trigger segment split before indirect ops! */
        {
            auto enc = cb->new_compute_encoder();
            enc->set_pipeline(cs_pso);
            enc->set_buffer(buf_in, 0u, 0u);
            enc->set_buffer(buf_out, 0u, 1u);
            enc->dispatch_threadgroups(1u, 1u, 1u);
            enc->end_encoding();
        }
        /* Indirect compute dispatch */
        {
            auto enc = cb->new_compute_encoder();
            enc->set_pipeline(cs_pso);
            enc->set_buffer(buf_in, 0u, 0u);
            enc->set_buffer(buf_out, 0u, 1u);
            enc->dispatch_threadgroups_indirect(ind_disp_buf, 0u);
            enc->end_encoding();
        }
        /* Render pass with Indirect Draw + Indirect Indexed Draw + 0-count No-Op Indirect Draw */
        {
            NmRenderPassDescriptor rp{};
            rp.colors.push_back({rt_srgb, true, {0, 0, 0, 1}, true});
            auto enc = cb->new_render_encoder(rp);
            enc->set_pipeline(tex_pso);
            enc->set_vertex_buffer(vb0, 0u, 0u);
            enc->set_vertex_buffer(vb1, 0u, 1u);
            enc->set_fragment_texture(tex_zero_copy, 0u);
            enc->set_fragment_sampler(smp, 0u);
            enc->draw_primitives_indirect(NM_MALI_CSF_PRIM_TRIANGLES, ind_draw_buf, 0u);
            enc->draw_indexed_primitives_indirect(NM_MALI_CSF_PRIM_TRIANGLES, NM_MALI_CSF_INDEX_UINT16, ib16, 0u, ind_idx_buf, 0u);
            enc->draw_primitives_indirect(NM_MALI_CSF_PRIM_TRIANGLES, ind_draw_buf, sizeof(ind_draw_args));
            enc->end_encoding();
        }
        CHECK(cb->commit_and_wait(err), err.c_str());
        const auto tm1 = dev->telemetry();
        CHECK(be->batch_submits() - batches_before == 3u, "Indirect compute & render ops must split segments cleanly (3 batches)");
        CHECK(tm1.indirect_dispatches - tm0.indirect_dispatches == 1u &&
              tm1.indirect_draws - tm0.indirect_draws == 3u &&
              tm1.batched_render_draws - tm0.batched_render_draws == 2u,
              "Indirect telemetry mismatch (1 dispatch, 3 indirect draws read, 2 non-zero emitted)");
    }
    std::printf("[PASS] 21/22 runtime_phase6_indirect_draw_and_dispatch: Indirect Compute(4x2x1) + Indirect Draw(6x2) + Indirect Indexed U16 + 0-count skip decoded clean (total CS=%llu)\n",
                static_cast<unsigned long long>(be->total_decoded_streams()));

    /* 22. Desktop regression test: swizzled view-over-view, 2-bpp RG8Unorm Private linear blit,
     * clear-only render pass, depth-only (fragment_fn == nullptr) pipeline, and nil unbind! */
    {
        NmTextureDescriptor td_rg{};
        td_rg.width = 32u; td_rg.height = 32u;
        td_rg.format = NM_MALI_CSF_FMT_RG8_UNORM;
        td_rg.storage_mode = NmStorageMode::Private;
        td_rg.allow_afbc = false;
        td_rg.render_target = true; td_rg.shader_read = true;
        auto tex_rg = dev->new_texture(td_rg, err);
        CHECK(tex_rg != nullptr && !tex_rg->is_afbc(), err.c_str());

        auto src_buf = dev->new_buffer(32u * 32u * 2u, nullptr, err);
        CHECK(src_buf != nullptr, err.c_str());
        const uint8_t sw1[4] = {NM_MALI_CSF_SWIZZLE_ZERO, NM_MALI_CSF_SWIZZLE_ZERO,
                                NM_MALI_CSF_SWIZZLE_ZERO, NM_MALI_CSF_SWIZZLE_R};
        auto view1 = tex_rg->new_texture_view(NM_MALI_CSF_FMT_RG8_UNORM, NM_MALI_CSF_TEX_2D,
                                              0u, 1u, 0u, 1u, err, true, sw1);
        CHECK(view1 != nullptr && view1->has_swizzle() && view1->swizzle_channel(3u) == NM_MALI_CSF_SWIZZLE_R,
              "swizzled view1 failed");
        const uint8_t sw2[4] = {NM_MALI_CSF_SWIZZLE_A, NM_MALI_CSF_SWIZZLE_A,
                                NM_MALI_CSF_SWIZZLE_A, NM_MALI_CSF_SWIZZLE_ONE};
        auto view2 = view1->new_texture_view(NM_MALI_CSF_FMT_RG8_UNORM, NM_MALI_CSF_TEX_2D,
                                             0u, 1u, 0u, 1u, err, true, sw2);
        CHECK(view2 != nullptr && view2->has_swizzle() &&
              view2->swizzle_channel(0u) == NM_MALI_CSF_SWIZZLE_R &&
              view2->swizzle_channel(3u) == NM_MALI_CSF_SWIZZLE_ONE,
              "composed swizzle view2 failed");

        /* Depth-only pipeline (fragment_fn == nullptr) */
        NmRenderPipelineDescriptor depth_only_rpd{};
        depth_only_rpd.vertex_fn = fn_vsc;
        depth_only_rpd.fragment_fn = nullptr;
        depth_only_rpd.depth_format = NM_MALI_CSF_FMT_DEPTH32_FLOAT;
        auto depth_pso = dev->new_render_pipeline(depth_only_rpd, NmMaliCompileOptions{}, err);
        CHECK(depth_pso != nullptr && depth_pso->fs != nullptr, err.c_str());

        auto cb = queue->new_command_buffer();
        {
            auto blit = cb->new_blit_encoder();
            CHECK(blit->copy_from_buffer_to_texture(src_buf, 0u, 64u, tex_rg, 0u, 0u, 32u, 32u),
                  "2-bpp RG8Unorm copyFromBufferToTexture failed");
            blit->end_encoding();
        }
        /* Clear-only render pass (0 draws) */
        {
            NmRenderPassDescriptor rp{};
            rp.colors.push_back({tex_rg, true, {0.1f, 0.2f, 0.0f, 1.0f}, true});
            auto enc = cb->new_render_encoder(rp);
            enc->end_encoding();
        }
        /* Depth-only render pass + nil texture unbind */
        {
            NmTextureDescriptor td_z{};
            td_z.width = 32u; td_z.height = 32u;
            td_z.format = NM_MALI_CSF_FMT_DEPTH32_FLOAT;
            td_z.storage_mode = NmStorageMode::Memoryless;
            auto tex_z = dev->new_texture(td_z, err);
            CHECK(tex_z != nullptr, err.c_str());
            NmRenderPassDescriptor rp{};
            rp.depth.texture = tex_z;
            rp.depth.clear_enable = true;
            rp.depth.clear_depth = 1.0f;
            rp.depth.store_enable = false;
            auto enc = cb->new_render_encoder(rp);
            enc->set_pipeline(depth_pso);
            enc->set_fragment_texture(view2, 0u);
            enc->set_fragment_texture(nullptr, 0u);
            enc->set_vertex_buffer(vb0, 0u, 0u);
            enc->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 3u);
            enc->end_encoding();
        }
        const uint64_t r_before = dev->telemetry().submits_render;
        CHECK(cb->commit_and_wait(err), err.c_str());
        CHECK(dev->telemetry().submits_render - r_before == 2u, "Expected both clear-only and depth-only render passes to execute");

        /* Valhall v13 Blend Shader end-to-end on RGBA16_FLOAT with DST_ALPHA + ONE_MINUS_SRC_ALPHA */
        {
            NmTextureDescriptor td_f16{};
            td_f16.width = 32u; td_f16.height = 32u;
            td_f16.format = NM_MALI_CSF_FMT_RGBA16_FLOAT;
            td_f16.storage_mode = NmStorageMode::Private;
            td_f16.allow_afbc = false;
            td_f16.render_target = true; td_f16.shader_read = true;
            auto tex_f16 = dev->new_texture(td_f16, err);
            CHECK(tex_f16 != nullptr, err.c_str());

            NmRenderPipelineDescriptor bsh_rpd{};
            bsh_rpd.vertex_fn = fn_vsc;
            bsh_rpd.fragment_fn = fn_fsc;
            bsh_rpd.color_count = 1u;
            bsh_rpd.color_formats[0] = NM_MALI_CSF_FMT_RGBA16_FLOAT;
            bsh_rpd.color_blends[0].blend_enable = true;
            bsh_rpd.color_blends[0].color_write_mask = 0xFu;
            bsh_rpd.color_blends[0].color_write_mask_explicit = true;
            bsh_rpd.color_blends[0].rgb_op = NM_MALI_CSF_BOP_ADD;
            bsh_rpd.color_blends[0].rgb_src_factor = NM_MALI_CSF_BF_DST_ALPHA;
            bsh_rpd.color_blends[0].rgb_dst_factor = NM_MALI_CSF_BF_ONE_MINUS_SRC_ALPHA;
            bsh_rpd.color_blends[0].alpha_op = NM_MALI_CSF_BOP_ADD;
            bsh_rpd.color_blends[0].alpha_src_factor = NM_MALI_CSF_BF_ONE;
            bsh_rpd.color_blends[0].alpha_dst_factor = NM_MALI_CSF_BF_ONE_MINUS_SRC_ALPHA;
            auto bsh_pso = dev->new_render_pipeline(bsh_rpd, NmMaliCompileOptions{}, err);
            CHECK(bsh_pso != nullptr, err.c_str());

            /* Verify device-persistent TILER_HEAP descriptor (1:1 with kernel tiler_heap_ctx) is
             * allocated ONCE and reused verbatim across queues & render passes (Round-6 PanVK parity). */
            const uint64_t thd_va1 = dev->ensure_tiler_heap_desc_bo();
            const uint64_t thd_va2 = dev->ensure_tiler_heap_desc_bo();
            CHECK(thd_va1 != 0u && thd_va1 == thd_va2, "device-persistent TILER_HEAP VA must be stable");

            /* Also verify dropping the LAST shared_ptr<NmMaliCommandQueue> inside completed_handler (MercuryPoster fix)! */
            auto ephem_q = dev->new_command_queue();
            auto bcb = ephem_q->new_command_buffer();
            NmRenderPassDescriptor brp{};
            brp.colors.push_back({tex_f16, true, {0.0f, 0.0f, 0.0f, 1.0f}, true});
            auto benc = bcb->new_render_encoder(brp);
            benc->set_pipeline(bsh_pso);
            benc->set_vertex_buffer(vb0, 0u, 0u);
            benc->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 3u);
            benc->end_encoding();

            std::atomic<bool> handler_ran{false};
            auto q_holder = std::make_shared<std::shared_ptr<NmMaliCommandQueue>>(std::move(ephem_q));
            bcb->add_completed_handler([q_holder, &handler_ran](NmMaliCommandBuffer &) {
                q_holder->reset(); /* Drops last queue ref ON worker thread -> must detach cleanly, zero deadlock/UAF! */
                handler_ran.store(true, std::memory_order_release);
            });
            CHECK(bcb->commit_and_wait(err), err.c_str());
            CHECK(handler_ran.load(std::memory_order_acquire), "completed_handler did not run");
            CHECK(dev->ensure_tiler_heap_desc_bo() == thd_va1, "TILER_HEAP VA changed across queues/submits");
            /* Give detached worker a brief moment to unwind before ASan exit leak check */
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
    }
    std::printf("[PASS] 22/23 runtime_desktop_swizzle_blit2bpp_clearonly_depthonly: Swizzle + 2bpp blit + clear-only + depth-only + Valhall Blend Shader + persistent TILER_HEAP + self-detach QueueState verified\n");

    /* 23. Regression test: odd-stride 56x56 shadow-aliased IOSurface MTLLoadActionLoad pre-sync,
     * empty-scissor draw skip, and lazy Tier-2 bindless gpuResourceID + slot recycling! */
    {
        /* 56x56 BGRA8 (224B stride -> non-64B-aligned -> shadow alias!) */
        const uint32_t iw = 56u, ih = 56u, ibpr = iw * 4u;
        const size_t isz = 16384u;
        uint8_t *host_icon = static_cast<uint8_t *>(
            ::mmap(nullptr, isz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
        CHECK(host_icon != MAP_FAILED, "mmap 56x56 host icon failed");
        std::memset(host_icon, 0x33, isz);

        NmTextureDescriptor itd{};
        itd.width = iw; itd.height = ih;
        itd.format = NM_MALI_CSF_FMT_BGRA8_UNORM;
        itd.render_target = true; itd.shader_read = true;
        itd.storage_mode = NmStorageMode::Shared; itd.allow_afbc = false;
        uint32_t seed = 1u;
        auto icon_tex = dev->new_texture_from_iosurface_planar(
            itd, host_icon, isz, 0u, ibpr, 7777u, [&seed]() { return seed; }, false, err);
        CHECK(icon_tex != nullptr && icon_tex->is_shadow_alias(), "56x56 224B stride must use shadow alias");

        /* Mutate host pixels after creation, then execute a render pass with MTLLoadActionLoad + empty-scissor skip! */
        std::memset(host_icon, 0xA5, ibpr * ih);
        seed = 2u;

        const uint64_t draws_before = dev->telemetry().batched_render_draws;
        {
            auto cb = queue->new_command_buffer();
            NmRenderPassDescriptor rp{};
            NmRenderPassColorDesc cd{};
            cd.texture = icon_tex;
            cd.clear_enable = false;
            cd.load_existing = true;
            cd.store_enable = true;
            rp.colors.push_back(cd);
            auto enc = cb->new_render_encoder(rp);
            enc->set_pipeline(tex_pso);
            enc->set_vertex_buffer(vb0, 0u, 0u);
            enc->set_vertex_buffer(vb1, 0u, 1u);
            enc->set_fragment_texture(tex_zero_copy, 0u);
            enc->set_fragment_sampler(smp, 0u);
            /* Empty-scissor draw MUST be skipped cleanly */
            enc->set_scissor_rect(0u, 0u, 0u, 0u);
            enc->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 3u);
            /* Valid draw MUST execute */
            enc->set_scissor_rect(0u, 0u, iw, ih);
            enc->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 3u);
            enc->end_encoding();
            CHECK(cb->commit_and_wait(err), err.c_str());
        }
        CHECK(dev->telemetry().batched_render_draws - draws_before == 1u,
              "Empty-scissor draw must be skipped (expected exactly 1 emitted draw)");
        /* Because SimPandecodeBackend doesn't execute shaders on GPU, sync_shadow_in() followed by
         * sync_shadow_out() preserves the mutated 0xA5 pattern instead of overwriting it with stale 0x33! */
        CHECK(host_icon[0] == 0xA5 && host_icon[ibpr * (ih - 1u) + ibpr - 1u] == 0xA5,
              "Shadow-aliased MTLLoadActionLoad failed to sync_shadow_in() before render pass");

        /* Lazy Tier-2 bindless gpuResourceID allocation, stability, SRT Table 2+3 wiring, and slot recycling */
        const uint64_t tid1 = dev->get_texture_resource_id(tex_zero_copy);
        const uint64_t tid1_again = dev->get_texture_resource_id(tex_zero_copy);
        const uint64_t sid1 = dev->get_sampler_resource_id(smp);
        const uint64_t sid1_again = dev->get_sampler_resource_id(smp);
        CHECK(tid1 >= 1u && tid1 == tid1_again, "Texture gpuResourceID must be non-zero and stable");
        CHECK(sid1 >= 1u && sid1 == sid1_again, "Sampler gpuResourceID must be non-zero and stable");
        {
            NmTextureDescriptor tmp_td{};
            tmp_td.width = 16u; tmp_td.height = 16u;
            tmp_td.format = NM_MALI_CSF_FMT_RGBA8_UNORM;
            tmp_td.allow_afbc = false;
            uint64_t recycled_id = 0u;
            {
                auto tmp_tex = dev->new_texture(tmp_td, err);
                CHECK(tmp_tex != nullptr, err.c_str());
                recycled_id = dev->get_texture_resource_id(tmp_tex);
                CHECK(recycled_id >= 1u && recycled_id != tid1, "Distinct texture must get distinct resource ID");
                auto cb = queue->new_command_buffer();
                auto enc = cb->new_compute_encoder();
                enc->set_pipeline(cs_pso);
                enc->set_buffer(buf_in, 0u, 0u);
                enc->set_buffer(buf_out, 0u, 1u);
                enc->use_resource_texture(tmp_tex, true, false);
                enc->dispatch_threadgroups(1u, 1u, 1u);
                enc->end_encoding();
                CHECK(cb->commit_and_wait(err), err.c_str());
            }
            /* tmp_tex destroyed -> slot released; next texture should recycle recycled_id */
            auto tmp_tex2 = dev->new_texture(tmp_td, err);
            CHECK(tmp_tex2 != nullptr, err.c_str());
            CHECK(dev->get_texture_resource_id(tmp_tex2) == recycled_id, "Released bindless texture slot must recycle");
        }

        icon_tex.reset();
        ::munmap(host_icon, isz);
    }
    std::printf("[PASS] 23/24 runtime_shadow_load_empty_scissor_and_tier2_bindless: 56x56 shadow MTLLoadActionLoad + empty-scissor skip + Tier-2 bindless gpuResourceID & recycling verified\n");

    /* 24. TDD Regression test for Bug #1 (QuartzCore wait_for_surface -> -[MTLResource waitUntilComplete]):
     * Async render into an IOSurface texture view MUST complete GPU execution, sync_written_aliases,
     * and completed_handlers before parent_tex->wait_until_complete() returns; unrelated textures MUST NOT
     * stall; buffer wait_until_complete(), get_bytes() implicit wait, and handler self-wait must all pass! */
    {
        const uint32_t sw = 64u, sh = 64u, sbpr = sw * 4u;
        const size_t ssz = 16384u;
        uint8_t *host_snap = static_cast<uint8_t *>(
            ::mmap(nullptr, ssz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
        CHECK(host_snap != MAP_FAILED, "mmap 64x64 snapshot host buffer failed");
        std::memset(host_snap, 0, ssz);

        NmTextureDescriptor std_desc{};
        std_desc.width = sw; std_desc.height = sh;
        std_desc.format = NM_MALI_CSF_FMT_BGRA8_UNORM;
        std_desc.render_target = true; std_desc.shader_read = true;
        std_desc.storage_mode = NmStorageMode::Shared; std_desc.allow_afbc = false;
        auto snap_seed = std::make_shared<std::atomic<uint32_t>>(1u);
        auto snap_tex = dev->new_texture_from_iosurface_planar(
            std_desc, host_snap, ssz, 0u, sbpr, 8888u, [snap_seed]() { return snap_seed->load(); }, false, err);
        CHECK(snap_tex != nullptr && !snap_tex->is_shadow_alias(), "64x64 256B snapshot must be zero-copy IOSurface");
        auto snap_view = snap_tex->new_texture_view(NM_MALI_CSF_FMT_BGRA8_SRGB, err);
        CHECK(snap_view != nullptr, err.c_str());

        NmTextureDescriptor other_td = std_desc;
        auto other_tex = dev->new_texture(other_td, err);
        CHECK(other_tex != nullptr, err.c_str());

        /* Simulate async GPU render taking 45ms and writing sentinel 0xCAFEBABE into snap host pixels */
        be->set_submit_hook([host_snap]() {
            std::this_thread::sleep_for(std::chrono::milliseconds(45));
            const uint32_t pat = 0xCAFEBABEu;
            std::memcpy(host_snap, &pat, sizeof(pat));
        });

        std::atomic<uint32_t> completed_seq{0u};
        const uint64_t sw_before = be->sync_written_calls();
        auto cb = queue->new_command_buffer();
        NmRenderPassDescriptor rp{};
        rp.colors.push_back({snap_view, true, {0.2f, 0.4f, 0.8f, 1.0f}, true});
        auto enc = cb->new_render_encoder(rp);
        enc->set_pipeline(tex_pso);
        enc->set_vertex_buffer(vb0, 0u, 0u);
        enc->set_vertex_buffer(vb1, 0u, 1u);
        enc->set_fragment_texture(tex_zero_copy, 0u);
        enc->set_fragment_sampler(smp, 0u);
        enc->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 3u);
        enc->end_encoding();

        /* Also verify self-deadlock safety if a scheduled or completed handler calls wait_until_complete()! */
        cb->add_scheduled_handler([snap_tex](NmMaliCommandBuffer &) {
            snap_tex->wait_until_complete();
        });
        cb->add_completed_handler([snap_tex, &completed_seq](NmMaliCommandBuffer &) {
            snap_tex->wait_until_complete();
            completed_seq.fetch_add(1u, std::memory_order_release);
        });

        cb->commit();

        /* Unrelated texture MUST NOT stall on snap_view's in-flight CB */
        const auto t_other0 = std::chrono::steady_clock::now();
        other_tex->wait_until_complete();
        const auto other_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t_other0).count();
        CHECK(other_ms < 25, "Unrelated texture wait_until_complete() stalled unexpectedly");

        /* Waiting on PARENT IOSurface texture MUST block until GPU render + sync_written_aliases + completed_handler finish! */
        snap_tex->wait_until_complete();
        uint32_t read_pat = 0u;
        std::memcpy(&read_pat, host_snap, sizeof(read_pat));
        CHECK(read_pat == 0xCAFEBABEu, "Snapshot IOSurface pixels not written before wait_until_complete() returned (white/black flash race!)");
        CHECK(completed_seq.load(std::memory_order_acquire) == 1u, "CommandBuffer completed_handler not finished before wait_until_complete() returned");
        CHECK(be->sync_written_calls() > sw_before, "sync_written_aliases not flushed before wait_until_complete() returned");
        CHECK(dev->telemetry().resource_wait_matched >= 1u, "Expected resource_wait_matched >= 1");

        /* Test buffer wait_until_complete() */
        auto dst_buf = dev->new_buffer(256u, nullptr, err);
        CHECK(dst_buf != nullptr, err.c_str());
        std::atomic<uint32_t> buf_done{0u};
        be->set_submit_hook([dst_buf]() {
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
            if (dst_buf->contents()) std::memset(dst_buf->contents(), 0x5Au, 256u);
        });
        auto cb_buf = queue->new_command_buffer();
        auto cenc = cb_buf->new_compute_encoder();
        cenc->set_pipeline(cs_pso);
        cenc->set_buffer(buf_in, 0u, 0u);
        cenc->set_buffer(dst_buf, 0u, 1u);
        cenc->dispatch_threadgroups(1u, 1u, 1u);
        cenc->end_encoding();
        cb_buf->add_completed_handler([&buf_done](NmMaliCommandBuffer &) {
            buf_done.fetch_add(1u, std::memory_order_release);
        });
        cb_buf->commit();
        dst_buf->wait_until_complete();
        CHECK(buf_done.load(std::memory_order_acquire) == 1u, "Buffer wait_until_complete() returned before completion");
        CHECK(dst_buf->contents() && dst_buf->contents()[0] == 0x5Au, "Buffer data not visible after wait_until_complete()");

        /* Test get_bytes() implicit resource wait */
        std::memset(host_snap, 0, ssz);
        be->set_submit_hook([host_snap]() {
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
            const uint32_t pat2 = 0x12345678u;
            std::memcpy(host_snap, &pat2, sizeof(pat2));
        });
        auto cb_gb = queue->new_command_buffer();
        NmRenderPassDescriptor rp_gb{};
        rp_gb.colors.push_back({snap_tex, true, {1.0f, 0.0f, 0.0f, 1.0f}, true});
        auto genc = cb_gb->new_render_encoder(rp_gb);
        genc->end_encoding();
        cb_gb->commit();
        uint32_t gb_px[64] = {};
        CHECK(snap_tex->get_bytes(gb_px, 256u, 0u, 0u, 64u, 1u), "snap_tex->get_bytes failed");
        CHECK(gb_px[0] == 0x12345678u, "get_bytes() read stale pre-GPU pixels without waiting on in-flight CB");

        be->set_submit_hook(nullptr);
        CHECK(dev->in_flight_cb_count() == 0u, "in_flight_cbs_ leaked entries after completion");

        snap_view.reset();
        snap_tex.reset();
        ::munmap(host_snap, ssz);
    }
    std::printf("[PASS] 24/25 runtime_resource_wait_until_complete: IOSurface parent/view waitUntilComplete + unrelated non-stall + buffer wait + get_bytes implicit wait + handler self-deadlock guard verified\n");

    /* 25. Wallpaper RuntimeSnapshot ASTC 4x4 3200x2136 + Full Non-Square ASTC / BC2-6H Linear Layout + Pandecode */
    {
        /* Verify exact RuntimeSnapshot-{lock,home}.atx 3200x2136 ASTC 4x4 sRGB & LDR dimensions:
         * 800x534 blocks * 16B = 6,835,200 B, row_stride = 12,800 B (64B-aligned). */
        for (uint32_t wp_fmt : {static_cast<uint32_t>(NM_MALI_CSF_FMT_ASTC_4X4_SRGB),
                                static_cast<uint32_t>(NM_MALI_CSF_FMT_ASTC_4X4_LDR)}) {
            NmTextureDescriptor wp_td{};
            wp_td.width = 3200u;
            wp_td.height = 2136u;
            wp_td.format = wp_fmt;
            wp_td.mipmap_levels = 1u;
            wp_td.storage_mode = NmStorageMode::Shared;
            wp_td.shader_read = true;
            wp_td.allow_afbc = false;
            auto wp_tex = dev->new_texture(wp_td, err);
            CHECK(wp_tex != nullptr, err.c_str());
            CHECK(!wp_tex->is_afbc(), "Compressed ASTC wallpaper must never use AFBC");
            CHECK(wp_tex->mip_row_stride_bytes(0u) == 800u * 16u, "ASTC 4x4 3200w row_stride mismatch (expected 12800 B)");

            std::vector<uint8_t> blocks_in(800u * 534u * 16u, 0x3Cu);
            blocks_in[0] = 0xAAu;
            blocks_in[12800u - 1u] = 0xBBu;
            blocks_in.back() = 0xEEu;
            CHECK(wp_tex->replace_region_ex(0u, 0u, 0u, 3200u, 2136u, 1u, 0u, 0u,
                                            blocks_in.data(), 800u * 16u, 800u * 534u * 16u),
                  "ASTC 3200x2136 replace_region_ex failed");

            std::vector<uint8_t> blocks_out(800u * 534u * 16u, 0u);
            CHECK(wp_tex->get_bytes_ex(blocks_out.data(), 800u * 16u, 800u * 534u * 16u,
                                       0u, 0u, 0u, 3200u, 2136u, 1u, 0u, 0u),
                  "ASTC 3200x2136 get_bytes_ex failed");
            CHECK(blocks_in == blocks_out, "ASTC 3200x2136 linear block roundtrip mismatch");

            if (wp_fmt == NM_MALI_CSF_FMT_ASTC_4X4_SRGB) {
                auto cb_wp = queue->new_command_buffer();
                {
                    NmRenderPassDescriptor rp_wp{};
                    rp_wp.colors.push_back({rt_srgb, true, {0.0f, 0.0f, 0.0f, 1.0f}, true});
                    auto enc = cb_wp->new_render_encoder(rp_wp);
                    enc->set_pipeline(tex_pso);
                    enc->set_vertex_buffer(vb0, 0u, 0u);
                    enc->set_vertex_buffer(vb1, 0u, 1u);
                    enc->set_fragment_texture(wp_tex, 0u);
                    enc->set_fragment_sampler(smp, 0u);
                    enc->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 3u);
                    enc->end_encoding();
                }
                CHECK(cb_wp->commit_and_wait(err), err.c_str());
                const std::string &dec = be->last_decoded();
                CHECK(dec.find("ASTC") != std::string::npos &&
                      dec.find("3200") != std::string::npos &&
                      dec.find("2136") != std::string::npos,
                      "ASTC 3200x2136 pandecode verification failed");
            }
        }

        /* Verify all newly added non-square ASTC 2D + ASTC 4x4 HDR + BC2/BC4/BC5_SNORM/BC6H formats */
        const uint32_t extra_fmts[] = {
            NM_MALI_CSF_FMT_ASTC_5X4_LDR, NM_MALI_CSF_FMT_ASTC_5X4_SRGB,
            NM_MALI_CSF_FMT_ASTC_6X5_LDR, NM_MALI_CSF_FMT_ASTC_6X5_SRGB,
            NM_MALI_CSF_FMT_ASTC_8X5_LDR, NM_MALI_CSF_FMT_ASTC_8X5_SRGB,
            NM_MALI_CSF_FMT_ASTC_8X6_LDR, NM_MALI_CSF_FMT_ASTC_8X6_SRGB,
            NM_MALI_CSF_FMT_ASTC_10X5_LDR, NM_MALI_CSF_FMT_ASTC_10X5_SRGB,
            NM_MALI_CSF_FMT_ASTC_10X6_LDR, NM_MALI_CSF_FMT_ASTC_10X6_SRGB,
            NM_MALI_CSF_FMT_ASTC_10X8_LDR, NM_MALI_CSF_FMT_ASTC_10X8_SRGB,
            NM_MALI_CSF_FMT_ASTC_12X10_LDR, NM_MALI_CSF_FMT_ASTC_12X10_SRGB,
            NM_MALI_CSF_FMT_ASTC_4X4_HDR,
            NM_MALI_CSF_FMT_BC2_RGBA, NM_MALI_CSF_FMT_BC2_RGBA_SRGB,
            NM_MALI_CSF_FMT_BC4_R_UNORM, NM_MALI_CSF_FMT_BC4_R_SNORM,
            NM_MALI_CSF_FMT_BC5_RG_SNORM,
            NM_MALI_CSF_FMT_BC6H_RGB_FLOAT, NM_MALI_CSF_FMT_BC6H_RGB_UFLOAT,
        };
        for (uint32_t ef : extra_fmts) {
            uint32_t bw = 0u, bh = 0u, bb = 0u;
            CHECK(nm_mali_csf_format_is_compressed(ef), "Extra compressed format not flagged compressed");
            CHECK(nm_mali_csf_format_block_info(ef, &bw, &bh, &bb) && bw >= 4u && bh >= 4u && (bb == 8u || bb == 16u),
                  "Extra compressed format block info invalid");
            NmTextureDescriptor etd{};
            etd.width = 64u;
            etd.height = 64u;
            etd.format = ef;
            etd.mipmap_levels = 2u;
            etd.storage_mode = NmStorageMode::Shared;
            etd.allow_afbc = false;
            auto etex = dev->new_texture(etd, err);
            CHECK(etex != nullptr, err.c_str());
        }
    }
    std::printf("[PASS] 25/33 runtime_astc_wallpaper_snapshot_3200x2136_linear_layout: 3200x2136 ASTC 4x4 (6,835,200 B) roundtrip + pandecode + 24 non-square ASTC/BC formats verified\n");

    /* 26. M1: is_compressed() + Per-Shader storage/sampled BGRA8 Split + Dual-Use read_write Table 1 + Dummy Sampler Slot 255 */
    {
        CHECK(!rt_srgb->is_compressed(), "Uncompressed RGBA8_SRGB reported is_compressed()==true");
        NmTextureDescriptor afbc_td{};
        afbc_td.width = 64u; afbc_td.height = 64u;
        afbc_td.format = NM_MALI_CSF_FMT_BGRA8_UNORM;
        afbc_td.storage_mode = NmStorageMode::Private;
        afbc_td.render_target = true; afbc_td.shader_read = true; afbc_td.allow_afbc = true;
        auto afbc_tex = dev->new_texture(afbc_td, err);
        CHECK(afbc_tex && afbc_tex->is_afbc() && !afbc_tex->is_compressed(),
              "Private AFBC BGRA8 texture must report is_afbc()==true and is_compressed()==false");

        NmTextureDescriptor astc_td{};
        astc_td.width = 64u; astc_td.height = 64u;
        astc_td.format = NM_MALI_CSF_FMT_ASTC_4X4_SRGB;
        astc_td.storage_mode = NmStorageMode::Shared;
        astc_td.allow_afbc = false;
        auto astc_tex = dev->new_texture(astc_td, err);
        CHECK(astc_tex && astc_tex->is_compressed(), "ASTC_4X4_SRGB must report is_compressed()==true");

        /* Create BGRA8_UNORM texture with BOTH shader_read=true AND shader_write=true (like #80/#82!).
         * Bind at texture(0) of a shader that samples texture(0) and writes texture(1):
         * texture(0) MUST use pan_sampled_texture_emit (BGRA swizzle intact), NOT pan_storage_texture_emit! */
        NmTextureDescriptor bgra_rw_td{};
        bgra_rw_td.width = 32u; bgra_rw_td.height = 32u;
        bgra_rw_td.format = NM_MALI_CSF_FMT_BGRA8_UNORM;
        bgra_rw_td.shader_read = true;
        bgra_rw_td.shader_write = true;
        bgra_rw_td.storage_mode = NmStorageMode::Shared;
        bgra_rw_td.allow_afbc = false;
        auto bgra_src_rw = dev->new_texture(bgra_rw_td, err);
        auto bgra_dst_rw = dev->new_texture(bgra_rw_td, err);
        CHECK(bgra_src_rw && bgra_dst_rw, err.c_str());

        auto mip_pso = dev->get_mipmap_downsample_2d_pso(err);
        CHECK(mip_pso != nullptr, err.c_str());
        auto cb26 = queue->new_command_buffer();
        {
            auto cenc = cb26->new_compute_encoder();
            cenc->set_pipeline(mip_pso);
            cenc->set_texture(bgra_src_rw, 0u);
            cenc->set_texture(bgra_dst_rw, 1u);
            cenc->set_sampler(smp, 0u);
            blit_kernels::NmBlitMipDownsampleParams prm{32u, 32u, 1.0f / 32.0f, 1.0f / 32.0f};
            cenc->set_bytes(&prm, sizeof(prm), 0u);
            cenc->dispatch_threadgroups(4u, 4u, 1u);
            cenc->end_encoding();
        }
        CHECK(cb26->commit_and_wait(err), err.c_str());
        const std::string &dec26 = be->last_decoded();
        /* BGRA8 sampled texture preserves BGRA format (Format: RGBA8_UNORM BGRA), while storage texture
         * at slot 1 uses pan_storage_texture_emit (Swizzle: ... RGBA, Maximum LOD: 0.000000). */
        CHECK(dec26.find("BGRA") != std::string::npos, "M1b: BGRA8 ShaderRead|ShaderWrite sampled texture lost BGRA format!");
        CHECK(dec26.find(", #16") != std::string::npos, "M1c: RUN_COMPUTE missing ep_limit=16!");
    }
    std::printf("[PASS] 26/33 runtime_m1_storage_sampled_split_and_is_compressed: is_compressed() + BGRA8 ShaderRead|ShaderWrite sampled/storage split + ep_limit=16 verified\n");

    /* 27. M2: Non-Uniform dispatch_threads() Exact Sub-Grid Decomposition Math + End-to-End Batch Pandecode */
    {
        auto verify_decomp = [](uint32_t tx, uint32_t ty, uint32_t tz,
                                uint32_t lx, uint32_t ly, uint32_t lz,
                                size_t expected_pieces) -> bool {
            auto pieces = nm_mali_decompose_nonuniform_grid(tx, ty, tz, lx, ly, lz);
            if (pieces.size() != expected_pieces) {
                std::fprintf(stderr, "M2 decomp (%u,%u,%u)/(%u,%u,%u): got %zu pieces, exp %zu\n",
                             tx, ty, tz, lx, ly, lz, pieces.size(), expected_pieces);
                return false;
            }
            const uint32_t exp_tgx = (tx + lx - 1u) / lx;
            const uint32_t exp_tgy = (ty + ly - 1u) / ly;
            const uint32_t exp_tgz = (tz + lz - 1u) / lz;
            std::vector<uint8_t> visited(size_t(tx) * ty * tz, 0u);
            std::vector<uint8_t> wg_visited(size_t(exp_tgx) * exp_tgy * exp_tgz, 0u);
            for (const auto &p : pieces) {
                if (p.local_x == 0u || p.local_x > lx || p.local_y == 0u || p.local_y > ly ||
                    p.local_z == 0u || p.local_z > lz) return false;
                if (p.total_grid_x != exp_tgx || p.total_grid_y != exp_tgy || p.total_grid_z != exp_tgz) return false;
                if (p.threads_per_grid_x != tx || p.threads_per_grid_y != ty || p.threads_per_grid_z != tz) return false;
                for (uint32_t wz = 0u; wz < p.grid_z; ++wz) {
                    for (uint32_t wy = 0u; wy < p.grid_y; ++wy) {
                        for (uint32_t wx = 0u; wx < p.grid_x; ++wx) {
                            const uint32_t gwx = p.base_wg_x + wx;
                            const uint32_t gwy = p.base_wg_y + wy;
                            const uint32_t gwz = p.base_wg_z + wz;
                            if (gwx >= exp_tgx || gwy >= exp_tgy || gwz >= exp_tgz) return false;
                            const size_t widx = (size_t(gwz) * exp_tgy + gwy) * exp_tgx + gwx;
                            if (wg_visited[widx]++) return false;
                            for (uint32_t lz_i = 0u; lz_i < p.local_z; ++lz_i) {
                                for (uint32_t ly_i = 0u; ly_i < p.local_y; ++ly_i) {
                                    for (uint32_t lx_i = 0u; lx_i < p.local_x; ++lx_i) {
                                        const uint32_t gx = p.base_global_x + wx * p.local_x + lx_i;
                                        const uint32_t gy = p.base_global_y + wy * p.local_y + ly_i;
                                        const uint32_t gz = p.base_global_z + wz * p.local_z + lz_i;
                                        if (gx >= tx || gy >= ty || gz >= tz) return false; /* ZERO OOB! */
                                        const size_t tidx = (size_t(gz) * ty + gy) * tx + gx;
                                        if (visited[tidx]++) return false;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            for (uint8_t v : visited) if (v != 1u) return false;
            for (uint8_t v : wg_visited) if (v != 1u) return false;
            return true;
        };

        CHECK(verify_decomp(1000u, 1u, 1u, 64u, 1u, 1u, 2u), "M2 1D 1000/64 decomp failed");
        CHECK(verify_decomp(100u, 37u, 1u, 16u, 16u, 1u, 4u), "M2 2D 100x37/16x16 decomp failed");
        CHECK(verify_decomp(13u, 11u, 7u, 4u, 4u, 4u, 8u), "M2 3D 13x11x7/4x4x4 decomp failed");
        CHECK(verify_decomp(64u, 64u, 1u, 16u, 16u, 1u, 1u), "M2 exact 64x64/16x16 decomp failed");
        CHECK(verify_decomp(3u, 5u, 2u, 16u, 16u, 4u, 1u), "M2 sub-tile 3x5x2/16x16x4 decomp failed");

        /* End-to-end variable-local-size compute shader dispatch_threads(100, 37, 1, 16, 16, 1) -> 4 pieces in 1 batch! */
        auto built_var = build_cs_ssbo_add();
        built_var.ep.reqd_workgroup_size[0] = 0u;
        built_var.ep.reqd_workgroup_size[1] = 0u;
        built_var.ep.reqd_workgroup_size[2] = 0u;
        auto var_lib = dev->new_library_with_prebuilt({{std::move(built_var.mod), std::move(built_var.ep)}});
        auto var_fn = var_lib->new_function("cs_ssbo_add", err);
        CHECK(var_fn != nullptr, err.c_str());
        auto var_pso = dev->new_compute_pipeline(var_fn, NmMaliCompileOptions{}, err);
        CHECK(var_pso != nullptr, err.c_str());

        const uint64_t batches_before = dev->telemetry().submits_hw_batch;
        const uint64_t flushes_before = dev->telemetry().intra_cs_flushes;
        auto cb27 = queue->new_command_buffer();
        {
            auto cenc = cb27->new_compute_encoder();
            cenc->set_pipeline(var_pso);
            cenc->set_buffer(buf_in, 0u, 0u);
            cenc->set_buffer(buf_out, 0u, 1u);
            cenc->dispatch_threads(100u, 37u, 1u, 16u, 16u, 1u);
            cenc->end_encoding();
        }
        CHECK(cb27->commit_and_wait(err), err.c_str());
        CHECK(dev->telemetry().submits_hw_batch == batches_before + 1u, "M2 dispatch_threads must submit as ONE batch");
        CHECK(dev->telemetry().intra_cs_flushes == flushes_before, "M2 sibling sub-grid pieces must skip redundant FLUSH_CACHE2");
        const std::string &dec27 = be->last_decoded();
        size_t rc_cnt = 0u, pos = 0u;
        while ((pos = dec27.find("RUN_COMPUTE.", pos)) != std::string::npos) { ++rc_cnt; pos += 12u; }
        CHECK(rc_cnt == 4u, "M2 100x37/16x16 must emit exactly 4 RUN_COMPUTE sub-grid pieces");
    }
    std::printf("[PASS] 27/33 runtime_m2_nonuniform_dispatch_threads: 1D/2D/3D/exact/sub-tile math (0 OOB, 1x coverage) + 4-piece 1-batch pandecode verified\n");

    /* 28. M4 #70: Per-Binding Sampler LOD Clamp (Compute + Vertex + Fragment) & Reset */
    {
        NmSamplerDescriptor sd{};
        sd.use_extended = true;
        sd.min_filter = 1u; sd.mag_filter = 1u; sd.mip_filter = 1u;
        sd.address_s = sd.address_t = sd.address_r = 1u;
        sd.normalized_coords = true;
        sd.lod_min = 0.0f;
        sd.lod_max = 31.0f;
        auto lod_smp = dev->new_sampler(sd);

        /* Render pass: Draw 0 with FS LOD clamp [0.25, 1.5], Draw 1 resets via 2-arg set_fragment_sampler -> [0.0, 31.0] */
        auto cb28 = queue->new_command_buffer();
        {
            NmRenderPassDescriptor rp28{};
            rp28.colors.push_back({rt_srgb, true, {0.0f, 0.0f, 0.0f, 1.0f}, true});
            auto enc = cb28->new_render_encoder(rp28);
            enc->set_pipeline(tex_pso);
            enc->set_vertex_buffer(vb0, 0u, 0u);
            enc->set_vertex_buffer(vb1, 0u, 1u);
            enc->set_fragment_texture(tex_zero_copy, 0u);
            enc->set_vertex_sampler(lod_smp, 0.5f, 2.0f, 0u);
            enc->set_fragment_sampler(lod_smp, 0.25f, 1.5f, 0u);
            enc->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 3u);
            enc->set_fragment_sampler(lod_smp, 0u); /* Reset LOD override */
            enc->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 3u);
            enc->end_encoding();
        }
        CHECK(cb28->commit_and_wait(err), err.c_str());
        const std::string &dec28 = be->last_decoded();
        CHECK(dec28.find("Minimum LOD: 0.250000") != std::string::npos &&
              dec28.find("Maximum LOD: 1.500000") != std::string::npos &&
              dec28.find("Minimum LOD: 0.500000") != std::string::npos &&
              dec28.find("Maximum LOD: 2.000000") != std::string::npos &&
              dec28.find("Maximum LOD: 31.000000") != std::string::npos,
              "M4 #70 render VS/FS LOD clamp or reset mismatch in pandecode");

        /* Compute encoder LOD clamp */
        auto mip_pso = dev->get_mipmap_downsample_2d_pso(err);
        auto cb28c = queue->new_command_buffer();
        {
            auto cenc = cb28c->new_compute_encoder();
            cenc->set_pipeline(mip_pso);
            cenc->set_texture(tex_zero_copy, 0u);
            cenc->set_texture(tex_zero_copy, 1u);
            cenc->set_sampler(lod_smp, 0.0f, 1.0f, 0u);
            blit_kernels::NmBlitMipDownsampleParams prm{8u, 8u, 0.125f, 0.125f};
            cenc->set_bytes(&prm, sizeof(prm), 0u);
            cenc->dispatch_threadgroups(1u, 1u, 1u);
            cenc->end_encoding();
        }
        CHECK(cb28c->commit_and_wait(err), err.c_str());
        const std::string &dec28c = be->last_decoded();
        CHECK(dec28c.find("Minimum LOD: 0.000000") != std::string::npos &&
              dec28c.find("Maximum LOD: 1.000000") != std::string::npos,
              "M4 #70 compute LOD clamp [0,1] mismatch in pandecode");
    }
    std::printf("[PASS] 28/33 runtime_m4_lod_clamp: Compute + Vertex + Fragment per-binding LOD clamp & 2-arg reset verified in pandecode\n");

    /* 29. M4 #87: Occlusion Query (visibility_result_buffer + Counting/Boolean/Disabled + resource tracking + pandecode) */
    {
        auto oq_buf = dev->new_buffer(32u, nullptr, err);
        CHECK(oq_buf != nullptr, err.c_str());
        const uint64_t s2g_before = be->sync_to_gpu_calls();
        const uint64_t s2c_before = be->sync_to_cpu_calls();

        auto cb29 = queue->new_command_buffer();
        {
            NmRenderPassDescriptor rp29{};
            rp29.colors.push_back({rt_srgb, true, {0.0f, 0.0f, 0.0f, 1.0f}, true});
            rp29.visibility_result_buffer = oq_buf;
            auto enc = cb29->new_render_encoder(rp29);
            enc->set_pipeline(tex_pso);
            enc->set_vertex_buffer(vb0, 0u, 0u);
            enc->set_vertex_buffer(vb1, 0u, 1u);
            enc->set_fragment_texture(tex_zero_copy, 0u);
            enc->set_fragment_sampler(smp, 0u);
            enc->set_visibility_result_mode(NmVisibilityResultMode::Counting, 0u);
            enc->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 3u);
            enc->set_visibility_result_mode(NmVisibilityResultMode::Counting, 8u);
            enc->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 3u);
            enc->set_visibility_result_mode(NmVisibilityResultMode::Boolean, 16u);
            enc->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 3u);
            enc->set_visibility_result_mode(NmVisibilityResultMode::Counting, 0u); /* Accumulates offset 0 */
            enc->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 3u);
            enc->set_visibility_result_mode(NmVisibilityResultMode::Disabled, 0u);
            enc->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 3u);
            /* Unaligned offset must be rejected cleanly (falls back to Disabled, no unaligned GPU VA) */
            enc->set_visibility_result_mode(NmVisibilityResultMode::Counting, 4u);
            enc->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 3u);
            enc->end_encoding();
        }
        CHECK(cb29->commit_and_wait(err), err.c_str());
        CHECK(cb29->uses_resource(oq_buf->allocation().handle, 0u, 0u),
              "M4 #87 visibility_result_buffer missing from collect_used_resources()");
        CHECK(be->sync_to_gpu_calls() > s2g_before && be->sync_to_cpu_calls() > s2c_before,
              "M4 #87 missing COHERENCY_NONE pre/post sync on visibility_result_buffer");
        const std::string &dec29 = be->last_decoded();
        size_t st_cnt = 0u, pos = 0u;
        while ((pos = dec29.find("STORE_MULTIPLE", pos)) != std::string::npos) { ++st_cnt; pos += 14u; }
        CHECK(st_cnt == 3u, "M4 #87 must emit exactly 3 distinct STORE_MULTIPLE OQ clears (leaving offset 24 untouched)");
        CHECK(dec29.find("Occlusion Query: Counter") != std::string::npos &&
              dec29.find("Occlusion Query: Predicate") != std::string::npos &&
              dec29.find("Occlusion Query: Disabled") != std::string::npos &&
              dec29.find("FLUSH_CACHE2.clean_invalidate_l2.clean_invalidate_lsc.invalidate_other") != std::string::npos,
              "M4 #87 OQ modes or post-pass FLUSH_CACHE2 missing in pandecode");
    }
    std::printf("[PASS] 29/33 runtime_m4_occlusion_query: visibility_result_buffer tracking + 3 distinct clears + Counter/Predicate/Disabled + sync verified\n");

    /* 30. M5 #47: Format-Aware Valhall Mipmap Generation (RGBA8/sRGB/BGRA8/RGBA16F/R32F/A8/NPOT/Cube 6 faces) */
    {
        struct MipCase {
            const char *name;
            uint32_t fmt;
            uint32_t dim;
            uint32_t w, h, mips, arr;
            size_t exp_dispatches;
            const char *exp_fmt_substr;
        };
        const MipCase cases[] = {
            {"RGBA8_32",       NM_MALI_CSF_FMT_RGBA8_UNORM,  NM_MALI_CSF_TEX_2D,   32u, 32u, 6u, 1u, 5u,  "RGBA8 UNORM"},
            {"RGBA8_SRGB_32",  NM_MALI_CSF_FMT_RGBA8_SRGB,   NM_MALI_CSF_TEX_2D,   32u, 32u, 6u, 1u, 5u,  "sRGB"},
            {"BGRA8_32",       NM_MALI_CSF_FMT_BGRA8_UNORM,  NM_MALI_CSF_TEX_2D,   32u, 32u, 6u, 1u, 5u,  "BGRA"},
            {"RGBA16F_NPOT",   NM_MALI_CSF_FMT_RGBA16_FLOAT, NM_MALI_CSF_TEX_2D,   33u, 17u, 6u, 1u, 5u,  "RGBA16F"},
            {"R32F_16",        NM_MALI_CSF_FMT_R32_FLOAT,    NM_MALI_CSF_TEX_2D,   16u, 16u, 5u, 1u, 4u,  "R32F"},
            {"A8_16",          NM_MALI_CSF_FMT_A8_UNORM,     NM_MALI_CSF_TEX_2D,   16u, 16u, 5u, 1u, 4u,  "R8 UNORM"},
            {"CUBE_RGBA8_16",  NM_MALI_CSF_FMT_RGBA8_UNORM,  NM_MALI_CSF_TEX_CUBE, 16u, 16u, 5u, 6u, 24u, "RGBA8 UNORM"},
        };
        for (const auto &mc : cases) {
            NmTextureDescriptor mtd{};
            mtd.width = mc.w; mtd.height = mc.h;
            mtd.format = mc.fmt; mtd.tex_dim = mc.dim;
            mtd.mipmap_levels = mc.mips; mtd.array_length = mc.arr;
            mtd.storage_mode = NmStorageMode::Shared;
            mtd.shader_read = true; mtd.shader_write = true; mtd.allow_afbc = false;
            auto mtex = dev->new_texture(mtd, err);
            CHECK(mtex != nullptr, mc.name);
            auto cb30 = queue->new_command_buffer();
            {
                auto benc = cb30->new_blit_encoder();
                CHECK(benc->generate_mipmaps(mtex), mc.name);
                benc->end_encoding();
            }
            CHECK(cb30->commit_and_wait(err), mc.name);
            const std::string &dec30 = be->last_decoded();
            size_t disp_cnt = 0u, pos = 0u;
            while ((pos = dec30.find("RUN_COMPUTE.", pos)) != std::string::npos) { ++disp_cnt; pos += 12u; }
            CHECK(disp_cnt == mc.exp_dispatches, mc.name);
            CHECK(dec30.find("Dimension: 2D") != std::string::npos &&
                  dec30.find(mc.exp_fmt_substr) != std::string::npos &&
                  dec30.find("Mipmap Mode: None") != std::string::npos &&
                  dec30.find("FLUSH_CACHE2") != std::string::npos, mc.name);
        }
    }
    std::printf("[PASS] 30/33 runtime_m5_format_aware_mipmap_generation: RGBA8/sRGB/BGRA8/RGBA16F(NPOT 33x17)/R32F/A8/Cube(6 faces=24 dispatches) pandecoded clean\n");

    /* 31. M5 #55: Parallel Render Command Encoder 3-Thread Reverse-Completion Creation-Order Splice */
    {
        const uint64_t renders_before = dev->telemetry().submits_render;
        auto cb31 = queue->new_command_buffer();
        NmRenderPassDescriptor rp31{};
        rp31.colors.push_back({rt_srgb, true, {0.1f, 0.2f, 0.3f, 1.0f}, false}); /* store toggled true via override! */
        auto pre = cb31->new_parallel_render_encoder(rp31);
        CHECK(pre != nullptr, "new_parallel_render_encoder returned null");

        /* Create 3 subordinate encoders in order 0, 1, 2 */
        auto sub0 = pre->new_render_encoder();
        auto sub1 = pre->new_render_encoder();
        auto sub2 = pre->new_render_encoder();
        CHECK(sub0 && sub1 && sub2, "subordinate render encoders returned null");

        auto encode_worker = [&](std::unique_ptr<NmMaliRenderEncoder> enc, uint32_t delay_ms,
                                 uint32_t sx, uint32_t vcount) {
            if (delay_ms > 0u) std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));
            enc->set_pipeline(tex_pso);
            enc->set_vertex_buffer(vb0, 0u, 0u);
            enc->set_vertex_buffer(vb1, 0u, 1u);
            enc->set_fragment_texture(tex_zero_copy, 0u);
            enc->set_fragment_sampler(smp, 0u);
            enc->set_scissor_rect(sx, 0u, 16u, 16u);
            enc->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, vcount);
            enc->end_encoding();
        };

        /* Finish in reverse order: sub2 (0ms), sub1 (15ms), sub0 (35ms)! */
        std::thread t0(encode_worker, std::move(sub0), 35u, 0u, 3u);
        std::thread t1(encode_worker, std::move(sub1), 15u, 16u, 6u);
        std::thread t2(encode_worker, std::move(sub2), 0u,  32u, 9u);
        t0.join(); t1.join(); t2.join();

        pre->set_color_store_action(0u, true);
        pre->end_encoding();

        CHECK(cb31->commit_and_wait(err), err.c_str());
        CHECK(dev->telemetry().submits_render == renders_before + 1u,
              "M5 #55 parallel render encoder must emit ONE single render pass");
        const std::string &dec31 = be->last_decoded();
        /* Verify deterministic creation-order splice via scissor X minimum: 0 -> 16 -> 32 */
        const size_t p0 = dec31.find("Scissor Minimum X: 0\n");
        const size_t p1 = dec31.find("Scissor Minimum X: 16\n");
        const size_t p2 = dec31.find("Scissor Minimum X: 32\n");
        CHECK(p0 != std::string::npos && p1 != std::string::npos && p2 != std::string::npos &&
              p0 < p1 && p1 < p2,
              "M5 #55 subordinate draws were NOT spliced in deterministic creation order [0, 16, 32]!");
    }
    std::printf("[PASS] 31/33 runtime_m5_parallel_render_encoder: 3-thread reverse-finish spliced in exact creation order [0,16,32] into 1 render pass\n");

    /* 32. M5 #67: Strict FIFO enqueue() Ordering + Abandoned Uncommitted CB Non-Deadlock */
    {
        auto fifo_q = dev->new_command_queue();
        std::mutex log_mu;
        std::vector<std::string> sched_log;

        auto cbA = fifo_q->new_command_buffer();
        auto cbB = fifo_q->new_command_buffer();
        cbA->enqueue();
        cbB->enqueue();
        CHECK(cbA->status() == NmCommandBufferStatus::Enqueued &&
              cbB->status() == NmCommandBufferStatus::Enqueued,
              "M5 #67 enqueue() did not transition status to Enqueued");

        cbA->add_scheduled_handler([&](NmMaliCommandBuffer &) {
            std::lock_guard<std::mutex> lk(log_mu);
            sched_log.push_back("A");
        });
        cbB->add_scheduled_handler([&](NmMaliCommandBuffer &) {
            std::lock_guard<std::mutex> lk(log_mu);
            sched_log.push_back("B");
        });

        /* Commit B BEFORE A -> B MUST block until A commits! */
        std::thread tb([&]() { cbB->commit(); });
        tb.join();
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        CHECK(cbB->status() < NmCommandBufferStatus::Scheduled,
              "M5 #67 B ran before earlier enqueued A was committed (FIFO violated!)");

        cbA->commit();
        cbA->wait_until_completed();
        cbB->wait_until_completed();
        CHECK(cbA->status() == NmCommandBufferStatus::Completed &&
              cbB->status() == NmCommandBufferStatus::Completed,
              "M5 #67 A or B did not complete");
        {
            std::lock_guard<std::mutex> lk(log_mu);
            CHECK(sched_log.size() == 2u && sched_log[0] == "A" && sched_log[1] == "B",
                  "M5 #67 FIFO scheduling order was not [A, B]");
        }

        /* Abandoned uncommitted CB destroyed before later committed CB MUST NOT deadlock! */
        auto cbGhost = fifo_q->new_command_buffer();
        auto cbAfter = fifo_q->new_command_buffer();
        cbGhost->enqueue();
        cbAfter->enqueue();
        cbAfter->commit();
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
        CHECK(cbAfter->status() < NmCommandBufferStatus::Scheduled,
              "M5 #67 cbAfter ran before cbGhost was abandoned");
        cbGhost.reset(); /* Destructor abandons slot -> unblocks cbAfter! */
        cbAfter->wait_until_completed();
        CHECK(cbAfter->status() == NmCommandBufferStatus::Completed,
              "M5 #67 cbAfter failed to complete after cbGhost destruction");
    }
    std::printf("[PASS] 32/33 runtime_m5_enqueue_fifo_and_abandon_safety: B blocked on uncommitted A -> strict [A,B] FIFO + abandoned CB non-deadlock verified\n");

    /* 33. M5 #68: Monotonic kernel_start_time / kernel_end_time / gpu_start_time / gpu_end_time */
    {
        auto check_times = [](const NmMaliCommandBuffer &cb, const char *label) -> bool {
            const double ks = cb.kernel_start_time();
            const double ke = cb.kernel_end_time();
            const double gs = cb.gpu_start_time();
            const double ge = cb.gpu_end_time();
            if (!(ks > 0.0 && ke > 0.0 && gs > 0.0 && ge > 0.0 &&
                  ks <= ke && ke <= gs && gs <= ge)) {
                std::fprintf(stderr, "M5 #68 %s monotonic timing failed: ks=%.9f ke=%.9f gs=%.9f ge=%.9f\n",
                             label, ks, ke, gs, ge);
                return false;
            }
            return true;
        };

        /* Empty CB */
        auto cb_empty = queue->new_command_buffer();
        CHECK(cb_empty->commit_and_wait(err), err.c_str());
        CHECK(check_times(*cb_empty, "empty_cb"), "empty CB monotonic timing failed");

        /* Compute CB */
        auto cb_comp = queue->new_command_buffer();
        {
            auto cenc = cb_comp->new_compute_encoder();
            cenc->set_pipeline(cs_pso);
            cenc->set_buffer(buf_in, 0u, 0u);
            cenc->set_buffer(buf_out, 0u, 1u);
            cenc->dispatch_threadgroups(1u, 1u, 1u);
            cenc->end_encoding();
        }
        CHECK(cb_comp->commit_and_wait(err), err.c_str());
        CHECK(check_times(*cb_comp, "compute_cb"), "compute CB monotonic timing failed");

        /* Render CB */
        auto cb_rend = queue->new_command_buffer();
        {
            NmRenderPassDescriptor rp33{};
            rp33.colors.push_back({rt_srgb, true, {0.0f, 0.0f, 0.0f, 1.0f}, true});
            auto enc = cb_rend->new_render_encoder(rp33);
            enc->set_pipeline(tex_pso);
            enc->set_vertex_buffer(vb0, 0u, 0u);
            enc->set_vertex_buffer(vb1, 0u, 1u);
            enc->set_fragment_texture(tex_zero_copy, 0u);
            enc->set_fragment_sampler(smp, 0u);
            enc->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 3u);
            enc->end_encoding();
        }
        CHECK(cb_rend->commit_and_wait(err), err.c_str());
        CHECK(check_times(*cb_rend, "render_cb"), "render CB monotonic timing failed");
    }
    std::printf("[PASS] 33/34 runtime_m5_monotonic_kernel_gpu_timing: 0 < ks <= ke <= gs <= ge verified across empty, compute, and render CBs\n");

    /* 34. G1 OpenGL ES Runtime Hooks: negative vp_height, viewportTransformEnabled=NO, deferred store/resolve,
     *     point_coord_y_flip, provoking_vertex_last, primitive_restart, non-blocking is_complete(),
     *     and cross-format D32S8 <-> R8Uint StencilOnly blit! */
    {
        /* 34a. Render encoder G1 hooks + deferred MSAA resolve & store actions */
        NmTextureDescriptor msaa_td{};
        msaa_td.width = 64u; msaa_td.height = 64u;
        msaa_td.format = NM_MALI_CSF_FMT_BGRA8_UNORM;
        msaa_td.sample_count = 4u;
        msaa_td.render_target = true;
        msaa_td.storage_mode = NmStorageMode::Memoryless;
        auto msaa_col = dev->new_texture(msaa_td, err);
        CHECK(msaa_col != nullptr, err.c_str());

        NmTextureDescriptor res_td{};
        res_td.width = 64u; res_td.height = 64u;
        res_td.format = NM_MALI_CSF_FMT_BGRA8_UNORM;
        res_td.render_target = true;
        res_td.storage_mode = NmStorageMode::Shared;
        res_td.allow_afbc = false;
        auto res_col = dev->new_texture(res_td, err);
        CHECK(res_col != nullptr, err.c_str());

        auto idx_buf_g1 = dev->new_buffer(64u, nullptr, err);
        CHECK(idx_buf_g1 != nullptr, err.c_str());
        const uint16_t idx3[3] = {0u, 1u, 2u};
        std::memcpy(idx_buf_g1->contents(), idx3, sizeof(idx3));

        const uint64_t res_before = dev->telemetry().msaa_resolve_passes;
        auto cb34a = queue->new_command_buffer();
        {
            NmRenderPassDescriptor rp34{};
            /* Start like AppleMetalGLRenderer: MTLStoreActionUnknown -> deferred resolve + store actions! */
            rp34.colors.push_back({msaa_col, true, {0.1f, 0.2f, 0.3f, 1.0f}, true});
            rp34.point_coord_y_flip = true;
            auto enc = cb34a->new_render_encoder(rp34);
            enc->set_pipeline(tex_pso);
            enc->set_vertex_buffer(vb0, 0u, 0u);
            enc->set_vertex_buffer(vb1, 0u, 1u);
            enc->set_fragment_texture(tex_zero_copy, 0u);
            enc->set_fragment_sampler(smp, 0u);
            enc->set_provoking_vertex_last(true);
            enc->set_viewport(0.0f, 64.0f, 64.0f, -64.0f, 0.0f, 1.0f);
            enc->set_primitive_restart_enabled(false);
            enc->draw_indexed_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 3u, NM_MALI_CSF_INDEX_UINT16, idx_buf_g1, 0u);
            enc->set_viewport_transform_enabled(false);
            enc->set_primitive_restart_enabled(true);
            enc->draw_indexed_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 3u, NM_MALI_CSF_INDEX_UINT16, idx_buf_g1, 0u);
            /* Deferred store-action & MSAA resolve texture mutation BEFORE end_encoding()! */
            enc->set_color_resolve_texture(0u, res_col, 0u, 0u);
            enc->set_color_store_action(0u, false, true);
            enc->set_depth_store_action(false);
            enc->set_stencil_store_action(false);
            enc->end_encoding();
        }
        CHECK(cb34a->commit_and_wait(err), err.c_str());
        CHECK(dev->telemetry().msaa_resolve_passes == res_before + 1u,
              "G1 deferred set_color_resolve_texture + set_color_store_action did not emit MSAA resolve!");
        const std::string &dec34a = be->last_decoded();
        CHECK(dec34a.find("Point sprite coord origin max Y: true") != std::string::npos,
              "G1 point_coord_y_flip=true missing in pandecode");
        CHECK(dec34a.find("First provoking vertex: false") != std::string::npos,
              "G1 provoking_vertex_last=true missing in pandecode");
        CHECK(dec34a.find("Primitive restart: false") != std::string::npos &&
              dec34a.find("Primitive restart: true") != std::string::npos,
              "G1 primitive_restart toggle missing in pandecode");

        /* 34b. Non-blocking is_complete() on NmMaliBuffer & NmMaliTexture while CB is in-flight */
        auto unrelated_buf = dev->new_buffer(64u, nullptr, err);
        CHECK(unrelated_buf != nullptr && unrelated_buf->is_complete(),
              "G1 idle buffer is_complete() must be true");
        CHECK(buf_in->is_complete() && rt_srgb->is_complete(),
              "G1 idle resources is_complete() must be true");

        std::promise<void> entered_submit;
        std::promise<void> release_submit;
        auto release_fut = release_submit.get_future().share();
        be->set_submit_hook([&]() {
            entered_submit.set_value();
            release_fut.wait();
        });
        auto cb34b = queue->new_command_buffer();
        {
            auto cenc = cb34b->new_compute_encoder();
            cenc->set_pipeline(cs_pso);
            cenc->set_buffer(buf_in, 0u, 0u);
            cenc->set_buffer(buf_out, 0u, 1u);
            cenc->use_resource_texture(rt_srgb, true, false);
            cenc->dispatch_threadgroups(1u, 1u, 1u);
            cenc->end_encoding();
        }
        cb34b->commit();
        entered_submit.get_future().wait();
        const bool in_flight_buf_complete = buf_in->is_complete();
        const bool in_flight_tex_complete = rt_srgb->is_complete();
        const bool in_flight_unrelated_complete = unrelated_buf->is_complete();
        release_submit.set_value();
        be->set_submit_hook(nullptr);
        cb34b->wait_until_completed();
        CHECK(!in_flight_buf_complete, "G1 in-flight buffer is_complete() MUST return false (non-blocking)!");
        CHECK(!in_flight_tex_complete, "G1 in-flight texture is_complete() MUST return false (non-blocking)!");
        CHECK(in_flight_unrelated_complete, "G1 unrelated buffer is_complete() MUST return true!");
        CHECK(buf_in->is_complete() && buf_out->is_complete() && rt_srgb->is_complete(),
              "G1 completed buffer/texture is_complete() MUST return true!");

        /* 34c. Cross-format D32S8 <-> R8Uint StencilOnly blit (AppleMetalGLRenderer glBlitFramebuffer) */
        NmTextureDescriptor ds34_td{};
        ds34_td.width = 32u; ds34_td.height = 32u;
        ds34_td.format = NM_MALI_CSF_FMT_DEPTH32_FLOAT_STENCIL8;
        ds34_td.render_target = true;
        ds34_td.storage_mode = NmStorageMode::Shared;
        ds34_td.allow_afbc = false;
        auto ds34_tex = dev->new_texture(ds34_td, err);
        CHECK(ds34_tex != nullptr, err.c_str());

        NmTextureDescriptor r8u_td{};
        r8u_td.width = 32u; r8u_td.height = 32u;
        r8u_td.format = NM_MALI_CSF_FMT_R8_UINT;
        r8u_td.shader_read = true;
        r8u_td.shader_write = true;
        r8u_td.storage_mode = NmStorageMode::Shared;
        r8u_td.allow_afbc = false;
        auto r8u_tex = dev->new_texture(r8u_td, err);
        CHECK(r8u_tex != nullptr, err.c_str());

        auto cb34c = queue->new_command_buffer();
        {
            auto benc = cb34c->new_blit_encoder();
            CHECK(benc->copy_from_texture_to_texture(ds34_tex, 0u, 0u, r8u_tex, 0u, 0u, 32u, 32u,
                                                     NmBlitAspect::StencilOnly),
                  "G1 D32S8 -> R8Uint StencilOnly blit failed!");
            CHECK(benc->copy_from_texture_to_texture(r8u_tex, 0u, 0u, ds34_tex, 0u, 0u, 32u, 32u,
                                                     NmBlitAspect::StencilOnly),
                  "G1 R8Uint -> D32S8 StencilOnly blit failed!");
            CHECK(!benc->copy_from_texture_to_texture(ds34_tex, 0u, 0u, rt_srgb, 0u, 0u, 32u, 32u,
                                                      NmBlitAspect::StencilOnly),
                  "G1 D32S8 -> RGBA8 StencilOnly blit must be rejected!");
            benc->end_encoding();
        }
        CHECK(cb34c->commit_and_wait(err), err.c_str());
        CHECK(ds34_tex->is_complete() && r8u_tex->is_complete(), "G1 completed stencil blit textures must report is_complete()");
    }
    std::printf("[PASS] 34/35 runtime_g1_gles_hooks_is_complete_deferred_store_and_stencil_blit: negative vp_height + deferred MSAA resolve/store + non-blocking is_complete() + D32S8<->R8Uint stencil blit verified\n");

    /* 35. Wave-2 R3 (#82 metal.cube.read): texturecube::read (nir_texop_txf -> TEX_FETCH.2d.array_enable)
     *     MUST override view_dim to 2D_ARRAY (Dimension: 2D, Array size: 6, 6 Plane descriptors) so
     *     faces 1..5 are NOT clipped by cfg.array_size=1, while normal cube sampling stays Dimension: Cube! */
    {
        using namespace nm::air;
        ModBuilder mb;
        const uint32_t tv = mb.t_void();
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t tf32 = mb.t_float();
        const uint32_t tv2i = mb.t_vec(ti32, 2);
        const uint32_t tv3i = mb.t_vec(ti32, 3);
        const uint32_t tv4f = mb.t_vec(tf32, 4);
        const uint32_t t_cube = mb.t_ptr(mb.t_opaque("struct._texture_cube_t"), 1);
        const uint32_t t_pout = mb.t_ptr(tv4f, 1);
        const uint32_t fidx = mb.add_func("rt_r3_k_cube_read", mb.t_fn(tv, {t_cube, t_pout, tv3i}), false);
        const uint32_t rd_cube = mb.add_func("air.read_texture_cube.v4f32", mb.t_fn(tv4f, {t_cube, tv2i, ti32, ti32}), true);
        const uint32_t c0 = mb.add_const_int(ti32, 0);
        const uint32_t c1 = mb.add_const_int(ti32, 1);
        const uint32_t c2 = mb.add_const_int(ti32, 2);
        const uint32_t c64 = mb.add_const_int(ti32, 64);
        const uint32_t u_v2 = mb.add_const_undef(tv2i);

        mb.begin_func_body(fidx, 1);
        const auto &fargs = mb.mod.functions[fidx].arg_value_ids;
        auto ext_c = [&](uint32_t idx) {
            AirInst e{}; e.kind = InstKind::ExtractElement; e.type_id = ti32; e.operands = {fargs[2], idx};
            return mb.emit(fidx, 0, e);
        };
        const uint32_t gx = ext_c(c0), gy = ext_c(c1), gz = ext_c(c2);
        AirInst i0{}; i0.kind = InstKind::InsertElement; i0.type_id = tv2i; i0.operands = {u_v2, gx, c0};
        const uint32_t xy0 = mb.emit(fidx, 0, i0);
        AirInst i1{}; i1.kind = InstKind::InsertElement; i1.type_id = tv2i; i1.operands = {xy0, gy, c1};
        const uint32_t xy = mb.emit(fidx, 0, i1);
        AirInst rd{}; rd.kind = InstKind::Call; rd.type_id = tv4f;
        rd.callee_val_id = mb.mod.functions[rd_cube].value_id;
        rd.operands = {fargs[0], xy, gz, c0};
        const uint32_t px = mb.emit(fidx, 0, rd);
        AirInst m{}; m.kind = InstKind::BinOp; m.opcode = 2; m.type_id = ti32; m.operands = {gz, c64};
        const uint32_t base = mb.emit(fidx, 0, m);
        AirInst idx{}; idx.kind = InstKind::BinOp; idx.opcode = 0; idx.type_id = ti32; idx.operands = {base, gx};
        const uint32_t flat = mb.emit(fidx, 0, idx);
        AirInst gep{}; gep.kind = InstKind::Gep; gep.type_id = t_pout; gep.aux_type_id = tv4f; gep.operands = {fargs[1], flat};
        const uint32_t pout = mb.emit(fidx, 0, gep);
        AirInst st{}; st.kind = InstKind::Store; st.type_id = tv; st.alignment = 16; st.operands = {pout, px};
        mb.emit(fidx, 0, st, false);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
        mb.emit(fidx, 0, ret, false);

        AirEntryPointMeta ep;
        ep.stage = AirStage::Compute;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = "rt_r3_k_cube_read";
        ep.reqd_workgroup_size[0] = 8u; ep.reqd_workgroup_size[1] = 8u; ep.reqd_workgroup_size[2] = 1u;
        AirArgMeta a0{}; a0.arg_index = 0u; a0.kind = AirArgKind::Texture; a0.location_index = 0u; a0.has_location_index = true;
        a0.tex_dim = 4u; a0.tex_array = false; a0.access = NM_AIR_ACCESS_READ;
        ep.inputs = {a0, make_buf_arg(1, 0, 1, NM_AIR_ACCESS_WRITE, 0, 16),
                     make_sys_arg(2, AirArgKind::ThreadPosInGrid)};

        auto cube_lib = dev->new_library_with_prebuilt({{std::move(mb.mod), std::move(ep)}});
        auto cube_fn = cube_lib->new_function("rt_r3_k_cube_read", err);
        CHECK(cube_fn != nullptr, err.c_str());
        auto cube_pso = dev->new_compute_pipeline(cube_fn, NmMaliCompileOptions{}, err);
        CHECK(cube_pso != nullptr && cube_pso->cs != nullptr, err.c_str());
        CHECK((cube_pso->cs->cube_txf_tex_mask[0] & 1ULL) != 0ULL,
              "R3 rt_r3_k_cube_read reflection missing cube_txf_tex_mask bit 0!");

        NmTextureDescriptor cube_td{};
        cube_td.width = 8u; cube_td.height = 8u;
        cube_td.format = NM_MALI_CSF_FMT_RGBA8_UNORM;
        cube_td.tex_dim = NM_MALI_CSF_TEX_CUBE;
        cube_td.mipmap_levels = 1u;
        cube_td.array_length = 6u;
        cube_td.shader_read = true;
        cube_td.storage_mode = NmStorageMode::Shared;
        cube_td.allow_afbc = false;
        auto cube_tex = dev->new_texture(cube_td, err);
        CHECK(cube_tex != nullptr, err.c_str());
        uint8_t face_px[8u * 8u * 4u];
        for (uint32_t f = 0u; f < 6u; ++f) {
            std::memset(face_px, static_cast<int>(f * 40u + 1u), sizeof(face_px));
            CHECK(cube_tex->replace_region_ex(0u, 0u, 0u, 8u, 8u, 1u, 0u, f, face_px, 32u, sizeof(face_px)),
                  "R3 cube face replace_region_ex failed");
        }
        auto cube_out = dev->new_buffer(6u * 8u * 8u * 16u, nullptr, err);
        CHECK(cube_out != nullptr, err.c_str());

        auto cb35 = queue->new_command_buffer();
        {
            auto cenc = cb35->new_compute_encoder();
            cenc->set_pipeline(cube_pso);
            cenc->set_texture(cube_tex, 0u);
            cenc->set_buffer(cube_out, 0u, 0u);
            cenc->dispatch_threadgroups(1u, 1u, 6u);
            cenc->end_encoding();
        }
        CHECK(cb35->commit_and_wait(err), err.c_str());
        const std::string &dec35 = be->last_decoded();
        CHECK(dec35.find("Dimension: 2D") != std::string::npos &&
              dec35.find("Array size: 6") != std::string::npos &&
              dec35.find("Plane 5:") != std::string::npos &&
              dec35.find("Normalized Coordinates: false") != std::string::npos,
              "R3 cube.read descriptor MUST decode as Dimension: 2D, Array size: 6, Plane 0..5 + Slot255 dummy sampler!");
    }
    std::printf("[PASS] 35/36 runtime_r3_cube_txf_2d_array_override: texturecube::read -> Dimension: 2D, Array size: 6, Plane 0..5 + Slot255 dummy sampler verified\n");

    /* 36. Wave-3 G-A (opengl_mode_enabled depth bounds), G-B (y_invert + color_resolve y_invert in-place compute
     *     Y-flip batch emission + sample_count==1/mip_h>1/u8 guards), and G-D (NM_MALI_CSF_FMT_A1BGR5_UNORM) */
    {
        /* 36a. G-D: A1BGR5_UNORM Shared + Private (must stay linear, non-AFBC) + sample in render pass */
        NmTextureDescriptor a1_td{};
        a1_td.width = 4u; a1_td.height = 4u;
        a1_td.format = NM_MALI_CSF_FMT_A1BGR5_UNORM;
        a1_td.shader_read = true;
        a1_td.storage_mode = NmStorageMode::Shared;
        a1_td.allow_afbc = false;
        auto a1_tex = dev->new_texture(a1_td, err);
        CHECK(a1_tex != nullptr && !a1_tex->is_afbc(), err.c_str());

        NmTextureDescriptor a1_priv_td = a1_td;
        a1_priv_td.storage_mode = NmStorageMode::Private;
        a1_priv_td.allow_afbc = true;
        auto a1_priv = dev->new_texture(a1_priv_td, err);
        CHECK(a1_priv != nullptr && !a1_priv->is_afbc(), "G-D Private A1BGR5_UNORM must stay linear (non-AFBC)");

        uint16_t a1_px[16];
        for (uint16_t &v : a1_px) v = static_cast<uint16_t>((25u << 11) | (12u << 6) | (6u << 1) | 1u);
        CHECK(a1_tex->replace_region(0u, 0u, 4u, 4u, a1_px, 8u), "G-D A1BGR5_UNORM replace_region failed");

        /* 36b. G-A + G-D: opengl_mode_enabled=true -> Min Depth 0.0 / Max Depth 1.0 + A1 BGR5 UNORM ABGR */
        NmTextureDescriptor y_rt_td{};
        y_rt_td.width = 64u; y_rt_td.height = 64u;
        y_rt_td.format = NM_MALI_CSF_FMT_BGRA8_UNORM;
        y_rt_td.render_target = true;
        y_rt_td.shader_read = true;
        y_rt_td.storage_mode = NmStorageMode::Shared;
        y_rt_td.allow_afbc = false;
        auto y_rt = dev->new_texture(y_rt_td, err);
        CHECK(y_rt != nullptr && !y_rt->is_afbc(), err.c_str());

        auto cb36a = queue->new_command_buffer();
        {
            NmRenderPassDescriptor rp36{};
            rp36.colors.push_back({y_rt, true, {0.0f, 0.0f, 0.0f, 1.0f}, true});
            rp36.opengl_mode_enabled = true;
            auto enc = cb36a->new_render_encoder(rp36);
            enc->set_pipeline(tex_pso);
            enc->set_vertex_buffer(vb0, 0u, 0u);
            enc->set_vertex_buffer(vb1, 0u, 1u);
            enc->set_fragment_texture(a1_tex, 0u);
            enc->set_fragment_sampler(smp, 0u);
            enc->set_viewport(0.0f, 64.0f, 64.0f, -64.0f, 0.5f, 1.0f);
            enc->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 3u);
            enc->end_encoding();
        }
        CHECK(cb36a->commit_and_wait(err), err.c_str());
        const std::string &dec36a = be->last_decoded();
        CHECK(dec36a.find("Min Depth: 0.000000") != std::string::npos &&
              dec36a.find("Max Depth: 1.000000") != std::string::npos &&
              dec36a.find("Format (v7): A1 BGR5 UNORM RGBA") != std::string::npos,
              "Wave-3/W4 G-A/G-D: expected Min Depth 0.0 / Max Depth 1.0 and Format (v7): A1 BGR5 UNORM RGBA");

        /* Control: opengl_mode_enabled=false keeps Metal Min Depth 0.500000 */
        auto cb36a_mtl = queue->new_command_buffer();
        {
            NmRenderPassDescriptor rp36{};
            rp36.colors.push_back({y_rt, true, {0.0f, 0.0f, 0.0f, 1.0f}, true});
            rp36.opengl_mode_enabled = false;
            auto enc = cb36a_mtl->new_render_encoder(rp36);
            enc->set_pipeline(tex_pso);
            enc->set_vertex_buffer(vb0, 0u, 0u);
            enc->set_vertex_buffer(vb1, 0u, 1u);
            enc->set_fragment_texture(a1_tex, 0u);
            enc->set_fragment_sampler(smp, 0u);
            enc->set_viewport(0.0f, 64.0f, 64.0f, -64.0f, 0.5f, 1.0f);
            enc->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 3u);
            enc->end_encoding();
        }
        CHECK(cb36a_mtl->commit_and_wait(err), err.c_str());
        CHECK(be->last_decoded().find("Min Depth: 0.500000") != std::string::npos,
              "Wave-3 G-A control: Metal opengl_mode_enabled=false must preserve Min Depth: 0.500000");

        /* 36c-1. G-B: y_invert=true + load_existing=false + store_enable=true -> 1 batch, 0 pre-flip + 1 RP + 1 post-flip */
        {
            const auto t0 = dev->telemetry();
            auto cb = queue->new_command_buffer();
            NmRenderPassDescriptor rp{};
            NmRenderPassColorDesc cd{};
            cd.texture = y_rt;
            cd.clear_enable = true;
            cd.store_enable = true;
            cd.load_existing = false;
            cd.y_invert = true;
            rp.colors.push_back(cd);
            auto enc = cb->new_render_encoder(rp);
            enc->set_pipeline(tex_pso);
            enc->set_vertex_buffer(vb0, 0u, 0u);
            enc->set_vertex_buffer(vb1, 0u, 1u);
            enc->set_fragment_texture(a1_tex, 0u);
            enc->set_fragment_sampler(smp, 0u);
            enc->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 3u);
            enc->end_encoding();
            CHECK(cb->commit_and_wait(err), err.c_str());
            const auto t1 = dev->telemetry();
            CHECK(t1.submits_hw_batch == t0.submits_hw_batch + 1u, "G-B Clear+y_invert must stay in 1 CSF batch");
            CHECK(t1.submits_blit == t0.submits_blit + 1u, "G-B Clear+y_invert must emit exactly 1 post-pass Y-flip");
            const std::string &dec = be->last_decoded();
            const size_t pos_frag = dec.find("RUN_FRAGMENT");
            const size_t pos_comp = dec.find("RUN_COMPUTE");
            const size_t pos_flush = dec.find("FLUSH_CACHE2");
            CHECK(pos_frag != std::string::npos && pos_comp != std::string::npos &&
                  pos_flush != std::string::npos && pos_frag < pos_flush && pos_flush < pos_comp,
                  "G-B Clear+y_invert must emit RUN_FRAGMENT -> FLUSH_CACHE2 -> RUN_COMPUTE");
        }

        /* 36c-2. G-B: y_invert=true + load_existing=true + store_enable=true -> 1 batch, 1 pre-flip + 1 RP + 1 post-flip */
        {
            const auto t0 = dev->telemetry();
            auto cb = queue->new_command_buffer();
            NmRenderPassDescriptor rp{};
            NmRenderPassColorDesc cd{};
            cd.texture = y_rt;
            cd.clear_enable = false;
            cd.load_existing = true;
            cd.store_enable = true;
            cd.y_invert = true;
            rp.colors.push_back(cd);
            auto enc = cb->new_render_encoder(rp);
            enc->set_pipeline(tex_pso);
            enc->set_vertex_buffer(vb0, 0u, 0u);
            enc->set_vertex_buffer(vb1, 0u, 1u);
            enc->set_fragment_texture(a1_tex, 0u);
            enc->set_fragment_sampler(smp, 0u);
            enc->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 3u);
            enc->end_encoding();
            CHECK(cb->commit_and_wait(err), err.c_str());
            const auto t1 = dev->telemetry();
            CHECK(t1.submits_hw_batch == t0.submits_hw_batch + 1u, "G-B Load+y_invert must stay in 1 CSF batch");
            CHECK(t1.submits_blit == t0.submits_blit + 2u, "G-B Load+y_invert must emit 1 pre-pass + 1 post-pass Y-flip");
            const std::string &dec = be->last_decoded();
            const size_t pos_c1 = dec.find("RUN_COMPUTE");
            const size_t pos_frag = dec.find("RUN_FRAGMENT");
            const size_t pos_c2 = (pos_frag != std::string::npos) ? dec.find("RUN_COMPUTE", pos_frag) : std::string::npos;
            CHECK(pos_c1 != std::string::npos && pos_frag != std::string::npos && pos_c2 != std::string::npos &&
                  pos_c1 < pos_frag && pos_frag < pos_c2,
                  "G-B Load+y_invert must emit RUN_COMPUTE (pre) -> RUN_FRAGMENT -> RUN_COMPUTE (post)");
        }

        /* 36c-3. G-B: MSAA 4x memoryless color + set_color_resolve_texture(..., y_invert=true) -> 1 post-flip on resolve only;
         *        also verify 4x MSAA non-memoryless color with y_invert=true is NEVER linear-row-flipped (sample_count!=1 guard) */
        {
            NmTextureDescriptor ms_td{};
            ms_td.width = 64u; ms_td.height = 64u;
            ms_td.format = NM_MALI_CSF_FMT_BGRA8_UNORM;
            ms_td.render_target = true;
            ms_td.sample_count = 4u;
            ms_td.storage_mode = NmStorageMode::Memoryless;
            ms_td.allow_afbc = false;
            auto ms_memless = dev->new_texture(ms_td, err);
            CHECK(ms_memless != nullptr, err.c_str());

            const auto t0 = dev->telemetry();
            auto cb = queue->new_command_buffer();
            NmRenderPassDescriptor rp{};
            rp.colors.push_back({ms_memless, true, {0.0f, 0.0f, 0.0f, 1.0f}, true});
            auto enc = cb->new_render_encoder(rp);
            enc->set_pipeline(tex_pso);
            enc->set_vertex_buffer(vb0, 0u, 0u);
            enc->set_vertex_buffer(vb1, 0u, 1u);
            enc->set_fragment_texture(a1_tex, 0u);
            enc->set_fragment_sampler(smp, 0u);
            enc->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 3u);
            enc->set_color_resolve_texture(0u, y_rt, 0u, 0u, true /* y_invert */);
            enc->set_color_store_action(0u, false, true);
            enc->end_encoding();
            CHECK(cb->commit_and_wait(err), err.c_str());
            const auto t1 = dev->telemetry();
            CHECK(t1.submits_hw_batch == t0.submits_hw_batch + 1u &&
                  t1.submits_blit == t0.submits_blit + 1u,
                  "G-B MSAA resolve y_invert=true must emit exactly 1 post-pass Y-flip in same batch");

            /* Parallel render encoder 5-arg set_color_resolve_texture(..., y_invert=true) */
            const auto tp0 = dev->telemetry();
            auto cbp = queue->new_command_buffer();
            auto penc = cbp->new_parallel_render_encoder(rp);
            {
                auto sub = penc->new_render_encoder();
                sub->set_pipeline(tex_pso);
                sub->set_vertex_buffer(vb0, 0u, 0u);
                sub->set_vertex_buffer(vb1, 0u, 1u);
                sub->set_fragment_texture(a1_tex, 0u);
                sub->set_fragment_sampler(smp, 0u);
                sub->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 3u);
                sub->end_encoding();
            }
            penc->set_color_resolve_texture(0u, y_rt, 0u, 0u, true);
            penc->set_color_store_action(0u, false, true);
            penc->end_encoding();
            CHECK(cbp->commit_and_wait(err), err.c_str());
            const auto tp1 = dev->telemetry();
            CHECK(tp1.submits_blit == tp0.submits_blit + 1u,
                  "G-B ParallelRenderEncoder set_color_resolve_texture(..., y_invert=true) must emit 1 post-pass Y-flip");

            /* Non-memoryless 4x MSAA with y_invert=true, no resolve -> 0 compute flips (sample_count == 4 guard) */
            NmTextureDescriptor ms_sh_td = ms_td;
            ms_sh_td.storage_mode = NmStorageMode::Shared;
            auto ms_shared = dev->new_texture(ms_sh_td, err);
            CHECK(ms_shared != nullptr && ms_shared->sample_count() == 4u, err.c_str());
            const auto ts0 = dev->telemetry();
            auto cbs = queue->new_command_buffer();
            NmRenderPassDescriptor rps{};
            NmRenderPassColorDesc cds{};
            cds.texture = ms_shared;
            cds.clear_enable = true;
            cds.store_enable = true;
            cds.y_invert = true;
            rps.colors.push_back(cds);
            auto encs = cbs->new_render_encoder(rps);
            encs->set_pipeline(tex_pso);
            encs->set_vertex_buffer(vb0, 0u, 0u);
            encs->set_vertex_buffer(vb1, 0u, 1u);
            encs->set_fragment_texture(a1_tex, 0u);
            encs->set_fragment_sampler(smp, 0u);
            encs->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 3u);
            encs->end_encoding();
            CHECK(cbs->commit_and_wait(err), err.c_str());
            CHECK(dev->telemetry().submits_blit == ts0.submits_blit,
                  "G-B 4x MSAA attachment must never be linear-row Y-flipped");
        }

        /* 36c-4. G-B: odd row_bytes (5x4 R8_UNORM -> u8 fallback) and height==1 skip (5x1 -> 0 flips) */
        {
            NmTextureDescriptor r8_5x4_td{};
            r8_5x4_td.width = 5u; r8_5x4_td.height = 4u;
            r8_5x4_td.format = NM_MALI_CSF_FMT_R8_UNORM;
            r8_5x4_td.render_target = true;
            r8_5x4_td.storage_mode = NmStorageMode::Shared;
            r8_5x4_td.allow_afbc = false;
            auto r8_5x4 = dev->new_texture(r8_5x4_td, err);
            CHECK(r8_5x4 != nullptr, err.c_str());

            const auto tu0 = dev->telemetry();
            auto cbu = queue->new_command_buffer();
            NmRenderPassDescriptor rpu{};
            NmRenderPassColorDesc cdu{};
            cdu.texture = r8_5x4;
            cdu.clear_enable = true;
            cdu.store_enable = true;
            cdu.y_invert = true;
            rpu.colors.push_back(cdu);
            auto encu = cbu->new_render_encoder(rpu);
            encu->end_encoding();
            CHECK(cbu->commit_and_wait(err), err.c_str());
            CHECK(dev->telemetry().submits_blit == tu0.submits_blit + 1u,
                  "G-B 5x4 R8_UNORM y_invert must dispatch u8 fallback Y-flip");

            NmTextureDescriptor r8_5x1_td = r8_5x4_td;
            r8_5x1_td.height = 1u;
            auto r8_5x1 = dev->new_texture(r8_5x1_td, err);
            CHECK(r8_5x1 != nullptr, err.c_str());
            const auto th0 = dev->telemetry();
            auto cbh = queue->new_command_buffer();
            NmRenderPassDescriptor rph{};
            NmRenderPassColorDesc cdh{};
            cdh.texture = r8_5x1;
            cdh.clear_enable = true;
            cdh.store_enable = true;
            cdh.y_invert = true;
            rph.colors.push_back(cdh);
            auto ench = cbh->new_render_encoder(rph);
            ench->end_encoding();
            CHECK(cbh->commit_and_wait(err), err.c_str());
            CHECK(dev->telemetry().submits_blit == th0.submits_blit,
                  "G-B height==1 surface must skip Y-flip (never dispatch gy==0)");
        }
    }
    std::printf("[PASS] 36/37 runtime_wave3_gles_depth_yflip_and_a1bgr5: G-A depth bounds + G-B pre/post/MSAA-resolve/u8/h==1 Y-flip + W4-2 A1BGR5_UNORM RGBA verified\n");

    /* 37. Wave-4 W4-1 (es2/3.screen.msaa): 4x MSAA RGBA8_UNORM memoryless resolving into 1x BGRA8_UNORM
     *     with y_invert=true -> RGB_RENDER_TARGET must carry (BGRA) writeback swizzle + Average MSAA,
     *     and post-pass Y-flip compute targets the BGRA8 resolve texture in the same CSF batch! */
    {
        NmTextureDescriptor ms_rgba_td{};
        ms_rgba_td.width = 64u; ms_rgba_td.height = 64u;
        ms_rgba_td.format = NM_MALI_CSF_FMT_RGBA8_UNORM;
        ms_rgba_td.render_target = true;
        ms_rgba_td.sample_count = 4u;
        ms_rgba_td.storage_mode = NmStorageMode::Memoryless;
        ms_rgba_td.allow_afbc = false;
        auto ms_rgba = dev->new_texture(ms_rgba_td, err);
        CHECK(ms_rgba != nullptr, err.c_str());

        NmTextureDescriptor res_bgra_td{};
        res_bgra_td.width = 64u; res_bgra_td.height = 64u;
        res_bgra_td.format = NM_MALI_CSF_FMT_BGRA8_UNORM;
        res_bgra_td.render_target = true;
        res_bgra_td.shader_read = true;
        res_bgra_td.storage_mode = NmStorageMode::Shared;
        res_bgra_td.allow_afbc = false;
        auto res_bgra = dev->new_texture(res_bgra_td, err);
        CHECK(res_bgra != nullptr && !res_bgra->is_afbc(), err.c_str());

        const auto t0 = dev->telemetry();
        auto cb37 = queue->new_command_buffer();
        {
            NmRenderPassDescriptor rp37{};
            rp37.colors.push_back({ms_rgba, true, {0.0f, 0.0f, 0.0f, 1.0f}, true});
            rp37.opengl_mode_enabled = true;
            auto enc = cb37->new_render_encoder(rp37);
            enc->set_pipeline(tex_pso);
            enc->set_vertex_buffer(vb0, 0u, 0u);
            enc->set_vertex_buffer(vb1, 0u, 1u);
            enc->set_fragment_texture(tex_zero_copy, 0u);
            enc->set_fragment_sampler(smp, 0u);
            enc->set_viewport(0.0f, 64.0f, 64.0f, -64.0f, 0.5f, 1.0f);
            enc->draw_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 0u, 3u);
            enc->set_color_resolve_texture(0u, res_bgra, 0u, 0u, true /* y_invert */);
            enc->set_color_store_action(0u, false, true);
            enc->end_encoding();
        }
        CHECK(cb37->commit_and_wait(err), err.c_str());
        const auto t1 = dev->telemetry();
        CHECK(t1.submits_hw_batch == t0.submits_hw_batch + 1u &&
              t1.submits_blit == t0.submits_blit + 1u &&
              t1.msaa_resolve_passes == t0.msaa_resolve_passes + 1u,
              "W4-1 MSAA RGBA8->BGRA8 resolve + y_invert must run in 1 CSF batch with 1 post-pass Y-flip");
        const std::string &dec37 = be->last_decoded();
        const size_t pos_frag = dec37.find("RUN_FRAGMENT");
        const size_t pos_flush = (pos_frag != std::string::npos) ? dec37.find("FLUSH_CACHE2", pos_frag) : std::string::npos;
        const size_t pos_comp = (pos_flush != std::string::npos) ? dec37.find("RUN_COMPUTE", pos_flush) : std::string::npos;
        CHECK(pos_frag != std::string::npos && pos_flush != std::string::npos && pos_comp != std::string::npos,
              "W4-1 must emit RUN_FRAGMENT -> FLUSH_CACHE2 -> RUN_COMPUTE in 1 batch");
        CHECK(dec37.find("Writeback MSAA: Average") != std::string::npos &&
              dec37.find("(BGRA)") != std::string::npos,
              "W4-1 4x RGBA8 -> 1x BGRA8 resolve must emit (BGRA) writeback swizzle + Average MSAA");
        char va_hex[32];
        std::snprintf(va_hex, sizeof(va_hex), "0x%llx", static_cast<unsigned long long>(res_bgra->primary_gpu_va()));
        CHECK(dec37.find(va_hex, pos_comp) != std::string::npos,
              "W4-1 post-pass Y-flip compute buffer(0) must target res_bgra->primary_gpu_va()");
    }
    std::printf("[PASS] 37/37 runtime_wave4_msaa_rgba8_to_bgra8_resolve_and_yinvert: 4x RGBA8 -> 1x BGRA8 (BGRA) + Average + post-pass Y-flip verified\n");
    return true;
}

} // namespace

int main(int argc, char **argv) {
    gDumpDir = (argc >= 2 && argv[1][0]) ? std::filesystem::path(argv[1]) : std::filesystem::path("/tmp/nm-p3-rt-pandecode");
    std::string cache_dir = (argc >= 3 && argv[2][0]) ? std::string(argv[2]) : std::string("/tmp/nm-p3-rt-cache");
    std::filesystem::create_directories(gDumpDir);
    std::filesystem::create_directories(cache_dir);

    std::printf("=== Stage-10 Phase 3+4+4b+5+6+M1-M5+G1+R3+W3+W4: Pure C++20 Metal 3 Runtime + libpandecode-arch-v13 Suite ===\n");
    if (!run_full_runtime_suite(cache_dir)) {
        std::fprintf(stderr, "\nPHASE 3+4+4b+5+6+M1-M5+G1+R3+W3+W4 RUNTIME SUITE FAILED!\n");
        return 1;
    }
    std::printf("\nALL 37/37 PHASE 3+4+4b+5+6+M1-M5+G1+R3+W3+W4 METAL 3 RUNTIME + LIBPANDECODE-ARCH-V13 TESTS PASSED!\n");
    return 0;
}

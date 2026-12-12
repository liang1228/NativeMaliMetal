// SPDX-License-Identifier: MIT
// Stage-10 NativeMaliMetal Phase 6 (P6-4): Standalone 3D Metal + Bi-Planar YUV Benchmark
// Dual-target:
//   - Host (-DNM_BENCH3D_HOST_PANDECODE=1): Full libpandecode-arch-v13 verification + -O2 CPU/memory metrics
//   - iPadOS 27 arm64e (-DNM_BENCH3D_IOS27_LIVE=1): Direct XringMaliLiveBackend EL0 hardware benchmark
//
// Exercises:
//   Pass 1: 1024x1024 Depth32F Shadow Map + Hardware MALI_DEPTH_STENCIL DepthBias + LINE_STRIP frustum
//   Pass 2: 256x256 2DArray(2x5mip) GPU generateMipmapsForTexture: (Valhall 2x2 box-filter compute chain)
//   Pass 3: 1280x720 4x MSAA Memoryless Color+Z -> Hardware MALI_MSAA_AVERAGE Resolve + ASTC 4x4 + Cube + 3D RGB9E5 + Indirect Draw
//   Pass 4: Real 24A446 QuartzCore_default.metallib 'rgb_to_420f' 3200x2136 BGRA8 -> '420f' NV12 Y+CbCr writeback
#include "nm_mali_runtime.hpp"
#include "nm_mali_test_shaders.hpp"

#if defined(NM_BENCH3D_IOS27_LIVE)
#include "nm_mali_xring_backend.hpp"
#endif

#if defined(NM_BENCH3D_HOST_PANDECODE)
#include "util/rb_tree.h"
#include "util/simple_mtx.h"
#include "util/u_dynarray.h"

extern "C" {
#include "panfrost/lib/wrap.h"
void pandecode_interpret_cs_v13(struct pandecode_context *ctx, uint64_t queue,
                                uint32_t size, uint64_t gpu_id, uint32_t *regs);
}

struct pandecode_context {
    int id;
    FILE *dump_stream;
};
#endif

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <sys/mman.h>
#include <vector>

using namespace nm::mali;
using namespace nm::mali::rt;
using namespace nm::mali::test_shaders;

namespace {

double elapsed_ms(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

double elapsed_us(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
    return std::chrono::duration<double, std::micro>(b - a).count();
}

#if defined(NM_BENCH3D_HOST_PANDECODE)
class Bench3dHostBackend final : public INmMaliBackend {
public:
    explicit Bench3dHostBackend(std::string dump_dir) : dump_dir_(std::move(dump_dir)) {
        nm_mali_csf_hw_props_violin_g925(&hw_);
        NmGpuAllocation heap_bo{};
        (void)alloc_bo(4096u, 4096u, false, heap_bo);
        tiler_heap_ctx_va_ = heap_bo.gpu_va;
    }

    ~Bench3dHostBackend() override {
        for (auto &kv : bos_) {
            if (kv.second.cpu_ptr && !kv.second.host_imported) {
                ::munmap(kv.second.cpu_ptr, static_cast<size_t>(kv.second.size_bytes));
            }
        }
        bos_.clear();
    }

    void set_decode_enabled(bool en) { decode_enabled_ = en; }
    void reset_counters() {
        hw_submits_ = 0u;
        cs_bytes_total_ = 0u;
        arena_bytes_total_ = 0u;
        dedup_desc_hits_ = 0u;
        intra_flushes_ = 0u;
        written_aliases_last_.clear();
    }

    const NmMaliCsfHwProps &hw_props() const override { return hw_; }

    bool alloc_bo(uint64_t size, uint64_t /*align*/, bool executable, NmGpuAllocation &out) override {
        const uint64_t aligned_sz = (size + 4095ULL) & ~4095ULL;
        void *p = ::mmap(nullptr, static_cast<size_t>(aligned_sz),
                         PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) return false;
        const uint64_t h = next_handle_++;
        const uint64_t va = next_va_;
        next_va_ += ((aligned_sz + 0xFFFFULL) & ~0xFFFFULL);
        out = NmGpuAllocation{h, va, static_cast<uint8_t *>(p), aligned_sz, executable, false, false};
        bos_[h] = out;
        return true;
    }

    bool import_host_bo(void *user_ptr, uint64_t size, bool /*read_only*/, NmGpuAllocation &out) override {
        const uint64_t h = next_handle_++;
        const uint64_t va = next_va_;
        next_va_ += ((size + 0xFFFFULL) & ~0xFFFFULL);
        out = NmGpuAllocation{h, va, static_cast<uint8_t *>(user_ptr), size, false, false, true};
        bos_[h] = out;
        return true;
    }

    void free_bo(const NmGpuAllocation &bo) override {
        auto it = bos_.find(bo.handle);
        if (it == bos_.end()) return;
        if (!it->second.host_imported && it->second.cpu_ptr) {
            ::munmap(it->second.cpu_ptr, static_cast<size_t>(it->second.size_bytes));
        }
        bos_.erase(it);
    }

    bool sync_cpu_to_gpu(const NmGpuAllocation &, uint64_t, uint64_t) override { return true; }
    bool sync_gpu_to_cpu(const NmGpuAllocation &, uint64_t, uint64_t) override { return true; }
    bool scanout_write_begin(uint64_t, const uint64_t *, uint32_t) override { return true; }
    bool scanout_write_end(uint64_t, bool) override { return true; }
    bool sync_written_aliases(const uint64_t *aliases, uint32_t count) override {
        written_aliases_last_.assign(aliases, aliases + count);
        return true;
    }

    uint64_t tiler_heap_ctx_va() const override { return tiler_heap_ctx_va_; }
    uint64_t tiler_first_chunk_va() const override { return 0x70000000ULL; }
    uint32_t tiler_chunk_size() const override { return 2u * 1024u * 1024u; }

    bool submit_batch(const NmMaliGpuArena &arena, const NmMaliCsfBatchOut &batch, std::string &err) override {
        hw_submits_++;
        cs_bytes_total_ += batch.cs_bytes;
        arena_bytes_total_ += arena.used;
        dedup_desc_hits_ += batch.dedup_desc_hits;
        intra_flushes_ += batch.intra_flush_count;
        if (decode_enabled_) {
            return decode_cs(batch.cs_gpu_va, batch.cs_bytes, "batch", err);
        }
        return true;
    }

    bool submit_compute(const NmMaliGpuArena &arena, const NmMaliCsfStreamOut &cs, std::string &err) override {
        hw_submits_++;
        cs_bytes_total_ += cs.cs_bytes;
        arena_bytes_total_ += arena.used;
        if (decode_enabled_) {
            return decode_cs(cs.cs_gpu_va, cs.cs_bytes, "compute", err);
        }
        return true;
    }

    bool submit_render(const NmMaliGpuArena &arena, const NmMaliCsfRenderPassOut &rp, std::string &err) override {
        hw_submits_ += 2u;
        cs_bytes_total_ += rp.vt_cs_bytes + rp.frag_cs_bytes;
        arena_bytes_total_ += arena.used;
        if (decode_enabled_) {
            if (!decode_cs(rp.vt_cs_gpu_va, rp.vt_cs_bytes, "vt", err)) return false;
            return decode_cs(rp.frag_cs_gpu_va, rp.frag_cs_bytes, "frag", err);
        }
        return true;
    }

    uint64_t hw_submits() const { return hw_submits_; }
    uint64_t cs_bytes_total() const { return cs_bytes_total_; }
    uint64_t arena_bytes_total() const { return arena_bytes_total_; }
    uint64_t dedup_desc_hits() const { return dedup_desc_hits_; }
    uint64_t intra_flushes() const { return intra_flushes_; }
    const std::string &all_decoded() const { return all_decoded_; }
    const std::vector<uint64_t> &written_aliases_last() const { return written_aliases_last_; }

private:
    bool decode_cs(uint64_t gpu_va, uint32_t bytes, const char *tag, std::string &err) {
        std::filesystem::create_directories(dump_dir_);
        const std::string path = dump_dir_ + "/bench3d_" + std::to_string(++decode_seq_) + "_" + tag + ".pandecode.txt";
        FILE *fp = std::fopen(path.c_str(), "w+");
        if (!fp) {
            err = "Cannot open pandecode dump file: " + path;
            return false;
        }
        struct pandecode_context *ctx = pandecode_create_context(false);
        ctx->dump_stream = fp;
        for (const auto &kv : bos_) {
            const auto &b = kv.second;
            pandecode_inject_mmap(ctx, b.gpu_va, b.cpu_ptr, static_cast<size_t>(b.size_bytes), nullptr);
        }
        uint32_t regs[128] = {};
        regs[124] = 0xCAFE0124u; regs[125] = 0xCAFE0125u;
        regs[126] = 0xCAFE0126u; regs[127] = 0xCAFE0127u;
        pandecode_interpret_cs_v13(ctx, gpu_va, bytes, hw_.gpu_id, regs);
        ctx->dump_stream = nullptr;
        pandecode_destroy_context(ctx);
        std::fclose(fp);
        for (const auto &kv : bos_) {
            const auto &b = kv.second;
            (void)::mprotect(b.cpu_ptr, static_cast<size_t>(b.size_bytes), PROT_READ | PROT_WRITE);
        }
        if (regs[124] != 0xCAFE0124u || regs[125] != 0xCAFE0125u ||
            regs[126] != 0xCAFE0126u || regs[127] != 0xCAFE0127u) {
            err = "Kernel-reserved CSF registers r124..r127 clobbered in " + path;
            return false;
        }
        std::ifstream ifs(path);
        std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        const char *bad_tokens[] = {"// XXX:", "unknown memory", "buffer overrun", "ERROR:"};
        for (const char *tok : bad_tokens) {
            if (txt.find(tok) != std::string::npos) {
                err = std::string("libpandecode-arch-v13 reported error token '") + tok + "' in " + path;
                return false;
            }
        }
        all_decoded_ += txt;
        all_decoded_ += "\n";
        return true;
    }

    NmMaliCsfHwProps hw_{};
    std::string dump_dir_;
    bool decode_enabled_ = true;
    uint32_t decode_seq_ = 0u;
    uint64_t next_handle_ = 1u;
    uint64_t next_va_ = 0x20000000ULL;
    uint64_t tiler_heap_ctx_va_ = 0u;
    uint64_t hw_submits_ = 0u;
    uint64_t cs_bytes_total_ = 0u;
    uint64_t arena_bytes_total_ = 0u;
    uint64_t dedup_desc_hits_ = 0u;
    uint64_t intra_flushes_ = 0u;
    std::string all_decoded_;
    std::vector<uint64_t> written_aliases_last_;
    std::map<uint64_t, NmGpuAllocation> bos_;
};
#endif

std::vector<uint8_t> try_read_file(const std::string &path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.good()) return {};
    auto sz = ifs.tellg();
    if (sz <= 0) return {};
    std::vector<uint8_t> out(static_cast<size_t>(sz));
    ifs.seekg(0);
    if (!ifs.read(reinterpret_cast<char *>(out.data()), sz)) return {};
    return out;
}

} // namespace

int main(int argc, char **argv) {
    const std::string out_json = (argc >= 2 && argv[1][0]) ? argv[1] : "/tmp/phase6-bench3d.json";
    const std::string cache_dir = (argc >= 3 && argv[2][0]) ? argv[2] : "/tmp/nm-p6-bench3d-cache";
    const std::string dump_dir = (argc >= 4 && argv[3][0]) ? argv[3] : "/tmp/nm-p6-bench3d-pandecode";
    const int timed_frames = (argc >= 5 && std::atoi(argv[4]) > 0) ? std::atoi(argv[4]) : 20;

    std::filesystem::remove_all(cache_dir);
    std::filesystem::create_directories(cache_dir);

    std::string err;
    std::shared_ptr<INmMaliBackend> backend;
#if defined(NM_BENCH3D_HOST_PANDECODE)
    auto host_be = std::make_shared<Bench3dHostBackend>(dump_dir);
    backend = host_be;
    const char *mode_name = "host-pandecode-v13";
#elif defined(NM_BENCH3D_IOS27_LIVE)
    (void)dump_dir;
    auto live_be = std::make_shared<XringMaliLiveBackend>();
    if (!live_be->open_device(err, 0u)) {
        std::fprintf(stderr, "nm_mali_bench3d: XringMaliLiveBackend open failed: %s\n", err.c_str());
        return 2;
    }
    backend = live_be;
    const char *mode_name = "ios27-live-g925";
#else
#error "Must define NM_BENCH3D_HOST_PANDECODE or NM_BENCH3D_IOS27_LIVE"
#endif

    auto dev = std::make_shared<NmMaliDevice>(backend, cache_dir);
    auto queue = dev->new_command_queue();

    /* Build synthetic 3D scene shaders (Shadow + Textured PBR-like MSAA Scene) */
    auto s_vs = build_vs_color_triangle();
    auto s_fs = build_fs_color_passthrough();
    auto s_vst = build_vs_tex_triangle();
    auto s_fst = build_fs_tex_fp16_deriv();
    auto lib = dev->new_library_with_prebuilt({
        {std::move(s_vs.mod), std::move(s_vs.ep)},
        {std::move(s_fs.mod), std::move(s_fs.ep)},
        {std::move(s_vst.mod), std::move(s_vst.ep)},
        {std::move(s_fst.mod), std::move(s_fst.ep)},
    });
    auto fn_vs = lib->new_function("vs_color_triangle", err); fn_vs->library = lib;
    auto fn_fs = lib->new_function("fs_color_passthrough", err); fn_fs->library = lib;
    auto fn_vst = lib->new_function("vs_tex_triangle", err); fn_vst->library = lib;
    auto fn_fst = lib->new_function("fs_tex_fp16_deriv", err); fn_fst->library = lib;

    /* Pass 1 PSO: Depth-only shadow map */
    NmRenderPipelineDescriptor shadow_rpd{};
    shadow_rpd.vertex_fn = fn_vs;
    shadow_rpd.fragment_fn = fn_fs;
    shadow_rpd.color_count = 0u;
    shadow_rpd.depth_format = NM_MALI_CSF_FMT_DEPTH32_FLOAT;
    auto pso_shadow = dev->new_render_pipeline(shadow_rpd, NmMaliCompileOptions{}, err);
    if (!pso_shadow) { std::fprintf(stderr, "shadow pso fail: %s\n", err.c_str()); return 3; }

    /* Pass 3 PSO: 4x MSAA Textured scene */
    NmRenderPipelineDescriptor scene_rpd{};
    scene_rpd.vertex_fn = fn_vst;
    scene_rpd.fragment_fn = fn_fst;
    scene_rpd.color_count = 1u;
    scene_rpd.color_formats[0] = NM_MALI_CSF_FMT_BGRA8_SRGB;
    scene_rpd.depth_format = NM_MALI_CSF_FMT_DEPTH32_FLOAT;
    auto pso_scene = dev->new_render_pipeline(scene_rpd, NmMaliCompileOptions{}, err);
    if (!pso_scene) { std::fprintf(stderr, "scene pso fail: %s\n", err.c_str()); return 3; }

    /* Pass 4 PSO: Real 24A446 QuartzCore_default.metallib 'rgb_to_420f' */
    std::shared_ptr<NmMaliComputePipeline> pso_420f;
    bool has_real_rgb_to_420f = false;
    const char *qc_candidates[] = {
        "<build-out-dir>",
        "/System/Library/Frameworks/QuartzCore.framework/default.metallib",
    };
    for (const char *cand : qc_candidates) {
        auto qc_bytes = try_read_file(cand);
        if (!qc_bytes.empty()) {
            auto qc_lib = dev->new_library_with_air_bytes(qc_bytes.data(), qc_bytes.size(), err);
            auto fn_420f = qc_lib ? qc_lib->new_function("rgb_to_420f", err) : nullptr;
            if (fn_420f) {
                pso_420f = dev->new_compute_pipeline(fn_420f, NmMaliCompileOptions{}, err);
                if (pso_420f) {
                    has_real_rgb_to_420f = true;
                    break;
                }
            }
        }
    }

    /* Allocate 3D benchmark resources */
    NmMaliCsfDepthStencilState dss_desc{};
    dss_desc.depth_test_enable = true;
    dss_desc.depth_write_enable = true;
    dss_desc.depth_compare = NM_MALI_CSF_CMP_LESS_EQUAL;
    auto dss_z = dev->new_depth_stencil_state(dss_desc);
    auto smp_lin = dev->new_sampler({true, true, true});

    /* Shadow map: 1024x1024 Depth32F Private */
    NmTextureDescriptor td_shadow{};
    td_shadow.width = 1024u; td_shadow.height = 1024u;
    td_shadow.format = NM_MALI_CSF_FMT_DEPTH32_FLOAT;
    td_shadow.render_target = true; td_shadow.shader_read = true;
    td_shadow.storage_mode = NmStorageMode::Private; td_shadow.allow_afbc = false;
    auto tex_shadow = dev->new_texture(td_shadow, err);

    /* Mipmap 2DArray(2x5mip): 256x256 RGBA8_UNORM */
    NmTextureDescriptor td_mip{};
    td_mip.width = 256u; td_mip.height = 256u;
    td_mip.format = NM_MALI_CSF_FMT_RGBA8_UNORM;
    td_mip.tex_dim = NM_MALI_CSF_TEX_2D_ARRAY;
    td_mip.mipmap_levels = 5u; td_mip.array_length = 2u;
    td_mip.shader_read = true; td_mip.shader_write = true;
    td_mip.storage_mode = NmStorageMode::Shared; td_mip.allow_afbc = false;
    auto tex_mip_arr = dev->new_texture(td_mip, err);
    auto view_mip_srgb = tex_mip_arr->new_texture_view(
        NM_MALI_CSF_FMT_RGBA8_SRGB, NM_MALI_CSF_TEX_2D, 1u, 3u, 0u, 1u, err);

    /* ASTC 4x4 Albedo (64x64) + Cube Environment (32x32x6) + 3D RGB9E5 LUT (16x16x16) */
    NmTextureDescriptor td_astc{};
    td_astc.width = 64u; td_astc.height = 64u;
    td_astc.format = NM_MALI_CSF_FMT_ASTC_4X4_LDR;
    td_astc.shader_read = true; td_astc.storage_mode = NmStorageMode::Shared; td_astc.allow_afbc = false;
    auto tex_astc = dev->new_texture(td_astc, err);
    std::vector<uint8_t> astc_seed(16u * 16u * 16u, 0x5Au);
    tex_astc->replace_region_ex(0, 0, 0, 64, 64, 1, 0, 0, astc_seed.data(), 16u * 16u, 0u);

    NmTextureDescriptor td_cube{};
    td_cube.width = 32u; td_cube.height = 32u;
    td_cube.format = NM_MALI_CSF_FMT_RGBA16_FLOAT;
    td_cube.tex_dim = NM_MALI_CSF_TEX_CUBE; td_cube.array_length = 6u;
    td_cube.shader_read = true; td_cube.storage_mode = NmStorageMode::Shared; td_cube.allow_afbc = false;
    auto tex_cube = dev->new_texture(td_cube, err);

    NmTextureDescriptor td_lut3d{};
    td_lut3d.width = 16u; td_lut3d.height = 16u; td_lut3d.depth = 16u;
    td_lut3d.format = NM_MALI_CSF_FMT_RGB9E5_FLOAT;
    td_lut3d.tex_dim = NM_MALI_CSF_TEX_3D;
    td_lut3d.shader_read = true; td_lut3d.storage_mode = NmStorageMode::Shared; td_lut3d.allow_afbc = false;
    auto tex_lut3d = dev->new_texture(td_lut3d, err);

    /* 4x MSAA Memoryless Color + Depth (1280x720) -> 1x Linear Scanout Resolve Target */
    NmTextureDescriptor td_msaa_c{};
    td_msaa_c.width = 1280u; td_msaa_c.height = 720u;
    td_msaa_c.format = NM_MALI_CSF_FMT_BGRA8_SRGB;
    td_msaa_c.tex_dim = NM_MALI_CSF_TEX_2D_MS; td_msaa_c.sample_count = 4u;
    td_msaa_c.render_target = true; td_msaa_c.shader_read = false;
    td_msaa_c.storage_mode = NmStorageMode::Memoryless; td_msaa_c.allow_afbc = false;
    auto tex_msaa_c = dev->new_texture(td_msaa_c, err);

    NmTextureDescriptor td_msaa_z{};
    td_msaa_z.width = 1280u; td_msaa_z.height = 720u;
    td_msaa_z.format = NM_MALI_CSF_FMT_DEPTH32_FLOAT;
    td_msaa_z.tex_dim = NM_MALI_CSF_TEX_2D_MS; td_msaa_z.sample_count = 4u;
    td_msaa_z.render_target = true; td_msaa_z.shader_read = false;
    td_msaa_z.storage_mode = NmStorageMode::Memoryless; td_msaa_z.allow_afbc = false;
    auto tex_msaa_z = dev->new_texture(td_msaa_z, err);

    NmTextureDescriptor td_resolve{};
    td_resolve.width = 1280u; td_resolve.height = 720u;
    td_resolve.format = NM_MALI_CSF_FMT_BGRA8_SRGB;
    td_resolve.render_target = true; td_resolve.shader_read = true;
    td_resolve.storage_mode = NmStorageMode::Shared; td_resolve.allow_afbc = false;
    auto tex_resolve = dev->new_texture(td_resolve, err);

    /* Geometry + Indirect Draw buffer */
    const float tri_pos[12] = {-0.8f, -0.8f, 0.2f, 1.0f,  0.8f, -0.8f, 0.2f, 1.0f,  0.0f, 0.8f, 0.2f, 1.0f};
    const float tri_col[12] = {1.0f, 0.2f, 0.2f, 1.0f,  0.2f, 1.0f, 0.2f, 1.0f,  0.2f, 0.2f, 1.0f, 1.0f};
    const uint16_t idx16[6] = {0, 1, 2, 0, 2, 1};
    const uint32_t indirect_draw_args[4] = {3u, 2u, 0u, 0u}; /* vertexCount=3, instanceCount=2 */
    auto vb_pos = dev->new_buffer(sizeof(tri_pos), tri_pos, err);
    auto vb_col = dev->new_buffer(sizeof(tri_col), tri_col, err);
    auto ib16 = dev->new_buffer(sizeof(idx16), idx16, err);
    auto buf_indirect = dev->new_buffer(sizeof(indirect_draw_args), indirect_draw_args, err);

    /* Bi-planar '420f' NV12 IOSurface-backed buffers for Pass 4 */
    const uint64_t y_bytes = 3200ULL * 2136ULL;
    const uint64_t cbcr_bytes = 1600ULL * 1068ULL * 2ULL;
    const size_t yuv_total = static_cast<size_t>((y_bytes + cbcr_bytes + 4095ULL) & ~4095ULL);
    const size_t rgb_total = 3200u * 2136u * 4u;
    void *rgb_root = ::mmap(nullptr, rgb_total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    void *yuv_root = ::mmap(nullptr, yuv_total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (rgb_root == MAP_FAILED || yuv_root == MAP_FAILED) {
        std::fprintf(stderr, "mmap failed\n");
        return 4;
    }
    auto src_rgb_420f = dev->new_texture_from_iosurface_planar(
        {3200u, 2136u, NM_MALI_CSF_FMT_BGRA8_UNORM, false, true, false},
        rgb_root, rgb_total, 0u, 3200u * 4u, 7200u, []() { return 1u; }, false, err);
    auto dst_y_420f = dev->new_texture_from_iosurface_planar(
        {3200u, 2136u, NM_MALI_CSF_FMT_R8_UNORM, false, false, true},
        yuv_root, yuv_total, 0u, 3200u, 7201u, []() { return 1u; }, false, err);
    auto dst_cbcr_420f = dev->new_texture_from_iosurface_planar(
        {1600u, 1068u, NM_MALI_CSF_FMT_RG8_UNORM, false, false, true},
        yuv_root, yuv_total, y_bytes, 3200u, 7201u, []() { return 1u; }, false, err);

    if (!tex_shadow || !tex_mip_arr || !view_mip_srgb || !tex_astc || !tex_cube || !tex_lut3d ||
        !tex_msaa_c || !tex_msaa_z || !tex_resolve || !vb_pos || !vb_col || !ib16 || !buf_indirect ||
        !src_rgb_420f || !dst_y_420f || !dst_cbcr_420f) {
        std::fprintf(stderr, "resource alloc failed: %s\n", err.c_str());
        return 5;
    }

    auto run_one_3d_frame = [&]() -> bool {
        auto cb = queue->new_command_buffer();
        /* Pass 1: Shadow map + DepthBias + LINE_STRIP */
        {
            NmRenderPassDescriptor rp{};
            rp.depth = {tex_shadow, true, 1.0f, true};
            auto enc = cb->new_render_encoder(rp);
            enc->set_pipeline(pso_shadow);
            enc->set_depth_stencil_state(dss_z);
            enc->set_depth_bias(1.5f, 2.0f, 0.01f);
            enc->set_vertex_buffer(vb_pos, 0u, 0u);
            enc->set_vertex_buffer(vb_col, 0u, 1u);
            for (int d = 0; d < 16; ++d) {
                enc->draw_indexed_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 6u, NM_MALI_CSF_INDEX_UINT16, ib16, 0u);
            }
            enc->draw_primitives(NM_MALI_CSF_PRIM_LINE_STRIP, 0u, 3u);
            enc->end_encoding();
        }
        /* Pass 2: GPU generateMipmapsForTexture: (2 layers x 4 downsamples = 8 Valhall compute dispatches) */
        {
            auto blit = cb->new_blit_encoder();
            if (!blit->generate_mipmaps(tex_mip_arr)) return false;
            blit->end_encoding();
        }
        /* Pass 3: 4x MSAA Memoryless TBDR Scene -> Hardware MALI_MSAA_AVERAGE Resolve */
        {
            NmRenderPassDescriptor rp{};
            NmRenderPassColorDesc cd{};
            cd.texture = tex_msaa_c;
            cd.clear_enable = true;
            cd.clear_rgba[0] = 0.05f; cd.clear_rgba[1] = 0.08f; cd.clear_rgba[2] = 0.14f; cd.clear_rgba[3] = 1.0f;
            cd.store_enable = false;
            cd.resolve_texture = tex_resolve;
            rp.colors.push_back(std::move(cd));
            rp.depth = {tex_msaa_z, true, 1.0f, false};
            auto enc = cb->new_render_encoder(rp);
            enc->set_pipeline(pso_scene);
            enc->set_depth_stencil_state(dss_z);
            enc->set_vertex_buffer(vb_pos, 0u, 0u);
            enc->set_vertex_buffer(vb_col, 0u, 1u);
            enc->set_fragment_texture(tex_astc, 0u);
            enc->set_fragment_texture(tex_cube, 1u);
            enc->set_fragment_texture(tex_lut3d, 2u);
            enc->set_fragment_texture(view_mip_srgb, 3u);
            enc->set_fragment_texture(tex_shadow, 4u);
            enc->set_fragment_sampler(smp_lin, 0u);
            for (int d = 0; d < 32; ++d) {
                enc->draw_indexed_primitives(NM_MALI_CSF_PRIM_TRIANGLES, 6u, NM_MALI_CSF_INDEX_UINT16, ib16, 0u);
            }
            enc->draw_primitives_indirect(NM_MALI_CSF_PRIM_TRIANGLES, buf_indirect, 0u);
            enc->end_encoding();
        }
        /* Pass 4: Real 24A446 QuartzCore rgb_to_420f 3200x2136 BGRA8 -> '420f' NV12 writeback */
        if (has_real_rgb_to_420f && pso_420f) {
            uint32_t params[32] = {};
            auto enc = cb->new_compute_encoder();
            enc->set_pipeline(pso_420f);
            enc->set_bytes(params, sizeof(params), 0u);
            enc->set_texture(src_rgb_420f, 1u);
            enc->set_texture(dst_y_420f, 2u);
            enc->set_texture(dst_cbcr_420f, 3u);
            enc->dispatch_threadgroups(200u, 134u, 1u, 8u, 8u, 1u);
            enc->end_encoding();
        }
        return cb->commit_and_wait(err);
    };

    /* Frame 0: Warmup + full libpandecode-arch-v13 verification on host */
    if (!run_one_3d_frame()) {
        std::fprintf(stderr, "Frame 0 failed: %s\n", err.c_str());
        return 6;
    }

    bool pandecode_verified = false;
#if defined(NM_BENCH3D_HOST_PANDECODE)
    {
        const std::string &dec = host_be->all_decoded();
        const bool ok_msaa = dec.find("Sample Count: 4") != std::string::npos &&
                             dec.find("Writeback MSAA: Average") != std::string::npos;
        const bool ok_bias = dec.find("Depth bias enable: true") != std::string::npos;
        const bool ok_line = dec.find("Line strip") != std::string::npos;
        const bool ok_texs = dec.find("ASTC") != std::string::npos &&
                             dec.find("Dimension: Cube") != std::string::npos &&
                             dec.find("Dimension: 3D") != std::string::npos &&
                             dec.find("R9F G9F B9F E5F") != std::string::npos;
        const bool ok_420f = !has_real_rgb_to_420f ||
                             (dec.find("R8 UNORM") != std::string::npos &&
                              dec.find("RG8 UNORM") != std::string::npos &&
                              dec.find("Width: 3200") != std::string::npos &&
                              dec.find("Width: 1600") != std::string::npos);
        const bool ok_alias = !has_real_rgb_to_420f ||
                              (host_be->written_aliases_last().size() == 1u &&
                               host_be->written_aliases_last()[0] == reinterpret_cast<uint64_t>(yuv_root));
        if (!(ok_msaa && ok_bias && ok_line && ok_texs && ok_420f && ok_alias)) {
            std::fprintf(stderr, "Pandecode audit FAILED: msaa=%d bias=%d line=%d texs=%d 420f=%d alias=%d\n",
                         ok_msaa, ok_bias, ok_line, ok_texs, ok_420f, ok_alias);
            return 7;
        }
        pandecode_verified = true;
        host_be->set_decode_enabled(false);
        host_be->reset_counters();
    }
#endif

    const NmDeviceTelemetry t_before = dev->telemetry();
    auto t0 = std::chrono::steady_clock::now();
    for (int f = 0; f < timed_frames; ++f) {
        if (!run_one_3d_frame()) {
            std::fprintf(stderr, "Frame %d failed: %s\n", f + 1, err.c_str());
            return 8;
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    const NmDeviceTelemetry t_after = dev->telemetry();

    const double total_ms = elapsed_ms(t0, t1);
    const double us_per_frame = elapsed_us(t0, t1) / static_cast<double>(timed_frames);
    const double fps_equiv = (total_ms > 0.0) ? (1000.0 * static_cast<double>(timed_frames) / total_ms) : 0.0;
    const uint64_t hw_submits_delta = t_after.submits_hw_batch - t_before.submits_hw_batch;
    const uint64_t chained_ops_delta = t_after.chained_ops_total - t_before.chained_ops_total;
    const uint64_t intra_flushes_delta = t_after.intra_cs_flushes - t_before.intra_cs_flushes;
    const uint64_t dedup_hits_delta = t_after.dedup_desc_hits - t_before.dedup_desc_hits;

    std::printf("=== Stage-10 Phase 6 nm_mali_bench3d (%s) ===\n", mode_name);
    std::printf("  Frames=%d | Total=%.2f ms | PerFrame=%.1f us (%.1f frames/s)\n",
                timed_frames, total_ms, us_per_frame, fps_equiv);
    std::printf("  Submits/frame=%.2f (HW batches=%llu, ChainedOps=%llu, IntraFlushes=%llu, DedupHits=%llu)\n",
                static_cast<double>(hw_submits_delta) / static_cast<double>(timed_frames),
                static_cast<unsigned long long>(hw_submits_delta),
                static_cast<unsigned long long>(chained_ops_delta),
                static_cast<unsigned long long>(intra_flushes_delta),
                static_cast<unsigned long long>(dedup_hits_delta));
    std::printf("  Memoryless 4xMSAA Color+Z DRAM Saved=%.2f MiB | MipGens=%llu | MsaaResolves=%llu | IndirectDraws=%llu | Real24A446_rgb_to_420f=%s | PandecodeVerified=%s\n",
                static_cast<double>(t_after.memoryless_bytes_saved) / (1024.0 * 1024.0),
                static_cast<unsigned long long>(t_after.mipmap_generations),
                static_cast<unsigned long long>(t_after.msaa_resolve_passes),
                static_cast<unsigned long long>(t_after.indirect_draws),
                has_real_rgb_to_420f ? "true" : "false",
                pandecode_verified ? "true" : "n/a");

    std::ofstream ofs(out_json);
    if (ofs.good()) {
        ofs << "{\n"
            << "  \"mode\": \"" << mode_name << "\",\n"
            << "  \"timed_frames\": " << timed_frames << ",\n"
            << "  \"total_ms\": " << total_ms << ",\n"
            << "  \"us_per_frame\": " << us_per_frame << ",\n"
            << "  \"frames_per_sec\": " << fps_equiv << ",\n"
            << "  \"hw_batches_total\": " << hw_submits_delta << ",\n"
            << "  \"hw_batches_per_frame\": " << (static_cast<double>(hw_submits_delta) / static_cast<double>(timed_frames)) << ",\n"
            << "  \"chained_ops_total\": " << chained_ops_delta << ",\n"
            << "  \"intra_cs_flushes\": " << intra_flushes_delta << ",\n"
            << "  \"dedup_desc_hits\": " << dedup_hits_delta << ",\n"
            << "  \"memoryless_4x_msaa_saved_bytes\": " << t_after.memoryless_bytes_saved << ",\n"
            << "  \"memoryless_4x_msaa_saved_mib\": " << (static_cast<double>(t_after.memoryless_bytes_saved) / (1024.0 * 1024.0)) << ",\n"
            << "  \"mipmap_generations\": " << t_after.mipmap_generations << ",\n"
            << "  \"msaa_resolve_passes\": " << t_after.msaa_resolve_passes << ",\n"
            << "  \"indirect_draws\": " << t_after.indirect_draws << ",\n"
            << "  \"planar_iosurface_imports\": " << t_after.planar_iosurface_imports << ",\n"
            << "  \"real_24a446_rgb_to_420f\": " << (has_real_rgb_to_420f ? "true" : "false") << ",\n"
            << "  \"pandecode_v13_verified\": " << (pandecode_verified ? "true" : "false") << ",\n"
            << "  \"passes_per_frame\": [\"shadow_depth32f_depthbias_linestrip\", \"gpu_generate_mipmaps_2darray_5mip\", \"msaa4x_memoryless_astc_cube_3d_indirect_resolve\", \"real_24a446_rgb_to_420f_nv12\"]\n"
            << "}\n";
    }

    src_rgb_420f.reset();
    dst_y_420f.reset();
    dst_cbcr_420f.reset();
    ::munmap(rgb_root, rgb_total);
    ::munmap(yuv_root, yuv_total);
    return 0;
}

// SPDX-License-Identifier: MIT
// Stage-10 NativeMaliMetal Phase 3–4: Pure C++20 Metal 3 Runtime Engine Implementation
#include "nm_mali_runtime.hpp"
#include "nm_mali_blit_kernels.hpp"
#include "nm_mali_csf_bridge.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <unordered_set>
#if defined(__APPLE__)
#include <libkern/OSCacheControl.h>
#endif

namespace nm::mali::rt {

namespace {

inline uint64_t align_up_u64(uint64_t v, uint64_t a) {
    return (v + a - 1u) & ~(a - 1u);
}

inline uint32_t align_up_u32(uint32_t v, uint32_t a) {
    return (v + a - 1u) & ~(a - 1u);
}

bool is_dual_plane_ds(uint32_t fmt) {
    return fmt == NM_MALI_CSF_FMT_DEPTH32_FLOAT_STENCIL8 ||
           fmt == NM_MALI_CSF_FMT_DEPTH24_UNORM_STENCIL8;
}

NmTextureDescriptor normalize_tex_desc(NmTextureDescriptor d) {
    if (d.depth == 0u || d.tex_dim != NM_MALI_CSF_TEX_3D) d.depth = 1u;
    if (d.mipmap_levels == 0u) d.mipmap_levels = 1u;
    if (d.mipmap_levels > NM_MALI_CSF_MAX_MIP_LEVELS) d.mipmap_levels = NM_MALI_CSF_MAX_MIP_LEVELS;
    if (d.tex_dim == NM_MALI_CSF_TEX_CUBE) {
        if (d.array_length == 0u || d.array_length == 1u) d.array_length = 6u;
    } else if (d.tex_dim == NM_MALI_CSF_TEX_3D) {
        d.array_length = 1u;
    } else if (d.array_length == 0u) {
        d.array_length = 1u;
    }
    if (d.sample_count == 0u) d.sample_count = 1u;
    if (d.sample_count > 1u && d.tex_dim == NM_MALI_CSF_TEX_2D) {
        d.tex_dim = NM_MALI_CSF_TEX_2D_MS;
    }
    return d;
}

uint32_t primary_plane_bpp(uint32_t fmt) {
    if (is_dual_plane_ds(fmt)) return 4u; /* Z32F plane */
    return nm_mali_csf_format_bpp(fmt);
}

uint64_t estimate_dram_bytes_if_backed(const NmTextureDescriptor &in_desc) {
    NmTextureDescriptor desc = normalize_tex_desc(in_desc);
    if (is_dual_plane_ds(desc.format)) {
        NmMaliCsfImageLayoutEx zl{}, sl{};
        uint64_t zb = 0u, sb = 0u;
        if (nm_mali_csf_query_image_layout_ex(NM_MALI_CSF_FMT_DEPTH32_FLOAT, desc.tex_dim,
                                              desc.width, desc.height, 1u, 1u, desc.array_length,
                                              desc.sample_count, NM_MALI_CSF_TILING_LINEAR, &zl) == NM_MALI_CSF_OK) {
            zb = align_up_u64(zl.total_bytes, 4096u);
        } else {
            zb = align_up_u64(uint64_t(align_up_u32(desc.width * 4u, 64u)) * desc.height * desc.sample_count, 4096u);
        }
        if (nm_mali_csf_query_image_layout_ex(NM_MALI_CSF_FMT_STENCIL8, desc.tex_dim,
                                              desc.width, desc.height, 1u, 1u, desc.array_length,
                                              desc.sample_count, NM_MALI_CSF_TILING_LINEAR, &sl) == NM_MALI_CSF_OK) {
            sb = align_up_u64(sl.total_bytes, 4096u);
        } else {
            sb = align_up_u64(uint64_t(align_up_u32(desc.width, 64u)) * desc.height * desc.sample_count, 4096u);
        }
        return zb + sb;
    }
    NmMaliCsfImageLayoutEx ex{};
    if (nm_mali_csf_query_image_layout_ex(desc.format, desc.tex_dim,
                                          desc.width, desc.height, desc.depth,
                                          desc.mipmap_levels, desc.array_length,
                                          desc.sample_count, NM_MALI_CSF_TILING_LINEAR, &ex) == NM_MALI_CSF_OK) {
        return align_up_u64(ex.total_bytes, 4096u);
    }
    uint32_t bpp = nm_mali_csf_format_bpp(desc.format);
    if (bpp == 0u) return 0u;
    return align_up_u64(uint64_t(align_up_u32(desc.width * bpp, 64u)) * desc.height * desc.sample_count, 4096u);
}

bool should_use_afbc(const NmTextureDescriptor &in_desc) {
    NmTextureDescriptor desc = normalize_tex_desc(in_desc);
    if (desc.storage_mode != NmStorageMode::Private || !desc.allow_afbc || desc.shader_write) {
        return false;
    }
    if (desc.tex_dim != NM_MALI_CSF_TEX_2D || desc.mipmap_levels > 1u ||
        desc.array_length > 1u || desc.depth > 1u || desc.sample_count > 1u ||
        nm_mali_csf_format_is_compressed(desc.format)) {
        return false;
    }
    return nm_mali_csf_format_supports_afbc(desc.format);
}

inline void push_unique_alias(NmSmallHandleSet<uint64_t, 32u> &s, uint64_t a) {
    if (a != 0u) (void)s.insert(a);
}

[[maybe_unused]] void push_unique_alias(std::vector<uint64_t> &vec, uint64_t alias) {
    if (alias == 0u) return;
    if (std::find(vec.begin(), vec.end(), alias) == vec.end()) {
        vec.push_back(alias);
    }
}

NmMaliCsfSamplerBinding make_csf_sampler_binding(uint32_t slot, const NmSamplerDescriptor &d) {
    NmMaliCsfSamplerBinding b{};
    b.sampler_index = slot;
    b.linear_filter = d.linear_filter;
    b.clamp_to_edge = d.clamp_to_edge;
    b.normalized_coords = d.normalized_coords;
    b.use_extended = d.use_extended;
    b.mag_filter = d.mag_filter;
    b.min_filter = d.min_filter;
    b.mip_filter = d.mip_filter;
    b.address_s = d.address_s;
    b.address_t = d.address_t;
    b.address_r = d.address_r;
    b.compare_func = d.compare_func;
    b.max_anisotropy = d.max_anisotropy;
    b.border_color = d.border_color;
    b.lod_min = d.lod_min;
    b.lod_max = d.lod_max;
    return b;
}

NmMaliCsfSamplerBinding make_csf_sampler_binding_lod(uint32_t slot,
                                                     const NmSamplerDescriptor &d,
                                                     bool has_lod_override,
                                                     float bind_lod_min,
                                                     float bind_lod_max) {
    NmMaliCsfSamplerBinding b = make_csf_sampler_binding(slot, d);
    if (has_lod_override) {
        if (!b.use_extended) {
            const uint32_t addr = b.clamp_to_edge ? 1u : 2u;
            const uint32_t flt = b.linear_filter ? 1u : 0u;
            b.use_extended = true;
            b.address_s = b.address_t = b.address_r = addr;
            b.min_filter = b.mag_filter = flt;
            b.mip_filter = 1u;
            b.compare_func = 8u;
            b.max_anisotropy = 1u;
            b.border_color = 0u;
            b.lod_min = 0.0f;
            b.lod_max = 31.0f;
        }
        const float eff_min = std::max(b.lod_min, bind_lod_min);
        const float eff_max = std::max(eff_min, std::min(b.lod_max, bind_lod_max));
        b.lod_min = eff_min;
        b.lod_max = eff_max;
    }
    return b;
}

inline bool mask128_test(const uint64_t m[2], uint32_t slot) {
    return (slot < 128u) && ((m[slot >> 6u] & (1ULL << (slot & 63u))) != 0ULL);
}

NmMaliCsfTextureBinding fill_shader_tex_binding(const NmMaliTexture &tex,
                                                uint32_t slot,
                                                const NmUploadedShaderBo *sh) {
    bool is_storage = false;
    bool also_t1 = false;
    if (sh && slot < 128u) {
        const bool st = mask128_test(sh->storage_tex_mask, slot);
        const bool sp = mask128_test(sh->sampled_tex_mask, slot);
        if (st && sp) {
            is_storage = false;
            also_t1 = true;
        } else if (st) {
            is_storage = true;
        }
    }
    NmMaliCsfTextureBinding tb = tex.fill_csf_binding(slot, is_storage, also_t1);
    if (sh && slot < 128u && tex.tex_dim() == NM_MALI_CSF_TEX_CUBE &&
        mask128_test(sh->cube_txf_tex_mask, slot)) {
        /* R3 (#82 metal.cube.read): Valhall TEX_FETCH lacks CUBE dimension (Mesa cube_txf_to_array
         * emits TEX_FETCH.2d.array_enable), which bounds-checks array_idx < cfg.array_size.
         * MALI_TEXTURE_DIMENSION_CUBE packs cfg.array_size = layers/6 (1), clipping faces 1..5 to 0.
         * Overriding view_dim to 2D_ARRAY emits Dimension=2D, Array size=6*N with identical 6*N planes! */
        tb.view_dim_override = true;
        tb.view_dim = NM_MALI_CSF_TEX_2D_ARRAY;
    }
    return tb;
}

bool mipmap_downsample_view_format(uint32_t fmt, uint32_t &out_view_fmt) {
    switch (fmt) {
    case NM_MALI_CSF_FMT_A8_UNORM:
        /* Valhall pan_format.c marks A8_UNORM (000R) without PAN_BIND_STORAGE_IMAGE;
         * R8_UNORM has identical 1B layout so linear box downsampling is exact! */
        out_view_fmt = NM_MALI_CSF_FMT_R8_UNORM;
        return true;
    case NM_MALI_CSF_FMT_R8_UNORM:
    case NM_MALI_CSF_FMT_R8_SNORM:
    case NM_MALI_CSF_FMT_R8_SRGB:
    case NM_MALI_CSF_FMT_RG8_UNORM:
    case NM_MALI_CSF_FMT_RG8_SNORM:
    case NM_MALI_CSF_FMT_RG8_SRGB:
    case NM_MALI_CSF_FMT_RGBA8_UNORM:
    case NM_MALI_CSF_FMT_RGBA8_SNORM:
    case NM_MALI_CSF_FMT_RGBA8_SRGB:
    case NM_MALI_CSF_FMT_BGRA8_UNORM:
    case NM_MALI_CSF_FMT_BGRA8_SRGB:
    case NM_MALI_CSF_FMT_R16_UNORM:
    case NM_MALI_CSF_FMT_R16_SNORM:
    case NM_MALI_CSF_FMT_R16_FLOAT:
    case NM_MALI_CSF_FMT_RG16_UNORM:
    case NM_MALI_CSF_FMT_RG16_SNORM:
    case NM_MALI_CSF_FMT_RG16_FLOAT:
    case NM_MALI_CSF_FMT_RGBA16_UNORM:
    case NM_MALI_CSF_FMT_RGBA16_SNORM:
    case NM_MALI_CSF_FMT_RGBA16_FLOAT:
    case NM_MALI_CSF_FMT_R32_FLOAT:
    case NM_MALI_CSF_FMT_RG32_FLOAT:
    case NM_MALI_CSF_FMT_RGBA32_FLOAT:
    case NM_MALI_CSF_FMT_RGB10A2_UNORM:
    case NM_MALI_CSF_FMT_BGR10A2_UNORM:
    case NM_MALI_CSF_FMT_RG11B10_FLOAT:
    case NM_MALI_CSF_FMT_B5G6R5_UNORM:
    case NM_MALI_CSF_FMT_BGR5A1_UNORM:
        out_view_fmt = fmt;
        return true;
    default:
        return false;
    }
}

double steady_seconds_now() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

bool pass_has_clear_or_resolve(const NmRenderPassDescriptor &pass) {
    for (const auto &ca : pass.colors) {
        if (!ca.texture) continue;
        if (ca.clear_enable && ((!ca.texture->is_memoryless() && ca.store_enable) ||
                                (ca.resolve_texture && !ca.resolve_texture->is_memoryless()))) {
            return true;
        }
    }
    if (pass.depth.texture && !pass.depth.texture->is_memoryless() &&
        pass.depth.clear_enable && pass.depth.store_enable) {
        return true;
    }
    if (pass.stencil.texture && !pass.stencil.texture->is_memoryless() &&
        pass.stencil.clear_enable && pass.stencil.store_enable) {
        return true;
    }
    return false;
}

} // namespace

/* ---------------- NmMaliSharedEvent ---------------- */

void NmMaliSharedEvent::set_signaled_value(uint64_t v) {
    std::vector<std::function<void(uint64_t)>> ready;
    {
        std::lock_guard<std::mutex> lk(mu_);
        value_.store(v, std::memory_order_release);
        auto it = listeners_.begin();
        while (it != listeners_.end()) {
            if (v >= it->target_value) {
                if (it->cb) ready.push_back(std::move(it->cb));
                it = listeners_.erase(it);
            } else {
                ++it;
            }
        }
    }
    cv_.notify_all();
    for (auto &fn : ready) fn(v);
}

bool NmMaliSharedEvent::wait_until_signaled(uint64_t target_value, uint32_t timeout_ms) const {
    if (signaled_value() >= target_value) return true;
    std::unique_lock<std::mutex> lk(mu_);
    return cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms),
                        [&]() { return value_.load(std::memory_order_acquire) >= target_value; });
}

void NmMaliSharedEvent::notify_at_value(uint64_t target_value, std::function<void(uint64_t)> cb) {
    if (!cb) return;
    uint64_t cur = 0u;
    {
        std::lock_guard<std::mutex> lk(mu_);
        cur = value_.load(std::memory_order_acquire);
        if (cur < target_value) {
            listeners_.push_back({target_value, std::move(cb)});
            return;
        }
    }
    cb(cur);
}

/* ---------------- NmExecCodeSlab & NmUploadedShaderBo ---------------- */

NmExecCodeSlab::~NmExecCodeSlab() {
    if (backend && bo.handle != 0u) {
        if (auto d = dev_weak.lock()) {
            d->note_free_bytes(bo.size_bytes);
        }
        backend->free_bo(bo);
    }
}

NmGpuScratchBo::~NmGpuScratchBo() {
    if (backend && bo.handle != 0u) {
        backend->free_bo(bo);
    }
}

NmUploadedShaderBo::~NmUploadedShaderBo() {
    if (!exec_slab && code_bo.handle != 0u) {
        if (auto d = dev_weak.lock()) {
            d->note_free_bytes(code_bo.size_bytes);
            d->backend().free_bo(code_bo);
        }
    }
}

/* ---------------- NmMaliHeap ---------------- */

NmMaliHeap::NmMaliHeap(std::shared_ptr<NmMaliDevice> dev, NmGpuAllocation alloc, NmStorageMode storage_mode)
    : dev_(std::move(dev)), alloc_(alloc), storage_mode_(storage_mode) {
    if (dev_ && alloc_.size_bytes > 0u) dev_->note_alloc_bytes(alloc_.size_bytes);
}

NmMaliHeap::~NmMaliHeap() {
    if (dev_ && alloc_.handle != 0u) {
        dev_->note_free_bytes(alloc_.size_bytes);
        dev_->backend().free_bo(alloc_);
    }
}

uint64_t NmMaliHeap::used_size() const {
    std::lock_guard<std::mutex> lk(mu_);
    return cursor_;
}

uint64_t NmMaliHeap::max_available_size(uint64_t align) const {
    std::lock_guard<std::mutex> lk(mu_);
    uint64_t a = (align == 0u) ? 64u : align;
    uint64_t off = align_up_u64(cursor_, a);
    return (off < alloc_.size_bytes) ? (alloc_.size_bytes - off) : 0u;
}

bool NmMaliHeap::suballocate(uint64_t bytes, uint64_t align, NmGpuAllocation &out) {
    std::lock_guard<std::mutex> lk(mu_);
    uint64_t a = (align < 64u) ? 64u : align;
    uint64_t off = align_up_u64(cursor_, a);
    if (bytes == 0u || off > alloc_.size_bytes || bytes > alloc_.size_bytes - off) {
        return false;
    }
    out = NmGpuAllocation{
        alloc_.handle,
        alloc_.gpu_va + off,
        alloc_.cpu_ptr ? (alloc_.cpu_ptr + off) : nullptr,
        bytes,
        false,
        true, /* external: owned by NmMaliHeap */
        alloc_.host_imported
    };
    cursor_ = off + bytes;
    return true;
}

std::shared_ptr<NmMaliBuffer> NmMaliHeap::new_buffer(uint64_t length, std::string &err) {
    if (length == 0u) { err = "heap.newBuffer: zero length"; return nullptr; }
    uint64_t aligned = align_up_u64(length, 64u);
    NmGpuAllocation sub{};
    if (!suballocate(aligned, 256u, sub)) {
        err = "heap.newBuffer: heap OOM";
        return nullptr;
    }
    dev_->note_heap_suballoc();
    return std::make_shared<NmMaliBuffer>(dev_, sub, length, 0u, shared_from_this());
}

std::shared_ptr<NmMaliBuffer> NmMaliHeap::new_buffer_at_offset(uint64_t length, uint64_t offset, std::string &err) {
    if (length == 0u || offset > alloc_.size_bytes || length > alloc_.size_bytes - offset) {
        err = "heap.newBufferAtOffset: invalid range";
        return nullptr;
    }
    NmGpuAllocation sub{
        alloc_.handle,
        alloc_.gpu_va + offset,
        alloc_.cpu_ptr ? (alloc_.cpu_ptr + offset) : nullptr,
        length,
        false,
        true,
        alloc_.host_imported
    };
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (offset + length > cursor_) cursor_ = offset + length;
    }
    dev_->note_heap_suballoc();
    return std::make_shared<NmMaliBuffer>(dev_, sub, length, 0u, shared_from_this());
}

std::shared_ptr<NmMaliTexture> NmMaliHeap::new_texture(const NmTextureDescriptor &in_desc, std::string &err) {
    NmTextureDescriptor desc = normalize_tex_desc(in_desc);
    if (desc.rotation != 0u) {
        err = "heap.newTexture: non-IOSurface texture cannot use non-zero rotation";
        return nullptr;
    }
    if (desc.storage_mode == NmStorageMode::Shared && storage_mode_ == NmStorageMode::Private) {
        desc.storage_mode = NmStorageMode::Private;
    }
    if (desc.width == 0u || desc.height == 0u || desc.width > 16384u || desc.height > 16384u) {
        err = "heap.newTexture: invalid dimensions";
        return nullptr;
    }
    if (desc.storage_mode == NmStorageMode::Memoryless) {
        return dev_->new_texture(desc, err);
    }

    if (should_use_afbc(desc)) {
        NmMaliCsfImageLayoutEx ex{};
        if (nm_mali_csf_query_image_layout_ex(desc.format, desc.tex_dim, desc.width, desc.height, 1u,
                                              1u, 1u, 1u, NM_MALI_CSF_TILING_AFBC_16X16, &ex) == NM_MALI_CSF_OK) {
            uint64_t bytes = align_up_u64(ex.total_bytes, 4096u);
            NmGpuAllocation sub{};
            if (!suballocate(bytes, 4096u, sub)) {
                err = "heap.newTexture: heap OOM (AFBC)";
                return nullptr;
            }
            dev_->note_heap_suballoc();
            dev_->note_afbc_texture();
            auto tex = std::make_shared<NmMaliTexture>(
                dev_, desc, sub, false,
                0u, ex.mips[0].row_stride_bytes, 0u, 0u,
                nullptr, 0u, 0u, false,
                NM_MALI_CSF_TILING_AFBC_16X16, false, shared_from_this());
            tex->set_layout_ex(ex);
            return tex;
        }
    }

    if (is_dual_plane_ds(desc.format)) {
        NmMaliCsfImageLayoutEx zl{}, sl{};
        if (nm_mali_csf_query_image_layout_ex(NM_MALI_CSF_FMT_DEPTH32_FLOAT, desc.tex_dim,
                                              desc.width, desc.height, 1u, 1u, desc.array_length,
                                              desc.sample_count, NM_MALI_CSF_TILING_LINEAR, &zl) != NM_MALI_CSF_OK ||
            nm_mali_csf_query_image_layout_ex(NM_MALI_CSF_FMT_STENCIL8, desc.tex_dim,
                                              desc.width, desc.height, 1u, 1u, desc.array_length,
                                              desc.sample_count, NM_MALI_CSF_TILING_LINEAR, &sl) != NM_MALI_CSF_OK) {
            err = "heap.newTexture: unsupported dual-plane D/S layout";
            return nullptr;
        }
        const uint64_t z_bytes = align_up_u64(zl.total_bytes, 4096u);
        const uint64_t s_bytes = align_up_u64(sl.total_bytes, 4096u);
        NmGpuAllocation sub{};
        if (!suballocate(z_bytes + s_bytes, 4096u, sub)) {
            err = "heap.newTexture: heap OOM (D32F_S8)";
            return nullptr;
        }
        dev_->note_heap_suballoc();
        auto tex = std::make_shared<NmMaliTexture>(
            dev_, desc, sub, false,
            0u, zl.mips[0].row_stride_bytes, z_bytes, sl.mips[0].row_stride_bytes,
            nullptr, 0u, 0u, false,
            NM_MALI_CSF_TILING_LINEAR, false, shared_from_this());
        tex->set_layout_ex(zl);
        return tex;
    }

    NmMaliCsfImageLayoutEx ex{};
    if (nm_mali_csf_query_image_layout_ex(desc.format, desc.tex_dim,
                                          desc.width, desc.height, desc.depth,
                                          desc.mipmap_levels, desc.array_length,
                                          desc.sample_count, NM_MALI_CSF_TILING_LINEAR, &ex) != NM_MALI_CSF_OK) {
        err = "heap.newTexture: unsupported format/layout";
        return nullptr;
    }
    const uint64_t bytes = align_up_u64(ex.total_bytes, 4096u);
    NmGpuAllocation sub{};
    if (!suballocate(bytes, 4096u, sub)) {
        err = "heap.newTexture: heap OOM (linear)";
        return nullptr;
    }
    dev_->note_heap_suballoc();
    auto tex = std::make_shared<NmMaliTexture>(
        dev_, desc, sub, false,
        0u, ex.mips[0].row_stride_bytes, 0u, 0u,
        nullptr, 0u, 0u, false,
        NM_MALI_CSF_TILING_LINEAR, false, shared_from_this());
    tex->set_layout_ex(ex);
    return tex;
}

/* ---------------- NmMaliBuffer ---------------- */

NmMaliBuffer::NmMaliBuffer(std::shared_ptr<NmMaliDevice> dev,
                           NmGpuAllocation alloc,
                           uint64_t logical_len,
                           uint64_t page_offset,
                           std::shared_ptr<NmMaliHeap> heap_owner,
                           std::function<void()> deallocator,
                           std::shared_ptr<NmSmallBufSlab> slab_owner,
                           uint32_t slab_offset,
                           uint8_t slab_class)
    : dev_(std::move(dev)),
      alloc_(alloc),
      logical_len_(logical_len),
      page_offset_(page_offset),
      heap_owner_(std::move(heap_owner)),
      deallocator_(std::move(deallocator)),
      slab_owner_(std::move(slab_owner)),
      slab_offset_(slab_offset),
      slab_class_(slab_class) {
    if (dev_ && alloc_.handle != 0u && !alloc_.external) {
        dev_->note_alloc_bytes(alloc_.size_bytes);
    }
}

NmMaliBuffer::~NmMaliBuffer() {
    if (slab_owner_) {
        if (dev_) {
            dev_->release_small_buf_slab_slot(slab_owner_, slab_offset_, slab_class_);
        }
        slab_owner_.reset();
    } else if (dev_ && alloc_.handle != 0u && !alloc_.external) {
        dev_->note_free_bytes(alloc_.size_bytes);
        dev_->backend().free_bo(alloc_);
    }
    if (deallocator_) deallocator_();
}

const NmGpuAllocation &NmMaliBuffer::sync_allocation() const noexcept {
    return slab_owner_ ? slab_owner_->bo : alloc_;
}

bool NmMaliBuffer::sync_cpu_to_gpu(uint64_t offset, uint64_t size) const {
    if (!dev_ || size == 0u) return false;
    const uint64_t limit = std::max(logical_len_, alloc_.size_bytes);
    if (offset >= limit) return false;
    const uint64_t clamped = std::min(size, limit - offset);
    return dev_->backend().sync_cpu_to_gpu(sync_allocation(), bo_sync_offset() + offset, clamped);
}

bool NmMaliBuffer::sync_gpu_to_cpu(uint64_t offset, uint64_t size) const {
    if (!dev_ || size == 0u) return false;
    const uint64_t limit = std::max(logical_len_, alloc_.size_bytes);
    if (offset >= limit) return false;
    const uint64_t clamped = std::min(size, limit - offset);
    return dev_->backend().sync_gpu_to_cpu(sync_allocation(), bo_sync_offset() + offset, clamped);
}

void NmMaliBuffer::did_modify_range(uint64_t offset, uint64_t size) {
    if (!dev_ || size == 0u || offset >= logical_len_) return;
    const uint64_t clamped = std::min(size, logical_len_ - offset);
    (void)sync_cpu_to_gpu(offset, clamped);
}

std::shared_ptr<NmMaliTexture> NmMaliBuffer::new_texture_view(const NmTextureDescriptor &desc,
                                                              uint64_t byte_offset,
                                                              uint32_t bytes_per_row,
                                                              std::string &err) {
    if (desc.width == 0u || desc.height == 0u) {
        err = "newTextureWithDescriptor: zero texture dimensions";
        return nullptr;
    }
    if (desc.rotation != 0u) {
        err = "newTextureWithDescriptor: buffer texture cannot use non-zero rotation";
        return nullptr;
    }
    if (is_dual_plane_ds(desc.format)) {
        err = "newTextureWithDescriptor: dual-plane DepthStencil cannot alias a single linear buffer";
        return nullptr;
    }
    const uint32_t bpp = nm_mali_csf_format_bpp(desc.format);
    if (bpp == 0u) {
        err = "newTextureWithDescriptor: unsupported pixel format";
        return nullptr;
    }
    const uint64_t min_row64 = uint64_t(desc.width) * uint64_t(bpp);
    if (min_row64 == 0u || min_row64 > UINT32_MAX || uint64_t(bytes_per_row) < min_row64) {
        err = "newTextureWithDescriptor: bytesPerRow smaller than width * bpp";
        return nullptr;
    }
    const uint32_t min_row = static_cast<uint32_t>(min_row64);
    const uint64_t needed = (desc.height > 1u)
        ? (uint64_t(desc.height - 1u) * bytes_per_row + min_row)
        : uint64_t(min_row);
    if (byte_offset > logical_len_ || needed > logical_len_ - byte_offset) {
        err = "newTextureWithDescriptor: buffer range overflow";
        return nullptr;
    }

    /* Mali v13 linear hardware fast path: 64B-aligned VA + offset & 64B-aligned row stride => ZERO-COPY! */
    const uint64_t eff_va = gpu_va() + byte_offset;
    if ((eff_va & 63ULL) == 0ULL && (bytes_per_row & 63u) == 0u) {
        dev_->note_buffer_alias(true);
        return std::make_shared<NmMaliTexture>(
            dev_, desc, alloc_, false /* owns_alloc */,
            page_offset_ + byte_offset, bytes_per_row, 0u, 0u,
            shared_from_this(), byte_offset, bytes_per_row, false /* is_shadow */,
            NM_MALI_CSF_TILING_LINEAR, false, heap_owner_);
    }

    /* Transparent 64B-aligned shadow fallback for unaligned callers (e.g., Freeform / CG bitmap rows). */
    const uint32_t aligned_stride = align_up_u32(min_row, 64u);
    const uint64_t shadow_size = align_up_u64(uint64_t(aligned_stride) * desc.height, 4096u);
    NmGpuAllocation shadow_bo{};
    if (!dev_->backend().alloc_bo(shadow_size, 4096u, false, shadow_bo)) {
        err = "newTextureWithDescriptor: failed to allocate aligned shadow BO";
        return nullptr;
    }
    dev_->note_buffer_alias(false);
    auto tex = std::make_shared<NmMaliTexture>(
        dev_, desc, shadow_bo, true /* owns_alloc */,
        0u, aligned_stride, 0u, 0u,
        shared_from_this(), byte_offset, bytes_per_row, true /* is_shadow */,
        NM_MALI_CSF_TILING_LINEAR, false);
    tex->sync_shadow_in();
    return tex;
}

bool NmMaliBuffer::is_complete() const {
    return !dev_ || dev_->is_buffer_complete(*this);
}

void NmMaliBuffer::wait_until_complete() const {
    if (dev_) dev_->wait_for_buffer(*this);
}

/* ---------------- NmMaliTexture ---------------- */

NmMaliTexture::NmMaliTexture(std::shared_ptr<NmMaliDevice> dev,
                             const NmTextureDescriptor &desc,
                             NmGpuAllocation owned_alloc,
                             bool owns_alloc,
                             uint64_t primary_offset,
                             uint32_t row_stride_bytes,
                             uint64_t stencil_offset,
                             uint32_t stencil_row_stride_bytes,
                             std::shared_ptr<NmMaliBuffer> backing_buf,
                             uint64_t backing_buf_offset,
                             uint32_t backing_buf_row_stride,
                             bool is_shadow_alias,
                             uint32_t tiling,
                             bool memoryless,
                             std::shared_ptr<NmMaliHeap> heap_owner,
                             std::shared_ptr<NmMaliTexture> parent_tex)
    : dev_(std::move(dev)),
      desc_(desc),
      alloc_(owned_alloc),
      owns_alloc_(owns_alloc),
      primary_offset_(primary_offset),
      row_stride_bytes_(row_stride_bytes),
      stencil_offset_(stencil_offset),
      stencil_row_stride_bytes_(stencil_row_stride_bytes),
      backing_buf_(std::move(backing_buf)),
      backing_buf_offset_(backing_buf_offset),
      backing_buf_row_stride_(backing_buf_row_stride),
      is_shadow_alias_(is_shadow_alias),
      tiling_(tiling),
      memoryless_(memoryless),
      heap_owner_(std::move(heap_owner)),
      parent_tex_(std::move(parent_tex)),
      has_swizzle_(desc.has_swizzle) {
    for (int i = 0; i < 4; ++i) swizzle_[i] = desc.swizzle[i];
    if (owns_alloc_ && dev_ && alloc_.handle != 0u && !alloc_.external && !memoryless_) {
        dev_->note_alloc_bytes(alloc_.size_bytes);
    }
}

void NmBindlessSlotGuard::release() noexcept {
    if (kind_ == Kind::None || slot_ == 0u) return;
    const uint32_t s = slot_;
    const Kind k = kind_;
    slot_ = 0u;
    kind_ = Kind::None;
    auto tok = alive_token_.lock();
    if (!tok || !tok->load(std::memory_order_acquire)) {
        return; /* Device bindless heap already torn down: zero UAF! */
    }
    auto dev = dev_weak_.lock();
    if (!dev) {
        return; /* Device destroyed: zero UAF! */
    }
    if (k == Kind::Texture) {
        dev->release_texture_resource_id(s);
    } else if (k == Kind::Sampler) {
        dev->release_sampler_resource_id(s);
    }
}

NmDescSlab::~NmDescSlab() {
    if (backend && bo.handle != 0u) {
        if (auto d = dev_weak.lock()) {
            d->note_free_bytes(bo.size_bytes);
        }
        backend->free_bo(bo);
        bo = {};
    }
}

NmSmallBufSlab::~NmSmallBufSlab() {
    if (backend && bo.handle != 0u) {
        if (auto d = dev_weak.lock()) {
            d->note_free_bytes(bo.size_bytes);
        }
        backend->free_bo(bo);
        bo = {};
    }
}

NmImportedIosurfaceBo::~NmImportedIosurfaceBo() {
    if (auto d = dev_weak.lock()) {
        if (iosurface_id != 0u) d->invalidate_iosurface_seed(iosurface_id);
        if (host_alias_va != 0u) d->forget_iosurface_alias(host_alias_va);
        if (bo.handle != 0u) d->note_free_bytes(bo.size_bytes);
    }
    if (backend && bo.handle != 0u) {
        backend->free_bo(bo);
        bo = {};
    }
    /* Strict VM teardown order: Mali MMU VM_UNMAP + BO_FREE completed BEFORE CFRelease(iosurface)! */
    owner_guard.reset();
}

NmMaliTexture::NmYcbcrShadowBo::~NmYcbcrShadowBo() {
    if (backend && bo.handle != 0u) {
        if (auto d = dev_weak.lock()) {
            d->note_free_bytes(bo.size_bytes);
        }
        backend->free_bo(bo);
        bo = {};
    }
}

NmMaliTexture::~NmMaliTexture() {
    bindless_slot_.store(0u, std::memory_order_release);
    bindless_guard_.release();
    if (owns_alloc_ && dev_ && alloc_.handle != 0u && !alloc_.external && !memoryless_) {
        if (is_iosurface_ && !iosurf_bo_holder_ && !rot_phys_state_) {
            if (iosurface_id_ != 0u) dev_->invalidate_iosurface_seed(iosurface_id_);
            if (host_alias_va_ != 0u) dev_->forget_iosurface_alias(host_alias_va_);
        }
        dev_->note_free_bytes(alloc_.size_bytes);
        dev_->backend().free_bo(alloc_);
    }
}

NmMaliSampler::~NmMaliSampler() {
    bindless_slot_.store(0u, std::memory_order_release);
    bindless_guard_.release();
}

void NmMaliTexture::set_layout_ex(const NmMaliCsfImageLayoutEx &layout_ex) {
    layout_ex_ = layout_ex;
    has_layout_ex_ = true;
}

void NmMaliTexture::set_view_range(uint32_t view_format, bool view_dim_override, uint32_t view_dim,
                                   uint32_t first_level, uint32_t level_count,
                                   uint32_t first_layer, uint32_t layer_count) {
    view_format_ = view_format;
    view_dim_override_ = view_dim_override;
    view_dim_ = view_dim;
    first_level_ = first_level;
    level_count_ = level_count;
    first_layer_ = first_layer;
    layer_count_ = layer_count;
}

void NmMaliTexture::set_swizzle(bool has_swizzle, const uint8_t swizzle[4]) {
    has_swizzle_ = has_swizzle;
    if (swizzle) {
        for (int i = 0; i < 4; ++i) swizzle_[i] = swizzle[i];
    } else {
        swizzle_[0] = NM_MALI_CSF_SWIZZLE_R;
        swizzle_[1] = NM_MALI_CSF_SWIZZLE_G;
        swizzle_[2] = NM_MALI_CSF_SWIZZLE_B;
        swizzle_[3] = NM_MALI_CSF_SWIZZLE_A;
    }
}

void NmMaliTexture::set_shadow_host_surface(uint8_t *host_ptr, uint32_t host_bpr, uint64_t host_plane_bytes) {
    shadow_host_ptr_ = host_ptr;
    shadow_host_bpr_ = host_bpr;
    shadow_host_plane_bytes_ = host_plane_bytes;
}

uint32_t NmMaliTexture::width() const {
    return std::max(1u, desc_.width >> first_level_);
}

uint32_t NmMaliTexture::height() const {
    return std::max(1u, desc_.height >> first_level_);
}

uint32_t NmMaliTexture::depth() const {
    const uint32_t d = desc_.depth ? desc_.depth : 1u;
    return (desc_.tex_dim == NM_MALI_CSF_TEX_3D) ? std::max(1u, d >> first_level_) : 1u;
}

uint32_t NmMaliTexture::mipmap_level_count() const {
    const uint32_t base_m = desc_.mipmap_levels ? desc_.mipmap_levels : 1u;
    return level_count_ ? level_count_ : (base_m > first_level_ ? (base_m - first_level_) : 1u);
}

uint32_t NmMaliTexture::array_length() const {
    const uint32_t base_a = desc_.array_length ? desc_.array_length
        : ((desc_.tex_dim == NM_MALI_CSF_TEX_CUBE) ? 6u : 1u);
    return layer_count_ ? layer_count_ : (base_a > first_layer_ ? (base_a - first_layer_) : 1u);
}

uint64_t NmMaliTexture::mip_byte_offset(uint32_t level, uint32_t slice) const {
    const uint32_t abs_lvl = first_level_ + level;
    const uint32_t abs_slice = first_layer_ + slice;
    if (has_layout_ex_ && abs_lvl < layout_ex_.mip_levels && abs_lvl < NM_MALI_CSF_MAX_MIP_LEVELS) {
        if (desc_.tex_dim == NM_MALI_CSF_TEX_3D) {
            return primary_offset_ + layout_ex_.mips[abs_lvl].offset_bytes +
                   uint64_t(abs_slice) * layout_ex_.mips[abs_lvl].surface_stride_bytes;
        }
        return primary_offset_ + uint64_t(abs_slice) * layout_ex_.array_stride_bytes +
               layout_ex_.mips[abs_lvl].offset_bytes;
    }
    return primary_offset_;
}

uint64_t NmMaliTexture::mip_gpu_va(uint32_t level, uint32_t slice) const {
    if (memoryless_) return 0u;
    return alloc_.gpu_va + mip_byte_offset(level, slice);
}

uint32_t NmMaliTexture::mip_row_stride_bytes(uint32_t level) const {
    const uint32_t abs_lvl = first_level_ + level;
    if (has_layout_ex_ && abs_lvl < layout_ex_.mip_levels && abs_lvl < NM_MALI_CSF_MAX_MIP_LEVELS) {
        return layout_ex_.mips[abs_lvl].row_stride_bytes;
    }
    return row_stride_bytes_;
}

NmMaliCsfTextureBinding NmMaliTexture::fill_csf_binding(uint32_t slot, bool is_storage,
                                                        bool also_storage_table1) const {
    NmMaliCsfTextureBinding tb{};
    tb.tex_index = slot;
    tb.gpu_va = gpu_va();
    tb.width = desc_.width;
    tb.height = desc_.height;
    const uint32_t base_m = desc_.mipmap_levels ? desc_.mipmap_levels : 1u;
    const uint32_t base_a = desc_.array_length ? desc_.array_length
        : ((desc_.tex_dim == NM_MALI_CSF_TEX_CUBE) ? 6u : 1u);
    const bool is_simple_2d =
        (desc_.tex_dim == NM_MALI_CSF_TEX_2D) && (base_m == 1u) && (base_a == 1u) &&
        (desc_.depth <= 1u) && (sample_count() == 1u);
    tb.row_stride_bytes = is_simple_2d ? row_stride_bytes_ : 0u;
    tb.format = is_dual_plane_ds(desc_.format)
                    ? static_cast<uint32_t>(NM_MALI_CSF_FMT_DEPTH32_FLOAT)
                    : desc_.format;
    tb.byte_offset = primary_offset_;
    tb.tiling = tiling_;
    tb.is_storage = is_storage;
    tb.tex_dim = desc_.tex_dim;
    tb.depth = desc_.depth ? desc_.depth : 1u;
    tb.array_size = base_a;
    tb.mipmap_levels = base_m;
    tb.view_format = view_format_;
    tb.view_dim_override = view_dim_override_;
    tb.view_dim = view_dim_;
    tb.first_level = first_level_;
    tb.level_count = level_count_;
    tb.first_layer = first_layer_;
    tb.layer_count = layer_count_;
    tb.nr_samples = sample_count();
    tb.has_swizzle = has_swizzle_;
    for (int i = 0; i < 4; ++i) tb.swizzle[i] = swizzle_[i];
    tb.also_storage_table1 = also_storage_table1;
    return tb;
}

std::shared_ptr<NmMaliTexture> NmMaliTexture::new_texture_view(uint32_t pixel_format, std::string &err) {
    return new_texture_view(pixel_format, tex_dim(), 0u, mipmap_level_count(), 0u, array_length(), err);
}

std::shared_ptr<NmMaliTexture> NmMaliTexture::new_texture_view(uint32_t pixel_format,
                                                               uint32_t target_dim,
                                                               uint32_t rel_first_level,
                                                               uint32_t req_level_count,
                                                               uint32_t rel_first_layer,
                                                               uint32_t req_layer_count,
                                                               std::string &err,
                                                               bool apply_swizzle,
                                                               const uint8_t *view_swizzle) {
    const uint32_t cur_mips = mipmap_level_count();
    const uint32_t cur_layers = array_length();
    if (rel_first_level >= cur_mips) {
        err = "newTextureView: level range out of bounds";
        return nullptr;
    }
    const uint32_t eff_lc = req_level_count ? req_level_count : (cur_mips - rel_first_level);
    if (eff_lc == 0u || rel_first_level + eff_lc > cur_mips) {
        err = "newTextureView: level count out of bounds";
        return nullptr;
    }
    if (rel_first_layer >= cur_layers) {
        err = "newTextureView: slice range out of bounds";
        return nullptr;
    }
    const uint32_t eff_sc = req_layer_count ? req_layer_count : (cur_layers - rel_first_layer);
    if (eff_sc == 0u || rel_first_layer + eff_sc > cur_layers) {
        err = "newTextureView: slice count out of bounds";
        return nullptr;
    }
    if (target_dim == NM_MALI_CSF_TEX_CUBE && (eff_sc % 6u) != 0u) {
        err = "newTextureView: cube view slice count must be multiple of 6";
        return nullptr;
    }

    /* Special case: X32_STENCIL8 / STENCIL8 view over dual-plane Depth32F_Stencil8 / Depth24_Stencil8! */
    if (is_dual_plane_ds(desc_.format) &&
        (pixel_format == NM_MALI_CSF_FMT_X32_STENCIL8 || pixel_format == NM_MALI_CSF_FMT_STENCIL8)) {
        NmTextureDescriptor sdesc = desc_;
        sdesc.format = NM_MALI_CSF_FMT_STENCIL8;
        auto view = std::make_shared<NmMaliTexture>(
            dev_, sdesc, alloc_, false,
            stencil_offset_, stencil_row_stride_bytes_, 0u, 0u,
            backing_buf_, backing_buf_offset_, backing_buf_row_stride_, is_shadow_alias_,
            tiling_, memoryless_, heap_owner_, shared_from_this());
        view->set_view_range(pixel_format, target_dim != desc_.tex_dim, target_dim,
                             first_level_ + rel_first_level, eff_lc,
                             first_layer_ + rel_first_layer, eff_sc);
        return view;
    }

    uint32_t new_bw = 0u, new_bh = 0u, new_bb = 0u;
    uint32_t cur_bw = 0u, cur_bh = 0u, cur_bb = 0u;
    if (!nm_mali_csf_format_block_info(pixel_format, &new_bw, &new_bh, &new_bb)) {
        err = "newTextureView: unsupported target pixel format";
        return nullptr;
    }
    const uint32_t base_fmt = is_dual_plane_ds(desc_.format)
                                  ? static_cast<uint32_t>(NM_MALI_CSF_FMT_DEPTH32_FLOAT)
                                  : desc_.format;
    if (nm_mali_csf_format_block_info(base_fmt, &cur_bw, &cur_bh, &cur_bb)) {
        if (new_bb != cur_bb || (nm_mali_csf_format_is_compressed(pixel_format) &&
                                 (new_bw != cur_bw || new_bh != cur_bh))) {
            err = "newTextureView: incompatible pixel format block size";
            return nullptr;
        }
    }

    auto view = std::make_shared<NmMaliTexture>(
        dev_, desc_, alloc_, false /* owns_alloc */,
        primary_offset_, row_stride_bytes_, stencil_offset_, stencil_row_stride_bytes_,
        backing_buf_, backing_buf_offset_, backing_buf_row_stride_, is_shadow_alias_,
        tiling_, memoryless_, heap_owner_, shared_from_this());
    if (has_layout_ex_) view->set_layout_ex(layout_ex_);
    view->set_view_range(pixel_format, target_dim != desc_.tex_dim, target_dim,
                         first_level_ + rel_first_level, eff_lc,
                         first_layer_ + rel_first_layer, eff_sc);
    if (apply_swizzle && view_swizzle) {
        uint8_t composed[4] = {};
        const uint8_t parent_sw[4] = {
            has_swizzle_ ? swizzle_[0] : static_cast<uint8_t>(NM_MALI_CSF_SWIZZLE_R),
            has_swizzle_ ? swizzle_[1] : static_cast<uint8_t>(NM_MALI_CSF_SWIZZLE_G),
            has_swizzle_ ? swizzle_[2] : static_cast<uint8_t>(NM_MALI_CSF_SWIZZLE_B),
            has_swizzle_ ? swizzle_[3] : static_cast<uint8_t>(NM_MALI_CSF_SWIZZLE_A),
        };
        for (int c = 0; c < 4; ++c) {
            const uint8_t ch = view_swizzle[c];
            if (ch == NM_MALI_CSF_SWIZZLE_ZERO || ch == NM_MALI_CSF_SWIZZLE_ONE) {
                composed[c] = ch;
            } else if (ch >= NM_MALI_CSF_SWIZZLE_R && ch <= NM_MALI_CSF_SWIZZLE_A) {
                composed[c] = parent_sw[ch - NM_MALI_CSF_SWIZZLE_R];
            } else {
                composed[c] = parent_sw[c];
            }
        }
        const bool non_ident = (composed[0] != NM_MALI_CSF_SWIZZLE_R) ||
                               (composed[1] != NM_MALI_CSF_SWIZZLE_G) ||
                               (composed[2] != NM_MALI_CSF_SWIZZLE_B) ||
                               (composed[3] != NM_MALI_CSF_SWIZZLE_A);
        view->set_swizzle(non_ident, composed);
    } else if (has_swizzle_) {
        view->set_swizzle(true, swizzle_);
    }
    if (shadow_host_ptr_) {
        view->set_shadow_host_surface(shadow_host_ptr_, shadow_host_bpr_, shadow_host_plane_bytes_);
    }
    if (rot_phys_state_) {
        view->set_rotated_phys_state(rot_phys_state_);
    }
    if (is_iosurface_) {
        view->configure_iosurface(iosurface_id_, host_alias_va_, seed_reader_, is_scanout_);
    }
    if (ycbcr_source_) {
        view->attach_ycbcr_source(ycbcr_source_);
    }
    if (surface_use_hooks_) {
        view->set_surface_use_hooks(surface_use_hooks_);
    }
    return view;
}

bool NmMaliTexture::has_depth_plane() const {
    const uint32_t f = format();
    return f == NM_MALI_CSF_FMT_DEPTH32_FLOAT ||
           f == NM_MALI_CSF_FMT_DEPTH16_UNORM ||
           is_dual_plane_ds(f);
}

bool NmMaliTexture::has_stencil_plane() const {
    const uint32_t f = format();
    return f == NM_MALI_CSF_FMT_STENCIL8 ||
           f == NM_MALI_CSF_FMT_X32_STENCIL8 ||
           is_dual_plane_ds(f);
}

uint64_t NmMaliTexture::depth_gpu_va() const {
    if (!has_depth_plane() || memoryless_) return 0u;
    return alloc_.gpu_va + primary_offset_;
}

uint32_t NmMaliTexture::depth_row_stride_bytes() const {
    return (has_depth_plane() && !memoryless_) ? row_stride_bytes_ : 0u;
}

uint64_t NmMaliTexture::stencil_gpu_va() const {
    if (memoryless_) return 0u;
    const uint32_t f = format();
    if (f == NM_MALI_CSF_FMT_STENCIL8 || f == NM_MALI_CSF_FMT_X32_STENCIL8) return alloc_.gpu_va + primary_offset_;
    if (is_dual_plane_ds(f)) return alloc_.gpu_va + stencil_offset_;
    return 0u;
}

uint32_t NmMaliTexture::stencil_row_stride_bytes() const {
    if (memoryless_) return 0u;
    const uint32_t f = format();
    if (f == NM_MALI_CSF_FMT_STENCIL8 || f == NM_MALI_CSF_FMT_X32_STENCIL8) return row_stride_bytes_;
    if (is_dual_plane_ds(f)) return stencil_row_stride_bytes_;
    return 0u;
}

void NmMaliTexture::configure_iosurface(uint32_t surface_id,
                                        uint64_t host_alias_va,
                                        std::function<uint32_t()> seed_reader,
                                        bool is_scanout) {
    is_iosurface_ = true;
    iosurface_id_ = surface_id;
    host_alias_va_ = host_alias_va;
    seed_reader_ = std::move(seed_reader);
    is_scanout_ = is_scanout;
    last_synced_seed_ = 0u;
    has_synced_once_ = false;
}

bool NmMaliTexture::sync_ycbcr_if_dirty(bool force) {
    if (!ycbcr_source_ || !dev_ || memoryless_ || !alloc_.cpu_ptr) return false;
    if (parent_tex_ && parent_tex_->is_ycbcr_shadow()) {
        return parent_tex_->sync_ycbcr_if_dirty(force);
    }
    auto sbo = ycbcr_source_->shadow_bo;
    std::mutex &mu = sbo ? sbo->conv_mu : ycbcr_source_->conv_mu;
    uint32_t &last_seed_ref = sbo ? sbo->last_seed : ycbcr_source_->last_seed;
    bool &has_conv_ref = sbo ? sbo->has_converted : ycbcr_source_->has_converted;

    std::lock_guard<std::mutex> lk(mu);
    const uint32_t cur_seed = seed_reader_ ? seed_reader_() : 0u;
    if (!force && has_conv_ref && cur_seed == last_seed_ref) {
        dev_->note_ycbcr_conversion(false);
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    NmYcbcrLockedPlanes lp{};
    if (!ycbcr_source_->lock_planes || !ycbcr_source_->lock_planes(lp)) {
        return false;
    }
    const bool ok = nm_mali_ycbcr_convert_2plane(
        ycbcr_source_->spec, ycbcr_source_->matrix, ycbcr_source_->full_range,
        desc_.width, desc_.height, lp,
        alloc_.cpu_ptr + primary_offset_, row_stride_bytes_);
    if (ycbcr_source_->unlock_planes) ycbcr_source_->unlock_planes();
    if (!ok) return false;
    const uint64_t dirty_bytes = std::min<uint64_t>(
        uint64_t(row_stride_bytes_) * desc_.height,
        alloc_.size_bytes > primary_offset_ ? (alloc_.size_bytes - primary_offset_) : 0u);
    if (dirty_bytes > 0u) {
        (void)dev_->backend().sync_cpu_to_gpu(alloc_, primary_offset_, dirty_bytes);
    }
    const uint64_t dt_us = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - t0).count());
    last_seed_ref = cur_seed;
    has_conv_ref = true;
    ycbcr_source_->last_seed = cur_seed;
    ycbcr_source_->has_converted = true;
    last_synced_seed_ = cur_seed;
    has_synced_once_ = true;
    dev_->note_ycbcr_conversion(true, dt_us);
    return true;
}

bool NmMaliTexture::sync_iosurface_if_dirty() {
    if (!is_iosurface_ || !dev_ || memoryless_ || alloc_.handle == 0u) return false;
    if (ycbcr_source_) {
        (void)sync_ycbcr_if_dirty(false);
        return false; /* Backed by private GPU BO synced via sync_cpu_to_gpu; no host alias flush */
    }
    const uint32_t cur_seed = seed_reader_ ? seed_reader_() : 0u;
    bool is_dirty = false;
    if (iosurface_id_ != 0u) {
        /* Phase 5 P5-4: Share cleaned IOSurface seed state across all newTextureViewWithPixelFormat views! */
        is_dirty = dev_->check_and_mark_iosurface_seed(iosurface_id_, cur_seed);
    } else {
        is_dirty = (!has_synced_once_ || cur_seed != last_synced_seed_);
    }
    if (!is_dirty) {
        /* Unchanged static IOSurface: skip redundant dc cvac kernel call! */
        dev_->note_iosurface_sync(false);
        return false;
    }
    /* When backend handles pre-GPU IOSurface sync natively (XringMaliLiveBackend: selector 26 +
     * 4-worker syncAllHostImportedBos), do NOT issue a duplicate single-threaded BO_CPU_SYNC (dc civac)! */
    if (!dev_->backend().backend_handles_iosurface_pre_sync()) {
        const uint64_t dirty_bytes = std::min<uint64_t>(
            uint64_t(row_stride_bytes_) * desc_.height,
            alloc_.size_bytes > primary_offset_ ? (alloc_.size_bytes - primary_offset_) : 0u);
        if (dirty_bytes > 0u) {
            (void)dev_->backend().sync_cpu_to_gpu(alloc_, primary_offset_, dirty_bytes);
        }
    }
    last_synced_seed_ = cur_seed;
    has_synced_once_ = true;
    dev_->note_iosurface_sync(true);
    return true;
}

void NmMaliTexture::sync_iosurface_for_bindless_if_dirty() {
    if (!is_iosurface_ || !dev_ || memoryless_ || alloc_.handle == 0u) return;
    if (!sync_iosurface_if_dirty()) return;
    if (host_alias_va_ != 0u && dev_->backend().backend_handles_iosurface_pre_sync()) {
        const uint64_t alias = host_alias_va_;
        (void)dev_->backend().sync_dirty_aliases(&alias, 1u);
    }
}

void NmMaliTexture::mark_gpu_wrote_iosurface() {
    if (!is_iosurface_) return;
    if (dev_ && iosurface_id_ != 0u) {
        dev_->invalidate_iosurface_seed(iosurface_id_);
        (void)dev_->bump_iosurface_gpu_write_gen(iosurface_id_);
    }
    if (seed_reader_) last_synced_seed_ = seed_reader_();
    has_synced_once_ = true;
}

bool NmMaliTexture::has_gpu_rot_backing() const {
    return desc_.rotation != 0u && rot_phys_state_ && rot_phys_state_->phys_bo &&
           rot_phys_state_->phys_bo->bo.gpu_va != 0u;
}

bool NmMaliTexture::needs_gpu_rot_in(bool &out_dirty_alias) {
    out_dirty_alias = false;
    if (!has_gpu_rot_backing()) return false;
    auto &st = *rot_phys_state_;
    const uint32_t cur_seed = seed_reader_ ? seed_reader_() : 0u;
    const uint64_t cur_gen = (dev_ && iosurface_id_ != 0u) ? dev_->get_iosurface_gpu_write_gen(iosurface_id_) : 0u;
    const bool seed_changed = !st.has_gpu_written.load(std::memory_order_acquire) ||
                              (seed_reader_ && cur_seed != st.last_gpu_written_seed.load(std::memory_order_acquire));
    const bool other_gpu_wrote = (cur_gen != 0u && cur_gen != st.last_gpu_write_gen.load(std::memory_order_acquire));
    if (!st.needs_in.load(std::memory_order_acquire) && !seed_changed && !other_gpu_wrote) {
        return false;
    }
    if (seed_changed) {
        out_dirty_alias = sync_iosurface_if_dirty();
    }
    return true;
}

void NmMaliTexture::mark_gpu_rot_synced_in() {
    if (!rot_phys_state_) return;
    rot_phys_state_->needs_in.store(false, std::memory_order_release);
    if (seed_reader_) {
        rot_phys_state_->last_gpu_written_seed.store(seed_reader_(), std::memory_order_release);
    }
    if (dev_ && iosurface_id_ != 0u) {
        rot_phys_state_->last_gpu_write_gen.store(dev_->get_iosurface_gpu_write_gen(iosurface_id_),
                                                  std::memory_order_release);
    }
    rot_phys_state_->has_gpu_written.store(true, std::memory_order_release);
}

void NmMaliTexture::mark_gpu_rot_written() {
    if (!is_iosurface_) return;
    uint64_t gen = 0u;
    if (dev_ && iosurface_id_ != 0u) {
        dev_->invalidate_iosurface_seed(iosurface_id_);
        gen = dev_->bump_iosurface_gpu_write_gen(iosurface_id_);
    }
    const uint32_t cur_seed = seed_reader_ ? seed_reader_() : 0u;
    last_synced_seed_ = cur_seed;
    has_synced_once_ = true;
    if (rot_phys_state_) {
        rot_phys_state_->last_gpu_written_seed.store(cur_seed, std::memory_order_release);
        rot_phys_state_->last_gpu_write_gen.store(gen, std::memory_order_release);
        rot_phys_state_->has_gpu_written.store(true, std::memory_order_release);
        rot_phys_state_->needs_in.store(false, std::memory_order_release);
    }
}

namespace {

/* Wave 2.9q: Cache-tiled, strictly bounds-checked CPU rotation transfer between physical IOSurface
 * (phys_w x phys_h, stride host_bpr, bound host_avail) and logical shadow BO (tex_w x tex_h, stride
 * bo_bpr, bound bo_avail). Exact pixel bijection matching QuartzCore 24A446 & nm_rot_2d_u32! */
void cpu_copy_rotated_surface(uint8_t rotation,
                              bool to_phys,
                              uint32_t tex_w,
                              uint32_t tex_h,
                              uint32_t bpp,
                              uint8_t *bo_base,
                              uint32_t bo_bpr,
                              uint64_t bo_avail,
                              uint8_t *host_base,
                              uint32_t host_bpr,
                              uint64_t host_avail) noexcept {
    if (!bo_base || !host_base || tex_w == 0u || tex_h == 0u || bpp == 0u ||
        bo_bpr == 0u || host_bpr == 0u) {
        return;
    }
    const bool transposed = (rotation == 1u || rotation == 3u);
    const uint32_t phys_w = transposed ? tex_h : tex_w;
    const uint32_t phys_h = transposed ? tex_w : tex_h;
    const uint64_t bo_row_bytes = uint64_t(tex_w) * bpp;
    const uint64_t phys_row_bytes = uint64_t(phys_w) * bpp;
    if (uint64_t(bo_bpr) < bo_row_bytes || uint64_t(host_bpr) < phys_row_bytes) return;
    const uint64_t bo_need = (tex_h > 1u ? uint64_t(bo_bpr) * (tex_h - 1u) : 0u) + bo_row_bytes;
    const uint64_t phys_need = (phys_h > 1u ? uint64_t(host_bpr) * (phys_h - 1u) : 0u) + phys_row_bytes;
    if (bo_need > bo_avail || phys_need > host_avail) return;

    if (rotation == 2u) {
        for (uint32_t sy = 0u; sy < phys_h; ++sy) {
            const uint32_t ty = (tex_h - 1u) - sy;
            uint8_t *hrow = host_base + uint64_t(sy) * host_bpr;
            uint8_t *brow = bo_base + uint64_t(ty) * bo_bpr;
            if (bpp == 4u) {
                auto *hp = reinterpret_cast<uint32_t *>(hrow);
                auto *bp = reinterpret_cast<uint32_t *>(brow);
                if (to_phys) {
                    for (uint32_t sx = 0u; sx < phys_w; ++sx) hp[sx] = bp[(tex_w - 1u) - sx];
                } else {
                    for (uint32_t sx = 0u; sx < phys_w; ++sx) bp[(tex_w - 1u) - sx] = hp[sx];
                }
            } else {
                for (uint32_t sx = 0u; sx < phys_w; ++sx) {
                    const uint32_t tx = (tex_w - 1u) - sx;
                    if (to_phys) {
                        std::memcpy(hrow + uint64_t(sx) * bpp, brow + uint64_t(tx) * bpp, bpp);
                    } else {
                        std::memcpy(brow + uint64_t(tx) * bpp, hrow + uint64_t(sx) * bpp, bpp);
                    }
                }
            }
        }
        return;
    }

    /* 16x16 cache-tiled transpose for rotation == 3 (QuartzCore Portrait) and rotation == 1 */
    constexpr uint32_t kTile = 16u;
    const bool rot3 = (rotation == 3u);
    if (bpp == 4u) {
        alignas(64) uint32_t tile[kTile][kTile];
        if (to_phys) {
            /* Sequential-read WC shadow BO (ty outer, tx inner) -> L1 tile -> sequential-write WB IOSurface! */
            for (uint32_t ty0 = 0u; ty0 < tex_h; ty0 += kTile) {
                const uint32_t th = std::min(kTile, tex_h - ty0);
                for (uint32_t tx0 = 0u; tx0 < tex_w; tx0 += kTile) {
                    const uint32_t tw = std::min(kTile, tex_w - tx0);
                    for (uint32_t j = 0u; j < th; ++j) {
                        const uint8_t *src_row = bo_base + uint64_t(ty0 + j) * bo_bpr + uint64_t(tx0) * 4u;
                        std::memcpy(tile[j], src_row, size_t(tw) * 4u);
                    }
                    if (rot3) {
                        /* phys[sy = (tex_w - 1) - tx][sx = ty] = tex[ty][tx] */
                        for (uint32_t i = 0u; i < tw; ++i) {
                            const uint32_t sy = (tex_w - 1u) - (tx0 + i);
                            uint8_t *dst_row = host_base + uint64_t(sy) * host_bpr + uint64_t(ty0) * 4u;
                            uint32_t out_row[kTile];
                            for (uint32_t j = 0u; j < th; ++j) out_row[j] = tile[j][i];
                            std::memcpy(dst_row, out_row, size_t(th) * 4u);
                        }
                    } else {
                        /* rot1: phys[sy = tx][sx = (tex_h - 1) - ty] = tex[ty][tx] */
                        for (uint32_t i = 0u; i < tw; ++i) {
                            const uint32_t sy = tx0 + i;
                            const uint32_t sx_start = (tex_h - 1u) - (ty0 + th - 1u);
                            uint8_t *dst_row = host_base + uint64_t(sy) * host_bpr + uint64_t(sx_start) * 4u;
                            uint32_t out_row[kTile];
                            for (uint32_t j = 0u; j < th; ++j) out_row[j] = tile[(th - 1u) - j][i];
                            std::memcpy(dst_row, out_row, size_t(th) * 4u);
                        }
                    }
                }
            }
        } else {
            /* Sequential-read WB IOSurface -> L1 tile -> sequential-write WC shadow BO! */
            for (uint32_t sy0 = 0u; sy0 < phys_h; sy0 += kTile) {
                const uint32_t sh = std::min(kTile, phys_h - sy0);
                for (uint32_t sx0 = 0u; sx0 < phys_w; sx0 += kTile) {
                    const uint32_t sw = std::min(kTile, phys_w - sx0);
                    for (uint32_t j = 0u; j < sh; ++j) {
                        const uint8_t *src_row = host_base + uint64_t(sy0 + j) * host_bpr + uint64_t(sx0) * 4u;
                        std::memcpy(tile[j], src_row, size_t(sw) * 4u);
                    }
                    if (rot3) {
                        /* tex[ty = sx][tx = (tex_w - 1) - sy] = phys[sy][sx] */
                        const uint32_t tx_start = (tex_w - 1u) - (sy0 + sh - 1u);
                        for (uint32_t i = 0u; i < sw; ++i) {
                            const uint32_t ty = sx0 + i;
                            uint8_t *dst_row = bo_base + uint64_t(ty) * bo_bpr + uint64_t(tx_start) * 4u;
                            uint32_t out_row[kTile];
                            for (uint32_t j = 0u; j < sh; ++j) out_row[j] = tile[(sh - 1u) - j][i];
                            std::memcpy(dst_row, out_row, size_t(sh) * 4u);
                        }
                    } else {
                        /* rot1: tex[ty = (tex_h - 1) - sx][tx = sy] = phys[sy][sx] */
                        for (uint32_t i = 0u; i < sw; ++i) {
                            const uint32_t ty = (tex_h - 1u) - (sx0 + i);
                            uint8_t *dst_row = bo_base + uint64_t(ty) * bo_bpr + uint64_t(sy0) * 4u;
                            uint32_t out_row[kTile];
                            for (uint32_t j = 0u; j < sh; ++j) out_row[j] = tile[j][i];
                            std::memcpy(dst_row, out_row, size_t(sh) * 4u);
                        }
                    }
                }
            }
        }
        return;
    }

    /* Generic bpp (1, 2, 8, 16 bytes/pixel) tiled transpose */
    for (uint32_t sy0 = 0u; sy0 < phys_h; sy0 += kTile) {
        const uint32_t sh = std::min(kTile, phys_h - sy0);
        for (uint32_t sx0 = 0u; sx0 < phys_w; sx0 += kTile) {
            const uint32_t sw = std::min(kTile, phys_w - sx0);
            for (uint32_t j = 0u; j < sh; ++j) {
                const uint32_t sy = sy0 + j;
                for (uint32_t i = 0u; i < sw; ++i) {
                    const uint32_t sx = sx0 + i;
                    const uint32_t tx = rot3 ? ((tex_w - 1u) - sy) : sy;
                    const uint32_t ty = rot3 ? sx : ((tex_h - 1u) - sx);
                    uint8_t *hp = host_base + uint64_t(sy) * host_bpr + uint64_t(sx) * bpp;
                    uint8_t *bp = bo_base + uint64_t(ty) * bo_bpr + uint64_t(tx) * bpp;
                    if (to_phys) std::memcpy(hp, bp, bpp);
                    else std::memcpy(bp, hp, bpp);
                }
            }
        }
    }
}

} // namespace

void NmMaliTexture::sync_shadow_in() {
    if (!is_shadow_alias_ || !alloc_.cpu_ptr || primary_offset_ >= alloc_.size_bytes) return;
    const uint8_t *src = nullptr;
    uint32_t src_bpr = 0u;
    uint64_t host_avail = 0u;
    if (backing_buf_ && backing_buf_->contents()) {
        if (backing_buf_offset_ >= backing_buf_->length()) return;
        src = backing_buf_->contents() + backing_buf_offset_;
        src_bpr = backing_buf_row_stride_;
        host_avail = backing_buf_->length() - backing_buf_offset_;
    } else if (shadow_host_ptr_) {
        src = shadow_host_ptr_;
        src_bpr = shadow_host_bpr_;
        host_avail = shadow_host_plane_bytes_;
    } else {
        return;
    }
    const uint32_t bpp = primary_plane_bpp(desc_.format);
    if (bpp == 0u || src_bpr == 0u || host_avail == 0u || row_stride_bytes_ == 0u) return;
    const uint64_t bo_avail = alloc_.size_bytes - primary_offset_;
    uint8_t *dst = alloc_.cpu_ptr + primary_offset_;

    if (desc_.rotation != 0u) {
        cpu_copy_rotated_surface(desc_.rotation, /*to_phys=*/false,
                                 desc_.width, desc_.height, bpp,
                                 dst, row_stride_bytes_, bo_avail,
                                 const_cast<uint8_t *>(src), src_bpr, host_avail);
        if (rot_phys_state_) rot_phys_state_->needs_in.store(false, std::memory_order_release);
    } else {
        const uint64_t row_bytes64 = std::min<uint64_t>(uint64_t(desc_.width) * bpp, uint64_t(src_bpr));
        const uint64_t copy_bytes64 = std::min<uint64_t>(row_bytes64, uint64_t(row_stride_bytes_));
        if (copy_bytes64 == 0u) return;
        const size_t row_bytes = static_cast<size_t>(copy_bytes64);
        for (uint32_t y = 0u; y < desc_.height; ++y) {
            const uint64_t src_off = uint64_t(y) * src_bpr;
            const uint64_t dst_off = uint64_t(y) * row_stride_bytes_;
            if (src_off >= host_avail || dst_off >= bo_avail) break;
            const size_t clamped = static_cast<size_t>(
                std::min<uint64_t>(row_bytes, std::min<uint64_t>(host_avail - src_off, bo_avail - dst_off)));
            if (clamped == 0u) break;
            std::memcpy(dst + dst_off, src + src_off, clamped);
        }
    }
    const uint64_t sync_bytes = std::min<uint64_t>(uint64_t(row_stride_bytes_) * desc_.height, bo_avail);
    if (sync_bytes > 0u) {
        (void)dev_->backend().sync_cpu_to_gpu(alloc_, primary_offset_, sync_bytes);
    }
}

void NmMaliTexture::sync_shadow_out() {
    if (!is_shadow_alias_ || !alloc_.cpu_ptr || primary_offset_ >= alloc_.size_bytes) return;
    uint8_t *dst = nullptr;
    uint32_t dst_bpr = 0u;
    uint64_t host_avail = 0u;
    bool is_host_iosurf = false;
    if (backing_buf_ && backing_buf_->contents()) {
        if (backing_buf_offset_ >= backing_buf_->length()) return;
        dst = backing_buf_->contents() + backing_buf_offset_;
        dst_bpr = backing_buf_row_stride_;
        host_avail = backing_buf_->length() - backing_buf_offset_;
    } else if (shadow_host_ptr_) {
        dst = shadow_host_ptr_;
        dst_bpr = shadow_host_bpr_;
        host_avail = shadow_host_plane_bytes_;
        is_host_iosurf = true;
    } else {
        return;
    }
    const uint32_t bpp = primary_plane_bpp(desc_.format);
    if (bpp == 0u || dst_bpr == 0u || host_avail == 0u || row_stride_bytes_ == 0u) return;
    const uint64_t bo_avail = alloc_.size_bytes - primary_offset_;
    const uint64_t sync_bytes = std::min<uint64_t>(uint64_t(row_stride_bytes_) * desc_.height, bo_avail);
    if (sync_bytes > 0u) {
        (void)dev_->backend().sync_gpu_to_cpu(alloc_, primary_offset_, sync_bytes);
    }
    uint8_t *src = alloc_.cpu_ptr + primary_offset_;
    uint64_t written_span = 0u;

    if (desc_.rotation != 0u) {
        cpu_copy_rotated_surface(desc_.rotation, /*to_phys=*/true,
                                 desc_.width, desc_.height, bpp,
                                 src, row_stride_bytes_, bo_avail,
                                 dst, dst_bpr, host_avail);
        const bool transposed = (desc_.rotation == 1u || desc_.rotation == 3u);
        const uint32_t phys_w = transposed ? desc_.height : desc_.width;
        const uint32_t phys_h = transposed ? desc_.width : desc_.height;
        written_span = std::min<uint64_t>(
            host_avail,
            (phys_h > 1u ? uint64_t(dst_bpr) * (phys_h - 1u) : 0u) + uint64_t(phys_w) * bpp);
        if (rot_phys_state_) rot_phys_state_->needs_in.store(false, std::memory_order_release);
    } else {
        const uint64_t row_bytes64 = std::min<uint64_t>(uint64_t(desc_.width) * bpp, uint64_t(dst_bpr));
        const uint64_t copy_bytes64 = std::min<uint64_t>(row_bytes64, uint64_t(row_stride_bytes_));
        if (copy_bytes64 == 0u) return;
        const size_t row_bytes = static_cast<size_t>(copy_bytes64);
        for (uint32_t y = 0u; y < desc_.height; ++y) {
            const uint64_t src_off = uint64_t(y) * row_stride_bytes_;
            const uint64_t dst_off = uint64_t(y) * dst_bpr;
            if (src_off >= bo_avail || dst_off >= host_avail) break;
            const size_t clamped = static_cast<size_t>(
                std::min<uint64_t>(row_bytes, std::min<uint64_t>(bo_avail - src_off, host_avail - dst_off)));
            if (clamped == 0u) break;
            std::memcpy(dst + dst_off, src + src_off, clamped);
            written_span = std::max(written_span, dst_off + clamped);
        }
    }
#if defined(__APPLE__)
    /* On COHERENCY_NONE Mali / DPU RCH9, clean CPU WB lines to PoC after CPU shadow writeback! */
    if (is_host_iosurf && written_span > 0u) {
        sys_dcache_flush(dst, static_cast<size_t>(written_span));
    }
#else
    (void)is_host_iosurf;
    (void)written_span;
#endif
}

bool NmMaliTexture::is_complete() const {
    return !dev_ || dev_->is_texture_complete(*this);
}

void NmMaliTexture::wait_until_complete() const {
    if (dev_) dev_->wait_for_texture(*this);
}

bool NmMaliTexture::replace_region(uint32_t x, uint32_t y, uint32_t w, uint32_t h,
                                   const void *src, uint32_t src_bytes_per_row) {
    return replace_region_ex(x, y, 0u, w, h, 1u, 0u, 0u, src, src_bytes_per_row, 0u);
}

bool NmMaliTexture::replace_region_ex(uint32_t x, uint32_t y, uint32_t z,
                                      uint32_t w, uint32_t h, uint32_t d,
                                      uint32_t level, uint32_t slice,
                                      const void *src, uint32_t src_bytes_per_row,
                                      uint32_t src_bytes_per_image) {
    if (memoryless_ || is_afbc() || !src || !alloc_.cpu_ptr || w == 0u || h == 0u || d == 0u) {
        return false;
    }
    if (level >= mipmap_level_count() || slice >= array_length()) return false;
    const uint32_t mip_w = std::max(1u, width() >> level);
    const uint32_t mip_h = std::max(1u, height() >> level);
    const uint32_t mip_d = (desc_.tex_dim == NM_MALI_CSF_TEX_3D) ? std::max(1u, depth() >> level) : 1u;
    if (x > mip_w || w > mip_w - x || y > mip_h || h > mip_h - y || z > mip_d || d > mip_d - z) return false;

    uint32_t bw = 1u, bh = 1u, bb = 0u;
    const uint32_t eff_fmt = is_dual_plane_ds(format())
                                 ? static_cast<uint32_t>(NM_MALI_CSF_FMT_DEPTH32_FLOAT)
                                 : format();
    if (!nm_mali_csf_format_block_info(eff_fmt, &bw, &bh, &bb) || bb == 0u) return false;
    const uint32_t bx = x / bw;
    const uint32_t by = y / bh;
    const uint32_t blocks_x = (w + bw - 1u) / bw;
    const uint32_t blocks_y = (h + bh - 1u) / bh;
    const uint64_t copy_row_bytes64 = uint64_t(blocks_x) * bb;
    if (copy_row_bytes64 == 0u || copy_row_bytes64 > UINT32_MAX) return false;
    const size_t copy_row_bytes = static_cast<size_t>(copy_row_bytes64);
    const uint32_t eff_src_bpr = src_bytes_per_row ? src_bytes_per_row : static_cast<uint32_t>(copy_row_bytes);
    if (eff_src_bpr < copy_row_bytes) return false;
    const uint64_t eff_src_bpi = src_bytes_per_image ? uint64_t(src_bytes_per_image)
                                                     : (uint64_t(eff_src_bpr) * blocks_y);

    const uint32_t dst_stride = mip_row_stride_bytes(level);
    if (uint64_t(bx) * bb + copy_row_bytes64 > uint64_t(dst_stride)) return false;
    const uint8_t *sp_base = static_cast<const uint8_t *>(src);
    for (uint32_t zi = 0u; zi < d; ++zi) {
        const uint32_t eff_slice = (desc_.tex_dim == NM_MALI_CSF_TEX_3D) ? (z + zi) : slice;
        const uint64_t dst_off = mip_byte_offset(level, eff_slice);
        const uint64_t last_end = dst_off + uint64_t(by + blocks_y - 1u) * dst_stride +
                                  uint64_t(bx) * bb + copy_row_bytes64;
        if (dst_off >= alloc_.size_bytes || last_end > alloc_.size_bytes) return false;
        uint8_t *dp = alloc_.cpu_ptr + dst_off;
        const uint8_t *sp = sp_base + size_t(zi) * static_cast<size_t>(eff_src_bpi);
        if (bx == 0u && copy_row_bytes == dst_stride && eff_src_bpr == dst_stride &&
            dst_off + uint64_t(by + blocks_y) * dst_stride <= alloc_.size_bytes) {
            std::memcpy(dp + size_t(by) * dst_stride, sp, size_t(blocks_y) * dst_stride);
        } else {
            for (uint32_t r = 0u; r < blocks_y; ++r) {
                std::memcpy(dp + size_t(by + r) * dst_stride + size_t(bx) * bb,
                            sp + size_t(r) * eff_src_bpr, copy_row_bytes);
            }
        }
        const uint64_t sync_start = dst_off + uint64_t(by) * dst_stride;
        const uint64_t sync_len = std::min<uint64_t>(uint64_t(blocks_y) * dst_stride,
                                                     alloc_.size_bytes - sync_start);
        if (backing_buf_ && !is_shadow_alias_ && backing_buf_->is_slab_suballocated()) {
            (void)backing_buf_->sync_cpu_to_gpu(sync_start, sync_len);
        } else {
            (void)dev_->backend().sync_cpu_to_gpu(alloc_, sync_start, sync_len);
        }
    }
    if (is_shadow_alias_ && level == 0u && slice == 0u && z == 0u) sync_shadow_out();
    return true;
}

bool NmMaliTexture::get_bytes(void *dst, uint32_t dst_bytes_per_row,
                              uint32_t x, uint32_t y, uint32_t w, uint32_t h) {
    return get_bytes_ex(dst, dst_bytes_per_row, 0u, x, y, 0u, w, h, 1u, 0u, 0u);
}

bool NmMaliTexture::get_bytes_ex(void *dst, uint32_t dst_bytes_per_row, uint32_t dst_bytes_per_image,
                                 uint32_t x, uint32_t y, uint32_t z,
                                 uint32_t w, uint32_t h, uint32_t d,
                                 uint32_t level, uint32_t slice) {
    if (memoryless_ || is_afbc() || !dst || !alloc_.cpu_ptr || w == 0u || h == 0u || d == 0u) {
        return false;
    }
    if (level >= mipmap_level_count() || slice >= array_length()) return false;
    const uint32_t mip_w = std::max(1u, width() >> level);
    const uint32_t mip_h = std::max(1u, height() >> level);
    const uint32_t mip_d = (desc_.tex_dim == NM_MALI_CSF_TEX_3D) ? std::max(1u, depth() >> level) : 1u;
    if (x > mip_w || w > mip_w - x || y > mip_h || h > mip_h - y || z > mip_d || d > mip_d - z) return false;

    uint32_t bw = 1u, bh = 1u, bb = 0u;
    const uint32_t eff_fmt = is_dual_plane_ds(format())
                                 ? static_cast<uint32_t>(NM_MALI_CSF_FMT_DEPTH32_FLOAT)
                                 : format();
    if (!nm_mali_csf_format_block_info(eff_fmt, &bw, &bh, &bb) || bb == 0u) return false;
    const uint32_t bx = x / bw;
    const uint32_t by = y / bh;
    const uint32_t blocks_x = (w + bw - 1u) / bw;
    const uint32_t blocks_y = (h + bh - 1u) / bh;
    const uint64_t copy_row_bytes64 = uint64_t(blocks_x) * bb;
    if (copy_row_bytes64 == 0u || copy_row_bytes64 > UINT32_MAX) return false;
    const size_t copy_row_bytes = static_cast<size_t>(copy_row_bytes64);
    const uint32_t eff_dst_bpr = dst_bytes_per_row ? dst_bytes_per_row : static_cast<uint32_t>(copy_row_bytes);
    if (eff_dst_bpr < copy_row_bytes) return false;
    const uint64_t eff_dst_bpi = dst_bytes_per_image ? uint64_t(dst_bytes_per_image)
                                                     : (uint64_t(eff_dst_bpr) * blocks_y);

    const uint32_t src_stride = mip_row_stride_bytes(level);
    if (uint64_t(bx) * bb + copy_row_bytes64 > uint64_t(src_stride)) return false;
    if (ycbcr_source_) (void)sync_ycbcr_if_dirty(false);
    /* Ensure any in-flight GPU work writing this texture finishes before CPU readback */
    wait_until_complete();
    if (is_shadow_alias_ && rot_phys_state_ && rot_phys_state_->needs_in.load(std::memory_order_acquire) &&
        level == 0u && slice == 0u && z == 0u) {
        sync_shadow_in();
    }
    uint8_t *dp_base = static_cast<uint8_t *>(dst);
    for (uint32_t zi = 0u; zi < d; ++zi) {
        const uint32_t eff_slice = (desc_.tex_dim == NM_MALI_CSF_TEX_3D) ? (z + zi) : slice;
        const uint64_t src_off = mip_byte_offset(level, eff_slice);
        const uint64_t last_end = src_off + uint64_t(by + blocks_y - 1u) * src_stride +
                                  uint64_t(bx) * bb + copy_row_bytes64;
        if (src_off >= alloc_.size_bytes || last_end > alloc_.size_bytes) return false;
        const uint64_t sync_start = src_off + uint64_t(by) * src_stride;
        const uint64_t sync_len = std::min<uint64_t>(uint64_t(blocks_y) * src_stride,
                                                     alloc_.size_bytes - sync_start);
        if (backing_buf_ && !is_shadow_alias_ && backing_buf_->is_slab_suballocated()) {
            (void)backing_buf_->sync_gpu_to_cpu(sync_start, sync_len);
        } else {
            (void)dev_->backend().sync_gpu_to_cpu(alloc_, sync_start, sync_len);
        }
        const uint8_t *sp = alloc_.cpu_ptr + src_off;
        uint8_t *dp = dp_base + size_t(zi) * static_cast<size_t>(eff_dst_bpi);
        if (bx == 0u && copy_row_bytes == src_stride && eff_dst_bpr == src_stride &&
            src_off + uint64_t(by + blocks_y) * src_stride <= alloc_.size_bytes) {
            std::memcpy(dp, sp + size_t(by) * src_stride, size_t(blocks_y) * src_stride);
        } else {
            for (uint32_t r = 0u; r < blocks_y; ++r) {
                std::memcpy(dp + size_t(r) * eff_dst_bpr,
                            sp + size_t(by + r) * src_stride + size_t(bx) * bb, copy_row_bytes);
            }
        }
    }
    return true;
}

/* ---------------- NmMaliLibrary ---------------- */

std::vector<std::string> NmMaliLibrary::function_names() const {
    std::vector<std::string> names;
    if (!prebuilt_entries.empty()) {
        names.reserve(prebuilt_entries.size());
        for (const auto &e : prebuilt_entries) names.push_back(e.ep.func_name);
        return names;
    }
    names.reserve(inspected_functions.size());
    for (const auto &f : inspected_functions) names.push_back(f.name);
    return names;
}

std::shared_ptr<NmMaliFunction> NmMaliLibrary::new_function(const std::string &name, std::string &err) {
    return new_function_with_constants(name, {}, err);
}

std::shared_ptr<NmMaliFunction> NmMaliLibrary::new_function_with_constants(
    const std::string &name,
    const std::unordered_map<uint32_t, nm::air::FuncConstBinding> &constants,
    std::string &err,
    const std::vector<NmNamedFuncConst> &named_constants) {
    if (name.empty()) {
        err = "newFunctionWithName: empty name";
        return nullptr;
    }
    auto fn = std::make_shared<NmMaliFunction>();
    fn->library = shared_from_this();
    fn->entry_name = name;
    fn->func_constants = constants;
    fn->named_func_constants = named_constants;
    for (size_t i = 0; i < prebuilt_entries.size(); ++i) {
        if (prebuilt_entries[i].ep.func_name == name) {
            fn->prebuilt_index = static_cast<int32_t>(i);
            switch (prebuilt_entries[i].ep.stage) {
                case nm::air::AirStage::Vertex:   fn->stage = NM_AIR_STAGE_VERTEX; break;
                case nm::air::AirStage::Fragment: fn->stage = NM_AIR_STAGE_FRAGMENT; break;
                case nm::air::AirStage::Compute:  fn->stage = NM_AIR_STAGE_COMPUTE; break;
                default: fn->stage = NM_AIR_STAGE_UNKNOWN; break;
            }
            return fn;
        }
    }
    if (!inspected_functions.empty()) {
        auto it = inspected_func_index.find(name);
        if (it != inspected_func_index.end() && it->second < inspected_functions.size()) {
            fn->prebuilt_index = -1;
            fn->stage = inspected_functions[it->second].stage;
            return fn;
        }
        err = "newFunctionWithName: function not found in library: " + name;
        return nullptr;
    }
    if (!raw_air_bytes.empty()) {
        fn->prebuilt_index = -1;
        return fn;
    }
    err = "newFunctionWithName: function not found: " + name;
    return nullptr;
}

/* ---------------- M2 Non-Uniform Grid Decomposition ---------------- */

std::vector<NmNonUniformGridPiece> nm_mali_decompose_nonuniform_grid(
    uint32_t tx, uint32_t ty, uint32_t tz,
    uint32_t lx, uint32_t ly, uint32_t lz) {
    std::vector<NmNonUniformGridPiece> out;
    if (tx == 0u || ty == 0u || tz == 0u) return out;
    const uint32_t nlx = lx ? lx : 1u;
    const uint32_t nly = ly ? ly : 1u;
    const uint32_t nlz = lz ? lz : 1u;

    struct AxisSeg {
        uint32_t grid;
        uint32_t local;
        uint32_t base_wg;
        uint32_t base_global;
    };
    auto split_axis = [](uint32_t T, uint32_t L, AxisSeg segs[2], uint32_t &cnt, uint32_t &total_g) {
        cnt = 0u;
        const uint32_t n_full = T / L;
        const uint32_t rem = T % L;
        total_g = n_full + (rem ? 1u : 0u);
        if (n_full > 0u) {
            segs[cnt++] = AxisSeg{n_full, L, 0u, 0u};
        }
        if (rem > 0u) {
            segs[cnt++] = AxisSeg{1u, rem, n_full, n_full * L};
        }
    };

    AxisSeg sx[2], sy[2], sz[2];
    uint32_t nx = 0u, ny = 0u, nz = 0u;
    uint32_t total_gx = 0u, total_gy = 0u, total_gz = 0u;
    split_axis(tx, nlx, sx, nx, total_gx);
    split_axis(ty, nly, sy, ny, total_gy);
    split_axis(tz, nlz, sz, nz, total_gz);

    out.reserve(size_t(nx) * ny * nz);
    for (uint32_t iz = 0u; iz < nz; ++iz) {
        for (uint32_t iy = 0u; iy < ny; ++iy) {
            for (uint32_t ix = 0u; ix < nx; ++ix) {
                NmNonUniformGridPiece p{};
                p.grid_x = sx[ix].grid; p.grid_y = sy[iy].grid; p.grid_z = sz[iz].grid;
                p.local_x = sx[ix].local; p.local_y = sy[iy].local; p.local_z = sz[iz].local;
                p.base_wg_x = sx[ix].base_wg; p.base_wg_y = sy[iy].base_wg; p.base_wg_z = sz[iz].base_wg;
                p.base_global_x = sx[ix].base_global; p.base_global_y = sy[iy].base_global; p.base_global_z = sz[iz].base_global;
                p.total_grid_x = total_gx; p.total_grid_y = total_gy; p.total_grid_z = total_gz;
                p.threads_per_grid_x = tx; p.threads_per_grid_y = ty; p.threads_per_grid_z = tz;
                out.push_back(p);
            }
        }
    }
    return out;
}

/* ---------------- NmMaliComputeEncoder ---------------- */

NmMaliComputeEncoder::NmMaliComputeEncoder(NmMaliCommandBuffer &cb) : cb_(cb) {}

void NmMaliComputeEncoder::set_pipeline(std::shared_ptr<NmMaliComputePipeline> pso) {
    pso_ = std::move(pso);
}

void NmMaliComputeEncoder::set_buffer(std::shared_ptr<NmMaliBuffer> buf, uint64_t offset, uint32_t slot) {
    if (!inline_bufs_.empty()) {
        inline_bufs_.erase(
            std::remove_if(inline_bufs_.begin(), inline_bufs_.end(),
                           [slot](const NmInlineBytesBinding &b) { return b.slot == slot; }),
            inline_bufs_.end());
    }
    if (slot < kMaxBufSlots) {
        buf_slots_[slot].buf = std::move(buf);
        buf_slots_[slot].offset = offset;
        if (buf_slots_[slot].buf) buf_mask_ |= (1u << slot);
        else buf_mask_ &= ~(1u << slot);
        return;
    }
    for (auto &b : buf_overflow_) {
        if (b.slot == slot) { b.buf = std::move(buf); b.offset = offset; return; }
    }
    buf_overflow_.push_back({slot, std::move(buf), offset});
}

void NmMaliComputeEncoder::set_buffer_offset(uint64_t offset, uint32_t slot) {
    if (slot < kMaxBufSlots) {
        if (buf_mask_ & (1u << slot)) buf_slots_[slot].offset = offset;
        return;
    }
    for (auto &b : buf_overflow_) {
        if (b.slot == slot) { b.offset = offset; return; }
    }
}

void NmMaliComputeEncoder::set_bytes(const void *data, uint64_t length, uint32_t slot) {
    if (!data || length == 0u || length > 4096u) return;
    if (slot < kMaxBufSlots) {
        buf_slots_[slot].buf.reset();
        buf_slots_[slot].offset = 0u;
        buf_mask_ &= ~(1u << slot);
    } else if (!buf_overflow_.empty()) {
        buf_overflow_.erase(
            std::remove_if(buf_overflow_.begin(), buf_overflow_.end(),
                           [slot](const BoundBuf &b) { return b.slot == slot; }),
            buf_overflow_.end());
    }
    const uint8_t *p = static_cast<const uint8_t *>(data);
    for (auto &b : inline_bufs_) {
        if (b.slot == slot) { b.bytes.assign(p, p + length); return; }
    }
    inline_bufs_.push_back({slot, std::vector<uint8_t>(p, p + length)});
}

void NmMaliComputeEncoder::set_texture(std::shared_ptr<NmMaliTexture> tex, uint32_t slot) {
    if (!tex_overflow_.empty()) {
        if (!tex) {
            tex_overflow_.erase(
                std::remove_if(tex_overflow_.begin(), tex_overflow_.end(),
                               [slot](const BoundTex &t) { return t.slot == slot; }),
                tex_overflow_.end());
            return;
        }
        for (auto &t : tex_overflow_) {
            if (t.slot == slot) { t.tex = std::move(tex); return; }
        }
        tex_overflow_.push_back({slot, std::move(tex)});
        return;
    }
    for (uint32_t i = 0u; i < tex_count_; ++i) {
        if (tex_inline_[i].slot == slot) {
            if (!tex) {
                tex_inline_[i] = std::move(tex_inline_[tex_count_ - 1u]);
                tex_inline_[tex_count_ - 1u].tex.reset();
                --tex_count_;
            } else {
                tex_inline_[i].tex = std::move(tex);
            }
            return;
        }
    }
    if (!tex) return;
    if (tex_count_ < kInlineTexCap) {
        tex_inline_[tex_count_++] = {slot, std::move(tex)};
        return;
    }
    tex_overflow_.reserve(kInlineTexCap + 4u);
    for (uint32_t i = 0u; i < tex_count_; ++i) tex_overflow_.push_back(std::move(tex_inline_[i]));
    tex_count_ = 0u;
    tex_overflow_.push_back({slot, std::move(tex)});
}

void NmMaliComputeEncoder::set_sampler(std::shared_ptr<NmMaliSampler> smp, uint32_t slot) {
    if (slot < kMaxSmpSlots) {
        if (!smp) {
            smp_slots_[slot].smp.reset();
            smp_mask_ = static_cast<uint16_t>(smp_mask_ & ~(1u << slot));
            return;
        }
        smp_slots_[slot] = {std::move(smp), false, 0.0f, 31.0f};
        smp_mask_ = static_cast<uint16_t>(smp_mask_ | (1u << slot));
        return;
    }
    if (!smp) {
        smp_overflow_.erase(
            std::remove_if(smp_overflow_.begin(), smp_overflow_.end(),
                           [slot](const BoundSmp &s) { return s.slot == slot; }),
            smp_overflow_.end());
        return;
    }
    for (auto &s : smp_overflow_) {
        if (s.slot == slot) {
            s.smp = std::move(smp);
            s.has_lod_override = false;
            s.lod_min = 0.0f;
            s.lod_max = 31.0f;
            return;
        }
    }
    smp_overflow_.push_back({slot, std::move(smp), false, 0.0f, 31.0f});
}

void NmMaliComputeEncoder::set_sampler(std::shared_ptr<NmMaliSampler> smp,
                                       float lod_min_clamp, float lod_max_clamp, uint32_t slot) {
    if (!smp) {
        set_sampler(nullptr, slot);
        return;
    }
    if (slot < kMaxSmpSlots) {
        smp_slots_[slot] = {std::move(smp), true, lod_min_clamp, lod_max_clamp};
        smp_mask_ = static_cast<uint16_t>(smp_mask_ | (1u << slot));
        return;
    }
    for (auto &s : smp_overflow_) {
        if (s.slot == slot) {
            s.smp = std::move(smp);
            s.has_lod_override = true;
            s.lod_min = lod_min_clamp;
            s.lod_max = lod_max_clamp;
            return;
        }
    }
    smp_overflow_.push_back({slot, std::move(smp), true, lod_min_clamp, lod_max_clamp});
}

void NmMaliComputeEncoder::set_threadgroup_memory_length(uint32_t length, uint32_t slot) {
    for (auto &m : tg_mems_) {
        if (m.slot == slot) { m.length = length; return; }
    }
    tg_mems_.push_back({slot, length});
}

void NmMaliComputeEncoder::use_resource_texture(std::shared_ptr<NmMaliTexture> tex, bool read, bool write) {
    if (!tex || tex->is_memoryless()) return;
    for (auto &ut : used_texs_) {
        if (ut.tex == tex) {
            ut.read = ut.read || read;
            ut.write = ut.write || write;
            return;
        }
    }
    used_texs_.push_back({std::move(tex), read, write});
}

void NmMaliComputeEncoder::use_resource_buffer(std::shared_ptr<NmMaliBuffer> buf) {
    if (!buf) return;
    for (const auto &ub : used_bufs_) {
        if (ub == buf) return;
    }
    used_bufs_.push_back(std::move(buf));
}

void NmMaliComputeEncoder::update_fence(std::shared_ptr<NmMaliFence> /*fence*/) {}
void NmMaliComputeEncoder::wait_for_fence(std::shared_ptr<NmMaliFence> /*fence*/) {}

void NmMaliComputeEncoder::populate_recorded_bindings_impl(void *op_ptr,
                                                           bool first_piece,
                                                           bool last_piece) const {
    auto &op = *static_cast<NmMaliCommandBuffer::RecordedCompute *>(op_ptr);
    if (!inline_bufs_.empty()) op.inline_buffers = inline_bufs_;
    uint32_t bm = buf_mask_;
    while (bm != 0u) {
        const uint32_t slot = static_cast<uint32_t>(__builtin_ctz(bm));
        bm &= (bm - 1u);
        const auto &bs = buf_slots_[slot];
        if (!bs.buf || bs.offset >= bs.buf->length()) continue;
        op.keep_bufs.push_back(bs.buf);
        op.buffers.push_back({slot, bs.buf->gpu_va() + bs.offset, bs.buf->length() - bs.offset});
    }
    for (const auto &b : buf_overflow_) {
        if (!b.buf || b.offset >= b.buf->length()) continue;
        op.keep_bufs.push_back(b.buf);
        op.buffers.push_back({b.slot, b.buf->gpu_va() + b.offset, b.buf->length() - b.offset});
    }
    for (const auto &ub : used_bufs_) {
        if (ub) op.keep_bufs.push_back(ub);
    }
    const NmUploadedShaderBo *cs_sh = (pso_ && pso_->cs) ? pso_->cs.get() : nullptr;
    const BoundTex *tex_arr = tex_overflow_.empty() ? tex_inline_ : tex_overflow_.data();
    const uint32_t tex_n = tex_overflow_.empty() ? tex_count_ : static_cast<uint32_t>(tex_overflow_.size());
    for (uint32_t ti = 0u; ti < tex_n; ++ti) {
        const auto &t = tex_arr[ti];
        if (!t.tex || t.tex->is_memoryless()) continue;
        op.keep_texs.push_back(t.tex);
        if (first_piece) {
            if (t.tex->is_shadow_alias()) op.shadow_reads.push_back(t.tex);
            if (t.tex->is_iosurface()) op.iosurface_reads.push_back(t.tex);
        }
        const bool shader_writes_slot = cs_sh && mask128_test(cs_sh->storage_tex_mask, t.slot);
        if (last_piece && (t.tex->is_shader_write() || shader_writes_slot)) {
            if (t.tex->is_shadow_alias()) op.shadow_writes.push_back(t.tex);
            if (t.tex->is_iosurface()) op.iosurface_writes.push_back(t.tex);
        }
        op.textures.push_back(fill_shader_tex_binding(*t.tex, t.slot, cs_sh));
    }
    for (const auto &ut : used_texs_) {
        if (!ut.tex || ut.tex->is_memoryless()) continue;
        op.keep_texs.push_back(ut.tex);
        if (first_piece && ut.read) {
            if (ut.tex->is_shadow_alias()) op.shadow_reads.push_back(ut.tex);
            if (ut.tex->is_iosurface()) op.iosurface_reads.push_back(ut.tex);
        }
        if (last_piece && ut.write) {
            if (ut.tex->is_shadow_alias()) op.shadow_writes.push_back(ut.tex);
            if (ut.tex->is_iosurface()) op.iosurface_writes.push_back(ut.tex);
        }
    }
    uint32_t sm = smp_mask_;
    while (sm != 0u) {
        const uint32_t slot = static_cast<uint32_t>(__builtin_ctz(sm));
        sm &= (sm - 1u);
        const auto &ss = smp_slots_[slot];
        if (!ss.smp) continue;
        op.samplers.push_back(make_csf_sampler_binding_lod(
            slot, ss.smp->desc, ss.has_lod_override, ss.lod_min, ss.lod_max));
    }
    for (const auto &s : smp_overflow_) {
        if (!s.smp) continue;
        op.samplers.push_back(make_csf_sampler_binding_lod(
            s.slot, s.smp->desc, s.has_lod_override, s.lod_min, s.lod_max));
    }
}

void NmMaliComputeEncoder::dispatch_threadgroups(uint32_t gx, uint32_t gy, uint32_t gz,
                                                 uint32_t tgx, uint32_t tgy, uint32_t tgz) {
    if (ended_ || !pso_ || gx == 0u || gy == 0u || gz == 0u) return;
    auto dev_ptr = cb_.device();
    NmMaliCommandBuffer::RecordedCompute op = dev_ptr ? dev_ptr->acquire_recorded_compute()
                                                      : NmMaliCommandBuffer::RecordedCompute{};
    op.pso = pso_;
    op.gx = gx; op.gy = gy; op.gz = gz;
    op.tgx = tgx; op.tgy = tgy; op.tgz = tgz;
    uint64_t dyn_wls = 0u;
    for (const auto &m : tg_mems_) {
        if (m.length > 0u) dyn_wls += align_up_u64(m.length, 16u);
    }
    if (dyn_wls > 65536u) dyn_wls = 65536u;
    op.dynamic_wls_bytes = static_cast<uint32_t>(dyn_wls);
    populate_recorded_bindings_impl(&op, true, true);
    cb_.record_compute(std::move(op));
}

void NmMaliComputeEncoder::dispatch_threadgroups_indirect(std::shared_ptr<NmMaliBuffer> indirect_buf,
                                                          uint64_t indirect_offset,
                                                          uint32_t tgx, uint32_t tgy, uint32_t tgz) {
    if (ended_ || !pso_ || !indirect_buf || indirect_offset + 12u > indirect_buf->length()) return;
    auto dev_ptr = cb_.device();
    NmMaliCommandBuffer::RecordedCompute op = dev_ptr ? dev_ptr->acquire_recorded_compute()
                                                      : NmMaliCommandBuffer::RecordedCompute{};
    op.pso = pso_;
    op.gx = 1u; op.gy = 1u; op.gz = 1u;
    op.tgx = tgx; op.tgy = tgy; op.tgz = tgz;
    op.is_indirect = true;
    op.indirect_buf = indirect_buf;
    op.indirect_offset = indirect_offset;
    op.keep_bufs.push_back(indirect_buf);
    uint64_t dyn_wls = 0u;
    for (const auto &m : tg_mems_) {
        if (m.length > 0u) dyn_wls += align_up_u64(m.length, 16u);
    }
    if (dyn_wls > 65536u) dyn_wls = 65536u;
    op.dynamic_wls_bytes = static_cast<uint32_t>(dyn_wls);
    populate_recorded_bindings_impl(&op, true, true);
    cb_.record_compute(std::move(op));
}

void NmMaliComputeEncoder::dispatch_threads(uint32_t tx, uint32_t ty, uint32_t tz,
                                            uint32_t tgx, uint32_t tgy, uint32_t tgz) {
    if (ended_ || !pso_ || tx == 0u || ty == 0u || tz == 0u) return;
    uint32_t lx = tgx ? tgx : 1u;
    uint32_t ly = tgy ? tgy : 1u;
    uint32_t lz = tgz ? tgz : 1u;
    if (pso_->cs) {
        if (pso_->cs->desc.local_size[0] > 0u) lx = pso_->cs->desc.local_size[0];
        if (pso_->cs->desc.local_size[1] > 0u) ly = pso_->cs->desc.local_size[1];
        if (pso_->cs->desc.local_size[2] > 0u) lz = pso_->cs->desc.local_size[2];
    }

    const auto pieces = nm_mali_decompose_nonuniform_grid(tx, ty, tz, lx, ly, lz);
    if (pieces.empty()) return;

    uint64_t dyn_wls = 0u;
    for (const auto &m : tg_mems_) {
        if (m.length > 0u) dyn_wls += align_up_u64(m.length, 16u);
    }
    if (dyn_wls > 65536u) dyn_wls = 65536u;
    auto dev_ptr = cb_.device();

    /* Emit 1..8 axis-aligned uniform CSF sub-grids inside ONE batch (skip_pre_flush on sibling pieces). */
    for (size_t pi = 0u; pi < pieces.size(); ++pi) {
        const auto &p = pieces[pi];
        NmMaliCommandBuffer::RecordedCompute op = dev_ptr ? dev_ptr->acquire_recorded_compute()
                                                          : NmMaliCommandBuffer::RecordedCompute{};
        op.pso = pso_;
        op.gx = p.grid_x; op.gy = p.grid_y; op.gz = p.grid_z;
        op.tgx = p.local_x; op.tgy = p.local_y; op.tgz = p.local_z;
        op.base_wg_x = p.base_wg_x; op.base_wg_y = p.base_wg_y; op.base_wg_z = p.base_wg_z;
        op.total_gx = p.total_grid_x; op.total_gy = p.total_grid_y; op.total_gz = p.total_grid_z;
        op.base_global_x = p.base_global_x; op.base_global_y = p.base_global_y; op.base_global_z = p.base_global_z;
        op.tpg_x = p.threads_per_grid_x; op.tpg_y = p.threads_per_grid_y; op.tpg_z = p.threads_per_grid_z;
        op.skip_pre_flush = (pi > 0u);
        op.dynamic_wls_bytes = static_cast<uint32_t>(dyn_wls);
        populate_recorded_bindings_impl(&op, pi == 0u, pi + 1u == pieces.size());
        cb_.record_compute(std::move(op));
    }
}

void NmMaliComputeEncoder::end_encoding() { ended_ = true; }

/* ---------------- NmMaliRenderEncoder (Phase 4 Multi-Draw Single-FBD Batching!) ---------------- */

struct NmMaliRenderEncoder::SubordinateSink {
    std::mutex mu;
    bool ended = false;
    NmMaliCommandBuffer::RecordedRenderPass pass_op;
};

struct NmMaliRenderEncoder::PendingDrawStorage {
    NmMaliCommandBuffer::RecordedRenderPass pass_op;
    NmSmallHandleSet<const void *, 32u> seen_keep_bufs;
    NmSmallHandleSet<const void *, 32u> seen_keep_texs;
    NmSmallHandleSet<const void *, 32u> seen_shadow_reads;
    NmSmallHandleSet<const void *, 32u> seen_iosurf_reads;
    NmSmallHandleSet<const void *, 32u> seen_shadow_writes;
    NmSmallHandleSet<const void *, 32u> seen_iosurf_writes;

    void keep_buf(const std::shared_ptr<NmMaliBuffer> &b) {
        if (b && seen_keep_bufs.insert(b.get())) pass_op.keep_bufs.push_back(b);
    }
    void keep_tex(const std::shared_ptr<NmMaliTexture> &t) {
        if (t && seen_keep_texs.insert(t.get())) pass_op.keep_texs.push_back(t);
    }
    void note_tex_read(const std::shared_ptr<NmMaliTexture> &t) {
        if (!t) return;
        if (t->is_shadow_alias() && seen_shadow_reads.insert(t.get())) pass_op.shadow_reads.push_back(t);
        if (t->is_iosurface() && seen_iosurf_reads.insert(t.get())) pass_op.iosurface_reads.push_back(t);
    }
    void note_tex_write(const std::shared_ptr<NmMaliTexture> &t) {
        if (!t) return;
        if (t->is_shadow_alias() && seen_shadow_writes.insert(t.get())) pass_op.shadow_writes.push_back(t);
        if (t->is_iosurface() && seen_iosurf_writes.insert(t.get())) pass_op.iosurface_writes.push_back(t);
    }
};

bool NmMaliRenderEncoder::TexTable::set(uint32_t slot, std::shared_ptr<NmMaliTexture> tex) {
    if (!tex) {
        if (!overflow.empty()) {
            for (size_t i = 0; i < overflow.size(); ++i) {
                if (overflow[i].slot == slot) {
                    overflow.erase(overflow.begin() + static_cast<ptrdiff_t>(i));
                    return true;
                }
            }
            return false;
        }
        for (uint32_t i = 0u; i < count; ++i) {
            if (inline_items[i].slot == slot) {
                for (uint32_t j = i + 1u; j < count; ++j) {
                    inline_items[j - 1u] = std::move(inline_items[j]);
                }
                inline_items[--count] = BoundTex{0u, nullptr};
                return true;
            }
        }
        return false;
    }
    if (!overflow.empty()) {
        for (auto &t : overflow) {
            if (t.slot == slot) {
                if (t.tex.get() == tex.get()) return false;
                t.tex = std::move(tex);
                return true;
            }
        }
        overflow.push_back({slot, std::move(tex)});
        return true;
    }
    for (uint32_t i = 0u; i < count; ++i) {
        if (inline_items[i].slot == slot) {
            if (inline_items[i].tex.get() == tex.get()) return false;
            inline_items[i].tex = std::move(tex);
            return true;
        }
    }
    if (count < kInlineTexCap) {
        inline_items[count++] = BoundTex{slot, std::move(tex)};
        return true;
    }
    overflow.reserve(kInlineTexCap * 2u);
    for (uint32_t i = 0u; i < count; ++i) {
        overflow.push_back(std::move(inline_items[i]));
        inline_items[i] = BoundTex{0u, nullptr};
    }
    count = 0u;
    overflow.push_back({slot, std::move(tex)});
    return true;
}

static inline uint32_t rt_f32_bits(float v) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

NmMaliRenderEncoder::NmMaliRenderEncoder(NmMaliCommandBuffer &cb, NmRenderPassDescriptor pass)
    : cb_(cb), pass_(std::move(pass)), pending_(std::make_unique<PendingDrawStorage>()) {
    if (auto dev = cb_.device()) {
        pending_->pass_op = dev->acquire_recorded_rp();
    }
    pending_->pass_op.pass = pass_;
    for (const auto &ca : pass_.colors) {
        if (ca.texture) pending_->note_tex_write(ca.texture);
        if (ca.resolve_texture) pending_->note_tex_write(ca.resolve_texture);
    }
}

NmMaliRenderEncoder::NmMaliRenderEncoder(NmMaliCommandBuffer &cb,
                                         NmRenderPassDescriptor pass,
                                         std::shared_ptr<SubordinateSink> subordinate_sink)
    : cb_(cb),
      pass_(std::move(pass)),
      pending_(std::make_unique<PendingDrawStorage>()),
      subordinate_sink_(std::move(subordinate_sink)) {
    if (auto dev = cb_.device()) {
        pending_->pass_op = dev->acquire_recorded_rp();
    }
    pending_->pass_op.pass = pass_;
}

NmMaliRenderEncoder::~NmMaliRenderEncoder() {
    if (!ended_) end_encoding();
}

void NmMaliRenderEncoder::set_pipeline(std::shared_ptr<NmMaliRenderPipeline> pso) {
    if (pso_.get() == pso.get()) return;
    pso_ = std::move(pso);
    dirty_mask_ |= NM_MALI_DIRTY_PIPELINE;
}

void NmMaliRenderEncoder::set_depth_stencil_state(std::shared_ptr<NmMaliDepthStencilState> dss) {
    if (dss_.get() == dss.get()) return;
    dss_ = std::move(dss);
    dirty_mask_ |= NM_MALI_DIRTY_DEPTH_STENCIL;
}

void NmMaliRenderEncoder::set_stencil_reference_value(uint8_t ref) {
    if (has_stencil_ref_ && stencil_ref_ == ref && stencil_back_ref_ == ref) return;
    stencil_ref_ = ref;
    stencil_back_ref_ = ref;
    has_stencil_ref_ = true;
    dirty_mask_ |= NM_MALI_DIRTY_STENCIL_REF;
}

void NmMaliRenderEncoder::set_stencil_reference_values(uint8_t front_ref, uint8_t back_ref) {
    if (has_stencil_ref_ && stencil_ref_ == front_ref && stencil_back_ref_ == back_ref) return;
    stencil_ref_ = front_ref;
    stencil_back_ref_ = back_ref;
    has_stencil_ref_ = true;
    dirty_mask_ |= NM_MALI_DIRTY_STENCIL_REF;
}

void NmMaliRenderEncoder::set_cull_mode(bool cull_front, bool cull_back, bool front_face_cw) {
    if (cull_front_ == cull_front && cull_back_ == cull_back && front_face_cw_ == front_face_cw) return;
    cull_front_ = cull_front;
    cull_back_ = cull_back;
    front_face_cw_ = front_face_cw;
    dirty_mask_ |= NM_MALI_DIRTY_CULL_WINDING;
}

void NmMaliRenderEncoder::set_depth_clip_mode(bool clamp) {
    if (depth_clamp_ == clamp) return;
    depth_clamp_ = clamp;
    dirty_mask_ |= NM_MALI_DIRTY_DEPTH_CLIP;
}

void NmMaliRenderEncoder::set_depth_bias(float bias, float slope_scale, float clamp) {
    const bool en = (bias != 0.0f || slope_scale != 0.0f);
    if (depth_bias_enable_ == en &&
        rt_f32_bits(depth_bias_units_) == rt_f32_bits(bias) &&
        rt_f32_bits(depth_bias_slope_scale_) == rt_f32_bits(slope_scale) &&
        rt_f32_bits(depth_bias_clamp_) == rt_f32_bits(clamp)) {
        return;
    }
    depth_bias_enable_ = en;
    depth_bias_units_ = bias;
    depth_bias_slope_scale_ = slope_scale;
    depth_bias_clamp_ = clamp;
    dirty_mask_ |= NM_MALI_DIRTY_DEPTH_BIAS;
}

void NmMaliRenderEncoder::set_viewport(float ox, float oy, float w, float h, float znear, float zfar) {
    if (has_viewport_ &&
        rt_f32_bits(vp_ox_) == rt_f32_bits(ox) && rt_f32_bits(vp_oy_) == rt_f32_bits(oy) &&
        rt_f32_bits(vp_w_) == rt_f32_bits(w) && rt_f32_bits(vp_h_) == rt_f32_bits(h) &&
        rt_f32_bits(vp_zn_) == rt_f32_bits(znear) && rt_f32_bits(vp_zf_) == rt_f32_bits(zfar)) {
        return;
    }
    has_viewport_ = true;
    vp_ox_ = ox; vp_oy_ = oy; vp_w_ = w; vp_h_ = h; vp_zn_ = znear; vp_zf_ = zfar;
    dirty_mask_ |= NM_MALI_DIRTY_VIEWPORT;
}

void NmMaliRenderEncoder::set_scissor_rect(uint32_t x, uint32_t y, uint32_t w, uint32_t h) {
    if (has_scissor_ && sc_x_ == x && sc_y_ == y && sc_w_ == w && sc_h_ == h) return;
    has_scissor_ = true;
    sc_x_ = x; sc_y_ = y; sc_w_ = w; sc_h_ = h;
    dirty_mask_ |= NM_MALI_DIRTY_SCISSOR;
}

void NmMaliRenderEncoder::set_blend_color(float r, float g, float b, float a) {
    if (has_blend_const_ &&
        rt_f32_bits(blend_const_rgba_[0]) == rt_f32_bits(r) &&
        rt_f32_bits(blend_const_rgba_[1]) == rt_f32_bits(g) &&
        rt_f32_bits(blend_const_rgba_[2]) == rt_f32_bits(b) &&
        rt_f32_bits(blend_const_rgba_[3]) == rt_f32_bits(a)) {
        return;
    }
    has_blend_const_ = true;
    blend_const_rgba_[0] = r; blend_const_rgba_[1] = g;
    blend_const_rgba_[2] = b; blend_const_rgba_[3] = a;
    dirty_mask_ |= NM_MALI_DIRTY_BLEND_COLOR;
}

void NmMaliRenderEncoder::set_vertex_buffer(std::shared_ptr<NmMaliBuffer> buf, uint64_t offset, uint32_t slot) {
    if (slot >= kMaxBufSlots) return;
    const uint32_t bit = (1u << slot);
    if (vs_inline_mask_ & bit) {
        vs_inline_slots_[slot].clear();
        vs_inline_mask_ &= ~bit;
        dirty_mask_ |= (NM_MALI_DIRTY_VS_INLINE | NM_MALI_DIRTY_VS_BUFFERS);
    }
    if (!buf) {
        if (vs_buf_mask_ & bit) {
            vs_buf_slots_[slot].buf.reset();
            vs_buf_slots_[slot].offset = 0u;
            vs_buf_mask_ &= ~bit;
            dirty_mask_ |= NM_MALI_DIRTY_VS_BUFFERS;
        }
        return;
    }
    if ((vs_buf_mask_ & bit) && vs_buf_slots_[slot].buf.get() == buf.get() && vs_buf_slots_[slot].offset == offset) {
        return;
    }
    vs_buf_slots_[slot].buf = std::move(buf);
    vs_buf_slots_[slot].offset = offset;
    vs_buf_mask_ |= bit;
    dirty_mask_ |= NM_MALI_DIRTY_VS_BUFFERS;
}

void NmMaliRenderEncoder::set_vertex_buffer_offset(uint64_t offset, uint32_t slot) {
    if (slot >= kMaxBufSlots) return;
    const uint32_t bit = (1u << slot);
    if (!(vs_buf_mask_ & bit) || vs_buf_slots_[slot].offset == offset) return;
    vs_buf_slots_[slot].offset = offset;
    dirty_mask_ |= NM_MALI_DIRTY_VS_BUFFERS;
}

void NmMaliRenderEncoder::set_vertex_bytes(const void *data, uint64_t length, uint32_t slot) {
    if (!data || length == 0u || length > 4096u || slot >= kMaxBufSlots) return;
    const uint32_t bit = (1u << slot);
    bool changed = false;
    if (vs_buf_mask_ & bit) {
        vs_buf_slots_[slot].buf.reset();
        vs_buf_slots_[slot].offset = 0u;
        vs_buf_mask_ &= ~bit;
        dirty_mask_ |= NM_MALI_DIRTY_VS_BUFFERS;
        changed = true;
    }
    const bool inl_changed = vs_inline_slots_[slot].assign_and_check_changed(
        static_cast<const uint8_t *>(data), static_cast<uint32_t>(length));
    if (!(vs_inline_mask_ & bit) || inl_changed || changed) {
        vs_inline_mask_ |= bit;
        dirty_mask_ |= NM_MALI_DIRTY_VS_INLINE;
    }
}

void NmMaliRenderEncoder::set_vertex_texture(std::shared_ptr<NmMaliTexture> tex, uint32_t slot) {
    if (vs_texs_.set(slot, std::move(tex))) {
        dirty_mask_ |= NM_MALI_DIRTY_VS_TEXTURES;
    }
}

void NmMaliRenderEncoder::set_vertex_sampler(std::shared_ptr<NmMaliSampler> smp, uint32_t slot) {
    if (slot >= kMaxSmpSlots) return;
    const uint16_t bit = static_cast<uint16_t>(1u << slot);
    if (!smp) {
        if (vs_smp_mask_ & bit) {
            vs_smp_slots_[slot] = {};
            vs_smp_mask_ &= static_cast<uint16_t>(~bit);
            dirty_mask_ |= NM_MALI_DIRTY_VS_SAMPLERS;
        }
        return;
    }
    auto &cur = vs_smp_slots_[slot];
    if ((vs_smp_mask_ & bit) && cur.smp.get() == smp.get() && !cur.has_lod_override) return;
    cur.smp = std::move(smp);
    cur.has_lod_override = false;
    cur.lod_min = 0.0f;
    cur.lod_max = 31.0f;
    vs_smp_mask_ |= bit;
    dirty_mask_ |= NM_MALI_DIRTY_VS_SAMPLERS;
}

void NmMaliRenderEncoder::set_vertex_sampler(std::shared_ptr<NmMaliSampler> smp,
                                             float lod_min_clamp, float lod_max_clamp, uint32_t slot) {
    if (!smp) {
        set_vertex_sampler(nullptr, slot);
        return;
    }
    if (slot >= kMaxSmpSlots) return;
    const uint16_t bit = static_cast<uint16_t>(1u << slot);
    auto &cur = vs_smp_slots_[slot];
    if ((vs_smp_mask_ & bit) && cur.smp.get() == smp.get() && cur.has_lod_override &&
        rt_f32_bits(cur.lod_min) == rt_f32_bits(lod_min_clamp) &&
        rt_f32_bits(cur.lod_max) == rt_f32_bits(lod_max_clamp)) {
        return;
    }
    cur.smp = std::move(smp);
    cur.has_lod_override = true;
    cur.lod_min = lod_min_clamp;
    cur.lod_max = lod_max_clamp;
    vs_smp_mask_ |= bit;
    dirty_mask_ |= NM_MALI_DIRTY_VS_SAMPLERS;
}

void NmMaliRenderEncoder::set_fragment_buffer(std::shared_ptr<NmMaliBuffer> buf, uint64_t offset, uint32_t slot) {
    if (slot >= kMaxBufSlots) return;
    const uint32_t bit = (1u << slot);
    if (fs_inline_mask_ & bit) {
        fs_inline_slots_[slot].clear();
        fs_inline_mask_ &= ~bit;
        dirty_mask_ |= (NM_MALI_DIRTY_FS_INLINE | NM_MALI_DIRTY_FS_BUFFERS);
    }
    if (!buf) {
        if (fs_buf_mask_ & bit) {
            fs_buf_slots_[slot].buf.reset();
            fs_buf_slots_[slot].offset = 0u;
            fs_buf_mask_ &= ~bit;
            dirty_mask_ |= NM_MALI_DIRTY_FS_BUFFERS;
        }
        return;
    }
    if ((fs_buf_mask_ & bit) && fs_buf_slots_[slot].buf.get() == buf.get() && fs_buf_slots_[slot].offset == offset) {
        return;
    }
    fs_buf_slots_[slot].buf = std::move(buf);
    fs_buf_slots_[slot].offset = offset;
    fs_buf_mask_ |= bit;
    dirty_mask_ |= NM_MALI_DIRTY_FS_BUFFERS;
}

void NmMaliRenderEncoder::set_fragment_buffer_offset(uint64_t offset, uint32_t slot) {
    if (slot >= kMaxBufSlots) return;
    const uint32_t bit = (1u << slot);
    if (!(fs_buf_mask_ & bit) || fs_buf_slots_[slot].offset == offset) return;
    fs_buf_slots_[slot].offset = offset;
    dirty_mask_ |= NM_MALI_DIRTY_FS_BUFFERS;
}

void NmMaliRenderEncoder::set_fragment_bytes(const void *data, uint64_t length, uint32_t slot) {
    if (!data || length == 0u || length > 4096u || slot >= kMaxBufSlots) return;
    const uint32_t bit = (1u << slot);
    bool changed = false;
    if (fs_buf_mask_ & bit) {
        fs_buf_slots_[slot].buf.reset();
        fs_buf_slots_[slot].offset = 0u;
        fs_buf_mask_ &= ~bit;
        dirty_mask_ |= NM_MALI_DIRTY_FS_BUFFERS;
        changed = true;
    }
    const bool inl_changed = fs_inline_slots_[slot].assign_and_check_changed(
        static_cast<const uint8_t *>(data), static_cast<uint32_t>(length));
    if (!(fs_inline_mask_ & bit) || inl_changed || changed) {
        fs_inline_mask_ |= bit;
        dirty_mask_ |= NM_MALI_DIRTY_FS_INLINE;
    }
}

void NmMaliRenderEncoder::set_fragment_texture(std::shared_ptr<NmMaliTexture> tex, uint32_t slot) {
    if (fs_texs_.set(slot, std::move(tex))) {
        dirty_mask_ |= NM_MALI_DIRTY_FS_TEXTURES;
    }
}

void NmMaliRenderEncoder::set_fragment_sampler(std::shared_ptr<NmMaliSampler> smp, uint32_t slot) {
    if (slot >= kMaxSmpSlots) return;
    const uint16_t bit = static_cast<uint16_t>(1u << slot);
    if (!smp) {
        if (fs_smp_mask_ & bit) {
            fs_smp_slots_[slot] = {};
            fs_smp_mask_ &= static_cast<uint16_t>(~bit);
            dirty_mask_ |= NM_MALI_DIRTY_FS_SAMPLERS;
        }
        return;
    }
    auto &cur = fs_smp_slots_[slot];
    if ((fs_smp_mask_ & bit) && cur.smp.get() == smp.get() && !cur.has_lod_override) return;
    cur.smp = std::move(smp);
    cur.has_lod_override = false;
    cur.lod_min = 0.0f;
    cur.lod_max = 31.0f;
    fs_smp_mask_ |= bit;
    dirty_mask_ |= NM_MALI_DIRTY_FS_SAMPLERS;
}

void NmMaliRenderEncoder::set_fragment_sampler(std::shared_ptr<NmMaliSampler> smp,
                                               float lod_min_clamp, float lod_max_clamp, uint32_t slot) {
    if (!smp) {
        set_fragment_sampler(nullptr, slot);
        return;
    }
    if (slot >= kMaxSmpSlots) return;
    const uint16_t bit = static_cast<uint16_t>(1u << slot);
    auto &cur = fs_smp_slots_[slot];
    if ((fs_smp_mask_ & bit) && cur.smp.get() == smp.get() && cur.has_lod_override &&
        rt_f32_bits(cur.lod_min) == rt_f32_bits(lod_min_clamp) &&
        rt_f32_bits(cur.lod_max) == rt_f32_bits(lod_max_clamp)) {
        return;
    }
    cur.smp = std::move(smp);
    cur.has_lod_override = true;
    cur.lod_min = lod_min_clamp;
    cur.lod_max = lod_max_clamp;
    fs_smp_mask_ |= bit;
    dirty_mask_ |= NM_MALI_DIRTY_FS_SAMPLERS;
}

void NmMaliRenderEncoder::set_visibility_result_mode(NmVisibilityResultMode mode, uint64_t offset) {
    if (ended_) return;
    NmVisibilityResultMode eff_mode = mode;
    uint64_t eff_off = offset;
    if (mode == NmVisibilityResultMode::Disabled ||
        !pass_.visibility_result_buffer ||
        (offset & 7ULL) != 0ULL ||
        offset + 8ULL > pass_.visibility_result_buffer->length()) {
        eff_mode = NmVisibilityResultMode::Disabled;
        eff_off = 0u;
    }
    if (visibility_mode_ == eff_mode && visibility_offset_ == eff_off) return;
    visibility_mode_ = eff_mode;
    visibility_offset_ = eff_off;
    dirty_mask_ |= NM_MALI_DIRTY_VISIBILITY;
}

void NmMaliRenderEncoder::set_color_store_action(uint32_t index, bool store_enable, bool resolve_enable) {
    if (ended_) return;
    if (index < pass_.colors.size()) {
        pass_.colors[index].store_enable = store_enable;
        if (!resolve_enable) {
            pass_.colors[index].resolve_texture.reset();
            pass_.colors[index].resolve_y_invert = false;
        }
    }
    if (pending_ && index < pending_->pass_op.pass.colors.size()) {
        pending_->pass_op.pass.colors[index].store_enable = store_enable;
        if (!resolve_enable) {
            pending_->pass_op.pass.colors[index].resolve_texture.reset();
            pending_->pass_op.pass.colors[index].resolve_y_invert = false;
        }
    }
}

void NmMaliRenderEncoder::set_depth_store_action(bool store_enable) {
    if (ended_) return;
    pass_.depth.store_enable = store_enable;
    if (pending_) pending_->pass_op.pass.depth.store_enable = store_enable;
}

void NmMaliRenderEncoder::set_stencil_store_action(bool store_enable) {
    if (ended_) return;
    pass_.stencil.store_enable = store_enable;
    if (pending_) pending_->pass_op.pass.stencil.store_enable = store_enable;
}

void NmMaliRenderEncoder::set_color_resolve_texture(uint32_t index,
                                                    std::shared_ptr<NmMaliTexture> texture,
                                                    uint32_t level,
                                                    uint32_t slice,
                                                    bool y_invert) {
    if (ended_) return;
    if (index < pass_.colors.size()) {
        pass_.colors[index].resolve_texture = texture;
        pass_.colors[index].resolve_level = level;
        pass_.colors[index].resolve_slice = slice;
        pass_.colors[index].resolve_y_invert = y_invert;
    }
    if (pending_ && index < pending_->pass_op.pass.colors.size()) {
        pending_->pass_op.pass.colors[index].resolve_texture = texture;
        pending_->pass_op.pass.colors[index].resolve_level = level;
        pending_->pass_op.pass.colors[index].resolve_slice = slice;
        pending_->pass_op.pass.colors[index].resolve_y_invert = y_invert;
        if (texture) pending_->note_tex_write(texture);
    }
}

void NmMaliRenderEncoder::set_viewport_transform_enabled(bool enabled) {
    const bool dis = !enabled;
    if (disable_viewport_transform_ == dis) return;
    disable_viewport_transform_ = dis;
    dirty_mask_ |= (NM_MALI_DIRTY_GLES_STATE | NM_MALI_DIRTY_VIEWPORT);
}

void NmMaliRenderEncoder::set_provoking_vertex_last(bool last) {
    if (ended_) return;
    pass_.provoking_vertex_last = last;
    if (pending_) pending_->pass_op.pass.provoking_vertex_last = last;
}

void NmMaliRenderEncoder::set_primitive_restart_enabled(bool enabled) {
    const bool dis = !enabled;
    if (disable_primitive_restart_ == dis) return;
    disable_primitive_restart_ = dis;
    dirty_mask_ |= NM_MALI_DIRTY_GLES_STATE;
}

void NmMaliRenderEncoder::use_resource_texture(std::shared_ptr<NmMaliTexture> tex, bool read, bool write) {
    if (!tex || tex->is_memoryless() || !pending_) return;
    pending_->keep_tex(tex);
    if (read) pending_->note_tex_read(tex);
    if (write) pending_->note_tex_write(tex);
}

void NmMaliRenderEncoder::use_resource_buffer(std::shared_ptr<NmMaliBuffer> buf) {
    if (!buf || !pending_) return;
    pending_->keep_buf(buf);
}

void NmMaliRenderEncoder::update_fence(std::shared_ptr<NmMaliFence> /*fence*/) {}
void NmMaliRenderEncoder::wait_for_fence(std::shared_ptr<NmMaliFence> /*fence*/) {}

void NmMaliRenderEncoder::append_draw(uint32_t primitive, uint32_t vertex_or_index_count,
                                      uint32_t instance_count, uint32_t first_or_base_vertex,
                                      uint32_t base_instance, uint32_t index_type,
                                      std::shared_ptr<NmMaliBuffer> index_buf,
                                      uint64_t index_buf_offset,
                                      std::shared_ptr<NmMaliBuffer> indirect_buf,
                                      uint64_t indirect_offset) {
    const bool is_indirect = (indirect_buf != nullptr);
    if (ended_ || !pso_ || !pending_) return;
    if (!is_indirect && (vertex_or_index_count == 0u || instance_count == 0u)) return;
    if (is_indirect) {
        const uint64_t need = (index_type != NM_MALI_CSF_INDEX_NONE) ? 20u : 16u;
        if (indirect_offset + need > indirect_buf->length()) return;
    }
    if (index_type != NM_MALI_CSF_INDEX_NONE) {
        if (!index_buf || index_buf_offset >= index_buf->length()) return;
    }

    auto &po = pending_->pass_op;
    uint32_t eff_dirty = has_recorded_draw_ ? (dirty_mask_ | NM_MALI_DIRTY_VALID) : NM_MALI_DIRTY_ALL_STATE;
    if (!has_recorded_draw_ || primitive != last_primitive_) {
        eff_dirty |= NM_MALI_DIRTY_PRIMITIVE;
    }

    NmMaliCommandBuffer::RecordedDraw d{};
    d.pso = pso_;
    d.dss = dss_;
    d.stencil_ref = stencil_ref_;
    d.stencil_back_ref = stencil_back_ref_;
    d.has_stencil_ref = has_stencil_ref_;
    d.cull_front = cull_front_;
    d.cull_back = cull_back_;
    d.front_face_cw = front_face_cw_;
    d.depth_clamp = depth_clamp_;
    d.depth_bias_enable = depth_bias_enable_;
    d.depth_bias_units = depth_bias_units_;
    d.depth_bias_slope_scale = depth_bias_slope_scale_;
    d.depth_bias_clamp = depth_bias_clamp_;
    d.has_viewport = has_viewport_;
    d.vp_ox = vp_ox_; d.vp_oy = vp_oy_; d.vp_w = vp_w_; d.vp_h = vp_h_; d.vp_zn = vp_zn_; d.vp_zf = vp_zf_;
    d.has_scissor = has_scissor_;
    d.sc_x = sc_x_; d.sc_y = sc_y_; d.sc_w = sc_w_; d.sc_h = sc_h_;
    d.has_blend_const = has_blend_const_;
    for (int i = 0; i < 4; ++i) d.blend_const_rgba[i] = blend_const_rgba_[i];
    d.dirty_mask = eff_dirty;
    d.primitive = primitive;
    d.vertex_count = vertex_or_index_count;
    d.instance_count = instance_count;
    d.first_vertex = first_or_base_vertex;
    d.base_instance = base_instance;
    d.index_type = index_type;
    if (index_type != NM_MALI_CSF_INDEX_NONE) {
        pending_->keep_buf(index_buf);
        d.index_buffer_gpu_va = index_buf->gpu_va() + index_buf_offset;
        d.index_buffer_size_bytes = static_cast<uint32_t>(
            std::min<uint64_t>(index_buf->length() - index_buf_offset, UINT32_MAX));
        d.index_offset = 0u;
    }
    if (is_indirect) {
        d.is_indirect = true;
        d.indirect_buf = indirect_buf;
        d.indirect_offset = indirect_offset;
        pending_->keep_buf(indirect_buf);
    }
    d.visibility_mode = visibility_mode_;
    d.visibility_offset = visibility_offset_;
    d.disable_viewport_transform = disable_viewport_transform_;
    d.disable_primitive_restart = disable_primitive_restart_;
    if (d.visibility_mode != NmVisibilityResultMode::Disabled && pass_.visibility_result_buffer) {
        pending_->keep_buf(pass_.visibility_result_buffer);
    }

    const NmUploadedShaderBo *vs_sh = pso_->vs ? pso_->vs.get() : nullptr;
    const NmUploadedShaderBo *fs_sh = pso_->fs ? pso_->fs.get() : nullptr;

    /* VS buffers */
    if (!has_recorded_draw_ || (eff_dirty & NM_MALI_DIRTY_VS_BUFFERS) != 0u) {
        const uint32_t off = static_cast<uint32_t>(po.vs_buf_pool.size());
        uint32_t m = vs_buf_mask_;
        while (m != 0u) {
            const uint32_t slot = static_cast<uint32_t>(__builtin_ctz(m));
            m &= (m - 1u);
            const auto &b = vs_buf_slots_[slot];
            if (b.buf && b.offset < b.buf->length()) {
                pending_->keep_buf(b.buf);
                po.vs_buf_pool.push_back({slot, b.buf->gpu_va() + b.offset, b.buf->length() - b.offset});
            }
        }
        last_vs_buf_off_ = off;
        last_vs_buf_cnt_ = static_cast<uint32_t>(po.vs_buf_pool.size()) - off;
    }
    d.vs_buf_off = last_vs_buf_off_;
    d.vs_buf_cnt = last_vs_buf_cnt_;

    /* VS inline bytes */
    if (!has_recorded_draw_ || (eff_dirty & NM_MALI_DIRTY_VS_INLINE) != 0u) {
        const uint32_t off = static_cast<uint32_t>(po.vs_inl_pool.size());
        uint32_t m = vs_inline_mask_;
        while (m != 0u) {
            const uint32_t slot = static_cast<uint32_t>(__builtin_ctz(m));
            m &= (m - 1u);
            const auto &is = vs_inline_slots_[slot];
            if (is.len > 0u) {
                const uint32_t doff = static_cast<uint32_t>(po.inline_data_pool.size());
                po.inline_data_pool.insert(po.inline_data_pool.end(), is.data(), is.data() + is.len);
                po.vs_inl_pool.push_back({slot, doff, is.len});
            }
        }
        last_vs_inl_off_ = off;
        last_vs_inl_cnt_ = static_cast<uint32_t>(po.vs_inl_pool.size()) - off;
    }
    d.vs_inl_off = last_vs_inl_off_;
    d.vs_inl_cnt = last_vs_inl_cnt_;

    /* VS textures */
    if (!has_recorded_draw_ || (eff_dirty & (NM_MALI_DIRTY_PIPELINE | NM_MALI_DIRTY_VS_TEXTURES)) != 0u) {
        const uint32_t off = static_cast<uint32_t>(po.vs_tex_pool.size());
        const BoundTex *arr = vs_texs_.data();
        const uint32_t n = vs_texs_.size();
        for (uint32_t i = 0u; i < n; ++i) {
            const auto &t = arr[i];
            if (!t.tex || t.tex->is_memoryless()) continue;
            pending_->keep_tex(t.tex);
            pending_->note_tex_read(t.tex);
            if (vs_sh && mask128_test(vs_sh->storage_tex_mask, t.slot)) {
                pending_->note_tex_write(t.tex);
            }
            po.vs_tex_pool.push_back(fill_shader_tex_binding(*t.tex, t.slot, vs_sh));
        }
        last_vs_tex_off_ = off;
        last_vs_tex_cnt_ = static_cast<uint32_t>(po.vs_tex_pool.size()) - off;
    }
    d.vs_tex_off = last_vs_tex_off_;
    d.vs_tex_cnt = last_vs_tex_cnt_;

    /* VS samplers */
    if (!has_recorded_draw_ || (eff_dirty & NM_MALI_DIRTY_VS_SAMPLERS) != 0u) {
        const uint32_t off = static_cast<uint32_t>(po.vs_smp_pool.size());
        uint32_t m = vs_smp_mask_;
        while (m != 0u) {
            const uint32_t slot = static_cast<uint32_t>(__builtin_ctz(m));
            m &= (m - 1u);
            const auto &s = vs_smp_slots_[slot];
            if (s.smp) {
                po.vs_smp_pool.push_back(make_csf_sampler_binding_lod(
                    slot, s.smp->desc, s.has_lod_override, s.lod_min, s.lod_max));
            }
        }
        last_vs_smp_off_ = off;
        last_vs_smp_cnt_ = static_cast<uint32_t>(po.vs_smp_pool.size()) - off;
    }
    d.vs_smp_off = last_vs_smp_off_;
    d.vs_smp_cnt = last_vs_smp_cnt_;

    /* FS buffers */
    if (!has_recorded_draw_ || (eff_dirty & NM_MALI_DIRTY_FS_BUFFERS) != 0u) {
        const uint32_t off = static_cast<uint32_t>(po.fs_buf_pool.size());
        uint32_t m = fs_buf_mask_;
        while (m != 0u) {
            const uint32_t slot = static_cast<uint32_t>(__builtin_ctz(m));
            m &= (m - 1u);
            const auto &b = fs_buf_slots_[slot];
            if (b.buf && b.offset < b.buf->length()) {
                pending_->keep_buf(b.buf);
                po.fs_buf_pool.push_back({slot, b.buf->gpu_va() + b.offset, b.buf->length() - b.offset});
            }
        }
        last_fs_buf_off_ = off;
        last_fs_buf_cnt_ = static_cast<uint32_t>(po.fs_buf_pool.size()) - off;
    }
    d.fs_buf_off = last_fs_buf_off_;
    d.fs_buf_cnt = last_fs_buf_cnt_;

    /* FS inline bytes */
    if (!has_recorded_draw_ || (eff_dirty & NM_MALI_DIRTY_FS_INLINE) != 0u) {
        const uint32_t off = static_cast<uint32_t>(po.fs_inl_pool.size());
        uint32_t m = fs_inline_mask_;
        while (m != 0u) {
            const uint32_t slot = static_cast<uint32_t>(__builtin_ctz(m));
            m &= (m - 1u);
            const auto &is = fs_inline_slots_[slot];
            if (is.len > 0u) {
                const uint32_t doff = static_cast<uint32_t>(po.inline_data_pool.size());
                po.inline_data_pool.insert(po.inline_data_pool.end(), is.data(), is.data() + is.len);
                po.fs_inl_pool.push_back({slot, doff, is.len});
            }
        }
        last_fs_inl_off_ = off;
        last_fs_inl_cnt_ = static_cast<uint32_t>(po.fs_inl_pool.size()) - off;
    }
    d.fs_inl_off = last_fs_inl_off_;
    d.fs_inl_cnt = last_fs_inl_cnt_;

    /* FS textures */
    if (!has_recorded_draw_ || (eff_dirty & (NM_MALI_DIRTY_PIPELINE | NM_MALI_DIRTY_FS_TEXTURES)) != 0u) {
        const uint32_t off = static_cast<uint32_t>(po.fs_tex_pool.size());
        const BoundTex *arr = fs_texs_.data();
        const uint32_t n = fs_texs_.size();
        for (uint32_t i = 0u; i < n; ++i) {
            const auto &t = arr[i];
            if (!t.tex || t.tex->is_memoryless()) continue;
            pending_->keep_tex(t.tex);
            pending_->note_tex_read(t.tex);
            if (fs_sh && mask128_test(fs_sh->storage_tex_mask, t.slot)) {
                pending_->note_tex_write(t.tex);
            }
            po.fs_tex_pool.push_back(fill_shader_tex_binding(*t.tex, t.slot, fs_sh));
        }
        last_fs_tex_off_ = off;
        last_fs_tex_cnt_ = static_cast<uint32_t>(po.fs_tex_pool.size()) - off;
    }
    d.fs_tex_off = last_fs_tex_off_;
    d.fs_tex_cnt = last_fs_tex_cnt_;

    /* FS samplers */
    if (!has_recorded_draw_ || (eff_dirty & NM_MALI_DIRTY_FS_SAMPLERS) != 0u) {
        const uint32_t off = static_cast<uint32_t>(po.fs_smp_pool.size());
        uint32_t m = fs_smp_mask_;
        while (m != 0u) {
            const uint32_t slot = static_cast<uint32_t>(__builtin_ctz(m));
            m &= (m - 1u);
            const auto &s = fs_smp_slots_[slot];
            if (s.smp) {
                po.fs_smp_pool.push_back(make_csf_sampler_binding_lod(
                    slot, s.smp->desc, s.has_lod_override, s.lod_min, s.lod_max));
            }
        }
        last_fs_smp_off_ = off;
        last_fs_smp_cnt_ = static_cast<uint32_t>(po.fs_smp_pool.size()) - off;
    }
    d.fs_smp_off = last_fs_smp_off_;
    d.fs_smp_cnt = last_fs_smp_cnt_;

    po.draws.push_back(std::move(d));
    dirty_mask_ = NM_MALI_DIRTY_VALID;
    has_recorded_draw_ = true;
    last_primitive_ = primitive;
}

void NmMaliRenderEncoder::draw_primitives(uint32_t primitive, uint32_t first_vertex,
                                          uint32_t vertex_count, uint32_t instance_count,
                                          uint32_t base_instance) {
    append_draw(primitive, vertex_count, instance_count, first_vertex, base_instance,
                NM_MALI_CSF_INDEX_NONE, nullptr, 0u);
}

void NmMaliRenderEncoder::draw_primitives_indirect(uint32_t primitive,
                                                   std::shared_ptr<NmMaliBuffer> indirect_buf,
                                                   uint64_t indirect_offset) {
    append_draw(primitive, 0u, 0u, 0u, 0u, NM_MALI_CSF_INDEX_NONE, nullptr, 0u,
                std::move(indirect_buf), indirect_offset);
}

void NmMaliRenderEncoder::draw_indexed_primitives(uint32_t primitive, uint32_t index_count,
                                                  uint32_t index_type,
                                                  std::shared_ptr<NmMaliBuffer> index_buf,
                                                  uint64_t index_buf_offset,
                                                  uint32_t instance_count, uint32_t base_vertex,
                                                  uint32_t base_instance) {
    append_draw(primitive, index_count, instance_count, base_vertex, base_instance,
                index_type, std::move(index_buf), index_buf_offset);
}

void NmMaliRenderEncoder::draw_indexed_primitives_indirect(uint32_t primitive, uint32_t index_type,
                                                           std::shared_ptr<NmMaliBuffer> index_buf,
                                                           uint64_t index_buf_offset,
                                                           std::shared_ptr<NmMaliBuffer> indirect_buf,
                                                           uint64_t indirect_offset) {
    append_draw(primitive, 0u, 0u, 0u, 0u, index_type, std::move(index_buf), index_buf_offset,
                std::move(indirect_buf), indirect_offset);
}

void NmMaliRenderEncoder::end_encoding() {
    if (ended_) return;
    ended_ = true;
    if (subordinate_sink_) {
        std::lock_guard<std::mutex> lk(subordinate_sink_->mu);
        if (pending_) {
            subordinate_sink_->pass_op = std::move(pending_->pass_op);
        }
        subordinate_sink_->ended = true;
        return;
    }
    if (pending_ && (!pending_->pass_op.draws.empty() || pass_has_clear_or_resolve(pending_->pass_op.pass))) {
        cb_.record_render_pass(std::move(pending_->pass_op));
    }
}

/* ---------------- NmMaliParallelRenderEncoder (M5 #55) ---------------- */

NmMaliParallelRenderEncoder::NmMaliParallelRenderEncoder(NmMaliCommandBuffer &cb, NmRenderPassDescriptor pass)
    : cb_(cb), pass_(std::move(pass)) {}

NmMaliParallelRenderEncoder::~NmMaliParallelRenderEncoder() {
    if (!ended_) end_encoding();
}

std::unique_ptr<NmMaliRenderEncoder> NmMaliParallelRenderEncoder::new_render_encoder() {
    std::lock_guard<std::mutex> lk(mu_);
    if (ended_) return nullptr;
    auto sink = std::make_shared<NmMaliRenderEncoder::SubordinateSink>();
    sinks_.push_back(sink);
    return std::make_unique<NmMaliRenderEncoder>(cb_, pass_, std::move(sink));
}

void NmMaliParallelRenderEncoder::set_color_store_action(uint32_t index, bool store_enable, bool resolve_enable) {
    std::lock_guard<std::mutex> lk(mu_);
    if (ended_ || index >= pass_.colors.size()) return;
    pass_.colors[index].store_enable = store_enable;
    if (!resolve_enable) {
        pass_.colors[index].resolve_texture.reset();
        pass_.colors[index].resolve_y_invert = false;
    }
}

void NmMaliParallelRenderEncoder::set_depth_store_action(bool store_enable) {
    std::lock_guard<std::mutex> lk(mu_);
    if (ended_) return;
    pass_.depth.store_enable = store_enable;
}

void NmMaliParallelRenderEncoder::set_stencil_store_action(bool store_enable) {
    std::lock_guard<std::mutex> lk(mu_);
    if (ended_) return;
    pass_.stencil.store_enable = store_enable;
}

void NmMaliParallelRenderEncoder::set_color_resolve_texture(uint32_t index,
                                                            std::shared_ptr<NmMaliTexture> texture,
                                                            uint32_t level,
                                                            uint32_t slice,
                                                            bool y_invert) {
    std::lock_guard<std::mutex> lk(mu_);
    if (ended_ || index >= pass_.colors.size()) return;
    pass_.colors[index].resolve_texture = std::move(texture);
    pass_.colors[index].resolve_level = level;
    pass_.colors[index].resolve_slice = slice;
    pass_.colors[index].resolve_y_invert = y_invert;
}

void NmMaliParallelRenderEncoder::end_encoding() {
    NmMaliCommandBuffer::RecordedRenderPass combined{};
    bool should_record = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (ended_) return;
        ended_ = true;
        combined.pass = pass_;
        for (const auto &ca : combined.pass.colors) {
            if (ca.texture) {
                if (ca.texture->is_shadow_alias()) combined.shadow_writes.push_back(ca.texture);
                if (ca.texture->is_iosurface()) combined.iosurface_writes.push_back(ca.texture);
            }
            if (ca.resolve_texture) {
                if (ca.resolve_texture->is_shadow_alias()) combined.shadow_writes.push_back(ca.resolve_texture);
                if (ca.resolve_texture->is_iosurface()) combined.iosurface_writes.push_back(ca.resolve_texture);
            }
        }
        /* Splice subordinate draws & flat descriptor pools strictly in creation order! */
        for (const auto &sink : sinks_) {
            if (!sink) continue;
            std::lock_guard<std::mutex> slk(sink->mu);
            auto &sp = sink->pass_op;
            const uint32_t base_vs_buf = static_cast<uint32_t>(combined.vs_buf_pool.size());
            const uint32_t base_fs_buf = static_cast<uint32_t>(combined.fs_buf_pool.size());
            const uint32_t base_vs_tex = static_cast<uint32_t>(combined.vs_tex_pool.size());
            const uint32_t base_fs_tex = static_cast<uint32_t>(combined.fs_tex_pool.size());
            const uint32_t base_vs_smp = static_cast<uint32_t>(combined.vs_smp_pool.size());
            const uint32_t base_fs_smp = static_cast<uint32_t>(combined.fs_smp_pool.size());
            const uint32_t base_vs_inl = static_cast<uint32_t>(combined.vs_inl_pool.size());
            const uint32_t base_fs_inl = static_cast<uint32_t>(combined.fs_inl_pool.size());
            const uint32_t base_idata = static_cast<uint32_t>(combined.inline_data_pool.size());

            combined.vs_buf_pool.insert(combined.vs_buf_pool.end(), sp.vs_buf_pool.begin(), sp.vs_buf_pool.end());
            combined.fs_buf_pool.insert(combined.fs_buf_pool.end(), sp.fs_buf_pool.begin(), sp.fs_buf_pool.end());
            combined.vs_tex_pool.insert(combined.vs_tex_pool.end(), sp.vs_tex_pool.begin(), sp.vs_tex_pool.end());
            combined.fs_tex_pool.insert(combined.fs_tex_pool.end(), sp.fs_tex_pool.begin(), sp.fs_tex_pool.end());
            combined.vs_smp_pool.insert(combined.vs_smp_pool.end(), sp.vs_smp_pool.begin(), sp.vs_smp_pool.end());
            combined.fs_smp_pool.insert(combined.fs_smp_pool.end(), sp.fs_smp_pool.begin(), sp.fs_smp_pool.end());
            combined.inline_data_pool.insert(combined.inline_data_pool.end(), sp.inline_data_pool.begin(), sp.inline_data_pool.end());
            for (auto s : sp.vs_inl_pool) { s.data_off += base_idata; combined.vs_inl_pool.push_back(s); }
            for (auto s : sp.fs_inl_pool) { s.data_off += base_idata; combined.fs_inl_pool.push_back(s); }

            for (size_t di = 0; di < sp.draws.size(); ++di) {
                auto d = std::move(sp.draws[di]);
                if (di == 0u) d.dirty_mask = NM_MALI_DIRTY_ALL_STATE;
                d.vs_buf_off += base_vs_buf;
                d.fs_buf_off += base_fs_buf;
                d.vs_tex_off += base_vs_tex;
                d.fs_tex_off += base_fs_tex;
                d.vs_smp_off += base_vs_smp;
                d.fs_smp_off += base_fs_smp;
                d.vs_inl_off += base_vs_inl;
                d.fs_inl_off += base_fs_inl;
                combined.draws.push_back(std::move(d));
            }
            for (auto &b : sp.keep_bufs) combined.keep_bufs.push_back(std::move(b));
            for (auto &t : sp.keep_texs) combined.keep_texs.push_back(std::move(t));
            for (auto &t : sp.shadow_reads) combined.shadow_reads.push_back(std::move(t));
            for (auto &t : sp.iosurface_reads) combined.iosurface_reads.push_back(std::move(t));
            for (auto &t : sp.shadow_writes) combined.shadow_writes.push_back(std::move(t));
            for (auto &t : sp.iosurface_writes) combined.iosurface_writes.push_back(std::move(t));
            sp = {};
        }
        sinks_.clear();
        should_record = !combined.draws.empty() || pass_has_clear_or_resolve(combined.pass);
    }
    if (should_record) {
        cb_.record_render_pass(std::move(combined));
    }
}

/* ---------------- NmMaliBlitEncoder ---------------- */

NmMaliBlitEncoder::NmMaliBlitEncoder(NmMaliCommandBuffer &cb) : cb_(cb) {}
void NmMaliBlitEncoder::update_fence(std::shared_ptr<NmMaliFence> /*fence*/) {}
void NmMaliBlitEncoder::wait_for_fence(std::shared_ptr<NmMaliFence> /*fence*/) {}

bool NmMaliBlitEncoder::copy_from_buffer(std::shared_ptr<NmMaliBuffer> src, uint64_t src_offset,
                                         std::shared_ptr<NmMaliBuffer> dst, uint64_t dst_offset,
                                         uint64_t byte_size) {
    if (ended_ || !src || !dst || byte_size == 0u || (byte_size & 3u) != 0u ||
        (src_offset & 3u) != 0u || (dst_offset & 3u) != 0u) return false;
    if (src_offset + byte_size > src->length() || dst_offset + byte_size > dst->length()) return false;

    std::string err;
    auto pso = cb_.device()->get_blit_copy_u32_pso(err);
    if (!pso) return false;

    const uint32_t words = static_cast<uint32_t>(byte_size / 4u);
    blit_kernels::NmBlitCopyU32Params prm{
        static_cast<uint32_t>(src_offset / 4u),
        static_cast<uint32_t>(dst_offset / 4u),
        words, 0u
    };

    NmMaliCommandBuffer::RecordedCompute op{};
    op.pso = std::move(pso);
    op.keep_bufs.push_back(src);
    op.keep_bufs.push_back(dst);
    op.buffers.push_back({0u, src->gpu_va(), src->length()});
    op.buffers.push_back({1u, dst->gpu_va(), dst->length()});
    std::vector<uint8_t> pbytes(sizeof(prm));
    std::memcpy(pbytes.data(), &prm, sizeof(prm));
    op.inline_buffers.push_back({2u, std::move(pbytes)});
    op.gx = (words + 63u) / 64u;
    op.gy = 1u; op.gz = 1u;
    op.is_blit = true;
    cb_.record_compute(std::move(op));
    return true;
}

bool NmMaliBlitEncoder::fill_buffer(std::shared_ptr<NmMaliBuffer> dst, uint64_t byte_offset,
                                    uint64_t byte_size, uint8_t value) {
    if (ended_ || !dst || byte_size == 0u || (byte_size & 3u) != 0u || (byte_offset & 3u) != 0u) return false;
    if (byte_offset + byte_size > dst->length()) return false;

    std::string err;
    auto pso = cb_.device()->get_blit_fill_u32_pso(err);
    if (!pso) return false;

    const uint32_t words = static_cast<uint32_t>(byte_size / 4u);
    const uint32_t pat = uint32_t(value) * 0x01010101u;
    blit_kernels::NmBlitCopyU32Params prm{0u, static_cast<uint32_t>(byte_offset / 4u), words, pat};

    NmMaliCommandBuffer::RecordedCompute op{};
    op.pso = std::move(pso);
    op.keep_bufs.push_back(dst);
    op.buffers.push_back({0u, dst->gpu_va(), dst->length()});
    std::vector<uint8_t> pbytes(sizeof(prm));
    std::memcpy(pbytes.data(), &prm, sizeof(prm));
    op.inline_buffers.push_back({1u, std::move(pbytes)});
    op.gx = (words + 63u) / 64u;
    op.gy = 1u; op.gz = 1u;
    op.is_blit = true;
    cb_.record_compute(std::move(op));
    return true;
}

namespace {

bool resolve_tex_plane(const NmMaliTexture &tex, NmBlitAspect aspect,
                       uint32_t level, uint32_t slice,
                       uint64_t &out_va, uint32_t &out_row_stride_B, uint32_t &out_bpp,
                       uint32_t &out_mip_w, uint32_t &out_mip_h) {
    if (tex.is_memoryless() || tex.is_afbc() || nm_mali_csf_format_is_compressed(tex.format())) return false;
    if (level >= tex.mipmap_level_count() || slice >= tex.array_length()) return false;
    out_mip_w = std::max(1u, tex.width() >> level);
    out_mip_h = std::max(1u, tex.height() >> level);
    if (aspect == NmBlitAspect::DepthOnly) {
        if (!tex.has_depth_plane() || level != 0u) return false;
        out_va = tex.depth_gpu_va();
        out_row_stride_B = tex.depth_row_stride_bytes();
        out_bpp = 4u;
        return out_va != 0u && out_row_stride_B >= out_mip_w * 4u;
    }
    if (aspect == NmBlitAspect::StencilOnly) {
        if (!tex.has_stencil_plane() || level != 0u) return false;
        out_va = tex.stencil_gpu_va();
        out_row_stride_B = tex.stencil_row_stride_bytes();
        out_bpp = 1u;
        return out_va != 0u && out_row_stride_B >= out_mip_w;
    }
    if (is_dual_plane_ds(tex.format())) return false;
    out_va = tex.mip_gpu_va(level, slice);
    out_row_stride_B = tex.mip_row_stride_bytes(level);
    out_bpp = nm_mali_csf_format_bpp(tex.format());
    return out_va != 0u && (out_bpp == 1u || out_bpp == 2u || out_bpp == 4u || out_bpp == 8u || out_bpp == 16u);
}

} // namespace

bool NmMaliBlitEncoder::copy_from_buffer_to_texture(std::shared_ptr<NmMaliBuffer> src, uint64_t src_offset,
                                                    uint32_t src_bytes_per_row,
                                                    std::shared_ptr<NmMaliTexture> dst,
                                                    uint32_t dst_x, uint32_t dst_y,
                                                    uint32_t width, uint32_t height,
                                                    NmBlitAspect aspect,
                                                    uint32_t dst_level, uint32_t dst_slice) {
    if (ended_ || !src || !dst || width == 0u || height == 0u) return false;
    uint64_t dst_va = 0u; uint32_t dst_stride_B = 0u, bpp = 0u, mip_w = 0u, mip_h = 0u;
    if (!resolve_tex_plane(*dst, aspect, dst_level, dst_slice, dst_va, dst_stride_B, bpp, mip_w, mip_h)) return false;
    if (dst_x + width > mip_w || dst_y + height > mip_h) return false;
    if (src_bytes_per_row < width * bpp || src_offset + uint64_t(src_bytes_per_row) * height > src->length()) return false;

    const bool use_u8 = (bpp == 1u || bpp == 2u);
    const uint32_t elem_sz = use_u8 ? 1u : 4u;
    const uint32_t elems_per_px = bpp / elem_sz;
    if ((src_offset % elem_sz) != 0u || (src_bytes_per_row % elem_sz) != 0u || (dst_stride_B % elem_sz) != 0u) return false;

    std::string err;
    auto pso = use_u8 ? cb_.device()->get_blit_2d_u8_pso(err)
                      : cb_.device()->get_blit_2d_u32_pso(err);
    if (!pso) return false;

    const uint32_t w_elems = width * elems_per_px;
    const uint32_t s_stride_e = src_bytes_per_row / elem_sz;
    const uint32_t d_stride_e = dst_stride_B / elem_sz;
    blit_kernels::NmBlit2DLinearParams prm{
        w_elems, height, s_stride_e, d_stride_e,
        static_cast<uint32_t>(src_offset / elem_sz),
        dst_y * d_stride_e + dst_x * elems_per_px,
        0u, 0u
    };

    NmMaliCommandBuffer::RecordedCompute op{};
    op.pso = std::move(pso);
    op.keep_bufs.push_back(src);
    op.keep_texs.push_back(dst);
    op.buffers.push_back({0u, src->gpu_va(), src->length()});
    op.buffers.push_back({1u, dst_va, uint64_t(dst_stride_B) * mip_h});
    if (dst->is_shadow_alias()) {
        if (dst_x != 0u || dst_y != 0u || width < mip_w || height < mip_h) {
            op.shadow_reads.push_back(dst);
        }
        op.shadow_writes.push_back(dst);
    }
    if (dst->is_iosurface()) op.iosurface_writes.push_back(dst);
    std::vector<uint8_t> pbytes(sizeof(prm));
    std::memcpy(pbytes.data(), &prm, sizeof(prm));
    op.inline_buffers.push_back({2u, std::move(pbytes)});
    op.gx = (w_elems + 7u) / 8u;
    op.gy = (height + 7u) / 8u;
    op.gz = 1u;
    op.is_blit = true;
    op.is_ds_single_plane_blit = (aspect != NmBlitAspect::Color);
    cb_.record_compute(std::move(op));
    return true;
}

bool NmMaliBlitEncoder::copy_from_texture_to_buffer(std::shared_ptr<NmMaliTexture> src,
                                                    uint32_t src_x, uint32_t src_y,
                                                    uint32_t width, uint32_t height,
                                                    std::shared_ptr<NmMaliBuffer> dst, uint64_t dst_offset,
                                                    uint32_t dst_bytes_per_row,
                                                    NmBlitAspect aspect,
                                                    uint32_t src_level, uint32_t src_slice) {
    if (ended_ || !src || !dst || width == 0u || height == 0u) return false;
    uint64_t src_va = 0u; uint32_t src_stride_B = 0u, bpp = 0u, mip_w = 0u, mip_h = 0u;
    if (!resolve_tex_plane(*src, aspect, src_level, src_slice, src_va, src_stride_B, bpp, mip_w, mip_h)) return false;
    if (src_x + width > mip_w || src_y + height > mip_h) return false;
    if (dst_bytes_per_row < width * bpp || dst_offset + uint64_t(dst_bytes_per_row) * height > dst->length()) return false;

    const bool use_u8 = (bpp == 1u || bpp == 2u);
    const uint32_t elem_sz = use_u8 ? 1u : 4u;
    const uint32_t elems_per_px = bpp / elem_sz;
    if ((dst_offset % elem_sz) != 0u || (dst_bytes_per_row % elem_sz) != 0u || (src_stride_B % elem_sz) != 0u) return false;

    std::string err;
    auto pso = use_u8 ? cb_.device()->get_blit_2d_u8_pso(err)
                      : cb_.device()->get_blit_2d_u32_pso(err);
    if (!pso) return false;

    const uint32_t w_elems = width * elems_per_px;
    const uint32_t s_stride_e = src_stride_B / elem_sz;
    const uint32_t d_stride_e = dst_bytes_per_row / elem_sz;
    blit_kernels::NmBlit2DLinearParams prm{
        w_elems, height, s_stride_e, d_stride_e,
        src_y * s_stride_e + src_x * elems_per_px,
        static_cast<uint32_t>(dst_offset / elem_sz),
        0u, 0u
    };

    NmMaliCommandBuffer::RecordedCompute op{};
    op.pso = std::move(pso);
    op.keep_texs.push_back(src);
    op.keep_bufs.push_back(dst);
    op.buffers.push_back({0u, src_va, uint64_t(src_stride_B) * mip_h});
    op.buffers.push_back({1u, dst->gpu_va(), dst->length()});
    if (src->is_shadow_alias()) op.shadow_reads.push_back(src);
    if (src->is_iosurface()) op.iosurface_reads.push_back(src);
    std::vector<uint8_t> pbytes(sizeof(prm));
    std::memcpy(pbytes.data(), &prm, sizeof(prm));
    op.inline_buffers.push_back({2u, std::move(pbytes)});
    op.gx = (w_elems + 7u) / 8u;
    op.gy = (height + 7u) / 8u;
    op.gz = 1u;
    op.is_blit = true;
    op.is_ds_single_plane_blit = (aspect != NmBlitAspect::Color);
    cb_.record_compute(std::move(op));
    return true;
}

bool NmMaliBlitEncoder::copy_from_texture_to_texture(std::shared_ptr<NmMaliTexture> src,
                                                     uint32_t src_x, uint32_t src_y,
                                                     std::shared_ptr<NmMaliTexture> dst,
                                                     uint32_t dst_x, uint32_t dst_y,
                                                     uint32_t width, uint32_t height,
                                                     NmBlitAspect aspect,
                                                     uint32_t src_level, uint32_t src_slice,
                                                     uint32_t dst_level, uint32_t dst_slice) {
    if (ended_ || !src || !dst || width == 0u || height == 0u) return false;
    uint64_t src_va = 0u, dst_va = 0u;
    uint32_t src_stride_B = 0u, dst_stride_B = 0u, src_bpp = 0u, dst_bpp = 0u;
    uint32_t smw = 0u, smh = 0u, dmw = 0u, dmh = 0u;
    NmBlitAspect src_aspect = aspect;
    NmBlitAspect dst_aspect = aspect;
    if (aspect == NmBlitAspect::StencilOnly &&
        (src->has_stencil_plane() || dst->has_stencil_plane())) {
        /* G1 AppleMetalGLRenderer glBlitFramebuffer copies stencil between D32S8/S8 and 1-bpp R8Uint. */
        if (!src->has_stencil_plane() && !is_dual_plane_ds(src->format()) &&
            nm_mali_csf_format_bpp(src->format()) == 1u) {
            src_aspect = NmBlitAspect::Color;
        }
        if (!dst->has_stencil_plane() && !is_dual_plane_ds(dst->format()) &&
            nm_mali_csf_format_bpp(dst->format()) == 1u) {
            dst_aspect = NmBlitAspect::Color;
        }
    } else if (aspect == NmBlitAspect::DepthOnly &&
               (src->has_depth_plane() || dst->has_depth_plane())) {
        if (!src->has_depth_plane() && !is_dual_plane_ds(src->format()) &&
            nm_mali_csf_format_bpp(src->format()) == 4u) {
            src_aspect = NmBlitAspect::Color;
        }
        if (!dst->has_depth_plane() && !is_dual_plane_ds(dst->format()) &&
            nm_mali_csf_format_bpp(dst->format()) == 4u) {
            dst_aspect = NmBlitAspect::Color;
        }
    }
    if (!resolve_tex_plane(*src, src_aspect, src_level, src_slice, src_va, src_stride_B, src_bpp, smw, smh) ||
        !resolve_tex_plane(*dst, dst_aspect, dst_level, dst_slice, dst_va, dst_stride_B, dst_bpp, dmw, dmh) ||
        src_bpp != dst_bpp) return false;
    if (src_x + width > smw || src_y + height > smh || dst_x + width > dmw || dst_y + height > dmh) return false;

    const bool use_u8 = (src_bpp == 1u || src_bpp == 2u);
    const uint32_t elem_sz = use_u8 ? 1u : 4u;
    const uint32_t elems_per_px = src_bpp / elem_sz;

    std::string err;
    auto pso = use_u8 ? cb_.device()->get_blit_2d_u8_pso(err)
                      : cb_.device()->get_blit_2d_u32_pso(err);
    if (!pso) return false;

    const uint32_t w_elems = width * elems_per_px;
    const uint32_t s_stride_e = src_stride_B / elem_sz;
    const uint32_t d_stride_e = dst_stride_B / elem_sz;
    blit_kernels::NmBlit2DLinearParams prm{
        w_elems, height, s_stride_e, d_stride_e,
        src_y * s_stride_e + src_x * elems_per_px,
        dst_y * d_stride_e + dst_x * elems_per_px,
        0u, 0u
    };

    NmMaliCommandBuffer::RecordedCompute op{};
    op.pso = std::move(pso);
    op.keep_texs.push_back(src);
    op.keep_texs.push_back(dst);
    op.buffers.push_back({0u, src_va, uint64_t(src_stride_B) * smh});
    op.buffers.push_back({1u, dst_va, uint64_t(dst_stride_B) * dmh});
    if (src->is_shadow_alias()) op.shadow_reads.push_back(src);
    if (dst->is_shadow_alias()) {
        if (dst_x != 0u || dst_y != 0u || width < dmw || height < dmh) {
            op.shadow_reads.push_back(dst);
        }
        op.shadow_writes.push_back(dst);
    }
    if (src->is_iosurface()) op.iosurface_reads.push_back(src);
    if (dst->is_iosurface()) op.iosurface_writes.push_back(dst);
    std::vector<uint8_t> pbytes(sizeof(prm));
    std::memcpy(pbytes.data(), &prm, sizeof(prm));
    op.inline_buffers.push_back({2u, std::move(pbytes)});
    op.gx = (w_elems + 7u) / 8u;
    op.gy = (height + 7u) / 8u;
    op.gz = 1u;
    op.is_blit = true;
    op.is_ds_single_plane_blit = (aspect != NmBlitAspect::Color);
    cb_.record_compute(std::move(op));
    return true;
}

bool NmMaliBlitEncoder::generate_mipmaps(std::shared_ptr<NmMaliTexture> tex) {
    if (ended_ || !tex || tex->is_memoryless() || tex->is_afbc() ||
        tex->is_compressed() || is_dual_plane_ds(tex->format()) || !tex->has_layout_ex()) {
        return false;
    }
    const uint32_t mips = tex->mipmap_level_count();
    if (mips <= 1u) return true; /* Single mip level: no-op per Metal spec */

    uint32_t eff_view_fmt = 0u;
    if (!mipmap_downsample_view_format(tex->format(), eff_view_fmt)) {
        return false;
    }

    std::string err;
    auto pso = cb_.device()->get_mipmap_downsample_2d_pso(err);
    if (!pso) return false;

    NmMaliCsfSamplerBinding mip_smp{};
    mip_smp.sampler_index = 0u;
    mip_smp.use_extended = true;
    mip_smp.normalized_coords = true;
    mip_smp.min_filter = 1u; /* linear */
    mip_smp.mag_filter = 1u; /* linear */
    mip_smp.mip_filter = 0u; /* none (single-level view) */
    mip_smp.address_s = 1u;  /* clamp_to_edge */
    mip_smp.address_t = 1u;
    mip_smp.address_r = 1u;
    mip_smp.compare_func = 8u; /* none */
    mip_smp.max_anisotropy = 1u;
    mip_smp.border_color = 0u;
    mip_smp.lod_min = 0.0f;
    mip_smp.lod_max = 0.0f;

    /* Note: tex->array_length() ALREADY returns total faces (6 / 6*N) for TEX_CUBE — do NOT multiply by 6! */
    const uint32_t slices = tex->array_length();
    const uint32_t base_lvl = tex->parent_relative_level();
    const uint32_t base_sl = tex->parent_relative_slice();
    for (uint32_t sl = 0u; sl < slices; ++sl) {
        for (uint32_t lvl = 1u; lvl < mips; ++lvl) {
            const uint32_t dw = std::max(1u, tex->width() >> lvl);
            const uint32_t dh = std::max(1u, tex->height() >> lvl);

            NmMaliCsfTextureBinding src_tb = tex->fill_csf_binding(0u, false, false);
            src_tb.view_format = eff_view_fmt;
            src_tb.view_dim_override = true;
            src_tb.view_dim = NM_MALI_CSF_TEX_2D;
            src_tb.first_level = base_lvl + (lvl - 1u);
            src_tb.level_count = 1u;
            src_tb.first_layer = base_sl + sl;
            src_tb.layer_count = 1u;
            src_tb.has_swizzle = false;

            NmMaliCsfTextureBinding dst_tb = tex->fill_csf_binding(1u, true, false);
            dst_tb.view_format = eff_view_fmt;
            dst_tb.view_dim_override = true;
            dst_tb.view_dim = NM_MALI_CSF_TEX_2D;
            dst_tb.first_level = base_lvl + lvl;
            dst_tb.level_count = 1u;
            dst_tb.first_layer = base_sl + sl;
            dst_tb.layer_count = 1u;
            dst_tb.has_swizzle = false;

            blit_kernels::NmBlitMipDownsampleParams prm{
                dw, dh, 1.0f / static_cast<float>(dw), 1.0f / static_cast<float>(dh)
            };

            NmMaliCommandBuffer::RecordedCompute op{};
            op.pso = pso;
            op.keep_texs.push_back(tex);
            op.textures.push_back(src_tb);
            op.textures.push_back(dst_tb);
            op.samplers.push_back(mip_smp);
            if (lvl == 1u && sl == 0u && tex->is_shadow_alias()) op.shadow_reads.push_back(tex);
            if (lvl + 1u == mips && sl + 1u == slices && tex->is_shadow_alias()) op.shadow_writes.push_back(tex);
            if (lvl == 1u && sl == 0u && tex->is_iosurface()) op.iosurface_reads.push_back(tex);
            if (lvl + 1u == mips && sl + 1u == slices && tex->is_iosurface()) op.iosurface_writes.push_back(tex);
            std::vector<uint8_t> pbytes(sizeof(prm));
            std::memcpy(pbytes.data(), &prm, sizeof(prm));
            op.inline_buffers.push_back({0u, std::move(pbytes)});
            op.gx = (dw + 7u) / 8u;
            op.gy = (dh + 7u) / 8u;
            op.gz = 1u;
            op.skip_pre_flush = false; /* Keep inter-level FLUSH_CACHE2 between lvl-1 write and lvl read */
            op.is_blit = true;
            cb_.record_compute(std::move(op));
        }
    }
    cb_.device()->note_mipmap_generation();
    return true;
}

void NmMaliBlitEncoder::end_encoding() { ended_ = true; }

/* ---------------- NmMaliCommandBuffer ---------------- */

namespace {
thread_local const NmMaliCommandBuffer *t_active_cb_handler = nullptr;

struct ActiveCbHandlerScope {
    const NmMaliCommandBuffer *prev = nullptr;
    explicit ActiveCbHandlerScope(const NmMaliCommandBuffer *cur) : prev(t_active_cb_handler) {
        t_active_cb_handler = cur;
    }
    ~ActiveCbHandlerScope() {
        t_active_cb_handler = prev;
    }
};
} // namespace

NmMaliCommandBuffer::NmMaliCommandBuffer(std::shared_ptr<NmMaliDevice> dev,
                                         std::weak_ptr<NmMaliQueueState> queue_state)
    : dev_(std::move(dev)), queue_state_(std::move(queue_state)) {}

NmMaliCommandBuffer::~NmMaliCommandBuffer() {
    release_surface_uses();
    if (queue_slot_id_ != 0u && !commit_submitted_) {
        if (auto qs = queue_state_.lock()) {
            qs->abandon_slot(queue_slot_id_);
        }
    }
}

std::unique_ptr<NmMaliComputeEncoder> NmMaliCommandBuffer::new_compute_encoder() {
    return std::make_unique<NmMaliComputeEncoder>(*this);
}

std::unique_ptr<NmMaliRenderEncoder> NmMaliCommandBuffer::new_render_encoder(const NmRenderPassDescriptor &pass) {
    return std::make_unique<NmMaliRenderEncoder>(*this, pass);
}

std::unique_ptr<NmMaliParallelRenderEncoder> NmMaliCommandBuffer::new_parallel_render_encoder(
    const NmRenderPassDescriptor &pass) {
    return std::make_unique<NmMaliParallelRenderEncoder>(*this, pass);
}

std::unique_ptr<NmMaliBlitEncoder> NmMaliCommandBuffer::new_blit_encoder() {
    return std::make_unique<NmMaliBlitEncoder>(*this);
}

void NmMaliCommandBuffer::encode_signal_event(std::shared_ptr<NmMaliEvent> ev, uint64_t value) {
    if (!ev) return;
    RecordedOp r{};
    r.kind = RecordedOp::Kind::EventOp;
    r.event_op = {std::move(ev), value, true};
    ops_.push_back(std::move(r));
}

void NmMaliCommandBuffer::encode_wait_for_event(std::shared_ptr<NmMaliEvent> ev, uint64_t value) {
    if (!ev) return;
    RecordedOp r{};
    r.kind = RecordedOp::Kind::EventOp;
    r.event_op = {std::move(ev), value, false};
    ops_.push_back(std::move(r));
}

void NmMaliCommandBuffer::enqueue() {
    std::lock_guard<std::mutex> lk(state_mu_);
    if (commit_submitted_ || queue_slot_id_ != 0u) return;
    if (auto qs = queue_state_.lock()) {
        queue_slot_id_ = qs->reserve_slot(shared_from_this());
    }
    if (status_.load(std::memory_order_acquire) == NmCommandBufferStatus::NotEnqueued) {
        status_.store(NmCommandBufferStatus::Enqueued, std::memory_order_release);
    }
}

void NmMaliCommandBuffer::add_scheduled_handler(std::function<void(NmMaliCommandBuffer &)> fn) {
    if (!fn) return;
    bool fire_now = false;
    {
        std::lock_guard<std::mutex> lk(state_mu_);
        if (scheduled_fired_) fire_now = true;
        else scheduled_handlers_.push_back(std::move(fn));
    }
    if (fire_now) fn(*this);
}

void NmMaliCommandBuffer::add_completed_handler(std::function<void(NmMaliCommandBuffer &)> fn) {
    if (!fn) return;
    bool fire_now = false;
    {
        std::lock_guard<std::mutex> lk(state_mu_);
        if (completed_fired_) fire_now = true;
        else completed_handlers_.push_back(std::move(fn));
    }
    if (fire_now) fn(*this);
}

std::string NmMaliCommandBuffer::last_error() const {
    std::lock_guard<std::mutex> lk(state_mu_);
    return last_error_;
}

double NmMaliCommandBuffer::kernel_start_time() const {
    std::lock_guard<std::mutex> lk(state_mu_);
    const auto st = status_.load(std::memory_order_acquire);
    return nm_mali_resolve_kernel_times(
               kernel_start_time_, kernel_end_time_,
               scheduled_fired_ || st >= NmCommandBufferStatus::Scheduled,
               st == NmCommandBufferStatus::Error,
               gpu_start_time_, gpu_end_time_).kernel_start;
}

double NmMaliCommandBuffer::kernel_end_time() const {
    std::lock_guard<std::mutex> lk(state_mu_);
    const auto st = status_.load(std::memory_order_acquire);
    return nm_mali_resolve_kernel_times(
               kernel_start_time_, kernel_end_time_,
               scheduled_fired_ || st >= NmCommandBufferStatus::Scheduled,
               st == NmCommandBufferStatus::Error,
               gpu_start_time_, gpu_end_time_).kernel_end;
}

double NmMaliCommandBuffer::gpu_start_time() const {
    std::lock_guard<std::mutex> lk(state_mu_);
    return gpu_start_time_;
}

double NmMaliCommandBuffer::gpu_end_time() const {
    std::lock_guard<std::mutex> lk(state_mu_);
    return gpu_end_time_;
}

void NmMaliCommandBuffer::record_kernel_end() {
    std::lock_guard<std::mutex> lk(state_mu_);
    const double now = steady_seconds_now();
    if (kernel_start_time_ <= 0.0) kernel_start_time_ = now;
    if (kernel_end_time_ <= 0.0) kernel_end_time_ = std::max(kernel_start_time_, now);
}

void NmMaliCommandBuffer::fire_scheduled_handlers() {
    if (scheduled_fired_atomic_.load(std::memory_order_acquire)) return;
    std::vector<std::function<void(NmMaliCommandBuffer &)>> to_fire;
    {
        std::lock_guard<std::mutex> lk(state_mu_);
        if (scheduled_fired_) return;
        scheduled_fired_ = true;
        scheduled_fired_atomic_.store(true, std::memory_order_release);
        if (status_.load(std::memory_order_acquire) < NmCommandBufferStatus::Scheduled) {
            status_.store(NmCommandBufferStatus::Scheduled, std::memory_order_release);
        }
        const double now = steady_seconds_now();
        if (kernel_start_time_ <= 0.0) kernel_start_time_ = now;
        if (kernel_end_time_ <= 0.0) kernel_end_time_ = std::max(kernel_start_time_, now);
        gpu_start_time_ = std::max(kernel_end_time_, now);
        to_fire.swap(scheduled_handlers_);
    }
    state_cv_.notify_all();
    if (!to_fire.empty()) {
        const uint64_t done_t0 = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count());
        {
            ActiveCbHandlerScope handler_scope(this);
            for (auto &fn : to_fire) {
                if (fn) fn(*this);
            }
        }
        if (dev_) {
            const uint64_t done_t1 = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now().time_since_epoch()).count());
            dev_->note_cb_done_us(done_t1 - done_t0);
        }
    }
}

void NmMaliCommandBuffer::finish_with_status(NmCommandBufferStatus final_status, const std::string &err_msg) {
    /* Guarantee scheduled handlers ALWAYS run before completed handlers, even on Error! */
    if (!scheduled_fired_atomic_.load(std::memory_order_acquire)) {
        fire_scheduled_handlers();
    }
    std::vector<std::function<void(NmMaliCommandBuffer &)>> to_fire;
    {
        std::lock_guard<std::mutex> lk(state_mu_);
        if (completed_fired_) return;
        completed_fired_ = true;
        gpu_end_time_ = std::max(gpu_start_time_, steady_seconds_now());
        if (!err_msg.empty()) last_error_ = err_msg;
        status_.store(final_status, std::memory_order_release);
        to_fire.swap(completed_handlers_);
    }
    if (!to_fire.empty()) {
        const uint64_t done_t0 = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count());
        {
            ActiveCbHandlerScope handler_scope(this);
            for (auto &fn : to_fire) {
                if (fn) fn(*this);
            }
        }
        if (dev_) {
            const uint64_t done_t1 = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now().time_since_epoch()).count());
            dev_->note_cb_done_us(done_t1 - done_t0);
        }
    }
    if (final_status == NmCommandBufferStatus::Error && dev_) {
        dev_->notify_cb_error(*this);
    }
    /* Recycle RecordedRenderPass & RecordedCompute vector capacities back to device pools
     * (dropping all strong refs BEFORE waking wait_until_completed()!). */
    if (dev_) {
        for (auto &op : ops_) {
            if (op.kind == RecordedOp::Kind::RenderPass) {
                dev_->recycle_recorded_rp(std::move(op.render_pass));
            } else if (op.kind == RecordedOp::Kind::Compute) {
                dev_->recycle_recorded_compute(std::move(op.compute));
            }
        }
    }
    release_surface_uses();
    ops_.clear();
    if (dev_) {
        dev_->unregister_in_flight_cb(this);
    }
    {
        std::lock_guard<std::mutex> lk(state_mu_);
        completed_handlers_done_ = true;
    }
    state_cv_.notify_all();
}

void NmMaliCommandBuffer::release_surface_uses() noexcept {
    std::vector<std::shared_ptr<NmMaliTexture::SurfaceUseHooks>> to_release;
    {
        std::lock_guard<std::mutex> lk(surface_use_mu_);
        to_release.swap(held_surface_uses_);
    }
    for (auto &h : to_release) {
        if (h && h->dec_use) {
            h->dec_use();
            if (dev_) dev_->note_surface_use_release();
        }
    }
}

void NmMaliCommandBuffer::collect_used_resources() {
    used_bo_handles_.clear();
    used_buffer_vas_.clear();
    used_iosurface_ids_.clear();
    used_host_aliases_.clear();
    NmSmallHandleSet<uint64_t, 32u> seen_use_keys;
    std::vector<std::shared_ptr<NmMaliTexture::SurfaceUseHooks>> to_acquire;

    auto add_buf = [&](const std::shared_ptr<NmMaliBuffer> &b) {
        if (b && b->allocation().handle != 0u) {
            (void)used_bo_handles_.insert(b->allocation().handle);
            if (b->gpu_va() != 0u) (void)used_buffer_vas_.insert(b->gpu_va());
        }
    };
    auto add_tex = [&](const std::shared_ptr<NmMaliTexture> &t) {
        if (!t) return;
        if (t->bo_handle() != 0u) (void)used_bo_handles_.insert(t->bo_handle());
        if (t->iosurface_id() != 0u) (void)used_iosurface_ids_.insert(t->iosurface_id());
        if (t->host_alias_va() != 0u) (void)used_host_aliases_.insert(t->host_alias_va());
        if (const auto &sh = t->surface_use_hooks()) {
            const uint64_t uk = sh->dedup_key ? sh->dedup_key : reinterpret_cast<uint64_t>(sh.get());
            if (seen_use_keys.insert(uk)) {
                to_acquire.push_back(sh);
            }
        }
        add_buf(t->backing_buffer());
    };

    for (const auto &op : ops_) {
        if (op.kind == RecordedOp::Kind::Compute) {
            const auto &c = op.compute;
            for (const auto &b : c.keep_bufs) add_buf(b);
            add_buf(c.indirect_buf);
            for (const auto &t : c.keep_texs) add_tex(t);
            for (const auto &t : c.shadow_reads) add_tex(t);
            for (const auto &t : c.shadow_writes) add_tex(t);
            for (const auto &t : c.iosurface_reads) add_tex(t);
            for (const auto &t : c.iosurface_writes) add_tex(t);
        } else if (op.kind == RecordedOp::Kind::RenderPass) {
            const auto &r = op.render_pass;
            for (const auto &ca : r.pass.colors) {
                add_tex(ca.texture);
                add_tex(ca.resolve_texture);
            }
            add_tex(r.pass.depth.texture);
            add_tex(r.pass.stencil.texture);
            add_buf(r.pass.visibility_result_buffer);
            for (const auto &b : r.keep_bufs) add_buf(b);
            for (const auto &t : r.keep_texs) add_tex(t);
            for (const auto &t : r.shadow_reads) add_tex(t);
            for (const auto &t : r.iosurface_reads) add_tex(t);
            for (const auto &t : r.shadow_writes) add_tex(t);
            for (const auto &t : r.iosurface_writes) add_tex(t);
            for (const auto &d : r.draws) {
                if (d.indirect_buf) add_buf(d.indirect_buf);
            }
        }
    }
    if (!to_acquire.empty()) {
        for (auto &h : to_acquire) {
            if (h && h->inc_use) {
                h->inc_use();
                if (dev_) dev_->note_surface_use_acquire();
            }
        }
        std::lock_guard<std::mutex> lk(surface_use_mu_);
        for (auto &h : to_acquire) held_surface_uses_.push_back(std::move(h));
    }
}

bool NmMaliCommandBuffer::uses_resource(uint64_t bo_handle, uint32_t iosurface_id, uint64_t host_alias_va) const {
    if (bo_handle != 0u && used_bo_handles_.contains(bo_handle)) return true;
    if (iosurface_id != 0u && used_iosurface_ids_.contains(iosurface_id)) return true;
    if (host_alias_va != 0u && used_host_aliases_.contains(host_alias_va)) return true;
    return false;
}

void NmMaliCommandBuffer::record_compute(RecordedCompute op) {
    RecordedOp r{};
    r.kind = RecordedOp::Kind::Compute;
    r.compute = std::move(op);
    ops_.push_back(std::move(r));
}

void NmMaliCommandBuffer::record_render_pass(RecordedRenderPass op) {
    RecordedOp r{};
    r.kind = RecordedOp::Kind::RenderPass;
    r.render_pass = std::move(op);
    ops_.push_back(std::move(r));
}

void NmMaliCommandBuffer::commit() {
    uint64_t slot_id = 0u;
    {
        std::lock_guard<std::mutex> lk(state_mu_);
        if (commit_submitted_) return;
        commit_submitted_ = true;
        slot_id = queue_slot_id_;
        status_.store(NmCommandBufferStatus::Committed, std::memory_order_release);
    }
    collect_used_resources();
    auto self = shared_from_this();
    if (dev_) {
        dev_->register_in_flight_cb(self);
    }
    if (auto qs = queue_state_.lock()) {
        qs->commit_slot(slot_id, std::move(self));
    } else {
        execute_on_queue_thread(nullptr);
    }
}

void NmMaliCommandBuffer::wait_until_scheduled() {
    if (status_.load(std::memory_order_acquire) >= NmCommandBufferStatus::Scheduled) return;
    std::unique_lock<std::mutex> lk(state_mu_);
    state_cv_.wait(lk, [&]() {
        return status_.load(std::memory_order_acquire) >= NmCommandBufferStatus::Scheduled;
    });
}

void NmMaliCommandBuffer::wait_until_completed() {
    std::unique_lock<std::mutex> lk(state_mu_);
    state_cv_.wait(lk, [&]() {
        if (completed_handlers_done_) return true;
        auto s = status_.load(std::memory_order_acquire);
        return (s == NmCommandBufferStatus::Completed || s == NmCommandBufferStatus::Error) && completed_handlers_done_;
    });
}

bool NmMaliCommandBuffer::commit_and_wait(std::string &err) {
    commit();
    wait_until_completed();
    if (status_.load(std::memory_order_acquire) == NmCommandBufferStatus::Completed) {
        return true;
    }
    err = last_error();
    return false;
}

void NmMaliCommandBuffer::execute_on_queue_thread(const std::shared_ptr<NmMaliQueueState> &active_q) {
    auto now_us_steady = []() -> uint64_t {
        return static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count());
    };
    const uint64_t cb_exec_t0 = now_us_steady();
    uint64_t cb_backend_sub_us = 0u;
    {
        std::lock_guard<std::mutex> lk(state_mu_);
        if (kernel_start_time_ <= 0.0) kernel_start_time_ = steady_seconds_now();
    }
    INmMaliBackend &be = dev_->backend();
    const NmMaliCsfHwProps &hw = be.hw_props();

    const char *dis_env = std::getenv("NM_MALI_DISABLE_CB_CHAIN");
    const bool use_batch_chain = !(dis_env && dis_env[0] == '1');

    /* Collect unique DPU RCH9 scanout aliases written by this command buffer + estimate arena, TLS & WLS size */
    NmSmallHandleSet<uint64_t, 32u> scanout_aliases;
    size_t max_seg_draws = 1u;
    size_t max_seg_ops = 1u;
    size_t cur_seg_draws = 0u;
    size_t cur_seg_ops = 0u;
    bool has_any_render = false;
    uint32_t max_tls_thread_bytes = 0u;
    uint64_t max_wls_bytes = 0u;
    for (const auto &op : ops_) {
        if (op.kind == RecordedOp::Kind::EventOp) {
            max_seg_draws = std::max(max_seg_draws, cur_seg_draws);
            max_seg_ops = std::max(max_seg_ops, cur_seg_ops);
            cur_seg_draws = 0u;
            cur_seg_ops = 0u;
            continue;
        }
        cur_seg_ops++;
        if (op.kind == RecordedOp::Kind::Compute) {
            if (op.compute.pso && op.compute.pso->cs) {
                const auto &sdesc = op.compute.pso->cs->desc;
                max_tls_thread_bytes = std::max(max_tls_thread_bytes, sdesc.tls_size_bytes);
                uint32_t dummy_inst = 0u;
                uint64_t need_wls = nm_mali_csf_calc_wls_bytes_ex(
                    &hw, &sdesc, op.compute.gx, op.compute.gy, op.compute.gz,
                    op.compute.tgx, op.compute.tgy, op.compute.tgz,
                    op.compute.dynamic_wls_bytes, &dummy_inst);
                max_wls_bytes = std::max(max_wls_bytes, need_wls);
            }
            for (const auto &t : op.compute.shadow_reads) {
                if (t && t->has_gpu_rot_backing()) cur_seg_ops++;
            }
            for (const auto &t : op.compute.shadow_writes) {
                if (t && t->has_gpu_rot_backing()) cur_seg_ops++;
            }
            for (const auto &t : op.compute.iosurface_writes) {
                if (t && t->is_scanout()) push_unique_alias(scanout_aliases, t->host_alias_va());
            }
        } else if (op.kind == RecordedOp::Kind::RenderPass) {
            if (!op.render_pass.draws.empty() || pass_has_clear_or_resolve(op.render_pass.pass)) has_any_render = true;
            for (const auto &ca : op.render_pass.pass.colors) {
                if (ca.y_invert || ca.resolve_y_invert) cur_seg_ops += 2u;
                if (ca.texture && ca.texture->has_gpu_rot_backing()) cur_seg_ops += 2u;
                if (ca.resolve_texture && ca.resolve_texture->has_gpu_rot_backing()) cur_seg_ops += 2u;
            }
            for (const auto &t : op.render_pass.shadow_reads) {
                if (t && t->has_gpu_rot_backing()) cur_seg_ops++;
            }
            for (const auto &t : op.render_pass.shadow_writes) {
                if (t && t->has_gpu_rot_backing()) cur_seg_ops++;
            }
            cur_seg_draws += op.render_pass.draws.size();
            for (const auto &d : op.render_pass.draws) {
                if (d.pso && d.pso->vs) {
                    max_tls_thread_bytes = std::max(max_tls_thread_bytes, d.pso->vs->desc.tls_size_bytes);
                }
                if (d.pso && d.pso->fs) {
                    max_tls_thread_bytes = std::max(max_tls_thread_bytes, d.pso->fs->desc.tls_size_bytes);
                }
            }
            for (const auto &t : op.render_pass.iosurface_writes) {
                if (t && t->is_scanout()) push_unique_alias(scanout_aliases, t->host_alias_va());
            }
        }
    }
    max_seg_draws = std::max(max_seg_draws, cur_seg_draws);
    max_seg_ops = std::max(max_seg_ops, cur_seg_ops);

    /* Wave 3.0e A2: run_sync (active_q == nullptr) must NEVER touch queue-owned
     * arena/scratch BOs because the queue worker thread may still be executing
     * an in-flight GPU batch from arena_bo (concurrent free_bo -> VM_UNMAP L3 fault). */
    auto q_locked = active_q;

    uint64_t tls_gpu_va = 0u;
    std::shared_ptr<NmGpuScratchBo> tls_scratch_ref;
    struct TempBoGuard {
        INmMaliBackend &be;
        NmGpuAllocation &bo;
        ~TempBoGuard() { if (bo.handle) be.free_bo(bo); }
    };
    if (max_tls_thread_bytes > 0u) {
        const uint64_t req_tls_bytes = align_up_u64(
            nm_mali_csf_calc_tls_bytes(&hw, max_tls_thread_bytes), 4096u);
        if (req_tls_bytes > 0u) {
            tls_scratch_ref = dev_->acquire_tls_scratch_bo(req_tls_bytes);
            if (tls_scratch_ref && tls_scratch_ref->bo.gpu_va != 0u) {
                tls_gpu_va = tls_scratch_ref->bo.gpu_va;
            }
            if (tls_gpu_va == 0u) {
                std::string detail = be.last_alloc_error();
                std::string msg = "commandBuffer: failed to allocate Mali TLS scratch BO (thr=" +
                                  std::to_string(max_tls_thread_bytes) + ", req=" +
                                  std::to_string(req_tls_bytes) + ")";
                if (!detail.empty()) {
                    msg += " [" + detail + "]";
                }
                finish_with_status(NmCommandBufferStatus::Error, msg);
                return;
            }
        }
    }

    uint64_t wls_gpu_va = 0u;
    std::shared_ptr<NmGpuScratchBo> wls_scratch_ref;
    if (max_wls_bytes > 0u) {
        const uint64_t req_wls_bytes = align_up_u64(max_wls_bytes, 4096u);
        wls_scratch_ref = dev_->acquire_wls_scratch_bo(req_wls_bytes);
        if (wls_scratch_ref && wls_scratch_ref->bo.gpu_va != 0u) {
            wls_gpu_va = wls_scratch_ref->bo.gpu_va;
        }
        if (wls_gpu_va == 0u) {
            std::string detail = be.last_alloc_error();
            std::string msg = "commandBuffer: failed to allocate Mali WLS scratch BO (req=" +
                              std::to_string(req_wls_bytes) + ")";
            if (!detail.empty()) {
                msg += " [" + detail + "]";
            }
            finish_with_status(NmCommandBufferStatus::Error, msg);
            return;
        }
    }

    /* Phase 5 P5-3 + Round-6 PanVK parity: Persistent queue 64 KiB geometry buffer & 4 KiB sample
     * positions LUT + device-persistent TILER_HEAP descriptor (initialized ONCE, mutated in-place by
     * Mali CSF hardware across render passes & queues so chunk headers are never double-freed!). */
    uint64_t geom_buf_va = 0u;
    uint64_t sample_pos_va = 0u;
    uint64_t tiler_heap_desc_va = 0u;
    NmGpuAllocation temp_geom_bo{};
    NmGpuAllocation temp_spos_bo{};
    TempBoGuard temp_geom_guard{be, temp_geom_bo};
    TempBoGuard temp_spos_guard{be, temp_spos_bo};
    if (has_any_render) {
        tiler_heap_desc_va = dev_->ensure_tiler_heap_desc_bo();
        if (q_locked) {
            geom_buf_va = q_locked->ensure_geom_buf_bo_on_worker();
            sample_pos_va = q_locked->ensure_sample_pos_bo_on_worker();
        } else {
            if (be.alloc_bo(64u * 1024u, 4096u, false, temp_geom_bo)) {
                geom_buf_va = temp_geom_bo.gpu_va;
            }
            if (be.alloc_bo(4096u, 4096u, false, temp_spos_bo)) {
                NmMaliGpuArena sp_arena{};
                if (nm_mali_arena_init(&sp_arena, temp_spos_bo.cpu_ptr, temp_spos_bo.gpu_va, temp_spos_bo.size_bytes) == NM_MALI_CSF_OK &&
                    nm_mali_csf_emit_sample_positions(&sp_arena, &sample_pos_va) == NM_MALI_CSF_OK) {
                    (void)be.sync_cpu_to_gpu(temp_spos_bo, 0u, sp_arena.used);
                } else {
                    sample_pos_va = 0u;
                }
            }
        }
    }

    /* Wave 2.5 V3.2: 8192 B/draw (>2.5x worst-case Mali v13 per-draw descriptors) + OOM-aware
     * idle IOSurface LRU purge eliminates WebKit.GP arena BO allocation failures under pressure. */
    const uint64_t arena_bytes = std::max<uint64_t>(
        2u * 1024u * 1024u,
        align_up_u64(1024u * 1024u + uint64_t(max_seg_draws) * 8192u + uint64_t(max_seg_ops) * 16384u, 4096u));
    NmGpuAllocation temp_arena_bo{};
    TempBoGuard temp_arena_guard{be, temp_arena_bo};
    NmGpuAllocation *arena_bo_ptr = nullptr;
    if (q_locked) {
        arena_bo_ptr = q_locked->ensure_arena_bo_on_worker(arena_bytes);
    } else if (dev_->alloc_bo_uninit_with_oom_retry(arena_bytes, 4096u, temp_arena_bo)) {
        arena_bo_ptr = &temp_arena_bo;
    }
    if (!arena_bo_ptr || !arena_bo_ptr->handle) {
        finish_with_status(NmCommandBufferStatus::Error, "commandBuffer: failed to allocate descriptor/CS arena BO");
        return;
    }
    const NmGpuAllocation &arena_bo = *arena_bo_ptr;

    /* Wave 3.0c P1-2: assemble CSF streams & descriptors in cached WB RAM, then burst-copy
     * [dirty_start, dirty_end) sequentially into WC arena_bo right before submit! */
    std::vector<uint8_t> temp_arena_shadow;
    uint8_t *arena_stage_cpu = arena_bo.cpu_ptr;
    if (arena_bo.cpu_ptr != nullptr && arena_bo.size_bytes > 0u) {
        if (q_locked) {
            if (q_locked->arena_shadow_buf.size() < arena_bo.size_bytes) {
                q_locked->arena_shadow_buf.resize(static_cast<size_t>(arena_bo.size_bytes));
            }
            arena_stage_cpu = q_locked->arena_shadow_buf.data();
        } else {
            temp_arena_shadow.resize(static_cast<size_t>(arena_bo.size_bytes));
            arena_stage_cpu = temp_arena_shadow.data();
        }
    }

    NmMaliGpuArena arena{};
    if (nm_mali_arena_init(&arena, arena_stage_cpu, arena_bo.gpu_va, arena_bo.size_bytes) != NM_MALI_CSF_OK) {
        finish_with_status(NmCommandBufferStatus::Error, "commandBuffer: arena init failed");
        return;
    }

    auto flush_arena_to_gpu = [&]() {
        if (arena.dirty_end > arena.dirty_start) {
            const uint64_t dirty_off = arena.dirty_start;
            const uint64_t dirty_len = arena.dirty_end - arena.dirty_start;
            if (arena.cpu_base != arena_bo.cpu_ptr && arena_bo.cpu_ptr != nullptr) {
                std::memcpy(static_cast<uint8_t *>(arena_bo.cpu_ptr) + dirty_off,
                            static_cast<const uint8_t *>(arena.cpu_base) + dirty_off,
                            static_cast<size_t>(dirty_len));
            }
            (void)be.sync_cpu_to_gpu(arena_bo, dirty_off, dirty_len);
        }
    };

    /* Wrap scanout-writing command buffer with XringMaliCsf DPU RCH9 scanout fence */
    struct ScanoutFenceGuard {
        INmMaliBackend &be;
        uint64_t cmd_id = 0u;
        bool active = false;
        bool completed = false;
        void finish(bool ok) {
            if (active && cmd_id != 0u) {
                active = false;
                completed = ok;
                (void)be.scanout_write_end(cmd_id, ok);
            }
        }
        ~ScanoutFenceGuard() {
            finish(completed);
        }
    } scanout_guard{be};

    if (!scanout_aliases.empty()) {
        scanout_guard.cmd_id = dev_->next_scanout_cmd_id();
        if (be.scanout_write_begin(scanout_guard.cmd_id, scanout_aliases.data(),
                                   static_cast<uint32_t>(scanout_aliases.size()))) {
            scanout_guard.active = true;
            dev_->note_scanout_fence();
        }
    }

    fire_scheduled_handlers();

    /* Shared helpers to build CSF ComputeDispatch and RenderPass descriptors into arena */
    auto build_compute_op = [&](RecordedCompute &c,
                                std::vector<NmMaliCsfBufferBinding> &bufs,
                                NmMaliCsfComputeDispatch &disp,
                                bool &out_skipped,
                                std::string &err_out) -> bool {
        out_skipped = false;
        uint32_t eff_gx = c.gx, eff_gy = c.gy, eff_gz = c.gz;
        if (c.is_indirect) {
            if (!c.indirect_buf || !c.indirect_buf->contents() ||
                c.indirect_offset + 12u > c.indirect_buf->length()) {
                err_out = "compute: invalid indirect dispatch buffer";
                return false;
            }
            (void)c.indirect_buf->sync_gpu_to_cpu(c.indirect_offset, 12u);
            uint32_t args[3] = {0u, 0u, 0u};
            std::memcpy(args, c.indirect_buf->contents() + c.indirect_offset, sizeof(args));
            dev_->note_indirect_dispatch();
            if (args[0] == 0u || args[1] == 0u || args[2] == 0u) {
                out_skipped = true;
                return true;
            }
            eff_gx = args[0]; eff_gy = args[1]; eff_gz = args[2];
        }

        bufs = c.buffers;
        for (const auto &ib : c.inline_buffers) {
            uint64_t p_va = 0u;
            if (nm_mali_arena_upload(&arena, ib.bytes.data(), ib.bytes.size(), 64u, &p_va) != NM_MALI_CSF_OK) {
                err_out = "compute: failed to upload inline setBytes payload";
                return false;
            }
            bufs.push_back({ib.slot, p_va, ib.bytes.size()});
        }

        uint32_t wls_inst = 0u;
        uint64_t wls_bytes = nm_mali_csf_calc_wls_bytes_ex(
            &hw, &c.pso->cs->desc, eff_gx, eff_gy, eff_gz,
            c.tgx, c.tgy, c.tgz, c.dynamic_wls_bytes, &wls_inst);

        disp = {};
        disp.shader = &c.pso->cs->desc;
        disp.bindings.buffers = bufs.empty() ? nullptr : bufs.data();
        disp.bindings.buffer_count = static_cast<uint32_t>(bufs.size());
        disp.bindings.textures = c.textures.empty() ? nullptr : c.textures.data();
        disp.bindings.texture_count = static_cast<uint32_t>(c.textures.size());
        disp.bindings.samplers = c.samplers.empty() ? nullptr : c.samplers.data();
        disp.bindings.sampler_count = static_cast<uint32_t>(c.samplers.size());
        dev_->attach_bindless_tables(disp.bindings);
        disp.grid_x = eff_gx; disp.grid_y = eff_gy; disp.grid_z = eff_gz;
        disp.base_wg_x = c.base_wg_x; disp.base_wg_y = c.base_wg_y; disp.base_wg_z = c.base_wg_z;
        disp.total_grid_x = c.total_gx; disp.total_grid_y = c.total_gy; disp.total_grid_z = c.total_gz;
        disp.base_global_x = c.base_global_x; disp.base_global_y = c.base_global_y; disp.base_global_z = c.base_global_z;
        disp.threads_per_grid_x = c.tpg_x; disp.threads_per_grid_y = c.tpg_y; disp.threads_per_grid_z = c.tpg_z;
        disp.local_size_x = c.tgx; disp.local_size_y = c.tgy; disp.local_size_z = c.tgz;
        disp.dynamic_wls_bytes = c.dynamic_wls_bytes;
        disp.emit_scoreboard_init = true;
        disp.wls_gpu_va = wls_bytes ? wls_gpu_va : 0u;
        disp.wls_size_bytes = wls_bytes;
        disp.tls_gpu_va = c.pso->cs->desc.tls_size_bytes ? tls_gpu_va : 0u;
        return true;
    };

    auto build_render_op = [&](RecordedRenderPass &r,
                               std::vector<NmMaliCsfDrawCall> &csf_draws,
                               std::vector<NmMaliCsfBufferBinding> &flat_buf_scratch,
                               NmMaliCsfRenderPass &rp,
                               uint32_t &indexed_cnt,
                               bool &out_msaa_resolve,
                               std::string &err_out) -> bool {
        out_msaa_resolve = false;
        rp = {};
        rp.tiler_heap_ctx_gpu_va = be.tiler_heap_ctx_va();
        rp.tiler_heap_desc_gpu_va = tiler_heap_desc_va;
        rp.first_heap_chunk_gpu_va = be.tiler_first_chunk_va();
        rp.tiler_chunk_size = be.tiler_chunk_size();
        rp.geom_buf_gpu_va = geom_buf_va;
        rp.sample_positions_gpu_va = sample_pos_va;

        uint32_t fb_w = r.pass.default_width;
        uint32_t fb_h = r.pass.default_height;
        uint32_t eff_samples = 1u;
        if (r.pass.colors.empty()) {
            rp.no_color_attachments = true;
        } else {
            bool has_any_color = false;
            for (const auto &ca : r.pass.colors) {
                if (ca.texture) { has_any_color = true; break; }
            }
            if (!has_any_color) {
                err_out = "render: null RT0 texture";
                return false;
            }
            const auto &c0 = r.pass.colors[0];
            if (c0.texture) {
                fb_w = std::max(1u, c0.texture->width() >> c0.level);
                fb_h = std::max(1u, c0.texture->height() >> c0.level);
                eff_samples = c0.texture->sample_count();
                rp.color_gpu_va = c0.texture->mip_gpu_va(c0.level, c0.slice);
                rp.color_row_stride_bytes = c0.texture->mip_row_stride_bytes(c0.level);
                rp.color_format = c0.texture->format();
                rp.color0_tiling = c0.texture->tiling();
                rp.color0_memoryless = c0.texture->is_memoryless();
                rp.clear_color_enable = c0.clear_enable;
                rp.color0_load_existing = c0.load_existing;
                for (int i = 0; i < 4; ++i) rp.clear_rgba[i] = c0.clear_rgba[i];
                rp.color0_discard_store = c0.texture->is_memoryless() || !c0.store_enable;
                if (!r.draws.empty()) rp.color0_blend = r.draws[0].pso->color_blends[0];
                if (c0.resolve_texture && !c0.resolve_texture->is_memoryless()) {
                    rp.color0_resolve_gpu_va = c0.resolve_texture->mip_gpu_va(c0.resolve_level, c0.resolve_slice);
                    rp.color0_resolve_row_stride_bytes = c0.resolve_texture->mip_row_stride_bytes(c0.resolve_level);
                    rp.color0_resolve_tiling = c0.resolve_texture->tiling();
                    rp.color0_resolve_format = c0.resolve_texture->format();
                    out_msaa_resolve = true;
                }
            } else {
                rp.color_format = NM_MALI_CSF_FMT_NONE;
            }

            const uint32_t extra = std::min<uint32_t>(
                static_cast<uint32_t>(r.pass.colors.size() - 1u), NM_MALI_CSF_MAX_RTS - 1u);
            rp.extra_color_count = extra;
            for (uint32_t e = 0; e < extra; ++e) {
                const auto &ce = r.pass.colors[e + 1u];
                if (!ce.texture) {
                    rp.extra_colors[e].format = NM_MALI_CSF_FMT_NONE;
                    continue;
                }
                if (fb_w == 0u) fb_w = std::max(1u, ce.texture->width() >> ce.level);
                if (fb_h == 0u) fb_h = std::max(1u, ce.texture->height() >> ce.level);
                if (eff_samples == 1u) eff_samples = ce.texture->sample_count();
                rp.extra_colors[e].gpu_va = ce.texture->mip_gpu_va(ce.level, ce.slice);
                rp.extra_colors[e].row_stride_bytes = ce.texture->mip_row_stride_bytes(ce.level);
                rp.extra_colors[e].format = ce.texture->format();
                rp.extra_colors[e].tiling = ce.texture->tiling();
                rp.extra_colors[e].memoryless = ce.texture->is_memoryless();
                rp.extra_colors[e].clear_enable = ce.clear_enable;
                rp.extra_colors[e].load_existing = ce.load_existing;
                for (int i = 0; i < 4; ++i) rp.extra_colors[e].clear_rgba[i] = ce.clear_rgba[i];
                rp.extra_colors[e].discard_store = ce.texture->is_memoryless() || !ce.store_enable;
                if (!r.draws.empty()) rp.extra_colors[e].blend = r.draws[0].pso->color_blends[e + 1u];
                if (ce.resolve_texture && !ce.resolve_texture->is_memoryless()) {
                    rp.extra_colors[e].resolve_gpu_va = ce.resolve_texture->mip_gpu_va(ce.resolve_level, ce.resolve_slice);
                    rp.extra_colors[e].resolve_row_stride_bytes = ce.resolve_texture->mip_row_stride_bytes(ce.resolve_level);
                    rp.extra_colors[e].resolve_tiling = ce.resolve_texture->tiling();
                    rp.extra_colors[e].resolve_format = ce.resolve_texture->format();
                    out_msaa_resolve = true;
                }
            }
        }

        if (r.pass.depth.texture && r.pass.depth.texture->has_depth_plane()) {
            rp.zs.enabled = true;
            rp.zs.depth_memoryless = r.pass.depth.texture->is_memoryless();
            rp.zs.depth_gpu_va = r.pass.depth.texture->depth_gpu_va();
            rp.zs.depth_row_stride_bytes = r.pass.depth.texture->depth_row_stride_bytes();
            rp.zs.depth_tiling = r.pass.depth.texture->tiling();
            rp.zs.clear_depth_enable = r.pass.depth.clear_enable;
            rp.zs.load_depth_existing = r.pass.depth.load_existing;
            rp.zs.clear_depth = r.pass.depth.clear_depth;
            rp.zs.store_depth = !rp.zs.depth_memoryless && r.pass.depth.store_enable;
            if (eff_samples == 1u) eff_samples = r.pass.depth.texture->sample_count();
            if (fb_w == 0u) fb_w = std::max(1u, r.pass.depth.texture->width() >> r.pass.depth.level);
            if (fb_h == 0u) fb_h = std::max(1u, r.pass.depth.texture->height() >> r.pass.depth.level);
        }
        if (r.pass.stencil.texture && r.pass.stencil.texture->has_stencil_plane()) {
            rp.zs.enabled = true;
            rp.zs.stencil_memoryless = r.pass.stencil.texture->is_memoryless();
            rp.zs.stencil_gpu_va = r.pass.stencil.texture->stencil_gpu_va();
            rp.zs.stencil_row_stride_bytes = r.pass.stencil.texture->stencil_row_stride_bytes();
            rp.zs.stencil_tiling = r.pass.stencil.texture->tiling();
            rp.zs.clear_stencil_enable = r.pass.stencil.clear_enable;
            rp.zs.load_stencil_existing = r.pass.stencil.load_existing;
            rp.zs.clear_stencil = r.pass.stencil.clear_stencil;
            rp.zs.store_stencil = !rp.zs.stencil_memoryless && r.pass.stencil.store_enable;
            if (fb_w == 0u) fb_w = std::max(1u, r.pass.stencil.texture->width() >> r.pass.stencil.level);
            if (fb_h == 0u) fb_h = std::max(1u, r.pass.stencil.texture->height() >> r.pass.stencil.level);
        }
        if (fb_w == 0u) fb_w = 1u;
        if (fb_h == 0u) fb_h = 1u;
        rp.width = fb_w;
        rp.height = fb_h;
        rp.sample_count = eff_samples;
        rp.flip_viewport_y = r.pass.flip_viewport_y;
        rp.point_coord_y_flip = r.pass.point_coord_y_flip;
        rp.provoking_vertex_last = r.pass.provoking_vertex_last;
        rp.opengl_mode_enabled = r.pass.opengl_mode_enabled;
        rp.enable_hsr_prepass = r.pass.enable_hsr_prepass && rp.zs.enabled && (eff_samples == 1u);
        rp.emit_scoreboard_init = true;

        const size_t n_draws = r.draws.size();
        csf_draws.clear();
        csf_draws.reserve(n_draws);
        flat_buf_scratch.clear();
        /* Pre-compute upper bound for inline-merged buffer bindings so flat_buf_scratch NEVER reallocates */
        size_t need_flat_bufs = 0u;
        for (size_t di = 0; di < n_draws; ++di) {
            const auto &d = r.draws[di];
            if (d.vs_inl_cnt > 0u) need_flat_bufs += size_t(d.vs_buf_cnt) + size_t(d.vs_inl_cnt);
            if (d.fs_inl_cnt > 0u) need_flat_bufs += size_t(d.fs_buf_cnt) + size_t(d.fs_inl_cnt);
        }
        if (need_flat_bufs > 0u) flat_buf_scratch.reserve(need_flat_bufs);
        indexed_cnt = 0u;

        /* Attach bindless tables ONCE per pass (flushes dirty 32B sub-ranges ONCE!) */
        NmMaliCsfResourceBindings pass_bindless_tpl{};
        dev_->attach_bindless_tables(pass_bindless_tpl);

        const uint32_t pass_rt_count = std::min<uint32_t>(
            static_cast<uint32_t>(r.pass.colors.size()), NM_MALI_CSF_MAX_RTS);
        uint32_t carried_dirty = 0u;
        bool has_prev_vs_inl = false, has_prev_fs_inl = false;
        const NmMaliCsfBufferBinding *prev_vs_buf_ptr = nullptr;
        uint32_t prev_vs_buf_cnt = 0u;
        const NmMaliCsfBufferBinding *prev_fs_buf_ptr = nullptr;
        uint32_t prev_fs_buf_cnt = 0u;

        for (size_t di = 0; di < n_draws; ++di) {
            const auto &d = r.draws[di];
            if (d.has_scissor && (d.sc_w == 0u || d.sc_h == 0u)) {
                carried_dirty |= (d.dirty_mask & ~NM_MALI_DIRTY_VALID);
                continue;
            }
            uint32_t eff_vc = d.vertex_count;
            uint32_t eff_ic = d.instance_count;
            uint32_t eff_fv = d.first_vertex;
            uint32_t eff_bi = d.base_instance;
            uint32_t eff_ioff = d.index_offset;
            if (d.is_indirect) {
                const bool indexed = (d.index_type != NM_MALI_CSF_INDEX_NONE);
                const uint64_t need = indexed ? 20u : 16u;
                if (!d.indirect_buf || !d.indirect_buf->contents() ||
                    d.indirect_offset + need > d.indirect_buf->length()) {
                    err_out = "render: invalid indirect draw buffer";
                    return false;
                }
                (void)d.indirect_buf->sync_gpu_to_cpu(d.indirect_offset, need);
                uint32_t args[5] = {0u, 0u, 0u, 0u, 0u};
                std::memcpy(args, d.indirect_buf->contents() + d.indirect_offset, static_cast<size_t>(need));
                dev_->note_indirect_draw();
                if (indexed) {
                    eff_vc = args[0];
                    eff_ic = args[1];
                    eff_ioff = args[2];
                    eff_fv = args[3];
                    eff_bi = args[4];
                } else {
                    eff_vc = args[0];
                    eff_ic = args[1];
                    eff_fv = args[2];
                    eff_bi = args[3];
                }
                if (eff_vc == 0u || eff_ic == 0u) {
                    carried_dirty |= (d.dirty_mask & ~NM_MALI_DIRTY_VALID);
                    continue;
                }
            }

            const uint32_t eff_dirty = d.dirty_mask | carried_dirty;
            carried_dirty = 0u;

            const NmMaliCsfBufferBinding *vs_buf_ptr = nullptr;
            uint32_t vs_buf_cnt = 0u;
            if (d.vs_inl_cnt == 0u) {
                vs_buf_ptr = d.vs_buf_cnt ? (r.vs_buf_pool.data() + d.vs_buf_off) : nullptr;
                vs_buf_cnt = d.vs_buf_cnt;
                has_prev_vs_inl = false;
            } else if (has_prev_vs_inl &&
                       (eff_dirty & (NM_MALI_DIRTY_VS_BUFFERS | NM_MALI_DIRTY_VS_INLINE | NM_MALI_DIRTY_PIPELINE)) == 0u) {
                vs_buf_ptr = prev_vs_buf_ptr;
                vs_buf_cnt = prev_vs_buf_cnt;
            } else {
                const size_t base = flat_buf_scratch.size();
                for (uint32_t k = 0u; k < d.vs_buf_cnt; ++k) {
                    flat_buf_scratch.push_back(r.vs_buf_pool[d.vs_buf_off + k]);
                }
                for (uint32_t k = 0u; k < d.vs_inl_cnt; ++k) {
                    const auto &ib = r.vs_inl_pool[d.vs_inl_off + k];
                    uint64_t p_va = 0u;
                    if (nm_mali_arena_upload(&arena, r.inline_data_pool.data() + ib.data_off, ib.data_len, 64u, &p_va) != NM_MALI_CSF_OK) {
                        err_out = "render: failed to upload inline setVertexBytes";
                        return false;
                    }
                    flat_buf_scratch.push_back({ib.slot, p_va, ib.data_len});
                }
                vs_buf_ptr = flat_buf_scratch.data() + base;
                vs_buf_cnt = static_cast<uint32_t>(flat_buf_scratch.size() - base);
                prev_vs_buf_ptr = vs_buf_ptr;
                prev_vs_buf_cnt = vs_buf_cnt;
                has_prev_vs_inl = true;
            }

            const NmMaliCsfBufferBinding *fs_buf_ptr = nullptr;
            uint32_t fs_buf_cnt = 0u;
            if (d.fs_inl_cnt == 0u) {
                fs_buf_ptr = d.fs_buf_cnt ? (r.fs_buf_pool.data() + d.fs_buf_off) : nullptr;
                fs_buf_cnt = d.fs_buf_cnt;
                has_prev_fs_inl = false;
            } else if (has_prev_fs_inl &&
                       (eff_dirty & (NM_MALI_DIRTY_FS_BUFFERS | NM_MALI_DIRTY_FS_INLINE | NM_MALI_DIRTY_PIPELINE)) == 0u) {
                fs_buf_ptr = prev_fs_buf_ptr;
                fs_buf_cnt = prev_fs_buf_cnt;
            } else {
                const size_t base = flat_buf_scratch.size();
                for (uint32_t k = 0u; k < d.fs_buf_cnt; ++k) {
                    flat_buf_scratch.push_back(r.fs_buf_pool[d.fs_buf_off + k]);
                }
                for (uint32_t k = 0u; k < d.fs_inl_cnt; ++k) {
                    const auto &ib = r.fs_inl_pool[d.fs_inl_off + k];
                    uint64_t p_va = 0u;
                    if (nm_mali_arena_upload(&arena, r.inline_data_pool.data() + ib.data_off, ib.data_len, 64u, &p_va) != NM_MALI_CSF_OK) {
                        err_out = "render: failed to upload inline setFragmentBytes";
                        return false;
                    }
                    flat_buf_scratch.push_back({ib.slot, p_va, ib.data_len});
                }
                fs_buf_ptr = flat_buf_scratch.data() + base;
                fs_buf_cnt = static_cast<uint32_t>(flat_buf_scratch.size() - base);
                prev_fs_buf_ptr = fs_buf_ptr;
                prev_fs_buf_cnt = fs_buf_cnt;
                has_prev_fs_inl = true;
            }

            csf_draws.emplace_back();
            NmMaliCsfDrawCall &dc = csf_draws.back();
            dc = {};
            dc.vs = &d.pso->vs->desc;
            dc.fs = &d.pso->fs->desc;
            dc.vs_bindings.buffers = vs_buf_ptr;
            dc.vs_bindings.buffer_count = vs_buf_cnt;
            dc.vs_bindings.textures = d.vs_tex_cnt ? (r.vs_tex_pool.data() + d.vs_tex_off) : nullptr;
            dc.vs_bindings.texture_count = d.vs_tex_cnt;
            dc.vs_bindings.samplers = d.vs_smp_cnt ? (r.vs_smp_pool.data() + d.vs_smp_off) : nullptr;
            dc.vs_bindings.sampler_count = d.vs_smp_cnt;
            dc.vs_bindings.bindless_tex_table_gpu_va = pass_bindless_tpl.bindless_tex_table_gpu_va;
            dc.vs_bindings.bindless_tex_table_size_bytes = pass_bindless_tpl.bindless_tex_table_size_bytes;
            dc.vs_bindings.bindless_sampler_table_gpu_va = pass_bindless_tpl.bindless_sampler_table_gpu_va;
            dc.vs_bindings.bindless_sampler_table_size_bytes = pass_bindless_tpl.bindless_sampler_table_size_bytes;
            dc.fs_bindings.buffers = fs_buf_ptr;
            dc.fs_bindings.buffer_count = fs_buf_cnt;
            dc.fs_bindings.textures = d.fs_tex_cnt ? (r.fs_tex_pool.data() + d.fs_tex_off) : nullptr;
            dc.fs_bindings.texture_count = d.fs_tex_cnt;
            dc.fs_bindings.samplers = d.fs_smp_cnt ? (r.fs_smp_pool.data() + d.fs_smp_off) : nullptr;
            dc.fs_bindings.sampler_count = d.fs_smp_cnt;
            dc.fs_bindings.bindless_tex_table_gpu_va = pass_bindless_tpl.bindless_tex_table_gpu_va;
            dc.fs_bindings.bindless_tex_table_size_bytes = pass_bindless_tpl.bindless_tex_table_size_bytes;
            dc.fs_bindings.bindless_sampler_table_gpu_va = pass_bindless_tpl.bindless_sampler_table_gpu_va;
            dc.fs_bindings.bindless_sampler_table_size_bytes = pass_bindless_tpl.bindless_sampler_table_size_bytes;
            dc.dirty_mask = eff_dirty;
            dc.baked_pipeline = d.pso->baked.valid ? &d.pso->baked : nullptr;
            dc.baked_ds = (d.dss && d.dss->baked.valid) ? &d.dss->baked : nullptr;
            dc.primitive = d.primitive;
            dc.vertex_count = eff_vc;
            dc.instance_count = eff_ic;
            dc.first_vertex = eff_fv;
            dc.base_instance = eff_bi;
            dc.index_type = d.index_type;
            dc.index_buffer_gpu_va = d.index_buffer_gpu_va;
            dc.index_buffer_size_bytes = d.index_buffer_size_bytes;
            dc.index_offset = eff_ioff;
            if (d.index_type != NM_MALI_CSF_INDEX_NONE) ++indexed_cnt;
            dc.cull_front = d.cull_front;
            dc.cull_back = d.cull_back;
            dc.front_face_cw = d.front_face_cw;
            dc.depth_clamp_enable = d.depth_clamp;
            dc.alpha_to_coverage = d.pso ? d.pso->alpha_to_coverage : false;
            if (d.visibility_mode != NmVisibilityResultMode::Disabled &&
                r.pass.visibility_result_buffer &&
                (d.visibility_offset & 7ULL) == 0ULL &&
                d.visibility_offset + 8ULL <= r.pass.visibility_result_buffer->length()) {
                dc.occlusion_mode = (d.visibility_mode == NmVisibilityResultMode::Counting)
                    ? NM_MALI_CSF_OQ_COUNTER
                    : NM_MALI_CSF_OQ_PREDICATE;
                dc.occlusion_query_va = r.pass.visibility_result_buffer->gpu_va() + d.visibility_offset;
            }
            dc.use_custom_viewport = d.has_viewport;
            dc.vp_origin_x = d.vp_ox; dc.vp_origin_y = d.vp_oy;
            dc.vp_width = d.vp_w; dc.vp_height = d.vp_h;
            dc.vp_znear = d.vp_zn; dc.vp_zfar = d.vp_zf;
            dc.disable_viewport_transform = d.disable_viewport_transform;
            dc.disable_primitive_restart = d.disable_primitive_restart;
            dc.use_custom_scissor = d.has_scissor;
            dc.scissor_x = d.sc_x; dc.scissor_y = d.sc_y; dc.scissor_w = d.sc_w; dc.scissor_h = d.sc_h;
            dc.has_blend_const = d.has_blend_const;
            for (int bi = 0; bi < 4; ++bi) dc.blend_const_rgba[bi] = d.blend_const_rgba[bi];
            if (d.dss || d.depth_bias_enable) {
                dc.has_ds_state = true;
                if (d.dss) dc.ds_state = d.dss->csf;
                if (d.has_stencil_ref) {
                    dc.ds_state.front_ref = d.stencil_ref;
                    dc.ds_state.back_ref = d.stencil_back_ref;
                }
                if (d.depth_bias_enable) {
                    dc.ds_state.depth_bias_enable = true;
                    dc.ds_state.depth_bias_units = d.depth_bias_units;
                    dc.ds_state.depth_bias_slope_scale = d.depth_bias_slope_scale;
                    dc.ds_state.depth_bias_clamp = d.depth_bias_clamp;
                }
            }
            dc.has_custom_blends = true;
            /* Fast path: when PSO baked fixed-function MALI_BLEND matches current pass RT formats & !blend_const,
             * skip redundant per-draw nm_mali_csf_blend_needs_shader() calls! */
            bool baked_blend_ok = (dc.baked_pipeline && dc.baked_pipeline->baked_blend_valid &&
                                   !dc.has_blend_const && pass_rt_count <= d.pso->color_count);
            if (baked_blend_ok) {
                for (uint32_t bi = 0u; bi < pass_rt_count; ++bi) {
                    const uint32_t rt_fmt = r.pass.colors[bi].texture ? r.pass.colors[bi].texture->format() : static_cast<uint32_t>(NM_MALI_CSF_FMT_NONE);
                    if (rt_fmt != d.pso->color_formats[bi]) {
                        baked_blend_ok = false;
                        break;
                    }
                }
            }
            if (baked_blend_ok) {
                for (uint32_t bi = 0u; bi < NM_MALI_CSF_MAX_RTS; ++bi) {
                    dc.color_blends[bi] = d.pso->color_blends[bi];
                    dc.color_blends[bi].blend_shader_gpu_va = 0u;
                }
                dc.blends_match_baked_pipeline = true;
            } else {
                for (uint32_t bi = 0u; bi < NM_MALI_CSF_MAX_RTS; ++bi) {
                    dc.color_blends[bi] = d.pso->color_blends[bi];
                    dc.color_blends[bi].blend_shader_gpu_va = 0u;
                    if (bi < pass_rt_count && r.pass.colors[bi].texture) {
                        const uint32_t rt_fmt = r.pass.colors[bi].texture->format();
                        const float *bconst = dc.has_blend_const ? dc.blend_const_rgba : nullptr;
                        if (nm_mali_csf_blend_needs_shader(rt_fmt, &dc.color_blends[bi], bconst)) {
                            uint64_t bsh_va = 0u;
                            const uint16_t src0_ty = (d.pso->fs && bi < 8u) ? d.pso->fs->fs_blend_src_type[bi] : 0u;
                            const uint16_t src1_ty = d.pso->fs ? d.pso->fs->fs_blend_src1_type : 0u;
                            if (!dev_->get_or_compile_blend_shader(
                                    rt_fmt, bi, eff_samples, src0_ty, src1_ty, dc.color_blends[bi],
                                    bconst, d.pso->fs ? d.pso->fs->desc.code_gpu_va : 0u,
                                    bsh_va, err_out)) {
                                return false;
                            }
                            dc.color_blends[bi].blend_shader_gpu_va = bsh_va;
                        }
                    }
                }
            }
        }

        if (!csf_draws.empty() && !r.pass.colors.empty()) {
            rp.color0_blend = csf_draws[0].color_blends[0];
            for (uint32_t e = 0; e < rp.extra_color_count; ++e) {
                rp.extra_colors[e].blend = csf_draws[0].color_blends[e + 1u];
            }
        }

        rp.draws = csf_draws.empty() ? nullptr : csf_draws.data();
        rp.draw_count = static_cast<uint32_t>(csf_draws.size());
        rp.allow_zero_draws = (rp.draw_count == 0u && pass_has_clear_or_resolve(r.pass));
        rp.tls_gpu_va = tls_gpu_va;

        /* Round-7 + Wave 2.4 v2: Fast-skip C fb_load key query when no attachment loads existing pixels! */
        bool any_load_existing = rp.color0_load_existing ||
                                 rp.zs.load_depth_existing ||
                                 rp.zs.load_stencil_existing;
        for (uint32_t le = 0u; !any_load_existing && le < rp.extra_color_count; ++le) {
            if (rp.extra_colors[le].load_existing) any_load_existing = true;
        }
        NmMaliCsfFbLoadShaderKey ckey{}, zkey{};
        if (any_load_existing && nm_mali_csf_query_fb_load_keys(&hw, &rp, &ckey, &zkey)) {
            if (ckey.size > 0u) {
                if (!dev_->get_or_compile_fb_load_shader(ckey, rp.preload_color_shader, err_out)) {
                    return false;
                }
            }
            if (zkey.size > 0u) {
                if (!dev_->get_or_compile_fb_load_shader(zkey, rp.preload_zs_shader, err_out)) {
                    return false;
                }
            }
        }
        return true;
    };

    auto build_yflip_op = [&](const NmMaliTexture &tex,
                              uint32_t level,
                              uint32_t slice,
                              std::vector<NmMaliCsfBufferBinding> &bufs,
                              NmMaliCsfComputeDispatch &disp,
                              std::shared_ptr<NmMaliComputePipeline> &out_pso_keep,
                              bool &out_skipped,
                              std::string &err_out) -> bool {
        out_skipped = false;
        if (tex.is_memoryless() || tex.is_afbc() || tex.is_compressed() || tex.sample_count() != 1u) {
            out_skipped = true;
            return true;
        }
        uint64_t va = 0u;
        uint32_t row_stride_B = 0u, bpp = 0u, mip_w = 0u, mip_h = 0u;
        if (!resolve_tex_plane(tex, NmBlitAspect::Color, level, slice, va, row_stride_B, bpp, mip_w, mip_h)) {
            out_skipped = true;
            return true;
        }
        if (mip_h <= 1u || mip_w == 0u) {
            out_skipped = true;
            return true;
        }
        const uint64_t row_bytes_u64 = uint64_t(mip_w) * uint64_t(bpp);
        if (row_bytes_u64 == 0u || row_bytes_u64 > row_stride_B) {
            out_skipped = true;
            return true;
        }
        const uint32_t row_bytes = static_cast<uint32_t>(row_bytes_u64);
        const bool use_u32 = ((va & 3ULL) == 0ULL) && ((row_stride_B & 3u) == 0u) && ((row_bytes & 3u) == 0u);
        const uint32_t elem_bytes = use_u32 ? 4u : 1u;
        auto pso = use_u32 ? dev_->get_yflip_inplace_u32_pso(err_out)
                           : dev_->get_yflip_inplace_u8_pso(err_out);
        if (!pso || !pso->cs) {
            if (err_out.empty()) err_out = "yflip: failed to compile in-place Y-flip compute pipeline";
            return false;
        }
        out_pso_keep = pso;
        const uint32_t width_elems = row_bytes / elem_bytes;
        const uint32_t stride_elems = row_stride_B / elem_bytes;
        const uint32_t half_h = mip_h / 2u;
        if (width_elems == 0u || half_h == 0u) {
            out_skipped = true;
            return true;
        }
        blit_kernels::NmBlitYFlipParams prm{width_elems, mip_h, stride_elems, half_h};
        uint64_t prm_va = 0u;
        if (nm_mali_arena_upload(&arena, &prm, sizeof(prm), 64u, &prm_va) != NM_MALI_CSF_OK) {
            err_out = "yflip: failed to upload params into arena";
            return false;
        }
        bufs.clear();
        bufs.push_back({0u, va, uint64_t(row_stride_B) * uint64_t(mip_h)});
        bufs.push_back({1u, prm_va, sizeof(prm)});
        disp = {};
        disp.shader = &pso->cs->desc;
        disp.bindings.buffers = bufs.data();
        disp.bindings.buffer_count = static_cast<uint32_t>(bufs.size());
        dev_->attach_bindless_tables(disp.bindings);
        disp.grid_x = (width_elems + 7u) / 8u;
        disp.grid_y = (half_h + 7u) / 8u;
        disp.grid_z = 1u;
        disp.emit_scoreboard_init = true;
        disp.tls_gpu_va = pso->cs->desc.tls_size_bytes ? tls_gpu_va : 0u;
        return true;
    };

    auto build_rot_op = [&](const NmMaliTexture &tex,
                            bool to_phys,
                            std::vector<NmMaliCsfBufferBinding> &bufs,
                            NmMaliCsfComputeDispatch &disp,
                            std::shared_ptr<NmMaliComputePipeline> &out_pso_keep,
                            bool &out_skipped,
                            std::string &err_out) -> bool {
        out_skipped = false;
        if (!tex.has_gpu_rot_backing()) {
            out_skipped = true;
            return true;
        }
        const auto &st = *tex.rotated_phys_state();
        const uint32_t bpp = primary_plane_bpp(tex.base_format());
        if (bpp != 4u || (tex.row_stride_bytes() & 3u) != 0u || (st.phys_bpr & 3u) != 0u) {
            out_skipped = true;
            return true;
        }
        const uint64_t shadow_va = tex.primary_gpu_va();
        const uint64_t phys_va = st.phys_bo->bo.gpu_va + st.phys_plane_offset;
        if (shadow_va == 0u || phys_va == 0u || (shadow_va & 3ULL) != 0ULL || (phys_va & 3ULL) != 0ULL) {
            out_skipped = true;
            return true;
        }
        const uint64_t shadow_avail = (tex.allocated_bytes() > tex.primary_byte_offset())
                                          ? (tex.allocated_bytes() - tex.primary_byte_offset())
                                          : 0u;
        const uint64_t phys_avail = st.phys_avail_bytes;
        const uint64_t src_bytes = to_phys ? shadow_avail : phys_avail;
        const uint64_t dst_bytes = to_phys ? phys_avail : shadow_avail;
        const uint32_t src_max_elems = static_cast<uint32_t>(std::min<uint64_t>(src_bytes / 4u, UINT32_MAX));

        blit_kernels::NmBlitRot2DParams prm{};
        if (!blit_kernels::nm_mali_make_rot_2d_params(
                tex.rotation(), to_phys,
                tex.width(), tex.height(), tex.row_stride_bytes() / 4u,
                st.phys_w, st.phys_h, st.phys_bpr / 4u,
                src_max_elems, prm)) {
            err_out = "rot2d: invalid rotated IOSurface dimensions";
            return false;
        }
        const uint64_t dst_need_bytes =
            (prm.dst_h > 1u ? uint64_t(prm.dst_stride) * 4u * (prm.dst_h - 1u) : 0u) + uint64_t(prm.dst_w) * 4u;
        if (dst_need_bytes > dst_bytes) {
            err_out = "rot2d: destination buffer smaller than rotated extent";
            return false;
        }
        auto pso = dev_->get_rot_2d_u32_pso(err_out);
        if (!pso || !pso->cs) {
            if (err_out.empty()) err_out = "rot2d: failed to compile 2D rotate compute pipeline";
            return false;
        }
        out_pso_keep = pso;
        uint64_t prm_va = 0u;
        if (nm_mali_arena_upload(&arena, &prm, sizeof(prm), 64u, &prm_va) != NM_MALI_CSF_OK) {
            err_out = "rot2d: failed to upload params into arena";
            return false;
        }
        bufs.clear();
        bufs.push_back(NmMaliCsfBufferBinding{0u, to_phys ? shadow_va : phys_va, src_bytes});
        bufs.push_back(NmMaliCsfBufferBinding{1u, to_phys ? phys_va : shadow_va, dst_bytes});
        bufs.push_back(NmMaliCsfBufferBinding{2u, prm_va, sizeof(prm)});
        disp = {};
        disp.shader = &pso->cs->desc;
        disp.bindings.buffers = bufs.data();
        disp.bindings.buffer_count = static_cast<uint32_t>(bufs.size());
        dev_->attach_bindless_tables(disp.bindings);
        disp.grid_x = (prm.dst_w + 7u) / 8u;
        disp.grid_y = (prm.dst_h + 7u) / 8u;
        disp.grid_z = 1u;
        disp.emit_scoreboard_init = true;
        disp.tls_gpu_va = pso->cs->desc.tls_size_bytes ? tls_gpu_va : 0u;
        return true;
    };

    auto op_has_indirect = [](const RecordedOp &op) -> bool {
        if (op.kind == RecordedOp::Kind::Compute) return op.compute.is_indirect;
        if (op.kind == RecordedOp::Kind::RenderPass) {
            for (const auto &d : op.render_pass.draws) {
                if (d.is_indirect) return true;
            }
        }
        return false;
    };

    std::string run_err;
    for (size_t idx = 0u; idx < ops_.size();) {
        if (ops_[idx].kind == RecordedOp::Kind::EventOp) {
            auto &eop = ops_[idx].event_op;
            if (eop.is_signal) {
                eop.ev->set_signaled_value(eop.value);
            } else {
                if (auto *sev = dynamic_cast<NmMaliSharedEvent *>(eop.ev.get())) {
                    if (!sev->wait_until_signaled(eop.value, 5000u)) {
                        finish_with_status(NmCommandBufferStatus::Error, "commandBuffer: shared event wait timed out");
                        return;
                    }
                }
            }
            ++idx;
            continue;
        }

        /* Collect maximal contiguous GPU segment [seg_begin, seg_end) between EventOps.
         * Split before an indirect op if prior ops exist in the segment so GPU-generated
         * indirect arguments finish writing before worker unpacks them. */
        const size_t seg_begin = idx;
        ++idx;
        while (idx < ops_.size() && ops_[idx].kind != RecordedOp::Kind::EventOp) {
            if (op_has_indirect(ops_[idx])) break;
            ++idx;
        }
        const size_t seg_end = idx;

        if (use_batch_chain) {
            /* Phase 5 P5-1/P5-4 + Wave 2.4 v2: Emit ALL contiguous Compute + RenderPass ops into ONE
             * unified subqueue-0 CSF v13 stream reusing persistent WorkerBatchScratch (0 heap churn!). */
            nm_mali_arena_reset(&arena);

            NmSmallHandleSet<uint64_t, 32u> dirty_aliases;
            std::unique_ptr<NmMaliQueueState::WorkerBatchScratch> local_scratch;
            if (!q_locked) local_scratch = std::make_unique<NmMaliQueueState::WorkerBatchScratch>();
            auto &ws = q_locked ? q_locked->batch_scratch : *local_scratch;
            ws.reset_for_segment();
            struct WsScopeGuard {
                NmMaliQueueState::WorkerBatchScratch &s;
                ~WsScopeGuard() { s.release_refs_after_cb(); }
            } ws_guard{ws};
            auto &cs_disps = ws.cs_disps;
            auto &yflip_pso_refs = ws.yflip_pso_refs;
            auto &rp_descs = ws.rp_descs;
            auto &batch_ops = ws.batch_ops;
            auto &op_notes = ws.op_notes;
            if (batch_ops.capacity() < (seg_end - seg_begin)) {
                batch_ops.reserve(seg_end - seg_begin);
                op_notes.reserve(seg_end - seg_begin);
            }

            auto append_batch_rot = [&](const NmMaliTexture &tex, bool to_phys) -> bool {
                if (ws.cs_bufs_used >= ws.cs_bufs_pool.size()) ws.cs_bufs_pool.emplace_back();
                auto &rot_buf_slot = ws.cs_bufs_pool[ws.cs_bufs_used++];
                rot_buf_slot.clear();
                cs_disps.emplace_back();
                std::shared_ptr<NmMaliComputePipeline> pso_keep;
                bool skipped = false;
                if (!build_rot_op(tex, to_phys, rot_buf_slot, cs_disps.back(),
                                  pso_keep, skipped, run_err)) {
                    --ws.cs_bufs_used;
                    cs_disps.pop_back();
                    return false;
                }
                if (skipped) {
                    --ws.cs_bufs_used;
                    cs_disps.pop_back();
                    return true;
                }
                yflip_pso_refs.push_back(std::move(pso_keep));
                NmMaliCsfBatchOp rbop{};
                rbop.kind = NM_MALI_CSF_BATCH_COMPUTE;
                rbop.u.compute = &cs_disps.back();
                rbop.skip_pre_flush = false;
                batch_ops.push_back(rbop);
                op_notes.push_back({true, true, false, false, 0u, 0u, false, false});
                dev_->note_rotated_gpu_blit();
                return true;
            };

            for (size_t s = seg_begin; s < seg_end; ++s) {
                auto &op = ops_[s];
                if (op.kind == RecordedOp::Kind::Compute) {
                    auto &c = op.compute;
                    for (auto &t : c.shadow_reads) {
                        if (!t) continue;
                        if (t->has_gpu_rot_backing()) {
                            bool dirty = false;
                            if (t->needs_gpu_rot_in(dirty)) {
                                const bool first_reg = !t->is_scanout() && dev_->register_iosurface_alias_once(t->host_alias_va());
                                if (dirty || first_reg) push_unique_alias(dirty_aliases, t->host_alias_va());
                                if (!append_batch_rot(*t, /*to_phys=*/false)) {
                                    finish_with_status(NmCommandBufferStatus::Error, run_err);
                                    return;
                                }
                                t->mark_gpu_rot_synced_in();
                            }
                        } else {
                            t->sync_shadow_in();
                        }
                    }
                    for (auto &t : c.iosurface_reads) {
                        if (t && !t->has_gpu_rot_backing()) {
                            const bool dirty = t->sync_iosurface_if_dirty();
                            const bool first_reg = !t->is_scanout() && dev_->register_iosurface_alias_once(t->host_alias_va());
                            if (dirty || first_reg) {
                                push_unique_alias(dirty_aliases, t->host_alias_va());
                            }
                        }
                    }
                    for (auto &t : c.iosurface_writes) {
                        if (t && !t->is_scanout() && dev_->register_iosurface_alias_once(t->host_alias_va())) {
                            push_unique_alias(dirty_aliases, t->host_alias_va());
                        }
                    }

                    if (ws.cs_bufs_used >= ws.cs_bufs_pool.size()) ws.cs_bufs_pool.emplace_back();
                    auto &cs_buf_slot = ws.cs_bufs_pool[ws.cs_bufs_used++];
                    cs_buf_slot.clear();
                    cs_disps.emplace_back();
                    bool skipped = false;
                    if (!build_compute_op(c, cs_buf_slot, cs_disps.back(), skipped, run_err)) {
                        ws.release_refs_after_cb();
                        finish_with_status(NmCommandBufferStatus::Error, run_err);
                        return;
                    }
                    if (skipped) {
                        --ws.cs_bufs_used;
                        cs_disps.pop_back();
                        continue;
                    }
                    NmMaliCsfBatchOp bop{};
                    bop.kind = NM_MALI_CSF_BATCH_COMPUTE;
                    bop.u.compute = &cs_disps.back();
                    bop.skip_pre_flush = c.skip_pre_flush;
                    batch_ops.push_back(bop);
                    op_notes.push_back({true, c.is_blit, c.is_ds_single_plane_blit, false, 0u, 0u, false, false});
                    for (auto &t : c.shadow_writes) {
                        if (t && t->has_gpu_rot_backing()) {
                            if (!append_batch_rot(*t, /*to_phys=*/true)) {
                                finish_with_status(NmCommandBufferStatus::Error, run_err);
                                return;
                            }
                        }
                    }
                } else {
                    auto &r = op.render_pass;
                    const bool has_clear = pass_has_clear_or_resolve(r.pass);
                    if (r.draws.empty() && !has_clear) continue;

                    for (auto &t : r.shadow_reads) {
                        if (!t) continue;
                        if (t->has_gpu_rot_backing()) {
                            bool dirty = false;
                            if (t->needs_gpu_rot_in(dirty)) {
                                const bool first_reg = !t->is_scanout() && dev_->register_iosurface_alias_once(t->host_alias_va());
                                if (dirty || first_reg) push_unique_alias(dirty_aliases, t->host_alias_va());
                                if (!append_batch_rot(*t, /*to_phys=*/false)) {
                                    finish_with_status(NmCommandBufferStatus::Error, run_err);
                                    return;
                                }
                                t->mark_gpu_rot_synced_in();
                            }
                        } else {
                            t->sync_shadow_in();
                        }
                    }
                    for (auto &t : r.iosurface_reads) {
                        if (t && !t->has_gpu_rot_backing()) {
                            const bool dirty = t->sync_iosurface_if_dirty();
                            const bool first_reg = !t->is_scanout() && dev_->register_iosurface_alias_once(t->host_alias_va());
                            if (dirty || first_reg) {
                                push_unique_alias(dirty_aliases, t->host_alias_va());
                            }
                        }
                    }
                    for (auto &ca : r.pass.colors) {
                        if (ca.load_existing && ca.texture) {
                            if (ca.texture->has_gpu_rot_backing()) {
                                bool dirty = false;
                                if (ca.texture->needs_gpu_rot_in(dirty)) {
                                    const bool first_reg = !ca.texture->is_scanout() &&
                                                           dev_->register_iosurface_alias_once(ca.texture->host_alias_va());
                                    if (dirty || first_reg) {
                                        push_unique_alias(dirty_aliases, ca.texture->host_alias_va());
                                    }
                                    if (!append_batch_rot(*ca.texture, /*to_phys=*/false)) {
                                        finish_with_status(NmCommandBufferStatus::Error, run_err);
                                        return;
                                    }
                                    ca.texture->mark_gpu_rot_synced_in();
                                }
                            } else {
                                if (ca.texture->is_shadow_alias()) {
                                    ca.texture->sync_shadow_in();
                                }
                                if (ca.texture->is_iosurface()) {
                                    const bool dirty = ca.texture->sync_iosurface_if_dirty();
                                    const bool first_reg = !ca.texture->is_scanout() &&
                                                           dev_->register_iosurface_alias_once(ca.texture->host_alias_va());
                                    if (dirty || first_reg) {
                                        push_unique_alias(dirty_aliases, ca.texture->host_alias_va());
                                    }
                                }
                            }
                        }
                    }
                    for (auto &t : r.iosurface_writes) {
                        if (t && !t->is_scanout() && dev_->register_iosurface_alias_once(t->host_alias_va())) {
                            push_unique_alias(dirty_aliases, t->host_alias_va());
                        }
                    }
                    if (r.pass.visibility_result_buffer) {
                        const auto &oq_buf = r.pass.visibility_result_buffer;
                        (void)oq_buf->sync_cpu_to_gpu(0u, oq_buf->allocation().size_bytes);
                    }

                    if (ws.rp_used >= ws.rp_draws_pool.size()) {
                        ws.rp_draws_pool.emplace_back();
                        ws.rp_flat_bufs_pool.emplace_back();
                    }
                    auto &rp_draws_slot = ws.rp_draws_pool[ws.rp_used];
                    auto &rp_flat_slot = ws.rp_flat_bufs_pool[ws.rp_used];
                    ++ws.rp_used;
                    rp_descs.emplace_back();
                    uint32_t indexed_cnt = 0u;
                    bool msaa_res = false;
                    if (!build_render_op(r, rp_draws_slot, rp_flat_slot,
                                         rp_descs.back(), indexed_cnt, msaa_res, run_err)) {
                        ws.release_refs_after_cb();
                        finish_with_status(NmCommandBufferStatus::Error, run_err);
                        return;
                    }
                    if (rp_descs.back().draw_count == 0u && !rp_descs.back().allow_zero_draws) {
                        --ws.rp_used;
                        rp_descs.pop_back();
                        continue;
                    }
                    auto append_batch_yflip = [&](const NmMaliTexture &tex, uint32_t level, uint32_t slice) -> bool {
                        if (ws.cs_bufs_used >= ws.cs_bufs_pool.size()) ws.cs_bufs_pool.emplace_back();
                        auto &yf_buf_slot = ws.cs_bufs_pool[ws.cs_bufs_used++];
                        yf_buf_slot.clear();
                        cs_disps.emplace_back();
                        std::shared_ptr<NmMaliComputePipeline> pso_keep;
                        bool skipped = false;
                        if (!build_yflip_op(tex, level, slice, yf_buf_slot, cs_disps.back(),
                                            pso_keep, skipped, run_err)) {
                            --ws.cs_bufs_used;
                            cs_disps.pop_back();
                            return false;
                        }
                        if (skipped) {
                            --ws.cs_bufs_used;
                            cs_disps.pop_back();
                            return true;
                        }
                        yflip_pso_refs.push_back(std::move(pso_keep));
                        NmMaliCsfBatchOp fbop{};
                        fbop.kind = NM_MALI_CSF_BATCH_COMPUTE;
                        fbop.u.compute = &cs_disps.back();
                        fbop.skip_pre_flush = false;
                        batch_ops.push_back(fbop);
                        op_notes.push_back({true, true, false, false, 0u, 0u, false, false});
                        return true;
                    };
                    /* Wave-3 G-B pre-pass Y-flip: linear single-sampled color attachment with yInvert && LoadActionLoad */
                    for (const auto &ca : r.pass.colors) {
                        if (ca.y_invert && ca.load_existing && ca.texture &&
                            !ca.texture->is_memoryless() && !ca.texture->is_afbc() &&
                            !ca.texture->is_compressed() && ca.texture->sample_count() == 1u) {
                            if (!append_batch_yflip(*ca.texture, ca.level, ca.slice)) {
                                finish_with_status(NmCommandBufferStatus::Error, run_err);
                                return;
                            }
                        }
                    }
                    NmMaliCsfBatchOp bop{};
                    bop.kind = NM_MALI_CSF_BATCH_RENDER_PASS;
                    bop.u.render_pass = &rp_descs.back();
                    bop.skip_pre_flush = false;
                    batch_ops.push_back(bop);
                    op_notes.push_back({false, false, false, rp_descs.back().no_color_attachments,
                                        rp_descs.back().draw_count, indexed_cnt, rp_descs.back().enable_hsr_prepass, msaa_res});
                    /* Wave-3 G-B post-pass Y-flip: flip stored single-sampled color texture and/or resolve target */
                    for (const auto &ca : r.pass.colors) {
                        if (ca.y_invert && ca.store_enable && ca.texture &&
                            !ca.texture->is_memoryless() && !ca.texture->is_afbc() &&
                            !ca.texture->is_compressed() && ca.texture->sample_count() == 1u) {
                            if (!append_batch_yflip(*ca.texture, ca.level, ca.slice)) {
                                finish_with_status(NmCommandBufferStatus::Error, run_err);
                                return;
                            }
                        }
                        if ((ca.y_invert || ca.resolve_y_invert) && ca.resolve_texture &&
                            ca.resolve_texture != ca.texture &&
                            !ca.resolve_texture->is_memoryless() && !ca.resolve_texture->is_afbc() &&
                            !ca.resolve_texture->is_compressed() && ca.resolve_texture->sample_count() == 1u) {
                            if (!append_batch_yflip(*ca.resolve_texture, ca.resolve_level, ca.resolve_slice)) {
                                finish_with_status(NmCommandBufferStatus::Error, run_err);
                                return;
                            }
                        }
                    }
                    /* Wave 2.9q post-pass GPU rotate blit: shadow_bo (2136x3200) -> physical IOSurface (3200x2136) */
                    NmSmallHandleSet<const void *, 8u> rotated_out;
                    for (const auto &ca : r.pass.colors) {
                        if (ca.store_enable && ca.texture && ca.texture->has_gpu_rot_backing() &&
                            rotated_out.insert(ca.texture.get())) {
                            if (!append_batch_rot(*ca.texture, /*to_phys=*/true)) {
                                finish_with_status(NmCommandBufferStatus::Error, run_err);
                                return;
                            }
                        }
                        if (ca.resolve_texture && ca.resolve_texture->has_gpu_rot_backing() &&
                            rotated_out.insert(ca.resolve_texture.get())) {
                            if (!append_batch_rot(*ca.resolve_texture, /*to_phys=*/true)) {
                                finish_with_status(NmCommandBufferStatus::Error, run_err);
                                return;
                            }
                        }
                    }
                    for (const auto &t : r.shadow_writes) {
                        if (t && t->has_gpu_rot_backing() && rotated_out.insert(t.get())) {
                            if (!append_batch_rot(*t, /*to_phys=*/true)) {
                                finish_with_status(NmCommandBufferStatus::Error, run_err);
                                return;
                            }
                        }
                    }
                }
            }

            if (batch_ops.empty()) continue;

            if (!dirty_aliases.empty()) {
                const uint64_t ts0 = now_us_steady();
                (void)be.sync_dirty_aliases(dirty_aliases.data(), static_cast<uint32_t>(dirty_aliases.size()));
                cb_backend_sub_us += (now_us_steady() - ts0);
            }

            NmMaliCsfBatchParams bp{};
            bp.ops = batch_ops.data();
            bp.op_count = static_cast<uint32_t>(batch_ops.size());
            bp.tiler_heap_ctx_gpu_va = be.tiler_heap_ctx_va();
            bp.emit_scoreboard_init = true;

            NmMaliCsfBatchOut bout{};
            int32_t rc = nm_mali_csf_emit_batch_cs(&arena, &hw, &bp, &bout);
            if (rc != NM_MALI_CSF_OK) {
                const char *why = nm_mali_csf_last_error();
                std::string msg = "batch: emit_batch_cs rc=" + std::to_string(rc);
                if (why && why[0] != '\0') { msg += " ("; msg += why; msg += ")"; }
                finish_with_status(NmCommandBufferStatus::Error, msg);
                return;
            }
            flush_arena_to_gpu();
            {
                const uint64_t ts0 = now_us_steady();
                const bool sub_ok = be.submit_batch(arena, bout, run_err);
                cb_backend_sub_us += (now_us_steady() - ts0);
                if (!sub_ok) {
                    finish_with_status(NmCommandBufferStatus::Error, "batch_sub: " + run_err);
                    return;
                }
            }

            NmSmallHandleSet<uint64_t, 32u> written_aliases;
            for (size_t s = seg_begin; s < seg_end; ++s) {
                auto &op = ops_[s];
                if (op.kind == RecordedOp::Kind::Compute) {
                    for (auto &t : op.compute.shadow_writes) {
                        if (t && !t->has_gpu_rot_backing()) t->sync_shadow_out();
                    }
                    for (auto &t : op.compute.iosurface_writes) {
                        if (t) {
                            if (t->has_gpu_rot_backing()) t->mark_gpu_rot_written();
                            else t->mark_gpu_wrote_iosurface();
                            push_unique_alias(written_aliases, t->host_alias_va());
                        }
                    }
                } else {
                    for (auto &t : op.render_pass.shadow_writes) {
                        if (t && !t->has_gpu_rot_backing()) t->sync_shadow_out();
                    }
                    for (auto &t : op.render_pass.iosurface_writes) {
                        if (t) {
                            if (t->has_gpu_rot_backing()) t->mark_gpu_rot_written();
                            else t->mark_gpu_wrote_iosurface();
                            push_unique_alias(written_aliases, t->host_alias_va());
                        }
                    }
                    if (op.render_pass.pass.visibility_result_buffer) {
                        const auto &oq_buf = op.render_pass.pass.visibility_result_buffer;
                        (void)oq_buf->sync_gpu_to_cpu(0u, oq_buf->allocation().size_bytes);
                    }
                }
            }
            if (!written_aliases.empty()) {
                const uint64_t ts0 = now_us_steady();
                (void)be.sync_written_aliases(written_aliases.data(), static_cast<uint32_t>(written_aliases.size()));
                cb_backend_sub_us += (now_us_steady() - ts0);
            }

            uint32_t hsr_left = bout.hsr_pass_count;
            for (const auto &n : op_notes) {
                if (n.is_compute) {
                    dev_->note_submit_compute(n.is_blit, n.is_ds_blit);
                } else {
                    bool hsr_act = (n.hsr_req && hsr_left > 0u);
                    if (hsr_act) --hsr_left;
                    dev_->note_submit_render(n.no_att, n.draws, n.indexed, hsr_act);
                    if (n.msaa_resolve) dev_->note_msaa_resolve_pass();
                }
            }
            dev_->note_hw_batch(static_cast<uint32_t>(batch_ops.size()), bout.intra_flush_count, bout.dedup_desc_hits,
                                bout.srt_dedup_hits, bout.fau_dedup_hits, bout.baked_desc_hits,
                                bout.partial_bbox_pass_count, bout.partial_bbox_tiles_saved);
            ws.release_refs_after_cb();
            continue;
        }

        /* Legacy unchained fallback (only when NM_MALI_DISABLE_CB_CHAIN=1 for A/B diagnostics) */
        for (size_t s = seg_begin; s < seg_end; ++s) {
            auto &op = ops_[s];
            nm_mali_arena_reset(&arena);
            auto submit_legacy_rot = [&](const NmMaliTexture &tex, bool to_phys) -> bool {
                nm_mali_arena_reset(&arena);
                std::vector<NmMaliCsfBufferBinding> rbufs;
                NmMaliCsfComputeDispatch rdisp{};
                std::shared_ptr<NmMaliComputePipeline> pso_keep;
                bool skipped = false;
                if (!build_rot_op(tex, to_phys, rbufs, rdisp, pso_keep, skipped, run_err)) return false;
                if (skipped) return true;
                NmMaliCsfStreamOut rout{};
                int32_t rrc = nm_mali_csf_emit_compute_cs(&arena, &hw, &rdisp, &rout);
                if (rrc != NM_MALI_CSF_OK) {
                    run_err = "rot2d: emit_compute_cs rc=" + std::to_string(rrc);
                    return false;
                }
                flush_arena_to_gpu();
                if (!be.submit_compute(arena, rout, run_err)) return false;
                dev_->note_rotated_gpu_blit();
                return true;
            };

            if (op.kind == RecordedOp::Kind::Compute) {
                auto &c = op.compute;
                NmSmallHandleSet<uint64_t, 32u> dirty_aliases;
                std::vector<std::shared_ptr<NmMaliTexture>> legacy_rot_in;
                for (auto &t : c.shadow_reads) {
                    if (!t) continue;
                    if (t->has_gpu_rot_backing()) {
                        bool dirty = false;
                        if (t->needs_gpu_rot_in(dirty)) {
                            if (dirty) push_unique_alias(dirty_aliases, t->host_alias_va());
                            legacy_rot_in.push_back(t);
                        }
                    } else {
                        t->sync_shadow_in();
                    }
                }
                for (auto &t : c.iosurface_reads) {
                    if (t && !t->has_gpu_rot_backing() && t->sync_iosurface_if_dirty()) {
                        push_unique_alias(dirty_aliases, t->host_alias_va());
                    }
                }
                if (!dirty_aliases.empty()) {
                    (void)be.sync_dirty_aliases(dirty_aliases.data(), static_cast<uint32_t>(dirty_aliases.size()));
                }
                for (auto &t : legacy_rot_in) {
                    if (!submit_legacy_rot(*t, /*to_phys=*/false)) {
                        finish_with_status(NmCommandBufferStatus::Error, run_err);
                        return;
                    }
                    t->mark_gpu_rot_synced_in();
                }

                std::vector<NmMaliCsfBufferBinding> bufs;
                NmMaliCsfComputeDispatch disp{};
                bool skipped = false;
                if (!build_compute_op(c, bufs, disp, skipped, run_err)) {
                    finish_with_status(NmCommandBufferStatus::Error, run_err);
                    return;
                }
                if (skipped) continue;
                NmMaliCsfStreamOut cs_out{};
                int32_t rc = nm_mali_csf_emit_compute_cs(&arena, &hw, &disp, &cs_out);
                if (rc != NM_MALI_CSF_OK) {
                    finish_with_status(NmCommandBufferStatus::Error,
                                       "compute: nm_mali_csf_emit_compute_cs failed rc=" + std::to_string(rc));
                    return;
                }
                flush_arena_to_gpu();
                if (!be.submit_compute(arena, cs_out, run_err)) {
                    finish_with_status(NmCommandBufferStatus::Error, run_err);
                    return;
                }
                for (auto &t : c.shadow_writes) {
                    if (!t) continue;
                    if (t->has_gpu_rot_backing()) {
                        if (!submit_legacy_rot(*t, /*to_phys=*/true)) {
                            finish_with_status(NmCommandBufferStatus::Error, run_err);
                            return;
                        }
                    } else {
                        t->sync_shadow_out();
                    }
                }
                NmSmallHandleSet<uint64_t, 32u> written_aliases;
                for (auto &t : c.iosurface_writes) {
                    if (t) {
                        if (t->has_gpu_rot_backing()) t->mark_gpu_rot_written();
                        else t->mark_gpu_wrote_iosurface();
                        push_unique_alias(written_aliases, t->host_alias_va());
                    }
                }
                if (!written_aliases.empty()) {
                    (void)be.sync_written_aliases(written_aliases.data(), static_cast<uint32_t>(written_aliases.size()));
                }
                dev_->note_submit_compute(c.is_blit, c.is_ds_single_plane_blit);
            } else {
                auto &r = op.render_pass;
                const bool has_clear = pass_has_clear_or_resolve(r.pass);
                bool has_live_draw = false;
                for (const auto &d : r.draws) {
                    if (!(d.has_scissor && (d.sc_w == 0u || d.sc_h == 0u))) {
                        has_live_draw = true;
                        break;
                    }
                }
                if (!has_live_draw && !has_clear) continue;

                NmSmallHandleSet<uint64_t, 32u> dirty_aliases;
                std::vector<std::shared_ptr<NmMaliTexture>> legacy_rot_in;
                for (auto &t : r.shadow_reads) {
                    if (!t) continue;
                    if (t->has_gpu_rot_backing()) {
                        bool dirty = false;
                        if (t->needs_gpu_rot_in(dirty)) {
                            if (dirty) push_unique_alias(dirty_aliases, t->host_alias_va());
                            legacy_rot_in.push_back(t);
                        }
                    } else {
                        t->sync_shadow_in();
                    }
                }
                for (auto &t : r.iosurface_reads) {
                    if (t && !t->has_gpu_rot_backing() && t->sync_iosurface_if_dirty()) {
                        push_unique_alias(dirty_aliases, t->host_alias_va());
                    }
                }
                for (auto &ca : r.pass.colors) {
                    if (ca.load_existing && ca.texture) {
                        if (ca.texture->has_gpu_rot_backing()) {
                            bool dirty = false;
                            if (ca.texture->needs_gpu_rot_in(dirty)) {
                                if (dirty) push_unique_alias(dirty_aliases, ca.texture->host_alias_va());
                                legacy_rot_in.push_back(ca.texture);
                            }
                        } else {
                            if (ca.texture->is_shadow_alias()) {
                                ca.texture->sync_shadow_in();
                            }
                            if (ca.texture->is_iosurface() && ca.texture->sync_iosurface_if_dirty()) {
                                push_unique_alias(dirty_aliases, ca.texture->host_alias_va());
                            }
                        }
                    }
                }
                if (!dirty_aliases.empty()) {
                    (void)be.sync_dirty_aliases(dirty_aliases.data(), static_cast<uint32_t>(dirty_aliases.size()));
                }
                for (auto &t : legacy_rot_in) {
                    if (!submit_legacy_rot(*t, /*to_phys=*/false)) {
                        finish_with_status(NmCommandBufferStatus::Error, run_err);
                        return;
                    }
                    t->mark_gpu_rot_synced_in();
                }
                if (r.pass.visibility_result_buffer) {
                    const auto &oq_buf = r.pass.visibility_result_buffer;
                    (void)oq_buf->sync_cpu_to_gpu(0u, oq_buf->allocation().size_bytes);
                }

                auto submit_legacy_yflip = [&](const NmMaliTexture &tex, uint32_t level, uint32_t slice) -> bool {
                    nm_mali_arena_reset(&arena);
                    std::vector<NmMaliCsfBufferBinding> yf_bufs;
                    NmMaliCsfComputeDispatch yf_disp{};
                    std::shared_ptr<NmMaliComputePipeline> pso_keep;
                    bool skipped = false;
                    if (!build_yflip_op(tex, level, slice, yf_bufs, yf_disp, pso_keep, skipped, run_err)) {
                        return false;
                    }
                    if (skipped) return true;
                    NmMaliCsfStreamOut yf_out{};
                    int32_t yf_rc = nm_mali_csf_emit_compute_cs(&arena, &hw, &yf_disp, &yf_out);
                    if (yf_rc != NM_MALI_CSF_OK) {
                        run_err = "yflip: nm_mali_csf_emit_compute_cs failed rc=" + std::to_string(yf_rc);
                        return false;
                    }
                    flush_arena_to_gpu();
                    if (!be.submit_compute(arena, yf_out, run_err)) {
                        return false;
                    }
                    dev_->note_submit_compute(true, false);
                    return true;
                };
                for (const auto &ca : r.pass.colors) {
                    if (ca.y_invert && ca.load_existing && ca.texture &&
                        !ca.texture->is_memoryless() && !ca.texture->is_afbc() &&
                        !ca.texture->is_compressed() && ca.texture->sample_count() == 1u) {
                        if (!submit_legacy_yflip(*ca.texture, ca.level, ca.slice)) {
                            finish_with_status(NmCommandBufferStatus::Error, run_err);
                            return;
                        }
                    }
                }
                nm_mali_arena_reset(&arena);

                std::vector<NmMaliCsfDrawCall> csf_draws;
                std::vector<NmMaliCsfBufferBinding> flat_buf_scratch;
                NmMaliCsfRenderPass rp{};
                uint32_t indexed_cnt = 0u;
                bool msaa_res = false;
                if (!build_render_op(r, csf_draws, flat_buf_scratch, rp, indexed_cnt, msaa_res, run_err)) {
                    finish_with_status(NmCommandBufferStatus::Error, run_err);
                    return;
                }
                if (rp.draw_count == 0u && !rp.allow_zero_draws) continue;
                NmMaliCsfRenderPassOut rp_out{};
                int32_t rc = nm_mali_csf_emit_render_pass_cs(&arena, &hw, &rp, &rp_out);
                if (rc != NM_MALI_CSF_OK) {
                    finish_with_status(NmCommandBufferStatus::Error,
                                       "render: nm_mali_csf_emit_render_pass_cs failed rc=" + std::to_string(rc));
                    return;
                }
                flush_arena_to_gpu();
                if (!be.submit_render(arena, rp_out, run_err)) {
                    finish_with_status(NmCommandBufferStatus::Error, run_err);
                    return;
                }
                for (const auto &ca : r.pass.colors) {
                    if (ca.y_invert && ca.store_enable && ca.texture &&
                        !ca.texture->is_memoryless() && !ca.texture->is_afbc() &&
                        !ca.texture->is_compressed() && ca.texture->sample_count() == 1u) {
                        if (!submit_legacy_yflip(*ca.texture, ca.level, ca.slice)) {
                            finish_with_status(NmCommandBufferStatus::Error, run_err);
                            return;
                        }
                    }
                    if ((ca.y_invert || ca.resolve_y_invert) && ca.resolve_texture &&
                        ca.resolve_texture != ca.texture &&
                        !ca.resolve_texture->is_memoryless() && !ca.resolve_texture->is_afbc() &&
                        !ca.resolve_texture->is_compressed() && ca.resolve_texture->sample_count() == 1u) {
                        if (!submit_legacy_yflip(*ca.resolve_texture, ca.resolve_level, ca.resolve_slice)) {
                            finish_with_status(NmCommandBufferStatus::Error, run_err);
                            return;
                        }
                    }
                }
                NmSmallHandleSet<const void *, 8u> rotated_out;
                for (const auto &ca : r.pass.colors) {
                    if (ca.store_enable && ca.texture && ca.texture->has_gpu_rot_backing() &&
                        rotated_out.insert(ca.texture.get())) {
                        if (!submit_legacy_rot(*ca.texture, /*to_phys=*/true)) {
                            finish_with_status(NmCommandBufferStatus::Error, run_err);
                            return;
                        }
                    }
                    if (ca.resolve_texture && ca.resolve_texture->has_gpu_rot_backing() &&
                        rotated_out.insert(ca.resolve_texture.get())) {
                        if (!submit_legacy_rot(*ca.resolve_texture, /*to_phys=*/true)) {
                            finish_with_status(NmCommandBufferStatus::Error, run_err);
                            return;
                        }
                    }
                }
                for (auto &t : r.shadow_writes) {
                    if (!t) continue;
                    if (t->has_gpu_rot_backing()) {
                        if (rotated_out.insert(t.get()) && !submit_legacy_rot(*t, /*to_phys=*/true)) {
                            finish_with_status(NmCommandBufferStatus::Error, run_err);
                            return;
                        }
                    } else {
                        t->sync_shadow_out();
                    }
                }
                NmSmallHandleSet<uint64_t, 32u> written_aliases;
                for (auto &t : r.iosurface_writes) {
                    if (t) {
                        if (t->has_gpu_rot_backing()) t->mark_gpu_rot_written();
                        else t->mark_gpu_wrote_iosurface();
                        push_unique_alias(written_aliases, t->host_alias_va());
                    }
                }
                if (!written_aliases.empty()) {
                    (void)be.sync_written_aliases(written_aliases.data(), static_cast<uint32_t>(written_aliases.size()));
                }
                if (r.pass.visibility_result_buffer) {
                    const auto &oq_buf = r.pass.visibility_result_buffer;
                    (void)oq_buf->sync_gpu_to_cpu(0u, oq_buf->allocation().size_bytes);
                }
                dev_->note_submit_render(rp.no_color_attachments, rp_out.emitted_draw_count,
                                         indexed_cnt, rp_out.hsr_prepass_active);
                dev_->note_snapopt_render_hits(rp_out.srt_dedup_hits, rp_out.fau_dedup_hits, rp_out.baked_desc_hits);
                if (rp_out.partial_bbox_active) {
                    const uint64_t saved = (rp_out.full_fb_tile_count > rp_out.bbox_tile_count)
                        ? uint64_t(rp_out.full_fb_tile_count - rp_out.bbox_tile_count) : 0u;
                    dev_->note_partial_bbox_pass(saved);
                }
                if (msaa_res) dev_->note_msaa_resolve_pass();
            }
        }
    }

    scanout_guard.finish(true);
    {
        const uint64_t total_exec = now_us_steady() - cb_exec_t0;
        dev_->note_cb_cpu_us(total_exec > cb_backend_sub_us ? (total_exec - cb_backend_sub_us) : 0u);
    }
    finish_with_status(NmCommandBufferStatus::Completed, "");
}

/* ---------------- NmMaliQueueState & NmMaliCommandQueue ---------------- */

NmMaliQueueState::~NmMaliQueueState() {
    if (dev) {
        INmMaliBackend &be = dev->backend();
        if (tls_bo.handle) { be.free_bo(tls_bo); tls_bo = {}; }
        if (wls_bo.handle) { be.free_bo(wls_bo); wls_bo = {}; }
        if (geom_buf_bo.handle) { be.free_bo(geom_buf_bo); geom_buf_bo = {}; }
        if (sample_pos_bo.handle) { be.free_bo(sample_pos_bo); sample_pos_bo = {}; }
        if (arena_bo.handle) { be.free_bo(arena_bo); arena_bo = {}; }
        arena_shadow_buf.clear();
        arena_shadow_buf.shrink_to_fit();
    }
}

uint64_t NmMaliQueueState::ensure_geom_buf_bo_on_worker() {
    if (!dev) return 0u;
    if (geom_buf_bo.handle) return geom_buf_bo.gpu_va;
    INmMaliBackend &be = dev->backend();
    if (!be.alloc_bo(64u * 1024u, 4096u, false, geom_buf_bo)) {
        geom_buf_bo = {};
        return 0u;
    }
    return geom_buf_bo.gpu_va;
}

uint64_t NmMaliQueueState::ensure_sample_pos_bo_on_worker() {
    if (!dev) return 0u;
    if (sample_pos_bo.handle) return sample_pos_bo.gpu_va;
    INmMaliBackend &be = dev->backend();
    if (!be.alloc_bo(4096u, 4096u, false, sample_pos_bo)) {
        sample_pos_bo = {};
        return 0u;
    }
    NmMaliGpuArena sp_arena{};
    uint64_t out_va = 0u;
    if (nm_mali_arena_init(&sp_arena, sample_pos_bo.cpu_ptr, sample_pos_bo.gpu_va, sample_pos_bo.size_bytes) != NM_MALI_CSF_OK ||
        nm_mali_csf_emit_sample_positions(&sp_arena, &out_va) != NM_MALI_CSF_OK) {
        be.free_bo(sample_pos_bo);
        sample_pos_bo = {};
        return 0u;
    }
    (void)be.sync_cpu_to_gpu(sample_pos_bo, 0u, sp_arena.used);
    return out_va;
}

uint64_t NmMaliQueueState::ensure_tls_bo_on_worker(uint64_t required_bytes) {
    if (required_bytes == 0u || !dev) return 0u;
    if (tls_bo.handle && tls_bo.size_bytes >= required_bytes) {
        return tls_bo.gpu_va;
    }
    INmMaliBackend &be = dev->backend();
    if (tls_bo.handle) {
        be.free_bo(tls_bo);
        tls_bo = {};
    }
    if (!be.alloc_bo(required_bytes, 4096u, false, tls_bo)) {
        tls_bo = {};
        return 0u;
    }
    return tls_bo.gpu_va;
}

uint64_t NmMaliQueueState::ensure_wls_bo_on_worker(uint64_t required_bytes) {
    if (required_bytes == 0u || !dev) return 0u;
    if (wls_bo.handle && wls_bo.size_bytes >= required_bytes) {
        return wls_bo.gpu_va;
    }
    INmMaliBackend &be = dev->backend();
    if (wls_bo.handle) {
        be.free_bo(wls_bo);
        wls_bo = {};
    }
    if (!be.alloc_bo(required_bytes, 4096u, false, wls_bo)) {
        wls_bo = {};
        return 0u;
    }
    return wls_bo.gpu_va;
}

NmGpuAllocation *NmMaliQueueState::ensure_arena_bo_on_worker(uint64_t required_bytes) {
    if (required_bytes == 0u || !dev) return nullptr;
    if (arena_bo.handle && arena_bo.size_bytes >= required_bytes) {
        return &arena_bo;
    }
    INmMaliBackend &be = dev->backend();
    if (arena_bo.handle) {
        be.free_bo(arena_bo);
        arena_bo = {};
    }
    if (!dev->alloc_bo_uninit_with_oom_retry(required_bytes, 4096u, arena_bo)) {
        arena_bo = {};
        return nullptr;
    }
    if (arena_shadow_buf.size() < arena_bo.size_bytes) {
        arena_shadow_buf.resize(static_cast<size_t>(arena_bo.size_bytes));
    }
    return &arena_bo;
}

uint64_t NmMaliQueueState::reserve_slot(const std::shared_ptr<NmMaliCommandBuffer> &cb) {
    if (!cb) return 0u;
    std::lock_guard<std::mutex> lk(mu);
    if (stop) return 0u;
    const uint64_t id = next_slot_id++;
    slots.push_back(QueueSlot{id, cb, nullptr, false, false});
    return id;
}

void NmMaliQueueState::abandon_slot(uint64_t slot_id) {
    if (slot_id == 0u) return;
    {
        std::lock_guard<std::mutex> lk(mu);
        for (auto &s : slots) {
            if (s.id == slot_id) {
                if (!s.committed) s.abandoned = true;
                break;
            }
        }
    }
    cv.notify_all();
}

void NmMaliQueueState::commit_slot(uint64_t slot_id, std::shared_ptr<NmMaliCommandBuffer> cb) {
    if (!cb) return;
    bool run_sync = false;
    {
        std::lock_guard<std::mutex> lk(mu);
        if (stop) {
            if (slot_id != 0u) {
                for (auto &s : slots) {
                    if (s.id == slot_id) { s.abandoned = true; break; }
                }
            }
            run_sync = true;
        } else {
            if (!worker_started) {
                worker_started = true;
                auto st = shared_from_this();
                worker = std::thread([st = std::move(st)]() {
                    for (;;) {
                        std::shared_ptr<NmMaliCommandBuffer> cur;
                        {
                            std::unique_lock<std::mutex> ulk(st->mu);
                            st->cv.wait(ulk, [&]() {
                                if (st->stop) return true;
                                if (st->slots.empty()) return false;
                                const auto &front = st->slots.front();
                                return front.committed || front.abandoned || front.weak_cb.expired();
                            });
                            while (!st->slots.empty()) {
                                auto &front = st->slots.front();
                                if (front.abandoned || (!front.committed && front.weak_cb.expired())) {
                                    st->slots.pop_front();
                                    continue;
                                }
                                if (front.committed) {
                                    cur = std::move(front.committed_cb);
                                    st->slots.pop_front();
                                    break;
                                }
                                if (st->stop) {
                                    /* Queue shutting down: drop uncommitted front so committed CBs drain cleanly. */
                                    st->slots.pop_front();
                                    continue;
                                }
                                break;
                            }
                            if (!cur) {
                                if (st->stop && st->slots.empty()) return;
                                continue;
                            }
                        }
                        cur->execute_on_queue_thread(st);
                    }
                });
            }
            bool matched = false;
            if (slot_id != 0u) {
                for (auto &s : slots) {
                    if (s.id == slot_id) {
                        s.committed_cb = std::move(cb);
                        s.committed = true;
                        matched = true;
                        break;
                    }
                }
            }
            if (!matched) {
                const uint64_t id = next_slot_id++;
                slots.push_back(QueueSlot{id, cb, cb, true, false});
            }
        }
    }
    if (run_sync) {
        cb->execute_on_queue_thread(nullptr);
        return;
    }
    cv.notify_all();
}

void NmMaliQueueState::submit_async(std::shared_ptr<NmMaliCommandBuffer> cb) {
    commit_slot(0u, std::move(cb));
}

NmMaliCommandQueue::NmMaliCommandQueue(std::shared_ptr<NmMaliDevice> dev)
    : state_(std::make_shared<NmMaliQueueState>(std::move(dev))) {}

NmMaliCommandQueue::~NmMaliCommandQueue() {
    std::thread to_join;
    {
        std::lock_guard<std::mutex> lk(state_->mu);
        state_->stop = true;
        to_join = std::move(state_->worker);
    }
    state_->cv.notify_all();
    if (to_join.joinable()) {
        /* If a completedHandler releases the last reference to this queue ON the worker thread itself
         * (observed in MercuryPosterExtension!), detach safely: the worker owns its own shared_ptr<NmMaliQueueState>. */
        if (to_join.get_id() == std::this_thread::get_id()) {
            to_join.detach();
        } else {
            to_join.join();
        }
    }
}

std::shared_ptr<NmMaliCommandBuffer> NmMaliCommandQueue::new_command_buffer() {
    return std::make_shared<NmMaliCommandBuffer>(state_->dev, state_);
}

void NmMaliCommandQueue::submit_async(std::shared_ptr<NmMaliCommandBuffer> cb) {
    state_->submit_async(std::move(cb));
}

/* ---------------- NmMaliDevice ---------------- */

NmMaliDevice::NmMaliDevice(std::shared_ptr<INmMaliBackend> backend, std::string cache_dir)
    : backend_(std::move(backend)),
      cache_(std::move(cache_dir),
             backend_->hw_props().gpu_id,
             backend_->hw_props().gpu_variant,
             NM_MALI_CSF_ARCH_G925),
      name_("ARM Immortalis-G925 MC16 (NativeMaliMetalV2)"),
      bindless_alive_(std::make_shared<std::atomic<bool>>(true)) {}

NmMaliDevice::~NmMaliDevice() {
    clear_iosurface_bo_cache();
    {
        std::unique_lock<std::shared_mutex> lk(pso_cache_mu_);
        render_pso_cache_.clear();
        compute_pso_cache_.clear();
    }
    {
        std::lock_guard<std::mutex> lk(rp_recycle_mu_);
        rp_recycle_pool_.clear();
    }
    {
        std::lock_guard<std::mutex> lk(cs_recycle_mu_);
        cs_recycle_pool_.clear();
    }
    {
        std::vector<std::shared_ptr<NmSmallBufSlab>> drop_slabs;
        {
            std::lock_guard<std::mutex> lk(small_buf_slab_mu_);
            for (auto &lane_vec : small_buf_slabs_) {
                for (auto &s : lane_vec) {
                    if (s) s->active_in_pool = false;
                    drop_slabs.push_back(std::move(s));
                }
                lane_vec.clear();
            }
        }
        drop_slabs.clear();
    }
    {
        std::lock_guard<std::mutex> lk(scratch_bo_mu_);
        tls_scratch_bo_.reset();
        wls_scratch_bo_.reset();
    }
    {
        std::lock_guard<std::mutex> lk(tiler_heap_desc_mu_);
        if (tiler_heap_desc_bo_.handle && backend_) {
            backend_->free_bo(tiler_heap_desc_bo_);
            tiler_heap_desc_bo_ = {};
        }
    }
    {
        std::lock_guard<std::mutex> lk(desc_slab_mu_);
        cur_desc_slab_.reset();
    }
    teardown_bindless();
}

NmBindlessAliveToken NmMaliDevice::bindless_alive_token() const {
    std::lock_guard<std::mutex> lk(bindless_mu_);
    return bindless_alive_;
}

void NmMaliDevice::teardown_bindless() {
    std::lock_guard<std::mutex> lk(bindless_mu_);
    if (bindless_alive_) {
        bindless_alive_->store(false, std::memory_order_release);
    }
    bindless_pool_active_.store(false, std::memory_order_release);
    bindless_tex_dirty_.reset();
    bindless_smp_dirty_.reset();
    bindless_pay_dirty_.reset();
    if (bindless_pool_bo_.handle && backend_) {
        backend_->free_bo(bindless_pool_bo_);
        bindless_pool_bo_ = {};
    }
}

uint64_t NmMaliDevice::flush_bindless_dirty_ranges_locked() const {
    if (!bindless_pool_bo_.handle || !backend_) return 0u;
    uint64_t total_bytes = 0u;
    if (!bindless_pay_dirty_.empty()) {
        const uint64_t off = bindless_pay_dirty_.begin_offset();
        const uint64_t sz = bindless_pay_dirty_.size();
        (void)backend_->sync_cpu_to_gpu(bindless_pool_bo_, off, sz);
        total_bytes += sz;
        bindless_partial_flushes_.fetch_add(1u, std::memory_order_relaxed);
        bindless_partial_flush_bytes_.fetch_add(sz, std::memory_order_relaxed);
        bindless_pay_dirty_.reset();
    }
    if (!bindless_tex_dirty_.empty()) {
        const uint64_t off = bindless_tex_dirty_.begin_offset();
        const uint64_t sz = bindless_tex_dirty_.size();
        (void)backend_->sync_cpu_to_gpu(bindless_pool_bo_, off, sz);
        total_bytes += sz;
        bindless_partial_flushes_.fetch_add(1u, std::memory_order_relaxed);
        bindless_partial_flush_bytes_.fetch_add(sz, std::memory_order_relaxed);
        bindless_tex_dirty_.reset();
    }
    if (!bindless_smp_dirty_.empty()) {
        const uint64_t off = bindless_smp_dirty_.begin_offset();
        const uint64_t sz = bindless_smp_dirty_.size();
        (void)backend_->sync_cpu_to_gpu(bindless_pool_bo_, off, sz);
        total_bytes += sz;
        bindless_partial_flushes_.fetch_add(1u, std::memory_order_relaxed);
        bindless_partial_flush_bytes_.fetch_add(sz, std::memory_order_relaxed);
        bindless_smp_dirty_.reset();
    }
    return total_bytes;
}

uint64_t NmMaliDevice::flush_bindless_dirty_ranges() const {
    if (!bindless_pool_active_.load(std::memory_order_acquire)) return 0u;
    std::lock_guard<std::mutex> lk(bindless_mu_);
    return flush_bindless_dirty_ranges_locked();
}

bool NmMaliDevice::ensure_bindless_pool_locked() {
    if (bindless_alive_ && !bindless_alive_->load(std::memory_order_acquire)) return false;
    if (bindless_pool_bo_.handle) return true;
    if (!backend_) return false;
    NmGpuAllocation bo{};
    if (!backend_->alloc_bo(align_up_u64(kBindlessPoolBytes, 4096u), 4096u, false, bo) || !bo.cpu_ptr) {
        if (bo.handle) backend_->free_bo(bo);
        return false;
    }
    for (uint32_t i = 0u; i < kBindlessMaxTextures; ++i) {
        nm_mali_csf_pack_null_desc(bo.cpu_ptr + kBindlessTexTblOff + uint64_t(i) * 32u);
    }
    for (uint32_t i = 0u; i < kBindlessMaxSamplers; ++i) {
        nm_mali_csf_pack_null_desc(bo.cpu_ptr + kBindlessSmpTblOff + uint64_t(i) * 32u);
    }
    (void)backend_->sync_cpu_to_gpu(bo, 0u, kBindlessTexPayOff);
    bindless_pool_bo_ = bo;
    bindless_tex_dirty_.reset();
    bindless_smp_dirty_.reset();
    bindless_pay_dirty_.reset();
    bindless_pool_active_.store(true, std::memory_order_release);
    return true;
}

uint64_t NmMaliDevice::get_texture_resource_id(const std::shared_ptr<NmMaliTexture> &tex) {
    if (!tex || tex->is_memoryless() || tex->gpu_va() == 0u) return 0ULL;
    const uint32_t fast = tex->bindless_slot();
    if (fast != 0u) return static_cast<uint64_t>(fast);

    std::lock_guard<std::mutex> lk(bindless_mu_);
    const uint32_t again = tex->bindless_slot();
    if (again != 0u) return static_cast<uint64_t>(again);
    if (!ensure_bindless_pool_locked()) return 0ULL;

    uint32_t slot = 0u;
    if (!bindless_tex_free_.empty()) {
        slot = bindless_tex_free_.front();
        bindless_tex_free_.pop_front();
    } else if (bindless_tex_next_ < kBindlessMaxTextures) {
        slot = bindless_tex_next_++;
    } else {
        return 0ULL;
    }

    const NmMaliCsfTextureBinding tb = tex->fill_csf_binding(0u, tex->is_shader_write() && !tex->is_shader_read(), false);
    const uint64_t desc_off = kBindlessTexTblOff + uint64_t(slot) * 32u;
    const uint64_t pay_off = kBindlessTexPayOff + uint64_t(slot) * kBindlessTexPayStride;
    const int32_t rc = nm_mali_csf_pack_texture_desc(
        &tb,
        bindless_pool_bo_.cpu_ptr + desc_off,
        bindless_pool_bo_.cpu_ptr + pay_off,
        bindless_pool_bo_.gpu_va + pay_off,
        kBindlessTexPayStride);
    if (rc != NM_MALI_CSF_OK) {
        nm_mali_csf_pack_null_desc(bindless_pool_bo_.cpu_ptr + desc_off);
        bindless_tex_free_.push_back(slot);
        return 0ULL;
    }
    /* Wave 2.3 SnapOpt §4.3 P2: Record minimal dirty sub-range (32B desc + 512B payload); flushed on submit! */
    bindless_pay_dirty_.mark(pay_off, kBindlessTexPayStride);
    bindless_tex_dirty_.mark(desc_off, 32u);
    tex->attach_bindless_guard(NmBindlessSlotGuard(
        bindless_alive_, weak_from_this(), slot, NmBindlessSlotGuard::Kind::Texture));
    return static_cast<uint64_t>(slot);
}

uint64_t NmMaliDevice::get_sampler_resource_id(const std::shared_ptr<NmMaliSampler> &smp) {
    if (!smp) return 0ULL;
    const uint32_t fast = smp->bindless_slot_.load(std::memory_order_acquire);
    if (fast != 0u) return static_cast<uint64_t>(fast);

    std::lock_guard<std::mutex> lk(bindless_mu_);
    const uint32_t again = smp->bindless_slot_.load(std::memory_order_acquire);
    if (again != 0u) return static_cast<uint64_t>(again);
    if (!ensure_bindless_pool_locked()) return 0ULL;

    uint32_t slot = 0u;
    if (!bindless_smp_free_.empty()) {
        slot = bindless_smp_free_.front();
        bindless_smp_free_.pop_front();
    } else if (bindless_smp_next_ < kBindlessMaxSamplers) {
        slot = bindless_smp_next_++;
    } else {
        return 0ULL;
    }

    const NmMaliCsfSamplerBinding sb = make_csf_sampler_binding(0u, smp->desc);
    const uint64_t desc_off = kBindlessSmpTblOff + uint64_t(slot) * 32u;
    nm_mali_csf_pack_sampler_desc(&sb, bindless_pool_bo_.cpu_ptr + desc_off);
    bindless_smp_dirty_.mark(desc_off, 32u);
    smp->bindless_guard_ = NmBindlessSlotGuard(
        bindless_alive_, weak_from_this(), slot, NmBindlessSlotGuard::Kind::Sampler);
    smp->bindless_slot_.store(slot, std::memory_order_release);
    return static_cast<uint64_t>(slot);
}

void NmMaliDevice::release_texture_resource_id(uint32_t slot) {
    if (slot == 0u || slot >= kBindlessMaxTextures) return;
    std::lock_guard<std::mutex> lk(bindless_mu_);
    if (!bindless_alive_ || !bindless_alive_->load(std::memory_order_acquire)) return;
    if (!bindless_pool_bo_.handle || !bindless_pool_bo_.cpu_ptr) return;
    const uint64_t desc_off = kBindlessTexTblOff + uint64_t(slot) * 32u;
    nm_mali_csf_pack_null_desc(bindless_pool_bo_.cpu_ptr + desc_off);
    bindless_tex_dirty_.mark(desc_off, 32u);
    bindless_tex_free_.push_back(slot);
}

void NmMaliDevice::release_sampler_resource_id(uint32_t slot) {
    if (slot == 0u || slot >= kBindlessMaxSamplers) return;
    std::lock_guard<std::mutex> lk(bindless_mu_);
    if (!bindless_alive_ || !bindless_alive_->load(std::memory_order_acquire)) return;
    if (!bindless_pool_bo_.handle || !bindless_pool_bo_.cpu_ptr) return;
    const uint64_t desc_off = kBindlessSmpTblOff + uint64_t(slot) * 32u;
    nm_mali_csf_pack_null_desc(bindless_pool_bo_.cpu_ptr + desc_off);
    bindless_smp_dirty_.mark(desc_off, 32u);
    bindless_smp_free_.push_back(slot);
}

void NmMaliDevice::attach_bindless_tables(NmMaliCsfResourceBindings &bindings) const {
    if (!bindless_pool_active_.load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> lk(bindless_mu_);
    if (!bindless_pool_bo_.handle) return;
    (void)flush_bindless_dirty_ranges_locked();
    bindings.bindless_tex_table_gpu_va = bindless_pool_bo_.gpu_va + kBindlessTexTblOff;
    bindings.bindless_tex_table_size_bytes = static_cast<uint32_t>(kBindlessTexTblBytes);
    bindings.bindless_sampler_table_gpu_va = bindless_pool_bo_.gpu_va + kBindlessSmpTblOff;
    bindings.bindless_sampler_table_size_bytes = static_cast<uint32_t>(kBindlessSmpTblBytes);
}

uint64_t NmMaliDevice::ensure_tiler_heap_desc_bo() {
    std::lock_guard<std::mutex> lk(tiler_heap_desc_mu_);
    if (tiler_heap_desc_bo_.handle) {
        return tiler_heap_desc_bo_.gpu_va;
    }
    if (!backend_) return 0u;
    const uint64_t first_chunk = backend_->tiler_first_chunk_va();
    const uint32_t chunk_sz = backend_->tiler_chunk_size();
    if (first_chunk == 0u || chunk_sz < (128u * 1024u)) {
        return 0u;
    }
    NmGpuAllocation bo{};
    if (!backend_->alloc_bo(4096u, 4096u, false, bo)) {
        return 0u;
    }
    NmMaliGpuArena th_arena{};
    uint64_t out_va = 0u;
    if (nm_mali_arena_init(&th_arena, bo.cpu_ptr, bo.gpu_va, bo.size_bytes) != NM_MALI_CSF_OK ||
        nm_mali_csf_emit_tiler_heap_desc(&th_arena, first_chunk, chunk_sz, &out_va) != NM_MALI_CSF_OK) {
        backend_->free_bo(bo);
        return 0u;
    }
    (void)backend_->sync_cpu_to_gpu(bo, 0u, th_arena.used);
    tiler_heap_desc_bo_ = bo;
    return out_va;
}

std::shared_ptr<NmGpuScratchBo> NmMaliDevice::acquire_tls_scratch_bo(uint64_t required_bytes) {
    if (required_bytes == 0u || !backend_) return nullptr;
    std::lock_guard<std::mutex> lk(scratch_bo_mu_);
    if (tls_scratch_bo_ && tls_scratch_bo_->bo.handle != 0u &&
        tls_scratch_bo_->bo.size_bytes >= required_bytes) {
        return tls_scratch_bo_;
    }
    NmGpuAllocation bo{};
    if (!alloc_bo_gpu_only_with_oom_retry(required_bytes, 4096u, bo)) {
        /* If growing failed due to transient pressure, drop the old smaller BO first and retry once. */
        if (tls_scratch_bo_ && tls_scratch_bo_.use_count() == 1) {
            tls_scratch_bo_.reset();
            if (!alloc_bo_gpu_only_with_oom_retry(required_bytes, 4096u, bo)) {
                return nullptr;
            }
        } else {
            return nullptr;
        }
    }
    auto holder = std::make_shared<NmGpuScratchBo>();
    holder->backend = backend_;
    holder->bo = bo;
    tls_scratch_bo_ = holder;
    return holder;
}

std::shared_ptr<NmGpuScratchBo> NmMaliDevice::acquire_wls_scratch_bo(uint64_t required_bytes) {
    if (required_bytes == 0u || !backend_) return nullptr;
    std::lock_guard<std::mutex> lk(scratch_bo_mu_);
    if (wls_scratch_bo_ && wls_scratch_bo_->bo.handle != 0u &&
        wls_scratch_bo_->bo.size_bytes >= required_bytes) {
        return wls_scratch_bo_;
    }
    NmGpuAllocation bo{};
    if (!alloc_bo_gpu_only_with_oom_retry(required_bytes, 4096u, bo)) {
        if (wls_scratch_bo_ && wls_scratch_bo_.use_count() == 1) {
            wls_scratch_bo_.reset();
            if (!alloc_bo_gpu_only_with_oom_retry(required_bytes, 4096u, bo)) {
                return nullptr;
            }
        } else {
            return nullptr;
        }
    }
    auto holder = std::make_shared<NmGpuScratchBo>();
    holder->backend = backend_;
    holder->bo = bo;
    wls_scratch_bo_ = holder;
    return holder;
}

std::shared_ptr<NmMaliCommandQueue> NmMaliDevice::new_command_queue() {
    return std::make_shared<NmMaliCommandQueue>(shared_from_this());
}

bool NmMaliDevice::alloc_small_buf_from_slab(uint64_t length,
                                             bool zero_init,
                                             std::shared_ptr<NmSmallBufSlab> &out_slab,
                                             uint32_t &out_offset,
                                             uint32_t &out_slot_bytes,
                                             uint8_t &out_cls,
                                             bool &out_needs_zero) {
    if (!backend_ || length == 0u || length > NmSmallBufSlab::kMaxSuballocBytes) return false;
    uint8_t cls = 0u;
    uint32_t slot_bytes = static_cast<uint32_t>(NmSmallBufSlab::kMinSlotBytes);
    while (slot_bytes < length && cls + 1u < NmSmallBufSlab::kNumClasses) {
        slot_bytes <<= 1u;
        ++cls;
    }
    const uint8_t lane = zero_init ? 0u : 1u;
    const uint16_t cls_bit = static_cast<uint16_t>(1u << cls);

    {
        std::lock_guard<std::mutex> lk(small_buf_slab_mu_);
        auto &slabs = small_buf_slabs_[lane];
        /* Fast path 1: O(1) free-list reuse from matching size class */
        for (size_t i = slabs.size(); i > 0u; --i) {
            auto &s = slabs[i - 1u];
            if (!s || (s->free_class_mask & cls_bit) == 0u) continue;
            auto &fv = s->free_offsets[cls];
            if (fv.empty()) {
                s->free_class_mask = static_cast<uint16_t>(s->free_class_mask & ~cls_bit);
                continue;
            }
            out_offset = fv.back();
            fv.pop_back();
            if (fv.empty()) {
                s->free_class_mask = static_cast<uint16_t>(s->free_class_mask & ~cls_bit);
            }
            ++s->live_allocs;
            out_slab = s;
            out_slot_bytes = slot_bytes;
            out_cls = cls;
            out_needs_zero = zero_init;
            small_buf_slab_hits_.fetch_add(1u, std::memory_order_relaxed);
            small_buf_slab_reuses_.fetch_add(1u, std::memory_order_relaxed);
            return true;
        }
        /* Fast path 2: 256B-aligned bump carve from any slab in lane with room */
        for (size_t i = slabs.size(); i > 0u; --i) {
            auto &s = slabs[i - 1u];
            if (!s || !s->bo.cpu_ptr) continue;
            const uint64_t off = align_up_u64(s->bump_cursor, NmSmallBufSlab::kMinSlotBytes);
            if (off <= s->bo.size_bytes && uint64_t(slot_bytes) <= s->bo.size_bytes - off) {
                s->bump_cursor = off + uint64_t(slot_bytes);
                ++s->live_allocs;
                out_slab = s;
                out_offset = static_cast<uint32_t>(off);
                out_slot_bytes = slot_bytes;
                out_cls = cls;
                out_needs_zero = (zero_init && !s->zero_fresh);
                small_buf_slab_hits_.fetch_add(1u, std::memory_order_relaxed);
                return true;
            }
        }
    }

    /* Cold path: allocate a fresh 1 MiB WC slab BO OUTSIDE small_buf_slab_mu_ */
    NmGpuAllocation new_bo{};
    const bool ok = zero_init
        ? alloc_bo_with_oom_retry(NmSmallBufSlab::kSlabBytes, 4096u, false, new_bo)
        : alloc_bo_uninit_with_oom_retry(NmSmallBufSlab::kSlabBytes, 4096u, new_bo);
    if (!ok || !new_bo.cpu_ptr || new_bo.size_bytes < uint64_t(slot_bytes)) {
        if (new_bo.handle != 0u) backend_->free_bo(new_bo);
        return false;
    }

    auto slab = std::make_shared<NmSmallBufSlab>();
    slab->backend = backend_;
    slab->dev_weak = weak_from_this();
    slab->bo = new_bo;
    slab->bump_cursor = uint64_t(slot_bytes);
    slab->live_allocs = 1u;
    slab->lane = lane;
    slab->zero_fresh = zero_init;
    slab->active_in_pool = true;
    note_alloc_bytes(new_bo.size_bytes);
    small_buf_slab_allocs_.fetch_add(1u, std::memory_order_relaxed);
    small_buf_slab_hits_.fetch_add(1u, std::memory_order_relaxed);

    {
        std::lock_guard<std::mutex> lk(small_buf_slab_mu_);
        small_buf_slabs_[lane].push_back(slab);
    }
    out_slab = std::move(slab);
    out_offset = 0u;
    out_slot_bytes = slot_bytes;
    out_cls = cls;
    out_needs_zero = false; /* Fresh Lane-0 BO is already zeroed by alloc_bo */
    return true;
}

void NmMaliDevice::release_small_buf_slab_slot(const std::shared_ptr<NmSmallBufSlab> &slab,
                                               uint32_t offset, uint8_t cls) noexcept {
    if (!slab) return;
    std::shared_ptr<NmSmallBufSlab> evicted;
    {
        std::lock_guard<std::mutex> lk(small_buf_slab_mu_);
        if (slab->live_allocs > 0u) --slab->live_allocs;
        if (slab->live_allocs == 0u) {
            /* Automatic cross-class defragmentation when slab empties */
            slab->bump_cursor = 0u;
            for (auto &fv : slab->free_offsets) fv.clear();
            slab->free_class_mask = 0u;
            slab->zero_fresh = false;
            if (slab->active_in_pool && slab->lane < 2u) {
                auto &slabs = small_buf_slabs_[slab->lane];
                size_t idle_cnt = 0u;
                for (const auto &s : slabs) {
                    if (s && s->live_allocs == 0u) ++idle_cnt;
                }
                if (idle_cnt > kMaxIdleSmallBufSlabsPerLane) {
                    for (auto it = slabs.begin(); it != slabs.end(); ++it) {
                        if (it->get() == slab.get()) {
                            slab->active_in_pool = false;
                            evicted = std::move(*it);
                            slabs.erase(it);
                            break;
                        }
                    }
                }
            }
        } else if (slab->active_in_pool && cls < NmSmallBufSlab::kNumClasses) {
            slab->free_offsets[cls].push_back(offset);
            slab->free_class_mask = static_cast<uint16_t>(slab->free_class_mask | (1u << cls));
        }
    }
    evicted.reset();
}

bool NmMaliDevice::purge_idle_small_buf_slabs() {
    std::vector<std::shared_ptr<NmSmallBufSlab>> evicted;
    {
        std::lock_guard<std::mutex> lk(small_buf_slab_mu_);
        for (auto &slabs : small_buf_slabs_) {
            auto it = slabs.begin();
            while (it != slabs.end()) {
                if (*it && (*it)->live_allocs == 0u) {
                    (*it)->active_in_pool = false;
                    evicted.push_back(std::move(*it));
                    it = slabs.erase(it);
                } else {
                    ++it;
                }
            }
        }
    }
    const bool any = !evicted.empty();
    evicted.clear();
    return any;
}

std::shared_ptr<NmMaliBuffer> NmMaliDevice::new_buffer(uint64_t length, const void *initial_data, std::string &err) {
    if (length == 0u || length > max_buffer_length()) {
        err = "newBuffer: invalid length";
        return nullptr;
    }
    const bool has_init = (initial_data != nullptr);
    /* Wave 3.0h: Suballocate <= 64 KiB internal WC buffers from 1 MiB slab pool (256B aligned).
     * Cleanly falls back to dedicated BO if length > 64 KiB or 1 MiB slab alloc fails under OOM. */
    if (length <= NmSmallBufSlab::kMaxSuballocBytes) {
        std::shared_ptr<NmSmallBufSlab> slab;
        uint32_t slab_off = 0u;
        uint32_t slot_bytes = 0u;
        uint8_t slab_cls = 0u;
        bool needs_zero = false;
        if (alloc_small_buf_from_slab(length, !has_init, slab, slab_off, slot_bytes, slab_cls, needs_zero)) {
            uint8_t *dst = slab->bo.cpu_ptr + slab_off;
            if (has_init) {
                std::memcpy(dst, initial_data, static_cast<size_t>(length));
                if (slot_bytes > length) {
                    std::memset(dst + length, 0, static_cast<size_t>(slot_bytes - length));
                }
                (void)backend_->sync_cpu_to_gpu(slab->bo, slab_off, slot_bytes);
            } else if (needs_zero) {
                std::memset(dst, 0, static_cast<size_t>(slot_bytes));
                (void)backend_->sync_cpu_to_gpu(slab->bo, slab_off, slot_bytes);
            }
            NmGpuAllocation sub{
                slab->bo.handle,
                slab->bo.gpu_va + slab_off,
                dst,
                slot_bytes,
                false,
                true,  /* external: lifetime owned by NmSmallBufSlab */
                false, /* native WC slab */
            };
            return std::make_shared<NmMaliBuffer>(
                shared_from_this(), sub, length, 0u, nullptr, nullptr,
                std::move(slab), slab_off, slab_cls);
        }
    }

    uint64_t alloc_sz = align_up_u64(length, 4096u);
    NmGpuAllocation bo{};
    const bool alloc_ok = has_init
        ? alloc_bo_uninit_with_oom_retry(alloc_sz, 4096u, bo)
        : alloc_bo_with_oom_retry(alloc_sz, 4096u, false, bo);
    if (!alloc_ok) {
        err = "newBuffer: backend alloc_bo failed";
        return nullptr;
    }
    if (has_init && bo.cpu_ptr) {
        std::memcpy(bo.cpu_ptr, initial_data, static_cast<size_t>(length));
        if (bo.size_bytes > length) {
            std::memset(bo.cpu_ptr + length, 0, static_cast<size_t>(bo.size_bytes - length));
        }
        (void)backend_->sync_cpu_to_gpu(bo, 0u, bo.size_bytes);
    }
    return std::make_shared<NmMaliBuffer>(shared_from_this(), bo, length);
}

std::shared_ptr<NmMaliBuffer> NmMaliDevice::new_buffer_no_copy(void *host_ptr, uint64_t length,
                                                               bool read_only,
                                                               std::function<void()> deallocator,
                                                               std::string &err) {
    if (!host_ptr || length == 0u || length > max_buffer_length()) {
        err = "newBufferWithBytesNoCopy: invalid pointer or length";
        return nullptr;
    }
    const uintptr_t addr = reinterpret_cast<uintptr_t>(host_ptr);
    const uintptr_t page_base = addr & ~uintptr_t(4095u);
    const uint64_t page_off = static_cast<uint64_t>(addr - page_base);
    const uint64_t import_bytes = align_up_u64(page_off + length, 4096u);

    NmGpuAllocation bo{};
    if (backend_->import_host_bo(reinterpret_cast<void *>(page_base), import_bytes, read_only, bo)) {
        if (read_only && backend_->backend_handles_iosurface_pre_sync()) {
            const uint64_t alias = static_cast<uint64_t>(page_base);
            (void)backend_->sync_dirty_aliases(&alias, 1u);
        } else {
            (void)backend_->sync_cpu_to_gpu(bo, page_off, length);
        }
        return std::make_shared<NmMaliBuffer>(shared_from_this(), bo, length, page_off, nullptr, std::move(deallocator));
    }

    /* Fallback to normal copy BO only if host kernel refuses BO_IMPORT */
    auto b = new_buffer(length, host_ptr, err);
    if (b && deallocator) deallocator();
    return b;
}

std::shared_ptr<NmMaliTexture> NmMaliDevice::new_texture(const NmTextureDescriptor &in_desc, std::string &err) {
    NmTextureDescriptor desc = normalize_tex_desc(in_desc);
    if (desc.rotation != 0u) {
        err = "newTexture: non-IOSurface texture cannot use non-zero rotation";
        return nullptr;
    }
    if (desc.width == 0u || desc.height == 0u || desc.width > 16384u || desc.height > 16384u) {
        err = "newTexture: invalid texture dimensions";
        return nullptr;
    }

    /* Phase 4/6 TBDR Memoryless: on-chip tilebuffer ONLY (supports 1x AND 4x MSAA, 0 DRAM BO!) */
    if (desc.storage_mode == NmStorageMode::Memoryless) {
        if (desc.format == NM_MALI_CSF_FMT_NONE ||
            (desc.sample_count != 1u && desc.sample_count != 4u)) {
            err = "newTexture(Memoryless): invalid format or sample count";
            return nullptr;
        }
        const uint64_t saved = estimate_dram_bytes_if_backed(desc);
        note_memoryless_texture(saved);
        return std::make_shared<NmMaliTexture>(
            shared_from_this(), desc, NmGpuAllocation{}, false /* owns_alloc */,
            0u, 0u, 0u, 0u,
            nullptr, 0u, 0u, false,
            NM_MALI_CSF_TILING_LINEAR, true /* memoryless */);
    }

    /* Phase 4 AFBC 16x16 Private Texture: hardware lossless compression (~35-55% bandwidth reduction) */
    if (should_use_afbc(desc)) {
        NmMaliCsfImageLayoutEx ex{};
        if (nm_mali_csf_query_image_layout_ex(desc.format, desc.tex_dim, desc.width, desc.height, 1u,
                                              1u, 1u, 1u, NM_MALI_CSF_TILING_AFBC_16X16, &ex) == NM_MALI_CSF_OK) {
            uint64_t bytes = align_up_u64(ex.total_bytes, 4096u);
            NmGpuAllocation bo{};
            if (!backend_->alloc_bo(bytes, 4096u, false, bo)) {
                err = "newTexture(AFBC): failed to allocate AFBC BO";
                return nullptr;
            }
            note_afbc_texture();
            auto tex = std::make_shared<NmMaliTexture>(
                shared_from_this(), desc, bo, true,
                0u, ex.mips[0].row_stride_bytes, 0u, 0u,
                nullptr, 0u, 0u, false,
                NM_MALI_CSF_TILING_AFBC_16X16, false);
            tex->set_layout_ex(ex);
            return tex;
        }
    }

    if (is_dual_plane_ds(desc.format)) {
        /* Mali Valhall v13 dual-plane Depth32Float + Stencil8 in a single BO (1x or 4x MSAA)! */
        NmMaliCsfImageLayoutEx zl{}, sl{};
        if (nm_mali_csf_query_image_layout_ex(NM_MALI_CSF_FMT_DEPTH32_FLOAT, desc.tex_dim,
                                              desc.width, desc.height, 1u, 1u, desc.array_length,
                                              desc.sample_count, NM_MALI_CSF_TILING_LINEAR, &zl) != NM_MALI_CSF_OK ||
            nm_mali_csf_query_image_layout_ex(NM_MALI_CSF_FMT_STENCIL8, desc.tex_dim,
                                              desc.width, desc.height, 1u, 1u, desc.array_length,
                                              desc.sample_count, NM_MALI_CSF_TILING_LINEAR, &sl) != NM_MALI_CSF_OK) {
            err = "newTexture: unsupported dual-plane DepthStencil layout";
            return nullptr;
        }
        const uint64_t z_bytes = align_up_u64(zl.total_bytes, 4096u);
        const uint64_t s_bytes = align_up_u64(sl.total_bytes, 4096u);
        NmGpuAllocation bo{};
        const bool ds_ok = (desc.storage_mode == NmStorageMode::Private)
            ? alloc_bo_uninit_with_oom_retry(z_bytes + s_bytes, 4096u, bo)
            : alloc_bo_with_oom_retry(z_bytes + s_bytes, 4096u, false, bo);
        if (!ds_ok) {
            err = "newTexture: failed to allocate dual-plane DepthStencil BO";
            return nullptr;
        }
        auto tex = std::make_shared<NmMaliTexture>(
            shared_from_this(), desc, bo, true,
            0u, zl.mips[0].row_stride_bytes, z_bytes, sl.mips[0].row_stride_bytes,
            nullptr, 0u, 0u, false,
            NM_MALI_CSF_TILING_LINEAR, false);
        tex->set_layout_ex(zl);
        return tex;
    }

    NmMaliCsfImageLayoutEx ex{};
    if (nm_mali_csf_query_image_layout_ex(desc.format, desc.tex_dim,
                                          desc.width, desc.height, desc.depth,
                                          desc.mipmap_levels, desc.array_length,
                                          desc.sample_count, NM_MALI_CSF_TILING_LINEAR, &ex) != NM_MALI_CSF_OK) {
        err = "newTexture: unsupported pixel format or multi-dim layout";
        return nullptr;
    }
    const uint64_t bytes = align_up_u64(ex.total_bytes, 4096u);
    NmGpuAllocation bo{};
    const bool tex_ok = (desc.storage_mode == NmStorageMode::Private)
        ? alloc_bo_uninit_with_oom_retry(bytes, 4096u, bo)
        : alloc_bo_with_oom_retry(bytes, 4096u, false, bo);
    if (!tex_ok) {
        err = "newTexture: failed to allocate linear texture BO";
        return nullptr;
    }
    auto tex = std::make_shared<NmMaliTexture>(
        shared_from_this(), desc, bo, true,
        0u, ex.mips[0].row_stride_bytes, 0u, 0u,
        nullptr, 0u, 0u, false,
        NM_MALI_CSF_TILING_LINEAR, false);
    tex->set_layout_ex(ex);
    return tex;
}

std::shared_ptr<NmMaliTexture> NmMaliDevice::new_texture_from_iosurface(
    const NmTextureDescriptor &desc,
    void *host_ptr,
    uint64_t alloc_size,
    uint32_t bytes_per_row,
    uint32_t iosurface_id,
    std::function<uint32_t()> seed_reader,
    bool is_scanout,
    std::string &err) {
    return new_texture_from_iosurface_planar(
        desc, host_ptr, alloc_size, 0u, bytes_per_row,
        iosurface_id, std::move(seed_reader), is_scanout, err);
}

void NmMaliDevice::clear_iosurface_bo_cache() {
    std::vector<std::shared_ptr<NmImportedIosurfaceBo>> evicted;
    {
        std::lock_guard<std::mutex> lk(iosurf_bo_mu_);
        evicted.reserve(iosurf_bo_idle_lru_.size());
        for (auto &kv : iosurf_bo_idle_lru_) {
            evicted.push_back(std::move(kv.second));
        }
        iosurf_bo_idle_lru_.clear();
        iosurf_bo_idle_map_.clear();
        iosurf_bo_active_.clear();
        iosurf_bo_idle_bytes_ = 0u;
    }
    std::vector<std::shared_ptr<NmMaliTexture::NmYcbcrShadowBo>> yevicted;
    {
        std::lock_guard<std::mutex> lk(ycbcr_cache_mu_);
        yevicted.reserve(ycbcr_shadow_idle_lru_.size());
        for (auto &kv : ycbcr_shadow_idle_lru_) {
            yevicted.push_back(std::move(kv.second));
        }
        ycbcr_shadow_idle_lru_.clear();
        ycbcr_shadow_idle_map_.clear();
        ycbcr_shadow_active_.clear();
        ycbcr_shadow_idle_bytes_ = 0u;
    }
    evicted.clear();
    yevicted.clear();
}

bool NmMaliDevice::purge_idle_iosurface_bo_cache() {
    std::vector<std::shared_ptr<NmImportedIosurfaceBo>> evicted;
    {
        std::lock_guard<std::mutex> lk(iosurf_bo_mu_);
        if (!iosurf_bo_idle_lru_.empty()) {
            evicted.reserve(iosurf_bo_idle_lru_.size());
            for (auto &kv : iosurf_bo_idle_lru_) {
                evicted.push_back(std::move(kv.second));
            }
            iosurf_bo_idle_lru_.clear();
            iosurf_bo_idle_map_.clear();
            iosurf_bo_idle_bytes_ = 0u;
        }
    }
    std::vector<std::shared_ptr<NmMaliTexture::NmYcbcrShadowBo>> yevicted;
    {
        std::lock_guard<std::mutex> lk(ycbcr_cache_mu_);
        if (!ycbcr_shadow_idle_lru_.empty()) {
            yevicted.reserve(ycbcr_shadow_idle_lru_.size());
            for (auto &kv : ycbcr_shadow_idle_lru_) {
                yevicted.push_back(std::move(kv.second));
            }
            ycbcr_shadow_idle_lru_.clear();
            ycbcr_shadow_idle_map_.clear();
            ycbcr_shadow_idle_bytes_ = 0u;
        }
    }
    const bool slab_purged = purge_idle_small_buf_slabs();
    if (evicted.empty() && yevicted.empty() && !slab_purged) return false;
    /* Free evicted idle BOs outside cache locks (active weak_ptrs stay intact!) */
    evicted.clear();
    yevicted.clear();
    oom_iosurf_purges_.fetch_add(1u, std::memory_order_relaxed);
    return true;
}

bool NmMaliDevice::alloc_bo_with_oom_retry(uint64_t size, uint64_t align, bool executable, NmGpuAllocation &out) {
    if (!backend_) return false;
    if (backend_->alloc_bo(size, align, executable, out)) return true;
    if (purge_idle_iosurface_bo_cache()) {
        if (backend_->alloc_bo(size, align, executable, out)) return true;
    }
    return false;
}

bool NmMaliDevice::alloc_bo_uninit_with_oom_retry(uint64_t size, uint64_t align, NmGpuAllocation &out) {
    if (!backend_) return false;
    if (backend_->alloc_bo_uninit(size, align, out)) return true;
    if (purge_idle_iosurface_bo_cache()) {
        if (backend_->alloc_bo_uninit(size, align, out)) return true;
    }
    return false;
}

bool NmMaliDevice::alloc_bo_gpu_only_with_oom_retry(uint64_t size, uint64_t align, NmGpuAllocation &out) {
    if (!backend_) return false;
    if (backend_->alloc_bo_gpu_only(size, align, out)) return true;
    if (purge_idle_iosurface_bo_cache()) {
        if (backend_->alloc_bo_gpu_only(size, align, out)) return true;
    }
    return false;
}

std::shared_ptr<NmMaliTexture> NmMaliDevice::new_texture_from_ycbcr_iosurface(
    const NmYcbcrFormatSpec &ycbcr_spec,
    NmYcbcrMatrix matrix,
    bool full_range,
    uint32_t width,
    uint32_t height,
    uint32_t iosurface_id,
    std::function<uint32_t()> seed_reader,
    std::function<bool(NmYcbcrLockedPlanes &)> lock_planes,
    std::function<void()> unlock_planes,
    std::shared_ptr<void> owner_guard,
    std::string &err) {
    if (ycbcr_spec.backing_csf_format == NM_MALI_CSF_FMT_NONE || width == 0u || height == 0u ||
        width > 16384u || height > 16384u || !lock_planes) {
        err = "newTextureFromYCbCrIOSurface: invalid arguments";
        return nullptr;
    }
    NmTextureDescriptor desc{};
    desc.width = width;
    desc.height = height;
    desc.format = ycbcr_spec.backing_csf_format;
    desc.tex_dim = NM_MALI_CSF_TEX_2D;
    desc.depth = 1u;
    desc.mipmap_levels = 1u;
    desc.array_length = 1u;
    desc.sample_count = 1u;
    desc.render_target = false;
    desc.shader_read = true;
    desc.shader_write = false;
    desc.storage_mode = NmStorageMode::Shared;
    desc.allow_afbc = false;
    desc = normalize_tex_desc(desc);

    /* Wave 2.5b (v3.1): Universal YCbCr shadow BO cache lookup (active weak_ptr + 64-entry / 128 MiB idle LRU).
     * Eliminates repeated BO_ALLOC + CPU conversion when any process re-wraps an IOSurface! */
    const YcbcrShadowKey ykey{
        iosurface_id,
        static_cast<uint32_t>(ycbcr_spec.mtl_pixel_format),
        desc.width,
        desc.height,
        static_cast<uint8_t>(matrix),
        full_range,
    };
    std::shared_ptr<NmMaliTexture::NmYcbcrShadowBo> cached_sbo;
    if (iosurface_id != 0u) {
        std::lock_guard<std::mutex> lk(ycbcr_cache_mu_);
        auto idle_it = ycbcr_shadow_idle_map_.find(ykey);
        if (idle_it != ycbcr_shadow_idle_map_.end() && idle_it->second->second) {
            ycbcr_shadow_idle_lru_.splice(ycbcr_shadow_idle_lru_.begin(), ycbcr_shadow_idle_lru_, idle_it->second);
            cached_sbo = idle_it->second->second;
        }
        if (!cached_sbo) {
            auto act_it = ycbcr_shadow_active_.find(ykey);
            if (act_it != ycbcr_shadow_active_.end()) {
                if (auto live = act_it->second.lock()) {
                    cached_sbo = std::move(live);
                } else {
                    ycbcr_shadow_active_.erase(act_it);
                }
            }
        }
    }

    if (cached_sbo) {
        note_ycbcr_cache_hit();
        auto ysrc = std::make_shared<NmMaliTexture::YcbcrSource>();
        ysrc->spec = ycbcr_spec;
        ysrc->matrix = matrix;
        ysrc->full_range = full_range;
        ysrc->lock_planes = std::move(lock_planes);
        ysrc->unlock_planes = std::move(unlock_planes);
        ysrc->owner_guard = std::move(owner_guard);
        ysrc->shadow_bo = cached_sbo;

        auto tex = std::make_shared<NmMaliTexture>(
            shared_from_this(), desc, cached_sbo->bo, false /* owned by NmYcbcrShadowBo */,
            0u, cached_sbo->layout_ex.mips[0].row_stride_bytes, 0u, 0u,
            nullptr, 0u, 0u, false /* is_shadow_alias */,
            NM_MALI_CSF_TILING_LINEAR, false);
        tex->set_layout_ex(cached_sbo->layout_ex);
        tex->configure_iosurface(iosurface_id, 0u, std::move(seed_reader), false);
        tex->attach_ycbcr_source(std::move(ysrc));
        /* O(1) skip if seed unchanged; in-place BO reuse & re-convert if seed bumped! */
        (void)tex->sync_ycbcr_if_dirty(false);
        note_iosurface_import();
        note_planar_iosurface_import();
        note_ycbcr_texture();
        return tex;
    }

    NmMaliCsfImageLayoutEx ex{};
    if (nm_mali_csf_query_image_layout_ex(desc.format, desc.tex_dim, desc.width, desc.height, 1u,
                                          1u, 1u, 1u, NM_MALI_CSF_TILING_LINEAR, &ex) != NM_MALI_CSF_OK) {
        err = "newTextureFromYCbCrIOSurface: unsupported backing layout";
        return nullptr;
    }
    const uint64_t bo_bytes = align_up_u64(ex.total_bytes, 4096u);
    NmGpuAllocation bo{};
    if (!alloc_bo_uninit_with_oom_retry(bo_bytes, 4096u, bo) || !bo.cpu_ptr) {
        err = "newTextureFromYCbCrIOSurface: failed to allocate RGB backing BO";
        return nullptr;
    }
    note_alloc_bytes(bo.size_bytes);

    auto sbo = std::make_shared<NmMaliTexture::NmYcbcrShadowBo>();
    sbo->backend = backend_;
    sbo->dev_weak = weak_from_this();
    sbo->bo = bo;
    sbo->layout_ex = ex;
    sbo->iosurface_id = iosurface_id;

    auto ysrc = std::make_shared<NmMaliTexture::YcbcrSource>();
    ysrc->spec = ycbcr_spec;
    ysrc->matrix = matrix;
    ysrc->full_range = full_range;
    ysrc->lock_planes = std::move(lock_planes);
    ysrc->unlock_planes = std::move(unlock_planes);
    ysrc->owner_guard = std::move(owner_guard);
    ysrc->shadow_bo = sbo;

    auto tex = std::make_shared<NmMaliTexture>(
        shared_from_this(), desc, sbo->bo, false /* owned by NmYcbcrShadowBo */,
        0u, ex.mips[0].row_stride_bytes, 0u, 0u,
        nullptr, 0u, 0u, false /* is_shadow_alias */,
        NM_MALI_CSF_TILING_LINEAR, false);
    tex->set_layout_ex(ex);
    tex->configure_iosurface(iosurface_id, 0u /* private BO: no host alias flush */,
                             std::move(seed_reader), false);
    tex->attach_ycbcr_source(std::move(ysrc));
    if (!tex->sync_ycbcr_if_dirty(true)) {
        err = "newTextureFromYCbCrIOSurface: initial YCbCr plane conversion failed";
        return nullptr;
    }

    if (iosurface_id != 0u) {
        std::vector<std::shared_ptr<NmMaliTexture::NmYcbcrShadowBo>> evicted;
        {
            std::lock_guard<std::mutex> lk(ycbcr_cache_mu_);
            ycbcr_shadow_active_[ykey] = sbo;
            if (sbo->bo.size_bytes <= kYcbcrIdleMaxBytes) {
                auto old_idle = ycbcr_shadow_idle_map_.find(ykey);
                if (old_idle != ycbcr_shadow_idle_map_.end()) {
                    ycbcr_shadow_idle_bytes_ -= old_idle->second->second->bo.size_bytes;
                    evicted.push_back(std::move(old_idle->second->second));
                    ycbcr_shadow_idle_lru_.erase(old_idle->second);
                    ycbcr_shadow_idle_map_.erase(old_idle);
                }
                while (!ycbcr_shadow_idle_lru_.empty() &&
                       (ycbcr_shadow_idle_lru_.size() >= kYcbcrIdleMaxEntries ||
                        ycbcr_shadow_idle_bytes_ + sbo->bo.size_bytes > kYcbcrIdleMaxBytes)) {
                    auto last = std::prev(ycbcr_shadow_idle_lru_.end());
                    ycbcr_shadow_idle_bytes_ -= last->second->bo.size_bytes;
                    evicted.push_back(std::move(last->second));
                    ycbcr_shadow_idle_map_.erase(last->first);
                    ycbcr_shadow_idle_lru_.erase(last);
                }
                ycbcr_shadow_idle_lru_.emplace_front(ykey, sbo);
                ycbcr_shadow_idle_map_[ykey] = ycbcr_shadow_idle_lru_.begin();
                ycbcr_shadow_idle_bytes_ += sbo->bo.size_bytes;
            }
            if (ycbcr_shadow_active_.size() > 512u) {
                for (auto it = ycbcr_shadow_active_.begin(); it != ycbcr_shadow_active_.end();) {
                    if (it->second.expired()) it = ycbcr_shadow_active_.erase(it);
                    else ++it;
                }
            }
        }
        evicted.clear();
    }

    note_iosurface_import();
    note_planar_iosurface_import();
    note_ycbcr_texture();
    return tex;
}

std::shared_ptr<NmMaliTexture> NmMaliDevice::new_texture_from_iosurface_planar(
    const NmTextureDescriptor &in_desc,
    void *root_base_ptr,
    uint64_t total_alloc_size,
    uint64_t plane_offset,
    uint32_t bytes_per_row,
    uint32_t iosurface_id,
    std::function<uint32_t()> seed_reader,
    bool is_scanout,
    std::string &err,
    std::shared_ptr<void> owner_guard,
    uint32_t surface_plane_width,
    uint32_t surface_plane_height) {
    NmTextureDescriptor desc = normalize_tex_desc(in_desc);
    if (!root_base_ptr || desc.width == 0u || desc.height == 0u ||
        bytes_per_row == 0u || total_alloc_size == 0u) {
        err = "newTextureFromIOSurface: invalid arguments";
        return nullptr;
    }
    if (desc.rotation > 3u) {
        err = "newTextureFromIOSurface: unsupported rotation";
        return nullptr;
    }
    if (desc.rotation != 0u &&
        (desc.tex_dim != NM_MALI_CSF_TEX_2D || desc.mipmap_levels != 1u ||
         desc.array_length != 1u || desc.sample_count != 1u ||
         is_dual_plane_ds(desc.format) || nm_mali_csf_format_is_compressed(desc.format))) {
        err = "newTextureFromIOSurface: rotated IOSurface requires 2D single-mip linear format";
        return nullptr;
    }
    const uint32_t bpp = nm_mali_csf_format_bpp(desc.format);
    if (bpp == 0u) {
        err = "newTextureFromIOSurface: unsupported format";
        return nullptr;
    }
    if (plane_offset >= total_alloc_size) {
        err = "newTextureFromIOSurface: plane_offset exceeds allocSize";
        return nullptr;
    }
    const uint64_t avail_plane_bytes = total_alloc_size - plane_offset;

    /* Wave 2.9q: Strict physical-plane bounds validation (transposed for rotation 1/3)!
     * Prevents BOTH import_bytes inflation past IOSurfaceGetAllocSize AND sync_shadow_in/out SIGSEGV! */
    const bool transposed = (desc.rotation == 1u || desc.rotation == 3u);
    const uint32_t phys_w = transposed ? desc.height : desc.width;
    const uint32_t phys_h = transposed ? desc.width : desc.height;
    if ((surface_plane_width > 0u && phys_w > surface_plane_width) ||
        (surface_plane_height > 0u && phys_h > surface_plane_height)) {
        err = "newTextureFromIOSurface: descriptor exceeds IOSurface plane dimensions";
        return nullptr;
    }
    const uint64_t phys_row_bytes = uint64_t(phys_w) * uint64_t(bpp);
    const uint64_t tex_row_bytes = uint64_t(desc.width) * uint64_t(bpp);
    if (phys_row_bytes == 0u || tex_row_bytes == 0u ||
        tex_row_bytes > (UINT32_MAX - 64u) ||
        uint64_t(bytes_per_row) < phys_row_bytes) {
        err = "newTextureFromIOSurface: bytesPerRow smaller than physical row bytes";
        return nullptr;
    }
    const uint64_t min_plane_bytes =
        (phys_h > 1u ? uint64_t(bytes_per_row) * uint64_t(phys_h - 1u) : 0u) + phys_row_bytes;
    if (min_plane_bytes > avail_plane_bytes) {
        err = "newTextureFromIOSurface: plane span exceeds IOSurface allocSize";
        return nullptr;
    }

    const uintptr_t root_addr = reinterpret_cast<uintptr_t>(root_base_ptr);
    const uintptr_t page_base = root_addr & ~uintptr_t(4095u);
    const uint64_t root_page_off = static_cast<uint64_t>(root_addr - page_base);
    if (root_page_off > UINT64_MAX - total_alloc_size ||
        root_page_off + total_alloc_size > UINT64_MAX - 4095u) {
        err = "newTextureFromIOSurface: allocation size overflow";
        return nullptr;
    }
    const uint64_t eff_plane_off = root_page_off + plane_offset;
    const uintptr_t plane_addr = root_addr + static_cast<uintptr_t>(plane_offset);
    /* NEVER inflate import_bytes past total_alloc_size (prevents BO_IMPORT on unmapped trailing pages)! */
    const uint64_t import_bytes = align_up_u64(root_page_off + total_alloc_size, 4096u);
    const bool need_writable = desc.render_target || desc.shader_write;
    const bool seed_tracked = static_cast<bool>(seed_reader);

    /* Helper: shared zero-copy root-base BO import with active weak_ptr + 192 MiB idle LRU */
    auto acquire_or_import_bo = [&](bool &out_cache_hit) -> std::shared_ptr<NmImportedIosurfaceBo> {
        out_cache_hit = false;
        const IosurfaceBoKey key{iosurface_id, static_cast<uint64_t>(page_base), import_bytes};
        if (iosurface_id != 0u) {
            std::lock_guard<std::mutex> lk(iosurf_bo_mu_);
            auto idle_it = iosurf_bo_idle_map_.find(key);
            if (idle_it != iosurf_bo_idle_map_.end()) {
                const auto &cand = idle_it->second->second;
                if (cand && (!need_writable || cand->writable) && (seed_tracked || !cand->seed_tracked)) {
                    iosurf_bo_idle_lru_.splice(iosurf_bo_idle_lru_.begin(), iosurf_bo_idle_lru_, idle_it->second);
                    out_cache_hit = true;
                    return cand;
                }
            }
            auto act_it = iosurf_bo_active_.find(key);
            if (act_it != iosurf_bo_active_.end()) {
                auto cand = act_it->second.lock();
                if (cand && (!need_writable || cand->writable) && (seed_tracked || !cand->seed_tracked)) {
                    out_cache_hit = true;
                    return cand;
                } else if (!cand) {
                    iosurf_bo_active_.erase(act_it);
                }
            }
        }

        NmGpuAllocation bo{};
        bool imp_ok = backend_->import_host_bo_ex(reinterpret_cast<void *>(page_base), import_bytes,
                                                  !need_writable, seed_tracked, bo);
        if (!imp_ok && purge_idle_iosurface_bo_cache()) {
            imp_ok = backend_->import_host_bo_ex(reinterpret_cast<void *>(page_base), import_bytes,
                                                 !need_writable, seed_tracked, bo);
        }
        if (!imp_ok) return nullptr;

        note_alloc_bytes(bo.size_bytes);
        auto holder = std::make_shared<NmImportedIosurfaceBo>();
        holder->backend = backend_;
        holder->dev_weak = weak_from_this();
        holder->bo = bo;
        holder->iosurface_id = iosurface_id;
        holder->host_alias_va = static_cast<uint64_t>(page_base);
        holder->writable = need_writable;
        holder->seed_tracked = seed_tracked;
        holder->owner_guard = owner_guard;

        if (iosurface_id != 0u) {
            std::vector<std::shared_ptr<NmImportedIosurfaceBo>> evicted;
            {
                std::lock_guard<std::mutex> lk(iosurf_bo_mu_);
                iosurf_bo_active_[key] = holder;
                if (owner_guard && bo.size_bytes <= iosurf_idle_max_bytes_) {
                    auto old_idle = iosurf_bo_idle_map_.find(key);
                    if (old_idle != iosurf_bo_idle_map_.end()) {
                        iosurf_bo_idle_bytes_ -= old_idle->second->second->bo.size_bytes;
                        evicted.push_back(std::move(old_idle->second->second));
                        iosurf_bo_idle_lru_.erase(old_idle->second);
                        iosurf_bo_idle_map_.erase(old_idle);
                    }
                    while (!iosurf_bo_idle_lru_.empty() &&
                           (iosurf_bo_idle_lru_.size() >= iosurf_idle_max_entries_ ||
                            iosurf_bo_idle_bytes_ + bo.size_bytes > iosurf_idle_max_bytes_)) {
                        auto last = std::prev(iosurf_bo_idle_lru_.end());
                        iosurf_bo_idle_bytes_ -= last->second->bo.size_bytes;
                        evicted.push_back(std::move(last->second));
                        iosurf_bo_idle_map_.erase(last->first);
                        iosurf_bo_idle_lru_.erase(last);
                    }
                    iosurf_bo_idle_lru_.emplace_front(key, holder);
                    iosurf_bo_idle_map_[key] = iosurf_bo_idle_lru_.begin();
                    iosurf_bo_idle_bytes_ += bo.size_bytes;
                }
                if (iosurf_bo_active_.size() > 512u) {
                    for (auto it = iosurf_bo_active_.begin(); it != iosurf_bo_active_.end();) {
                        if (it->second.expired()) it = iosurf_bo_active_.erase(it);
                        else ++it;
                    }
                }
            }
            /* Drop evicted holders OUTSIDE iosurf_bo_mu_ so free_bo never nests locks! */
            evicted.clear();
        }
        return holder;
    };

    /* Unrotated (rotation == 0): Phase 6 P6-1 + Wave 2.4/2.5 zero-copy import fast path! */
    if (desc.rotation == 0u && (plane_addr & 63u) == 0u && (bytes_per_row & 63u) == 0u) {
        bool cache_hit = false;
        if (auto holder = acquire_or_import_bo(cache_hit)) {
            if (cache_hit) iosurface_bo_cache_hits_.fetch_add(1u, std::memory_order_relaxed);
            note_iosurface_import();
            if (plane_offset > 0u) note_planar_iosurface_import();
            const NmGpuAllocation bo = holder->bo;
            auto tex = std::make_shared<NmMaliTexture>(
                shared_from_this(), desc, bo, false /* lifetime owned by holder */,
                eff_plane_off, bytes_per_row, 0u, 0u,
                nullptr, 0u, 0u, false,
                NM_MALI_CSF_TILING_LINEAR, false);
            tex->attach_iosurface_bo_holder(std::move(holder));
            tex->configure_iosurface(iosurface_id, static_cast<uint64_t>(page_base),
                                     std::move(seed_reader), is_scanout);
            return tex;
        }
    }

    /* Aligned 64B linear shadow BO for unaligned strides OR rotated IOSurfaces (rotation 1/2/3)! */
    const uint32_t aligned_stride = align_up_u32(static_cast<uint32_t>(tex_row_bytes), 64u);
    const uint64_t shadow_size = align_up_u64(uint64_t(aligned_stride) * uint64_t(desc.height), 4096u);
    NmGpuAllocation shadow_bo{};
    if (!alloc_bo_uninit_with_oom_retry(shadow_size, 4096u, shadow_bo)) {
        err = "newTextureFromIOSurface: failed to allocate 64B-aligned shadow BO";
        return nullptr;
    }
    note_alloc_bytes(shadow_bo.size_bytes);

    /* Wave 2.9q: For rotated 4B/px IOSurfaces (e.g. QuartzCore Portrait 2136x3200 on 3200x2136 BGRA8),
     * also zero-copy import the physical IOSurface so Mali Valhall G925 executes the 2D rotate blit
     * directly in-batch (<1 ms) with full DPU RCH9 scanout fencing & COHERENCY_NONE cache sync! */
    std::shared_ptr<NmMaliTexture::NmRotatedPhysState> rot_state;
    if (desc.rotation != 0u && bpp == 4u && (eff_plane_off & 3u) == 0u && (bytes_per_row & 3u) == 0u) {
        bool cache_hit = false;
        if (auto phys_holder = acquire_or_import_bo(cache_hit)) {
            if (cache_hit) iosurface_bo_cache_hits_.fetch_add(1u, std::memory_order_relaxed);
            rot_state = std::make_shared<NmMaliTexture::NmRotatedPhysState>();
            rot_state->phys_bo = std::move(phys_holder);
            rot_state->phys_plane_offset = eff_plane_off;
            rot_state->phys_bpr = bytes_per_row;
            rot_state->phys_w = phys_w;
            rot_state->phys_h = phys_h;
            rot_state->phys_avail_bytes = avail_plane_bytes;
            rot_state->needs_in.store(true, std::memory_order_release);
        }
    }

    note_iosurface_import();
    if (plane_offset > 0u) note_planar_iosurface_import();
    note_shadow_iosurface_fallback();
    auto tex = std::make_shared<NmMaliTexture>(
        shared_from_this(), desc, shadow_bo, true,
        0u, aligned_stride, 0u, 0u,
        nullptr, 0u, 0u, true /* is_shadow_alias */,
        NM_MALI_CSF_TILING_LINEAR, false);
    tex->set_shadow_host_surface(reinterpret_cast<uint8_t *>(plane_addr), bytes_per_row, avail_plane_bytes);
    if (rot_state) {
        tex->set_rotated_phys_state(std::move(rot_state));
        tex->configure_iosurface(iosurface_id, static_cast<uint64_t>(page_base),
                                 std::move(seed_reader), is_scanout);
        /* Lazy GPU rot_in: skip eager 27 MB CPU copy on wrap (0 ms on Clear/DontCare render passes)! */
    } else {
        tex->configure_iosurface(iosurface_id, 0u /* CPU shadow uses bounds-safe memcpy + dcache flush */,
                                 std::move(seed_reader), false);
        tex->sync_shadow_in();
    }
    return tex;
}

std::shared_ptr<NmMaliHeap> NmMaliDevice::new_heap(uint64_t size, NmStorageMode storage_mode, std::string &err) {
    if (size == 0u || size > max_buffer_length()) {
        err = "newHeap: invalid heap size";
        return nullptr;
    }
    const uint64_t aligned = align_up_u64(size, 4096u);
    NmGpuAllocation bo{};
    if (!backend_->alloc_bo(aligned, 4096u, false, bo)) {
        err = "newHeap: backend alloc_bo failed";
        return nullptr;
    }
    return std::make_shared<NmMaliHeap>(shared_from_this(), bo, storage_mode);
}

std::shared_ptr<NmMaliFence> NmMaliDevice::new_fence() {
    return std::make_shared<NmMaliFence>(next_fence_id_.fetch_add(1u));
}

std::shared_ptr<NmMaliEvent> NmMaliDevice::new_event() {
    return std::make_shared<NmMaliEvent>();
}

std::shared_ptr<NmMaliSharedEvent> NmMaliDevice::new_shared_event() {
    return std::make_shared<NmMaliSharedEvent>();
}

std::shared_ptr<NmMaliSampler> NmMaliDevice::new_sampler(const NmSamplerDescriptor &desc) {
    auto s = std::make_shared<NmMaliSampler>();
    s->desc = desc;
    s->dev_weak = weak_from_this();
    return s;
}

std::shared_ptr<NmMaliDepthStencilState> NmMaliDevice::new_depth_stencil_state(
    const NmMaliCsfDepthStencilState &desc) {
    auto d = std::make_shared<NmMaliDepthStencilState>();
    d->csf = desc;
    (void)nm_mali_csf_bake_depth_stencil(&desc, &d->baked);
    return d;
}

void NmMaliDevice::heap_texture_size_and_align(const NmTextureDescriptor &desc,
                                               uint64_t &out_size, uint64_t &out_align) const {
    out_align = 4096u;
    if (desc.storage_mode == NmStorageMode::Memoryless) {
        out_size = 0u;
        return;
    }
    if (should_use_afbc(desc)) {
        NmMaliCsfImageLayoutInfo li{};
        if (nm_mali_csf_query_image_layout(desc.format, desc.width, desc.height,
                                           NM_MALI_CSF_TILING_AFBC_16X16, &li) == NM_MALI_CSF_OK) {
            out_size = align_up_u64(li.total_bytes, 4096u);
            return;
        }
    }
    out_size = std::max<uint64_t>(4096u, estimate_dram_bytes_if_backed(desc));
}

void NmMaliDevice::heap_buffer_size_and_align(uint64_t length,
                                              uint64_t &out_size, uint64_t &out_align) const {
    out_align = 256u;
    out_size = align_up_u64(length ? length : 64u, 256u);
}

std::shared_ptr<NmMaliLibrary> NmMaliDevice::new_library_with_air_bytes(
    const void *bytes, size_t size, std::string &err) {
    if (!bytes || size < 4u) {
        err = "newLibraryWithData: empty or invalid AIR/MTLB payload";
        return nullptr;
    }
    auto lib = std::make_shared<NmMaliLibrary>();
    lib->raw_air_bytes.assign(static_cast<const uint8_t *>(bytes),
                              static_cast<const uint8_t *>(bytes) + size);
    nm_sha256(lib->raw_air_bytes.data(), lib->raw_air_bytes.size(), lib->raw_air_sha256);
    lib->has_raw_air_sha256 = true;
    std::string inspect_err;
    (void)nm_mali_inspect_air_library(lib->raw_air_bytes.data(), lib->raw_air_bytes.size(),
                                      lib->inspected_functions, inspect_err);
    lib->inspected_func_index.reserve(lib->inspected_functions.size());
    for (size_t i = 0u; i < lib->inspected_functions.size(); ++i) {
        lib->inspected_func_index.emplace(lib->inspected_functions[i].name, i);
    }
    return lib;
}

std::shared_ptr<NmMaliLibrary> NmMaliDevice::new_library_with_prebuilt(
    std::vector<NmMaliLibrary::PrebuiltEntry> entries) {
    auto lib = std::make_shared<NmMaliLibrary>();
    lib->prebuilt_entries = std::move(entries);
    return lib;
}

bool NmMaliDevice::alloc_exec_code_region(uint64_t code_bytes,
                                          std::shared_ptr<NmExecCodeSlab> &out_slab,
                                          uint64_t &out_offset) {
    const uint64_t sub_sz = align_up_u64(code_bytes, 64u);
    const uint64_t need_tail = std::max<uint64_t>(4096u, sub_sz);
    std::lock_guard<std::mutex> lk(exec_slab_mu_);
    if (cur_exec_slab_ && cur_exec_slab_->bo.handle != 0u) {
        const uint64_t off = align_up_u64(cur_exec_slab_->used, 64u);
        if (off <= cur_exec_slab_->bo.size_bytes &&
            need_tail <= cur_exec_slab_->bo.size_bytes - off) {
            cur_exec_slab_->used = off + sub_sz;
            out_slab = cur_exec_slab_;
            out_offset = off;
            return true;
        }
    }
    const uint64_t slab_bytes = std::max<uint64_t>(1024u * 1024u, align_up_u64(need_tail, 4096u));
    NmGpuAllocation new_bo{};
    if (!backend_->alloc_bo(slab_bytes, 4096u, true /* executable */, new_bo)) {
        return false;
    }
    auto slab = std::make_shared<NmExecCodeSlab>();
    slab->backend = backend_;
    slab->dev_weak = weak_from_this();
    slab->bo = new_bo;
    slab->used = sub_sz;
    note_alloc_bytes(new_bo.size_bytes);
    if (slab_bytes == 1024u * 1024u) {
        cur_exec_slab_ = slab;
    }
    out_slab = std::move(slab);
    out_offset = 0u;
    return true;
}

bool NmMaliDevice::alloc_desc_slab_region(uint64_t desc_bytes,
                                          std::shared_ptr<NmDescSlab> &out_slab,
                                          uint64_t &out_offset) {
    const uint64_t sub_sz = align_up_u64(desc_bytes, 64u);
    std::lock_guard<std::mutex> lk(desc_slab_mu_);
    if (cur_desc_slab_ && cur_desc_slab_->bo.handle != 0u) {
        const uint64_t off = align_up_u64(cur_desc_slab_->used, 64u);
        if (off <= cur_desc_slab_->bo.size_bytes &&
            sub_sz <= cur_desc_slab_->bo.size_bytes - off) {
            cur_desc_slab_->used = off + sub_sz;
            out_slab = cur_desc_slab_;
            out_offset = off;
            return true;
        }
    }
    const uint64_t slab_bytes = std::max<uint64_t>(256u * 1024u, align_up_u64(sub_sz, 4096u));
    NmGpuAllocation new_bo{};
    if (!backend_->alloc_bo(slab_bytes, 4096u, false /* data */, new_bo) || !new_bo.cpu_ptr) {
        if (new_bo.handle) backend_->free_bo(new_bo);
        return false;
    }
    auto slab = std::make_shared<NmDescSlab>();
    slab->backend = backend_;
    slab->dev_weak = weak_from_this();
    slab->bo = new_bo;
    slab->used = sub_sz;
    note_alloc_bytes(new_bo.size_bytes);
    if (slab_bytes == 256u * 1024u) {
        cur_desc_slab_ = slab;
    }
    out_slab = std::move(slab);
    out_offset = 0u;
    return true;
}

std::shared_ptr<NmUploadedShaderBo> NmMaliDevice::compile_and_upload_fn(
    const NmMaliFunction &fn,
    const NmMaliCompileOptions &opts,
    NmValhallCacheLookupSource &out_src,
    std::string &err) {
    if (!fn.library) {
        err = "compile_and_upload_fn: null library";
        return nullptr;
    }
    NmMaliCompileOptions eff_opts = opts;
    eff_opts.gpu_id = backend_->hw_props().gpu_id;
    eff_opts.gpu_variant = backend_->hw_props().gpu_variant;
    eff_opts.core_count = backend_->hw_props().core_count;
    eff_opts.capture_disasm = false;
    eff_opts.capture_stats = false;
    for (const auto &kv : fn.func_constants) {
        eff_opts.air_opts.func_constants[kv.first] = kv.second;
    }
    for (const auto &nfc : fn.named_func_constants) {
        eff_opts.named_func_constants.push_back(nfc);
    }

    std::string fast_key_hex;
    if (fn.prebuilt_index < 0 && !fn.library->raw_air_bytes.empty() && fn.library->has_raw_air_sha256) {
        const NmValhallCacheKey fast_key = nm_valhall_make_cache_key(
            nm_valhall_key_input_from_hash(fn.library->raw_air_sha256, fn.entry_name, eff_opts));
        fast_key_hex = fast_key.hex;
        std::lock_guard<std::mutex> lk(uploaded_shader_mu_);
        auto it = uploaded_shaders_.find(fast_key_hex);
        if (it != uploaded_shaders_.end() && it->second) {
            out_src = NmValhallCacheLookupSource::MemoryHit;
            shader_hits_mem_.fetch_add(1u);
            return it->second;
        }
    }

    auto run_compile = [&](const NmMaliCompileOptions &co) -> NmMaliCompileResult {
        if (fn.prebuilt_index >= 0 &&
            static_cast<size_t>(fn.prebuilt_index) < fn.library->prebuilt_entries.size()) {
            const auto &e = fn.library->prebuilt_entries[static_cast<size_t>(fn.prebuilt_index)];
            return cache_.compile_or_load_module(e.mod, e.ep, co, &out_src);
        }
        if (!fn.library->raw_air_bytes.empty()) {
            if (fn.library->has_raw_air_sha256) {
                return cache_.compile_or_load_bytes_with_hash(fn.library->raw_air_bytes.data(),
                                                              fn.library->raw_air_bytes.size(),
                                                              fn.library->raw_air_sha256,
                                                              fn.entry_name, co, &out_src);
            }
            return cache_.compile_or_load_bytes(fn.library->raw_air_bytes.data(),
                                                fn.library->raw_air_bytes.size(),
                                                fn.entry_name, co, &out_src);
        }
        NmMaliCompileResult fail{};
        fail.status = NM_MALI_ERR_INVALID_ARG;
        fail.error_detail = "compile_and_upload_fn: function has neither prebuilt module nor AIR bytes";
        return fail;
    };

    NmMaliCompileResult comp = run_compile(eff_opts);
    if (comp.status == NM_MALI_ERR_AIR_LOWER_FAILED && !eff_opts.zero_unspecified_func_constants) {
        eff_opts.zero_unspecified_func_constants = true;
        comp = run_compile(eff_opts);
    }

    if (comp.status != NM_MALI_OK || comp.valhall_bytes.empty()) {
        err = comp.error_detail.empty() ? "Valhall v13 compilation failed" : comp.error_detail;
        return nullptr;
    }
    if (out_src == NmValhallCacheLookupSource::Miss) shader_compiles_cold_.fetch_add(1u);
    else if (out_src == NmValhallCacheLookupSource::MemoryHit) shader_hits_mem_.fetch_add(1u);
    else shader_hits_disk_.fetch_add(1u);

    std::shared_ptr<NmExecCodeSlab> exec_slab;
    uint64_t code_off = 0u;
    if (!alloc_exec_code_region(comp.valhall_bytes.size(), exec_slab, code_off)) {
        err = "compile_and_upload_fn: failed to allocate EXEC shader BO";
        return nullptr;
    }

    NmMaliGpuArena sh_arena{};
    if (nm_mali_arena_init(&sh_arena,
                           exec_slab->bo.cpu_ptr + code_off,
                           exec_slab->bo.gpu_va + code_off,
                           exec_slab->bo.size_bytes - code_off) != NM_MALI_CSF_OK) {
        err = "compile_and_upload_fn: shader arena init failed";
        return nullptr;
    }
    UploadedShader uploaded{};
    if (upload_compiled_shader(&sh_arena, comp, uploaded) != NM_MALI_CSF_OK) {
        err = "compile_and_upload_fn: upload_compiled_shader failed";
        return nullptr;
    }
    (void)backend_->sync_cpu_to_gpu(exec_slab->bo, code_off, comp.valhall_bytes.size());

    auto bo_obj = std::make_shared<NmUploadedShaderBo>();
    bo_obj->dev_weak = weak_from_this();
    bo_obj->exec_slab = std::move(exec_slab);
    bo_obj->code_bo = bo_obj->exec_slab->bo;
    bo_obj->code_bo.gpu_va += code_off;
    bo_obj->code_bo.cpu_ptr = bo_obj->exec_slab->bo.cpu_ptr ? (bo_obj->exec_slab->bo.cpu_ptr + code_off) : nullptr;
    bo_obj->code_bo.size_bytes = comp.valhall_bytes.size();
    bo_obj->code_bo.external = true;
    bo_obj->fau_imms = std::move(uploaded.fau_imms_storage);
    bo_obj->inline_samplers = std::move(uploaded.inline_samplers_storage);
    bo_obj->varying_layout_bytes = std::move(comp.reflection.varying_layout_bytes);
    bo_obj->vs_output_tags = std::move(comp.reflection.vs_output_tags);
    for (int ri = 0; ri < 8; ++ri) {
        bo_obj->fs_blend_src_type[ri] = comp.reflection.fs_blend_src_type[ri];
    }
    bo_obj->fs_blend_src1_type = comp.reflection.fs_blend_src1_type;
    bo_obj->storage_tex_mask[0] = comp.reflection.storage_tex_mask[0];
    bo_obj->storage_tex_mask[1] = comp.reflection.storage_tex_mask[1];
    bo_obj->sampled_tex_mask[0] = comp.reflection.sampled_tex_mask[0];
    bo_obj->sampled_tex_mask[1] = comp.reflection.sampled_tex_mask[1];
    bo_obj->cube_txf_tex_mask[0] = comp.reflection.cube_txf_tex_mask[0];
    bo_obj->cube_txf_tex_mask[1] = comp.reflection.cube_txf_tex_mask[1];
    bo_obj->vs_clip_distance_array_size = comp.reflection.vs_clip_distance_array_size;
    bo_obj->debug_name = fn.entry_name;
    bo_obj->desc = uploaded.desc;
    bo_obj->desc.fau_imms = bo_obj->fau_imms.empty() ? nullptr : bo_obj->fau_imms.data();
    bo_obj->desc.inline_samplers = bo_obj->inline_samplers.empty() ? nullptr : bo_obj->inline_samplers.data();
    bo_obj->desc.inline_sampler_count = static_cast<uint32_t>(bo_obj->inline_samplers.size());
    if (!fast_key_hex.empty()) {
        std::lock_guard<std::mutex> lk(uploaded_shader_mu_);
        if (uploaded_shaders_.size() >= 2048u) uploaded_shaders_.clear();
        uploaded_shaders_[fast_key_hex] = bo_obj;
    }
    return bo_obj;
}

bool NmMaliDevice::attach_linked_functions(
    const std::vector<std::shared_ptr<NmMaliFunction>> &linked_fns,
    NmMaliCompileOptions &opts,
    std::string &err) {
    for (const auto &lf : linked_fns) {
        if (!lf || !lf->library) continue;
        std::shared_ptr<nm::air::AirModule> mod;
        std::string actual_entry;
        std::unordered_map<uint32_t, nm::air::FuncConstBinding> resolved_fcs = lf->func_constants;
        uint8_t bc_sha[32] = {};
        if (lf->prebuilt_index >= 0 &&
            static_cast<size_t>(lf->prebuilt_index) < lf->library->prebuilt_entries.size()) {
            const auto &e = lf->library->prebuilt_entries[static_cast<size_t>(lf->prebuilt_index)];
            mod = std::make_shared<nm::air::AirModule>(e.mod);
            actual_entry = e.ep.func_name;
            nm_sha256(actual_entry.data(), actual_entry.size(), bc_sha);
        } else if (!lf->library->raw_air_bytes.empty()) {
            std::string lf_cache_key;
            if (lf->library->has_raw_air_sha256) {
                NmMaliCompileOptions fc_opts{};
                fc_opts.air_opts.func_constants = lf->func_constants;
                fc_opts.named_func_constants = lf->named_func_constants;
                const NmValhallCacheKey k = nm_valhall_make_cache_key(
                    nm_valhall_key_input_from_hash(lf->library->raw_air_sha256, lf->entry_name, fc_opts));
                lf_cache_key = k.hex;
                std::lock_guard<std::mutex> lk(linked_fn_mu_);
                auto it = linked_fn_cache_.find(lf_cache_key);
                if (it != linked_fn_cache_.end() && it->second.mod) {
                    mod = it->second.mod;
                    actual_entry = it->second.actual_entry;
                    resolved_fcs = it->second.resolved_fcs;
                    std::memcpy(bc_sha, it->second.bc_sha, 32u);
                }
            }
            if (!mod) {
                if (!nm_mali_parse_air_linked_function(
                        lf->library->raw_air_bytes.data(), lf->library->raw_air_bytes.size(),
                        lf->entry_name, lf->func_constants, lf->named_func_constants,
                        mod, actual_entry, resolved_fcs, bc_sha, err)) {
                    return false;
                }
                if (!lf_cache_key.empty() && mod) {
                    std::lock_guard<std::mutex> lk(linked_fn_mu_);
                    if (linked_fn_cache_.size() >= 512u) linked_fn_cache_.clear();
                    CachedLinkedFn clf{};
                    clf.mod = mod;
                    clf.actual_entry = actual_entry;
                    clf.resolved_fcs = resolved_fcs;
                    std::memcpy(clf.bc_sha, bc_sha, 32u);
                    linked_fn_cache_[lf_cache_key] = std::move(clf);
                }
            }
        } else {
            err = "linkedFunction: empty library for " + lf->entry_name;
            return false;
        }

        nm::air::LinkedFunctionTarget target{};
        target.module = std::move(mod);
        target.entry_name = actual_entry;
        target.func_constants = resolved_fcs;

        auto insert_key = [&](const std::string &key) {
            if (key.empty()) return;
            opts.air_opts.linked_functions[key] = target;
            NmLinkedFunctionCacheEntry ce{};
            ce.symbol_key = key;
            ce.entry_name = actual_entry;
            std::memcpy(ce.bitcode_sha256, bc_sha, 32u);
            for (const auto &kv : resolved_fcs) ce.func_constants.push_back(kv.second);
            opts.linked_function_hashes.push_back(std::move(ce));
        };

        const std::string exp_name = lf->export_name();
        insert_key(exp_name);
        insert_key(exp_name + ".MTL_VISIBLE_FN_REF");
        if (lf->entry_name != exp_name) {
            insert_key(lf->entry_name);
            insert_key(lf->entry_name + ".MTL_VISIBLE_FN_REF");
        }
        if (actual_entry != exp_name && actual_entry != lf->entry_name) insert_key(actual_entry);
        const std::string base = nm::air::extract_itanium_base_name(actual_entry);
        if (!base.empty() && base != exp_name && base != lf->entry_name && base != actual_entry) insert_key(base);
    }
    return true;
}

std::shared_ptr<NmMaliComputePipeline> NmMaliDevice::new_compute_pipeline(
    const std::shared_ptr<NmMaliFunction> &fn,
    const NmMaliCompileOptions &opts,
    std::string &err) {
    return new_compute_pipeline(fn, {}, opts, err);
}

namespace {

void append_pod(std::string &k, const void *p, size_t n) {
    k.append(static_cast<const char *>(p), n);
}

void append_fn_identity(std::string &k, const NmMaliFunction *fn) {
    if (!fn || !fn->library) {
        const uint8_t z = 0u;
        append_pod(k, &z, 1u);
        return;
    }
    const uint8_t one = 1u;
    append_pod(k, &one, 1u);
    if (fn->prebuilt_index >= 0) {
        const uint8_t tag = 2u;
        const uint64_t uid = fn->library->library_uid;
        append_pod(k, &tag, 1u);
        append_pod(k, &uid, sizeof(uid));
        append_pod(k, &fn->prebuilt_index, sizeof(fn->prebuilt_index));
    } else if (fn->library->has_raw_air_sha256) {
        const uint8_t tag = 1u;
        append_pod(k, &tag, 1u);
        append_pod(k, fn->library->raw_air_sha256, 32u);
    } else {
        const uint8_t tag = 3u;
        const uint64_t uid = fn->library->library_uid;
        append_pod(k, &tag, 1u);
        append_pod(k, &uid, sizeof(uid));
    }
    const uint32_t elen = static_cast<uint32_t>(fn->entry_name.size());
    append_pod(k, &elen, sizeof(elen));
    k.append(fn->entry_name);
    const uint32_t slen = static_cast<uint32_t>(fn->specialized_name.size());
    append_pod(k, &slen, sizeof(slen));
    if (slen > 0u) k.append(fn->specialized_name);

    const uint32_t fcn = static_cast<uint32_t>(fn->func_constants.size());
    append_pod(k, &fcn, sizeof(fcn));
    if (fcn > 0u) {
        uint32_t keys_stack[32];
        std::vector<uint32_t> keys_heap;
        uint32_t *kp = keys_stack;
        if (fcn > 32u) {
            keys_heap.resize(fcn);
            kp = keys_heap.data();
        }
        uint32_t ki = 0u;
        for (const auto &kv : fn->func_constants) kp[ki++] = kv.first;
        std::sort(kp, kp + fcn);
        for (uint32_t i = 0u; i < fcn; ++i) {
            const auto &fc = fn->func_constants.at(kp[i]);
            append_pod(k, &kp[i], sizeof(kp[i]));
            append_pod(k, &fc.type, sizeof(fc.type));
            append_pod(k, &fc.size, sizeof(fc.size));
            append_pod(k, fc.data, sizeof(fc.data));
        }
    }
    const uint32_t nfcn = static_cast<uint32_t>(fn->named_func_constants.size());
    append_pod(k, &nfcn, sizeof(nfcn));
    if (nfcn > 0u) {
        const NmNamedFuncConst *ptrs_stack[32];
        std::vector<const NmNamedFuncConst *> ptrs_heap;
        const NmNamedFuncConst **pp = ptrs_stack;
        if (nfcn > 32u) {
            ptrs_heap.resize(nfcn);
            pp = ptrs_heap.data();
        }
        for (uint32_t i = 0u; i < nfcn; ++i) pp[i] = &fn->named_func_constants[i];
        std::sort(pp, pp + nfcn, [](const NmNamedFuncConst *a, const NmNamedFuncConst *b) {
            return a->name < b->name;
        });
        for (uint32_t i = 0u; i < nfcn; ++i) {
            const auto &nfc = *pp[i];
            const uint32_t nl = static_cast<uint32_t>(nfc.name.size());
            append_pod(k, &nl, sizeof(nl));
            k.append(nfc.name);
            append_pod(k, &nfc.binding.type, sizeof(nfc.binding.type));
            append_pod(k, &nfc.binding.size, sizeof(nfc.binding.size));
            append_pod(k, nfc.binding.data, sizeof(nfc.binding.data));
        }
    }
}

bool has_uncacheable_pso_opts(const NmMaliCompileOptions &opts) {
    return !opts.air_opts.func_constants.empty() ||
           !opts.named_func_constants.empty() ||
           !opts.air_opts.linked_functions.empty() ||
           !opts.air_opts.visible_function_tables.empty() ||
           !opts.air_opts.stitched_functions.empty() ||
           !opts.air_opts.standalone_stitch_symbol.empty() ||
           !opts.linked_function_hashes.empty() ||
           !opts.linked_vs_output_tags.empty() ||
           (opts.linked_vs_varying_layout != nullptr && opts.linked_vs_varying_layout_size > 0u) ||
           opts.linked_vs_clip_distance_array_size != 0u;
}

void append_compile_opts_key(std::string &k, const NmMaliCompileOptions &opts) {
    uint32_t flags = 0u;
    if (opts.allow_fp16) flags |= (1u << 0);
    if (opts.fs_desc_set_1) flags |= (1u << 1);
    if (opts.tier2_argbuf) flags |= (1u << 2);
    if (opts.no_idvs) flags |= (1u << 3);
    if (opts.air_opts.allow_fp16) flags |= (1u << 4);
    if (opts.air_opts.bindless) flags |= (1u << 5);
    if (opts.air_opts.fs_desc_set_1) flags |= (1u << 6);
    if (opts.air_opts.single_sample) flags |= (1u << 7);
    if (opts.air_opts.tier2_argbuf) flags |= (1u << 8);
    if (opts.zero_unspecified_func_constants) flags |= (1u << 9);
    append_pod(k, &flags, sizeof(flags));
    append_pod(k, &opts.fs_color_attachment_mask, sizeof(opts.fs_color_attachment_mask));
    append_pod(k, opts.air_opts.local_size_override, sizeof(opts.air_opts.local_size_override));
    append_pod(k, &opts.air_opts.raster_sample_count, sizeof(opts.air_opts.raster_sample_count));
}

bool build_compute_pso_key(const NmMaliFunction *fn,
                           const std::vector<std::shared_ptr<NmMaliFunction>> &linked_fns,
                           const NmMaliCompileOptions &opts,
                           std::string &out_key) {
    if (!fn || !fn->library || has_uncacheable_pso_opts(opts)) {
        return false;
    }
    out_key.clear();
    out_key.reserve(128u);
    append_fn_identity(out_key, fn);
    const uint32_t lfn = static_cast<uint32_t>(linked_fns.size());
    append_pod(out_key, &lfn, sizeof(lfn));
    for (const auto &lf : linked_fns) {
        append_fn_identity(out_key, lf.get());
    }
    append_compile_opts_key(out_key, opts);
    return true;
}

bool build_render_pso_key(const NmRenderPipelineDescriptor &desc,
                          const NmMaliCompileOptions &opts,
                          std::string &out_key) {
    if (!desc.vertex_fn || !desc.vertex_fn->library || has_uncacheable_pso_opts(opts)) {
        return false;
    }
    out_key.clear();
    out_key.reserve(256u);
    append_fn_identity(out_key, desc.vertex_fn.get());
    append_fn_identity(out_key, desc.fragment_fn.get());
    const uint32_t vlfn = static_cast<uint32_t>(desc.vertex_linked_fns.size());
    append_pod(out_key, &vlfn, sizeof(vlfn));
    for (const auto &lf : desc.vertex_linked_fns) append_fn_identity(out_key, lf.get());
    const uint32_t flfn = static_cast<uint32_t>(desc.fragment_linked_fns.size());
    append_pod(out_key, &flfn, sizeof(flfn));
    for (const auto &lf : desc.fragment_linked_fns) append_fn_identity(out_key, lf.get());
    append_pod(out_key, &desc.vertex_desc, sizeof(desc.vertex_desc));
    append_pod(out_key, &desc.color_count, sizeof(desc.color_count));
    append_pod(out_key, desc.color_formats, sizeof(desc.color_formats));
    for (uint32_t i = 0u; i < NM_MALI_CSF_MAX_RTS; ++i) {
        const auto &b = desc.color_blends[i];
        const uint8_t bits = (b.blend_enable ? 1u : 0u) | (b.color_write_mask_explicit ? 2u : 0u);
        append_pod(out_key, &bits, 1u);
        append_pod(out_key, &b.color_write_mask, 1u);
        append_pod(out_key, &b.rgb_op, sizeof(b.rgb_op));
        append_pod(out_key, &b.rgb_src_factor, sizeof(b.rgb_src_factor));
        append_pod(out_key, &b.rgb_dst_factor, sizeof(b.rgb_dst_factor));
        append_pod(out_key, &b.alpha_op, sizeof(b.alpha_op));
        append_pod(out_key, &b.alpha_src_factor, sizeof(b.alpha_src_factor));
        append_pod(out_key, &b.alpha_dst_factor, sizeof(b.alpha_dst_factor));
    }
    append_pod(out_key, &desc.depth_format, sizeof(desc.depth_format));
    append_pod(out_key, &desc.stencil_format, sizeof(desc.stencil_format));
    const uint8_t a2c = desc.alpha_to_coverage ? 1u : 0u;
    append_pod(out_key, &a2c, 1u);
    append_compile_opts_key(out_key, opts);
    return true;
}

} // namespace

std::shared_ptr<NmMaliComputePipeline> NmMaliDevice::new_compute_pipeline(
    const std::shared_ptr<NmMaliFunction> &fn,
    const std::vector<std::shared_ptr<NmMaliFunction>> &linked_fns,
    const NmMaliCompileOptions &opts,
    std::string &err) {
    if (!fn) { err = "newComputePipelineState: null function"; return nullptr; }
    std::string pso_key;
    const bool use_pso_cache = build_compute_pso_key(fn.get(), linked_fns, opts, pso_key);
    if (use_pso_cache) {
        std::shared_lock<std::shared_mutex> slk(pso_cache_mu_);
        auto it = compute_pso_cache_.find(pso_key);
        if (it != compute_pso_cache_.end() && it->second) {
            auto hit = it->second;
            slk.unlock();
            pso_cache_hits_.fetch_add(1u, std::memory_order_relaxed);
            shader_hits_mem_.fetch_add(1u, std::memory_order_relaxed);
            if (hit->cache_source == NmValhallCacheLookupSource::MemoryHit) {
                return hit;
            }
            auto mem_hit = std::make_shared<NmMaliComputePipeline>(*hit);
            mem_hit->cache_source = NmValhallCacheLookupSource::MemoryHit;
            {
                std::unique_lock<std::shared_mutex> ulk(pso_cache_mu_);
                compute_pso_cache_[pso_key] = mem_hit;
            }
            return mem_hit;
        }
    }
    NmMaliCompileOptions cs_opts = opts;
    if (!linked_fns.empty() && !attach_linked_functions(linked_fns, cs_opts, err)) {
        return nullptr;
    }
    NmValhallCacheLookupSource src = NmValhallCacheLookupSource::Miss;
    auto sh = compile_and_upload_fn(*fn, cs_opts, src, err);
    if (!sh) return nullptr;
    if (sh->desc.stage != NM_MALI_CSF_STAGE_COMPUTE) {
        err = "newComputePipelineState: function is not a compute kernel";
        return nullptr;
    }
    auto pso = std::make_shared<NmMaliComputePipeline>();
    pso->cs = std::move(sh);
    pso->cache_source = src;
    if (use_pso_cache) {
        std::unique_lock<std::shared_mutex> ulk(pso_cache_mu_);
        if (compute_pso_cache_.size() >= 512u) compute_pso_cache_.clear();
        compute_pso_cache_[pso_key] = pso;
    }
    return pso;
}

bool NmMaliDevice::get_or_compile_blend_shader(uint32_t color_format,
                                               uint32_t rt_idx,
                                               uint32_t nr_samples,
                                               uint16_t src0_nir_type,
                                               uint16_t src1_nir_type,
                                               const NmMaliCsfBlendState &bs,
                                               const float blend_const_rgba[4],
                                               uint64_t fs_code_gpu_va,
                                               uint64_t &out_gpu_va,
                                               std::string &err) {
    out_gpu_va = 0u;
    const bool uses_const =
        (bs.rgb_src_factor >= NM_MALI_CSF_BF_BLEND_COLOR && bs.rgb_src_factor <= NM_MALI_CSF_BF_ONE_MINUS_BLEND_ALPHA) ||
        (bs.rgb_dst_factor >= NM_MALI_CSF_BF_BLEND_COLOR && bs.rgb_dst_factor <= NM_MALI_CSF_BF_ONE_MINUS_BLEND_ALPHA) ||
        (bs.alpha_src_factor >= NM_MALI_CSF_BF_BLEND_COLOR && bs.alpha_src_factor <= NM_MALI_CSF_BF_ONE_MINUS_BLEND_ALPHA) ||
        (bs.alpha_dst_factor >= NM_MALI_CSF_BF_BLEND_COLOR && bs.alpha_dst_factor <= NM_MALI_CSF_BF_ONE_MINUS_BLEND_ALPHA);
    uint32_t cbits[4] = {0u, 0u, 0u, 0u};
    if (uses_const && blend_const_rgba) {
        for (int i = 0; i < 4; ++i) std::memcpy(&cbits[i], &blend_const_rgba[i], 4u);
    }
    char kbuf[180];
    std::snprintf(kbuf, sizeof(kbuf), "%u:%u:%u:%u:%u:%d:%u:%d:%u:%u:%u:%u:%u:%u:%x:%x:%x:%x",
                  color_format, rt_idx, nr_samples ? nr_samples : 1u,
                  static_cast<unsigned>(src0_nir_type), static_cast<unsigned>(src1_nir_type),
                  bs.blend_enable ? 1 : 0, static_cast<unsigned>(bs.color_write_mask),
                  bs.color_write_mask_explicit ? 1 : 0,
                  bs.rgb_op, bs.rgb_src_factor, bs.rgb_dst_factor,
                  bs.alpha_op, bs.alpha_src_factor, bs.alpha_dst_factor,
                  cbits[0], cbits[1], cbits[2], cbits[3]);
    const std::string key(kbuf);

    std::lock_guard<std::mutex> lk(blend_shader_mu_);
    auto it = blend_shaders_.find(key);
    if (it != blend_shaders_.end() && it->second.gpu_va != 0u &&
        (fs_code_gpu_va == 0u || (it->second.gpu_va >> 32) == (fs_code_gpu_va >> 32))) {
        out_gpu_va = it->second.gpu_va;
        return true;
    }

    uint8_t *bin_bytes = nullptr;
    uint32_t bin_size = 0u;
    const int32_t rc = nm_mali_csf_compile_blend_shader_ex(
        &backend_->hw_props(), color_format, rt_idx, nr_samples ? nr_samples : 1u,
        src0_nir_type, src1_nir_type, &bs, blend_const_rgba, &bin_bytes, &bin_size);
    if (rc != NM_MALI_CSF_OK || !bin_bytes || bin_size == 0u) {
        err = std::string("blend shader compile failed rc=") + std::to_string(rc) +
              " (" + nm_mali_csf_last_error() + ")";
        nm_mali_csf_free_blend_shader_bytes(bin_bytes);
        return false;
    }

    std::shared_ptr<NmExecCodeSlab> exec_slab;
    uint64_t code_off = 0u;
    if (!alloc_exec_code_region(bin_size, exec_slab, code_off) || !exec_slab || !exec_slab->bo.cpu_ptr) {
        nm_mali_csf_free_blend_shader_bytes(bin_bytes);
        err = "blend shader exec slab allocation failed";
        return false;
    }
    std::memcpy(exec_slab->bo.cpu_ptr + code_off, bin_bytes, bin_size);
    nm_mali_csf_free_blend_shader_bytes(bin_bytes);
    (void)backend_->sync_cpu_to_gpu(exec_slab->bo, code_off, bin_size);

    const uint64_t va = exec_slab->bo.gpu_va + code_off;
    if (fs_code_gpu_va != 0u && (va >> 32) != (fs_code_gpu_va >> 32)) {
        err = "blend shader VA outside fragment shader 4 GiB region";
        return false;
    }
    blend_shaders_[key] = CachedBlendShader{std::move(exec_slab), va};
    out_gpu_va = va;
    return true;
}

bool NmMaliDevice::get_or_compile_fb_load_shader(const NmMaliCsfFbLoadShaderKey &key,
                                                 NmMaliCsfFbLoadShader &out_shader,
                                                 std::string &err) {
    out_shader = {};
    if (key.size == 0u || key.size > sizeof(key.bytes)) {
        err = "fb load shader: invalid key size";
        return false;
    }
    std::string skey(reinterpret_cast<const char *>(key.bytes), key.size);
    skey.push_back(key.is_zs_prepass ? '\x01' : '\x00');

    std::lock_guard<std::mutex> lk(fb_load_shader_mu_);
    auto it = fb_load_shaders_.find(skey);
    if (it != fb_load_shaders_.end() && it->second.desc.code_gpu_va != 0u) {
        out_shader = it->second.desc;
        return true;
    }

    uint8_t *bin_bytes = nullptr;
    uint32_t bin_size = 0u;
    uint32_t work_regs = 0u;
    uint64_t preload_mask = 0u;
    bool sample_shading = false;
    const int32_t rc = nm_mali_csf_compile_fb_load_shader(
        &backend_->hw_props(), &key, &bin_bytes, &bin_size,
        &work_regs, &preload_mask, &sample_shading);
    if (rc != NM_MALI_CSF_OK || !bin_bytes || bin_size == 0u) {
        err = std::string("fb load shader compile failed rc=") + std::to_string(rc) +
              " (" + nm_mali_csf_last_error() + ")";
        nm_mali_csf_free_blend_shader_bytes(bin_bytes);
        return false;
    }

    std::shared_ptr<NmExecCodeSlab> exec_slab;
    uint64_t code_off = 0u;
    if (!alloc_exec_code_region(bin_size, exec_slab, code_off) || !exec_slab || !exec_slab->bo.cpu_ptr) {
        nm_mali_csf_free_blend_shader_bytes(bin_bytes);
        err = "fb load shader exec slab allocation failed";
        return false;
    }
    std::memcpy(exec_slab->bo.cpu_ptr + code_off, bin_bytes, bin_size);
    nm_mali_csf_free_blend_shader_bytes(bin_bytes);
    (void)backend_->sync_cpu_to_gpu(exec_slab->bo, code_off, bin_size);

    NmMaliCsfFbLoadShader desc{};
    desc.code_gpu_va = exec_slab->bo.gpu_va + code_off;
    desc.work_reg_count = work_regs;
    desc.preload_mask = preload_mask;
    desc.sample_shading = sample_shading;
    fb_load_shaders_[skey] = CachedFbLoadShader{std::move(exec_slab), desc};
    out_shader = desc;
    return true;
}

std::shared_ptr<NmUploadedShaderBo> NmMaliDevice::get_empty_depth_only_fs(std::string &err) {
    std::lock_guard<std::mutex> lk(blit_mu_);
    if (!empty_depth_only_fs_) {
        auto built = blit_kernels::build_fs_empty_depth_only();
        auto lib = new_library_with_prebuilt({{std::move(built.mod), std::move(built.ep)}});
        auto fn = lib->new_function("nm_fs_empty_depth_only", err);
        if (!fn) return nullptr;
        fn->library = lib;
        NmValhallCacheLookupSource src = NmValhallCacheLookupSource::Miss;
        empty_depth_only_fs_ = compile_and_upload_fn(*fn, NmMaliCompileOptions{}, src, err);
    }
    return empty_depth_only_fs_;
}

std::shared_ptr<NmMaliRenderPipeline> NmMaliDevice::new_render_pipeline(
    const NmRenderPipelineDescriptor &desc,
    const NmMaliCompileOptions &opts,
    std::string &err) {
    if (!desc.vertex_fn) {
        err = "newRenderPipelineState: vertex function is required";
        return nullptr;
    }
    std::string pso_key;
    const bool use_pso_cache = build_render_pso_key(desc, opts, pso_key);
    if (use_pso_cache) {
        std::shared_lock<std::shared_mutex> slk(pso_cache_mu_);
        auto it = render_pso_cache_.find(pso_key);
        if (it != render_pso_cache_.end() && it->second) {
            auto hit = it->second;
            slk.unlock();
            pso_cache_hits_.fetch_add(1u, std::memory_order_relaxed);
            shader_hits_mem_.fetch_add(desc.fragment_fn ? 2u : 1u, std::memory_order_relaxed);
            if (hit->vs_cache_source == NmValhallCacheLookupSource::MemoryHit &&
                hit->fs_cache_source == NmValhallCacheLookupSource::MemoryHit) {
                return hit;
            }
            auto mem_hit = std::make_shared<NmMaliRenderPipeline>(*hit);
            mem_hit->vs_cache_source = NmValhallCacheLookupSource::MemoryHit;
            mem_hit->fs_cache_source = NmValhallCacheLookupSource::MemoryHit;
            {
                std::unique_lock<std::shared_mutex> ulk(pso_cache_mu_);
                render_pso_cache_[pso_key] = mem_hit;
            }
            return mem_hit;
        }
    }
    NmValhallCacheLookupSource vs_src = NmValhallCacheLookupSource::Miss;
    NmValhallCacheLookupSource fs_src = NmValhallCacheLookupSource::Miss;
    NmMaliCompileOptions vs_opts = opts;
    vs_opts.vertex_desc = desc.vertex_desc;
    if (!desc.vertex_linked_fns.empty() && !attach_linked_functions(desc.vertex_linked_fns, vs_opts, err)) {
        return nullptr;
    }
    auto vs_sh = compile_and_upload_fn(*desc.vertex_fn, vs_opts, vs_src, err);
    if (!vs_sh) return nullptr;

    std::shared_ptr<NmUploadedShaderBo> fs_sh;
    const bool depth_only = (desc.fragment_fn == nullptr);
    if (depth_only) {
        fs_sh = get_empty_depth_only_fs(err);
        if (!fs_sh) return nullptr;
        fs_src = NmValhallCacheLookupSource::MemoryHit;
    } else {
        /* Pass linked VS pan_varying_layout, stage_io_tag map, and active RT attachment mask
         * directly into FS compilation so unbound [[color(i)]] / store_output never emit
         * out-of-bounds Valhall LD_TILE / BLEND instructions on 1-RT/2-RT pipelines! */
        NmMaliCompileOptions fs_opts = opts;
        uint32_t att_mask = 0u;
        for (uint32_t i = 0u; i < NM_MALI_CSF_MAX_RTS; ++i) {
            if (desc.color_formats[i] != NM_MALI_CSF_FMT_NONE) att_mask |= (1u << i);
        }
        fs_opts.fs_color_attachment_mask = att_mask;
        if (!vs_sh->varying_layout_bytes.empty()) {
            fs_opts.linked_vs_varying_layout = vs_sh->varying_layout_bytes.data();
            fs_opts.linked_vs_varying_layout_size = vs_sh->varying_layout_bytes.size();
        }
        fs_opts.linked_vs_output_tags = vs_sh->vs_output_tags;
        fs_opts.linked_vs_clip_distance_array_size = vs_sh->vs_clip_distance_array_size;
        if (!desc.fragment_linked_fns.empty() && !attach_linked_functions(desc.fragment_linked_fns, fs_opts, err)) {
            return nullptr;
        }
        fs_sh = compile_and_upload_fn(*desc.fragment_fn, fs_opts, fs_src, err);
        if (!fs_sh) return nullptr;
    }
    if (vs_sh->desc.stage != NM_MALI_CSF_STAGE_VERTEX ||
        fs_sh->desc.stage != NM_MALI_CSF_STAGE_FRAGMENT) {
        err = "newRenderPipelineState: stage mismatch";
        return nullptr;
    }
    auto pso = std::make_shared<NmMaliRenderPipeline>();
    pso->vs = std::move(vs_sh);
    pso->fs = std::move(fs_sh);
    pso->vs_cache_source = vs_src;
    pso->fs_cache_source = fs_src;
    pso->color_count = std::min<uint32_t>(desc.color_count, NM_MALI_CSF_MAX_RTS);
    for (uint32_t i = 0; i < NM_MALI_CSF_MAX_RTS; ++i) {
        pso->color_formats[i] = desc.color_formats[i];
        pso->color_blends[i] = desc.color_blends[i];
        if (depth_only) {
            pso->color_blends[i].blend_enable = false;
            pso->color_blends[i].color_write_mask = 0u;
            pso->color_blends[i].color_write_mask_explicit = true;
        }
    }
    pso->depth_format = desc.depth_format;
    pso->stencil_format = desc.stencil_format;
    pso->alpha_to_coverage = desc.alpha_to_coverage;

    /* Wave 2.3 SnapOpt §4.2: Pre-bake immutable Mali v13 descriptors (VS/FS SHADER_PROGRAM,
     * static MALI_BLEND array, pure-const FAU, DCD/PRIMITIVE_FLAGS templates) ONCE at PSO creation
     * and upload into the persistent device NmDescSlab BO! */
    if (nm_mali_csf_bake_render_pipeline(&pso->vs->desc, &pso->fs->desc,
                                         pso->color_count, pso->color_formats, pso->color_blends,
                                         pso->alpha_to_coverage, &pso->baked) == NM_MALI_CSF_OK) {
        /* Layout inside 64B-aligned desc slab region:
         *   [0..31]   VS SPD (non-points)
         *   [32..63]  VS SPD (points)
         *   [64..95]  FS SPD
         *   [128..+]  optional baked MALI_BLEND array (16B * rt_count)
         *   [align64] optional pure-const VS FAU
         *   [align64] optional pure-const FS FAU */
        uint64_t cursor = 128u;
        const uint64_t blend_off = cursor;
        if (pso->baked.baked_blend_valid && pso->baked.baked_blend_rt_count > 0u) {
            cursor = align_up_u64(cursor + uint64_t(pso->baked.baked_blend_rt_count) * 16u, 64u);
        }
        const uint64_t vs_fau_off = cursor;
        if (pso->baked.vs.fau_pure_const && pso->baked.vs.fau_slots64 > 0u) {
            cursor = align_up_u64(cursor + uint64_t(pso->baked.vs.fau_slots64) * 8u, 64u);
        }
        const uint64_t fs_fau_off = cursor;
        if (pso->baked.fs.fau_pure_const && pso->baked.fs.fau_slots64 > 0u) {
            cursor = align_up_u64(cursor + uint64_t(pso->baked.fs.fau_slots64) * 8u, 64u);
        }
        std::shared_ptr<NmDescSlab> slab;
        uint64_t base_off = 0u;
        if (alloc_desc_slab_region(cursor, slab, base_off) && slab && slab->bo.cpu_ptr) {
            uint8_t *dst = slab->bo.cpu_ptr + base_off;
            const uint64_t gpu_base = slab->bo.gpu_va + base_off;
            std::memcpy(dst + 0u, pso->baked.vs.spd_words, 32u);
            std::memcpy(dst + 32u, pso->baked.vs.spd_points_words, 32u);
            std::memcpy(dst + 64u, pso->baked.fs.spd_words, 32u);
            pso->baked.vs.persistent_spd_gpu_va = gpu_base + 0u;
            pso->baked.vs.persistent_spd_points_gpu_va = gpu_base + 32u;
            pso->baked.fs.persistent_spd_gpu_va = gpu_base + 64u;
            if (pso->baked.baked_blend_valid && pso->baked.baked_blend_rt_count > 0u) {
                std::memcpy(dst + blend_off, pso->baked.baked_blend_words,
                            size_t(pso->baked.baked_blend_rt_count) * 16u);
                pso->baked.persistent_blend_gpu_va = gpu_base + blend_off;
            }
            if (pso->baked.vs.fau_pure_const && pso->baked.vs.fau_slots64 > 0u) {
                std::memcpy(dst + vs_fau_off, pso->baked.vs.fau_template_words,
                            size_t(pso->baked.vs.fau_slots64) * 8u);
                pso->baked.vs.persistent_fau_gpu_va = gpu_base + vs_fau_off;
            }
            if (pso->baked.fs.fau_pure_const && pso->baked.fs.fau_slots64 > 0u) {
                std::memcpy(dst + fs_fau_off, pso->baked.fs.fau_template_words,
                            size_t(pso->baked.fs.fau_slots64) * 8u);
                pso->baked.fs.persistent_fau_gpu_va = gpu_base + fs_fau_off;
            }
            (void)backend_->sync_cpu_to_gpu(slab->bo, base_off, cursor);
            pso->desc_slab = std::move(slab);
        }
    }
    if (use_pso_cache) {
        std::unique_lock<std::shared_mutex> ulk(pso_cache_mu_);
        if (render_pso_cache_.size() >= 512u) render_pso_cache_.clear();
        render_pso_cache_[pso_key] = pso;
    }
    return pso;
}

std::shared_ptr<NmMaliComputePipeline> NmMaliDevice::get_blit_copy_u32_pso(std::string &err) {
    std::lock_guard<std::mutex> lk(blit_mu_);
    if (!blit_copy_u32_) {
        auto built = blit_kernels::build_cs_blit_copy_u32();
        auto lib = new_library_with_prebuilt({{std::move(built.mod), std::move(built.ep)}});
        auto fn = lib->new_function("nm_blit_copy_u32", err);
        fn->library = lib;
        blit_copy_u32_ = new_compute_pipeline(fn, NmMaliCompileOptions{}, err);
    }
    return blit_copy_u32_;
}

std::shared_ptr<NmMaliComputePipeline> NmMaliDevice::get_blit_fill_u32_pso(std::string &err) {
    std::lock_guard<std::mutex> lk(blit_mu_);
    if (!blit_fill_u32_) {
        auto built = blit_kernels::build_cs_blit_fill_u32();
        auto lib = new_library_with_prebuilt({{std::move(built.mod), std::move(built.ep)}});
        auto fn = lib->new_function("nm_blit_fill_u32", err);
        fn->library = lib;
        blit_fill_u32_ = new_compute_pipeline(fn, NmMaliCompileOptions{}, err);
    }
    return blit_fill_u32_;
}

std::shared_ptr<NmMaliComputePipeline> NmMaliDevice::get_blit_2d_u32_pso(std::string &err) {
    std::lock_guard<std::mutex> lk(blit_mu_);
    if (!blit_2d_u32_) {
        auto built = blit_kernels::build_cs_blit_2d_linear(32u);
        auto lib = new_library_with_prebuilt({{std::move(built.mod), std::move(built.ep)}});
        auto fn = lib->new_function("nm_blit_2d_linear_u32_color_depth", err);
        fn->library = lib;
        blit_2d_u32_ = new_compute_pipeline(fn, NmMaliCompileOptions{}, err);
    }
    return blit_2d_u32_;
}

std::shared_ptr<NmMaliComputePipeline> NmMaliDevice::get_blit_2d_u8_pso(std::string &err) {
    std::lock_guard<std::mutex> lk(blit_mu_);
    if (!blit_2d_u8_) {
        auto built = blit_kernels::build_cs_blit_2d_linear(8u);
        auto lib = new_library_with_prebuilt({{std::move(built.mod), std::move(built.ep)}});
        auto fn = lib->new_function("nm_blit_2d_linear_u8_stencil", err);
        fn->library = lib;
        blit_2d_u8_ = new_compute_pipeline(fn, NmMaliCompileOptions{}, err);
    }
    return blit_2d_u8_;
}

std::shared_ptr<NmMaliComputePipeline> NmMaliDevice::get_mipmap_box2d_u8x4_pso(std::string &err) {
    std::lock_guard<std::mutex> lk(blit_mu_);
    if (!mipmap_box2d_u8x4_) {
        auto built = blit_kernels::build_cs_mipmap_box2d_u8x4();
        auto lib = new_library_with_prebuilt({{std::move(built.mod), std::move(built.ep)}});
        auto fn = lib->new_function("nm_mipmap_box2d_u8x4", err);
        fn->library = lib;
        mipmap_box2d_u8x4_ = new_compute_pipeline(fn, NmMaliCompileOptions{}, err);
    }
    return mipmap_box2d_u8x4_;
}

std::shared_ptr<NmMaliComputePipeline> NmMaliDevice::get_mipmap_box2d_u8_pso(std::string &err) {
    std::lock_guard<std::mutex> lk(blit_mu_);
    if (!mipmap_box2d_u8_) {
        auto built = blit_kernels::build_cs_mipmap_box2d_u8();
        auto lib = new_library_with_prebuilt({{std::move(built.mod), std::move(built.ep)}});
        auto fn = lib->new_function("nm_mipmap_box2d_u8", err);
        fn->library = lib;
        mipmap_box2d_u8_ = new_compute_pipeline(fn, NmMaliCompileOptions{}, err);
    }
    return mipmap_box2d_u8_;
}

std::shared_ptr<NmMaliComputePipeline> NmMaliDevice::get_mipmap_downsample_2d_pso(std::string &err) {
    std::lock_guard<std::mutex> lk(blit_mu_);
    if (!mipmap_downsample_2d_) {
        auto built = blit_kernels::build_cs_mipmap_downsample_2d();
        auto lib = new_library_with_prebuilt({{std::move(built.mod), std::move(built.ep)}});
        auto fn = lib->new_function("nm_mipmap_downsample_2d", err);
        if (fn) {
            fn->library = lib;
            mipmap_downsample_2d_ = new_compute_pipeline(fn, NmMaliCompileOptions{}, err);
        }
    }
    return mipmap_downsample_2d_;
}

std::shared_ptr<NmMaliComputePipeline> NmMaliDevice::get_yflip_inplace_u32_pso(std::string &err) {
    std::lock_guard<std::mutex> lk(blit_mu_);
    if (!yflip_inplace_u32_) {
        auto built = blit_kernels::build_cs_yflip_inplace_u32();
        auto lib = new_library_with_prebuilt({{std::move(built.mod), std::move(built.ep)}});
        auto fn = lib->new_function("nm_yflip_inplace_u32", err);
        if (fn) {
            fn->library = lib;
            yflip_inplace_u32_ = new_compute_pipeline(fn, NmMaliCompileOptions{}, err);
        }
    }
    return yflip_inplace_u32_;
}

std::shared_ptr<NmMaliComputePipeline> NmMaliDevice::get_yflip_inplace_u8_pso(std::string &err) {
    std::lock_guard<std::mutex> lk(blit_mu_);
    if (!yflip_inplace_u8_) {
        auto built = blit_kernels::build_cs_yflip_inplace_u8();
        auto lib = new_library_with_prebuilt({{std::move(built.mod), std::move(built.ep)}});
        auto fn = lib->new_function("nm_yflip_inplace_u8", err);
        if (fn) {
            fn->library = lib;
            yflip_inplace_u8_ = new_compute_pipeline(fn, NmMaliCompileOptions{}, err);
        }
    }
    return yflip_inplace_u8_;
}

std::shared_ptr<NmMaliComputePipeline> NmMaliDevice::get_rot_2d_u32_pso(std::string &err) {
    std::lock_guard<std::mutex> lk(blit_mu_);
    if (!rot_2d_u32_) {
        auto built = blit_kernels::build_cs_rot_2d_u32();
        auto lib = new_library_with_prebuilt({{std::move(built.mod), std::move(built.ep)}});
        auto fn = lib->new_function("nm_rot_2d_u32", err);
        if (fn) {
            fn->library = lib;
            rot_2d_u32_ = new_compute_pipeline(fn, NmMaliCompileOptions{}, err);
        }
    }
    return rot_2d_u32_;
}

void NmMaliDevice::register_in_flight_cb(const std::shared_ptr<NmMaliCommandBuffer> &cb) {
    if (!cb) return;
    std::lock_guard<std::mutex> lk(in_flight_mu_);
    in_flight_cbs_.push_back(cb);
    in_flight_cb_count_.store(in_flight_cbs_.size(), std::memory_order_release);
}

void NmMaliDevice::unregister_in_flight_cb(const NmMaliCommandBuffer *cb) {
    if (!cb) return;
    std::lock_guard<std::mutex> lk(in_flight_mu_);
    in_flight_cbs_.erase(
        std::remove_if(in_flight_cbs_.begin(), in_flight_cbs_.end(),
                       [cb](const std::shared_ptr<NmMaliCommandBuffer> &p) { return p.get() == cb; }),
        in_flight_cbs_.end());
    in_flight_cb_count_.store(in_flight_cbs_.size(), std::memory_order_release);
}

bool NmMaliDevice::is_texture_complete(const NmMaliTexture &tex) const {
    if (in_flight_cb_count_.load(std::memory_order_acquire) == 0u) return true;
    const auto &bb = tex.backing_buffer();
    const bool back_is_slab = bb && bb->is_slab_suballocated();
    const uint64_t bo_h = (tex.is_zero_copy_alias() && back_is_slab) ? 0u : tex.bo_handle();
    const uint32_t sid = tex.iosurface_id();
    const uint64_t alias = tex.host_alias_va();
    const uint64_t back_h = (bb && !back_is_slab) ? bb->allocation().handle : 0u;
    const uint64_t back_va = back_is_slab ? bb->gpu_va() : 0u;
    if (bo_h == 0u && sid == 0u && alias == 0u && back_h == 0u && back_va == 0u) return true;
    std::lock_guard<std::mutex> lk(in_flight_mu_);
    for (const auto &cb : in_flight_cbs_) {
        if (!cb) continue;
        const auto st = cb->status();
        if (st == NmCommandBufferStatus::Completed || st == NmCommandBufferStatus::Error) continue;
        if (cb->uses_resource(bo_h, sid, alias) ||
            (back_h != 0u && cb->uses_resource(back_h, 0u, 0u)) ||
            (back_va != 0u && cb->uses_buffer_va(back_va))) {
            return false;
        }
    }
    return true;
}

bool NmMaliDevice::is_buffer_complete(const NmMaliBuffer &buf) const {
    if (in_flight_cb_count_.load(std::memory_order_acquire) == 0u) return true;
    const uint64_t bo_h = buf.allocation().handle;
    if (bo_h == 0u) return true;
    const bool is_slab = buf.is_slab_suballocated();
    const uint64_t buf_va = buf.gpu_va();
    std::lock_guard<std::mutex> lk(in_flight_mu_);
    for (const auto &cb : in_flight_cbs_) {
        if (!cb) continue;
        const auto st = cb->status();
        if (st == NmCommandBufferStatus::Completed || st == NmCommandBufferStatus::Error) continue;
        const bool hit = is_slab ? cb->uses_buffer_va(buf_va) : cb->uses_resource(bo_h, 0u, 0u);
        if (hit) {
            return false;
        }
    }
    return true;
}

void NmMaliDevice::wait_for_texture(const NmMaliTexture &tex) {
    const auto &bb = tex.backing_buffer();
    const bool back_is_slab = bb && bb->is_slab_suballocated();
    const uint64_t bo_h = (tex.is_zero_copy_alias() && back_is_slab) ? 0u : tex.bo_handle();
    const uint32_t sid = tex.iosurface_id();
    const uint64_t alias = tex.host_alias_va();
    const uint64_t back_h = (bb && !back_is_slab) ? bb->allocation().handle : 0u;
    const uint64_t back_va = back_is_slab ? bb->gpu_va() : 0u;
    if (bo_h == 0u && sid == 0u && alias == 0u && back_h == 0u && back_va == 0u) return;

    resource_wait_calls_.fetch_add(1u, std::memory_order_relaxed);
    if (in_flight_cb_count_.load(std::memory_order_acquire) == 0u) return;
    std::vector<std::shared_ptr<NmMaliCommandBuffer>> matched;
    {
        std::lock_guard<std::mutex> lk(in_flight_mu_);
        for (const auto &cb : in_flight_cbs_) {
            if (!cb || cb.get() == t_active_cb_handler) continue;
            if (cb->uses_resource(bo_h, sid, alias) ||
                (back_h != 0u && cb->uses_resource(back_h, 0u, 0u)) ||
                (back_va != 0u && cb->uses_buffer_va(back_va))) {
                matched.push_back(cb);
            }
        }
    }
    if (!matched.empty()) {
        resource_wait_matched_.fetch_add(1u, std::memory_order_relaxed);
        for (const auto &cb : matched) {
            cb->wait_until_completed();
        }
    }
}

void NmMaliDevice::wait_for_buffer(const NmMaliBuffer &buf) {
    const uint64_t bo_h = buf.allocation().handle;
    if (bo_h == 0u) return;
    const bool is_slab = buf.is_slab_suballocated();
    const uint64_t buf_va = buf.gpu_va();

    resource_wait_calls_.fetch_add(1u, std::memory_order_relaxed);
    if (in_flight_cb_count_.load(std::memory_order_acquire) == 0u) return;
    std::vector<std::shared_ptr<NmMaliCommandBuffer>> matched;
    {
        std::lock_guard<std::mutex> lk(in_flight_mu_);
        for (const auto &cb : in_flight_cbs_) {
            if (!cb || cb.get() == t_active_cb_handler) continue;
            const bool hit = is_slab ? cb->uses_buffer_va(buf_va) : cb->uses_resource(bo_h, 0u, 0u);
            if (hit) {
                matched.push_back(cb);
            }
        }
    }
    if (!matched.empty()) {
        resource_wait_matched_.fetch_add(1u, std::memory_order_relaxed);
        for (const auto &cb : matched) {
            cb->wait_until_completed();
        }
    }
}

size_t NmMaliDevice::in_flight_cb_count() const {
    return in_flight_cb_count_.load(std::memory_order_acquire);
}

NmMaliCommandBuffer::RecordedRenderPass NmMaliDevice::acquire_recorded_rp() {
    std::lock_guard<std::mutex> lk(rp_recycle_mu_);
    if (!rp_recycle_pool_.empty()) {
        NmMaliCommandBuffer::RecordedRenderPass r = std::move(rp_recycle_pool_.back());
        rp_recycle_pool_.pop_back();
        return r;
    }
    return NmMaliCommandBuffer::RecordedRenderPass{};
}

void NmMaliDevice::recycle_recorded_rp(NmMaliCommandBuffer::RecordedRenderPass &&r) {
    /* Drop ALL strong refs before storing so no textures/buffers/PSOs/DSS linger in pool! */
    r.pass = NmRenderPassDescriptor{};
    r.draws.clear();
    r.vs_buf_pool.clear();
    r.fs_buf_pool.clear();
    r.vs_tex_pool.clear();
    r.fs_tex_pool.clear();
    r.vs_smp_pool.clear();
    r.fs_smp_pool.clear();
    r.inline_data_pool.clear();
    r.shadow_reads.clear();
    r.iosurface_reads.clear();
    r.shadow_writes.clear();
    r.iosurface_writes.clear();
    r.keep_bufs.clear();
    r.keep_texs.clear();
    if (r.draws.capacity() > 4096u || r.inline_data_pool.capacity() > (256u * 1024u)) {
        return; /* Don't hoard huge outlier allocations */
    }
    std::lock_guard<std::mutex> lk(rp_recycle_mu_);
    if (rp_recycle_pool_.size() < 8u) {
        rp_recycle_pool_.push_back(std::move(r));
    }
}

NmMaliCommandBuffer::RecordedCompute NmMaliDevice::acquire_recorded_compute() {
    std::lock_guard<std::mutex> lk(cs_recycle_mu_);
    if (!cs_recycle_pool_.empty()) {
        NmMaliCommandBuffer::RecordedCompute c = std::move(cs_recycle_pool_.back());
        cs_recycle_pool_.pop_back();
        return c;
    }
    return NmMaliCommandBuffer::RecordedCompute{};
}

void NmMaliDevice::recycle_recorded_compute(NmMaliCommandBuffer::RecordedCompute &&c) {
    c.pso.reset();
    c.buffers.clear();
    c.inline_buffers.clear();
    c.textures.clear();
    c.samplers.clear();
    c.shadow_reads.clear();
    c.shadow_writes.clear();
    c.iosurface_reads.clear();
    c.iosurface_writes.clear();
    c.keep_bufs.clear();
    c.keep_texs.clear();
    c.gx = 1u; c.gy = 1u; c.gz = 1u;
    c.tgx = 0u; c.tgy = 0u; c.tgz = 0u;
    c.dynamic_wls_bytes = 0u;
    c.base_wg_x = 0u; c.base_wg_y = 0u; c.base_wg_z = 0u;
    c.total_gx = 0u; c.total_gy = 0u; c.total_gz = 0u;
    c.base_global_x = 0u; c.base_global_y = 0u; c.base_global_z = 0u;
    c.tpg_x = 0u; c.tpg_y = 0u; c.tpg_z = 0u;
    c.skip_pre_flush = false;
    c.is_blit = false;
    c.is_ds_single_plane_blit = false;
    c.is_indirect = false;
    c.indirect_buf.reset();
    c.indirect_offset = 0u;
    if (c.buffers.capacity() > 64u || c.keep_bufs.capacity() > 64u) return;
    std::lock_guard<std::mutex> lk(cs_recycle_mu_);
    if (cs_recycle_pool_.size() < 16u) {
        cs_recycle_pool_.push_back(std::move(c));
    }
}

void NmMaliDevice::set_cb_error_callback(std::function<void(NmMaliCommandBuffer &)> fn) {
    std::lock_guard<std::mutex> lk(cb_err_cb_mu_);
    cb_error_cb_ = std::move(fn);
}

void NmMaliDevice::notify_cb_error(NmMaliCommandBuffer &cb) {
    std::function<void(NmMaliCommandBuffer &)> fn;
    {
        std::lock_guard<std::mutex> lk(cb_err_cb_mu_);
        fn = cb_error_cb_;
    }
    if (fn) fn(cb);
}

NmDeviceTelemetry NmMaliDevice::telemetry() const {
    return NmDeviceTelemetry{
        submits_compute_.load(),
        submits_render_.load(),
        submits_blit_.load(),
        buffer_alias_zero_copy_.load(),
        buffer_alias_shadowed_.load(),
        no_attachment_passes_.load(),
        single_plane_ds_blits_.load(),
        shader_compiles_cold_.load(),
        shader_hits_mem_.load(),
        shader_hits_disk_.load(),
        afbc_textures_created_.load(),
        memoryless_textures_created_.load(),
        memoryless_bytes_saved_.load(),
        batched_render_draws_.load(),
        indexed_draws_.load(),
        hsr_prepass_passes_.load(),
        iosurface_imports_.load(),
        iosurface_sync_flushed_.load(),
        iosurface_sync_skipped_.load(),
        scanout_fences_.load(),
        heap_suballocations_.load(),
        current_allocated_bytes_.load(),
        submits_hw_batch_.load(),
        chained_ops_total_.load(),
        intra_cs_flushes_.load(),
        dedup_desc_hits_.load(),
        backend_ ? backend_->wc_sync_skipped() : 0u,
        backend_ ? backend_->iokit_calls_saved() : 0u,
        planar_iosurface_imports_.load(),
        shadow_iosurface_fallbacks_.load(),
        mipmap_generations_.load(),
        msaa_resolve_passes_.load(),
        indirect_draws_.load(),
        indirect_dispatches_.load(),
        resource_wait_calls_.load(),
        resource_wait_matched_.load(),
        srt_dedup_hits_.load(),
        fau_dedup_hits_.load(),
        baked_desc_hits_.load(),
        bindless_partial_flushes_.load(),
        bindless_partial_flush_bytes_.load(),
        iosurface_bo_cache_hits_.load(),
        pso_cache_hits_.load(),
        partial_bbox_passes_.load(),
        partial_bbox_tiles_saved_.load(),
        cache_.stats().singleflight_waits,
        ycbcr_textures_created_.load(),
        ycbcr_conversions_.load(),
        ycbcr_seed_skips_.load(),
        surface_use_acquires_.load(),
        surface_use_releases_.load(),
        oom_iosurf_purges_.load(),
        ycbcr_cache_hits_.load(),
        ycbcr_conv_us_.load(),
        small_buf_slab_hits_.load(std::memory_order_relaxed),
        small_buf_slab_reuses_.load(std::memory_order_relaxed),
        small_buf_slab_allocs_.load(std::memory_order_relaxed),
    };
}

void NmMaliDevice::note_hw_batch(uint32_t op_count, uint32_t intra_flushes, uint32_t dedup_hits,
                                 uint32_t srt_dedup_hits, uint32_t fau_dedup_hits, uint32_t baked_desc_hits,
                                 uint32_t partial_bbox_passes, uint64_t partial_bbox_tiles_saved) {
    submits_hw_batch_.fetch_add(1u);
    chained_ops_total_.fetch_add(op_count);
    intra_cs_flushes_.fetch_add(intra_flushes);
    dedup_desc_hits_.fetch_add(dedup_hits);
    srt_dedup_hits_.fetch_add(srt_dedup_hits);
    fau_dedup_hits_.fetch_add(fau_dedup_hits);
    baked_desc_hits_.fetch_add(baked_desc_hits);
    if (partial_bbox_passes) partial_bbox_passes_.fetch_add(partial_bbox_passes);
    if (partial_bbox_tiles_saved) partial_bbox_tiles_saved_.fetch_add(partial_bbox_tiles_saved);
}

void NmMaliDevice::note_partial_bbox_pass(uint64_t tiles_saved) {
    partial_bbox_passes_.fetch_add(1u);
    if (tiles_saved) partial_bbox_tiles_saved_.fetch_add(tiles_saved);
}

void NmMaliDevice::note_snapopt_render_hits(uint32_t srt_dedup_hits, uint32_t fau_dedup_hits, uint32_t baked_desc_hits) {
    srt_dedup_hits_.fetch_add(srt_dedup_hits);
    fau_dedup_hits_.fetch_add(fau_dedup_hits);
    baked_desc_hits_.fetch_add(baked_desc_hits);
}

bool NmMaliDevice::check_and_mark_iosurface_seed(uint32_t surface_id, uint32_t cur_seed) {
    if (surface_id == 0u) return true;
    std::lock_guard<std::mutex> lk(iosurf_seed_mu_);
    if (iosurf_cleaned_seeds_.size() > 4096u) iosurf_cleaned_seeds_.clear();
    auto it = iosurf_cleaned_seeds_.find(surface_id);
    if (it != iosurf_cleaned_seeds_.end() && it->second == cur_seed) {
        return false;
    }
    iosurf_cleaned_seeds_[surface_id] = cur_seed;
    return true;
}

bool NmMaliDevice::register_iosurface_alias_once(uint64_t alias) {
    if (alias == 0u) return false;
    std::lock_guard<std::mutex> lk(iosurf_seed_mu_);
    if (iosurf_registered_aliases_.size() > 4096u) iosurf_registered_aliases_.clear();
    return iosurf_registered_aliases_.insert(alias).second;
}

void NmMaliDevice::invalidate_iosurface_seed(uint32_t surface_id) {
    if (surface_id == 0u) return;
    std::lock_guard<std::mutex> lk(iosurf_seed_mu_);
    iosurf_cleaned_seeds_.erase(surface_id);
}

void NmMaliDevice::forget_iosurface_alias(uint64_t alias) {
    if (alias == 0u) return;
    std::lock_guard<std::mutex> lk(iosurf_seed_mu_);
    iosurf_registered_aliases_.erase(alias);
}

uint64_t NmMaliDevice::bump_iosurface_gpu_write_gen(uint32_t surface_id) {
    if (surface_id == 0u) return 0u;
    const uint64_t g = next_iosurf_gpu_write_gen_.fetch_add(1u, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(iosurf_seed_mu_);
    if (iosurf_gpu_write_gen_.size() > 4096u) iosurf_gpu_write_gen_.clear();
    iosurf_gpu_write_gen_[surface_id] = g;
    return g;
}

uint64_t NmMaliDevice::get_iosurface_gpu_write_gen(uint32_t surface_id) {
    if (surface_id == 0u) return 0u;
    std::lock_guard<std::mutex> lk(iosurf_seed_mu_);
    auto it = iosurf_gpu_write_gen_.find(surface_id);
    return (it != iosurf_gpu_write_gen_.end()) ? it->second : 0u;
}

void NmMaliDevice::note_buffer_alias(bool zero_copy) {
    if (zero_copy) buffer_alias_zero_copy_.fetch_add(1u);
    else buffer_alias_shadowed_.fetch_add(1u);
}

void NmMaliDevice::note_submit_compute(bool is_blit, bool is_ds_single_plane) {
    if (is_blit) submits_blit_.fetch_add(1u);
    else submits_compute_.fetch_add(1u);
    if (is_ds_single_plane) single_plane_ds_blits_.fetch_add(1u);
}

void NmMaliDevice::note_submit_render(bool no_attachment, uint32_t draw_count,
                                      uint32_t indexed_count, bool hsr_active) {
    submits_render_.fetch_add(1u);
    if (no_attachment) no_attachment_passes_.fetch_add(1u);
    batched_render_draws_.fetch_add(draw_count);
    indexed_draws_.fetch_add(indexed_count);
    if (hsr_active) hsr_prepass_passes_.fetch_add(1u);
}

} // namespace nm::mali::rt

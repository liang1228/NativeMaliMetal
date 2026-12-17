// SPDX-License-Identifier: MIT
// Stage-10 NativeMaliMetal Phase 3–4: Pure C++20 Metal 3 Runtime Engine
// Directly bridges Metal 3 resource/command semantics to Phase 1 Valhall v13 Compiler,
// Phase 3 .nmvalhall Disk Cache, and Phase 2–4 pure C11 csf-mali-v13 CSF Emitter.
// Phase 4 adds: AFBC 16x16 Private textures, TBDR Memoryless (0 DRAM BO), Mali v13 HSR Prepass,
// Indexed Draws (UINT16/UINT32), True Multi-Draw Single-FBD Batching, inline set_*_bytes,
// zero-copy IOSurface/host import (BO_IMPORT), IOSurfaceGetSeed dirty-sync dedup,
// DPU RCH9 Scanout Write Fence, and MTLHeap/MTLFence/MTLEvent/MTLSharedEvent.
// Zero Vulkan, zero PanVK, zero metal2vulkan, zero Rust FFI.
#pragma once

#include "nm_mali_compiler.h"
#include "nm_mali_csf.h"
#include "nm_valhall_cache.hpp"
#include "nm_mali_small_handle_set.hpp"
#include "nm_mali_ycbcr.hpp"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <list>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace nm::mali::rt {

struct NmGpuAllocation {
    uint64_t handle = 0;
    uint64_t gpu_va = 0;
    uint8_t *cpu_ptr = nullptr;
    uint64_t size_bytes = 0;
    bool executable = false;
    bool external = false;      /* True for heap suballocations (BO lifetime owned by NmMaliHeap) */
    bool host_imported = false; /* True for BO_IMPORT zero-copy host/IOSurface allocations */
};

/* Pluggable hardware/simulation transport interface (SimPandecodeBackend on host, XringMaliLiveBackend on iPadOS 27). */
class INmMaliBackend {
public:
    virtual ~INmMaliBackend() = default;
    virtual const NmMaliCsfHwProps &hw_props() const = 0;
    virtual bool alloc_bo(uint64_t size, uint64_t align, bool executable, NmGpuAllocation &out) = 0;
    /* Wave 2.5b (v3.1): Allocate data BO skipping redundant WC memset(0) when caller overwrites 100% */
    virtual bool alloc_bo_uninit(uint64_t size, uint64_t align, NmGpuAllocation &out) {
        return alloc_bo(size, align, false, out);
    }
    virtual bool alloc_bo_gpu_only(uint64_t size, uint64_t align, NmGpuAllocation &out) {
        return alloc_bo(size, align, false, out);
    }
    virtual std::string last_alloc_error() const { return {}; }
    virtual bool import_host_bo(void *user_ptr, uint64_t size, bool read_only, NmGpuAllocation &out) = 0;
    /* Wave 3.0c P1-1: opt-in seed-tracked IOSurface import flag (defaults cleanly to import_host_bo) */
    virtual bool import_host_bo_ex(void *user_ptr, uint64_t size, bool read_only,
                                   bool /*seed_tracked*/, NmGpuAllocation &out) {
        return import_host_bo(user_ptr, size, read_only, out);
    }
    virtual void free_bo(const NmGpuAllocation &bo) = 0;
    virtual bool sync_cpu_to_gpu(const NmGpuAllocation &bo, uint64_t offset, uint64_t size) = 0;
    virtual bool sync_gpu_to_cpu(const NmGpuAllocation &bo, uint64_t offset, uint64_t size) = 0;
    virtual bool scanout_write_begin(uint64_t cmd_id, const uint64_t *aliases, uint32_t count) = 0;
    virtual bool scanout_write_end(uint64_t cmd_id, bool completed) = 0;
    virtual bool sync_written_aliases(const uint64_t * /*aliases*/, uint32_t /*count*/) { return true; }
    virtual bool sync_dirty_aliases(const uint64_t * /*aliases*/, uint32_t /*count*/) { return true; }
    virtual bool backend_handles_iosurface_pre_sync() const { return false; }
    virtual uint64_t wc_sync_skipped() const { return 0u; }
    virtual uint64_t iokit_calls_saved() const { return 0u; }
    virtual uint64_t tiler_heap_ctx_va() const = 0;
    virtual uint64_t tiler_first_chunk_va() const = 0;
    virtual uint32_t tiler_chunk_size() const = 0;
    virtual bool submit_compute(const NmMaliGpuArena &arena, const NmMaliCsfStreamOut &cs, std::string &err) = 0;
    virtual bool submit_render(const NmMaliGpuArena &arena, const NmMaliCsfRenderPassOut &rp, std::string &err) = 0;
    virtual bool submit_batch(const NmMaliGpuArena & /*arena*/, const NmMaliCsfBatchOut & /*batch*/, std::string &err) {
        err = "INmMaliBackend::submit_batch not implemented";
        return false;
    }
};

class NmMaliDevice;
class NmMaliHeap;
class NmMaliBuffer;
struct NmImportedIosurfaceBo;
struct NmSmallBufSlab;

class NmMaliTexture;
class NmMaliCommandBuffer;

enum class NmStorageMode : uint32_t {
    Shared     = 0, /* CPU + GPU linear shared memory */
    Private    = 1, /* GPU-only: auto-selects AFBC 16x16 on supported formats */
    Memoryless = 2, /* TBDR on-chip tilebuffer only: ZERO DRAM BO allocated! */
};

struct NmTextureDescriptor {
    uint32_t width = 1u;
    uint32_t height = 1u;
    uint32_t format = NM_MALI_CSF_FMT_RGBA8_UNORM; /* enum NmMaliCsfFormat */
    bool render_target = false;
    bool shader_read = true;
    bool shader_write = false;
    NmStorageMode storage_mode = NmStorageMode::Shared;
    bool allow_afbc = true;
    /* Phase 6 multi-dim, mipmap & MSAA fields (defaulted => 2D, 1 mip, 1 layer, 1x) */
    uint32_t tex_dim = NM_MALI_CSF_TEX_2D;
    uint32_t depth = 1u;
    uint32_t mipmap_levels = 1u;
    uint32_t array_length = 1u; /* Cube uses 6 * cube_count (1 auto-promoted to 6 for CUBE) */
    uint32_t sample_count = 1u;
    bool has_swizzle = false;
    uint8_t swizzle[4] = {
        NM_MALI_CSF_SWIZZLE_R, NM_MALI_CSF_SWIZZLE_G,
        NM_MALI_CSF_SWIZZLE_B, NM_MALI_CSF_SWIZZLE_A
    };
    /* Wave 2.9q: Apple private MTLTextureRotation (0=None, 1=90, 2=180, 3=270 QuartzCore Portrait) */
    uint8_t rotation = 0u;
};

enum class NmBlitAspect : uint32_t {
    Color = 0,
    DepthOnly = 1,
    StencilOnly = 2,
};

struct NmRenderPassColorDesc {
    std::shared_ptr<NmMaliTexture> texture = nullptr;
    bool clear_enable = false;
    float clear_rgba[4] = {0.0f, 0.0f, 0.0f, 1.0f};
    bool store_enable = true;
    bool load_existing = false; /* True for MTLLoadActionLoad */
    /* Phase 6 MSAA hardware resolve + mip/slice render target selection */
    std::shared_ptr<NmMaliTexture> resolve_texture = nullptr;
    uint32_t level = 0u;
    uint32_t slice = 0u;
    uint32_t resolve_level = 0u;
    uint32_t resolve_slice = 0u;
    bool y_invert = false;         /* G-B: MTLRenderPassColorAttachmentDescriptor.yInvert */
    bool resolve_y_invert = false; /* G-B: setColorResolveTexture:...yInvert:atIndex: */
};

struct NmRenderPassDepthDesc {
    std::shared_ptr<NmMaliTexture> texture = nullptr;
    bool clear_enable = false;
    float clear_depth = 1.0f;
    bool store_enable = true;
    bool load_existing = false; /* True for MTLLoadActionLoad */
    uint32_t level = 0u;
    uint32_t slice = 0u;
};

struct NmRenderPassStencilDesc {
    std::shared_ptr<NmMaliTexture> texture = nullptr;
    bool clear_enable = false;
    uint8_t clear_stencil = 0u;
    bool store_enable = true;
    bool load_existing = false; /* True for MTLLoadActionLoad */
    uint32_t level = 0u;
    uint32_t slice = 0u;
};

enum class NmVisibilityResultMode : uint32_t {
    Disabled = 0,
    Boolean  = 1,
    Counting = 2,
};

struct NmRenderPassDescriptor {
    std::vector<NmRenderPassColorDesc> colors; /* 0 entries => native NoAttachmentPass! */
    NmRenderPassDepthDesc depth{};
    NmRenderPassStencilDesc stencil{};
    uint32_t default_width = 0u;  /* Required for NoAttachmentPass when no attachments exist */
    uint32_t default_height = 0u;
    bool flip_viewport_y = true;
    bool enable_hsr_prepass = true; /* Phase 4: Mali v13 hardware HSR prepass when Z is present */
    std::shared_ptr<NmMaliBuffer> visibility_result_buffer = nullptr; /* M4 #87 occlusion query result buffer */
    bool point_coord_y_flip = false;    /* G1: false -> Metal top-left (0,0); true -> GLES bottom-left (0,0) */
    bool provoking_vertex_last = false; /* G1: false -> Metal first vertex; true -> GLES last vertex */
    bool opengl_mode_enabled = false;   /* G-A: MTLRenderPassDescriptor.openGLModeEnabled */
};

struct NmSamplerDescriptor {
    bool linear_filter = true;
    bool clamp_to_edge = true;
    bool normalized_coords = true;
    /* Phase 4b extended sampler descriptor fields */
    bool use_extended = false;
    uint32_t mag_filter = 1u;
    uint32_t min_filter = 1u;
    uint32_t mip_filter = 0u;
    uint32_t address_s = 1u;
    uint32_t address_t = 1u;
    uint32_t address_r = 1u;
    uint32_t compare_func = 8u;
    uint32_t max_anisotropy = 1u;
    uint32_t border_color = 0u;
    float lod_min = 0.0f;
    float lod_max = 31.0f;
};

struct NmRenderPipelineDescriptor {
    std::shared_ptr<struct NmMaliFunction> vertex_fn;
    std::shared_ptr<struct NmMaliFunction> fragment_fn;
    std::vector<std::shared_ptr<struct NmMaliFunction>> vertex_linked_fns;
    std::vector<std::shared_ptr<struct NmMaliFunction>> fragment_linked_fns;
    NmVertexDescriptor vertex_desc{};
    uint32_t color_formats[NM_MALI_CSF_MAX_RTS] = {};
    NmMaliCsfBlendState color_blends[NM_MALI_CSF_MAX_RTS] = {};
    uint32_t color_count = 0u;
    uint32_t depth_format = NM_MALI_CSF_FMT_NONE;
    uint32_t stencil_format = NM_MALI_CSF_FMT_NONE;
    bool alpha_to_coverage = false;
};

struct NmDeviceTelemetry {
    uint64_t submits_compute = 0;
    uint64_t submits_render = 0;
    uint64_t submits_blit = 0;
    uint64_t buffer_alias_zero_copy = 0;
    uint64_t buffer_alias_shadowed = 0;
    uint64_t no_attachment_passes = 0;
    uint64_t single_plane_ds_blits = 0;
    uint64_t shader_compiles_cold = 0;
    uint64_t shader_hits_mem = 0;
    uint64_t shader_hits_disk = 0;
    /* Phase 4 telemetry */
    uint64_t afbc_textures_created = 0;
    uint64_t memoryless_textures_created = 0;
    uint64_t memoryless_bytes_saved = 0;
    uint64_t batched_render_draws = 0;
    uint64_t indexed_draws = 0;
    uint64_t hsr_prepass_passes = 0;
    uint64_t iosurface_imports = 0;
    uint64_t iosurface_sync_flushed = 0;
    uint64_t iosurface_sync_skipped = 0;
    uint64_t scanout_fences = 0;
    uint64_t heap_suballocations = 0;
    uint64_t current_allocated_bytes = 0;
    /* Phase 5 performance telemetry */
    uint64_t submits_hw_batch = 0;
    uint64_t chained_ops_total = 0;
    uint64_t intra_cs_flushes = 0;
    uint64_t dedup_desc_hits = 0;
    uint64_t wc_sync_skipped = 0;
    uint64_t iokit_calls_saved = 0;
    /* Phase 6 telemetry */
    uint64_t planar_iosurface_imports = 0;
    uint64_t shadow_iosurface_fallbacks = 0;
    uint64_t mipmap_generations = 0;
    uint64_t msaa_resolve_passes = 0;
    uint64_t indirect_draws = 0;
    uint64_t indirect_dispatches = 0;
    uint64_t resource_wait_calls = 0;
    uint64_t resource_wait_matched = 0;
    /* Wave 2.3 SnapOpt telemetry */
    uint64_t srt_dedup_hits = 0;
    uint64_t fau_dedup_hits = 0;
    uint64_t baked_desc_hits = 0;
    uint64_t bindless_partial_flushes = 0;
    uint64_t bindless_partial_flush_bytes = 0;
    /* Wave 2.4 Smoothness v2 telemetry */
    uint64_t iosurface_bo_cache_hits = 0;
    uint64_t pso_cache_hits = 0;
    uint64_t partial_bbox_passes = 0;
    uint64_t partial_bbox_tiles_saved = 0;
    uint64_t compile_singleflight_waits = 0;
    /* Wave 2.5 v3 + v3.1 telemetry */
    uint64_t ycbcr_textures_created = 0;
    uint64_t ycbcr_conversions = 0;
    uint64_t ycbcr_seed_skips = 0;
    uint64_t surface_use_acquires = 0;
    uint64_t surface_use_releases = 0;
    uint64_t oom_iosurf_purges = 0;
    uint64_t ycbcr_cache_hits = 0;
    uint64_t ycbcr_conv_us = 0;
    /* Wave 3.0h Small-Buffer 1 MiB WC Slab Suballocator telemetry */
    uint64_t small_buf_slab_hits = 0;
    uint64_t small_buf_slab_reuses = 0;
    uint64_t small_buf_slab_allocs = 0;
};

/* Wave 2.3 SnapOpt §4.3 P2: RAII Bindless Slot Guard with weak_ptr<atomic<bool>> alive token (anti-UAF) */
using NmBindlessAliveToken = std::shared_ptr<std::atomic<bool>>;

class NmBindlessSlotGuard {
public:
    enum class Kind : uint8_t { None = 0, Texture = 1, Sampler = 2 };

    NmBindlessSlotGuard() noexcept = default;
    NmBindlessSlotGuard(std::weak_ptr<std::atomic<bool>> alive_token,
                        std::weak_ptr<NmMaliDevice> dev_weak,
                        uint32_t slot,
                        Kind kind) noexcept
        : alive_token_(std::move(alive_token)), dev_weak_(std::move(dev_weak)), slot_(slot), kind_(kind) {}
    ~NmBindlessSlotGuard() { release(); }

    NmBindlessSlotGuard(const NmBindlessSlotGuard &) = delete;
    NmBindlessSlotGuard &operator=(const NmBindlessSlotGuard &) = delete;

    NmBindlessSlotGuard(NmBindlessSlotGuard &&o) noexcept
        : alive_token_(std::move(o.alive_token_)),
          dev_weak_(std::move(o.dev_weak_)),
          slot_(o.slot_),
          kind_(o.kind_) {
        o.slot_ = 0u;
        o.kind_ = Kind::None;
    }

    NmBindlessSlotGuard &operator=(NmBindlessSlotGuard &&o) noexcept {
        if (this != &o) {
            release();
            alive_token_ = std::move(o.alive_token_);
            dev_weak_ = std::move(o.dev_weak_);
            slot_ = o.slot_;
            kind_ = o.kind_;
            o.slot_ = 0u;
            o.kind_ = Kind::None;
        }
        return *this;
    }

    uint32_t slot() const noexcept { return slot_; }
    bool valid() const noexcept { return kind_ != Kind::None && slot_ != 0u; }
    void release() noexcept;

private:
    std::weak_ptr<std::atomic<bool>> alive_token_;
    std::weak_ptr<NmMaliDevice> dev_weak_;
    uint32_t slot_ = 0u;
    Kind kind_ = Kind::None;
};

/* ---------------- Metal 3 Synchronization & Heap Primitives (Phase 4) ---------------- */

class NmMaliFence {
public:
    explicit NmMaliFence(uint64_t id) : id_(id) {}
    uint64_t fence_id() const { return id_; }

private:
    uint64_t id_ = 0u;
};

class NmMaliEvent {
public:
    virtual ~NmMaliEvent() = default;
    uint64_t signaled_value() const { return value_.load(std::memory_order_acquire); }
    virtual void set_signaled_value(uint64_t v) { value_.store(v, std::memory_order_release); }

protected:
    std::atomic<uint64_t> value_{0u};
};

class NmMaliSharedEvent final : public NmMaliEvent {
public:
    void set_signaled_value(uint64_t v) override;
    bool wait_until_signaled(uint64_t target_value, uint32_t timeout_ms) const;
    void notify_at_value(uint64_t target_value, std::function<void(uint64_t)> cb);

private:
    struct Listener {
        uint64_t target_value = 0u;
        std::function<void(uint64_t)> cb;
    };
    mutable std::mutex mu_;
    mutable std::condition_variable cv_;
    std::vector<Listener> listeners_;
};

class NmMaliHeap : public std::enable_shared_from_this<NmMaliHeap> {
public:
    NmMaliHeap(std::shared_ptr<NmMaliDevice> dev, NmGpuAllocation alloc, NmStorageMode storage_mode);
    ~NmMaliHeap();

    uint64_t size() const { return alloc_.size_bytes; }
    uint64_t used_size() const;
    uint64_t max_available_size(uint64_t align) const;
    NmStorageMode storage_mode() const { return storage_mode_; }

    std::shared_ptr<NmMaliBuffer> new_buffer(uint64_t length, std::string &err);
    std::shared_ptr<NmMaliBuffer> new_buffer_at_offset(uint64_t length, uint64_t offset, std::string &err);
    std::shared_ptr<NmMaliTexture> new_texture(const NmTextureDescriptor &desc, std::string &err);

private:
    bool suballocate(uint64_t bytes, uint64_t align, NmGpuAllocation &out);

    std::shared_ptr<NmMaliDevice> dev_;
    NmGpuAllocation alloc_{};
    NmStorageMode storage_mode_ = NmStorageMode::Shared;
    mutable std::mutex mu_;
    uint64_t cursor_ = 0u;
};

/* ---------------- Buffer & Texture ---------------- */

class NmMaliBuffer : public std::enable_shared_from_this<NmMaliBuffer> {
public:
    NmMaliBuffer(std::shared_ptr<NmMaliDevice> dev,
                 NmGpuAllocation alloc,
                 uint64_t logical_len,
                 uint64_t page_offset = 0u,
                 std::shared_ptr<NmMaliHeap> heap_owner = nullptr,
                 std::function<void()> deallocator = nullptr,
                 std::shared_ptr<NmSmallBufSlab> slab_owner = nullptr,
                 uint32_t slab_offset = 0u,
                 uint8_t slab_class = 0u);
    ~NmMaliBuffer();

    uint64_t gpu_va() const { return alloc_.gpu_va + page_offset_; }
    uint8_t *contents() const { return alloc_.cpu_ptr ? (alloc_.cpu_ptr + page_offset_) : nullptr; }
    uint64_t length() const { return logical_len_; }
    const NmGpuAllocation &allocation() const { return alloc_; }
    bool is_host_imported() const { return alloc_.host_imported; }
    bool is_slab_suballocated() const noexcept { return slab_owner_ != nullptr; }
    uint64_t bo_sync_offset() const noexcept { return slab_owner_ ? uint64_t(slab_offset_) : page_offset_; }
    const NmGpuAllocation &sync_allocation() const noexcept;
    bool sync_cpu_to_gpu(uint64_t offset, uint64_t size) const;
    bool sync_gpu_to_cpu(uint64_t offset, uint64_t size) const;
    void did_modify_range(uint64_t offset, uint64_t size);
    bool is_complete() const;
    void wait_until_complete() const;

    /* Metal 3 newTextureWithDescriptor:offset:bytesPerRow:
     * Uses 100% zero-copy direct VA alias when (gpu_va + offset) and bytes_per_row are 64B-aligned,
     * and transparently falls back to a 64B-aligned shadow linear BO when unaligned (fixes Freeform!). */
    std::shared_ptr<NmMaliTexture> new_texture_view(const NmTextureDescriptor &desc,
                                                    uint64_t byte_offset,
                                                    uint32_t bytes_per_row,
                                                    std::string &err);

private:
    std::shared_ptr<NmMaliDevice> dev_;
    NmGpuAllocation alloc_{};
    uint64_t logical_len_ = 0u;
    uint64_t page_offset_ = 0u;
    std::shared_ptr<NmMaliHeap> heap_owner_;
    std::function<void()> deallocator_;
    std::shared_ptr<NmSmallBufSlab> slab_owner_;
    uint32_t slab_offset_ = 0u;
    uint8_t slab_class_ = 0u;
};

class NmMaliTexture : public std::enable_shared_from_this<NmMaliTexture> {
public:
    NmMaliTexture(std::shared_ptr<NmMaliDevice> dev,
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
                  uint32_t tiling = NM_MALI_CSF_TILING_LINEAR,
                  bool memoryless = false,
                  std::shared_ptr<NmMaliHeap> heap_owner = nullptr,
                  std::shared_ptr<NmMaliTexture> parent_tex = nullptr);
    ~NmMaliTexture();

    std::shared_ptr<NmMaliTexture> new_texture_view(uint32_t pixel_format, std::string &err);
    std::shared_ptr<NmMaliTexture> new_texture_view(uint32_t pixel_format,
                                                    uint32_t tex_dim,
                                                    uint32_t first_level,
                                                    uint32_t level_count,
                                                    uint32_t first_layer,
                                                    uint32_t layer_count,
                                                    std::string &err,
                                                    bool apply_swizzle = false,
                                                    const uint8_t *view_swizzle = nullptr);

    void set_layout_ex(const NmMaliCsfImageLayoutEx &layout_ex);
    void set_view_range(uint32_t view_format, bool view_dim_override, uint32_t view_dim,
                        uint32_t first_level, uint32_t level_count,
                        uint32_t first_layer, uint32_t layer_count);
    void set_swizzle(bool has_swizzle, const uint8_t swizzle[4]);
    bool has_swizzle() const { return has_swizzle_; }
    uint8_t swizzle_channel(uint32_t idx) const {
        return (idx < 4u) ? swizzle_[idx] : static_cast<uint8_t>(NM_MALI_CSF_SWIZZLE_A);
    }
    void set_shadow_host_surface(uint8_t *host_ptr, uint32_t host_bpr, uint64_t host_plane_bytes);

    uint32_t width() const;
    uint32_t height() const;
    uint32_t depth() const;
    uint32_t base_width() const { return desc_.width; }
    uint32_t base_height() const { return desc_.height; }
    uint32_t base_depth() const { return desc_.depth ? desc_.depth : 1u; }
    uint32_t mipmap_level_count() const;
    uint32_t array_length() const;
    uint32_t sample_count() const { return desc_.sample_count ? desc_.sample_count : 1u; }
    uint32_t tex_dim() const { return view_dim_override_ ? view_dim_ : desc_.tex_dim; }
    uint32_t parent_relative_level() const { return first_level_; }
    uint32_t parent_relative_slice() const { return first_layer_; }
    uint32_t format() const { return view_format_ ? view_format_ : desc_.format; }
    uint32_t base_format() const { return desc_.format; }
    uint8_t rotation() const { return desc_.rotation; }
    NmStorageMode storage_mode() const { return desc_.storage_mode; }
    uint32_t tiling() const { return tiling_; }
    bool is_afbc() const { return tiling_ == NM_MALI_CSF_TILING_AFBC_16X16; }
    bool is_compressed() const { return nm_mali_csf_format_is_compressed(format()); }
    bool is_memoryless() const { return memoryless_; }
    bool has_layout_ex() const { return has_layout_ex_; }
    const NmMaliCsfImageLayoutEx &layout_ex() const { return layout_ex_; }
    uint64_t allocated_bytes() const { return memoryless_ ? 0u : alloc_.size_bytes; }
    uint64_t bo_handle() const { return memoryless_ ? 0u : alloc_.handle; }
    bool is_complete() const;
    void wait_until_complete() const;

    uint64_t gpu_va() const { return memoryless_ ? 0u : alloc_.gpu_va; }
    uint64_t primary_byte_offset() const { return primary_offset_; }
    uint64_t primary_gpu_va() const { return memoryless_ ? 0u : (alloc_.gpu_va + primary_offset_); }
    uint32_t row_stride_bytes() const { return row_stride_bytes_; }
    uint64_t mip_byte_offset(uint32_t level, uint32_t slice = 0u) const;
    uint64_t mip_gpu_va(uint32_t level, uint32_t slice = 0u) const;
    uint32_t mip_row_stride_bytes(uint32_t level) const;
    NmMaliCsfTextureBinding fill_csf_binding(uint32_t slot, bool is_storage,
                                             bool also_storage_table1 = false) const;

    /* Dual-plane Depth32Float_Stencil8 / Stencil8 accessors */
    bool has_depth_plane() const;
    bool has_stencil_plane() const;
    uint64_t depth_gpu_va() const;
    uint32_t depth_row_stride_bytes() const;
    uint64_t stencil_gpu_va() const;
    uint32_t stencil_row_stride_bytes() const;

    bool is_buffer_alias() const { return backing_buf_ != nullptr; }
    bool is_zero_copy_alias() const { return backing_buf_ != nullptr && !is_shadow_alias_; }
    bool is_shadow_alias() const { return is_shadow_alias_; }
    bool is_shader_read() const { return desc_.shader_read; }
    bool is_shader_write() const { return desc_.shader_write; }
    const std::shared_ptr<NmMaliBuffer> &backing_buffer() const { return backing_buf_; }

    /* Phase 4 IOSurface zero-copy import & seed-driven dirty sync */
    void configure_iosurface(uint32_t surface_id,
                             uint64_t host_alias_va,
                             std::function<uint32_t()> seed_reader,
                             bool is_scanout);
    void attach_iosurface_bo_holder(std::shared_ptr<NmImportedIosurfaceBo> holder) {
        iosurf_bo_holder_ = std::move(holder);
    }
    bool is_iosurface() const { return is_iosurface_; }
    bool is_scanout() const { return is_scanout_; }
    bool is_ycbcr_shadow() const { return ycbcr_source_ != nullptr; }
    uint32_t iosurface_id() const { return iosurface_id_; }
    uint64_t host_alias_va() const { return host_alias_va_; }
    bool sync_iosurface_if_dirty();
    void sync_iosurface_for_bindless_if_dirty();
    void mark_gpu_wrote_iosurface();

    /* Wave 2.5 V3.1: Bi-planar YCbCr -> RGB seed-tracked shadow conversion */
    struct NmYcbcrShadowBo {
        std::shared_ptr<INmMaliBackend> backend;
        std::weak_ptr<NmMaliDevice> dev_weak;
        NmGpuAllocation bo{};
        NmMaliCsfImageLayoutEx layout_ex{};
        uint32_t iosurface_id = 0u;
        std::mutex conv_mu;
        uint32_t last_seed = 0u;
        bool has_converted = false;
        ~NmYcbcrShadowBo();
    };
    struct YcbcrSource {
        NmYcbcrFormatSpec spec{};
        NmYcbcrMatrix matrix = NmYcbcrMatrix::BT709;
        bool full_range = false;
        std::function<bool(NmYcbcrLockedPlanes &)> lock_planes;
        std::function<void()> unlock_planes;
        std::shared_ptr<void> owner_guard;
        std::shared_ptr<NmYcbcrShadowBo> shadow_bo;
        std::mutex conv_mu;
        uint32_t last_seed = 0u;
        bool has_converted = false;
    };
    void attach_ycbcr_source(std::shared_ptr<YcbcrSource> src) { ycbcr_source_ = std::move(src); }
    bool sync_ycbcr_if_dirty(bool force = false);

    /* Wave 2.5 V3.3 (T108): In-flight command-buffer IOSurface use-count hooks */
    struct SurfaceUseHooks {
        uint64_t dedup_key = 0u;
        std::function<void()> inc_use;
        std::function<void()> dec_use;
        std::shared_ptr<void> owner_guard;
    };
    void set_surface_use_hooks(std::shared_ptr<SurfaceUseHooks> hooks) { surface_use_hooks_ = std::move(hooks); }
    const std::shared_ptr<SurfaceUseHooks> &surface_use_hooks() const { return surface_use_hooks_; }

    /* Wave 2.9q: GPU-accelerated rotated IOSurface physical backing (zero-copy imported scanout BO) */
    struct NmRotatedPhysState {
        std::shared_ptr<NmImportedIosurfaceBo> phys_bo;
        uint64_t phys_plane_offset = 0u;
        uint32_t phys_bpr = 0u;
        uint32_t phys_w = 0u;
        uint32_t phys_h = 0u;
        uint64_t phys_avail_bytes = 0u;
        std::atomic<bool> needs_in{true};
        std::atomic<uint32_t> last_gpu_written_seed{0u};
        std::atomic<uint64_t> last_gpu_write_gen{0u};
        std::atomic<bool> has_gpu_written{false};
    };
    void set_rotated_phys_state(std::shared_ptr<NmRotatedPhysState> st) { rot_phys_state_ = std::move(st); }
    const std::shared_ptr<NmRotatedPhysState> &rotated_phys_state() const { return rot_phys_state_; }
    bool has_gpu_rot_backing() const;
    bool needs_gpu_rot_in(bool &out_dirty_alias);
    void mark_gpu_rot_synced_in();
    void mark_gpu_rot_written();

    /* Sync unaligned backing buffer / IOSurface <-> 64B-aligned shadow GPU BO (bounds-safe & rotation-aware) */
    void sync_shadow_in();
    void sync_shadow_out();

    uint32_t bindless_slot() const { return bindless_slot_.load(std::memory_order_acquire); }
    void set_bindless_slot(uint32_t slot) { bindless_slot_.store(slot, std::memory_order_release); }
    void attach_bindless_guard(NmBindlessSlotGuard guard) {
        const uint32_t s = guard.slot();
        bindless_guard_ = std::move(guard);
        bindless_slot_.store(s, std::memory_order_release);
    }

    bool replace_region(uint32_t x, uint32_t y, uint32_t w, uint32_t h,
                        const void *src, uint32_t src_bytes_per_row);
    bool replace_region_ex(uint32_t x, uint32_t y, uint32_t z,
                           uint32_t w, uint32_t h, uint32_t d,
                           uint32_t level, uint32_t slice,
                           const void *src, uint32_t src_bytes_per_row,
                           uint32_t src_bytes_per_image = 0u);
    bool get_bytes(void *dst, uint32_t dst_bytes_per_row,
                   uint32_t x, uint32_t y, uint32_t w, uint32_t h);
    bool get_bytes_ex(void *dst, uint32_t dst_bytes_per_row, uint32_t dst_bytes_per_image,
                      uint32_t x, uint32_t y, uint32_t z,
                      uint32_t w, uint32_t h, uint32_t d,
                      uint32_t level, uint32_t slice);

private:
    std::shared_ptr<NmMaliDevice> dev_;
    NmTextureDescriptor desc_{};
    NmGpuAllocation alloc_{};
    bool owns_alloc_ = false;
    uint64_t primary_offset_ = 0u;
    uint32_t row_stride_bytes_ = 0u;
    uint64_t stencil_offset_ = 0u;
    uint32_t stencil_row_stride_bytes_ = 0u;
    std::shared_ptr<NmMaliBuffer> backing_buf_;
    uint64_t backing_buf_offset_ = 0u;
    uint32_t backing_buf_row_stride_ = 0u;
    bool is_shadow_alias_ = false;
    uint32_t tiling_ = NM_MALI_CSF_TILING_LINEAR;
    bool memoryless_ = false;
    std::shared_ptr<NmMaliHeap> heap_owner_;
    std::shared_ptr<NmMaliTexture> parent_tex_;

    /* Phase 6 multi-dim, mipmap, texture-view & unaligned IOSurface shadow state */
    bool has_layout_ex_ = false;
    NmMaliCsfImageLayoutEx layout_ex_{};
    uint32_t view_format_ = 0u;
    bool view_dim_override_ = false;
    uint32_t view_dim_ = NM_MALI_CSF_TEX_2D;
    uint32_t first_level_ = 0u;
    uint32_t level_count_ = 0u;
    uint32_t first_layer_ = 0u;
    uint32_t layer_count_ = 0u;
    bool has_swizzle_ = false;
    uint8_t swizzle_[4] = {
        NM_MALI_CSF_SWIZZLE_R, NM_MALI_CSF_SWIZZLE_G,
        NM_MALI_CSF_SWIZZLE_B, NM_MALI_CSF_SWIZZLE_A
    };
    uint8_t *shadow_host_ptr_ = nullptr;
    uint32_t shadow_host_bpr_ = 0u;
    uint64_t shadow_host_plane_bytes_ = 0u;

    /* Phase 4 IOSurface state */
    bool is_iosurface_ = false;
    bool is_scanout_ = false;
    uint32_t iosurface_id_ = 0u;
    uint64_t host_alias_va_ = 0u;
    std::function<uint32_t()> seed_reader_;
    uint32_t last_synced_seed_ = 0u;
    bool has_synced_once_ = false;
    std::shared_ptr<NmImportedIosurfaceBo> iosurf_bo_holder_;
    std::shared_ptr<NmRotatedPhysState> rot_phys_state_;
    std::shared_ptr<YcbcrSource> ycbcr_source_;
    std::shared_ptr<SurfaceUseHooks> surface_use_hooks_;
    std::atomic<uint32_t> bindless_slot_{0u};
    NmBindlessSlotGuard bindless_guard_{};
};

struct NmMaliSampler {
    NmSamplerDescriptor desc{};
    std::weak_ptr<NmMaliDevice> dev_weak;
    std::atomic<uint32_t> bindless_slot_{0u};
    NmBindlessSlotGuard bindless_guard_{};
    ~NmMaliSampler();
};

struct NmMaliDepthStencilState {
    NmMaliCsfDepthStencilState csf{};
    NmMaliCsfBakedDepthStencil baked{};
};

struct NmMaliLibrary : public std::enable_shared_from_this<NmMaliLibrary> {
    static uint64_t next_library_uid() noexcept {
        static std::atomic<uint64_t> counter{1u};
        return counter.fetch_add(1u, std::memory_order_relaxed);
    }
    uint64_t library_uid = next_library_uid(); /* Wave 2.4 v2: monotonic UID prevents raw-pointer heap ABA in PSO cache */
    std::vector<uint8_t> raw_air_bytes; /* Raw Apple AIR bitcode or MTLB bytes */
    uint8_t raw_air_sha256[32] = {};    /* Precomputed ONCE at library load (avoids re-hashing 11 MB QuartzCore per PSO!) */
    bool has_raw_air_sha256 = false;
    std::vector<NmMaliLibraryFunctionInfo> inspected_functions;
    std::unordered_map<std::string, size_t> inspected_func_index; /* O(1) lookup by entry name */
    struct PrebuiltEntry {
        nm::air::AirModule mod;
        nm::air::AirEntryPointMeta ep;
    };
    std::vector<PrebuiltEntry> prebuilt_entries;
    std::vector<std::string> function_names() const;
    std::shared_ptr<NmMaliFunction> new_function(const std::string &name, std::string &err);
    std::shared_ptr<NmMaliFunction> new_function_with_constants(
        const std::string &name,
        const std::unordered_map<uint32_t, nm::air::FuncConstBinding> &constants,
        std::string &err,
        const std::vector<NmNamedFuncConst> &named_constants = {});
};

struct NmMaliFunction {
    std::shared_ptr<NmMaliLibrary> library;
    std::string entry_name;
    std::string specialized_name; /* MTLFunctionDescriptor.specializedName (link symbol alias) */
    uint32_t stage = NM_AIR_STAGE_UNKNOWN;
    int32_t prebuilt_index = -1; /* >=0 if backed by PrebuiltEntry, else raw_air_bytes */
    std::unordered_map<uint32_t, nm::air::FuncConstBinding> func_constants;
    std::vector<NmNamedFuncConst> named_func_constants;

    const std::string &export_name() const {
        return specialized_name.empty() ? entry_name : specialized_name;
    }
};

struct NmExecCodeSlab {
    std::shared_ptr<INmMaliBackend> backend;
    std::weak_ptr<NmMaliDevice> dev_weak;
    NmGpuAllocation bo{};
    uint64_t used = 0u;
    ~NmExecCodeSlab();
};

/* Persistent suballocated non-executable GPU slab for pre-baked immutable PSO descriptors
 * (MALI_SHADER_PROGRAM, static MALI_BLEND, pure-const FAU). */
struct NmDescSlab {
    std::shared_ptr<INmMaliBackend> backend;
    std::weak_ptr<NmMaliDevice> dev_weak;
    NmGpuAllocation bo{};
    uint64_t used = 0u;
    ~NmDescSlab();
};

/* Wave 3.0h: Ref-counted 1 MiB WC small-buffer suballocation slab (256B..64KiB, 9 Po2 classes).
 * Every live slab-backed NmMaliBuffer holds a shared_ptr<NmSmallBufSlab>, preventing VM_UNMAP
 * or slot reuse while in-flight CBs (keep_bufs) or texture views reference the buffer. */
struct NmSmallBufSlab {
    static constexpr uint64_t kSlabBytes        = 1024ULL * 1024ULL;
    static constexpr uint64_t kMinSlotBytes     = 256ULL;
    static constexpr uint64_t kMaxSuballocBytes = 64ULL * 1024ULL;
    static constexpr uint32_t kNumClasses       = 9u; /* 256B..64KiB */

    std::shared_ptr<INmMaliBackend> backend;
    std::weak_ptr<NmMaliDevice> dev_weak;
    NmGpuAllocation bo{};
    uint64_t bump_cursor = 0u;
    uint32_t live_allocs = 0u;
    uint16_t free_class_mask = 0u;
    uint8_t lane = 0u; /* 0 = zero-init lane, 1 = uninit/init-data lane */
    bool zero_fresh = false;
    bool active_in_pool = true;
    std::array<std::vector<uint32_t>, kNumClasses> free_offsets;
    ~NmSmallBufSlab();
};

/* Wave 2.4 Smoothness v2: Ref-counted imported IOSurface GPU BO with strict teardown order
 * (invalidate_seed + forget_alias + free_bo BEFORE releasing CFRetain owner_guard). */
struct NmImportedIosurfaceBo {
    std::shared_ptr<INmMaliBackend> backend;
    std::weak_ptr<NmMaliDevice> dev_weak;
    NmGpuAllocation bo{};
    uint64_t host_alias_va = 0u;
    uint32_t iosurface_id = 0u;
    bool writable = false;
    bool seed_tracked = false;
    std::shared_ptr<void> owner_guard;
    ~NmImportedIosurfaceBo();
};

struct NmGpuScratchBo {
    std::shared_ptr<INmMaliBackend> backend;
    NmGpuAllocation bo{};
    ~NmGpuScratchBo();
};

struct NmUploadedShaderBo {
    std::weak_ptr<NmMaliDevice> dev_weak;
    std::shared_ptr<NmExecCodeSlab> exec_slab;
    NmGpuAllocation code_bo{};
    NmMaliCsfShaderDesc desc{};
    std::vector<NmMaliCsfFauImm> fau_imms;
    std::vector<NmMaliCsfInlineSamplerDesc> inline_samplers;
    std::vector<uint8_t> varying_layout_bytes;
    std::vector<NmMaliVaryingTag> vs_output_tags;
    uint16_t fs_blend_src_type[8] = {};
    uint16_t fs_blend_src1_type = 0u;
    uint64_t storage_tex_mask[2] = {0u, 0u};
    uint64_t sampled_tex_mask[2] = {0u, 0u};
    uint64_t cube_txf_tex_mask[2] = {0u, 0u};
    uint32_t vs_clip_distance_array_size = 0u;
    std::string debug_name;
    ~NmUploadedShaderBo();
};

struct NmMaliComputePipeline {
    std::shared_ptr<NmUploadedShaderBo> cs;
    NmValhallCacheLookupSource cache_source = NmValhallCacheLookupSource::Miss;
    uint32_t max_total_threads_per_tg() const { return 1024u; }
    uint32_t thread_execution_width() const { return 16u; } /* Valhall v13 warp = 16 lanes */
};

struct NmMaliRenderPipeline {
    std::shared_ptr<NmUploadedShaderBo> vs;
    std::shared_ptr<NmUploadedShaderBo> fs;
    NmValhallCacheLookupSource vs_cache_source = NmValhallCacheLookupSource::Miss;
    NmValhallCacheLookupSource fs_cache_source = NmValhallCacheLookupSource::Miss;
    NmMaliCsfBlendState color_blends[NM_MALI_CSF_MAX_RTS] = {};
    uint32_t color_formats[NM_MALI_CSF_MAX_RTS] = {};
    uint32_t color_count = 0u;
    uint32_t depth_format = NM_MALI_CSF_FMT_NONE;
    uint32_t stencil_format = NM_MALI_CSF_FMT_NONE;
    bool alpha_to_coverage = false;
    std::shared_ptr<NmDescSlab> desc_slab;
    NmMaliCsfBakedRenderPipeline baked{};
};

/* Inline byte binding (setBytes / setVertexBytes / setFragmentBytes) */
struct NmInlineBytesBinding {
    uint32_t slot = 0u;
    std::vector<uint8_t> bytes;
};

/* M2: Exact axis-aligned uniform CSF sub-grid decomposition for dispatchThreads (1..8 pieces). */
struct NmNonUniformGridPiece {
    uint32_t grid_x = 1u, grid_y = 1u, grid_z = 1u;
    uint32_t local_x = 1u, local_y = 1u, local_z = 1u;
    uint32_t base_wg_x = 0u, base_wg_y = 0u, base_wg_z = 0u;
    uint32_t base_global_x = 0u, base_global_y = 0u, base_global_z = 0u;
    uint32_t total_grid_x = 1u, total_grid_y = 1u, total_grid_z = 1u;
    uint32_t threads_per_grid_x = 1u, threads_per_grid_y = 1u, threads_per_grid_z = 1u;
};

std::vector<NmNonUniformGridPiece> nm_mali_decompose_nonuniform_grid(
    uint32_t tx, uint32_t ty, uint32_t tz,
    uint32_t lx, uint32_t ly, uint32_t lz);

/* ---------------- Recorded Command Encoders ---------------- */

class NmMaliComputeEncoder {
public:
    explicit NmMaliComputeEncoder(NmMaliCommandBuffer &cb);
    void set_pipeline(std::shared_ptr<NmMaliComputePipeline> pso);
    void set_buffer(std::shared_ptr<NmMaliBuffer> buf, uint64_t offset, uint32_t slot);
    void set_buffer_offset(uint64_t offset, uint32_t slot);
    void set_bytes(const void *data, uint64_t length, uint32_t slot);
    void set_texture(std::shared_ptr<NmMaliTexture> tex, uint32_t slot);
    void set_sampler(std::shared_ptr<NmMaliSampler> smp, uint32_t slot);
    void set_sampler(std::shared_ptr<NmMaliSampler> smp, float lod_min_clamp, float lod_max_clamp, uint32_t slot);
    void set_threadgroup_memory_length(uint32_t length, uint32_t slot);
    void use_resource_texture(std::shared_ptr<NmMaliTexture> tex, bool read, bool write);
    void use_resource_buffer(std::shared_ptr<NmMaliBuffer> buf);
    void update_fence(std::shared_ptr<NmMaliFence> fence);
    void wait_for_fence(std::shared_ptr<NmMaliFence> fence);
    void dispatch_threadgroups(uint32_t gx, uint32_t gy, uint32_t gz,
                               uint32_t tgx = 0u, uint32_t tgy = 0u, uint32_t tgz = 0u);
    void dispatch_threadgroups_indirect(std::shared_ptr<NmMaliBuffer> indirect_buf, uint64_t indirect_offset,
                                        uint32_t tgx = 0u, uint32_t tgy = 0u, uint32_t tgz = 0u);
    void dispatch_threads(uint32_t tx, uint32_t ty, uint32_t tz, uint32_t tgx, uint32_t tgy, uint32_t tgz);
    void end_encoding();

private:
    struct BoundBuf { uint32_t slot; std::shared_ptr<NmMaliBuffer> buf; uint64_t offset; };
    struct BoundTex { uint32_t slot; std::shared_ptr<NmMaliTexture> tex; };
    struct BoundSmp {
        uint32_t slot;
        std::shared_ptr<NmMaliSampler> smp;
        bool has_lod_override = false;
        float lod_min = 0.0f;
        float lod_max = 31.0f;
    };
    struct BoundTgMem { uint32_t slot; uint32_t length; };
    struct UsedTex { std::shared_ptr<NmMaliTexture> tex; bool read; bool write; };

    static constexpr uint32_t kMaxBufSlots = 31u;
    static constexpr uint32_t kMaxSmpSlots = 16u;
    static constexpr uint32_t kInlineTexCap = 16u;
    struct BufSlot { std::shared_ptr<NmMaliBuffer> buf; uint64_t offset = 0u; };
    struct SmpSlot {
        std::shared_ptr<NmMaliSampler> smp;
        bool has_lod_override = false;
        float lod_min = 0.0f;
        float lod_max = 31.0f;
    };

    void populate_recorded_bindings_impl(void *op_ptr,
                                         bool first_piece, bool last_piece) const;

    NmMaliCommandBuffer &cb_;
    std::shared_ptr<NmMaliComputePipeline> pso_;
    BufSlot buf_slots_[kMaxBufSlots]{};
    uint32_t buf_mask_ = 0u;
    std::vector<BoundBuf> buf_overflow_;
    std::vector<NmInlineBytesBinding> inline_bufs_;
    BoundTex tex_inline_[kInlineTexCap]{};
    uint32_t tex_count_ = 0u;
    std::vector<BoundTex> tex_overflow_;
    SmpSlot smp_slots_[kMaxSmpSlots]{};
    uint16_t smp_mask_ = 0u;
    std::vector<BoundSmp> smp_overflow_;
    std::vector<BoundTgMem> tg_mems_;
    std::vector<UsedTex> used_texs_;
    std::vector<std::shared_ptr<NmMaliBuffer>> used_bufs_;
    bool ended_ = false;
};

class NmMaliRenderEncoder {
public:
    struct SubordinateSink;

    NmMaliRenderEncoder(NmMaliCommandBuffer &cb, NmRenderPassDescriptor pass);
    NmMaliRenderEncoder(NmMaliCommandBuffer &cb, NmRenderPassDescriptor pass,
                        std::shared_ptr<SubordinateSink> subordinate_sink);
    ~NmMaliRenderEncoder();

    void set_pipeline(std::shared_ptr<NmMaliRenderPipeline> pso);
    void set_depth_stencil_state(std::shared_ptr<NmMaliDepthStencilState> dss);
    void set_stencil_reference_value(uint8_t ref);
    void set_stencil_reference_values(uint8_t front_ref, uint8_t back_ref);
    void set_cull_mode(bool cull_front, bool cull_back, bool front_face_cw);
    void set_depth_clip_mode(bool clamp);
    void set_depth_bias(float bias, float slope_scale, float clamp);
    void set_viewport(float ox, float oy, float w, float h, float znear, float zfar);
    void set_scissor_rect(uint32_t x, uint32_t y, uint32_t w, uint32_t h);
    void set_blend_color(float r, float g, float b, float a);
    void set_vertex_buffer(std::shared_ptr<NmMaliBuffer> buf, uint64_t offset, uint32_t slot);
    void set_vertex_buffer_offset(uint64_t offset, uint32_t slot);
    void set_vertex_bytes(const void *data, uint64_t length, uint32_t slot);
    void set_vertex_texture(std::shared_ptr<NmMaliTexture> tex, uint32_t slot);
    void set_vertex_sampler(std::shared_ptr<NmMaliSampler> smp, uint32_t slot);
    void set_vertex_sampler(std::shared_ptr<NmMaliSampler> smp, float lod_min_clamp, float lod_max_clamp, uint32_t slot);
    void set_fragment_buffer(std::shared_ptr<NmMaliBuffer> buf, uint64_t offset, uint32_t slot);
    void set_fragment_buffer_offset(uint64_t offset, uint32_t slot);
    void set_fragment_bytes(const void *data, uint64_t length, uint32_t slot);
    void set_fragment_texture(std::shared_ptr<NmMaliTexture> tex, uint32_t slot);
    void set_fragment_sampler(std::shared_ptr<NmMaliSampler> smp, uint32_t slot);
    void set_fragment_sampler(std::shared_ptr<NmMaliSampler> smp, float lod_min_clamp, float lod_max_clamp, uint32_t slot);
    void set_visibility_result_mode(NmVisibilityResultMode mode, uint64_t offset);
    /* G1 OpenGL ES deferred pass mutations & viewport/provoking/restart hooks */
    void set_color_store_action(uint32_t index, bool store_enable, bool resolve_enable = false);
    void set_depth_store_action(bool store_enable);
    void set_stencil_store_action(bool store_enable);
    void set_color_resolve_texture(uint32_t index,
                                   std::shared_ptr<NmMaliTexture> texture,
                                   uint32_t level,
                                   uint32_t slice,
                                   bool y_invert = false);
    void set_viewport_transform_enabled(bool enabled);
    void set_provoking_vertex_last(bool last);
    void set_primitive_restart_enabled(bool enabled);
    void use_resource_texture(std::shared_ptr<NmMaliTexture> tex, bool read, bool write);
    void use_resource_buffer(std::shared_ptr<NmMaliBuffer> buf);
    void update_fence(std::shared_ptr<NmMaliFence> fence);
    void wait_for_fence(std::shared_ptr<NmMaliFence> fence);

    void draw_primitives(uint32_t primitive, uint32_t first_vertex, uint32_t vertex_count,
                         uint32_t instance_count = 1u, uint32_t base_instance = 0u);
    void draw_primitives_indirect(uint32_t primitive,
                                  std::shared_ptr<NmMaliBuffer> indirect_buf,
                                  uint64_t indirect_offset);
    void draw_indexed_primitives(uint32_t primitive, uint32_t index_count, uint32_t index_type,
                                 std::shared_ptr<NmMaliBuffer> index_buf, uint64_t index_buf_offset,
                                 uint32_t instance_count = 1u, uint32_t base_vertex = 0u,
                                 uint32_t base_instance = 0u);
    void draw_indexed_primitives_indirect(uint32_t primitive, uint32_t index_type,
                                          std::shared_ptr<NmMaliBuffer> index_buf, uint64_t index_buf_offset,
                                          std::shared_ptr<NmMaliBuffer> indirect_buf, uint64_t indirect_offset);
    void end_encoding();

private:
    struct BoundBuf { uint32_t slot; std::shared_ptr<NmMaliBuffer> buf; uint64_t offset; };
    struct BoundTex { uint32_t slot; std::shared_ptr<NmMaliTexture> tex; };
    struct BoundSmp {
        uint32_t slot;
        std::shared_ptr<NmMaliSampler> smp;
        bool has_lod_override = false;
        float lod_min = 0.0f;
        float lod_max = 31.0f;
    };

    void append_draw(uint32_t primitive, uint32_t vertex_or_index_count, uint32_t instance_count,
                     uint32_t first_or_base_vertex, uint32_t base_instance,
                     uint32_t index_type, std::shared_ptr<NmMaliBuffer> index_buf,
                     uint64_t index_buf_offset,
                     std::shared_ptr<NmMaliBuffer> indirect_buf = nullptr,
                     uint64_t indirect_offset = 0u);

    NmMaliCommandBuffer &cb_;
    NmRenderPassDescriptor pass_;
    std::shared_ptr<NmMaliRenderPipeline> pso_;
    std::shared_ptr<NmMaliDepthStencilState> dss_;
    uint8_t stencil_ref_ = 0u;
    uint8_t stencil_back_ref_ = 0u;
    bool has_stencil_ref_ = false;
    bool cull_front_ = false;
    bool cull_back_ = false;
    bool front_face_cw_ = true; /* Metal MTLRenderCommandEncoder default: MTLWindingClockwise */
    bool depth_clamp_ = false;
    bool depth_bias_enable_ = false;
    float depth_bias_units_ = 0.0f;
    float depth_bias_slope_scale_ = 0.0f;
    float depth_bias_clamp_ = 0.0f;
    bool has_viewport_ = false;
    float vp_ox_ = 0.0f, vp_oy_ = 0.0f, vp_w_ = 0.0f, vp_h_ = 0.0f, vp_zn_ = 0.0f, vp_zf_ = 1.0f;
    bool has_scissor_ = false;
    uint32_t sc_x_ = 0, sc_y_ = 0, sc_w_ = 0, sc_h_ = 0;
    bool has_blend_const_ = false;
    float blend_const_rgba_[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    struct InlineSlot {
        uint8_t small[256] = {};
        std::vector<uint8_t> large;
        uint32_t len = 0u;
        const uint8_t *data() const noexcept { return (len <= sizeof(small)) ? small : large.data(); }
        bool assign_and_check_changed(const uint8_t *p, uint32_t n) {
            if (len == n && n > 0u && std::memcmp(data(), p, n) == 0) return false;
            len = n;
            if (n <= sizeof(small)) {
                large.clear();
                std::memcpy(small, p, n);
            } else {
                large.assign(p, p + n);
            }
            return true;
        }
        void clear() noexcept { len = 0u; large.clear(); }
    };

    /* Lock-free 32-bit dirty-bit state tracker + stack-inline binding tables (zero per-draw heap allocs!) */
    uint32_t dirty_mask_ = NM_MALI_DIRTY_ALL_STATE;
    bool has_recorded_draw_ = false;
    uint32_t last_primitive_ = UINT32_MAX;
    uint32_t last_vs_buf_off_ = 0u, last_vs_buf_cnt_ = 0u;
    uint32_t last_vs_tex_off_ = 0u, last_vs_tex_cnt_ = 0u;
    uint32_t last_vs_smp_off_ = 0u, last_vs_smp_cnt_ = 0u;
    uint32_t last_vs_inl_off_ = 0u, last_vs_inl_cnt_ = 0u;
    uint32_t last_fs_buf_off_ = 0u, last_fs_buf_cnt_ = 0u;
    uint32_t last_fs_tex_off_ = 0u, last_fs_tex_cnt_ = 0u;
    uint32_t last_fs_smp_off_ = 0u, last_fs_smp_cnt_ = 0u;
    uint32_t last_fs_inl_off_ = 0u, last_fs_inl_cnt_ = 0u;

    static constexpr uint32_t kMaxBufSlots = 31u;
    static constexpr uint32_t kMaxSmpSlots = 16u;
    static constexpr uint32_t kInlineTexCap = 16u;
    struct BufSlot { std::shared_ptr<NmMaliBuffer> buf; uint64_t offset = 0u; };
    struct SmpSlot {
        std::shared_ptr<NmMaliSampler> smp;
        bool has_lod_override = false;
        float lod_min = 0.0f;
        float lod_max = 31.0f;
    };
    struct TexTable {
        BoundTex inline_items[kInlineTexCap];
        uint32_t count = 0u;
        std::vector<BoundTex> overflow;
        bool set(uint32_t slot, std::shared_ptr<NmMaliTexture> tex);
        const BoundTex *data() const noexcept { return overflow.empty() ? inline_items : overflow.data(); }
        uint32_t size() const noexcept { return overflow.empty() ? count : static_cast<uint32_t>(overflow.size()); }
    };

    BufSlot vs_buf_slots_[kMaxBufSlots]{};
    BufSlot fs_buf_slots_[kMaxBufSlots]{};
    uint32_t vs_buf_mask_ = 0u;
    uint32_t fs_buf_mask_ = 0u;
    InlineSlot vs_inline_slots_[kMaxBufSlots]{};
    InlineSlot fs_inline_slots_[kMaxBufSlots]{};
    uint32_t vs_inline_mask_ = 0u;
    uint32_t fs_inline_mask_ = 0u;
    TexTable vs_texs_{};
    TexTable fs_texs_{};
    SmpSlot vs_smp_slots_[kMaxSmpSlots]{};
    SmpSlot fs_smp_slots_[kMaxSmpSlots]{};
    uint16_t vs_smp_mask_ = 0u;
    uint16_t fs_smp_mask_ = 0u;

    struct PendingDrawStorage;
    std::unique_ptr<PendingDrawStorage> pending_;
    std::shared_ptr<SubordinateSink> subordinate_sink_;
    NmVisibilityResultMode visibility_mode_ = NmVisibilityResultMode::Disabled;
    uint64_t visibility_offset_ = 0u;
    bool disable_viewport_transform_ = false;
    bool disable_primitive_restart_ = false;
    bool ended_ = false;
};

/* M5 #55: True Metal MTLParallelRenderCommandEncoder with thread-safe subordinate recording
 * and deterministic creation-order splice into ONE RecordedRenderPass on end_encoding(). */
class NmMaliParallelRenderEncoder {
public:
    NmMaliParallelRenderEncoder(NmMaliCommandBuffer &cb, NmRenderPassDescriptor pass);
    ~NmMaliParallelRenderEncoder();

    std::unique_ptr<NmMaliRenderEncoder> new_render_encoder();
    void set_color_store_action(uint32_t index, bool store_enable, bool resolve_enable = false);
    void set_depth_store_action(bool store_enable);
    void set_stencil_store_action(bool store_enable);
    void set_color_resolve_texture(uint32_t index,
                                   std::shared_ptr<NmMaliTexture> texture,
                                   uint32_t level,
                                   uint32_t slice,
                                   bool y_invert = false);
    void end_encoding();

private:
    NmMaliCommandBuffer &cb_;
    mutable std::mutex mu_;
    NmRenderPassDescriptor pass_;
    std::vector<std::shared_ptr<NmMaliRenderEncoder::SubordinateSink>> sinks_;
    bool ended_ = false;
};

class NmMaliBlitEncoder {
public:
    explicit NmMaliBlitEncoder(NmMaliCommandBuffer &cb);
    bool copy_from_buffer(std::shared_ptr<NmMaliBuffer> src, uint64_t src_offset,
                          std::shared_ptr<NmMaliBuffer> dst, uint64_t dst_offset,
                          uint64_t byte_size);
    bool fill_buffer(std::shared_ptr<NmMaliBuffer> dst, uint64_t byte_offset,
                     uint64_t byte_size, uint8_t value);
    bool copy_from_buffer_to_texture(std::shared_ptr<NmMaliBuffer> src, uint64_t src_offset,
                                     uint32_t src_bytes_per_row,
                                     std::shared_ptr<NmMaliTexture> dst,
                                     uint32_t dst_x, uint32_t dst_y,
                                     uint32_t width, uint32_t height,
                                     NmBlitAspect aspect = NmBlitAspect::Color,
                                     uint32_t dst_level = 0u, uint32_t dst_slice = 0u);
    bool copy_from_texture_to_buffer(std::shared_ptr<NmMaliTexture> src,
                                     uint32_t src_x, uint32_t src_y,
                                     uint32_t width, uint32_t height,
                                     std::shared_ptr<NmMaliBuffer> dst, uint64_t dst_offset,
                                     uint32_t dst_bytes_per_row,
                                     NmBlitAspect aspect = NmBlitAspect::Color,
                                     uint32_t src_level = 0u, uint32_t src_slice = 0u);
    bool copy_from_texture_to_texture(std::shared_ptr<NmMaliTexture> src,
                                      uint32_t src_x, uint32_t src_y,
                                      std::shared_ptr<NmMaliTexture> dst,
                                      uint32_t dst_x, uint32_t dst_y,
                                      uint32_t width, uint32_t height,
                                      NmBlitAspect aspect = NmBlitAspect::Color,
                                      uint32_t src_level = 0u, uint32_t src_slice = 0u,
                                      uint32_t dst_level = 0u, uint32_t dst_slice = 0u);
    bool generate_mipmaps(std::shared_ptr<NmMaliTexture> tex);
    void update_fence(std::shared_ptr<NmMaliFence> fence);
    void wait_for_fence(std::shared_ptr<NmMaliFence> fence);
    void end_encoding();

private:
    NmMaliCommandBuffer &cb_;
    bool ended_ = false;
};

enum class NmCommandBufferStatus : uint32_t {
    NotEnqueued = 0,
    Enqueued = 1,
    Committed = 2,
    Scheduled = 3,
    Completed = 4,
    Error = 5,
};

struct NmMaliQueueState;
class NmMaliCommandQueue;

class NmMaliCommandBuffer : public std::enable_shared_from_this<NmMaliCommandBuffer> {
public:
    explicit NmMaliCommandBuffer(std::shared_ptr<NmMaliDevice> dev,
                                 std::weak_ptr<NmMaliQueueState> queue_state = {});
    ~NmMaliCommandBuffer();

    std::unique_ptr<NmMaliComputeEncoder> new_compute_encoder();
    std::unique_ptr<NmMaliRenderEncoder> new_render_encoder(const NmRenderPassDescriptor &pass);
    std::unique_ptr<NmMaliParallelRenderEncoder> new_parallel_render_encoder(const NmRenderPassDescriptor &pass);
    std::unique_ptr<NmMaliBlitEncoder> new_blit_encoder();

    void encode_signal_event(std::shared_ptr<NmMaliEvent> ev, uint64_t value);
    void encode_wait_for_event(std::shared_ptr<NmMaliEvent> ev, uint64_t value);
    void enqueue();
    void add_scheduled_handler(std::function<void(NmMaliCommandBuffer &)> fn);
    void add_completed_handler(std::function<void(NmMaliCommandBuffer &)> fn);
    void commit();
    void wait_until_scheduled();
    void wait_until_completed();
    bool commit_and_wait(std::string &err);
    NmCommandBufferStatus status() const { return status_.load(std::memory_order_acquire); }
    std::string last_error() const;
    double kernel_start_time() const;
    double kernel_end_time() const;
    double gpu_start_time() const;
    double gpu_end_time() const;

    /* Internal execution entry called by NmMaliCommandQueue worker thread */
    void execute_on_queue_thread(const std::shared_ptr<NmMaliQueueState> &active_q = nullptr);

    /* Internal recording hooks used by encoders */
    struct RecordedCompute {
        std::shared_ptr<NmMaliComputePipeline> pso;
        std::vector<NmMaliCsfBufferBinding> buffers;
        std::vector<NmInlineBytesBinding> inline_buffers;
        std::vector<NmMaliCsfTextureBinding> textures;
        std::vector<NmMaliCsfSamplerBinding> samplers;
        std::vector<std::shared_ptr<NmMaliTexture>> shadow_reads;
        std::vector<std::shared_ptr<NmMaliTexture>> shadow_writes;
        std::vector<std::shared_ptr<NmMaliTexture>> iosurface_reads;
        std::vector<std::shared_ptr<NmMaliTexture>> iosurface_writes;
        std::vector<std::shared_ptr<NmMaliBuffer>> keep_bufs;
        std::vector<std::shared_ptr<NmMaliTexture>> keep_texs;
        uint32_t gx = 1, gy = 1, gz = 1;
        uint32_t tgx = 0, tgy = 0, tgz = 0;
        uint32_t dynamic_wls_bytes = 0u;
        /* M2 non-uniform sub-grid metadata (0 -> uniform default) */
        uint32_t base_wg_x = 0u, base_wg_y = 0u, base_wg_z = 0u;
        uint32_t total_gx = 0u, total_gy = 0u, total_gz = 0u;
        uint32_t base_global_x = 0u, base_global_y = 0u, base_global_z = 0u;
        uint32_t tpg_x = 0u, tpg_y = 0u, tpg_z = 0u;
        bool skip_pre_flush = false;
        bool is_blit = false;
        bool is_ds_single_plane_blit = false;
        /* Phase 6 indirect dispatch */
        bool is_indirect = false;
        std::shared_ptr<NmMaliBuffer> indirect_buf;
        uint64_t indirect_offset = 0u;
    };

    struct RecordedDraw {
        std::shared_ptr<NmMaliRenderPipeline> pso;
        std::shared_ptr<NmMaliDepthStencilState> dss;
        uint8_t stencil_ref = 0u;
        uint8_t stencil_back_ref = 0u;
        bool has_stencil_ref = false;
        bool cull_front = false, cull_back = false, front_face_cw = false;
        bool depth_clamp = false;
        bool depth_bias_enable = false;
        float depth_bias_units = 0.0f;
        float depth_bias_slope_scale = 0.0f;
        float depth_bias_clamp = 0.0f;
        bool has_viewport = false;
        float vp_ox = 0.0f, vp_oy = 0.0f, vp_w = 0.0f, vp_h = 0.0f, vp_zn = 0.0f, vp_zf = 1.0f;
        bool has_scissor = false;
        uint32_t sc_x = 0, sc_y = 0, sc_w = 0, sc_h = 0;
        bool has_blend_const = false;
        float blend_const_rgba[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        uint32_t dirty_mask = NM_MALI_DIRTY_ALL_STATE;
        uint32_t vs_buf_off = 0u, vs_buf_cnt = 0u;
        uint32_t vs_inl_off = 0u, vs_inl_cnt = 0u;
        uint32_t vs_tex_off = 0u, vs_tex_cnt = 0u;
        uint32_t vs_smp_off = 0u, vs_smp_cnt = 0u;
        uint32_t fs_buf_off = 0u, fs_buf_cnt = 0u;
        uint32_t fs_inl_off = 0u, fs_inl_cnt = 0u;
        uint32_t fs_tex_off = 0u, fs_tex_cnt = 0u;
        uint32_t fs_smp_off = 0u, fs_smp_cnt = 0u;
        uint32_t primitive = NM_MALI_CSF_PRIM_TRIANGLES;
        uint32_t vertex_count = 0, instance_count = 1, first_vertex = 0, base_instance = 0;
        uint32_t index_type = NM_MALI_CSF_INDEX_NONE;
        uint64_t index_buffer_gpu_va = 0u;
        uint32_t index_buffer_size_bytes = 0u;
        uint32_t index_offset = 0u;
        /* Phase 6 indirect draw */
        bool is_indirect = false;
        std::shared_ptr<NmMaliBuffer> indirect_buf;
        uint64_t indirect_offset = 0u;
        /* M4 #87 occlusion query */
        NmVisibilityResultMode visibility_mode = NmVisibilityResultMode::Disabled;
        uint64_t visibility_offset = 0u;
        /* G1 OpenGL ES per-draw hooks */
        bool disable_viewport_transform = false;
        bool disable_primitive_restart = false;
    };

    struct RecordedInlineSlice {
        uint32_t slot = 0u;
        uint32_t data_off = 0u;
        uint32_t data_len = 0u;
    };

    struct RecordedRenderPass {
        NmRenderPassDescriptor pass;
        std::vector<RecordedDraw> draws;
        std::vector<NmMaliCsfBufferBinding> vs_buf_pool;
        std::vector<NmMaliCsfBufferBinding> fs_buf_pool;
        std::vector<NmMaliCsfTextureBinding> vs_tex_pool;
        std::vector<NmMaliCsfTextureBinding> fs_tex_pool;
        std::vector<NmMaliCsfSamplerBinding> vs_smp_pool;
        std::vector<NmMaliCsfSamplerBinding> fs_smp_pool;
        std::vector<RecordedInlineSlice> vs_inl_pool;
        std::vector<RecordedInlineSlice> fs_inl_pool;
        std::vector<uint8_t> inline_data_pool;
        std::vector<std::shared_ptr<NmMaliBuffer>> keep_bufs;
        std::vector<std::shared_ptr<NmMaliTexture>> keep_texs;
        std::vector<std::shared_ptr<NmMaliTexture>> shadow_reads;
        std::vector<std::shared_ptr<NmMaliTexture>> iosurface_reads;
        std::vector<std::shared_ptr<NmMaliTexture>> shadow_writes;
        std::vector<std::shared_ptr<NmMaliTexture>> iosurface_writes;
    };

    struct RecordedEventOp {
        std::shared_ptr<NmMaliEvent> ev;
        uint64_t value = 0u;
        bool is_signal = false;
    };

    struct RecordedOp {
        enum class Kind { Compute, RenderPass, EventOp } kind = Kind::Compute;
        RecordedCompute compute;
        RecordedRenderPass render_pass;
        RecordedEventOp event_op;
    };

    void record_compute(RecordedCompute op);
    void record_render_pass(RecordedRenderPass op);
    bool uses_resource(uint64_t bo_handle, uint32_t iosurface_id, uint64_t host_alias_va) const;
    bool uses_buffer_va(uint64_t gpu_va) const { return gpu_va != 0u && used_buffer_vas_.contains(gpu_va); }
    std::shared_ptr<NmMaliDevice> device() const { return dev_; }

private:
    void collect_used_resources();
    void release_surface_uses() noexcept;
    void record_kernel_end();
    void fire_scheduled_handlers();
    void finish_with_status(NmCommandBufferStatus final_status, const std::string &err_msg);

    std::shared_ptr<NmMaliDevice> dev_;
    std::weak_ptr<NmMaliQueueState> queue_state_;
    std::vector<RecordedOp> ops_;
    NmSmallHandleSet<uint64_t, 32u> used_bo_handles_;
    NmSmallHandleSet<uint64_t, 32u> used_buffer_vas_;
    NmSmallHandleSet<uint32_t, 32u> used_iosurface_ids_;
    NmSmallHandleSet<uint64_t, 32u> used_host_aliases_;
    std::mutex surface_use_mu_;
    std::vector<std::shared_ptr<NmMaliTexture::SurfaceUseHooks>> held_surface_uses_;
    mutable std::mutex state_mu_;
    std::condition_variable state_cv_;
    std::vector<std::function<void(NmMaliCommandBuffer &)>> scheduled_handlers_;
    std::vector<std::function<void(NmMaliCommandBuffer &)>> completed_handlers_;
    bool scheduled_fired_ = false;
    std::atomic<bool> scheduled_fired_atomic_{false};
    bool completed_fired_ = false;
    bool completed_handlers_done_ = false;
    bool commit_submitted_ = false;
    uint64_t queue_slot_id_ = 0u;
    std::atomic<NmCommandBufferStatus> status_{NmCommandBufferStatus::NotEnqueued};
    std::string last_error_;
    double kernel_start_time_ = 0.0;
    double kernel_end_time_ = 0.0;
    double gpu_start_time_ = 0.0;
    double gpu_end_time_ = 0.0;
};

struct NmMaliQueueState : public std::enable_shared_from_this<NmMaliQueueState> {
    struct QueueSlot {
        uint64_t id = 0u;
        std::weak_ptr<NmMaliCommandBuffer> weak_cb;
        std::shared_ptr<NmMaliCommandBuffer> committed_cb;
        bool committed = false;
        bool abandoned = false;
    };

    explicit NmMaliQueueState(std::shared_ptr<NmMaliDevice> d) : dev(std::move(d)) {}
    ~NmMaliQueueState();

    uint64_t reserve_slot(const std::shared_ptr<NmMaliCommandBuffer> &cb);
    void commit_slot(uint64_t slot_id, std::shared_ptr<NmMaliCommandBuffer> cb);
    void abandon_slot(uint64_t slot_id);
    void submit_async(std::shared_ptr<NmMaliCommandBuffer> cb);
    uint64_t ensure_tls_bo_on_worker(uint64_t required_bytes);
    uint64_t ensure_wls_bo_on_worker(uint64_t required_bytes);
    uint64_t ensure_geom_buf_bo_on_worker();
    uint64_t ensure_sample_pos_bo_on_worker();
    NmGpuAllocation *ensure_arena_bo_on_worker(uint64_t required_bytes);

    std::shared_ptr<NmMaliDevice> dev;
    NmGpuAllocation tls_bo{};
    NmGpuAllocation wls_bo{};
    NmGpuAllocation geom_buf_bo{};
    NmGpuAllocation sample_pos_bo{};
    NmGpuAllocation arena_bo{};
    /* Wave 3.0c P1-2: cached WB staging buffer for CSF/descriptor assembly before 1 sequential WC memcpy */
    std::vector<uint8_t> arena_shadow_buf;

    /* Wave 2.4 v2: Persistent worker-thread-only batch scratch containers (0 per-CB heap churn!) */
    struct OpTelemetryNote {
        bool is_compute = false;
        bool is_blit = false;
        bool is_ds_blit = false;
        bool no_att = false;
        uint32_t draws = 0u;
        uint32_t indexed = 0u;
        bool hsr_req = false;
        bool msaa_resolve = false;
    };
    struct WorkerBatchScratch {
        std::deque<NmMaliCsfComputeDispatch> cs_disps;
        std::vector<std::vector<NmMaliCsfBufferBinding>> cs_bufs_pool;
        size_t cs_bufs_used = 0u;
        std::vector<std::shared_ptr<NmMaliComputePipeline>> yflip_pso_refs;
        std::deque<NmMaliCsfRenderPass> rp_descs;
        std::vector<std::vector<NmMaliCsfDrawCall>> rp_draws_pool;
        std::vector<std::vector<NmMaliCsfBufferBinding>> rp_flat_bufs_pool;
        size_t rp_used = 0u;
        std::vector<NmMaliCsfBatchOp> batch_ops;
        std::vector<OpTelemetryNote> op_notes;

        void reset_for_segment() {
            cs_disps.clear();
            cs_bufs_used = 0u;
            yflip_pso_refs.clear();
            rp_descs.clear();
            rp_used = 0u;
            batch_ops.clear();
            op_notes.clear();
        }
        void release_refs_after_cb() {
            yflip_pso_refs.clear();
            cs_disps.clear();
            rp_descs.clear();
            batch_ops.clear();
            op_notes.clear();
            cs_bufs_used = 0u;
            rp_used = 0u;
        }
    };
    WorkerBatchScratch batch_scratch;

    std::mutex mu;
    std::condition_variable cv;
    std::deque<QueueSlot> slots;
    uint64_t next_slot_id = 1u;
    std::thread worker;
    bool worker_started = false;
    bool stop = false;
};

class NmMaliCommandQueue : public std::enable_shared_from_this<NmMaliCommandQueue> {
public:
    explicit NmMaliCommandQueue(std::shared_ptr<NmMaliDevice> dev);
    ~NmMaliCommandQueue();
    std::shared_ptr<NmMaliCommandBuffer> new_command_buffer();
    void submit_async(std::shared_ptr<NmMaliCommandBuffer> cb);

private:
    std::shared_ptr<NmMaliQueueState> state_;
};

class NmMaliDevice : public std::enable_shared_from_this<NmMaliDevice> {
public:
    NmMaliDevice(std::shared_ptr<INmMaliBackend> backend, std::string cache_dir);
    ~NmMaliDevice();

    const std::string &name() const { return name_; }
    uint32_t gpu_core_count() const { return backend_->hw_props().core_count; }
    uint32_t minimum_linear_texture_alignment(uint32_t /*format*/) const { return 64u; }
    uint64_t max_buffer_length() const { return 256ULL * 1024ULL * 1024ULL; }
    uint64_t recommended_max_working_set_size() const { return 6ULL * 1024ULL * 1024ULL * 1024ULL; }
    uint64_t current_allocated_size() const { return current_allocated_bytes_.load(std::memory_order_relaxed); }
    INmMaliBackend &backend() { return *backend_; }
    NmValhallDiskCache &shader_cache() { return cache_; }
    void set_system_cache_dir(const std::string &dir) { cache_.set_system_cache_dir(dir); }
    void set_cache_world_readable(bool en) { cache_.set_world_readable(en); }
    void heap_texture_size_and_align(const NmTextureDescriptor &desc, uint64_t &out_size, uint64_t &out_align) const;
    void heap_buffer_size_and_align(uint64_t length, uint64_t &out_size, uint64_t &out_align) const;

    std::shared_ptr<NmMaliCommandQueue> new_command_queue();
    std::shared_ptr<NmMaliBuffer> new_buffer(uint64_t length, const void *initial_data, std::string &err);
    std::shared_ptr<NmMaliBuffer> new_buffer_no_copy(void *host_ptr, uint64_t length, bool read_only,
                                                     std::function<void()> deallocator, std::string &err);
    std::shared_ptr<NmMaliTexture> new_texture(const NmTextureDescriptor &desc, std::string &err);
    std::shared_ptr<NmMaliTexture> new_texture_from_iosurface(
        const NmTextureDescriptor &desc,
        void *host_ptr,
        uint64_t alloc_size,
        uint32_t bytes_per_row,
        uint32_t iosurface_id,
        std::function<uint32_t()> seed_reader,
        bool is_scanout,
        std::string &err);
    /* Phase 6 P6-1: Unified root-base planar IOSurface import (Plane 0 & Plane 1 share ONE host_alias_va_,
     * with transparent 64B-aligned shadow fallback when a plane offset/stride is unaligned!) */
    std::shared_ptr<NmMaliTexture> new_texture_from_iosurface_planar(
        const NmTextureDescriptor &desc,
        void *root_base_ptr,
        uint64_t total_alloc_size,
        uint64_t plane_offset,
        uint32_t bytes_per_row,
        uint32_t iosurface_id,
        std::function<uint32_t()> seed_reader,
        bool is_scanout,
        std::string &err,
        std::shared_ptr<void> owner_guard = nullptr,
        uint32_t surface_plane_width = 0u,
        uint32_t surface_plane_height = 0u);
    std::shared_ptr<NmMaliTexture> new_texture_from_ycbcr_iosurface(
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
        std::string &err);
    bool alloc_bo_with_oom_retry(uint64_t size, uint64_t align, bool executable, NmGpuAllocation &out);
    bool alloc_bo_uninit_with_oom_retry(uint64_t size, uint64_t align, NmGpuAllocation &out);
    bool alloc_bo_gpu_only_with_oom_retry(uint64_t size, uint64_t align, NmGpuAllocation &out);
    bool purge_idle_iosurface_bo_cache();
    void set_iosurface_idle_limits(size_t max_entries, uint64_t max_bytes) {
        std::lock_guard<std::mutex> lk(iosurf_bo_mu_);
        iosurf_idle_max_entries_ = max_entries ? max_entries : 1u;
        iosurf_idle_max_bytes_ = max_bytes;
    }
    void clear_iosurface_bo_cache();
    std::shared_ptr<NmMaliHeap> new_heap(uint64_t size, NmStorageMode storage_mode, std::string &err);
    std::shared_ptr<NmMaliFence> new_fence();
    std::shared_ptr<NmMaliEvent> new_event();
    std::shared_ptr<NmMaliSharedEvent> new_shared_event();
    std::shared_ptr<NmMaliSampler> new_sampler(const NmSamplerDescriptor &desc);
    std::shared_ptr<NmMaliDepthStencilState> new_depth_stencil_state(const NmMaliCsfDepthStencilState &desc);

    std::shared_ptr<NmMaliLibrary> new_library_with_air_bytes(const void *bytes, size_t size, std::string &err);
    std::shared_ptr<NmMaliLibrary> new_library_with_prebuilt(std::vector<NmMaliLibrary::PrebuiltEntry> entries);

    std::shared_ptr<NmMaliComputePipeline> new_compute_pipeline(
        const std::shared_ptr<NmMaliFunction> &fn,
        const NmMaliCompileOptions &opts,
        std::string &err);

    std::shared_ptr<NmMaliComputePipeline> new_compute_pipeline(
        const std::shared_ptr<NmMaliFunction> &fn,
        const std::vector<std::shared_ptr<NmMaliFunction>> &linked_fns,
        const NmMaliCompileOptions &opts,
        std::string &err);

    std::shared_ptr<NmMaliRenderPipeline> new_render_pipeline(
        const NmRenderPipelineDescriptor &desc,
        const NmMaliCompileOptions &opts,
        std::string &err);

    /* Built-in Valhall v13 compute blit pipelines & empty depth-only FS (lazy-compiled & .nmvalhall-cached) */
    std::shared_ptr<NmMaliComputePipeline> get_blit_copy_u32_pso(std::string &err);
    std::shared_ptr<NmMaliComputePipeline> get_blit_fill_u32_pso(std::string &err);
    std::shared_ptr<NmMaliComputePipeline> get_blit_2d_u32_pso(std::string &err);
    std::shared_ptr<NmMaliComputePipeline> get_blit_2d_u8_pso(std::string &err);
    std::shared_ptr<NmMaliComputePipeline> get_mipmap_box2d_u8x4_pso(std::string &err);
    std::shared_ptr<NmMaliComputePipeline> get_mipmap_box2d_u8_pso(std::string &err);
    std::shared_ptr<NmMaliComputePipeline> get_mipmap_downsample_2d_pso(std::string &err);
    std::shared_ptr<NmMaliComputePipeline> get_yflip_inplace_u32_pso(std::string &err);
    std::shared_ptr<NmMaliComputePipeline> get_yflip_inplace_u8_pso(std::string &err);
    std::shared_ptr<NmMaliComputePipeline> get_rot_2d_u32_pso(std::string &err);
    std::shared_ptr<NmUploadedShaderBo> get_empty_depth_only_fs(std::string &err);
    uint64_t rotated_gpu_blits() const { return rotated_gpu_blits_.load(std::memory_order_relaxed); }
    void note_rotated_gpu_blit() { rotated_gpu_blits_.fetch_add(1u, std::memory_order_relaxed); }
    bool get_or_compile_blend_shader(uint32_t color_format,
                                     uint32_t rt_idx,
                                     uint32_t nr_samples,
                                     uint16_t src0_nir_type,
                                     uint16_t src1_nir_type,
                                     const NmMaliCsfBlendState &bs,
                                     const float blend_const_rgba[4],
                                     uint64_t fs_code_gpu_va,
                                     uint64_t &out_gpu_va,
                                     std::string &err);
    bool get_or_compile_fb_load_shader(const NmMaliCsfFbLoadShaderKey &key,
                                       NmMaliCsfFbLoadShader &out_shader,
                                       std::string &err);

    NmDeviceTelemetry telemetry() const;
    uint64_t cb_cpu_us() const { return cb_cpu_us_.load(std::memory_order_relaxed); }
    uint64_t cb_done_us() const { return cb_done_us_.load(std::memory_order_relaxed); }
    void note_cb_cpu_us(uint64_t us) { cb_cpu_us_.fetch_add(us, std::memory_order_relaxed); }
    void note_cb_done_us(uint64_t us) { cb_done_us_.fetch_add(us, std::memory_order_relaxed); }
    uint64_t next_scanout_cmd_id() { return next_scanout_cmd_id_.fetch_add(1u) + 1u; }

    /* Telemetry bump helpers */
    void note_alloc_bytes(uint64_t bytes) { current_allocated_bytes_.fetch_add(bytes, std::memory_order_relaxed); }
    void note_free_bytes(uint64_t bytes) { current_allocated_bytes_.fetch_sub(bytes, std::memory_order_relaxed); }
    void note_buffer_alias(bool zero_copy);
    void note_submit_compute(bool is_blit, bool is_ds_single_plane);
    void note_submit_render(bool no_attachment, uint32_t draw_count, uint32_t indexed_count, bool hsr_active);
    void note_afbc_texture() { afbc_textures_created_.fetch_add(1u); }
    void note_memoryless_texture(uint64_t saved_bytes) {
        memoryless_textures_created_.fetch_add(1u);
        memoryless_bytes_saved_.fetch_add(saved_bytes);
    }
    void note_iosurface_import() { iosurface_imports_.fetch_add(1u); }
    void note_planar_iosurface_import() { planar_iosurface_imports_.fetch_add(1u); }
    void note_shadow_iosurface_fallback() { shadow_iosurface_fallbacks_.fetch_add(1u); }
    void note_mipmap_generation() { mipmap_generations_.fetch_add(1u); }
    void note_msaa_resolve_pass() { msaa_resolve_passes_.fetch_add(1u); }
    void note_indirect_draw() { indirect_draws_.fetch_add(1u); }
    void note_indirect_dispatch() { indirect_dispatches_.fetch_add(1u); }
    void note_ycbcr_texture() { ycbcr_textures_created_.fetch_add(1u, std::memory_order_relaxed); }
    void note_ycbcr_conversion(bool converted, uint64_t elapsed_us = 0u) {
        if (converted) {
            ycbcr_conversions_.fetch_add(1u, std::memory_order_relaxed);
            if (elapsed_us) ycbcr_conv_us_.fetch_add(elapsed_us, std::memory_order_relaxed);
        } else {
            ycbcr_seed_skips_.fetch_add(1u, std::memory_order_relaxed);
        }
    }
    void note_ycbcr_cache_hit() { ycbcr_cache_hits_.fetch_add(1u, std::memory_order_relaxed); }
    void note_surface_use_acquire() { surface_use_acquires_.fetch_add(1u, std::memory_order_relaxed); }
    void note_surface_use_release() { surface_use_releases_.fetch_add(1u, std::memory_order_relaxed); }
    void note_iosurface_sync(bool flushed) {
        if (flushed) iosurface_sync_flushed_.fetch_add(1u);
        else iosurface_sync_skipped_.fetch_add(1u);
    }
    void note_scanout_fence() { scanout_fences_.fetch_add(1u); }
    void note_heap_suballoc() { heap_suballocations_.fetch_add(1u); }
    void note_hw_batch(uint32_t op_count, uint32_t intra_flushes, uint32_t dedup_hits,
                       uint32_t srt_dedup_hits = 0u, uint32_t fau_dedup_hits = 0u, uint32_t baked_desc_hits = 0u,
                       uint32_t partial_bbox_passes = 0u, uint64_t partial_bbox_tiles_saved = 0u);
    void note_snapopt_render_hits(uint32_t srt_dedup_hits, uint32_t fau_dedup_hits, uint32_t baked_desc_hits);
    void note_partial_bbox_pass(uint64_t tiles_saved);
    NmMaliCommandBuffer::RecordedRenderPass acquire_recorded_rp();
    void recycle_recorded_rp(NmMaliCommandBuffer::RecordedRenderPass &&r);
    NmMaliCommandBuffer::RecordedCompute acquire_recorded_compute();
    void recycle_recorded_compute(NmMaliCommandBuffer::RecordedCompute &&c);
    void release_small_buf_slab_slot(const std::shared_ptr<NmSmallBufSlab> &slab,
                                     uint32_t offset, uint8_t cls) noexcept;
    bool purge_idle_small_buf_slabs();
    void set_cb_error_callback(std::function<void(NmMaliCommandBuffer &)> fn);
    void notify_cb_error(NmMaliCommandBuffer &cb);

    /* Phase 5: Device-level shared IOSurface seed & seedSynced alias tracking across texture views */
    bool check_and_mark_iosurface_seed(uint32_t surface_id, uint32_t cur_seed);
    bool register_iosurface_alias_once(uint64_t alias);
    void invalidate_iosurface_seed(uint32_t surface_id);
    void forget_iosurface_alias(uint64_t alias);
    uint64_t bump_iosurface_gpu_write_gen(uint32_t surface_id);
    uint64_t get_iosurface_gpu_write_gen(uint32_t surface_id);

    /* Device-persistent Mali v13 TILER_HEAP descriptor (1:1 with backend tiler_heap_ctx_va,
     * initialized once and mutated in-place by Mali CSF hardware across all queues & render passes). */
    uint64_t ensure_tiler_heap_desc_bo();

    /* Device-shared GPU-only TLS & WLS scratch BOs (shared across queues, zero CPU mmap, refcounted across in-flight CBs). */
    std::shared_ptr<NmGpuScratchBo> acquire_tls_scratch_bo(uint64_t required_bytes);
    std::shared_ptr<NmGpuScratchBo> acquire_wls_scratch_bo(uint64_t required_bytes);

    /* Resource-level synchronization for -[MTLResource waitUntilComplete] (QuartzCore wait_for_surface)
     * and hazard-free CPU texture readback (getBytes:). */
    void register_in_flight_cb(const std::shared_ptr<NmMaliCommandBuffer> &cb);
    void unregister_in_flight_cb(const NmMaliCommandBuffer *cb);
    bool is_texture_complete(const NmMaliTexture &tex) const;
    bool is_buffer_complete(const NmMaliBuffer &buf) const;
    void wait_for_texture(const NmMaliTexture &tex);
    void wait_for_buffer(const NmMaliBuffer &buf);
    size_t in_flight_cb_count() const;

    /* Tier-2 Argument Buffer bindless resource IDs (SRT Table 2 textures, Table 3 samplers).
     * Lazy-allocates a single 552 KiB GPU pool BO on first call (0 bytes overhead for non-Tier2 processes). */
    uint64_t get_texture_resource_id(const std::shared_ptr<NmMaliTexture> &tex);
    uint64_t get_sampler_resource_id(const std::shared_ptr<NmMaliSampler> &smp);
    void release_texture_resource_id(uint32_t slot);
    void release_sampler_resource_id(uint32_t slot);
    void attach_bindless_tables(NmMaliCsfResourceBindings &bindings) const;
    uint64_t flush_bindless_dirty_ranges() const;
    NmBindlessAliveToken bindless_alive_token() const;
    void teardown_bindless();

private:
    static constexpr uint32_t kBindlessMaxTextures  = 1024u;
    static constexpr uint32_t kBindlessMaxSamplers  = 256u;
    static constexpr uint32_t kBindlessTexPayStride = 512u;
    static constexpr uint64_t kBindlessTexTblOff    = 0u;
    static constexpr uint64_t kBindlessTexTblBytes  = uint64_t(kBindlessMaxTextures) * 32u;
    static constexpr uint64_t kBindlessSmpTblOff    = kBindlessTexTblOff + kBindlessTexTblBytes;
    static constexpr uint64_t kBindlessSmpTblBytes  = uint64_t(kBindlessMaxSamplers) * 32u;
    static constexpr uint64_t kBindlessTexPayOff    = kBindlessSmpTblOff + kBindlessSmpTblBytes;
    static constexpr uint64_t kBindlessPoolBytes    = kBindlessTexPayOff + uint64_t(kBindlessMaxTextures) * kBindlessTexPayStride;
    bool ensure_bindless_pool_locked();
    bool alloc_exec_code_region(uint64_t code_bytes,
                                std::shared_ptr<NmExecCodeSlab> &out_slab,
                                uint64_t &out_offset);
    bool alloc_desc_slab_region(uint64_t desc_bytes,
                                std::shared_ptr<NmDescSlab> &out_slab,
                                uint64_t &out_offset);
    bool alloc_small_buf_from_slab(uint64_t length,
                                   bool zero_init,
                                   std::shared_ptr<NmSmallBufSlab> &out_slab,
                                   uint32_t &out_offset,
                                   uint32_t &out_slot_bytes,
                                   uint8_t &out_cls,
                                   bool &out_needs_zero);
    uint64_t flush_bindless_dirty_ranges_locked() const;
    std::shared_ptr<NmUploadedShaderBo> compile_and_upload_fn(
        const NmMaliFunction &fn,
        const NmMaliCompileOptions &opts,
        NmValhallCacheLookupSource &out_src,
        std::string &err);
    bool attach_linked_functions(
        const std::vector<std::shared_ptr<NmMaliFunction>> &linked_fns,
        NmMaliCompileOptions &opts,
        std::string &err);

    std::shared_ptr<INmMaliBackend> backend_;
    NmValhallDiskCache cache_;
    std::string name_;

    std::mutex exec_slab_mu_;
    std::shared_ptr<NmExecCodeSlab> cur_exec_slab_;

    std::mutex desc_slab_mu_;
    std::shared_ptr<NmDescSlab> cur_desc_slab_;

    std::mutex uploaded_shader_mu_;
    std::unordered_map<std::string, std::shared_ptr<NmUploadedShaderBo>> uploaded_shaders_;

    struct CachedLinkedFn {
        std::shared_ptr<nm::air::AirModule> mod;
        std::string actual_entry;
        std::unordered_map<uint32_t, nm::air::FuncConstBinding> resolved_fcs;
        uint8_t bc_sha[32] = {};
    };
    std::mutex linked_fn_mu_;
    std::unordered_map<std::string, CachedLinkedFn> linked_fn_cache_;

    std::atomic<uint64_t> cb_cpu_us_{0u};
    std::atomic<uint64_t> cb_done_us_{0u};

    struct CachedBlendShader {
        std::shared_ptr<NmExecCodeSlab> exec_slab;
        uint64_t gpu_va = 0u;
    };
    std::mutex blend_shader_mu_;
    std::unordered_map<std::string, CachedBlendShader> blend_shaders_;

    struct CachedFbLoadShader {
        std::shared_ptr<NmExecCodeSlab> exec_slab;
        NmMaliCsfFbLoadShader desc{};
    };
    std::mutex fb_load_shader_mu_;
    std::unordered_map<std::string, CachedFbLoadShader> fb_load_shaders_;

    std::mutex blit_mu_;
    std::shared_ptr<NmMaliComputePipeline> blit_copy_u32_;
    std::shared_ptr<NmMaliComputePipeline> blit_fill_u32_;
    std::shared_ptr<NmMaliComputePipeline> blit_2d_u32_;
    std::shared_ptr<NmMaliComputePipeline> blit_2d_u8_;
    std::shared_ptr<NmMaliComputePipeline> mipmap_box2d_u8x4_;
    std::shared_ptr<NmMaliComputePipeline> mipmap_box2d_u8_;
    std::shared_ptr<NmMaliComputePipeline> mipmap_downsample_2d_;
    std::shared_ptr<NmMaliComputePipeline> yflip_inplace_u32_;
    std::shared_ptr<NmMaliComputePipeline> yflip_inplace_u8_;
    std::shared_ptr<NmMaliComputePipeline> rot_2d_u32_;
    std::shared_ptr<NmUploadedShaderBo> empty_depth_only_fs_;

    std::atomic<uint64_t> next_fence_id_{1u};
    std::atomic<uint64_t> next_scanout_cmd_id_{0u};

    std::atomic<uint64_t> submits_compute_{0};
    std::atomic<uint64_t> submits_render_{0};
    std::atomic<uint64_t> submits_blit_{0};
    std::atomic<uint64_t> buffer_alias_zero_copy_{0};
    std::atomic<uint64_t> buffer_alias_shadowed_{0};
    std::atomic<uint64_t> no_attachment_passes_{0};
    std::atomic<uint64_t> single_plane_ds_blits_{0};
    std::atomic<uint64_t> shader_compiles_cold_{0};
    std::atomic<uint64_t> shader_hits_mem_{0};
    std::atomic<uint64_t> shader_hits_disk_{0};

    std::atomic<uint64_t> afbc_textures_created_{0};
    std::atomic<uint64_t> memoryless_textures_created_{0};
    std::atomic<uint64_t> memoryless_bytes_saved_{0};
    std::atomic<uint64_t> batched_render_draws_{0};
    std::atomic<uint64_t> indexed_draws_{0};
    std::atomic<uint64_t> hsr_prepass_passes_{0};
    std::atomic<uint64_t> iosurface_imports_{0};
    std::atomic<uint64_t> iosurface_sync_flushed_{0};
    std::atomic<uint64_t> iosurface_sync_skipped_{0};
    std::atomic<uint64_t> scanout_fences_{0};
    std::atomic<uint64_t> heap_suballocations_{0};
    std::atomic<uint64_t> current_allocated_bytes_{0};
    std::atomic<uint64_t> submits_hw_batch_{0};
    std::atomic<uint64_t> chained_ops_total_{0};
    std::atomic<uint64_t> intra_cs_flushes_{0};
    std::atomic<uint64_t> dedup_desc_hits_{0};
    std::atomic<uint64_t> planar_iosurface_imports_{0};
    std::atomic<uint64_t> shadow_iosurface_fallbacks_{0};
    std::atomic<uint64_t> mipmap_generations_{0};
    std::atomic<uint64_t> msaa_resolve_passes_{0};
    std::atomic<uint64_t> indirect_draws_{0};
    std::atomic<uint64_t> indirect_dispatches_{0};

    std::mutex iosurf_seed_mu_;
    std::unordered_map<uint32_t, uint32_t> iosurf_cleaned_seeds_;
    std::unordered_map<uint32_t, uint64_t> iosurf_gpu_write_gen_;
    std::unordered_set<uint64_t> iosurf_registered_aliases_;
    std::atomic<uint64_t> next_iosurf_gpu_write_gen_{1u};
    std::atomic<uint64_t> rotated_gpu_blits_{0u};

    std::mutex tiler_heap_desc_mu_;
    NmGpuAllocation tiler_heap_desc_bo_{};

    std::mutex scratch_bo_mu_;
    std::shared_ptr<NmGpuScratchBo> tls_scratch_bo_;
    std::shared_ptr<NmGpuScratchBo> wls_scratch_bo_;

    mutable std::mutex bindless_mu_;
    NmGpuAllocation bindless_pool_bo_{};
    std::atomic<bool> bindless_pool_active_{false};
    NmBindlessAliveToken bindless_alive_;
    uint32_t bindless_tex_next_ = 1u;
    uint32_t bindless_smp_next_ = 1u;
    std::deque<uint32_t> bindless_tex_free_;
    std::deque<uint32_t> bindless_smp_free_;
    mutable NmBindlessDirtyRange bindless_tex_dirty_{};
    mutable NmBindlessDirtyRange bindless_smp_dirty_{};
    mutable NmBindlessDirtyRange bindless_pay_dirty_{};
    std::atomic<uint64_t> srt_dedup_hits_{0};
    std::atomic<uint64_t> fau_dedup_hits_{0};
    std::atomic<uint64_t> baked_desc_hits_{0};
    mutable std::atomic<uint64_t> bindless_partial_flushes_{0};
    mutable std::atomic<uint64_t> bindless_partial_flush_bytes_{0};

    /* Wave 2.4 v2: IOSurface BO active-sharing + bounded idle LRU (32 entries / 96 MiB) */
    struct IosurfaceBoKey {
        uint32_t iosurface_id = 0u;
        uint64_t page_base = 0u;
        uint64_t import_bytes = 0u;
        bool operator==(const IosurfaceBoKey &o) const {
            return iosurface_id == o.iosurface_id && page_base == o.page_base && import_bytes == o.import_bytes;
        }
    };
    struct IosurfaceBoKeyHash {
        size_t operator()(const IosurfaceBoKey &k) const noexcept {
            uint64_t h = uint64_t(k.iosurface_id) * 0x9e3779b97f4a7c15ULL;
            h ^= k.page_base * 0xbf58476d1ce4e5b9ULL;
            h ^= (k.import_bytes >> 12) * 0x94d049bb133111ebULL;
            return static_cast<size_t>(h ^ (h >> 31));
        }
    };
    /* Wave 2.5 V3.2: 32 entries / 192 MiB keeps 3x 3200x2136 scanouts (78.2 MiB) +
     * 3200x2136 screenshot capture (26-52 MiB) + preview intermediates resident with 0 LRU thrash,
     * while preserving bounded 32-entry handle pressure & Wave 2.4 eviction parity! */
    static constexpr size_t kIosurfIdleMaxEntries = 32u;
    static constexpr uint64_t kIosurfIdleMaxBytes = 192ULL * 1024ULL * 1024ULL;
    size_t iosurf_idle_max_entries_ = kIosurfIdleMaxEntries;
    uint64_t iosurf_idle_max_bytes_ = kIosurfIdleMaxBytes;
    std::mutex iosurf_bo_mu_;
    std::unordered_map<IosurfaceBoKey, std::weak_ptr<NmImportedIosurfaceBo>, IosurfaceBoKeyHash> iosurf_bo_active_;
    std::list<std::pair<IosurfaceBoKey, std::shared_ptr<NmImportedIosurfaceBo>>> iosurf_bo_idle_lru_;
    std::unordered_map<
        IosurfaceBoKey,
        std::list<std::pair<IosurfaceBoKey, std::shared_ptr<NmImportedIosurfaceBo>>>::iterator,
        IosurfaceBoKeyHash>
        iosurf_bo_idle_map_;
    uint64_t iosurf_bo_idle_bytes_ = 0u;

    /* Wave 2.5b (v3.1): Dedicated YCbCr shadow BO cache (active weak_ptr + 64-entry / 128 MiB idle LRU).
     * Universal across ALL processes (Photos, Safari, Bilibili, AVFoundation, CoreImage, QuickLook).
     * Keyed by (iosurface_id, apple_fmt, width, height, matrix, full_range); OOM-drained with iosurf_bo_cache_. */
    struct YcbcrShadowKey {
        uint32_t iosurface_id = 0u;
        uint32_t apple_fmt = 0u;
        uint32_t width = 0u;
        uint32_t height = 0u;
        uint8_t matrix = 0u;
        bool full_range = false;
        bool operator==(const YcbcrShadowKey &o) const noexcept {
            return iosurface_id == o.iosurface_id && apple_fmt == o.apple_fmt &&
                   width == o.width && height == o.height &&
                   matrix == o.matrix && full_range == o.full_range;
        }
    };
    struct YcbcrShadowKeyHash {
        size_t operator()(const YcbcrShadowKey &k) const noexcept {
            uint64_t h = uint64_t(k.iosurface_id) * 0x9E3779B97F4A7C15ULL;
            h ^= (uint64_t(k.apple_fmt) << 32u) | uint64_t(k.width);
            h *= 0xBF58476D1CE4E5B9ULL;
            h ^= (uint64_t(k.height) << 16u) | (uint64_t(k.matrix) << 1u) | (k.full_range ? 1ULL : 0ULL);
            return static_cast<size_t>(h ^ (h >> 31u));
        }
    };
    /* Wave 2.5c (v3.2): 64 entries / 192 MiB pins up to 24x 1080P (7.91 MiB) CVPixelBufferPool
     * video frames (189.8 MiB) simultaneously with 0 eviction churn (100% OOM-drained on pressure). */
    static constexpr size_t kYcbcrIdleMaxEntries = 64u;
    static constexpr uint64_t kYcbcrIdleMaxBytes = 192ULL * 1024ULL * 1024ULL;
    std::mutex ycbcr_cache_mu_;
    std::unordered_map<YcbcrShadowKey, std::weak_ptr<NmMaliTexture::NmYcbcrShadowBo>, YcbcrShadowKeyHash> ycbcr_shadow_active_;
    std::list<std::pair<YcbcrShadowKey, std::shared_ptr<NmMaliTexture::NmYcbcrShadowBo>>> ycbcr_shadow_idle_lru_;
    std::unordered_map<
        YcbcrShadowKey,
        std::list<std::pair<YcbcrShadowKey, std::shared_ptr<NmMaliTexture::NmYcbcrShadowBo>>>::iterator,
        YcbcrShadowKeyHash>
        ycbcr_shadow_idle_map_;
    uint64_t ycbcr_shadow_idle_bytes_ = 0u;

    /* Wave 2.4 v2: Canonical in-memory PSO deduplication caches (concurrent shared_mutex reads) */
    mutable std::shared_mutex pso_cache_mu_;
    std::unordered_map<std::string, std::shared_ptr<NmMaliRenderPipeline>> render_pso_cache_;
    std::unordered_map<std::string, std::shared_ptr<NmMaliComputePipeline>> compute_pso_cache_;

    /* Wave 2.4 v2: 8-slot RecordedRenderPass capacity recycler (eliminates per-draw/per-RP vector growth!) */
    std::mutex rp_recycle_mu_;
    std::vector<NmMaliCommandBuffer::RecordedRenderPass> rp_recycle_pool_;
    /* Wave 3.0h: 16-slot RecordedCompute capacity recycler (eliminates per-dispatch vector heap churn!) */
    std::mutex cs_recycle_mu_;
    std::vector<NmMaliCommandBuffer::RecordedCompute> cs_recycle_pool_;
    /* Wave 3.0h: 1 MiB WC Small-Buffer Slab Suballocator (2 lanes: 0=zero-init, 1=uninit/init-data) */
    static constexpr size_t kMaxIdleSmallBufSlabsPerLane = 2u;
    std::mutex small_buf_slab_mu_;
    std::array<std::vector<std::shared_ptr<NmSmallBufSlab>>, 2u> small_buf_slabs_;
    std::atomic<uint64_t> small_buf_slab_hits_{0};
    std::atomic<uint64_t> small_buf_slab_reuses_{0};
    std::atomic<uint64_t> small_buf_slab_allocs_{0};
    /* Wave 3.0h: Device-level CB error callback (avoids per-CB closure alloc on 99.9% of commits) */
    mutable std::mutex cb_err_cb_mu_;
    std::function<void(NmMaliCommandBuffer &)> cb_error_cb_;

    std::atomic<uint64_t> iosurface_bo_cache_hits_{0};
    std::atomic<uint64_t> pso_cache_hits_{0};
    std::atomic<uint64_t> partial_bbox_passes_{0};
    std::atomic<uint64_t> partial_bbox_tiles_saved_{0};
    std::atomic<uint64_t> ycbcr_textures_created_{0};
    std::atomic<uint64_t> ycbcr_conversions_{0};
    std::atomic<uint64_t> ycbcr_seed_skips_{0};
    std::atomic<uint64_t> surface_use_acquires_{0};
    std::atomic<uint64_t> surface_use_releases_{0};
    std::atomic<uint64_t> oom_iosurf_purges_{0};
    std::atomic<uint64_t> ycbcr_cache_hits_{0};
    std::atomic<uint64_t> ycbcr_conv_us_{0};

    mutable std::mutex in_flight_mu_;
    std::vector<std::shared_ptr<NmMaliCommandBuffer>> in_flight_cbs_;
    std::atomic<size_t> in_flight_cb_count_{0u};
    std::atomic<uint64_t> resource_wait_calls_{0};
    std::atomic<uint64_t> resource_wait_matched_{0};
};

} // namespace nm::mali::rt

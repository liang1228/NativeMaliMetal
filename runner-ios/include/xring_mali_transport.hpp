// SPDX-License-Identifier: MIT
// Stage-10 NativeMaliMetal Phase 2: Direct Darwin (iPadOS 27 arm64e) IOKit Transport for XringMaliCsf v2.
// Zero libdrm, zero Vulkan, zero PanVK, zero metal2vulkan.
#pragma once

#include "nm_mali_csf.h"
#include "XringMaliCsfABI.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <mach/mach.h>
#include <string>
#include <utility>
#include <unordered_map>
#include <vector>

namespace nm::mali::ios {

using darwin_io_object_t  = uint32_t;
using darwin_io_service_t = darwin_io_object_t;
using darwin_io_connect_t = darwin_io_object_t;
using darwin_cf_dict_t    = void *;

static constexpr uint32_t kDarwinIoMapAnywhere     = 0x00000001u;
static constexpr uint32_t kDarwinIoMapWriteCombine = 0x00000400u; /* kIOMapWriteCombineCache (DEC-024 / PRJ-069) */
static constexpr uint32_t kDarwinIoMapWcAnywhere   = kDarwinIoMapAnywhere | kDarwinIoMapWriteCombine; /* 0x401 */
static constexpr uint64_t kHostWcPageBytes         = 16384ULL;
static constexpr uint32_t kXringMaliMethodSyncWrittenAliases = 25u; /* opt-pack-v4 kernel selector 25 */
static constexpr uint32_t kXringMaliMethodSyncDirtyAliases   = 26u; /* opt-pack-v4 kernel selector 26 */
static constexpr kern_return_t kDarwinIOReturnTimeout = static_cast<kern_return_t>(0xE00002D6u);
static constexpr uint64_t kKernelWaitSyncBudgetNs  = 2000000000ULL; /* XringMaliCsf::submitGroup WAIT_SYNC timeout */

struct IoKitVtbl {
    void *lib = nullptr;
    darwin_cf_dict_t (*IOServiceMatching)(const char *) = nullptr;
    darwin_io_service_t (*IOServiceGetMatchingService)(mach_port_t, darwin_cf_dict_t) = nullptr;
    kern_return_t (*IOServiceOpen)(darwin_io_service_t, task_port_t, uint32_t, darwin_io_connect_t *) = nullptr;
    kern_return_t (*IOServiceClose)(darwin_io_connect_t) = nullptr;
    kern_return_t (*IOObjectRelease)(darwin_io_object_t) = nullptr;
    kern_return_t (*IOConnectCallStructMethod)(darwin_io_connect_t, uint32_t, const void *, size_t, void *, size_t *) = nullptr;
    kern_return_t (*IOConnectMapMemory64)(darwin_io_connect_t, uint32_t, task_port_t, mach_vm_address_t *, mach_vm_size_t *, uint32_t) = nullptr;
    kern_return_t (*IOConnectUnmapMemory64)(darwin_io_connect_t, uint32_t, task_port_t, mach_vm_address_t) = nullptr;

    bool load() {
        if (lib) return true;
        lib = dlopen("/System/Library/Frameworks/IOKit.framework/IOKit", RTLD_NOW | RTLD_LOCAL);
        if (!lib) return false;
        IOServiceMatching           = reinterpret_cast<decltype(IOServiceMatching)>(dlsym(lib, "IOServiceMatching"));
        IOServiceGetMatchingService = reinterpret_cast<decltype(IOServiceGetMatchingService)>(dlsym(lib, "IOServiceGetMatchingService"));
        IOServiceOpen               = reinterpret_cast<decltype(IOServiceOpen)>(dlsym(lib, "IOServiceOpen"));
        IOServiceClose              = reinterpret_cast<decltype(IOServiceClose)>(dlsym(lib, "IOServiceClose"));
        IOObjectRelease             = reinterpret_cast<decltype(IOObjectRelease)>(dlsym(lib, "IOObjectRelease"));
        IOConnectCallStructMethod   = reinterpret_cast<decltype(IOConnectCallStructMethod)>(dlsym(lib, "IOConnectCallStructMethod"));
        IOConnectMapMemory64        = reinterpret_cast<decltype(IOConnectMapMemory64)>(dlsym(lib, "IOConnectMapMemory64"));
        IOConnectUnmapMemory64      = reinterpret_cast<decltype(IOConnectUnmapMemory64)>(dlsym(lib, "IOConnectUnmapMemory64"));
        return IOServiceMatching && IOServiceGetMatchingService && IOServiceOpen &&
               IOServiceClose && IOObjectRelease && IOConnectCallStructMethod &&
               IOConnectMapMemory64 && IOConnectUnmapMemory64;
    }
};

struct XringMaliBo {
    struct Chunk {
        uint64_t handle = 0;
        uint64_t gpu_va = 0;
        uint64_t bytes = 0;
    };
    uint64_t handle = 0;
    uint64_t bytes = 0;
    uint32_t cpu_token = 0;
    uint8_t *cpu_ptr = nullptr;
    uint64_t gpu_va = 0;
    bool exec = false;
    bool imported = false;
    bool gpu_only = false;
    std::vector<Chunk> chunks;
};

struct XringMaliGroup {
    uint64_t group_id = 0;
    uint32_t subqueue_count = 0;
    uint32_t fence_token = 0;
    volatile uint64_t *fence_va = nullptr;
    uint64_t fence_bytes = 0;
};

struct XringMaliTilerHeap {
    uint64_t handle = 0;
    uint64_t ctx_gpu_va = 0;
    uint64_t first_chunk_gpu_va = 0;
    uint32_t chunk_size = 0;
};

inline void arm64_dsb_oshst() {
#if defined(__aarch64__)
    __asm__ volatile("dsb oshst" ::: "memory");
#else
    __sync_synchronize();
#endif
}

inline void arm64_dmb_osh() {
#if defined(__aarch64__)
    __asm__ volatile("dmb osh" ::: "memory");
#else
    __sync_synchronize();
#endif
}

class XringMaliTransport {
public:
    XringMaliTransport() = default;
    ~XringMaliTransport() { close(); }

    XringMaliTransport(const XringMaliTransport &) = delete;
    XringMaliTransport &operator=(const XringMaliTransport &) = delete;

    bool open(const char **out_err = nullptr) {
        return open_service(0u, out_err);
    }

    bool open_service(darwin_io_service_t existing_service, const char **out_err = nullptr) {
        if (!iokit_.load()) {
            if (out_err) *out_err = "dlopen(IOKit.framework) failed";
            return false;
        }
        if (existing_service != 0u) {
            kern_return_t kr = iokit_.IOServiceOpen(existing_service, mach_task_self(),
                                                    XRING_MALI_PLUGIN_OPEN_TYPE, &conn_);
            if (kr == KERN_SUCCESS && conn_ != 0) {
                service_name_ = "IOAcceleratorES(port)";
            } else {
                conn_ = 0;
            }
        }
        if (conn_ == 0) {
            const char *candidates[] = { XRING_MALI_ACCEL_SERVICE_NAME, XRING_MALI_SERVICE_NAME };
            for (const char *name : candidates) {
                darwin_cf_dict_t match = iokit_.IOServiceMatching(name);
                if (!match) continue;
                darwin_io_service_t svc = iokit_.IOServiceGetMatchingService(0, match);
                if (!svc) continue;
                kern_return_t kr = iokit_.IOServiceOpen(svc, mach_task_self(), XRING_MALI_PLUGIN_OPEN_TYPE, &conn_);
                iokit_.IOObjectRelease(svc);
                if (kr == KERN_SUCCESS && conn_ != 0) {
                    service_name_ = name;
                    break;
                }
                conn_ = 0;
            }
        }
        if (conn_ == 0) {
            if (out_err) *out_err = "IOServiceOpen(IOAcceleratorES/XringMaliCsf, 'AG') failed";
            return false;
        }

        /* Auto-probe sandbox-admitted 'NTNL' tunnel selector 0..255 */
        const uint32_t probe[2] = { XRING_MALI_TUNNEL_MAGIC, XRING_MALI_TUNNEL_PROBE };
        for (uint32_t sel = 0; sel < 256u; ++sel) {
            size_t out_sz = 0;
            if (iokit_.IOConnectCallStructMethod(conn_, sel, probe, sizeof(probe), nullptr, &out_sz) == KERN_SUCCESS) {
                use_tunnel_ = true;
                tunnel_selector_ = sel;
                break;
            }
        }

        size_t info_sz = sizeof(info_);
        kern_return_t kr = call(XRING_MALI_METHOD_QUERY_DEVICE_INFO, nullptr, 0, &info_, &info_sz);
        if (kr != KERN_SUCCESS || info_sz != sizeof(info_) || info_.abi_version != XRING_MALI_ABI_VERSION) {
            if (out_err) *out_err = "QUERY_DEVICE_INFO failed or ABI version != 2";
            close();
            return false;
        }
        next_gpu_va_ = 0x0000000100000000ULL;
        free_va_ranges_.clear();
        return true;
    }

    void close() {
        if (tiler_heap_.handle != 0) {
            XringMaliAbiTilerHeapDestroy req{ tiler_heap_.handle };
            (void)call(XRING_MALI_METHOD_TILER_HEAP_DESTROY, &req, sizeof(req), nullptr, nullptr);
            tiler_heap_ = {};
        }
        if (group_.group_id != 0) {
            if (group_.fence_va) {
                iokit_.IOConnectUnmapMemory64(conn_, group_.fence_token, mach_task_self(),
                                              reinterpret_cast<mach_vm_address_t>(group_.fence_va));
            }
            XringMaliAbiGroupDestroy req{ group_.group_id };
            (void)call(XRING_MALI_METHOD_GROUP_DESTROY, &req, sizeof(req), nullptr, nullptr);
            group_ = {};
        }
        for (auto &kv : bos_map_) {
            destroy_bo_internal(kv.second);
        }
        bos_map_.clear();
        free_va_ranges_.clear();
        if (conn_ != 0) {
            iokit_.IOServiceClose(conn_);
            conn_ = 0;
        }
    }

    const XringMaliAbiDeviceInfo &device_info() const { return info_; }
    bool using_tunnel() const { return use_tunnel_; }
    uint32_t tunnel_selector() const { return tunnel_selector_; }
    const char *service_name() const { return service_name_; }
    const std::string &last_error() const { return last_error_; }

    NmMaliCsfHwProps make_hw_props() const {
        NmMaliCsfHwProps hw{};
        nm_mali_csf_hw_props_violin_g925(&hw);
        hw.gpu_id = info_.gpu_id;
        hw.gpu_variant = info_.core_features & 0xFFu;
        uint32_t cores = static_cast<uint32_t>(__builtin_popcountll(info_.shader_present));
        if (cores > 0) hw.core_count = cores;
        hw.core_id_range = info_.shader_present
            ? static_cast<uint32_t>(64u - __builtin_clzll(info_.shader_present))
            : 27u;
        if (info_.thread_max_workgroup_size) hw.max_threads_per_wg = info_.thread_max_workgroup_size;
        if (info_.thread_max_threads) hw.max_threads_per_core = info_.thread_max_threads;
        if (info_.thread_features >> 24u) hw.max_tasks_per_core = info_.thread_features >> 24u;
        if (info_.cs_reg_count) hw.cs_reg_count = info_.cs_reg_count;
        if (info_.unpreserved_cs_reg_count) hw.unpreserved_cs_reg_count = info_.unpreserved_cs_reg_count;
        return hw;
    }

    /* GPU-only allocation (matching PanVK PAN_KMOD_BO_FLAG_NO_MMAP):
     *   - Skips BO_CPU_MAP, IOConnectMapMemory64, and redundant userspace memset (doBoAlloc already zeros in kernel),
     *     preserving SpringBoard / sandboxed client CPU VA and Jetsam footprint.
     *   - Splits large TLS/WLS scratch allocations into <= 32 MiB backing BOs mapped contiguously inside ONE single
     *     4 GiB GPU VA window so fragmented kernel VA or > 256 MiB TLS allocations never fail! */
    bool alloc_bo_gpu_only(uint64_t min_bytes, XringMaliBo &out) {
        out = {};
        last_error_.clear();
        if (conn_ == 0 || min_bytes == 0u) {
            last_error_ = "gpu_only: invalid arg/conn";
            return false;
        }
        static constexpr uint64_t kChunkMaxBytes = 32ULL * 1024ULL * 1024ULL;
        const uint64_t total_aligned = (min_bytes + 65535ULL) & ~65535ULL;
        const uint64_t base_gpu_va = alloc_va(total_aligned);

        std::vector<XringMaliBo::Chunk> chunks;
        uint64_t off = 0u;
        while (off < total_aligned) {
            const uint64_t chunk_sz = std::min<uint64_t>(kChunkMaxBytes, total_aligned - off);
            XringMaliAbiBoAlloc req{};
            req.bytes = chunk_sz;
            req.flags = XRING_MALI_BO_FLAG_WRITE_COMBINE;
            req.align_log2 = 14u;
            XringMaliAbiBoAllocReply rep{};
            size_t rep_sz = sizeof(rep);
            kern_return_t kr_alloc = call(XRING_MALI_METHOD_BO_ALLOC, &req, sizeof(req), &rep, &rep_sz);
            if (kr_alloc != KERN_SUCCESS || rep.handle == 0 || rep.bytes != chunk_sz) {
                char buf[96];
                std::snprintf(buf, sizeof(buf), "BO_ALLOC(gpu_only sz=%llu/%llu) kr=0x%x",
                              static_cast<unsigned long long>(chunk_sz),
                              static_cast<unsigned long long>(total_aligned), kr_alloc);
                last_error_ = buf;
                if (rep.handle != 0) {
                    XringMaliAbiBoFree freq{ rep.handle };
                    (void)call(XRING_MALI_METHOD_BO_FREE, &freq, sizeof(freq), nullptr, nullptr);
                }
                for (auto it = chunks.rbegin(); it != chunks.rend(); ++it) {
                    XringMaliAbiVmUnmap ureq{ it->gpu_va, it->bytes };
                    (void)call(XRING_MALI_METHOD_VM_UNMAP, &ureq, sizeof(ureq), nullptr, nullptr);
                    XringMaliAbiBoFree freq{ it->handle };
                    (void)call(XRING_MALI_METHOD_BO_FREE, &freq, sizeof(freq), nullptr, nullptr);
                }
                free_va(base_gpu_va, total_aligned);
                return false;
            }

            XringMaliAbiVmMap vreq{};
            vreq.handle = rep.handle;
            vreq.gpu_va = base_gpu_va + off;
            vreq.size = rep.bytes;
            vreq.bo_offset = 0;
            vreq.flags = XRING_MALI_VM_FLAG_READ | XRING_MALI_VM_FLAG_WRITE;
            XringMaliAbiVmMapReply vrep{};
            size_t vrep_sz = sizeof(vrep);
            kern_return_t kr_vm = call(XRING_MALI_METHOD_VM_MAP, &vreq, sizeof(vreq), &vrep, &vrep_sz);
            if (kr_vm != KERN_SUCCESS) {
                char buf[96];
                std::snprintf(buf, sizeof(buf), "VM_MAP(gpu_only sz=%llu/%llu) kr=0x%x",
                              static_cast<unsigned long long>(chunk_sz),
                              static_cast<unsigned long long>(total_aligned), kr_vm);
                last_error_ = buf;
                XringMaliAbiBoFree freq{ rep.handle };
                (void)call(XRING_MALI_METHOD_BO_FREE, &freq, sizeof(freq), nullptr, nullptr);
                for (auto it = chunks.rbegin(); it != chunks.rend(); ++it) {
                    XringMaliAbiVmUnmap ureq{ it->gpu_va, it->bytes };
                    (void)call(XRING_MALI_METHOD_VM_UNMAP, &ureq, sizeof(ureq), nullptr, nullptr);
                    XringMaliAbiBoFree cfreq{ it->handle };
                    (void)call(XRING_MALI_METHOD_BO_FREE, &cfreq, sizeof(cfreq), nullptr, nullptr);
                }
                free_va(base_gpu_va, total_aligned);
                return false;
            }

            chunks.push_back(XringMaliBo::Chunk{ rep.handle, vrep.gpu_va, rep.bytes });
            off += rep.bytes;
        }

        out.handle = chunks[0].handle;
        out.bytes = total_aligned;
        out.cpu_token = 0u;
        out.cpu_ptr = nullptr;
        out.gpu_va = base_gpu_va;
        out.exec = false;
        out.imported = false;
        out.gpu_only = true;
        out.chunks = std::move(chunks);
        bos_map_[out.handle] = out;
        return true;
    }

    bool alloc_bo(uint64_t min_bytes, bool exec, XringMaliBo &out) {
        out = {};
        const uint64_t aligned = (min_bytes + kHostWcPageBytes - 1ULL) & ~(kHostWcPageBytes - 1ULL);
        XringMaliAbiBoAlloc req{};
        req.bytes = aligned;
        req.flags = XRING_MALI_BO_FLAG_WRITE_COMBINE | (exec ? XRING_MALI_BO_FLAG_EXEC : 0u);
        req.align_log2 = 14u; /* 16 KiB */
        XringMaliAbiBoAllocReply rep{};
        size_t rep_sz = sizeof(rep);
        if (call(XRING_MALI_METHOD_BO_ALLOC, &req, sizeof(req), &rep, &rep_sz) != KERN_SUCCESS || rep.handle == 0) {
            return false;
        }

        XringMaliAbiBoCpuMap mreq{ rep.handle };
        XringMaliAbiBoCpuMapReply mrep{};
        size_t mrep_sz = sizeof(mrep);
        if (call(XRING_MALI_METHOD_BO_CPU_MAP, &mreq, sizeof(mreq), &mrep, &mrep_sz) != KERN_SUCCESS || mrep.token == 0) {
            XringMaliAbiBoFree freq{ rep.handle };
            (void)call(XRING_MALI_METHOD_BO_FREE, &freq, sizeof(freq), nullptr, nullptr);
            return false;
        }

        mach_vm_address_t cpu_addr = 0;
        mach_vm_size_t cpu_sz = 0;
        /* CRITICAL (DEC-024 / PRJ-069): MUST pass 0x401u (kIOMapAnywhere | kIOMapWriteCombineCache). */
        if (iokit_.IOConnectMapMemory64(conn_, mrep.token, mach_task_self(), &cpu_addr, &cpu_sz,
                                        kDarwinIoMapWcAnywhere) != KERN_SUCCESS || !cpu_addr) {
            XringMaliAbiBoCpuUnmap ureq{ rep.handle, mrep.token, 0 };
            (void)call(XRING_MALI_METHOD_BO_CPU_UNMAP, &ureq, sizeof(ureq), nullptr, nullptr);
            XringMaliAbiBoFree freq{ rep.handle };
            (void)call(XRING_MALI_METHOD_BO_FREE, &freq, sizeof(freq), nullptr, nullptr);
            return false;
        }

        const uint64_t va_stride = (rep.bytes + 65535ULL) & ~65535ULL;
        const uint64_t gpu_va = alloc_va(va_stride);
        XringMaliAbiVmMap vreq{};
        vreq.handle = rep.handle;
        vreq.gpu_va = gpu_va;
        vreq.size = rep.bytes;
        vreq.bo_offset = 0;
        vreq.flags = XRING_MALI_VM_FLAG_READ | XRING_MALI_VM_FLAG_WRITE | (exec ? XRING_MALI_VM_FLAG_EXEC : 0u);
        XringMaliAbiVmMapReply vrep{};
        size_t vrep_sz = sizeof(vrep);
        if (call(XRING_MALI_METHOD_VM_MAP, &vreq, sizeof(vreq), &vrep, &vrep_sz) != KERN_SUCCESS) {
            free_va(gpu_va, va_stride);
            iokit_.IOConnectUnmapMemory64(conn_, mrep.token, mach_task_self(), cpu_addr);
            XringMaliAbiBoCpuUnmap ureq{ rep.handle, mrep.token, 0 };
            (void)call(XRING_MALI_METHOD_BO_CPU_UNMAP, &ureq, sizeof(ureq), nullptr, nullptr);
            XringMaliAbiBoFree freq{ rep.handle };
            (void)call(XRING_MALI_METHOD_BO_FREE, &freq, sizeof(freq), nullptr, nullptr);
            return false;
        }

        out.handle = rep.handle;
        out.bytes = rep.bytes;
        out.cpu_token = mrep.token;
        out.cpu_ptr = reinterpret_cast<uint8_t *>(cpu_addr);
        out.gpu_va = vrep.gpu_va;
        out.exec = exec;
        /* XringMaliCsf::doBoAlloc already bzero'd and flushed all pages to DRAM before returning. */
        arm64_dsb_oshst();
        bos_map_[out.handle] = out;
        return true;
    }

    bool free_bo(uint64_t handle) {
        auto it = bos_map_.find(handle);
        if (it != bos_map_.end()) {
            XringMaliBo bo = std::move(it->second);
            bos_map_.erase(it);
            destroy_bo_internal(bo);
            return true;
        }
        return false;
    }

    bool bo_cpu_sync(uint64_t handle, uint64_t offset, uint64_t size, uint32_t direction) const {
        if (conn_ == 0 || handle == 0) return false;
        XringMaliAbiBoCpuSync req{ handle, offset, size, direction, 0u };
        return call(XRING_MALI_METHOD_BO_CPU_SYNC, &req, sizeof(req), nullptr, nullptr) == KERN_SUCCESS;
    }

    /* Wave 3.0c P1-1: opt-in KMD BO_IMPORT flag when userspace tracks IOSurfaceGetSeed() */
    static constexpr uint32_t kXringMaliBoFlagSeedTracked = (1u << 4);

    bool import_bo(void *user_va, uint64_t bytes, bool read_only, XringMaliBo &out,
                   bool seed_tracked = false) {
        out = {};
        const uint64_t uva = reinterpret_cast<uint64_t>(user_va);
        if (conn_ == 0 || !user_va || bytes == 0u || (uva & 4095ULL) != 0ULL || (bytes & 4095ULL) != 0ULL) {
            return false;
        }
        XringMaliAbiBoImport req{};
        req.user_va = uva;
        req.bytes = bytes;
        req.flags = XRING_MALI_BO_FLAG_HOST_IMPORTED |
                    (seed_tracked ? kXringMaliBoFlagSeedTracked : 0u);
        req.reserved = 0u;
        XringMaliAbiBoAllocReply rep{};
        size_t rep_sz = sizeof(rep);
        kern_return_t kr_imp = call(XRING_MALI_METHOD_BO_IMPORT, &req, sizeof(req), &rep, &rep_sz);
        if (kr_imp != KERN_SUCCESS || rep.handle == 0u) {
            std::fprintf(stderr, "BO_IMPORT(va=0x%llx, bytes=%llu) failed kr=0x%x\n",
                         static_cast<unsigned long long>(uva), static_cast<unsigned long long>(bytes), kr_imp);
            return false;
        }

        const uint64_t va_stride = (rep.bytes + 65535ULL) & ~65535ULL;
        const uint64_t gpu_va = alloc_va(va_stride);
        XringMaliAbiVmMap vreq{};
        vreq.handle = rep.handle;
        vreq.gpu_va = gpu_va;
        vreq.size = rep.bytes;
        vreq.bo_offset = 0u;
        vreq.flags = XRING_MALI_VM_FLAG_READ | (read_only ? 0u : XRING_MALI_VM_FLAG_WRITE);
        XringMaliAbiVmMapReply vrep{};
        size_t vrep_sz = sizeof(vrep);
        kern_return_t kr_vm = call(XRING_MALI_METHOD_VM_MAP, &vreq, sizeof(vreq), &vrep, &vrep_sz);
        if (kr_vm != KERN_SUCCESS) {
            free_va(gpu_va, va_stride);
            std::fprintf(stderr, "VM_MAP(imported h=%llu, va=0x%llx, bytes=%llu) failed kr=0x%x\n",
                         static_cast<unsigned long long>(rep.handle), static_cast<unsigned long long>(gpu_va),
                         static_cast<unsigned long long>(rep.bytes), kr_vm);
            XringMaliAbiBoFree freq{ rep.handle };
            (void)call(XRING_MALI_METHOD_BO_FREE, &freq, sizeof(freq), nullptr, nullptr);
            return false;
        }

        out.handle = rep.handle;
        out.bytes = rep.bytes;
        out.cpu_token = 0u;
        out.cpu_ptr = static_cast<uint8_t *>(user_va);
        out.gpu_va = vrep.gpu_va;
        out.exec = false;
        out.imported = true;
        bos_map_[out.handle] = out;
        return true;
    }

    bool scanout_write_begin(uint64_t command_id, const uint64_t *aliases, uint32_t alias_count) const {
        if (conn_ == 0 || command_id == 0u || (alias_count > 0u && !aliases)) return false;
        const size_t total = sizeof(XringMaliAbiScanoutWriteBegin) + static_cast<size_t>(alias_count) * sizeof(uint64_t);
        uint8_t stack_buf[sizeof(XringMaliAbiScanoutWriteBegin) + 16u * sizeof(uint64_t)];
        uint8_t *buf = (total <= sizeof(stack_buf)) ? stack_buf : static_cast<uint8_t *>(std::malloc(total));
        if (!buf) return false;
        XringMaliAbiScanoutWriteBegin hdr{ command_id, alias_count, 0u };
        std::memcpy(buf, &hdr, sizeof(hdr));
        if (alias_count > 0u) {
            std::memcpy(buf + sizeof(hdr), aliases, static_cast<size_t>(alias_count) * sizeof(uint64_t));
        }
        /* XringMaliCsf.cpp:4258 dispatches selectors 23/24 directly in externalMethod (outside NTNL tunnel). */
        size_t out_sz = 0u;
        kern_return_t kr = iokit_.IOConnectCallStructMethod(
            conn_, XRING_MALI_METHOD_SCANOUT_WRITE_BEGIN, buf, total, nullptr, &out_sz);
        if (buf != stack_buf) std::free(buf);
        return kr == KERN_SUCCESS;
    }

    bool scanout_write_end(uint64_t command_id, uint32_t gpu_status) const {
        if (conn_ == 0 || command_id == 0u) return false;
        XringMaliAbiScanoutWriteEnd req{ command_id, gpu_status, 0u };
        size_t out_sz = 0u;
        return iokit_.IOConnectCallStructMethod(
            conn_, XRING_MALI_METHOD_SCANOUT_WRITE_END, &req, sizeof(req), nullptr, &out_sz) == KERN_SUCCESS;
    }

    bool sync_written_aliases(const uint64_t *aliases, uint32_t count) const {
        if (conn_ == 0 || !aliases || count == 0u) return true;
        bool ok = true;
        for (uint32_t off = 0u; off < count; off += 32u) {
            uint32_t n = count - off;
            if (n > 32u) n = 32u;
            uint64_t args[1u + 32u];
            args[0] = static_cast<uint64_t>(n);
            std::memcpy(args + 1u, aliases + off, static_cast<size_t>(n) * sizeof(uint64_t));
            size_t out_sz = 0u;
            if (iokit_.IOConnectCallStructMethod(
                    conn_, kXringMaliMethodSyncWrittenAliases, args,
                    static_cast<size_t>(1u + n) * sizeof(uint64_t), nullptr, &out_sz) != KERN_SUCCESS) {
                ok = false;
            }
        }
        return ok;
    }

    bool sync_dirty_aliases(const uint64_t *aliases, uint32_t count) const {
        if (conn_ == 0 || !aliases || count == 0u) return true;
        bool ok = true;
        for (uint32_t off = 0u; off < count; off += 64u) {
            uint32_t n = count - off;
            if (n > 64u) n = 64u;
            uint64_t args[1u + 64u];
            args[0] = static_cast<uint64_t>(n);
            std::memcpy(args + 1u, aliases + off, static_cast<size_t>(n) * sizeof(uint64_t));
            size_t out_sz = 0u;
            if (iokit_.IOConnectCallStructMethod(
                    conn_, kXringMaliMethodSyncDirtyAliases, args,
                    static_cast<size_t>(1u + n) * sizeof(uint64_t), nullptr, &out_sz) != KERN_SUCCESS) {
                ok = false;
            }
        }
        return ok;
    }

    bool create_group(uint32_t subqueues = 2u) {
        if (group_.group_id != 0) return true;
        uint32_t cores = static_cast<uint32_t>(__builtin_popcountll(info_.shader_present));
        if (cores == 0) cores = 16u;
        XringMaliAbiGroupCreate req{};
        req.subqueue_count = subqueues;
        req.priority = 1u;
        req.compute_core_mask = info_.shader_present ? info_.shader_present : 0xFFFFULL;
        req.fragment_core_mask = info_.shader_present ? info_.shader_present : 0xFFFFULL;
        req.tiler_core_mask = info_.tiler_present ? info_.tiler_present : 1ULL;
        req.max_compute_cores = cores;
        req.max_fragment_cores = cores;
        req.max_tiler_cores = 1u;
        req.ring_bytes = 65536u;
        XringMaliAbiGroupCreateReply rep{};
        size_t rep_sz = sizeof(rep);
        if (call(XRING_MALI_METHOD_GROUP_CREATE, &req, sizeof(req), &rep, &rep_sz) != KERN_SUCCESS || rep.group_id == 0) {
            return false;
        }

        mach_vm_address_t faddr = 0;
        mach_vm_size_t fsz = 0;
        if (iokit_.IOConnectMapMemory64(conn_, rep.fence_token, mach_task_self(), &faddr, &fsz,
                                        kDarwinIoMapWcAnywhere) != KERN_SUCCESS || !faddr) {
            XringMaliAbiGroupDestroy dreq{ rep.group_id };
            (void)call(XRING_MALI_METHOD_GROUP_DESTROY, &dreq, sizeof(dreq), nullptr, nullptr);
            return false;
        }
        group_.group_id = rep.group_id;
        group_.subqueue_count = rep.subqueue_count;
        group_.fence_token = rep.fence_token;
        group_.fence_va = reinterpret_cast<volatile uint64_t *>(faddr);
        group_.fence_bytes = fsz;
        return true;
    }

    bool create_tiler_heap(uint32_t chunk_size = 2u * 1024u * 1024u, uint32_t init_chunks = 8u, uint32_t max_chunks = 16u) {
        if (tiler_heap_.handle != 0) return true;
        XringMaliAbiTilerHeapCreate req{ chunk_size, init_chunks, max_chunks, 1u };
        XringMaliAbiTilerHeapCreateReply rep{};
        size_t rep_sz = sizeof(rep);
        if (call(XRING_MALI_METHOD_TILER_HEAP_CREATE, &req, sizeof(req), &rep, &rep_sz) != KERN_SUCCESS ||
            rep.handle == 0 || rep.tiler_heap_ctx_gpu_va == 0 || rep.first_heap_chunk_gpu_va == 0) {
            return false;
        }
        tiler_heap_.handle = rep.handle;
        tiler_heap_.ctx_gpu_va = rep.tiler_heap_ctx_gpu_va;
        tiler_heap_.first_chunk_gpu_va = rep.first_heap_chunk_gpu_va;
        tiler_heap_.chunk_size = chunk_size;
        return true;
    }

    const XringMaliTilerHeap &tiler_heap() const { return tiler_heap_; }

    bool get_status(XringMaliAbiStatus &out) const {
        size_t sz = sizeof(out);
        return call(XRING_MALI_METHOD_GET_STATUS, nullptr, 0, &out, &sz) == KERN_SUCCESS;
    }

    uint64_t iokit_calls_saved() const {
        return iokit_calls_saved_.load(std::memory_order_relaxed);
    }

    bool submit_and_wait(uint32_t subqueue_idx, uint64_t cs_gpu_va, uint32_t cs_bytes,
                         uint64_t timeout_ns, uint64_t &out_exec_us, uint32_t &out_group_state) {
        out_exec_us = 0;
        out_group_state = 0;
        if (group_.group_id == 0) return false;

        arm64_dsb_oshst();

        /* Phase 5 P5-2: Single-syscall fast path!
         *   1. XringMaliCsf::submitGroup ignores req->latest_flush (hardcodes 0u), so drop GET_TIMESTAMP.
         *   2. With XRING_MALI_SUBMIT_FLAG_WAIT_SYNC, submitGroup() already executes waitGroup() (2s budget),
         *      checks checkGroupFaultsLocked() (returns kIOReturnIOError on fatal fault / kIOReturnTimeout on timeout),
         *      and runs post-GPU syncAllHostImportedBos(false) for non-backboardd clients.
         *   3. Dropping redundant GROUP_WAIT + GROUP_GET_STATE cuts 4 IOKit calls -> 1 IOKit call on success
         *      AND eliminates double syncAllHostImportedBos(false) on SpringBoard/iconservicesagent! */
        XringMaliAbiGroupSubmit sreq{};
        sreq.group_id = group_.group_id;
        sreq.stream_addr = cs_gpu_va;
        sreq.stream_size = cs_bytes;
        sreq.subqueue_idx = subqueue_idx;
        sreq.latest_flush = 0u;
        sreq.flags = XRING_MALI_SUBMIT_FLAG_WAIT_SYNC;

        XringMaliAbiGroupSubmitReply srep{};
        size_t srep_sz = sizeof(srep);
        kern_return_t kr = call(XRING_MALI_METHOD_GROUP_SUBMIT, &sreq, sizeof(sreq), &srep, &srep_sz);
        if (kr == KERN_SUCCESS) {
            out_exec_us = srep.exec_us;
            out_group_state = XRING_MALI_GROUP_STATE_OK;
            iokit_calls_saved_.fetch_add(3u, std::memory_order_relaxed);
            arm64_dmb_osh();
            return true;
        }

        /* Extended timeout fallback for rare >2s GPU compute jobs */
        if (kr == kDarwinIOReturnTimeout && timeout_ns > kKernelWaitSyncBudgetNs && srep.fence != 0u) {
            XringMaliAbiGroupWait wreq{};
            wreq.group_id = group_.group_id;
            wreq.fence = srep.fence;
            wreq.timeout_ns = timeout_ns - kKernelWaitSyncBudgetNs;
            wreq.subqueue_idx = subqueue_idx;
            XringMaliAbiGroupWaitReply wrep{};
            size_t wrep_sz = sizeof(wrep);
            kr = call(XRING_MALI_METHOD_GROUP_WAIT, &wreq, sizeof(wreq), &wrep, &wrep_sz);
            if (kr == KERN_SUCCESS && wrep.completed_fence >= srep.fence &&
                (wrep.group_state & XRING_MALI_GROUP_STATE_FATAL_FAULT) == 0u) {
                out_exec_us = srep.exec_us;
                out_group_state = wrep.group_state;
                iokit_calls_saved_.fetch_add(2u, std::memory_order_relaxed);
                arm64_dmb_osh();
                return true;
            }
            out_group_state = wrep.group_state;
        }

        /* Error path only: query GROUP_GET_STATE for fault diagnostics */
        XringMaliAbiGroupGetState greq{ group_.group_id };
        XringMaliAbiGroupGetStateReply grep{};
        size_t grep_sz = sizeof(grep);
        if (call(XRING_MALI_METHOD_GROUP_GET_STATE, &greq, sizeof(greq), &grep, &grep_sz) == KERN_SUCCESS) {
            out_group_state = grep.state;
        }
        std::fprintf(stderr, "GROUP_SUBMIT(subq=%u, va=0x%llx, sz=%u) failed kr=0x%x state=0x%x\n",
                     subqueue_idx, static_cast<unsigned long long>(cs_gpu_va), cs_bytes, kr, out_group_state);
        return false;
    }

private:
    kern_return_t call(uint32_t method, const void *in_buf, size_t in_len,
                       void *out_buf, size_t *out_len) const {
        size_t out_sz = out_len ? *out_len : 0;
        if (use_tunnel_) {
            uint8_t stack_buf[256];
            uint8_t *buf = stack_buf;
            const size_t total = 8u + in_len;
            if (total > sizeof(stack_buf)) {
                buf = static_cast<uint8_t *>(std::malloc(total));
                if (!buf) return KERN_RESOURCE_SHORTAGE;
            }
            const uint32_t hdr[2] = { XRING_MALI_TUNNEL_MAGIC, method };
            std::memcpy(buf, hdr, 8u);
            if (in_len && in_buf) std::memcpy(buf + 8u, in_buf, in_len);
            kern_return_t kr = iokit_.IOConnectCallStructMethod(
                conn_, tunnel_selector_, buf, total, out_buf, out_len ? &out_sz : nullptr);
            if (buf != stack_buf) std::free(buf);
            if (out_len) *out_len = out_sz;
            return kr;
        }
        kern_return_t kr = iokit_.IOConnectCallStructMethod(
            conn_, method, in_buf, in_len, out_buf, out_len ? &out_sz : nullptr);
        if (out_len) *out_len = out_sz;
        return kr;
    }

    uint64_t alloc_va(uint64_t va_stride) {
        /* Recycle freed GPU VAs so XringMaliCsf's per-client LPAE page table pool (kClientPtMaxSlabs=512, ~4 GiB)
         * is never exhausted by transient BOs; also keep every allocation inside a single 4 GiB VA window for Mali WLS/TLS. */
        for (size_t i = 0; i < free_va_ranges_.size(); ++i) {
            uint64_t base = free_va_ranges_[i].first;
            uint64_t len = free_va_ranges_[i].second;
            if (len < va_stride) continue;
            if (((base >> 32) == ((base + va_stride - 1ULL) >> 32))) {
                if (len == va_stride) {
                    free_va_ranges_.erase(free_va_ranges_.begin() + static_cast<ptrdiff_t>(i));
                } else {
                    free_va_ranges_[i].first += va_stride;
                    free_va_ranges_[i].second -= va_stride;
                }
                return base;
            }
        }
        if (((next_gpu_va_ >> 32) != ((next_gpu_va_ + va_stride - 1ULL) >> 32))) {
            const uint64_t aligned_4g = ((next_gpu_va_ >> 32) + 1ULL) << 32;
            if (aligned_4g > next_gpu_va_) {
                free_va(next_gpu_va_, aligned_4g - next_gpu_va_);
            }
            next_gpu_va_ = aligned_4g;
        }
        const uint64_t va = next_gpu_va_;
        next_gpu_va_ += va_stride;
        return va;
    }

    void free_va(uint64_t gpu_va, uint64_t va_stride) {
        if (gpu_va == 0u || va_stride == 0u) return;
        size_t pos = 0u;
        while (pos < free_va_ranges_.size() && free_va_ranges_[pos].first < gpu_va) ++pos;
        free_va_ranges_.insert(free_va_ranges_.begin() + static_cast<ptrdiff_t>(pos), {gpu_va, va_stride});
        if (pos + 1u < free_va_ranges_.size() &&
            free_va_ranges_[pos].first + free_va_ranges_[pos].second == free_va_ranges_[pos + 1u].first) {
            free_va_ranges_[pos].second += free_va_ranges_[pos + 1u].second;
            free_va_ranges_.erase(free_va_ranges_.begin() + static_cast<ptrdiff_t>(pos + 1u));
        }
        if (pos > 0u &&
            free_va_ranges_[pos - 1u].first + free_va_ranges_[pos - 1u].second == free_va_ranges_[pos].first) {
            free_va_ranges_[pos - 1u].second += free_va_ranges_[pos].second;
            free_va_ranges_.erase(free_va_ranges_.begin() + static_cast<ptrdiff_t>(pos));
        }
    }

    void destroy_bo_internal(const XringMaliBo &bo) {
        if (!bo.chunks.empty()) {
            for (auto it = bo.chunks.rbegin(); it != bo.chunks.rend(); ++it) {
                if (it->gpu_va) {
                    XringMaliAbiVmUnmap vreq{ it->gpu_va, it->bytes };
                    (void)call(XRING_MALI_METHOD_VM_UNMAP, &vreq, sizeof(vreq), nullptr, nullptr);
                }
                if (it->handle) {
                    XringMaliAbiBoFree freq{ it->handle };
                    (void)call(XRING_MALI_METHOD_BO_FREE, &freq, sizeof(freq), nullptr, nullptr);
                }
            }
            if (bo.gpu_va) {
                const uint64_t va_stride = (bo.bytes + 65535ULL) & ~65535ULL;
                free_va(bo.gpu_va, va_stride);
            }
            return;
        }
        if (bo.gpu_va) {
            XringMaliAbiVmUnmap vreq{ bo.gpu_va, bo.bytes };
            (void)call(XRING_MALI_METHOD_VM_UNMAP, &vreq, sizeof(vreq), nullptr, nullptr);
            const uint64_t va_stride = (bo.bytes + 65535ULL) & ~65535ULL;
            free_va(bo.gpu_va, va_stride);
        }
        if (bo.cpu_ptr && !bo.imported && bo.cpu_token != 0u) {
            iokit_.IOConnectUnmapMemory64(conn_, bo.cpu_token, mach_task_self(),
                                          reinterpret_cast<mach_vm_address_t>(bo.cpu_ptr));
            XringMaliAbiBoCpuUnmap ureq{ bo.handle, bo.cpu_token, 0 };
            (void)call(XRING_MALI_METHOD_BO_CPU_UNMAP, &ureq, sizeof(ureq), nullptr, nullptr);
        }
        if (bo.handle) {
            XringMaliAbiBoFree freq{ bo.handle };
            (void)call(XRING_MALI_METHOD_BO_FREE, &freq, sizeof(freq), nullptr, nullptr);
        }
    }

    IoKitVtbl iokit_{};
    darwin_io_connect_t conn_ = 0;
    const char *service_name_ = "";
    std::string last_error_;
    bool use_tunnel_ = false;
    uint32_t tunnel_selector_ = 0;
    XringMaliAbiDeviceInfo info_{};
    XringMaliGroup group_{};
    XringMaliTilerHeap tiler_heap_{};
    uint64_t next_gpu_va_ = 0x0000000100000000ULL;
    std::vector<std::pair<uint64_t, uint64_t>> free_va_ranges_;
    std::unordered_map<uint64_t, XringMaliBo> bos_map_;
    std::atomic<uint64_t> iokit_calls_saved_{0u};
};

} // namespace nm::mali::ios

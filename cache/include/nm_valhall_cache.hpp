// SPDX-License-Identifier: MIT
// Stage-10 NativeMaliMetal Phase 3: Reboot-Persistent .nmvalhall Disk Shader & Pipeline Cache
// Pure C++20 (zero Vulkan, zero metal2vulkan, zero external crypto dependencies).
#pragma once

#include "nm_mali_compiler.h"

#include <array>
#include <cstdint>
#include <list>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace nm::mali {

static constexpr uint32_t NM_VALHALL_CACHE_FORMAT_VERSION = 7u;
static constexpr uint32_t NM_VALHALL_CACHE_ABI_VERSION    = 11u;
static constexpr uint32_t NM_VALHALL_CACHE_MAX_BIN_BYTES  = 4u * 1024u * 1024u;
static constexpr uint32_t NM_VALHALL_CACHE_MAX_FAU_IMMS   = 128u;
static constexpr uint32_t NM_VALHALL_CACHE_MAX_MODEL_NAME = 128u;
static constexpr uint32_t NM_VALHALL_CACHE_MAX_VARYING_BYTES = 2048u;
static constexpr uint32_t NM_VALHALL_CACHE_MAX_INLINE_SMPS   = 32u;
static constexpr uint32_t NM_VALHALL_CACHE_MAX_VARYING_TAGS_BYTES = 4096u;

/* Self-contained SHA-256 (FIPS 180-4) for deterministic cross-platform cache keys & integrity. */
void nm_sha256(const void *data, size_t len, uint8_t out[32]);
std::string nm_sha256_hex(const uint8_t digest[32]);

struct NmValhallCacheKeyInput {
    uint32_t gpu_id = NM_MALI_GPU_ID_VIOLIN_G925;
    uint32_t gpu_variant = NM_MALI_VARIANT_VIOLIN_G925;
    uint32_t arch = NM_MALI_ARCH_G925;
    uint32_t core_count = NM_MALI_CORES_VIOLIN_G925;
    uint64_t gpu_features = NM_MALI_FEATURES_VIOLIN_G925;
    uint8_t air_sha256[32] = {};
    std::string entry_name;
    uint64_t compile_flags = 0u;
    uint8_t specialization_sha256[32] = {};
};

struct NmValhallCacheKey {
    uint8_t digest[32] = {};
    std::string hex;
};

/* Deterministic canonical key from compiler options + AIR fingerprint + entry name. */
NmValhallCacheKey nm_valhall_make_cache_key(const NmValhallCacheKeyInput &in);

/* Build key input from raw AIR/MTLB bytes + entry name + compile options. */
NmValhallCacheKeyInput nm_valhall_key_input_from_bytes(
    const uint8_t *air_bytes,
    size_t air_size,
    const std::string &entry_name,
    const NmMaliCompileOptions &opts);

/* Fast path: build key input using precomputed SHA-256 of the owning library's raw AIR/MTLB bytes. */
NmValhallCacheKeyInput nm_valhall_key_input_from_hash(
    const uint8_t air_sha256[32],
    const std::string &entry_name,
    const NmMaliCompileOptions &opts);

/* Build deterministic key input from an in-memory synthetic/parsed AirModule + entry. */
NmValhallCacheKeyInput nm_valhall_key_input_from_module(
    const nm::air::AirModule &mod,
    const nm::air::AirEntryPointMeta &entry,
    const NmMaliCompileOptions &opts);

struct NmValhallCacheStats {
    uint64_t mem_hits = 0;
    uint64_t disk_hits = 0;
    uint64_t misses = 0;
    uint64_t stores = 0;
    uint64_t store_errors = 0;
    uint64_t corrupt_rejections = 0;
    uint64_t mismatch_rejections = 0;
    double saved_compile_ms = 0.0;
    uint64_t singleflight_waits = 0;
};

struct NmValhallCachedProgram {
    std::vector<uint8_t> valhall_bytes;
    uint8_t binary_sha256[32] = {};
    NmMaliReflection reflection{};
    double original_compile_ms = 0.0;
};

enum class NmValhallCacheLookupSource : uint32_t {
    Miss = 0,
    MemoryHit = 1,
    DiskHit = 2,
};

class NmValhallDiskCache {
public:
    explicit NmValhallDiskCache(std::string cache_dir,
                                uint32_t expected_gpu_id = NM_MALI_GPU_ID_VIOLIN_G925,
                                uint32_t expected_gpu_variant = NM_MALI_VARIANT_VIOLIN_G925,
                                uint32_t expected_arch = NM_MALI_ARCH_G925,
                                size_t max_mem_entries = 2048u);

    const std::string &cache_dir() const { return cache_dir_; }
    bool disk_enabled() const { return !cache_dir_.empty(); }
    void set_system_cache_dir(std::string readonly_dir);
    void set_world_readable(bool enable) { world_readable_ = enable; }

    /* Compute sharded disk path: <cache_dir>/<hex[0..1]>/<hex>.nmvalhall */
    std::string entry_path(const NmValhallCacheKey &key) const;

    /* Look up in L1 memory LRU, then L2 disk cache (validating magic/ABI/GPU/SHA-256). */
    bool lookup(const NmValhallCacheKey &key,
                NmValhallCachedProgram &out,
                NmValhallCacheLookupSource *out_source = nullptr);

    /* Persist atomically (temp -> fsync -> rename) and insert into L1 memory LRU. */
    bool store(const NmValhallCacheKey &key, const NmValhallCachedProgram &prog);

    /* Drop in-memory LRU only (simulates process restart / reboot while keeping disk). */
    void clear_memory();

    /* Compile on miss, cache on success; returns bit-exact cached program on hit. */
    NmMaliCompileResult compile_or_load_module(const nm::air::AirModule &mod,
                                               const nm::air::AirEntryPointMeta &entry,
                                               const NmMaliCompileOptions &opts,
                                               NmValhallCacheLookupSource *out_source = nullptr);

    NmMaliCompileResult compile_or_load_bytes(const uint8_t *air_bytes,
                                              size_t air_size,
                                              const std::string &entry_name,
                                              const NmMaliCompileOptions &opts,
                                              NmValhallCacheLookupSource *out_source = nullptr);

    NmMaliCompileResult compile_or_load_bytes_with_hash(const uint8_t *air_bytes,
                                                        size_t air_size,
                                                        const uint8_t air_sha256[32],
                                                        const std::string &entry_name,
                                                        const NmMaliCompileOptions &opts,
                                                        NmValhallCacheLookupSource *out_source = nullptr);

    NmValhallCacheStats stats() const;

private:
    bool load_from_path_unlocked(const std::string &path,
                                 bool unlink_if_corrupt,
                                 const NmValhallCacheKey &key,
                                 NmValhallCachedProgram &out,
                                 bool &out_corrupt,
                                 bool &out_mismatch);
    bool load_from_disk_unlocked(const NmValhallCacheKey &key,
                                 NmValhallCachedProgram &out,
                                 bool &out_corrupt,
                                 bool &out_mismatch);
    bool write_to_disk(const NmValhallCacheKey &key, const NmValhallCachedProgram &prog);
    void insert_mem_unlocked(const std::string &hex,
                             std::shared_ptr<const NmValhallCachedProgram> prog);

    struct InFlightCompile {
        std::mutex mu;
        std::condition_variable cv;
        bool done = false;
        bool ok = false;
        std::shared_ptr<const NmValhallCachedProgram> prog;
    };

    std::string cache_dir_;
    std::string system_cache_dir_;
    bool world_readable_ = false;
    uint32_t expected_gpu_id_;
    uint32_t expected_gpu_variant_;
    uint32_t expected_arch_;
    size_t max_mem_entries_;

    mutable std::mutex mu_;
    std::list<std::pair<std::string, std::shared_ptr<const NmValhallCachedProgram>>> lru_list_;
    std::unordered_map<
        std::string,
        std::list<std::pair<std::string, std::shared_ptr<const NmValhallCachedProgram>>>::iterator>
        lru_map_;
    std::unordered_map<std::string, std::shared_ptr<InFlightCompile>> in_flight_;
    NmValhallCacheStats stats_{};
};

} // namespace nm::mali

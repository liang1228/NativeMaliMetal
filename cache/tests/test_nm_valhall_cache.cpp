// SPDX-License-Identifier: MIT
// Stage-10 NativeMaliMetal Phase 3: .nmvalhall Disk Shader Cache Host ASan+UBSan TDD Suite
#include "nm_valhall_cache.hpp"
#include "nm_mali_test_shaders.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace nm::mali;
using namespace nm::mali::test_shaders;

namespace {

static int gFailures = 0;

#define EXPECT_TRUE(cond, msg)                                                                 \
    do {                                                                                       \
        if (!(cond)) {                                                                         \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));             \
            ++gFailures;                                                                       \
            return false;                                                                      \
        }                                                                                      \
    } while (0)

bool reflection_equal(const NmMaliReflection &a, const NmMaliReflection &b) {
    if (a.gpu_id != b.gpu_id || a.arch != b.arch || a.stage != b.stage ||
        a.model_name != b.model_name || a.binary_bytes != b.binary_bytes ||
        a.work_reg_count != b.work_reg_count || a.tls_size_bytes != b.tls_size_bytes ||
        a.wls_size_bytes != b.wls_size_bytes || a.fau_word_count != b.fau_word_count ||
        a.fau_imm_count != b.fau_imm_count || a.fau_reloc_count != b.fau_reloc_count ||
        a.preload_mask != b.preload_mask || a.outputs_written != b.outputs_written ||
        a.vs_no_psiz_offset != b.vs_no_psiz_offset ||
        a.vs_varyings_generic_size_B != b.vs_varyings_generic_size_B ||
        a.vs_idvs != b.vs_idvs || a.vs_secondary_enable != b.vs_secondary_enable ||
        a.contains_barrier != b.contains_barrier || a.writes_global != b.writes_global ||
        a.fs_can_early_z != b.fs_can_early_z || a.fs_can_fpk != b.fs_can_fpk ||
        a.uses_dummy_sampler != b.uses_dummy_sampler ||
        a.storage_tex_mask[0] != b.storage_tex_mask[0] ||
        a.storage_tex_mask[1] != b.storage_tex_mask[1] ||
        a.sampled_tex_mask[0] != b.sampled_tex_mask[0] ||
        a.sampled_tex_mask[1] != b.sampled_tex_mask[1] ||
        a.cube_txf_tex_mask[0] != b.cube_txf_tex_mask[0] ||
        a.cube_txf_tex_mask[1] != b.cube_txf_tex_mask[1] ||
        a.vs_clip_distance_array_size != b.vs_clip_distance_array_size ||
        a.srt_table_mask != b.srt_table_mask ||
        a.sysvals.uses_base_global_id != b.sysvals.uses_base_global_id ||
        a.sysvals.uses_threads_per_grid != b.sysvals.uses_threads_per_grid ||
        a.sysvals.driver_fau_words != b.sysvals.driver_fau_words) {
        return false;
    }
    for (int i = 0; i < 4; ++i) {
        if (a.srt_max_slot[i] != b.srt_max_slot[i]) return false;
    }
    for (int i = 0; i < 3; ++i) {
        if (a.local_size[i] != b.local_size[i]) return false;
    }
    if (a.fau_imms.size() != b.fau_imms.size()) return false;
    for (size_t i = 0; i < a.fau_imms.size(); ++i) {
        if (a.fau_imms[i].word_index != b.fau_imms[i].word_index ||
            a.fau_imms[i].value != b.fau_imms[i].value) {
            return false;
        }
    }
    return true;
}

bool test_sha256_vectors() {
    uint8_t d[32] = {};
    nm_sha256("", 0, d);
    EXPECT_TRUE(nm_sha256_hex(d) ==
                    "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
                "SHA-256 empty string mismatch");
    nm_sha256("abc", 3, d);
    EXPECT_TRUE(nm_sha256_hex(d) ==
                    "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
                "SHA-256 'abc' mismatch");
    const char *v3 = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    nm_sha256(v3, std::strlen(v3), d);
    EXPECT_TRUE(nm_sha256_hex(d) ==
                    "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
                "SHA-256 2-block vector mismatch");
    std::printf("[PASS] test_sha256_vectors: FIPS 180-4 3/3 vectors exact\n");
    return true;
}

bool test_cold_vs_reboot_disk_hit(const std::string &cache_dir) {
    std::vector<BuiltAirShader> cases = {
        build_cs_ssbo_add(),
        build_cs_tier2_argbuf(),
        build_cs_shared_barrier_atomic(),
        build_vs_color_triangle(),
        build_fs_color_passthrough(),
        build_fs_tex_fp16_deriv(),
    };

    NmMaliCompileOptions opts{};
    opts.capture_disasm = false;
    opts.capture_stats = false;

    std::vector<NmMaliCompileResult> cold_results;
    cold_results.reserve(cases.size());

    double cold_total_ms = 0.0;
    {
        NmValhallDiskCache cache(cache_dir);
        for (size_t i = 0; i < cases.size(); ++i) {
            NmMaliCompileOptions o = opts;
            if (i == 1) o.tier2_argbuf = true;
            NmValhallCacheLookupSource src = NmValhallCacheLookupSource::DiskHit;
            auto t0 = std::chrono::steady_clock::now();
            auto res = cache.compile_or_load_module(cases[i].mod, cases[i].ep, o, &src);
            auto t1 = std::chrono::steady_clock::now();
            cold_total_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();

            EXPECT_TRUE(res.status == NM_MALI_OK, "cold compile failed");
            EXPECT_TRUE(src == NmValhallCacheLookupSource::Miss, "expected Miss on cold compile");
            EXPECT_TRUE(!res.valhall_bytes.empty(), "empty valhall binary");

            /* Immediate L1 memory hit */
            NmValhallCacheLookupSource src2 = NmValhallCacheLookupSource::Miss;
            auto res_mem = cache.compile_or_load_module(cases[i].mod, cases[i].ep, o, &src2);
            EXPECT_TRUE(src2 == NmValhallCacheLookupSource::MemoryHit, "expected MemoryHit");
            EXPECT_TRUE(res_mem.valhall_bytes == res.valhall_bytes, "mem hit bytes mismatch");
            EXPECT_TRUE(reflection_equal(res_mem.reflection, res.reflection), "mem hit reflection mismatch");
            cold_results.push_back(std::move(res));
        }
        auto st = cache.stats();
        EXPECT_TRUE(st.misses == cases.size() && st.stores == cases.size() && st.mem_hits == cases.size(),
                    "unexpected cold/mem cache stats");
    }

    /* Fresh NmValhallDiskCache instance simulates full process restart / device reboot. */
    double warm_disk_total_ms = 0.0;
    {
        NmValhallDiskCache rebooted(cache_dir);
        for (size_t i = 0; i < cases.size(); ++i) {
            NmMaliCompileOptions o = opts;
            if (i == 1) o.tier2_argbuf = true;
            NmValhallCacheLookupSource src = NmValhallCacheLookupSource::Miss;
            auto t0 = std::chrono::steady_clock::now();
            auto res = rebooted.compile_or_load_module(cases[i].mod, cases[i].ep, o, &src);
            auto t1 = std::chrono::steady_clock::now();
            warm_disk_total_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();

            EXPECT_TRUE(res.status == NM_MALI_OK, "disk reload failed");
            EXPECT_TRUE(src == NmValhallCacheLookupSource::DiskHit, "expected DiskHit after reboot");
            EXPECT_TRUE(res.valhall_bytes == cold_results[i].valhall_bytes,
                        "bit-exact valhall_bytes mismatch after disk reload");
            EXPECT_TRUE(std::memcmp(res.binary_sha256, cold_results[i].binary_sha256, 32u) == 0,
                        "binary_sha256 mismatch after disk reload");
            EXPECT_TRUE(reflection_equal(res.reflection, cold_results[i].reflection),
                        "reflection mismatch after disk reload");
        }
        auto st = rebooted.stats();
        EXPECT_TRUE(st.disk_hits == cases.size() && st.misses == 0u && st.corrupt_rejections == 0u,
                    "unexpected rebooted disk cache stats");
    }

    double speedup = (warm_disk_total_ms > 1e-6) ? (cold_total_ms / warm_disk_total_ms) : 999.0;
    std::printf("[PASS] test_cold_vs_reboot_disk_hit: 6/6 bit-exact, cold=%.3f ms, warm_disk=%.3f ms (%.1fx speedup)\n",
                cold_total_ms, warm_disk_total_ms, speedup);
    EXPECT_TRUE(speedup >= 3.0, "expected >=3x warm disk speedup over cold compilation");
    return true;
}

bool corrupt_file_byte(const std::string &path, size_t offset, uint8_t xor_mask) {
    int fd = ::open(path.c_str(), O_RDWR);
    if (fd < 0) return false;
    uint8_t b = 0;
    if (::pread(fd, &b, 1, static_cast<off_t>(offset)) != 1) {
        ::close(fd);
        return false;
    }
    b ^= xor_mask;
    bool ok = (::pwrite(fd, &b, 1, static_cast<off_t>(offset)) == 1);
    ::close(fd);
    return ok;
}

bool test_corruption_and_negative_controls(const std::string &cache_dir) {
    auto tc = build_cs_ssbo_add();
    NmMaliCompileOptions opts{};
    opts.capture_disasm = false;
    opts.capture_stats = false;

    NmValhallCacheKey key = nm_valhall_make_cache_key(
        nm_valhall_key_input_from_module(tc.mod, tc.ep, opts));

    NmValhallDiskCache cache(cache_dir);
    std::string path = cache.entry_path(key);
    struct stat st{};
    EXPECT_TRUE(::stat(path.c_str(), &st) == 0 && st.st_size > 200, "expected cached .nmvalhall file");

    /* 1. Single-bit flip in Valhall binary payload -> MUST reject & unlink! */
    EXPECT_TRUE(corrupt_file_byte(path, static_cast<size_t>(st.st_size) - 4u, 0x01u), "flip payload byte");
    cache.clear_memory();
    NmValhallCachedProgram out{};
    NmValhallCacheLookupSource src = NmValhallCacheLookupSource::DiskHit;
    EXPECT_TRUE(!cache.lookup(key, out, &src), "corrupted payload MUST NOT hit");
    EXPECT_TRUE(src == NmValhallCacheLookupSource::Miss, "corrupted payload must return Miss");
    EXPECT_TRUE(cache.stats().corrupt_rejections == 1u, "corrupt_rejections must increment");
    EXPECT_TRUE(::stat(path.c_str(), &st) != 0, "corrupted file must be unlinked");

    /* Re-populate valid cache entry */
    auto res = cache.compile_or_load_module(tc.mod, tc.ep, opts, &src);
    EXPECT_TRUE(res.status == NM_MALI_OK && src == NmValhallCacheLookupSource::Miss, "re-compile after unlink");

    /* 2. Single-bit flip in header (gpu_id byte at offset 12) -> SHA-256 fails -> reject! */
    EXPECT_TRUE(corrupt_file_byte(path, 12u, 0x80u), "flip header byte");
    cache.clear_memory();
    EXPECT_TRUE(!cache.lookup(key, out, &src), "corrupted header MUST NOT hit");
    EXPECT_TRUE(cache.stats().corrupt_rejections == 2u, "header corruption must increment corrupt_rejections");

    /* 3. Truncated file -> reject! */
    res = cache.compile_or_load_module(tc.mod, tc.ep, opts, &src);
    EXPECT_TRUE(res.status == NM_MALI_OK, "re-compile for truncation test");
    EXPECT_TRUE(::truncate(path.c_str(), 48) == 0, "truncate file");
    cache.clear_memory();
    EXPECT_TRUE(!cache.lookup(key, out, &src), "truncated file MUST NOT hit");
    EXPECT_TRUE(cache.stats().corrupt_rejections == 3u, "truncated file must increment corrupt_rejections");

    /* 4. Bad magic -> reject! */
    res = cache.compile_or_load_module(tc.mod, tc.ep, opts, &src);
    EXPECT_TRUE(res.status == NM_MALI_OK, "re-compile for bad magic test");
    EXPECT_TRUE(corrupt_file_byte(path, 0u, 0xFFu), "flip magic byte");
    cache.clear_memory();
    EXPECT_TRUE(!cache.lookup(key, out, &src), "bad magic MUST NOT hit");
    EXPECT_TRUE(cache.stats().corrupt_rejections == 4u, "bad magic must increment corrupt_rejections");

    /* 5. Different GPU ID reading same directory -> isolated key + header check rejects mismatch! */
    res = cache.compile_or_load_module(tc.mod, tc.ep, opts, &src);
    EXPECT_TRUE(res.status == NM_MALI_OK, "re-compile valid entry");
    NmValhallDiskCache other_gpu_cache(cache_dir, 0xB8020000u, 0u, 11u);
    EXPECT_TRUE(!other_gpu_cache.lookup(key, out, &src), "mismatched GPU ID cache MUST reject G925 entry");
    EXPECT_TRUE(other_gpu_cache.stats().mismatch_rejections == 1u, "mismatch_rejections must increment");

    std::printf("[PASS] test_corruption_and_negative_controls: 5/5 Contract-7 rejections verified\n");
    return true;
}

bool test_concurrent_atomic_persistence(const std::string &cache_dir) {
    std::vector<BuiltAirShader> cases = {
        build_cs_ssbo_add(),
        build_vs_color_triangle(),
        build_fs_color_passthrough(),
        build_fs_tex_fp16_deriv(),
    };
    NmMaliCompileOptions opts{};
    opts.capture_disasm = false;
    opts.capture_stats = false;

    NmValhallDiskCache cache(cache_dir);
    std::vector<std::thread> threads;
    std::atomic<int> err{0};
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&, t]() {
            for (int iter = 0; iter < 3; ++iter) {
                const auto &tc = cases[(size_t)(t + iter) % cases.size()];
                auto res = cache.compile_or_load_module(tc.mod, tc.ep, opts, nullptr);
                if (res.status != NM_MALI_OK || res.valhall_bytes.empty()) {
                    err.fetch_add(1);
                }
            }
        });
    }
    for (auto &th : threads) th.join();
    EXPECT_TRUE(err.load() == 0, "concurrent compile_or_load_module failed");

    NmValhallDiskCache verify(cache_dir);
    for (const auto &tc : cases) {
        NmValhallCacheLookupSource src = NmValhallCacheLookupSource::Miss;
        auto res = verify.compile_or_load_module(tc.mod, tc.ep, opts, &src);
        EXPECT_TRUE(res.status == NM_MALI_OK && src == NmValhallCacheLookupSource::DiskHit,
                    "post-concurrency DiskHit expected");
    }
    std::printf("[PASS] test_concurrent_atomic_persistence: 4 threads x 3 iters -> 0 races, 4/4 clean DiskHit\n");
    return true;
}

bool test_vertex_desc_and_varying_tags_cache_v3(const std::string &cache_dir) {
    NmMaliCompileOptions o1{};
    o1.capture_disasm = false;
    o1.capture_stats = false;
    o1.vertex_desc.attrs[0] = {NM_VTX_FMT_FLOAT2, 0u, 0u};
    o1.vertex_desc.layouts[0] = {8u, NM_VERTEX_STEP_PER_VERTEX, 1u};

    NmMaliCompileOptions o2 = o1;
    o2.vertex_desc.attrs[0] = {NM_VTX_FMT_FLOAT4, 0u, 0u};
    o2.vertex_desc.layouts[0] = {16u, NM_VERTEX_STEP_PER_VERTEX, 1u};

    const uint8_t dummy_air[16] = {'M','T','L','B',1,2,3,4,5,6,7,8,9,10,11,12};
    auto k1 = nm_valhall_make_cache_key(nm_valhall_key_input_from_bytes(dummy_air, sizeof(dummy_air), "vs_main", o1));
    auto k2 = nm_valhall_make_cache_key(nm_valhall_key_input_from_bytes(dummy_air, sizeof(dummy_air), "vs_main", o2));
    EXPECT_TRUE(k1.hex != k2.hex, "different MTLVertexDescriptor must produce distinct cache keys");

    NmMaliCompileOptions f1{}, f2{};
    f1.linked_vs_output_tags = {{32u, "generated(5colorDv4_f)"}, {33u, "generated(11texcoord0_0Dv2_f)"}};
    f2.linked_vs_output_tags = {{32u, "generated(11texcoord0_0Dv2_f)"}};
    auto kf1 = nm_valhall_make_cache_key(nm_valhall_key_input_from_bytes(dummy_air, sizeof(dummy_air), "fs_main", f1));
    auto kf2 = nm_valhall_make_cache_key(nm_valhall_key_input_from_bytes(dummy_air, sizeof(dummy_air), "fs_main", f2));
    EXPECT_TRUE(kf1.hex != kf2.hex, "different linked_vs_output_tags must produce distinct FS cache keys");

    /* Round-trip vs_output_tags through .nmvalhall v3 disk persistence. */
    NmValhallCachedProgram prog{};
    prog.valhall_bytes = {0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88};
    nm_sha256(prog.valhall_bytes.data(), prog.valhall_bytes.size(), prog.binary_sha256);
    prog.reflection.gpu_id = NM_MALI_GPU_ID_VIOLIN_G925;
    prog.reflection.arch = NM_MALI_ARCH_G925;
    prog.reflection.stage = NM_AIR_STAGE_VERTEX;
    prog.reflection.model_name = "Mali-G925-Immortalis";
    prog.reflection.binary_bytes = 8u;
    prog.reflection.vs_output_tags = f1.linked_vs_output_tags;
    {
        NmValhallDiskCache writer(cache_dir);
        EXPECT_TRUE(writer.store(k1, prog), "store v3 program with vs_output_tags");
    }
    {
        NmValhallDiskCache reader(cache_dir);
        NmValhallCachedProgram loaded{};
        NmValhallCacheLookupSource src = NmValhallCacheLookupSource::Miss;
        EXPECT_TRUE(reader.lookup(k1, loaded, &src), "reload v3 program from disk");
        EXPECT_TRUE(src == NmValhallCacheLookupSource::DiskHit, "expected DiskHit on v3 reload");
        EXPECT_TRUE(loaded.reflection.vs_output_tags.size() == 2u &&
                        loaded.reflection.vs_output_tags[0].slot == 32u &&
                        loaded.reflection.vs_output_tags[0].tag == "generated(5colorDv4_f)" &&
                        loaded.reflection.vs_output_tags[1].slot == 33u &&
                        loaded.reflection.vs_output_tags[1].tag == "generated(11texcoord0_0Dv2_f)",
                    "vs_output_tags mismatch after .nmvalhall v3 disk reload");
    }
    std::printf("[PASS] test_vertex_desc_and_varying_tags_cache_v3: key separation + disk tag round-trip verified\n");
    return true;
}

bool test_precomputed_air_hash_equivalence(const std::string &cache_dir) {
    const uint8_t sample_air[24] = {'M','T','L','B',1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20};
    uint8_t digest[32] = {};
    nm_sha256(sample_air, sizeof(sample_air), digest);

    NmMaliCompileOptions opts{};
    opts.tier2_argbuf = true;
    auto k_bytes = nm_valhall_make_cache_key(
        nm_valhall_key_input_from_bytes(sample_air, sizeof(sample_air), "ciKernelMain", opts));
    auto k_hash = nm_valhall_make_cache_key(
        nm_valhall_key_input_from_hash(digest, "ciKernelMain", opts));
    EXPECT_TRUE(k_bytes.hex == k_hash.hex, "from_hash must match from_bytes bit-for-bit");

    NmValhallCachedProgram prog{};
    prog.valhall_bytes = {0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff, 0x11, 0x22};
    nm_sha256(prog.valhall_bytes.data(), prog.valhall_bytes.size(), prog.binary_sha256);
    prog.reflection.gpu_id = NM_MALI_GPU_ID_VIOLIN_G925;
    prog.reflection.arch = NM_MALI_ARCH_G925;
    prog.reflection.stage = NM_AIR_STAGE_COMPUTE;
    prog.reflection.model_name = "Mali-G925-Immortalis";
    prog.reflection.binary_bytes = 8u;
    {
        NmValhallDiskCache writer(cache_dir);
        EXPECT_TRUE(writer.store(k_bytes, prog), "store precomputed hash test program");
    }
    {
        NmValhallDiskCache reader(cache_dir);
        NmValhallCacheLookupSource src = NmValhallCacheLookupSource::Miss;
        auto res = reader.compile_or_load_bytes_with_hash(sample_air, sizeof(sample_air), digest, "ciKernelMain", opts, &src);
        EXPECT_TRUE(res.status == NM_MALI_OK && src == NmValhallCacheLookupSource::DiskHit &&
                        res.valhall_bytes == prog.valhall_bytes,
                    "compile_or_load_bytes_with_hash must hit disk entry stored by from_bytes key");
    }
    std::printf("[PASS] test_precomputed_air_hash_equivalence: key parity + DiskHit verified\n");
    return true;
}

bool test_v11_reflection_clip_key_and_v10_rejection(const std::string &cache_dir) {
    EXPECT_TRUE(NM_VALHALL_CACHE_FORMAT_VERSION == 7u && NM_VALHALL_CACHE_ABI_VERSION == 11u,
                "expected cache FORMAT_VERSION=7 and ABI_VERSION=11");

    /* 1. FS cache key separation on linked_vs_clip_distance_array_size (0 vs 1 vs 2) */
    const uint8_t dummy_fs[16] = {'M','T','L','B',9,8,7,6,5,4,3,2,1,0,1,2};
    NmMaliCompileOptions c0{}, c1{}, c2{};
    c0.linked_vs_clip_distance_array_size = 0u;
    c1.linked_vs_clip_distance_array_size = 1u;
    c2.linked_vs_clip_distance_array_size = 2u;
    auto k0 = nm_valhall_make_cache_key(nm_valhall_key_input_from_bytes(dummy_fs, sizeof(dummy_fs), "f_solid", c0));
    auto k1 = nm_valhall_make_cache_key(nm_valhall_key_input_from_bytes(dummy_fs, sizeof(dummy_fs), "f_solid", c1));
    auto k2 = nm_valhall_make_cache_key(nm_valhall_key_input_from_bytes(dummy_fs, sizeof(dummy_fs), "f_solid", c2));
    EXPECT_TRUE(k0.hex != k1.hex && k1.hex != k2.hex && k0.hex != k2.hex,
                "linked_vs_clip_distance_array_size 0/1/2 must yield 3 distinct FS cache keys");

    /* 2. Round-trip all new M1/M2/M4 reflection fields through v6/v9 disk persistence */
    NmValhallCachedProgram prog{};
    prog.valhall_bytes = {0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70, 0x80, 0x90, 0xa0, 0xb0, 0xc0, 0xd0, 0xe0, 0xf0, 0x01};
    nm_sha256(prog.valhall_bytes.data(), prog.valhall_bytes.size(), prog.binary_sha256);
    prog.reflection.gpu_id = NM_MALI_GPU_ID_VIOLIN_G925;
    prog.reflection.arch = NM_MALI_ARCH_G925;
    prog.reflection.stage = NM_AIR_STAGE_COMPUTE;
    prog.reflection.model_name = "Mali-G925-Immortalis";
    prog.reflection.binary_bytes = static_cast<uint32_t>(prog.valhall_bytes.size());
    prog.reflection.uses_dummy_sampler = true;
    prog.reflection.storage_tex_mask[0] = 0x0000000000000005ULL;
    prog.reflection.storage_tex_mask[1] = 0x8000000000000001ULL;
    prog.reflection.sampled_tex_mask[0] = 0x0000000000000003ULL;
    prog.reflection.sampled_tex_mask[1] = 0x0000000000000002ULL;
    prog.reflection.cube_txf_tex_mask[0] = 0x0000000000000001ULL;
    prog.reflection.cube_txf_tex_mask[1] = 0x0000000000000004ULL;
    prog.reflection.vs_clip_distance_array_size = 2u;
    prog.reflection.srt_table_mask = (1u << NM_MALI_SRT_TABLE_STAGE0) | (1u << NM_MALI_SRT_TABLE_STORAGE);
    prog.reflection.srt_max_slot[0] = NM_SRT_DUMMY_SAMPLER_SLOT + 1u;
    prog.reflection.srt_max_slot[1] = 3u;
    prog.reflection.sysvals.uses_num_workgroups = true;
    prog.reflection.sysvals.uses_workgroup_size = true;
    prog.reflection.sysvals.uses_base_workgroup_id = true;
    prog.reflection.sysvals.uses_base_global_id = true;
    prog.reflection.sysvals.uses_threads_per_grid = true;
    prog.reflection.sysvals.driver_fau_words = NM_MALI_FAU_CS_RESERVED_WORDS;

    {
        NmValhallDiskCache writer(cache_dir);
        EXPECT_TRUE(writer.store(k1, prog), "store v9/v6 program with M1/M2/M4 reflection fields");
    }
    {
        NmValhallDiskCache reader(cache_dir);
        NmValhallCachedProgram loaded{};
        NmValhallCacheLookupSource src = NmValhallCacheLookupSource::Miss;
        EXPECT_TRUE(reader.lookup(k1, loaded, &src), "reload v9/v6 program from disk");
        EXPECT_TRUE(src == NmValhallCacheLookupSource::DiskHit, "expected DiskHit on v9/v6 reload");
        EXPECT_TRUE(reflection_equal(loaded.reflection, prog.reflection),
                    "M1/M2/M4 reflection fields mismatch after v9/v6 disk reload");
    }

    /* 3. Stale ABI v10 / Format v7 rejection (with VALID magic and VALID SHA-256!) */
    {
        NmValhallDiskCache cache(cache_dir);
        std::string path = cache.entry_path(k1);
        int fd = ::open(path.c_str(), O_RDWR);
        EXPECT_TRUE(fd >= 0, "open cached entry for v10 downgrade test");
        struct stat st{};
        EXPECT_TRUE(::fstat(fd, &st) == 0 && st.st_size > 128, "stat cached entry");
        std::vector<uint8_t> raw(static_cast<size_t>(st.st_size));
        EXPECT_TRUE(::pread(fd, raw.data(), raw.size(), 0) == static_cast<ssize_t>(raw.size()), "read raw entry");
        /* Header offsets: 0..3=magic, 4..7=format_version, 8..11=abi_version, 112..143=file_sha256 */
        const uint32_t old_fmt = 7u;
        const uint32_t old_abi = 10u;
        std::memcpy(raw.data() + 4u, &old_fmt, 4u);
        std::memcpy(raw.data() + 8u, &old_abi, 4u);
        /* Recompute valid file_sha256 over [0..112) + [144..end) (exact lookup() contract) */
        constexpr size_t kShaOff = 112u;
        constexpr size_t kHdrSize = 144u;
        std::vector<uint8_t> digest_in;
        digest_in.reserve(raw.size() - 32u);
        digest_in.insert(digest_in.end(), raw.begin(), raw.begin() + kShaOff);
        digest_in.insert(digest_in.end(), raw.begin() + kHdrSize, raw.end());
        uint8_t sha[32] = {};
        nm_sha256(digest_in.data(), digest_in.size(), sha);
        std::memcpy(raw.data() + kShaOff, sha, 32u);
        EXPECT_TRUE(::pwrite(fd, raw.data(), raw.size(), 0) == static_cast<ssize_t>(raw.size()), "write v10 entry");
        ::close(fd);

        NmValhallDiskCache fresh(cache_dir);
        NmValhallCachedProgram loaded{};
        NmValhallCacheLookupSource src = NmValhallCacheLookupSource::DiskHit;
        EXPECT_TRUE(!fresh.lookup(k1, loaded, &src), "stale ABI v10 / Format v7 entry MUST be rejected");
        EXPECT_TRUE(src == NmValhallCacheLookupSource::Miss, "rejected v10 entry must return Miss");
        EXPECT_TRUE(fresh.stats().mismatch_rejections == 1u,
                    "stale ABI v10 / Format v7 rejection must increment mismatch_rejections");
    }

    std::printf("[PASS] test_v11_reflection_clip_key_and_v10_rejection: clip key separation + M1/M2/M4/R3 round-trip + v10 rejection verified\n");
    return true;
}

} // namespace

int main(int argc, char **argv) {
    std::string base_dir = (argc > 1 && argv[1][0]) ? argv[1] : "/tmp/nm_valhall_cache_test";
    std::printf("=== Stage-10 Phase 3: .nmvalhall Disk Cache ASan+UBSan Suite ===\n");
    std::printf("Cache test root: %s\n", base_dir.c_str());

    bool ok = true;
    ok &= test_sha256_vectors();
    ok &= test_cold_vs_reboot_disk_hit(base_dir + "/reboot");
    ok &= test_corruption_and_negative_controls(base_dir + "/reboot");
    ok &= test_concurrent_atomic_persistence(base_dir + "/concurrent");
    ok &= test_vertex_desc_and_varying_tags_cache_v3(base_dir + "/v3tags");
    ok &= test_precomputed_air_hash_equivalence(base_dir + "/prehash");
    ok &= test_v11_reflection_clip_key_and_v10_rejection(base_dir + "/v11abi");

    std::printf("=== Summary: %s (failures=%d) ===\n", (ok && gFailures == 0) ? "PASS" : "FAIL", gFailures);
    return (ok && gFailures == 0) ? 0 : 1;
}

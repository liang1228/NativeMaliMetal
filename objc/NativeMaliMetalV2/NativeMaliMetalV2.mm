// SPDX-License-Identifier: MIT
// Stage-10 NativeMaliMetal Phase 3–4b: Pure ObjC++ / C++20 / C11 iPadOS 27 Desktop Metal 3 Plugin
// Targets ARM 5th-Gen Mali CSF (Immortalis-G925 MC16, PAN_ARCH=13, 0xD8300015) directly via XringMaliCsfABI v2.
// Phase 4b: Full iPadOS 27.0.1 (24A446) backboardd / QuartzCore / SpringBoard / RenderBox / CoreImage SPI:
//   - _MTLDevice initLimits (fillBaseLimits dynamic ivar probe), respondsToSelector:(targetDeviceInfo)=NO
//   - MTLDevice + MTLDeviceSPI + all 19 Metal protocol conformances via class_addProtocol
//   - Real MTLFunctionConstantValues private accessor decoding (strict methodABI validation)
//   - Async multi-queue MTLCommandQueue + cross-queue MTLSharedEvent wait/signal/notify + scheduled/completed order
//   - 24A446 backboardd fb-bgra=1 QuartzCore patch + CA_* env + syscache writer/reader + [VIOLIN_METAL_MSG]
//   - Missing-selector forwarding probe (logs first missing selector without crashing backboardd)
//   - Same-kernel single-boot-arg A/B gating (mali-native-v2=1 / mali-v2-scope=backboardd|clients|all)
// ZERO Vulkan, ZERO PanVK, ZERO metal2vulkan, ZERO Rust FFI, ZERO libLLVM, ZERO libdrm.

#import <CoreFoundation/CoreFoundation.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <IOSurface/IOSurfaceRef.h>
#import <objc/message.h>
#import <objc/runtime.h>

#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <execinfo.h>
#include <fcntl.h>
#include <limits.h>
#include <libkern/OSCacheControl.h>
#include <mach/mach.h>
#include <mach-o/dyld.h>
#include <mach-o/getsect.h>
#include <os/log.h>
#include <pthread.h>
#include <pwd.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <unistd.h>
#if __has_feature(ptrauth_calls)
#include <ptrauth.h>
#endif

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "nm_mali_runtime.hpp"
#include "nm_mali_xring_backend.hpp"

using namespace nm::mali;
using namespace nm::mali::rt;

/* Apple Metal.framework private base class for GPU plugins (exported by Metal.tbd) */
@interface _MTLDevice : NSObject
@end

@protocol NMV2OriginalStitching
- (NSString *)newDagStringWithGraphs:(NSArray<MTLFunctionStitchingGraph *> *)graphs;
@end

/* Target's private MTLFunctionConstantValues accessors (verified by methodABI before invocation) */
@interface MTLFunctionConstantValues (NMV2PrivateConstantAccess)
- (NSArray *)newIndexedConstantArray;
- (NSArray *)newNamedConstantArray;
@end

@protocol NMV2PrivateConstantValue
- (NSUInteger)dataType;
- (void *)data;
- (NSUInteger)index;
- (NSString *)name;
@end

namespace {

/* ---------------- Boot-arg A/B Switch & Scope Gating ---------------- */

bool scanBootArgToken(const char *bootargs, const char *token) {
    if (!bootargs || !token || !token[0]) return false;
    const size_t tlen = strlen(token);
    const char *p = bootargs;
    while ((p = strstr(p, token)) != nullptr) {
        const bool left_ok = (p == bootargs) || (p[-1] == ' ' || p[-1] == '\t');
        const char rc = p[tlen];
        const bool right_ok = (rc == '\0' || rc == ' ' || rc == '\t' || rc == '\n' || rc == '\r');
        if (left_ok && right_ok) return true;
        p += tlen;
    }
    return false;
}

bool readKernelBootArgs(char *buf, size_t cap) {
    if (!buf || cap < 2u) return false;
    size_t len = cap - 1u;
    buf[0] = '\0';
    if (sysctlbyname("kern.bootargs", buf, &len, nullptr, 0) != 0) {
        buf[0] = '\0';
        return false;
    }
    if (len >= cap) len = cap - 1u;
    buf[len] = '\0';
    return true;
}

bool isBackboarddProcess() {
    const char *prog = getprogname();
    return prog && strcmp(prog, "backboardd") == 0;
}

/* ---------------- Lightweight Kernel Telemetry Mark Link ([VIOLIN_METAL_MSG]) ---------------- */

struct NmV2DiagLink {
    using OpenFn = int (*)(unsigned, unsigned, uint32_t, unsigned *);
    using CloseFn = int (*)(unsigned);
    using RetainFn = int (*)(unsigned);
    unsigned port = 0;
    OpenFn openFn = nullptr;
    CloseFn closeFn = nullptr;
    mutable std::mutex mu;

    void init(unsigned accelPort) {
        std::lock_guard<std::mutex> lk(mu);
        if (port != 0u) return;
        if (void *iokit = dlopen("/System/Library/Frameworks/IOKit.framework/IOKit", RTLD_NOW | RTLD_LOCAL)) {
            openFn = reinterpret_cast<OpenFn>(dlsym(iokit, "IOServiceOpen"));
            closeFn = reinterpret_cast<CloseFn>(dlsym(iokit, "IOServiceClose"));
            if (auto retainFn = reinterpret_cast<RetainFn>(dlsym(iokit, "IOObjectRetain"))) {
                (void)retainFn(accelPort);
            }
        }
        port = accelPort;
    }

    void markUnlocked(uint32_t value) const {
        unsigned c = 0;
        if (openFn && port &&
            openFn(port, mach_task_self(), 0x41470000u | (value & 0xffffu), &c) == 0 &&
            c && closeFn) {
            closeFn(c);
        }
    }

    void mark(uint32_t value) const {
        std::lock_guard<std::mutex> lk(mu);
        markUnlocked(value);
    }

    void streamText(const char *text, uint32_t startMark = 0x7ffeu) const {
        std::lock_guard<std::mutex> lk(mu);
        if (!text) text = "";
        markUnlocked(startMark);
        const size_t len = strlen(text);
        for (size_t i = 0; i < len && i < 63u; ++i) {
            const unsigned ch = static_cast<unsigned char>(text[i]);
            if (ch >= 0x20u && ch < 0x7fu) markUnlocked(0x7000u | ch);
        }
        markUnlocked(0x7ffeu);
    }
};

static NmV2DiagLink gDiagLink;
static std::weak_ptr<NmMaliDevice> gBackboarddDev;
static std::weak_ptr<NmMaliDevice> gProcessDev;
static std::weak_ptr<XringMaliLiveBackend> gProcessBackend;
static std::atomic<uint64_t> gProfInitUs{0u};
static std::atomic<uint64_t> gProfPsoUs{0u};
static std::atomic<uint64_t> gProfLibUs{0u};
static std::atomic<uint64_t> gProfReflUs{0u};
static std::atomic<uint64_t> gProfWaitUs{0u};
static std::atomic<uint64_t> gProfEncUs{0u};
static std::mutex gMissingMu;
static std::unordered_set<std::string> gReportedMissing;

static inline uint64_t nmv2NowUs() {
    return XringMaliLiveBackend::now_us();
}

bool isWatchedDiagProcess() {
    const char *prog = getprogname();
    if (!prog) return false;
    return strcmp(prog, "backboardd") == 0 ||
           strcmp(prog, "SpringBoard") == 0 ||
           strcmp(prog, "SBRendererService") == 0 ||
           strcmp(prog, "iconservicesagent") == 0 ||
           strcmp(prog, "Preferences") == 0 ||
           strcmp(prog, "Photos") == 0 ||
           strncmp(prog, "com.apple.WebKit.GP", 19) == 0 ||
           strcmp(prog, "WidgetRenderer_Default") == 0 ||
           strncmp(prog, "DockFolderViewSe", 16) == 0 ||
           strstr(prog, "Poster") != nullptr;
}

static void nmv2AbortHandler(int sig) {
    void *frames[16] = {};
    int n = backtrace(frames, 16);
    char msg1[64] = {}, msg2[64] = {};
    size_t p1 = static_cast<size_t>(snprintf(msg1, sizeof(msg1), "V2_AB1"));
    size_t p2 = static_cast<size_t>(snprintf(msg2, sizeof(msg2), "V2_AB2"));
    int shown = 0;
    for (int i = 2; i < n && shown < 6; ++i) {
        Dl_info info{};
        if (dladdr(frames[i], &info) && info.dli_fbase) {
            const char *bn = info.dli_fname ? strrchr(info.dli_fname, '/') : nullptr;
            bn = bn ? (bn + 1) : (info.dli_fname ?: "?");
            if (strncmp(bn, "libsystem_", 10) == 0 || strcmp(bn, "libc++abi.dylib") == 0) continue;
            uintptr_t off = reinterpret_cast<uintptr_t>(frames[i]) - reinterpret_cast<uintptr_t>(info.dli_fbase);
            if (shown < 3 && p1 + 8u < sizeof(msg1)) {
                int w = snprintf(msg1 + p1, sizeof(msg1) - p1, " %.8s+%lx", bn, static_cast<unsigned long>(off));
                if (w > 0) p1 += static_cast<size_t>(w);
            } else if (shown >= 3 && p2 + 8u < sizeof(msg2)) {
                int w = snprintf(msg2 + p2, sizeof(msg2) - p2, " %.8s+%lx", bn, static_cast<unsigned long>(off));
                if (w > 0) p2 += static_cast<size_t>(w);
            }
            ++shown;
        }
    }
    if (gDiagLink.port != 0u) {
        gDiagLink.streamText(msg1, 0x7ffeu);
        if (shown > 3) gDiagLink.streamText(msg2, 0x7ffeu);
    }
    signal(sig, SIG_DFL);
    raise(sig);
}

static void nmv2InstallAbortProbeOnce() {
    if (!isWatchedDiagProcess() || isBackboarddProcess()) return;
    static std::once_flag once;
    std::call_once(once, []() {
        signal(SIGABRT, nmv2AbortHandler);
        signal(SIGSEGV, nmv2AbortHandler);
        signal(SIGBUS, nmv2AbortHandler);
    });
}

void answerMissing(NSInvocation *anInvocation) {
    if (!anInvocation) return;
    const NSUInteger len = anInvocation.methodSignature.methodReturnLength;
    if (len == 0u) return;
    alignas(16) unsigned char zero[256] = {};
    if (len <= sizeof(zero)) {
        [anInvocation setReturnValue:zero];
    }
}

/* ---------------- Apple System MTLCompiler.framework AIR Frontend ---------------- */
/* Invokes iPadOS 27's on-device MTLCompiler.framework solely to produce Apple AIR .metallib bytes
 * for runtime MSL source & CoreImage/RenderBox DAG stitching, which are then compiled natively
 * through our pure C++20 AIR -> NIR -> Mali Valhall v13 backend (ZERO Vulkan/PanVK/Rust). */
typedef void (^NmV2CodeGenReply)(int32_t status, const void *reply, size_t length, const char *message);

static void *nmv2RunLargeStackBlock(void *block) {
    @autoreleasepool {
        ((__bridge void (^)(void))block)();
    }
    return nullptr;
}

static void nmv2OnLargeStack(void (^body)(void)) {
    pthread_attr_t attr;
    pthread_t th;
    if (pthread_attr_init(&attr) != 0) {
        body();
        return;
    }
    const bool ok = (pthread_attr_setstacksize(&attr, 16u << 20) == 0) &&
                    (pthread_create(&th, &attr, nmv2RunLargeStackBlock, (__bridge void *)body) == 0);
    pthread_attr_destroy(&attr);
    if (ok) pthread_join(th, nullptr);
    else body();
}

/* ---------------- Persistent L1/L2 Cache for MTLCompiler AIR CodeGen (req 5/13/14) ---------------- */
/* Caches Apple MTLCompiler.framework outputs (.metallib AIR bytes) by SHA-256(reqType || request)
 * both in-memory (256 entries) AND on persistent sdata disk (<cacheDir>/airgen/<hh>/<req>_<hex>.mtlb).
 * On warm reboot, dlopen(MTLCompiler) never even runs AND cached AIR bytes are bit-exact so
 * NmValhallDiskCache also achieves 100% disk hits (zero LLVM JIT & zero Valhall recompile!). */
struct NmV2CodeGenDiskHdr {
    uint8_t magic[4];      /* "NMCG" */
    uint32_t version;      /* 1 */
    uint32_t req_type;
    uint32_t payload_len;
    uint8_t payload_sha256[32];
};
static_assert(sizeof(NmV2CodeGenDiskHdr) == 48u, "NmV2CodeGenDiskHdr size drift");

static std::mutex gCgDirMu;
static std::string gCodeGenCacheDir;
static std::string gCodeGenSysCacheDir;
static bool gCodeGenWorldReadable = false;
static std::atomic<uint64_t> gCgHitsMem{0u};
static std::atomic<uint64_t> gCgHitsDisk{0u};
static std::atomic<uint64_t> gCgMisses{0u};
static std::atomic<uint64_t> gCgMissMs{0u};
static std::atomic<uint64_t> gCgTmpSeq{1u};

static void nmv2ConfigureCodeGenCache(const std::string &cacheDir,
                                      const std::string &sysCacheDir,
                                      bool worldReadable) {
    std::lock_guard<std::mutex> lk(gCgDirMu);
    if (!cacheDir.empty()) gCodeGenCacheDir = cacheDir;
    if (!sysCacheDir.empty()) gCodeGenSysCacheDir = sysCacheDir;
    gCodeGenWorldReadable = worldReadable;
}

static bool nmv2MkdirP(const std::string &path) {
    if (path.empty()) return false;
    std::string cur;
    size_t i = 0u;
    if (path[0] == '/') { cur = "/"; i = 1u; }
    while (i <= path.size()) {
        const size_t slash = path.find('/', i);
        std::string part = (slash == std::string::npos) ? path.substr(i) : path.substr(i, slash - i);
        if (!part.empty()) {
            if (!cur.empty() && cur.back() != '/') cur.push_back('/');
            cur += part;
            struct stat st{};
            if (::stat(cur.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) {
                /* exists */
            } else if (::mkdir(cur.c_str(), 0755) != 0 && errno != EEXIST) {
                return false;
            }
        }
        if (slash == std::string::npos) break;
        i = slash + 1u;
    }
    return true;
}

static NSData *nmv2CodeGenDiskLoad(const std::string &path, uint32_t reqType, bool unlinkCorrupt) {
    if (path.empty()) return nil;
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return nil;
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(NmV2CodeGenDiskHdr)) ||
        st.st_size > static_cast<off_t>(16 * 1024 * 1024)) {
        ::close(fd);
        if (unlinkCorrupt) ::unlink(path.c_str());
        return nil;
    }
    const size_t total = static_cast<size_t>(st.st_size);
    std::vector<uint8_t> raw(total);
    size_t got = 0u;
    while (got < total) {
        ssize_t n = ::read(fd, raw.data() + got, total - got);
        if (n < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            return nil;
        }
        if (n == 0) break;
        got += static_cast<size_t>(n);
    }
    ::close(fd);
    if (got != total) return nil;

    NmV2CodeGenDiskHdr hdr{};
    memcpy(&hdr, raw.data(), sizeof(hdr));
    if (memcmp(hdr.magic, "NMCG", 4) != 0 || hdr.version != 1u || hdr.req_type != reqType ||
        hdr.payload_len == 0u || sizeof(hdr) + static_cast<size_t>(hdr.payload_len) != total) {
        if (unlinkCorrupt) ::unlink(path.c_str());
        return nil;
    }
    uint8_t sha[CC_SHA256_DIGEST_LENGTH] = {};
    CC_SHA256(raw.data() + sizeof(hdr), static_cast<CC_LONG>(hdr.payload_len), sha);
    if (memcmp(sha, hdr.payload_sha256, CC_SHA256_DIGEST_LENGTH) != 0) {
        if (unlinkCorrupt) ::unlink(path.c_str());
        return nil;
    }
    return [NSData dataWithBytes:raw.data() + sizeof(hdr) length:hdr.payload_len];
}

static void nmv2CodeGenDiskStore(const std::string &dir, bool worldReadable,
                                 const std::string &hex, uint32_t reqType, NSData *payload) {
    if (dir.empty() || hex.size() < 2u || !payload || payload.length == 0u ||
        payload.length > 15u * 1024u * 1024u) {
        return;
    }
    const std::string root = dir + "/airgen";
    const std::string shard = root + "/" + hex.substr(0, 2);
    if (!nmv2MkdirP(shard)) return;
    if (worldReadable) {
        (void)::chmod(root.c_str(), 0777);
        (void)::chmod(shard.c_str(), 0777);
    }
    NmV2CodeGenDiskHdr hdr{};
    memcpy(hdr.magic, "NMCG", 4);
    hdr.version = 1u;
    hdr.req_type = reqType;
    hdr.payload_len = static_cast<uint32_t>(payload.length);
    CC_SHA256(payload.bytes, static_cast<CC_LONG>(payload.length), hdr.payload_sha256);

    const std::string finalPath = shard + "/" + std::to_string(reqType) + "_" + hex + ".mtlb";
    const uint64_t seq = gCgTmpSeq.fetch_add(1u, std::memory_order_relaxed);
    const std::string tmpPath = finalPath + ".tmp." + std::to_string(::getpid()) + "." + std::to_string(seq);
    int fd = ::open(tmpPath.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0644);
    if (fd < 0) return;
    if (worldReadable) (void)::fchmod(fd, 0644);
    auto writeAll = [](int f, const uint8_t *buf, size_t len) -> bool {
        size_t off = 0u;
        while (off < len) {
            ssize_t n = ::write(f, buf + off, len - off);
            if (n < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (n == 0) return false;
            off += static_cast<size_t>(n);
        }
        return true;
    };
    const bool ok = writeAll(fd, reinterpret_cast<const uint8_t *>(&hdr), sizeof(hdr)) &&
                    writeAll(fd, static_cast<const uint8_t *>(payload.bytes), payload.length);
    ::close(fd);
    if (!ok || ::rename(tmpPath.c_str(), finalPath.c_str()) != 0) {
        ::unlink(tmpPath.c_str());
    }
}

static NSData *nmv2CodeGenRequest(uint32_t reqType,
                                  const std::vector<uint8_t> &request,
                                  NSString **warnings,
                                  NSString **failure) {
    /* Compute deterministic SHA-256 cache key BEFORE dlopen(MTLCompiler) / sLock / pthread_create! */
    uint8_t digest[CC_SHA256_DIGEST_LENGTH] = {};
    {
        CC_SHA256_CTX ctx;
        CC_SHA256_Init(&ctx);
        static const char kDomain[] = "NMV2-CG-V1";
        CC_SHA256_Update(&ctx, kDomain, sizeof(kDomain) - 1u);
        CC_SHA256_Update(&ctx, &reqType, sizeof(reqType));
        size_t off = 0u;
        while (off < request.size()) {
            const CC_LONG chunk = (request.size() - off > 0x40000000u)
                ? 0x40000000u : static_cast<CC_LONG>(request.size() - off);
            CC_SHA256_Update(&ctx, request.data() + off, chunk);
            off += chunk;
        }
        CC_SHA256_Final(digest, &ctx);
    }
    const std::string keyHex = nm_sha256_hex(digest);
    const std::string memKey = std::to_string(reqType) + ":" + keyHex;

    static std::mutex sCgCacheMu;
    static std::unordered_map<std::string, NSData *> sCgMemCache;
    {
        std::lock_guard<std::mutex> lk(sCgCacheMu);
        auto it = sCgMemCache.find(memKey);
        if (it != sCgMemCache.end() && it->second) {
            gCgHitsMem.fetch_add(1u, std::memory_order_relaxed);
            if (warnings) *warnings = nil;
            if (failure) *failure = nil;
            return it->second;
        }
    }

    std::string cacheDir, sysCacheDir;
    bool worldReadable = false;
    {
        std::lock_guard<std::mutex> lk(gCgDirMu);
        cacheDir = gCodeGenCacheDir;
        sysCacheDir = gCodeGenSysCacheDir;
        worldReadable = gCodeGenWorldReadable;
    }
    NSData *diskData = nil;
    if (!cacheDir.empty()) {
        const std::string p = cacheDir + "/airgen/" + keyHex.substr(0, 2) + "/" +
                              std::to_string(reqType) + "_" + keyHex + ".mtlb";
        diskData = nmv2CodeGenDiskLoad(p, reqType, true);
    }
    if (!diskData && !sysCacheDir.empty() && sysCacheDir != cacheDir) {
        const std::string sp = sysCacheDir + "/airgen/" + keyHex.substr(0, 2) + "/" +
                               std::to_string(reqType) + "_" + keyHex + ".mtlb";
        diskData = nmv2CodeGenDiskLoad(sp, reqType, false);
    }
    if (diskData) {
        const uint64_t dh = gCgHitsDisk.fetch_add(1u, std::memory_order_relaxed) + 1u;
        {
            std::lock_guard<std::mutex> lk(sCgCacheMu);
            if (sCgMemCache.size() >= 256u) sCgMemCache.clear();
            sCgMemCache[memKey] = diskData;
        }
        if (isWatchedDiagProcess() && gDiagLink.port != 0u && (dh == 1u || dh == 5u || dh == 15u || dh == 40u)) {
            char msg[64];
            snprintf(msg, sizeof(msg), "V2_CG r=%u dk=%llu mh=%llu ms=%llu(%llu)",
                     reqType,
                     static_cast<unsigned long long>(dh),
                     static_cast<unsigned long long>(gCgHitsMem.load(std::memory_order_relaxed)),
                     static_cast<unsigned long long>(gCgMissMs.load(std::memory_order_relaxed)),
                     static_cast<unsigned long long>(gCgMisses.load(std::memory_order_relaxed)));
            gDiagLink.streamText(msg, 0x7ffeu);
        }
        if (warnings) *warnings = nil;
        if (failure) *failure = nil;
        return diskData;
    }

    const auto t0 = std::chrono::steady_clock::now();
    static void *sService = nullptr;
    static void (*sBuild)(void *, void *, uint32_t, const void *, size_t, NmV2CodeGenReply) = nullptr;
    static dispatch_once_t sOnce;
    static std::mutex sLock;
    dispatch_once(&sOnce, ^{
        static const char kFw[] = "/System/Library/PrivateFrameworks/MTLCompiler.framework";
        std::string path = std::string(kFw) + "/MTLCompiler";
        void *lib = dlopen(path.c_str(), RTLD_NOW);
        if (!lib) {
            static const char kPfx[] = "/System/Library/PrivateFrameworks/MTLCompiler.framework/Versions/";
            for (uint32_t i = 0, n = _dyld_image_count(); i < n && !lib; ++i) {
                const char *iname = _dyld_get_image_name(i);
                const char *slash = iname ? strrchr(iname, '/') : nullptr;
                if (!iname || !strstr(iname, "/Metal.framework/") || !slash || strcmp(slash, "/Metal") != 0) continue;
                unsigned long sz = 0;
                const char *strs = reinterpret_cast<const char *>(
                    getsectiondata(reinterpret_cast<const struct mach_header_64 *>(_dyld_get_image_header(i)),
                                   "__TEXT", "__cstring", &sz));
                for (unsigned long at = 0; strs && at + sizeof(kPfx) < sz;) {
                    const char *t = strs + at;
                    const size_t tlen = strnlen(t, sz - at);
                    if (strncmp(t, kPfx, sizeof(kPfx) - 1) == 0 && tlen > sizeof(kPfx) &&
                        strcmp(t + tlen - 12, "/MTLCompiler") == 0) {
                        path.assign(t, tlen);
                        lib = dlopen(path.c_str(), RTLD_NOW);
                        break;
                    }
                    at += tlen + 1;
                }
            }
        }
        if (!lib && access((std::string(kFw) + "/Versions/Current/MTLCompiler").c_str(), R_OK) == 0) {
            path = std::string(kFw) + "/Versions/Current/MTLCompiler";
            lib = dlopen(path.c_str(), RTLD_NOW);
        }
        if (!lib) {
            unsigned long highest = 0;
            for (NSString *entry in [[NSFileManager defaultManager]
                     contentsOfDirectoryAtPath:[@(kFw) stringByAppendingString:@"/Versions"] error:nil]) {
                unsigned long v = strtoul(entry.UTF8String, nullptr, 10);
                if (v > highest && [entry isEqualToString:[NSString stringWithFormat:@"%lu", v]]) highest = v;
            }
            if (highest) {
                path = std::string(kFw) + "/Versions/" + std::to_string(highest) + "/MTLCompiler";
                lib = dlopen(path.c_str(), RTLD_NOW);
            }
        }
        auto createFn = lib ? reinterpret_cast<void *(*)(const char *)>(dlsym(lib, "MTLCodeGenServiceCreate")) : nullptr;
        sBuild = lib ? reinterpret_cast<void (*)(void *, void *, uint32_t, const void *, size_t, NmV2CodeGenReply)>(
                           dlsym(lib, "MTLCodeGenServiceBuildRequest"))
                     : nullptr;
        sService = (createFn && sBuild) ? createFn("native-mali-v2") : nullptr;
    });
    if (!sService || !sBuild) {
        if (failure) *failure = @"MTLCompiler.framework unavailable";
        return nil;
    }
    __block NSData *metallib = nil;
    __block NSString *warned = nil;
    __block NSString *message = nil;
    __block bool called = false;
    {
        std::lock_guard<std::mutex> lk(sLock);
        nmv2OnLargeStack(^{
            sBuild(sService, nullptr, reqType, request.data(), request.size(),
                   ^(int32_t status, const void *reply, size_t length, const char *why) {
                       called = true;
                       uint32_t hdr = 0u, warnLen = 0u;
                       if (status == 0 && reply && length >= 16u) {
                           memcpy(&hdr, static_cast<const uint8_t *>(reply) + 8, 4);
                           memcpy(&warnLen, static_cast<const uint8_t *>(reply) + 12, 4);
                       }
                       if (status != 0 || !reply || length < 16u || hdr < 16u ||
                           static_cast<size_t>(hdr) > length ||
                           static_cast<size_t>(warnLen) > length - static_cast<size_t>(hdr)) {
                           message = (why && *why) ? @(why)
                                                   : [NSString stringWithFormat:@"MTLCompiler failed (status %d)", status];
                           return;
                       }
                       if (warnLen > 0u) {
                           warned = [[NSString alloc] initWithBytes:static_cast<const uint8_t *>(reply) + hdr
                                                             length:warnLen
                                                           encoding:NSUTF8StringEncoding];
                       }
                       metallib = [NSData dataWithBytes:static_cast<const uint8_t *>(reply) + hdr + warnLen
                                                 length:length - hdr - warnLen];
                   });
        });
    }
    const uint64_t elapsedMs = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count());
    if (!called) message = @"MTLCompiler did not answer";
    if (!message && metallib && metallib.length >= 4u) {
        const uint64_t mc = gCgMisses.fetch_add(1u, std::memory_order_relaxed) + 1u;
        const uint64_t totMs = gCgMissMs.fetch_add(elapsedMs, std::memory_order_relaxed) + elapsedMs;
        if (!cacheDir.empty()) {
            nmv2CodeGenDiskStore(cacheDir, worldReadable, keyHex, reqType, metallib);
        }
        {
            std::lock_guard<std::mutex> lk(sCgCacheMu);
            if (sCgMemCache.size() >= 256u) sCgMemCache.clear();
            sCgMemCache[memKey] = metallib;
        }
        if (isWatchedDiagProcess() && gDiagLink.port != 0u && (mc == 1u || mc == 5u || mc == 15u || mc == 40u)) {
            char msg[64];
            snprintf(msg, sizeof(msg), "V2_CG r=%u miss=%llu dt=%llu tot=%llu dk=%llu",
                     reqType,
                     static_cast<unsigned long long>(mc),
                     static_cast<unsigned long long>(elapsedMs),
                     static_cast<unsigned long long>(totMs),
                     static_cast<unsigned long long>(gCgHitsDisk.load(std::memory_order_relaxed)));
            gDiagLink.streamText(msg, 0x7ffeu);
        }
    }
    if (warnings) *warnings = warned;
    if (failure) *failure = message;
    return message ? nil : metallib;
}

/* ---------------- Apple OpenGLES GLESIR -> AIR In-Process CodeGen (24A446 G1) ---------------- */
/* Loads libLLVM.dylib (GPUCompiler 32023/32024) + OpenGLES.framework/libGLVMPlugin.dylib from
 * the stock iPadOS 27 dyld shared cache via RTLD_NOW|RTLD_LOCAL (zero LC_LOAD_DYLIB pollution)
 * and translates AppleMetalGLRenderer's length-prefixed GLESIR blobs into raw Apple AIR bitcode. */
struct NmV2GlesIrAPI {
    void *(*llvmCtxCreate)(void) = nullptr;
    void *(*llvmWriteBC)(void *mod) = nullptr;
    const char *(*llvmBufStart)(void *mb) = nullptr;
    size_t (*llvmBufSize)(void *mb) = nullptr;
    void (*llvmDispMB)(void *mb) = nullptr;
    void (*llvmDispMod)(void *mod) = nullptr;
    void (*llvmDispCtx)(void *ctx) = nullptr;
    void *(*glesGen)(void *ctx, const void *glir, size_t glirLen) = nullptr;
    bool ready = false;
};

struct NmV2GlesIrCacheEntry {
    std::shared_ptr<NmMaliLibrary> lib;
    std::string entry_name;
};

static const NmV2GlesIrAPI &nmv2GlesIrApi() {
    static NmV2GlesIrAPI sApi{};
    static dispatch_once_t sOnce;
    dispatch_once(&sOnce, ^{
        std::string matchedVer;
        for (const char *ver : {"32023", "32024"}) {
            const std::string llvmPath =
                std::string("/System/Library/PrivateFrameworks/GPUCompiler.framework/Versions/") +
                ver + "/Libraries/libLLVM.dylib";
            void *hLlvm = dlopen(llvmPath.c_str(), RTLD_NOW | RTLD_LOCAL);
            if (!hLlvm) continue;
            auto ctxC = reinterpret_cast<void *(*)(void)>(dlsym(hLlvm, "LLVMContextCreate"));
            auto wBC = reinterpret_cast<void *(*)(void *)>(dlsym(hLlvm, "LLVMWriteBitcodeToMemoryBuffer"));
            auto bStart = reinterpret_cast<const char *(*)(void *)>(dlsym(hLlvm, "LLVMGetBufferStart"));
            auto bSize = reinterpret_cast<size_t (*)(void *)>(dlsym(hLlvm, "LLVMGetBufferSize"));
            auto dMB = reinterpret_cast<void (*)(void *)>(dlsym(hLlvm, "LLVMDisposeMemoryBuffer"));
            auto dMod = reinterpret_cast<void (*)(void *)>(dlsym(hLlvm, "LLVMDisposeModule"));
            auto dCtx = reinterpret_cast<void (*)(void *)>(dlsym(hLlvm, "LLVMContextDispose"));
            if (!ctxC || !wBC || !bStart || !bSize || !dMB || !dMod || !dCtx) continue;
            matchedVer = ver;
            sApi.llvmCtxCreate = ctxC;
            sApi.llvmWriteBC = wBC;
            sApi.llvmBufStart = bStart;
            sApi.llvmBufSize = bSize;
            sApi.llvmDispMB = dMB;
            sApi.llvmDispMod = dMod;
            sApi.llvmDispCtx = dCtx;
            break;
        }
        if (matchedVer.empty()) return;
        const std::string glesCandidates[2] = {
            "/System/Library/Frameworks/OpenGLES.framework/libGLVMPlugin.dylib",
            "/System/Library/Frameworks/OpenGLES.framework/libGLVMPlugin" + matchedVer + ".dylib",
        };
        for (const std::string &glesPath : glesCandidates) {
            void *hGles = dlopen(glesPath.c_str(), RTLD_NOW | RTLD_LOCAL);
            if (!hGles) continue;
            auto initFn = reinterpret_cast<void (*)(void)>(dlsym(hGles, "oglCodeGenServiceInitialize"));
            auto genFn = reinterpret_cast<void *(*)(void *, const void *, size_t)>(
                dlsym(hGles, "oglCodeGenServiceGenerateIR"));
            if (!initFn || !genFn) continue;
            initFn();
            sApi.glesGen = genFn;
            sApi.ready = true;
            break;
        }
    });
    return sApi;
}

static void emitGlesIrErr(const char *msg) {
    if (gDiagLink.port == 0u || !msg) return;
    static std::atomic<uint32_t> sGlesErr{0u};
    if (sGlesErr.fetch_add(1u) < 6u) {
        char buf[64];
        snprintf(buf, sizeof(buf), "V2_ERR glesir %.48s", msg);
        gDiagLink.streamText(buf, 0x7ffeu);
    }
}

static NSString *nmv2QuoteCompileArg(NSString *text) {
    if (!text) return @"";
    if ([text rangeOfCharacterFromSet:[NSCharacterSet characterSetWithCharactersInString:@" \t\"\\'"]].location == NSNotFound) {
        return text;
    }
    NSString *escaped = [[text stringByReplacingOccurrencesOfString:@"\\" withString:@"\\\\"]
        stringByReplacingOccurrencesOfString:@"\"" withString:@"\\\""];
    return [NSString stringWithFormat:@"\"%@\"", escaped];
}

static NSString *nmv2CompileArguments(MTLCompileOptions *options, NSString *source) {
    NSMutableArray<NSString *> *args = [NSMutableArray arrayWithObjects:@"--driver-mode=metal", @"-x", @"metal", nil];
    const NSUInteger ver = (options && options.languageVersion)
                               ? static_cast<NSUInteger>(options.languageVersion)
                               : static_cast<NSUInteger>(0x30001u /* MTLLanguageVersion3_1 */);
    const unsigned maj = static_cast<unsigned>(ver >> 16), minv = static_cast<unsigned>(ver & 0xffffu);
    [args addObject:[NSString stringWithFormat:(maj >= 3u) ? @"-std=metal%u.%u" : @"-std=ios-metal%u.%u", maj, minv]];

    /* Match V1 NativeBridgeMetalFrontend.mm: iOS 18 / iPadOS 27 mathMode & mathFloatingPointFunctions SPI */
    const SEL modeSel = sel_registerName("mathMode");
    const SEL funcsSel = sel_registerName("mathFloatingPointFunctions");
    NSString *modeName = nil, *funcsName = nil;
    if (options && [options respondsToSelector:modeSel] && [options respondsToSelector:funcsSel]) {
        switch (((NSInteger (*)(id, SEL))objc_msgSend)(options, modeSel)) {
        case 0 /* MTLMathModeSafe */:    modeName = @"safe"; break;
        case 1 /* MTLMathModeRelaxed */: modeName = @"relaxed"; break;
        case 2 /* MTLMathModeFast */:    modeName = @"fast"; break;
        default: break;
        }
        switch (((NSInteger (*)(id, SEL))objc_msgSend)(options, funcsSel)) {
        case 0 /* MTLMathFloatingPointFunctionsFast */:    funcsName = @"fast"; break;
        case 1 /* MTLMathFloatingPointFunctionsPrecise */: funcsName = @"precise"; break;
        default: break;
        }
    }
    if (modeName && funcsName) {
        [args addObject:[@"-fmetal-math-mode=" stringByAppendingString:modeName]];
        [args addObject:[@"-fmetal-math-fp32-functions=" stringByAppendingString:funcsName]];
    } else {
        const BOOL fast = options ? ((BOOL (*)(id, SEL))objc_msgSend)(options, sel_registerName("fastMathEnabled")) : YES;
        [args addObject:fast ? @"-ffast-math" : @"-fno-fast-math"];
    }

    if (options && options.preserveInvariance) [args addObject:@"-fpreserve-invariance"];
    if (options && [options respondsToSelector:@selector(optimizationLevel)] &&
        options.optimizationLevel == MTLLibraryOptimizationLevelSize) {
        [args addObject:@"-Os"];
    }
    if (options && options.preprocessorMacros.count > 0u) {
        for (NSString *k in options.preprocessorMacros) {
            id v = options.preprocessorMacros[k];
            [args addObject:nmv2QuoteCompileArg([NSString stringWithFormat:@"-D%@=%@", k, v])];
        }
    }

    /* Forward CoreImage / private SPI additionalCompilerArguments (e.g. -fcikernel / -I...) */
    bool hasCiKernelFlag = false;
    const SEL addArgsSel = sel_registerName("additionalCompilerArguments");
    if (options && [options respondsToSelector:addArgsSel]) {
        id extra = ((id (*)(id, SEL))objc_msgSend)(options, addArgsSel);
        if ([extra isKindOfClass:[NSString class]]) {
            NSString *es = [(NSString *)extra stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
            if (es.length > 0u) {
                [args addObject:es];
                if ([es containsString:@"-fcikernel"]) hasCiKernelFlag = true;
            }
        } else if ([extra isKindOfClass:[NSArray class]]) {
            for (id item in (NSArray *)extra) {
                if ([item isKindOfClass:[NSString class]] && [(NSString *)item length] > 0u) {
                    [args addObject:(NSString *)item];
                    if ([(NSString *)item containsString:@"-fcikernel"]) hasCiKernelFlag = true;
                }
            }
        }
    }
    if (!hasCiKernelFlag && source && [source containsString:@"CIKernelMetalLib.h"]) {
        [args addObject:@"-fcikernel"];
    }

    NSString *tmp = NSTemporaryDirectory();
    if (tmp.length > 0u) {
        [args addObject:nmv2QuoteCompileArg([@"-fmodules-cache-path=" stringByAppendingString:
            [tmp stringByAppendingPathComponent:@"nmv2-msl"]])];
    }
    return [args componentsJoinedByString:@" "];
}

/* Wave 2.5 V3.3 (T58): Extract raw MTLB, Fat (0xcafebabe, AIR or embedded Mach-O), or 64-bit Mach-O (0xcffaedfe) MTLB slice. */
static void nmv2ExtractAirSlice(const void *inBytes, size_t inLen, const void **outBytes, size_t *outLen) {
    *outBytes = inBytes;
    *outLen = inLen;
    size_t sliceOff = 0u, sliceSize = 0u;
    if (nm::mali::rt::nm_mali_extract_embedded_mtlb_slice(inBytes, inLen, &sliceOff, &sliceSize)) {
        *outBytes = static_cast<const uint8_t *>(inBytes) + sliceOff;
        *outLen = sliceSize;
    }
}

/* Wave 2.5 V3.3 (G20R3 #907): Accept schemeless absolute-path NSURLs (Espresso/Vision/CoreML). */
static NSURL *nmv2NormalizeMetalFileURL(NSURL *url) {
    if (!url) return nil;
    if (url.isFileURL) return url;
    NSString *scheme = url.scheme;
    NSString *host = url.host;
    NSString *path = url.path;
    if (nm::mali::rt::nm_mali_accept_schemeless_file_url(
            false,
            scheme ? scheme.UTF8String : nullptr,
            host ? host.UTF8String : nullptr,
            path ? path.UTF8String : nullptr)) {
        return [NSURL fileURLWithPath:path];
    }
    return nil;
}

struct NmV2MtlbFastEntry {
    int ftype = -1;
    uint64_t bc_off = 0u;
    uint64_t bc_len = 0u;
    bool has_bc = false;
    uint64_t rflt_off = 0u;
    bool has_rflt = false;
};

struct NmV2MtlbFastIndex {
    bool valid = false;
    uint8_t file_type = 0u;
    uint64_t bitcode_at = 0u;
    uint64_t bitcode_size = 0u;
    uint64_t rlst_at = 0u;
    uint64_t rlst_size = 0u;
    bool has_rlst = false;
    std::vector<std::string> public_names;
    std::vector<std::string> extern_names;
    std::unordered_map<std::string, NmV2MtlbFastEntry> entries;
};

static std::shared_ptr<const NmV2MtlbFastIndex> nmv2BuildMtlbFastIndex(const uint8_t *file, size_t length) {
    auto idx = std::make_shared<NmV2MtlbFastIndex>();
    if (!file || length < 88u || memcmp(file, "MTLB", 4) != 0) return idx;
    idx->file_type = file[10];
    uint64_t listAt = 0u, listSz = 0u, bitcodeAt = 0u, bitcodeSize = 0u;
    memcpy(&listAt, file + 24, 8);
    memcpy(&listSz, file + 32, 8);
    memcpy(&bitcodeAt, file + 72, 8);
    memcpy(&bitcodeSize, file + 80, 8);
    if (listAt > length - 4u || listSz > length - listAt) return idx;
    if (bitcodeAt <= length && bitcodeSize <= length - bitcodeAt) {
        idx->bitcode_at = bitcodeAt;
        idx->bitcode_size = bitcodeSize;
    }

    size_t ext = static_cast<size_t>(listAt + listSz);
    if (ext + 4u <= length && memcmp(file + ext, "ENDT", 4) == 0) ext += 4u;
    while (ext + 4u <= length && memcmp(file + ext, "ENDT", 4) != 0) {
        if (ext + 6u > length) break;
        uint16_t n = 0u;
        memcpy(&n, file + ext + 4, 2);
        if (n > length - (ext + 6u)) break;
        if (memcmp(file + ext, "RLST", 4) == 0 && n >= 16u) {
            uint64_t rAt = 0u, rSz = 0u;
            memcpy(&rAt, file + ext + 6, 8);
            memcpy(&rSz, file + ext + 14, 8);
            if (rAt <= length && rSz <= length - rAt) {
                idx->rlst_at = rAt;
                idx->rlst_size = rSz;
                idx->has_rlst = true;
            }
            break;
        }
        ext += 6u + n;
    }

    uint32_t count = 0u;
    memcpy(&count, file + listAt, 4);
    idx->entries.reserve(std::min<size_t>(count, 4096u));
    size_t at = static_cast<size_t>(listAt + 4u);
    for (uint32_t i = 0u; i < count; ++i) {
        if (at > length - 4u) return idx;
        uint32_t sz = 0u;
        memcpy(&sz, file + at, 4);
        if (sz < 8u || sz > length - at) return idx;
        const size_t end = at + sz;
        std::string ename;
        NmV2MtlbFastEntry ent{};
        bool sized = false, placed = false;
        for (size_t t = at + 4u; t + 4u <= end && memcmp(file + t, "ENDT", 4) != 0;) {
            if (t + 6u > end) return idx;
            uint16_t n = 0u;
            memcpy(&n, file + t + 4, 2);
            const uint8_t *v = file + t + 6;
            if (n > end - (t + 6u)) return idx;
            if (memcmp(file + t, "NAME", 4) == 0) {
                ename.assign(reinterpret_cast<const char *>(v), strnlen(reinterpret_cast<const char *>(v), n));
            } else if (memcmp(file + t, "TYPE", 4) == 0 && n >= 1u) {
                ent.ftype = v[0];
            } else if (memcmp(file + t, "MDSZ", 4) == 0 && n >= 8u) {
                memcpy(&ent.bc_len, v, 8);
                sized = true;
            } else if (memcmp(file + t, "OFFT", 4) == 0 && n >= 24u) {
                memcpy(&ent.bc_off, v + 16, 8);
                placed = true;
            } else if (memcmp(file + t, "RFLT", 4) == 0 && n >= 8u) {
                memcpy(&ent.rflt_off, v, 8);
                ent.has_rflt = true;
            }
            t += 6u + n;
        }
        if (sized && placed && ent.bc_off <= idx->bitcode_size && ent.bc_len <= idx->bitcode_size - ent.bc_off) {
            ent.has_bc = true;
        }
        if (!ename.empty()) {
            if (ent.ftype == 5) idx->extern_names.push_back(ename);
            else idx->public_names.push_back(ename);
            idx->entries.emplace(std::move(ename), ent);
        }
        at = end;
    }
    idx->valid = true;
    return idx;
}

static std::shared_ptr<const NmV2MtlbFastIndex> nmv2GetMtlbFastIndex(const NmMaliLibrary *lib) {
    if (!lib || lib->raw_air_bytes.size() < 88u || memcmp(lib->raw_air_bytes.data(), "MTLB", 4) != 0) {
        return nullptr;
    }
    std::string key;
    if (lib->has_raw_air_sha256) {
        key.assign(reinterpret_cast<const char *>(lib->raw_air_sha256), 32u);
    } else {
        uint8_t sha[32] = {};
        nm_sha256(lib->raw_air_bytes.data(), lib->raw_air_bytes.size(), sha);
        key.assign(reinterpret_cast<const char *>(sha), 32u);
    }
    static std::mutex sIdxMu;
    static std::unordered_map<std::string, std::shared_ptr<const NmV2MtlbFastIndex>> sIdxCache;
    {
        std::lock_guard<std::mutex> lk(sIdxMu);
        auto it = sIdxCache.find(key);
        if (it != sIdxCache.end()) return it->second;
    }
    auto built = nmv2BuildMtlbFastIndex(lib->raw_air_bytes.data(), lib->raw_air_bytes.size());
    {
        std::lock_guard<std::mutex> lk(sIdxMu);
        if (sIdxCache.size() >= 64u) sIdxCache.clear();
        sIdxCache[key] = built;
    }
    return built;
}

static NSData *nmv2ExtractMtlbFunctionBitcode(const NmV2MtlbFastIndex *idx,
                                              const uint8_t *file,
                                              size_t length,
                                              const char *wanted) {
    if (!idx || !idx->valid || !file || !wanted) return nil;
    auto it = idx->entries.find(wanted);
    if (it == idx->entries.end() || !it->second.has_bc) return nil;
    const uint64_t off = idx->bitcode_at + it->second.bc_off;
    const uint64_t len = it->second.bc_len;
    if (off > length || len > length - off) return nil;
    return [NSData dataWithBytes:file + off length:static_cast<NSUInteger>(len)];
}

static bool nmv2IsCiStitchableKernel(const NmV2MtlbFastIndex *idx, const char *wanted) {
    if (!idx || !idx->valid || !wanted || idx->file_type != 1u) return false;
    auto it = idx->entries.find(wanted);
    return it != idx->entries.end() && it->second.ftype == 5;
}

void reportMissingSelector(const char *clsName, SEL sel) {
    if (!sel) return;
    const char *selName = sel_getName(sel);
    if (!selName) return;
    std::string key = std::string(clsName ? clsName : "?") + "." + selName;
    bool first = false;
    {
        std::lock_guard<std::mutex> lk(gMissingMu);
        if (gReportedMissing.size() < 64u && gReportedMissing.insert(key).second) {
            first = true;
        }
    }
    if (first) {
        os_log_error(OS_LOG_DEFAULT, "[NativeMaliMetalV2] MISSING selector %{public}s in %{public}s",
                     key.c_str(), getprogname() ?: "?");
        static std::atomic<uint32_t> sStreamed{0u};
        if (sStreamed.fetch_add(1u) < 8u && gDiagLink.port != 0u) {
            char msg[64];
            snprintf(msg, sizeof(msg), "V2_MISS %.52s", key.c_str());
            gDiagLink.streamText(msg, 0x7ffeu);
        }
    }
}

/* ---------------- iPadOS 27.0.1 (24A446) QuartzCore BGRA8888 Patch ---------------- */

bool readTaskMem(uintptr_t addr, void *out, size_t sz) {
    vm_size_t got = 0;
    return vm_read_overwrite(mach_task_self(), addr, sz, reinterpret_cast<vm_address_t>(out), &got) == KERN_SUCCESS &&
           got == sz;
}

bool writeTaskMem(uintptr_t addr, const void *data, size_t sz) {
    return vm_write(mach_task_self(), addr, reinterpret_cast<vm_offset_t>(data),
                    static_cast<mach_msg_type_number_t>(sz)) == KERN_SUCCESS;
}

unsigned patchFramebufferBranch24A446(uintptr_t site) {
    uint32_t word = 0;
    if (!readTaskMem(site, &word, sizeof(word))) return 0x6E40u;
    if (word == 0xd503201fu) return 0x6E42u;
    if (word != 0x37000608u) return 0x6E41u;
    const vm_address_t page = site & ~static_cast<uintptr_t>(vm_page_size - 1u);
    if (vm_protect(mach_task_self(), page, vm_page_size, FALSE,
                   VM_PROT_READ | VM_PROT_WRITE | VM_PROT_COPY) != KERN_SUCCESS) {
        return 0x6E51u;
    }
    const uint32_t nop = 0xd503201fu;
    const bool wrote = vm_write(mach_task_self(), site, reinterpret_cast<vm_offset_t>(&nop), sizeof(nop)) == KERN_SUCCESS;
    const bool restored = vm_protect(mach_task_self(), page, vm_page_size, FALSE,
                                     VM_PROT_READ | VM_PROT_EXECUTE) == KERN_SUCCESS;
    sys_icache_invalidate(reinterpret_cast<void *>(site), sizeof(nop));
    if (!wrote) return 0x6E52u;
    if (!restored) return 0x6E53u;
    return 0x6E42u;
}

/* ---------------- Error & Enum Translators ---------------- */

NSError *nmv2Error(const std::string &msg, NSInteger code = 1, NSErrorDomain domain = @"org.unixnu.NativeMaliMetalV2") {
    NSString *ns = [NSString stringWithUTF8String:msg.empty() ? "NativeMaliMetalV2 error" : msg.c_str()];
    return [NSError errorWithDomain:domain
                               code:code
                           userInfo:@{NSLocalizedDescriptionKey: ns ?: @"error"}];
}

bool methodABI(id object, SEL selector, const char *encoding) {
    if (!object || !selector || !encoding) return false;
    Method m = class_getInstanceMethod(object_getClass(object), selector);
    return m && method_getTypeEncoding(m) && strcmp(method_getTypeEncoding(m), encoding) == 0;
}

uint32_t mtlDataTypeToAirFcType(NSUInteger dt, uint32_t &outBytes) {
    /* MTLDataType -> AIR function constant scalar/vector byte size & NmAirFcType encoding */
    outBytes = 0u;
    switch (dt) {
    case 53: outBytes = 1u; return 1u;  /* Bool */
    case 45: outBytes = 1u; return 2u;  /* Char */
    case 49: outBytes = 1u; return 3u;  /* UChar */
    case 37: outBytes = 2u; return 4u;  /* Short */
    case 41: outBytes = 2u; return 5u;  /* UShort */
    case 29: outBytes = 4u; return 6u;  /* Int */
    case 33: outBytes = 4u; return 7u;  /* UInt */
    case 16: outBytes = 2u; return 8u;  /* Half */
    case 3:  outBytes = 4u; return 9u;  /* Float */
    case 4:  outBytes = 8u; return 10u; /* Float2 */
    case 5:  outBytes = 12u; return 11u; /* Float3 */
    case 6:  outBytes = 16u; return 12u; /* Float4 */
    case 17: outBytes = 4u; return 13u; /* Half2 */
    case 18: outBytes = 6u; return 14u; /* Half3 */
    case 19: outBytes = 8u; return 15u; /* Half4 */
    case 30: outBytes = 8u; return 16u; /* Int2 */
    case 31: outBytes = 12u; return 17u; /* Int3 */
    case 32: outBytes = 16u; return 18u; /* Int4 */
    case 34: outBytes = 8u; return 19u; /* UInt2 */
    case 35: outBytes = 12u; return 20u; /* UInt3 */
    case 36: outBytes = 16u; return 21u; /* UInt4 */
    case 38: outBytes = 4u; return 22u; /* Short2 */
    case 39: outBytes = 6u; return 23u; /* Short3 */
    case 40: outBytes = 8u; return 24u; /* Short4 */
    case 42: outBytes = 4u; return 25u; /* UShort2 */
    case 43: outBytes = 6u; return 26u; /* UShort3 */
    case 44: outBytes = 8u; return 27u; /* UShort4 */
    case 46: outBytes = 2u; return 28u; /* Char2 */
    case 47: outBytes = 3u; return 29u; /* Char3 */
    case 48: outBytes = 4u; return 30u; /* Char4 */
    case 50: outBytes = 2u; return 31u; /* UChar2 */
    case 51: outBytes = 3u; return 32u; /* UChar3 */
    case 52: outBytes = 4u; return 33u; /* UChar4 */
    case 54: outBytes = 2u; return 34u; /* Bool2 */
    case 55: outBytes = 3u; return 35u; /* Bool3 */
    case 56: outBytes = 4u; return 36u; /* Bool4 */
    default: return 0u;
    }
}

uint32_t mtlPixelFormatToCsf(MTLPixelFormat fmt) {
    switch (static_cast<NSUInteger>(fmt)) {
    case MTLPixelFormatA8Unorm:               return NM_MALI_CSF_FMT_A8_UNORM;
    case MTLPixelFormatR8Unorm:               return NM_MALI_CSF_FMT_R8_UNORM;
    case 11u /* MTLPixelFormatR8Unorm_sRGB */: return NM_MALI_CSF_FMT_R8_SRGB;
    case MTLPixelFormatR8Snorm:               return NM_MALI_CSF_FMT_R8_SNORM;
    case MTLPixelFormatR8Uint:                return NM_MALI_CSF_FMT_R8_UINT;
    case MTLPixelFormatR8Sint:                return NM_MALI_CSF_FMT_R8_SINT;
    case MTLPixelFormatR16Unorm:              return NM_MALI_CSF_FMT_R16_UNORM;
    case MTLPixelFormatR16Snorm:              return NM_MALI_CSF_FMT_R16_SNORM;
    case MTLPixelFormatR16Float:              return NM_MALI_CSF_FMT_R16_FLOAT;
    case MTLPixelFormatR16Uint:               return NM_MALI_CSF_FMT_R16_UINT;
    case MTLPixelFormatR16Sint:               return NM_MALI_CSF_FMT_R16_SINT;
    case MTLPixelFormatRG8Unorm:              return NM_MALI_CSF_FMT_RG8_UNORM;
    case 31u /* MTLPixelFormatRG8Unorm_sRGB */: return NM_MALI_CSF_FMT_RG8_SRGB;
    case MTLPixelFormatRG8Snorm:              return NM_MALI_CSF_FMT_RG8_SNORM;
    case MTLPixelFormatRG8Uint:               return NM_MALI_CSF_FMT_RG8_UINT;
    case MTLPixelFormatRG8Sint:               return NM_MALI_CSF_FMT_RG8_SINT;
    case MTLPixelFormatB5G6R5Unorm:           return NM_MALI_CSF_FMT_B5G6R5_UNORM;
    case 41u /* MTLPixelFormatA1BGR5Unorm */: return NM_MALI_CSF_FMT_A1BGR5_UNORM;
    case 42u /* MTLPixelFormatABGR4Unorm */:  return NM_MALI_CSF_FMT_ABGR4_UNORM;
    case 43u /* MTLPixelFormatBGR5A1Unorm */: return NM_MALI_CSF_FMT_BGR5A1_UNORM;
    case MTLPixelFormatR32Uint:               return NM_MALI_CSF_FMT_R32_UINT;
    case MTLPixelFormatR32Sint:               return NM_MALI_CSF_FMT_R32_SINT;
    case MTLPixelFormatR32Float:              return NM_MALI_CSF_FMT_R32_FLOAT;
    case MTLPixelFormatRG16Unorm:             return NM_MALI_CSF_FMT_RG16_UNORM;
    case MTLPixelFormatRG16Snorm:             return NM_MALI_CSF_FMT_RG16_SNORM;
    case MTLPixelFormatRG16Uint:              return NM_MALI_CSF_FMT_RG16_UINT;
    case MTLPixelFormatRG16Sint:              return NM_MALI_CSF_FMT_RG16_SINT;
    case MTLPixelFormatRG16Float:             return NM_MALI_CSF_FMT_RG16_FLOAT;
    case MTLPixelFormatRGBA8Unorm:            return NM_MALI_CSF_FMT_RGBA8_UNORM;
    case MTLPixelFormatRGBA8Unorm_sRGB:       return NM_MALI_CSF_FMT_RGBA8_SRGB;
    case MTLPixelFormatRGBA8Snorm:            return NM_MALI_CSF_FMT_RGBA8_SNORM;
    case MTLPixelFormatRGBA8Uint:             return NM_MALI_CSF_FMT_RGBA8_UINT;
    case MTLPixelFormatRGBA8Sint:             return NM_MALI_CSF_FMT_RGBA8_SINT;
    case MTLPixelFormatBGRA8Unorm:            return NM_MALI_CSF_FMT_BGRA8_UNORM;
    case MTLPixelFormatBGRA8Unorm_sRGB:       return NM_MALI_CSF_FMT_BGRA8_SRGB;
    case MTLPixelFormatRGB10A2Unorm:          return NM_MALI_CSF_FMT_RGB10A2_UNORM;
    case 91u /* MTLPixelFormatRGB10A2Uint */: return NM_MALI_CSF_FMT_RGB10A2_UINT;
    case MTLPixelFormatBGR10A2Unorm:          return NM_MALI_CSF_FMT_BGR10A2_UNORM;
    case MTLPixelFormatRG11B10Float:          return NM_MALI_CSF_FMT_RG11B10_FLOAT;
    case MTLPixelFormatRGB9E5Float:           return NM_MALI_CSF_FMT_RGB9E5_FLOAT;
    case MTLPixelFormatRG32Uint:              return NM_MALI_CSF_FMT_RG32_UINT;
    case MTLPixelFormatRG32Sint:              return NM_MALI_CSF_FMT_RG32_SINT;
    case MTLPixelFormatRG32Float:             return NM_MALI_CSF_FMT_RG32_FLOAT;
    case MTLPixelFormatRGBA16Unorm:           return NM_MALI_CSF_FMT_RGBA16_UNORM;
    case MTLPixelFormatRGBA16Snorm:           return NM_MALI_CSF_FMT_RGBA16_SNORM;
    case MTLPixelFormatRGBA16Uint:            return NM_MALI_CSF_FMT_RGBA16_UINT;
    case MTLPixelFormatRGBA16Sint:            return NM_MALI_CSF_FMT_RGBA16_SINT;
    case MTLPixelFormatRGBA16Float:           return NM_MALI_CSF_FMT_RGBA16_FLOAT;
    case MTLPixelFormatRGBA32Uint:            return NM_MALI_CSF_FMT_RGBA32_UINT;
    case MTLPixelFormatRGBA32Sint:            return NM_MALI_CSF_FMT_RGBA32_SINT;
    case MTLPixelFormatRGBA32Float:           return NM_MALI_CSF_FMT_RGBA32_FLOAT;
    case MTLPixelFormatBC1_RGBA:              return NM_MALI_CSF_FMT_BC1_RGBA;
    case MTLPixelFormatBC1_RGBA_sRGB:         return NM_MALI_CSF_FMT_BC1_RGBA_SRGB;
    case MTLPixelFormatBC2_RGBA:              return NM_MALI_CSF_FMT_BC2_RGBA;
    case MTLPixelFormatBC2_RGBA_sRGB:         return NM_MALI_CSF_FMT_BC2_RGBA_SRGB;
    case MTLPixelFormatBC3_RGBA:              return NM_MALI_CSF_FMT_BC3_RGBA;
    case MTLPixelFormatBC3_RGBA_sRGB:         return NM_MALI_CSF_FMT_BC3_RGBA_SRGB;
    case MTLPixelFormatBC4_RUnorm:            return NM_MALI_CSF_FMT_BC4_R_UNORM;
    case MTLPixelFormatBC4_RSnorm:            return NM_MALI_CSF_FMT_BC4_R_SNORM;
    case MTLPixelFormatBC5_RGUnorm:           return NM_MALI_CSF_FMT_BC5_RG_UNORM;
    case MTLPixelFormatBC5_RGSnorm:           return NM_MALI_CSF_FMT_BC5_RG_SNORM;
    case MTLPixelFormatBC6H_RGBFloat:         return NM_MALI_CSF_FMT_BC6H_RGB_FLOAT;
    case MTLPixelFormatBC6H_RGBUfloat:        return NM_MALI_CSF_FMT_BC6H_RGB_UFLOAT;
    case MTLPixelFormatBC7_RGBAUnorm:         return NM_MALI_CSF_FMT_BC7_RGBA;
    case MTLPixelFormatBC7_RGBAUnorm_sRGB:    return NM_MALI_CSF_FMT_BC7_RGBA_SRGB;
    case MTLPixelFormatEAC_R11Unorm:          return NM_MALI_CSF_FMT_EAC_R11_UNORM;
    case MTLPixelFormatEAC_R11Snorm:          return NM_MALI_CSF_FMT_EAC_R11_SNORM;
    case MTLPixelFormatEAC_RG11Unorm:         return NM_MALI_CSF_FMT_EAC_RG11_UNORM;
    case MTLPixelFormatEAC_RG11Snorm:         return NM_MALI_CSF_FMT_EAC_RG11_SNORM;
    case MTLPixelFormatEAC_RGBA8:             return NM_MALI_CSF_FMT_EAC_RGBA8;
    case MTLPixelFormatEAC_RGBA8_sRGB:        return NM_MALI_CSF_FMT_EAC_RGBA8_SRGB;
    case MTLPixelFormatETC2_RGB8:             return NM_MALI_CSF_FMT_ETC2_RGB8;
    case MTLPixelFormatETC2_RGB8_sRGB:        return NM_MALI_CSF_FMT_ETC2_RGB8_SRGB;
    case MTLPixelFormatETC2_RGB8A1:           return NM_MALI_CSF_FMT_ETC2_RGB8A1;
    case MTLPixelFormatETC2_RGB8A1_sRGB:      return NM_MALI_CSF_FMT_ETC2_RGB8A1_SRGB;
    case MTLPixelFormatASTC_4x4_sRGB:         return NM_MALI_CSF_FMT_ASTC_4X4_SRGB;
    case MTLPixelFormatASTC_5x4_sRGB:         return NM_MALI_CSF_FMT_ASTC_5X4_SRGB;
    case MTLPixelFormatASTC_5x5_sRGB:         return NM_MALI_CSF_FMT_ASTC_5X5_SRGB;
    case MTLPixelFormatASTC_6x5_sRGB:         return NM_MALI_CSF_FMT_ASTC_6X5_SRGB;
    case MTLPixelFormatASTC_6x6_sRGB:         return NM_MALI_CSF_FMT_ASTC_6X6_SRGB;
    case MTLPixelFormatASTC_8x5_sRGB:         return NM_MALI_CSF_FMT_ASTC_8X5_SRGB;
    case MTLPixelFormatASTC_8x6_sRGB:         return NM_MALI_CSF_FMT_ASTC_8X6_SRGB;
    case MTLPixelFormatASTC_8x8_sRGB:         return NM_MALI_CSF_FMT_ASTC_8X8_SRGB;
    case MTLPixelFormatASTC_10x5_sRGB:        return NM_MALI_CSF_FMT_ASTC_10X5_SRGB;
    case MTLPixelFormatASTC_10x6_sRGB:        return NM_MALI_CSF_FMT_ASTC_10X6_SRGB;
    case MTLPixelFormatASTC_10x8_sRGB:        return NM_MALI_CSF_FMT_ASTC_10X8_SRGB;
    case MTLPixelFormatASTC_10x10_sRGB:       return NM_MALI_CSF_FMT_ASTC_10X10_SRGB;
    case MTLPixelFormatASTC_12x10_sRGB:       return NM_MALI_CSF_FMT_ASTC_12X10_SRGB;
    case MTLPixelFormatASTC_12x12_sRGB:       return NM_MALI_CSF_FMT_ASTC_12X12_SRGB;
    case MTLPixelFormatASTC_4x4_LDR:          return NM_MALI_CSF_FMT_ASTC_4X4_LDR;
    case MTLPixelFormatASTC_5x4_LDR:          return NM_MALI_CSF_FMT_ASTC_5X4_LDR;
    case MTLPixelFormatASTC_5x5_LDR:          return NM_MALI_CSF_FMT_ASTC_5X5_LDR;
    case MTLPixelFormatASTC_6x5_LDR:          return NM_MALI_CSF_FMT_ASTC_6X5_LDR;
    case MTLPixelFormatASTC_6x6_LDR:          return NM_MALI_CSF_FMT_ASTC_6X6_LDR;
    case MTLPixelFormatASTC_8x5_LDR:          return NM_MALI_CSF_FMT_ASTC_8X5_LDR;
    case MTLPixelFormatASTC_8x6_LDR:          return NM_MALI_CSF_FMT_ASTC_8X6_LDR;
    case MTLPixelFormatASTC_8x8_LDR:          return NM_MALI_CSF_FMT_ASTC_8X8_LDR;
    case MTLPixelFormatASTC_10x5_LDR:         return NM_MALI_CSF_FMT_ASTC_10X5_LDR;
    case MTLPixelFormatASTC_10x6_LDR:         return NM_MALI_CSF_FMT_ASTC_10X6_LDR;
    case MTLPixelFormatASTC_10x8_LDR:         return NM_MALI_CSF_FMT_ASTC_10X8_LDR;
    case MTLPixelFormatASTC_10x10_LDR:        return NM_MALI_CSF_FMT_ASTC_10X10_LDR;
    case MTLPixelFormatASTC_12x10_LDR:        return NM_MALI_CSF_FMT_ASTC_12X10_LDR;
    case MTLPixelFormatASTC_12x12_LDR:        return NM_MALI_CSF_FMT_ASTC_12X12_LDR;
    case MTLPixelFormatASTC_4x4_HDR:          return NM_MALI_CSF_FMT_ASTC_4X4_HDR;
    case MTLPixelFormatDepth16Unorm:          return NM_MALI_CSF_FMT_DEPTH16_UNORM;
    case MTLPixelFormatDepth32Float:          return NM_MALI_CSF_FMT_DEPTH32_FLOAT;
    case MTLPixelFormatStencil8:              return NM_MALI_CSF_FMT_STENCIL8;
    case 255u /* Depth24Unorm_Stencil8 */:    return NM_MALI_CSF_FMT_DEPTH24_UNORM_STENCIL8;
    case MTLPixelFormatDepth32Float_Stencil8: return NM_MALI_CSF_FMT_DEPTH32_FLOAT_STENCIL8;
    case MTLPixelFormatX32_Stencil8:          return NM_MALI_CSF_FMT_X32_STENCIL8;
    default:                                  return NM_MALI_CSF_FMT_NONE;
    }
}

MTLPixelFormat csfFormatToMtl(uint32_t fmt) {
    switch (fmt) {
    case NM_MALI_CSF_FMT_A8_UNORM:               return MTLPixelFormatA8Unorm;
    case NM_MALI_CSF_FMT_R8_UNORM:               return MTLPixelFormatR8Unorm;
    case NM_MALI_CSF_FMT_R8_SRGB:                return static_cast<MTLPixelFormat>(11u);
    case NM_MALI_CSF_FMT_R8_SNORM:               return MTLPixelFormatR8Snorm;
    case NM_MALI_CSF_FMT_R8_UINT:                return MTLPixelFormatR8Uint;
    case NM_MALI_CSF_FMT_R8_SINT:                return MTLPixelFormatR8Sint;
    case NM_MALI_CSF_FMT_R16_UNORM:              return MTLPixelFormatR16Unorm;
    case NM_MALI_CSF_FMT_R16_SNORM:              return MTLPixelFormatR16Snorm;
    case NM_MALI_CSF_FMT_R16_FLOAT:              return MTLPixelFormatR16Float;
    case NM_MALI_CSF_FMT_R16_UINT:               return MTLPixelFormatR16Uint;
    case NM_MALI_CSF_FMT_R16_SINT:               return MTLPixelFormatR16Sint;
    case NM_MALI_CSF_FMT_RG8_UNORM:              return MTLPixelFormatRG8Unorm;
    case NM_MALI_CSF_FMT_RG8_SRGB:               return static_cast<MTLPixelFormat>(31u);
    case NM_MALI_CSF_FMT_RG8_SNORM:              return MTLPixelFormatRG8Snorm;
    case NM_MALI_CSF_FMT_RG8_UINT:               return MTLPixelFormatRG8Uint;
    case NM_MALI_CSF_FMT_RG8_SINT:               return MTLPixelFormatRG8Sint;
    case NM_MALI_CSF_FMT_B5G6R5_UNORM:           return MTLPixelFormatB5G6R5Unorm;
    case NM_MALI_CSF_FMT_A1BGR5_UNORM:           return static_cast<MTLPixelFormat>(41u);
    case NM_MALI_CSF_FMT_ABGR4_UNORM:            return static_cast<MTLPixelFormat>(42u);
    case NM_MALI_CSF_FMT_BGR5A1_UNORM:           return static_cast<MTLPixelFormat>(43u);
    case NM_MALI_CSF_FMT_R32_UINT:               return MTLPixelFormatR32Uint;
    case NM_MALI_CSF_FMT_R32_SINT:               return MTLPixelFormatR32Sint;
    case NM_MALI_CSF_FMT_R32_FLOAT:              return MTLPixelFormatR32Float;
    case NM_MALI_CSF_FMT_RG16_UNORM:             return MTLPixelFormatRG16Unorm;
    case NM_MALI_CSF_FMT_RG16_SNORM:             return MTLPixelFormatRG16Snorm;
    case NM_MALI_CSF_FMT_RG16_UINT:              return MTLPixelFormatRG16Uint;
    case NM_MALI_CSF_FMT_RG16_SINT:              return MTLPixelFormatRG16Sint;
    case NM_MALI_CSF_FMT_RG16_FLOAT:             return MTLPixelFormatRG16Float;
    case NM_MALI_CSF_FMT_RGBA8_UNORM:            return MTLPixelFormatRGBA8Unorm;
    case NM_MALI_CSF_FMT_RGBA8_SRGB:             return MTLPixelFormatRGBA8Unorm_sRGB;
    case NM_MALI_CSF_FMT_RGBA8_SNORM:            return MTLPixelFormatRGBA8Snorm;
    case NM_MALI_CSF_FMT_RGBA8_UINT:             return MTLPixelFormatRGBA8Uint;
    case NM_MALI_CSF_FMT_RGBA8_SINT:             return MTLPixelFormatRGBA8Sint;
    case NM_MALI_CSF_FMT_BGRA8_UNORM:            return MTLPixelFormatBGRA8Unorm;
    case NM_MALI_CSF_FMT_BGRA8_SRGB:             return MTLPixelFormatBGRA8Unorm_sRGB;
    case NM_MALI_CSF_FMT_RGB10A2_UNORM:          return MTLPixelFormatRGB10A2Unorm;
    case NM_MALI_CSF_FMT_RGB10A2_UINT:           return static_cast<MTLPixelFormat>(91u);
    case NM_MALI_CSF_FMT_BGR10A2_UNORM:          return MTLPixelFormatBGR10A2Unorm;
    case NM_MALI_CSF_FMT_RG11B10_FLOAT:          return MTLPixelFormatRG11B10Float;
    case NM_MALI_CSF_FMT_RGB9E5_FLOAT:           return MTLPixelFormatRGB9E5Float;
    case NM_MALI_CSF_FMT_RG32_UINT:              return MTLPixelFormatRG32Uint;
    case NM_MALI_CSF_FMT_RG32_SINT:              return MTLPixelFormatRG32Sint;
    case NM_MALI_CSF_FMT_RG32_FLOAT:             return MTLPixelFormatRG32Float;
    case NM_MALI_CSF_FMT_RGBA16_UNORM:           return MTLPixelFormatRGBA16Unorm;
    case NM_MALI_CSF_FMT_RGBA16_SNORM:           return MTLPixelFormatRGBA16Snorm;
    case NM_MALI_CSF_FMT_RGBA16_UINT:            return MTLPixelFormatRGBA16Uint;
    case NM_MALI_CSF_FMT_RGBA16_SINT:            return MTLPixelFormatRGBA16Sint;
    case NM_MALI_CSF_FMT_RGBA16_FLOAT:           return MTLPixelFormatRGBA16Float;
    case NM_MALI_CSF_FMT_RGBA32_UINT:            return MTLPixelFormatRGBA32Uint;
    case NM_MALI_CSF_FMT_RGBA32_SINT:            return MTLPixelFormatRGBA32Sint;
    case NM_MALI_CSF_FMT_RGBA32_FLOAT:           return MTLPixelFormatRGBA32Float;
    case NM_MALI_CSF_FMT_BC1_RGBA:               return MTLPixelFormatBC1_RGBA;
    case NM_MALI_CSF_FMT_BC1_RGBA_SRGB:          return MTLPixelFormatBC1_RGBA_sRGB;
    case NM_MALI_CSF_FMT_BC2_RGBA:               return MTLPixelFormatBC2_RGBA;
    case NM_MALI_CSF_FMT_BC2_RGBA_SRGB:          return MTLPixelFormatBC2_RGBA_sRGB;
    case NM_MALI_CSF_FMT_BC3_RGBA:               return MTLPixelFormatBC3_RGBA;
    case NM_MALI_CSF_FMT_BC3_RGBA_SRGB:          return MTLPixelFormatBC3_RGBA_sRGB;
    case NM_MALI_CSF_FMT_BC4_R_UNORM:            return MTLPixelFormatBC4_RUnorm;
    case NM_MALI_CSF_FMT_BC4_R_SNORM:            return MTLPixelFormatBC4_RSnorm;
    case NM_MALI_CSF_FMT_BC5_RG_UNORM:           return MTLPixelFormatBC5_RGUnorm;
    case NM_MALI_CSF_FMT_BC5_RG_SNORM:           return MTLPixelFormatBC5_RGSnorm;
    case NM_MALI_CSF_FMT_BC6H_RGB_FLOAT:         return MTLPixelFormatBC6H_RGBFloat;
    case NM_MALI_CSF_FMT_BC6H_RGB_UFLOAT:        return MTLPixelFormatBC6H_RGBUfloat;
    case NM_MALI_CSF_FMT_BC7_RGBA:               return MTLPixelFormatBC7_RGBAUnorm;
    case NM_MALI_CSF_FMT_BC7_RGBA_SRGB:          return MTLPixelFormatBC7_RGBAUnorm_sRGB;
    case NM_MALI_CSF_FMT_EAC_R11_UNORM:          return MTLPixelFormatEAC_R11Unorm;
    case NM_MALI_CSF_FMT_EAC_R11_SNORM:          return MTLPixelFormatEAC_R11Snorm;
    case NM_MALI_CSF_FMT_EAC_RG11_UNORM:         return MTLPixelFormatEAC_RG11Unorm;
    case NM_MALI_CSF_FMT_EAC_RG11_SNORM:         return MTLPixelFormatEAC_RG11Snorm;
    case NM_MALI_CSF_FMT_EAC_RGBA8:              return MTLPixelFormatEAC_RGBA8;
    case NM_MALI_CSF_FMT_EAC_RGBA8_SRGB:         return MTLPixelFormatEAC_RGBA8_sRGB;
    case NM_MALI_CSF_FMT_ETC2_RGB8:              return MTLPixelFormatETC2_RGB8;
    case NM_MALI_CSF_FMT_ETC2_RGB8_SRGB:         return MTLPixelFormatETC2_RGB8_sRGB;
    case NM_MALI_CSF_FMT_ETC2_RGB8A1:            return MTLPixelFormatETC2_RGB8A1;
    case NM_MALI_CSF_FMT_ETC2_RGB8A1_SRGB:       return MTLPixelFormatETC2_RGB8A1_sRGB;
    case NM_MALI_CSF_FMT_ASTC_4X4_SRGB:          return MTLPixelFormatASTC_4x4_sRGB;
    case NM_MALI_CSF_FMT_ASTC_5X4_SRGB:          return MTLPixelFormatASTC_5x4_sRGB;
    case NM_MALI_CSF_FMT_ASTC_5X5_SRGB:          return MTLPixelFormatASTC_5x5_sRGB;
    case NM_MALI_CSF_FMT_ASTC_6X5_SRGB:          return MTLPixelFormatASTC_6x5_sRGB;
    case NM_MALI_CSF_FMT_ASTC_6X6_SRGB:          return MTLPixelFormatASTC_6x6_sRGB;
    case NM_MALI_CSF_FMT_ASTC_8X5_SRGB:          return MTLPixelFormatASTC_8x5_sRGB;
    case NM_MALI_CSF_FMT_ASTC_8X6_SRGB:          return MTLPixelFormatASTC_8x6_sRGB;
    case NM_MALI_CSF_FMT_ASTC_8X8_SRGB:          return MTLPixelFormatASTC_8x8_sRGB;
    case NM_MALI_CSF_FMT_ASTC_10X5_SRGB:         return MTLPixelFormatASTC_10x5_sRGB;
    case NM_MALI_CSF_FMT_ASTC_10X6_SRGB:         return MTLPixelFormatASTC_10x6_sRGB;
    case NM_MALI_CSF_FMT_ASTC_10X8_SRGB:         return MTLPixelFormatASTC_10x8_sRGB;
    case NM_MALI_CSF_FMT_ASTC_10X10_SRGB:        return MTLPixelFormatASTC_10x10_sRGB;
    case NM_MALI_CSF_FMT_ASTC_12X10_SRGB:        return MTLPixelFormatASTC_12x10_sRGB;
    case NM_MALI_CSF_FMT_ASTC_12X12_SRGB:        return MTLPixelFormatASTC_12x12_sRGB;
    case NM_MALI_CSF_FMT_ASTC_4X4_LDR:           return MTLPixelFormatASTC_4x4_LDR;
    case NM_MALI_CSF_FMT_ASTC_5X4_LDR:           return MTLPixelFormatASTC_5x4_LDR;
    case NM_MALI_CSF_FMT_ASTC_5X5_LDR:           return MTLPixelFormatASTC_5x5_LDR;
    case NM_MALI_CSF_FMT_ASTC_6X5_LDR:           return MTLPixelFormatASTC_6x5_LDR;
    case NM_MALI_CSF_FMT_ASTC_6X6_LDR:           return MTLPixelFormatASTC_6x6_LDR;
    case NM_MALI_CSF_FMT_ASTC_8X5_LDR:           return MTLPixelFormatASTC_8x5_LDR;
    case NM_MALI_CSF_FMT_ASTC_8X6_LDR:           return MTLPixelFormatASTC_8x6_LDR;
    case NM_MALI_CSF_FMT_ASTC_8X8_LDR:           return MTLPixelFormatASTC_8x8_LDR;
    case NM_MALI_CSF_FMT_ASTC_10X5_LDR:          return MTLPixelFormatASTC_10x5_LDR;
    case NM_MALI_CSF_FMT_ASTC_10X6_LDR:          return MTLPixelFormatASTC_10x6_LDR;
    case NM_MALI_CSF_FMT_ASTC_10X8_LDR:          return MTLPixelFormatASTC_10x8_LDR;
    case NM_MALI_CSF_FMT_ASTC_10X10_LDR:         return MTLPixelFormatASTC_10x10_LDR;
    case NM_MALI_CSF_FMT_ASTC_12X10_LDR:         return MTLPixelFormatASTC_12x10_LDR;
    case NM_MALI_CSF_FMT_ASTC_12X12_LDR:         return MTLPixelFormatASTC_12x12_LDR;
    case NM_MALI_CSF_FMT_ASTC_4X4_HDR:           return MTLPixelFormatASTC_4x4_HDR;
    case NM_MALI_CSF_FMT_DEPTH16_UNORM:          return MTLPixelFormatDepth16Unorm;
    case NM_MALI_CSF_FMT_DEPTH32_FLOAT:          return MTLPixelFormatDepth32Float;
    case NM_MALI_CSF_FMT_STENCIL8:               return MTLPixelFormatStencil8;
    case NM_MALI_CSF_FMT_DEPTH24_UNORM_STENCIL8: return static_cast<MTLPixelFormat>(255u);
    case NM_MALI_CSF_FMT_DEPTH32_FLOAT_STENCIL8: return MTLPixelFormatDepth32Float_Stencil8;
    case NM_MALI_CSF_FMT_X32_STENCIL8:           return MTLPixelFormatX32_Stencil8;
    default:                                     return MTLPixelFormatInvalid;
    }
}

NmStorageMode mtlStorageModeToNm(MTLStorageMode mode) {
    switch (mode) {
    case MTLStorageModeMemoryless: return NmStorageMode::Memoryless;
    case MTLStorageModePrivate:    return NmStorageMode::Private;
    case MTLStorageModeShared:
    default:                       return NmStorageMode::Shared;
    }
}

MTLStorageMode nmStorageModeToMtl(NmStorageMode mode) {
    switch (mode) {
    case NmStorageMode::Memoryless: return MTLStorageModeMemoryless;
    case NmStorageMode::Private:    return MTLStorageModePrivate;
    case NmStorageMode::Shared:
    default:                        return MTLStorageModeShared;
    }
}

uint32_t mtlTextureTypeToCsf(MTLTextureType t) {
    switch (t) {
    case MTLTextureType1D:
    case MTLTextureType1DArray:
    case MTLTextureTypeTextureBuffer:       return NM_MALI_CSF_TEX_1D;
    case MTLTextureType2DArray:             return NM_MALI_CSF_TEX_2D_ARRAY;
    case MTLTextureType2DMultisample:
    case MTLTextureType2DMultisampleArray:  return NM_MALI_CSF_TEX_2D_MS;
    case MTLTextureTypeCube:
    case MTLTextureTypeCubeArray:           return NM_MALI_CSF_TEX_CUBE;
    case MTLTextureType3D:                  return NM_MALI_CSF_TEX_3D;
    case MTLTextureType2D:
    default:                                return NM_MALI_CSF_TEX_2D;
    }
}

MTLTextureType csfTexDimToMtl(uint32_t dim, uint32_t array_len) {
    switch (dim) {
    case NM_MALI_CSF_TEX_1D:       return (array_len > 1u) ? MTLTextureType1DArray : MTLTextureType1D;
    case NM_MALI_CSF_TEX_3D:       return MTLTextureType3D;
    case NM_MALI_CSF_TEX_CUBE:     return (array_len > 6u) ? MTLTextureTypeCubeArray : MTLTextureTypeCube;
    case NM_MALI_CSF_TEX_2D_ARRAY: return MTLTextureType2DArray;
    case NM_MALI_CSF_TEX_2D_MS:    return MTLTextureType2DMultisample;
    case NM_MALI_CSF_TEX_2D:
    default:                       return MTLTextureType2D;
    }
}

uint32_t mtlPrimitiveToCsf(MTLPrimitiveType prim) {
    switch (prim) {
    case MTLPrimitiveTypeTriangle:      return NM_MALI_CSF_PRIM_TRIANGLES;
    case MTLPrimitiveTypeTriangleStrip: return NM_MALI_CSF_PRIM_TRIANGLE_STRIP;
    case MTLPrimitiveTypePoint:         return NM_MALI_CSF_PRIM_POINTS;
    case MTLPrimitiveTypeLine:          return NM_MALI_CSF_PRIM_LINES;
    case MTLPrimitiveTypeLineStrip:     return NM_MALI_CSF_PRIM_LINE_STRIP;
    default:                            return NM_MALI_CSF_PRIM_TRIANGLES;
    }
}

uint32_t mtlIndexTypeToCsf(MTLIndexType t) {
    return (t == MTLIndexTypeUInt32) ? NM_MALI_CSF_INDEX_UINT32 : NM_MALI_CSF_INDEX_UINT16;
}

uint32_t mtlCompareToCsf(MTLCompareFunction fn) {
    switch (fn) {
    case MTLCompareFunctionNever:        return NM_MALI_CSF_CMP_NEVER;
    case MTLCompareFunctionLess:         return NM_MALI_CSF_CMP_LESS;
    case MTLCompareFunctionEqual:        return NM_MALI_CSF_CMP_EQUAL;
    case MTLCompareFunctionLessEqual:    return NM_MALI_CSF_CMP_LESS_EQUAL;
    case MTLCompareFunctionGreater:      return NM_MALI_CSF_CMP_GREATER;
    case MTLCompareFunctionNotEqual:     return NM_MALI_CSF_CMP_NOT_EQUAL;
    case MTLCompareFunctionGreaterEqual: return NM_MALI_CSF_CMP_GREATER_EQUAL;
    case MTLCompareFunctionAlways:
    default:                             return NM_MALI_CSF_CMP_ALWAYS;
    }
}

uint32_t mtlCompareToAirSamplerCmp(MTLCompareFunction fn) {
    switch (fn) {
    case MTLCompareFunctionNever:        return 0u;
    case MTLCompareFunctionLess:         return 1u;
    case MTLCompareFunctionLessEqual:    return 2u;
    case MTLCompareFunctionGreater:      return 3u;
    case MTLCompareFunctionGreaterEqual: return 4u;
    case MTLCompareFunctionEqual:        return 5u;
    case MTLCompareFunctionNotEqual:     return 6u;
    case MTLCompareFunctionAlways:       return 7u;
    default:                             return 8u;
    }
}

uint32_t mtlAddressModeToAir(MTLSamplerAddressMode m) {
    switch (m) {
    case MTLSamplerAddressModeClampToZero:        return 0u;
    case MTLSamplerAddressModeClampToBorderColor: return 0u;
    case MTLSamplerAddressModeClampToEdge:        return 1u;
    case MTLSamplerAddressModeRepeat:             return 2u;
    case MTLSamplerAddressModeMirrorRepeat:       return 3u;
    default:                                      return 1u;
    }
}

uint32_t mtlBorderColorToAir(MTLSamplerBorderColor bc) {
    switch (bc) {
    case MTLSamplerBorderColorOpaqueBlack:      return 1u;
    case MTLSamplerBorderColorOpaqueWhite:      return 2u;
    case MTLSamplerBorderColorTransparentBlack:
    default:                                    return 0u;
    }
}

uint32_t mtlStencilOpToCsf(MTLStencilOperation op) {
    switch (op) {
    case MTLStencilOperationKeep:           return NM_MALI_CSF_STENCIL_KEEP;
    case MTLStencilOperationZero:           return NM_MALI_CSF_STENCIL_ZERO;
    case MTLStencilOperationReplace:        return NM_MALI_CSF_STENCIL_REPLACE;
    case MTLStencilOperationIncrementClamp: return NM_MALI_CSF_STENCIL_INCR_SAT;
    case MTLStencilOperationDecrementClamp: return NM_MALI_CSF_STENCIL_DECR_SAT;
    case MTLStencilOperationInvert:         return NM_MALI_CSF_STENCIL_INVERT;
    case MTLStencilOperationIncrementWrap:  return NM_MALI_CSF_STENCIL_INCR_WRAP;
    case MTLStencilOperationDecrementWrap:  return NM_MALI_CSF_STENCIL_DECR_WRAP;
    default:                                return NM_MALI_CSF_STENCIL_KEEP;
    }
}

uint32_t mtlBlendOpToCsf(MTLBlendOperation op) {
    switch (op) {
    case MTLBlendOperationAdd:             return NM_MALI_CSF_BOP_ADD;
    case MTLBlendOperationSubtract:        return NM_MALI_CSF_BOP_SUBTRACT;
    case MTLBlendOperationReverseSubtract: return NM_MALI_CSF_BOP_REVERSE_SUBTRACT;
    case MTLBlendOperationMin:             return NM_MALI_CSF_BOP_MIN;
    case MTLBlendOperationMax:             return NM_MALI_CSF_BOP_MAX;
    default:                               return NM_MALI_CSF_BOP_ADD;
    }
}

uint32_t mtlBlendFactorToCsf(MTLBlendFactor f) {
    switch (f) {
    case MTLBlendFactorZero:                     return NM_MALI_CSF_BF_ZERO;
    case MTLBlendFactorOne:                      return NM_MALI_CSF_BF_ONE;
    case MTLBlendFactorSourceAlpha:              return NM_MALI_CSF_BF_SRC_ALPHA;
    case MTLBlendFactorOneMinusSourceAlpha:      return NM_MALI_CSF_BF_ONE_MINUS_SRC_ALPHA;
    case MTLBlendFactorDestinationAlpha:         return NM_MALI_CSF_BF_DST_ALPHA;
    case MTLBlendFactorOneMinusDestinationAlpha: return NM_MALI_CSF_BF_ONE_MINUS_DST_ALPHA;
    case MTLBlendFactorSourceColor:              return NM_MALI_CSF_BF_SRC_COLOR;
    case MTLBlendFactorOneMinusSourceColor:      return NM_MALI_CSF_BF_ONE_MINUS_SRC_COLOR;
    case MTLBlendFactorDestinationColor:         return NM_MALI_CSF_BF_DST_COLOR;
    case MTLBlendFactorOneMinusDestinationColor: return NM_MALI_CSF_BF_ONE_MINUS_DST_COLOR;
    case MTLBlendFactorSourceAlphaSaturated:     return NM_MALI_CSF_BF_SRC_ALPHA_SATURATED;
    case MTLBlendFactorBlendColor:               return NM_MALI_CSF_BF_BLEND_COLOR;
    case MTLBlendFactorOneMinusBlendColor:       return NM_MALI_CSF_BF_ONE_MINUS_BLEND_COLOR;
    case MTLBlendFactorBlendAlpha:               return NM_MALI_CSF_BF_BLEND_ALPHA;
    case MTLBlendFactorOneMinusBlendAlpha:       return NM_MALI_CSF_BF_ONE_MINUS_BLEND_ALPHA;
    case MTLBlendFactorSource1Color:             return NM_MALI_CSF_BF_SRC1_COLOR;
    case MTLBlendFactorOneMinusSource1Color:     return NM_MALI_CSF_BF_ONE_MINUS_SRC1_COLOR;
    case MTLBlendFactorSource1Alpha:             return NM_MALI_CSF_BF_SRC1_ALPHA;
    case MTLBlendFactorOneMinusSource1Alpha:     return NM_MALI_CSF_BF_ONE_MINUS_SRC1_ALPHA;
    default:                                     return NM_MALI_CSF_BF_ONE;
    }
}

/* Apple Metal MTLColorWriteMask bits are MSB-first (Red=0x8, Green=0x4, Blue=0x2, Alpha=0x1),
 * whereas Mesa/Gallium/Mali pan_blend_equation.color_mask is LSB-first (R=0x1, G=0x2, B=0x4, A=0x8)! */
uint8_t mtlColorWriteMaskToCsf(MTLColorWriteMask mask) {
    uint8_t out = 0u;
    if (mask & MTLColorWriteMaskRed)   out |= (1u << 0);
    if (mask & MTLColorWriteMaskGreen) out |= (1u << 1);
    if (mask & MTLColorWriteMaskBlue)  out |= (1u << 2);
    if (mask & MTLColorWriteMaskAlpha) out |= (1u << 3);
    return out;
}

NmBlitAspect mtlBlitOptionToAspect(MTLBlitOption opt) {
    if (opt & MTLBlitOptionDepthFromDepthStencil) return NmBlitAspect::DepthOnly;
    if (opt & MTLBlitOptionStencilFromDepthStencil) return NmBlitAspect::StencilOnly;
    return NmBlitAspect::Color;
}

NmVisibilityResultMode mtlVisibilityResultModeToNm(MTLVisibilityResultMode mode) {
    switch (mode) {
    case MTLVisibilityResultModeBoolean:  return NmVisibilityResultMode::Boolean;
    case MTLVisibilityResultModeCounting: return NmVisibilityResultMode::Counting;
    case MTLVisibilityResultModeDisabled:
    default:                              return NmVisibilityResultMode::Disabled;
    }
}

static bool nmv2MetalAfbcOptIn() {
    static const bool enabled = []() {
        const char *v = getenv("NM_MALI_METAL_AFBC");
        return v && strcmp(v, "1") == 0;
    }();
    return enabled;
}

static uint8_t mtlSwizzleToCsf(MTLTextureSwizzle s) {
    switch (s) {
    case MTLTextureSwizzleZero:  return NM_MALI_CSF_SWIZZLE_ZERO;
    case MTLTextureSwizzleOne:   return NM_MALI_CSF_SWIZZLE_ONE;
    case MTLTextureSwizzleRed:   return NM_MALI_CSF_SWIZZLE_R;
    case MTLTextureSwizzleGreen: return NM_MALI_CSF_SWIZZLE_G;
    case MTLTextureSwizzleBlue:  return NM_MALI_CSF_SWIZZLE_B;
    case MTLTextureSwizzleAlpha: return NM_MALI_CSF_SWIZZLE_A;
    default:                     return NM_MALI_CSF_SWIZZLE_R;
    }
}

static MTLTextureSwizzle csfSwizzleToMtl(uint8_t s) {
    switch (s) {
    case NM_MALI_CSF_SWIZZLE_ZERO: return MTLTextureSwizzleZero;
    case NM_MALI_CSF_SWIZZLE_ONE:  return MTLTextureSwizzleOne;
    case NM_MALI_CSF_SWIZZLE_R:    return MTLTextureSwizzleRed;
    case NM_MALI_CSF_SWIZZLE_G:    return MTLTextureSwizzleGreen;
    case NM_MALI_CSF_SWIZZLE_B:    return MTLTextureSwizzleBlue;
    case NM_MALI_CSF_SWIZZLE_A:    return MTLTextureSwizzleAlpha;
    default:                       return MTLTextureSwizzleRed;
    }
}

static uint32_t nmv2SwizzleKeyFromDescriptor(MTLTextureDescriptor *descriptor) {
    if (!descriptor) return 0u;
    const SEL swKeySel = sel_registerName("swizzleKey");
    if ([descriptor respondsToSelector:swKeySel]) {
        return ((uint32_t (*)(id, SEL))objc_msgSend)(descriptor, swKeySel);
    }
    return 0u;
}

static uint32_t nmv2SwizzleKeyFromChannels(MTLTextureSwizzleChannels sw) {
    MTLTextureDescriptor *tmp = [[MTLTextureDescriptor alloc] init];
    if (!tmp) return 0u;
    tmp.swizzle = sw;
    return nmv2SwizzleKeyFromDescriptor(tmp);
}

static bool nmv2DecodeStoreAction(MTLStoreAction storeAction, bool &outStore, bool &outResolve) {
    if (storeAction == MTLStoreActionUnknown) return false;
    outResolve = (storeAction == MTLStoreActionMultisampleResolve ||
                  storeAction == MTLStoreActionStoreAndMultisampleResolve);
    outStore = (storeAction == MTLStoreActionStore ||
                storeAction == MTLStoreActionStoreAndMultisampleResolve ||
                storeAction == MTLStoreActionCustomSampleDepthStore);
    return true;
}

static bool b3a8PlanesFallback(IOSurfaceRef surface, size_t allocation, size_t planes[4]) {
    if (!surface || IOSurfaceGetPixelFormat(surface) != 0x62336138u /* 'b3a8' */ ||
        IOSurfaceGetPlaneCount(surface) != 2u) {
        return false;
    }
    if (IOSurfaceGetBytesPerRowOfPlane(surface, 0u) && IOSurfaceGetBytesPerRowOfPlane(surface, 1u)) {
        return false;
    }
    const size_t w = IOSurfaceGetWidth(surface);
    const size_t h = IOSurfaceGetHeight(surface);
    const size_t row0 = (w * 4u + 63u) & ~size_t(63u);
    const size_t row1 = (w + 63u) & ~size_t(63u);
    if (!w || !h || row0 * h + row1 * h > allocation) return false;
    planes[0] = 0u;
    planes[1] = row0;
    planes[2] = row0 * h;
    planes[3] = row1;
    return true;
}

static uint8_t nmv2ReadDescriptorRotation(MTLTextureDescriptor *descriptor) {
    if (!descriptor) return 0u;
    static SEL sRotSel = sel_registerName("rotation");
    if (![descriptor respondsToSelector:sRotSel]) return 0u;
    const NSUInteger rot = reinterpret_cast<NSUInteger (*)(id, SEL)>(objc_msgSend)(descriptor, sRotSel);
    return (rot > 255u) ? 255u : static_cast<uint8_t>(rot);
}

NmTextureDescriptor mtlTexDescToNm(MTLTextureDescriptor *descriptor) {
    NmTextureDescriptor td{};
    td.rotation = nmv2ReadDescriptorRotation(descriptor);
    td.width = static_cast<uint32_t>(descriptor.width ? descriptor.width : 1u);
    td.height = static_cast<uint32_t>(descriptor.height ? descriptor.height : 1u);
    td.format = mtlPixelFormatToCsf(descriptor.pixelFormat);
    td.tex_dim = mtlTextureTypeToCsf(descriptor.textureType);
    td.depth = static_cast<uint32_t>(descriptor.depth ? descriptor.depth : 1u);
    td.mipmap_levels = static_cast<uint32_t>(descriptor.mipmapLevelCount ? descriptor.mipmapLevelCount : 1u);
    uint32_t arr = static_cast<uint32_t>(descriptor.arrayLength ? descriptor.arrayLength : 1u);
    if (td.tex_dim == NM_MALI_CSF_TEX_CUBE) {
        arr *= 6u;
    }
    td.array_length = arr;
    td.sample_count = static_cast<uint32_t>(descriptor.sampleCount ? descriptor.sampleCount : 1u);
    if (td.sample_count > 1u && td.tex_dim == NM_MALI_CSF_TEX_2D) {
        td.tex_dim = NM_MALI_CSF_TEX_2D_MS;
    }
    const MTLTextureUsage u = descriptor.usage;
    const bool unknown_usage = (u == MTLTextureUsageUnknown);
    td.render_target = unknown_usage || ((u & MTLTextureUsageRenderTarget) != 0);
    td.shader_read = unknown_usage || ((u & MTLTextureUsageShaderRead) != 0);
    td.shader_write = unknown_usage || ((u & MTLTextureUsageShaderWrite) != 0);
    td.storage_mode = mtlStorageModeToNm(descriptor.storageMode);
    /* Keep Metal Private textures linear by default so MTLBlitCommandEncoder (copyFromBuffer:toTexture:,
     * copyFromTexture:toTexture:, copyFromTexture:toBuffer:) ALWAYS succeeds across RenderBox / QuartzCore /
     * CoreImage glyph atlases and offscreen caches! Explicit NM_MALI_METAL_AFBC=1 opts back in for benchmarks. */
    td.allow_afbc = nmv2MetalAfbcOptIn() &&
                    (td.storage_mode == NmStorageMode::Private) && !td.shader_write &&
                    td.tex_dim == NM_MALI_CSF_TEX_2D && td.mipmap_levels <= 1u &&
                    td.array_length <= 1u && td.sample_count <= 1u &&
                    !nm_mali_csf_format_is_compressed(td.format);
    const MTLTextureSwizzleChannels sw = descriptor.swizzle;
    td.swizzle[0] = mtlSwizzleToCsf(sw.red);
    td.swizzle[1] = mtlSwizzleToCsf(sw.green);
    td.swizzle[2] = mtlSwizzleToCsf(sw.blue);
    td.swizzle[3] = mtlSwizzleToCsf(sw.alpha);
    td.has_swizzle = (td.swizzle[0] != NM_MALI_CSF_SWIZZLE_R) ||
                     (td.swizzle[1] != NM_MALI_CSF_SWIZZLE_G) ||
                     (td.swizzle[2] != NM_MALI_CSF_SWIZZLE_B) ||
                     (td.swizzle[3] != NM_MALI_CSF_SWIZZLE_A);
    return td;
}

std::string resolveBackboarddSyscacheDir() {
    return "/private/var/mobile/Library/Caches/com.apple.backboardd/nmvalhall";
}

std::string resolveCacheDir(bool &outSharedWritable) {
    outSharedWritable = false;
    const std::string sys = resolveBackboarddSyscacheDir();
    ::mkdir("/private/var/mobile/Library/Caches/com.apple.backboardd", 0755);
    ::mkdir(sys.c_str(), 0777);
    if (isBackboarddProcess()) {
        ::chmod(sys.c_str(), 0777);
    }
    if (::access(sys.c_str(), W_OK | R_OK) == 0) {
        outSharedWritable = true;
        return sys;
    }
    /* Sandboxed system daemons (e.g. iconservicesagent uid 276) hold explicit Seatbelt
     * read-write entitlements to their own persistent cache roots on sdata; probe them
     * before volatile /tmp so warm reboots retain compiled Valhall shaders across boots. */
    static const char *const kPersistentDirs[] = {
        "/private/var/containers/Shared/SystemGroup/systemgroup.com.apple.lsd.iconscache/Library/Caches/nmvalhall",
        "/private/var/mobile/Library/Caches/com.apple.iconservicesagent/nmvalhall",
        "/private/var/mobile/Library/Caches/com.apple.metal/nmvalhall",
    };
    for (const char *cand : kPersistentDirs) {
        ::mkdir(cand, 0700);
        if (::access(cand, W_OK | R_OK) == 0) {
            return std::string(cand);
        }
    }
    /* Containerized apps & extensions (e.g. MercuryPosterExtension, PhotosPosterProvider, Preferences):
     * $HOME points to the persistent Data Container on sdata where Library/Caches is Seatbelt-writable! */
    if (const char *home = getenv("HOME"); home && home[0] == '/' && strcmp(home, "/") != 0) {
        std::string p(home);
        if (p.back() != '/') p.push_back('/');
        p += "Library/Caches/nmvalhall";
        if (nmv2MkdirP(p) && ::access(p.c_str(), W_OK | R_OK) == 0) {
            return p;
        }
    }
    char buf[512] = {};
    if (confstr(_CS_DARWIN_USER_CACHE_DIR, buf, sizeof(buf) - 32u) > 0u && buf[0]) {
        std::string p(buf);
        if (p.back() != '/') p.push_back('/');
        p += "nmvalhall";
        ::mkdir(p.c_str(), 0700);
        if (::access(p.c_str(), W_OK) == 0) return p;
    }
    std::string fallback = "/tmp/nmvalhall-" + std::to_string(static_cast<unsigned long>(::getuid()));
    ::mkdir(fallback.c_str(), 0700);
    return (::access(fallback.c_str(), W_OK) == 0) ? fallback : std::string();
}

/* Dynamically probe and populate Apple _MTLDevice._limits struct (prevents IconRendering 0x0 OOM loop!) */
void fillBaseLimits(id device) {
    Class base = objc_getClass("_MTLDevice");
    SEL limitsSel = sel_registerName("limits");
    if (!base || !device || ![device isKindOfClass:base] || !class_getInstanceMethod(base, limitsSel)) return;
    uint8_t *limits = reinterpret_cast<uint8_t *(*)(id, SEL)>(objc_msgSend)(device, limitsSel);
    const ptrdiff_t at = limits - reinterpret_cast<uint8_t *>((__bridge void *)device);
    const ptrdiff_t instance = static_cast<ptrdiff_t>(class_getInstanceSize(base));
    if (!limits || at <= 0 || at >= instance) return;

    ptrdiff_t end = instance;
    bool found = false;
    unsigned ivarCount = 0;
    Ivar *ivars = class_copyIvarList(base, &ivarCount);
    for (unsigned i = 0; i < ivarCount; ++i) {
        const ptrdiff_t offset = ivar_getOffset(ivars[i]);
        if (offset == at) found = true;
        else if (offset > at && offset < end) end = offset;
    }
    free(ivars);
    if (!found || end - at < 8) return;
    const size_t size = static_cast<size_t>(end - at);

    struct LimitAnswer { const char *selName; uint64_t value; };
    static const LimitAnswer kLimits[] = {
        {"maxTextureSize2D", 16384ULL},
        {"maxTextureWidth2D", 16384ULL},
        {"maxTextureHeight2D", 16384ULL},
        {"maxTextureWidth1D", 16384ULL},
        {"maxTextureWidth3D", 2048ULL},
        {"maxTextureHeight3D", 2048ULL},
        {"maxTextureDepth3D", 2048ULL},
        {"maxTextureDimensionCube", 16384ULL},
        {"maxTextureLayers", 2048ULL},
        {"maxBufferLength", 256ULL * 1024ULL * 1024ULL},
        {"maxColorAttachments", 4ULL},
        {"maxFragmentTextures", 128ULL},
        {"maxVertexTextures", 128ULL},
        {"maxComputeTextures", 128ULL},
        {"maxFragmentBuffers", 31ULL},
        {"maxVertexBuffers", 31ULL},
        {"maxComputeBuffers", 31ULL},
        {"maxFragmentSamplers", 16ULL},
        {"maxVertexSamplers", 16ULL},
        {"maxComputeSamplers", 16ULL},
        {"maxVertexAttributes", 31ULL},
        {"maxVertexAmplificationCount", 1ULL},
        {"maxTotalComputeThreadsPerThreadgroup", 1024ULL},
        {"maxComputeThreadgroupMemory", 32768ULL},
        {"maxThreadgroupMemoryLength", 32768ULL},
        {"maxVisibilityQueryOffset", 65536ULL},
        {"maxFramebufferStorageBits", 512ULL},
        {"maxLinearTextureWidth", 16384ULL},
        {"maxLinearTextureHeight", 16384ULL},
        {"minConstantBufferAlignmentBytes", 16ULL},
        {"minBufferNoCopyAlignmentBytes", 4096ULL},
        {"minLinearTextureAlignmentBytes", 64ULL},
        {"maxViewportCount", 1ULL},
    };

    for (const auto &la : kLimits) {
        SEL sel = sel_registerName(la.selName);
        Method orig = class_getInstanceMethod(base, sel);
        if (!orig || method_getNumberOfArguments(orig) != 2) continue;
        const char *enc = method_getTypeEncoding(orig);
        if (!enc || (enc[0] != 'Q' && enc[0] != 'I' && enc[0] != 'L')) continue;
        auto getter = reinterpret_cast<NSUInteger (*)(id, SEL)>(method_getImplementation(orig));
        for (size_t offset = 0; offset + 4u <= size; offset += 4u) {
            uint32_t saved = 0;
            memcpy(&saved, limits + offset, 4u);
            const uint32_t marker = 0x5a17c000u | static_cast<uint32_t>(offset & 0xfffu);
            memcpy(limits + offset, &marker, 4u);
            const NSUInteger seen = getter(device, sel);
            memcpy(limits + offset, &saved, 4u);
            if (static_cast<uint32_t>(seen) != marker || (seen >> 32) != 0u) continue;
            bool wide = false;
            if (offset + 8u <= size) {
                uint32_t next = 0, one = 1u;
                memcpy(&next, limits + offset + 4u, 4u);
                memcpy(limits + offset, &marker, 4u);
                memcpy(limits + offset + 4u, &one, 4u);
                wide = (getter(device, sel) >> 32) == 1u;
                memcpy(limits + offset, &saved, 4u);
                memcpy(limits + offset + 4u, &next, 4u);
            }
            if (wide) {
                memcpy(limits + offset, &la.value, 8u);
            } else {
                const uint32_t narrow = la.value > UINT32_MAX ? UINT32_MAX : static_cast<uint32_t>(la.value);
                memcpy(limits + offset, &narrow, 4u);
            }
            break;
        }
    }
}

void installAllMetalProtocolsOnce() {
    static std::once_flag once;
    std::call_once(once, []() {
        Class devCls = objc_getClass("NativeMaliMetalV2Device");
        if (devCls) {
            class_addProtocol(devCls, @protocol(MTLDevice));
            if (Protocol *spi = objc_getProtocol("MTLDeviceSPI")) {
                class_addProtocol(devCls, spi);
            }
        }
        static const char *const kConformances[][2] = {
            {"NMV2Buffer", "MTLBuffer"},
            {"NMV2Texture", "MTLTexture"},
            {"NMV2Library", "MTLLibrary"},
            {"NMV2Function", "MTLFunction"},
            {"NMV2ComputePipelineState", "MTLComputePipelineState"},
            {"NMV2RenderPipelineState", "MTLRenderPipelineState"},
            {"NMV2SamplerState", "MTLSamplerState"},
            {"NMV2DepthStencilState", "MTLDepthStencilState"},
            {"NMV2Event", "MTLEvent"},
            {"NMV2SharedEvent", "MTLSharedEvent"},
            {"NMV2Fence", "MTLFence"},
            {"NMV2CommandQueue", "MTLCommandQueue"},
            {"NMV2CommandBuffer", "MTLCommandBuffer"},
            {"NMV2Object", "MTLCommandEncoder"},
            {"NMV2ComputeCommandEncoder", "MTLComputeCommandEncoder"},
            {"NMV2RenderCommandEncoder", "MTLRenderCommandEncoder"},
            {"NMV2ParallelRenderCommandEncoder", "MTLParallelRenderCommandEncoder"},
            {"NMV2BlitCommandEncoder", "MTLBlitCommandEncoder"},
            {"NMV2Heap", "MTLHeap"},
            {"NMV2BinaryArchive", "MTLBinaryArchive"},
            {"NMV2ArgumentEncoder", "MTLArgumentEncoder"},
            {"NMV2LinearTextureLayout", "MTLTextureLayout"},
        };
        for (const auto &c : kConformances) {
            Class k = objc_getClass(c[0]);
            Protocol *pr = objc_getProtocol(c[1]);
            if (k && pr) class_addProtocol(k, pr);
        }
    });
}

} // namespace

/* ---------------- Public C ABI Exports for A/B Router & Diagnostics ---------------- */

extern "C" __attribute__((visibility("default"))) bool nmv2_boot_arg_enabled(void) {
    if (const char *env = getenv("NM_MALI_V2_FORCE")) {
        if (strcmp(env, "1") == 0 || strcmp(env, "2") == 0 || strcmp(env, "3") == 0) return true;
        if (strcmp(env, "0") == 0) return false;
    }
    char args[1024];
    if (!readKernelBootArgs(args, sizeof(args))) return false;
    return scanBootArgToken(args, "mali-native-v2=1") ||
           scanBootArgToken(args, "mali-native-v2=2") ||
           scanBootArgToken(args, "mali-native-v2=3");
}

extern "C" __attribute__((visibility("default"))) bool nmv2_boot_arg_disabled(void) {
    if (const char *env = getenv("NM_MALI_V2_FORCE")) {
        if (strcmp(env, "0") == 0) return true;
        if (strcmp(env, "1") == 0 || strcmp(env, "2") == 0 || strcmp(env, "3") == 0) return false;
    }
    char args[1024];
    if (!readKernelBootArgs(args, sizeof(args))) return false;
    return scanBootArgToken(args, "mali-native-v2=0");
}

extern "C" __attribute__((visibility("default"))) bool nmv2_should_handle_current_process(void) {
    if (!nmv2_boot_arg_enabled()) return false;
    char args[1024];
    if (!readKernelBootArgs(args, sizeof(args))) return true;
    if (scanBootArgToken(args, "mali-native-v2=2") ||
        scanBootArgToken(args, "mali-v2-scope=backboardd")) {
        return isBackboarddProcess();
    }
    if (scanBootArgToken(args, "mali-native-v2=3") ||
        scanBootArgToken(args, "mali-v2-scope=clients")) {
        return !isBackboarddProcess();
    }
    return true;
}

/* ---------------- Forward Declarations ---------------- */

@class NativeMaliMetalV2Device;
@class NMV2Buffer;
@class NMV2Texture;
@class NMV2SamplerState;
@class NMV2Heap;
@class NMV2CommandQueue;
@class NMV2CommandBuffer;
@class NMV2ArgumentEncoder;

static uint64_t nmv2TextureResourceID(NativeMaliMetalV2Device *dev, const std::shared_ptr<NmMaliTexture> &tex);
static uint64_t nmv2SamplerResourceID(NativeMaliMetalV2Device *dev, const std::shared_ptr<NmMaliSampler> &smp);

/* Base Metal object with safe missing-selector forwarding probe (never throws NSInvalidArgumentException!) */
@interface NMV2Object : NSObject
@property(nonatomic, copy) NSString *label;
@property(nonatomic, strong) NativeMaliMetalV2Device *device;
- (MTLCPUCacheMode)cpuCacheMode;
- (MTLStorageMode)storageMode;
- (MTLHazardTrackingMode)hazardTrackingMode;
- (MTLResourceOptions)resourceOptions;
- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state;
- (NSUInteger)allocatedSize;
- (id)heap;
- (NSUInteger)heapOffset;
- (BOOL)isAliasable;
- (void)makeAliasable;
- (void)pushDebugGroup:(NSString *)string;
- (void)popDebugGroup;
- (void)insertDebugSignpost:(NSString *)string;
- (uint64_t)globalTraceObjectID;
- (uint64_t)protectionOptions;
- (void)setResponsibleProcess:(int)pid;
- (int)setOwnerWithIdentity:(unsigned)identity;
- (void)waitUntilComplete;
- (BOOL)isComplete;
@end

@implementation NMV2Object
- (MTLCPUCacheMode)cpuCacheMode { return MTLCPUCacheModeDefaultCache; }
- (MTLStorageMode)storageMode { return MTLStorageModeShared; }
- (MTLHazardTrackingMode)hazardTrackingMode { return MTLHazardTrackingModeDefault; }
- (MTLResourceOptions)resourceOptions { return MTLResourceStorageModeShared; }
- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state {
    (void)state;
    return MTLPurgeableStateNonVolatile;
}
- (NSUInteger)allocatedSize { return 0u; }
- (id)heap { return nil; }
- (NSUInteger)heapOffset { return 0u; }
- (BOOL)isAliasable { return NO; }
- (void)makeAliasable {}
- (void)pushDebugGroup:(NSString *)string { (void)string; }
- (void)popDebugGroup {}
- (void)insertDebugSignpost:(NSString *)string { (void)string; }
- (uint64_t)globalTraceObjectID {
    static std::atomic<uint64_t> sTraceId{0x1000u};
    return sTraceId.fetch_add(1u);
}
- (uint64_t)protectionOptions { return 0ULL; }
- (void)setResponsibleProcess:(int)pid { (void)pid; }
- (int)setOwnerWithIdentity:(unsigned)identity { (void)identity; return 46; /* KERN_NOT_SUPPORTED */ }
- (void)waitUntilComplete {}
- (BOOL)isComplete { return YES; }

- (NSMethodSignature *)methodSignatureForSelector:(SEL)aSelector {
    NSMethodSignature *sig = [super methodSignatureForSelector:aSelector];
    if (sig) return sig;
    reportMissingSelector(class_getName([self class]), aSelector);
    const char *name = sel_getName(aSelector);
    std::string types = "@@:";
    if (name) {
        for (const char *p = name; *p; ++p) {
            if (*p == ':') types.push_back('@');
        }
    }
    return [NSMethodSignature signatureWithObjCTypes:types.c_str()];
}

- (void)forwardInvocation:(NSInvocation *)anInvocation {
    answerMissing(anInvocation);
}
@end

/* ---------------- Sync Primitives: Fence, Event, SharedEvent ---------------- */

@interface NMV2Fence : NMV2Object {
@public
    std::shared_ptr<NmMaliFence> _impl;
}
@end
@implementation NMV2Fence
@end

@interface NMV2Event : NMV2Object {
@public
    std::shared_ptr<NmMaliEvent> _impl;
}
@end
@implementation NMV2Event
@end

@interface NMV2SharedEvent : NMV2Event
@property(nonatomic, assign) uint64_t signaledValue;
- (void)notifyListener:(MTLSharedEventListener *)listener
               atValue:(uint64_t)value
                 block:(MTLSharedEventNotificationBlock)block;
- (BOOL)waitUntilSignaledValue:(uint64_t)value timeoutMS:(uint64_t)milliseconds;
@end

@implementation NMV2SharedEvent
- (uint64_t)signaledValue {
    return _impl ? _impl->signaled_value() : 0ULL;
}
- (void)setSignaledValue:(uint64_t)val {
    if (_impl) _impl->set_signaled_value(val);
}
- (void)notifyListener:(MTLSharedEventListener *)listener
               atValue:(uint64_t)value
                 block:(MTLSharedEventNotificationBlock)block {
    if (!block || !_impl) return;
    auto *sev = dynamic_cast<NmMaliSharedEvent *>(_impl.get());
    if (!sev) return;
    MTLSharedEventNotificationBlock copied = [block copy];
    dispatch_queue_t dq = listener ? listener.dispatchQueue : dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0);
    if (!dq) dq = dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0);
    NMV2SharedEvent *strongSelf = self;
    sev->notify_at_value(value, [copied, dq, strongSelf](uint64_t v) {
        dispatch_async(dq, ^{
            copied((id<MTLSharedEvent>)strongSelf, v);
        });
    });
}
- (BOOL)waitUntilSignaledValue:(uint64_t)value timeoutMS:(uint64_t)milliseconds {
    auto *sev = dynamic_cast<NmMaliSharedEvent *>(_impl.get());
    if (!sev) return NO;
    return sev->wait_until_signaled(value, static_cast<uint32_t>(milliseconds > UINT32_MAX ? UINT32_MAX : milliseconds)) ? YES : NO;
}
@end

/* ---------------- Buffer, Texture & Heap ---------------- */

@interface NMV2Buffer : NMV2Object {
@public
    std::shared_ptr<NmMaliBuffer> _impl;
    NMV2Heap *_heapObj;
    NSUInteger _heapOffset;
}
- (NSUInteger)length;
- (void *)contents;
- (uint64_t)gpuAddress;
- (void)didModifyRange:(NSRange)range;
- (void)addDebugMarker:(NSString *)marker range:(NSRange)range;
- (void)removeAllDebugMarkers;
- (id)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor
                        offset:(NSUInteger)offset
                   bytesPerRow:(NSUInteger)bytesPerRow;
- (id)newLinearTextureWithDescriptor:(MTLTextureDescriptor *)descriptor
                              offset:(NSUInteger)offset
                         bytesPerRow:(NSUInteger)bytesPerRow
                       bytesPerImage:(NSUInteger)bytesPerImage;
- (IOSurfaceRef)iosurface;
@end

@interface NMV2Texture : NMV2Object {
@public
    std::shared_ptr<NmMaliTexture> _impl;
    NMV2Buffer *_backingBufferObj;
    NSUInteger _backingOffset;
    NSUInteger _backingBytesPerRow;
    NMV2Texture *_parentTextureObj;
    NMV2Heap *_heapObj;
    NSUInteger _heapOffset;
    MTLTextureUsage _usage;
    uint32_t _swizzleKey;
    IOSurfaceRef _iosurface;
    NSUInteger _iosurfacePlane;
    bool _iosurfaceUseCounted;
    MTLPixelFormat _logicalPixelFormat;
}
- (NSUInteger)width;
- (NSUInteger)height;
- (NSUInteger)depth;
- (NSUInteger)mipmapLevelCount;
- (NSUInteger)arrayLength;
- (NSUInteger)sampleCount;
- (MTLPixelFormat)pixelFormat;
- (MTLTextureType)textureType;
- (MTLTextureUsage)usage;
- (BOOL)isFramebufferOnly;
- (BOOL)allowGPUOptimizedContents;
- (BOOL)isAFBCCompressed;
- (BOOL)isCompressed;
- (uint32_t)swizzleKey;
- (BOOL)canGenerateMipmapLevels;
- (void)generateMipmapLevel:(NSUInteger)level slice:(NSUInteger)slice;
- (IOSurfaceRef)iosurface;
- (NSUInteger)iosurfacePlane;
- (id)parentTexture;
- (NSUInteger)parentRelativeLevel;
- (NSUInteger)parentRelativeSlice;
- (id)buffer;
- (NSUInteger)bufferOffset;
- (NSUInteger)bufferBytesPerRow;
- (MTLResourceID)gpuResourceID;
- (id)newTextureViewWithPixelFormat:(MTLPixelFormat)pixelFormat;
- (id)newTextureViewWithPixelFormat:(MTLPixelFormat)pixelFormat
                        textureType:(MTLTextureType)textureType
                             levels:(NSRange)levelRange
                             slices:(NSRange)sliceRange;
- (id)newTextureViewWithPixelFormat:(MTLPixelFormat)pixelFormat
                        textureType:(MTLTextureType)textureType
                             levels:(NSRange)levelRange
                             slices:(NSRange)sliceRange
                            swizzle:(MTLTextureSwizzleChannels)swizzle;
- (id)newTextureViewWithDescriptor:(id)descriptor;
- (void)replaceRegion:(MTLRegion)region
          mipmapLevel:(NSUInteger)level
            withBytes:(const void *)pixelBytes
          bytesPerRow:(NSUInteger)bytesPerRow;
- (void)replaceRegion:(MTLRegion)region
          mipmapLevel:(NSUInteger)level
                slice:(NSUInteger)slice
            withBytes:(const void *)pixelBytes
          bytesPerRow:(NSUInteger)bytesPerRow
        bytesPerImage:(NSUInteger)bytesPerImage;
- (void)getBytes:(void *)pixelBytes
     bytesPerRow:(NSUInteger)bytesPerRow
      fromRegion:(MTLRegion)region
     mipmapLevel:(NSUInteger)level;
- (void)getBytes:(void *)pixelBytes
     bytesPerRow:(NSUInteger)bytesPerRow
   bytesPerImage:(NSUInteger)bytesPerImage
      fromRegion:(MTLRegion)region
     mipmapLevel:(NSUInteger)level
           slice:(NSUInteger)slice;
@end

@interface NMV2Heap : NMV2Object {
@public
    std::shared_ptr<NmMaliHeap> _impl;
    MTLHeapType _heapType;
}
- (MTLHeapType)type;
- (NSUInteger)size;
- (NSUInteger)usedSize;
- (NSUInteger)currentAllocatedSize;
- (NSUInteger)maxAvailableSizeWithAlignment:(NSUInteger)alignment;
- (id)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options;
- (id)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options offset:(NSUInteger)offset;
- (id)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor;
- (id)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor offset:(NSUInteger)offset;
@end

@implementation NMV2Buffer
- (NSUInteger)length { return _impl ? static_cast<NSUInteger>(_impl->length()) : 0u; }
- (NSUInteger)allocatedSize { return _impl ? static_cast<NSUInteger>(_impl->allocation().size_bytes) : 0u; }
- (id)heap { return _heapObj; }
- (NSUInteger)heapOffset { return _heapOffset; }
- (void *)contents { return _impl ? _impl->contents() : nullptr; }
- (uint64_t)gpuAddress { return _impl ? _impl->gpu_va() : 0ULL; }
- (void)didModifyRange:(NSRange)range {
    if (_impl) _impl->did_modify_range(range.location, range.length);
}
- (void)waitUntilComplete {
    if (_impl) {
        const uint64_t wt0 = nmv2NowUs();
        _impl->wait_until_complete();
        gProfWaitUs.fetch_add(nmv2NowUs() - wt0, std::memory_order_relaxed);
    }
}
- (BOOL)isComplete {
    return _impl ? (_impl->is_complete() ? YES : NO) : YES;
}
- (void)addDebugMarker:(NSString *)marker range:(NSRange)range { (void)marker; (void)range; }
- (void)removeAllDebugMarkers {}
- (id)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor
                        offset:(NSUInteger)offset
                   bytesPerRow:(NSUInteger)bytesPerRow {
    if (!_impl || !descriptor) return nil;
    NmTextureDescriptor td = mtlTexDescToNm(descriptor);
    td.storage_mode = NmStorageMode::Shared;
    td.allow_afbc = false;
    std::string err;
    auto tex = _impl->new_texture_view(td, static_cast<uint64_t>(offset),
                                       static_cast<uint32_t>(bytesPerRow), err);
    if (!tex) return nil;
    NMV2Texture *obj = [[NMV2Texture alloc] init];
    obj.device = self.device;
    obj->_impl = std::move(tex);
    obj->_backingBufferObj = self;
    obj->_backingOffset = offset;
    obj->_backingBytesPerRow = bytesPerRow;
    obj->_usage = descriptor.usage;
    obj->_swizzleKey = nmv2SwizzleKeyFromDescriptor(descriptor);
    return obj;
}
- (id)newLinearTextureWithDescriptor:(MTLTextureDescriptor *)descriptor
                              offset:(NSUInteger)offset
                         bytesPerRow:(NSUInteger)bytesPerRow
                       bytesPerImage:(NSUInteger)bytesPerImage {
    (void)bytesPerImage;
    return [self newTextureWithDescriptor:descriptor offset:offset bytesPerRow:bytesPerRow];
}
- (IOSurfaceRef)iosurface { return nullptr; }
@end

@implementation NMV2Texture
- (void)dealloc {
    _impl.reset();
    if (_iosurface) {
        if (_iosurfaceUseCounted) {
            IOSurfaceDecrementUseCount(_iosurface);
            _iosurfaceUseCounted = false;
        }
        CFRelease(_iosurface);
        _iosurface = nullptr;
    }
}
- (NSUInteger)width { return _impl ? _impl->width() : 0u; }
- (NSUInteger)height { return _impl ? _impl->height() : 0u; }
- (NSUInteger)depth { return _impl ? _impl->depth() : 1u; }
- (NSUInteger)mipmapLevelCount { return _impl ? _impl->mipmap_level_count() : 1u; }
- (NSUInteger)arrayLength {
    if (!_impl) return 1u;
    if (_impl->tex_dim() == NM_MALI_CSF_TEX_CUBE) {
        return std::max<NSUInteger>(1u, _impl->array_length() / 6u);
    }
    return _impl->array_length();
}
- (NSUInteger)sampleCount { return _impl ? _impl->sample_count() : 1u; }
- (NSUInteger)allocatedSize { return _impl ? static_cast<NSUInteger>(_impl->allocated_bytes()) : 0u; }
- (MTLPixelFormat)pixelFormat {
    if (_logicalPixelFormat != MTLPixelFormatInvalid) return _logicalPixelFormat;
    return _impl ? csfFormatToMtl(_impl->format()) : MTLPixelFormatInvalid;
}
- (MTLTextureType)textureType {
    return _impl ? csfTexDimToMtl(_impl->tex_dim(), _impl->array_length()) : MTLTextureType2D;
}
- (MTLTextureUsage)usage { return _usage ? _usage : (MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget); }
- (MTLStorageMode)storageMode { return _impl ? nmStorageModeToMtl(_impl->storage_mode()) : MTLStorageModeShared; }
- (BOOL)isFramebufferOnly { return NO; }
- (BOOL)isDrawable { return NO; }
- (NSUInteger)rotation { return _impl ? static_cast<NSUInteger>(_impl->rotation()) : 0u; }
- (MTLTextureSwizzleChannels)swizzle {
    if (!_impl || !_impl->has_swizzle()) return MTLTextureSwizzleChannelsDefault;
    return MTLTextureSwizzleChannelsMake(
        csfSwizzleToMtl(_impl->swizzle_channel(0u)),
        csfSwizzleToMtl(_impl->swizzle_channel(1u)),
        csfSwizzleToMtl(_impl->swizzle_channel(2u)),
        csfSwizzleToMtl(_impl->swizzle_channel(3u)));
}
- (BOOL)allowGPUOptimizedContents { return (_impl && _impl->is_afbc()) ? YES : NO; }
- (BOOL)isAFBCCompressed { return (_impl && _impl->is_afbc()) ? YES : NO; }
- (BOOL)isCompressed {
    return _impl ? ((nm_mali_csf_format_is_compressed(_impl->format()) || _impl->is_afbc()) ? YES : NO) : NO;
}
- (uint32_t)swizzleKey { return _swizzleKey; }
- (BOOL)canGenerateMipmapLevels { return NO; }
- (void)generateMipmapLevel:(NSUInteger)level slice:(NSUInteger)slice { (void)level; (void)slice; }
- (BOOL)isComplete {
    return _impl ? (_impl->is_complete() ? YES : NO) : YES;
}
- (IOSurfaceRef)iosurface { return _iosurface; }
- (NSUInteger)iosurfacePlane { return _iosurfacePlane; }
- (id)parentTexture { return _parentTextureObj; }
- (NSUInteger)parentRelativeLevel { return _impl ? _impl->parent_relative_level() : 0u; }
- (NSUInteger)parentRelativeSlice { return _impl ? _impl->parent_relative_slice() : 0u; }
- (id)heap { return _heapObj; }
- (NSUInteger)heapOffset { return _heapOffset; }
- (id)buffer { return _backingBufferObj; }
- (NSUInteger)bufferOffset { return _backingOffset; }
- (NSUInteger)bufferBytesPerRow { return _backingBytesPerRow; }
- (MTLResourceID)gpuResourceID {
    MTLResourceID rid{};
    rid._impl = nmv2TextureResourceID(self.device, _impl);
    return rid;
}

- (id)newTextureViewWithPixelFormat:(MTLPixelFormat)pixelFormat {
    if (!_impl) return nil;
    return [self newTextureViewWithPixelFormat:pixelFormat
                                   textureType:[self textureType]
                                        levels:NSMakeRange(0u, _impl->mipmap_level_count())
                                        slices:NSMakeRange(0u, _impl->array_length())];
}
- (id)newTextureViewWithPixelFormat:(MTLPixelFormat)pixelFormat
                        textureType:(MTLTextureType)textureType
                             levels:(NSRange)levelRange
                             slices:(NSRange)sliceRange {
    if (!_impl) return nil;
    uint32_t csf_fmt = mtlPixelFormatToCsf(pixelFormat);
    MTLPixelFormat logicalFmt = MTLPixelFormatInvalid;
    if (csf_fmt == NM_MALI_CSF_FMT_NONE) {
        nm::mali::rt::NmYcbcrFormatSpec yspec{};
        if (_impl->is_ycbcr_shadow() &&
            nm::mali::rt::nm_mali_decode_ycbcr_2p_format(static_cast<uint64_t>(pixelFormat), yspec)) {
            csf_fmt = yspec.backing_csf_format;
            logicalFmt = pixelFormat;
        } else {
            return nil;
        }
    }
    std::string err;
    auto view = _impl->new_texture_view(
        csf_fmt,
        mtlTextureTypeToCsf(textureType),
        static_cast<uint32_t>(levelRange.location),
        static_cast<uint32_t>(levelRange.length),
        static_cast<uint32_t>(sliceRange.location),
        static_cast<uint32_t>(sliceRange.length),
        err);
    if (!view) return nil;
    NMV2Texture *obj = [[NMV2Texture alloc] init];
    obj.device = self.device;
    obj->_impl = std::move(view);
    obj->_parentTextureObj = self;
    obj->_backingBufferObj = _backingBufferObj;
    obj->_backingOffset = _backingOffset;
    obj->_backingBytesPerRow = _backingBytesPerRow;
    obj->_usage = _usage;
    obj->_swizzleKey = _swizzleKey;
    obj->_logicalPixelFormat = logicalFmt;
    if (_iosurface) {
        CFRetain(_iosurface);
        obj->_iosurface = _iosurface;
        obj->_iosurfacePlane = _iosurfacePlane;
        obj->_iosurfaceUseCounted = false;
    }
    return obj;
}
- (id)newTextureViewWithPixelFormat:(MTLPixelFormat)pixelFormat
                        textureType:(MTLTextureType)textureType
                             levels:(NSRange)levelRange
                             slices:(NSRange)sliceRange
                            swizzle:(MTLTextureSwizzleChannels)swizzle {
    if (!_impl) return nil;
    uint32_t csf_fmt = mtlPixelFormatToCsf(pixelFormat);
    MTLPixelFormat logicalFmt = MTLPixelFormatInvalid;
    if (csf_fmt == NM_MALI_CSF_FMT_NONE) {
        nm::mali::rt::NmYcbcrFormatSpec yspec{};
        if (_impl->is_ycbcr_shadow() &&
            nm::mali::rt::nm_mali_decode_ycbcr_2p_format(static_cast<uint64_t>(pixelFormat), yspec)) {
            csf_fmt = yspec.backing_csf_format;
            logicalFmt = pixelFormat;
        }
    }
    if (csf_fmt == NM_MALI_CSF_FMT_NONE) {
        if (gDiagLink.port != 0u) {
            static std::atomic<uint32_t> sVwErr{0u};
            if (sVwErr.fetch_add(1u) < 4u) {
                char msg[64];
                snprintf(msg, sizeof(msg), "V2_ERR view fmt=%lu", static_cast<unsigned long>(pixelFormat));
                gDiagLink.streamText(msg, 0x7ffeu);
            }
        }
        return nil;
    }
    const uint8_t sw[4] = {
        mtlSwizzleToCsf(swizzle.red),
        mtlSwizzleToCsf(swizzle.green),
        mtlSwizzleToCsf(swizzle.blue),
        mtlSwizzleToCsf(swizzle.alpha),
    };
    std::string err;
    auto view = _impl->new_texture_view(
        csf_fmt,
        mtlTextureTypeToCsf(textureType),
        static_cast<uint32_t>(levelRange.location),
        static_cast<uint32_t>(levelRange.length),
        static_cast<uint32_t>(sliceRange.location),
        static_cast<uint32_t>(sliceRange.length),
        err,
        true,
        sw);
    if (!view) {
        if (gDiagLink.port != 0u) {
            static std::atomic<uint32_t> sVwErr2{0u};
            if (sVwErr2.fetch_add(1u) < 4u) {
                char msg[64];
                snprintf(msg, sizeof(msg), "V2_ERR view %.46s", err.c_str());
                gDiagLink.streamText(msg, 0x7ffeu);
            }
        }
        return nil;
    }
    NMV2Texture *obj = [[NMV2Texture alloc] init];
    obj.device = self.device;
    obj->_impl = std::move(view);
    obj->_parentTextureObj = self;
    obj->_backingBufferObj = _backingBufferObj;
    obj->_backingOffset = _backingOffset;
    obj->_backingBytesPerRow = _backingBytesPerRow;
    obj->_usage = _usage;
    obj->_swizzleKey = nmv2SwizzleKeyFromChannels(swizzle);
    obj->_logicalPixelFormat = logicalFmt;
    if (_iosurface) {
        CFRetain(_iosurface);
        obj->_iosurface = _iosurface;
        obj->_iosurfacePlane = _iosurfacePlane;
        obj->_iosurfaceUseCounted = false;
    }
    return obj;
}

- (id)newTextureViewWithDescriptor:(id)descriptor {
    if (!descriptor || !_impl) return nil;
    MTLPixelFormat pf = [self pixelFormat];
    MTLTextureType tt = [self textureType];
    NSRange lvlRange = NSMakeRange(0u, _impl->mipmap_level_count() ? _impl->mipmap_level_count() : 1u);
    NSRange slcRange = NSMakeRange(0u, _impl->array_length() ? _impl->array_length() : 1u);
    MTLTextureSwizzleChannels swiz = MTLTextureSwizzleChannelsDefault;
    if ([descriptor respondsToSelector:@selector(pixelFormat)]) {
        pf = ((MTLPixelFormat (*)(id, SEL))objc_msgSend)(descriptor, @selector(pixelFormat));
    }
    if ([descriptor respondsToSelector:@selector(textureType)]) {
        tt = ((MTLTextureType (*)(id, SEL))objc_msgSend)(descriptor, @selector(textureType));
    }
    const SEL lvlSel = sel_registerName("levelRange");
    if ([descriptor respondsToSelector:lvlSel]) {
        lvlRange = ((NSRange (*)(id, SEL))objc_msgSend)(descriptor, lvlSel);
    }
    const SEL slcSel = sel_registerName("sliceRange");
    if ([descriptor respondsToSelector:slcSel]) {
        slcRange = ((NSRange (*)(id, SEL))objc_msgSend)(descriptor, slcSel);
    }
    if ([descriptor respondsToSelector:@selector(swizzle)]) {
        swiz = ((MTLTextureSwizzleChannels (*)(id, SEL))objc_msgSend)(descriptor, @selector(swizzle));
    }
    return [self newTextureViewWithPixelFormat:pf
                                   textureType:tt
                                        levels:lvlRange
                                        slices:slcRange
                                       swizzle:swiz];
}

- (void)replaceRegion:(MTLRegion)region
          mipmapLevel:(NSUInteger)level
            withBytes:(const void *)pixelBytes
          bytesPerRow:(NSUInteger)bytesPerRow {
    [self replaceRegion:region
            mipmapLevel:level
                  slice:0u
              withBytes:pixelBytes
            bytesPerRow:bytesPerRow
          bytesPerImage:0u];
}
- (void)replaceRegion:(MTLRegion)region
          mipmapLevel:(NSUInteger)level
                slice:(NSUInteger)slice
            withBytes:(const void *)pixelBytes
          bytesPerRow:(NSUInteger)bytesPerRow
        bytesPerImage:(NSUInteger)bytesPerImage {
    if (!_impl || !pixelBytes) return;
    const uint64_t et0 = nmv2NowUs();
    _impl->replace_region_ex(static_cast<uint32_t>(region.origin.x),
                             static_cast<uint32_t>(region.origin.y),
                             static_cast<uint32_t>(region.origin.z),
                             static_cast<uint32_t>(region.size.width),
                             static_cast<uint32_t>(region.size.height),
                             static_cast<uint32_t>(region.size.depth ? region.size.depth : 1u),
                             static_cast<uint32_t>(level),
                             static_cast<uint32_t>(slice),
                             pixelBytes,
                             static_cast<uint32_t>(bytesPerRow),
                             static_cast<uint32_t>(bytesPerImage));
    gProfEncUs.fetch_add(nmv2NowUs() - et0, std::memory_order_relaxed);
}
- (void)waitUntilComplete {
    if (_impl) {
        const uint64_t wt0 = nmv2NowUs();
        _impl->wait_until_complete();
        const uint64_t dtUs = nmv2NowUs() - wt0;
        gProfWaitUs.fetch_add(dtUs, std::memory_order_relaxed);
        if (gDiagLink.port != 0u && dtUs >= 100u && (isBackboarddProcess() || isWatchedDiagProcess())) {
            static std::atomic<uint32_t> sWucLog{0u};
            const uint32_t idx = sWucLog.fetch_add(1u);
            if (idx < 6u) {
                char msg[64];
                snprintf(msg, sizeof(msg), "V2_WUC #%u %ux%u dt=%llu us sid=%u",
                         idx + 1u, _impl->width(), _impl->height(),
                         static_cast<unsigned long long>(dtUs), _impl->iosurface_id());
                gDiagLink.streamText(msg, 0x7ffeu);
            }
        }
    }
}
- (void)getBytes:(void *)pixelBytes
     bytesPerRow:(NSUInteger)bytesPerRow
      fromRegion:(MTLRegion)region
     mipmapLevel:(NSUInteger)level {
    [self getBytes:pixelBytes
       bytesPerRow:bytesPerRow
     bytesPerImage:0u
        fromRegion:region
       mipmapLevel:level
             slice:0u];
}
- (void)getBytes:(void *)pixelBytes
     bytesPerRow:(NSUInteger)bytesPerRow
   bytesPerImage:(NSUInteger)bytesPerImage
      fromRegion:(MTLRegion)region
     mipmapLevel:(NSUInteger)level
           slice:(NSUInteger)slice {
    if (!_impl || !pixelBytes) return;
    const uint64_t et0 = nmv2NowUs();
    _impl->get_bytes_ex(pixelBytes,
                        static_cast<uint32_t>(bytesPerRow),
                        static_cast<uint32_t>(bytesPerImage),
                        static_cast<uint32_t>(region.origin.x),
                        static_cast<uint32_t>(region.origin.y),
                        static_cast<uint32_t>(region.origin.z),
                        static_cast<uint32_t>(region.size.width),
                        static_cast<uint32_t>(region.size.height),
                        static_cast<uint32_t>(region.size.depth ? region.size.depth : 1u),
                        static_cast<uint32_t>(level),
                        static_cast<uint32_t>(slice));
    gProfEncUs.fetch_add(nmv2NowUs() - et0, std::memory_order_relaxed);
}
@end

@implementation NMV2Heap
- (MTLHeapType)type { return _heapType; }
- (NSUInteger)size { return _impl ? static_cast<NSUInteger>(_impl->size()) : 0u; }
- (NSUInteger)usedSize { return _impl ? static_cast<NSUInteger>(_impl->used_size()) : 0u; }
- (NSUInteger)currentAllocatedSize { return [self size]; }
- (NSUInteger)allocatedSize { return [self size]; }
- (NSUInteger)maxAvailableSizeWithAlignment:(NSUInteger)alignment {
    return _impl ? static_cast<NSUInteger>(_impl->max_available_size(alignment)) : 0u;
}
- (MTLStorageMode)storageMode {
    return _impl ? nmStorageModeToMtl(_impl->storage_mode()) : MTLStorageModeShared;
}
- (id)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options {
    (void)options;
    if (!_impl) return nil;
    std::string err;
    auto b = _impl->new_buffer(static_cast<uint64_t>(length), err);
    if (!b) return nil;
    NMV2Buffer *obj = [[NMV2Buffer alloc] init];
    obj.device = self.device;
    obj->_impl = std::move(b);
    obj->_heapObj = self;
    return obj;
}
- (id)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options offset:(NSUInteger)offset {
    (void)options;
    if (!_impl) return nil;
    std::string err;
    auto b = _impl->new_buffer_at_offset(static_cast<uint64_t>(length), static_cast<uint64_t>(offset), err);
    if (!b) return nil;
    NMV2Buffer *obj = [[NMV2Buffer alloc] init];
    obj.device = self.device;
    obj->_impl = std::move(b);
    obj->_heapObj = self;
    obj->_heapOffset = offset;
    return obj;
}
- (id)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor {
    if (!_impl || !descriptor) return nil;
    std::string err;
    auto t = _impl->new_texture(mtlTexDescToNm(descriptor), err);
    if (!t) return nil;
    NMV2Texture *obj = [[NMV2Texture alloc] init];
    obj.device = self.device;
    obj->_impl = std::move(t);
    obj->_heapObj = self;
    obj->_usage = descriptor.usage;
    obj->_swizzleKey = nmv2SwizzleKeyFromDescriptor(descriptor);
    return obj;
}
- (id)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor offset:(NSUInteger)offset {
    (void)offset;
    return [self newTextureWithDescriptor:descriptor];
}
@end

/* ---------------- Sampler, DepthStencil, Library, Function, Pipelines ---------------- */

@interface NMV2SamplerState : NMV2Object {
@public
    std::shared_ptr<NmMaliSampler> _impl;
}
- (MTLResourceID)gpuResourceID;
@end
@implementation NMV2SamplerState
- (MTLResourceID)gpuResourceID {
    MTLResourceID rid{};
    rid._impl = nmv2SamplerResourceID(self.device, _impl);
    return rid;
}
@end

/* ---------------- Tier-2 Argument Buffer Encoder (NativeMetal #65 parity) ---------------- */

struct NMV2ArgBufTable {
    std::vector<NmMaliArgBufLayout> layouts;
    std::vector<NmMaliArgBufSlot> slots;
};

static bool nmv2ArgDescTypeSizeAlign(MTLDataType dt,
                                     uint64_t &outSize,
                                     uint64_t &outAlign,
                                     uint32_t &outKind) {
    auto setHandle = [&](uint32_t kind) -> bool {
        outSize = 8ULL;
        outAlign = 8ULL;
        outKind = kind;
        return true;
    };
    uint64_t scalar = 0ULL, cols = 1ULL, rows = 1ULL;
    switch (static_cast<NSUInteger>(dt)) {
    case MTLDataTypePointer: return setHandle(NM_MALI_ARGBUF_BUFFER);
    case MTLDataTypeTexture: return setHandle(NM_MALI_ARGBUF_TEXTURE);
    case MTLDataTypeSampler: return setHandle(NM_MALI_ARGBUF_SAMPLER);
    case 78:  /* MTLDataTypeComputePipeline */
    case 79:  /* MTLDataTypeRenderPipeline */
    case 80:  /* MTLDataTypeIndirectCommandBuffer */
    case 115: /* MTLDataTypeVisibleFunctionTable */
    case 116: /* MTLDataTypeIntersectionFunctionTable */
    case 117: /* MTLDataTypePrimitiveAccelerationStructure */
    case 118: /* MTLDataTypeInstanceAccelerationStructure */
    case 132: /* MTLDataTypeDepthStencilState */
        return setHandle(NM_MALI_ARGBUF_VFT);
    case MTLDataTypeFloat:    scalar = 4; cols = 1; rows = 1; break;
    case MTLDataTypeFloat2:   scalar = 4; cols = 1; rows = 2; break;
    case MTLDataTypeFloat3:   scalar = 4; cols = 1; rows = 3; break;
    case MTLDataTypeFloat4:   scalar = 4; cols = 1; rows = 4; break;
    case MTLDataTypeFloat2x2: scalar = 4; cols = 2; rows = 2; break;
    case MTLDataTypeFloat2x3: scalar = 4; cols = 2; rows = 3; break;
    case MTLDataTypeFloat2x4: scalar = 4; cols = 2; rows = 4; break;
    case MTLDataTypeFloat3x2: scalar = 4; cols = 3; rows = 2; break;
    case MTLDataTypeFloat3x3: scalar = 4; cols = 3; rows = 3; break;
    case MTLDataTypeFloat3x4: scalar = 4; cols = 3; rows = 4; break;
    case MTLDataTypeFloat4x2: scalar = 4; cols = 4; rows = 2; break;
    case MTLDataTypeFloat4x3: scalar = 4; cols = 4; rows = 3; break;
    case MTLDataTypeFloat4x4: scalar = 4; cols = 4; rows = 4; break;
    case MTLDataTypeHalf:     scalar = 2; cols = 1; rows = 1; break;
    case MTLDataTypeHalf2:    scalar = 2; cols = 1; rows = 2; break;
    case MTLDataTypeHalf3:    scalar = 2; cols = 1; rows = 3; break;
    case MTLDataTypeHalf4:    scalar = 2; cols = 1; rows = 4; break;
    case MTLDataTypeHalf2x2:  scalar = 2; cols = 2; rows = 2; break;
    case MTLDataTypeHalf2x3:  scalar = 2; cols = 2; rows = 3; break;
    case MTLDataTypeHalf2x4:  scalar = 2; cols = 2; rows = 4; break;
    case MTLDataTypeHalf3x2:  scalar = 2; cols = 3; rows = 2; break;
    case MTLDataTypeHalf3x3:  scalar = 2; cols = 3; rows = 3; break;
    case MTLDataTypeHalf3x4:  scalar = 2; cols = 3; rows = 4; break;
    case MTLDataTypeHalf4x2:  scalar = 2; cols = 4; rows = 2; break;
    case MTLDataTypeHalf4x3:  scalar = 2; cols = 4; rows = 3; break;
    case MTLDataTypeHalf4x4:  scalar = 2; cols = 4; rows = 4; break;
    case 121: scalar = 2; cols = 1; rows = 1; break; /* BFloat */
    case 122: scalar = 2; cols = 1; rows = 2; break;
    case 123: scalar = 2; cols = 1; rows = 3; break;
    case 124: scalar = 2; cols = 1; rows = 4; break;
    case MTLDataTypeInt:
    case MTLDataTypeUInt:     scalar = 4; cols = 1; rows = 1; break;
    case MTLDataTypeInt2:
    case MTLDataTypeUInt2:    scalar = 4; cols = 1; rows = 2; break;
    case MTLDataTypeInt3:
    case MTLDataTypeUInt3:    scalar = 4; cols = 1; rows = 3; break;
    case MTLDataTypeInt4:
    case MTLDataTypeUInt4:    scalar = 4; cols = 1; rows = 4; break;
    case MTLDataTypeShort:
    case MTLDataTypeUShort:   scalar = 2; cols = 1; rows = 1; break;
    case MTLDataTypeShort2:
    case MTLDataTypeUShort2:  scalar = 2; cols = 1; rows = 2; break;
    case MTLDataTypeShort3:
    case MTLDataTypeUShort3:  scalar = 2; cols = 1; rows = 3; break;
    case MTLDataTypeShort4:
    case MTLDataTypeUShort4:  scalar = 2; cols = 1; rows = 4; break;
    case MTLDataTypeChar:
    case MTLDataTypeUChar:
    case MTLDataTypeBool:     scalar = 1; cols = 1; rows = 1; break;
    case MTLDataTypeChar2:
    case MTLDataTypeUChar2:
    case MTLDataTypeBool2:    scalar = 1; cols = 1; rows = 2; break;
    case MTLDataTypeChar3:
    case MTLDataTypeUChar3:
    case MTLDataTypeBool3:    scalar = 1; cols = 1; rows = 3; break;
    case MTLDataTypeChar4:
    case MTLDataTypeUChar4:
    case MTLDataTypeBool4:    scalar = 1; cols = 1; rows = 4; break;
    case 103: case 107:       scalar = 8; cols = 1; rows = 1; break; /* Long / ULong */
    case 104: case 108:       scalar = 8; cols = 1; rows = 2; break;
    case 105: case 109:       scalar = 8; cols = 1; rows = 3; break;
    case 106: case 110:       scalar = 8; cols = 1; rows = 4; break;
    default:
        return false;
    }
    const uint64_t vec = scalar * ((rows == 3ULL) ? 4ULL : rows);
    outSize = vec * cols;
    outAlign = vec;
    outKind = NM_MALI_ARGBUF_CONSTANT;
    return true;
}

@interface NMV2ArgumentEncoder : NMV2Object {
@public
    NSUInteger _encodedLength;
    NSUInteger _alignment;
    std::shared_ptr<NMV2ArgBufTable> _table;
    uint32_t _layoutIndex;
    std::unordered_map<uint32_t, NmMaliArgBufSlot> _slotMap;
    NMV2Buffer *_argBuffer;
    NSUInteger _argOffset;
    uint8_t *_argBasePtr;
}
+ (instancetype)_encoderWithDevice:(NativeMaliMetalV2Device *)device
                             table:(std::shared_ptr<NMV2ArgBufTable>)table
                       layoutIndex:(uint32_t)layoutIndex;
+ (instancetype)_encoderWithDevice:(NativeMaliMetalV2Device *)device
                       descriptors:(NSArray<MTLArgumentDescriptor *> *)arguments;
- (NSUInteger)encodedLength;
- (NSUInteger)alignment;
- (void)setArgumentBuffer:(id<MTLBuffer>)argumentBuffer offset:(NSUInteger)offset;
- (void)setArgumentBuffer:(id<MTLBuffer>)argumentBuffer
              startOffset:(NSUInteger)startOffset
             arrayElement:(NSUInteger)arrayElement;
- (void)setBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index;
- (void)setBuffers:(const id<MTLBuffer> __nullable [__nonnull])buffers
           offsets:(const NSUInteger [__nonnull])offsets
         withRange:(NSRange)range;
- (void)setTexture:(id<MTLTexture>)texture atIndex:(NSUInteger)index;
- (void)setTextures:(const id<MTLTexture> __nullable [__nonnull])textures withRange:(NSRange)range;
- (void)setSamplerState:(id<MTLSamplerState>)sampler atIndex:(NSUInteger)index;
- (void)setSamplerStates:(const id<MTLSamplerState> __nullable [__nonnull])samplers withRange:(NSRange)range;
- (void *)constantDataAtIndex:(NSUInteger)index;
- (id<MTLArgumentEncoder>)newArgumentEncoderForBufferAtIndex:(NSUInteger)index;
@end

@implementation NMV2ArgumentEncoder
+ (instancetype)_encoderWithDevice:(NativeMaliMetalV2Device *)device
                             table:(std::shared_ptr<NMV2ArgBufTable>)table
                       layoutIndex:(uint32_t)layoutIndex {
    if (!table || layoutIndex >= table->layouts.size()) return nil;
    const NmMaliArgBufLayout &lay = table->layouts[layoutIndex];
    if (lay.slot_start > table->slots.size() ||
        lay.slot_count > table->slots.size() - lay.slot_start) {
        return nil;
    }
    NMV2ArgumentEncoder *enc = [[NMV2ArgumentEncoder alloc] init];
    if (!enc) return nil;
    enc.device = device;
    enc->_table = std::move(table);
    enc->_layoutIndex = layoutIndex;
    enc->_encodedLength = static_cast<NSUInteger>(lay.encoded_length);
    enc->_alignment = static_cast<NSUInteger>(lay.alignment ? lay.alignment : 1u);
    enc->_slotMap.reserve(lay.slot_count);
    for (uint32_t i = 0u; i < lay.slot_count; ++i) {
        const NmMaliArgBufSlot &s = enc->_table->slots[lay.slot_start + i];
        enc->_slotMap[s.argument_index] = s;
    }
    return enc;
}

+ (instancetype)_encoderWithDevice:(NativeMaliMetalV2Device *)device
                       descriptors:(NSArray<MTLArgumentDescriptor *> *)arguments {
    if (!arguments || arguments.count == 0u) return nil;
    auto table = std::make_shared<NMV2ArgBufTable>();
    uint64_t cursor = 0ULL;
    uint64_t maxAlign = 1ULL;
    bool inConstBlock = false;
    for (MTLArgumentDescriptor *d in arguments) {
        if (!d) return nil;
        uint64_t elemSize = 0ULL, natAlign = 1ULL;
        uint32_t kind = NM_MALI_ARGBUF_CONSTANT;
        if (!nmv2ArgDescTypeSizeAlign(d.dataType, elemSize, natAlign, kind)) {
            return nil;
        }
        uint64_t align = natAlign;
        if (kind == NM_MALI_ARGBUF_CONSTANT) {
            const uint64_t blkAlign = static_cast<uint64_t>(d.constantBlockAlignment);
            if (blkAlign != 0ULL) {
                if (inConstBlock) return nil;
                if (blkAlign > align) align = blkAlign;
            }
            inConstBlock = true;
        } else {
            inConstBlock = false;
        }
        const uint64_t count = (d.arrayLength > 0u) ? static_cast<uint64_t>(d.arrayLength) : 1ULL;
        const uint64_t mask = (align > 0ULL) ? (align - 1ULL) : 0ULL;
        if (cursor > UINT32_MAX - mask) return nil;
        const uint64_t offset = (cursor + mask) & ~mask;
        if (elemSize > 0ULL && count > (UINT32_MAX - offset) / elemSize) return nil;
        if (static_cast<uint64_t>(d.index) > UINT32_MAX - count) return nil;
        for (uint64_t k = 0ULL; k < count; ++k) {
            table->slots.push_back(NmMaliArgBufSlot{
                static_cast<uint32_t>(d.index + k),
                kind,
                static_cast<uint32_t>(offset + k * elemSize),
                static_cast<uint32_t>(elemSize),
                UINT32_MAX,
            });
        }
        cursor = offset + count * elemSize;
        if (natAlign > maxAlign) maxAlign = natAlign;
    }
    const uint64_t finMask = maxAlign - 1ULL;
    if (cursor > UINT32_MAX - finMask) return nil;
    const uint32_t encodedLen = static_cast<uint32_t>((cursor + finMask) & ~finMask);
    table->layouts.push_back(NmMaliArgBufLayout{
        encodedLen, static_cast<uint32_t>(maxAlign), 0u, static_cast<uint32_t>(table->slots.size()),
    });
    return [self _encoderWithDevice:device table:std::move(table) layoutIndex:0u];
}

- (NSUInteger)encodedLength { return _encodedLength; }
- (NSUInteger)alignment { return _alignment; }

- (void)setArgumentBuffer:(id<MTLBuffer>)argumentBuffer offset:(NSUInteger)offset {
    if (!argumentBuffer || ![(id)argumentBuffer isKindOfClass:[NMV2Buffer class]]) {
        _argBuffer = nil;
        _argOffset = 0u;
        _argBasePtr = nullptr;
        return;
    }
    NMV2Buffer *buf = (NMV2Buffer *)argumentBuffer;
    uint8_t *base = static_cast<uint8_t *>([buf contents]);
    const NSUInteger len = [buf length];
    if (!base || offset > len || _encodedLength > len - offset) {
        _argBuffer = nil;
        _argOffset = 0u;
        _argBasePtr = nullptr;
        return;
    }
    _argBuffer = buf;
    _argOffset = offset;
    _argBasePtr = base + offset;
}

- (void)setArgumentBuffer:(id<MTLBuffer>)argumentBuffer
              startOffset:(NSUInteger)startOffset
             arrayElement:(NSUInteger)arrayElement {
    if (!argumentBuffer) {
        [self setArgumentBuffer:nil offset:0u];
        return;
    }
    if (_encodedLength > 0u && arrayElement > (NSUIntegerMax - startOffset) / _encodedLength) {
        [self setArgumentBuffer:nil offset:0u];
        return;
    }
    [self setArgumentBuffer:argumentBuffer offset:(startOffset + arrayElement * _encodedLength)];
}

- (void)_writeHandle:(uint64_t)word expectedKind:(uint32_t)kind atIndex:(NSUInteger)index {
    if (!_argBuffer || !_argBasePtr || index > UINT32_MAX) return;
    auto it = _slotMap.find(static_cast<uint32_t>(index));
    if (it == _slotMap.end()) return;
    const NmMaliArgBufSlot &s = it->second;
    if (s.kind != kind || s.byte_size != 8u) return;
    if (static_cast<NSUInteger>(s.byte_offset) > _encodedLength ||
        8u > _encodedLength - static_cast<NSUInteger>(s.byte_offset)) {
        return;
    }
    memcpy(_argBasePtr + s.byte_offset, &word, sizeof(word));
    [_argBuffer didModifyRange:NSMakeRange(_argOffset + s.byte_offset, sizeof(word))];
}

- (void)setBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (!buffer) {
        [self _writeHandle:0ULL expectedKind:NM_MALI_ARGBUF_BUFFER atIndex:index];
        return;
    }
    if (![(id)buffer isKindOfClass:[NMV2Buffer class]]) return;
    NMV2Buffer *nb = (NMV2Buffer *)buffer;
    if (!nb->_impl || offset > nb->_impl->length()) return;
    [self _writeHandle:(nb->_impl->gpu_va() + static_cast<uint64_t>(offset))
          expectedKind:NM_MALI_ARGBUF_BUFFER
               atIndex:index];
}

- (void)setBuffers:(const id<MTLBuffer> __nullable [__nonnull])buffers
           offsets:(const NSUInteger [__nonnull])offsets
         withRange:(NSRange)range {
    for (NSUInteger i = 0u; i < range.length; ++i) {
        [self setBuffer:(buffers ? buffers[i] : nil)
                 offset:(offsets ? offsets[i] : 0u)
                atIndex:(range.location + i)];
    }
}

- (void)setTexture:(id<MTLTexture>)texture atIndex:(NSUInteger)index {
    if (!texture) {
        [self _writeHandle:0ULL expectedKind:NM_MALI_ARGBUF_TEXTURE atIndex:index];
        return;
    }
    if (![(id)texture isKindOfClass:[NMV2Texture class]]) return;
    NMV2Texture *nmTex = (NMV2Texture *)texture;
    /* Wave 3.0c P1-1: flush dirty CPU-modified IOSurface when bound via bindless ArgumentEncoder */
    if (nmTex->_impl) {
        nmTex->_impl->sync_iosurface_for_bindless_if_dirty();
    }
    const uint64_t rid = [nmTex gpuResourceID]._impl;
    [self _writeHandle:rid expectedKind:NM_MALI_ARGBUF_TEXTURE atIndex:index];
}

- (void)setTextures:(const id<MTLTexture> __nullable [__nonnull])textures withRange:(NSRange)range {
    for (NSUInteger i = 0u; i < range.length; ++i) {
        [self setTexture:(textures ? textures[i] : nil) atIndex:(range.location + i)];
    }
}

- (void)setSamplerState:(id<MTLSamplerState>)sampler atIndex:(NSUInteger)index {
    if (!sampler) {
        [self _writeHandle:0ULL expectedKind:NM_MALI_ARGBUF_SAMPLER atIndex:index];
        return;
    }
    if (![(id)sampler isKindOfClass:[NMV2SamplerState class]]) return;
    const uint64_t rid = [(NMV2SamplerState *)sampler gpuResourceID]._impl;
    [self _writeHandle:rid expectedKind:NM_MALI_ARGBUF_SAMPLER atIndex:index];
}

- (void)setSamplerStates:(const id<MTLSamplerState> __nullable [__nonnull])samplers withRange:(NSRange)range {
    for (NSUInteger i = 0u; i < range.length; ++i) {
        [self setSamplerState:(samplers ? samplers[i] : nil) atIndex:(range.location + i)];
    }
}

- (void *)constantDataAtIndex:(NSUInteger)index {
    if (!_argBuffer || !_argBasePtr || index > UINT32_MAX) return nullptr;
    auto it = _slotMap.find(static_cast<uint32_t>(index));
    if (it == _slotMap.end()) return nullptr;
    const NmMaliArgBufSlot &s = it->second;
    if (s.kind != NM_MALI_ARGBUF_CONSTANT) return nullptr;
    if (static_cast<NSUInteger>(s.byte_offset) > _encodedLength ||
        static_cast<NSUInteger>(s.byte_size) > _encodedLength - static_cast<NSUInteger>(s.byte_offset)) {
        return nullptr;
    }
    return _argBasePtr + s.byte_offset;
}

- (id<MTLArgumentEncoder>)newArgumentEncoderForBufferAtIndex:(NSUInteger)index {
    if (!_table || index > UINT32_MAX) return nil;
    auto it = _slotMap.find(static_cast<uint32_t>(index));
    if (it == _slotMap.end()) return nil;
    const NmMaliArgBufSlot &s = it->second;
    if (s.nested_layout == UINT32_MAX || s.nested_layout >= _table->layouts.size()) return nil;
    return (id<MTLArgumentEncoder>)[NMV2ArgumentEncoder _encoderWithDevice:self.device
                                                                     table:_table
                                                               layoutIndex:s.nested_layout];
}

- (void)setRenderPipelineState:(id)pipeline atIndex:(NSUInteger)index {
    (void)pipeline;
    [self _writeHandle:0ULL expectedKind:NM_MALI_ARGBUF_VFT atIndex:index];
}
- (void)setRenderPipelineStates:(const id __nullable [__nonnull])pipelines withRange:(NSRange)range {
    for (NSUInteger i = 0u; i < range.length; ++i) [self setRenderPipelineState:(pipelines ? pipelines[i] : nil) atIndex:(range.location + i)];
}
- (void)setComputePipelineState:(id)pipeline atIndex:(NSUInteger)index {
    (void)pipeline;
    [self _writeHandle:0ULL expectedKind:NM_MALI_ARGBUF_VFT atIndex:index];
}
- (void)setComputePipelineStates:(const id __nullable [__nonnull])pipelines withRange:(NSRange)range {
    for (NSUInteger i = 0u; i < range.length; ++i) [self setComputePipelineState:(pipelines ? pipelines[i] : nil) atIndex:(range.location + i)];
}
- (void)setIndirectCommandBuffer:(id)indirectCommandBuffer atIndex:(NSUInteger)index {
    (void)indirectCommandBuffer;
    [self _writeHandle:0ULL expectedKind:NM_MALI_ARGBUF_VFT atIndex:index];
}
- (void)setIndirectCommandBuffers:(const id __nullable [__nonnull])buffers withRange:(NSRange)range {
    for (NSUInteger i = 0u; i < range.length; ++i) [self setIndirectCommandBuffer:(buffers ? buffers[i] : nil) atIndex:(range.location + i)];
}
- (void)setAccelerationStructure:(id)accelerationStructure atIndex:(NSUInteger)index {
    (void)accelerationStructure;
    [self _writeHandle:0ULL expectedKind:NM_MALI_ARGBUF_VFT atIndex:index];
}
- (void)setVisibleFunctionTable:(id)visibleFunctionTable atIndex:(NSUInteger)index {
    (void)visibleFunctionTable;
    [self _writeHandle:0ULL expectedKind:NM_MALI_ARGBUF_VFT atIndex:index];
}
- (void)setVisibleFunctionTables:(const id __nullable [__nonnull])tables withRange:(NSRange)range {
    for (NSUInteger i = 0u; i < range.length; ++i) [self setVisibleFunctionTable:(tables ? tables[i] : nil) atIndex:(range.location + i)];
}
- (void)setVisibleFunctionTable:(id)visibleFunctionTable atBufferIndex:(NSUInteger)index {
    [self setVisibleFunctionTable:visibleFunctionTable atIndex:index];
}
- (void)setVisibleFunctionTables:(const id __nullable [__nonnull])tables withBufferRange:(NSRange)range {
    [self setVisibleFunctionTables:tables withRange:range];
}
- (void)setIntersectionFunctionTable:(id)intersectionFunctionTable atIndex:(NSUInteger)index {
    (void)intersectionFunctionTable;
    [self _writeHandle:0ULL expectedKind:NM_MALI_ARGBUF_VFT atIndex:index];
}
- (void)setIntersectionFunctionTables:(const id __nullable [__nonnull])tables withRange:(NSRange)range {
    for (NSUInteger i = 0u; i < range.length; ++i) [self setIntersectionFunctionTable:(tables ? tables[i] : nil) atIndex:(range.location + i)];
}
- (void)setIntersectionFunctionTable:(id)intersectionFunctionTable atBufferIndex:(NSUInteger)index {
    [self setIntersectionFunctionTable:intersectionFunctionTable atIndex:index];
}
- (void)setIntersectionFunctionTables:(const id __nullable [__nonnull])tables withBufferRange:(NSRange)range {
    [self setIntersectionFunctionTables:tables withRange:range];
}
@end

@interface NMV2DepthStencilState : NMV2Object {
@public
    std::shared_ptr<NmMaliDepthStencilState> _impl;
    BOOL _readsDepth;
    BOOL _writesDepth;
    BOOL _readsStencil;
    BOOL _writesStencil;
}
- (BOOL)readsDepth;
- (BOOL)writesDepth;
- (BOOL)readsStencil;
- (BOOL)writesStencil;
@end
@implementation NMV2DepthStencilState
- (BOOL)readsDepth { return _readsDepth; }
- (BOOL)writesDepth { return _writesDepth; }
- (BOOL)readsStencil { return _readsStencil; }
- (BOOL)writesStencil { return _writesStencil; }
@end

@class NMV2Library;
@class NMV2StructType, NMV2ArrayType, NMV2PointerType, NMV2TextureReferenceType;

/* ---------------- Metal Pipeline & CoreImage AIRR Reflection Objects ---------------- */

@interface NMV2TextureReferenceType : MTLTextureReferenceType {
@public
    MTLDataType _textureDataType;
    MTLTextureType _textureType;
    MTLArgumentAccess _access;
    BOOL _isDepthTexture;
}
@end
@implementation NMV2TextureReferenceType
- (MTLDataType)dataType { return MTLDataTypeTexture; }
- (MTLDataType)textureDataType { return _textureDataType; }
- (MTLTextureType)textureType { return _textureType; }
- (MTLArgumentAccess)access { return _access; }
- (BOOL)isDepthTexture { return _isDepthTexture; }
@end

@interface NMV2PointerType : MTLPointerType {
@public
    MTLDataType _elementType;
    MTLArgumentAccess _access;
    NSUInteger _alignment;
    NSUInteger _dataSize;
    BOOL _elementIsArgumentBuffer;
    NMV2StructType *_elementStructType;
    NMV2ArrayType *_elementArrayType;
}
@end
@implementation NMV2PointerType
- (MTLDataType)dataType { return MTLDataTypePointer; }
- (MTLDataType)elementType { return _elementType; }
- (MTLArgumentAccess)access { return _access; }
- (NSUInteger)alignment { return _alignment; }
- (NSUInteger)dataSize { return _dataSize; }
- (BOOL)elementIsArgumentBuffer { return _elementIsArgumentBuffer; }
- (MTLStructType *)elementStructType { return (MTLStructType *)_elementStructType; }
- (MTLArrayType *)elementArrayType { return (MTLArrayType *)_elementArrayType; }
@end

@interface NMV2ArrayType : MTLArrayType {
@public
    MTLDataType _elementType;
    NSUInteger _arrayLength;
    NSUInteger _stride;
    NSUInteger _argumentIndexStride;
    NMV2StructType *_elementStructType;
    NMV2ArrayType *_elementArrayType;
    NMV2PointerType *_elementPointerType;
    NMV2TextureReferenceType *_elementTextureReferenceType;
}
@end
@implementation NMV2ArrayType
- (MTLDataType)dataType { return MTLDataTypeArray; }
- (MTLDataType)elementType { return _elementType; }
- (NSUInteger)arrayLength { return _arrayLength; }
- (NSUInteger)stride { return _stride; }
- (NSUInteger)argumentIndexStride { return _argumentIndexStride; }
- (MTLStructType *)elementStructType { return (MTLStructType *)_elementStructType; }
- (MTLArrayType *)elementArrayType { return (MTLArrayType *)_elementArrayType; }
- (MTLPointerType *)elementPointerType { return (MTLPointerType *)_elementPointerType; }
- (MTLTextureReferenceType *)elementTextureReferenceType {
    return (MTLTextureReferenceType *)_elementTextureReferenceType;
}
@end

@interface NMV2StructMember : MTLStructMember {
@public
    NSString *_name;
    NSUInteger _offset;
    MTLDataType _dataType;
    NSUInteger _argumentIndex;
    NMV2StructType *_structType;
    NMV2ArrayType *_arrayType;
    NMV2PointerType *_pointerType;
    NMV2TextureReferenceType *_textureReferenceType;
}
@end
@implementation NMV2StructMember
- (NSString *)name { return _name ?: @""; }
- (NSUInteger)offset { return _offset; }
- (MTLDataType)dataType { return _dataType; }
- (NSUInteger)argumentIndex { return _argumentIndex; }
- (MTLStructType *)structType { return (MTLStructType *)_structType; }
- (MTLArrayType *)arrayType { return (MTLArrayType *)_arrayType; }
- (MTLPointerType *)pointerType { return (MTLPointerType *)_pointerType; }
- (MTLTextureReferenceType *)textureReferenceType { return (MTLTextureReferenceType *)_textureReferenceType; }
@end

@interface NMV2StructType : MTLStructType {
@public
    NSArray<NMV2StructMember *> *_members;
}
@end
@implementation NMV2StructType
- (MTLDataType)dataType { return MTLDataTypeStruct; }
- (NSArray<MTLStructMember *> *)members { return _members ?: @[]; }
- (MTLStructMember *)memberByName:(NSString *)name {
    if (!name) return nil;
    for (NMV2StructMember *m in _members) {
        if ([m->_name isEqualToString:name]) return m;
    }
    return nil;
}
@end

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#pragma clang diagnostic ignored "-Wmismatched-return-types"
@interface NMV2Argument : MTLArgument <MTLBinding, MTLBufferBinding, MTLTextureBinding, MTLThreadgroupBinding> {
@public
    NSString *_name;
    MTLArgumentType _type;
    MTLArgumentAccess _access;
    NSUInteger _index;
    BOOL _active;
    NSUInteger _arrayLength;
    NSUInteger _bufferAlignment;
    NSUInteger _bufferDataSize;
    MTLDataType _bufferDataType;
    NMV2StructType *_bufferStructType;
    NMV2PointerType *_bufferPointerType;
    NSUInteger _threadgroupMemoryAlignment;
    NSUInteger _threadgroupMemoryDataSize;
    MTLTextureType _textureType;
    MTLDataType _textureDataType;
    BOOL _isDepthTexture;
}
@end
@implementation NMV2Argument
- (NSString *)name { return _name ?: @""; }
- (MTLArgumentType)type { return _type; }
- (MTLArgumentAccess)access { return _access; }
- (NSUInteger)index { return _index; }
- (BOOL)isActive { return _active; }
- (BOOL)isUsed { return _active; }
- (BOOL)isArgument { return YES; }
- (NSUInteger)bufferAlignment { return _bufferAlignment; }
- (NSUInteger)bufferDataSize { return _bufferDataSize; }
- (MTLDataType)bufferDataType { return _bufferDataType; }
- (MTLStructType *)bufferStructType { return (MTLStructType *)_bufferStructType; }
- (MTLPointerType *)bufferPointerType { return (MTLPointerType *)_bufferPointerType; }
- (NSUInteger)threadgroupMemoryAlignment { return _threadgroupMemoryAlignment; }
- (NSUInteger)threadgroupMemoryDataSize { return _threadgroupMemoryDataSize; }
- (MTLTextureType)textureType { return _textureType; }
- (MTLDataType)textureDataType { return _textureDataType; }
- (BOOL)isDepthTexture { return _isDepthTexture; }
- (NSUInteger)arrayLength { return _arrayLength; }
@end
#pragma clang diagnostic pop

@interface NMV2RenderPipelineReflection : MTLRenderPipelineReflection {
@public
    NSArray<NMV2Argument *> *_vertexArguments;
    NSArray<NMV2Argument *> *_fragmentArguments;
}
@end
@implementation NMV2RenderPipelineReflection
- (NSArray *)vertexArguments { return _vertexArguments ?: @[]; }
- (NSArray *)fragmentArguments { return _fragmentArguments ?: @[]; }
- (NSArray *)tileArguments { return @[]; }
- (NSArray *)vertexBindings { return _vertexArguments ?: @[]; }
- (NSArray *)fragmentBindings { return _fragmentArguments ?: @[]; }
- (NSArray *)tileBindings { return @[]; }
- (NSArray *)objectBindings { return @[]; }
- (NSArray *)meshBindings { return @[]; }
- (NSDictionary *)performanceStatistics { return @{}; }
- (uint64_t)usageFlags { return 0ULL; }
@end

@interface NMV2ComputePipelineReflection : MTLComputePipelineReflection {
@public
    NSArray<NMV2Argument *> *_arguments;
}
@end
@implementation NMV2ComputePipelineReflection
- (NSArray *)arguments { return _arguments ?: @[]; }
- (NSArray *)bindings { return _arguments ?: @[]; }
@end

@interface NMV2FunctionReflection : NSObject {
@public
    NSArray<NMV2Argument *> *_bindings;
}
- (NSArray *)bindings;
- (NSArray *)arguments;
- (NSArray *)builtInArguments;
- (id)returnType;
- (NSString *)userAnnotation;
@end
@implementation NMV2FunctionReflection
- (NSArray *)bindings { return _bindings ?: @[]; }
- (NSArray *)arguments { return _bindings ?: @[]; }
- (NSArray *)builtInArguments { return @[]; }
- (id)returnType { return nil; }
- (NSString *)userAnnotation { return nil; }
@end

@interface NSObject (NMV2MetalReflectionSPI)
- (instancetype)initWithDataType:(NSUInteger)dataType;
- (instancetype)initWithMembers:(const void *)members count:(NSUInteger)count typeName:(NSString *)typeName;
- (instancetype)initWithName:(NSString *)name type:(NSUInteger)type access:(NSUInteger)access index:(NSUInteger)index active:(BOOL)active arrayLength:(NSUInteger)arrayLength typeDescription:(id)typeDescription;
@end

/* Parse AIRR FlatBuffer reflection for stitchable/visible/CIKernel functions (CoreImage CIKernelReflection SPI). */
static void nmv2ParseAirrFunctionReflection(const uint8_t *file, size_t length,
                                            const NmV2MtlbFastIndex *idx,
                                            const char *wanted,
                                            NSArray **outArgs, id *outRet) {
    if (!file || !wanted || !idx || !idx->valid || !idx->has_rlst || length < 88u) return;
    auto it = idx->entries.find(wanted);
    if (it == idx->entries.end() || !it->second.has_rflt) return;
    const uint64_t rlstAt = idx->rlst_at;
    const uint64_t rlstSz = idx->rlst_size;
    const uint64_t rfltOff = it->second.rflt_off;
    if (rlstAt > length || rlstSz > length - rlstAt || rfltOff > rlstSz || rlstSz - rfltOff < 8u) return;
    const size_t entAt = static_cast<size_t>(rlstAt + rfltOff);
    uint32_t entSz = 0;
    memcpy(&entSz, file + entAt, 4);
    if (entSz < 12u || entSz > length - entAt) return;
    const uint8_t *fb = nullptr;
    size_t fbLen = 0;
    for (size_t t = entAt + 4u; t + 4u <= entAt + entSz && memcmp(file + t, "ENDT", 4) != 0;) {
        if (t + 8u > entAt + entSz) break;
        uint32_t n32 = 0;
        memcpy(&n32, file + t + 4, 4);
        if (n32 > entAt + entSz - (t + 8u)) break;
        if (memcmp(file + t, "RBUF", 4) == 0 && n32 >= 16u) {
            const uint8_t *p = file + t + 8;
            for (size_t a = 4u; a + 4u <= n32 && a <= 24u; ++a) {
                if (memcmp(p + a, "AIRR", 4) == 0) { fb = p + (a - 4u); fbLen = n32 - (a - 4u); break; }
            }
            break;
        }
        t += 8u + n32;
    }
    if (!fb || fbLen < 32u) return;
    auto rdU16 = [&](size_t o, uint16_t &v) -> bool { if (o + 2u > fbLen) return false; memcpy(&v, fb + o, 2); return true; };
    auto rdU32 = [&](size_t o, uint32_t &v) -> bool { if (o + 4u > fbLen) return false; memcpy(&v, fb + o, 4); return true; };
    auto rdI32 = [&](size_t o, int32_t &v) -> bool { if (o + 4u > fbLen) return false; memcpy(&v, fb + o, 4); return true; };
    auto fieldOff = [&](size_t tbl, size_t idx, size_t &out) -> bool {
        int32_t soff = 0;
        if (!rdI32(tbl, soff)) return false;
        if (soff < 0 && static_cast<size_t>(-soff) > fbLen - tbl) return false;
        if (soff > 0 && static_cast<size_t>(soff) > tbl) return false;
        const size_t vt = static_cast<size_t>(static_cast<int64_t>(tbl) - static_cast<int64_t>(soff));
        uint16_t vsz = 0;
        if (!rdU16(vt, vsz) || vt + vsz > fbLen) return false;
        const size_t slot = 4u + idx * 2u;
        if (slot + 2u > vsz) return false;
        uint16_t fo = 0;
        if (!rdU16(vt + slot, fo) || !fo || tbl + fo > fbLen) return false;
        out = tbl + fo;
        return true;
    };
    auto rdStr = [&](size_t f) -> NSString * {
        uint32_t rel = 0;
        if (!rdU32(f, rel) || rel > fbLen - f) return nil;
        const size_t s = f + rel;
        uint32_t n = 0;
        if (!rdU32(s, n) || n > fbLen - (s + 4u)) return nil;
        return [[NSString alloc] initWithBytes:fb + s + 4 length:n encoding:NSUTF8StringEncoding];
    };
    uint32_t root = 0;
    if (!rdU32(0u, root) || root >= fbLen) return;
    size_t f1 = 0;
    if (!fieldOff(root, 1u, f1)) return;
    uint32_t vecRel = 0;
    if (!rdU32(f1, vecRel) || vecRel > fbLen - f1) return;
    const size_t vecAt = f1 + vecRel;
    uint32_t nNodes = 0;
    if (!rdU32(vecAt, nNodes) || nNodes == 0u || nNodes > 4096u || static_cast<size_t>(nNodes) * 4u > fbLen - (vecAt + 4u)) return;
    struct AirrNode { uint16_t utype = 0; size_t sub = 0; bool hasSub = false; };
    std::vector<AirrNode> nodes(nNodes);
    for (uint32_t i = 0; i < nNodes; ++i) {
        const size_t e = vecAt + 4u + i * 4u;
        uint32_t rel = 0;
        if (!rdU32(e, rel) || rel > fbLen - e) return;
        const size_t tbl = e + rel;
        size_t nf0 = 0, nf1 = 0;
        if (fieldOff(tbl, 0u, nf0)) { uint16_t ut = 0; if (rdU16(nf0, ut)) nodes[i].utype = ut; }
        if (fieldOff(tbl, 1u, nf1)) { uint32_t sr = 0; if (rdU32(nf1, sr) && sr <= fbLen - nf1) { nodes[i].sub = nf1 + sr; nodes[i].hasSub = true; } }
    }
    if (!nodes[0].hasSub) return;
    size_t sigField = 0;
    if (!fieldOff(nodes[0].sub, 1u, sigField)) return;
    uint32_t sigRel = 0;
    if (!rdU32(sigField, sigRel) || sigRel > fbLen - sigField) return;
    const size_t sigTbl = sigField + sigRel;
    Class typeCls = NSClassFromString(@"MTLTypeInternal");
    Class structCls = NSClassFromString(@"MTLStructTypeInternal");
    Class bindCls = NSClassFromString(@"MTLBindingInternal");
    if (!typeCls || !structCls || !bindCls) return;
    if (![typeCls instancesRespondToSelector:@selector(initWithDataType:)] ||
        ![structCls instancesRespondToSelector:@selector(initWithMembers:count:typeName:)] ||
        ![bindCls instancesRespondToSelector:@selector(initWithName:type:access:index:active:arrayLength:typeDescription:)]) {
        return;
    }
    auto scalarBase = [](uint16_t ut) -> NSUInteger {
        switch (ut) {
            case 0x1002: return MTLDataTypeBool;   case 0x1003: return MTLDataTypeChar;
            case 0x1004: return MTLDataTypeUChar;  case 0x1005: return MTLDataTypeShort;
            case 0x1006: return MTLDataTypeUShort; case 0x1007: return MTLDataTypeInt;
            case 0x1008: return MTLDataTypeUInt;   case 0x1009: return 103u /* MTLDataTypeLong */;
            case 0x100a: return 107u /* MTLDataTypeULong */; case 0x100d: return MTLDataTypeHalf;
            case 0x100e: return MTLDataTypeFloat;  default: return MTLDataTypeNone;
        }
    };
    auto makeMtlType = [&](uint32_t tidx) -> id {
        if (tidx >= nNodes) return nil;
        const AirrNode &nd = nodes[tidx];
        if (nd.utype == 0x101c && nd.hasSub) {
            size_t nf = 0;
            NSString *sname = fieldOff(nd.sub, 3u, nf) ? rdStr(nf) : nil;
            return [[structCls alloc] initWithMembers:nullptr count:0u typeName:sname ?: @""];
        }
        if (nd.utype == 0x1011 && nd.hasSub) {
            size_t ef = 0, cf = 0;
            uint32_t eidx = 0, cnt = 0;
            if (fieldOff(nd.sub, 3u, ef) && fieldOff(nd.sub, 4u, cf) && rdU32(ef, eidx) && rdU32(cf, cnt) && eidx < nNodes && cnt >= 1u && cnt <= 4u) {
                const NSUInteger base = scalarBase(nodes[eidx].utype);
                if (base != MTLDataTypeNone) return [[typeCls alloc] initWithDataType:base + (cnt - 1u)];
            }
        }
        if (nd.utype == 0x1013 && nd.hasSub) {
            size_t ef = 0, cf = 0, rf = 0;
            uint32_t eidx = 0, cols = 0, rows = 0;
            if (fieldOff(nd.sub, 3u, ef) && fieldOff(nd.sub, 4u, cf) && fieldOff(nd.sub, 5u, rf) &&
                rdU32(ef, eidx) && rdU32(cf, cols) && rdU32(rf, rows) && eidx < nNodes && cols >= 2u && cols <= 4u && rows >= 2u && rows <= 4u) {
                const uint16_t eu = nodes[eidx].utype;
                if (eu == 0x100e) return [[typeCls alloc] initWithDataType:MTLDataTypeFloat2x2 + (cols - 2u) * 3u + (rows - 2u)];
                if (eu == 0x100d) return [[typeCls alloc] initWithDataType:MTLDataTypeHalf2x2 + (cols - 2u) * 3u + (rows - 2u)];
            }
        }
        const NSUInteger base = scalarBase(nd.utype);
        return (base != MTLDataTypeNone) ? [[typeCls alloc] initWithDataType:base] : nil;
    };
    size_t retField = 0;
    uint32_t retIdx = 0;
    if (outRet && fieldOff(sigTbl, 0u, retField) && rdU32(retField, retIdx)) {
        *outRet = makeMtlType(retIdx);
    }
    size_t paramsField = 0;
    uint32_t paramsRel = 0;
    if (outArgs && fieldOff(sigTbl, 1u, paramsField) && rdU32(paramsField, paramsRel) && paramsRel <= fbLen - paramsField) {
        const size_t pvec = paramsField + paramsRel;
        uint32_t pcnt = 0;
        if (rdU32(pvec, pcnt) && pcnt <= 256u && static_cast<size_t>(pcnt) * 4u <= fbLen - (pvec + 4u)) {
            NSMutableArray *arr = [NSMutableArray arrayWithCapacity:pcnt];
            for (uint32_t i = 0; i < pcnt; ++i) {
                uint32_t pidx = 0;
                if (!rdU32(pvec + 4u + i * 4u, pidx) || pidx >= nNodes || !nodes[pidx].hasSub) continue;
                size_t tf = 0, nf = 0;
                uint32_t tidx = 0;
                NSString *pname = fieldOff(nodes[pidx].sub, 1u, nf) ? rdStr(nf) : @"";
                id mtype = (fieldOff(nodes[pidx].sub, 0u, tf) && rdU32(tf, tidx)) ? makeMtlType(tidx) : nil;
                if (!mtype) mtype = [[typeCls alloc] initWithDataType:MTLDataTypeNone];
                /* CoreImage CIKernelReflection::reflect expects type == 28 for non-struct value params
                 * and 0 (MTLBindingTypeBuffer) for struct params. */
                const NSUInteger btype = [mtype isKindOfClass:structCls] ? 0u : 28u;
                id binding = [[bindCls alloc] initWithName:pname ?: @"" type:btype access:0u index:i active:YES arrayLength:1u typeDescription:mtype];
                if (binding) [arr addObject:binding];
            }
            *outArgs = arr;
        }
    }
}

struct NMV2ReflectionObjectBuilder {
    static constexpr uint32_t kNone = UINT32_MAX;
    const NmMaliInspectedReflection &refl;
    std::vector<id> built;
    std::vector<uint8_t> visiting;

    explicit NMV2ReflectionObjectBuilder(const NmMaliInspectedReflection &r)
        : refl(r), built(r.types.size(), nil), visiting(r.types.size(), 0u) {}

    id typeNode(uint32_t idx, uint32_t depth) {
        if (idx == kNone || idx >= built.size() || depth >= 16u) return nil;
        if (built[idx] != nil) return built[idx];
        if (visiting[idx] != 0u) return nil;
        visiting[idx] = 1u;
        const NmMaliReflTypeNode &node = refl.types[idx];
        id result = nil;
        switch (static_cast<MTLDataType>(node.data_type)) {
            case MTLDataTypeStruct: {
                NMV2StructType *st = [[NMV2StructType alloc] init];
                const uint32_t memberCount = static_cast<uint32_t>(refl.members.size());
                NSMutableArray<NMV2StructMember *> *mems = [[NSMutableArray alloc] init];
                if (node.member_start <= memberCount && node.member_count <= memberCount - node.member_start) {
                    for (uint32_t i = 0u; i < node.member_count; ++i) {
                        const NmMaliReflStructMember &sm = refl.members[node.member_start + i];
                        NMV2StructMember *m = [[NMV2StructMember alloc] init];
                        m->_name = [NSString stringWithUTF8String:sm.name.c_str()] ?: @"";
                        m->_offset = sm.offset;
                        m->_dataType = static_cast<MTLDataType>(sm.data_type);
                        m->_argumentIndex = (sm.argument_index == kNone) ? 0u : sm.argument_index;
                        id child = typeNode(sm.type_idx, depth + 1u);
                        if ([child isKindOfClass:[NMV2StructType class]]) m->_structType = child;
                        else if ([child isKindOfClass:[NMV2ArrayType class]]) m->_arrayType = child;
                        else if ([child isKindOfClass:[NMV2PointerType class]]) m->_pointerType = child;
                        else if ([child isKindOfClass:[NMV2TextureReferenceType class]]) m->_textureReferenceType = child;
                        [mems addObject:m];
                    }
                }
                st->_members = [mems copy];
                result = st;
                break;
            }
            case MTLDataTypeArray: {
                NMV2ArrayType *at = [[NMV2ArrayType alloc] init];
                at->_arrayLength = node.array_length;
                at->_stride = node.array_stride;
                at->_argumentIndexStride = node.arg_index_stride;
                at->_elementType = (node.element_type_idx < built.size())
                    ? static_cast<MTLDataType>(refl.types[node.element_type_idx].data_type)
                    : MTLDataTypeNone;
                id elem = typeNode(node.element_type_idx, depth + 1u);
                if ([elem isKindOfClass:[NMV2StructType class]]) at->_elementStructType = elem;
                else if ([elem isKindOfClass:[NMV2ArrayType class]]) at->_elementArrayType = elem;
                else if ([elem isKindOfClass:[NMV2PointerType class]]) at->_elementPointerType = elem;
                else if ([elem isKindOfClass:[NMV2TextureReferenceType class]]) at->_elementTextureReferenceType = elem;
                result = at;
                break;
            }
            case MTLDataTypePointer: {
                NMV2PointerType *pt = [[NMV2PointerType alloc] init];
                pt->_access = static_cast<MTLArgumentAccess>(node.access);
                pt->_alignment = node.alignment;
                pt->_dataSize = node.data_size;
                pt->_elementIsArgumentBuffer = (node.is_argument_buffer != 0u);
                pt->_elementType = (node.element_type_idx < built.size())
                    ? static_cast<MTLDataType>(refl.types[node.element_type_idx].data_type)
                    : MTLDataTypeNone;
                id elem = typeNode(node.element_type_idx, depth + 1u);
                if ([elem isKindOfClass:[NMV2StructType class]]) pt->_elementStructType = elem;
                else if ([elem isKindOfClass:[NMV2ArrayType class]]) pt->_elementArrayType = elem;
                result = pt;
                break;
            }
            case MTLDataTypeTexture: {
                NMV2TextureReferenceType *tt = [[NMV2TextureReferenceType alloc] init];
                tt->_textureType = static_cast<MTLTextureType>(node.texture_type);
                tt->_textureDataType = static_cast<MTLDataType>(node.texture_data_type);
                tt->_access = static_cast<MTLArgumentAccess>(node.access);
                tt->_isDepthTexture = (node.is_depth_texture != 0u);
                result = tt;
                break;
            }
            default:
                break;
        }
        visiting[idx] = 0u;
        built[idx] = result;
        return result;
    }

    NSArray<NMV2Argument *> *arguments() {
        if (refl.arguments.empty()) return @[];
        NSMutableArray<NMV2Argument *> *args = [[NSMutableArray alloc] initWithCapacity:refl.arguments.size()];
        for (const auto &ra : refl.arguments) {
            NMV2Argument *a = [[NMV2Argument alloc] init];
            a->_name = [NSString stringWithUTF8String:ra.name.c_str()] ?: @"";
            a->_type = static_cast<MTLArgumentType>(ra.type);
            a->_access = static_cast<MTLArgumentAccess>(ra.access);
            a->_index = ra.index;
            a->_active = ra.active ? YES : NO;
            a->_arrayLength = ra.array_length;
            a->_bufferAlignment = ra.buffer_alignment;
            a->_bufferDataSize = ra.buffer_data_size;
            a->_bufferDataType = static_cast<MTLDataType>(ra.buffer_data_type);
            id bt = typeNode(ra.buffer_type_idx, 0u);
            if ([bt isKindOfClass:[NMV2StructType class]]) a->_bufferStructType = bt;
            id pt = typeNode(ra.pointer_type_idx, 0u);
            if ([pt isKindOfClass:[NMV2PointerType class]]) a->_bufferPointerType = pt;
            a->_threadgroupMemoryAlignment = ra.threadgroup_alignment;
            a->_threadgroupMemoryDataSize = ra.threadgroup_data_size;
            a->_textureType = static_cast<MTLTextureType>(ra.texture_type);
            a->_textureDataType = static_cast<MTLDataType>(ra.texture_data_type);
            a->_isDepthTexture = ra.is_depth_texture ? YES : NO;
            [args addObject:a];
        }
        return [args copy];
    }
};

@interface NMV2Library : NMV2Object {
@public
    std::shared_ptr<NmMaliLibrary> _impl;
    std::shared_ptr<const NmV2MtlbFastIndex> _mtlbIndex;
}
- (NSArray<NSString *> *)functionNames;
- (id)newFunctionWithName:(NSString *)functionName;
- (id)newFunctionWithName:(NSString *)name
           constantValues:(MTLFunctionConstantValues *)constantValues
                    error:(NSError **)error;
- (void)newFunctionWithName:(NSString *)name
             constantValues:(MTLFunctionConstantValues *)constantValues
          completionHandler:(void (^)(id<MTLFunction>, NSError *))completionHandler;
- (id)newFunctionWithDescriptor:(MTLFunctionDescriptor *)descriptor error:(NSError **)error;
- (void)newFunctionWithDescriptor:(MTLFunctionDescriptor *)descriptor
                completionHandler:(void (^)(id<MTLFunction>, NSError *))completionHandler;
- (MTLLibraryType)type;
- (NSArray<NSString *> *)externFunctionNames;
@end

@interface NMV2Function : NMV2Object {
@public
    std::shared_ptr<NmMaliFunction> _impl;
    MTLFunctionType _functionType;
    NSString *_sourceName;
    NSString *_displayName;
    NMV2Library *_libraryObj;
    NSData *_bitCodeHashData;
    BOOL _stitchReflectionParsed;
    NSArray *_stitchArguments;
    id _stitchReturnType;
    BOOL _hasAirReflectionArguments;
    NSArray<NMV2Argument *> *_airReflectionArguments;
}
- (NSString *)name;
- (MTLFunctionType)functionType;
- (NSArray *)vertexAttributes;
- (NSArray *)stageInputAttributes;
- (NSDictionary *)functionConstantsDictionary;
- (MTLPatchType)patchType;
- (NSInteger)patchControlPointCount;
- (MTLFunctionOptions)options;
- (const void *)bitCodeHash;
- (NSArray *)arguments;
- (id)returnType;
- (NSArray *)bindings;
- (NSArray *)importedLibraries;
- (NSArray *)importedSymbols;
- (NSArray *)relocations;
- (void)setRelocations:(NSArray *)relocations;
- (NSString *)filePath;
- (NSString *)unpackedFilePath;
- (NSInteger)lineNumber;
- (NSUInteger)renderTargetArrayIndexType;
- (NSArray<NMV2Argument *> *)_airReflectionArguments;
- (id)reflectionWithOptions:(MTLPipelineOption)options;
- (id<MTLArgumentEncoder>)newArgumentEncoderWithBufferIndex:(NSUInteger)bufferIndex;
- (id<MTLArgumentEncoder>)newArgumentEncoderWithBufferIndex:(NSUInteger)bufferIndex
                                                 reflection:(MTLAutoreleasedArgument *)reflection;
@end

@implementation NMV2Function
- (NSString *)name {
    if (_displayName) return _displayName;
    if (_sourceName) return _sourceName;
    return _impl ? [NSString stringWithUTF8String:_impl->export_name().c_str()] : @"";
}
- (MTLFunctionType)functionType { return _functionType; }
- (NSArray *)vertexAttributes { return @[]; }
- (NSArray *)stageInputAttributes { return @[]; }
- (NSDictionary *)functionConstantsDictionary { return @{}; }
- (MTLPatchType)patchType { return MTLPatchTypeNone; }
- (NSInteger)patchControlPointCount { return 0; }
- (MTLFunctionOptions)options { return MTLFunctionOptionNone; }
- (const void *)bitCodeHash {
    @synchronized(self) {
        if (!_bitCodeHashData) {
            /* Deterministic SHA-256 over (library AIR hash, entry name, function constants) so
             * CoreImage / RenderBox / QuartzCore internal kernel & pipeline caches actually HIT! */
            CC_SHA256_CTX ctx;
            CC_SHA256_Init(&ctx);
            static const char kTag[] = "NMV2-BCH-V1";
            CC_SHA256_Update(&ctx, kTag, sizeof(kTag) - 1u);
            const NmMaliLibrary *libPtr = (_impl && _impl->library) ? _impl->library.get()
                : ((_libraryObj && _libraryObj->_impl) ? _libraryObj->_impl.get() : nullptr);
            if (libPtr && libPtr->has_raw_air_sha256) {
                CC_SHA256_Update(&ctx, libPtr->raw_air_sha256, 32u);
            } else if (libPtr && !libPtr->raw_air_bytes.empty()) {
                uint8_t lsha[32] = {};
                nm_sha256(libPtr->raw_air_bytes.data(), libPtr->raw_air_bytes.size(), lsha);
                CC_SHA256_Update(&ctx, lsha, 32u);
            }
            const char *fnC = (_sourceName ?: [self name]).UTF8String ?: "";
            const uint32_t fnLen = static_cast<uint32_t>(strlen(fnC));
            CC_SHA256_Update(&ctx, &fnLen, sizeof(fnLen));
            if (fnLen > 0u) CC_SHA256_Update(&ctx, fnC, fnLen);
            if (_impl) {
                std::vector<uint32_t> fcKeys;
                fcKeys.reserve(_impl->func_constants.size());
                for (const auto &kv : _impl->func_constants) fcKeys.push_back(kv.first);
                std::sort(fcKeys.begin(), fcKeys.end());
                const uint32_t nFc = static_cast<uint32_t>(fcKeys.size());
                CC_SHA256_Update(&ctx, &nFc, sizeof(nFc));
                for (uint32_t k : fcKeys) {
                    const auto &fc = _impl->func_constants.at(k);
                    CC_SHA256_Update(&ctx, &fc.index, sizeof(fc.index));
                    CC_SHA256_Update(&ctx, &fc.type, sizeof(fc.type));
                    CC_SHA256_Update(&ctx, &fc.size, sizeof(fc.size));
                    CC_SHA256_Update(&ctx, fc.data, sizeof(fc.data));
                }
                std::vector<size_t> nfcIdx(_impl->named_func_constants.size());
                for (size_t i = 0u; i < nfcIdx.size(); ++i) nfcIdx[i] = i;
                std::sort(nfcIdx.begin(), nfcIdx.end(), [&](size_t a, size_t b) {
                    return _impl->named_func_constants[a].name < _impl->named_func_constants[b].name;
                });
                const uint32_t nNfc = static_cast<uint32_t>(nfcIdx.size());
                CC_SHA256_Update(&ctx, &nNfc, sizeof(nNfc));
                for (size_t idx : nfcIdx) {
                    const auto &nfc = _impl->named_func_constants[idx];
                    const uint32_t nl = static_cast<uint32_t>(nfc.name.size());
                    CC_SHA256_Update(&ctx, &nl, sizeof(nl));
                    if (nl > 0u) CC_SHA256_Update(&ctx, nfc.name.data(), nl);
                    CC_SHA256_Update(&ctx, &nfc.binding.type, sizeof(nfc.binding.type));
                    CC_SHA256_Update(&ctx, &nfc.binding.size, sizeof(nfc.binding.size));
                    CC_SHA256_Update(&ctx, nfc.binding.data, sizeof(nfc.binding.data));
                }
            }
            NSMutableData *digest = [NSMutableData dataWithLength:CC_SHA256_DIGEST_LENGTH];
            CC_SHA256_Final(static_cast<unsigned char *>(digest.mutableBytes), &ctx);
            _bitCodeHashData = digest;
        }
        return _bitCodeHashData.bytes;
    }
}
- (id<MTLArgumentEncoder>)newArgumentEncoderWithBufferIndex:(NSUInteger)bufferIndex {
    if (bufferIndex > UINT32_MAX || !_impl || !_impl->library || _impl->library->raw_air_bytes.empty()) {
        return nil;
    }
    const auto &raw = _impl->library->raw_air_bytes;
    NmMaliInspectedArgBuf inspected{};
    std::string err;
    if (!nm_mali_inspect_argument_buffer(raw.data(), raw.size(), _impl->entry_name,
                                         static_cast<uint32_t>(bufferIndex),
                                         _impl->func_constants, _impl->named_func_constants,
                                         inspected, err) ||
        inspected.layouts.empty()) {
        return nil;
    }
    auto table = std::make_shared<NMV2ArgBufTable>();
    table->layouts = std::move(inspected.layouts);
    table->slots = std::move(inspected.slots);
    return (id<MTLArgumentEncoder>)[NMV2ArgumentEncoder _encoderWithDevice:self.device
                                                                     table:std::move(table)
                                                               layoutIndex:0u];
}
- (id<MTLArgumentEncoder>)newArgumentEncoderWithBufferIndex:(NSUInteger)bufferIndex
                                                 reflection:(MTLAutoreleasedArgument *)reflection {
    if (reflection) *reflection = nil;
    return [self newArgumentEncoderWithBufferIndex:bufferIndex];
}
- (NSUInteger)renderTargetArrayIndexType { return 0u; }
- (NSArray *)bindings { return @[]; }
- (NSArray *)importedLibraries { return @[]; }
- (NSArray *)importedSymbols { return @[]; }
- (NSArray *)relocations { return @[]; }
- (void)setRelocations:(NSArray *)relocations { (void)relocations; }
- (NSString *)filePath { return nil; }
- (NSString *)unpackedFilePath { return nil; }
- (NSInteger)lineNumber { return 0; }
- (void)_ensureStitchReflection {
    @synchronized(self) {
        if (_stitchReflectionParsed) return;
        _stitchReflectionParsed = YES;
        const NmMaliLibrary *libPtr = (_impl && _impl->library) ? _impl->library.get()
            : ((_libraryObj && _libraryObj->_impl) ? _libraryObj->_impl.get() : nullptr);
        const char *fnName = (_sourceName ?: [self name]).UTF8String;
        if (!libPtr || libPtr->raw_air_bytes.empty() || !fnName || !fnName[0]) return;

        struct NmV2StitchReflEntry {
            NSArray *args;
            id ret;
        };
        static std::mutex sStitchReflMu;
        static std::unordered_map<std::string, NmV2StitchReflEntry> sStitchReflCache;
        std::string cacheKey;
        if (libPtr->has_raw_air_sha256) {
            cacheKey.assign(reinterpret_cast<const char *>(libPtr->raw_air_sha256), 32u);
            cacheKey.push_back('\0');
            cacheKey.append(fnName);
            std::lock_guard<std::mutex> lk(sStitchReflMu);
            auto it = sStitchReflCache.find(cacheKey);
            if (it != sStitchReflCache.end()) {
                _stitchArguments = it->second.args;
                _stitchReturnType = it->second.ret;
                return;
            }
        }
        const uint64_t rt0 = nmv2NowUs();
        auto idx = (_libraryObj && _libraryObj->_mtlbIndex)
            ? _libraryObj->_mtlbIndex
            : nmv2GetMtlbFastIndex(libPtr);
        NSArray *args = nil;
        id ret = nil;
        nmv2ParseAirrFunctionReflection(libPtr->raw_air_bytes.data(), libPtr->raw_air_bytes.size(),
                                        idx.get(), fnName, &args, &ret);
        gProfReflUs.fetch_add(nmv2NowUs() - rt0, std::memory_order_relaxed);
        _stitchArguments = args;
        _stitchReturnType = ret;
        if (!cacheKey.empty()) {
            std::lock_guard<std::mutex> lk(sStitchReflMu);
            if (sStitchReflCache.size() >= 512u) sStitchReflCache.clear();
            sStitchReflCache[cacheKey] = NmV2StitchReflEntry{args, ret};
        }
    }
}
- (NSArray *)arguments {
    [self _ensureStitchReflection];
    return _stitchArguments ?: @[];
}
- (id)returnType {
    [self _ensureStitchReflection];
    return _stitchReturnType;
}
- (NSArray<NMV2Argument *> *)_airReflectionArguments {
    @synchronized(self) {
        if (_hasAirReflectionArguments) return _airReflectionArguments ?: @[];
    }
    static std::mutex sAirReflMu;
    static std::unordered_map<std::string, NSArray<NMV2Argument *> *> sAirReflCache;
    std::string cacheKey;
    if (const void *bch = [self bitCodeHash]) {
        cacheKey.assign(static_cast<const char *>(bch), CC_SHA256_DIGEST_LENGTH);
        std::lock_guard<std::mutex> lk(sAirReflMu);
        auto it = sAirReflCache.find(cacheKey);
        if (it != sAirReflCache.end() && it->second) {
            @synchronized(self) {
                if (!_hasAirReflectionArguments) {
                    _airReflectionArguments = it->second;
                    _hasAirReflectionArguments = YES;
                }
                return _airReflectionArguments ?: @[];
            }
        }
    }
    const uint64_t rt0 = nmv2NowUs();
    NSArray<NMV2Argument *> *built = @[];
    if (_impl && _impl->library && !_impl->library->raw_air_bytes.empty()) {
        const auto &raw = _impl->library->raw_air_bytes;
        NmMaliInspectedReflection inspected{};
        std::string err;
        if (nm_mali_inspect_function_reflection(raw.data(), raw.size(), _impl->entry_name,
                                                _impl->func_constants, _impl->named_func_constants,
                                                inspected, err)) {
            built = NMV2ReflectionObjectBuilder(inspected).arguments();
        }
    }
    gProfReflUs.fetch_add(nmv2NowUs() - rt0, std::memory_order_relaxed);
    if (!cacheKey.empty()) {
        std::lock_guard<std::mutex> lk(sAirReflMu);
        if (sAirReflCache.size() >= 512u) sAirReflCache.clear();
        sAirReflCache[cacheKey] = built;
    }
    @synchronized(self) {
        if (!_hasAirReflectionArguments) {
            _airReflectionArguments = built;
            _hasAirReflectionArguments = YES;
        }
        return _airReflectionArguments ?: @[];
    }
}
- (id)reflectionWithOptions:(MTLPipelineOption)options {
    (void)options;
    NMV2FunctionReflection *refl = [[NMV2FunctionReflection alloc] init];
    refl->_bindings = [self _airReflectionArguments];
    return refl;
}
@end

static MTLFunctionType airStageToMtlFunctionType(uint32_t stage) {
    switch (stage) {
    case NM_AIR_STAGE_VERTEX:   return MTLFunctionTypeVertex;
    case NM_AIR_STAGE_FRAGMENT: return MTLFunctionTypeFragment;
    case NM_AIR_STAGE_COMPUTE:  return MTLFunctionTypeKernel;
    case NM_AIR_STAGE_VISIBLE:  return MTLFunctionTypeVisible;
    default:                    return MTLFunctionTypeKernel;
    }
}

@implementation NMV2Library
- (NSArray<NSString *> *)functionNames {
    if (!_impl) return @[];
    /* Match Apple Metal & V1 NativeBridgeMetalFrontend (coreimage_host.mm:37):
     * CoreImage kernel libraries (MTLB file_type == 1) and TYPE 5 external functions
     * are exposed ONLY via externFunctionNames, NEVER functionNames! */
    if (_mtlbIndex && _mtlbIndex->valid) {
        NSMutableArray<NSString *> *arr = [NSMutableArray arrayWithCapacity:_mtlbIndex->public_names.size()];
        for (const auto &ename : _mtlbIndex->public_names) {
            if (NSString *s = [NSString stringWithUTF8String:ename.c_str()]) [arr addObject:s];
        }
        return arr;
    }
    auto names = _impl->function_names();
    NSMutableArray<NSString *> *arr = [NSMutableArray arrayWithCapacity:names.size()];
    for (const auto &n : names) {
        if (NSString *s = [NSString stringWithUTF8String:n.c_str()]) [arr addObject:s];
    }
    return arr;
}
- (id)newFunctionWithName:(NSString *)functionName {
    return [self newFunctionWithName:functionName constantValues:nil error:nullptr];
}
- (id)newFunctionWithName:(NSString *)name
           constantValues:(MTLFunctionConstantValues *)constantValues
                    error:(NSError **)error {
    if (!_impl || !name || !name.UTF8String) {
        if (error) *error = nmv2Error("newFunctionWithName: invalid argument", MTLLibraryErrorFunctionNotFound, MTLLibraryErrorDomain);
        return nil;
    }
    const uint64_t et0 = nmv2NowUs();
    if (nmv2IsCiStitchableKernel(_mtlbIndex.get(), name.UTF8String)) {
        NMV2Function *obj = [[NMV2Function alloc] init];
        obj.device = self.device;
        obj->_sourceName = [name copy];
        obj->_libraryObj = self;
        obj->_functionType = static_cast<MTLFunctionType>(4); /* stitchable CI kernel */
        if (error) *error = nil;
        gProfEncUs.fetch_add(nmv2NowUs() - et0, std::memory_order_relaxed);
        return obj;
    }
    std::unordered_map<uint32_t, nm::air::FuncConstBinding> bindings;
    std::vector<NmNamedFuncConst> namedBindings;
    if (constantValues &&
        methodABI(constantValues, @selector(newIndexedConstantArray), "@16@0:8") &&
        methodABI(constantValues, @selector(newNamedConstantArray), "@16@0:8")) {
        MTLFunctionConstantValues *snapshot = [constantValues copy];
        NSArray *indexed = [snapshot newIndexedConstantArray];
        for (id val in indexed) {
            if (!methodABI(val, @selector(dataType), "Q16@0:8") ||
                !methodABI(val, @selector(data), "^v16@0:8") ||
                !methodABI(val, @selector(index), "Q16@0:8")) {
                continue;
            }
            id<NMV2PrivateConstantValue> v = val;
            uint32_t bytes = 0u;
            uint32_t airType = mtlDataTypeToAirFcType(v.dataType, bytes);
            if (bytes > 0u && bytes <= sizeof(nm::air::FuncConstBinding::data) && v.data != nullptr) {
                nm::air::FuncConstBinding b{};
                b.index = static_cast<uint32_t>(v.index);
                b.type = airType;
                b.size = bytes;
                memcpy(b.data, v.data, bytes);
                bindings[b.index] = b;
            }
        }
        NSArray *named = [snapshot newNamedConstantArray];
        for (id val in named) {
            if (!methodABI(val, @selector(dataType), "Q16@0:8") ||
                !methodABI(val, @selector(data), "^v16@0:8") ||
                !methodABI(val, @selector(name), "@16@0:8")) {
                continue;
            }
            id<NMV2PrivateConstantValue> v = val;
            NSString *cname = v.name;
            uint32_t bytes = 0u;
            uint32_t airType = mtlDataTypeToAirFcType(v.dataType, bytes);
            if (cname && cname.UTF8String && bytes > 0u &&
                bytes <= sizeof(nm::air::FuncConstBinding::data) && v.data != nullptr) {
                NmNamedFuncConst nfc{};
                nfc.name = cname.UTF8String;
                nfc.binding.index = 0u;
                nfc.binding.type = airType;
                nfc.binding.size = bytes;
                memcpy(nfc.binding.data, v.data, bytes);
                namedBindings.push_back(std::move(nfc));
            }
        }
    }

    std::string err;
    auto fn = _impl->new_function_with_constants(name.UTF8String, bindings, err, namedBindings);
    gProfEncUs.fetch_add(nmv2NowUs() - et0, std::memory_order_relaxed);
    if (!fn) {
        /* CoreImage routinely probes multiple .metallib libraries (e.g. _asgDownV / _asgDownH);
         * normal MTLLibraryErrorFunctionNotFound misses are NOT driver errors! */
        if (gDiagLink.port != 0u && err.find("function not found") == std::string::npos) {
            static std::atomic<uint32_t> sFnErr{0u};
            if (sFnErr.fetch_add(1u) < 4u) {
                char msg[64];
                snprintf(msg, sizeof(msg), "V2_ERR fn %.50s", name.UTF8String ?: "?");
                gDiagLink.streamText(msg, 0x7ffeu);
            }
        }
        if (error) *error = nmv2Error(err, MTLLibraryErrorFunctionNotFound, MTLLibraryErrorDomain);
        return nil;
    }
    NMV2Function *obj = [[NMV2Function alloc] init];
    obj.device = self.device;
    obj->_impl = std::move(fn);
    obj->_sourceName = [name copy];
    obj->_libraryObj = self;
    obj->_functionType = airStageToMtlFunctionType(obj->_impl->stage);
    if (error) *error = nil;
    return obj;
}
- (void)newFunctionWithName:(NSString *)name
             constantValues:(MTLFunctionConstantValues *)constantValues
          completionHandler:(void (^)(id<MTLFunction>, NSError *))completionHandler {
    NSError *err = nil;
    id fn = [self newFunctionWithName:name constantValues:constantValues error:&err];
    if (completionHandler) completionHandler(fn, err);
}
- (id)newFunctionWithDescriptor:(MTLFunctionDescriptor *)descriptor error:(NSError **)error {
    if (!descriptor) {
        if (error) *error = nmv2Error("newFunctionWithDescriptor: nil descriptor");
        return nil;
    }
    NMV2Function *fn = [self newFunctionWithName:descriptor.name constantValues:descriptor.constantValues error:error];
    if (!fn) return nil;
    if (descriptor.specializedName.length > 0u) {
        fn->_displayName = [descriptor.specializedName copy];
        if (fn->_impl && descriptor.specializedName.UTF8String) {
            fn->_impl->specialized_name = descriptor.specializedName.UTF8String;
        }
    }
    return fn;
}
- (void)newFunctionWithDescriptor:(MTLFunctionDescriptor *)descriptor
                completionHandler:(void (^)(id<MTLFunction>, NSError *))completionHandler {
    NSError *err = nil;
    id fn = [self newFunctionWithDescriptor:descriptor error:&err];
    if (completionHandler) completionHandler(fn, err);
}
- (MTLLibraryType)type { return MTLLibraryTypeExecutable; }
- (NSArray<NSString *> *)externFunctionNames {
    if (!_mtlbIndex || !_mtlbIndex->valid) return @[];
    NSMutableArray<NSString *> *names = [NSMutableArray arrayWithCapacity:_mtlbIndex->extern_names.size()];
    for (const auto &ename : _mtlbIndex->extern_names) {
        if (NSString *s = [NSString stringWithUTF8String:ename.c_str()]) [names addObject:s];
    }
    return names;
}
@end

@interface NMV2BinaryArchive : NMV2Object {
@public
    NSURL *_sourceURL;
}
- (NSUInteger)options;
- (BOOL)addComputePipelineFunctionsWithDescriptor:(MTLComputePipelineDescriptor *)descriptor error:(NSError **)error;
- (BOOL)addRenderPipelineFunctionsWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor error:(NSError **)error;
- (BOOL)addTileRenderPipelineFunctionsWithDescriptor:(MTLTileRenderPipelineDescriptor *)descriptor error:(NSError **)error;
- (BOOL)serializeToURL:(NSURL *)url error:(NSError **)error;
@end

@implementation NMV2BinaryArchive
- (NSUInteger)options { return 0u; }
- (BOOL)addComputePipelineFunctionsWithDescriptor:(MTLComputePipelineDescriptor *)descriptor error:(NSError **)error {
    if (!self.device || !descriptor) {
        if (error) *error = nmv2Error("binary archive: nil compute descriptor");
        return NO;
    }
    id pso = [(id<MTLDevice>)self.device newComputePipelineStateWithDescriptor:descriptor
                                                                       options:MTLPipelineOptionNone
                                                                    reflection:nullptr
                                                                         error:error];
    if (!pso) return NO;
    if (error) *error = nil;
    return YES;
}
- (BOOL)addRenderPipelineFunctionsWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor error:(NSError **)error {
    if (!self.device || !descriptor) {
        if (error) *error = nmv2Error("binary archive: nil render descriptor");
        return NO;
    }
    id pso = [(id<MTLDevice>)self.device newRenderPipelineStateWithDescriptor:descriptor error:error];
    if (!pso) return NO;
    if (error) *error = nil;
    return YES;
}
- (BOOL)addTileRenderPipelineFunctionsWithDescriptor:(MTLTileRenderPipelineDescriptor *)descriptor error:(NSError **)error {
    (void)descriptor;
    if (error) *error = nil;
    return YES;
}
- (BOOL)serializeToURL:(NSURL *)url error:(NSError **)error {
    NSURL *fileURL = nmv2NormalizeMetalFileURL(url);
    if (!fileURL) {
        if (error) *error = nmv2Error("binary archive serializeToURL: file URL required");
        return NO;
    }
    static const char kStub[16] = {'N','M','V','2','B','A','R','C', 1, 0, 0, 0, 0, 0, 0, 0};
    NSData *payload = [NSData dataWithBytes:kStub length:sizeof(kStub)];
    BOOL ok = [payload writeToURL:fileURL options:NSDataWritingAtomic error:error];
    return ok;
}
@end

@interface NMV2ComputePipelineState : NMV2Object {
@public
    std::shared_ptr<NmMaliComputePipeline> _impl;
    NMV2Function *_function;
}
- (NSUInteger)maxTotalThreadsPerThreadgroup;
- (NSUInteger)threadExecutionWidth;
- (NSUInteger)staticThreadgroupMemoryLength;
- (BOOL)supportIndirectCommandBuffers;
- (MTLComputePipelineReflection *)reflection;
@end

@implementation NMV2ComputePipelineState
- (NSUInteger)maxTotalThreadsPerThreadgroup { return _impl ? _impl->max_total_threads_per_tg() : 1024u; }
- (NSUInteger)threadExecutionWidth { return _impl ? _impl->thread_execution_width() : 16u; }
- (NSUInteger)staticThreadgroupMemoryLength { return _impl && _impl->cs ? _impl->cs->desc.wls_size_bytes : 0u; }
- (BOOL)supportIndirectCommandBuffers { return NO; }
- (MTLComputePipelineReflection *)reflection {
    NMV2ComputePipelineReflection *refl = [[NMV2ComputePipelineReflection alloc] init];
    refl->_arguments = _function ? [_function _airReflectionArguments] : @[];
    return refl;
}
@end

@interface NMV2RenderPipelineState : NMV2Object {
@public
    std::shared_ptr<NmMaliRenderPipeline> _impl;
    NMV2Function *_vertexFunction;
    NMV2Function *_fragmentFunction;
}
- (BOOL)supportIndirectCommandBuffers;
- (NSUInteger)maxTotalThreadsPerThreadgroup;
- (MTLRenderPipelineReflection *)reflection;
- (NSData *)newVertexShaderDebugInfo;
- (NSData *)newFragmentShaderDebugInfo;
@end

@implementation NMV2RenderPipelineState
- (BOOL)supportIndirectCommandBuffers { return NO; }
- (NSUInteger)maxTotalThreadsPerThreadgroup { return 1024u; }
- (MTLRenderPipelineReflection *)reflection {
    NMV2RenderPipelineReflection *refl = [[NMV2RenderPipelineReflection alloc] init];
    refl->_vertexArguments = _vertexFunction ? [_vertexFunction _airReflectionArguments] : @[];
    refl->_fragmentArguments = _fragmentFunction ? [_fragmentFunction _airReflectionArguments] : @[];
    return refl;
}
- (NSData *)newVertexShaderDebugInfo { return nil; }
- (NSData *)newFragmentShaderDebugInfo { return nil; }
@end

/* ---------------- Command Encoders ---------------- */

@interface NMV2ComputeCommandEncoder : NMV2Object {
@public
    std::unique_ptr<NmMaliComputeEncoder> _impl;
}
- (void)setComputePipelineState:(id)state;
- (void)setBuffer:(id)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index;
- (void)setBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index;
- (void)setBuffers:(const id *)buffers offsets:(const NSUInteger *)offsets withRange:(NSRange)range;
- (void)setBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index;
- (void)setTexture:(id)texture atIndex:(NSUInteger)index;
- (void)setTextures:(const id *)textures withRange:(NSRange)range;
- (void)setSamplerState:(id)sampler atIndex:(NSUInteger)index;
- (void)setSamplerState:(id)sampler lodMinClamp:(float)lodMinClamp lodMaxClamp:(float)lodMaxClamp atIndex:(NSUInteger)index;
- (void)setSamplerStates:(const id *)samplers withRange:(NSRange)range;
- (void)setSamplerStates:(const id *)samplers lodMinClamps:(const float *)lodMinClamps lodMaxClamps:(const float *)lodMaxClamps withRange:(NSRange)range;
- (MTLDispatchType)dispatchType;
- (void)setThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index;
- (void)useResource:(id)resource usage:(MTLResourceUsage)usage;
- (void)useResources:(const id *)resources count:(NSUInteger)count usage:(MTLResourceUsage)usage;
- (void)useHeap:(id)heap;
- (void)memoryBarrierWithScope:(MTLBarrierScope)scope;
- (void)memoryBarrierWithResources:(const id *)resources count:(NSUInteger)count;
- (void)updateFence:(id)fence;
- (void)waitForFence:(id)fence;
- (void)dispatchThreadgroups:(MTLSize)threadgroupsPerGrid
       threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup;
- (void)dispatchThreadgroupsWithIndirectBuffer:(id)indirectBuffer
                          indirectBufferOffset:(NSUInteger)indirectBufferOffset
                         threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup;
- (void)dispatchThreads:(MTLSize)threadsPerGrid
  threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup;
- (void)endEncoding;
@end

@implementation NMV2ComputeCommandEncoder
- (void)setComputePipelineState:(id)state {
    if (_impl && [state isKindOfClass:[NMV2ComputePipelineState class]]) {
        _impl->set_pipeline(((NMV2ComputePipelineState *)state)->_impl);
    }
}
- (void)setBuffer:(id)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (_impl && [buffer isKindOfClass:[NMV2Buffer class]]) {
        _impl->set_buffer(((NMV2Buffer *)buffer)->_impl, offset, static_cast<uint32_t>(index));
    }
}
- (void)setBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (_impl) _impl->set_buffer_offset(offset, static_cast<uint32_t>(index));
}
- (void)setBuffers:(const id *)buffers offsets:(const NSUInteger *)offsets withRange:(NSRange)range {
    if (!buffers || !offsets) return;
    for (NSUInteger i = 0; i < range.length; ++i) {
        [self setBuffer:buffers[i] offset:offsets[i] atIndex:range.location + i];
    }
}
- (void)setBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    if (_impl && bytes && length > 0u) {
        _impl->set_bytes(bytes, static_cast<uint64_t>(length), static_cast<uint32_t>(index));
    }
}
- (void)setTexture:(id)texture atIndex:(NSUInteger)index {
    if (!_impl) return;
    if ([texture isKindOfClass:[NMV2Texture class]]) {
        _impl->set_texture(((NMV2Texture *)texture)->_impl, static_cast<uint32_t>(index));
    } else if (!texture) {
        _impl->set_texture(nullptr, static_cast<uint32_t>(index));
    }
}
- (void)setTextures:(const id *)textures withRange:(NSRange)range {
    if (!textures) return;
    for (NSUInteger i = 0; i < range.length; ++i) {
        [self setTexture:textures[i] atIndex:range.location + i];
    }
}
- (void)setSamplerState:(id)sampler atIndex:(NSUInteger)index {
    if (!_impl) return;
    if ([sampler isKindOfClass:[NMV2SamplerState class]]) {
        _impl->set_sampler(((NMV2SamplerState *)sampler)->_impl, static_cast<uint32_t>(index));
    } else if (!sampler) {
        _impl->set_sampler(nullptr, static_cast<uint32_t>(index));
    }
}
- (void)setSamplerState:(id)sampler lodMinClamp:(float)lodMinClamp lodMaxClamp:(float)lodMaxClamp atIndex:(NSUInteger)index {
    if (!_impl) return;
    if ([sampler isKindOfClass:[NMV2SamplerState class]]) {
        _impl->set_sampler(((NMV2SamplerState *)sampler)->_impl, lodMinClamp, lodMaxClamp, static_cast<uint32_t>(index));
    } else if (!sampler) {
        _impl->set_sampler(nullptr, static_cast<uint32_t>(index));
    }
}
- (void)setSamplerStates:(const id *)samplers withRange:(NSRange)range {
    if (!samplers) return;
    for (NSUInteger i = 0; i < range.length; ++i) {
        [self setSamplerState:samplers[i] atIndex:range.location + i];
    }
}
- (void)setSamplerStates:(const id *)samplers lodMinClamps:(const float *)lodMinClamps lodMaxClamps:(const float *)lodMaxClamps withRange:(NSRange)range {
    if (!samplers) return;
    for (NSUInteger i = 0; i < range.length; ++i) {
        if (lodMinClamps && lodMaxClamps) {
            [self setSamplerState:samplers[i] lodMinClamp:lodMinClamps[i] lodMaxClamp:lodMaxClamps[i] atIndex:range.location + i];
        } else {
            [self setSamplerState:samplers[i] atIndex:range.location + i];
        }
    }
}
- (MTLDispatchType)dispatchType { return MTLDispatchTypeSerial; }
- (void)setThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index {
    if (_impl) {
        _impl->set_threadgroup_memory_length(static_cast<uint32_t>(length), static_cast<uint32_t>(index));
    }
}
- (void)useResource:(id)resource usage:(MTLResourceUsage)usage {
    if (!_impl || !resource) return;
    if ([resource isKindOfClass:[NMV2Texture class]]) {
        _impl->use_resource_texture(((NMV2Texture *)resource)->_impl,
                                    (usage & MTLResourceUsageRead) != 0,
                                    (usage & MTLResourceUsageWrite) != 0);
    } else if ([resource isKindOfClass:[NMV2Buffer class]]) {
        _impl->use_resource_buffer(((NMV2Buffer *)resource)->_impl);
    }
}
- (void)useResources:(const id *)resources count:(NSUInteger)count usage:(MTLResourceUsage)usage {
    if (!resources) return;
    for (NSUInteger i = 0u; i < count; ++i) [self useResource:resources[i] usage:usage];
}
- (void)useHeap:(id)heap { (void)heap; }
- (void)memoryBarrierWithScope:(MTLBarrierScope)scope { (void)scope; }
- (void)memoryBarrierWithResources:(const id *)resources count:(NSUInteger)count { (void)resources; (void)count; }
- (void)updateFence:(id)fence {
    if (_impl && [fence isKindOfClass:[NMV2Fence class]]) _impl->update_fence(((NMV2Fence *)fence)->_impl);
}
- (void)waitForFence:(id)fence {
    if (_impl && [fence isKindOfClass:[NMV2Fence class]]) _impl->wait_for_fence(((NMV2Fence *)fence)->_impl);
}
- (void)dispatchThreadgroups:(MTLSize)threadgroupsPerGrid
       threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
    if (_impl) {
        _impl->dispatch_threadgroups(static_cast<uint32_t>(threadgroupsPerGrid.width),
                                     static_cast<uint32_t>(threadgroupsPerGrid.height),
                                     static_cast<uint32_t>(threadgroupsPerGrid.depth),
                                     static_cast<uint32_t>(threadsPerThreadgroup.width),
                                     static_cast<uint32_t>(threadsPerThreadgroup.height),
                                     static_cast<uint32_t>(threadsPerThreadgroup.depth));
    }
}
- (void)dispatchThreadgroupsWithIndirectBuffer:(id)indirectBuffer
                          indirectBufferOffset:(NSUInteger)indirectBufferOffset
                         threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
    if (_impl && [indirectBuffer isKindOfClass:[NMV2Buffer class]]) {
        _impl->dispatch_threadgroups_indirect(
            ((NMV2Buffer *)indirectBuffer)->_impl,
            static_cast<uint64_t>(indirectBufferOffset),
            static_cast<uint32_t>(threadsPerThreadgroup.width),
            static_cast<uint32_t>(threadsPerThreadgroup.height),
            static_cast<uint32_t>(threadsPerThreadgroup.depth));
    }
}
- (void)dispatchThreads:(MTLSize)threadsPerGrid
  threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
    if (!_impl) return;
    _impl->dispatch_threads(static_cast<uint32_t>(threadsPerGrid.width),
                            static_cast<uint32_t>(threadsPerGrid.height),
                            static_cast<uint32_t>(threadsPerGrid.depth),
                            static_cast<uint32_t>(threadsPerThreadgroup.width),
                            static_cast<uint32_t>(threadsPerThreadgroup.height),
                            static_cast<uint32_t>(threadsPerThreadgroup.depth));
}
- (void)endEncoding {
    if (_impl) _impl->end_encoding();
}
@end

@interface NMV2RenderCommandEncoder : NMV2Object {
@public
    std::unique_ptr<NmMaliRenderEncoder> _impl;
    NMV2CommandBuffer *_cmdBuf;
    bool _cullFront;
    bool _cullBack;
    bool _frontCW;
    float _alphaTestRef;
}
- (void)setRenderPipelineState:(id)pipelineState;
- (void)setDepthStencilState:(id)depthStencilState;
- (void)setStencilReferenceValue:(uint32_t)referenceValue;
- (void)setStencilFrontReferenceValue:(uint32_t)frontReferenceValue backReferenceValue:(uint32_t)backReferenceValue;
- (void)setCullMode:(MTLCullMode)cullMode;
- (void)setFrontFacingWinding:(MTLWinding)frontFacingWinding;
- (void)setDepthClipMode:(MTLDepthClipMode)depthClipMode;
- (void)setDepthBias:(float)depthBias slopeScale:(float)slopeScale clamp:(float)clamp;
- (void)setTriangleFillMode:(MTLTriangleFillMode)fillMode;
- (void)setViewport:(MTLViewport)viewport;
- (void)setViewports:(const MTLViewport *)viewports count:(NSUInteger)count;
- (void)setScissorRect:(MTLScissorRect)rect;
- (void)setScissorRects:(const MTLScissorRect *)scissorRects count:(NSUInteger)count;
- (void)setBlendColorRed:(float)red green:(float)green blue:(float)blue alpha:(float)alpha;
- (void)setVertexBuffer:(id)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index;
- (void)setVertexBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index;
- (void)setVertexBuffers:(const id *)buffers offsets:(const NSUInteger *)offsets withRange:(NSRange)range;
- (void)setVertexBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index;
- (void)setVertexTexture:(id)texture atIndex:(NSUInteger)index;
- (void)setVertexTextures:(const id *)textures withRange:(NSRange)range;
- (void)setVertexSamplerState:(id)sampler atIndex:(NSUInteger)index;
- (void)setVertexSamplerState:(id)sampler lodMinClamp:(float)lodMinClamp lodMaxClamp:(float)lodMaxClamp atIndex:(NSUInteger)index;
- (void)setVertexSamplerStates:(const id *)samplers withRange:(NSRange)range;
- (void)setVertexSamplerStates:(const id *)samplers lodMinClamps:(const float *)lodMinClamps lodMaxClamps:(const float *)lodMaxClamps withRange:(NSRange)range;
- (void)setFragmentBuffer:(id)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index;
- (void)setFragmentBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index;
- (void)setFragmentBuffers:(const id *)buffers offsets:(const NSUInteger *)offsets withRange:(NSRange)range;
- (void)setFragmentBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index;
- (void)setFragmentTexture:(id)texture atIndex:(NSUInteger)index;
- (void)setFragmentTextures:(const id *)textures withRange:(NSRange)range;
- (void)setFragmentSamplerState:(id)sampler atIndex:(NSUInteger)index;
- (void)setFragmentSamplerState:(id)sampler lodMinClamp:(float)lodMinClamp lodMaxClamp:(float)lodMaxClamp atIndex:(NSUInteger)index;
- (void)setFragmentSamplerStates:(const id *)samplers withRange:(NSRange)range;
- (void)setFragmentSamplerStates:(const id *)samplers lodMinClamps:(const float *)lodMinClamps lodMaxClamps:(const float *)lodMaxClamps withRange:(NSRange)range;
- (void)setVisibilityResultMode:(MTLVisibilityResultMode)mode offset:(NSUInteger)offset;
- (void)setColorStoreAction:(MTLStoreAction)storeAction atIndex:(NSUInteger)colorAttachmentIndex;
- (void)setColorStoreActionOptions:(MTLStoreActionOptions)storeActionOptions atIndex:(NSUInteger)colorAttachmentIndex;
- (void)setDepthStoreAction:(MTLStoreAction)storeAction;
- (void)setDepthStoreActionOptions:(MTLStoreActionOptions)storeActionOptions;
- (void)setStencilStoreAction:(MTLStoreAction)storeAction;
- (void)setStencilStoreActionOptions:(MTLStoreActionOptions)storeActionOptions;
- (void)setColorResolveTexture:(id<MTLTexture>)tex slice:(NSUInteger)slice depthPlane:(NSUInteger)dp level:(NSUInteger)level atIndex:(NSUInteger)index;
- (void)setColorResolveTexture:(id<MTLTexture>)tex slice:(NSUInteger)slice depthPlane:(NSUInteger)dp level:(NSUInteger)level yInvert:(BOOL)yInvert atIndex:(NSUInteger)index;
- (void)setViewportTransformEnabled:(BOOL)enabled;
- (void)setProvokingVertexMode:(NSUInteger)mode;
- (void)setAlphaTestReferenceValue:(float)ref;
- (void)setPrimitiveRestartEnabled:(BOOL)enabled;
- (void)setDepthCleared;
- (void)setStencilCleared;
- (void)setCommandDataCorruptModeSPI:(NSUInteger)mode;
- (void)useResource:(id)resource usage:(MTLResourceUsage)usage;
- (void)useResource:(id)resource usage:(MTLResourceUsage)usage stages:(MTLRenderStages)stages;
- (void)useResources:(const id *)resources count:(NSUInteger)count usage:(MTLResourceUsage)usage;
- (void)useResources:(const id *)resources count:(NSUInteger)count usage:(MTLResourceUsage)usage stages:(MTLRenderStages)stages;
- (void)useHeap:(id)heap;
- (void)useHeap:(id)heap stages:(MTLRenderStages)stages;
- (void)memoryBarrierWithScope:(MTLBarrierScope)scope afterStages:(MTLRenderStages)after beforeStages:(MTLRenderStages)before;
- (void)memoryBarrierWithResources:(const id *)resources count:(NSUInteger)count afterStages:(MTLRenderStages)after beforeStages:(MTLRenderStages)before;
- (void)updateFence:(id)fence afterStages:(MTLRenderStages)stages;
- (void)waitForFence:(id)fence beforeStages:(MTLRenderStages)stages;
- (void)drawPrimitives:(MTLPrimitiveType)primitiveType vertexStart:(NSUInteger)vertexStart vertexCount:(NSUInteger)vertexCount;
- (void)drawPrimitives:(MTLPrimitiveType)primitiveType vertexStart:(NSUInteger)vertexStart vertexCount:(NSUInteger)vertexCount instanceCount:(NSUInteger)instanceCount;
- (void)drawPrimitives:(MTLPrimitiveType)primitiveType vertexStart:(NSUInteger)vertexStart vertexCount:(NSUInteger)vertexCount instanceCount:(NSUInteger)instanceCount baseInstance:(NSUInteger)baseInstance;
- (void)drawPrimitives:(MTLPrimitiveType)primitiveType indirectBuffer:(id)indirectBuffer indirectBufferOffset:(NSUInteger)indirectBufferOffset;
- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType indexCount:(NSUInteger)indexCount indexType:(MTLIndexType)indexType indexBuffer:(id)indexBuffer indexBufferOffset:(NSUInteger)indexBufferOffset;
- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType indexCount:(NSUInteger)indexCount indexType:(MTLIndexType)indexType indexBuffer:(id)indexBuffer indexBufferOffset:(NSUInteger)indexBufferOffset instanceCount:(NSUInteger)instanceCount;
- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType indexCount:(NSUInteger)indexCount indexType:(MTLIndexType)indexType indexBuffer:(id)indexBuffer indexBufferOffset:(NSUInteger)indexBufferOffset instanceCount:(NSUInteger)instanceCount baseVertex:(NSInteger)baseVertex baseInstance:(NSUInteger)baseInstance;
- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType indexType:(MTLIndexType)indexType indexBuffer:(id)indexBuffer indexBufferOffset:(NSUInteger)indexBufferOffset indirectBuffer:(id)indirectBuffer indirectBufferOffset:(NSUInteger)indirectBufferOffset;
- (void)endEncoding;
@end

@implementation NMV2RenderCommandEncoder
- (instancetype)init {
    self = [super init];
    if (self) {
        _cullFront = false;
        _cullBack = false;
        _frontCW = true; /* Metal default: MTLWindingClockwise */
    }
    return self;
}
- (void)setRenderPipelineState:(id)pipelineState {
    if (_impl && [pipelineState isKindOfClass:[NMV2RenderPipelineState class]]) {
        _impl->set_pipeline(((NMV2RenderPipelineState *)pipelineState)->_impl);
    }
}
- (void)setDepthStencilState:(id)depthStencilState {
    if (_impl && [depthStencilState isKindOfClass:[NMV2DepthStencilState class]]) {
        _impl->set_depth_stencil_state(((NMV2DepthStencilState *)depthStencilState)->_impl);
    }
}
- (void)setStencilReferenceValue:(uint32_t)referenceValue {
    if (_impl) _impl->set_stencil_reference_value(static_cast<uint8_t>(referenceValue & 0xFFu));
}
- (void)setStencilFrontReferenceValue:(uint32_t)frontReferenceValue backReferenceValue:(uint32_t)backReferenceValue {
    if (_impl) _impl->set_stencil_reference_values(static_cast<uint8_t>(frontReferenceValue & 0xFFu),
                                                   static_cast<uint8_t>(backReferenceValue & 0xFFu));
}
- (void)setCullMode:(MTLCullMode)cullMode {
    _cullFront = (cullMode == MTLCullModeFront);
    _cullBack = (cullMode == MTLCullModeBack);
    if (_impl) _impl->set_cull_mode(_cullFront, _cullBack, _frontCW);
}
- (void)setFrontFacingWinding:(MTLWinding)frontFacingWinding {
    _frontCW = (frontFacingWinding == MTLWindingClockwise);
    if (_impl) _impl->set_cull_mode(_cullFront, _cullBack, _frontCW);
}
- (void)setDepthClipMode:(MTLDepthClipMode)depthClipMode {
    if (_impl) _impl->set_depth_clip_mode(depthClipMode == MTLDepthClipModeClamp);
}
- (void)setDepthBias:(float)depthBias slopeScale:(float)slopeScale clamp:(float)clamp {
    if (_impl) _impl->set_depth_bias(depthBias, slopeScale, clamp);
}
- (void)setTriangleFillMode:(MTLTriangleFillMode)fillMode { (void)fillMode; }
- (void)setViewport:(MTLViewport)vp {
    if (_impl) {
        _impl->set_viewport(static_cast<float>(vp.originX), static_cast<float>(vp.originY),
                            static_cast<float>(vp.width), static_cast<float>(vp.height),
                            static_cast<float>(vp.znear), static_cast<float>(vp.zfar));
    }
}
- (void)setViewports:(const MTLViewport *)viewports count:(NSUInteger)count {
    if (viewports && count > 0u) [self setViewport:viewports[0]];
}
- (void)setScissorRect:(MTLScissorRect)rect {
    if (_impl) {
        _impl->set_scissor_rect(static_cast<uint32_t>(rect.x), static_cast<uint32_t>(rect.y),
                                static_cast<uint32_t>(rect.width), static_cast<uint32_t>(rect.height));
    }
}
- (void)setScissorRects:(const MTLScissorRect *)scissorRects count:(NSUInteger)count {
    if (scissorRects && count > 0u) [self setScissorRect:scissorRects[0]];
}
- (void)setBlendColorRed:(float)red green:(float)green blue:(float)blue alpha:(float)alpha {
    if (_impl) _impl->set_blend_color(red, green, blue, alpha);
}
- (void)setVertexBuffer:(id)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (!_impl) return;
    if ([buffer isKindOfClass:[NMV2Buffer class]]) {
        _impl->set_vertex_buffer(((NMV2Buffer *)buffer)->_impl, offset, static_cast<uint32_t>(index));
    } else if (!buffer) {
        _impl->set_vertex_buffer(nullptr, 0u, static_cast<uint32_t>(index));
    }
}
- (void)setVertexBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (_impl) _impl->set_vertex_buffer_offset(offset, static_cast<uint32_t>(index));
}
- (void)setVertexBuffers:(const id *)buffers offsets:(const NSUInteger *)offsets withRange:(NSRange)range {
    if (!buffers || !offsets) return;
    for (NSUInteger i = 0; i < range.length; ++i) {
        [self setVertexBuffer:buffers[i] offset:offsets[i] atIndex:range.location + i];
    }
}
- (void)setVertexBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    if (_impl && bytes && length > 0u) {
        _impl->set_vertex_bytes(bytes, static_cast<uint64_t>(length), static_cast<uint32_t>(index));
    }
}
- (void)setVertexTexture:(id)texture atIndex:(NSUInteger)index {
    if (!_impl) return;
    if ([texture isKindOfClass:[NMV2Texture class]]) {
        _impl->set_vertex_texture(((NMV2Texture *)texture)->_impl, static_cast<uint32_t>(index));
    } else if (!texture) {
        _impl->set_vertex_texture(nullptr, static_cast<uint32_t>(index));
    }
}
- (void)setVertexTextures:(const id *)textures withRange:(NSRange)range {
    if (!textures) return;
    for (NSUInteger i = 0; i < range.length; ++i) {
        [self setVertexTexture:textures[i] atIndex:range.location + i];
    }
}
- (void)setVertexSamplerState:(id)sampler atIndex:(NSUInteger)index {
    if (!_impl) return;
    if ([sampler isKindOfClass:[NMV2SamplerState class]]) {
        _impl->set_vertex_sampler(((NMV2SamplerState *)sampler)->_impl, static_cast<uint32_t>(index));
    } else if (!sampler) {
        _impl->set_vertex_sampler(nullptr, static_cast<uint32_t>(index));
    }
}
- (void)setVertexSamplerState:(id)sampler lodMinClamp:(float)lodMinClamp lodMaxClamp:(float)lodMaxClamp atIndex:(NSUInteger)index {
    if (!_impl) return;
    if ([sampler isKindOfClass:[NMV2SamplerState class]]) {
        _impl->set_vertex_sampler(((NMV2SamplerState *)sampler)->_impl, lodMinClamp, lodMaxClamp, static_cast<uint32_t>(index));
    } else if (!sampler) {
        _impl->set_vertex_sampler(nullptr, static_cast<uint32_t>(index));
    }
}
- (void)setVertexSamplerStates:(const id *)samplers withRange:(NSRange)range {
    if (!samplers) return;
    for (NSUInteger i = 0; i < range.length; ++i) {
        [self setVertexSamplerState:samplers[i] atIndex:range.location + i];
    }
}
- (void)setVertexSamplerStates:(const id *)samplers lodMinClamps:(const float *)lodMinClamps lodMaxClamps:(const float *)lodMaxClamps withRange:(NSRange)range {
    if (!samplers) return;
    for (NSUInteger i = 0; i < range.length; ++i) {
        if (lodMinClamps && lodMaxClamps) {
            [self setVertexSamplerState:samplers[i] lodMinClamp:lodMinClamps[i] lodMaxClamp:lodMaxClamps[i] atIndex:range.location + i];
        } else {
            [self setVertexSamplerState:samplers[i] atIndex:range.location + i];
        }
    }
}
- (void)setFragmentBuffer:(id)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (!_impl) return;
    if ([buffer isKindOfClass:[NMV2Buffer class]]) {
        _impl->set_fragment_buffer(((NMV2Buffer *)buffer)->_impl, offset, static_cast<uint32_t>(index));
    } else if (!buffer) {
        _impl->set_fragment_buffer(nullptr, 0u, static_cast<uint32_t>(index));
    }
}
- (void)setFragmentBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (_impl) _impl->set_fragment_buffer_offset(offset, static_cast<uint32_t>(index));
}
- (void)setFragmentBuffers:(const id *)buffers offsets:(const NSUInteger *)offsets withRange:(NSRange)range {
    if (!buffers || !offsets) return;
    for (NSUInteger i = 0; i < range.length; ++i) {
        [self setFragmentBuffer:buffers[i] offset:offsets[i] atIndex:range.location + i];
    }
}
- (void)setFragmentBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    if (_impl && bytes && length > 0u) {
        _impl->set_fragment_bytes(bytes, static_cast<uint64_t>(length), static_cast<uint32_t>(index));
    }
}
- (void)setFragmentTexture:(id)texture atIndex:(NSUInteger)index {
    if (!_impl) return;
    if ([texture isKindOfClass:[NMV2Texture class]]) {
        _impl->set_fragment_texture(((NMV2Texture *)texture)->_impl, static_cast<uint32_t>(index));
    } else if (!texture) {
        _impl->set_fragment_texture(nullptr, static_cast<uint32_t>(index));
    }
}
- (void)setFragmentTextures:(const id *)textures withRange:(NSRange)range {
    if (!textures) return;
    for (NSUInteger i = 0; i < range.length; ++i) {
        [self setFragmentTexture:textures[i] atIndex:range.location + i];
    }
}
- (void)setFragmentSamplerState:(id)sampler atIndex:(NSUInteger)index {
    if (!_impl) return;
    if ([sampler isKindOfClass:[NMV2SamplerState class]]) {
        _impl->set_fragment_sampler(((NMV2SamplerState *)sampler)->_impl, static_cast<uint32_t>(index));
    } else if (!sampler) {
        _impl->set_fragment_sampler(nullptr, static_cast<uint32_t>(index));
    }
}
- (void)setFragmentSamplerState:(id)sampler lodMinClamp:(float)lodMinClamp lodMaxClamp:(float)lodMaxClamp atIndex:(NSUInteger)index {
    if (!_impl) return;
    if ([sampler isKindOfClass:[NMV2SamplerState class]]) {
        _impl->set_fragment_sampler(((NMV2SamplerState *)sampler)->_impl, lodMinClamp, lodMaxClamp, static_cast<uint32_t>(index));
    } else if (!sampler) {
        _impl->set_fragment_sampler(nullptr, static_cast<uint32_t>(index));
    }
}
- (void)setFragmentSamplerStates:(const id *)samplers withRange:(NSRange)range {
    if (!samplers) return;
    for (NSUInteger i = 0; i < range.length; ++i) {
        [self setFragmentSamplerState:samplers[i] atIndex:range.location + i];
    }
}
- (void)setFragmentSamplerStates:(const id *)samplers lodMinClamps:(const float *)lodMinClamps lodMaxClamps:(const float *)lodMaxClamps withRange:(NSRange)range {
    if (!samplers) return;
    for (NSUInteger i = 0; i < range.length; ++i) {
        if (lodMinClamps && lodMaxClamps) {
            [self setFragmentSamplerState:samplers[i] lodMinClamp:lodMinClamps[i] lodMaxClamp:lodMaxClamps[i] atIndex:range.location + i];
        } else {
            [self setFragmentSamplerState:samplers[i] atIndex:range.location + i];
        }
    }
}
- (void)setFragmentTexture:(id)texture atTextureIndex:(NSUInteger)texIndex samplerState:(id)sampler atSamplerIndex:(NSUInteger)sampIndex {
    [self setFragmentTexture:texture atIndex:texIndex];
    [self setFragmentSamplerState:sampler atIndex:sampIndex];
}
- (void)setLineWidth:(float)width { (void)width; }
- (void)setVisibilityResultMode:(MTLVisibilityResultMode)mode offset:(NSUInteger)offset {
    if (!_impl) return;
    const NmVisibilityResultMode nmMode = mtlVisibilityResultModeToNm(mode);
    if (nmMode == NmVisibilityResultMode::Disabled) {
        _impl->set_visibility_result_mode(NmVisibilityResultMode::Disabled, 0u);
        return;
    }
    if ((offset & 7u) != 0u) return;
    _impl->set_visibility_result_mode(nmMode, static_cast<uint64_t>(offset));
}
- (void)setColorStoreAction:(MTLStoreAction)storeAction atIndex:(NSUInteger)colorAttachmentIndex {
    if (!_impl || colorAttachmentIndex >= NM_MALI_CSF_MAX_RTS) return;
    bool store = false, resolve = false;
    if (!nmv2DecodeStoreAction(storeAction, store, resolve)) return;
    _impl->set_color_store_action(static_cast<uint32_t>(colorAttachmentIndex), store, resolve);
}
- (void)setColorStoreActionOptions:(MTLStoreActionOptions)storeActionOptions atIndex:(NSUInteger)colorAttachmentIndex {
    (void)storeActionOptions;
    (void)colorAttachmentIndex;
}
- (void)setDepthStoreAction:(MTLStoreAction)storeAction {
    if (!_impl || storeAction == MTLStoreActionUnknown) return;
    _impl->set_depth_store_action(storeAction != MTLStoreActionDontCare);
}
- (void)setDepthStoreActionOptions:(MTLStoreActionOptions)storeActionOptions {
    (void)storeActionOptions;
}
- (void)setStencilStoreAction:(MTLStoreAction)storeAction {
    if (!_impl || storeAction == MTLStoreActionUnknown) return;
    _impl->set_stencil_store_action(storeAction != MTLStoreActionDontCare);
}
- (void)setStencilStoreActionOptions:(MTLStoreActionOptions)storeActionOptions {
    (void)storeActionOptions;
}
- (void)setColorResolveTexture:(id<MTLTexture>)tex
                         slice:(NSUInteger)slice
                    depthPlane:(NSUInteger)dp
                         level:(NSUInteger)level
                       yInvert:(BOOL)yInvert
                       atIndex:(NSUInteger)index {
    (void)dp;
    if (!_impl || index >= NM_MALI_CSF_MAX_RTS) return;
    if (tex && [tex isKindOfClass:[NMV2Texture class]]) {
        _impl->set_color_resolve_texture(static_cast<uint32_t>(index),
                                         ((NMV2Texture *)tex)->_impl,
                                         static_cast<uint32_t>(level),
                                         static_cast<uint32_t>(slice),
                                         yInvert ? true : false);
    } else if (!tex) {
        _impl->set_color_resolve_texture(static_cast<uint32_t>(index), nullptr, 0u, 0u, false);
    }
}
- (void)setColorResolveTexture:(id<MTLTexture>)tex
                         slice:(NSUInteger)slice
                    depthPlane:(NSUInteger)dp
                         level:(NSUInteger)level
                       atIndex:(NSUInteger)index {
    [self setColorResolveTexture:tex
                           slice:slice
                      depthPlane:dp
                           level:level
                         yInvert:NO
                         atIndex:index];
}
- (void)setViewportTransformEnabled:(BOOL)enabled {
    if (_impl) _impl->set_viewport_transform_enabled(enabled ? true : false);
}
- (void)setProvokingVertexMode:(NSUInteger)mode {
    if (_impl) _impl->set_provoking_vertex_last(mode == 1u);
}
- (void)setAlphaTestReferenceValue:(float)ref {
    _alphaTestRef = ref;
}
- (void)setPrimitiveRestartEnabled:(BOOL)enabled {
    if (_impl) _impl->set_primitive_restart_enabled(enabled ? true : false);
}
- (void)setDepthCleared {}
- (void)setStencilCleared {}
- (void)setCommandDataCorruptModeSPI:(NSUInteger)mode { (void)mode; }
- (void)setThreadgroupMemoryLength:(NSUInteger)length offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    (void)length; (void)offset; (void)index;
}
- (void)useResource:(id)resource usage:(MTLResourceUsage)usage {
    if (!_impl || !resource) return;
    if ([resource isKindOfClass:[NMV2Texture class]]) {
        _impl->use_resource_texture(((NMV2Texture *)resource)->_impl,
                                    (usage & MTLResourceUsageRead) != 0,
                                    (usage & MTLResourceUsageWrite) != 0);
    } else if ([resource isKindOfClass:[NMV2Buffer class]]) {
        _impl->use_resource_buffer(((NMV2Buffer *)resource)->_impl);
    }
}
- (void)useResource:(id)resource usage:(MTLResourceUsage)usage stages:(MTLRenderStages)stages {
    (void)stages;
    [self useResource:resource usage:usage];
}
- (void)useResources:(const id *)resources count:(NSUInteger)count usage:(MTLResourceUsage)usage {
    if (!resources) return;
    for (NSUInteger i = 0u; i < count; ++i) [self useResource:resources[i] usage:usage];
}
- (void)useResources:(const id *)resources count:(NSUInteger)count usage:(MTLResourceUsage)usage stages:(MTLRenderStages)stages {
    (void)stages;
    [self useResources:resources count:count usage:usage];
}
- (void)useHeap:(id)heap { (void)heap; }
- (void)useHeap:(id)heap stages:(MTLRenderStages)stages { (void)heap; (void)stages; }
- (void)memoryBarrierWithScope:(MTLBarrierScope)scope afterStages:(MTLRenderStages)after beforeStages:(MTLRenderStages)before {
    (void)scope; (void)after; (void)before;
}
- (void)memoryBarrierWithResources:(const id *)resources count:(NSUInteger)count afterStages:(MTLRenderStages)after beforeStages:(MTLRenderStages)before {
    (void)resources; (void)count; (void)after; (void)before;
}
- (void)updateFence:(id)fence afterStages:(MTLRenderStages)stages {
    (void)stages;
    if (_impl && [fence isKindOfClass:[NMV2Fence class]]) _impl->update_fence(((NMV2Fence *)fence)->_impl);
}
- (void)waitForFence:(id)fence beforeStages:(MTLRenderStages)stages {
    (void)stages;
    if (_impl && [fence isKindOfClass:[NMV2Fence class]]) _impl->wait_for_fence(((NMV2Fence *)fence)->_impl);
}
- (void)drawPrimitives:(MTLPrimitiveType)primitiveType vertexStart:(NSUInteger)vertexStart vertexCount:(NSUInteger)vertexCount {
    [self drawPrimitives:primitiveType vertexStart:vertexStart vertexCount:vertexCount instanceCount:1 baseInstance:0];
}
- (void)drawPrimitives:(MTLPrimitiveType)primitiveType vertexStart:(NSUInteger)vertexStart vertexCount:(NSUInteger)vertexCount instanceCount:(NSUInteger)instanceCount {
    [self drawPrimitives:primitiveType vertexStart:vertexStart vertexCount:vertexCount instanceCount:instanceCount baseInstance:0];
}
- (void)drawPrimitives:(MTLPrimitiveType)primitiveType vertexStart:(NSUInteger)vertexStart vertexCount:(NSUInteger)vertexCount instanceCount:(NSUInteger)instanceCount baseInstance:(NSUInteger)baseInstance {
    if (_impl) {
        const uint64_t et0 = nmv2NowUs();
        _impl->draw_primitives(mtlPrimitiveToCsf(primitiveType),
                               static_cast<uint32_t>(vertexStart),
                               static_cast<uint32_t>(vertexCount),
                               static_cast<uint32_t>(instanceCount),
                               static_cast<uint32_t>(baseInstance));
        gProfEncUs.fetch_add(nmv2NowUs() - et0, std::memory_order_relaxed);
    }
}
- (void)drawPrimitives:(MTLPrimitiveType)primitiveType indirectBuffer:(id)indirectBuffer indirectBufferOffset:(NSUInteger)indirectBufferOffset {
    if (_impl && [indirectBuffer isKindOfClass:[NMV2Buffer class]]) {
        const uint64_t et0 = nmv2NowUs();
        _impl->draw_primitives_indirect(mtlPrimitiveToCsf(primitiveType),
                                        ((NMV2Buffer *)indirectBuffer)->_impl,
                                        static_cast<uint64_t>(indirectBufferOffset));
        gProfEncUs.fetch_add(nmv2NowUs() - et0, std::memory_order_relaxed);
    }
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType indexCount:(NSUInteger)indexCount indexType:(MTLIndexType)indexType indexBuffer:(id)indexBuffer indexBufferOffset:(NSUInteger)indexBufferOffset {
    [self drawIndexedPrimitives:primitiveType indexCount:indexCount indexType:indexType indexBuffer:indexBuffer indexBufferOffset:indexBufferOffset instanceCount:1 baseVertex:0 baseInstance:0];
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType indexCount:(NSUInteger)indexCount indexType:(MTLIndexType)indexType indexBuffer:(id)indexBuffer indexBufferOffset:(NSUInteger)indexBufferOffset instanceCount:(NSUInteger)instanceCount {
    [self drawIndexedPrimitives:primitiveType indexCount:indexCount indexType:indexType indexBuffer:indexBuffer indexBufferOffset:indexBufferOffset instanceCount:instanceCount baseVertex:0 baseInstance:0];
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType indexCount:(NSUInteger)indexCount indexType:(MTLIndexType)indexType indexBuffer:(id)indexBuffer indexBufferOffset:(NSUInteger)indexBufferOffset instanceCount:(NSUInteger)instanceCount baseVertex:(NSInteger)baseVertex baseInstance:(NSUInteger)baseInstance {
    if (_impl && [indexBuffer isKindOfClass:[NMV2Buffer class]]) {
        const uint64_t et0 = nmv2NowUs();
        _impl->draw_indexed_primitives(
            mtlPrimitiveToCsf(primitiveType),
            static_cast<uint32_t>(indexCount),
            mtlIndexTypeToCsf(indexType),
            ((NMV2Buffer *)indexBuffer)->_impl,
            static_cast<uint64_t>(indexBufferOffset),
            static_cast<uint32_t>(instanceCount),
            static_cast<uint32_t>(static_cast<int32_t>(baseVertex)),
            static_cast<uint32_t>(baseInstance));
        gProfEncUs.fetch_add(nmv2NowUs() - et0, std::memory_order_relaxed);
    }
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType indexType:(MTLIndexType)indexType indexBuffer:(id)indexBuffer indexBufferOffset:(NSUInteger)indexBufferOffset indirectBuffer:(id)indirectBuffer indirectBufferOffset:(NSUInteger)indirectBufferOffset {
    if (_impl && [indexBuffer isKindOfClass:[NMV2Buffer class]] && [indirectBuffer isKindOfClass:[NMV2Buffer class]]) {
        const uint64_t et0 = nmv2NowUs();
        _impl->draw_indexed_primitives_indirect(
            mtlPrimitiveToCsf(primitiveType),
            mtlIndexTypeToCsf(indexType),
            ((NMV2Buffer *)indexBuffer)->_impl,
            static_cast<uint64_t>(indexBufferOffset),
            ((NMV2Buffer *)indirectBuffer)->_impl,
            static_cast<uint64_t>(indirectBufferOffset));
        gProfEncUs.fetch_add(nmv2NowUs() - et0, std::memory_order_relaxed);
    }
}
- (void)endEncoding {
    if (_impl) _impl->end_encoding();
}
@end

@interface NMV2ParallelRenderCommandEncoder : NMV2Object {
@public
    std::unique_ptr<NmMaliParallelRenderEncoder> _impl;
    NMV2CommandBuffer *_cmdBuf;
}
- (id)renderCommandEncoder;
- (void)setColorStoreAction:(MTLStoreAction)storeAction atIndex:(NSUInteger)colorAttachmentIndex;
- (void)setColorStoreActionOptions:(MTLStoreActionOptions)storeActionOptions atIndex:(NSUInteger)colorAttachmentIndex;
- (void)setDepthStoreAction:(MTLStoreAction)storeAction;
- (void)setDepthStoreActionOptions:(MTLStoreActionOptions)storeActionOptions;
- (void)setStencilStoreAction:(MTLStoreAction)storeAction;
- (void)setStencilStoreActionOptions:(MTLStoreActionOptions)storeActionOptions;
- (void)endEncoding;
@end

@implementation NMV2ParallelRenderCommandEncoder
- (id)renderCommandEncoder {
    if (!_impl) return nil;
    auto sub = _impl->new_render_encoder();
    if (!sub) return nil;
    NMV2RenderCommandEncoder *enc = [[NMV2RenderCommandEncoder alloc] init];
    enc.device = self.device;
    enc->_cmdBuf = _cmdBuf;
    enc->_impl = std::move(sub);
    return enc;
}
- (void)setColorStoreAction:(MTLStoreAction)storeAction atIndex:(NSUInteger)colorAttachmentIndex {
    if (!_impl || colorAttachmentIndex >= NM_MALI_CSF_MAX_RTS) return;
    bool store = false, resolve = false;
    if (!nmv2DecodeStoreAction(storeAction, store, resolve)) return;
    _impl->set_color_store_action(static_cast<uint32_t>(colorAttachmentIndex), store, resolve);
}
- (void)setColorStoreActionOptions:(MTLStoreActionOptions)storeActionOptions atIndex:(NSUInteger)colorAttachmentIndex {
    (void)storeActionOptions;
    (void)colorAttachmentIndex;
}
- (void)setDepthStoreAction:(MTLStoreAction)storeAction {
    if (!_impl || storeAction == MTLStoreActionUnknown) return;
    _impl->set_depth_store_action(storeAction != MTLStoreActionDontCare);
}
- (void)setDepthStoreActionOptions:(MTLStoreActionOptions)storeActionOptions {
    (void)storeActionOptions;
}
- (void)setStencilStoreAction:(MTLStoreAction)storeAction {
    if (!_impl || storeAction == MTLStoreActionUnknown) return;
    _impl->set_stencil_store_action(storeAction != MTLStoreActionDontCare);
}
- (void)setStencilStoreActionOptions:(MTLStoreActionOptions)storeActionOptions {
    (void)storeActionOptions;
}
- (void)endEncoding {
    if (_impl) _impl->end_encoding();
}
@end

@interface NMV2BlitCommandEncoder : NMV2Object {
@public
    std::unique_ptr<NmMaliBlitEncoder> _impl;
}
- (void)copyFromBuffer:(id)sourceBuffer sourceOffset:(NSUInteger)sourceOffset toBuffer:(id)destinationBuffer destinationOffset:(NSUInteger)destinationOffset size:(NSUInteger)size;
- (void)fillBuffer:(id)buffer range:(NSRange)range value:(uint8_t)value;
- (void)copyFromBuffer:(id)sourceBuffer sourceOffset:(NSUInteger)sourceOffset sourceBytesPerRow:(NSUInteger)sourceBytesPerRow sourceBytesPerImage:(NSUInteger)sourceBytesPerImage sourceSize:(MTLSize)sourceSize toTexture:(id)destinationTexture destinationSlice:(NSUInteger)destinationSlice destinationLevel:(NSUInteger)destinationLevel destinationOrigin:(MTLOrigin)destinationOrigin options:(MTLBlitOption)options;
- (void)copyFromBuffer:(id)sourceBuffer sourceOffset:(NSUInteger)sourceOffset sourceBytesPerRow:(NSUInteger)sourceBytesPerRow sourceBytesPerImage:(NSUInteger)sourceBytesPerImage sourceSize:(MTLSize)sourceSize toTexture:(id)destinationTexture destinationSlice:(NSUInteger)destinationSlice destinationLevel:(NSUInteger)destinationLevel destinationOrigin:(MTLOrigin)destinationOrigin;
- (void)copyFromTexture:(id)sourceTexture sourceSlice:(NSUInteger)sourceSlice sourceLevel:(NSUInteger)sourceLevel sourceOrigin:(MTLOrigin)sourceOrigin sourceSize:(MTLSize)sourceSize toBuffer:(id)destinationBuffer destinationOffset:(NSUInteger)destinationOffset destinationBytesPerRow:(NSUInteger)destinationBytesPerRow destinationBytesPerImage:(NSUInteger)destinationBytesPerImage options:(MTLBlitOption)options;
- (void)copyFromTexture:(id)sourceTexture sourceSlice:(NSUInteger)sourceSlice sourceLevel:(NSUInteger)sourceLevel sourceOrigin:(MTLOrigin)sourceOrigin sourceSize:(MTLSize)sourceSize toBuffer:(id)destinationBuffer destinationOffset:(NSUInteger)destinationOffset destinationBytesPerRow:(NSUInteger)destinationBytesPerRow destinationBytesPerImage:(NSUInteger)destinationBytesPerImage;
- (void)copyFromTexture:(id)sourceTexture sourceSlice:(NSUInteger)sourceSlice sourceLevel:(NSUInteger)sourceLevel sourceOrigin:(MTLOrigin)sourceOrigin sourceSize:(MTLSize)sourceSize toTexture:(id)destinationTexture destinationSlice:(NSUInteger)destinationSlice destinationLevel:(NSUInteger)destinationLevel destinationOrigin:(MTLOrigin)destinationOrigin;
- (void)copyFromTexture:(id)sourceTexture sourceSlice:(NSUInteger)sourceSlice sourceLevel:(NSUInteger)sourceLevel sourceOrigin:(MTLOrigin)sourceOrigin sourceSize:(MTLSize)sourceSize toTexture:(id)destinationTexture destinationSlice:(NSUInteger)destinationSlice destinationLevel:(NSUInteger)destinationLevel destinationOrigin:(MTLOrigin)destinationOrigin options:(MTLBlitOption)options;
- (void)copyFromTexture:(id)sourceTexture sourceSlice:(NSUInteger)sourceSlice sourceLevel:(NSUInteger)sourceLevel toTexture:(id)destinationTexture destinationSlice:(NSUInteger)destinationSlice destinationLevel:(NSUInteger)destinationLevel sliceCount:(NSUInteger)sliceCount levelCount:(NSUInteger)levelCount;
- (void)copyFromTexture:(id)sourceTexture toTexture:(id)destinationTexture;
- (void)synchronizeResource:(id)resource;
- (void)synchronizeTexture:(id)texture slice:(NSUInteger)slice level:(NSUInteger)level;
- (void)generateMipmapsForTexture:(id)texture;
- (void)optimizeContentsForGPUAccess:(id)texture;
- (void)optimizeContentsForCPUAccess:(id)texture;
- (void)updateFence:(id)fence;
- (void)waitForFence:(id)fence;
- (void)endEncoding;
@end

@implementation NMV2BlitCommandEncoder
- (void)copyFromBuffer:(id)sourceBuffer sourceOffset:(NSUInteger)sourceOffset toBuffer:(id)destinationBuffer destinationOffset:(NSUInteger)destinationOffset size:(NSUInteger)size {
    if (_impl && [sourceBuffer isKindOfClass:[NMV2Buffer class]] && [destinationBuffer isKindOfClass:[NMV2Buffer class]]) {
        (void)_impl->copy_from_buffer(((NMV2Buffer *)sourceBuffer)->_impl, sourceOffset,
                                      ((NMV2Buffer *)destinationBuffer)->_impl, destinationOffset, size);
    }
}
- (void)fillBuffer:(id)buffer range:(NSRange)range value:(uint8_t)value {
    if (_impl && [buffer isKindOfClass:[NMV2Buffer class]]) {
        (void)_impl->fill_buffer(((NMV2Buffer *)buffer)->_impl, range.location, range.length, value);
    }
}
- (void)copyFromBuffer:(id)sourceBuffer sourceOffset:(NSUInteger)sourceOffset sourceBytesPerRow:(NSUInteger)sourceBytesPerRow sourceBytesPerImage:(NSUInteger)sourceBytesPerImage sourceSize:(MTLSize)sourceSize toTexture:(id)destinationTexture destinationSlice:(NSUInteger)destinationSlice destinationLevel:(NSUInteger)destinationLevel destinationOrigin:(MTLOrigin)destinationOrigin {
    [self copyFromBuffer:sourceBuffer sourceOffset:sourceOffset sourceBytesPerRow:sourceBytesPerRow sourceBytesPerImage:sourceBytesPerImage sourceSize:sourceSize toTexture:destinationTexture destinationSlice:destinationSlice destinationLevel:destinationLevel destinationOrigin:destinationOrigin options:MTLBlitOptionNone];
}
- (void)copyFromBuffer:(id)sourceBuffer sourceOffset:(NSUInteger)sourceOffset sourceBytesPerRow:(NSUInteger)sourceBytesPerRow sourceBytesPerImage:(NSUInteger)sourceBytesPerImage sourceSize:(MTLSize)sourceSize toTexture:(id)destinationTexture destinationSlice:(NSUInteger)destinationSlice destinationLevel:(NSUInteger)destinationLevel destinationOrigin:(MTLOrigin)destinationOrigin options:(MTLBlitOption)options {
    (void)sourceBytesPerImage;
    if (_impl && [sourceBuffer isKindOfClass:[NMV2Buffer class]] && [destinationTexture isKindOfClass:[NMV2Texture class]]) {
        (void)_impl->copy_from_buffer_to_texture(
            ((NMV2Buffer *)sourceBuffer)->_impl, sourceOffset,
            static_cast<uint32_t>(sourceBytesPerRow),
            ((NMV2Texture *)destinationTexture)->_impl,
            static_cast<uint32_t>(destinationOrigin.x), static_cast<uint32_t>(destinationOrigin.y),
            static_cast<uint32_t>(sourceSize.width), static_cast<uint32_t>(sourceSize.height),
            mtlBlitOptionToAspect(options),
            static_cast<uint32_t>(destinationLevel),
            static_cast<uint32_t>(destinationSlice));
    }
}
- (void)copyFromTexture:(id)sourceTexture sourceSlice:(NSUInteger)sourceSlice sourceLevel:(NSUInteger)sourceLevel sourceOrigin:(MTLOrigin)sourceOrigin sourceSize:(MTLSize)sourceSize toBuffer:(id)destinationBuffer destinationOffset:(NSUInteger)destinationOffset destinationBytesPerRow:(NSUInteger)destinationBytesPerRow destinationBytesPerImage:(NSUInteger)destinationBytesPerImage {
    [self copyFromTexture:sourceTexture sourceSlice:sourceSlice sourceLevel:sourceLevel sourceOrigin:sourceOrigin sourceSize:sourceSize toBuffer:destinationBuffer destinationOffset:destinationOffset destinationBytesPerRow:destinationBytesPerRow destinationBytesPerImage:destinationBytesPerImage options:MTLBlitOptionNone];
}
- (void)copyFromTexture:(id)sourceTexture sourceSlice:(NSUInteger)sourceSlice sourceLevel:(NSUInteger)sourceLevel sourceOrigin:(MTLOrigin)sourceOrigin sourceSize:(MTLSize)sourceSize toBuffer:(id)destinationBuffer destinationOffset:(NSUInteger)destinationOffset destinationBytesPerRow:(NSUInteger)destinationBytesPerRow destinationBytesPerImage:(NSUInteger)destinationBytesPerImage options:(MTLBlitOption)options {
    (void)destinationBytesPerImage;
    if (_impl && [sourceTexture isKindOfClass:[NMV2Texture class]] && [destinationBuffer isKindOfClass:[NMV2Buffer class]]) {
        (void)_impl->copy_from_texture_to_buffer(
            ((NMV2Texture *)sourceTexture)->_impl,
            static_cast<uint32_t>(sourceOrigin.x), static_cast<uint32_t>(sourceOrigin.y),
            static_cast<uint32_t>(sourceSize.width), static_cast<uint32_t>(sourceSize.height),
            ((NMV2Buffer *)destinationBuffer)->_impl, destinationOffset,
            static_cast<uint32_t>(destinationBytesPerRow),
            mtlBlitOptionToAspect(options),
            static_cast<uint32_t>(sourceLevel),
            static_cast<uint32_t>(sourceSlice));
    }
}
- (void)copyFromTexture:(id)sourceTexture sourceSlice:(NSUInteger)sourceSlice sourceLevel:(NSUInteger)sourceLevel toTexture:(id)destinationTexture destinationSlice:(NSUInteger)destinationSlice destinationLevel:(NSUInteger)destinationLevel sliceCount:(NSUInteger)sliceCount levelCount:(NSUInteger)levelCount {
    if (![sourceTexture isKindOfClass:[NMV2Texture class]] || ![destinationTexture isKindOfClass:[NMV2Texture class]]) return;
    NMV2Texture *st = sourceTexture;
    NMV2Texture *dt = destinationTexture;
    const NSUInteger baseW = std::min(st.width, dt.width);
    const NSUInteger baseH = std::min(st.height, dt.height);
    for (NSUInteger sl = 0u; sl < sliceCount; ++sl) {
        for (NSUInteger lv = 0u; lv < levelCount; ++lv) {
            const NSUInteger sLv = sourceLevel + lv;
            const NSUInteger dLv = destinationLevel + lv;
            const NSUInteger lw = std::max<NSUInteger>(1u, baseW >> sLv);
            const NSUInteger lh = std::max<NSUInteger>(1u, baseH >> sLv);
            [self copyFromTexture:sourceTexture sourceSlice:(sourceSlice + sl) sourceLevel:sLv
                     sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(lw, lh, 1)
                        toTexture:destinationTexture destinationSlice:(destinationSlice + sl) destinationLevel:dLv
                destinationOrigin:MTLOriginMake(0, 0, 0)];
        }
    }
}
- (void)copyFromTexture:(id)sourceTexture toTexture:(id)destinationTexture {
    if ([sourceTexture isKindOfClass:[NMV2Texture class]] && [destinationTexture isKindOfClass:[NMV2Texture class]]) {
        NMV2Texture *st = sourceTexture;
        NMV2Texture *dt = destinationTexture;
        const NSUInteger sSlices = st->_impl ? st->_impl->array_length() : 1u;
        const NSUInteger dSlices = dt->_impl ? dt->_impl->array_length() : 1u;
        const NSUInteger slices = std::max<NSUInteger>(1u, std::min(sSlices, dSlices));
        const NSUInteger levels = std::max<NSUInteger>(1u, std::min(st.mipmapLevelCount, dt.mipmapLevelCount));
        [self copyFromTexture:sourceTexture sourceSlice:0 sourceLevel:0
                    toTexture:destinationTexture destinationSlice:0 destinationLevel:0
                   sliceCount:slices levelCount:levels];
    }
}
- (void)copyFromTexture:(id)sourceTexture sourceSlice:(NSUInteger)sourceSlice sourceLevel:(NSUInteger)sourceLevel sourceOrigin:(MTLOrigin)sourceOrigin sourceSize:(MTLSize)sourceSize toTexture:(id)destinationTexture destinationSlice:(NSUInteger)destinationSlice destinationLevel:(NSUInteger)destinationLevel destinationOrigin:(MTLOrigin)destinationOrigin {
    if (_impl && [sourceTexture isKindOfClass:[NMV2Texture class]] && [destinationTexture isKindOfClass:[NMV2Texture class]]) {
        auto st = ((NMV2Texture *)sourceTexture)->_impl;
        auto dt = ((NMV2Texture *)destinationTexture)->_impl;
        const bool both_ds = st && dt &&
            (st->format() == NM_MALI_CSF_FMT_DEPTH32_FLOAT_STENCIL8 || st->format() == NM_MALI_CSF_FMT_DEPTH24_UNORM_STENCIL8) &&
            (dt->format() == NM_MALI_CSF_FMT_DEPTH32_FLOAT_STENCIL8 || dt->format() == NM_MALI_CSF_FMT_DEPTH24_UNORM_STENCIL8);
        if (both_ds) {
            (void)_impl->copy_from_texture_to_texture(
                st, static_cast<uint32_t>(sourceOrigin.x), static_cast<uint32_t>(sourceOrigin.y),
                dt, static_cast<uint32_t>(destinationOrigin.x), static_cast<uint32_t>(destinationOrigin.y),
                static_cast<uint32_t>(sourceSize.width), static_cast<uint32_t>(sourceSize.height),
                NmBlitAspect::DepthOnly,
                static_cast<uint32_t>(sourceLevel), static_cast<uint32_t>(sourceSlice),
                static_cast<uint32_t>(destinationLevel), static_cast<uint32_t>(destinationSlice));
            (void)_impl->copy_from_texture_to_texture(
                st, static_cast<uint32_t>(sourceOrigin.x), static_cast<uint32_t>(sourceOrigin.y),
                dt, static_cast<uint32_t>(destinationOrigin.x), static_cast<uint32_t>(destinationOrigin.y),
                static_cast<uint32_t>(sourceSize.width), static_cast<uint32_t>(sourceSize.height),
                NmBlitAspect::StencilOnly,
                static_cast<uint32_t>(sourceLevel), static_cast<uint32_t>(sourceSlice),
                static_cast<uint32_t>(destinationLevel), static_cast<uint32_t>(destinationSlice));
        } else {
            (void)_impl->copy_from_texture_to_texture(
                st, static_cast<uint32_t>(sourceOrigin.x), static_cast<uint32_t>(sourceOrigin.y),
                dt, static_cast<uint32_t>(destinationOrigin.x), static_cast<uint32_t>(destinationOrigin.y),
                static_cast<uint32_t>(sourceSize.width), static_cast<uint32_t>(sourceSize.height),
                NmBlitAspect::Color,
                static_cast<uint32_t>(sourceLevel), static_cast<uint32_t>(sourceSlice),
                static_cast<uint32_t>(destinationLevel), static_cast<uint32_t>(destinationSlice));
        }
    }
}
- (void)copyFromTexture:(id)sourceTexture sourceSlice:(NSUInteger)sourceSlice sourceLevel:(NSUInteger)sourceLevel sourceOrigin:(MTLOrigin)sourceOrigin sourceSize:(MTLSize)sourceSize toTexture:(id)destinationTexture destinationSlice:(NSUInteger)destinationSlice destinationLevel:(NSUInteger)destinationLevel destinationOrigin:(MTLOrigin)destinationOrigin options:(MTLBlitOption)options {
    if (!_impl || ![sourceTexture isKindOfClass:[NMV2Texture class]] || ![destinationTexture isKindOfClass:[NMV2Texture class]]) return;
    if (options == MTLBlitOptionNone) {
        [self copyFromTexture:sourceTexture sourceSlice:sourceSlice sourceLevel:sourceLevel
                 sourceOrigin:sourceOrigin sourceSize:sourceSize
                    toTexture:destinationTexture destinationSlice:destinationSlice destinationLevel:destinationLevel
            destinationOrigin:destinationOrigin];
        return;
    }
    auto st = ((NMV2Texture *)sourceTexture)->_impl;
    auto dt = ((NMV2Texture *)destinationTexture)->_impl;
    if (!st || !dt) return;
    const bool either_ds =
        (st->format() == NM_MALI_CSF_FMT_DEPTH32_FLOAT_STENCIL8 || st->format() == NM_MALI_CSF_FMT_DEPTH24_UNORM_STENCIL8 ||
         dt->format() == NM_MALI_CSF_FMT_DEPTH32_FLOAT_STENCIL8 || dt->format() == NM_MALI_CSF_FMT_DEPTH24_UNORM_STENCIL8);
    NmBlitAspect aspect = NmBlitAspect::Color;
    if (options & MTLBlitOptionDepthFromDepthStencil) {
        aspect = NmBlitAspect::DepthOnly;
    } else if ((options & MTLBlitOptionStencilFromDepthStencil) || (static_cast<NSUInteger>(options) == 0x20000000u)) {
        aspect = either_ds ? NmBlitAspect::StencilOnly : NmBlitAspect::Color;
    }
    (void)_impl->copy_from_texture_to_texture(
        st, static_cast<uint32_t>(sourceOrigin.x), static_cast<uint32_t>(sourceOrigin.y),
        dt, static_cast<uint32_t>(destinationOrigin.x), static_cast<uint32_t>(destinationOrigin.y),
        static_cast<uint32_t>(sourceSize.width), static_cast<uint32_t>(sourceSize.height),
        aspect,
        static_cast<uint32_t>(sourceLevel), static_cast<uint32_t>(sourceSlice),
        static_cast<uint32_t>(destinationLevel), static_cast<uint32_t>(destinationSlice));
}
- (void)synchronizeResource:(id)resource { (void)resource; }
- (void)synchronizeTexture:(id)texture slice:(NSUInteger)slice level:(NSUInteger)level { (void)texture; (void)slice; (void)level; }
- (void)generateMipmapsForTexture:(id)texture {
    if (_impl && [texture isKindOfClass:[NMV2Texture class]]) {
        (void)_impl->generate_mipmaps(((NMV2Texture *)texture)->_impl);
    }
}
- (void)optimizeContentsForGPUAccess:(id)texture { (void)texture; }
- (void)optimizeContentsForCPUAccess:(id)texture { (void)texture; }
- (void)updateFence:(id)fence {
    if (_impl && [fence isKindOfClass:[NMV2Fence class]]) _impl->update_fence(((NMV2Fence *)fence)->_impl);
}
- (void)waitForFence:(id)fence {
    if (_impl && [fence isKindOfClass:[NMV2Fence class]]) _impl->wait_for_fence(((NMV2Fence *)fence)->_impl);
}
- (void)endEncoding {
    if (_impl) _impl->end_encoding();
}
@end

/* ---------------- Command Buffer & Queue ---------------- */

@interface NMV2CommandBuffer : NMV2Object {
@public
    std::shared_ptr<NmMaliCommandBuffer> _impl;
    NMV2CommandQueue *_queueObj;
    BOOL _retainedReferences;
    NSMutableArray *_presentDrawables;
    NSMutableDictionary *_userDict;
    NMV2Texture *_posterTargetTex;
}
- (id)commandQueue;
- (BOOL)retainedReferences;
- (MTLCommandBufferStatus)status;
- (NSError *)error;
- (NSMutableDictionary *)userDictionary;
- (void)setProtectionOptions:(uint64_t)options;
- (void)setResponsibleTaskIDs:(const void *)ids count:(NSUInteger)count;
- (void)encodeCacheHintTag:(uint64_t)tag resourceGroups:(const id __unsafe_unretained [])groups count:(NSUInteger)count;
- (void)encodeCacheHintFinalize:(uint64_t)tag resourceGroups:(const id __unsafe_unretained [])groups count:(NSUInteger)count;
- (CFTimeInterval)kernelStartTime;
- (CFTimeInterval)kernelEndTime;
- (CFTimeInterval)GPUStartTime;
- (CFTimeInterval)GPUEndTime;
- (id)computeCommandEncoder;
- (id)computeCommandEncoderWithDescriptor:(MTLComputePassDescriptor *)descriptor;
- (id)computeCommandEncoderWithDispatchType:(MTLDispatchType)dispatchType;
- (id)renderCommandEncoderWithDescriptor:(MTLRenderPassDescriptor *)renderPassDescriptor;
- (id)sampledRenderCommandEncoderWithDescriptor:(MTLRenderPassDescriptor *)renderPassDescriptor
                              programInfoBuffer:(void *)programInfoBuffer
                                       capacity:(size_t)capacity;
- (id)parallelRenderCommandEncoderWithDescriptor:(MTLRenderPassDescriptor *)renderPassDescriptor;
- (id)blitCommandEncoder;
- (id)blitCommandEncoderWithDescriptor:(MTLBlitPassDescriptor *)descriptor;
- (void)encodeSignalEvent:(id)event value:(uint64_t)value;
- (void)encodeWaitForEvent:(id)event value:(uint64_t)value;
- (void)presentDrawable:(id<MTLDrawable>)drawable;
- (void)presentDrawable:(id<MTLDrawable>)drawable atTime:(CFTimeInterval)presentationTime;
- (void)presentDrawable:(id<MTLDrawable>)drawable afterMinimumDuration:(CFTimeInterval)duration;
- (void)enqueue;
- (void)addScheduledHandler:(MTLCommandBufferHandler)block;
- (void)addCompletedHandler:(MTLCommandBufferHandler)block;
- (void)commit;
- (BOOL)commitAndWaitUntilSubmitted;
- (void)waitUntilScheduled;
- (void)waitUntilCompleted;
@end

@implementation NMV2CommandBuffer
- (id)commandQueue { return _queueObj; }
- (BOOL)retainedReferences { return _retainedReferences; }
- (NSMutableDictionary *)userDictionary {
    if (!_userDict) _userDict = [NSMutableDictionary dictionary];
    return _userDict;
}
- (void)setProtectionOptions:(uint64_t)options { (void)options; }
- (void)setResponsibleTaskIDs:(const void *)ids count:(NSUInteger)count { (void)ids; (void)count; }
- (void)encodeCacheHintTag:(uint64_t)tag resourceGroups:(const id __unsafe_unretained [])groups count:(NSUInteger)count {
    (void)tag; (void)groups; (void)count;
}
- (void)encodeCacheHintFinalize:(uint64_t)tag resourceGroups:(const id __unsafe_unretained [])groups count:(NSUInteger)count {
    (void)tag; (void)groups; (void)count;
}
- (MTLCommandBufferStatus)status {
    if (!_impl) return MTLCommandBufferStatusError;
    switch (_impl->status()) {
    case NmCommandBufferStatus::NotEnqueued: return MTLCommandBufferStatusNotEnqueued;
    case NmCommandBufferStatus::Enqueued:    return MTLCommandBufferStatusEnqueued;
    case NmCommandBufferStatus::Committed:   return MTLCommandBufferStatusCommitted;
    case NmCommandBufferStatus::Scheduled:   return MTLCommandBufferStatusScheduled;
    case NmCommandBufferStatus::Completed:   return MTLCommandBufferStatusCompleted;
    default:                                 return MTLCommandBufferStatusError;
    }
}
- (NSError *)error {
    if (!_impl || _impl->status() != NmCommandBufferStatus::Error) return nil;
    return nmv2Error(_impl->last_error());
}
- (CFTimeInterval)kernelStartTime { return _impl ? _impl->kernel_start_time() : 0.0; }
- (CFTimeInterval)kernelEndTime { return _impl ? _impl->kernel_end_time() : 0.0; }
- (CFTimeInterval)GPUStartTime { return _impl ? _impl->gpu_start_time() : 0.0; }
- (CFTimeInterval)GPUEndTime { return _impl ? _impl->gpu_end_time() : 0.0; }

- (id)computeCommandEncoder {
    if (!_impl) return nil;
    NMV2ComputeCommandEncoder *enc = [[NMV2ComputeCommandEncoder alloc] init];
    enc.device = self.device;
    enc->_impl = _impl->new_compute_encoder();
    return enc;
}
- (id)computeCommandEncoderWithDescriptor:(MTLComputePassDescriptor *)descriptor {
    (void)descriptor;
    return [self computeCommandEncoder];
}
- (id)computeCommandEncoderWithDispatchType:(MTLDispatchType)dispatchType {
    (void)dispatchType;
    return [self computeCommandEncoder];
}
- (NmRenderPassDescriptor)_buildRenderPassDescriptor:(MTLRenderPassDescriptor *)rpd {
    NmRenderPassDescriptor pass{};
    pass.default_width = static_cast<uint32_t>(rpd.renderTargetWidth);
    pass.default_height = static_cast<uint32_t>(rpd.renderTargetHeight);
    pass.flip_viewport_y = true;
    /* Match Mesa panvk_vX_cmd_draw.c:2059 default on Mali v13 (HSR prepass off by default;
     * shaders with LD_TILE / pre-ATEST waits deadlock Mali v13 HSR prepass). */
    pass.enable_hsr_prepass = false;

    NSUInteger highestColorSlot = 0u;
    bool hasAnyColorSlot = false;
    for (NSUInteger i = 0; i < NM_MALI_CSF_MAX_RTS; ++i) {
        MTLRenderPassColorAttachmentDescriptor *ca = rpd.colorAttachments[i];
        if (ca && ca.texture && [ca.texture isKindOfClass:[NMV2Texture class]]) {
            highestColorSlot = i;
            hasAnyColorSlot = true;
        }
    }
    if (hasAnyColorSlot) {
        const SEL yInvertSel = sel_registerName("yInvert");
        pass.colors.resize(highestColorSlot + 1u);
        for (NSUInteger i = 0; i <= highestColorSlot; ++i) {
            MTLRenderPassColorAttachmentDescriptor *ca = rpd.colorAttachments[i];
            if (!ca || !ca.texture || ![ca.texture isKindOfClass:[NMV2Texture class]]) continue;
            NmRenderPassColorDesc cd{};
            cd.texture = ((NMV2Texture *)ca.texture)->_impl;
            cd.level = static_cast<uint32_t>(ca.level);
            cd.slice = static_cast<uint32_t>(ca.slice);
            cd.clear_enable = (ca.loadAction == MTLLoadActionClear);
            cd.load_existing = (ca.loadAction == MTLLoadActionLoad);
            cd.clear_rgba[0] = static_cast<float>(ca.clearColor.red);
            cd.clear_rgba[1] = static_cast<float>(ca.clearColor.green);
            cd.clear_rgba[2] = static_cast<float>(ca.clearColor.blue);
            cd.clear_rgba[3] = static_cast<float>(ca.clearColor.alpha);
            if ([ca respondsToSelector:yInvertSel]) {
                cd.y_invert = ((BOOL (*)(id, SEL))objc_msgSend)(ca, yInvertSel) ? true : false;
            }
            const MTLStoreAction sa = ca.storeAction;
            if (ca.resolveTexture && [ca.resolveTexture isKindOfClass:[NMV2Texture class]] &&
                (sa == MTLStoreActionMultisampleResolve ||
                 sa == MTLStoreActionStoreAndMultisampleResolve ||
                 sa == MTLStoreActionUnknown)) {
                cd.resolve_texture = ((NMV2Texture *)ca.resolveTexture)->_impl;
                cd.resolve_level = static_cast<uint32_t>(ca.resolveLevel);
                cd.resolve_slice = static_cast<uint32_t>(ca.resolveSlice);
                cd.store_enable = (sa == MTLStoreActionStoreAndMultisampleResolve || sa == MTLStoreActionUnknown);
            } else {
                cd.store_enable = (sa != MTLStoreActionDontCare);
            }
            pass.colors[i] = std::move(cd);
            if (i == 0u && !_posterTargetTex) {
                NMV2Texture *nt = (NMV2Texture *)ca.texture;
                if (nt->_iosurface && nt.width == 3200u && nt.height == 2136u &&
                    getprogname() && strstr(getprogname(), "Poster") != nullptr) {
                    _posterTargetTex = nt;
                }
            }
        }
    }
    if (rpd.depthAttachment && [rpd.depthAttachment.texture isKindOfClass:[NMV2Texture class]]) {
        pass.depth.texture = ((NMV2Texture *)rpd.depthAttachment.texture)->_impl;
        pass.depth.level = static_cast<uint32_t>(rpd.depthAttachment.level);
        pass.depth.slice = static_cast<uint32_t>(rpd.depthAttachment.slice);
        pass.depth.clear_enable = (rpd.depthAttachment.loadAction == MTLLoadActionClear);
        pass.depth.load_existing = (rpd.depthAttachment.loadAction == MTLLoadActionLoad);
        pass.depth.clear_depth = static_cast<float>(rpd.depthAttachment.clearDepth);
        pass.depth.store_enable = (rpd.depthAttachment.storeAction != MTLStoreActionDontCare);
    }
    if (rpd.stencilAttachment && [rpd.stencilAttachment.texture isKindOfClass:[NMV2Texture class]]) {
        pass.stencil.texture = ((NMV2Texture *)rpd.stencilAttachment.texture)->_impl;
        pass.stencil.level = static_cast<uint32_t>(rpd.stencilAttachment.level);
        pass.stencil.slice = static_cast<uint32_t>(rpd.stencilAttachment.slice);
        pass.stencil.clear_enable = (rpd.stencilAttachment.loadAction == MTLLoadActionClear);
        pass.stencil.load_existing = (rpd.stencilAttachment.loadAction == MTLLoadActionLoad);
        pass.stencil.clear_stencil = static_cast<uint8_t>(rpd.stencilAttachment.clearStencil & 0xFFu);
        pass.stencil.store_enable = (rpd.stencilAttachment.storeAction != MTLStoreActionDontCare);
    }
    if (rpd.visibilityResultBuffer && [rpd.visibilityResultBuffer isKindOfClass:[NMV2Buffer class]]) {
        pass.visibility_result_buffer = ((NMV2Buffer *)rpd.visibilityResultBuffer)->_impl;
    }
    const SEL ptFlipSel = sel_registerName("pointCoordYFlipEnabled");
    if ([rpd respondsToSelector:ptFlipSel]) {
        pass.point_coord_y_flip = ((BOOL (*)(id, SEL))objc_msgSend)(rpd, ptFlipSel) ? true : false;
    }
    const SEL oglModeSel = sel_registerName("openGLModeEnabled");
    if ([rpd respondsToSelector:oglModeSel]) {
        pass.opengl_mode_enabled = ((BOOL (*)(id, SEL))objc_msgSend)(rpd, oglModeSel) ? true : false;
    }
    return pass;
}

- (id)renderCommandEncoderWithDescriptor:(MTLRenderPassDescriptor *)rpd {
    if (!_impl || !rpd) return nil;
    NmRenderPassDescriptor pass = [self _buildRenderPassDescriptor:rpd];

    NMV2RenderCommandEncoder *enc = [[NMV2RenderCommandEncoder alloc] init];
    enc.device = self.device;
    enc->_cmdBuf = self;
    enc->_impl = _impl->new_render_encoder(pass);
    if (isBackboarddProcess() && gDiagLink.port != 0u) {
        static std::atomic<uint32_t> sBbEnc{0u};
        const uint32_t en = sBbEnc.fetch_add(1u) + 1u;
        if (en <= 3u) {
            uint32_t logW = pass.default_width, logH = pass.default_height;
            for (const auto &c : pass.colors) {
                if (c.texture) { logW = c.texture->width(); logH = c.texture->height(); break; }
            }
            char msg[64];
            snprintf(msg, sizeof(msg), "V2_ENC #%u rt=%zu w=%u h=%u",
                     en, pass.colors.size(), logW, logH);
            gDiagLink.streamText(msg, 0x7ffeu);
        }
    }
    return enc;
}
- (id)sampledRenderCommandEncoderWithDescriptor:(MTLRenderPassDescriptor *)rpd
                              programInfoBuffer:(void *)programInfoBuffer
                                       capacity:(size_t)capacity {
    (void)programInfoBuffer;
    (void)capacity;
    return [self renderCommandEncoderWithDescriptor:rpd];
}
- (id)parallelRenderCommandEncoderWithDescriptor:(MTLRenderPassDescriptor *)rpd {
    if (!_impl || !rpd) return nil;
    NmRenderPassDescriptor pass = [self _buildRenderPassDescriptor:rpd];
    auto par = _impl->new_parallel_render_encoder(pass);
    if (!par) return nil;
    NMV2ParallelRenderCommandEncoder *enc = [[NMV2ParallelRenderCommandEncoder alloc] init];
    enc.device = self.device;
    enc->_cmdBuf = self;
    enc->_impl = std::move(par);
    return enc;
}
- (id)blitCommandEncoder {
    if (!_impl) return nil;
    NMV2BlitCommandEncoder *enc = [[NMV2BlitCommandEncoder alloc] init];
    enc.device = self.device;
    enc->_impl = _impl->new_blit_encoder();
    return enc;
}
- (id)blitCommandEncoderWithDescriptor:(MTLBlitPassDescriptor *)descriptor {
    (void)descriptor;
    return [self blitCommandEncoder];
}
- (void)encodeSignalEvent:(id)event value:(uint64_t)value {
    if (_impl && [event isKindOfClass:[NMV2Event class]]) {
        _impl->encode_signal_event(((NMV2Event *)event)->_impl, value);
    }
}
- (void)encodeWaitForEvent:(id)event value:(uint64_t)value {
    if (_impl && [event isKindOfClass:[NMV2Event class]]) {
        _impl->encode_wait_for_event(((NMV2Event *)event)->_impl, value);
    }
}
- (void)presentDrawable:(id<MTLDrawable>)drawable {
    if (!drawable) return;
    if (!_presentDrawables) _presentDrawables = [NSMutableArray array];
    [_presentDrawables addObject:drawable];
}
- (void)presentDrawable:(id<MTLDrawable>)drawable atTime:(CFTimeInterval)presentationTime {
    (void)presentationTime;
    [self presentDrawable:drawable];
}
- (void)presentDrawable:(id<MTLDrawable>)drawable afterMinimumDuration:(CFTimeInterval)duration {
    (void)duration;
    [self presentDrawable:drawable];
}
- (void)enqueue {
    if (_impl) _impl->enqueue();
}
- (void)addScheduledHandler:(MTLCommandBufferHandler)block {
    if (!_impl || !block) return;
    MTLCommandBufferHandler copied = [block copy];
    NMV2CommandBuffer *strongSelf = self;
    _impl->add_scheduled_handler([copied, strongSelf](NmMaliCommandBuffer &) {
        copied((id<MTLCommandBuffer>)strongSelf);
    });
}
- (void)addCompletedHandler:(MTLCommandBufferHandler)block {
    if (!_impl || !block) return;
    MTLCommandBufferHandler copied = [block copy];
    NMV2CommandBuffer *strongSelf = self;
    _impl->add_completed_handler([copied, strongSelf](NmMaliCommandBuffer &) {
        copied((id<MTLCommandBuffer>)strongSelf);
    });
}
- (void)commit {
    if (!_impl) return;
    if (_presentDrawables.count > 0u) {
        NSArray *drawables = [_presentDrawables copy];
        [_presentDrawables removeAllObjects];
        _impl->add_completed_handler([drawables](NmMaliCommandBuffer &) {
            for (id<MTLDrawable> d in drawables) [d present];
        });
    }
    if (gDiagLink.port != 0u) {
        static std::atomic<uint64_t> sProcCommits{0u};
        const uint64_t n = sProcCommits.fetch_add(1u) + 1u;
        const bool isBB = isBackboarddProcess();
        const bool isWatched = isWatchedDiagProcess();
        if (isBB && n <= 3u) {
            char msg[64];
            snprintf(msg, sizeof(msg), "V2_CMT n=%llu", static_cast<unsigned long long>(n));
            gDiagLink.streamText(msg, 0x7ffeu);
        }
        static const bool isPoster = (getprogname() && strstr(getprogname(), "Poster") != nullptr);
        static const bool isIconSvc = (getprogname() && strcmp(getprogname(), "iconservicesagent") == 0);
        static const bool isPhotos = (getprogname() && strcmp(getprogname(), "Photos") == 0);
        const bool reportStat = isBB
            ? (n == 1u || n == 25u || n == 100u || n == 300u || n == 800u || n == 1500u || n == 3000u)
            : (isPoster ? (n == 1u || n == 2u || n == 5u || n == 10u || n == 25u || n == 50u || n == 100u)
                        : (isIconSvc ? (n == 1u || n == 25u || n == 100u || n == 200u || n == 400u || n == 600u || n == 800u || n == 1000u || n == 1400u)
                                     : (isWatched && (n == 1u || n == 25u || n == 100u || n == 200u || n == 400u))));
        const bool probePosterPx = isPoster && ((n >= 11u && n <= 16u) || n == 20u);
        if (reportStat || probePosterPx) {
            auto devPtr = isBB ? gBackboarddDev.lock() : gProcessDev.lock();
            auto bePtr = gProcessBackend.lock();
            NMV2Texture *posterTex = probePosterPx ? _posterTargetTex : nil;
            _impl->add_completed_handler([devPtr, bePtr, n, reportStat, isBB, probePosterPx, posterTex](NmMaliCommandBuffer &cb) {
            const bool isErr = (cb.status() == NmCommandBufferStatus::Error);
            if (probePosterPx) {
                const uint64_t t0 = gProfInitUs.load(std::memory_order_relaxed);
                const uint64_t dtMs = t0 ? ((nmv2NowUs() - t0) / 1000u) : 0u;
                const NmDeviceTelemetry t = devPtr ? devPtr->telemetry() : NmDeviceTelemetry{};
                char msg[64];
                if (posterTex && posterTex->_iosurface) {
                    IOSurfaceRef s = posterTex->_iosurface;
                    uint32_t px = 0xDEAD0001u, pxTop = 0xDEAD0001u;
                    if (IOSurfaceLock(s, kIOSurfaceLockReadOnly, nullptr) == KERN_SUCCESS) {
                        const uint8_t *base = static_cast<const uint8_t *>(IOSurfaceGetBaseAddress(s));
                        const size_t bpr = IOSurfaceGetBytesPerRow(s);
                        const size_t h = IOSurfaceGetHeight(s);
                        const size_t w = IOSurfaceGetWidth(s);
                        if (base && bpr >= 16u && w >= 4u && h >= 4u) {
                            memcpy(&px, base + (h / 2u) * bpr + (w / 2u) * 4u, 4u);
                            memcpy(&pxTop, base + (h / 4u) * bpr + (w / 4u) * 4u, 4u);
                        }
                        IOSurfaceUnlock(s, kIOSurfaceLockReadOnly, nullptr);
                    }
                    snprintf(msg, sizeof(msg), "V2_MP n=%llu t=%llu d=%llu p=%08x,%08x",
                             static_cast<unsigned long long>(n),
                             static_cast<unsigned long long>(dtMs),
                             static_cast<unsigned long long>(t.batched_render_draws),
                             px, pxTop);
                } else {
                    snprintf(msg, sizeof(msg), "V2_MP n=%llu t=%llu d=%llu no_rt",
                             static_cast<unsigned long long>(n),
                             static_cast<unsigned long long>(dtMs),
                             static_cast<unsigned long long>(t.batched_render_draws));
                }
                gDiagLink.streamText(msg, 0x7ffeu);
            }
            if (reportStat && devPtr) {
                const NmDeviceTelemetry t = devPtr->telemetry();
                char msg[64];
                snprintf(msg, sizeof(msg), "V2_STAT n=%llu hw=%llu d=%llu c=%llu dk=%llu sk=%llu e=%d",
                         static_cast<unsigned long long>(n),
                         static_cast<unsigned long long>(t.submits_hw_batch),
                         static_cast<unsigned long long>(t.batched_render_draws),
                         static_cast<unsigned long long>(t.shader_compiles_cold),
                         static_cast<unsigned long long>(t.shader_hits_disk),
                         static_cast<unsigned long long>(t.iosurface_sync_skipped),
                         isErr ? 1 : 0);
                gDiagLink.streamText(msg, 0x7ffeu);
                if (bePtr && (isIconSvc || isPoster || isPhotos || (isBB && (n == 100u || n == 300u || n == 800u)))) {
                    const XringMaliBackendProf p = bePtr->prof_snapshot();
                    const uint64_t t0 = gProfInitUs.load(std::memory_order_relaxed);
                    const uint64_t dtMs = t0 ? ((nmv2NowUs() - t0) / 1000u) : 0u;
                    snprintf(msg, sizeof(msg), "V2_P1 n=%llu t=%llu sub=%llu/%llu al=%llu/%llu lk=%llu",
                             static_cast<unsigned long long>(n),
                             static_cast<unsigned long long>(dtMs),
                             static_cast<unsigned long long>(p.sub_wall_us / 1000u),
                             static_cast<unsigned long long>(p.sub_exec_us / 1000u),
                             static_cast<unsigned long long>(p.alloc_cnt),
                             static_cast<unsigned long long>(p.alloc_us / 1000u),
                             static_cast<unsigned long long>(p.lock_wait_us / 1000u));
                    gDiagLink.streamText(msg, 0x7ffeu);
                    snprintf(msg, sizeof(msg), "V2_P2 im=%llu/%llu fr=%llu ps=%llu lb=%llu wt=%llu sh=%llu",
                             static_cast<unsigned long long>(p.imp_cnt),
                             static_cast<unsigned long long>(p.imp_us / 1000u),
                             static_cast<unsigned long long>(p.free_us / 1000u),
                             static_cast<unsigned long long>(gProfPsoUs.load(std::memory_order_relaxed) / 1000u),
                             static_cast<unsigned long long>(gProfLibUs.load(std::memory_order_relaxed) / 1000u),
                             static_cast<unsigned long long>(gProfWaitUs.load(std::memory_order_relaxed) / 1000u),
                             static_cast<unsigned long long>(t.shadow_iosurface_fallbacks));
                    gDiagLink.streamText(msg, 0x7ffeu);
                    snprintf(msg, sizeof(msg), "V2_P3 cpu=%llu dn=%llu enc=%llu rf=%llu ph=%llu",
                             static_cast<unsigned long long>(devPtr->cb_cpu_us() / 1000u),
                             static_cast<unsigned long long>(devPtr->cb_done_us() / 1000u),
                             static_cast<unsigned long long>(gProfEncUs.load(std::memory_order_relaxed) / 1000u),
                             static_cast<unsigned long long>(gProfReflUs.load(std::memory_order_relaxed) / 1000u),
                             static_cast<unsigned long long>(p.pool_hits));
                    gDiagLink.streamText(msg, 0x7ffeu);
                    if (isPhotos || isBB || t.ycbcr_textures_created > 0u || t.iosurface_bo_cache_hits > 0u) {
                        snprintf(msg, sizeof(msg), "V2_P4 y=%llu/%llu/%llu/%llu ih=%llu",
                                 static_cast<unsigned long long>(t.ycbcr_textures_created),
                                 static_cast<unsigned long long>(t.ycbcr_conversions),
                                 static_cast<unsigned long long>(t.ycbcr_cache_hits),
                                 static_cast<unsigned long long>(t.ycbcr_conv_us),
                                 static_cast<unsigned long long>(t.iosurface_bo_cache_hits));
                        gDiagLink.streamText(msg, 0x7ffeu);
                    }
                }
            }
            (void)isErr;
            });
        }
    }
    _impl->commit();
}
- (BOOL)commitAndWaitUntilSubmitted {
    [self commit];
    [self waitUntilScheduled];
    return [self status] != MTLCommandBufferStatusError;
}
- (void)waitUntilScheduled {
    if (_impl) _impl->wait_until_scheduled();
}
- (void)waitUntilCompleted {
    if (_impl) {
        const uint64_t wt0 = nmv2NowUs();
        _impl->wait_until_completed();
        gProfWaitUs.fetch_add(nmv2NowUs() - wt0, std::memory_order_relaxed);
    }
}
@end

@interface NMV2CommandQueue : NMV2Object {
@public
    std::shared_ptr<NmMaliCommandQueue> _impl;
    NSUInteger _gpuPriority;
    NSUInteger _bgGpuPriority;
}
@property(nonatomic, strong) dispatch_queue_t completionQueue;
- (id)commandBuffer;
- (id)commandBufferWithUnretainedReferences;
- (id)commandBufferWithDescriptor:(MTLCommandBufferDescriptor *)descriptor;
- (void)setSubmissionQueue:(dispatch_queue_t)queue;
- (BOOL)setGPUPriority:(NSUInteger)priority;
- (BOOL)setBackgroundGPUPriority:(NSUInteger)priority;
- (NSUInteger)getGPUPriority;
- (NSUInteger)getBackgroundGPUPriority;
@end

@implementation NMV2CommandQueue
- (instancetype)init {
    self = [super init];
    if (self) {
        _gpuPriority = 2u;
        _bgGpuPriority = 4u;
    }
    return self;
}
- (id)commandBuffer {
    if (!_impl) return nil;
    NMV2CommandBuffer *cb = [[NMV2CommandBuffer alloc] init];
    cb.device = self.device;
    cb->_queueObj = self;
    cb->_retainedReferences = YES;
    cb->_impl = _impl->new_command_buffer();
    return cb;
}
- (id)commandBufferWithUnretainedReferences {
    NMV2CommandBuffer *cb = [self commandBuffer];
    if (cb) cb->_retainedReferences = NO;
    return cb;
}
- (id)commandBufferWithDescriptor:(MTLCommandBufferDescriptor *)descriptor {
    NMV2CommandBuffer *cb = [self commandBuffer];
    if (cb && descriptor) cb->_retainedReferences = descriptor.retainedReferences;
    return cb;
}
- (void)setSubmissionQueue:(dispatch_queue_t)queue { (void)queue; }
- (BOOL)setGPUPriority:(NSUInteger)priority {
    if (priority > 5u) return NO;
    _gpuPriority = priority;
    return YES;
}
- (BOOL)setBackgroundGPUPriority:(NSUInteger)priority {
    if (priority > 5u) return NO;
    _bgGpuPriority = priority;
    return YES;
}
- (NSUInteger)getGPUPriority { return _gpuPriority; }
- (NSUInteger)getBackgroundGPUPriority { return _bgGpuPriority; }
@end

static void collectLinkedFunctions(MTLLinkedFunctions *linked,
                                   std::vector<std::shared_ptr<NmMaliFunction>> &out) {
    if (!linked) return;
    NSArray<id<MTLFunction>> *lists[3] = {linked.functions, linked.privateFunctions, linked.binaryFunctions};
    for (int li = 0; li < 3; ++li) {
        for (id fn in lists[li]) {
            if ([fn isKindOfClass:[NMV2Function class]] && ((NMV2Function *)fn)->_impl) {
                out.push_back(((NMV2Function *)fn)->_impl);
            }
        }
    }
}

static void emitV2ErrDetail(const char *tag, const char *ctx, const std::string &err) {
    if (gDiagLink.port == 0u) return;
    char msg[64];
    snprintf(msg, sizeof(msg), "V2_ERR %.6s %.16s: %.28s",
             tag ?: "?", ctx ?: "?", err.c_str());
    gDiagLink.streamText(msg, 0x7ffeu);
    if (err.size() > 28u) {
        snprintf(msg, sizeof(msg), "V2_ERR2 %.54s", err.c_str() + 28u);
        gDiagLink.streamText(msg, 0x7ffeu);
    }
}

/* ---------------- Principal Plugin Class: NativeMaliMetalV2Device ---------------- */

@interface NativeMaliMetalV2Device : _MTLDevice {
@public
    std::shared_ptr<XringMaliLiveBackend> _backend;
    std::shared_ptr<NmMaliDevice> _dev;
    uint64_t _registryID;
    NSMutableDictionary<NSData *, NMV2Library *> *_stitchedLibCache;
    std::mutex _stitchedLibMu;
    std::mutex _libCacheMu;
    std::unordered_map<std::string, std::shared_ptr<NmMaliLibrary>> _fileLibCache;
    std::unordered_map<std::string, std::shared_ptr<NmMaliLibrary>> _dataLibCache;
    std::mutex _glesIrCacheMu;
    std::unordered_map<std::string, NmV2GlesIrCacheEntry> _glesIrCache;
    BOOL _shaderDebugInfoCaching;
}
- (id)initWithAcceleratorPort:(unsigned)port;
@end

static uint64_t nmv2TextureResourceID(NativeMaliMetalV2Device *dev, const std::shared_ptr<NmMaliTexture> &tex) {
    return (dev && dev->_dev && tex) ? dev->_dev->get_texture_resource_id(tex) : 0ULL;
}

static uint64_t nmv2SamplerResourceID(NativeMaliMetalV2Device *dev, const std::shared_ptr<NmMaliSampler> &smp) {
    return (dev && dev->_dev && smp) ? dev->_dev->get_sampler_resource_id(smp) : 0ULL;
}

/* ---------------- Linear Block-Compressed Texture Layout (ImageIO ATX / PosterBoard Snapshots) ----------------
 * Matches Apple ImageIO's MTLTextureLayout SPI (newTextureLayoutWithDescriptor:isHeapOrBufferBacked:
 * and newTextureWithBytesNoCopy:length:descriptor:deallocator:) with linear block-row ordering and the
 * 16-byte watermark "DroidVM linear 1" expected by RuntimeSnapshot-{lock,home}.atx encoders/decoders. */
typedef struct {
    uint64_t words[2];
} NMV2LayoutWatermark;

static bool nmv2BlockFormat(MTLPixelFormat format, NSUInteger &bytes, NSUInteger &width, NSUInteger &height) {
    const uint32_t csf_fmt = mtlPixelFormatToCsf(format);
    if (csf_fmt == NM_MALI_CSF_FMT_NONE || !nm_mali_csf_format_is_compressed(csf_fmt)) {
        return false;
    }
    uint32_t bw = 0u, bh = 0u, bb = 0u;
    if (!nm_mali_csf_format_block_info(csf_fmt, &bw, &bh, &bb) || bw == 0u || bh == 0u || bb == 0u) {
        return false;
    }
    bytes = bb;
    width = bw;
    height = bh;
    return true;
}

@interface NMV2LinearTextureLayout : NSObject
+ (instancetype)layoutWithDescriptor:(MTLTextureDescriptor *)d;
- (NSUInteger)size;
- (NSUInteger)alignment;
- (MTLSize)copyGranularity;
- (NMV2LayoutWatermark)watermark;
- (void)initializeTextureMemory:(void *)memory;
- (void)finalizeTextureMemory:(void *)memory;
- (void)copyFromLinearBytes:(const void *)bytes
               linearOffset:(NSUInteger)offset
          linearBytesPerRow:(NSUInteger)rowBytes
        linearBytesPerImage:(NSUInteger)imageBytes
            toTextureMemory:(void *)memory
               textureSlice:(NSUInteger)slice
               textureLevel:(NSUInteger)level
              textureRegion:(MTLRegion)region;
- (void)copyFromTextureMemory:(const void *)memory
                 textureSlice:(NSUInteger)slice
                 textureLevel:(NSUInteger)level
                textureRegion:(MTLRegion)region
                toLinearBytes:(void *)bytes
                 linearOffset:(NSUInteger)offset
            linearBytesPerRow:(NSUInteger)rowBytes
          linearBytesPerImage:(NSUInteger)imageBytes;
- (void)upload:(const uint8_t *)memory into:(id<MTLTexture>)texture;
@end

@implementation NMV2LinearTextureLayout {
    NSUInteger _block, _bw, _bh, _width, _height, _depth, _levels, _slices, _chain;
}
+ (instancetype)layoutWithDescriptor:(MTLTextureDescriptor *)d {
    NSUInteger bytes = 0u, bw = 0u, bh = 0u;
    if (!d || !nmv2BlockFormat(d.pixelFormat, bytes, bw, bh)) return nil;
    NMV2LinearTextureLayout *layout = [[self alloc] init];
    layout->_block = bytes;
    layout->_bw = bw;
    layout->_bh = bh;
    layout->_width = std::max<NSUInteger>(d.width, 1u);
    layout->_height = std::max<NSUInteger>(d.height, 1u);
    layout->_depth = (d.textureType == MTLTextureType3D) ? std::max<NSUInteger>(d.depth, 1u) : 1u;
    layout->_levels = std::max<NSUInteger>(d.mipmapLevelCount, 1u);
    const bool cube = (d.textureType == MTLTextureTypeCube || d.textureType == MTLTextureTypeCubeArray);
    layout->_slices = std::max<NSUInteger>(d.arrayLength, 1u) * (cube ? 6u : 1u);
    layout->_chain = 0u;
    for (NSUInteger level = 0u; level < layout->_levels; ++level) {
        layout->_chain += [layout imageBytes:level] * [layout levelDepth:level];
    }
    return layout;
}
- (NSUInteger)levelDepth:(NSUInteger)level { return std::max<NSUInteger>(_depth >> level, 1u); }
- (NSUInteger)blocksAcross:(NSUInteger)level { return (std::max<NSUInteger>(_width >> level, 1u) + _bw - 1u) / _bw; }
- (NSUInteger)blocksDown:(NSUInteger)level { return (std::max<NSUInteger>(_height >> level, 1u) + _bh - 1u) / _bh; }
- (NSUInteger)rowBytes:(NSUInteger)level { return [self blocksAcross:level] * _block; }
- (NSUInteger)imageBytes:(NSUInteger)level { return [self rowBytes:level] * [self blocksDown:level]; }
- (NSUInteger)offsetOfSlice:(NSUInteger)slice level:(NSUInteger)level {
    NSUInteger at = slice * _chain;
    for (NSUInteger l = 0u; l < level; ++l) {
        at += [self imageBytes:l] * [self levelDepth:l];
    }
    return at;
}
- (NSUInteger)size { return _chain * _slices; }
- (NSUInteger)alignment { return 16384u; }
- (MTLSize)copyGranularity { return MTLSizeMake(_bw, _bh, 1u); }
- (NMV2LayoutWatermark)watermark {
    static const char kMark[16] = {'D','r','o','i','d','V','M',' ','l','i','n','e','a','r',' ','1'};
    NMV2LayoutWatermark wm{};
    memcpy(&wm, kMark, sizeof(wm));
    return wm;
}
- (void)initializeTextureMemory:(void *)memory { (void)memory; }
- (void)finalizeTextureMemory:(void *)memory { (void)memory; }
- (void)move:(MTLRegion)region
       slice:(NSUInteger)slice
       level:(NSUInteger)level
      memory:(uint8_t *)memory
      linear:(uint8_t *)linear
    rowBytes:(NSUInteger)rowBytes
  imageBytes:(NSUInteger)imageBytes
    toMemory:(bool)toMemory {
    if (!memory || !linear || slice >= _slices || level >= _levels) return;
    const NSUInteger across = [self blocksAcross:level];
    const NSUInteger down = [self blocksDown:level];
    const NSUInteger depth = [self levelDepth:level];
    const NSUInteger bx = region.origin.x / _bw;
    const NSUInteger by = region.origin.y / _bh;
    if (bx >= across || by >= down || region.origin.z >= depth) return;
    const NSUInteger bw = std::min((region.origin.x + region.size.width + _bw - 1u) / _bw, across) - bx;
    const NSUInteger bh = std::min((region.origin.y + region.size.height + _bh - 1u) / _bh, down) - by;
    const NSUInteger bd = std::min<NSUInteger>(region.origin.z + std::max<NSUInteger>(region.size.depth, 1u), depth) - region.origin.z;
    const NSUInteger row = [self rowBytes:level];
    const NSUInteger image = [self imageBytes:level];
    const NSUInteger effRow = rowBytes ? rowBytes : (bw * _block);
    const NSUInteger effImg = imageBytes ? imageBytes : (effRow * bh);
    uint8_t *base = memory + [self offsetOfSlice:slice level:level];
    for (NSUInteger z = 0u; z < bd; ++z) {
        for (NSUInteger y = 0u; y < bh; ++y) {
            uint8_t *texel = base + (region.origin.z + z) * image + (by + y) * row + bx * _block;
            uint8_t *line = linear + z * effImg + y * effRow;
            if (toMemory) {
                memcpy(texel, line, bw * _block);
            } else {
                memcpy(line, texel, bw * _block);
            }
        }
    }
}
- (void)copyFromLinearBytes:(const void *)bytes
               linearOffset:(NSUInteger)offset
          linearBytesPerRow:(NSUInteger)rowBytes
        linearBytesPerImage:(NSUInteger)imageBytes
            toTextureMemory:(void *)memory
               textureSlice:(NSUInteger)slice
               textureLevel:(NSUInteger)level
              textureRegion:(MTLRegion)region {
    if (!bytes) return;
    [self move:region
         slice:slice
         level:level
        memory:static_cast<uint8_t *>(memory)
        linear:const_cast<uint8_t *>(static_cast<const uint8_t *>(bytes)) + offset
      rowBytes:rowBytes
    imageBytes:imageBytes
      toMemory:true];
}
- (void)copyFromTextureMemory:(const void *)memory
                 textureSlice:(NSUInteger)slice
                 textureLevel:(NSUInteger)level
                textureRegion:(MTLRegion)region
                toLinearBytes:(void *)bytes
                 linearOffset:(NSUInteger)offset
            linearBytesPerRow:(NSUInteger)rowBytes
          linearBytesPerImage:(NSUInteger)imageBytes {
    if (!bytes) return;
    [self move:region
         slice:slice
         level:level
        memory:const_cast<uint8_t *>(static_cast<const uint8_t *>(memory))
        linear:static_cast<uint8_t *>(bytes) + offset
      rowBytes:rowBytes
    imageBytes:imageBytes
      toMemory:false];
}
- (void)upload:(const uint8_t *)memory into:(id<MTLTexture>)texture {
    if (!memory || !texture) return;
    for (NSUInteger slice = 0u; slice < _slices; ++slice) {
        for (NSUInteger level = 0u; level < _levels; ++level) {
            const MTLRegion region = MTLRegionMake3D(
                0u, 0u, 0u,
                std::max<NSUInteger>(_width >> level, 1u),
                std::max<NSUInteger>(_height >> level, 1u),
                [self levelDepth:level]);
            [texture replaceRegion:region
                       mipmapLevel:level
                             slice:slice
                         withBytes:memory + [self offsetOfSlice:slice level:level]
                       bytesPerRow:[self rowBytes:level]
                     bytesPerImage:[self imageBytes:level]];
        }
    }
}
@end

@interface NMV2MemoryRelease : NSObject
- (instancetype)initWithBytes:(void *)bytes
                       length:(NSUInteger)length
                  deallocator:(void (^)(void *, NSUInteger))deallocator;
@end

@implementation NMV2MemoryRelease {
    void *_bytes;
    NSUInteger _length;
    void (^_deallocator)(void *, NSUInteger);
}
- (instancetype)initWithBytes:(void *)bytes
                       length:(NSUInteger)length
                  deallocator:(void (^)(void *, NSUInteger))deallocator {
    if ((self = [super init])) {
        _bytes = bytes;
        _length = length;
        _deallocator = [deallocator copy];
    }
    return self;
}
- (void)dealloc {
    if (_deallocator) _deallocator(_bytes, _length);
}
@end

static char sNmv2MemoryReleaseKey;

@implementation NativeMaliMetalV2Device

/* _MTLDevice SPI hooks called during [super init] */
- (void)initLimits {
    fillBaseLimits(self);
}
- (void)initFeatureQueries {}
- (void)initGPUFamilySupport {}
- (void)initWorkarounds {}

- (BOOL)respondsToSelector:(SEL)selector {
    if (selector == sel_registerName("targetDeviceInfo")) {
        return NO; /* Inherited _MTLDevice targetDeviceInfo crashes without Apple IOGPU */
    }
    return [super respondsToSelector:selector];
}

- (NSMethodSignature *)methodSignatureForSelector:(SEL)aSelector {
    NSMethodSignature *sig = [super methodSignatureForSelector:aSelector];
    if (sig) return sig;
    reportMissingSelector("NativeMaliMetalV2Device", aSelector);
    const char *name = sel_getName(aSelector);
    std::string types = "@@:";
    if (name) {
        for (const char *p = name; *p; ++p) {
            if (*p == ':') types.push_back('@');
        }
    }
    return [NSMethodSignature signatureWithObjCTypes:types.c_str()];
}

- (void)forwardInvocation:(NSInvocation *)anInvocation {
    answerMissing(anInvocation);
}

- (id)initWithAcceleratorPort:(unsigned)port {
    installAllMetalProtocolsOnce();
    self = [super init];
    if (!self || !port) return nil;

    /* Respect explicit mali-native-v2=0 A/B rollback boot-arg */
    if (nmv2_boot_arg_disabled()) {
        return nil;
    }

    gDiagLink.init(port);
    if (isBackboarddProcess()) {
        gDiagLink.mark(0x6800u);
    }

    if (void *iokit = dlopen("/System/Library/Frameworks/IOKit.framework/IOKit", RTLD_NOW | RTLD_LOCAL)) {
        using EntryIdFn = int (*)(unsigned, uint64_t *);
        if (auto entryIdFn = reinterpret_cast<EntryIdFn>(dlsym(iokit, "IORegistryEntryGetRegistryEntryID"))) {
            (void)entryIdFn(port, &_registryID);
        }
    }

    uint32_t fbMark = 0u;
    const bool isBB = isBackboarddProcess();
    /* Plain 8-bit BGRA8888 uncompressed framebuffers & SDR headroom for ALL processes
     * (PanVK NativeMaliMetalPluginV2 parity: backboardd, MercuryPosterExtension, SpringBoard, etc.). */
    setenv("CA_DISABLE_FRAMEBUFFER_COMPRESSION", "1", 1);
    setenv("CA_DISPLAY_EDR_HEADROOM", "1", 1);
    setenv("CA_FP16_MIN_HEADROOM", "1e30", 1);
    setenv("CA_ALLOW_EDR_MIRRORING", "0", 1);
    CFPreferencesSetAppValue(CFSTR("CAEnableFramebufferCompression"), kCFBooleanFalse, kCFPreferencesCurrentApplication);
    CFPreferencesSetAppValue(CFSTR("CAEnableIOSurfaceCompression"), kCFBooleanFalse, kCFPreferencesCurrentApplication);
#if defined(__arm64e__)
    if (void *start = dlsym(RTLD_DEFAULT, "CARenderServerStart")) {
        const uintptr_t slide = reinterpret_cast<uintptr_t>(ptrauth_strip(start, ptrauth_key_function_pointer)) - 0x1846dce88ULL;
        const float one = 1.0f, never = 1e30f;
        const uint8_t off = 0u;
        const bool w1 = writeTaskMem(0x1e7021014ULL + slide, &one, sizeof(one));
        const bool w2 = writeTaskMem(0x1e7021104ULL + slide, &never, sizeof(never));
        const bool w3 = writeTaskMem(0x1e702116cULL + 156ULL + slide, &off, sizeof(off));
        if (isBB) {
            gDiagLink.mark(w1 ? 0x6E01u : 0x6EF1u);
            gDiagLink.mark(w2 ? 0x6E02u : 0x6EF2u);
            gDiagLink.mark(w3 ? 0x6E03u : 0x6EF3u);
            char bargs[1024];
            if (readKernelBootArgs(bargs, sizeof(bargs)) && scanBootArgToken(bargs, "fb-bgra=1")) {
                fbMark = patchFramebufferBranch24A446(0x184461928ULL + slide);
                gDiagLink.mark(fbMark);
            }
        }
    }
#endif

    auto backend = std::make_shared<XringMaliLiveBackend>();
    std::string err;
    if (!backend->open_device(err, port)) {
        if (isBackboarddProcess()) {
            gDiagLink.mark(0x68f2u);
            char txt[64];
            snprintf(txt, sizeof(txt), "PUB_V2 open fail: %.38s", err.c_str());
            gDiagLink.streamText(txt);
        }
        return nil;
    }

    _backend = std::move(backend);
    gProcessBackend = _backend;
    uint64_t expectedInit = 0u;
    (void)gProfInitUs.compare_exchange_strong(expectedInit, nmv2NowUs(), std::memory_order_relaxed);
    bool sharedCache = false;
    std::string cacheDir = resolveCacheDir(sharedCache);
    nmv2ConfigureCodeGenCache(cacheDir, resolveBackboarddSyscacheDir(), sharedCache);
    _dev = std::make_shared<NmMaliDevice>(_backend, std::move(cacheDir));
    /* Wave 2.5c (v3.2): Universal 128-entry / 192 MiB IOSurface BO idle LRU across ALL apps.
     * Eliminates +41..+57/sec BO_IMPORT Belady LRU thrash when rotating 40-100+ UI/danmaku
     * layers + CVPixelBufferPool 1080P video frames simultaneously (OOM-purged on pressure). */
    _dev->set_iosurface_idle_limits(128u, 192ULL * 1024ULL * 1024ULL);
    if (gDiagLink.port != 0u) {
        _dev->set_cb_error_callback([](NmMaliCommandBuffer &cb) {
            static std::atomic<uint32_t> sCbErr{0u};
            if (sCbErr.fetch_add(1u) < 6u) {
                char msg[64];
                std::string em = cb.last_error();
                snprintf(msg, sizeof(msg), "V2_ERR cb %.50s", em.c_str());
                gDiagLink.streamText(msg, 0x7ffeu);
                if (em.size() > 50u) {
                    snprintf(msg, sizeof(msg), "V2_ERR2 cb %.50s", em.c_str() + 50u);
                    gDiagLink.streamText(msg, 0x7ffeu);
                }
            }
        });
    }
    gProcessDev = _dev;
    if (isBackboarddProcess()) {
        gBackboarddDev = _dev;
    }
    if (sharedCache) {
        _dev->set_cache_world_readable(true);
    } else {
        _dev->set_system_cache_dir(resolveBackboarddSyscacheDir());
    }

    /* Populate _MTLDevice internal limits struct for IconRendering / CoreUI */
    fillBaseLimits(self);

    if (isBackboarddProcess()) {
        gDiagLink.mark(0x6802u);
        char pubMsg[64];
        snprintf(pubMsg, sizeof(pubMsg), "PUB_V2 ok fb=%x mk=6803", fbMark);
        gDiagLink.streamText(pubMsg);
        gDiagLink.mark(0x6803u);
    } else if (isWatchedDiagProcess()) {
        nmv2InstallAbortProbeOnce();
        gDiagLink.streamText("V2_CLI ok");
    }
    return self;
}

/* ---------------- Device Identity, Memory & Capability Queries ---------------- */

- (NSString *)name {
    return _dev ? [NSString stringWithUTF8String:_dev->name().c_str()] : @"ARM Immortalis-G925 MC16 (NativeMaliMetalV2)";
}
- (NSString *)familyName { return @"MaliG925"; }
- (NSString *)productName { return @"Immortalis-G925 MC16"; }
- (NSString *)vendorName { return @"ARM"; }
- (id)getShaderCacheKeys { return nil; }
- (BOOL)mapShaderSampleBufferWithBuffer:(id)buf capacity:(size_t)cap size:(size_t)sz {
    (void)buf; (void)cap; (void)sz;
    return NO;
}
- (void)unmapShaderSampleBuffer {}
- (void)setShaderDebugInfoCaching:(BOOL)enabled { _shaderDebugInfoCaching = enabled; }
- (BOOL)shaderDebugInfoCaching { return _shaderDebugInfoCaching; }
- (uint64_t)registryID { return _registryID; }
- (BOOL)hasUnifiedMemory { return YES; }
- (BOOL)isLowPower { return NO; }
- (BOOL)isHeadless { return NO; }
- (BOOL)isRemovable { return NO; }
- (BOOL)isNativeV2BootArgActive { return nmv2_boot_arg_enabled() ? YES : NO; }
- (NSUInteger)gpuCoreCount { return _dev ? _dev->gpu_core_count() : 16u; }
- (uint64_t)dedicatedMemorySize { return 0ULL; }
- (uint64_t)sharedMemorySize { return [NSProcessInfo processInfo].physicalMemory; }
- (NSUInteger)maxBufferLength { return _dev ? static_cast<NSUInteger>(_dev->max_buffer_length()) : (256u * 1024u * 1024u); }
- (uint64_t)recommendedMaxWorkingSetSize { return _dev ? _dev->recommended_max_working_set_size() : (6ULL << 30); }
- (NSUInteger)currentAllocatedSize { return _dev ? static_cast<NSUInteger>(_dev->current_allocated_size()) : 0u; }
- (MTLSize)maxThreadsPerThreadgroup { return MTLSizeMake(1024, 1024, 1024); }
- (NSUInteger)maxThreadgroupMemoryLength { return 32768u; }
- (NSUInteger)maxComputeThreadgroupMemory { return 32768u; }
- (NSUInteger)maxTotalComputeThreadsPerThreadgroup { return 1024u; }
- (NSUInteger)maxTextureSize2D { return 16384u; }
- (NSUInteger)maxTextureWidth2D { return 16384u; }
- (NSUInteger)maxTextureHeight2D { return 16384u; }
- (NSUInteger)maxTextureWidth1D { return 16384u; }
- (NSUInteger)maxTextureWidth3D { return 2048u; }
- (NSUInteger)maxTextureHeight3D { return 2048u; }
- (NSUInteger)maxTextureDepth3D { return 2048u; }
- (NSUInteger)maxTextureDimensionCube { return 16384u; }
- (NSUInteger)maxTextureLayers { return 2048u; }
- (NSUInteger)maxLinearTextureWidth { return 16384u; }
- (NSUInteger)maxLinearTextureHeight { return 16384u; }
- (NSUInteger)maxColorAttachments { return NM_MALI_CSF_MAX_RTS; }
- (NSUInteger)maxFragmentTextures { return 128u; }
- (NSUInteger)maxVertexTextures { return 128u; }
- (NSUInteger)maxComputeTextures { return 128u; }
- (NSUInteger)maxFragmentBuffers { return 31u; }
- (NSUInteger)maxVertexBuffers { return 31u; }
- (NSUInteger)maxComputeBuffers { return 31u; }
- (NSUInteger)maxFragmentSamplers { return 16u; }
- (NSUInteger)maxVertexSamplers { return 16u; }
- (NSUInteger)maxComputeSamplers { return 16u; }
- (NSUInteger)maxVertexAttributes { return 31u; }
- (NSUInteger)maxVertexAmplificationCount { return 1u; }
- (NSUInteger)maxViewportCount { return 1u; }
- (NSUInteger)minConstantBufferAlignmentBytes { return 16u; }
- (NSUInteger)minBufferNoCopyAlignmentBytes { return 4096u; }
- (NSUInteger)minLinearTextureAlignmentBytes { return 64u; }
- (NSUInteger)deviceLinearReadOnlyTextureAlignmentBytes { return 64u; }

- (BOOL)supportsDynamicLibraries { return NO; }
- (BOOL)supportsFunctionPointers { return NO; }
- (BOOL)supportsFunctionPointersFromRender { return NO; }
- (BOOL)supportsRenderDynamicLibraries { return NO; }
- (BOOL)supportsPullModelInterpolation { return NO; }
- (BOOL)supportsBCTextureCompression { return YES; }
- (BOOL)supportsRaytracing { return NO; }
- (BOOL)supportsRaytracingFromRender { return NO; }
- (BOOL)supportsPrimitiveMotionBlur { return NO; }
- (BOOL)supportsShaderBarycentricCoordinates { return NO; }
- (BOOL)supportsTileShaders { return NO; } /* Skips QuartzCore's 46 imageblock tile shaders cleanly */
- (BOOL)supportsImageBlocks { return NO; }
/* Native Valhall LD_TILE framebuffer fetch is wired end-to-end; QuartzCore & RenderBox
 * rely on BOTH supportsProgrammableBlending and isFramebufferReadSupported returning YES
 * for continuous-corner masks and programmable blending paths. */
- (BOOL)supportsProgrammableBlending { return YES; }
- (BOOL)isFramebufferReadSupported { return YES; }
- (BOOL)supportsBlackOrWhiteSamplerBorderColors { return YES; }
- (BOOL)supportsExtendedXR10Formats { return NO; } /* Keep Poster/SpringBoard on standard BGRA8/RGBA16F */
- (BOOL)supports32BitFloatFiltering { return YES; }
/* Metal.framework MTLPixelFormatInfoForDevice queries Apple's internal _MTLDevice aliases
 * -isFloat32FilteringSupported / -isMsaa32bSupported (not -supports32Bit*) to populate
 * MTLPixelFormatCapabilityFilter; keeping them in sync lets MPSImageBilinearScale select
 * 1-tap HW bilinear filtering on R32Float instead of 4-tap SW fallback with a Linear sampler. */
- (BOOL)isFloat32FilteringSupported { return YES; }
- (BOOL)supports32BitMSAA { return NO; }
- (BOOL)isMsaa32bSupported { return NO; }
- (BOOL)supportsQueryTextureLOD { return YES; }
- (BOOL)supportsNonUniformThreadgroupSize { return YES; }
- (BOOL)supportsMemorylessRenderTargets { return YES; }
- (BOOL)supportsSamplerReductionMode { return YES; }
- (BOOL)supportsSIMDGroup { return YES; }
- (BOOL)supportsYCBCRFormats12 { return NO; }
- (BOOL)supportsYCBCRPackedFormats12 { return NO; }
- (BOOL)isDepth24Stencil8PixelFormatSupported { return NO; }
- (BOOL)supportsArgumentBuffers { return YES; }
- (BOOL)supportsArgumentBuffersTier2 { return YES; }
- (MTLArgumentBuffersTier)argumentBuffersSupport { return MTLArgumentBuffersTier2; }
- (id<MTLArgumentEncoder>)newArgumentEncoderWithArguments:(NSArray<MTLArgumentDescriptor *> *)arguments {
    return (id<MTLArgumentEncoder>)[NMV2ArgumentEncoder _encoderWithDevice:self descriptors:arguments];
}
- (MTLReadWriteTextureTier)readWriteTextureSupport { return MTLReadWriteTextureTier2; }
- (BOOL)areProgrammableSamplePositionsSupported { return NO; }
- (BOOL)areRasterOrderGroupsSupported { return NO; }
- (BOOL)supportsRasterOrderGroups { return NO; }
- (BOOL)supportsTextureSampleCount:(NSUInteger)sampleCount { return (sampleCount == 1u || sampleCount == 4u); }
- (BOOL)supportsVertexAmplificationCount:(NSUInteger)count { return count == 1u; }
- (BOOL)supportsRasterizationRateMapWithLayerCount:(NSUInteger)count { (void)count; return NO; }
- (BOOL)supportsPrimitiveType:(NSUInteger)prim { (void)prim; return YES; }
- (BOOL)supportsTextureWriteRoundingMode:(NSUInteger)mode { return mode == 0u; }
- (id)newResourceGroupFromResources:(const id __unsafe_unretained [])resources count:(NSUInteger)count {
    NSMutableArray *arr = [NSMutableArray arrayWithCapacity:count];
    for (NSUInteger i = 0; i < count; ++i) {
        if (resources && resources[i]) [arr addObject:resources[i]];
    }
    return arr;
}

- (NSUInteger)minimumLinearTextureAlignmentForPixelFormat:(MTLPixelFormat)format {
    return _dev ? _dev->minimum_linear_texture_alignment(mtlPixelFormatToCsf(format)) : 64u;
}
- (NSUInteger)minLinearTextureAlignmentForPixelFormat:(MTLPixelFormat)format {
    return [self minimumLinearTextureAlignmentForPixelFormat:format];
}
- (NSUInteger)minimumTextureBufferAlignmentForPixelFormat:(MTLPixelFormat)format {
    return [self minimumLinearTextureAlignmentForPixelFormat:format];
}
/* CoreImage / IconRendering allocate small 56x56 IOSurfaces aligned to 16 B (nm03 P0-1).
 * Keep ONLY the two IOSurface alignment SPIs at 16 B (backed by NmMaliDevice's transparent
 * 64B-pitched shadow BO fallback whenever bpr/offset fails Mali's 64 B linear alignment),
 * while keeping all non-IOSurface linear texture alignment SPIs strictly at 64 B. */
- (NSUInteger)iosurfaceReadOnlyTextureAlignmentBytes { return 16u; }
- (NSUInteger)iosurfaceTextureAlignmentBytes { return 16u; }
- (NSUInteger)linearTextureAlignmentBytes { return 64u; }
- (NSUInteger)deviceLinearTextureAlignmentBytes { return 64u; }
- (NSUInteger)linearTextureArrayAlignmentBytes { return 64u; }
- (NSUInteger)linearTextureArrayAlignmentSlice { return 64u; }
- (NSUInteger)minLinearTextureBaseAddressAlignmentForDescriptor:(MTLTextureDescriptor *)desc {
    (void)desc;
    return 64u;
}
- (NSUInteger)minLinearTexturePitchAlignmentForDescriptor:(MTLTextureDescriptor *)desc
                                         mustMatchExactly:(NSUInteger *)mustMatchExactly {
    (void)desc;
    if (mustMatchExactly) *mustMatchExactly = 0u;
    return 64u;
}

- (MTLSizeAndAlign)heapTextureSizeAndAlignWithDescriptor:(MTLTextureDescriptor *)desc {
    MTLSizeAndAlign sa = {4096u, 4096u};
    if (_dev && desc) {
        uint64_t sz = 0u, al = 4096u;
        _dev->heap_texture_size_and_align(mtlTexDescToNm(desc), sz, al);
        sa.size = static_cast<NSUInteger>(sz);
        sa.align = static_cast<NSUInteger>(al);
    }
    return sa;
}

- (MTLSizeAndAlign)heapBufferSizeAndAlignWithLength:(NSUInteger)length options:(MTLResourceOptions)options {
    (void)options;
    MTLSizeAndAlign sa = {256u, 256u};
    if (_dev) {
        uint64_t sz = 0u, al = 256u;
        _dev->heap_buffer_size_and_align(static_cast<uint64_t>(length), sz, al);
        sa.size = static_cast<NSUInteger>(sz);
        sa.align = static_cast<NSUInteger>(al);
    }
    return sa;
}

- (BOOL)nmv2SupportsFamily:(MTLGPUFamily)gpuFamily callerAddr:(void *)retAddr {
    const NSInteger fam = static_cast<NSInteger>(gpuFamily);
    if (fam >= 1003 && fam < 2000) {
        Dl_info caller{};
        if (retAddr && dladdr(retAddr, &caller) && caller.dli_fname) {
            if (strstr(caller.dli_fname, "/RenderBox.framework/")) {
                return NO;
            }
        }
    }
    /* Match proven iPadOS 27.0.1 V1 capability envelope (NativeMetalCapabilities.rs:166):
     * Apple1..3 + Common1..2 only; never advertise Apple4+ imageblock/tile or unverified Metal3 paths. */
    switch (gpuFamily) {
    case MTLGPUFamilyCommon1:
    case MTLGPUFamilyCommon2:
    case MTLGPUFamilyApple1:
    case MTLGPUFamilyApple2:
    case MTLGPUFamilyApple3:
        return YES;
    default:
        return NO;
    }
}

- (BOOL)supportsFamily:(MTLGPUFamily)gpuFamily {
    return [self nmv2SupportsFamily:gpuFamily callerAddr:__builtin_return_address(0)];
}

- (BOOL)supportsFeatureSet:(MTLFeatureSet)featureSet {
    static const uint8_t kFamilies[] = {1,2,1,2,3,1,2,3,1,2,3,4,1,2,3,4,5};
    if (static_cast<NSUInteger>(featureSet) >= sizeof(kFamilies)) return NO;
    const MTLGPUFamily fam = static_cast<MTLGPUFamily>(MTLGPUFamilyApple1 + kFamilies[featureSet] - 1);
    return [self nmv2SupportsFamily:fam callerAddr:__builtin_return_address(0)];
}

/* ---------------- Resource & Queue Creation ---------------- */

- (id)newCommandQueue {
    if (!_dev) return nil;
    NMV2CommandQueue *q = [[NMV2CommandQueue alloc] init];
    q.device = self;
    q->_impl = _dev->new_command_queue();
    return q;
}
- (id)newCommandQueueWithMaxCommandBufferCount:(NSUInteger)maxCommandBufferCount {
    (void)maxCommandBufferCount;
    return [self newCommandQueue];
}
- (id)newCommandQueueWithDescriptor:(MTLCommandQueueDescriptor *)descriptor {
    (void)descriptor;
    return [self newCommandQueue];
}

- (id)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options {
    (void)options;
    if (!_dev) return nil;
    std::string err;
    auto b = _dev->new_buffer(static_cast<uint64_t>(length), nullptr, err);
    if (!b) return nil;
    NMV2Buffer *obj = [[NMV2Buffer alloc] init];
    obj.device = self;
    obj->_impl = std::move(b);
    return obj;
}

- (id)newBufferWithBytes:(const void *)pointer length:(NSUInteger)length options:(MTLResourceOptions)options {
    (void)options;
    if (!_dev || !pointer) return nil;
    std::string err;
    auto b = _dev->new_buffer(static_cast<uint64_t>(length), pointer, err);
    if (!b) return nil;
    NMV2Buffer *obj = [[NMV2Buffer alloc] init];
    obj.device = self;
    obj->_impl = std::move(b);
    return obj;
}

- (id)newBufferWithBytesNoCopy:(void *)pointer
                        length:(NSUInteger)length
                       options:(MTLResourceOptions)options
                   deallocator:(void (^)(void *pointer, NSUInteger length))deallocator {
    (void)options;
    if (!_dev || !pointer || length == 0u) return nil;
    void (^copied)(void *, NSUInteger) = deallocator ? [deallocator copy] : nil;
    std::function<void()> cb;
    if (copied) {
        cb = [copied, pointer, length]() { copied(pointer, length); };
    }
    std::string err;
    auto b = _dev->new_buffer_no_copy(pointer, static_cast<uint64_t>(length), false, std::move(cb), err);
    if (!b) return nil;
    NMV2Buffer *obj = [[NMV2Buffer alloc] init];
    obj.device = self;
    obj->_impl = std::move(b);
    return obj;
}

- (id)newBufferWithDescriptor:(id)descriptor {
    if (!descriptor) return nil;
    NSUInteger length = 0u;
    MTLResourceOptions options = MTLResourceStorageModeShared;
    void *contents = nullptr;
    BOOL noCopy = NO;
    void (^deallocator)(void *, NSUInteger) = nil;
    if ([descriptor respondsToSelector:@selector(length)]) {
        length = ((NSUInteger (*)(id, SEL))objc_msgSend)(descriptor, @selector(length));
    }
    if ([descriptor respondsToSelector:@selector(resourceOptions)]) {
        options = ((MTLResourceOptions (*)(id, SEL))objc_msgSend)(descriptor, @selector(resourceOptions));
    }
    if ([descriptor respondsToSelector:@selector(contents)]) {
        contents = ((void *(*)(id, SEL))objc_msgSend)(descriptor, @selector(contents));
    }
    const SEL noCopySel = sel_registerName("noCopy");
    if ([descriptor respondsToSelector:noCopySel]) {
        noCopy = ((BOOL (*)(id, SEL))objc_msgSend)(descriptor, noCopySel);
    }
    const SEL deallocSel = sel_registerName("deallocator");
    if ([descriptor respondsToSelector:deallocSel]) {
        deallocator = ((void (^(*)(id, SEL))(void *, NSUInteger))objc_msgSend)(descriptor, deallocSel);
    }
    if (length == 0u) return nil;
    if (contents) {
        if (noCopy) {
            return [self newBufferWithBytesNoCopy:contents length:length options:options deallocator:deallocator];
        }
        return [self newBufferWithBytes:contents length:length options:options];
    }
    return [self newBufferWithLength:length options:options];
}

- (id)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor {
    if (!_dev || !descriptor) return nil;
    std::string err;
    auto t = _dev->new_texture(mtlTexDescToNm(descriptor), err);
    if (!t) {
        if (gDiagLink.port != 0u) {
            /* W4-3: Deduplicate V2_ERR tex per unique pixelFormat (up to 16 distinct formats)
             * so repeated unsupported-format probes (e.g. PVRTC 160/162/166) cannot starve
             * diagnostics for later texture creation failures. */
            static std::atomic<uint64_t> sSeenTexErrFmt[16]{};
            const uint64_t key =
                static_cast<uint64_t>(static_cast<uint32_t>(descriptor.pixelFormat)) | (1ull << 63);
            bool shouldLog = false;
            for (size_t i = 0u; i < 16u; ++i) {
                uint64_t cur = sSeenTexErrFmt[i].load(std::memory_order_relaxed);
                if (cur == key) break;
                if (cur == 0ull) {
                    if (sSeenTexErrFmt[i].compare_exchange_strong(cur, key, std::memory_order_acq_rel)) {
                        shouldLog = true;
                        break;
                    }
                    if (cur == key) break;
                }
            }
            if (shouldLog) {
                char msg[64];
                snprintf(msg, sizeof(msg), "V2_ERR tex fmt=%lu %lux%lu %.22s",
                         static_cast<unsigned long>(descriptor.pixelFormat),
                         static_cast<unsigned long>(descriptor.width),
                         static_cast<unsigned long>(descriptor.height),
                         err.c_str());
                gDiagLink.streamText(msg, 0x7ffeu);
            }
        }
        return nil;
    }
    NMV2Texture *obj = [[NMV2Texture alloc] init];
    obj.device = self;
    obj->_impl = std::move(t);
    obj->_usage = descriptor.usage;
    obj->_swizzleKey = nmv2SwizzleKeyFromDescriptor(descriptor);
    return obj;
}

- (id)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor
                     iosurface:(IOSurfaceRef)iosurface
                         plane:(NSUInteger)plane {
    if (!_dev || !descriptor || !iosurface) return nil;

    const size_t planes = IOSurfaceGetPlaneCount(iosurface);
    if (planes ? (plane >= planes) : (plane != 0u)) return nil;

    /* Wave 2.5 V3.3 (T108): Helper to attach CB-scoped IOSurfaceIncrementUseCount hooks for backboardd.
     * Holding IOSurfaceIncrementUseCount on NMV2Texture lifetime permanently exhausts CAImageQueue /
     * BWPixelBufferPool / ScreenshotServicesService rings when QuartzCore caches MTLTextures across frames! */
    auto makeBackboarddUseHooks = [&](IOSurfaceRef surf, uint32_t surfaceId, std::shared_ptr<void> guard)
        -> std::shared_ptr<NmMaliTexture::SurfaceUseHooks> {
        if (!isBackboarddProcess() || !surf) return nullptr;
        auto hooks = std::make_shared<NmMaliTexture::SurfaceUseHooks>();
        hooks->dedup_key = surfaceId ? static_cast<uint64_t>(surfaceId) : reinterpret_cast<uint64_t>(surf);
        hooks->owner_guard = guard;
        hooks->inc_use = [guard, surf]() {
            CFRetain(surf);
            IOSurfaceIncrementUseCount(surf);
        };
        hooks->dec_use = [guard, surf]() {
            IOSurfaceDecrementUseCount(surf);
            CFRelease(surf);
        };
        return hooks;
    };

    /* Wave 2.5 V3.1: Native Apple private bi-planar YCbCr->RGB Metal formats (500..527).
     * Fixes Photos.app monochrome red thumbnails (24A446 Tungsten.framework skips _setupYCbCrMatrices
     * on iPadOS 27 and sets FC[4]=0 when f=500 returns nil) AND backboardd f=500 video/HEIC compositing! */
    nm::mali::rt::NmYcbcrFormatSpec ycbcrSpec{};
    if (nm::mali::rt::nm_mali_decode_ycbcr_2p_format(
            static_cast<uint64_t>(descriptor.pixelFormat), ycbcrSpec)) {
        const MTLTextureUsage u = descriptor.usage;
        const bool wantsWrite = (u != MTLTextureUsageUnknown) &&
                                ((u & (MTLTextureUsageRenderTarget | MTLTextureUsageShaderWrite)) != 0);
        if (plane != 0u || planes < 2u || wantsWrite || nmv2ReadDescriptorRotation(descriptor) != 0u) {
            return nil;
        }
        const uint32_t reqW = static_cast<uint32_t>(descriptor.width ? descriptor.width : IOSurfaceGetWidthOfPlane(iosurface, 0u));
        const uint32_t reqH = static_cast<uint32_t>(descriptor.height ? descriptor.height : IOSurfaceGetHeightOfPlane(iosurface, 0u));
        const uint32_t fourcc = IOSurfaceGetPixelFormat(iosurface);
        const bool fullRange = nm::mali::rt::nm_mali_ycbcr_fourcc_is_full_range(fourcc);
        std::string matName;
        if (CFTypeRef mval = IOSurfaceCopyValue(iosurface, CFSTR("IOSurfaceYCbCrMatrix"))) {
            if (CFGetTypeID(mval) == CFStringGetTypeID()) {
                char mbuf[64] = {};
                if (CFStringGetCString(static_cast<CFStringRef>(mval), mbuf, sizeof(mbuf), kCFStringEncodingUTF8)) {
                    matName = mbuf;
                }
            }
            CFRelease(mval);
        }
        const nm::mali::rt::NmYcbcrMatrix matrix = nm::mali::rt::nm_mali_ycbcr_matrix_from_name(matName.c_str(), reqH);
        const uint32_t sid = IOSurfaceGetID(iosurface);
        auto surfGuard = std::shared_ptr<void>(
            const_cast<void *>(CFRetain(iosurface)),
            [](void *p) { if (p) CFRelease(static_cast<IOSurfaceRef>(p)); });
        std::string yerr;
        auto yt = _dev->new_texture_from_ycbcr_iosurface(
            ycbcrSpec, matrix, fullRange, reqW, reqH, sid,
            [surfGuard, iosurface]() -> uint32_t { return IOSurfaceGetSeed(iosurface); },
            [surfGuard, iosurface](nm::mali::rt::NmYcbcrLockedPlanes &lp) -> bool {
                if (IOSurfaceLock(iosurface, kIOSurfaceLockReadOnly, nullptr) != KERN_SUCCESS) return false;
                const void *root_base = IOSurfaceGetBaseAddress(iosurface);
                const size_t alloc_sz = IOSurfaceGetAllocSize(iosurface);
                lp.plane0 = static_cast<const uint8_t *>(IOSurfaceGetBaseAddressOfPlane(iosurface, 0u));
                lp.plane0_bpr = static_cast<uint32_t>(IOSurfaceGetBytesPerRowOfPlane(iosurface, 0u));
                lp.plane0_w = static_cast<uint32_t>(IOSurfaceGetWidthOfPlane(iosurface, 0u));
                lp.plane0_h = static_cast<uint32_t>(IOSurfaceGetHeightOfPlane(iosurface, 0u));
                lp.plane1 = static_cast<const uint8_t *>(IOSurfaceGetBaseAddressOfPlane(iosurface, 1u));
                lp.plane1_bpr = static_cast<uint32_t>(IOSurfaceGetBytesPerRowOfPlane(iosurface, 1u));
                lp.plane1_w = static_cast<uint32_t>(IOSurfaceGetWidthOfPlane(iosurface, 1u));
                lp.plane1_h = static_cast<uint32_t>(IOSurfaceGetHeightOfPlane(iosurface, 1u));
                if (!root_base || alloc_sz == 0u || !lp.plane0 || !lp.plane1) {
                    (void)IOSurfaceUnlock(iosurface, kIOSurfaceLockReadOnly, nullptr);
                    return false;
                }
                const uintptr_t rb = reinterpret_cast<uintptr_t>(root_base);
                const uintptr_t p0 = reinterpret_cast<uintptr_t>(lp.plane0);
                const uintptr_t p1 = reinterpret_cast<uintptr_t>(lp.plane1);
                if (p0 < rb || (p0 - rb) >= alloc_sz || p1 < rb || (p1 - rb) >= alloc_sz) {
                    (void)IOSurfaceUnlock(iosurface, kIOSurfaceLockReadOnly, nullptr);
                    return false;
                }
                lp.plane0_avail_bytes = static_cast<uint64_t>(alloc_sz - (p0 - rb));
                lp.plane1_avail_bytes = static_cast<uint64_t>(alloc_sz - (p1 - rb));
                return true;
            },
            [surfGuard, iosurface]() {
                (void)IOSurfaceUnlock(iosurface, kIOSurfaceLockReadOnly, nullptr);
            },
            surfGuard, yerr);
        if (!yt) {
            if (gDiagLink.port != 0u) {
                static std::atomic<uint32_t> sYcbcrErr{0u};
                if (sYcbcrErr.fetch_add(1u) < 4u) {
                    char msg[64];
                    snprintf(msg, sizeof(msg), "V2_ERR ycbcr f=%lu %.34s",
                             static_cast<unsigned long>(descriptor.pixelFormat), yerr.c_str());
                    gDiagLink.streamText(msg, 0x7ffeu);
                }
            }
            return nil;
        }
        if (auto hooks = makeBackboarddUseHooks(iosurface, sid, surfGuard)) {
            yt->set_surface_use_hooks(std::move(hooks));
        }
        CFRetain(iosurface);
        NMV2Texture *obj = [[NMV2Texture alloc] init];
        obj.device = self;
        obj->_impl = std::move(yt);
        obj->_usage = descriptor.usage ? descriptor.usage : MTLTextureUsageShaderRead;
        obj->_swizzleKey = nmv2SwizzleKeyFromDescriptor(descriptor);
        obj->_iosurface = iosurface;
        obj->_iosurfacePlane = 0u;
        obj->_iosurfaceUseCounted = false;
        obj->_logicalPixelFormat = descriptor.pixelFormat;
        return obj;
    }

    (void)IOSurfaceLock(iosurface, kIOSurfaceLockReadOnly, nullptr);
    void *root_base = IOSurfaceGetBaseAddress(iosurface);
    void *plane_addr = planes ? IOSurfaceGetBaseAddressOfPlane(iosurface, plane) : root_base;
    size_t bpr = planes ? IOSurfaceGetBytesPerRowOfPlane(iosurface, plane)
                        : IOSurfaceGetBytesPerRow(iosurface);
    size_t plane_w = planes ? IOSurfaceGetWidthOfPlane(iosurface, plane)
                            : IOSurfaceGetWidth(iosurface);
    size_t plane_h = planes ? IOSurfaceGetHeightOfPlane(iosurface, plane)
                            : IOSurfaceGetHeight(iosurface);
    size_t alloc_sz = IOSurfaceGetAllocSize(iosurface);
    uint32_t sid = IOSurfaceGetID(iosurface);
    (void)IOSurfaceUnlock(iosurface, kIOSurfaceLockReadOnly, nullptr);

    size_t b3a8[4] = {};
    if (!bpr && plane < 2u && root_base && b3a8PlanesFallback(iosurface, alloc_sz, b3a8)) {
        plane_addr = static_cast<uint8_t *>(root_base) + b3a8[plane * 2u];
        bpr = b3a8[plane * 2u + 1u];
    }
    if (!root_base || !plane_addr || bpr == 0u || alloc_sz == 0u) {
        if (gDiagLink.port != 0u) {
            static std::atomic<uint32_t> sSurfArgErr{0u};
            if (sSurfArgErr.fetch_add(1u) < 4u) {
                char msg[64];
                snprintf(msg, sizeof(msg), "V2_ERR iosurf0 fmt=%lu p=%lu bpr=%zu",
                         static_cast<unsigned long>(descriptor.pixelFormat),
                         static_cast<unsigned long>(plane), bpr);
                gDiagLink.streamText(msg, 0x7ffeu);
            }
        }
        return nil;
    }
    const uintptr_t rbase = reinterpret_cast<uintptr_t>(root_base);
    const uintptr_t pbase = reinterpret_cast<uintptr_t>(plane_addr);
    if (pbase < rbase || (pbase - rbase) >= alloc_sz) return nil;
    const uint64_t plane_offset = static_cast<uint64_t>(pbase - rbase);

    NmTextureDescriptor td = mtlTexDescToNm(descriptor);
    td.storage_mode = NmStorageMode::Shared;
    td.allow_afbc = false;

    /* Phase 5 P5-4: Scope DPU RCH9 scanout fencing strictly to real display scanout surfaces
     * (3200x2136 or 2136x3200 on violin), matching Stage-9D PanVK and avoiding wasted scanout
     * fences on small offscreen render-target IOSurfaces. */
    const bool is_display_size = (td.width == 3200u && td.height == 2136u) ||
                                 (td.width == 2136u && td.height == 3200u);
    const bool is_scanout = isBackboarddProcess() && td.render_target && is_display_size;
    CFRetain(iosurface);
    /* Retain IOSurface inside a shared_ptr guard captured by seed_reader so async queue worker never hits UAF after NMV2Texture dealloc! */
    auto surfGuard = std::shared_ptr<void>(
        const_cast<void *>(CFRetain(iosurface)),
        [](void *p) { if (p) CFRelease(static_cast<IOSurfaceRef>(p)); });
    std::string err;
    /* Phase 6 P6-1/P6-2: Unified root-base import for single-plane & bi-planar ('420f'/'420v'/'x420') IOSurfaces
     * with shared host_alias_va_ for selector 25/26 dedup + transparent 64B shadow fallback for odd-stride planes. */
    /* Wave 2.4 v2 + Wave 2.5 V3.3 (T108): pass surfGuard as owner_guard AND attach CB-scoped use-count hooks
     * (never holding IOSurfaceIncrementUseCount on NMV2Texture lifetime!). */
    auto t = _dev->new_texture_from_iosurface_planar(
        td, root_base, static_cast<uint64_t>(alloc_sz), plane_offset, static_cast<uint32_t>(bpr), sid,
        [surfGuard, iosurface]() -> uint32_t { return IOSurfaceGetSeed(iosurface); },
        is_scanout, err, surfGuard,
        static_cast<uint32_t>(plane_w), static_cast<uint32_t>(plane_h));
    if (!t) {
        CFRelease(iosurface);
        if (gDiagLink.port != 0u) {
            static std::atomic<uint32_t> sSurfErr{0u};
            if (sSurfErr.fetch_add(1u) < 6u) {
                char msg[64];
                snprintf(msg, sizeof(msg), "V2_ERR iosurf f=%lu %.36s",
                         static_cast<unsigned long>(descriptor.pixelFormat), err.c_str());
                gDiagLink.streamText(msg, 0x7ffeu);
            }
        }
        return nil;
    }

    if (t && gDiagLink.port != 0u && !isBackboarddProcess() && isWatchedDiagProcess()) {
        static std::atomic<uint32_t> sIosLog{0u};
        const uint32_t idx = sIosLog.fetch_add(1u);
        if (idx < 4u) {
            const uint64_t t0 = gProfInitUs.load(std::memory_order_relaxed);
            const uint64_t dtMs = t0 ? ((nmv2NowUs() - t0) / 1000u) : 0u;
            char msg[64];
            snprintf(msg, sizeof(msg), "V2_IOS #%u t=%llu %ux%u bpr=%zu sh=%d",
                     idx + 1u, static_cast<unsigned long long>(dtMs),
                     td.width, td.height, bpr, t->is_shadow_alias() ? 1 : 0);
            gDiagLink.streamText(msg, 0x7ffeu);
        }
    }

    if (auto hooks = makeBackboarddUseHooks(iosurface, sid, surfGuard)) {
        t->set_surface_use_hooks(std::move(hooks));
    }
    NMV2Texture *obj = [[NMV2Texture alloc] init];
    obj.device = self;
    obj->_impl = std::move(t);
    obj->_usage = descriptor.usage;
    obj->_swizzleKey = nmv2SwizzleKeyFromDescriptor(descriptor);
    obj->_iosurface = iosurface;
    obj->_iosurfacePlane = plane;
    obj->_iosurfaceUseCounted = false;
    return obj;
}

- (id)newTextureLayoutWithDescriptor:(MTLTextureDescriptor *)descriptor
                isHeapOrBufferBacked:(BOOL)isHeapOrBufferBacked {
    (void)isHeapOrBufferBacked;
    NMV2LinearTextureLayout *layout = [NMV2LinearTextureLayout layoutWithDescriptor:descriptor];
    if (layout && gDiagLink.port != 0u) {
        static std::atomic<uint32_t> sTxlLog{0u};
        const uint32_t idx = sTxlLog.fetch_add(1u);
        if (idx < 3u) {
            char msg[64];
            snprintf(msg, sizeof(msg), "V2_TXL #%u f=%lu %lux%lu sz=%lu",
                     idx + 1u,
                     static_cast<unsigned long>(descriptor.pixelFormat),
                     static_cast<unsigned long>(descriptor.width),
                     static_cast<unsigned long>(descriptor.height),
                     static_cast<unsigned long>(layout.size));
            gDiagLink.streamText(msg, 0x7ffeu);
        }
    }
    return layout;
}

- (id)newTextureWithBytesNoCopy:(void *)bytes
                         length:(NSUInteger)length
                     descriptor:(MTLTextureDescriptor *)descriptor
                    deallocator:(void (^)(void *pointer, NSUInteger length))deallocator {
    if (!_dev || !bytes || !descriptor) return nil;
    if (NMV2LinearTextureLayout *layout = [NMV2LinearTextureLayout layoutWithDescriptor:descriptor]) {
        if (length == 0u) length = layout.size;
        if (length < layout.size) {
            if (gDiagLink.port != 0u) {
                static std::atomic<uint32_t> sTxncErr{0u};
                if (sTxncErr.fetch_add(1u) < 4u) {
                    char msg[64];
                    snprintf(msg, sizeof(msg), "V2_ERR txnc f=%lu len=%lu<%lu",
                             static_cast<unsigned long>(descriptor.pixelFormat),
                             static_cast<unsigned long>(length),
                             static_cast<unsigned long>(layout.size));
                    gDiagLink.streamText(msg, 0x7ffeu);
                }
            }
            return nil;
        }
        MTLTextureDescriptor *shared = [descriptor copy];
        shared.storageMode = MTLStorageModeShared;
        id<MTLTexture> tex = [self newTextureWithDescriptor:shared];
        if (!tex) return nil;
        [layout upload:static_cast<const uint8_t *>(bytes) into:tex];
        if (deallocator) {
            objc_setAssociatedObject(
                tex,
                &sNmv2MemoryReleaseKey,
                [[NMV2MemoryRelease alloc] initWithBytes:bytes length:length deallocator:deallocator],
                OBJC_ASSOCIATION_RETAIN_NONATOMIC);
        }
        if (gDiagLink.port != 0u) {
            static std::atomic<uint32_t> sTxncLog{0u};
            const uint32_t idx = sTxncLog.fetch_add(1u);
            if (idx < 3u) {
                char msg[64];
                snprintf(msg, sizeof(msg), "V2_TXNC #%u f=%lu %lux%lu sz=%lu",
                         idx + 1u,
                         static_cast<unsigned long>(descriptor.pixelFormat),
                         static_cast<unsigned long>(descriptor.width),
                         static_cast<unsigned long>(descriptor.height),
                         static_cast<unsigned long>(length));
                gDiagLink.streamText(msg, 0x7ffeu);
            }
        }
        return tex;
    }
    if (length == 0u) return nil;
    NMV2Buffer *buf = [self newBufferWithBytesNoCopy:bytes
                                              length:length
                                             options:MTLResourceStorageModeShared
                                         deallocator:deallocator];
    if (!buf) return nil;
    const NmTextureDescriptor td = mtlTexDescToNm(descriptor);
    const uint32_t bpp = nm_mali_csf_format_bpp(td.format);
    if (bpp == 0u) return nil;
    const NSUInteger min_bpr = std::max<NSUInteger>(64u, ((static_cast<NSUInteger>(td.width) * bpp) + 63u) & ~63u);
    return [buf newTextureWithDescriptor:descriptor offset:0u bytesPerRow:min_bpr];
}

- (id)newHeapWithDescriptor:(MTLHeapDescriptor *)descriptor {
    if (!_dev || !descriptor || descriptor.size == 0u) return nil;
    std::string err;
    auto h = _dev->new_heap(static_cast<uint64_t>(descriptor.size),
                            mtlStorageModeToNm(descriptor.storageMode), err);
    if (!h) return nil;
    NMV2Heap *obj = [[NMV2Heap alloc] init];
    obj.device = self;
    obj->_impl = std::move(h);
    obj->_heapType = descriptor.type;
    return obj;
}

- (id)newFence {
    if (!_dev) return nil;
    NMV2Fence *obj = [[NMV2Fence alloc] init];
    obj.device = self;
    obj->_impl = _dev->new_fence();
    return obj;
}

- (id)newEvent {
    if (!_dev) return nil;
    NMV2Event *obj = [[NMV2Event alloc] init];
    obj.device = self;
    obj->_impl = _dev->new_event();
    return obj;
}

- (id)newSharedEvent {
    if (!_dev) return nil;
    NMV2SharedEvent *obj = [[NMV2SharedEvent alloc] init];
    obj.device = self;
    obj->_impl = _dev->new_shared_event();
    return obj;
}
- (id)newSharedEventWithOptions:(NSUInteger)options {
    (void)options;
    return [self newSharedEvent];
}

- (id)newSamplerStateWithDescriptor:(MTLSamplerDescriptor *)descriptor {
    if (!_dev || !descriptor) return nil;
    NmSamplerDescriptor sd{};
    sd.use_extended = true;
    sd.linear_filter = (descriptor.minFilter == MTLSamplerMinMagFilterLinear ||
                        descriptor.magFilter == MTLSamplerMinMagFilterLinear);
    sd.clamp_to_edge = (descriptor.sAddressMode == MTLSamplerAddressModeClampToEdge);
    sd.normalized_coords = descriptor.normalizedCoordinates ? true : false;
    sd.min_filter = (descriptor.minFilter == MTLSamplerMinMagFilterLinear) ? 1u : 0u;
    sd.mag_filter = (descriptor.magFilter == MTLSamplerMinMagFilterLinear) ? 1u : 0u;
    sd.mip_filter = (descriptor.mipFilter == MTLSamplerMipFilterLinear) ? 2u
                  : (descriptor.mipFilter == MTLSamplerMipFilterNearest ? 1u : 0u);
    sd.address_s = mtlAddressModeToAir(descriptor.sAddressMode);
    sd.address_t = mtlAddressModeToAir(descriptor.tAddressMode);
    sd.address_r = mtlAddressModeToAir(descriptor.rAddressMode);
    sd.compare_func = mtlCompareToAirSamplerCmp(descriptor.compareFunction);
    sd.max_anisotropy = static_cast<uint32_t>(descriptor.maxAnisotropy ? descriptor.maxAnisotropy : 1u);
    const bool usesBorderColor =
        (descriptor.sAddressMode == MTLSamplerAddressModeClampToBorderColor) ||
        (descriptor.tAddressMode == MTLSamplerAddressModeClampToBorderColor) ||
        (descriptor.rAddressMode == MTLSamplerAddressModeClampToBorderColor);
    sd.border_color = usesBorderColor ? mtlBorderColorToAir(descriptor.borderColor) : 0u;
    sd.lod_min = descriptor.lodMinClamp;
    sd.lod_max = descriptor.lodMaxClamp;
    NMV2SamplerState *obj = [[NMV2SamplerState alloc] init];
    obj.device = self;
    obj->_impl = _dev->new_sampler(sd);
    return obj;
}

- (id)newDepthStencilStateWithDescriptor:(MTLDepthStencilDescriptor *)descriptor {
    if (!_dev || !descriptor) return nil;
    NmMaliCsfDepthStencilState ds{};
    ds.depth_test_enable = (descriptor.depthCompareFunction != MTLCompareFunctionAlways) || descriptor.depthWriteEnabled;
    ds.depth_write_enable = descriptor.depthWriteEnabled ? true : false;
    ds.depth_compare = mtlCompareToCsf(descriptor.depthCompareFunction);
    if (descriptor.frontFaceStencil || descriptor.backFaceStencil) {
        MTLStencilDescriptor *f = descriptor.frontFaceStencil;
        MTLStencilDescriptor *b = descriptor.backFaceStencil ?: f;
        ds.stencil_test_enable = true;
        if (f) {
            ds.front_compare = mtlCompareToCsf(f.stencilCompareFunction);
            ds.front_fail = mtlStencilOpToCsf(f.stencilFailureOperation);
            ds.front_zfail = mtlStencilOpToCsf(f.depthFailureOperation);
            ds.front_zpass = mtlStencilOpToCsf(f.depthStencilPassOperation);
            ds.read_mask = static_cast<uint8_t>(f.readMask & 0xFFu);
            ds.write_mask = static_cast<uint8_t>(f.writeMask & 0xFFu);
        } else {
            ds.front_compare = NM_MALI_CSF_CMP_ALWAYS;
            ds.front_fail = NM_MALI_CSF_STENCIL_KEEP;
            ds.front_zfail = NM_MALI_CSF_STENCIL_KEEP;
            ds.front_zpass = NM_MALI_CSF_STENCIL_KEEP;
            ds.read_mask = 0xFFu;
            ds.write_mask = 0u;
        }
        if (b) {
            ds.back_compare = mtlCompareToCsf(b.stencilCompareFunction);
            ds.back_fail = mtlStencilOpToCsf(b.stencilFailureOperation);
            ds.back_zfail = mtlStencilOpToCsf(b.depthFailureOperation);
            ds.back_zpass = mtlStencilOpToCsf(b.depthStencilPassOperation);
            ds.back_read_mask = static_cast<uint8_t>(b.readMask & 0xFFu);
            ds.back_write_mask = static_cast<uint8_t>(b.writeMask & 0xFFu);
            ds.has_separate_back_masks = true;
        }
    }
    auto stencilReads = [](MTLStencilDescriptor *s) -> bool {
        if (!s) return false;
        return s.stencilCompareFunction != MTLCompareFunctionAlways ||
               s.stencilFailureOperation != MTLStencilOperationKeep ||
               s.depthFailureOperation != MTLStencilOperationKeep ||
               s.depthStencilPassOperation != MTLStencilOperationKeep;
    };
    auto stencilWrites = [](MTLStencilDescriptor *s) -> bool {
        if (!s || (s.writeMask & 0xFFu) == 0u) return false;
        return s.stencilFailureOperation != MTLStencilOperationKeep ||
               s.depthFailureOperation != MTLStencilOperationKeep ||
               s.depthStencilPassOperation != MTLStencilOperationKeep;
    };
    NMV2DepthStencilState *obj = [[NMV2DepthStencilState alloc] init];
    obj.device = self;
    obj->_impl = _dev->new_depth_stencil_state(ds);
    obj->_readsDepth = (descriptor.depthCompareFunction != MTLCompareFunctionAlways) ? YES : NO;
    obj->_writesDepth = descriptor.depthWriteEnabled ? YES : NO;
    obj->_readsStencil = (stencilReads(descriptor.frontFaceStencil) || stencilReads(descriptor.backFaceStencil)) ? YES : NO;
    obj->_writesStencil = (stencilWrites(descriptor.frontFaceStencil) || stencilWrites(descriptor.backFaceStencil)) ? YES : NO;
    return obj;
}

/* ---------------- Library & Pipeline Creation ---------------- */

- (id<MTLFunction>)newFunctionWithGLESIR:(const void *)ir
                       inputsDescription:(dispatch_data_t)inputsDesc
                            functionType:(MTLFunctionType)fnType {
    (void)inputsDesc;
    if (!_dev || !ir) {
        emitGlesIrErr("null dev/ir");
        return nil;
    }
    if (fnType != MTLFunctionTypeVertex && fnType != MTLFunctionTypeFragment) {
        char buf[48];
        snprintf(buf, sizeof(buf), "bad fnType=%lu", static_cast<unsigned long>(fnType));
        emitGlesIrErr(buf);
        return nil;
    }
    uint32_t bodyLen = 0u;
    memcpy(&bodyLen, ir, sizeof(bodyLen));
    if (bodyLen < 4u || bodyLen > (16u << 20)) {
        char buf[48];
        snprintf(buf, sizeof(buf), "bad bodyLen=%u", bodyLen);
        emitGlesIrErr(buf);
        return nil;
    }
    const uint8_t *irPayload = static_cast<const uint8_t *>(ir) + 4u;
    const size_t payloadLen = static_cast<size_t>(bodyLen);
    uint32_t irKind = 0u;
    memcpy(&irKind, irPayload, sizeof(irKind));

    uint8_t digest[CC_SHA256_DIGEST_LENGTH] = {};
    {
        CC_SHA256_CTX ctx;
        CC_SHA256_Init(&ctx);
        static const char kDom[] = "NMV2-GLESIR-V1";
        CC_SHA256_Update(&ctx, kDom, sizeof(kDom) - 1u);
        const uint32_t ft = static_cast<uint32_t>(fnType);
        const uint64_t pl = static_cast<uint64_t>(payloadLen);
        CC_SHA256_Update(&ctx, &ft, sizeof(ft));
        CC_SHA256_Update(&ctx, &pl, sizeof(pl));
        CC_SHA256_Update(&ctx, irPayload, static_cast<CC_LONG>(payloadLen));
        CC_SHA256_Final(digest, &ctx);
    }
    const std::string cacheKey(reinterpret_cast<const char *>(digest), sizeof(digest));

    std::shared_ptr<NmMaliLibrary> lib;
    std::string entryName;
    {
        std::lock_guard<std::mutex> lk(_glesIrCacheMu);
        auto it = _glesIrCache.find(cacheKey);
        if (it != _glesIrCache.end() && it->second.lib && !it->second.entry_name.empty()) {
            lib = it->second.lib;
            entryName = it->second.entry_name;
        }
    }

    if (!lib) {
        const NmV2GlesIrAPI &api = nmv2GlesIrApi();
        if (!api.ready) {
            emitGlesIrErr("libGLVMPlugin/libLLVM unavailable");
            return nil;
        }
        static std::mutex sGlesIrCodegenMu;
        __block std::vector<uint8_t> bcBytes;
        __block const char *cgFail = nullptr;
        {
            std::lock_guard<std::mutex> lk(sGlesIrCodegenMu);
            nmv2OnLargeStack(^{
                void *ctx = api.llvmCtxCreate();
                if (!ctx) {
                    cgFail = "LLVMContextCreate";
                    return;
                }
                /* Stock Metal MTLLibraryDataWithGLESIR::slot[22] strips the 4-byte bodyLen prefix
                 * before MTLCompiler32023 invokes oglCodeGenServiceGenerateIR(ctx, ir + 4, bodyLen). */
                void *mod = api.glesGen(ctx, irPayload, payloadLen);
                if (!mod) {
                    cgFail = "oglCodeGenServiceGenerateIR";
                    api.llvmDispCtx(ctx);
                    return;
                }
                void *mb = api.llvmWriteBC(mod);
                if (!mb) {
                    cgFail = "LLVMWriteBitcode";
                    api.llvmDispMod(mod);
                    api.llvmDispCtx(ctx);
                    return;
                }
                const char *bcPtr = api.llvmBufStart(mb);
                const size_t bcLen = api.llvmBufSize(mb);
                if (bcPtr && bcLen >= 4u) {
                    bcBytes.assign(reinterpret_cast<const uint8_t *>(bcPtr),
                                   reinterpret_cast<const uint8_t *>(bcPtr) + bcLen);
                } else {
                    cgFail = "empty bitcode";
                }
                api.llvmDispMB(mb);
                api.llvmDispMod(mod);
                api.llvmDispCtx(ctx);
            });
        }
        if (cgFail || bcBytes.size() < 4u) {
            char buf[64];
            snprintf(buf, sizeof(buf), "%.28s k=0x%x len=%u",
                     cgFail ?: "codegen failed", irKind, bodyLen);
            emitGlesIrErr(buf);
            return nil;
        }
        std::string libErr;
        lib = _dev->new_library_with_air_bytes(bcBytes.data(), bcBytes.size(), libErr);
        if (!lib || lib->inspected_functions.empty()) {
            emitGlesIrErr(libErr.empty() ? "no inspected AIR entry" : libErr.c_str());
            return nil;
        }
        const uint32_t wantedStage = (fnType == MTLFunctionTypeVertex) ? NM_AIR_STAGE_VERTEX : NM_AIR_STAGE_FRAGMENT;
        for (const auto &fi : lib->inspected_functions) {
            if (fi.stage == wantedStage) {
                entryName = fi.name;
                break;
            }
        }
        if (entryName.empty()) {
            entryName = lib->inspected_functions[0].name;
        }
        {
            std::lock_guard<std::mutex> lk(_glesIrCacheMu);
            if (_glesIrCache.size() >= 256u) _glesIrCache.clear();
            _glesIrCache[cacheKey] = NmV2GlesIrCacheEntry{lib, entryName};
        }
    }

    std::string fnErr;
    auto fnImpl = lib->new_function(entryName, fnErr);
    if (!fnImpl) {
        emitGlesIrErr(fnErr.empty() ? "new_function failed" : fnErr.c_str());
        return nil;
    }
    NMV2Library *libObj = [[NMV2Library alloc] init];
    libObj.device = self;
    libObj->_impl = lib;
    NMV2Function *fnObj = [[NMV2Function alloc] init];
    fnObj.device = self;
    fnObj->_impl = std::move(fnImpl);
    fnObj->_sourceName = [NSString stringWithUTF8String:entryName.c_str()] ?: @"main";
    fnObj->_libraryObj = libObj;
    fnObj->_functionType = fnType;
    return (id<MTLFunction>)fnObj;
}

- (id<MTLFunction>)newFunctionWithGLESIR:(const void *)ir
                            functionType:(MTLFunctionType)fnType {
    return [self newFunctionWithGLESIR:ir inputsDescription:nil functionType:fnType];
}

- (id)newLibraryWithData:(dispatch_data_t)data error:(NSError **)error {
    if (!_dev || !data) {
        if (error) *error = nmv2Error("newLibraryWithData: null data");
        return nil;
    }
    const uint64_t lt0 = nmv2NowUs();
    const void *rawPtr = nullptr;
    size_t rawSz = 0u;
    dispatch_data_t contig = dispatch_data_create_map(data, &rawPtr, &rawSz);
    (void)contig;
    const void *ptr = nullptr;
    size_t sz = 0u;
    nmv2ExtractAirSlice(rawPtr, rawSz, &ptr, &sz);

    std::string dataKey;
    std::shared_ptr<NmMaliLibrary> lib;
    if (ptr && sz >= 4u) {
        uint8_t sha[32] = {};
        nm_sha256(ptr, sz, sha);
        dataKey.assign(reinterpret_cast<const char *>(sha), 32u);
        std::lock_guard<std::mutex> lk(_libCacheMu);
        auto it = _dataLibCache.find(dataKey);
        if (it != _dataLibCache.end()) {
            lib = it->second;
        }
    }
    std::string err;
    if (!lib) {
        lib = _dev->new_library_with_air_bytes(ptr, sz, err);
        if (lib && !dataKey.empty()) {
            std::lock_guard<std::mutex> lk(_libCacheMu);
            if (_dataLibCache.size() >= 64u) _dataLibCache.clear();
            _dataLibCache[dataKey] = lib;
        }
    }
    auto mtlbIdx = lib ? nmv2GetMtlbFastIndex(lib.get()) : nullptr;
    gProfLibUs.fetch_add(nmv2NowUs() - lt0, std::memory_order_relaxed);
    if (!lib) {
        if (error) *error = nmv2Error(err);
        return nil;
    }
    NMV2Library *obj = [[NMV2Library alloc] init];
    obj.device = self;
    obj->_impl = std::move(lib);
    obj->_mtlbIndex = std::move(mtlbIdx);
    if (error) *error = nil;
    return obj;
}

- (id)newLibraryWithFile:(NSString *)filepath error:(NSError **)error {
    if (!filepath) {
        if (error) *error = nmv2Error("newLibraryWithFile: nil filepath");
        return nil;
    }
    const uint64_t lt0 = nmv2NowUs();
    std::string fileKey;
    std::shared_ptr<NmMaliLibrary> lib;
    if (const char *fsPath = filepath.fileSystemRepresentation; fsPath && fsPath[0]) {
        struct stat st{};
        if (::stat(fsPath, &st) == 0) {
            fileKey = std::string(fsPath) + "|" +
                      std::to_string(static_cast<unsigned long long>(st.st_dev)) + "|" +
                      std::to_string(static_cast<unsigned long long>(st.st_ino)) + "|" +
                      std::to_string(static_cast<unsigned long long>(st.st_size)) + "|" +
                      std::to_string(static_cast<long long>(st.st_mtimespec.tv_sec)) + "|" +
                      std::to_string(static_cast<long long>(st.st_mtimespec.tv_nsec));
            std::lock_guard<std::mutex> lk(_libCacheMu);
            auto it = _fileLibCache.find(fileKey);
            if (it != _fileLibCache.end()) {
                lib = it->second;
            }
        }
    }
    std::string err;
    if (!lib) {
        NSError *readErr = nil;
        NSData *nsData = [NSData dataWithContentsOfFile:filepath options:NSDataReadingMappedIfSafe error:&readErr];
        if (!nsData || nsData.length < 4u) {
            gProfLibUs.fetch_add(nmv2NowUs() - lt0, std::memory_order_relaxed);
            if (error) *error = readErr ?: nmv2Error("newLibraryWithFile: cannot read metallib");
            return nil;
        }
        const void *ptr = nullptr;
        size_t sz = 0u;
        nmv2ExtractAirSlice(nsData.bytes, nsData.length, &ptr, &sz);
        std::string dataKey;
        if (ptr && sz >= 4u) {
            uint8_t sha[32] = {};
            nm_sha256(ptr, sz, sha);
            dataKey.assign(reinterpret_cast<const char *>(sha), 32u);
            std::lock_guard<std::mutex> lk(_libCacheMu);
            auto it = _dataLibCache.find(dataKey);
            if (it != _dataLibCache.end()) {
                lib = it->second;
            }
        }
        if (!lib) {
            lib = _dev->new_library_with_air_bytes(ptr, sz, err);
        }
        if (lib) {
            std::lock_guard<std::mutex> lk(_libCacheMu);
            if (!fileKey.empty()) {
                if (_fileLibCache.size() >= 64u) _fileLibCache.clear();
                _fileLibCache[fileKey] = lib;
            }
            if (!dataKey.empty()) {
                if (_dataLibCache.size() >= 64u) _dataLibCache.clear();
                _dataLibCache[dataKey] = lib;
            }
        }
    }
    auto mtlbIdx = lib ? nmv2GetMtlbFastIndex(lib.get()) : nullptr;
    gProfLibUs.fetch_add(nmv2NowUs() - lt0, std::memory_order_relaxed);
    if (isBackboarddProcess() && gDiagLink.port != 0u) {
        static std::atomic<uint32_t> sBbLib{0u};
        const uint32_t ln = sBbLib.fetch_add(1u) + 1u;
        if (ln <= 3u || !lib) {
            char msg[64];
            snprintf(msg, sizeof(msg), "V2_LIB #%u ok=%d fns=%zu %.28s",
                     ln, lib ? 1 : 0, lib ? lib->function_names().size() : 0u,
                     filepath.lastPathComponent.UTF8String ?: "?");
            gDiagLink.streamText(msg, 0x7ffeu);
        }
    }
    if (!lib) {
        if (error) *error = nmv2Error(err);
        return nil;
    }
    NMV2Library *obj = [[NMV2Library alloc] init];
    obj.device = self;
    obj->_impl = std::move(lib);
    obj->_mtlbIndex = std::move(mtlbIdx);
    if (error) *error = nil;
    return obj;
}

- (id)newLibraryWithURL:(NSURL *)url error:(NSError **)error {
    NSURL *fileURL = nmv2NormalizeMetalFileURL(url);
    if (!fileURL) {
        if (error) *error = nmv2Error("newLibraryWithURL: invalid file URL");
        return nil;
    }
    return [self newLibraryWithFile:fileURL.path error:error];
}

- (id)newDefaultLibraryWithBundle:(NSBundle *)bundle error:(NSError **)error {
    NSString *path = [bundle pathForResource:@"default" ofType:@"metallib"];
    if (!path && bundle.bundlePath.length > 0u) {
        /* Wave 2.5 V3.3 (T57 clean bundle fallback): probe direct default.metallib / Resources/default.metallib */
        NSFileManager *fm = [NSFileManager defaultManager];
        for (NSString *sub in @[@"default.metallib", @"Resources/default.metallib"]) {
            NSString *cand = [bundle.bundlePath stringByAppendingPathComponent:sub];
            if ([fm isReadableFileAtPath:cand]) {
                path = cand;
                break;
            }
        }
    }
    if (!path) {
        if (error) *error = nmv2Error("newDefaultLibraryWithBundle: default.metallib not found");
        return nil;
    }
    return [self newLibraryWithFile:path error:error];
}

- (id)newDefaultLibrary {
    return [self newDefaultLibraryWithBundle:[NSBundle mainBundle] error:nullptr];
}

- (id)newPipelineLibraryWithFilePath:(NSString *)filePath error:(NSError **)error {
    (void)filePath;
    if (error) *error = nmv2Error("newPipelineLibraryWithFilePath: unsupported (use on-demand .nmvalhall cache)");
    return nil;
}

- (id)newBinaryArchiveWithDescriptor:(MTLBinaryArchiveDescriptor *)descriptor error:(NSError **)error {
    NSURL *fileURL = (descriptor && descriptor.url) ? nmv2NormalizeMetalFileURL(descriptor.url) : nil;
    if (descriptor && descriptor.url && !fileURL) {
        if (error) *error = nmv2Error("newBinaryArchiveWithDescriptor: file URL required");
        return nil;
    }
    /* Wave 2.5 V3.3 (G20R3 #902): Accept NMV2BARC archives and allowlisted root-owned read-only
     * Apple system ImageIO.framework/archive.metallib (keeping HDRImageConverter on GPU), while
     * strictly refusing MTLB shader libraries (QuartzCore default.metallib) & unknown foreign files. */
    if (fileURL) {
        const char *archivePath = fileURL.fileSystemRepresentation;
        const int fd = archivePath ? ::open(archivePath, O_RDONLY | O_CLOEXEC) : -1;
        if (fd >= 0) {
            struct stat st{};
            const bool isReg = (::fstat(fd, &st) == 0 && S_ISREG(st.st_mode));
            uint8_t magic[8] = {};
            const ssize_t got = isReg ? ::pread(fd, magic, sizeof(magic), 0) : -1;
            char resolved[PATH_MAX > 1024 ? PATH_MAX : 1024] = {};
            const char *canon = nullptr;
            if (isReg && got == static_cast<ssize_t>(sizeof(magic)) && memcmp(magic, "NMV2BARC", 8) != 0) {
#ifdef F_GETPATH
                if (::fcntl(fd, F_GETPATH, resolved) == 0 && resolved[0] == '/') canon = resolved;
#endif
                if (!canon) canon = ::realpath(archivePath, resolved);
            }
            ::close(fd);
            if (isReg && got == static_cast<ssize_t>(sizeof(magic)) && memcmp(magic, "NMV2BARC", 8) != 0) {
                const bool rootReadOnly = (st.st_uid == 0 && (st.st_mode & 0002) == 0);
                if (!(rootReadOnly && canon &&
                      nm::mali::rt::nm_mali_is_allowed_system_empty_archive_path(canon) &&
                      nm::mali::rt::nm_mali_is_apple_foreign_archive_magic(magic, static_cast<size_t>(got)))) {
                    if (error) *error = nmv2Error("newBinaryArchiveWithDescriptor: foreign archive format");
                    return nil;
                }
            }
        }
    }
    NMV2BinaryArchive *archive = [[NMV2BinaryArchive alloc] init];
    archive.device = self;
    archive->_sourceURL = fileURL ? [fileURL copy] : nil;
    if (error) *error = nil;
    return archive;
}

- (id)newDynamicLibrary:(id<MTLLibrary>)library error:(NSError **)error {
    (void)library;
    if (error) *error = nmv2Error("dynamic libraries are not supported", MTLLibraryErrorUnsupported, MTLLibraryErrorDomain);
    return nil;
}

- (id)newDynamicLibraryWithURL:(NSURL *)url error:(NSError **)error {
    (void)url;
    if (error) *error = nmv2Error("dynamic libraries are not supported", MTLLibraryErrorUnsupported, MTLLibraryErrorDomain);
    return nil;
}

- (NSUInteger)requiredLinearTextureBytesPerRowForDescriptor:(MTLTextureDescriptor *)descriptor {
    if (!descriptor) return 64u;
    const NmTextureDescriptor td = mtlTexDescToNm(descriptor);
    const uint32_t bpp = nm_mali_csf_format_bpp(td.format);
    const NSUInteger raw = static_cast<NSUInteger>(td.width) * (bpp ? bpp : 4u);
    return std::max<NSUInteger>(64u, (raw + 63u) & ~static_cast<NSUInteger>(63u));
}

- (id)newRenderPipelineStateWithTileDescriptor:(MTLTileRenderPipelineDescriptor *)descriptor
                                       options:(MTLPipelineOption)options
                                    reflection:(MTLAutoreleasedRenderPipelineReflection *)reflection
                                         error:(NSError **)error {
    (void)descriptor; (void)options;
    if (reflection) *reflection = nil;
    if (error) *error = nmv2Error("tile shaders are not supported on NativeMaliMetalV2");
    return nil;
}

- (void)newRenderPipelineStateWithTileDescriptor:(MTLTileRenderPipelineDescriptor *)descriptor
                                         options:(MTLPipelineOption)options
                               completionHandler:(MTLNewRenderPipelineStateWithReflectionCompletionHandler)completionHandler {
    NSError *err = nil;
    MTLAutoreleasedRenderPipelineReflection refl = nil;
    id pso = [self newRenderPipelineStateWithTileDescriptor:descriptor options:options reflection:&refl error:&err];
    if (completionHandler) completionHandler(pso, refl, err);
}

- (id)newLibraryWithSource:(NSString *)source options:(MTLCompileOptions *)options error:(NSError **)error {
    if (!_dev || !source) {
        if (error) *error = nmv2Error("newLibraryWithSource: null source");
        return nil;
    }
    if (options && options.libraryType == MTLLibraryTypeDynamic) {
        if (error) *error = nmv2Error("dynamic libraries are not supported", MTLLibraryErrorUnsupported, MTLLibraryErrorDomain);
        return nil;
    }
    NSData *text = [source dataUsingEncoding:NSUTF8StringEncoding];
    NSString *argStr = nmv2CompileArguments(options, source);
    const char *optC = argStr.UTF8String ?: "";
    const uint64_t srcBytes = (static_cast<uint64_t>(text.length) + 1u + 3u) & ~uint64_t(3u);
    const uint64_t optBytes = static_cast<uint64_t>(strlen(optC)) + 1u;
    std::vector<uint8_t> req(16u + srcBytes + optBytes, 0u);
    memcpy(req.data(), &srcBytes, 8);
    memcpy(req.data() + 8, &optBytes, 8);
    memcpy(req.data() + 16, text.bytes, text.length);
    memcpy(req.data() + 16 + srcBytes, optC, optBytes);

    NSString *warnings = nil, *failure = nil;
    NSData *metallib = nmv2CodeGenRequest(13u, req, &warnings, &failure);
    if (!metallib) {
        if (isWatchedDiagProcess() && gDiagLink.port != 0u) {
            static std::atomic<uint32_t> sSrcErr{0u};
            if (sSrcErr.fetch_add(1u) < 4u) {
                emitV2ErrDetail("src", "", failure.UTF8String ?: "?");
            }
        }
        if (error) *error = nmv2Error(failure.UTF8String ?: "source compile failed", MTLLibraryErrorCompileFailure, MTLLibraryErrorDomain);
        return nil;
    }
    dispatch_data_t dd = dispatch_data_create(metallib.bytes, metallib.length, nullptr, ^{ (void)metallib; });
    id lib = [self newLibraryWithData:dd error:error];
    if (lib && warnings.length > 0u && error) {
        *error = [NSError errorWithDomain:MTLLibraryErrorDomain
                                     code:MTLLibraryErrorCompileWarning
                                 userInfo:@{NSLocalizedDescriptionKey: warnings}];
    }
    return lib;
}

- (void)newLibraryWithSource:(NSString *)source
                     options:(MTLCompileOptions *)options
           completionHandler:(MTLNewLibraryCompletionHandler)handler {
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        NSError *err = nil;
        id lib = [self newLibraryWithSource:source options:options error:&err];
        if (handler) handler(lib, err);
    });
}

- (id)_nmv2StitchWithDag:(NSString *)dag
               functions:(NSArray *)functions
                   error:(NSError **)error {
    if (!dag.length || !functions.count) {
        if (error) *error = nmv2Error("stitched library needs DAG text and functions");
        return nil;
    }
    std::vector<uint8_t> req;
    auto pushU32 = [&](uint32_t v) {
        const uint8_t *b = reinterpret_cast<const uint8_t *>(&v);
        req.insert(req.end(), b, b + 4);
    };
    const char *dagC = dag.UTF8String;
    pushU32(0x64616720u /* 'dag ' */);
    req.insert(req.end(), dagC, dagC + strlen(dagC) + 1);
    pushU32(0x6e756d66u /* 'numf' */);
    pushU32(static_cast<uint32_t>(functions.count));
    for (id fnObj in functions) {
        NSData *bc = nil;
        if ([fnObj isKindOfClass:[NMV2Function class]]) {
            NMV2Function *f = fnObj;
            if (f->_libraryObj && f->_libraryObj->_impl) {
                const auto &raw = f->_libraryObj->_impl->raw_air_bytes;
                const char *fnName = (f->_sourceName ?: [f name]).UTF8String;
                auto idx = f->_libraryObj->_mtlbIndex
                    ? f->_libraryObj->_mtlbIndex
                    : nmv2GetMtlbFastIndex(f->_libraryObj->_impl.get());
                bc = nmv2ExtractMtlbFunctionBitcode(idx.get(), raw.data(), raw.size(), fnName);
            }
        }
        if (!bc) {
            if (isWatchedDiagProcess() && gDiagLink.port != 0u) {
                static std::atomic<uint32_t> sStBcErr{0u};
                if (sStBcErr.fetch_add(1u) < 4u) {
                    const char *fnN = [fnObj isKindOfClass:[NMV2Function class]]
                        ? ((((NMV2Function *)fnObj)->_sourceName ?: [(NMV2Function *)fnObj name]).UTF8String ?: "?")
                        : "?";
                    char msg[64];
                    snprintf(msg, sizeof(msg), "V2_ERR stitch_bc %.40s", fnN);
                    gDiagLink.streamText(msg, 0x7ffeu);
                }
            }
            if (error) *error = nmv2Error("stitched function has no bitcode");
            return nil;
        }
        pushU32(0x62697463u /* 'bitc' */);
        pushU32(static_cast<uint32_t>(bc.length));
        const uint8_t *bb = static_cast<const uint8_t *>(bc.bytes);
        req.insert(req.end(), bb, bb + bc.length);
    }
    /* iPadOS 27 / macOS 27 trailing stitch tags */
    pushU32(0x6e756d73u /* 'nums' */); pushU32(0u);
    pushU32(0x7074666du /* 'ptfm' */); pushU32(0u);
    pushU32(0x61726964u /* 'arid' */); pushU32(0u);

    /* Bounded in-process stitched library cache keyed on SHA-256 of exact request bytes */
    uint8_t digest[CC_SHA256_DIGEST_LENGTH] = {};
    CC_SHA256(req.data(), static_cast<CC_LONG>(req.size()), digest);
    NSData *cacheKey = [NSData dataWithBytes:digest length:sizeof(digest)];
    {
        std::lock_guard<std::mutex> lk(_stitchedLibMu);
        if (_stitchedLibCache) {
            if (NMV2Library *cached = _stitchedLibCache[cacheKey]) {
                if (error) *error = nil;
                return cached;
            }
        }
    }

    NSString *warnings = nil, *failure = nil;
    NSData *metallib = nmv2CodeGenRequest(14u, req, &warnings, &failure);
    if (!metallib) {
        if (isWatchedDiagProcess() && gDiagLink.port != 0u) {
            static std::atomic<uint32_t> sStErr{0u};
            if (sStErr.fetch_add(1u) < 4u) {
                char msg[64];
                snprintf(msg, sizeof(msg), "V2_ERR stitch %.45s", failure.UTF8String ?: "?");
                gDiagLink.streamText(msg, 0x7ffeu);
            }
        }
        if (error) *error = nmv2Error(failure.UTF8String ?: "stitched library failed", MTLLibraryErrorCompileFailure, MTLLibraryErrorDomain);
        return nil;
    }
    dispatch_data_t dd = dispatch_data_create(metallib.bytes, metallib.length, nullptr, ^{ (void)metallib; });
    NMV2Library *lib = [self newLibraryWithData:dd error:error];
    if (lib) {
        std::lock_guard<std::mutex> lk(_stitchedLibMu);
        if (!_stitchedLibCache) _stitchedLibCache = [[NSMutableDictionary alloc] init];
        if (_stitchedLibCache.count >= 128u) [_stitchedLibCache removeAllObjects];
        _stitchedLibCache[cacheKey] = lib;
    }
    return lib;
}

- (id)newLibraryWithStitchedDescriptor:(MTLStitchedLibraryDescriptor *)descriptor error:(NSError **)error {
    NSArray<MTLFunctionStitchingGraph *> *graphs = descriptor.functionGraphs;
    NSArray<id<MTLFunction>> *functions = descriptor.functions;
    if (!graphs.count || !functions.count) {
        if (error) *error = nmv2Error("stitched library needs graphs and functions");
        return nil;
    }
    NSString *dag = [(id<NMV2OriginalStitching>)self newDagStringWithGraphs:graphs];
    if (!dag.length) {
        if (error) *error = nmv2Error("stitched library: empty DAG text");
        return nil;
    }
    return [self _nmv2StitchWithDag:dag functions:functions error:error];
}

- (id)newLibraryWithStitchedDescriptorSPI:(MTLStitchedLibraryDescriptor *)descriptor error:(NSError **)error {
    return [self newLibraryWithStitchedDescriptor:descriptor error:error];
}

- (id)newLibraryWithDAG:(NSString *)dag functions:(NSArray *)functions error:(NSError **)error {
    return [self _nmv2StitchWithDag:dag functions:functions error:error];
}

- (id)newLibraryWithStitchedDescriptor:(MTLStitchedLibraryDescriptor *)descriptor
              destinationBinaryArchive:(id)archive
                                 error:(NSError **)error {
    (void)archive;
    return [self newLibraryWithStitchedDescriptor:descriptor error:error];
}

- (void)newLibraryWithStitchedDescriptor:(MTLStitchedLibraryDescriptor *)descriptor
                destinationBinaryArchive:(id)archive
                       completionHandler:(MTLNewLibraryCompletionHandler)handler {
    (void)archive;
    [self newLibraryWithStitchedDescriptor:descriptor completionHandler:handler];
}

- (void)newLibraryWithStitchedDescriptor:(MTLStitchedLibraryDescriptor *)descriptor
                       completionHandler:(MTLNewLibraryCompletionHandler)handler {
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        NSError *err = nil;
        id lib = [self newLibraryWithStitchedDescriptor:descriptor error:&err];
        if (handler) handler(lib, err);
    });
}

/* CoreImage image-filter function linking SPI (MTLCompiler request 5 -> `ciKernelMain`).
 * Overrides _MTLDevice's inherited builder which reads private Apple _MTLFunction ivars. */
struct NMV2ImageFilterArgumentSPI {
    uint64_t type;
    uint64_t operands[2];
};
struct NMV2ImageFilterFunctionInfoSPI {
    bool earlyOut;
    uint64_t argumentCount;
    const NMV2ImageFilterArgumentSPI *arguments;
};
static_assert(sizeof(NMV2ImageFilterArgumentSPI) == 24 && sizeof(NMV2ImageFilterFunctionInfoSPI) == 24,
              "MTLImageFilterFunctionInfoSPI ABI layout");

- (id)newLibraryWithCIFilters:(NSArray *)imageFilterFunctions
      imageFilterFunctionInfo:(const void *)functionInfo
                        error:(NSError **)error {
    const auto *infos = static_cast<const NMV2ImageFilterFunctionInfoSPI *>(functionInfo);
    if (!imageFilterFunctions.count || !infos) {
        if (error) *error = nmv2Error("image filter linking needs functions and infos", MTLLibraryErrorCompileFailure, MTLLibraryErrorDomain);
        return nil;
    }
    struct Linked {
        std::string name;
        uint32_t module;
        const NMV2ImageFilterFunctionInfoSPI *info;
    };
    std::vector<Linked> linked;
    linked.reserve(imageFilterFunctions.count);
    std::vector<NSData *> modules;
    size_t namesBytes = 0u, infoBytes = 0u;
    for (NSUInteger i = 0u; i < imageFilterFunctions.count; ++i) {
        id item = imageFilterFunctions[i];
        if (![item isKindOfClass:[NMV2Function class]]) {
            if (error) *error = nmv2Error("image filter linking received foreign function", MTLLibraryErrorCompileFailure, MTLLibraryErrorDomain);
            return nil;
        }
        NMV2Function *fn = item;
        const NMV2ImageFilterFunctionInfoSPI &info = infos[i];
        NSData *bc = nil;
        const char *fnName = (fn->_sourceName ?: [fn name]).UTF8String;
        if (fn->_libraryObj && fn->_libraryObj->_impl && fnName && fnName[0]) {
            const auto &raw = fn->_libraryObj->_impl->raw_air_bytes;
            auto idx = fn->_libraryObj->_mtlbIndex
                ? fn->_libraryObj->_mtlbIndex
                : nmv2GetMtlbFastIndex(fn->_libraryObj->_impl.get());
            bc = nmv2ExtractMtlbFunctionBitcode(idx.get(), raw.data(), raw.size(), fnName);
        }
        if (!bc || bc.length == 0u || !fnName || !fnName[0]) {
            if (isWatchedDiagProcess() && gDiagLink.port != 0u) {
                static std::atomic<uint32_t> sIfBcErr{0u};
                if (sIfBcErr.fetch_add(1u) < 4u) {
                    char msg[64];
                    snprintf(msg, sizeof(msg), "V2_ERR cif_bc %.44s", fnName ?: "?");
                    gDiagLink.streamText(msg, 0x7ffeu);
                }
            }
            if (error) *error = nmv2Error("image filter function lacks AIR bitcode", MTLLibraryErrorCompileFailure, MTLLibraryErrorDomain);
            return nil;
        }
        if (info.argumentCount > 4096u || (info.argumentCount > 0u && !info.arguments)) {
            if (error) *error = nmv2Error("image filter info invalid argument array", MTLLibraryErrorCompileFailure, MTLLibraryErrorDomain);
            return nil;
        }
        uint32_t modIdx = 0u;
        while (modIdx < modules.size() && ![modules[modIdx] isEqualToData:bc]) ++modIdx;
        if (modIdx == modules.size()) modules.push_back(bc);
        linked.push_back(Linked{std::string(fnName), modIdx, &info});
        namesBytes += linked.back().name.size() + 1u;
        infoBytes += 12u + 12u * static_cast<size_t>(info.argumentCount);
    }

    auto align8 = [](size_t n) -> size_t { return (n + 7u) & ~size_t(7u); };
    const size_t infoAt = 0x14u + align8(namesBytes);
    const size_t tableAt = align8(infoAt + infoBytes);
    size_t total = tableAt + 8u * modules.size();
    for (NSData *m : modules) total += align8(m.length);
    if (total > UINT32_MAX) {
        if (error) *error = nmv2Error("image filter request exceeds 4GiB", MTLLibraryErrorCompileFailure, MTLLibraryErrorDomain);
        return nil;
    }
    std::vector<uint8_t> req(total, 0u);
    auto putU32 = [&](size_t at, uint32_t v) { memcpy(req.data() + at, &v, 4); };
    putU32(0x00u, static_cast<uint32_t>(linked.size()));
    putU32(0x04u, static_cast<uint32_t>(infoAt));
    putU32(0x08u, static_cast<uint32_t>(modules.size()));
    putU32(0x0cu, static_cast<uint32_t>(tableAt));
    size_t at = 0x14u;
    for (const Linked &l : linked) {
        memcpy(req.data() + at, l.name.c_str(), l.name.size() + 1u);
        at += l.name.size() + 1u;
    }
    at = infoAt;
    for (const Linked &l : linked) {
        putU32(at, l.info->earlyOut ? 1u : 0u);
        putU32(at + 4u, l.module);
        putU32(at + 8u, static_cast<uint32_t>(l.info->argumentCount));
        at += 12u;
        for (uint64_t a = 0u; a < l.info->argumentCount; ++a) {
            putU32(at, static_cast<uint32_t>(l.info->arguments[a].type));
            putU32(at + 4u, static_cast<uint32_t>(l.info->arguments[a].operands[0]));
            putU32(at + 8u, static_cast<uint32_t>(l.info->arguments[a].operands[1]));
            at += 12u;
        }
    }
    size_t modAt = tableAt + 8u * modules.size();
    for (size_t m = 0u; m < modules.size(); ++m) {
        putU32(tableAt + 8u * m, static_cast<uint32_t>(modAt));
        putU32(tableAt + 8u * m + 4u, static_cast<uint32_t>(modules[m].length));
        memcpy(req.data() + modAt, modules[m].bytes, modules[m].length);
        modAt += align8(modules[m].length);
    }

    NSString *warnings = nil, *failure = nil;
    NSData *metallib = nmv2CodeGenRequest(5u, req, &warnings, &failure);
    if (!metallib || metallib.length < 4u) {
        if (isWatchedDiagProcess() && gDiagLink.port != 0u) {
            static std::atomic<uint32_t> sIfErr{0u};
            if (sIfErr.fetch_add(1u) < 4u) {
                char msg[64];
                snprintf(msg, sizeof(msg), "V2_ERR cif5 %.46s", failure.UTF8String ?: "?");
                gDiagLink.streamText(msg, 0x7ffeu);
            }
        }
        if (error) *error = nmv2Error(failure.UTF8String ?: "MTLCompiler image filter link failed", MTLLibraryErrorCompileFailure, MTLLibraryErrorDomain);
        return nil;
    }
    dispatch_data_t dd = dispatch_data_create(metallib.bytes, metallib.length, nullptr, ^{ (void)metallib; });
    return [self newLibraryWithData:dd error:error];
}

- (id)newLibraryWithImageFilterFunctionsSPI:(NSArray *)imageFilterFunctions
                    imageFilterFunctionInfo:(const void *)functionInfo
                                      error:(NSError **)error {
    return [self newLibraryWithCIFilters:imageFilterFunctions imageFilterFunctionInfo:functionInfo error:error];
}

- (id)newComputePipelineStateWithImageFilterFunctionsSPI:(NSArray *)imageFilterFunctions
                                 imageFilterFunctionInfo:(const void *)functionInfo
                                                   error:(NSError **)error {
    id<MTLLibrary> lib = [self newLibraryWithImageFilterFunctionsSPI:imageFilterFunctions
                                             imageFilterFunctionInfo:functionInfo
                                                               error:error];
    if (!lib) return nil;
    id<MTLFunction> kernel = [lib newFunctionWithName:@"ciKernelMain"];
    if (!kernel) {
        if (error) *error = nmv2Error("linked image filter library has no ciKernelMain", MTLLibraryErrorFunctionNotFound, MTLLibraryErrorDomain);
        return nil;
    }
    return [self newComputePipelineStateWithFunction:kernel error:error];
}

- (id)newLibraryWithDescriptor:(id)descriptor error:(NSError **)error {
    if (!descriptor) {
        if (error) *error = nmv2Error("newLibraryWithDescriptor: nil descriptor");
        return nil;
    }
    if ([descriptor isKindOfClass:[MTLStitchedLibraryDescriptor class]]) {
        return [self newLibraryWithStitchedDescriptor:(MTLStitchedLibraryDescriptor *)descriptor error:error];
    }
    const SEL sSource = sel_registerName("source");
    if ([descriptor respondsToSelector:sSource]) {
        id src = ((id (*)(id, SEL))objc_msgSend)(descriptor, sSource);
        if ([src isKindOfClass:[NSString class]] && [(NSString *)src length] > 0u) {
            MTLCompileOptions *opts = nil;
            const SEL sOpts = sel_registerName("compileOptions");
            if ([descriptor respondsToSelector:sOpts]) {
                opts = ((id (*)(id, SEL))objc_msgSend)(descriptor, sOpts);
            } else if ([descriptor respondsToSelector:@selector(options)]) {
                opts = ((id (*)(id, SEL))objc_msgSend)(descriptor, @selector(options));
            }
            return [self newLibraryWithSource:(NSString *)src options:opts error:error];
        }
    }
    const SEL sData = sel_registerName("data");
    if ([descriptor respondsToSelector:sData]) {
        id d = ((id (*)(id, SEL))objc_msgSend)(descriptor, sData);
        if ([d isKindOfClass:[NSData class]]) {
            NSData *nd = (NSData *)d;
            dispatch_data_t dd = dispatch_data_create(nd.bytes, nd.length, nullptr, ^{ (void)nd; });
            return [self newLibraryWithData:dd error:error];
        }
    }
    if (error) *error = nmv2Error("newLibraryWithDescriptor: unsupported descriptor", MTLLibraryErrorUnsupported, MTLLibraryErrorDomain);
    return nil;
}

- (void)newLibraryWithDescriptor:(id)descriptor completionHandler:(MTLNewLibraryCompletionHandler)handler {
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        NSError *err = nil;
        id lib = [self newLibraryWithDescriptor:descriptor error:&err];
        if (handler) handler(lib, err);
    });
}

- (id)newComputePipelineStateWithFunction:(id)computeFunction error:(NSError **)error {
    if (!_dev || ![computeFunction isKindOfClass:[NMV2Function class]]) {
        if (error) *error = nmv2Error("newComputePipelineStateWithFunction: invalid function");
        return nil;
    }
    const uint64_t pt0 = nmv2NowUs();
    NmMaliCompileOptions copts{};
    copts.tier2_argbuf = true;
    std::string err;
    auto pso = _dev->new_compute_pipeline(((NMV2Function *)computeFunction)->_impl, copts, err);
    gProfPsoUs.fetch_add(nmv2NowUs() - pt0, std::memory_order_relaxed);
    if (!pso) {
        if (gDiagLink.port != 0u) {
            static std::atomic<uint32_t> sCpsoErr{0u};
            if (sCpsoErr.fetch_add(1u) < 6u) {
                char msg[64];
                const char *fnName = [((NMV2Function *)computeFunction) name].UTF8String ?: "?";
                snprintf(msg, sizeof(msg), "V2_ERR cpso %.22s: %.24s", fnName, err.c_str());
                gDiagLink.streamText(msg, 0x7ffeu);
            }
        }
        if (error) *error = nmv2Error(err);
        return nil;
    }
    NMV2ComputePipelineState *obj = [[NMV2ComputePipelineState alloc] init];
    obj.device = self;
    obj->_impl = std::move(pso);
    obj->_function = (NMV2Function *)computeFunction;
    if (error) *error = nil;
    return obj;
}

- (id)newComputePipelineStateWithFunction:(id)computeFunction
                                  options:(MTLPipelineOption)options
                               reflection:(MTLAutoreleasedComputePipelineReflection *)reflection
                                    error:(NSError **)error {
    (void)options;
    if (reflection) *reflection = nil;
    NMV2ComputePipelineState *pso = [self newComputePipelineStateWithFunction:computeFunction error:error];
    if (pso && reflection) {
        *reflection = [pso reflection];
    }
    return pso;
}

- (id)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)descriptor
                                      error:(NSError **)error {
    return [self newComputePipelineStateWithDescriptor:descriptor
                                               options:MTLPipelineOptionNone
                                            reflection:nullptr
                                                 error:error];
}

- (id)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)descriptor
                                    options:(MTLPipelineOption)options
                                 reflection:(MTLAutoreleasedComputePipelineReflection *)reflection
                                      error:(NSError **)error {
    if (reflection) *reflection = nil;
    if (!_dev || !descriptor || ![descriptor.computeFunction isKindOfClass:[NMV2Function class]]) {
        if (error) *error = nmv2Error("newComputePipelineStateWithDescriptor: invalid compute function");
        return nil;
    }
    const uint64_t pt0 = nmv2NowUs();
    std::vector<std::shared_ptr<NmMaliFunction>> linkedFns;
    collectLinkedFunctions(descriptor.linkedFunctions, linkedFns);
    NmMaliCompileOptions copts{};
    copts.tier2_argbuf = true;
    std::string err;
    auto pso = _dev->new_compute_pipeline(((NMV2Function *)descriptor.computeFunction)->_impl,
                                          linkedFns, copts, err);
    gProfPsoUs.fetch_add(nmv2NowUs() - pt0, std::memory_order_relaxed);
    if (!pso) {
        if (gDiagLink.port != 0u) {
            static std::atomic<uint32_t> sCpsoDErr{0u};
            if (sCpsoDErr.fetch_add(1u) < 6u) {
                char msg[64];
                const char *fnName = [((NMV2Function *)descriptor.computeFunction) name].UTF8String ?: "?";
                snprintf(msg, sizeof(msg), "V2_ERR cpso %.22s: %.24s", fnName, err.c_str());
                gDiagLink.streamText(msg, 0x7ffeu);
            }
        }
        if (error) *error = nmv2Error(err);
        return nil;
    }
    NMV2ComputePipelineState *obj = [[NMV2ComputePipelineState alloc] init];
    obj.device = self;
    obj->_impl = std::move(pso);
    obj->_function = (NMV2Function *)descriptor.computeFunction;
    (void)options;
    if (reflection) {
        *reflection = [obj reflection];
    }
    if (error) *error = nil;
    return obj;
}

- (void)newComputePipelineStateWithFunction:(id)computeFunction
                          completionHandler:(MTLNewComputePipelineStateCompletionHandler)completionHandler {
    MTLNewComputePipelineStateCompletionHandler cb = completionHandler ? [completionHandler copy] : nil;
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        NSError *err = nil;
        id pso = [self newComputePipelineStateWithFunction:computeFunction error:&err];
        if (cb) cb(pso, err);
    });
}

- (void)newComputePipelineStateWithFunction:(id)computeFunction
                                    options:(MTLPipelineOption)options
                          completionHandler:(MTLNewComputePipelineStateWithReflectionCompletionHandler)completionHandler {
    MTLNewComputePipelineStateWithReflectionCompletionHandler cb = completionHandler ? [completionHandler copy] : nil;
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        NSError *err = nil;
        MTLAutoreleasedComputePipelineReflection refl = nil;
        id pso = [self newComputePipelineStateWithFunction:computeFunction options:options reflection:&refl error:&err];
        if (cb) cb(pso, refl, err);
    });
}

/* Short-form iPadOS 27 QuartzCore Liquid Glass backdrop selector */
- (void)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)descriptor
                            completionHandler:(MTLNewComputePipelineStateCompletionHandler)completionHandler {
    MTLComputePipelineDescriptor *snap = [descriptor copy];
    MTLNewComputePipelineStateCompletionHandler cb = completionHandler ? [completionHandler copy] : nil;
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        NSError *err = nil;
        id pso = [self newComputePipelineStateWithDescriptor:snap options:MTLPipelineOptionNone reflection:nullptr error:&err];
        if (cb) cb(pso, err);
    });
}

- (void)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)descriptor
                                      options:(MTLPipelineOption)options
                            completionHandler:(MTLNewComputePipelineStateWithReflectionCompletionHandler)completionHandler {
    MTLComputePipelineDescriptor *snap = [descriptor copy];
    MTLNewComputePipelineStateWithReflectionCompletionHandler cb = completionHandler ? [completionHandler copy] : nil;
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        NSError *err = nil;
        MTLAutoreleasedComputePipelineReflection refl = nil;
        id pso = [self newComputePipelineStateWithDescriptor:snap options:options reflection:&refl error:&err];
        if (cb) cb(pso, refl, err);
    });
}

- (id)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor error:(NSError **)error {
    if (!_dev || !descriptor ||
        ![descriptor.vertexFunction isKindOfClass:[NMV2Function class]] ||
        (descriptor.fragmentFunction && ![descriptor.fragmentFunction isKindOfClass:[NMV2Function class]])) {
        if (error) *error = nmv2Error("newRenderPipelineStateWithDescriptor: invalid vertex/fragment function");
        return nil;
    }
    NmRenderPipelineDescriptor rpd{};
    rpd.vertex_fn = ((NMV2Function *)descriptor.vertexFunction)->_impl;
    rpd.fragment_fn = descriptor.fragmentFunction ? ((NMV2Function *)descriptor.fragmentFunction)->_impl : nullptr;
    collectLinkedFunctions(descriptor.vertexLinkedFunctions, rpd.vertex_linked_fns);
    collectLinkedFunctions(descriptor.fragmentLinkedFunctions, rpd.fragment_linked_fns);
    if (MTLVertexDescriptor *vd = descriptor.vertexDescriptor) {
        for (NSUInteger i = 0; i < NM_MALI_MAX_VERTEX_ATTRS; ++i) {
            MTLVertexAttributeDescriptor *attr = vd.attributes[i];
            if (!attr || attr.format == MTLVertexFormatInvalid) continue;
            const NSUInteger bufIdx = attr.bufferIndex;
            if (bufIdx >= NM_MALI_MAX_VERTEX_BUFFERS) continue;
            rpd.vertex_desc.attrs[i].format = static_cast<uint32_t>(attr.format);
            rpd.vertex_desc.attrs[i].offset = static_cast<uint32_t>(attr.offset);
            rpd.vertex_desc.attrs[i].buffer_index = static_cast<uint32_t>(bufIdx);
        }
        for (NSUInteger b = 0; b < NM_MALI_MAX_VERTEX_BUFFERS; ++b) {
            MTLVertexBufferLayoutDescriptor *lay = vd.layouts[b];
            if (!lay) continue;
            rpd.vertex_desc.layouts[b].stride = static_cast<uint32_t>(lay.stride);
            rpd.vertex_desc.layouts[b].step_function = static_cast<uint32_t>(lay.stepFunction);
            rpd.vertex_desc.layouts[b].step_rate = static_cast<uint32_t>(lay.stepRate);
        }
    }
    for (NSUInteger i = 0; i < NM_MALI_CSF_MAX_RTS; ++i) {
        MTLRenderPipelineColorAttachmentDescriptor *ca = descriptor.colorAttachments[i];
        if (!ca || ca.pixelFormat == MTLPixelFormatInvalid) continue;
        rpd.color_formats[i] = mtlPixelFormatToCsf(ca.pixelFormat);
        rpd.color_blends[i].blend_enable = ca.blendingEnabled ? true : false;
        rpd.color_blends[i].color_write_mask = mtlColorWriteMaskToCsf(ca.writeMask);
        rpd.color_blends[i].color_write_mask_explicit = true;
        rpd.color_blends[i].rgb_op = mtlBlendOpToCsf(ca.rgbBlendOperation);
        rpd.color_blends[i].rgb_src_factor = mtlBlendFactorToCsf(ca.sourceRGBBlendFactor);
        rpd.color_blends[i].rgb_dst_factor = mtlBlendFactorToCsf(ca.destinationRGBBlendFactor);
        rpd.color_blends[i].alpha_op = mtlBlendOpToCsf(ca.alphaBlendOperation);
        rpd.color_blends[i].alpha_src_factor = mtlBlendFactorToCsf(ca.sourceAlphaBlendFactor);
        rpd.color_blends[i].alpha_dst_factor = mtlBlendFactorToCsf(ca.destinationAlphaBlendFactor);
        rpd.color_count = static_cast<uint32_t>(i + 1u);
    }
    rpd.depth_format = mtlPixelFormatToCsf(descriptor.depthAttachmentPixelFormat);
    rpd.stencil_format = mtlPixelFormatToCsf(descriptor.stencilAttachmentPixelFormat);
    rpd.alpha_to_coverage = descriptor.alphaToCoverageEnabled ? true : false;

    const uint64_t pt0 = nmv2NowUs();
    NmMaliCompileOptions copts{};
    copts.tier2_argbuf = true;
    std::string err;
    auto pso = _dev->new_render_pipeline(rpd, copts, err);
    gProfPsoUs.fetch_add(nmv2NowUs() - pt0, std::memory_order_relaxed);
    if (gDiagLink.port != 0u) {
        if (isBackboarddProcess() && pso) {
            static std::atomic<uint32_t> sRpsoLog{0u};
            const uint32_t rn = sRpsoLog.fetch_add(1u) + 1u;
            if (rn <= 4u) {
                char msg[64];
                snprintf(msg, sizeof(msg), "V2_RPSO #%u ok c=%u va=%u",
                         rn, rpd.color_count, rpd.vertex_desc.active_attribute_count());
                gDiagLink.streamText(msg, 0x7ffeu);
            }
        } else if (!pso) {
            static std::atomic<uint32_t> sPsoErr{0u};
            if (sPsoErr.fetch_add(1u) < 6u) {
                const char *fnName = descriptor.fragmentFunction
                    ? ([((NMV2Function *)descriptor.fragmentFunction) name].UTF8String ?: "?")
                    : ([((NMV2Function *)descriptor.vertexFunction) name].UTF8String ?: "?");
                emitV2ErrDetail("rpso", fnName, err);
            }
        }
    }
    if (!pso) {
        if (error) *error = nmv2Error(err);
        return nil;
    }
    NMV2RenderPipelineState *obj = [[NMV2RenderPipelineState alloc] init];
    obj.device = self;
    obj->_impl = std::move(pso);
    obj->_vertexFunction = (NMV2Function *)descriptor.vertexFunction;
    obj->_fragmentFunction = descriptor.fragmentFunction ? (NMV2Function *)descriptor.fragmentFunction : nil;
    if (error) *error = nil;
    return obj;
}

- (id)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                                   options:(MTLPipelineOption)options
                                reflection:(MTLAutoreleasedRenderPipelineReflection *)reflection
                                     error:(NSError **)error {
    (void)options;
    if (reflection) *reflection = nil;
    NMV2RenderPipelineState *pso = [self newRenderPipelineStateWithDescriptor:descriptor error:error];
    if (pso && reflection) {
        *reflection = [pso reflection];
    }
    return pso;
}

- (void)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                           completionHandler:(MTLNewRenderPipelineStateCompletionHandler)completionHandler {
    MTLRenderPipelineDescriptor *snap = [descriptor copy];
    MTLNewRenderPipelineStateCompletionHandler cb = completionHandler ? [completionHandler copy] : nil;
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        NSError *err = nil;
        id pso = [self newRenderPipelineStateWithDescriptor:snap error:&err];
        if (cb) cb(pso, err);
    });
}

- (void)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                                     options:(MTLPipelineOption)options
                           completionHandler:(MTLNewRenderPipelineStateWithReflectionCompletionHandler)completionHandler {
    MTLRenderPipelineDescriptor *snap = [descriptor copy];
    MTLNewRenderPipelineStateWithReflectionCompletionHandler cb = completionHandler ? [completionHandler copy] : nil;
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        NSError *err = nil;
        MTLAutoreleasedRenderPipelineReflection refl = nil;
        id pso = [self newRenderPipelineStateWithDescriptor:snap options:options reflection:&refl error:&err];
        if (cb) cb(pso, refl, err);
    });
}

@end

extern "C" __attribute__((visibility("default"))) size_t nmv2_format_telemetry_json(
    const void *device_obj, char *buf, size_t cap) {
    if (!device_obj || !buf || cap < 2u) return 0u;
    NativeMaliMetalV2Device *devObj = (__bridge NativeMaliMetalV2Device *)device_obj;
    if (!devObj || !devObj->_dev) return 0u;
    const NmDeviceTelemetry t = devObj->_dev->telemetry();
    int n = snprintf(
        buf, cap,
        "{\"submits_render\":%llu,\"submits_hw_batch\":%llu,\"chained_ops_total\":%llu,"
        "\"intra_cs_flushes\":%llu,\"dedup_desc_hits\":%llu,\"wc_sync_skipped\":%llu,"
        "\"iokit_calls_saved\":%llu,\"batched_draws\":%llu,\"indexed_draws\":%llu,"
        "\"hsr_passes\":%llu,\"afbc_textures\":%llu,\"memoryless_textures\":%llu,"
        "\"memoryless_saved_bytes\":%llu,\"iosurface_imports\":%llu,"
        "\"iosurface_sync_flushed\":%llu,\"iosurface_sync_skipped\":%llu,"
        "\"scanout_fences\":%llu,\"disk_hits\":%llu,\"mem_hits\":%llu,\"cold_compiles\":%llu,"
        "\"planar_iosurface_imports\":%llu,\"shadow_iosurface_fallbacks\":%llu,"
        "\"mipmap_generations\":%llu,\"msaa_resolve_passes\":%llu,"
        "\"indirect_draws\":%llu,\"indirect_dispatches\":%llu,"
        "\"ycbcr_textures\":%llu,\"ycbcr_conversions\":%llu,\"ycbcr_seed_skips\":%llu,"
        "\"surface_use_acquires\":%llu,\"surface_use_releases\":%llu,\"oom_iosurf_purges\":%llu,"
        "\"ycbcr_cache_hits\":%llu,\"ycbcr_conv_us\":%llu,"
        "\"small_buf_slab_hits\":%llu,\"small_buf_slab_reuses\":%llu,\"small_buf_slab_allocs\":%llu}",
        static_cast<unsigned long long>(t.submits_render),
        static_cast<unsigned long long>(t.submits_hw_batch),
        static_cast<unsigned long long>(t.chained_ops_total),
        static_cast<unsigned long long>(t.intra_cs_flushes),
        static_cast<unsigned long long>(t.dedup_desc_hits),
        static_cast<unsigned long long>(t.wc_sync_skipped),
        static_cast<unsigned long long>(t.iokit_calls_saved),
        static_cast<unsigned long long>(t.batched_render_draws),
        static_cast<unsigned long long>(t.indexed_draws),
        static_cast<unsigned long long>(t.hsr_prepass_passes),
        static_cast<unsigned long long>(t.afbc_textures_created),
        static_cast<unsigned long long>(t.memoryless_textures_created),
        static_cast<unsigned long long>(t.memoryless_bytes_saved),
        static_cast<unsigned long long>(t.iosurface_imports),
        static_cast<unsigned long long>(t.iosurface_sync_flushed),
        static_cast<unsigned long long>(t.iosurface_sync_skipped),
        static_cast<unsigned long long>(t.scanout_fences),
        static_cast<unsigned long long>(t.shader_hits_disk),
        static_cast<unsigned long long>(t.shader_hits_mem),
        static_cast<unsigned long long>(t.shader_compiles_cold),
        static_cast<unsigned long long>(t.planar_iosurface_imports),
        static_cast<unsigned long long>(t.shadow_iosurface_fallbacks),
        static_cast<unsigned long long>(t.mipmap_generations),
        static_cast<unsigned long long>(t.msaa_resolve_passes),
        static_cast<unsigned long long>(t.indirect_draws),
        static_cast<unsigned long long>(t.indirect_dispatches),
        static_cast<unsigned long long>(t.ycbcr_textures_created),
        static_cast<unsigned long long>(t.ycbcr_conversions),
        static_cast<unsigned long long>(t.ycbcr_seed_skips),
        static_cast<unsigned long long>(t.surface_use_acquires),
        static_cast<unsigned long long>(t.surface_use_releases),
        static_cast<unsigned long long>(t.oom_iosurf_purges),
        static_cast<unsigned long long>(t.ycbcr_cache_hits),
        static_cast<unsigned long long>(t.ycbcr_conv_us),
        static_cast<unsigned long long>(t.small_buf_slab_hits),
        static_cast<unsigned long long>(t.small_buf_slab_reuses),
        static_cast<unsigned long long>(t.small_buf_slab_allocs));
    return (n > 0) ? static_cast<size_t>(n) : 0u;
}

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>
#include <vector>
#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#else
#include <thread>
#endif

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#include "nm_mali_csf.h"

namespace nm::mali::rt {

/* ============================================================================
 * Wave 2.5 V3.1: Apple Private Bi-Planar YCbCr -> RGB Pixel Formats (500..527)
 * ============================================================================ */

enum class NmYcbcrSubsampling : uint8_t {
    Sub420 = 0, /* chroma W/2 x H/2 */
    Sub422 = 1, /* chroma W/2 x H   */
    Sub444 = 2, /* chroma W   x H   */
};

enum class NmYcbcrBitDepth : uint8_t {
    Bits8 = 8,
    Bits10UnpackedMsb = 10, /* Apple CoreVideo 'x420'/'xf20': 10-bit sample in top bits of uint16 */
};

enum class NmYcbcrMatrix : uint8_t {
    BT601 = 0,
    BT709 = 1,
    BT2020 = 2,
    SMPTE240M = 3,
};

struct NmYcbcrFormatSpec {
    uint32_t mtl_pixel_format = 0u;
    uint32_t backing_csf_format = NM_MALI_CSF_FMT_NONE;
    NmYcbcrSubsampling subsampling = NmYcbcrSubsampling::Sub420;
    NmYcbcrBitDepth bit_depth = NmYcbcrBitDepth::Bits8;
    bool is_srgb = false;
    bool sw_srgb_eotf = false; /* True for 10-bit sRGB backed by RGBA16F (no HW sRGB 10-bit fmt) */
};

/* Decode Apple private bi-planar YCbCr MTLPixelFormat values (24A446 Metal.framework):
 *   500 = MTLPixelFormatYCBCR8_420_2P        520 = MTLPixelFormatYCBCR8_420_2P_sRGB
 *   502 = MTLPixelFormatYCBCR8_422_2P        522 = MTLPixelFormatYCBCR8_422_2P_sRGB
 *   503 = MTLPixelFormatYCBCR8_444_2P        523 = MTLPixelFormatYCBCR8_444_2P_sRGB
 *   505 = MTLPixelFormatYCBCR10_420_2P       525 = MTLPixelFormatYCBCR10_420_2P_sRGB
 *   506 = MTLPixelFormatYCBCR10_422_2P       526 = MTLPixelFormatYCBCR10_422_2P_sRGB
 *   507 = MTLPixelFormatYCBCR10_444_2P       527 = MTLPixelFormatYCBCR10_444_2P_sRGB
 */
inline bool nm_mali_decode_ycbcr_2p_format(uint64_t mtl_pixel_format, NmYcbcrFormatSpec &out) noexcept {
    out = NmYcbcrFormatSpec{};
    switch (mtl_pixel_format) {
    case 500u:
        out = {500u, NM_MALI_CSF_FMT_RGBA8_UNORM, NmYcbcrSubsampling::Sub420, NmYcbcrBitDepth::Bits8, false, false};
        return true;
    case 502u:
        out = {502u, NM_MALI_CSF_FMT_RGBA8_UNORM, NmYcbcrSubsampling::Sub422, NmYcbcrBitDepth::Bits8, false, false};
        return true;
    case 503u:
        out = {503u, NM_MALI_CSF_FMT_RGBA8_UNORM, NmYcbcrSubsampling::Sub444, NmYcbcrBitDepth::Bits8, false, false};
        return true;
    case 520u:
        out = {520u, NM_MALI_CSF_FMT_RGBA8_SRGB, NmYcbcrSubsampling::Sub420, NmYcbcrBitDepth::Bits8, true, false};
        return true;
    case 522u:
        out = {522u, NM_MALI_CSF_FMT_RGBA8_SRGB, NmYcbcrSubsampling::Sub422, NmYcbcrBitDepth::Bits8, true, false};
        return true;
    case 523u:
        out = {523u, NM_MALI_CSF_FMT_RGBA8_SRGB, NmYcbcrSubsampling::Sub444, NmYcbcrBitDepth::Bits8, true, false};
        return true;
    case 505u:
        out = {505u, NM_MALI_CSF_FMT_RGB10A2_UNORM, NmYcbcrSubsampling::Sub420, NmYcbcrBitDepth::Bits10UnpackedMsb, false, false};
        return true;
    case 506u:
        out = {506u, NM_MALI_CSF_FMT_RGB10A2_UNORM, NmYcbcrSubsampling::Sub422, NmYcbcrBitDepth::Bits10UnpackedMsb, false, false};
        return true;
    case 507u:
        out = {507u, NM_MALI_CSF_FMT_RGB10A2_UNORM, NmYcbcrSubsampling::Sub444, NmYcbcrBitDepth::Bits10UnpackedMsb, false, false};
        return true;
    case 525u:
        out = {525u, NM_MALI_CSF_FMT_RGBA16_FLOAT, NmYcbcrSubsampling::Sub420, NmYcbcrBitDepth::Bits10UnpackedMsb, true, true};
        return true;
    case 526u:
        out = {526u, NM_MALI_CSF_FMT_RGBA16_FLOAT, NmYcbcrSubsampling::Sub422, NmYcbcrBitDepth::Bits10UnpackedMsb, true, true};
        return true;
    case 527u:
        out = {527u, NM_MALI_CSF_FMT_RGBA16_FLOAT, NmYcbcrSubsampling::Sub444, NmYcbcrBitDepth::Bits10UnpackedMsb, true, true};
        return true;
    default:
        return false;
    }
}

inline bool nm_mali_ycbcr_fourcc_is_full_range(uint32_t fourcc) noexcept {
    switch (fourcc) {
    case 0x34323066u: /* '420f' */
    case 0x34323266u: /* '422f' */
    case 0x34343466u: /* '444f' */
    case 0x78663230u: /* 'xf20' */
    case 0x78663232u: /* 'xf22' */
    case 0x78663434u: /* 'xf44' */
    case 0x26386630u: /* '&8f0' */
    case 0x26386632u: /* '&8f2' */
    case 0x26386634u: /* '&8f4' */
    case 0x70343230u: /* 'p420' */
        return true;
    default:
        return false;
    }
}

inline NmYcbcrMatrix nm_mali_ycbcr_matrix_from_name(const char *name, uint32_t height) noexcept {
    if (name && name[0]) {
        const std::string_view sv(name);
        if (sv == "ITU_R_709_2") return NmYcbcrMatrix::BT709;
        if (sv == "ITU_R_2020") return NmYcbcrMatrix::BT2020;
        if (sv == "SMPTE_240M_1995") return NmYcbcrMatrix::SMPTE240M;
        if (sv == "ITU_R_601_4") return NmYcbcrMatrix::BT601;
    }
    /* Apple CoreVideo/IOSurface default when kIOSurfaceYCbCrMatrix is absent: BT.709 for HD (>=720p), else BT.601 */
    return (height >= 720u) ? NmYcbcrMatrix::BT709 : NmYcbcrMatrix::BT601;
}

struct NmYcbcrQ13Coeffs {
    int16_t y_bias = 0;
    int16_t y_scale = 8192;
    int16_t r_cr = 0;
    int16_t g_cb = 0; /* positive magnitude, subtracted */
    int16_t g_cr = 0; /* positive magnitude, subtracted */
    int16_t b_cb = 0;
};

struct NmYcbcrFloatCoeffs {
    float r_cr = 0.0f;
    float g_cb = 0.0f; /* positive magnitude, subtracted */
    float g_cr = 0.0f; /* positive magnitude, subtracted */
    float b_cb = 0.0f;
};

inline NmYcbcrFloatCoeffs nm_mali_ycbcr_float_coeffs(NmYcbcrMatrix m) noexcept {
    double kr = 0.299, kb = 0.114;
    switch (m) {
    case NmYcbcrMatrix::BT709:     kr = 0.2126; kb = 0.0722; break;
    case NmYcbcrMatrix::BT2020:    kr = 0.2627; kb = 0.0593; break;
    case NmYcbcrMatrix::SMPTE240M: kr = 0.2120; kb = 0.0870; break;
    case NmYcbcrMatrix::BT601:
    default:                       kr = 0.2990; kb = 0.1140; break;
    }
    const double kg = 1.0 - kr - kb;
    return NmYcbcrFloatCoeffs{
        static_cast<float>(2.0 * (1.0 - kr)),
        static_cast<float>(2.0 * kb * (1.0 - kb) / kg),
        static_cast<float>(2.0 * kr * (1.0 - kr) / kg),
        static_cast<float>(2.0 * (1.0 - kb)),
    };
}

inline NmYcbcrQ13Coeffs nm_mali_ycbcr_q13_coeffs(NmYcbcrMatrix m, bool full_range) noexcept {
    const NmYcbcrFloatCoeffs fc = nm_mali_ycbcr_float_coeffs(m);
    const double y_mul = full_range ? 1.0 : (255.0 / 219.0);
    const double c_mul = full_range ? 1.0 : (255.0 / 224.0);
    auto r13 = [](double v) -> int16_t {
        return static_cast<int16_t>(std::lround(v * 8192.0));
    };
    return NmYcbcrQ13Coeffs{
        full_range ? int16_t(0) : int16_t(16),
        r13(y_mul),
        r13(double(fc.r_cr) * c_mul),
        r13(double(fc.g_cb) * c_mul),
        r13(double(fc.g_cr) * c_mul),
        r13(double(fc.b_cb) * c_mul),
    };
}

inline uint8_t nm_mali_clamp_u8_q13(int32_t v) noexcept {
    const int32_t shifted = (v + 4096) >> 13;
    if (shifted <= 0) return 0u;
    if (shifted >= 255) return 255u;
    return static_cast<uint8_t>(shifted);
}

inline float nm_mali_srgb_to_linear(float c) noexcept {
    if (c <= 0.0f) return 0.0f;
    if (c >= 1.0f) return 1.0f;
    return (c <= 0.04045f) ? (c / 12.92f) : std::pow((c + 0.055f) / 1.055f, 2.4f);
}

inline uint16_t nm_mali_f32_to_f16(float f) noexcept {
    uint32_t x = 0u;
    std::memcpy(&x, &f, 4u);
    const uint32_t sign = (x >> 16u) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((x >> 23u) & 0xFFu) - 127;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp == 128) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    if (exp > 15) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (exp < -14) {
        if (exp < -24) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(-14 - exp + 13);
        const uint32_t half = (mant + (1u << (shift - 1u))) >> shift;
        return static_cast<uint16_t>(sign | half);
    }
    const uint32_t h_exp = static_cast<uint32_t>(exp + 15) << 10u;
    const uint32_t h_mant = (mant + 0x1000u) >> 13u;
    if (h_mant >= 0x400u) {
        return static_cast<uint16_t>(sign | (h_exp + 0x400u));
    }
    return static_cast<uint16_t>(sign | h_exp | h_mant);
}

struct NmYcbcrLockedPlanes {
    const uint8_t *plane0 = nullptr;
    uint32_t plane0_bpr = 0u;
    uint32_t plane0_w = 0u;
    uint32_t plane0_h = 0u;
    const uint8_t *plane1 = nullptr;
    uint32_t plane1_bpr = 0u;
    uint32_t plane1_w = 0u;
    uint32_t plane1_h = 0u;
    uint64_t plane0_avail_bytes = 0u; /* optional hard bound from IOSurfaceGetAllocSize */
    uint64_t plane1_avail_bytes = 0u;
};

#if defined(__aarch64__) && defined(__ARM_NEON)
inline void nm_mali_ycbcr8_convert_8px_neon(const uint8x8_t y8,
                                            const uint8x8_t cb8,
                                            const uint8x8_t cr8,
                                            const NmYcbcrQ13Coeffs &k,
                                            uint8_t *dst_rgba) noexcept {
    const int16x8_t y16 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(y8)), vdupq_n_s16(k.y_bias));
    const int16x8_t cb16 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(cb8)), vdupq_n_s16(128));
    const int16x8_t cr16 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(cr8)), vdupq_n_s16(128));

    const int16x4_t y_lo = vget_low_s16(y16), y_hi = vget_high_s16(y16);
    const int16x4_t cb_lo = vget_low_s16(cb16), cb_hi = vget_high_s16(cb16);
    const int16x4_t cr_lo = vget_low_s16(cr16), cr_hi = vget_high_s16(cr16);

    const int32x4_t yy_lo = vmull_n_s16(y_lo, k.y_scale);
    const int32x4_t yy_hi = vmull_n_s16(y_hi, k.y_scale);

    const int32x4_t r_lo = vmlal_n_s16(yy_lo, cr_lo, k.r_cr);
    const int32x4_t r_hi = vmlal_n_s16(yy_hi, cr_hi, k.r_cr);

    const int32x4_t g_lo = vmlsl_n_s16(vmlsl_n_s16(yy_lo, cb_lo, k.g_cb), cr_lo, k.g_cr);
    const int32x4_t g_hi = vmlsl_n_s16(vmlsl_n_s16(yy_hi, cb_hi, k.g_cb), cr_hi, k.g_cr);

    const int32x4_t b_lo = vmlal_n_s16(yy_lo, cb_lo, k.b_cb);
    const int32x4_t b_hi = vmlal_n_s16(yy_hi, cb_hi, k.b_cb);

    uint8x8x4_t out{};
    out.val[0] = vqmovn_u16(vcombine_u16(vqrshrun_n_s32(r_lo, 13), vqrshrun_n_s32(r_hi, 13)));
    out.val[1] = vqmovn_u16(vcombine_u16(vqrshrun_n_s32(g_lo, 13), vqrshrun_n_s32(g_hi, 13)));
    out.val[2] = vqmovn_u16(vcombine_u16(vqrshrun_n_s32(b_lo, 13), vqrshrun_n_s32(b_hi, 13)));
    out.val[3] = vdup_n_u8(255u);
    vst4_u8(dst_rgba, out);
}

/* Wave 2.5c (v3.2): Dual-row 4:2:0 NEON kernel — computes chroma deltas (dR, dG, dB) ONCE for 16
 * horizontal pixels across BOTH luma rows (y and y+1), halving chroma loads & MACs bit-exact! */
static inline void nm_mali_ycbcr8_convert_2x8px_420_neon(uint8x8_t y_top8,
                                                         uint8x8_t y_bot8,
                                                         uint8x8_t cb8,
                                                         uint8x8_t cr8,
                                                         const NmYcbcrQ13Coeffs &k,
                                                         uint8_t *dst_top,
                                                         uint8_t *dst_bot) noexcept {
    const int16x8_t c128 = vdupq_n_s16(128);
    const int16x8_t bias = vdupq_n_s16(k.y_bias);
    const int16x8_t cb = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(cb8)), c128);
    const int16x8_t cr = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(cr8)), c128);
    const int16x4_t cb_lo = vget_low_s16(cb), cb_hi = vget_high_s16(cb);
    const int16x4_t cr_lo = vget_low_s16(cr), cr_hi = vget_high_s16(cr);

    const int32x4_t dr_lo = vmull_n_s16(cr_lo, k.r_cr);
    const int32x4_t dr_hi = vmull_n_s16(cr_hi, k.r_cr);
    const int32x4_t dg_lo = vmlal_n_s16(vmull_n_s16(cb_lo, k.g_cb), cr_lo, k.g_cr);
    const int32x4_t dg_hi = vmlal_n_s16(vmull_n_s16(cb_hi, k.g_cb), cr_hi, k.g_cr);
    const int32x4_t db_lo = vmull_n_s16(cb_lo, k.b_cb);
    const int32x4_t db_hi = vmull_n_s16(cb_hi, k.b_cb);

    auto finish_row = [&](uint8x8_t y8, uint8_t *dst) {
        const int16x8_t y16 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(y8)), bias);
        const int32x4_t yy_lo = vmull_n_s16(vget_low_s16(y16), k.y_scale);
        const int32x4_t yy_hi = vmull_n_s16(vget_high_s16(y16), k.y_scale);
        uint8x8x4_t out{};
        out.val[0] = vqmovn_u16(vcombine_u16(vqrshrun_n_s32(vaddq_s32(yy_lo, dr_lo), 13),
                                             vqrshrun_n_s32(vaddq_s32(yy_hi, dr_hi), 13)));
        out.val[1] = vqmovn_u16(vcombine_u16(vqrshrun_n_s32(vsubq_s32(yy_lo, dg_lo), 13),
                                             vqrshrun_n_s32(vsubq_s32(yy_hi, dg_hi), 13)));
        out.val[2] = vqmovn_u16(vcombine_u16(vqrshrun_n_s32(vaddq_s32(yy_lo, db_lo), 13),
                                             vqrshrun_n_s32(vaddq_s32(yy_hi, db_hi), 13)));
        out.val[3] = vdup_n_u8(255u);
        vst4_u8(dst, out);
    };
    finish_row(y_top8, dst_top);
    finish_row(y_bot8, dst_bot);
}
#endif

/* Wave 2.5b (v3.1): Universal L1-cached row staging + multi-core row striping for >= 0.5 MP images.
 * Writes NEON/scalar output into an L1-resident alignas(64) row buffer first, then issues a single
 * contiguous burst memcpy into the Write-Combine (WC) GPU BO so ARM64 WC buffers combine at full
 * cache-line throughput with zero partial-lane flushes. */
inline void nm_mali_ycbcr_convert_rows_8bit(const NmYcbcrLockedPlanes &src,
                                            uint8_t *dst_base,
                                            uint32_t dst_row_stride_bytes,
                                            uint32_t eff_w,
                                            uint32_t cw,
                                            uint32_t ch,
                                            bool sub_x,
                                            bool sub_y,
                                            const NmYcbcrQ13Coeffs &k,
                                            uint32_t y_begin,
                                            uint32_t y_end) noexcept {
    alignas(64) uint8_t stack_row[16384];  /* Row A (up to 4096px wide RGBA8 in L1) */
    alignas(64) uint8_t stack_row2[16384]; /* Row B for dual-row 4:2:0 chroma reuse */
    const size_t row_bytes = size_t(eff_w) * 4u;
    std::vector<uint8_t> heap_row, heap_row2;
    uint8_t *row_buf = stack_row;
    uint8_t *row_buf2 = stack_row2;
    if (row_bytes > sizeof(stack_row)) {
        heap_row.resize(row_bytes);
        row_buf = heap_row.data();
        if (sub_x && sub_y) {
            heap_row2.resize(row_bytes);
            row_buf2 = heap_row2.data();
        }
    }
    uint32_t y = y_begin;
    if (sub_x && sub_y) {
        /* Dual-row 4:2:0 fast loop: process aligned even pairs (y, y+1) sharing one chroma row cy = y >> 1 */
        if ((y & 1u) == 0u) {
            for (; y + 1u < y_end; y += 2u) {
                const uint32_t cy = std::min(y >> 1u, ch - 1u);
                const uint8_t *y_top = src.plane0 + size_t(y) * src.plane0_bpr;
                const uint8_t *y_bot = src.plane0 + size_t(y + 1u) * src.plane0_bpr;
                const uint8_t *uv_row = src.plane1 + size_t(cy) * src.plane1_bpr;
                uint8_t *dst_top = dst_base + size_t(y) * dst_row_stride_bytes;
                uint8_t *dst_bot = dst_base + size_t(y + 1u) * dst_row_stride_bytes;
                uint32_t x = 0u;
#if defined(__aarch64__) && defined(__ARM_NEON)
                for (; x + 16u <= eff_w && ((x >> 1u) + 8u) <= cw; x += 16u) {
                    const uint8x16_t yt16 = vld1q_u8(y_top + x);
                    const uint8x16_t yb16 = vld1q_u8(y_bot + x);
                    const uint8x8x2_t uv8 = vld2_u8(uv_row + size_t(x >> 1u) * 2u);
                    nm_mali_ycbcr8_convert_2x8px_420_neon(
                        vget_low_u8(yt16), vget_low_u8(yb16),
                        vzip1_u8(uv8.val[0], uv8.val[0]), vzip1_u8(uv8.val[1], uv8.val[1]),
                        k, row_buf + size_t(x) * 4u, row_buf2 + size_t(x) * 4u);
                    nm_mali_ycbcr8_convert_2x8px_420_neon(
                        vget_high_u8(yt16), vget_high_u8(yb16),
                        vzip2_u8(uv8.val[0], uv8.val[0]), vzip2_u8(uv8.val[1], uv8.val[1]),
                        k, row_buf + size_t(x + 8u) * 4u, row_buf2 + size_t(x + 8u) * 4u);
                }
#endif
                for (; x + 1u < eff_w; x += 2u) {
                    const uint32_t cx = std::min(x >> 1u, cw - 1u);
                    const int32_t cb = int32_t(uv_row[size_t(cx) * 2u + 0u]) - 128;
                    const int32_t cr = int32_t(uv_row[size_t(cx) * 2u + 1u]) - 128;
                    const int32_t dr = cr * int32_t(k.r_cr);
                    const int32_t dg = cb * int32_t(k.g_cb) + cr * int32_t(k.g_cr);
                    const int32_t db = cb * int32_t(k.b_cb);
                    const int32_t yy00 = (int32_t(y_top[x]) - int32_t(k.y_bias)) * int32_t(k.y_scale);
                    const int32_t yy01 = (int32_t(y_top[x + 1u]) - int32_t(k.y_bias)) * int32_t(k.y_scale);
                    const int32_t yy10 = (int32_t(y_bot[x]) - int32_t(k.y_bias)) * int32_t(k.y_scale);
                    const int32_t yy11 = (int32_t(y_bot[x + 1u]) - int32_t(k.y_bias)) * int32_t(k.y_scale);
                    uint8_t *pt = row_buf + size_t(x) * 4u;
                    pt[0] = nm_mali_clamp_u8_q13(yy00 + dr);
                    pt[1] = nm_mali_clamp_u8_q13(yy00 - dg);
                    pt[2] = nm_mali_clamp_u8_q13(yy00 + db);
                    pt[3] = 255u;
                    pt[4] = nm_mali_clamp_u8_q13(yy01 + dr);
                    pt[5] = nm_mali_clamp_u8_q13(yy01 - dg);
                    pt[6] = nm_mali_clamp_u8_q13(yy01 + db);
                    pt[7] = 255u;
                    uint8_t *pb = row_buf2 + size_t(x) * 4u;
                    pb[0] = nm_mali_clamp_u8_q13(yy10 + dr);
                    pb[1] = nm_mali_clamp_u8_q13(yy10 - dg);
                    pb[2] = nm_mali_clamp_u8_q13(yy10 + db);
                    pb[3] = 255u;
                    pb[4] = nm_mali_clamp_u8_q13(yy11 + dr);
                    pb[5] = nm_mali_clamp_u8_q13(yy11 - dg);
                    pb[6] = nm_mali_clamp_u8_q13(yy11 + db);
                    pb[7] = 255u;
                }
                if (x < eff_w) {
                    const uint32_t cx = std::min(x >> 1u, cw - 1u);
                    const int32_t cb = int32_t(uv_row[size_t(cx) * 2u + 0u]) - 128;
                    const int32_t cr = int32_t(uv_row[size_t(cx) * 2u + 1u]) - 128;
                    const int32_t dr = cr * int32_t(k.r_cr);
                    const int32_t dg = cb * int32_t(k.g_cb) + cr * int32_t(k.g_cr);
                    const int32_t db = cb * int32_t(k.b_cb);
                    const int32_t yy0 = (int32_t(y_top[x]) - int32_t(k.y_bias)) * int32_t(k.y_scale);
                    const int32_t yy1 = (int32_t(y_bot[x]) - int32_t(k.y_bias)) * int32_t(k.y_scale);
                    uint8_t *pt = row_buf + size_t(x) * 4u;
                    pt[0] = nm_mali_clamp_u8_q13(yy0 + dr);
                    pt[1] = nm_mali_clamp_u8_q13(yy0 - dg);
                    pt[2] = nm_mali_clamp_u8_q13(yy0 + db);
                    pt[3] = 255u;
                    uint8_t *pb = row_buf2 + size_t(x) * 4u;
                    pb[0] = nm_mali_clamp_u8_q13(yy1 + dr);
                    pb[1] = nm_mali_clamp_u8_q13(yy1 - dg);
                    pb[2] = nm_mali_clamp_u8_q13(yy1 + db);
                    pb[3] = 255u;
                }
                std::memcpy(dst_top, row_buf, row_bytes);
                std::memcpy(dst_bot, row_buf2, row_bytes);
            }
        }
    }
    for (; y < y_end; ++y) {
        const uint32_t cy = std::min(sub_y ? (y >> 1u) : y, ch - 1u);
        const uint8_t *y_row = src.plane0 + size_t(y) * src.plane0_bpr;
        const uint8_t *uv_row = src.plane1 + size_t(cy) * src.plane1_bpr;
        uint8_t *dst = dst_base + size_t(y) * dst_row_stride_bytes;
        uint32_t x = 0u;
#if defined(__aarch64__) && defined(__ARM_NEON)
        if (sub_x) {
            for (; x + 16u <= eff_w && ((x >> 1u) + 8u) <= cw; x += 16u) {
                const uint8x16_t y16 = vld1q_u8(y_row + x);
                const uint8x8x2_t uv8 = vld2_u8(uv_row + size_t(x >> 1u) * 2u);
                nm_mali_ycbcr8_convert_8px_neon(
                    vget_low_u8(y16), vzip1_u8(uv8.val[0], uv8.val[0]),
                    vzip1_u8(uv8.val[1], uv8.val[1]), k, row_buf + size_t(x) * 4u);
                nm_mali_ycbcr8_convert_8px_neon(
                    vget_high_u8(y16), vzip2_u8(uv8.val[0], uv8.val[0]),
                    vzip2_u8(uv8.val[1], uv8.val[1]), k, row_buf + size_t(x + 8u) * 4u);
            }
        } else {
            for (; x + 8u <= eff_w && x + 8u <= cw; x += 8u) {
                const uint8x8_t y8 = vld1_u8(y_row + x);
                const uint8x8x2_t uv8 = vld2_u8(uv_row + size_t(x) * 2u);
                nm_mali_ycbcr8_convert_8px_neon(y8, uv8.val[0], uv8.val[1], k, row_buf + size_t(x) * 4u);
            }
        }
#endif
        for (; x < eff_w; ++x) {
            const uint32_t cx = std::min(sub_x ? (x >> 1u) : x, cw - 1u);
            const int32_t yv = int32_t(y_row[x]) - int32_t(k.y_bias);
            const int32_t cb = int32_t(uv_row[size_t(cx) * 2u + 0u]) - 128;
            const int32_t cr = int32_t(uv_row[size_t(cx) * 2u + 1u]) - 128;
            const int32_t yy = yv * int32_t(k.y_scale);
            uint8_t *px = row_buf + size_t(x) * 4u;
            px[0] = nm_mali_clamp_u8_q13(yy + cr * int32_t(k.r_cr));
            px[1] = nm_mali_clamp_u8_q13(yy - cb * int32_t(k.g_cb) - cr * int32_t(k.g_cr));
            px[2] = nm_mali_clamp_u8_q13(yy + cb * int32_t(k.b_cb));
            px[3] = 255u;
        }
        std::memcpy(dst, row_buf, row_bytes);
    }
}

inline void nm_mali_ycbcr_convert_rows_10bit(const NmYcbcrLockedPlanes &src,
                                             uint8_t *dst_base,
                                             uint32_t dst_row_stride_bytes,
                                             uint32_t eff_w,
                                             uint32_t cw,
                                             uint32_t ch,
                                             bool sub_x,
                                             bool sub_y,
                                             bool sw_srgb_eotf,
                                             const NmYcbcrFloatCoeffs &fc,
                                             float y_off,
                                             float y_inv,
                                             float c_inv,
                                             uint32_t y_begin,
                                             uint32_t y_end) noexcept {
    alignas(64) uint8_t stack_row[16384];
    const size_t dst_bpp = sw_srgb_eotf ? 8u : 4u;
    const size_t row_bytes = size_t(eff_w) * dst_bpp;
    std::vector<uint8_t> heap_row;
    uint8_t *row_buf = stack_row;
    if (row_bytes > sizeof(stack_row)) {
        heap_row.resize(row_bytes);
        row_buf = heap_row.data();
    }
    for (uint32_t y = y_begin; y < y_end; ++y) {
        const uint32_t cy = std::min(sub_y ? (y >> 1u) : y, ch - 1u);
        const uint8_t *y_row = src.plane0 + size_t(y) * src.plane0_bpr;
        const uint8_t *uv_row = src.plane1 + size_t(cy) * src.plane1_bpr;
        uint8_t *dst = dst_base + size_t(y) * dst_row_stride_bytes;
        for (uint32_t x = 0u; x < eff_w; ++x) {
            const uint32_t cx = std::min(sub_x ? (x >> 1u) : x, cw - 1u);
            uint16_t raw_y = 0u, raw_cb = 0u, raw_cr = 0u;
            std::memcpy(&raw_y, y_row + size_t(x) * 2u, 2u);
            std::memcpy(&raw_cb, uv_row + size_t(cx) * 4u, 2u);
            std::memcpy(&raw_cr, uv_row + size_t(cx) * 4u + 2u, 2u);
            const float yn = (static_cast<float>(raw_y >> 6u) - y_off) * y_inv;
            const float cbn = (static_cast<float>(raw_cb >> 6u) - 512.0f) * c_inv;
            const float crn = (static_cast<float>(raw_cr >> 6u) - 512.0f) * c_inv;
            float r = std::clamp(yn + fc.r_cr * crn, 0.0f, 1.0f);
            float g = std::clamp(yn - fc.g_cb * cbn - fc.g_cr * crn, 0.0f, 1.0f);
            float b = std::clamp(yn + fc.b_cb * cbn, 0.0f, 1.0f);
            if (sw_srgb_eotf) {
                uint16_t px[4] = {
                    nm_mali_f32_to_f16(nm_mali_srgb_to_linear(r)),
                    nm_mali_f32_to_f16(nm_mali_srgb_to_linear(g)),
                    nm_mali_f32_to_f16(nm_mali_srgb_to_linear(b)),
                    0x3C00u, /* 1.0h */
                };
                std::memcpy(row_buf + size_t(x) * 8u, px, 8u);
            } else {
                const uint32_t r10 = static_cast<uint32_t>(std::lround(r * 1023.0f)) & 0x3FFu;
                const uint32_t g10 = static_cast<uint32_t>(std::lround(g * 1023.0f)) & 0x3FFu;
                const uint32_t b10 = static_cast<uint32_t>(std::lround(b * 1023.0f)) & 0x3FFu;
                const uint32_t packed = r10 | (g10 << 10u) | (b10 << 20u) | (3u << 30u);
                std::memcpy(row_buf + size_t(x) * 4u, &packed, 4u);
            }
        }
        std::memcpy(dst, row_buf, row_bytes);
    }
}

template <typename Fn>
inline void nm_mali_ycbcr_dispatch_stripes(uint32_t eff_h, uint32_t stripes, const Fn &fn) noexcept {
    if (stripes <= 1u || eff_h < stripes * 16u) {
        fn(0u, eff_h);
        return;
    }
    auto bounds = [&](uint32_t si, uint32_t &yb, uint32_t &ye) {
        yb = (si == 0u) ? 0u : (((eff_h * si) / stripes) & ~1u);
        ye = (si + 1u == stripes) ? eff_h : (((eff_h * (si + 1u)) / stripes) & ~1u);
    };
#if defined(__APPLE__)
    dispatch_apply(static_cast<size_t>(stripes),
                   dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                   ^(size_t si) {
                       uint32_t yb = 0u, ye = 0u;
                       bounds(static_cast<uint32_t>(si), yb, ye);
                       if (yb < ye) fn(yb, ye);
                   });
#else
    std::vector<std::thread> workers;
    workers.reserve(stripes - 1u);
    for (uint32_t si = 1u; si < stripes; ++si) {
        uint32_t yb = 0u, ye = 0u;
        bounds(si, yb, ye);
        if (yb < ye) {
            workers.emplace_back([&, yb, ye]() { fn(yb, ye); });
        }
    }
    {
        uint32_t yb = 0u, ye = 0u;
        bounds(0u, yb, ye);
        if (yb < ye) fn(yb, ye);
    }
    for (auto &w : workers) w.join();
#endif
}

inline bool nm_mali_ycbcr_convert_2plane_ex(const NmYcbcrFormatSpec &spec,
                                            NmYcbcrMatrix matrix,
                                            bool full_range,
                                            uint32_t width,
                                            uint32_t height,
                                            const NmYcbcrLockedPlanes &src,
                                            uint8_t *dst_base,
                                            uint32_t dst_row_stride_bytes,
                                            bool allow_parallel) noexcept {
    if (!dst_base || width == 0u || height == 0u || !src.plane0 || !src.plane1 ||
        src.plane0_w == 0u || src.plane0_h == 0u || src.plane1_w == 0u || src.plane1_h == 0u) {
        return false;
    }
    const bool sub_x = (spec.subsampling != NmYcbcrSubsampling::Sub444);
    const bool sub_y = (spec.subsampling == NmYcbcrSubsampling::Sub420);
    const uint32_t eff_w = std::min(width, src.plane0_w);
    const uint32_t eff_h = std::min(height, src.plane0_h);
    static constexpr uint64_t kParallelMinPixels = 524288ULL; /* >= 0.5 MP -> 4-way stripe */
    const uint32_t stripes = (allow_parallel && uint64_t(eff_w) * eff_h >= kParallelMinPixels && eff_h >= 64u) ? 4u : 1u;

    if (spec.bit_depth == NmYcbcrBitDepth::Bits8) {
        if (uint64_t(src.plane0_bpr) < uint64_t(eff_w) ||
            uint64_t(dst_row_stride_bytes) < uint64_t(eff_w) * 4u) return false;
        const uint32_t need_cw = sub_x ? ((eff_w + 1u) >> 1u) : eff_w;
        const uint32_t cw = std::min(src.plane1_w, need_cw);
        const uint32_t ch = src.plane1_h;
        if (cw == 0u || ch == 0u || uint64_t(src.plane1_bpr) < uint64_t(cw) * 2u) return false;
        const uint32_t max_cy = std::min(sub_y ? ((eff_h - 1u) >> 1u) : (eff_h - 1u), ch - 1u);
        if (src.plane0_avail_bytes > 0u) {
            const uint64_t p0_need = uint64_t(src.plane0_bpr) * uint64_t(eff_h - 1u) + uint64_t(eff_w);
            if (p0_need > src.plane0_avail_bytes) return false;
        }
        if (src.plane1_avail_bytes > 0u) {
            const uint64_t p1_need = uint64_t(src.plane1_bpr) * uint64_t(max_cy) + uint64_t(cw) * 2u;
            if (p1_need > src.plane1_avail_bytes) return false;
        }

        const NmYcbcrQ13Coeffs k = nm_mali_ycbcr_q13_coeffs(matrix, full_range);
        nm_mali_ycbcr_dispatch_stripes(eff_h, stripes, [&](uint32_t yb, uint32_t ye) {
            nm_mali_ycbcr_convert_rows_8bit(src, dst_base, dst_row_stride_bytes,
                                            eff_w, cw, ch, sub_x, sub_y, k, yb, ye);
        });
        return true;
    }

    /* 10-bit unpacked MSB-aligned in uint16_t ('x420'/'xf20'/'x422'/'xf22'/'x444'/'xf44') */
    const uint32_t dst_bpp = spec.sw_srgb_eotf ? 8u : 4u; /* RGBA16F vs RGB10A2_UNORM */
    if (uint64_t(src.plane0_bpr) < uint64_t(eff_w) * 2u ||
        uint64_t(dst_row_stride_bytes) < uint64_t(eff_w) * dst_bpp) return false;
    const uint32_t need_cw = sub_x ? ((eff_w + 1u) >> 1u) : eff_w;
    const uint32_t cw = std::min(src.plane1_w, need_cw);
    const uint32_t ch = src.plane1_h;
    if (cw == 0u || ch == 0u || uint64_t(src.plane1_bpr) < uint64_t(cw) * 4u) return false;
    const uint32_t max_cy = std::min(sub_y ? ((eff_h - 1u) >> 1u) : (eff_h - 1u), ch - 1u);
    if (src.plane0_avail_bytes > 0u) {
        const uint64_t p0_need = uint64_t(src.plane0_bpr) * uint64_t(eff_h - 1u) + uint64_t(eff_w) * 2u;
        if (p0_need > src.plane0_avail_bytes) return false;
    }
    if (src.plane1_avail_bytes > 0u) {
        const uint64_t p1_need = uint64_t(src.plane1_bpr) * uint64_t(max_cy) + uint64_t(cw) * 4u;
        if (p1_need > src.plane1_avail_bytes) return false;
    }

    const NmYcbcrFloatCoeffs fc = nm_mali_ycbcr_float_coeffs(matrix);
    const float y_off = full_range ? 0.0f : 64.0f;
    const float y_inv = full_range ? (1.0f / 1023.0f) : (1.0f / 876.0f);
    const float c_inv = full_range ? (1.0f / 1023.0f) : (1.0f / 896.0f);

    nm_mali_ycbcr_dispatch_stripes(eff_h, stripes, [&](uint32_t yb, uint32_t ye) {
        nm_mali_ycbcr_convert_rows_10bit(src, dst_base, dst_row_stride_bytes,
                                         eff_w, cw, ch, sub_x, sub_y, spec.sw_srgb_eotf,
                                         fc, y_off, y_inv, c_inv, yb, ye);
    });
    return true;
}

inline bool nm_mali_ycbcr_convert_2plane(const NmYcbcrFormatSpec &spec,
                                         NmYcbcrMatrix matrix,
                                         bool full_range,
                                         uint32_t width,
                                         uint32_t height,
                                         const NmYcbcrLockedPlanes &src,
                                         uint8_t *dst_base,
                                         uint32_t dst_row_stride_bytes) noexcept {
    return nm_mali_ycbcr_convert_2plane_ex(spec, matrix, full_range, width, height,
                                           src, dst_base, dst_row_stride_bytes, true);
}

/* ============================================================================
 * Wave 2.5 V3.3 (T58): Strict Embedded MTLB Extractor for Fat & Mach-O Blobs
 * ============================================================================ */

inline uint16_t nm_read_le16(const uint8_t *p) noexcept {
    return static_cast<uint16_t>(uint16_t(p[0]) | (uint16_t(p[1]) << 8u));
}

inline uint32_t nm_read_le32(const uint8_t *p) noexcept {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8u) | (uint32_t(p[2]) << 16u) | (uint32_t(p[3]) << 24u);
}

inline uint32_t nm_read_be32(const uint8_t *p) noexcept {
    return (uint32_t(p[0]) << 24u) | (uint32_t(p[1]) << 16u) | (uint32_t(p[2]) << 8u) | uint32_t(p[3]);
}

inline uint64_t nm_read_le64(const uint8_t *p) noexcept {
    uint64_t v = 0u;
    for (int i = 0; i < 8; ++i) v |= (uint64_t(p[i]) << (i * 8));
    return v;
}

inline bool nm_has_mtlb_header(const uint8_t *p, size_t len) noexcept {
    return p && len >= 88u && p[0] == 'M' && p[1] == 'T' && p[2] == 'L' && p[3] == 'B';
}

inline bool nm_mtlb_slice_all_entries_valid(const uint8_t *s, size_t total_size, uint32_t *out_fn_count) noexcept {
    if (!nm_has_mtlb_header(s, total_size) || s[10] > 2u) return false;
    const uint64_t fn_off64 = nm_read_le64(s + 24u);
    const uint64_t fn_size64 = nm_read_le64(s + 32u);
    if (fn_off64 < 88u || fn_off64 > total_size - 4u || fn_size64 > total_size - fn_off64 - 4u) return false;
    const size_t fn_off = static_cast<size_t>(fn_off64);
    const size_t entries_end = fn_off + 4u + static_cast<size_t>(fn_size64);
    const uint32_t count = nm_read_le32(s + fn_off);
    if (count == 0u || count > static_cast<size_t>(fn_size64) / 8u) return false;
    size_t at = fn_off + 4u;
    for (uint32_t i = 0u; i < count; ++i) {
        if (at + 8u > entries_end) return false;
        const uint32_t entry_size = nm_read_le32(s + at);
        if (entry_size < 8u || entry_size > entries_end - at) return false;
        const size_t entry_end = at + static_cast<size_t>(entry_size);
        size_t pos = at + 4u;
        bool saw_name = false, saw_endt = false;
        while (pos + 4u <= entry_end) {
            const uint8_t *tag = s + pos;
            if (tag[0] == 'E' && tag[1] == 'N' && tag[2] == 'D' && tag[3] == 'T') {
                if (pos + 4u != entry_end) return false;
                saw_endt = true;
                break;
            }
            if (pos + 6u > entry_end) return false;
            const uint16_t tag_len = nm_read_le16(tag + 4u);
            if (tag_len > entry_end - (pos + 6u)) return false;
            if (tag[0] == 'N' && tag[1] == 'A' && tag[2] == 'M' && tag[3] == 'E') saw_name = true;
            pos += 6u + static_cast<size_t>(tag_len);
        }
        if (!saw_endt || !saw_name) return false;
        at = entry_end;
    }
    if (at != entries_end) return false;
    if (out_fn_count) *out_fn_count = count;
    return true;
}

inline bool nm_mali_extract_embedded_mtlb_slice(const void *raw_buf,
                                                size_t len,
                                                size_t *out_off,
                                                size_t *out_size) noexcept {
    if (!raw_buf || !out_off || !out_size || len < 4u) return false;
    const uint8_t *buf = static_cast<const uint8_t *>(raw_buf);
    if (nm_has_mtlb_header(buf, len)) {
        *out_off = 0u;
        *out_size = len;
        return true;
    }
    /* Universal Fat binary (0xcafebabe): prefer AIR slice (0x01000017), fallback to first valid MTLB or embedded Mach-O */
    if (len >= 28u && buf[0] == 0xCAu && buf[1] == 0xFEu && buf[2] == 0xBAu && buf[3] == 0xBEu) {
        const uint32_t nfat = nm_read_be32(buf + 4u);
        if (nfat <= (len - 8u) / 20u) {
            size_t fallback_off = 0u, fallback_size = 0u;
            for (uint32_t i = 0u; i < nfat; ++i) {
                const uint8_t *e = buf + 8u + static_cast<size_t>(i) * 20u;
                const uint32_t cputype = nm_read_be32(e);
                const uint32_t offset = nm_read_be32(e + 8u);
                const uint32_t size = nm_read_be32(e + 12u);
                if (offset <= len && size <= len - offset) {
                    if (nm_has_mtlb_header(buf + offset, size)) {
                        if (cputype == 0x01000017u) {
                            *out_off = offset;
                            *out_size = size;
                            return true;
                        }
                        if (!fallback_size) {
                            fallback_off = offset;
                            fallback_size = size;
                        }
                    } else if (size >= 92u &&
                               buf[offset] == 0xCFu && buf[offset + 1u] == 0xFAu &&
                               buf[offset + 2u] == 0xEDu && buf[offset + 3u] == 0xFEu) {
                        size_t sub_off = 0u, sub_size = 0u;
                        if (!fallback_size &&
                            nm_mali_extract_embedded_mtlb_slice(buf + offset, size, &sub_off, &sub_size)) {
                            fallback_off = offset + sub_off;
                            fallback_size = sub_size;
                        }
                    }
                }
            }
            if (fallback_size > 0u) {
                *out_off = fallback_off;
                *out_size = fallback_size;
                return true;
            }
        }
    }
    /* 64-bit little-endian Mach-O (0xcffaedfe) containing embedded MTLB section */
    if (len >= 92u && buf[0] == 0xCFu && buf[1] == 0xFAu && buf[2] == 0xEDu && buf[3] == 0xFEu) {
        size_t best_off = 0u, best_size = 0u;
        uint32_t best_count = 0u;
        size_t off = 0u;
        while (off + 92u <= len) {
            const void *hit = std::memchr(buf + off, 'M', len - off - 87u);
            if (!hit) break;
            off = static_cast<size_t>(static_cast<const uint8_t *>(hit) - buf);
            if (buf[off + 1u] == 'T' && buf[off + 2u] == 'L' && buf[off + 3u] == 'B' && buf[off + 4u] == 0x01u) {
                const uint64_t total_size64 = nm_read_le64(buf + off + 16u);
                if (total_size64 >= 88u && total_size64 <= len - off) {
                    const size_t total_size = static_cast<size_t>(total_size64);
                    uint32_t fn_count = 0u;
                    if (nm_mtlb_slice_all_entries_valid(buf + off, total_size, &fn_count)) {
                        if (fn_count > best_count || (fn_count == best_count && total_size > best_size)) {
                            best_count = fn_count;
                            best_size = total_size;
                            best_off = off;
                        }
                    }
                    off += total_size;
                    continue;
                }
            }
            off += 1u;
        }
        if (best_size > 0u) {
            *out_off = best_off;
            *out_size = best_size;
            return true;
        }
    }
    return false;
}

/* ============================================================================
 * Wave 2.5 V3.3 (G20R3 #907 & #902): File URL Normalization & Archive Policy
 * ============================================================================ */

inline bool nm_mali_accept_schemeless_file_url(bool is_file_url,
                                               const char *scheme,
                                               const char *host,
                                               const char *path) noexcept {
    if (is_file_url) return true;
    if (scheme && scheme[0] != '\0') return false;
    if (host && host[0] != '\0') return false;
    if (!path || path[0] != '/') return false;
    /* Reject protocol-relative paths ("//host/path") */
    if (path[1] == '/') return false;
    return true;
}

inline bool nm_mali_is_apple_foreign_archive_magic(const uint8_t magic[8], size_t got) noexcept {
    if (!magic || got != 8u) return false;
    if (std::memcmp(magic, "NMV2BARC", 8u) == 0) return false;
    if (std::memcmp(magic, "MTLB", 4u) == 0) return false; /* Never treat shader libraries as binary archives! */
    if (magic[0] == 0xCFu && magic[1] == 0xFAu && magic[2] == 0xEDu && magic[3] == 0xFEu) return true;
    if (magic[0] == 0xCAu && magic[1] == 0xFEu && magic[2] == 0xBAu && (magic[3] == 0xBEu || magic[3] == 0xBFu)) return true;
    if ((magic[0] == 0xBEu || magic[0] == 0xBFu) && magic[1] == 0xBAu && magic[2] == 0xFEu && magic[3] == 0xCAu) return true;
    return false;
}

inline bool nm_mali_is_allowed_system_empty_archive_path(const char *canonical_path) noexcept {
    if (!canonical_path || canonical_path[0] != '/') return false;
    if (std::strstr(canonical_path, "/..") != nullptr) return false;
    static constexpr const char *kAllowedPaths[] = {
        "/System/Library/Frameworks/ImageIO.framework/archive.metallib",
        "/System/Cryptexes/OS/System/Library/Frameworks/ImageIO.framework/archive.metallib",
        "/private/preboot/Cryptexes/OS/System/Library/Frameworks/ImageIO.framework/archive.metallib",
    };
    for (const char *allowed : kAllowedPaths) {
        if (std::strcmp(canonical_path, allowed) == 0) return true;
    }
    return false;
}

/* ============================================================================
 * Wave 2.5 V3.3 (G34 M34-1): Kernel/GPU Timestamp Monotonic Domain Clamp
 * ============================================================================ */

struct NmResolvedKernelTimes {
    double kernel_start = 0.0;
    double kernel_end = 0.0;
};

inline NmResolvedKernelTimes nm_mali_resolve_kernel_times(double raw_ks,
                                                          double raw_ke,
                                                          bool scheduled_or_later,
                                                          bool is_error,
                                                          double gpu_start,
                                                          double gpu_end) noexcept {
    if (is_error || !scheduled_or_later || raw_ks <= 0.0) {
        return {0.0, 0.0};
    }
    double ks = raw_ks;
    double ke = (raw_ke >= raw_ks) ? raw_ke : raw_ks;
    if (gpu_start > 0.0) {
        double bound = gpu_start;
        if (gpu_end > 0.0 && bound > gpu_end) bound = gpu_end;
        if (ke > bound) ke = bound;
        if (ks > ke) ks = ke;
    }
    return {ks, ke};
}

} // namespace nm::mali::rt

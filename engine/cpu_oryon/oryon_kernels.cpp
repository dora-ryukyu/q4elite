#include "oryon_kernels.h"

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstring>

namespace q4e {

namespace {

inline float fp16_bits_to_f32(uint16_t h_bits) noexcept {
#if defined(__ARM_FP16_FORMAT_IEEE) || defined(__aarch64__)
    __fp16 h;
    std::memcpy(&h, &h_bits, sizeof(h_bits));
    return static_cast<float>(h);
#else
    const uint32_t sign = (static_cast<uint32_t>(h_bits) & 0x8000u) << 16;
    const uint32_t exp  = (h_bits >> 10) & 0x1Fu;
    const uint32_t mant = h_bits & 0x03FFu;
    uint32_t f_bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            f_bits = sign;
        } else {
            int e = -14;
            uint32_t m = mant;
            while ((m & 0x0400u) == 0) { m <<= 1; e--; }
            m &= 0x03FFu;
            f_bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        f_bits = sign | 0x7F800000u | (mant << 13);
    } else {
        f_bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f_bits, sizeof(out));
    return out;
#endif
}

inline uint16_t load_u16(const void* p) noexcept {
    uint16_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint16_t f32_to_fp16_bits(float v) noexcept {
#if defined(__ARM_FP16_FORMAT_IEEE) || defined(__aarch64__)
    __fp16 h = static_cast<__fp16>(v);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
#else
    uint32_t f = 0;
    std::memcpy(&f, &v, sizeof(f));
    const uint32_t sign = (f >> 16) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((f >> 23) & 0xFFu) - 127;
    const uint32_t mant = f & 0x7FFFFFu;
    if (exp > 15) return static_cast<uint16_t>(sign | 0x7C00u);
    if (exp < -14) return static_cast<uint16_t>(sign);
    const uint32_t h_exp = static_cast<uint32_t>(exp + 15) << 10;
    const uint32_t h_mant = (mant + 0x1000u) >> 13;
    return static_cast<uint16_t>(sign | (h_exp + h_mant));
#endif
}

template <typename Fn>
inline void dispatch_rows(ThreadPool& pool, size_t rows, size_t cols, Fn&& fn) {
    if (pool.size() <= 1 || rows <= 16 || rows * cols <= 65536) {
        fn(0, rows, 0);
    } else {
        pool.parallel_for(0, rows, std::forward<Fn>(fn));
    }
}

#if defined(__ARM_NEON) || defined(__aarch64__)
inline float32x4_t load_fp16x4_u(const uint16_t* p0, const uint16_t* p1,
                                 const uint16_t* p2, const uint16_t* p3) noexcept {
    uint16x4_t h = vdup_n_u16(0);
    h = vset_lane_u16(load_u16(p0), h, 0);
    h = vset_lane_u16(load_u16(p1), h, 1);
    h = vset_lane_u16(load_u16(p2), h, 2);
    h = vset_lane_u16(load_u16(p3), h, 3);
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) || defined(__aarch64__)
    return vcvt_f32_f16(vreinterpret_f16_u16(h));
#else
    float out[4] = {
        fp16_bits_to_f32(load_u16(p0)),
        fp16_bits_to_f32(load_u16(p1)),
        fp16_bits_to_f32(load_u16(p2)),
        fp16_bits_to_f32(load_u16(p3))
    };
    return vld1q_f32(out);
#endif
}
#endif

#if defined(__ARM_FEATURE_DOTPROD)
inline int32_t dot_i8x32(const int8_t* a, const int8_t* b) noexcept {
    int32x4_t acc = vdupq_n_s32(0);
    acc = vdotq_s32(acc, vld1q_s8(a), vld1q_s8(b));
    acc = vdotq_s32(acc, vld1q_s8(a + 16), vld1q_s8(b + 16));
    return vaddvq_s32(acc);
}

inline int32_t dot_i8x16x2(int8x16_t a0, int8x16_t a1, int8x16_t b0, int8x16_t b1) noexcept {
    int32x4_t acc = vdupq_n_s32(0);
    acc = vdotq_s32(acc, a0, b0);
    acc = vdotq_s32(acc, a1, b1);
    return vaddvq_s32(acc);
}
#endif

#if defined(__ARM_NEON) || defined(__aarch64__)
static constexpr uint8_t kBsIdx0[16] = {0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3};
static constexpr uint8_t kBsIdx1[16] = {4,4,4,4, 5,5,5,5, 6,6,6,6, 7,7,7,7};
static constexpr int8_t  kBsShr[16]  = {0,-2,-4,-6, 0,-2,-4,-6, 0,-2,-4,-6, 0,-2,-4,-6};

template <bool Is2Bit>
inline void decode_bitsliced_block(const uint8_t* q_hi,
                                   const uint8_t* q_lo,
                                   size_t gb,
                                   uint8x16_t idx0,
                                   uint8x16_t idx1,
                                   int8x16_t shr,
                                   uint8x16_t m2,
                                   int8x16_t bias,
                                   int8x16_t& w0,
                                   int8x16_t& w1) noexcept {
    uint64_t hi64 = 0;
    std::memcpy(&hi64, q_hi + gb * 8, 8);
    const uint8x16_t raw_hi = vreinterpretq_u8_u64(vdupq_n_u64(hi64));
    const uint8x16_t hi0 = vandq_u8(vshlq_u8(vqtbl1q_u8(raw_hi, idx0), shr), m2);
    const uint8x16_t hi1 = vandq_u8(vshlq_u8(vqtbl1q_u8(raw_hi, idx1), shr), m2);

    if constexpr (Is2Bit) {
        // 2-bit centroid: val = d * (4*h - 6.5) = (0.5 * d) * (8*h - 13)
        w0 = vsubq_s8(vreinterpretq_s8_u8(vshlq_n_u8(hi0, 3)), bias);
        w1 = vsubq_s8(vreinterpretq_s8_u8(vshlq_n_u8(hi1, 3)), bias);
    } else {
        uint64_t lo64 = 0;
        std::memcpy(&lo64, q_lo + gb * 8, 8);
        const uint8x16_t raw_lo = vreinterpretq_u8_u64(vdupq_n_u64(lo64));
        const uint8x16_t lo0 = vandq_u8(vshlq_u8(vqtbl1q_u8(raw_lo, idx0), shr), m2);
        const uint8x16_t lo1 = vandq_u8(vshlq_u8(vqtbl1q_u8(raw_lo, idx1), shr), m2);
        w0 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshlq_n_u8(hi0, 2), lo0)), bias);
        w1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshlq_n_u8(hi1, 2), lo1)), bias);
    }
}
#endif

template <bool Is2Bit>
inline int32_t dot_bitsliced_scalar(const uint8_t* q_hi,
                                    const uint8_t* q_lo,
                                    size_t gb,
                                    const int8_t* x_blk) noexcept {
    int32_t dot = 0;
    const uint8_t* hp = q_hi + gb * 8;
    const uint8_t* lp = Is2Bit ? nullptr : (q_lo + gb * 8);
    for (int byte_i = 0; byte_i < 8; ++byte_i) {
        const uint8_t hb = hp[byte_i];
        const uint8_t lb = Is2Bit ? 0 : lp[byte_i];
        for (int sub = 0; sub < 4; ++sub) {
            const int hi = (hb >> (sub * 2)) & 0x03;
            const int w = Is2Bit ? (8 * hi - 13) : (((hi << 2) | ((lb >> (sub * 2)) & 0x03)) - 8);
            dot += w * static_cast<int32_t>(x_blk[byte_i * 4 + sub]);
        }
    }
    return dot;
}

#if defined(__ARM_FEATURE_DOTPROD)
template <bool Is2Bit>
inline int32x4_t dot_bitsliced_2blks(const uint8_t* q_hi,
                                     const uint8_t* q_lo,
                                     size_t gb,
                                     int8x16_t px0,
                                     int8x16_t px1,
                                     int8x16_t px2,
                                     int8x16_t px3,
                                     uint8x16_t m3,
                                     int8x16_t bias) noexcept {
    const uint8x16_t r_hi = vld1q_u8(q_hi + gb * 8);
    int32x4_t acc = vdupq_n_s32(0);
    if constexpr (Is2Bit) {
        const uint8x16_t h0 = vandq_u8(r_hi, m3);
        const uint8x16_t h1 = vandq_u8(vshrq_n_u8(r_hi, 2), m3);
        const uint8x16_t h2 = vandq_u8(vshrq_n_u8(r_hi, 4), m3);
        const uint8x16_t h3 = vshrq_n_u8(r_hi, 6);
        acc = vdotq_s32(acc, vsubq_s8(vreinterpretq_s8_u8(vshlq_n_u8(h0, 3)), bias), px0);
        acc = vdotq_s32(acc, vsubq_s8(vreinterpretq_s8_u8(vshlq_n_u8(h1, 3)), bias), px1);
        acc = vdotq_s32(acc, vsubq_s8(vreinterpretq_s8_u8(vshlq_n_u8(h2, 3)), bias), px2);
        acc = vdotq_s32(acc, vsubq_s8(vreinterpretq_s8_u8(vshlq_n_u8(h3, 3)), bias), px3);
    } else {
        const uint8x16_t r_lo = vld1q_u8(q_lo + gb * 8);
        const uint8x16_t h0 = vandq_u8(r_hi, m3);
        const uint8x16_t l0 = vandq_u8(r_lo, m3);
        const uint8x16_t h1 = vandq_u8(vshrq_n_u8(r_hi, 2), m3);
        const uint8x16_t l1 = vandq_u8(vshrq_n_u8(r_lo, 2), m3);
        const uint8x16_t h2 = vandq_u8(vshrq_n_u8(r_hi, 4), m3);
        const uint8x16_t l2 = vandq_u8(vshrq_n_u8(r_lo, 4), m3);
        const uint8x16_t h3 = vshrq_n_u8(r_hi, 6);
        const uint8x16_t l3 = vshrq_n_u8(r_lo, 6);
        acc = vdotq_s32(acc, vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshlq_n_u8(h0, 2), l0)), bias), px0);
        acc = vdotq_s32(acc, vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshlq_n_u8(h1, 2), l1)), bias), px1);
        acc = vdotq_s32(acc, vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshlq_n_u8(h2, 2), l2)), bias), px2);
        acc = vdotq_s32(acc, vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshlq_n_u8(h3, 2), l3)), bias), px3);
    }
    return acc;
}
#endif

#if defined(__ARM_FEATURE_DOTPROD)
inline void prepare_bs_x_planes(const int8_t* x_q8,
                                size_t n_blocks,
                                int8_t* stack_planes,
                                std::vector<int8_t>& heap_planes,
                                int8_t*& xp0_buf,
                                int8_t*& xp1_buf,
                                int8_t*& xp2_buf,
                                int8_t*& xp3_buf) {
    const size_t plane_bytes = n_blocks * 8;
    int8_t* xp_base = stack_planes;
    if (plane_bytes > 2048) {
        heap_planes.resize(4 * plane_bytes);
        xp_base = heap_planes.data();
    }
    xp0_buf = xp_base + 0 * plane_bytes;
    xp1_buf = xp_base + 1 * plane_bytes;
    xp2_buf = xp_base + 2 * plane_bytes;
    xp3_buf = xp_base + 3 * plane_bytes;
    for (size_t b = 0; b < n_blocks; ++b) {
        const int8x8x4_t d = vld4_s8(x_q8 + b * 32);
        vst1_s8(xp0_buf + b * 8, d.val[0]);
        vst1_s8(xp1_buf + b * 8, d.val[1]);
        vst1_s8(xp2_buf + b * 8, d.val[2]);
        vst1_s8(xp3_buf + b * 8, d.val[3]);
    }
}
#endif

template <bool Is2Bit>
inline void matvec_bitsliced_rows_range(const uint16_t* scales_f16,
                                        const uint8_t* q_hi,
                                        const uint8_t* q_lo,
                                        size_t block_offset,
                                        size_t n_blocks,
                                        float scale_mult,
                                        const int8_t* x_q8,
                                        const int8_t* xp0_buf,
                                        const int8_t* xp1_buf,
                                        const int8_t* xp2_buf,
                                        const int8_t* xp3_buf,
                                        const float* x_d,
                                        float* y,
                                        size_t r0,
                                        size_t r1) noexcept {
#if defined(__ARM_FEATURE_DOTPROD)
    const uint8x16_t m3   = vdupq_n_u8(0x03);
    const int8x16_t  bias = vdupq_n_s8(Is2Bit ? 13 : 8);
    const uint8x16_t idx0 = vld1q_u8(kBsIdx0);
    const uint8x16_t idx1 = vld1q_u8(kBsIdx1);
    const int8x16_t  shr  = vld1q_s8(kBsShr);

    size_t r = r0;
    for (; r + 4 <= r1; r += 4) {
        const size_t rb0 = block_offset + (r + 0) * n_blocks;
        const size_t rb1 = block_offset + (r + 1) * n_blocks;
        const size_t rb2 = block_offset + (r + 2) * n_blocks;
        const size_t rb3 = block_offset + (r + 3) * n_blocks;
        float32x4_t vsum01 = vdupq_n_f32(0.0f);
        float32x4_t vsum23 = vdupq_n_f32(0.0f);
        size_t b = 0;
        for (; b + 2 <= n_blocks; b += 2) {
            if (b + 6 <= n_blocks) {
                __builtin_prefetch(q_hi + (rb0 + b + 4) * 8);
                __builtin_prefetch(q_hi + (rb1 + b + 4) * 8);
                __builtin_prefetch(q_hi + (rb2 + b + 4) * 8);
                __builtin_prefetch(q_hi + (rb3 + b + 4) * 8);
                if constexpr (!Is2Bit) {
                    __builtin_prefetch(q_lo + (rb0 + b + 4) * 8);
                    __builtin_prefetch(q_lo + (rb1 + b + 4) * 8);
                    __builtin_prefetch(q_lo + (rb2 + b + 4) * 8);
                    __builtin_prefetch(q_lo + (rb3 + b + 4) * 8);
                }
            }
            const int8x16_t px0 = vld1q_s8(xp0_buf + b * 8);
            const int8x16_t px1 = vld1q_s8(xp1_buf + b * 8);
            const int8x16_t px2 = vld1q_s8(xp2_buf + b * 8);
            const int8x16_t px3 = vld1q_s8(xp3_buf + b * 8);
            const float32x2_t xd2 = vmul_n_f32(vld1_f32(x_d + b), scale_mult);
            const float32x4_t xd4 = vcombine_f32(xd2, xd2);

            const int32x4_t acc0 = dot_bitsliced_2blks<Is2Bit>(q_hi, q_lo, rb0 + b, px0, px1, px2, px3, m3, bias);
            const int32x4_t acc1 = dot_bitsliced_2blks<Is2Bit>(q_hi, q_lo, rb1 + b, px0, px1, px2, px3, m3, bias);
            const int32x4_t acc2 = dot_bitsliced_2blks<Is2Bit>(q_hi, q_lo, rb2 + b, px0, px1, px2, px3, m3, bias);
            const int32x4_t acc3 = dot_bitsliced_2blks<Is2Bit>(q_hi, q_lo, rb3 + b, px0, px1, px2, px3, m3, bias);

            uint32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            std::memcpy(&s0, scales_f16 + rb0 + b, sizeof(s0));
            std::memcpy(&s1, scales_f16 + rb1 + b, sizeof(s1));
            std::memcpy(&s2, scales_f16 + rb2 + b, sizeof(s2));
            std::memcpy(&s3, scales_f16 + rb3 + b, sizeof(s3));

            const float32x4_t dw01 = vcvt_f32_f16(vreinterpret_f16_u16(
                vreinterpret_u16_u32(vset_lane_u32(s1, vdup_n_u32(s0), 1))));
            const float32x4_t dw23 = vcvt_f32_f16(vreinterpret_f16_u16(
                vreinterpret_u16_u32(vset_lane_u32(s3, vdup_n_u32(s2), 1))));

            vsum01 = vfmaq_f32(vsum01, vcvtq_f32_s32(vpaddq_s32(acc0, acc1)), vmulq_f32(dw01, xd4));
            vsum23 = vfmaq_f32(vsum23, vcvtq_f32_s32(vpaddq_s32(acc2, acc3)), vmulq_f32(dw23, xd4));
        }
        float y0 = vgetq_lane_f32(vsum01, 0) + vgetq_lane_f32(vsum01, 1);
        float y1 = vgetq_lane_f32(vsum01, 2) + vgetq_lane_f32(vsum01, 3);
        float y2 = vgetq_lane_f32(vsum23, 0) + vgetq_lane_f32(vsum23, 1);
        float y3 = vgetq_lane_f32(vsum23, 2) + vgetq_lane_f32(vsum23, 3);
        if (b < n_blocks) {
            int8x16_t w0, w1;
            const int8x16_t x0 = vld1q_s8(x_q8 + b * 32);
            const int8x16_t x1 = vld1q_s8(x_q8 + b * 32 + 16);
            const float xd = scale_mult * x_d[b];
            decode_bitsliced_block<Is2Bit>(q_hi, q_lo, rb0 + b, idx0, idx1, shr, m3, bias, w0, w1);
            y0 += static_cast<float>(dot_i8x16x2(w0, w1, x0, x1)) * (xd * fp16_bits_to_f32(scales_f16[rb0 + b]));
            decode_bitsliced_block<Is2Bit>(q_hi, q_lo, rb1 + b, idx0, idx1, shr, m3, bias, w0, w1);
            y1 += static_cast<float>(dot_i8x16x2(w0, w1, x0, x1)) * (xd * fp16_bits_to_f32(scales_f16[rb1 + b]));
            decode_bitsliced_block<Is2Bit>(q_hi, q_lo, rb2 + b, idx0, idx1, shr, m3, bias, w0, w1);
            y2 += static_cast<float>(dot_i8x16x2(w0, w1, x0, x1)) * (xd * fp16_bits_to_f32(scales_f16[rb2 + b]));
            decode_bitsliced_block<Is2Bit>(q_hi, q_lo, rb3 + b, idx0, idx1, shr, m3, bias, w0, w1);
            y3 += static_cast<float>(dot_i8x16x2(w0, w1, x0, x1)) * (xd * fp16_bits_to_f32(scales_f16[rb3 + b]));
        }
        y[r + 0] = y0;
        y[r + 1] = y1;
        y[r + 2] = y2;
        y[r + 3] = y3;
    }

    for (; r + 2 <= r1; r += 2) {
        const size_t rb0 = block_offset + (r + 0) * n_blocks;
        const size_t rb1 = block_offset + (r + 1) * n_blocks;
        float32x4_t vsum = vdupq_n_f32(0.0f);
        size_t b = 0;
        for (; b + 2 <= n_blocks; b += 2) {
            if (b + 6 <= n_blocks) {
                __builtin_prefetch(q_hi + (rb0 + b + 4) * 8);
                __builtin_prefetch(q_hi + (rb1 + b + 4) * 8);
                if constexpr (!Is2Bit) {
                    __builtin_prefetch(q_lo + (rb0 + b + 4) * 8);
                    __builtin_prefetch(q_lo + (rb1 + b + 4) * 8);
                }
            }
            const int8x16_t px0 = vld1q_s8(xp0_buf + b * 8);
            const int8x16_t px1 = vld1q_s8(xp1_buf + b * 8);
            const int8x16_t px2 = vld1q_s8(xp2_buf + b * 8);
            const int8x16_t px3 = vld1q_s8(xp3_buf + b * 8);
            const int32x4_t acc0 = dot_bitsliced_2blks<Is2Bit>(q_hi, q_lo, rb0 + b, px0, px1, px2, px3, m3, bias);
            const int32x4_t acc1 = dot_bitsliced_2blks<Is2Bit>(q_hi, q_lo, rb1 + b, px0, px1, px2, px3, m3, bias);
            const int32x4_t dots_pair = vpaddq_s32(acc0, acc1);

            uint32_t s0_u32 = 0, s1_u32 = 0;
            std::memcpy(&s0_u32, scales_f16 + rb0 + b, sizeof(s0_u32));
            std::memcpy(&s1_u32, scales_f16 + rb1 + b, sizeof(s1_u32));
            const uint16x4_t sc16 = vreinterpret_u16_u32(vset_lane_u32(s1_u32, vdup_n_u32(s0_u32), 1));
            const float32x4_t dw = vcvt_f32_f16(vreinterpret_f16_u16(sc16));
            const float32x2_t xd2 = vmul_n_f32(vld1_f32(x_d + b), scale_mult);
            const float32x4_t xd4 = vcombine_f32(xd2, xd2);
            vsum = vfmaq_f32(vsum, vcvtq_f32_s32(dots_pair), vmulq_f32(dw, xd4));
        }
        float y0 = vgetq_lane_f32(vsum, 0) + vgetq_lane_f32(vsum, 1);
        float y1 = vgetq_lane_f32(vsum, 2) + vgetq_lane_f32(vsum, 3);
        if (b < n_blocks) {
            int8x16_t w0, w1;
            const int8x16_t x0 = vld1q_s8(x_q8 + b * 32);
            const int8x16_t x1 = vld1q_s8(x_q8 + b * 32 + 16);
            decode_bitsliced_block<Is2Bit>(q_hi, q_lo, rb0 + b, idx0, idx1, shr, m3, bias, w0, w1);
            y0 += static_cast<float>(dot_i8x16x2(w0, w1, x0, x1)) *
                  (scale_mult * fp16_bits_to_f32(scales_f16[rb0 + b]) * x_d[b]);
            decode_bitsliced_block<Is2Bit>(q_hi, q_lo, rb1 + b, idx0, idx1, shr, m3, bias, w0, w1);
            y1 += static_cast<float>(dot_i8x16x2(w0, w1, x0, x1)) *
                  (scale_mult * fp16_bits_to_f32(scales_f16[rb1 + b]) * x_d[b]);
        }
        y[r + 0] = y0;
        y[r + 1] = y1;
    }

    for (; r < r1; ++r) {
        const size_t rb = block_offset + r * n_blocks;
        float32x4_t vsum = vdupq_n_f32(0.0f);
        size_t b = 0;
        for (; b + 2 <= n_blocks; b += 2) {
            const int8x16_t px0 = vld1q_s8(xp0_buf + b * 8);
            const int8x16_t px1 = vld1q_s8(xp1_buf + b * 8);
            const int8x16_t px2 = vld1q_s8(xp2_buf + b * 8);
            const int8x16_t px3 = vld1q_s8(xp3_buf + b * 8);
            const int32x4_t acc = dot_bitsliced_2blks<Is2Bit>(q_hi, q_lo, rb + b, px0, px1, px2, px3, m3, bias);
            const int32x4_t dots = vpaddq_s32(acc, acc);
            uint32_t s_u32 = 0;
            std::memcpy(&s_u32, scales_f16 + rb + b, sizeof(s_u32));
            const float32x2_t dw2 = vget_low_f32(vcvt_f32_f16(vreinterpret_f16_u32(vdup_n_u32(s_u32))));
            const float32x2_t xd2 = vmul_n_f32(vld1_f32(x_d + b), scale_mult);
            vsum = vfmaq_f32(vsum, vcvtq_f32_s32(dots), vcombine_f32(vmul_f32(dw2, xd2), vdup_n_f32(0.0f)));
        }
        float sum = vgetq_lane_f32(vsum, 0) + vgetq_lane_f32(vsum, 1);
        if (b < n_blocks) {
            int8x16_t w0, w1;
            decode_bitsliced_block<Is2Bit>(q_hi, q_lo, rb + b, idx0, idx1, shr, m3, bias, w0, w1);
            const int32_t dot = dot_i8x16x2(w0, w1, vld1q_s8(x_q8 + b * 32), vld1q_s8(x_q8 + b * 32 + 16));
            sum += static_cast<float>(dot) * (scale_mult * fp16_bits_to_f32(scales_f16[rb + b]) * x_d[b]);
        }
        y[r] = sum;
    }
#else
    (void)xp0_buf; (void)xp1_buf; (void)xp2_buf; (void)xp3_buf;
    for (size_t r = r0; r < r1; ++r) {
        const size_t row_blk = block_offset + r * n_blocks;
        float sum = 0.0f;
        for (size_t b = 0; b < n_blocks; ++b) {
            const size_t gb = row_blk + b;
            const float d_w = fp16_bits_to_f32(scales_f16[gb]);
            const int32_t dot = dot_bitsliced_scalar<Is2Bit>(q_hi, q_lo, gb, x_q8 + b * 32);
            sum += static_cast<float>(dot) * (scale_mult * d_w * x_d[b]);
        }
        y[r] = sum;
    }
#endif
}

template <bool Is2Bit>
void matvec_q4_0_bitsliced_impl(ThreadPool& pool,
                                 const uint16_t* scales_f16,
                                 const uint8_t* q_hi,
                                 const uint8_t* q_lo,
                                 size_t block_offset,
                                 const int8_t* x_q8,
                                 const float* x_d,
                                 float* y,
                                 size_t rows,
                                 size_t cols) {
    const size_t n_blocks = (cols + 31) / 32;
    const float scale_mult = Is2Bit ? 0.5f : 1.0f;
    const int8_t* xp0_buf = nullptr;
    const int8_t* xp1_buf = nullptr;
    const int8_t* xp2_buf = nullptr;
    const int8_t* xp3_buf = nullptr;
#if defined(__ARM_FEATURE_DOTPROD)
    int8_t stack_planes[4 * 2048];
    std::vector<int8_t> heap_planes;
    int8_t *p0 = nullptr, *p1 = nullptr, *p2 = nullptr, *p3 = nullptr;
    prepare_bs_x_planes(x_q8, n_blocks, stack_planes, heap_planes, p0, p1, p2, p3);
    xp0_buf = p0; xp1_buf = p1; xp2_buf = p2; xp3_buf = p3;
#endif

    dispatch_rows(pool, rows, cols, [&](size_t r0, size_t r1, int) {
        matvec_bitsliced_rows_range<Is2Bit>(
            scales_f16, q_hi, q_lo, block_offset, n_blocks, scale_mult,
            x_q8, xp0_buf, xp1_buf, xp2_buf, xp3_buf, x_d, y, r0, r1);
    });
}

template <bool Is2Bit>
void matvec_q4_0_bitsliced_gate_up_impl(ThreadPool& pool,
                                         const uint16_t* scales_f16,
                                         const uint8_t* q_hi,
                                         const uint8_t* q_lo,
                                         size_t gate_block_offset,
                                         size_t up_block_offset,
                                         const int8_t* x_q8,
                                         const float* x_d,
                                         float* y_gate,
                                         float* y_up,
                                         size_t d_ff,
                                         size_t cols) {
    const size_t n_blocks = (cols + 31) / 32;
    const float scale_mult = Is2Bit ? 0.5f : 1.0f;
    const int8_t* xp0_buf = nullptr;
    const int8_t* xp1_buf = nullptr;
    const int8_t* xp2_buf = nullptr;
    const int8_t* xp3_buf = nullptr;
#if defined(__ARM_FEATURE_DOTPROD)
    int8_t stack_planes[4 * 2048];
    std::vector<int8_t> heap_planes;
    int8_t *p0 = nullptr, *p1 = nullptr, *p2 = nullptr, *p3 = nullptr;
    prepare_bs_x_planes(x_q8, n_blocks, stack_planes, heap_planes, p0, p1, p2, p3);
    xp0_buf = p0; xp1_buf = p1; xp2_buf = p2; xp3_buf = p3;
#endif

    dispatch_rows(pool, 2 * d_ff, cols, [&](size_t idx0, size_t idx1, int) {
        if (idx0 < d_ff) {
            const size_t g1 = std::min(idx1, d_ff);
            matvec_bitsliced_rows_range<Is2Bit>(
                scales_f16, q_hi, q_lo, gate_block_offset, n_blocks, scale_mult,
                x_q8, xp0_buf, xp1_buf, xp2_buf, xp3_buf, x_d, y_gate, idx0, g1);
        }
        if (idx1 > d_ff) {
            const size_t u0 = (idx0 > d_ff) ? (idx0 - d_ff) : 0;
            const size_t u1 = idx1 - d_ff;
            matvec_bitsliced_rows_range<Is2Bit>(
                scales_f16, q_hi, q_lo, up_block_offset, n_blocks, scale_mult,
                x_q8, xp0_buf, xp1_buf, xp2_buf, xp3_buf, x_d, y_up, u0, u1);
        }
    });
}

template <bool Is2Bit>
void matmul_q4_0_bitsliced_impl(ThreadPool& pool,
                                 const uint16_t* scales_f16,
                                 const uint8_t* q_hi,
                                 const uint8_t* q_lo,
                                 size_t block_offset,
                                 const int8_t* x_q8,
                                 const float* x_d,
                                 size_t x_q8_stride,
                                 size_t x_d_stride,
                                 float* y,
                                 size_t M,
                                 size_t rows,
                                 size_t cols) {
    if (M == 0 || rows == 0) return;
    if (M == 1) {
        matvec_q4_0_bitsliced_impl<Is2Bit>(
            pool, scales_f16, q_hi, q_lo, block_offset, x_q8, x_d, y, rows, cols);
        return;
    }

    const size_t n_blocks = (cols + 31) / 32;
    const float scale_mult = Is2Bit ? 0.5f : 1.0f;

    pool.parallel_for(0, rows, [&](size_t r0, size_t r1, int) {
#if defined(__ARM_FEATURE_MATMUL_INT8)
        static constexpr size_t kTokTile = 8; // 4 SMMLA token pairs kept in accumulators
        const uint8x16_t idx0 = vld1q_u8(kBsIdx0);
        const uint8x16_t idx1 = vld1q_u8(kBsIdx1);
        const int8x16_t  shr  = vld1q_s8(kBsShr);
        const uint8x16_t m2   = vdupq_n_u8(0x03);
        const int8x16_t  bias = vdupq_n_s8(Is2Bit ? 13 : 8);

        size_t r = r0;
        for (; r + 2 <= r1; r += 2) {
            const size_t rb0 = block_offset + r * n_blocks;
            const size_t rb1 = block_offset + (r + 1) * n_blocks;

            for (size_t t0 = 0; t0 + 1 < M; t0 += kTokTile) {
                const size_t t_end = std::min(M & ~size_t(1), t0 + kTokTile);
                const size_t n_pairs = (t_end - t0) / 2;
                float32x4_t acc_f[4] = {
                    vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)
                };

                for (size_t b = 0; b < n_blocks; ++b) {
                    if (b + 2 < n_blocks) {
                        __builtin_prefetch(q_hi + (rb0 + b + 2) * 8);
                        __builtin_prefetch(q_hi + (rb1 + b + 2) * 8);
                        if constexpr (!Is2Bit) {
                            __builtin_prefetch(q_lo + (rb0 + b + 2) * 8);
                            __builtin_prefetch(q_lo + (rb1 + b + 2) * 8);
                        }
                    }
                    int8x16_t w0_a, w1_a, w0_b, w1_b;
                    decode_bitsliced_block<Is2Bit>(q_hi, q_lo, rb0 + b, idx0, idx1, shr, m2, bias, w0_a, w1_a);
                    decode_bitsliced_block<Is2Bit>(q_hi, q_lo, rb1 + b, idx0, idx1, shr, m2, bias, w0_b, w1_b);

                    const int8x16_t A0 = vcombine_s8(vget_low_s8(w0_a),  vget_low_s8(w0_b));
                    const int8x16_t A1 = vcombine_s8(vget_high_s8(w0_a), vget_high_s8(w0_b));
                    const int8x16_t A2 = vcombine_s8(vget_low_s8(w1_a),  vget_low_s8(w1_b));
                    const int8x16_t A3 = vcombine_s8(vget_high_s8(w1_a), vget_high_s8(w1_b));

                    const float dw0 = fp16_bits_to_f32(scales_f16[rb0 + b]) * scale_mult;
                    const float dw1 = fp16_bits_to_f32(scales_f16[rb1 + b]) * scale_mult;

                    for (size_t pi = 0; pi < n_pairs; ++pi) {
                        const size_t ta = t0 + pi * 2;
                        const size_t tb = ta + 1;
                        const int8x16_t xa0 = vld1q_s8(x_q8 + ta * x_q8_stride + b * 32);
                        const int8x16_t xa1 = vld1q_s8(x_q8 + ta * x_q8_stride + b * 32 + 16);
                        const int8x16_t xb0 = vld1q_s8(x_q8 + tb * x_q8_stride + b * 32);
                        const int8x16_t xb1 = vld1q_s8(x_q8 + tb * x_q8_stride + b * 32 + 16);

                        int32x4_t idot = vdupq_n_s32(0);
                        idot = vmmlaq_s32(idot, A0, vcombine_s8(vget_low_s8(xa0),  vget_low_s8(xb0)));
                        idot = vmmlaq_s32(idot, A1, vcombine_s8(vget_high_s8(xa0), vget_high_s8(xb0)));
                        idot = vmmlaq_s32(idot, A2, vcombine_s8(vget_low_s8(xa1),  vget_low_s8(xb1)));
                        idot = vmmlaq_s32(idot, A3, vcombine_s8(vget_high_s8(xa1), vget_high_s8(xb1)));

                        const float da = x_d[ta * x_d_stride + b];
                        const float db = x_d[tb * x_d_stride + b];
                        const float32x4_t vscale = {dw0 * da, dw0 * db, dw1 * da, dw1 * db};
                        acc_f[pi] = vfmaq_f32(acc_f[pi], vcvtq_f32_s32(idot), vscale);
                    }
                }

                for (size_t pi = 0; pi < n_pairs; ++pi) {
                    const size_t ta = t0 + pi * 2;
                    const size_t tb = ta + 1;
                    float res[4];
                    vst1q_f32(res, acc_f[pi]);
                    y[ta * rows + r]     = res[0];
                    y[tb * rows + r]     = res[1];
                    y[ta * rows + r + 1] = res[2];
                    y[tb * rows + r + 1] = res[3];
                }
            }

            if (M & 1u) {
                const size_t tl = M - 1;
                const int8_t* xq = x_q8 + tl * x_q8_stride;
                const float* xd = x_d + tl * x_d_stride;
                float s0 = 0.0f, s1 = 0.0f;
                for (size_t b = 0; b < n_blocks; ++b) {
                    int8x16_t w0, w1;
                    const int8x16_t x0 = vld1q_s8(xq + b * 32);
                    const int8x16_t x1 = vld1q_s8(xq + b * 32 + 16);
                    decode_bitsliced_block<Is2Bit>(q_hi, q_lo, rb0 + b, idx0, idx1, shr, m2, bias, w0, w1);
                    s0 += static_cast<float>(dot_i8x16x2(w0, w1, x0, x1)) *
                          (scale_mult * fp16_bits_to_f32(scales_f16[rb0 + b]) * xd[b]);
                    decode_bitsliced_block<Is2Bit>(q_hi, q_lo, rb1 + b, idx0, idx1, shr, m2, bias, w0, w1);
                    s1 += static_cast<float>(dot_i8x16x2(w0, w1, x0, x1)) *
                          (scale_mult * fp16_bits_to_f32(scales_f16[rb1 + b]) * xd[b]);
                }
                y[tl * rows + r]     = s0;
                y[tl * rows + r + 1] = s1;
            }
        }

        if (r < r1) {
            const size_t rb = block_offset + r * n_blocks;
            for (size_t t = 0; t < M; ++t) {
                const int8_t* xq = x_q8 + t * x_q8_stride;
                const float* xd = x_d + t * x_d_stride;
                float sum = 0.0f;
                for (size_t b = 0; b < n_blocks; ++b) {
                    int8x16_t w0, w1;
                    decode_bitsliced_block<Is2Bit>(q_hi, q_lo, rb + b, idx0, idx1, shr, m2, bias, w0, w1);
                    const int32_t dot = dot_i8x16x2(w0, w1, vld1q_s8(xq + b * 32), vld1q_s8(xq + b * 32 + 16));
                    sum += static_cast<float>(dot) * (scale_mult * fp16_bits_to_f32(scales_f16[rb + b]) * xd[b]);
                }
                y[t * rows + r] = sum;
            }
        }
#else
        for (size_t r = r0; r < r1; ++r) {
            const size_t rb = block_offset + r * n_blocks;
            for (size_t t = 0; t < M; ++t) {
                const int8_t* xq = x_q8 + t * x_q8_stride;
                const float* xd = x_d + t * x_d_stride;
                float sum = 0.0f;
                for (size_t b = 0; b < n_blocks; ++b) {
                    const size_t gb = rb + b;
                    const float dw = fp16_bits_to_f32(scales_f16[gb]);
                    const int32_t dot = dot_bitsliced_scalar<Is2Bit>(q_hi, q_lo, gb, xq + b * 32);
                    sum += static_cast<float>(dot) * (scale_mult * dw * xd[b]);
                }
                y[t * rows + r] = sum;
            }
        }
#endif
    });
}

} // namespace

void quantize_row_q8_0(const float* x, int8_t* q_out, float* d_out, size_t cols) {
    const size_t n_blocks = (cols + 31) / 32;
    for (size_t b = 0; b < n_blocks; ++b) {
        const size_t base = b * 32;
        const size_t rem = std::min<size_t>(32, cols - base);
#if defined(__ARM_NEON) || defined(__aarch64__)
        if (rem == 32) {
            const float32x4_t x0 = vld1q_f32(x + base + 0);
            const float32x4_t x1 = vld1q_f32(x + base + 4);
            const float32x4_t x2 = vld1q_f32(x + base + 8);
            const float32x4_t x3 = vld1q_f32(x + base + 12);
            const float32x4_t x4 = vld1q_f32(x + base + 16);
            const float32x4_t x5 = vld1q_f32(x + base + 20);
            const float32x4_t x6 = vld1q_f32(x + base + 24);
            const float32x4_t x7 = vld1q_f32(x + base + 28);
            const float32x4_t m0 = vmaxq_f32(vabsq_f32(x0), vabsq_f32(x1));
            const float32x4_t m1 = vmaxq_f32(vabsq_f32(x2), vabsq_f32(x3));
            const float32x4_t m2 = vmaxq_f32(vabsq_f32(x4), vabsq_f32(x5));
            const float32x4_t m3 = vmaxq_f32(vabsq_f32(x6), vabsq_f32(x7));
            const float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
            const float d = amax / 127.0f;
            d_out[b] = d;
            const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
            const float32x4_t vinv = vdupq_n_f32(inv_d);
            const int32x4_t vmin = vdupq_n_s32(-127);
            const int32x4_t vmax = vdupq_n_s32(127);
            auto q4 = [&](float32x4_t v) {
                return vmaxq_s32(vminq_s32(vcvtaq_s32_f32(vmulq_f32(v, vinv)), vmax), vmin);
            };
            const int16x8_t lo16 = vcombine_s16(vqmovn_s32(q4(x0)), vqmovn_s32(q4(x1)));
            const int16x8_t hi16 = vcombine_s16(vqmovn_s32(q4(x2)), vqmovn_s32(q4(x3)));
            vst1q_s8(q_out + base, vcombine_s8(vqmovn_s16(lo16), vqmovn_s16(hi16)));
            const int16x8_t lo16_2 = vcombine_s16(vqmovn_s32(q4(x4)), vqmovn_s32(q4(x5)));
            const int16x8_t hi16_2 = vcombine_s16(vqmovn_s32(q4(x6)), vqmovn_s32(q4(x7)));
            vst1q_s8(q_out + base + 16, vcombine_s8(vqmovn_s16(lo16_2), vqmovn_s16(hi16_2)));
            continue;
        }
#endif
        float amax = 0.0f;
        for (size_t i = 0; i < rem; ++i) {
            amax = std::max(amax, std::fabs(x[base + i]));
        }
        const float d = amax / 127.0f;
        d_out[b] = d;
        const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
        for (size_t i = 0; i < rem; ++i) {
            long q = std::lround(x[base + i] * inv_d);
            q = std::clamp(q, -127L, 127L);
            q_out[base + i] = static_cast<int8_t>(q);
        }
        for (size_t i = rem; i < 32; ++i) {
            q_out[base + i] = 0;
        }
    }
}

void quantize_f32_to_q4_0(const float* src, uint8_t* dst, size_t rows, size_t cols) {
    const size_t n_blocks = (cols + 31) / 32;
    const size_t row_bytes = n_blocks * 18;
    for (size_t r = 0; r < rows; ++r) {
        const float* x = src + r * cols;
        uint8_t* wr = dst + r * row_bytes;
        for (size_t b = 0; b < n_blocks; ++b) {
            const size_t base = b * 32;
            const size_t rem = std::min<size_t>(32, cols - base);
            float amax = 0.0f;
            for (size_t i = 0; i < rem; ++i) {
                amax = std::max(amax, std::fabs(x[base + i]));
            }
            const float d = amax / 7.0f;
            const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
            const uint16_t d_f16 = f32_to_fp16_bits(d);
            uint8_t* blk = wr + b * 18;
            std::memcpy(blk, &d_f16, sizeof(d_f16));
            for (size_t i = 0; i < 16; ++i) {
                const float v0 = (2 * i < rem) ? x[base + 2 * i] : 0.0f;
                const float v1 = (2 * i + 1 < rem) ? x[base + 2 * i + 1] : 0.0f;
                const long q0 = std::clamp(std::lround(v0 * inv_d) + 8L, 0L, 15L);
                const long q1 = std::clamp(std::lround(v1 * inv_d) + 8L, 0L, 15L);
                blk[2 + i] = static_cast<uint8_t>((q0 & 0x0FL) | ((q1 & 0x0FL) << 4));
            }
        }
    }
}

namespace {

inline void matvec_f32_rows(const float* w, const float* x, float* y,
                            size_t r0, size_t r1, size_t cols) noexcept {
    size_t r = r0;
#if defined(__ARM_NEON) || defined(__aarch64__)
    for (; r + 4 <= r1; r += 4) {
        const float* wr0 = w + (r + 0) * cols;
        const float* wr1 = w + (r + 1) * cols;
        const float* wr2 = w + (r + 2) * cols;
        const float* wr3 = w + (r + 3) * cols;
        float32x4_t a0 = vdupq_n_f32(0.0f), b0 = vdupq_n_f32(0.0f);
        float32x4_t a1 = vdupq_n_f32(0.0f), b1 = vdupq_n_f32(0.0f);
        float32x4_t a2 = vdupq_n_f32(0.0f), b2 = vdupq_n_f32(0.0f);
        float32x4_t a3 = vdupq_n_f32(0.0f), b3 = vdupq_n_f32(0.0f);
        size_t c = 0;
        for (; c + 16 <= cols; c += 16) {
            if (c + 64 < cols) {
                __builtin_prefetch(wr0 + c + 64);
                __builtin_prefetch(wr1 + c + 64);
                __builtin_prefetch(wr2 + c + 64);
                __builtin_prefetch(wr3 + c + 64);
            }
            const float32x4_t x0 = vld1q_f32(x + c + 0);
            const float32x4_t x1 = vld1q_f32(x + c + 4);
            a0 = vfmaq_f32(a0, vld1q_f32(wr0 + c + 0), x0);
            b0 = vfmaq_f32(b0, vld1q_f32(wr0 + c + 4), x1);
            a1 = vfmaq_f32(a1, vld1q_f32(wr1 + c + 0), x0);
            b1 = vfmaq_f32(b1, vld1q_f32(wr1 + c + 4), x1);
            a2 = vfmaq_f32(a2, vld1q_f32(wr2 + c + 0), x0);
            b2 = vfmaq_f32(b2, vld1q_f32(wr2 + c + 4), x1);
            a3 = vfmaq_f32(a3, vld1q_f32(wr3 + c + 0), x0);
            b3 = vfmaq_f32(b3, vld1q_f32(wr3 + c + 4), x1);

            const float32x4_t x2 = vld1q_f32(x + c + 8);
            const float32x4_t x3 = vld1q_f32(x + c + 12);
            a0 = vfmaq_f32(a0, vld1q_f32(wr0 + c + 8),  x2);
            b0 = vfmaq_f32(b0, vld1q_f32(wr0 + c + 12), x3);
            a1 = vfmaq_f32(a1, vld1q_f32(wr1 + c + 8),  x2);
            b1 = vfmaq_f32(b1, vld1q_f32(wr1 + c + 12), x3);
            a2 = vfmaq_f32(a2, vld1q_f32(wr2 + c + 8),  x2);
            b2 = vfmaq_f32(b2, vld1q_f32(wr2 + c + 12), x3);
            a3 = vfmaq_f32(a3, vld1q_f32(wr3 + c + 8),  x2);
            b3 = vfmaq_f32(b3, vld1q_f32(wr3 + c + 12), x3);
        }
        for (; c + 8 <= cols; c += 8) {
            const float32x4_t x0 = vld1q_f32(x + c);
            const float32x4_t x1 = vld1q_f32(x + c + 4);
            a0 = vfmaq_f32(a0, vld1q_f32(wr0 + c), x0);
            b0 = vfmaq_f32(b0, vld1q_f32(wr0 + c + 4), x1);
            a1 = vfmaq_f32(a1, vld1q_f32(wr1 + c), x0);
            b1 = vfmaq_f32(b1, vld1q_f32(wr1 + c + 4), x1);
            a2 = vfmaq_f32(a2, vld1q_f32(wr2 + c), x0);
            b2 = vfmaq_f32(b2, vld1q_f32(wr2 + c + 4), x1);
            a3 = vfmaq_f32(a3, vld1q_f32(wr3 + c), x0);
            b3 = vfmaq_f32(b3, vld1q_f32(wr3 + c + 4), x1);
        }
        float s0 = vaddvq_f32(vaddq_f32(a0, b0));
        float s1 = vaddvq_f32(vaddq_f32(a1, b1));
        float s2 = vaddvq_f32(vaddq_f32(a2, b2));
        float s3 = vaddvq_f32(vaddq_f32(a3, b3));
        for (; c < cols; ++c) {
            const float xv = x[c];
            s0 += wr0[c] * xv;
            s1 += wr1[c] * xv;
            s2 += wr2[c] * xv;
            s3 += wr3[c] * xv;
        }
        y[r + 0] = s0;
        y[r + 1] = s1;
        y[r + 2] = s2;
        y[r + 3] = s3;
    }
#endif
    for (; r < r1; ++r) {
        const float* wr = w + r * cols;
#if defined(__ARM_NEON) || defined(__aarch64__)
        float32x4_t acc0 = vdupq_n_f32(0.0f);
        float32x4_t acc1 = vdupq_n_f32(0.0f);
        size_t c = 0;
        for (; c + 8 <= cols; c += 8) {
            acc0 = vfmaq_f32(acc0, vld1q_f32(wr + c), vld1q_f32(x + c));
            acc1 = vfmaq_f32(acc1, vld1q_f32(wr + c + 4), vld1q_f32(x + c + 4));
        }
        float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
#else
        float sum = 0.0f;
        size_t c = 0;
#endif
        for (; c < cols; ++c) {
            sum += wr[c] * x[c];
        }
        y[r] = sum;
    }
}

inline void matvec_q8_0_rows(const uint8_t* w, const int8_t* x_q8, const float* x_d,
                             float* y, size_t r0, size_t r1, size_t cols) noexcept {
    const size_t n_blocks = (cols + 31) / 32;
    const size_t row_bytes = n_blocks * 34;
    size_t r = r0;
#if defined(__ARM_FEATURE_DOTPROD)
    for (; r + 4 <= r1; r += 4) {
        const uint8_t* wr0 = w + (r + 0) * row_bytes;
        const uint8_t* wr1 = w + (r + 1) * row_bytes;
        const uint8_t* wr2 = w + (r + 2) * row_bytes;
        const uint8_t* wr3 = w + (r + 3) * row_bytes;
        float32x4_t vsum = vdupq_n_f32(0.0f);
        for (size_t b = 0; b < n_blocks; ++b) {
            if (b + 4 < n_blocks) {
                __builtin_prefetch(wr0 + (b + 4) * 34);
                __builtin_prefetch(wr1 + (b + 4) * 34);
                __builtin_prefetch(wr2 + (b + 4) * 34);
                __builtin_prefetch(wr3 + (b + 4) * 34);
            }
            const int8x16_t qx0 = vld1q_s8(x_q8 + b * 32);
            const int8x16_t qx1 = vld1q_s8(x_q8 + b * 32 + 16);
            const uint8_t* p0 = wr0 + b * 34;
            const uint8_t* p1 = wr1 + b * 34;
            const uint8_t* p2 = wr2 + b * 34;
            const uint8_t* p3 = wr3 + b * 34;

            const int32x4_t a0 = vdotq_s32(
                vdotq_s32(vdupq_n_s32(0), vld1q_s8(reinterpret_cast<const int8_t*>(p0 + 2)), qx0),
                vld1q_s8(reinterpret_cast<const int8_t*>(p0 + 18)), qx1);
            const int32x4_t a1 = vdotq_s32(
                vdotq_s32(vdupq_n_s32(0), vld1q_s8(reinterpret_cast<const int8_t*>(p1 + 2)), qx0),
                vld1q_s8(reinterpret_cast<const int8_t*>(p1 + 18)), qx1);
            const int32x4_t a2 = vdotq_s32(
                vdotq_s32(vdupq_n_s32(0), vld1q_s8(reinterpret_cast<const int8_t*>(p2 + 2)), qx0),
                vld1q_s8(reinterpret_cast<const int8_t*>(p2 + 18)), qx1);
            const int32x4_t a3 = vdotq_s32(
                vdotq_s32(vdupq_n_s32(0), vld1q_s8(reinterpret_cast<const int8_t*>(p3 + 2)), qx0),
                vld1q_s8(reinterpret_cast<const int8_t*>(p3 + 18)), qx1);
            const int32x4_t dots = vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3));
            const float32x4_t dw = load_fp16x4_u(
                reinterpret_cast<const uint16_t*>(p0),
                reinterpret_cast<const uint16_t*>(p1),
                reinterpret_cast<const uint16_t*>(p2),
                reinterpret_cast<const uint16_t*>(p3));
            vsum = vfmaq_f32(vsum, vcvtq_f32_s32(dots), vmulq_n_f32(dw, x_d[b]));
        }
        vst1q_f32(y + r, vsum);
    }
#endif
    for (; r < r1; ++r) {
        const uint8_t* wr = w + r * row_bytes;
        float sum = 0.0f;
        for (size_t b = 0; b < n_blocks; ++b) {
            const uint8_t* blk = wr + b * 34;
            const float d_w = fp16_bits_to_f32(load_u16(blk));
            const int8_t* qw = reinterpret_cast<const int8_t*>(blk + 2);
            const int8_t* qx = x_q8 + b * 32;
            int32_t dot = 0;
#if defined(__ARM_FEATURE_DOTPROD)
            dot = dot_i8x32(qw, qx);
#else
            for (int i = 0; i < 32; ++i) dot += int32_t(qw[i]) * int32_t(qx[i]);
#endif
            sum += static_cast<float>(dot) * d_w * x_d[b];
        }
        y[r] = sum;
    }
}

inline void matvec_q4_0_rows(const uint8_t* w, const int8_t* x_q8, const float* x_d,
                             float* y, size_t r0, size_t r1, size_t cols) noexcept {
    const size_t n_blocks = (cols + 31) / 32;
    const size_t row_bytes = n_blocks * 18;
#if defined(__ARM_FEATURE_DOTPROD)
    const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
    const int8x16_t bias = vdupq_n_s8(8);

    size_t r = r0;
    for (; r + 4 <= r1; r += 4) {
        const uint8_t* wr0 = w + (r + 0) * row_bytes;
        const uint8_t* wr1 = w + (r + 1) * row_bytes;
        const uint8_t* wr2 = w + (r + 2) * row_bytes;
        const uint8_t* wr3 = w + (r + 3) * row_bytes;
        float32x4_t vsum = vdupq_n_f32(0.0f);
        for (size_t b = 0; b < n_blocks; ++b) {
            if (b + 4 < n_blocks) {
                __builtin_prefetch(wr0 + (b + 4) * 18);
                __builtin_prefetch(wr1 + (b + 4) * 18);
                __builtin_prefetch(wr2 + (b + 4) * 18);
                __builtin_prefetch(wr3 + (b + 4) * 18);
            }
            const int8x16x2_t x_deint = vld2q_s8(x_q8 + b * 32);
            const uint8_t* p0 = wr0 + b * 18;
            const uint8_t* p1 = wr1 + b * 18;
            const uint8_t* p2 = wr2 + b * 18;
            const uint8_t* p3 = wr3 + b * 18;

            auto q4_acc = [&](const uint8_t* p) -> int32x4_t {
                const uint8x16_t pk = vld1q_u8(p + 2);
                const int8x16_t we = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(pk, mask_lo)), bias);
                const int8x16_t wo = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(pk, 4)), bias);
                return vdotq_s32(vdotq_s32(vdupq_n_s32(0), we, x_deint.val[0]), wo, x_deint.val[1]);
            };
            const int32x4_t dots = vpaddq_s32(
                vpaddq_s32(q4_acc(p0), q4_acc(p1)),
                vpaddq_s32(q4_acc(p2), q4_acc(p3)));
            const float32x4_t dw = load_fp16x4_u(
                reinterpret_cast<const uint16_t*>(p0),
                reinterpret_cast<const uint16_t*>(p1),
                reinterpret_cast<const uint16_t*>(p2),
                reinterpret_cast<const uint16_t*>(p3));
            vsum = vfmaq_f32(vsum, vcvtq_f32_s32(dots), vmulq_n_f32(dw, x_d[b]));
        }
        vst1q_f32(y + r, vsum);
    }
    for (; r < r1; ++r) {
        const uint8_t* wr = w + r * row_bytes;
        float sum = 0.0f;
        for (size_t b = 0; b < n_blocks; ++b) {
            const uint8_t* blk = wr + b * 18;
            const uint8x16_t packed = vld1q_u8(blk + 2);
            const int8x16_t w_even = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(packed, mask_lo)), bias);
            const int8x16_t w_odd  = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), bias);
            const int8x16x2_t x_deint = vld2q_s8(x_q8 + b * 32);
            const int32_t dot = dot_i8x16x2(w_even, w_odd, x_deint.val[0], x_deint.val[1]);
            sum += static_cast<float>(dot) * fp16_bits_to_f32(load_u16(blk)) * x_d[b];
        }
        y[r] = sum;
    }
#else
    for (size_t r = r0; r < r1; ++r) {
        const uint8_t* wr = w + r * row_bytes;
        float sum = 0.0f;
        for (size_t b = 0; b < n_blocks; ++b) {
            const uint8_t* blk = wr + b * 18;
            const float d_w = fp16_bits_to_f32(load_u16(blk));
            int32_t dot = 0;
            for (int i = 0; i < 16; ++i) {
                const uint8_t byte = blk[2 + i];
                const int32_t w0 = static_cast<int32_t>(byte & 0x0F) - 8;
                const int32_t w1 = static_cast<int32_t>(byte >> 4) - 8;
                dot += w0 * x_q8[b * 32 + 2 * i] + w1 * x_q8[b * 32 + 2 * i + 1];
            }
            sum += static_cast<float>(dot) * d_w * x_d[b];
        }
        y[r] = sum;
    }
#endif
}

#if defined(__ARM_NEON) || defined(__aarch64__)
inline void unpack_q6_0_block(const uint8_t* p, int8x16_t& w0, int8x16_t& w1) noexcept {
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const uint8x8_t  m30 = vdup_n_u8(0x30);
    const int8x16_t  v32 = vdupq_n_s8(32);
    const uint8x16_t ql  = vld1q_u8(p + 2);
    const uint8x8_t  h   = vld1_u8(p + 18);
    const uint8x16_t hi0 = vcombine_u8(vand_u8(vshl_n_u8(h, 4), m30), vand_u8(vshl_n_u8(h, 2), m30));
    const uint8x16_t hi1 = vcombine_u8(vand_u8(h, m30), vand_u8(vshr_n_u8(h, 2), m30));
    w0 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql, m0f), hi0)), v32);
    w1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql, 4), hi1)), v32);
}
#endif

[[maybe_unused]] inline int32_t dot_q6_0_scalar_block(const uint8_t* blk, const int8_t* qx) noexcept {
    const uint8_t* ql = blk + 2;
    const uint8_t* qh = blk + 18;
    int32_t dot = 0;
    for (int i = 0; i < 16; ++i) {
        const int j = i & 7;
        const int s0 = (i < 8) ? 0 : 2;
        const int s1 = (i < 8) ? 4 : 6;
        const int32_t w0 = static_cast<int32_t>((ql[i] & 0x0F) | (((qh[j] >> s0) & 3) << 4)) - 32;
        const int32_t w1 = static_cast<int32_t>((ql[i] >> 4)   | (((qh[j] >> s1) & 3) << 4)) - 32;
        dot += w0 * static_cast<int32_t>(qx[i]) + w1 * static_cast<int32_t>(qx[i + 16]);
    }
    return dot;
}

inline void matvec_q6_0_rows(const uint8_t* w, const int8_t* x_q8, const float* x_d,
                             float* y, size_t r0, size_t r1, size_t cols) noexcept {
    const size_t n_blocks = (cols + 31) / 32;
    const size_t row_bytes = n_blocks * 26;
    size_t r = r0;
#if defined(__ARM_FEATURE_DOTPROD)
    for (; r + 4 <= r1; r += 4) {
        const uint8_t* wr0 = w + (r + 0) * row_bytes;
        const uint8_t* wr1 = w + (r + 1) * row_bytes;
        const uint8_t* wr2 = w + (r + 2) * row_bytes;
        const uint8_t* wr3 = w + (r + 3) * row_bytes;
        float32x4_t vsum = vdupq_n_f32(0.0f);
        for (size_t b = 0; b < n_blocks; ++b) {
            if (b + 4 < n_blocks) {
                __builtin_prefetch(wr0 + (b + 4) * 26);
                __builtin_prefetch(wr1 + (b + 4) * 26);
                __builtin_prefetch(wr2 + (b + 4) * 26);
                __builtin_prefetch(wr3 + (b + 4) * 26);
            }
            const int8x16_t qx0 = vld1q_s8(x_q8 + b * 32);
            const int8x16_t qx1 = vld1q_s8(x_q8 + b * 32 + 16);
            const uint8_t* p0 = wr0 + b * 26;
            const uint8_t* p1 = wr1 + b * 26;
            const uint8_t* p2 = wr2 + b * 26;
            const uint8_t* p3 = wr3 + b * 26;

            auto q6_acc = [&](const uint8_t* p) -> int32x4_t {
                int8x16_t w0, w1;
                unpack_q6_0_block(p, w0, w1);
                return vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, qx0), w1, qx1);
            };
            const int32x4_t dots = vpaddq_s32(
                vpaddq_s32(q6_acc(p0), q6_acc(p1)),
                vpaddq_s32(q6_acc(p2), q6_acc(p3)));
            const float32x4_t dw = load_fp16x4_u(
                reinterpret_cast<const uint16_t*>(p0),
                reinterpret_cast<const uint16_t*>(p1),
                reinterpret_cast<const uint16_t*>(p2),
                reinterpret_cast<const uint16_t*>(p3));
            vsum = vfmaq_f32(vsum, vcvtq_f32_s32(dots), vmulq_n_f32(dw, x_d[b]));
        }
        vst1q_f32(y + r, vsum);
    }
    for (; r < r1; ++r) {
        const uint8_t* wr = w + r * row_bytes;
        float sum = 0.0f;
        for (size_t b = 0; b < n_blocks; ++b) {
            const uint8_t* blk = wr + b * 26;
            int8x16_t w0, w1;
            unpack_q6_0_block(blk, w0, w1);
            const int32_t dot = dot_i8x16x2(w0, w1, vld1q_s8(x_q8 + b * 32), vld1q_s8(x_q8 + b * 32 + 16));
            sum += static_cast<float>(dot) * fp16_bits_to_f32(load_u16(blk)) * x_d[b];
        }
        y[r] = sum;
    }
#else
    for (; r < r1; ++r) {
        const uint8_t* wr = w + r * row_bytes;
        float sum = 0.0f;
        for (size_t b = 0; b < n_blocks; ++b) {
            const uint8_t* blk = wr + b * 26;
            const int32_t dot = dot_q6_0_scalar_block(blk, x_q8 + b * 32);
            sum += static_cast<float>(dot) * fp16_bits_to_f32(load_u16(blk)) * x_d[b];
        }
        y[r] = sum;
    }
#endif
}

} // namespace

void matvec_f32(ThreadPool& pool, const float* w, const float* x,
                float* y, size_t rows, size_t cols) {
    dispatch_rows(pool, rows, cols, [&](size_t r0, size_t r1, int) {
        matvec_f32_rows(w, x, y, r0, r1, cols);
    });
}

void matvec_q8_0(ThreadPool& pool, const uint8_t* w,
                 const int8_t* x_q8, const float* x_d,
                 float* y, size_t rows, size_t cols) {
    dispatch_rows(pool, rows, cols, [&](size_t r0, size_t r1, int) {
        matvec_q8_0_rows(w, x_q8, x_d, y, r0, r1, cols);
    });
}

void matvec_q4_0(ThreadPool& pool, const uint8_t* w,
                 const int8_t* x_q8, const float* x_d,
                 float* y, size_t rows, size_t cols) {
    dispatch_rows(pool, rows, cols, [&](size_t r0, size_t r1, int) {
        matvec_q4_0_rows(w, x_q8, x_d, y, r0, r1, cols);
    });
}

void matvec_q6_0(ThreadPool& pool, const uint8_t* w,
                 const int8_t* x_q8, const float* x_d,
                 float* y, size_t rows, size_t cols) {
    dispatch_rows(pool, rows, cols, [&](size_t r0, size_t r1, int) {
        matvec_q6_0_rows(w, x_q8, x_d, y, r0, r1, cols);
    });
}

void matvec_q4_0_bitsliced_full(ThreadPool& pool,
                                const uint16_t* scales_f16,
                                const uint8_t* q_hi,
                                const uint8_t* q_lo,
                                size_t block_offset,
                                const int8_t* x_q8,
                                const float* x_d,
                                float* y,
                                size_t rows,
                                size_t cols) {
    matvec_q4_0_bitsliced_impl<false>(
        pool, scales_f16, q_hi, q_lo, block_offset, x_q8, x_d, y, rows, cols);
}

void matvec_q4_0_bitsliced_2bit(ThreadPool& pool,
                                const uint16_t* scales_f16,
                                const uint8_t* q_hi,
                                size_t block_offset,
                                const int8_t* x_q8,
                                const float* x_d,
                                float* y,
                                size_t rows,
                                size_t cols) {
    matvec_q4_0_bitsliced_impl<true>(
        pool, scales_f16, q_hi, nullptr, block_offset, x_q8, x_d, y, rows, cols);
}

void matvec_q4_0_bitsliced_gate_up_full(ThreadPool& pool,
                                        const uint16_t* scales_f16,
                                        const uint8_t* q_hi,
                                        const uint8_t* q_lo,
                                        size_t gate_block_offset,
                                        size_t up_block_offset,
                                        const int8_t* x_q8,
                                        const float* x_d,
                                        float* y_gate,
                                        float* y_up,
                                        size_t d_ff,
                                        size_t cols) {
    matvec_q4_0_bitsliced_gate_up_impl<false>(
        pool, scales_f16, q_hi, q_lo, gate_block_offset, up_block_offset,
        x_q8, x_d, y_gate, y_up, d_ff, cols);
}

void matvec_q4_0_bitsliced_gate_up_2bit(ThreadPool& pool,
                                        const uint16_t* scales_f16,
                                        const uint8_t* q_hi,
                                        size_t gate_block_offset,
                                        size_t up_block_offset,
                                        const int8_t* x_q8,
                                        const float* x_d,
                                        float* y_gate,
                                        float* y_up,
                                        size_t d_ff,
                                        size_t cols) {
    matvec_q4_0_bitsliced_gate_up_impl<true>(
        pool, scales_f16, q_hi, nullptr, gate_block_offset, up_block_offset,
        x_q8, x_d, y_gate, y_up, d_ff, cols);
}

void prepare_bitsliced_x_planes(const int8_t* x_q8, size_t cols, BsXPlanes& out) {
    const size_t n_blocks = (cols + 31) / 32;
    out.n_blocks = n_blocks;
#if defined(__ARM_FEATURE_DOTPROD)
    const size_t plane_bytes = n_blocks * 8;
    if (out.storage.size() < 4 * plane_bytes) {
        out.storage.resize(4 * plane_bytes);
    }
    int8_t* base = out.storage.data();
    int8_t* wp0 = base + 0 * plane_bytes;
    int8_t* wp1 = base + 1 * plane_bytes;
    int8_t* wp2 = base + 2 * plane_bytes;
    int8_t* wp3 = base + 3 * plane_bytes;
    for (size_t b = 0; b < n_blocks; ++b) {
        const int8x8x4_t d = vld4_s8(x_q8 + b * 32);
        vst1_s8(wp0 + b * 8, d.val[0]);
        vst1_s8(wp1 + b * 8, d.val[1]);
        vst1_s8(wp2 + b * 8, d.val[2]);
        vst1_s8(wp3 + b * 8, d.val[3]);
    }
    out.p0 = wp0;
    out.p1 = wp1;
    out.p2 = wp2;
    out.p3 = wp3;
#else
    (void)x_q8;
    out.p0 = out.p1 = out.p2 = out.p3 = nullptr;
#endif
}

template <bool Is2Bit>
static void matvec_bitsliced_gate_up_prepacked_impl(ThreadPool& pool,
                                                    const uint16_t* scales_f16,
                                                    const uint8_t* q_hi,
                                                    const uint8_t* q_lo,
                                                    size_t gate_block_offset,
                                                    size_t up_block_offset,
                                                    const int8_t* x_q8,
                                                    const BsXPlanes& xp,
                                                    const float* x_d,
                                                    float* y_gate,
                                                    float* y_up,
                                                    size_t d_ff,
                                                    size_t cols) {
    const size_t n_blocks = xp.n_blocks;
    const float scale_mult = Is2Bit ? 0.5f : 1.0f;
    dispatch_rows(pool, 2 * d_ff, cols, [&](size_t idx0, size_t idx1, int) {
        if (idx0 < d_ff) {
            const size_t g1 = std::min(idx1, d_ff);
            matvec_bitsliced_rows_range<Is2Bit>(
                scales_f16, q_hi, q_lo, gate_block_offset, n_blocks, scale_mult,
                x_q8, xp.p0, xp.p1, xp.p2, xp.p3, x_d, y_gate, idx0, g1);
        }
        if (idx1 > d_ff) {
            const size_t u0 = (idx0 > d_ff) ? (idx0 - d_ff) : 0;
            const size_t u1 = idx1 - d_ff;
            matvec_bitsliced_rows_range<Is2Bit>(
                scales_f16, q_hi, q_lo, up_block_offset, n_blocks, scale_mult,
                x_q8, xp.p0, xp.p1, xp.p2, xp.p3, x_d, y_up, u0, u1);
        }
    });
}

void matvec_q4_0_bitsliced_gate_up_prepacked(ThreadPool& pool,
                                             bool is_2bit,
                                             const uint16_t* scales_f16,
                                             const uint8_t* q_hi,
                                             const uint8_t* q_lo,
                                             size_t gate_block_offset,
                                             size_t up_block_offset,
                                             const int8_t* x_q8,
                                             const BsXPlanes& xp,
                                             const float* x_d,
                                             float* y_gate,
                                             float* y_up,
                                             size_t d_ff,
                                             size_t cols) {
    if (is_2bit) {
        matvec_bitsliced_gate_up_prepacked_impl<true>(
            pool, scales_f16, q_hi, nullptr, gate_block_offset, up_block_offset,
            x_q8, xp, x_d, y_gate, y_up, d_ff, cols);
    } else {
        matvec_bitsliced_gate_up_prepacked_impl<false>(
            pool, scales_f16, q_hi, q_lo, gate_block_offset, up_block_offset,
            x_q8, xp, x_d, y_gate, y_up, d_ff, cols);
    }
}

void matmul_q4_0_bitsliced_full(ThreadPool& pool,
                                const uint16_t* scales_f16,
                                const uint8_t* q_hi,
                                const uint8_t* q_lo,
                                size_t block_offset,
                                const int8_t* x_q8,
                                const float* x_d,
                                size_t x_q8_stride,
                                size_t x_d_stride,
                                float* y,
                                size_t M,
                                size_t rows,
                                size_t cols) {
    matmul_q4_0_bitsliced_impl<false>(
        pool, scales_f16, q_hi, q_lo, block_offset, x_q8, x_d, x_q8_stride, x_d_stride, y, M, rows, cols);
}

void matmul_q4_0_bitsliced_2bit(ThreadPool& pool,
                                const uint16_t* scales_f16,
                                const uint8_t* q_hi,
                                size_t block_offset,
                                const int8_t* x_q8,
                                const float* x_d,
                                size_t x_q8_stride,
                                size_t x_d_stride,
                                float* y,
                                size_t M,
                                size_t rows,
                                size_t cols) {
    matmul_q4_0_bitsliced_impl<true>(
        pool, scales_f16, q_hi, nullptr, block_offset, x_q8, x_d, x_q8_stride, x_d_stride, y, M, rows, cols);
}

void matvec(ThreadPool& pool, DType dtype, const void* w,
            const float* x, const int8_t* x_q8, const float* x_d,
            float* y, size_t rows, size_t cols) {
    switch (dtype) {
        case DType::F32:
            matvec_f32(pool, static_cast<const float*>(w), x, y, rows, cols);
            break;
        case DType::Q8_0:
            matvec_q8_0(pool, static_cast<const uint8_t*>(w), x_q8, x_d, y, rows, cols);
            break;
        case DType::Q4_0:
            matvec_q4_0(pool, static_cast<const uint8_t*>(w), x_q8, x_d, y, rows, cols);
            break;
        case DType::Q6_0:
            matvec_q6_0(pool, static_cast<const uint8_t*>(w), x_q8, x_d, y, rows, cols);
            break;
        default:
            std::fill(y, y + rows, 0.0f);
            break;
    }
}

void matvec_multi(ThreadPool& pool, const MatvecTask* tasks, size_t n_tasks,
                  const float* x, const int8_t* x_q8, const float* x_d, size_t cols) {
    size_t total_rows = 0;
    for (size_t i = 0; i < n_tasks; ++i) {
        total_rows += tasks[i].rows;
    }
    if (total_rows == 0 || cols == 0) return;

    dispatch_rows(pool, total_rows, cols, [&](size_t idx0, size_t idx1, int) {
        size_t off = 0;
        for (size_t i = 0; i < n_tasks; ++i) {
            const MatvecTask& t = tasks[i];
            const size_t next_off = off + t.rows;
            const size_t lo = std::max(idx0, off);
            const size_t hi = std::min(idx1, next_off);
            if (lo < hi) {
                const size_t r0 = lo - off;
                const size_t r1 = hi - off;
                switch (t.dtype) {
                    case DType::F32:
                        matvec_f32_rows(static_cast<const float*>(t.w), x, t.y, r0, r1, cols);
                        break;
                    case DType::Q8_0:
                        matvec_q8_0_rows(static_cast<const uint8_t*>(t.w), x_q8, x_d, t.y, r0, r1, cols);
                        break;
                    case DType::Q4_0:
                        matvec_q4_0_rows(static_cast<const uint8_t*>(t.w), x_q8, x_d, t.y, r0, r1, cols);
                        break;
                    case DType::Q6_0:
                        matvec_q6_0_rows(static_cast<const uint8_t*>(t.w), x_q8, x_d, t.y, r0, r1, cols);
                        break;
                    default:
                        std::fill(t.y + r0, t.y + r1, 0.0f);
                        break;
                }
            }
            off = next_off;
            if (off >= idx1) break;
        }
    });
}

void matmul_f32(ThreadPool& pool, const float* w,
                const float* x, size_t x_stride,
                float* y, size_t M, size_t rows, size_t cols) {
    if (M == 0 || rows == 0) return;
    if (M == 1) {
        matvec_f32(pool, w, x, y, rows, cols);
        return;
    }
    dispatch_rows(pool, rows, cols, [&](size_t r0, size_t r1, int) {
        for (size_t r = r0; r < r1; ++r) {
            const float* wr = w + r * cols;
            size_t t = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
            for (; t + 4 <= M; t += 4) {
                const float* x0 = x + (t + 0) * x_stride;
                const float* x1 = x + (t + 1) * x_stride;
                const float* x2 = x + (t + 2) * x_stride;
                const float* x3 = x + (t + 3) * x_stride;
                float32x4_t a0 = vdupq_n_f32(0.0f), b0 = vdupq_n_f32(0.0f);
                float32x4_t a1 = vdupq_n_f32(0.0f), b1 = vdupq_n_f32(0.0f);
                float32x4_t a2 = vdupq_n_f32(0.0f), b2 = vdupq_n_f32(0.0f);
                float32x4_t a3 = vdupq_n_f32(0.0f), b3 = vdupq_n_f32(0.0f);
                size_t c = 0;
                for (; c + 8 <= cols; c += 8) {
                    const float32x4_t w0 = vld1q_f32(wr + c);
                    const float32x4_t w1 = vld1q_f32(wr + c + 4);
                    a0 = vfmaq_f32(a0, w0, vld1q_f32(x0 + c));
                    b0 = vfmaq_f32(b0, w1, vld1q_f32(x0 + c + 4));
                    a1 = vfmaq_f32(a1, w0, vld1q_f32(x1 + c));
                    b1 = vfmaq_f32(b1, w1, vld1q_f32(x1 + c + 4));
                    a2 = vfmaq_f32(a2, w0, vld1q_f32(x2 + c));
                    b2 = vfmaq_f32(b2, w1, vld1q_f32(x2 + c + 4));
                    a3 = vfmaq_f32(a3, w0, vld1q_f32(x3 + c));
                    b3 = vfmaq_f32(b3, w1, vld1q_f32(x3 + c + 4));
                }
                a0 = vaddq_f32(a0, b0);
                a1 = vaddq_f32(a1, b1);
                a2 = vaddq_f32(a2, b2);
                a3 = vaddq_f32(a3, b3);
                for (; c + 4 <= cols; c += 4) {
                    const float32x4_t wv = vld1q_f32(wr + c);
                    a0 = vfmaq_f32(a0, wv, vld1q_f32(x0 + c));
                    a1 = vfmaq_f32(a1, wv, vld1q_f32(x1 + c));
                    a2 = vfmaq_f32(a2, wv, vld1q_f32(x2 + c));
                    a3 = vfmaq_f32(a3, wv, vld1q_f32(x3 + c));
                }
                float s0 = vaddvq_f32(a0), s1 = vaddvq_f32(a1), s2 = vaddvq_f32(a2), s3 = vaddvq_f32(a3);
                for (; c < cols; ++c) {
                    const float wv = wr[c];
                    s0 += wv * x0[c];
                    s1 += wv * x1[c];
                    s2 += wv * x2[c];
                    s3 += wv * x3[c];
                }
                y[(t + 0) * rows + r] = s0;
                y[(t + 1) * rows + r] = s1;
                y[(t + 2) * rows + r] = s2;
                y[(t + 3) * rows + r] = s3;
            }
#endif
            for (; t < M; ++t) {
                const float* xt = x + t * x_stride;
#if defined(__ARM_NEON) || defined(__aarch64__)
                float32x4_t acc0 = vdupq_n_f32(0.0f);
                float32x4_t acc1 = vdupq_n_f32(0.0f);
                size_t c = 0;
                for (; c + 8 <= cols; c += 8) {
                    acc0 = vfmaq_f32(acc0, vld1q_f32(wr + c), vld1q_f32(xt + c));
                    acc1 = vfmaq_f32(acc1, vld1q_f32(wr + c + 4), vld1q_f32(xt + c + 4));
                }
                float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
#else
                float sum = 0.0f;
                size_t c = 0;
#endif
                for (; c < cols; ++c) sum += wr[c] * xt[c];
                y[t * rows + r] = sum;
            }
        }
    });
}

void matmul_q8_0(ThreadPool& pool, const uint8_t* w,
                 const int8_t* x_q8, const float* x_d,
                 size_t x_q8_stride, size_t x_d_stride,
                 float* y, size_t M, size_t rows, size_t cols) {
    if (M == 0 || rows == 0) return;
    if (M == 1) {
        matvec_q8_0(pool, w, x_q8, x_d, y, rows, cols);
        return;
    }
    const size_t n_blocks = (cols + 31) / 32;
    const size_t row_bytes = n_blocks * 34;

    dispatch_rows(pool, rows, cols, [&](size_t r0, size_t r1, int) {
#if defined(__ARM_FEATURE_MATMUL_INT8)
        static constexpr size_t kTokTile = 8;
        size_t r = r0;
        for (; r + 2 <= r1; r += 2) {
            const uint8_t* wr0 = w + (r + 0) * row_bytes;
            const uint8_t* wr1 = w + (r + 1) * row_bytes;

            for (size_t t0 = 0; t0 + 1 < M; t0 += kTokTile) {
                const size_t t_end = std::min(M & ~size_t(1), t0 + kTokTile);
                const size_t n_pairs = (t_end - t0) / 2;
                float32x4_t acc_f[4] = {
                    vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)
                };

                for (size_t b = 0; b < n_blocks; ++b) {
                    if (b + 4 < n_blocks) {
                        __builtin_prefetch(wr0 + (b + 4) * 34);
                        __builtin_prefetch(wr1 + (b + 4) * 34);
                    }
                    const uint8_t* p0 = wr0 + b * 34;
                    const uint8_t* p1 = wr1 + b * 34;
                    const int8x16_t wa0 = vld1q_s8(reinterpret_cast<const int8_t*>(p0 + 2));
                    const int8x16_t wa1 = vld1q_s8(reinterpret_cast<const int8_t*>(p0 + 18));
                    const int8x16_t wb0 = vld1q_s8(reinterpret_cast<const int8_t*>(p1 + 2));
                    const int8x16_t wb1 = vld1q_s8(reinterpret_cast<const int8_t*>(p1 + 18));
                    const int8x16_t A0 = vcombine_s8(vget_low_s8(wa0),  vget_low_s8(wb0));
                    const int8x16_t A1 = vcombine_s8(vget_high_s8(wa0), vget_high_s8(wb0));
                    const int8x16_t A2 = vcombine_s8(vget_low_s8(wa1),  vget_low_s8(wb1));
                    const int8x16_t A3 = vcombine_s8(vget_high_s8(wa1), vget_high_s8(wb1));
                    const float dw0 = fp16_bits_to_f32(load_u16(p0));
                    const float dw1 = fp16_bits_to_f32(load_u16(p1));
                    const float32x4_t dw_v = {dw0, dw0, dw1, dw1};

                    for (size_t pi = 0; pi < n_pairs; ++pi) {
                        const size_t ta = t0 + pi * 2;
                        const size_t tb = ta + 1;
                        const int8x16_t xa0 = vld1q_s8(x_q8 + ta * x_q8_stride + b * 32);
                        const int8x16_t xa1 = vld1q_s8(x_q8 + ta * x_q8_stride + b * 32 + 16);
                        const int8x16_t xb0 = vld1q_s8(x_q8 + tb * x_q8_stride + b * 32);
                        const int8x16_t xb1 = vld1q_s8(x_q8 + tb * x_q8_stride + b * 32 + 16);

                        int32x4_t idot = vdupq_n_s32(0);
                        idot = vmmlaq_s32(idot, A0, vcombine_s8(vget_low_s8(xa0),  vget_low_s8(xb0)));
                        idot = vmmlaq_s32(idot, A1, vcombine_s8(vget_high_s8(xa0), vget_high_s8(xb0)));
                        idot = vmmlaq_s32(idot, A2, vcombine_s8(vget_low_s8(xa1),  vget_low_s8(xb1)));
                        idot = vmmlaq_s32(idot, A3, vcombine_s8(vget_high_s8(xa1), vget_high_s8(xb1)));

                        const float da = x_d[ta * x_d_stride + b];
                        const float db = x_d[tb * x_d_stride + b];
                        const float32x4_t vd = {da, db, da, db};
                        acc_f[pi] = vfmaq_f32(acc_f[pi], vcvtq_f32_s32(idot), vmulq_f32(dw_v, vd));
                    }
                }

                for (size_t pi = 0; pi < n_pairs; ++pi) {
                    const size_t ta = t0 + pi * 2;
                    const size_t tb = ta + 1;
                    float res[4];
                    vst1q_f32(res, acc_f[pi]);
                    y[ta * rows + r]     = res[0];
                    y[tb * rows + r]     = res[1];
                    y[ta * rows + r + 1] = res[2];
                    y[tb * rows + r + 1] = res[3];
                }
            }

            if (M & 1u) {
                const size_t tl = M - 1;
                const int8_t* xq = x_q8 + tl * x_q8_stride;
                const float* xd = x_d + tl * x_d_stride;
                float s0 = 0.0f, s1 = 0.0f;
                for (size_t b = 0; b < n_blocks; ++b) {
                    const int8x16_t qx0 = vld1q_s8(xq + b * 32);
                    const int8x16_t qx1 = vld1q_s8(xq + b * 32 + 16);
                    const uint8_t* p0 = wr0 + b * 34;
                    const uint8_t* p1 = wr1 + b * 34;
                    s0 += static_cast<float>(dot_i8x16x2(
                        vld1q_s8(reinterpret_cast<const int8_t*>(p0 + 2)),
                        vld1q_s8(reinterpret_cast<const int8_t*>(p0 + 18)), qx0, qx1)) *
                        fp16_bits_to_f32(load_u16(p0)) * xd[b];
                    s1 += static_cast<float>(dot_i8x16x2(
                        vld1q_s8(reinterpret_cast<const int8_t*>(p1 + 2)),
                        vld1q_s8(reinterpret_cast<const int8_t*>(p1 + 18)), qx0, qx1)) *
                        fp16_bits_to_f32(load_u16(p1)) * xd[b];
                }
                y[tl * rows + r]     = s0;
                y[tl * rows + r + 1] = s1;
            }
        }
        if (r < r1) {
            const uint8_t* wr = w + r * row_bytes;
            for (size_t t = 0; t < M; ++t) {
                const int8_t* xq = x_q8 + t * x_q8_stride;
                const float* xd = x_d + t * x_d_stride;
                float sum = 0.0f;
                for (size_t b = 0; b < n_blocks; ++b) {
                    const uint8_t* blk = wr + b * 34;
                    const int8_t* qw = reinterpret_cast<const int8_t*>(blk + 2);
                    sum += static_cast<float>(dot_i8x32(qw, xq + b * 32)) *
                           fp16_bits_to_f32(load_u16(blk)) * xd[b];
                }
                y[t * rows + r] = sum;
            }
        }
#else
        for (size_t r = r0; r < r1; ++r) {
            const uint8_t* wr = w + r * row_bytes;
            for (size_t t = 0; t < M; ++t) {
                const int8_t* xq = x_q8 + t * x_q8_stride;
                const float* xd = x_d + t * x_d_stride;
                float sum = 0.0f;
                for (size_t b = 0; b < n_blocks; ++b) {
                    const uint8_t* blk = wr + b * 34;
                    const float dw = fp16_bits_to_f32(load_u16(blk));
                    const int8_t* qw = reinterpret_cast<const int8_t*>(blk + 2);
                    const int8_t* qx = xq + b * 32;
                    int32_t dot = 0;
                    for (int i = 0; i < 32; ++i) dot += int32_t(qw[i]) * int32_t(qx[i]);
                    sum += static_cast<float>(dot) * dw * xd[b];
                }
                y[t * rows + r] = sum;
            }
        }
#endif
    });
}

void matmul_q4_0(ThreadPool& pool, const uint8_t* w,
                 const int8_t* x_q8, const float* x_d,
                 size_t x_q8_stride, size_t x_d_stride,
                 float* y, size_t M, size_t rows, size_t cols) {
    if (M == 0 || rows == 0) return;
    if (M == 1) {
        matvec_q4_0(pool, w, x_q8, x_d, y, rows, cols);
        return;
    }
    const size_t n_blocks = (cols + 31) / 32;
    const size_t row_bytes = n_blocks * 18;

#if defined(__ARM_FEATURE_MATMUL_INT8)
    const size_t half_stride = n_blocks * 16;
    std::vector<int8_t> xe_all(M * half_stride);
    std::vector<int8_t> xo_all(M * half_stride);
    for (size_t t = 0; t < M; ++t) {
        const int8_t* src = x_q8 + t * x_q8_stride;
        int8_t* de = xe_all.data() + t * half_stride;
        int8_t* do_p = xo_all.data() + t * half_stride;
        for (size_t b = 0; b < n_blocks; ++b) {
            const int8x16x2_t d = vld2q_s8(src + b * 32);
            vst1q_s8(de + b * 16, d.val[0]);
            vst1q_s8(do_p + b * 16, d.val[1]);
        }
    }
#endif

    dispatch_rows(pool, rows, cols, [&](size_t r0, size_t r1, int) {
#if defined(__ARM_FEATURE_MATMUL_INT8)
        static constexpr size_t kTokTile = 8;
        const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
        const int8x16_t bias = vdupq_n_s8(8);

        size_t r = r0;
        for (; r + 2 <= r1; r += 2) {
            const uint8_t* wr0 = w + (r + 0) * row_bytes;
            const uint8_t* wr1 = w + (r + 1) * row_bytes;

            for (size_t t0 = 0; t0 + 1 < M; t0 += kTokTile) {
                const size_t t_end = std::min(M & ~size_t(1), t0 + kTokTile);
                const size_t n_pairs = (t_end - t0) / 2;
                float32x4_t acc_f[4] = {
                    vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)
                };

                for (size_t b = 0; b < n_blocks; ++b) {
                    if (b + 4 < n_blocks) {
                        __builtin_prefetch(wr0 + (b + 4) * 18);
                        __builtin_prefetch(wr1 + (b + 4) * 18);
                    }
                    const uint8_t* p0 = wr0 + b * 18;
                    const uint8_t* p1 = wr1 + b * 18;
                    const uint8x16_t pk0 = vld1q_u8(p0 + 2);
                    const uint8x16_t pk1 = vld1q_u8(p1 + 2);
                    const int8x16_t we0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(pk0, mask_lo)), bias);
                    const int8x16_t wo0 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(pk0, 4)), bias);
                    const int8x16_t we1 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(pk1, mask_lo)), bias);
                    const int8x16_t wo1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(pk1, 4)), bias);
                    const int8x16_t A0 = vcombine_s8(vget_low_s8(we0),  vget_low_s8(we1));
                    const int8x16_t A1 = vcombine_s8(vget_high_s8(we0), vget_high_s8(we1));
                    const int8x16_t A2 = vcombine_s8(vget_low_s8(wo0),  vget_low_s8(wo1));
                    const int8x16_t A3 = vcombine_s8(vget_high_s8(wo0), vget_high_s8(wo1));
                    const float dw0 = fp16_bits_to_f32(load_u16(p0));
                    const float dw1 = fp16_bits_to_f32(load_u16(p1));
                    const float32x4_t dw_v = {dw0, dw0, dw1, dw1};

                    for (size_t pi = 0; pi < n_pairs; ++pi) {
                        const size_t ta = t0 + pi * 2;
                        const size_t tb = ta + 1;
                        const int8x16_t xae = vld1q_s8(xe_all.data() + ta * half_stride + b * 16);
                        const int8x16_t xao = vld1q_s8(xo_all.data() + ta * half_stride + b * 16);
                        const int8x16_t xbe = vld1q_s8(xe_all.data() + tb * half_stride + b * 16);
                        const int8x16_t xbo = vld1q_s8(xo_all.data() + tb * half_stride + b * 16);

                        int32x4_t idot = vdupq_n_s32(0);
                        idot = vmmlaq_s32(idot, A0, vcombine_s8(vget_low_s8(xae),  vget_low_s8(xbe)));
                        idot = vmmlaq_s32(idot, A1, vcombine_s8(vget_high_s8(xae), vget_high_s8(xbe)));
                        idot = vmmlaq_s32(idot, A2, vcombine_s8(vget_low_s8(xao),  vget_low_s8(xbo)));
                        idot = vmmlaq_s32(idot, A3, vcombine_s8(vget_high_s8(xao), vget_high_s8(xbo)));

                        const float da = x_d[ta * x_d_stride + b];
                        const float db = x_d[tb * x_d_stride + b];
                        const float32x4_t vd = {da, db, da, db};
                        acc_f[pi] = vfmaq_f32(acc_f[pi], vcvtq_f32_s32(idot), vmulq_f32(dw_v, vd));
                    }
                }

                for (size_t pi = 0; pi < n_pairs; ++pi) {
                    const size_t ta = t0 + pi * 2;
                    const size_t tb = ta + 1;
                    float res[4];
                    vst1q_f32(res, acc_f[pi]);
                    y[ta * rows + r]     = res[0];
                    y[tb * rows + r]     = res[1];
                    y[ta * rows + r + 1] = res[2];
                    y[tb * rows + r + 1] = res[3];
                }
            }

            if (M & 1u) {
                const size_t tl = M - 1;
                const int8_t* xet = xe_all.data() + tl * half_stride;
                const int8_t* xot = xo_all.data() + tl * half_stride;
                const float* xd = x_d + tl * x_d_stride;
                float s0 = 0.0f, s1 = 0.0f;
                for (size_t b = 0; b < n_blocks; ++b) {
                    const int8x16_t xe = vld1q_s8(xet + b * 16);
                    const int8x16_t xo = vld1q_s8(xot + b * 16);
                    const uint8_t* p0 = wr0 + b * 18;
                    const uint8_t* p1 = wr1 + b * 18;
                    const uint8x16_t pk0 = vld1q_u8(p0 + 2);
                    const uint8x16_t pk1 = vld1q_u8(p1 + 2);
                    s0 += static_cast<float>(dot_i8x16x2(
                        vsubq_s8(vreinterpretq_s8_u8(vandq_u8(pk0, mask_lo)), bias),
                        vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(pk0, 4)), bias), xe, xo)) *
                        fp16_bits_to_f32(load_u16(p0)) * xd[b];
                    s1 += static_cast<float>(dot_i8x16x2(
                        vsubq_s8(vreinterpretq_s8_u8(vandq_u8(pk1, mask_lo)), bias),
                        vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(pk1, 4)), bias), xe, xo)) *
                        fp16_bits_to_f32(load_u16(p1)) * xd[b];
                }
                y[tl * rows + r]     = s0;
                y[tl * rows + r + 1] = s1;
            }
        }
        if (r < r1) {
            const uint8_t* wr = w + r * row_bytes;
            for (size_t t = 0; t < M; ++t) {
                const int8_t* xet = xe_all.data() + t * half_stride;
                const int8_t* xot = xo_all.data() + t * half_stride;
                const float* xd = x_d + t * x_d_stride;
                float sum = 0.0f;
                for (size_t b = 0; b < n_blocks; ++b) {
                    const uint8_t* blk = wr + b * 18;
                    const uint8x16_t pk = vld1q_u8(blk + 2);
                    const int32_t dot = dot_i8x16x2(
                        vsubq_s8(vreinterpretq_s8_u8(vandq_u8(pk, mask_lo)), bias),
                        vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(pk, 4)), bias),
                        vld1q_s8(xet + b * 16), vld1q_s8(xot + b * 16));
                    sum += static_cast<float>(dot) * fp16_bits_to_f32(load_u16(blk)) * xd[b];
                }
                y[t * rows + r] = sum;
            }
        }
#else
        for (size_t r = r0; r < r1; ++r) {
            const uint8_t* wr = w + r * row_bytes;
            for (size_t t = 0; t < M; ++t) {
                const int8_t* xq = x_q8 + t * x_q8_stride;
                const float* xd = x_d + t * x_d_stride;
                float sum = 0.0f;
                for (size_t b = 0; b < n_blocks; ++b) {
                    const uint8_t* blk = wr + b * 18;
                    const float dw = fp16_bits_to_f32(load_u16(blk));
                    int32_t dot = 0;
                    for (int i = 0; i < 16; ++i) {
                        const uint8_t byte = blk[2 + i];
                        dot += (static_cast<int32_t>(byte & 0x0F) - 8) * xq[b * 32 + 2 * i] +
                               (static_cast<int32_t>(byte >> 4) - 8) * xq[b * 32 + 2 * i + 1];
                    }
                    sum += static_cast<float>(dot) * dw * xd[b];
                }
                y[t * rows + r] = sum;
            }
        }
#endif
    });
}

void matmul_q6_0(ThreadPool& pool, const uint8_t* w,
                 const int8_t* x_q8, const float* x_d,
                 size_t x_q8_stride, size_t x_d_stride,
                 float* y, size_t M, size_t rows, size_t cols) {
    if (M == 0 || rows == 0) return;
    if (M == 1) {
        matvec_q6_0(pool, w, x_q8, x_d, y, rows, cols);
        return;
    }
    const size_t n_blocks = (cols + 31) / 32;
    const size_t row_bytes = n_blocks * 26;

    dispatch_rows(pool, rows, cols, [&](size_t r0, size_t r1, int) {
#if defined(__ARM_FEATURE_MATMUL_INT8)
        static constexpr size_t kTokTile = 8;
        size_t r = r0;
        for (; r + 2 <= r1; r += 2) {
            const uint8_t* wr0 = w + (r + 0) * row_bytes;
            const uint8_t* wr1 = w + (r + 1) * row_bytes;

            for (size_t t0 = 0; t0 + 1 < M; t0 += kTokTile) {
                const size_t t_end = std::min(M & ~size_t(1), t0 + kTokTile);
                const size_t n_pairs = (t_end - t0) / 2;
                float32x4_t acc_f[4] = {
                    vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)
                };

                for (size_t b = 0; b < n_blocks; ++b) {
                    if (b + 4 < n_blocks) {
                        __builtin_prefetch(wr0 + (b + 4) * 26);
                        __builtin_prefetch(wr1 + (b + 4) * 26);
                    }
                    const uint8_t* p0 = wr0 + b * 26;
                    const uint8_t* p1 = wr1 + b * 26;
                    int8x16_t wa0, wa1, wb0, wb1;
                    unpack_q6_0_block(p0, wa0, wa1);
                    unpack_q6_0_block(p1, wb0, wb1);
                    const int8x16_t A0 = vcombine_s8(vget_low_s8(wa0),  vget_low_s8(wb0));
                    const int8x16_t A1 = vcombine_s8(vget_high_s8(wa0), vget_high_s8(wb0));
                    const int8x16_t A2 = vcombine_s8(vget_low_s8(wa1),  vget_low_s8(wb1));
                    const int8x16_t A3 = vcombine_s8(vget_high_s8(wa1), vget_high_s8(wb1));
                    const float dw0 = fp16_bits_to_f32(load_u16(p0));
                    const float dw1 = fp16_bits_to_f32(load_u16(p1));
                    const float32x4_t dw_v = {dw0, dw0, dw1, dw1};

                    for (size_t pi = 0; pi < n_pairs; ++pi) {
                        const size_t ta = t0 + pi * 2;
                        const size_t tb = ta + 1;
                        const int8x16_t xa0 = vld1q_s8(x_q8 + ta * x_q8_stride + b * 32);
                        const int8x16_t xa1 = vld1q_s8(x_q8 + ta * x_q8_stride + b * 32 + 16);
                        const int8x16_t xb0 = vld1q_s8(x_q8 + tb * x_q8_stride + b * 32);
                        const int8x16_t xb1 = vld1q_s8(x_q8 + tb * x_q8_stride + b * 32 + 16);

                        int32x4_t idot = vdupq_n_s32(0);
                        idot = vmmlaq_s32(idot, A0, vcombine_s8(vget_low_s8(xa0),  vget_low_s8(xb0)));
                        idot = vmmlaq_s32(idot, A1, vcombine_s8(vget_high_s8(xa0), vget_high_s8(xb0)));
                        idot = vmmlaq_s32(idot, A2, vcombine_s8(vget_low_s8(xa1),  vget_low_s8(xb1)));
                        idot = vmmlaq_s32(idot, A3, vcombine_s8(vget_high_s8(xa1), vget_high_s8(xb1)));

                        const float da = x_d[ta * x_d_stride + b];
                        const float db = x_d[tb * x_d_stride + b];
                        const float32x4_t vd = {da, db, da, db};
                        acc_f[pi] = vfmaq_f32(acc_f[pi], vcvtq_f32_s32(idot), vmulq_f32(dw_v, vd));
                    }
                }

                for (size_t pi = 0; pi < n_pairs; ++pi) {
                    const size_t ta = t0 + pi * 2;
                    const size_t tb = ta + 1;
                    float res[4];
                    vst1q_f32(res, acc_f[pi]);
                    y[ta * rows + r]     = res[0];
                    y[tb * rows + r]     = res[1];
                    y[ta * rows + r + 1] = res[2];
                    y[tb * rows + r + 1] = res[3];
                }
            }

            if (M & 1u) {
                const size_t tl = M - 1;
                const int8_t* xq = x_q8 + tl * x_q8_stride;
                const float* xd = x_d + tl * x_d_stride;
                float s0 = 0.0f, s1 = 0.0f;
                for (size_t b = 0; b < n_blocks; ++b) {
                    const int8x16_t qx0 = vld1q_s8(xq + b * 32);
                    const int8x16_t qx1 = vld1q_s8(xq + b * 32 + 16);
                    const uint8_t* p0 = wr0 + b * 26;
                    const uint8_t* p1 = wr1 + b * 26;
                    int8x16_t wa0, wa1, wb0, wb1;
                    unpack_q6_0_block(p0, wa0, wa1);
                    unpack_q6_0_block(p1, wb0, wb1);
                    s0 += static_cast<float>(dot_i8x16x2(wa0, wa1, qx0, qx1)) *
                          fp16_bits_to_f32(load_u16(p0)) * xd[b];
                    s1 += static_cast<float>(dot_i8x16x2(wb0, wb1, qx0, qx1)) *
                          fp16_bits_to_f32(load_u16(p1)) * xd[b];
                }
                y[tl * rows + r]     = s0;
                y[tl * rows + r + 1] = s1;
            }
        }
        if (r < r1) {
            const uint8_t* wr = w + r * row_bytes;
            for (size_t t = 0; t < M; ++t) {
                const int8_t* xq = x_q8 + t * x_q8_stride;
                const float* xd = x_d + t * x_d_stride;
                float sum = 0.0f;
                for (size_t b = 0; b < n_blocks; ++b) {
                    const uint8_t* blk = wr + b * 26;
                    int8x16_t w0, w1;
                    unpack_q6_0_block(blk, w0, w1);
                    sum += static_cast<float>(dot_i8x16x2(
                        w0, w1, vld1q_s8(xq + b * 32), vld1q_s8(xq + b * 32 + 16))) *
                        fp16_bits_to_f32(load_u16(blk)) * xd[b];
                }
                y[t * rows + r] = sum;
            }
        }
#else
        for (size_t r = r0; r < r1; ++r) {
            const uint8_t* wr = w + r * row_bytes;
            for (size_t t = 0; t < M; ++t) {
                const int8_t* xq = x_q8 + t * x_q8_stride;
                const float* xd = x_d + t * x_d_stride;
                float sum = 0.0f;
                for (size_t b = 0; b < n_blocks; ++b) {
                    const uint8_t* blk = wr + b * 26;
                    const int32_t dot = dot_q6_0_scalar_block(blk, xq + b * 32);
                    sum += static_cast<float>(dot) * fp16_bits_to_f32(load_u16(blk)) * xd[b];
                }
                y[t * rows + r] = sum;
            }
        }
#endif
    });
}

void matmul(ThreadPool& pool, DType dtype, const void* w,
            const float* x, size_t x_stride,
            const int8_t* x_q8, const float* x_d,
            size_t x_q8_stride, size_t x_d_stride,
            float* y, size_t M, size_t rows, size_t cols) {
    switch (dtype) {
        case DType::F32:
            matmul_f32(pool, static_cast<const float*>(w), x, x_stride, y, M, rows, cols);
            break;
        case DType::Q8_0:
            matmul_q8_0(pool, static_cast<const uint8_t*>(w), x_q8, x_d, x_q8_stride, x_d_stride, y, M, rows, cols);
            break;
        case DType::Q4_0:
            matmul_q4_0(pool, static_cast<const uint8_t*>(w), x_q8, x_d, x_q8_stride, x_d_stride, y, M, rows, cols);
            break;
        case DType::Q6_0:
            matmul_q6_0(pool, static_cast<const uint8_t*>(w), x_q8, x_d, x_q8_stride, x_d_stride, y, M, rows, cols);
            break;
        default:
            std::fill(y, y + M * rows, 0.0f);
            break;
    }
}

void dequant_q8_row(const uint8_t* row_ptr, float* out, size_t width) {
    float scale = 0.0f;
    std::memcpy(&scale, row_ptr, sizeof(float));
    const int8_t* q = reinterpret_cast<const int8_t*>(row_ptr + 4);
    size_t i = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
    const float32x4_t vscale = vdupq_n_f32(scale);
    for (; i + 16 <= width; i += 16) {
        const int8x16_t qi = vld1q_s8(q + i);
        const int16x8_t lo16 = vmovl_s8(vget_low_s8(qi));
        const int16x8_t hi16 = vmovl_s8(vget_high_s8(qi));
        vst1q_f32(out + i,      vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))), vscale));
        vst1q_f32(out + i + 4,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))), vscale));
        vst1q_f32(out + i + 8,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))), vscale));
        vst1q_f32(out + i + 12, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))), vscale));
    }
#endif
    for (; i < width; ++i) {
        out[i] = static_cast<float>(q[i]) * scale;
    }
}

void dequant_bf16_row(const uint8_t* row_ptr, float* out, size_t width) {
    const uint16_t* u16 = reinterpret_cast<const uint16_t*>(row_ptr);
    for (size_t i = 0; i < width; ++i) {
        uint32_t bits = static_cast<uint32_t>(u16[i]) << 16;
        std::memcpy(out + i, &bits, sizeof(float));
    }
}

void rms_norm(const float* x, const float* w, float* y,
              size_t n, float eps, bool zero_centered) {
    float ss = 0.0f;
    size_t i = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (; i + 4 <= n; i += 4) {
        const float32x4_t vx = vld1q_f32(x + i);
        acc = vfmaq_f32(acc, vx, vx);
    }
    ss = vaddvq_f32(acc);
#endif
    for (; i < n; ++i) {
        ss += x[i] * x[i];
    }
    const float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
    size_t j = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
    const float32x4_t vinv = vdupq_n_f32(inv_rms);
    if (zero_centered) {
        const float32x4_t vone = vdupq_n_f32(1.0f);
        for (; j + 4 <= n; j += 4) {
            const float32x4_t vx = vld1q_f32(x + j);
            const float32x4_t vw = vaddq_f32(vone, vld1q_f32(w + j));
            vst1q_f32(y + j, vmulq_f32(vmulq_f32(vx, vinv), vw));
        }
    } else {
        for (; j + 4 <= n; j += 4) {
            const float32x4_t vx = vld1q_f32(x + j);
            const float32x4_t vw = vld1q_f32(w + j);
            vst1q_f32(y + j, vmulq_f32(vmulq_f32(vx, vinv), vw));
        }
    }
#endif
    if (zero_centered) {
        for (; j < n; ++j) {
            y[j] = x[j] * inv_rms * (1.0f + w[j]);
        }
    } else {
        for (; j < n; ++j) {
            y[j] = x[j] * inv_rms * w[j];
        }
    }
}

void l2_norm_inplace(float* x, size_t n, float eps) {
    float ss = 0.0f;
    for (size_t i = 0; i < n; ++i) ss += x[i] * x[i];
    const float inv = 1.0f / std::sqrt(ss + eps);
    for (size_t i = 0; i < n; ++i) x[i] *= inv;
}

void apply_partial_rope_neox(float* vec, size_t rot_dim, int pos, float theta) {
    const size_t half = rot_dim / 2;
    for (size_t i = 0; i < half; ++i) {
        const float exp_val = -2.0f * static_cast<float>(i) / static_cast<float>(rot_dim);
        const float inv_freq = std::pow(theta, exp_val);
        const float angle = static_cast<float>(pos) * inv_freq;
        const float c = std::cos(angle);
        const float s = std::sin(angle);
        const float x0 = vec[i];
        const float x1 = vec[i + half];
        vec[i]        = x0 * c - x1 * s;
        vec[i + half] = x1 * c + x0 * s;
    }
}

float fast_sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

float fast_silu(float x) {
    return x / (1.0f + std::exp(-x));
}

float fast_softplus(float x) {
    if (x > 20.0f) return x;
    return std::log1p(std::exp(x));
}

void softmax_inplace(float* x, size_t n) {
    if (n == 0) return;
    float mx = x[0];
    for (size_t i = 1; i < n; ++i) mx = std::max(mx, x[i]);
    float sum = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        x[i] = std::exp(x[i] - mx);
        sum += x[i];
    }
    const float inv = 1.0f / sum;
    for (size_t i = 0; i < n; ++i) x[i] *= inv;
}

#if defined(__ARM_NEON) || defined(__aarch64__)
static inline float32x4_t vexpf_fast(float32x4_t x) noexcept {
    x = vmaxq_f32(x, vdupq_n_f32(-87.3f));
    x = vminq_f32(x, vdupq_n_f32(88.3f));
    const float32x4_t log2e  = vdupq_n_f32(1.44269504088896341f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693145751953125f);
    const float32x4_t ln2_lo = vdupq_n_f32(1.428606765330187045e-6f);
    const float32x4_t n = vrndaq_f32(vmulq_f32(x, log2e));
    float32x4_t r = vfmsq_f32(x, n, ln2_hi);
    r = vfmsq_f32(r, n, ln2_lo);
    float32x4_t p = vdupq_n_f32(1.3888889e-3f);
    p = vfmaq_f32(vdupq_n_f32(8.3333333e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1666667e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666667e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    const int32x4_t exp_bits = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(exp_bits));
}

static inline float32x4_t vsigmoid_fast(float32x4_t x) noexcept {
    const float32x4_t one = vdupq_n_f32(1.0f);
    return vdivq_f32(one, vaddq_f32(one, vexpf_fast(vnegq_f32(x))));
}
#endif

void silu_mul_inplace(float* gate, const float* up, size_t n) {
    size_t i = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
    for (; i + 4 <= n; i += 4) {
        const float32x4_t vg = vld1q_f32(gate + i);
        const float32x4_t vu = vld1q_f32(up + i);
        const float32x4_t vs = vmulq_f32(vg, vsigmoid_fast(vg));
        vst1q_f32(gate + i, vmulq_f32(vs, vu));
    }
#endif
    for (; i < n; ++i) {
        gate[i] = fast_silu(gate[i]) * up[i];
    }
}

void mul_sigmoid_inplace(float* y, const float* gate, size_t n) {
    size_t i = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
    for (; i + 4 <= n; i += 4) {
        const float32x4_t vy = vld1q_f32(y + i);
        const float32x4_t vg = vld1q_f32(gate + i);
        vst1q_f32(y + i, vmulq_f32(vy, vsigmoid_fast(vg)));
    }
#endif
    for (; i < n; ++i) {
        y[i] *= fast_sigmoid(gate[i]);
    }
}

void silu_inplace(float* x, size_t n) {
    size_t i = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
    for (; i + 4 <= n; i += 4) {
        const float32x4_t vx = vld1q_f32(x + i);
        vst1q_f32(x + i, vmulq_f32(vx, vsigmoid_fast(vx)));
    }
#endif
    for (; i < n; ++i) {
        x[i] = fast_silu(x[i]);
    }
}

void hc_mix_gate_accum(const float* xn, const float* gate, float* mixed_out, size_t hc, size_t H) {
    const float inv_hc = 1.0f / static_cast<float>(hc);
    std::fill(mixed_out, mixed_out + H, 0.0f);
    for (size_t s = 0; s < hc; ++s) {
        const float* xs = xn + s * H;
        const float* gs = gate + s * H;
        size_t j = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
        const float32x4_t vinv = vdupq_n_f32(inv_hc);
        for (; j + 4 <= H; j += 4) {
            const float32x4_t sig = vsigmoid_fast(vld1q_f32(gs + j));
            const float32x4_t term = vmulq_f32(vmulq_f32(vld1q_f32(xs + j), sig), vinv);
            vst1q_f32(mixed_out + j, vaddq_f32(vld1q_f32(mixed_out + j), term));
        }
#endif
        for (; j < H; ++j) {
            mixed_out[j] += xs[j] * fast_sigmoid(gs[j]) * inv_hc;
        }
    }
}

float verify_neon_exp_max_rel_err() {
    float max_rel = 0.0f;
#if defined(__ARM_NEON) || defined(__aarch64__)
    for (int i = -2000; i <= 1997; i += 4) {
        const float vals[4] = {
            static_cast<float>(i) * 0.01f,
            static_cast<float>(i + 1) * 0.01f,
            static_cast<float>(i + 2) * 0.01f,
            static_cast<float>(i + 3) * 0.01f
        };
        float out[4];
        vst1q_f32(out, vexpf_fast(vld1q_f32(vals)));
        for (int k = 0; k < 4; ++k) {
            const float ref = std::exp(vals[k]);
            const float rel = std::fabs(out[k] - ref) / ref;
            if (rel > max_rel) max_rel = rel;
        }
    }
#endif
    return max_rel;
}

} // namespace q4e

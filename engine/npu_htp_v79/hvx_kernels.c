#include "hvx_kernels.h"

#include <math.h>
#include <string.h>

#if defined(__HVX__)
#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <hvx_hexagon_protos.h>
#endif

static const float* g_fp16_lut = NULL;

void q4e_hvx_set_fp16_lut(const float* lut_65536) {
    g_fp16_lut = lut_65536;
}

static inline float fp16_to_f32(uint16_t h_bits) {
    const uint32_t sign = ((uint32_t)h_bits & 0x8000u) << 16;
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
            f_bits = sign | ((uint32_t)(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        f_bits = sign | 0x7F800000u | (mant << 13);
    } else {
        f_bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    memcpy(&out, &f_bits, sizeof(out));
    return out;
}

static inline float fast_fp16_to_f32(uint16_t h_bits) {
    return g_fp16_lut ? g_fp16_lut[h_bits] : fp16_to_f32(h_bits);
}

#if defined(__HVX__)
static inline HVX_Vector hvx_load_u(const void* p) {
    HVX_Vector v;
    memcpy(&v, p, sizeof(HVX_Vector));
    return v;
}

static inline uint32_t splat_u8(uint8_t val) {
    uint32_t u = (uint32_t)val;
    return u | (u << 8) | (u << 16) | (u << 24);
}

static inline void hvx_l2fetch_linear(const void* addr, uint32_t nbytes) {
    if (!addr || nbytes == 0u) return;
    uint32_t lines = (nbytes + 255u) >> 8;
    if (lines > 255u) lines = 255u;
    const uint32_t rt = (256u << 16) | (255u << 8) | lines;
    Q6_l2fetch_AR((void*)(uintptr_t)addr, (int32_t)rt);
}
#endif

void q4e_hvx_quantize_row_q8_0(const float* x, int8_t* q_out, float* d_out, uint32_t cols) {
    const uint32_t n_blocks = (cols + 31u) / 32u;
    for (uint32_t b = 0; b < n_blocks; ++b) {
        const uint32_t base = b * 32u;
        const uint32_t rem = (cols - base < 32u) ? (cols - base) : 32u;
        float amax = 0.0f;
        for (uint32_t i = 0; i < rem; ++i) {
            const float ax = fabsf(x[base + i]);
            if (ax > amax) amax = ax;
        }
        const float d = amax / 127.0f;
        d_out[b] = d;
        const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
        for (uint32_t i = 0; i < rem; ++i) {
            long q = lroundf(x[base + i] * inv_d);
            if (q < -127L) q = -127L;
            if (q > 127L) q = 127L;
            q_out[base + i] = (int8_t)q;
        }
        for (uint32_t i = rem; i < 32u; ++i) {
            q_out[base + i] = 0;
        }
    }
}

void q4e_hvx_prepare_q4_x(const int8_t* x_q8, uint32_t n_blocks, int8_t* x_even, int8_t* x_odd) {
    for (uint32_t b = 0; b < n_blocks; ++b) {
        const int8_t* bx = x_q8 + b * 32u;
        int8_t* be = x_even + b * 16u;
        int8_t* bo = x_odd + b * 16u;
        for (uint32_t j = 0; j < 16u; ++j) {
            be[j] = bx[2u * j];
            bo[j] = bx[2u * j + 1u];
        }
    }
}

void q4e_hvx_prepare_bs_x(const int8_t* x_q8, uint32_t n_blocks,
                          int8_t* x_p0, int8_t* x_p1, int8_t* x_p2, int8_t* x_p3) {
    for (uint32_t b = 0; b < n_blocks; ++b) {
        const int8_t* bx = x_q8 + b * 32u;
        int8_t* p0 = x_p0 + b * 8u;
        int8_t* p1 = x_p1 + b * 8u;
        int8_t* p2 = x_p2 + b * 8u;
        int8_t* p3 = x_p3 + b * 8u;
        for (uint32_t j = 0; j < 8u; ++j) {
            p0[j] = bx[4u * j + 0u];
            p1[j] = bx[4u * j + 1u];
            p2[j] = bx[4u * j + 2u];
            p3[j] = bx[4u * j + 3u];
        }
    }
}

void q4e_hvx_matvec_q8_0_rows(const uint8_t* w,
                              const int8_t* x_q8,
                              const float* x_d,
                              float* y,
                              uint32_t r0,
                              uint32_t r1,
                              uint32_t cols) {
    const uint32_t n_blocks = (cols + 31u) / 32u;
    const size_t row_bytes = (size_t)n_blocks * 34u;

#if defined(__HVX__)
    int32_t lanes[32] __attribute__((aligned(128)));
    uint8_t w_pack[128] __attribute__((aligned(128)));
    if (r0 < r1) {
        const uint32_t pref0 = ((r1 - r0) < 4u) ? (r1 - r0) : 4u;
        hvx_l2fetch_linear(w + (size_t)r0 * row_bytes, (uint32_t)((size_t)pref0 * row_bytes));
    }
#endif

    for (uint32_t r = r0; r < r1; ++r) {
#if defined(__HVX__)
        if (((r - r0) & 3u) == 0u && (r + 4u) < r1) {
            const uint32_t rem_r = r1 - (r + 4u);
            const uint32_t pref = (rem_r < 4u) ? rem_r : 4u;
            hvx_l2fetch_linear(w + (size_t)(r + 4u) * row_bytes, (uint32_t)((size_t)pref * row_bytes));
        }
#endif
        const uint8_t* wr = w + (size_t)r * row_bytes;
        float sum = 0.0f;
        uint32_t b = 0;

#if defined(__HVX__)
        for (; b + 4u <= n_blocks; b += 4u) {
            float dw[4];
            for (uint32_t k = 0; k < 4u; ++k) {
                const uint8_t* blk = wr + (b + k) * 34u;
                uint16_t db = 0;
                memcpy(&db, blk, 2);
                dw[k] = fast_fp16_to_f32(db);
                memcpy(w_pack + k * 32u, blk + 2, 32);
            }
            const HVX_Vector vw = *(const HVX_Vector*)w_pack;
            const HVX_Vector vx = hvx_load_u(x_q8 + b * 32u);
            const HVX_Vector vacc = Q6_Vw_vrmpy_VbVb(vw, vx);
            *(HVX_Vector*)lanes = vacc;
            for (uint32_t k = 0; k < 4u; ++k) {
                const int32_t* lp = lanes + k * 8u;
                const int32_t dot = lp[0] + lp[1] + lp[2] + lp[3] +
                                    lp[4] + lp[5] + lp[6] + lp[7];
                sum += (float)dot * dw[k] * x_d[b + k];
            }
        }
#endif
        for (; b < n_blocks; ++b) {
            const uint8_t* blk = wr + b * 34u;
            uint16_t db = 0;
            memcpy(&db, blk, 2);
            const float dw = fast_fp16_to_f32(db);
            const int8_t* qw = (const int8_t*)(blk + 2);
            const int8_t* qx = x_q8 + b * 32u;
            int32_t dot = 0;
            for (uint32_t i = 0; i < 32u; ++i) {
                dot += (int32_t)qw[i] * (int32_t)qx[i];
            }
            sum += (float)dot * dw * x_d[b];
        }
        y[r] = sum;
    }
}

void q4e_hvx_matvec_q4_0_rows(const uint8_t* w,
                              const int8_t* x_q8_orig,
                              const int8_t* x_even,
                              const int8_t* x_odd,
                              const float* x_d,
                              float* y,
                              uint32_t r0,
                              uint32_t r1,
                              uint32_t cols) {
    const uint32_t n_blocks = (cols + 31u) / 32u;
    const size_t row_bytes = (size_t)n_blocks * 18u;

#if defined(__HVX__)
    int32_t lanes[32] __attribute__((aligned(128)));
    uint8_t raw_pack[128] __attribute__((aligned(128)));
    const HVX_Vector mask_0f = Q6_V_vsplat_R((int32_t)splat_u8(0x0Fu));
    const HVX_Vector bias_8  = Q6_V_vsplat_R((int32_t)splat_u8(8u));
    if (r0 < r1) {
        const uint32_t pref0 = ((r1 - r0) < 4u) ? (r1 - r0) : 4u;
        hvx_l2fetch_linear(w + (size_t)r0 * row_bytes, (uint32_t)((size_t)pref0 * row_bytes));
    }
#endif

    for (uint32_t r = r0; r < r1; ++r) {
#if defined(__HVX__)
        if (((r - r0) & 3u) == 0u && (r + 4u) < r1) {
            const uint32_t rem_r = r1 - (r + 4u);
            const uint32_t pref = (rem_r < 4u) ? rem_r : 4u;
            hvx_l2fetch_linear(w + (size_t)(r + 4u) * row_bytes, (uint32_t)((size_t)pref * row_bytes));
        }
#endif
        const uint8_t* wr = w + (size_t)r * row_bytes;
        float sum = 0.0f;
        uint32_t b = 0;

#if defined(__HVX__)
        for (; b + 8u <= n_blocks; b += 8u) {
            float dw[8];
            for (uint32_t k = 0; k < 8u; ++k) {
                const uint8_t* blk = wr + (b + k) * 18u;
                uint16_t db = 0;
                memcpy(&db, blk, 2);
                dw[k] = fast_fp16_to_f32(db);
                memcpy(raw_pack + k * 16u, blk + 2, 16);
            }
            const HVX_Vector raw = *(const HVX_Vector*)raw_pack;
            const HVX_Vector w_even = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(raw, mask_0f), bias_8);
            const HVX_Vector w_odd  = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(raw, 4), mask_0f), bias_8);

            const HVX_Vector vx_e = hvx_load_u(x_even + b * 16u);
            const HVX_Vector vx_o = hvx_load_u(x_odd  + b * 16u);
            const HVX_Vector acc = Q6_Vw_vadd_VwVw(
                Q6_Vw_vrmpy_VbVb(w_even, vx_e),
                Q6_Vw_vrmpy_VbVb(w_odd,  vx_o));
            *(HVX_Vector*)lanes = acc;

            for (uint32_t k = 0; k < 8u; ++k) {
                const int32_t* lp = lanes + k * 4u;
                const int32_t dot = lp[0] + lp[1] + lp[2] + lp[3];
                sum += (float)dot * dw[k] * x_d[b + k];
            }
        }
#endif
        for (; b < n_blocks; ++b) {
            const uint8_t* blk = wr + b * 18u;
            uint16_t db = 0;
            memcpy(&db, blk, 2);
            const float dw = fast_fp16_to_f32(db);
            int32_t dot = 0;
            for (uint32_t j = 0; j < 16u; ++j) {
                const uint8_t byte = blk[2u + j];
                const int32_t w0 = (int32_t)(byte & 0x0Fu) - 8;
                const int32_t w1 = (int32_t)(byte >> 4) - 8;
                dot += w0 * (int32_t)x_q8_orig[b * 32u + 2u * j] +
                       w1 * (int32_t)x_q8_orig[b * 32u + 2u * j + 1u];
            }
            sum += (float)dot * dw * x_d[b];
        }
        y[r] = sum;
    }
}

#if defined(__HVX__)
static inline HVX_Vector hvx_bs_16blk_acc(const uint8_t* q_hi,
                                            const uint8_t* q_lo,
                                            size_t gb,
                                            HVX_Vector px0,
                                            HVX_Vector px1,
                                            HVX_Vector px2,
                                            HVX_Vector px3,
                                            HVX_Vector mask_03,
                                            HVX_Vector mask_0c,
                                            HVX_Vector mask_18,
                                            HVX_Vector bias_8,
                                            HVX_Vector bias_13,
                                            int is_2bit) {
    const HVX_Vector raw_hi = hvx_load_u(q_hi + gb * 8u);
    HVX_Vector acc = Q6_V_vsplat_R(0);
    if (is_2bit) {
        const HVX_Vector w0 = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_Vh_vasl_VhR(Q6_V_vand_VV(raw_hi, mask_03), 3), mask_18), bias_13);
        const HVX_Vector w1 = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_Vh_vasl_VhR(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(raw_hi, 2), mask_03), 3), mask_18), bias_13);
        const HVX_Vector w2 = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_Vh_vasl_VhR(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(raw_hi, 4), mask_03), 3), mask_18), bias_13);
        const HVX_Vector w3 = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_Vh_vasl_VhR(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(raw_hi, 6), mask_03), 3), mask_18), bias_13);
        acc = Q6_Vw_vrmpyacc_VwVbVb(acc, w0, px0);
        acc = Q6_Vw_vrmpyacc_VwVbVb(acc, w1, px1);
        acc = Q6_Vw_vrmpyacc_VwVbVb(acc, w2, px2);
        acc = Q6_Vw_vrmpyacc_VwVbVb(acc, w3, px3);
    } else {
        const HVX_Vector raw_lo = hvx_load_u(q_lo + gb * 8u);
        const HVX_Vector hi0 = Q6_V_vand_VV(raw_hi, mask_03);
        const HVX_Vector lo0 = Q6_V_vand_VV(raw_lo, mask_03);
        const HVX_Vector w0  = Q6_Vb_vsub_VbVb(Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vh_vasl_VhR(hi0, 2), mask_0c), lo0), bias_8);
        const HVX_Vector hi1 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(raw_hi, 2), mask_03);
        const HVX_Vector lo1 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(raw_lo, 2), mask_03);
        const HVX_Vector w1  = Q6_Vb_vsub_VbVb(Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vh_vasl_VhR(hi1, 2), mask_0c), lo1), bias_8);
        const HVX_Vector hi2 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(raw_hi, 4), mask_03);
        const HVX_Vector lo2 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(raw_lo, 4), mask_03);
        const HVX_Vector w2  = Q6_Vb_vsub_VbVb(Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vh_vasl_VhR(hi2, 2), mask_0c), lo2), bias_8);
        const HVX_Vector hi3 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(raw_hi, 6), mask_03);
        const HVX_Vector lo3 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(raw_lo, 6), mask_03);
        const HVX_Vector w3  = Q6_Vb_vsub_VbVb(Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vh_vasl_VhR(hi3, 2), mask_0c), lo3), bias_8);
        acc = Q6_Vw_vrmpyacc_VwVbVb(acc, w0, px0);
        acc = Q6_Vw_vrmpyacc_VwVbVb(acc, w1, px1);
        acc = Q6_Vw_vrmpyacc_VwVbVb(acc, w2, px2);
        acc = Q6_Vw_vrmpyacc_VwVbVb(acc, w3, px3);
    }
    return acc;
}
#endif

void q4e_hvx_matvec_bitsliced_rows(const uint16_t* scales_f16,
                                   const uint8_t* q_hi,
                                   const uint8_t* q_lo,
                                   uint32_t block_offset,
                                   const int8_t* x_q8_orig,
                                   const int8_t* x_p0,
                                   const int8_t* x_p1,
                                   const int8_t* x_p2,
                                   const int8_t* x_p3,
                                   const float* x_d,
                                   float* y,
                                   uint32_t r0,
                                   uint32_t r1,
                                   uint32_t cols,
                                   int is_2bit) {
    const uint32_t n_blocks = (cols + 31u) / 32u;
    const float scale_mult = is_2bit ? 0.5f : 1.0f;

#if defined(__HVX__)
    int32_t lanes[32] __attribute__((aligned(128)));
    float out32[32] __attribute__((aligned(128)));
    uint16_t sc_tmp[64] __attribute__((aligned(128)));
    memset(sc_tmp, 0, sizeof(sc_tmp));
    const HVX_Vector mask_03 = Q6_V_vsplat_R((int32_t)splat_u8(0x03u));
    const HVX_Vector mask_0c = Q6_V_vsplat_R((int32_t)splat_u8(0x0Cu));
    const HVX_Vector mask_18 = Q6_V_vsplat_R((int32_t)splat_u8(0x18u));
    const HVX_Vector bias_8  = Q6_V_vsplat_R((int32_t)splat_u8(8u));
    const HVX_Vector bias_13 = Q6_V_vsplat_R((int32_t)splat_u8(13u));
    const int8_t* xp_arr[4] = { x_p0, x_p1, x_p2, x_p3 };
    if (r0 < r1) {
        const uint32_t pref0 = ((r1 - r0) < 8u) ? (r1 - r0) : 8u;
        const size_t base0 = (size_t)block_offset + (size_t)r0 * n_blocks;
        hvx_l2fetch_linear(q_hi + base0 * 8u, pref0 * n_blocks * 8u);
        if (!is_2bit) hvx_l2fetch_linear(q_lo + base0 * 8u, pref0 * n_blocks * 8u);
        hvx_l2fetch_linear(scales_f16 + base0, pref0 * n_blocks * 2u);
    }

    // Fast path 1: n_blocks == 16 (down_proj cols=512), 2 rows packed into one 32-lane HVX vector
    if (n_blocks == 16u && r0 + 1u < r1) {
        float xd_dup[32] __attribute__((aligned(128)));
        for (uint32_t i = 0; i < 16u; ++i) {
            const float v = x_d[i] * scale_mult;
            xd_dup[i] = v;
            xd_dup[16u + i] = v;
        }
        const HVX_Vector v_xd_dup = *(const HVX_Vector*)xd_dup;
        const HVX_Vector px0 = hvx_load_u(x_p0);
        const HVX_Vector px1 = hvx_load_u(x_p1);
        const HVX_Vector px2 = hvx_load_u(x_p2);
        const HVX_Vector px3 = hvx_load_u(x_p3);

        uint32_t r = r0;
        for (; r + 2u <= r1; r += 2u) {
            if (((r - r0) & 7u) == 0u && (r + 8u) < r1) {
                const uint32_t rem_r = r1 - (r + 8u);
                const uint32_t pref = (rem_r < 8u) ? rem_r : 8u;
                const size_t base_p = (size_t)block_offset + (size_t)(r + 8u) * 16u;
                hvx_l2fetch_linear(q_hi + base_p * 8u, pref * 128u);
                if (!is_2bit) hvx_l2fetch_linear(q_lo + base_p * 8u, pref * 128u);
                hvx_l2fetch_linear(scales_f16 + base_p, pref * 32u);
            }
            const size_t rb0 = (size_t)block_offset + (size_t)r * 16u;
            const size_t rb1 = rb0 + 16u;
            const HVX_Vector acc0 = hvx_bs_16blk_acc(
                q_hi, q_lo, rb0, px0, px1, px2, px3, mask_03, mask_0c, mask_18, bias_8, bias_13, is_2bit);
            const HVX_Vector acc1 = hvx_bs_16blk_acc(
                q_hi, q_lo, rb1, px0, px1, px2, px3, mask_03, mask_0c, mask_18, bias_8, bias_13, is_2bit);
            const HVX_VectorPair dw = Q6_W_vdeal_VVR(acc1, acc0, -4);
            const HVX_Vector dots = Q6_Vw_vadd_VwVw(Q6_V_lo_W(dw), Q6_V_hi_W(dw));

            memcpy(sc_tmp, scales_f16 + rb0, 64u);
            const HVX_Vector vsc_raw = *(const HVX_Vector*)sc_tmp;
            const HVX_Vector vsc = Q6_V_lo_W(Q6_Wsf_vcvt_Vhf(Q6_V_lo_W(Q6_W_vshuff_VVR(vsc_raw, vsc_raw, -2))));
            const HVX_Vector vprod = Q6_Vqf32_vmpy_VsfVsf(
                Q6_Vsf_equals_Vw(dots), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vsc, v_xd_dup)));
            *(HVX_Vector*)out32 = Q6_Vsf_equals_Vqf32(vprod);

            float s0 = 0.0f, s1 = 0.0f;
            for (uint32_t k = 0; k < 16u; ++k) {
                s0 += out32[k];
                s1 += out32[16u + k];
            }
            y[r] = s0;
            y[r + 1u] = s1;
        }
        r0 = r;
    }
#else
    (void)x_p0; (void)x_p1; (void)x_p2; (void)x_p3;
#endif

    for (uint32_t r = r0; r < r1; ++r) {
#if defined(__HVX__)
        if (((r - r0) & 7u) == 0u && (r + 8u) < r1) {
            const uint32_t rem_r = r1 - (r + 8u);
            const uint32_t pref = (rem_r < 8u) ? rem_r : 8u;
            const size_t base_p = (size_t)block_offset + (size_t)(r + 8u) * n_blocks;
            hvx_l2fetch_linear(q_hi + base_p * 8u, pref * n_blocks * 8u);
            if (!is_2bit) hvx_l2fetch_linear(q_lo + base_p * 8u, pref * n_blocks * 8u);
            hvx_l2fetch_linear(scales_f16 + base_p, pref * n_blocks * 2u);
        }
#endif
        const size_t row_blk = (size_t)block_offset + (size_t)r * n_blocks;
        float sum = 0.0f;
        uint32_t b = 0;

#if defined(__HVX__)
        if (n_blocks >= 32u) {
            HVX_Vector vsum_qf = Q6_V_vsplat_R(0);
            for (; b + 64u <= n_blocks; b += 64u) {
                const size_t gb0 = row_blk + b;
                const HVX_VectorPair wf = Q6_Wsf_vcvt_Vhf(hvx_load_u(scales_f16 + gb0));
                const HVX_VectorPair sc_lh = Q6_W_vshuff_VVR(Q6_V_hi_W(wf), Q6_V_lo_W(wf), -4);

                const HVX_Vector a0 = hvx_bs_16blk_acc(
                    q_hi, q_lo, gb0,
                    hvx_load_u(x_p0 + b * 8u), hvx_load_u(x_p1 + b * 8u),
                    hvx_load_u(x_p2 + b * 8u), hvx_load_u(x_p3 + b * 8u),
                    mask_03, mask_0c, mask_18, bias_8, bias_13, is_2bit);
                const HVX_Vector a1 = hvx_bs_16blk_acc(
                    q_hi, q_lo, gb0 + 16u,
                    hvx_load_u(x_p0 + (b + 16u) * 8u), hvx_load_u(x_p1 + (b + 16u) * 8u),
                    hvx_load_u(x_p2 + (b + 16u) * 8u), hvx_load_u(x_p3 + (b + 16u) * 8u),
                    mask_03, mask_0c, mask_18, bias_8, bias_13, is_2bit);
                const HVX_VectorPair dw0 = Q6_W_vdeal_VVR(a1, a0, -4);
                const HVX_Vector dots0 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(dw0), Q6_V_hi_W(dw0));
                const HVX_Vector sd0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(sc_lh), hvx_load_u(x_d + b)));
                vsum_qf = Q6_Vqf32_vadd_Vqf32Vqf32(vsum_qf, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(dots0), sd0));

                const HVX_Vector a2 = hvx_bs_16blk_acc(
                    q_hi, q_lo, gb0 + 32u,
                    hvx_load_u(x_p0 + (b + 32u) * 8u), hvx_load_u(x_p1 + (b + 32u) * 8u),
                    hvx_load_u(x_p2 + (b + 32u) * 8u), hvx_load_u(x_p3 + (b + 32u) * 8u),
                    mask_03, mask_0c, mask_18, bias_8, bias_13, is_2bit);
                const HVX_Vector a3 = hvx_bs_16blk_acc(
                    q_hi, q_lo, gb0 + 48u,
                    hvx_load_u(x_p0 + (b + 48u) * 8u), hvx_load_u(x_p1 + (b + 48u) * 8u),
                    hvx_load_u(x_p2 + (b + 48u) * 8u), hvx_load_u(x_p3 + (b + 48u) * 8u),
                    mask_03, mask_0c, mask_18, bias_8, bias_13, is_2bit);
                const HVX_VectorPair dw1 = Q6_W_vdeal_VVR(a3, a2, -4);
                const HVX_Vector dots1 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(dw1), Q6_V_hi_W(dw1));
                const HVX_Vector sd1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(sc_lh), hvx_load_u(x_d + b + 32u)));
                vsum_qf = Q6_Vqf32_vadd_Vqf32Vqf32(vsum_qf, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(dots1), sd1));
            }
            for (; b + 32u <= n_blocks; b += 32u) {
                const size_t gb0 = row_blk + b;
                memcpy(sc_tmp, scales_f16 + gb0, 64u);
                const HVX_Vector vsc_raw = *(const HVX_Vector*)sc_tmp;
                const HVX_Vector vsc = Q6_V_lo_W(Q6_Wsf_vcvt_Vhf(Q6_V_lo_W(Q6_W_vshuff_VVR(vsc_raw, vsc_raw, -2))));
                const HVX_Vector a0 = hvx_bs_16blk_acc(
                    q_hi, q_lo, gb0,
                    hvx_load_u(x_p0 + b * 8u), hvx_load_u(x_p1 + b * 8u),
                    hvx_load_u(x_p2 + b * 8u), hvx_load_u(x_p3 + b * 8u),
                    mask_03, mask_0c, mask_18, bias_8, bias_13, is_2bit);
                const HVX_Vector a1 = hvx_bs_16blk_acc(
                    q_hi, q_lo, gb0 + 16u,
                    hvx_load_u(x_p0 + (b + 16u) * 8u), hvx_load_u(x_p1 + (b + 16u) * 8u),
                    hvx_load_u(x_p2 + (b + 16u) * 8u), hvx_load_u(x_p3 + (b + 16u) * 8u),
                    mask_03, mask_0c, mask_18, bias_8, bias_13, is_2bit);
                const HVX_VectorPair dw = Q6_W_vdeal_VVR(a1, a0, -4);
                const HVX_Vector dots = Q6_Vw_vadd_VwVw(Q6_V_lo_W(dw), Q6_V_hi_W(dw));
                const HVX_Vector sd = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vsc, hvx_load_u(x_d + b)));
                vsum_qf = Q6_Vqf32_vadd_Vqf32Vqf32(vsum_qf, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(dots), sd));
            }
            *(HVX_Vector*)out32 = Q6_Vsf_equals_Vqf32(vsum_qf);
            float vec_sum = 0.0f;
            for (uint32_t k = 0; k < 32u; ++k) vec_sum += out32[k];
            sum += vec_sum * scale_mult;
        }
        for (; b + 16u <= n_blocks; b += 16u) {
            const size_t gb0 = row_blk + b;
            const HVX_Vector acc = hvx_bs_16blk_acc(
                q_hi, q_lo, gb0,
                hvx_load_u(xp_arr[0] + b * 8u), hvx_load_u(xp_arr[1] + b * 8u),
                hvx_load_u(xp_arr[2] + b * 8u), hvx_load_u(xp_arr[3] + b * 8u),
                mask_03, mask_0c, mask_18, bias_8, bias_13, is_2bit);
            *(HVX_Vector*)lanes = acc;

            for (uint32_t k = 0; k < 16u; ++k) {
                const int32_t dot = lanes[2u * k] + lanes[2u * k + 1u];
                const float dw = fast_fp16_to_f32(scales_f16[gb0 + k]);
                sum += (float)dot * (scale_mult * dw * x_d[b + k]);
            }
        }
#endif
        for (; b < n_blocks; ++b) {
            const size_t gb = row_blk + b;
            const uint8_t* hp = q_hi + gb * 8u;
            const uint8_t* lp = is_2bit ? NULL : (q_lo + gb * 8u);
            const int8_t* bx = x_q8_orig + b * 32u;
            int32_t dot = 0;
            for (uint32_t byte_i = 0; byte_i < 8u; ++byte_i) {
                const uint8_t hb = hp[byte_i];
                const uint8_t lb = is_2bit ? 0 : lp[byte_i];
                for (uint32_t sub = 0; sub < 4u; ++sub) {
                    const int hi = (hb >> (sub * 2u)) & 0x03;
                    const int w = is_2bit
                        ? (8 * hi - 13)
                        : (((hi << 2) | ((lb >> (sub * 2u)) & 0x03)) - 8);
                    dot += w * (int32_t)bx[byte_i * 4u + sub];
                }
            }
            const float dw = fast_fp16_to_f32(scales_f16[gb]);
            sum += (float)dot * (scale_mult * dw * x_d[b]);
        }
        y[r] = sum;
    }
}

void q4e_hvx_swiglu_quant_q8(const float* gate,
                             const float* up,
                             float* swiglu_tmp,
                             int8_t* q_out,
                             float* d_out,
                             uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) {
        const float g = gate[i];
        const float silu = (g < -20.0f) ? 0.0f : ((g > 20.0f) ? g : (g / (1.0f + expf(-g))));
        swiglu_tmp[i] = silu * up[i];
    }
    q4e_hvx_quantize_row_q8_0(swiglu_tmp, q_out, d_out, n);
}

void q4e_hvx_weighted_accum(float* y_accum, const float* y_exp, float rw, uint32_t n) {
    uint32_t i = 0;
#if defined(__HVX__)
    int32_t rw_bits = 0;
    memcpy(&rw_bits, &rw, sizeof(rw_bits));
    for (; i + 32u <= n; i += 32u) {
        const HVX_Vector scaled = Q6_Vqf32_vmpy_VsfRsf(hvx_load_u(y_exp + i), rw_bits);
        const HVX_Vector summed = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(scaled, hvx_load_u(y_accum + i)));
        memcpy(y_accum + i, &summed, sizeof(HVX_Vector));
    }
#endif
    for (; i < n; ++i) {
        y_accum[i] += rw * y_exp[i];
    }
}

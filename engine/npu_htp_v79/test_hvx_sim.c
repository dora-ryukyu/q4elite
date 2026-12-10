#include "hvx_kernels.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint16_t f32_to_fp16(float x) {
    uint32_t u = 0;
    memcpy(&u, &x, sizeof(u));
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x007FFFFFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

static float ref_fp16_to_f32(uint16_t h_bits) {
    const uint32_t sign = ((uint32_t)h_bits & 0x8000u) << 16;
    const uint32_t exp = (h_bits >> 10) & 0x1Fu;
    const uint32_t mant = h_bits & 0x03FFu;
    uint32_t f_bits = (exp == 0) ? sign : (sign | ((exp + 112u) << 23) | (mant << 13));
    float out = 0.0f;
    memcpy(&out, &f_bits, sizeof(out));
    return out;
}

static float cos_sim(const float* a, const float* b, uint32_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        dot += (double)a[i] * (double)b[i];
        na += (double)a[i] * (double)a[i];
        nb += (double)b[i] * (double)b[i];
    }
    return (float)(dot / (sqrt(na) * sqrt(nb) + 1e-12));
}

static uint32_t xorshift32(uint32_t* s) {
    uint32_t x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    return x;
}

static uint8_t w_q8[64 * 600 * 34];
static int8_t  x_q8[2048];
static float   x_d[64];
static int8_t  x_even[2048] __attribute__((aligned(128)));
static int8_t  x_odd[2048]  __attribute__((aligned(128)));
static int8_t  x_p0[2048]   __attribute__((aligned(128)));
static int8_t  x_p1[2048]   __attribute__((aligned(128)));
static int8_t  x_p2[2048]   __attribute__((aligned(128)));
static int8_t  x_p3[2048]   __attribute__((aligned(128)));

int main(void) {
    uint32_t seed = 1337u;
    const uint32_t cols = 512; // 16 blocks -> exercises full 4-blk, 8-blk, and 16-blk HVX loops!
    const uint32_t rows = 37;
    const uint32_t nb = cols / 32;

    float x_f32[512];
    for (uint32_t i = 0; i < cols; ++i) {
        x_f32[i] = ((float)(int32_t)(xorshift32(&seed) % 2000u) - 1000.0f) * 0.002f;
    }
    q4e_hvx_quantize_row_q8_0(x_f32, x_q8, x_d, cols);
    q4e_hvx_prepare_q4_x(x_q8, nb, x_even, x_odd);
    q4e_hvx_prepare_bs_x(x_q8, nb, x_p0, x_p1, x_p2, x_p3);

    // 1. Test Q8_0
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t b = 0; b < nb; ++b) {
            uint8_t* blk = w_q8 + (r * nb + b) * 34u;
            uint16_t d = f32_to_fp16(0.01f * (float)((r + b) % 7 + 1));
            memcpy(blk, &d, 2);
            for (uint32_t i = 0; i < 32; ++i) {
                blk[2 + i] = (uint8_t)(int8_t)(((int32_t)(xorshift32(&seed) % 250u)) - 125);
            }
        }
    }
    float y_hvx[64], y_ref[64];
    q4e_hvx_matvec_q8_0_rows(w_q8, x_q8, x_d, y_hvx, 0, rows, cols);
    for (uint32_t r = 0; r < rows; ++r) {
        float s = 0.0f;
        for (uint32_t b = 0; b < nb; ++b) {
            const uint8_t* blk = w_q8 + (r * nb + b) * 34u;
            uint16_t d = 0; memcpy(&d, blk, 2);
            int32_t dot = 0;
            for (uint32_t i = 0; i < 32; ++i) dot += (int32_t)(int8_t)blk[2 + i] * (int32_t)x_q8[b * 32 + i];
            s += (float)dot * ref_fp16_to_f32(d) * x_d[b];
        }
        y_ref[r] = s;
        if (fabsf(y_hvx[r] - y_ref[r]) > 1e-4f) {
            printf("FAIL Q8_0 at r=%u: hvx=%f ref=%f\n", (unsigned)r, y_hvx[r], y_ref[r]);
            return 1;
        }
    }
    printf("[PASS hexagon-sim v79] HVX Q8_0 cos=%.6f (max_diff<=1e-4)\n", cos_sim(y_hvx, y_ref, rows));

    // 2. Test Q4_0 (8-block HVX)
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t b = 0; b < nb; ++b) {
            uint8_t* blk = w_q8 + (r * nb + b) * 18u;
            uint16_t d = f32_to_fp16(0.02f * (float)((r + b) % 5 + 1));
            memcpy(blk, &d, 2);
            for (uint32_t j = 0; j < 16; ++j) {
                blk[2 + j] = (uint8_t)(xorshift32(&seed) & 0xFFu);
            }
        }
    }
    q4e_hvx_matvec_q4_0_rows(w_q8, x_q8, x_even, x_odd, x_d, y_hvx, 0, rows, cols);
    for (uint32_t r = 0; r < rows; ++r) {
        float s = 0.0f;
        for (uint32_t b = 0; b < nb; ++b) {
            const uint8_t* blk = w_q8 + (r * nb + b) * 18u;
            uint16_t d = 0; memcpy(&d, blk, 2);
            int32_t dot = 0;
            for (uint32_t j = 0; j < 16; ++j) {
                uint8_t byte = blk[2 + j];
                dot += ((int32_t)(byte & 0x0Fu) - 8) * x_q8[b * 32 + 2 * j] +
                       ((int32_t)(byte >> 4) - 8) * x_q8[b * 32 + 2 * j + 1];
            }
            s += (float)dot * ref_fp16_to_f32(d) * x_d[b];
        }
        y_ref[r] = s;
        if (fabsf(y_hvx[r] - y_ref[r]) > 1e-4f) {
            printf("FAIL Q4_0 at r=%u: hvx=%f ref=%f\n", (unsigned)r, y_hvx[r], y_ref[r]);
            return 2;
        }
    }
    printf("[PASS hexagon-sim v79] HVX Q4_0 cos=%.6f (max_diff<=1e-4)\n", cos_sim(y_hvx, y_ref, rows));

    // 3. Test Bit-sliced Q4_0 (full 4-bit AND HOBBIT 2-bit, 16-block HVX)
    uint16_t scales[37 * 16];
    uint8_t q_hi[37 * 16 * 8], q_lo[37 * 16 * 8];
    for (uint32_t i = 0; i < 37 * 16; ++i) scales[i] = f32_to_fp16(0.03f * (float)(i % 9 + 1));
    for (uint32_t i = 0; i < 37 * 16 * 8; ++i) {
        q_hi[i] = (uint8_t)(xorshift32(&seed) & 0xFFu);
        q_lo[i] = (uint8_t)(xorshift32(&seed) & 0xFFu);
    }

    for (int is_2bit = 0; is_2bit <= 1; ++is_2bit) {
        q4e_hvx_matvec_bitsliced_rows(scales, q_hi, q_lo, 0, x_q8, x_p0, x_p1, x_p2, x_p3, x_d,
                                      y_hvx, 0, rows, cols, is_2bit);
        for (uint32_t r = 0; r < rows; ++r) {
            float s = 0.0f;
            for (uint32_t b = 0; b < nb; ++b) {
                uint32_t gb = r * nb + b;
                int32_t dot = 0;
                for (uint32_t byte_i = 0; byte_i < 8; ++byte_i) {
                    uint8_t hb = q_hi[gb * 8 + byte_i], lb = q_lo[gb * 8 + byte_i];
                    for (uint32_t sub = 0; sub < 4; ++sub) {
                        int hi = (hb >> (sub * 2)) & 3;
                        int w = is_2bit ? (8 * hi - 13) : (((hi << 2) | ((lb >> (sub * 2)) & 3)) - 8);
                        dot += w * x_q8[b * 32 + byte_i * 4 + sub];
                    }
                }
                s += (float)dot * ((is_2bit ? 0.5f : 1.0f) * ref_fp16_to_f32(scales[gb]) * x_d[b]);
            }
            y_ref[r] = s;
            if (fabsf(y_hvx[r] - y_ref[r]) > 1e-4f) {
                printf("FAIL bitsliced(is_2bit=%d) r=%u: hvx=%f ref=%f\n", is_2bit, (unsigned)r, y_hvx[r], y_ref[r]);
                return 3 + is_2bit;
            }
        }
        printf("[PASS hexagon-sim v79] HVX bit-sliced %s cos=%.6f (max_diff<=1e-4)\n",
               is_2bit ? "HOBBIT-2bit" : "Q4_0-4bit", cos_sim(y_hvx, y_ref, rows));
    }

    // 4. Test Fused SwiGLU + quant + weighted accum (gate=128 -> up -> down -> accum)
    float gate_out[37], up_out[37], tmp[37], down_hvx[37], y_acc[37];
    int8_t inter_q[64];
    float inter_d[2];
    for (uint32_t i = 0; i < 37; ++i) {
        gate_out[i] = y_hvx[i];
        up_out[i] = -0.3f * y_ref[i] + 0.5f;
        y_acc[i] = 1.0f;
    }
    q4e_hvx_swiglu_quant_q8(gate_out, up_out, tmp, inter_q, inter_d, 37);
    for (uint32_t i = 0; i < 37; ++i) down_hvx[i] = (float)inter_q[i] * inter_d[i / 32];
    q4e_hvx_weighted_accum(y_acc, down_hvx, 0.25f, 37);
    for (uint32_t i = 0; i < 37; ++i) {
        float sw_ref = (gate_out[i] / (1.0f + expf(-gate_out[i]))) * up_out[i];
        float tol = 1.1f * inter_d[i / 32] + 1e-4f;
        if (fabsf(down_hvx[i] - sw_ref) > tol || fabsf(y_acc[i] - (1.0f + 0.25f * down_hvx[i])) > 1e-4f) {
            printf("FAIL SwiGLU accum i=%u diff=%f tol=%f\n", (unsigned)i, fabsf(down_hvx[i] - sw_ref), tol);
            return 5;
        }
    }
    printf("[PASS hexagon-sim v79] Fused SwiGLU + Q8 quant + weighted accum verified\n");

    // 5. Test Bit-sliced Q4_0 at cols=2048 (n_blocks=64, 32-blk & 64-blk HVX paths)
    {
        const uint32_t c2 = 2048u;
        const uint32_t nb2 = c2 / 32u;
        const uint32_t r2 = 35u;
        static float    x2_f32[2048];
        static int8_t   x2_q8[2048];
        static float    x2_d[64];
        static int8_t   x2_p0[2048] __attribute__((aligned(128)));
        static int8_t   x2_p1[2048] __attribute__((aligned(128)));
        static int8_t   x2_p2[2048] __attribute__((aligned(128)));
        static int8_t   x2_p3[2048] __attribute__((aligned(128)));
        static uint16_t sc2[35u * 64u];
        static uint8_t  qh2[35u * 64u * 8u];
        static uint8_t  ql2[35u * 64u * 8u];

        for (uint32_t i = 0; i < c2; ++i) {
            x2_f32[i] = ((float)(int32_t)(xorshift32(&seed) % 2000u) - 1000.0f) * 0.002f;
        }
        q4e_hvx_quantize_row_q8_0(x2_f32, x2_q8, x2_d, c2);
        q4e_hvx_prepare_bs_x(x2_q8, nb2, x2_p0, x2_p1, x2_p2, x2_p3);
        for (uint32_t i = 0; i < r2 * nb2; ++i) sc2[i] = f32_to_fp16(0.015f * (float)(i % 11 + 1));
        for (uint32_t i = 0; i < r2 * nb2 * 8u; ++i) {
            qh2[i] = (uint8_t)(xorshift32(&seed) & 0xFFu);
            ql2[i] = (uint8_t)(xorshift32(&seed) & 0xFFu);
        }

        for (int is_2bit = 0; is_2bit <= 1; ++is_2bit) {
            q4e_hvx_matvec_bitsliced_rows(sc2, qh2, ql2, 0, x2_q8, x2_p0, x2_p1, x2_p2, x2_p3, x2_d,
                                          y_hvx, 0, r2, c2, is_2bit);
            for (uint32_t r = 0; r < r2; ++r) {
                float s = 0.0f;
                for (uint32_t b = 0; b < nb2; ++b) {
                    uint32_t gb = r * nb2 + b;
                    int32_t dot = 0;
                    for (uint32_t byte_i = 0; byte_i < 8u; ++byte_i) {
                        uint8_t hb = qh2[gb * 8u + byte_i], lb = ql2[gb * 8u + byte_i];
                        for (uint32_t sub = 0; sub < 4u; ++sub) {
                            int hi = (hb >> (sub * 2u)) & 3;
                            int w = is_2bit ? (8 * hi - 13) : (((hi << 2) | ((lb >> (sub * 2u)) & 3)) - 8);
                            dot += w * x2_q8[b * 32u + byte_i * 4u + sub];
                        }
                    }
                    s += (float)dot * ((is_2bit ? 0.5f : 1.0f) * ref_fp16_to_f32(sc2[gb]) * x2_d[b]);
                }
                y_ref[r] = s;
                if (fabsf(y_hvx[r] - y_ref[r]) > 1e-4f) {
                    printf("FAIL bitsliced cols=2048(is_2bit=%d) r=%u: hvx=%f ref=%f\n",
                           is_2bit, (unsigned)r, y_hvx[r], y_ref[r]);
                    return 6 + is_2bit;
                }
            }
            printf("[PASS hexagon-sim v79] HVX cols=2048 bit-sliced %s cos=%.6f (max_diff<=1e-4)\n",
                   is_2bit ? "HOBBIT-2bit" : "Q4_0-4bit", cos_sim(y_hvx, y_ref, r2));
        }
    }

    printf("ALL HEXAGON v79 HVX SIMULATOR TESTS PASSED!\n");
    return 0;
}

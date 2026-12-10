#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Register a 65,536-entry VTCM lookup table mapping uint16 IEEE-754 half bits -> float32.
void q4e_hvx_set_fp16_lut(const float* lut_65536);

// Quantize float32 row into Q8_0 (blocks of 32: int8[32] q_out, float32 d_out).
void q4e_hvx_quantize_row_q8_0(const float* x, int8_t* q_out, float* d_out, uint32_t cols);

// Prepare 8-block Q4_0 deinterleaved activation buffers (128-byte aligned output buffers recommended).
void q4e_hvx_prepare_q4_x(const int8_t* x_q8, uint32_t n_blocks, int8_t* x_even, int8_t* x_odd);

// Prepare 16-block bit-sliced 4-phase activation buffers (128-byte aligned output buffers recommended).
void q4e_hvx_prepare_bs_x(const int8_t* x_q8, uint32_t n_blocks,
                          int8_t* x_p0, int8_t* x_p1, int8_t* x_p2, int8_t* x_p3);

// Compute y[r0 .. r1-1] for Q8_0 weight matrix [rows, cols]. x_q8 padded to 128B multiple.
void q4e_hvx_matvec_q8_0_rows(const uint8_t* w,
                              const int8_t* x_q8,
                              const float* x_d,
                              float* y,
                              uint32_t r0,
                              uint32_t r1,
                              uint32_t cols);

// Compute y[r0 .. r1-1] for Q4_0 weight matrix [rows, cols] using pre-deinterleaved x_even/x_odd.
void q4e_hvx_matvec_q4_0_rows(const uint8_t* w,
                              const int8_t* x_q8_orig,
                              const int8_t* x_even,
                              const int8_t* x_odd,
                              const float* x_d,
                              float* y,
                              uint32_t r0,
                              uint32_t r1,
                              uint32_t cols);

// Compute y[r0 .. r1-1] for bit-sliced Q4_0 (or HOBBIT 2-bit when is_2bit != 0) weights.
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
                                   int is_2bit);

// Fused SiLU(gate[i]) * up[i] followed by Q8_0 quantization inside VTCM scratchpad.
void q4e_hvx_swiglu_quant_q8(const float* gate,
                             const float* up,
                             float* swiglu_tmp,
                             int8_t* q_out,
                             float* d_out,
                             uint32_t n);

// Accumulate y_accum[i] += rw * y_exp[i] for i in [0, n).
void q4e_hvx_weighted_accum(float* y_accum, const float* y_exp, float rw, uint32_t n);

#ifdef __cplusplus
}
#endif

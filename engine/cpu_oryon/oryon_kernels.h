#pragma once

#include "thread_pool.h"
#include "../common/q4e_format.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace q4e {

void quantize_row_q8_0(const float* x, int8_t* q_out, float* d_out, size_t cols);
void quantize_f32_to_q4_0(const float* src, uint8_t* dst, size_t rows, size_t cols);

struct MatvecTask {
    DType dtype = DType::F32;
    const void* w = nullptr;
    float* y = nullptr;
    size_t rows = 0;
};

void matvec(ThreadPool& pool, DType dtype, const void* w,
            const float* x, const int8_t* x_q8, const float* x_d,
            float* y, size_t rows, size_t cols);

void matvec_multi(ThreadPool& pool, const MatvecTask* tasks, size_t n_tasks,
                  const float* x, const int8_t* x_q8, const float* x_d, size_t cols);

void matvec_f32(ThreadPool& pool, const float* w, const float* x,
                float* y, size_t rows, size_t cols);

void matvec_q8_0(ThreadPool& pool, const uint8_t* w,
                 const int8_t* x_q8, const float* x_d,
                 float* y, size_t rows, size_t cols);

void matvec_q4_0(ThreadPool& pool, const uint8_t* w,
                 const int8_t* x_q8, const float* x_d,
                 float* y, size_t rows, size_t cols);

void matvec_q6_0(ThreadPool& pool, const uint8_t* w,
                 const int8_t* x_q8, const float* x_d,
                 float* y, size_t rows, size_t cols);

void matmul(ThreadPool& pool, DType dtype, const void* w,
            const float* x, size_t x_stride,
            const int8_t* x_q8, const float* x_d,
            size_t x_q8_stride, size_t x_d_stride,
            float* y, size_t M, size_t rows, size_t cols);

void matmul_f32(ThreadPool& pool, const float* w,
                const float* x, size_t x_stride,
                float* y, size_t M, size_t rows, size_t cols);

void matmul_q8_0(ThreadPool& pool, const uint8_t* w,
                 const int8_t* x_q8, const float* x_d,
                 size_t x_q8_stride, size_t x_d_stride,
                 float* y, size_t M, size_t rows, size_t cols);

void matmul_q4_0(ThreadPool& pool, const uint8_t* w,
                 const int8_t* x_q8, const float* x_d,
                 size_t x_q8_stride, size_t x_d_stride,
                 float* y, size_t M, size_t rows, size_t cols);

void matmul_q6_0(ThreadPool& pool, const uint8_t* w,
                 const int8_t* x_q8, const float* x_d,
                 size_t x_q8_stride, size_t x_d_stride,
                 float* y, size_t M, size_t rows, size_t cols);

void matvec_q4_0_bitsliced_full(ThreadPool& pool,
                                const uint16_t* scales_f16,
                                const uint8_t* q_hi,
                                const uint8_t* q_lo,
                                size_t block_offset,
                                const int8_t* x_q8,
                                const float* x_d,
                                float* y,
                                size_t rows,
                                size_t cols);

void matvec_q4_0_bitsliced_2bit(ThreadPool& pool,
                                const uint16_t* scales_f16,
                                const uint8_t* q_hi,
                                size_t block_offset,
                                const int8_t* x_q8,
                                const float* x_d,
                                float* y,
                                size_t rows,
                                size_t cols);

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
                                        size_t cols);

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
                                        size_t cols);

struct BsXPlanes {
    std::vector<int8_t> storage;
    size_t n_blocks = 0;
    const int8_t* p0 = nullptr;
    const int8_t* p1 = nullptr;
    const int8_t* p2 = nullptr;
    const int8_t* p3 = nullptr;
};

void prepare_bitsliced_x_planes(const int8_t* x_q8, size_t cols, BsXPlanes& out);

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
                                             size_t cols);

// Batched GEMM (i8mm vmmlaq_s32 2x2 tiles on SM8750, SDOT/scalar fallback for tail) for Strata prefill.
// x_q8 layout: [M, x_q8_stride], x_d layout: [M, x_d_stride], y layout: [M, rows].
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
                                size_t cols);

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
                                size_t cols);

void dequant_q8_row(const uint8_t* row_ptr, float* out, size_t width);
void dequant_bf16_row(const uint8_t* row_ptr, float* out, size_t width);

void rms_norm(const float* x, const float* w, float* y,
              size_t n, float eps, bool zero_centered);

void l2_norm_inplace(float* x, size_t n, float eps);

// Applies partial NeoX split-half RoPE to the first rot_dim elements of vec.
void apply_partial_rope_neox(float* vec, size_t rot_dim, int pos, float theta);

float fast_sigmoid(float x);
float fast_silu(float x);
float fast_softplus(float x);
void softmax_inplace(float* x, size_t n);

void silu_mul_inplace(float* gate, const float* up, size_t n);
void mul_sigmoid_inplace(float* y, const float* gate, size_t n);
void silu_inplace(float* x, size_t n);
void hc_mix_gate_accum(const float* xn, const float* gate, float* mixed_out, size_t hc, size_t H);
float verify_neon_exp_max_rel_err();

} // namespace q4e

#include "q4e_htp.h"
#include "hvx_kernels.h"

#include <AEEStdDef.h>
#include <AEEStdErr.h>
#include <HAP_compute_res.h>
#include <HAP_power.h>
#include <HAP_vtcm_mgr.h>
#include <qurt.h>
#include <qurt_hvx.h>
#include <qurt_memory.h>
#include <qurt_thread.h>
#include <qurt_anysignal.h>

#include <stdlib.h>
#include <string.h>

#pragma weak HAP_power_set
#pragma weak HAP_power_destroy_client
#pragma weak HAP_query_avail_VTCM

#define Q4E_MAX_DSP_THREADS 6
#define Q4E_WORKER_STACK_SZ (16 * 1024)
#define Q4E_SIG_WORK   0x1u
#define Q4E_SIG_EXIT   0x2u
#define Q4E_SIG_UNLOCK 0x4u
#define Q4E_SIG_DONE   0x1u

enum {
    JOB_NONE = 0,
    JOB_MATVEC_Q8,
    JOB_MATVEC_Q4,
    JOB_MATVEC_BS,
    JOB_MATVEC_BS_GATE_UP
};

typedef struct {
    int op;
    const uint8_t* w;
    const uint16_t* scales_f16;
    const uint8_t* q_hi;
    const uint8_t* q_lo;
    uint32_t block_offset;
    uint32_t block_offset2;
    const int8_t* x_q8_orig;
    const int8_t* x_a;
    const int8_t* x_b;
    const int8_t* x_c;
    const int8_t* x_d4;
    const float* x_d;
    float* y;
    float* y2;
    uint32_t rows;
    uint32_t half_rows;
    uint32_t cols;
    int is_2bit;
} DispatchJob;

typedef struct SessionState {
    int initialized;
    int num_threads;
    int hvx_locked_mode;

    // Power & Compute Resource / VTCM
    int has_power_ctx;
    unsigned int vtcm_ctx;
    void* vtcm_base;
    uint32_t vtcm_bytes;
    int vtcm_is_heap;

    // 128B-aligned VTCM/scratchpad buffers (max hidden/d_ff up to 16384 elements)
    int8_t*  x_q8;
    float*   x_d;
    int8_t*  x_even;
    int8_t*  x_odd;
    int8_t*  x_p0;
    int8_t*  x_p1;
    int8_t*  x_p2;
    int8_t*  x_p3;
    int8_t*  inter_q8;
    float*   inter_d;
    int8_t*  i_p0;
    int8_t*  i_p1;
    int8_t*  i_p2;
    int8_t*  i_p3;
    float*   gate_out;
    float*   up_out;
    float*   swiglu_tmp;
    float*   y_exp;
    float*   y_acc;
    float*   fp16_lut;
    uint32_t max_cols;

    // Persistent QuRT worker pool
    int num_workers;
    qurt_thread_t threads[Q4E_MAX_DSP_THREADS];
    void* stacks[Q4E_MAX_DSP_THREADS];
    qurt_anysignal_t sig_start[Q4E_MAX_DSP_THREADS];
    qurt_anysignal_t sig_done;
    volatile int pending;
    DispatchJob job;
} SessionState;

typedef struct {
    SessionState* st;
    int tid;
} WorkerArg;

static WorkerArg g_worker_args[Q4E_MAX_DSP_THREADS];

static void execute_job_slice(const DispatchJob* j, uint32_t r0, uint32_t r1) {
    if (r0 >= r1) return;
    switch (j->op) {
        case JOB_MATVEC_Q8:
            q4e_hvx_matvec_q8_0_rows(j->w, j->x_q8_orig, j->x_d, j->y, r0, r1, j->cols);
            break;
        case JOB_MATVEC_Q4:
            q4e_hvx_matvec_q4_0_rows(j->w, j->x_q8_orig, j->x_a, j->x_b, j->x_d, j->y, r0, r1, j->cols);
            break;
        case JOB_MATVEC_BS:
            q4e_hvx_matvec_bitsliced_rows(j->scales_f16, j->q_hi, j->q_lo, j->block_offset,
                                          j->x_q8_orig, j->x_a, j->x_b, j->x_c, j->x_d4, j->x_d,
                                          j->y, r0, r1, j->cols, j->is_2bit);
            break;
        case JOB_MATVEC_BS_GATE_UP: {
            const uint32_t mid = j->half_rows;
            if (r0 < mid) {
                const uint32_t g1 = (r1 < mid) ? r1 : mid;
                q4e_hvx_matvec_bitsliced_rows(j->scales_f16, j->q_hi, j->q_lo, j->block_offset,
                                              j->x_q8_orig, j->x_a, j->x_b, j->x_c, j->x_d4, j->x_d,
                                              j->y, r0, g1, j->cols, j->is_2bit);
            }
            if (r1 > mid) {
                const uint32_t u0 = (r0 > mid) ? (r0 - mid) : 0u;
                const uint32_t u1 = r1 - mid;
                q4e_hvx_matvec_bitsliced_rows(j->scales_f16, j->q_hi, j->q_lo, j->block_offset2,
                                              j->x_q8_orig, j->x_a, j->x_b, j->x_c, j->x_d4, j->x_d,
                                              j->y2, u0, u1, j->cols, j->is_2bit);
            }
            break;
        }
        default:
            break;
    }
}

static void worker_entry(void* raw_arg) {
    WorkerArg* arg = (WorkerArg*)raw_arg;
    SessionState* st = arg->st;
    const int tid = arg->tid;
    int hvx_locked = 0;

    while (1) {
        unsigned int sigs = qurt_anysignal_wait(&st->sig_start[tid], Q4E_SIG_WORK | Q4E_SIG_EXIT | Q4E_SIG_UNLOCK);
        qurt_anysignal_clear(&st->sig_start[tid], sigs);
        if (sigs & Q4E_SIG_EXIT) {
            if (hvx_locked) {
                qurt_hvx_unlock();
                hvx_locked = 0;
            }
            break;
        }
        if (sigs & Q4E_SIG_WORK) {
            if (!hvx_locked) {
                hvx_locked = (qurt_hvx_lock(QURT_HVX_MODE_128B) == QURT_EOK);
            }
            const uint32_t rows = st->job.rows;
            const uint32_t nth = (uint32_t)st->num_threads;
            const uint32_t r0 = (rows * (uint32_t)tid) / nth;
            const uint32_t r1 = (rows * (uint32_t)(tid + 1)) / nth;
            execute_job_slice(&st->job, r0, r1);

            if (__atomic_sub_fetch(&st->pending, 1, __ATOMIC_ACQ_REL) == 0) {
                qurt_anysignal_set(&st->sig_done, Q4E_SIG_DONE);
            }
        }
        if (sigs & Q4E_SIG_UNLOCK) {
            if (hvx_locked) {
                qurt_hvx_unlock();
                hvx_locked = 0;
            }
            if (__atomic_sub_fetch(&st->pending, 1, __ATOMIC_ACQ_REL) == 0) {
                qurt_anysignal_set(&st->sig_done, Q4E_SIG_DONE);
            }
        }
    }
}

static int hvx_batch_begin(SessionState* st) {
    (void)st;
    return (qurt_hvx_lock(QURT_HVX_MODE_128B) == QURT_EOK);
}

static void hvx_batch_end(SessionState* st, int main_locked) {
    if (main_locked) {
        qurt_hvx_unlock();
    }
    if (st->num_threads > 1 && st->num_workers > 0) {
        qurt_anysignal_clear(&st->sig_done, Q4E_SIG_DONE);
        __atomic_store_n(&st->pending, st->num_workers, __ATOMIC_RELEASE);
        for (int i = 1; i <= st->num_workers; ++i) {
            qurt_anysignal_set(&st->sig_start[i], Q4E_SIG_UNLOCK);
        }
        qurt_anysignal_wait(&st->sig_done, Q4E_SIG_DONE);
        qurt_anysignal_clear(&st->sig_done, Q4E_SIG_DONE);
    }
}

static void dispatch_rows(SessionState* st, const DispatchJob* job) {
    if (st->num_threads <= 1 || st->num_workers <= 0 || job->rows < 8u) {
        execute_job_slice(job, 0, job->rows);
        return;
    }

    st->job = *job;
    qurt_anysignal_clear(&st->sig_done, Q4E_SIG_DONE);
    __atomic_store_n(&st->pending, st->num_workers, __ATOMIC_RELEASE);

    for (int i = 1; i < st->num_threads; ++i) {
        qurt_anysignal_set(&st->sig_start[i], Q4E_SIG_WORK);
    }

    const uint32_t r0 = 0;
    const uint32_t r1 = job->rows / (uint32_t)st->num_threads;
    execute_job_slice(job, r0, r1);

    qurt_anysignal_wait(&st->sig_done, Q4E_SIG_DONE);
    qurt_anysignal_clear(&st->sig_done, Q4E_SIG_DONE);
}

static void destroy_workers(SessionState* st) {
    for (int i = 1; i <= st->num_workers; ++i) {
        qurt_anysignal_set(&st->sig_start[i], Q4E_SIG_EXIT);
    }
    for (int i = 1; i <= st->num_workers; ++i) {
        int status = 0;
        qurt_thread_join(st->threads[i], &status);
        qurt_anysignal_destroy(&st->sig_start[i]);
        free(st->stacks[i]);
        st->stacks[i] = NULL;
    }
    if (st->initialized) {
        qurt_anysignal_destroy(&st->sig_done);
    }
    st->num_workers = 0;
    st->num_threads = 1;
}

static void release_vtcm(SessionState* st) {
    if (st->vtcm_ctx != 0) {
        HAP_compute_res_release(st->vtcm_ctx);
        st->vtcm_ctx = 0;
        st->vtcm_base = NULL;
    }
    if (st->vtcm_is_heap && st->vtcm_base) {
        free(st->vtcm_base);
        st->vtcm_base = NULL;
        st->vtcm_is_heap = 0;
    }
}

static uint8_t* bump_align128(uint8_t** p, size_t bytes) {
    uintptr_t u = ((uintptr_t)(*p) + 127u) & ~(uintptr_t)127u;
    *p = (uint8_t*)(u + ((bytes + 127u) & ~(size_t)127u));
    return (uint8_t*)u;
}

static float dsp_fp16_to_f32(uint16_t h_bits) {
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

static int setup_scratch_in_vtcm(SessionState* st, uint32_t max_cols) {
    st->max_cols = max_cols;
    const size_t nblk = (max_cols + 31u) / 32u;
    const size_t need = 12u * max_cols + 5u * max_cols * sizeof(float) + 2u * nblk * sizeof(float) + 65536u * sizeof(float) + 4096u;
    if (st->vtcm_bytes < need || !st->vtcm_base) return -1;

    uint8_t* ptr = (uint8_t*)st->vtcm_base;
    st->x_q8       = (int8_t*)bump_align128(&ptr, max_cols);
    st->x_d        = (float*)bump_align128(&ptr, nblk * sizeof(float));
    st->x_even     = (int8_t*)bump_align128(&ptr, max_cols);
    st->x_odd      = (int8_t*)bump_align128(&ptr, max_cols);
    st->x_p0       = (int8_t*)bump_align128(&ptr, max_cols);
    st->x_p1       = (int8_t*)bump_align128(&ptr, max_cols);
    st->x_p2       = (int8_t*)bump_align128(&ptr, max_cols);
    st->x_p3       = (int8_t*)bump_align128(&ptr, max_cols);
    st->inter_q8   = (int8_t*)bump_align128(&ptr, max_cols);
    st->inter_d    = (float*)bump_align128(&ptr, nblk * sizeof(float));
    st->i_p0       = (int8_t*)bump_align128(&ptr, max_cols);
    st->i_p1       = (int8_t*)bump_align128(&ptr, max_cols);
    st->i_p2       = (int8_t*)bump_align128(&ptr, max_cols);
    st->i_p3       = (int8_t*)bump_align128(&ptr, max_cols);
    st->gate_out   = (float*)bump_align128(&ptr, max_cols * sizeof(float));
    st->up_out     = (float*)bump_align128(&ptr, max_cols * sizeof(float));
    st->swiglu_tmp = (float*)bump_align128(&ptr, max_cols * sizeof(float));
    st->y_exp      = (float*)bump_align128(&ptr, max_cols * sizeof(float));
    st->y_acc      = (float*)bump_align128(&ptr, max_cols * sizeof(float));
    st->fp16_lut   = (float*)bump_align128(&ptr, 65536u * sizeof(float));
    if ((size_t)(ptr - (uint8_t*)st->vtcm_base) > st->vtcm_bytes) return -1;
    memset(st->vtcm_base, 0, (size_t)(ptr - (uint8_t*)st->vtcm_base));
    return 0;
}

int q4e_htp_open(const char* uri, remote_handle64* h) {
    (void)uri;
    SessionState* st = (SessionState*)calloc(1, sizeof(SessionState));
    if (!st) return AEE_ENOMEMORY;
    st->num_threads = 1;
    *h = (remote_handle64)(uintptr_t)st;
    return AEE_SUCCESS;
}

int q4e_htp_close(remote_handle64 h) {
    SessionState* st = (SessionState*)(uintptr_t)h;
    if (!st) return AEE_SUCCESS;
    q4e_htp_close_session(h);
    free(st);
    return AEE_SUCCESS;
}

AEEResult q4e_htp_init_session(remote_handle64 _h,
                               int num_threads,
                               unsigned int vtcm_req_bytes,
                               unsigned int* out_vtcm_bytes,
                               unsigned int* out_hvx_count) {
    SessionState* st = (SessionState*)(uintptr_t)_h;
    if (!st) return AEE_EBADPARM;
    if (st->initialized) {
        if (out_vtcm_bytes) *out_vtcm_bytes = st->vtcm_bytes;
        if (out_hvx_count) *out_hvx_count = (unsigned int)st->num_threads;
        return AEE_SUCCESS;
    }

    if (num_threads < 1) num_threads = 1;
    if (num_threads > Q4E_MAX_DSP_THREADS) num_threads = Q4E_MAX_DSP_THREADS;

    // 1. Vote Turbo DCVS + HVX power if available
    if (HAP_power_set) {
        HAP_power_request_t req;
        memset(&req, 0, sizeof(req));
        req.type = HAP_power_set_DCVS_v3;
        req.dcvs_v3.set_dcvs_enable = TRUE;
        req.dcvs_v3.dcvs_enable = TRUE;
        req.dcvs_v3.dcvs_option = HAP_DCVS_V2_PERFORMANCE_MODE;
        req.dcvs_v3.set_latency = TRUE;
        req.dcvs_v3.latency = 100;
        req.dcvs_v3.set_core_params = TRUE;
        req.dcvs_v3.core_params.min_corner = HAP_DCVS_VCORNER_TURBO;
        req.dcvs_v3.core_params.max_corner = HAP_DCVS_VCORNER_TURBO;
        req.dcvs_v3.core_params.target_corner = HAP_DCVS_VCORNER_TURBO;
        req.dcvs_v3.set_bus_params = TRUE;
        req.dcvs_v3.bus_params.min_corner = HAP_DCVS_VCORNER_TURBO;
        req.dcvs_v3.bus_params.max_corner = HAP_DCVS_VCORNER_TURBO;
        req.dcvs_v3.bus_params.target_corner = HAP_DCVS_VCORNER_TURBO;
        (void)HAP_power_set((void*)st, &req);

        memset(&req, 0, sizeof(req));
        req.type = HAP_power_set_HVX;
        req.hvx.power_up = TRUE;
        (void)HAP_power_set((void*)st, &req);
        st->has_power_ctx = 1;
    }

    // 2. Acquire VTCM (try requested size -> 4MB -> 1MB -> 1MB -> aligned heap fallback)
    const uint32_t tries[4] = {
        vtcm_req_bytes > 0 ? (uint32_t)vtcm_req_bytes : (8u * 1024u * 1024u),
        4u * 1024u * 1024u,
        1024u * 1024u,
        1024u * 1024u
    };
    for (int t = 0; t < 4; ++t) {
        compute_res_attr_t attr;
        if (HAP_compute_res_attr_init(&attr) != 0) break;
        if (HAP_compute_res_attr_set_vtcm_param(&attr, tries[t], 0) != 0) continue;
        unsigned int ctx = HAP_compute_res_acquire(&attr, 50000);
        if (ctx != 0) {
            void* ptr = HAP_compute_res_attr_get_vtcm_ptr(&attr);
            if (ptr) {
                st->vtcm_ctx = ctx;
                st->vtcm_base = ptr;
                st->vtcm_bytes = tries[t];
                st->vtcm_is_heap = 0;
                break;
            }
            HAP_compute_res_release(ctx);
        }
    }
    if (!st->vtcm_base) {
        const uint32_t fallback_sz = 1024u * 1024u;
        st->vtcm_base = memalign(128, fallback_sz);
        if (!st->vtcm_base) return AEE_ENOMEMORY;
        st->vtcm_bytes = fallback_sz;
        st->vtcm_is_heap = 1;
    }
    if (setup_scratch_in_vtcm(st, 8192u) != 0) {
        release_vtcm(st);
        return AEE_ENOMEMORY;
    }
    for (uint32_t i = 0; i < 65536u; ++i) {
        st->fp16_lut[i] = dsp_fp16_to_f32((uint16_t)i);
    }
    q4e_hvx_set_fp16_lut(st->fp16_lut);

    // 3. Launch persistent QuRT worker threads
    qurt_anysignal_init(&st->sig_done);
    st->num_threads = num_threads;
    st->num_workers = 0;
    for (int i = 1; i < num_threads; ++i) {
        void* stk = memalign(128, Q4E_WORKER_STACK_SZ);
        if (!stk) break;
        qurt_anysignal_init(&st->sig_start[i]);
        qurt_thread_attr_t tattr;
        qurt_thread_attr_init(&tattr);
        qurt_thread_attr_set_name(&tattr, "q4e_hvx");
        qurt_thread_attr_set_stack_addr(&tattr, stk);
        qurt_thread_attr_set_stack_size(&tattr, Q4E_WORKER_STACK_SZ);
        qurt_thread_attr_set_priority(&tattr, 64);
        g_worker_args[i].st = st;
        g_worker_args[i].tid = i;
        if (qurt_thread_create(&st->threads[i], &tattr, worker_entry, &g_worker_args[i]) != QURT_EOK) {
            qurt_anysignal_destroy(&st->sig_start[i]);
            free(stk);
            break;
        }
        st->stacks[i] = stk;
        st->num_workers++;
    }
    st->num_threads = 1 + st->num_workers;
    st->initialized = 1;

    if (out_vtcm_bytes) *out_vtcm_bytes = st->vtcm_bytes;
    if (out_hvx_count) *out_hvx_count = (unsigned int)st->num_threads;
    return AEE_SUCCESS;
}

AEEResult q4e_htp_close_session(remote_handle64 _h) {
    SessionState* st = (SessionState*)(uintptr_t)_h;
    if (!st || !st->initialized) return AEE_SUCCESS;
    destroy_workers(st);
    q4e_hvx_set_fp16_lut(NULL);
    st->fp16_lut = NULL;
    release_vtcm(st);
    if (st->has_power_ctx && HAP_power_destroy_client) {
        HAP_power_destroy_client((void*)st);
        st->has_power_ctx = 0;
    }
    st->initialized = 0;
    return AEE_SUCCESS;
}

AEEResult q4e_htp_selftest(remote_handle64 _h,
                           unsigned int seed,
                           unsigned int* out_checksum,
                           unsigned int* out_arch_ver) {
    SessionState* st = (SessionState*)(uintptr_t)_h;
    if (!st || !st->initialized) return AEE_EBADSTATE;

    const uint32_t cols = 128;
    const uint32_t nb = 4;
    uint16_t scales[4] = {0x3C00u, 0x3C00u, 0x3C00u, 0x3C00u};
    uint8_t q_hi[32], q_lo[32];
    for (uint32_t i = 0; i < 32; ++i) {
        q_hi[i] = (uint8_t)((seed + i * 17u) & 0xFFu);
        q_lo[i] = (uint8_t)((seed + i * 31u) & 0xFFu);
    }
    for (uint32_t i = 0; i < cols; ++i) st->swiglu_tmp[i] = (float)((int32_t)((seed + i) % 13u) - 6) * 0.1f;
    q4e_hvx_quantize_row_q8_0(st->swiglu_tmp, st->x_q8, st->x_d, cols);
    q4e_hvx_prepare_bs_x(st->x_q8, nb, st->x_p0, st->x_p1, st->x_p2, st->x_p3);

    float y = 0.0f;
    int locked = (qurt_hvx_lock(QURT_HVX_MODE_128B) == QURT_EOK);
    q4e_hvx_matvec_bitsliced_rows(scales, q_hi, q_lo, 0, st->x_q8,
                                  st->x_p0, st->x_p1, st->x_p2, st->x_p3,
                                  st->x_d, &y, 0, 1, cols, 0);
    if (locked) qurt_hvx_unlock();

    uint32_t bits = 0;
    memcpy(&bits, &y, 4);
    if (out_checksum) *out_checksum = bits ^ seed;
    if (out_arch_ver) *out_arch_ver = 0x8c79u;
    return AEE_SUCCESS;
}

AEEResult q4e_htp_cache_invalidate_va(remote_handle64 _h,
                                      uint64 dsp_va,
                                      unsigned int size_bytes) {
    (void)_h;
    if (dsp_va == 0 || (dsp_va >> 32) != 0ULL || size_bytes == 0) return AEE_EBADPARM;
    qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)dsp_va, (qurt_size_t)size_bytes,
                         QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
    return AEE_SUCCESS;
}

AEEResult q4e_htp_matvec_q8_0_va(remote_handle64 _h,
                                 uint64 w_dsp_va,
                                 unsigned int rows,
                                 unsigned int cols,
                                 const unsigned char* x_q8,
                                 int x_q8Len,
                                 const float* x_d,
                                 int x_dLen,
                                 float* y,
                                 int yLen) {
    SessionState* st = (SessionState*)(uintptr_t)_h;
    if (!st || !st->initialized || !w_dsp_va || (w_dsp_va >> 32) != 0ULL || cols > st->max_cols) return AEE_EBADPARM;
    const uint32_t nblk = (cols + 31u) / 32u;
    if ((uint32_t)x_q8Len < nblk * 32u || (uint32_t)x_dLen < nblk || (uint32_t)yLen < rows) {
        return AEE_EBADPARM;
    }

    memcpy(st->x_q8, x_q8, nblk * 32u);
    memcpy(st->x_d, x_d, nblk * sizeof(float));

    DispatchJob job;
    memset(&job, 0, sizeof(job));
    job.op = JOB_MATVEC_Q8;
    job.w = (const uint8_t*)(uintptr_t)w_dsp_va;
    job.x_q8_orig = st->x_q8;
    job.x_d = st->x_d;
    job.y = y;
    job.rows = rows;
    job.cols = cols;
    const int main_locked = hvx_batch_begin(st);
    dispatch_rows(st, &job);
    hvx_batch_end(st, main_locked);
    return AEE_SUCCESS;
}

AEEResult q4e_htp_matvec_q4_0_va(remote_handle64 _h,
                                 uint64 w_dsp_va,
                                 unsigned int rows,
                                 unsigned int cols,
                                 const unsigned char* x_q8,
                                 int x_q8Len,
                                 const float* x_d,
                                 int x_dLen,
                                 float* y,
                                 int yLen) {
    SessionState* st = (SessionState*)(uintptr_t)_h;
    if (!st || !st->initialized || !w_dsp_va || (w_dsp_va >> 32) != 0ULL || cols > st->max_cols) return AEE_EBADPARM;
    const uint32_t nblk = (cols + 31u) / 32u;
    if ((uint32_t)x_q8Len < nblk * 32u || (uint32_t)x_dLen < nblk || (uint32_t)yLen < rows) {
        return AEE_EBADPARM;
    }

    memcpy(st->x_q8, x_q8, nblk * 32u);
    memcpy(st->x_d, x_d, nblk * sizeof(float));
    q4e_hvx_prepare_q4_x(st->x_q8, nblk, st->x_even, st->x_odd);

    DispatchJob job;
    memset(&job, 0, sizeof(job));
    job.op = JOB_MATVEC_Q4;
    job.w = (const uint8_t*)(uintptr_t)w_dsp_va;
    job.x_q8_orig = st->x_q8;
    job.x_a = st->x_even;
    job.x_b = st->x_odd;
    job.x_d = st->x_d;
    job.y = y;
    job.rows = rows;
    job.cols = cols;
    const int main_locked = hvx_batch_begin(st);
    dispatch_rows(st, &job);
    hvx_batch_end(st, main_locked);
    return AEE_SUCCESS;
}

static void run_single_expert_vtcm(SessionState* st,
                                   uint64_t exp_dsp_va,
                                   uint32_t slice0_bytes,
                                   uint32_t total_blocks,
                                   uint32_t gate_blocks,
                                   uint32_t up_blocks,
                                   uint32_t hidden,
                                   uint32_t d_ff,
                                   int is_2bit,
                                   float rw,
                                   float* y_accum) {
    const uint8_t* exp_base = (const uint8_t*)(uintptr_t)exp_dsp_va;
    const uint16_t* scales_f16 = (const uint16_t*)exp_base;
    const uint8_t* q_hi = exp_base + (size_t)total_blocks * sizeof(uint16_t);
    const uint8_t* q_lo = is_2bit ? NULL : (exp_base + slice0_bytes);
    const uint32_t nblk_dff = (d_ff + 31u) / 32u;

    DispatchJob j;
    memset(&j, 0, sizeof(j));
    j.op = JOB_MATVEC_BS_GATE_UP;
    j.scales_f16 = scales_f16;
    j.q_hi = q_hi;
    j.q_lo = q_lo;
    j.is_2bit = is_2bit;

    // 1+2. Fused gate_proj + up_proj -> VTCM gate_out & up_out (single QuRT barrier)
    j.block_offset = 0;
    j.block_offset2 = gate_blocks;
    j.x_q8_orig = st->x_q8;
    j.x_a = st->x_p0; j.x_b = st->x_p1; j.x_c = st->x_p2; j.x_d4 = st->x_p3;
    j.x_d = st->x_d;
    j.y = st->gate_out;
    j.y2 = st->up_out;
    j.rows = 2u * d_ff;
    j.half_rows = d_ff;
    j.cols = hidden;
    dispatch_rows(st, &j);

    // 3. Fused SwiGLU + Q8 quant inside VTCM (zero DDR traffic)
    q4e_hvx_swiglu_quant_q8(st->gate_out, st->up_out, st->swiglu_tmp, st->inter_q8, st->inter_d, d_ff);
    q4e_hvx_prepare_bs_x(st->inter_q8, nblk_dff, st->i_p0, st->i_p1, st->i_p2, st->i_p3);

    // 4. down_proj -> VTCM y_exp
    j.op = JOB_MATVEC_BS;
    j.block_offset = gate_blocks + up_blocks;
    j.x_q8_orig = st->inter_q8;
    j.x_a = st->i_p0; j.x_b = st->i_p1; j.x_c = st->i_p2; j.x_d4 = st->i_p3;
    j.x_d = st->inter_d;
    j.y = st->y_exp;
    j.rows = hidden;
    j.cols = d_ff;
    dispatch_rows(st, &j);

    // 5. Weighted accumulate into y_accum
    q4e_hvx_weighted_accum(y_accum, st->y_exp, rw, hidden);
}

static inline void maybe_invalidate_expert_dcache(uint64_t exp_dsp_va,
                                              unsigned int slice0_bytes,
                                              unsigned int total_blocks,
                                              int flags) {
    if ((flags & 2) == 0 || exp_dsp_va == 0) return;
    const int is_2bit = (flags & 1);
    const uint32_t hi_bytes = ((total_blocks * 8u) + 4095u) & ~4095u;
    const uint32_t raw_inv = is_2bit ? slice0_bytes : (slice0_bytes + hi_bytes);
    const uint32_t inv_sz = (raw_inv + 127u) & ~127u;
    if (inv_sz > 0u) {
        qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)exp_dsp_va,
                             (qurt_size_t)inv_sz,
                             QURT_MEM_CACHE_INVALIDATE,
                             QURT_MEM_DCACHE);
    }
}

AEEResult q4e_htp_expert_swiglu_va(remote_handle64 _h,
                                   uint64 exp_dsp_va,
                                   unsigned int slice0_bytes,
                                   unsigned int total_blocks,
                                   unsigned int gate_blocks,
                                   unsigned int up_blocks,
                                   unsigned int down_blocks,
                                   unsigned int hidden,
                                   unsigned int d_ff,
                                   int is_2bit,
                                   const float* x_f32,
                                   int x_f32Len,
                                   float* y_f32,
                                   int y_f32Len) {
    (void)down_blocks;
    SessionState* st = (SessionState*)(uintptr_t)_h;
    if (!st || !st->initialized || !exp_dsp_va || (exp_dsp_va >> 32) != 0ULL ||
        hidden > st->max_cols || d_ff > st->max_cols) {
        return AEE_EBADPARM;
    }
    if ((uint32_t)x_f32Len < hidden || (uint32_t)y_f32Len < hidden) return AEE_EBADPARM;

    const uint32_t nblk_h = (hidden + 31u) / 32u;
    q4e_hvx_quantize_row_q8_0(x_f32, st->x_q8, st->x_d, hidden);
    q4e_hvx_prepare_bs_x(st->x_q8, nblk_h, st->x_p0, st->x_p1, st->x_p2, st->x_p3);
    memset(st->y_acc, 0, hidden * sizeof(float));

    const int main_locked = hvx_batch_begin(st);
    maybe_invalidate_expert_dcache(exp_dsp_va, slice0_bytes, total_blocks, is_2bit);
    run_single_expert_vtcm(st, exp_dsp_va, slice0_bytes, total_blocks,
                           gate_blocks, up_blocks, hidden, d_ff, is_2bit & 1, 1.0f, st->y_acc);
    hvx_batch_end(st, main_locked);
    memcpy(y_f32, st->y_acc, hidden * sizeof(float));
    return AEE_SUCCESS;
}

AEEResult q4e_htp_experts_swiglu_batch_va(remote_handle64 _h,
                                          const uint64* exp_dsp_vas,
                                          int exp_dsp_vasLen,
                                          const float* router_weights,
                                          int router_weightsLen,
                                          const int* is_2bit_flags,
                                          int is_2bit_flagsLen,
                                          unsigned int slice0_bytes,
                                          unsigned int total_blocks,
                                          unsigned int gate_blocks,
                                          unsigned int up_blocks,
                                          unsigned int down_blocks,
                                          unsigned int hidden,
                                          unsigned int d_ff,
                                          const float* x_f32,
                                          int x_f32Len,
                                          float* y_accum_f32,
                                          int y_accum_f32Len) {
    (void)down_blocks;
    SessionState* st = (SessionState*)(uintptr_t)_h;
    if (!st || !st->initialized || hidden > st->max_cols || d_ff > st->max_cols) {
        return AEE_EBADPARM;
    }
    if (exp_dsp_vasLen <= 0 || router_weightsLen < exp_dsp_vasLen ||
        is_2bit_flagsLen < exp_dsp_vasLen ||
        (uint32_t)x_f32Len < hidden || (uint32_t)y_accum_f32Len < hidden) {
        return AEE_EBADPARM;
    }
    for (int i = 0; i < exp_dsp_vasLen; ++i) {
        if ((exp_dsp_vas[i] >> 32) != 0ULL) return AEE_EBADPARM;
    }

    const uint32_t nblk_h = (hidden + 31u) / 32u;
    q4e_hvx_quantize_row_q8_0(x_f32, st->x_q8, st->x_d, hidden);
    q4e_hvx_prepare_bs_x(st->x_q8, nblk_h, st->x_p0, st->x_p1, st->x_p2, st->x_p3);
    memset(st->y_acc, 0, hidden * sizeof(float));

    const int main_locked = hvx_batch_begin(st);
    for (int i = 0; i < exp_dsp_vasLen; ++i) {
        if (exp_dsp_vas[i] == 0) continue;
        const int fl = is_2bit_flags[i];
        maybe_invalidate_expert_dcache(exp_dsp_vas[i], slice0_bytes, total_blocks, fl);
        run_single_expert_vtcm(st, exp_dsp_vas[i], slice0_bytes, total_blocks,
                               gate_blocks, up_blocks, hidden, d_ff,
                               fl & 1, router_weights[i], st->y_acc);
    }
    hvx_batch_end(st, main_locked);

    memcpy(y_accum_f32, st->y_acc, hidden * sizeof(float));
    return AEE_SUCCESS;
}

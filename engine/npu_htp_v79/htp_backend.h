#pragma once

#include "../cpu_oryon/thread_pool.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <future>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace q4e {

struct HtpTelemetry {
    bool active = false;
    uint32_t vtcm_bytes = 0;
    uint32_t hvx_threads = 0;
    uint64_t mapped_va_bytes = 0;
    uint64_t expert_calls = 0;
    uint64_t expert_batches = 0;
    uint64_t lm_head_calls = 0;
    uint64_t cache_invalidates = 0;
    double compute_ms = 0.0;
};

class HtpBackend {
public:
    HtpBackend() = default;
    ~HtpBackend();

    HtpBackend(const HtpBackend&) = delete;
    HtpBackend& operator=(const HtpBackend&) = delete;

    bool init(size_t dsp_va_budget_mb,
              int num_hvx_threads = 4,
              const std::string& extra_skel_dir = "");
    void shutdown();

    bool ready() const noexcept { return ready_.load(std::memory_order_acquire); }
    const std::string& last_error() const noexcept { return last_error_; }

    // DmaArena slab allocation for ExpertCache (capped by dsp_va_budget_mb <= 2560 MB)
    bool alloc_slot(size_t bytes, void*& host_out, uint64_t& dsp_va_out);
    void free_slot(void* host_ptr, uint64_t dsp_va);

    // Allocates dedicated FastRPC DMA slab, copies src[0..bytes), and syncs to DSP
    bool alloc_static_buffer(const void* src, size_t bytes, void*& host_out, uint64_t& dsp_va_out);

    // Cleans host CPU D-cache lines for DMA-BUF without taking rpc_mu_ or issuing an RPC
    void clean_host_dcache(const void* host_ptr, size_t bytes);

    // Flushes host CPU writes on DMA-BUF and invalidates CDSP D-cache for dsp_va
    void sync_to_dsp(void* host_ptr, uint64_t dsp_va, size_t bytes);

    bool run_selftest(uint32_t& checksum, uint32_t& arch_ver);

    bool matvec_q8_0(uint64_t w_dsp_va,
                     uint32_t rows,
                     uint32_t cols,
                     const int8_t* x_q8,
                     const float* x_d,
                     float* y);

    bool matvec_q4_0(uint64_t w_dsp_va,
                     uint32_t rows,
                     uint32_t cols,
                     const int8_t* x_q8,
                     const float* x_d,
                     float* y);

    bool run_experts_swiglu_batch(const uint64_t* exp_dsp_vas,
                                  const float* router_weights,
                                  const int32_t* is_2bit_flags,
                                  int count,
                                  uint32_t slice0_bytes,
                                  uint32_t total_blocks,
                                  uint32_t gate_blocks,
                                  uint32_t up_blocks,
                                  uint32_t down_blocks,
                                  uint32_t hidden,
                                  uint32_t d_ff,
                                  const float* x_f32,
                                  float* y_accum_f32);

    void submit_experts_batch_async(std::vector<uint64_t> exp_dsp_vas,
                                    std::vector<float> router_weights,
                                    std::vector<int32_t> is_2bit_flags,
                                    uint32_t slice0_bytes,
                                    uint32_t total_blocks,
                                    uint32_t gate_blocks,
                                    uint32_t up_blocks,
                                    uint32_t down_blocks,
                                    uint32_t hidden,
                                    uint32_t d_ff,
                                    std::vector<float> x_f32,
                                    float* y_accum_f32);

    bool wait_experts_batch_async();

    HtpTelemetry telemetry() const;
    void reset_telemetry();

    static bool run_full_parity_test(ThreadPool& cpu_pool, size_t dsp_va_budget_mb = 512);

private:
    struct DmaSlab {
        void* host_base = nullptr;
        uint64_t dsp_va_base = 0;
        size_t capacity = 0;
        size_t offset = 0;
        int fd = -1;
        bool used_mem_map = false;
        bool dedicated_static = false;
    };

    struct AsyncBatchJob {
        std::vector<uint64_t> exp_dsp_vas;
        std::vector<float> router_weights;
        std::vector<int32_t> is_2bit_flags;
        uint32_t slice0_bytes = 0;
        uint32_t total_blocks = 0;
        uint32_t gate_blocks = 0;
        uint32_t up_blocks = 0;
        uint32_t down_blocks = 0;
        uint32_t hidden = 0;
        uint32_t d_ff = 0;
        std::vector<float> x_f32;
        float* y_accum_f32 = nullptr;
        std::promise<bool> promise;
    };

    DmaSlab* alloc_slab_locked(size_t slab_bytes, bool dedicated_static);
    void async_worker_loop();

    std::atomic<bool> ready_{false};
    uint64_t handle_ = 0;
    uint32_t vtcm_bytes_ = 0;
    uint32_t hvx_threads_ = 0;
    std::string last_error_;

    size_t va_budget_bytes_ = 0;
    size_t mapped_bytes_ = 0;
    mutable std::mutex arena_mu_;
    std::vector<DmaSlab> slabs_;

    mutable std::mutex rpc_mu_;

    std::mutex async_mu_;
    std::condition_variable async_cv_;
    std::deque<AsyncBatchJob> async_queue_;
    bool async_stop_ = false;
    std::thread async_worker_;
    std::future<bool> inflight_future_;
    bool has_inflight_ = false;

    mutable std::mutex telem_mu_;
    HtpTelemetry telem_{};
};

} // namespace q4e

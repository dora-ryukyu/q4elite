#pragma once

#include "../common/q4e_format.h"
#include "io_pool.h"

#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace q4e {

struct DmaBufferHooks {
    std::function<bool(size_t bytes, void*& host_out, uint64_t& dsp_va_out)> alloc;
    std::function<void(void* host_ptr, uint64_t dsp_va)> free;
    std::function<void(void* host_ptr, uint64_t dsp_va, size_t bytes)> sync_to_dsp;
};

struct ExpertView {
    const uint16_t* scales_f16  = nullptr;
    const uint8_t*  q_hi        = nullptr;
    const uint8_t*  q_lo        = nullptr; // nullptr if HOBBIT 2-bit only
    const void*     host_ptr    = nullptr;
    uint64_t        dsp_va      = 0;       // non-zero when backed by CDSP-mapped rpcmem DMA-BUF
    size_t          rd_bytes    = 0;
    uint64_t        key         = UINT64_MAX;
    int32_t         slot_idx    = -1;      // >= 0 when in S3-FIFO RAM slot
    int32_t         bypass_idx  = -1;      // >= 0 when in Bypass DMA slot
    bool            is_2bit     = false;
    bool            dsp_dirty   = false;   // true until host D-cache cleaned + DSP D-cache invalidated
    uint32_t        gate_blocks = 0;
    uint32_t        up_blocks   = 0;
    uint32_t        down_blocks = 0;
};

struct ExpertCacheTelemetry {
    uint64_t total_acquires    = 0;
    uint64_t cache_hits        = 0;
    uint64_t prefetch_hits     = 0;
    uint64_t misses_full_q4    = 0;
    uint64_t misses_hobbit_2b  = 0;
    uint64_t ssd_bytes_read    = 0;
    double   ssd_wait_ms       = 0.0;
    // Wait breakdown (added for Phase 5 I/O analysis)
    double   speculative_wait_ms   = 0.0;  // lookahead bypass wait
    uint64_t speculative_wait_cnt  = 0;
    double   demand_async_wait_ms  = 0.0;  // prepare_demand_expert wait
    uint64_t demand_async_wait_cnt = 0;
    double   sync_pread_wait_ms    = 0.0;  // inline pread_exact (slot / bypass miss)
    uint64_t sync_pread_cnt        = 0;
    double   promote_memcpy_ms     = 0.0;  // RAM bypass -> DMA slot promotion copy
};

// S3-FIFO (Main 85% / Probation 15%) + TinyLFU admission + 16 Fixed Bypass DMA slots + HOBBIT 2-bit miss loader.
class ExpertCache {
public:
    explicit ExpertCache(IoPool& io_pool, size_t cache_mb = 4096, size_t bypass_slots = 16);
    ~ExpertCache();

    bool open(const std::string& path, DmaBufferHooks dma = {}, bool bypass_use_dma = true);

    // Cap the number of cache slots that are backed by CDSP-mapped DMA. Slots beyond
    // the cap are allocated as plain host RAM (dsp_va == 0) and simply run on the CPU,
    // which lets the cache grow past the finite FastRPC VA window. 0 = no cap.
    void set_dma_slot_budget_mb(size_t mb) noexcept { dma_slot_budget_mb_ = mb; }

    const Q4ECommonHeader& common_header() const noexcept { return common_; }
    const Q4EExpertsHeader& experts_header() const noexcept { return hdr_; }

    bool is_cached(uint32_t layer, uint32_t expert_id) const;

    // Lookahead prefetch: reads cold experts asynchronously into Bypass DMA slots (low I/O priority).
    void prefetch_experts_async(uint32_t layer,
                                const std::vector<uint32_t>& expert_ids,
                                const std::vector<bool>& hobbit_2bit_flags);

    // High-priority demand prefetch for current-layer misses. Returns estimated remaining SSD bytes in flight.
    size_t prepare_demand_expert(uint32_t layer,
                                 uint32_t expert_id,
                                 float router_weight,
                                 uint32_t rank,
                                 float hobbit_thresh);

    // Cancels queued low-priority speculative prefetches for passed layers <= max_layer.
    void cancel_unpinned_speculative(uint32_t max_layer);

    // Acquires expert view ONLY if currently resident in S3-FIFO RAM cache, pinning its slot until unpin_slot().
    bool acquire_cached_pinned(uint32_t layer, uint32_t expert_id, ExpertView& out_view);
    void pin_slot(int32_t slot_idx);
    void unpin_slot(int32_t slot_idx);
    void clear_dsp_dirty(int32_t slot_idx, int32_t bypass_idx, uint64_t expected_key);

    // Acquires expert view (from RAM cache, pending Bypass prefetch, or synchronous O_DIRECT read).
    ExpertView acquire_expert(uint32_t layer,
                              uint32_t expert_id,
                              float router_weight,
                              uint32_t rank,
                              float hobbit_thresh,
                              uint32_t touch_weight = 1);

    const ExpertCacheTelemetry& telemetry() const noexcept { return telem_; }
    void reset_telemetry() noexcept { telem_ = {}; }

private:
    static inline uint64_t make_key(uint32_t layer, uint32_t expert_id) noexcept {
        return (static_cast<uint64_t>(layer) << 32) | expert_id;
    }

    struct Slot {
        void*    buf = nullptr;
        uint64_t dsp_va = 0;
        uint64_t key = UINT64_MAX;
        uint8_t  freq = 0;
        bool     in_main = false;
        bool     dsp_dirty = false;
        uint32_t pin_count = 0;
    };

    struct BypassEntry {
        void* buf = nullptr;
        uint64_t dsp_va = 0;
        uint64_t key = UINT64_MAX;
        size_t rd_bytes = 0;
        bool is_2bit = false;
        bool dsp_dirty = false;
        bool pinned = false;
        bool is_speculative = false;
        std::shared_ptr<IoSingleFuture> fut;
    };

    ExpertView view_from_buffer(const void* buf, uint64_t dsp_va, bool is_2bit) const noexcept;
    size_t find_free_bypass();
    size_t allocate_or_evict_s3fifo();
    void touch_freq_sketch(uint64_t key);
    uint8_t query_freq_sketch(uint64_t key) const;

    IoPool& io_pool_;
    size_t cache_mb_;
    size_t bypass_count_;
    size_t dma_slot_budget_mb_ = 0;
    DmaBufferHooks dma_{};

    int fd_ = -1;
    bool odirect_ = false;
    Q4ECommonHeader common_{};
    Q4EExpertsHeader hdr_{};

    std::vector<Slot> slots_;
    // Indices of slots_ that are currently unused. Kept explicit because slot
    // indices become sparse once eviction starts; deriving a "free index" from
    // slot_map_.size() would hand out an occupied slot.
    std::vector<size_t> free_slots_;
    std::deque<size_t> probation_q_;
    std::deque<size_t> main_q_;
    size_t probation_cap_ = 0;
    size_t main_cap_ = 0;
    std::unordered_map<uint64_t, size_t> slot_map_;

    // TinyLFU 4-bit frequency sketch (16384 counters = 8 KB)
    std::vector<uint8_t> sketch_;
    uint64_t sketch_ops_ = 0;

    std::vector<BypassEntry> bypass_;
    size_t next_bypass_idx_ = 0;

    mutable std::mutex mu_;
    ExpertCacheTelemetry telem_{};
};

} // namespace q4e

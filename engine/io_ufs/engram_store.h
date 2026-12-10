#pragma once

#include "../common/q4e_format.h"
#include "io_pool.h"

#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace q4e {

struct EngramTelemetry {
    uint64_t lookups = 0;
    uint64_t lru_hits = 0;
    uint64_t ssd_reads = 0;
    uint64_t ssd_bytes = 0;
    double   wait_ms = 0.0;
};

class EngramStore {
public:
    EngramStore(IoPool& io_pool, size_t engram_cache_mb = 128, size_t embed_cache_mb = 16);
    ~EngramStore();

    bool open_engram(const std::string& path);
    bool open_embed(const std::string& path);

    bool has_engram() const noexcept { return engram_fd_ >= 0; }
    const Q4EEngramHeader& engram_header() const noexcept { return engram_hdr_; }
    const Q4EEmbedHeader& embed_header() const noexcept { return embed_hdr_; }

    // Computes exact PLE row indices matching llama.cpp qwen4exp.cpp (EOS resets window).
    void compute_ple_rows(const int32_t* tokens, size_t n_tokens,
                          const int32_t* history_tail, size_t history_len,
                          std::vector<uint64_t>& out_rows) const;

    // Launches async O_DIRECT reads for all LRU-missed rows before Layer 0 begins.
    void prefetch_engram_async(const std::vector<uint64_t>& row_ids);

    // Completes prefetch, gathers, dequantizes into out [n_tokens, num_heads * row_dim].
    void wait_and_gather_engram(const std::vector<uint64_t>& row_ids, float* out_f32);

    // Fetches a single token embedding row (checks 16MB LRU, else O_DIRECT read).
    void get_token_embedding(int32_t token_id, float* out_f32);

    const EngramTelemetry& telemetry() const noexcept { return telem_; }
    void reset_telemetry() noexcept { telem_ = {}; }

private:
    struct PendingRead {
        uint64_t row_id;
        uint64_t aligned_off;
        size_t   read_bytes;
        size_t   in_buf_off;
        void*    buf;
    };

    class RawRowLru {
    public:
        void init(size_t max_rows, size_t row_bytes);
        const uint8_t* find_and_touch(uint64_t key);
        void insert(uint64_t key, const uint8_t* data);
    private:
        size_t max_rows_ = 0;
        size_t row_bytes_ = 0;
        std::list<uint64_t> order_;
        struct Entry {
            std::vector<uint8_t> data;
            std::list<uint64_t>::iterator it;
        };
        std::unordered_map<uint64_t, Entry> map_;
    };

    void decode_engram_row(const uint8_t* raw, float* dst) const;

    IoPool& io_pool_;
    size_t engram_cache_mb_;
    size_t embed_cache_mb_;

    int engram_fd_ = -1;
    bool engram_odirect_ = false;
    Q4ECommonHeader engram_common_{};
    Q4EEngramHeader engram_hdr_{};

    int embed_fd_ = -1;
    bool embed_odirect_ = false;
    Q4ECommonHeader embed_common_{};
    Q4EEmbedHeader embed_hdr_{};

    std::mutex cache_mu_;
    RawRowLru engram_lru_;
    RawRowLru embed_lru_;

    std::vector<PendingRead> pending_;
    std::shared_ptr<IoBatchFuture> pending_fut_;
    void* embed_scratch_ = nullptr;

    EngramTelemetry telem_{};
};

} // namespace q4e

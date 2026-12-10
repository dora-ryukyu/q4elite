#include "engram_store.h"
#include "../cpu_oryon/oryon_kernels.h"

#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <unordered_set>

namespace q4e {

void EngramStore::RawRowLru::init(size_t max_rows, size_t row_bytes) {
    max_rows_ = std::max<size_t>(max_rows, 1);
    row_bytes_ = row_bytes;
    order_.clear();
    map_.clear();
}

const uint8_t* EngramStore::RawRowLru::find_and_touch(uint64_t key) {
    auto it = map_.find(key);
    if (it == map_.end()) return nullptr;
    order_.splice(order_.begin(), order_, it->second.it);
    return it->second.data.data();
}

void EngramStore::RawRowLru::insert(uint64_t key, const uint8_t* data) {
    auto it = map_.find(key);
    if (it != map_.end()) {
        std::memcpy(it->second.data.data(), data, row_bytes_);
        order_.splice(order_.begin(), order_, it->second.it);
        return;
    }
    if (map_.size() >= max_rows_) {
        uint64_t evict_k = order_.back();
        order_.pop_back();
        map_.erase(evict_k);
    }
    order_.push_front(key);
    Entry e;
    e.data.assign(data, data + row_bytes_);
    e.it = order_.begin();
    map_.emplace(key, std::move(e));
}

EngramStore::EngramStore(IoPool& io_pool, size_t engram_cache_mb, size_t embed_cache_mb)
    : io_pool_(io_pool), engram_cache_mb_(engram_cache_mb), embed_cache_mb_(embed_cache_mb) {
    embed_scratch_ = alloc_aligned_4k(16384);
}

EngramStore::~EngramStore() {
    if (pending_fut_) pending_fut_->wait();
    for (auto& pr : pending_) free_aligned_4k(pr.buf);
    pending_.clear();
    free_aligned_4k(embed_scratch_);
    if (engram_fd_ >= 0) close(engram_fd_);
    if (embed_fd_ >= 0) close(embed_fd_);
}

bool EngramStore::open_engram(const std::string& path) {
    engram_fd_ = IoPool::open_direct_ro(path.c_str(), &engram_odirect_);
    if (engram_fd_ < 0) return false;

    void* hdr_page = alloc_aligned_4k(kDiskAlign);
    if (!hdr_page) {
        close(engram_fd_);
        engram_fd_ = -1;
        return false;
    }
    const ssize_t nread = IoPool::pread_exact(engram_fd_, hdr_page, kDiskAlign, 0, engram_odirect_);
    const ssize_t min_bytes = static_cast<ssize_t>(sizeof(Q4ECommonHeader) + sizeof(Q4EEngramHeader));
    if (nread < min_bytes) {
        free_aligned_4k(hdr_page);
        close(engram_fd_);
        engram_fd_ = -1;
        return false;
    }
    const uint8_t* p = static_cast<const uint8_t*>(hdr_page);
    std::memcpy(&engram_common_, p, sizeof(engram_common_));
    std::memcpy(&engram_hdr_, p + sizeof(Q4ECommonHeader), sizeof(engram_hdr_));
    free_aligned_4k(hdr_page);

    if (!validate_common_header(engram_common_, FileKind::ENGRAM)) {
        close(engram_fd_);
        engram_fd_ = -1;
        return false;
    }
    const size_t cache_bytes = engram_cache_mb_ * 1024ULL * 1024ULL;
    const size_t max_rows = std::max<size_t>(256, cache_bytes / std::max<uint32_t>(engram_hdr_.row_stride_bytes, 1));
    engram_lru_.init(max_rows, engram_hdr_.row_stride_bytes);
    return true;
}

bool EngramStore::open_embed(const std::string& path) {
    embed_fd_ = IoPool::open_direct_ro(path.c_str(), &embed_odirect_);
    if (embed_fd_ < 0) return false;

    void* hdr_page = alloc_aligned_4k(kDiskAlign);
    if (!hdr_page) {
        close(embed_fd_);
        embed_fd_ = -1;
        return false;
    }
    const ssize_t nread = IoPool::pread_exact(embed_fd_, hdr_page, kDiskAlign, 0, embed_odirect_);
    const ssize_t min_bytes = static_cast<ssize_t>(sizeof(Q4ECommonHeader) + sizeof(Q4EEmbedHeader));
    if (nread < min_bytes) {
        free_aligned_4k(hdr_page);
        close(embed_fd_);
        embed_fd_ = -1;
        return false;
    }
    const uint8_t* p = static_cast<const uint8_t*>(hdr_page);
    std::memcpy(&embed_common_, p, sizeof(embed_common_));
    std::memcpy(&embed_hdr_, p + sizeof(Q4ECommonHeader), sizeof(embed_hdr_));
    free_aligned_4k(hdr_page);

    if (!validate_common_header(embed_common_, FileKind::EMBED)) {
        close(embed_fd_);
        embed_fd_ = -1;
        return false;
    }
    const size_t cache_bytes = embed_cache_mb_ * 1024ULL * 1024ULL;
    const size_t max_rows = std::max<size_t>(128, cache_bytes / std::max<uint32_t>(embed_hdr_.row_stride_bytes, 1));
    embed_lru_.init(max_rows, embed_hdr_.row_stride_bytes);
    return true;
}

void EngramStore::compute_ple_rows(const int32_t* tokens, size_t n_tokens,
                                   const int32_t* history_tail, size_t history_len,
                                   std::vector<uint64_t>& out_rows) const {
    const uint32_t n_gram   = engram_hdr_.ngram_size;
    const uint32_t n_heads  = engram_hdr_.num_heads;
    const uint32_t per_gram = engram_hdr_.heads_per_ngram;
    const int32_t  eos      = static_cast<int32_t>(engram_hdr_.eos_token_id);

    out_rows.resize(n_tokens * n_heads);
    std::vector<int64_t> ctx(n_gram);

    for (size_t i = 0; i < n_tokens; ++i) {
        ctx[0] = tokens[i];
        bool cut = false;
        for (uint32_t s = 1; s < n_gram; ++s) {
            int32_t pred = -1;
            if (i >= s) {
                pred = tokens[i - s];
            } else {
                const size_t back_into_hist = s - i;
                if (back_into_hist <= history_len) {
                    pred = history_tail[history_len - back_into_hist];
                }
            }
            cut = cut || (pred < 0) || (pred == eos);
            ctx[s] = cut ? eos : pred;
        }

        for (uint32_t n = 2; n <= n_gram; ++n) {
            uint64_t mixed = static_cast<uint64_t>(ctx[0]) * engram_hdr_.multipliers[0];
            for (uint32_t j = 1; j < n; ++j) {
                mixed ^= static_cast<uint64_t>(ctx[j]) * engram_hdr_.multipliers[j];
            }
            const uint32_t base = (n - 2) * per_gram;
            for (uint32_t g = 0; g < per_gram; ++g) {
                const uint32_t hi = base + g;
                const uint64_t row = (mixed % engram_hdr_.head_vocab_sizes[hi]) + engram_hdr_.head_offsets[hi];
                out_rows[i * n_heads + hi] = row;
            }
        }
    }
}

void EngramStore::prefetch_engram_async(const std::vector<uint64_t>& row_ids) {
    if (engram_fd_ < 0 || row_ids.empty()) return;

    // Clean any leftover previous batch
    if (pending_fut_) pending_fut_->wait();
    for (auto& pr : pending_) free_aligned_4k(pr.buf);
    pending_.clear();

    std::unordered_set<uint64_t> seen;
    seen.reserve(row_ids.size());

    std::vector<uint64_t> misses;
    {
        std::lock_guard<std::mutex> lk(cache_mu_);
        for (uint64_t r : row_ids) {
            telem_.lookups++;
            if (!seen.insert(r).second) continue;
            if (engram_lru_.find_and_touch(r) != nullptr) {
                telem_.lru_hits++;
            } else {
                misses.push_back(r);
            }
        }
    }
    if (misses.empty()) return;

    // Sort by file offset for optimal UFS 4.1 command queueing
    std::sort(misses.begin(), misses.end());

    std::vector<IoReadRequest> reqs;
    reqs.reserve(misses.size());
    pending_.reserve(misses.size());

    const uint64_t stride = engram_hdr_.row_stride_bytes;
    const uint64_t base_off = engram_common_.header_bytes;

    for (uint64_t r : misses) {
        const uint64_t abs_off = base_off + r * stride;
        const uint64_t aligned = abs_off & ~4095ULL;
        const size_t in_off = static_cast<size_t>(abs_off - aligned);
        const size_t rd_len = static_cast<size_t>(align_up(in_off + stride, kDiskAlign));
        void* buf = alloc_aligned_4k(rd_len);
        pending_.push_back(PendingRead{r, aligned, rd_len, in_off, buf});
        reqs.push_back(IoReadRequest{engram_fd_, aligned, rd_len, buf, nullptr, engram_odirect_});
        telem_.ssd_reads++;
        telem_.ssd_bytes += rd_len;
    }

    pending_fut_ = io_pool_.submit_batch(std::move(reqs));
}

void EngramStore::decode_engram_row(const uint8_t* raw, float* dst) const {
    if (engram_hdr_.row_dtype == static_cast<uint32_t>(DType::BF16)) {
        dequant_bf16_row(raw, dst, engram_hdr_.row_dim);
    } else {
        dequant_q8_row(raw, dst, engram_hdr_.row_dim);
    }
}

void EngramStore::wait_and_gather_engram(const std::vector<uint64_t>& row_ids, float* out_f32) {
    auto t0 = std::chrono::steady_clock::now();
    if (pending_fut_) {
        pending_fut_->wait();
        pending_fut_.reset();
    }
    auto t1 = std::chrono::steady_clock::now();
    telem_.wait_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();

    {
        std::lock_guard<std::mutex> lk(cache_mu_);
        for (const auto& pr : pending_) {
            engram_lru_.insert(pr.row_id, static_cast<const uint8_t*>(pr.buf) + pr.in_buf_off);
            free_aligned_4k(pr.buf);
        }
        pending_.clear();

        const size_t dim = engram_hdr_.row_dim;
        for (size_t i = 0; i < row_ids.size(); ++i) {
            const uint8_t* raw = engram_lru_.find_and_touch(row_ids[i]);
            if (raw) {
                decode_engram_row(raw, out_f32 + i * dim);
            } else {
                // Rare fallback if cache was tiny & evicted within same call
                const uint64_t stride = engram_hdr_.row_stride_bytes;
                const uint64_t abs_off = engram_common_.header_bytes + row_ids[i] * stride;
                const uint64_t aligned = abs_off & ~4095ULL;
                const size_t in_off = static_cast<size_t>(abs_off - aligned);
                const size_t rd_len = static_cast<size_t>(align_up(in_off + stride, kDiskAlign));
                IoPool::pread_exact(engram_fd_, embed_scratch_, rd_len, aligned, engram_odirect_);
                decode_engram_row(static_cast<const uint8_t*>(embed_scratch_) + in_off, out_f32 + i * dim);
            }
        }
    }
}

void EngramStore::get_token_embedding(int32_t token_id, float* out_f32) {
    const uint64_t tid = static_cast<uint64_t>(token_id);
    std::lock_guard<std::mutex> lk(cache_mu_);
    const uint8_t* hit = embed_lru_.find_and_touch(tid);
    if (hit) {
        dequant_q8_row(hit, out_f32, embed_hdr_.hidden_size);
        return;
    }

    const uint64_t stride = embed_hdr_.row_stride_bytes;
    const uint64_t abs_off = embed_common_.header_bytes + tid * stride;
    const uint64_t aligned = abs_off & ~4095ULL;
    const size_t in_off = static_cast<size_t>(abs_off - aligned);
    const size_t rd_len = static_cast<size_t>(align_up(in_off + stride, kDiskAlign));

    IoPool::pread_exact(embed_fd_, embed_scratch_, rd_len, aligned, embed_odirect_);
    const uint8_t* row_ptr = static_cast<const uint8_t*>(embed_scratch_) + in_off;
    embed_lru_.insert(tid, row_ptr);
    dequant_q8_row(row_ptr, out_f32, embed_hdr_.hidden_size);
}

} // namespace q4e

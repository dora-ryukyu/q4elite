#include "expert_cache.h"

#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>

namespace q4e {

ExpertCache::ExpertCache(IoPool& io_pool, size_t cache_mb, size_t bypass_slots)
    : io_pool_(io_pool),
      cache_mb_(cache_mb),
      bypass_count_(std::max<size_t>(bypass_slots, 4)),
      sketch_(16384, 0) {}

ExpertCache::~ExpertCache() {
    for (auto& b : bypass_) {
        if (b.fut) b.fut->wait();
        if (b.dsp_va != 0 && dma_.free) dma_.free(b.buf, b.dsp_va);
        else free_aligned_4k(b.buf);
    }
    for (auto& s : slots_) {
        if (s.dsp_va != 0 && dma_.free) dma_.free(s.buf, s.dsp_va);
        else free_aligned_4k(s.buf);
    }
    if (fd_ >= 0) close(fd_);
}

bool ExpertCache::open(const std::string& path, DmaBufferHooks dma, bool bypass_use_dma) {
    dma_ = std::move(dma);
    fd_ = IoPool::open_direct_ro(path.c_str(), &odirect_);
    if (fd_ < 0) return false;

    void* hdr_page = alloc_aligned_4k(kDiskAlign);
    if (!hdr_page) {
        close(fd_);
        fd_ = -1;
        return false;
    }
    const ssize_t nread = IoPool::pread_exact(fd_, hdr_page, kDiskAlign, 0, odirect_);
    const ssize_t min_bytes = static_cast<ssize_t>(sizeof(Q4ECommonHeader) + sizeof(Q4EExpertsHeader));
    if (nread < min_bytes) {
        free_aligned_4k(hdr_page);
        close(fd_);
        fd_ = -1;
        return false;
    }
    const uint8_t* p = static_cast<const uint8_t*>(hdr_page);
    std::memcpy(&common_, p, sizeof(common_));
    std::memcpy(&hdr_, p + sizeof(Q4ECommonHeader), sizeof(hdr_));
    free_aligned_4k(hdr_page);

    if (!validate_common_header(common_, FileKind::EXPERTS)) {
        close(fd_);
        fd_ = -1;
        return false;
    }

    const size_t total_experts = static_cast<size_t>(common_.num_hidden_layers) * common_.num_experts;
    const size_t budget_bytes = cache_mb_ * 1024ULL * 1024ULL;
    size_t num_slots = budget_bytes / std::max<uint32_t>(hdr_.expert_stride_bytes, 4096);
    num_slots = std::min(num_slots, total_experts);
    // Allow 0 slots when cache_mb == 0 (pure streaming test), or at least 2 when > 0
    if (cache_mb_ > 0 && num_slots < 2) num_slots = 2;

    slots_.resize(num_slots);
    free_slots_.clear();
    free_slots_.reserve(num_slots);
    for (size_t i = num_slots; i-- > 0;) free_slots_.push_back(i);
    const size_t dma_budget_bytes = dma_slot_budget_mb_ * 1024ULL * 1024ULL;
    size_t dma_bytes_used = 0;
    size_t dma_slots = 0;
    for (size_t i = 0; i < num_slots; ++i) {
        const bool within_budget = (dma_slot_budget_mb_ == 0) ||
                                   (dma_bytes_used + hdr_.expert_stride_bytes <= dma_budget_bytes);
        if (within_budget && dma_.alloc &&
            dma_.alloc(hdr_.expert_stride_bytes, slots_[i].buf, slots_[i].dsp_va)) {
            dma_bytes_used += hdr_.expert_stride_bytes;
            ++dma_slots;
        } else {
            slots_[i].buf = alloc_aligned_4k(hdr_.expert_stride_bytes);
            slots_[i].dsp_va = 0;
        }
    }
    if (dma_slots != num_slots) {
        const size_t mib = 1024u * 1024u;
        const size_t dma_mb = dma_bytes_used / mib;
        const size_t host_mb = ((num_slots - dma_slots) * hdr_.expert_stride_bytes) / mib;
        fprintf(stderr, "[Cache] %zu slots = %zu DMA (%zu MB) + %zu host RAM (%zu MB)\n",
                num_slots, dma_slots, dma_mb, num_slots - dma_slots, host_mb);
    }

    probation_cap_ = std::max<size_t>(1, (num_slots * 15) / 100);
    main_cap_ = (num_slots > probation_cap_) ? (num_slots - probation_cap_) : 0;

    bypass_.resize(bypass_count_);
    for (size_t i = 0; i < bypass_count_; ++i) {
        if (!bypass_use_dma || !dma_.alloc ||
            !dma_.alloc(hdr_.expert_stride_bytes, bypass_[i].buf, bypass_[i].dsp_va)) {
            bypass_[i].buf = alloc_aligned_4k(hdr_.expert_stride_bytes);
            bypass_[i].dsp_va = 0;
        }
    }
    return true;
}

ExpertView ExpertCache::view_from_buffer(const void* buf, uint64_t dsp_va, bool is_2bit) const noexcept {
    const uint8_t* base = static_cast<const uint8_t*>(buf);
    const size_t scales_bytes = static_cast<size_t>(hdr_.blocks_per_expert) * sizeof(uint16_t);
    ExpertView v;
    v.scales_f16 = reinterpret_cast<const uint16_t*>(base);
    v.q_hi = base + scales_bytes;
    v.q_lo = is_2bit ? nullptr : (base + hdr_.slice0_bytes);
    v.host_ptr = buf;
    v.dsp_va = dsp_va;
    v.rd_bytes = is_2bit ? hdr_.slice0_bytes : hdr_.expert_stride_bytes;
    v.is_2bit = is_2bit;
    v.gate_blocks = hdr_.gate_blocks;
    v.up_blocks = hdr_.up_blocks;
    v.down_blocks = hdr_.down_blocks;
    return v;
}

void ExpertCache::touch_freq_sketch(uint64_t key) {
    uint64_t h1 = (key * 0x9E3779B97F4A7C15ULL) ^ (key >> 17);
    uint64_t h2 = (key * 0xBF58476D1CE4E5B9ULL) ^ (key >> 31);
    const size_t i1 = h1 & (sketch_.size() - 1);
    const size_t i2 = h2 & (sketch_.size() - 1);
    if (sketch_[i1] < 15) sketch_[i1]++;
    if (sketch_[i2] < 15) sketch_[i2]++;
    if (++sketch_ops_ >= 16384) {
        for (uint8_t& c : sketch_) c >>= 1;
        sketch_ops_ = 0;
    }
}

uint8_t ExpertCache::query_freq_sketch(uint64_t key) const {
    uint64_t h1 = (key * 0x9E3779B97F4A7C15ULL) ^ (key >> 17);
    uint64_t h2 = (key * 0xBF58476D1CE4E5B9ULL) ^ (key >> 31);
    return std::min(sketch_[h1 & (sketch_.size() - 1)], sketch_[h2 & (sketch_.size() - 1)]);
}

bool ExpertCache::is_cached(uint32_t layer, uint32_t expert_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    return slot_map_.find(make_key(layer, expert_id)) != slot_map_.end();
}

size_t ExpertCache::allocate_or_evict_s3fifo() {
    // Empty free slots first. slot_map_.size() must NOT be used as the next
    // free index: after evictions the index space is sparse, so that would
    // return a live (possibly pinned) slot and alias two experts onto one
    // buffer.
    if (!free_slots_.empty()) {
        const size_t idx = free_slots_.back();
        free_slots_.pop_back();
        if (slots_[idx].key != UINT64_MAX) {
            fprintf(stderr, "[ERROR] ExpertCache free-list corruption: slot %zu still holds key %llu\n",
                    idx, static_cast<unsigned long long>(slots_[idx].key));
        }
        return idx;
    }

    // S3-FIFO eviction: try probation first, promote freq > 0 to Main; never evict pinned slots
    size_t prob_budget = probation_q_.size();
    while (!probation_q_.empty() && prob_budget > 0) {
        prob_budget--;
        size_t idx = probation_q_.front();
        probation_q_.pop_front();
        Slot& s = slots_[idx];
        if (s.pin_count > 0) {
            probation_q_.push_back(idx);
            continue;
        }
        if (s.freq > 0 && main_cap_ > 0) {
            s.freq = 0;
            s.in_main = true;
            main_q_.push_back(idx);
            size_t main_budget = main_q_.size() * 4 + 4;
            while (main_q_.size() > main_cap_ && main_budget > 0) {
                main_budget--;
                size_t midx = main_q_.front();
                main_q_.pop_front();
                Slot& ms = slots_[midx];
                if (ms.pin_count > 0 || ms.freq > 0) {
                    if (ms.pin_count == 0 && ms.freq > 0) ms.freq--;
                    main_q_.push_back(midx);
                } else {
                    slot_map_.erase(ms.key);
                    ms.key = UINT64_MAX;
                    ms.in_main = false;
                    return midx;
                }
            }
        } else {
            slot_map_.erase(s.key);
            s.key = UINT64_MAX;
            s.in_main = false;
            return idx;
        }
    }

    // Fallback: evict from main_q_ if probation was empty or all pinned
    size_t main_budget = main_q_.size() * 4 + 4;
    while (!main_q_.empty() && main_budget > 0) {
        main_budget--;
        size_t midx = main_q_.front();
        main_q_.pop_front();
        Slot& ms = slots_[midx];
        if (ms.pin_count > 0 || ms.freq > 0) {
            if (ms.pin_count == 0 && ms.freq > 0) ms.freq--;
            main_q_.push_back(midx);
        } else {
            slot_map_.erase(ms.key);
            ms.key = UINT64_MAX;
            ms.in_main = false;
            return midx;
        }
    }
    return SIZE_MAX;
}

size_t ExpertCache::find_free_bypass() {
    for (size_t attempt = 0; attempt < bypass_.size(); ++attempt) {
        const size_t idx = (next_bypass_idx_ + attempt) % bypass_.size();
        const BypassEntry& be = bypass_[idx];
        if (!be.pinned && (!be.fut || be.fut->is_done())) {
            next_bypass_idx_ = (idx + 1) % bypass_.size();
            return idx;
        }
    }
    return SIZE_MAX;
}

void ExpertCache::prefetch_experts_async(uint32_t layer,
                                         const std::vector<uint32_t>& expert_ids,
                                         const std::vector<bool>& hobbit_2bit_flags) {
    if (fd_ < 0 || expert_ids.empty()) return;
    std::lock_guard<std::mutex> lk(mu_);

    for (size_t i = 0; i < expert_ids.size(); ++i) {
        const uint32_t eid = expert_ids[i];
        const uint64_t key = make_key(layer, eid);
        if (slot_map_.find(key) != slot_map_.end()) continue;

        bool already_in_bypass = false;
        for (const auto& b : bypass_) {
            if (b.key == key) {
                already_in_bypass = true;
                break;
            }
        }
        if (already_in_bypass) continue;

        const size_t bidx = find_free_bypass();
        if (bidx == SIZE_MAX) break;
        BypassEntry& be = bypass_[bidx];

        const bool use_2bit = (i < hobbit_2bit_flags.size()) ? hobbit_2bit_flags[i] : false;
        const size_t rd_bytes = use_2bit ? hdr_.slice0_bytes : hdr_.expert_stride_bytes;
        const uint64_t off = expert_offset(common_, hdr_, layer, eid);

        be.key = key;
        be.rd_bytes = rd_bytes;
        be.is_2bit = use_2bit;
        be.dsp_dirty = true;
        be.is_speculative = true;
        be.pinned = false;
        be.fut = io_pool_.submit_one(
            IoReadRequest{fd_, off, rd_bytes, be.buf, nullptr, odirect_, be.dsp_va != 0},
            /*high_priority=*/false);
        telem_.ssd_bytes_read += rd_bytes;
    }
}

size_t ExpertCache::prepare_demand_expert(uint32_t layer,
                                          uint32_t expert_id,
                                          float router_weight,
                                          uint32_t rank,
                                          float hobbit_thresh) {
    if (fd_ < 0) return 0;
    std::lock_guard<std::mutex> lk(mu_);
    const uint64_t key = make_key(layer, expert_id);
    if (slot_map_.find(key) != slot_map_.end()) {
        return 0;
    }
    for (auto& b : bypass_) {
        if (b.key == key) {
            b.pinned = true;
            if (!b.fut || b.fut->is_done()) {
                return 0;
            }
            if (b.is_speculative) {
                const bool was_queued = io_pool_.promote_to_high_priority(b.fut);
                return was_queued ? b.rd_bytes : (b.rd_bytes / 2);
            }
            return b.rd_bytes;
        }
    }

    const bool use_2bit = (hobbit_thresh > 0.0f) && (rank >= 2) && (router_weight < hobbit_thresh);
    const size_t rd_bytes = use_2bit ? hdr_.slice0_bytes : hdr_.expert_stride_bytes;
    const size_t bidx = find_free_bypass();
    if (bidx == SIZE_MAX) {
        return rd_bytes; // Caller will issue synchronous pread in acquire_expert
    }
    BypassEntry& be = bypass_[bidx];
    const uint64_t off = expert_offset(common_, hdr_, layer, expert_id);

    be.key = key;
    be.rd_bytes = rd_bytes;
    be.is_2bit = use_2bit;
    be.dsp_dirty = true;
    be.is_speculative = false;
    be.pinned = true;
    be.fut = io_pool_.submit_one(
        IoReadRequest{fd_, off, rd_bytes, be.buf, nullptr, odirect_, be.dsp_va != 0},
        /*high_priority=*/true);
    telem_.ssd_bytes_read += rd_bytes;
    return rd_bytes;
}

void ExpertCache::cancel_unpinned_speculative(uint32_t max_layer) {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& b : bypass_) {
        if (b.is_speculative && !b.pinned && b.key != UINT64_MAX &&
            static_cast<uint32_t>(b.key >> 32) <= max_layer) {
            if (b.fut && !b.fut->is_done()) {
                if (io_pool_.try_cancel_low_priority(b.fut)) {
                    telem_.ssd_bytes_read = (telem_.ssd_bytes_read >= b.rd_bytes)
                        ? (telem_.ssd_bytes_read - b.rd_bytes)
                        : 0;
                    b.fut.reset();
                }
            }
            b.key = UINT64_MAX;
            b.is_speculative = false;
        }
    }
}

bool ExpertCache::acquire_cached_pinned(uint32_t layer, uint32_t expert_id, ExpertView& out_view) {
    std::lock_guard<std::mutex> lk(mu_);
    const uint64_t key = make_key(layer, expert_id);
    auto sit = slot_map_.find(key);
    if (sit == slot_map_.end()) {
        return false;
    }
    const size_t sidx = sit->second;
    Slot& s = slots_[sidx];
    if (s.freq < 3) s.freq++;
    s.pin_count++;
    telem_.total_acquires++;
    telem_.cache_hits++;
    touch_freq_sketch(key);
    out_view = view_from_buffer(s.buf, s.dsp_va, false);
    out_view.key = key;
    out_view.slot_idx = static_cast<int32_t>(sidx);
    out_view.bypass_idx = -1;
    out_view.dsp_dirty = s.dsp_dirty;
    return true;
}

void ExpertCache::pin_slot(int32_t slot_idx) {
    if (slot_idx < 0) return;
    std::lock_guard<std::mutex> lk(mu_);
    const size_t idx = static_cast<size_t>(slot_idx);
    if (idx < slots_.size()) {
        slots_[idx].pin_count++;
    }
}

void ExpertCache::unpin_slot(int32_t slot_idx) {
    if (slot_idx < 0) return;
    std::lock_guard<std::mutex> lk(mu_);
    const size_t idx = static_cast<size_t>(slot_idx);
    if (idx < slots_.size() && slots_[idx].pin_count > 0) {
        slots_[idx].pin_count--;
    }
}

void ExpertCache::clear_dsp_dirty(int32_t slot_idx, int32_t bypass_idx, uint64_t expected_key) {
    if (expected_key == UINT64_MAX) return;
    std::lock_guard<std::mutex> lk(mu_);
    if (slot_idx >= 0) {
        const size_t idx = static_cast<size_t>(slot_idx);
        if (idx < slots_.size() && slots_[idx].key == expected_key) {
            slots_[idx].dsp_dirty = false;
        }
    } else if (bypass_idx >= 0) {
        const size_t bidx = static_cast<size_t>(bypass_idx);
        if (bidx < bypass_.size() && bypass_[bidx].key == expected_key) {
            bypass_[bidx].dsp_dirty = false;
        }
    }
}

ExpertView ExpertCache::acquire_expert(uint32_t layer,
                                       uint32_t expert_id,
                                       float router_weight,
                                       uint32_t rank,
                                       float hobbit_thresh,
                                       uint32_t touch_weight) {
    std::unique_lock<std::mutex> lk(mu_);
    const uint64_t key = make_key(layer, expert_id);
    telem_.total_acquires++;
    const uint32_t touches = std::min<uint32_t>(std::max<uint32_t>(touch_weight, 1u), 4u);
    for (uint32_t t = 0; t < touches; ++t) {
        touch_freq_sketch(key);
    }

    // 1. Check S3-FIFO RAM cache
    auto sit = slot_map_.find(key);
    if (sit != slot_map_.end()) {
        const size_t sidx = sit->second;
        Slot& s = slots_[sidx];
        if (s.freq < 3) s.freq++;
        telem_.cache_hits++;
        ExpertView v = view_from_buffer(s.buf, s.dsp_va, false);
        v.key = key;
        v.slot_idx = static_cast<int32_t>(sidx);
        v.bypass_idx = -1;
        v.dsp_dirty = s.dsp_dirty;
        return v;
    }

    // 2. Check Bypass DMA slots (speculative lookahead or demand async read)
    for (size_t i = 0; i < bypass_.size(); ++i) {
        if (bypass_[i].key == key) {
            bypass_[i].pinned = true;
            auto fut = bypass_[i].fut;
            const bool was_2bit = bypass_[i].is_2bit;
            const bool was_speculative = bypass_[i].is_speculative;
            void* bbuf = bypass_[i].buf;
            const uint64_t bva = bypass_[i].dsp_va;
            const size_t rdb = bypass_[i].rd_bytes;
            const bool bdirty = bypass_[i].dsp_dirty;
            lk.unlock();
            auto t0 = std::chrono::steady_clock::now();
            if (fut) fut->wait();
            auto t1 = std::chrono::steady_clock::now();
            lk.lock();
            bypass_[i].pinned = false;
            if (fut && fut->result() != static_cast<ssize_t>(rdb)) {
                fprintf(stderr, "[ERROR] ExpertCache short read (async): got=%zd expected=%zu\n",
                        fut->result(), rdb);
            }
            telem_.ssd_wait_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
            if (was_speculative) {
                telem_.prefetch_hits++;
                telem_.speculative_wait_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
                telem_.speculative_wait_cnt++;
                bypass_[i].is_speculative = false;
            } else {
                telem_.demand_async_wait_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
                telem_.demand_async_wait_cnt++;
            }
            if (was_2bit) telem_.misses_hobbit_2b++;
            else telem_.misses_full_q4++;

            // Promotion into S3-FIFO (zero-copy swap when backing matches; memcpy when RAM bypass -> DMA slot)
            if ((!was_2bit) && (!slots_.empty()) &&
                (slot_map_.size() < slots_.size() || query_freq_sketch(key) >= 2)) {
                const size_t sidx = allocate_or_evict_s3fifo();
                if (sidx != SIZE_MAX) {
                    if ((slots_[sidx].dsp_va != 0) == (bypass_[i].dsp_va != 0)) {
                        Slot& s = slots_[sidx];
                        std::swap(s.buf, bypass_[i].buf);
                        std::swap(s.dsp_va, bypass_[i].dsp_va);
                        s.key = key;
                        s.freq = 1;
                        s.in_main = false;
                        s.dsp_dirty = bdirty;
                        slot_map_[key] = sidx;
                        probation_q_.push_back(sidx);

                        bypass_[i].key = UINT64_MAX;
                        bypass_[i].fut.reset();
                        bypass_[i].dsp_dirty = true;

                        ExpertView v = view_from_buffer(s.buf, s.dsp_va, false);
                        v.rd_bytes = rdb;
                        v.key = key;
                        v.slot_idx = static_cast<int32_t>(sidx);
                        v.bypass_idx = -1;
                        v.dsp_dirty = s.dsp_dirty;
                        return v;
                    } else if (slots_[sidx].dsp_va != 0 && bypass_[i].dsp_va == 0) {
                        Slot& s = slots_[sidx];
                        s.pin_count++;
                        bypass_[i].pinned = true;
                        void* sbuf = s.buf;
                        const void* src = bypass_[i].buf;
                        const size_t copy_bytes = hdr_.expert_stride_bytes;
                        lk.unlock();
                        auto tc0 = std::chrono::steady_clock::now();
                        std::memcpy(sbuf, src, copy_bytes);
                        auto tc1 = std::chrono::steady_clock::now();
                        lk.lock();
                        telem_.promote_memcpy_ms +=
                            std::chrono::duration<double, std::milli>(tc1 - tc0).count();
                        if (s.pin_count > 0) s.pin_count--;
                        bypass_[i].pinned = false;

                        s.key = key;
                        s.freq = 1;
                        s.in_main = false;
                        s.dsp_dirty = true;
                        slot_map_[key] = sidx;
                        probation_q_.push_back(sidx);

                        bypass_[i].key = UINT64_MAX;
                        bypass_[i].fut.reset();
                        bypass_[i].dsp_dirty = true;

                        ExpertView v = view_from_buffer(s.buf, s.dsp_va, false);
                        v.rd_bytes = rdb;
                        v.key = key;
                        v.slot_idx = static_cast<int32_t>(sidx);
                        v.bypass_idx = -1;
                        v.dsp_dirty = true;
                        return v;
                    }
                    slots_[sidx].key = UINT64_MAX;
                    free_slots_.push_back(sidx);
                }
            }

            ExpertView v = view_from_buffer(bbuf, bva, was_2bit);
            v.rd_bytes = rdb;
            v.key = key;
            v.slot_idx = -1;
            v.bypass_idx = static_cast<int32_t>(i);
            v.dsp_dirty = bdirty;
            return v;
        }
    }

    // 3. Cache Miss: HOBBIT mixed-precision rule (only drop to 2-bit on low-weight tail experts)
    const bool use_2bit = (hobbit_thresh > 0.0f) && (rank >= 2) && (router_weight < hobbit_thresh);
    const size_t rd_bytes = use_2bit ? hdr_.slice0_bytes : hdr_.expert_stride_bytes;
    const uint64_t off = expert_offset(common_, hdr_, layer, expert_id);

    // Decide whether to admit into S3-FIFO (only full Q4 with TinyLFU freq >= 2 or free slots)
    const bool can_admit = (!use_2bit) && (!slots_.empty()) &&
                           (slot_map_.size() < slots_.size() || query_freq_sketch(key) >= 2);

    const size_t sidx = can_admit ? allocate_or_evict_s3fifo() : SIZE_MAX;
    if (sidx != SIZE_MAX) {
        Slot& s = slots_[sidx];
        void* dst = s.buf;
        const uint64_t sva = s.dsp_va;
        lk.unlock();
        auto t0 = std::chrono::steady_clock::now();
        const ssize_t got = IoPool::pread_exact(fd_, dst, rd_bytes, off, odirect_, sva != 0);
        if (got != static_cast<ssize_t>(rd_bytes)) {
            fprintf(stderr, "[ERROR] ExpertCache short read (slot): got=%zd expected=%zu errno=%d\n",
                    got, rd_bytes, errno);
        }
        auto t1 = std::chrono::steady_clock::now();
        lk.lock();
        telem_.ssd_wait_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        telem_.sync_pread_wait_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        telem_.sync_pread_cnt++;
        telem_.ssd_bytes_read += rd_bytes;
        telem_.misses_full_q4++;

        s.key = key;
        s.freq = 0;
        s.in_main = false;
        s.dsp_dirty = true;
        slot_map_[key] = sidx;
        probation_q_.push_back(sidx);
        ExpertView v = view_from_buffer(s.buf, sva, false);
        v.rd_bytes = rd_bytes;
        v.key = key;
        v.slot_idx = static_cast<int32_t>(sidx);
        v.bypass_idx = -1;
        v.dsp_dirty = true;
        return v;
    }

    // Stream into Bypass DMA slot without polluting S3-FIFO
    size_t bidx = find_free_bypass();
    if (bidx == SIZE_MAX) {
        for (size_t attempt = 0; attempt < bypass_.size(); ++attempt) {
            const size_t idx = (next_bypass_idx_ + attempt) % bypass_.size();
            if (!bypass_[idx].pinned) {
                next_bypass_idx_ = (idx + 1) % bypass_.size();
                bidx = idx;
                break;
            }
        }
        if (bidx == SIZE_MAX) {
            bidx = next_bypass_idx_;
            next_bypass_idx_ = (next_bypass_idx_ + 1) % bypass_.size();
        }
    }
    BypassEntry& be = bypass_[bidx];
    be.pinned = true;
    if (be.fut) {
        auto old_fut = be.fut;
        lk.unlock();
        old_fut->wait();
        lk.lock();
    }
    be.key = key;
    be.rd_bytes = rd_bytes;
    be.is_2bit = use_2bit;
    be.dsp_dirty = true;
    be.is_speculative = false;
    be.fut.reset();
    void* dst = be.buf;
    const uint64_t dva = be.dsp_va;
    lk.unlock();

    auto t0 = std::chrono::steady_clock::now();
    const ssize_t got = IoPool::pread_exact(fd_, dst, rd_bytes, off, odirect_, dva != 0);
    if (got != static_cast<ssize_t>(rd_bytes)) {
        fprintf(stderr, "[ERROR] ExpertCache short read (bypass): got=%zd expected=%zu errno=%d\n",
                got, rd_bytes, errno);
    }
    auto t1 = std::chrono::steady_clock::now();

    lk.lock();
    bypass_[bidx].pinned = false;
    telem_.ssd_wait_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    telem_.sync_pread_wait_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    telem_.sync_pread_cnt++;
    telem_.ssd_bytes_read += rd_bytes;
    if (use_2bit) telem_.misses_hobbit_2b++;
    else telem_.misses_full_q4++;
    ExpertView v = view_from_buffer(dst, dva, use_2bit);
    v.rd_bytes = rd_bytes;
    v.key = key;
    v.slot_idx = -1;
    v.bypass_idx = static_cast<int32_t>(bidx);
    v.dsp_dirty = true;
    return v;
}

} // namespace q4e

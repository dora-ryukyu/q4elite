#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "io_pool.h"

#include <errno.h>
#include <fcntl.h>
#include <stdlib.h>
#include <unistd.h>
#if defined(__ANDROID__) || defined(__linux__)
#include <sched.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace q4e {

void* alloc_aligned_4k(size_t bytes) {
    if (bytes == 0) bytes = 4096;
    void* p = nullptr;
    if (posix_memalign(&p, 4096, bytes) != 0) return nullptr;
    return p;
}

void free_aligned_4k(void* ptr) {
    free(ptr);
}

void IoBatchFuture::wait() {
    if (remaining_.load(std::memory_order_acquire) == 0) return;
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&]() { return remaining_.load(std::memory_order_acquire) == 0; });
}

void IoBatchFuture::complete_one() {
    if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        std::lock_guard<std::mutex> lk(mu_);
        cv_.notify_all();
    }
}

void IoSingleFuture::wait() {
    if (done_.load(std::memory_order_acquire)) return;
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&]() { return done_.load(std::memory_order_acquire); });
}

void IoSingleFuture::complete(ssize_t r) {
    result_.store(r, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(mu_);
        done_.store(true, std::memory_order_release);
    }
    cv_.notify_all();
}

IoPool::IoPool(int num_threads, int compute_threads) : compute_threads_(compute_threads) {
    io_stats_ = (std::getenv("Q4E_IO_STATS") != nullptr);
    if (num_threads < 1) num_threads = 1;
    for (int i = 0; i < num_threads; ++i) {
        workers_.emplace_back([this]() { worker_loop(); });
    }
}

IoPool::~IoPool() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    for (auto& w : workers_) {
        if (w.joinable()) w.join();
    }
    if (io_stats_) print_io_stats();
}

static double pct(std::vector<double>& v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    size_t i = static_cast<size_t>(p * static_cast<double>(v.size() - 1));
    return v[i];
}

void IoPool::print_io_stats() {
    std::vector<double> q, big, small;
    {
        std::lock_guard<std::mutex> lk(stats_mu_);
        q = stats_queue_us_;
        big = stats_read_us_big_;
        small = stats_read_us_small_;
    }
    const double bmax = big.empty() ? 0.0 : *std::max_element(big.begin(), big.end());
    const double smax = small.empty() ? 0.0 : *std::max_element(small.begin(), small.end());
    fprintf(stderr,
            "[IO] queue_us n=%zu p50=%.0f p95=%.0f p99=%.0f max=%.0f | "
            "read_big_us n=%zu p50=%.0f p95=%.0f p99=%.0f max=%.0f | "
            "read_small_us n=%zu p50=%.0f p95=%.0f p99=%.0f max=%.0f\n",
            q.size(), pct(q, 0.50), pct(q, 0.95), pct(q, 0.99),
            q.empty() ? 0.0 : *std::max_element(q.begin(), q.end()),
            big.size(), pct(big, 0.50), pct(big, 0.95), pct(big, 0.99), bmax,
            small.size(), pct(small, 0.50), pct(small, 0.95), pct(small, 0.99), smax);
}

int IoPool::open_direct_ro(const char* path, bool* out_odirect_used) {
    int fd = open(path, O_RDONLY | O_DIRECT);
    if (fd >= 0) {
        if (out_odirect_used) *out_odirect_used = true;
        return fd;
    }
    fd = open(path, O_RDONLY);
    if (out_odirect_used) *out_odirect_used = false;
    return fd;
}

namespace {

struct AlignedBounceBuf {
    static constexpr size_t kSize = 2ULL * 1024ULL * 1024ULL;
    void* ptr = nullptr;
    AlignedBounceBuf() {
        if (posix_memalign(&ptr, 4096, kSize) != 0) ptr = nullptr;
    }
    ~AlignedBounceBuf() {
        free(ptr);
    }
};

} // namespace

ssize_t IoPool::pread_exact(int fd, void* dst, size_t bytes, uint64_t offset,
                            bool odirect_used, bool is_dma_buf) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t done = 0;

    auto read_via_bounce = [&]() -> bool {
        // Qualcomm rpcmem DMA-BUF pages (VM_PFNMAP) reject direct O_DIRECT DMA into user VA:
        // bounce via a 4KB-aligned thread-local RAM buffer to keep O_DIRECT & zero page cache.
        thread_local AlignedBounceBuf tl_bounce;
        if (!tl_bounce.ptr) return false;
        while (done < bytes) {
            const size_t chunk = std::min(AlignedBounceBuf::kSize, bytes - done);
            ssize_t rb = pread64(fd, tl_bounce.ptr, chunk, static_cast<off64_t>(offset + done));
            if (rb < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (rb == 0) break;
            std::memcpy(p + done, tl_bounce.ptr, static_cast<size_t>(rb));
            done += static_cast<size_t>(rb);
        }
        return true;
    };

    if (is_dma_buf && odirect_used) {
        if (!read_via_bounce()) return -1;
        return static_cast<ssize_t>(done);
    }

    while (done < bytes) {
        ssize_t r = pread64(fd, p + done, bytes - done, static_cast<off64_t>(offset + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            if (errno == EFAULT) {
                if (!read_via_bounce()) return -1;
                break;
            }
            return -1;
        }
        if (r == 0) break;
        done += static_cast<size_t>(r);
    }
    if (!odirect_used && done > 0) {
        posix_fadvise(fd, static_cast<off_t>(offset), static_cast<off_t>(done), POSIX_FADV_DONTNEED);
    }
    return static_cast<ssize_t>(done);
}

std::shared_ptr<IoBatchFuture> IoPool::submit_batch(std::vector<IoReadRequest> reqs) {
    auto fut = std::make_shared<IoBatchFuture>(reqs.size());
    if (reqs.empty()) return fut;
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto& req : reqs) {
            WorkItem wi{req, fut, nullptr};
            wi.submit_tp = std::chrono::steady_clock::now();
            hi_queue_.push_back(std::move(wi));
        }
    }
    cv_.notify_all();
    return fut;
}

std::shared_ptr<IoSingleFuture> IoPool::submit_one(const IoReadRequest& req, bool high_priority) {
    auto fut = std::make_shared<IoSingleFuture>();
    {
        std::lock_guard<std::mutex> lk(mu_);
        WorkItem wi{req, nullptr, fut};
        wi.submit_tp = std::chrono::steady_clock::now();
        if (high_priority) {
            hi_queue_.push_back(std::move(wi));
        } else {
            lo_queue_.push_back(std::move(wi));
        }
    }
    cv_.notify_one();
    return fut;
}

bool IoPool::promote_to_high_priority(const std::shared_ptr<IoSingleFuture>& target) {
    if (!target) return false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto it = lo_queue_.begin(); it != lo_queue_.end(); ++it) {
            if (it->single_fut == target) {
                hi_queue_.push_back(std::move(*it));
                lo_queue_.erase(it);
                cv_.notify_one();
                return true;
            }
        }
    }
    return false;
}

bool IoPool::try_cancel_low_priority(const std::shared_ptr<IoSingleFuture>& target) {
    if (!target) return false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        bool found = false;
        for (auto it = lo_queue_.begin(); it != lo_queue_.end(); ++it) {
            if (it->single_fut == target) {
                lo_queue_.erase(it);
                found = true;
                break;
            }
        }
        if (!found) return false;
    }
    target->complete(0);
    return true;
}

void IoPool::worker_loop() {
#if defined(__ANDROID__) || defined(__linux__)
    // Pin background UFS I/O workers to the lowest-priority Perf cores {0, 1} so
    // speculative reads never preempt the compute pool. Only valid while the compute
    // pool fits in the remaining cores (<= 6 workers on this 8-core part); with more
    // compute threads the fixed set would collide with them, so let the scheduler place us.
    if (compute_threads_ <= 6) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(0, &set);
        CPU_SET(1, &set);
        sched_setaffinity(0, sizeof(set), &set);
    }
#endif
    while (true) {
        WorkItem item;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&]() { return stop_ || !hi_queue_.empty() || !lo_queue_.empty(); });
            if (stop_ && hi_queue_.empty() && lo_queue_.empty()) return;
            if (!hi_queue_.empty()) {
                item = std::move(hi_queue_.front());
                hi_queue_.pop_front();
            } else {
                item = std::move(lo_queue_.front());
                lo_queue_.pop_front();
            }
        }
        const auto pop_tp = std::chrono::steady_clock::now();
        ssize_t r = pread_exact(item.req.fd, item.req.dst, item.req.bytes,
                                item.req.offset, item.req.odirect_used, item.req.is_dma_buf);
        if (io_stats_) {
            const auto done_tp = std::chrono::steady_clock::now();
            const double rd_us = std::chrono::duration<double, std::micro>(done_tp - pop_tp).count();
            const double q_us = std::chrono::duration<double, std::micro>(pop_tp - item.submit_tp).count();
            std::lock_guard<std::mutex> slk(stats_mu_);
            stats_queue_us_.push_back(q_us);
            if (item.req.bytes >= 1500000u) stats_read_us_big_.push_back(rd_us);
            else stats_read_us_small_.push_back(rd_us);
        }
        if (item.req.bytes_read_out) {
            *item.req.bytes_read_out = r;
        }
        if (item.single_fut) {
            item.single_fut->complete(r);
        }
        if (item.batch_fut) {
            item.batch_fut->complete_one();
        }
    }
}

} // namespace q4e

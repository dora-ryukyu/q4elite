#pragma once

#include <sys/types.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <deque>
#include <thread>
#include <vector>

namespace q4e {

void* alloc_aligned_4k(size_t bytes);
void free_aligned_4k(void* ptr);

struct IoReadRequest {
    int      fd;
    uint64_t offset;  // Must be 4KB aligned when O_DIRECT is active
    size_t   bytes;   // Must be 4KB multiple when O_DIRECT is active
    void*    dst;     // Must be 4KB aligned when O_DIRECT is active
    ssize_t* bytes_read_out = nullptr;
    bool     odirect_used = true;
    bool     is_dma_buf   = false;
};

class IoBatchFuture {
public:
    explicit IoBatchFuture(size_t total) : remaining_(total) {}
    void wait();
    bool is_done() const noexcept { return remaining_.load(std::memory_order_acquire) == 0; }

private:
    friend class IoPool;
    void complete_one();

    std::atomic<size_t> remaining_;
    std::mutex mu_;
    std::condition_variable cv_;
};

class IoSingleFuture {
public:
    void wait();
    bool is_done() const noexcept { return done_.load(std::memory_order_acquire); }
    ssize_t result() const noexcept { return result_.load(std::memory_order_acquire); }

private:
    friend class IoPool;
    void complete(ssize_t r);

    std::atomic<bool> done_{false};
    std::atomic<ssize_t> result_{0};
    std::mutex mu_;
    std::condition_variable cv_;
};

// Persistent O_DIRECT pread64 thread pool (avoids Android 15/16/17 seccomp-blocked io_uring).
class IoPool {
public:
    explicit IoPool(int num_threads = 4, int compute_threads = 6);
    ~IoPool();

    IoPool(const IoPool&) = delete;
    IoPool& operator=(const IoPool&) = delete;

    // Opens file with O_RDONLY | O_DIRECT, falling back to O_RDONLY if FS rejects O_DIRECT.
    static int open_direct_ro(const char* path, bool* out_odirect_used = nullptr);

    // Synchronous aligned pread64 loop handling short reads and rpcmem DMA-BUF bounce.
    static ssize_t pread_exact(int fd, void* dst, size_t bytes, uint64_t offset,
                               bool odirect_used, bool is_dma_buf = false);

    std::shared_ptr<IoBatchFuture> submit_batch(std::vector<IoReadRequest> reqs);
    std::shared_ptr<IoSingleFuture> submit_one(const IoReadRequest& req, bool high_priority = true);
    bool promote_to_high_priority(const std::shared_ptr<IoSingleFuture>& target);
    bool try_cancel_low_priority(const std::shared_ptr<IoSingleFuture>& target);

    int num_threads() const noexcept { return static_cast<int>(workers_.size()); }

    // Prints per-request queue/read latency percentiles when Q4E_IO_STATS=1.
    void print_io_stats();

private:
    struct WorkItem {
        IoReadRequest req{};
        std::shared_ptr<IoBatchFuture> batch_fut;
        std::shared_ptr<IoSingleFuture> single_fut;
        std::chrono::steady_clock::time_point submit_tp{};
    };

    void worker_loop();

    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<WorkItem> hi_queue_;
    std::deque<WorkItem> lo_queue_;
    bool stop_ = false;
    int compute_threads_ = 6;

    bool io_stats_ = false;
    std::mutex stats_mu_;
    std::vector<double> stats_queue_us_;
    std::vector<double> stats_read_us_big_;
    std::vector<double> stats_read_us_small_;
};

} // namespace q4e

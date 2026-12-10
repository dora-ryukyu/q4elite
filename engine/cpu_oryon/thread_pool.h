#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

#if defined(__ANDROID__) || defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

namespace q4e {

// Pin caller thread to Oryon cores on Snapdragon 8 Elite: Prime (6, 7) then Perf (5..0).
inline void pin_thread_to_oryon_core(int tid) noexcept {
#if defined(__ANDROID__) || defined(__linux__)
    static constexpr int kOryonCoreOrder[8] = {6, 7, 5, 4, 3, 2, 1, 0};
    const int cpu = kOryonCoreOrder[tid & 7];
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    sched_setaffinity(0, sizeof(set), &set);
#else
    (void)tid;
#endif
}

// Persistent worker thread pool with hybrid atomic spin-wait barrier (zero mutex on hot path).
class ThreadPool {
public:
    explicit ThreadPool(int num_threads = 4) {
        if (num_threads < 1) num_threads = 1;
        num_threads_ = num_threads;
        spin_ticks_ = read_timer_freq() / 500ULL; // ~2 ms spin window before futex sleep
        pin_thread_to_oryon_core(0);
        workers_.reserve(static_cast<size_t>(num_threads_ - 1));
        for (int i = 1; i < num_threads_; ++i) {
            workers_.emplace_back([this, i]() { worker_loop(i); });
        }
    }

    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_.store(true, std::memory_order_release);
            gen_.fetch_add(1, std::memory_order_seq_cst);
        }
        cv_start_.notify_all();
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
    }

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    int size() const noexcept { return num_threads_; }

    template <typename Fn>
    void parallel_for(size_t begin, size_t end, Fn&& fn) {
        if (end <= begin) return;
        const size_t total = end - begin;
        if (num_threads_ <= 1 || total <= 1) {
            fn(begin, end, 0);
            return;
        }

        const size_t active = std::min(total, static_cast<size_t>(num_threads_));
        WorkItem item;
        using FnDecay = std::remove_reference_t<Fn>;
        item.invoke = [](const void* fptr, size_t s, size_t e, int tid) {
            (*static_cast<const FnDecay*>(fptr))(s, e, tid);
        };
        item.fn = &fn;
        item.begin = begin;
        item.total = total;
        item.active = active;

        cur_work_.store(&item, std::memory_order_release);
        remaining_.store(static_cast<int>(workers_.size()), std::memory_order_release);
        gen_.fetch_add(1, std::memory_order_seq_cst);

        if (sleeping_workers_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_start_.notify_all();
        }

        // Main thread executes chunk 0 cleanly
        size_t s0 = begin, e0 = begin;
        compute_slice(begin, total, active, 0, s0, e0);
        if (s0 < e0) fn(s0, e0, 0);

        // Hybrid time-bounded spin-wait (~2 ms on ARM64) for completion before touching mutex
#if defined(__aarch64__)
        const uint64_t t_spin0 = read_cntvct();
        while ((read_cntvct() - t_spin0) < spin_ticks_) {
            if (remaining_.load(std::memory_order_acquire) == 0) {
                cur_work_.store(nullptr, std::memory_order_relaxed);
                return;
            }
            cpu_yield();
        }
#else
        for (int spin = 0; spin < 4000; ++spin) {
            if (remaining_.load(std::memory_order_acquire) == 0) {
                cur_work_.store(nullptr, std::memory_order_relaxed);
                return;
            }
            cpu_yield();
        }
#endif

        if (remaining_.load(std::memory_order_acquire) > 0) {
            std::unique_lock<std::mutex> lk(done_mu_);
            main_sleeping_.store(true, std::memory_order_seq_cst);
            cv_done_.wait(lk, [&]() { return remaining_.load(std::memory_order_seq_cst) == 0; });
            main_sleeping_.store(false, std::memory_order_relaxed);
        }
        cur_work_.store(nullptr, std::memory_order_relaxed);
    }

private:
    struct WorkItem {
        void (*invoke)(const void* fn, size_t s, size_t e, int tid) = nullptr;
        const void* fn = nullptr;
        size_t begin = 0;
        size_t total = 0;
        size_t active = 0;
    };

    static inline void compute_slice(size_t begin,
                                     size_t total,
                                     size_t active,
                                     size_t tid,
                                     size_t& s,
                                     size_t& e) noexcept {
        auto w_prefix = [](size_t t) noexcept -> size_t {
            return (t <= 2) ? (t * 11u) : (22u + (t - 2u) * 9u);
        };
        const size_t w_total = w_prefix(active);
        auto bound_for = [&](size_t t) noexcept -> size_t {
            if (t == 0) return 0;
            if (t >= active) return total;
            size_t b = (total * w_prefix(t) + w_total / 2u) / w_total;
            if (total >= active * 16u) {
                b = (b + 2u) & ~size_t(3);
            }
            if (b > total) b = total;
            return b;
        };
        s = begin + bound_for(tid);
        e = begin + bound_for(tid + 1u);
    }

    static inline uint64_t read_timer_freq() noexcept {
#if defined(__aarch64__)
        uint64_t f = 0;
        asm volatile("mrs %0, cntfrq_el0" : "=r"(f));
        return (f > 0) ? f : 19200000ULL;
#else
        return 1000000ULL;
#endif
    }

    static inline uint64_t read_cntvct() noexcept {
#if defined(__aarch64__)
        uint64_t c = 0;
        asm volatile("mrs %0, cntvct_el0" : "=r"(c));
        return c;
#else
        return 0;
#endif
    }

    static inline void cpu_yield() noexcept {
#if defined(__aarch64__)
        asm volatile("yield" ::: "memory");
#elif defined(__x86_64__) || defined(_M_X64)
        asm volatile("pause" ::: "memory");
#endif
    }

    void worker_loop(int tid) {
        pin_thread_to_oryon_core(tid);
        uint64_t my_gen = 0;
        while (true) {
            uint64_t cur_g = gen_.load(std::memory_order_acquire);
            if (cur_g == my_gen) {
#if defined(__aarch64__)
                const uint64_t t_spin0 = read_cntvct();
                while ((read_cntvct() - t_spin0) < spin_ticks_) {
                    if (stop_.load(std::memory_order_acquire)) return;
                    cur_g = gen_.load(std::memory_order_acquire);
                    if (cur_g != my_gen) break;
                    cpu_yield();
                }
#else
                for (int spin = 0; spin < 2000; ++spin) {
                    cpu_yield();
                    cur_g = gen_.load(std::memory_order_acquire);
                    if (cur_g != my_gen) break;
                }
#endif
            }
            if (cur_g == my_gen) {
                std::unique_lock<std::mutex> lk(mu_);
                sleeping_workers_.fetch_add(1, std::memory_order_seq_cst);
                cv_start_.wait(lk, [&]() {
                    return stop_.load(std::memory_order_acquire) || gen_.load(std::memory_order_seq_cst) != my_gen;
                });
                sleeping_workers_.fetch_sub(1, std::memory_order_relaxed);
                if (stop_.load(std::memory_order_acquire)) return;
                cur_g = gen_.load(std::memory_order_acquire);
            }
            my_gen = cur_g;
            if (stop_.load(std::memory_order_acquire)) return;

            const WorkItem* w = cur_work_.load(std::memory_order_acquire);
            if (w && static_cast<size_t>(tid) < w->active) {
                size_t s = w->begin, e = w->begin;
                compute_slice(w->begin, w->total, w->active, static_cast<size_t>(tid), s, e);
                if (s < e) w->invoke(w->fn, s, e, tid);
            }
            if (remaining_.fetch_sub(1, std::memory_order_seq_cst) == 1) {
                if (main_sleeping_.load(std::memory_order_seq_cst)) {
                    std::lock_guard<std::mutex> lk(done_mu_);
                    cv_done_.notify_one();
                }
            }
        }
    }

    int num_threads_ = 1;
    uint64_t spin_ticks_ = 38400ULL;
    std::vector<std::thread> workers_;
    std::atomic<const WorkItem*> cur_work_{nullptr};
    std::atomic<int> remaining_{0};
    std::atomic<uint64_t> gen_{0};
    std::atomic<int> sleeping_workers_{0};
    std::atomic<bool> main_sleeping_{false};
    std::mutex mu_;
    std::condition_variable cv_start_;
    std::mutex done_mu_;
    std::condition_variable cv_done_;
    std::atomic<bool> stop_{false};
};

} // namespace q4e

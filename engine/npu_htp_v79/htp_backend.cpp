#include "htp_backend.h"
#include "cdsprpc_dl.h"
#include "../common/q4e_format.h"
#include "../cpu_oryon/oryon_kernels.h"
#include "q4e_htp.h"

#include <libgen.h>
#include <stdlib.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace q4e {

static_assert(sizeof(uint64) == sizeof(uint64_t), "QAIC uint64 ABI size mismatch");

namespace {

constexpr size_t kDefaultSlabBytes = 64ULL * 1024ULL * 1024ULL;
constexpr size_t kMaxDspVaBudgetMb = 2560ULL;
constexpr size_t kDmaSlotAlign     = 4096ULL;

size_t align_up_sz(size_t v, size_t a) {
    return (v + a - 1ULL) & ~(a - 1ULL);
}

std::string get_exe_dir() {
    char buf[4096];
    const ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n <= 0) return {};
    buf[n] = '\0';
    std::vector<char> copy(buf, buf + n + 1);
    const char* d = dirname(copy.data());
    return d ? std::string(d) : std::string{};
}

void configure_adsp_library_path(const std::string& extra_skel_dir) {
    std::vector<std::string> parts;
    auto push_unique = [&](const std::string& p) {
        if (p.empty()) return;
        for (const auto& existing : parts) {
            if (existing == p) return;
        }
        parts.push_back(p);
    };

    push_unique(get_exe_dir());
    push_unique(extra_skel_dir);
    push_unique(".");

    const char* cur = getenv("ADSP_LIBRARY_PATH");
    if (cur && cur[0] != '\0') {
        std::string s(cur);
        size_t start = 0;
        while (start < s.size()) {
            const size_t sep = s.find(';', start);
            const size_t len = (sep == std::string::npos) ? (s.size() - start) : (sep - start);
            push_unique(s.substr(start, len));
            if (sep == std::string::npos) break;
            start = sep + 1;
        }
    }

    push_unique("/vendor/lib/rfsa/adsp");
    push_unique("/vendor/dsp/cdsp");
    push_unique("/system/lib/rfsa/adsp");

    std::string joined;
    for (size_t i = 0; i < parts.size(); ++i) {
        if (i > 0) joined.push_back(';');
        joined += parts[i];
    }
    setenv("ADSP_LIBRARY_PATH", joined.c_str(), 1);
}

double cosine_sim(const float* a, const float* b, size_t n, float& out_max_diff) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    float md = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        const double va = a[i];
        const double vb = b[i];
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
        const float d = std::fabs(a[i] - b[i]);
        if (d > md) md = d;
    }
    out_max_diff = md;
    const double den = std::sqrt(na) * std::sqrt(nb);
    return (den > 0.0) ? (dot / den) : 0.0;
}

} // namespace

HtpBackend::~HtpBackend() {
    shutdown();
}

bool HtpBackend::init(size_t dsp_va_budget_mb,
                      int num_hvx_threads,
                      const std::string& extra_skel_dir) {
    shutdown();

    if (!q4e_cdsprpc_available()) {
        last_error_ = q4e_cdsprpc_last_error();
        return false;
    }

    configure_adsp_library_path(extra_skel_dir);

    struct remote_rpc_control_unsigned_module um {};
    um.domain = CDSP_DOMAIN_ID;
    um.enable = 1;
    (void)remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &um, sizeof(um));

    remote_handle64 h = 0;
    const std::string uri_unsigned = std::string(q4e_htp_URI) + CDSP_DOMAIN "&_unsignedpd=1";
    const std::string uri_default  = std::string(q4e_htp_URI) + CDSP_DOMAIN;

    int rc = q4e_htp_open(uri_unsigned.c_str(), &h);
    if (rc != AEE_SUCCESS) {
        rc = q4e_htp_open(uri_default.c_str(), &h);
    }
    if (rc != AEE_SUCCESS || h == 0) {
        char msg[160];
        snprintf(msg, sizeof(msg), "q4e_htp_open failed (rc=0x%x); check libq4e_htp_skel.so in ADSP_LIBRARY_PATH", rc);
        last_error_ = msg;
        return false;
    }

    unsigned int vtcm = 0;
    unsigned int hvx_cnt = 0;
    const int req_threads = std::clamp(num_hvx_threads, 1, 6);
    rc = q4e_htp_init_session(h, req_threads, 8u * 1024u * 1024u, &vtcm, &hvx_cnt);
    if (rc != AEE_SUCCESS) {
        q4e_htp_close(h);
        char msg[128];
        snprintf(msg, sizeof(msg), "q4e_htp_init_session failed (rc=0x%x)", rc);
        last_error_ = msg;
        return false;
    }

    handle_ = h;
    vtcm_bytes_ = vtcm;
    hvx_threads_ = hvx_cnt;
    const size_t clamped_mb = std::min(dsp_va_budget_mb, kMaxDspVaBudgetMb);
    va_budget_bytes_ = clamped_mb * 1024ULL * 1024ULL;
    mapped_bytes_ = 0;
    last_error_.clear();

    {
        std::lock_guard<std::mutex> lk(telem_mu_);
        telem_ = HtpTelemetry{};
        telem_.active = true;
        telem_.vtcm_bytes = vtcm_bytes_;
        telem_.hvx_threads = hvx_threads_;
    }

    {
        std::lock_guard<std::mutex> lk(async_mu_);
        async_stop_ = false;
        async_queue_.clear();
        has_inflight_ = false;
    }
    async_worker_ = std::thread(&HtpBackend::async_worker_loop, this);
    ready_.store(true, std::memory_order_release);
    return true;
}

void HtpBackend::shutdown() {
    ready_.store(false, std::memory_order_release);

    if (has_inflight_) {
        (void)wait_experts_batch_async();
    }

    if (async_worker_.joinable()) {
        {
            std::lock_guard<std::mutex> lk(async_mu_);
            async_stop_ = true;
        }
        async_cv_.notify_all();
        async_worker_.join();
    }

    if (handle_ != 0) {
        std::lock_guard<std::mutex> lk(rpc_mu_);
        (void)q4e_htp_close_session(handle_);
        (void)q4e_htp_close(handle_);
        handle_ = 0;
    }

    {
        std::lock_guard<std::mutex> lk(arena_mu_);
        for (const auto& s : slabs_) {
            if (s.dsp_va_base != 0) {
                if (s.used_mem_map) {
                    (void)remote_mem_unmap(CDSP_DOMAIN_ID, s.dsp_va_base, s.capacity);
                } else {
                    (void)remote_munmap64(s.dsp_va_base, static_cast<int64_t>(s.capacity));
                }
            }
            if (s.host_base) {
                q4e_rpcmem_free(s.host_base);
            }
        }
        slabs_.clear();
        mapped_bytes_ = 0;
    }

    {
        std::lock_guard<std::mutex> lk(telem_mu_);
        telem_.active = false;
        telem_.mapped_va_bytes = 0;
    }
}

HtpBackend::DmaSlab* HtpBackend::alloc_slab_locked(size_t slab_bytes, bool dedicated_static) {
    const size_t aligned_sz = align_up_sz(slab_bytes, kDmaSlotAlign);
    if (aligned_sz == 0 || mapped_bytes_ + aligned_sz > va_budget_bytes_) {
        return nullptr;
    }

    void* host = q4e_rpcmem_alloc(kRpcmemHeapIdSystem, kRpcmemDefaultFlags, aligned_sz);
    if (!host) return nullptr;

    const int fd = q4e_rpcmem_to_fd(host);
    if (fd < 0) {
        q4e_rpcmem_free(host);
        return nullptr;
    }

    uint64_t dsp_va = 0;
    bool used_mem_map = true;
    int rc = remote_mem_map(CDSP_DOMAIN_ID,
                            fd,
                            REMOTE_MAP_MEM_STATIC,
                            reinterpret_cast<uint64_t>(host),
                            aligned_sz,
                            &dsp_va);
    if (rc != AEE_SUCCESS || dsp_va == 0) {
        used_mem_map = false;
        dsp_va = 0;
        rc = remote_mmap64(fd,
                           0,
                           reinterpret_cast<uint64_t>(host),
                           static_cast<int64_t>(aligned_sz),
                           &dsp_va);
    }

    if (rc != AEE_SUCCESS || dsp_va == 0 || (dsp_va >> 32) != 0ULL) {
        if (dsp_va != 0) {
            if (used_mem_map) {
                (void)remote_mem_unmap(CDSP_DOMAIN_ID, dsp_va, aligned_sz);
            } else {
                (void)remote_munmap64(dsp_va, static_cast<int64_t>(aligned_sz));
            }
        }
        q4e_rpcmem_free(host);
        return nullptr;
    }

    DmaSlab slab;
    slab.host_base = host;
    slab.dsp_va_base = dsp_va;
    slab.capacity = aligned_sz;
    slab.offset = 0;
    slab.fd = fd;
    slab.used_mem_map = used_mem_map;
    slab.dedicated_static = dedicated_static;
    slabs_.push_back(slab);
    mapped_bytes_ += aligned_sz;

    {
        std::lock_guard<std::mutex> tlk(telem_mu_);
        telem_.mapped_va_bytes = mapped_bytes_;
    }
    return &slabs_.back();
}

bool HtpBackend::alloc_slot(size_t bytes, void*& host_out, uint64_t& dsp_va_out) {
    host_out = nullptr;
    dsp_va_out = 0;
    if (!ready() || bytes == 0) return false;

    const size_t aligned_bytes = align_up_sz(bytes, kDmaSlotAlign);
    std::lock_guard<std::mutex> lk(arena_mu_);

    for (auto& s : slabs_) {
        if (s.dedicated_static) continue;
        if (s.capacity - s.offset >= aligned_bytes) {
            host_out = static_cast<uint8_t*>(s.host_base) + s.offset;
            dsp_va_out = s.dsp_va_base + s.offset;
            s.offset += aligned_bytes;
            return true;
        }
    }

    if (mapped_bytes_ >= va_budget_bytes_) return false;
    const size_t avail = va_budget_bytes_ - mapped_bytes_;
    if (avail < aligned_bytes) return false;

    size_t slab_sz = std::min(kDefaultSlabBytes, avail);
    slab_sz = (slab_sz / kDmaSlotAlign) * kDmaSlotAlign;
    if (slab_sz < aligned_bytes) {
        slab_sz = aligned_bytes;
    }
    DmaSlab* s = alloc_slab_locked(slab_sz, false);
    if (!s || s->capacity < aligned_bytes) return false;

    host_out = s->host_base;
    dsp_va_out = s->dsp_va_base;
    s->offset = aligned_bytes;
    return true;
}

void HtpBackend::free_slot(void* host_ptr, uint64_t dsp_va) {
    // Slab memory stays live in the DmaArena until shutdown().
    (void)host_ptr;
    (void)dsp_va;
}

bool HtpBackend::alloc_static_buffer(const void* src,
                                     size_t bytes,
                                     void*& host_out,
                                     uint64_t& dsp_va_out) {
    host_out = nullptr;
    dsp_va_out = 0;
    if (!ready() || !src || bytes == 0) return false;

    {
        std::lock_guard<std::mutex> lk(arena_mu_);
        DmaSlab* s = alloc_slab_locked(bytes, true);
        if (!s) return false;
        host_out = s->host_base;
        dsp_va_out = s->dsp_va_base;
        s->offset = s->capacity;
    }

    std::memcpy(host_out, src, bytes);
    sync_to_dsp(host_out, dsp_va_out, bytes);
    return true;
}

void HtpBackend::clean_host_dcache(const void* host_ptr, size_t bytes) {
    if (!host_ptr || bytes == 0) return;

#if defined(__aarch64__)
    // Exact-range ARMv8 user-space cache clean to PoC (lock-free, avoids DMA_BUF_IOCTL_SYNC).
    uint64_t ctr = 0;
    __asm__ volatile("mrs %0, ctr_el0" : "=r"(ctr));
    size_t line_sz = static_cast<size_t>(4ULL << ((ctr >> 16) & 0xFULL));
    if (line_sz < 64) line_sz = 64;
    const uintptr_t start = reinterpret_cast<uintptr_t>(host_ptr) & ~(line_sz - 1ULL);
    const uintptr_t end = reinterpret_cast<uintptr_t>(host_ptr) + bytes;
    for (uintptr_t addr = start; addr < end; addr += line_sz) {
        __asm__ volatile("dc cvac, %0" :: "r"(addr) : "memory");
    }
    __asm__ volatile("dsb sy" ::: "memory");
#else
    int slab_fd = -1;
    {
        std::lock_guard<std::mutex> lk(arena_mu_);
        const uintptr_t p = reinterpret_cast<uintptr_t>(host_ptr);
        for (const auto& s : slabs_) {
            const uintptr_t base = reinterpret_cast<uintptr_t>(s.host_base);
            if (p >= base && p < base + s.capacity) {
                slab_fd = s.fd;
                break;
            }
        }
    }
    if (slab_fd >= 0) {
        (void)q4e_dma_buf_sync(slab_fd, false, true);
    }
#endif
}

void HtpBackend::sync_to_dsp(void* host_ptr, uint64_t dsp_va, size_t bytes) {
    if (!ready() || !host_ptr || dsp_va == 0 || bytes == 0) return;

    clean_host_dcache(host_ptr, bytes);

    const size_t aligned_bytes = align_up_sz(bytes, 128);
    const unsigned int inv_sz = static_cast<unsigned int>(
        std::min<size_t>(aligned_bytes, 0x7fffffffULL));
    {
        std::lock_guard<std::mutex> rlk(rpc_mu_);
        if (handle_ != 0) {
            (void)q4e_htp_cache_invalidate_va(handle_, static_cast<uint64>(dsp_va), inv_sz);
        }
    }
    {
        std::lock_guard<std::mutex> tlk(telem_mu_);
        telem_.cache_invalidates++;
    }
}

bool HtpBackend::run_selftest(uint32_t& checksum, uint32_t& arch_ver) {
    if (!ready()) return false;
    unsigned int cs = 0;
    unsigned int ver = 0;
    int rc = AEE_EFAILED;
    {
        std::lock_guard<std::mutex> rlk(rpc_mu_);
        rc = q4e_htp_selftest(handle_, 0x4531u, &cs, &ver);
    }
    checksum = cs;
    arch_ver = ver;
    return rc == AEE_SUCCESS;
}

bool HtpBackend::matvec_q8_0(uint64_t w_dsp_va,
                             uint32_t rows,
                             uint32_t cols,
                             const int8_t* x_q8,
                             const float* x_d,
                             float* y) {
    if (!ready() || w_dsp_va == 0 || !x_q8 || !x_d || !y || rows == 0 || cols == 0) {
        return false;
    }
    const uint32_t nblk = (cols + 31u) / 32u;
    const auto t0 = std::chrono::steady_clock::now();
    int rc = AEE_EFAILED;
    {
        std::lock_guard<std::mutex> rlk(rpc_mu_);
        rc = q4e_htp_matvec_q8_0_va(handle_,
                                    static_cast<uint64>(w_dsp_va),
                                    rows,
                                    cols,
                                    reinterpret_cast<const unsigned char*>(x_q8),
                                    static_cast<int>(nblk * 32u),
                                    x_d,
                                    static_cast<int>(nblk),
                                    y,
                                    static_cast<int>(rows));
    }
    const auto t1 = std::chrono::steady_clock::now();
    if (rc != AEE_SUCCESS) return false;

    std::lock_guard<std::mutex> tlk(telem_mu_);
    telem_.lm_head_calls++;
    telem_.compute_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    return true;
}

bool HtpBackend::matvec_q4_0(uint64_t w_dsp_va,
                             uint32_t rows,
                             uint32_t cols,
                             const int8_t* x_q8,
                             const float* x_d,
                             float* y) {
    if (!ready() || w_dsp_va == 0 || !x_q8 || !x_d || !y || rows == 0 || cols == 0) {
        return false;
    }
    const uint32_t nblk = (cols + 31u) / 32u;
    const auto t0 = std::chrono::steady_clock::now();
    int rc = AEE_EFAILED;
    {
        std::lock_guard<std::mutex> rlk(rpc_mu_);
        rc = q4e_htp_matvec_q4_0_va(handle_,
                                    static_cast<uint64>(w_dsp_va),
                                    rows,
                                    cols,
                                    reinterpret_cast<const unsigned char*>(x_q8),
                                    static_cast<int>(nblk * 32u),
                                    x_d,
                                    static_cast<int>(nblk),
                                    y,
                                    static_cast<int>(rows));
    }
    const auto t1 = std::chrono::steady_clock::now();
    if (rc != AEE_SUCCESS) return false;

    std::lock_guard<std::mutex> tlk(telem_mu_);
    telem_.lm_head_calls++;
    telem_.compute_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    return true;
}

bool HtpBackend::run_experts_swiglu_batch(const uint64_t* exp_dsp_vas,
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
                                          float* y_accum_f32) {
    if (!ready() || count <= 0 || !exp_dsp_vas || !router_weights || !is_2bit_flags ||
        !x_f32 || !y_accum_f32 || hidden == 0 || d_ff == 0) {
        return false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    int rc = AEE_EFAILED;
    {
        std::lock_guard<std::mutex> rlk(rpc_mu_);
        rc = q4e_htp_experts_swiglu_batch_va(
            handle_,
            reinterpret_cast<const uint64*>(exp_dsp_vas),
            count,
            router_weights,
            count,
            is_2bit_flags,
            count,
            slice0_bytes,
            total_blocks,
            gate_blocks,
            up_blocks,
            down_blocks,
            hidden,
            d_ff,
            x_f32,
            static_cast<int>(hidden),
            y_accum_f32,
            static_cast<int>(hidden));
    }
    const auto t1 = std::chrono::steady_clock::now();
    if (rc != AEE_SUCCESS) return false;

    uint64_t inline_invs = 0;
    for (int i = 0; i < count; ++i) {
        if ((is_2bit_flags[i] & 2) != 0) ++inline_invs;
    }

    std::lock_guard<std::mutex> tlk(telem_mu_);
    telem_.expert_batches++;
    telem_.expert_calls += static_cast<uint64_t>(count);
    telem_.cache_invalidates += inline_invs;
    telem_.compute_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    return true;
}

void HtpBackend::async_worker_loop() {
    while (true) {
        AsyncBatchJob job;
        {
            std::unique_lock<std::mutex> lk(async_mu_);
            async_cv_.wait(lk, [&]() { return async_stop_ || !async_queue_.empty(); });
            if (async_stop_ && async_queue_.empty()) {
                return;
            }
            job = std::move(async_queue_.front());
            async_queue_.pop_front();
        }
        const bool ok = run_experts_swiglu_batch(
            job.exp_dsp_vas.data(),
            job.router_weights.data(),
            job.is_2bit_flags.data(),
            static_cast<int>(job.exp_dsp_vas.size()),
            job.slice0_bytes,
            job.total_blocks,
            job.gate_blocks,
            job.up_blocks,
            job.down_blocks,
            job.hidden,
            job.d_ff,
            job.x_f32.data(),
            job.y_accum_f32);
        job.promise.set_value(ok);
    }
}

void HtpBackend::submit_experts_batch_async(std::vector<uint64_t> exp_dsp_vas,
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
                                            float* y_accum_f32) {
    if (has_inflight_) {
        (void)wait_experts_batch_async();
    }

    AsyncBatchJob job;
    job.exp_dsp_vas = std::move(exp_dsp_vas);
    job.router_weights = std::move(router_weights);
    job.is_2bit_flags = std::move(is_2bit_flags);
    job.slice0_bytes = slice0_bytes;
    job.total_blocks = total_blocks;
    job.gate_blocks = gate_blocks;
    job.up_blocks = up_blocks;
    job.down_blocks = down_blocks;
    job.hidden = hidden;
    job.d_ff = d_ff;
    job.x_f32 = std::move(x_f32);
    job.y_accum_f32 = y_accum_f32;
    inflight_future_ = job.promise.get_future();
    has_inflight_ = true;

    {
        std::lock_guard<std::mutex> lk(async_mu_);
        async_queue_.push_back(std::move(job));
    }
    async_cv_.notify_one();
}

bool HtpBackend::wait_experts_batch_async() {
    if (!has_inflight_) return true;
    has_inflight_ = false;
    return inflight_future_.valid() ? inflight_future_.get() : false;
}

HtpTelemetry HtpBackend::telemetry() const {
    std::lock_guard<std::mutex> lk(telem_mu_);
    return telem_;
}

void HtpBackend::reset_telemetry() {
    std::lock_guard<std::mutex> lk(telem_mu_);
    telem_.expert_calls = 0;
    telem_.expert_batches = 0;
    telem_.lm_head_calls = 0;
    telem_.cache_invalidates = 0;
    telem_.compute_ms = 0.0;
}

bool HtpBackend::run_full_parity_test(ThreadPool& cpu_pool, size_t dsp_va_budget_mb) {
    HtpBackend htp;
    if (!htp.init(std::max<size_t>(dsp_va_budget_mb, 64), 4)) {
        fprintf(stderr, "[FAIL] HtpBackend::init: %s\n", htp.last_error().c_str());
        return false;
    }

    const auto tel0 = htp.telemetry();
    printf("[NPU init] CDSP Hexagon HTP v79 open! vtcm=%u bytes hvx_threads=%u va_budget=%zu MB\n",
           tel0.vtcm_bytes, tel0.hvx_threads, dsp_va_budget_mb);

    uint32_t cs = 0, arch = 0;
    if (!htp.run_selftest(cs, arch)) {
        fprintf(stderr, "[FAIL] q4e_htp_selftest failed\n");
        return false;
    }
    printf("[PASS] FastRPC selftest: arch=0x%x checksum=0x%08x\n", arch, cs);

    bool all_ok = true;

    // 1. Q8_0 matvec parity [256, 2048]
    {
        const uint32_t rows = 256, cols = 2048;
        const uint32_t nblk = cols / 32;
        const size_t w_bytes = static_cast<size_t>(rows) * nblk * 34ULL;
        std::vector<uint8_t> w_src(w_bytes);
        for (size_t r = 0; r < rows; ++r) {
            for (size_t b = 0; b < nblk; ++b) {
                uint8_t* blk = w_src.data() + (r * nblk + b) * 34;
                const uint16_t sc = ((r + b) % 2 == 0) ? 0x3800u : 0x3C00u; // 0.5 / 1.0 in fp16
                std::memcpy(blk, &sc, 2);
                for (int k = 0; k < 32; ++k) {
                    const int v = static_cast<int>(((r * 13 + b * 7 + k * 5) % 63)) - 31;
                    blk[2 + k] = static_cast<uint8_t>(static_cast<int8_t>(v));
                }
            }
        }
        void* w_host = nullptr;
        uint64_t w_va = 0;
        if (!htp.alloc_static_buffer(w_src.data(), w_bytes, w_host, w_va)) {
            fprintf(stderr, "[FAIL] Q8_0 DMA alloc failed\n");
            return false;
        }
        std::vector<float> x(cols);
        for (uint32_t c = 0; c < cols; ++c) x[c] = std::sin(static_cast<float>(c) * 0.031f);
        std::vector<int8_t> x_q8(cols);
        std::vector<float> x_d(nblk);
        quantize_row_q8_0(x.data(), x_q8.data(), x_d.data(), cols);

        std::vector<float> y_cpu(rows, 0.0f), y_npu(rows, 0.0f);
        q4e::matvec_q8_0(cpu_pool, w_src.data(), x_q8.data(), x_d.data(), y_cpu.data(), rows, cols);
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = htp.matvec_q8_0(w_va, rows, cols, x_q8.data(), x_d.data(), y_npu.data());
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        float md = 0.0f;
        const double cos = cosine_sim(y_cpu.data(), y_npu.data(), rows, md);
        printf("[%s] HTP Q8_0 [256x2048] cos=%.6f max_diff=%.6f (%.2f ms)\n",
               (ok && cos >= 0.9999) ? "PASS" : "FAIL", cos, md, ms);
        if (!ok || cos < 0.9999) all_ok = false;

        // Also verify CPU batched matmul_q8_0 and matmul_f32 (M=22) against matvec
        {
            const size_t M = 22;
            const size_t stride_q8 = nblk * 32;
            std::vector<float> xm(M * cols), ym_mm(M * rows), ym_mv(M * rows);
            std::vector<int8_t> xm_q8(M * stride_q8);
            std::vector<float> xm_d(M * nblk);
            for (size_t t = 0; t < M; ++t) {
                for (uint32_t c = 0; c < cols; ++c) {
                    xm[t * cols + c] = std::sin(static_cast<float>(c + t * 17) * 0.031f);
                }
                quantize_row_q8_0(xm.data() + t * cols, xm_q8.data() + t * stride_q8, xm_d.data() + t * nblk, cols);
                q4e::matvec_q8_0(cpu_pool, w_src.data(), xm_q8.data() + t * stride_q8, xm_d.data() + t * nblk,
                                 ym_mv.data() + t * rows, rows, cols);
            }
            q4e::matmul_q8_0(cpu_pool, w_src.data(), xm_q8.data(), xm_d.data(), stride_q8, nblk,
                             ym_mm.data(), M, rows, cols);
            float md_mm = 0.0f;
            const double cos_mm = cosine_sim(ym_mv.data(), ym_mm.data(), M * rows, md_mm);
            printf("[%s] CPU matmul_q8_0 [M=22, 256x2048] cos=%.7f max_diff=%.6f\n",
                   (cos_mm >= 0.999999) ? "PASS" : "FAIL", cos_mm, md_mm);

            std::vector<float> wf(32 * cols);
            for (size_t i = 0; i < wf.size(); ++i) wf[i] = std::cos(static_cast<float>(i) * 0.013f) * 0.1f;
            std::vector<float> yf_mm(M * 32), yf_mv(M * 32);
            for (size_t t = 0; t < M; ++t) {
                q4e::matvec_f32(cpu_pool, wf.data(), xm.data() + t * cols, yf_mv.data() + t * 32, 32, cols);
            }
            q4e::matmul_f32(cpu_pool, wf.data(), xm.data(), cols, yf_mm.data(), M, 32, cols);
            float md_f = 0.0f;
            const double cos_f = cosine_sim(yf_mv.data(), yf_mm.data(), M * 32, md_f);
            printf("[%s] CPU matmul_f32 [M=22, 32x2048] cos=%.7f max_diff=%.6f\n",
                   (cos_f >= 0.999999) ? "PASS" : "FAIL", cos_f, md_f);
        }
    }

    // 1b. Q6_0 matvec + matmul parity [256, 2048]
    {
        const uint32_t rows = 256, cols = 2048;
        const uint32_t nblk = cols / 32;
        const size_t w_bytes = static_cast<size_t>(rows) * nblk * 26ULL;
        std::vector<uint8_t> w_q6(w_bytes);
        static constexpr uint16_t kScBits[4] = {0x3000u, 0x3400u, 0x3800u, 0x3C00u}; // 0.125, 0.25, 0.5, 1.0
        static constexpr float    kScVals[4] = {0.125f,  0.25f,   0.5f,    1.0f};
        for (size_t r = 0; r < rows; ++r) {
            for (size_t b = 0; b < nblk; ++b) {
                uint8_t* blk = w_q6.data() + (r * nblk + b) * 26ULL;
                const uint16_t d = kScBits[(r + b) & 3u];
                std::memcpy(blk, &d, 2);
                uint8_t u[32];
                for (int i = 0; i < 32; ++i) {
                    const int q = ((static_cast<int>(r * 11 + b * 5 + i * 7) % 63) - 31); // [-31, 31]
                    u[i] = static_cast<uint8_t>(q + 32); // [1, 63]
                }
                for (int i = 0; i < 16; ++i) {
                    blk[2 + i] = static_cast<uint8_t>((u[i] & 0x0F) | ((u[i + 16] & 0x0F) << 4));
                }
                for (int j = 0; j < 8; ++j) {
                    blk[18 + j] = static_cast<uint8_t>(
                        ((u[j] >> 4) & 3) |
                        (((u[j + 8] >> 4) & 3) << 2) |
                        (((u[j + 16] >> 4) & 3) << 4) |
                        (((u[j + 24] >> 4) & 3) << 6));
                }
            }
        }
        std::vector<float> x(cols), x_d(nblk), y_ref(rows, 0.0f), y_cpu(rows, 0.0f);
        std::vector<int8_t> x_q8(cols);
        for (uint32_t c = 0; c < cols; ++c) x[c] = std::cos(static_cast<float>(c) * 0.023f);
        quantize_row_q8_0(x.data(), x_q8.data(), x_d.data(), cols);

        for (size_t r = 0; r < rows; ++r) {
            float sum = 0.0f;
            for (size_t b = 0; b < nblk; ++b) {
                const uint8_t* blk = w_q6.data() + (r * nblk + b) * 26ULL;
                const uint8_t* ql = blk + 2;
                const uint8_t* qh = blk + 18;
                int32_t dot = 0;
                for (int i = 0; i < 16; ++i) {
                    const int j = i & 7;
                    const int s0 = (i < 8) ? 0 : 2;
                    const int s1 = (i < 8) ? 4 : 6;
                    const int32_t w0 = static_cast<int32_t>((ql[i] & 0x0F) | (((qh[j] >> s0) & 3) << 4)) - 32;
                    const int32_t w1 = static_cast<int32_t>((ql[i] >> 4)   | (((qh[j] >> s1) & 3) << 4)) - 32;
                    dot += w0 * static_cast<int32_t>(x_q8[b * 32 + i]) +
                           w1 * static_cast<int32_t>(x_q8[b * 32 + i + 16]);
                }
                sum += static_cast<float>(dot) * kScVals[(r + b) & 3u] * x_d[b];
            }
            y_ref[r] = sum;
        }
        q4e::matvec_q6_0(cpu_pool, w_q6.data(), x_q8.data(), x_d.data(), y_cpu.data(), rows, cols);
        float md_mv = 0.0f;
        const double cos_mv = cosine_sim(y_ref.data(), y_cpu.data(), rows, md_mv);
        const bool ok_mv = (cos_mv >= 0.999999 && md_mv < 1e-4f);
        printf("[%s] CPU matvec_q6_0 [256x2048] cos=%.7f max_diff=%.6f\n",
               ok_mv ? "PASS" : "FAIL", cos_mv, md_mv);
        if (!ok_mv) all_ok = false;

        constexpr size_t M = 4;
        std::vector<float> xm(M * cols), xm_d(M * nblk), ym_mv(M * rows), ym_mm(M * rows);
        std::vector<int8_t> xm_q8(M * cols);
        for (size_t t = 0; t < M; ++t) {
            for (uint32_t c = 0; c < cols; ++c) xm[t * cols + c] = std::sin(static_cast<float>(c + t * 29) * 0.019f);
            quantize_row_q8_0(xm.data() + t * cols, xm_q8.data() + t * cols, xm_d.data() + t * nblk, cols);
            q4e::matvec_q6_0(cpu_pool, w_q6.data(), xm_q8.data() + t * cols, xm_d.data() + t * nblk,
                             ym_mv.data() + t * rows, rows, cols);
        }
        q4e::matmul_q6_0(cpu_pool, w_q6.data(), xm_q8.data(), xm_d.data(), cols, nblk,
                         ym_mm.data(), M, rows, cols);
        float md_mm = 0.0f;
        const double cos_mm = cosine_sim(ym_mv.data(), ym_mm.data(), M * rows, md_mm);
        const bool ok_mm = (cos_mm >= 0.999999 && md_mm < 1e-4f);
        printf("[%s] CPU matmul_q6_0 [M=4, 256x2048] cos=%.7f max_diff=%.6f\n",
               ok_mm ? "PASS" : "FAIL", cos_mm, md_mm);
        if (!ok_mm) all_ok = false;
    }

    // 2. Q4_0 matvec parity [256, 2048]
    {
        const uint32_t rows = 256, cols = 2048;
        const uint32_t nblk = cols / 32;
        const size_t w_bytes = static_cast<size_t>(rows) * nblk * 18ULL;
        std::vector<uint8_t> w_src(w_bytes);
        for (size_t r = 0; r < rows; ++r) {
            for (size_t b = 0; b < nblk; ++b) {
                uint8_t* blk = w_src.data() + (r * nblk + b) * 18;
                const uint16_t sc = ((r + b) % 2 == 0) ? 0x3800u : 0x3C00u;
                std::memcpy(blk, &sc, 2);
                for (int k = 0; k < 16; ++k) {
                    blk[2 + k] = static_cast<uint8_t>((r * 29 + b * 11 + k * 37) & 0xFFu);
                }
            }
        }
        void* w_host = nullptr;
        uint64_t w_va = 0;
        if (!htp.alloc_static_buffer(w_src.data(), w_bytes, w_host, w_va)) {
            fprintf(stderr, "[FAIL] Q4_0 DMA alloc failed\n");
            return false;
        }
        std::vector<float> x(cols);
        for (uint32_t c = 0; c < cols; ++c) x[c] = std::cos(static_cast<float>(c) * 0.027f);
        std::vector<int8_t> x_q8(cols);
        std::vector<float> x_d(nblk);
        quantize_row_q8_0(x.data(), x_q8.data(), x_d.data(), cols);

        std::vector<float> y_cpu(rows, 0.0f), y_npu(rows, 0.0f);
        q4e::matvec_q4_0(cpu_pool, w_src.data(), x_q8.data(), x_d.data(), y_cpu.data(), rows, cols);
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = htp.matvec_q4_0(w_va, rows, cols, x_q8.data(), x_d.data(), y_npu.data());
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        float md = 0.0f;
        const double cos = cosine_sim(y_cpu.data(), y_npu.data(), rows, md);
        printf("[%s] HTP Q4_0 [256x2048] cos=%.6f max_diff=%.6f (%.2f ms)\n",
               (ok && cos >= 0.9999) ? "PASS" : "FAIL", cos, md, ms);
        if (!ok || cos < 0.9999) all_ok = false;
    }

    // 3. Bit-sliced Expert SwiGLU parity (4-bit and HOBBIT 2-bit, hidden=2048, d_ff=512)
    {
        const uint32_t hidden = 2048, d_ff = 512;
        const uint32_t gate_blocks = d_ff * (hidden / 32);
        const uint32_t up_blocks = gate_blocks;
        const uint32_t down_blocks = hidden * (d_ff / 32);
        const uint32_t total_blocks = gate_blocks + up_blocks + down_blocks;
        const size_t raw_slice0 = static_cast<size_t>(total_blocks) * 10ULL;
        const uint32_t slice0_bytes = static_cast<uint32_t>(align_up_sz(raw_slice0, kDiskAlign));
        const size_t exp_bytes = static_cast<size_t>(slice0_bytes) +
                                 align_up_sz(static_cast<size_t>(total_blocks) * 8ULL, kDiskAlign);

        std::vector<uint8_t> exp_buf(exp_bytes, 0);
        uint16_t* scales = reinterpret_cast<uint16_t*>(exp_buf.data());
        uint8_t* q_hi = exp_buf.data() + static_cast<size_t>(total_blocks) * 2ULL;
        uint8_t* q_lo = exp_buf.data() + slice0_bytes;
        for (uint32_t b = 0; b < total_blocks; ++b) {
            scales[b] = (b % 3 == 0) ? 0x3400u : 0x3800u; // 0.25 / 0.5
        }
        for (size_t i = 0; i < static_cast<size_t>(total_blocks) * 8ULL; ++i) {
            q_hi[i] = static_cast<uint8_t>((i * 73 + 19) & 0xFFu);
            q_lo[i] = static_cast<uint8_t>((i * 41 + 53) & 0xFFu);
        }

        void* exp_host = nullptr;
        uint64_t exp_va = 0;
        if (!htp.alloc_static_buffer(exp_buf.data(), exp_bytes, exp_host, exp_va)) {
            fprintf(stderr, "[FAIL] Expert DMA alloc failed\n");
            return false;
        }

        std::vector<float> x(hidden);
        for (uint32_t i = 0; i < hidden; ++i) x[i] = std::sin(static_cast<float>(i) * 0.019f) * 0.5f;
        std::vector<int8_t> x_q8(hidden), inter_q8(d_ff);
        std::vector<float> x_d(hidden / 32), inter_d(d_ff / 32);
        quantize_row_q8_0(x.data(), x_q8.data(), x_d.data(), hidden);

        // Verify NEON vexpf_fast precision and fused bitsliced gate+up kernels
        {
            const float exp_rel = verify_neon_exp_max_rel_err();
            const bool exp_ok = (exp_rel < 2e-6f);
            printf("[%s] NEON vexpf_fast [-20..20] max_rel_err=%.3e\n",
                   exp_ok ? "PASS" : "FAIL", static_cast<double>(exp_rel));
            if (!exp_ok) all_ok = false;

            for (int is_2bit : {0, 1}) {
                std::vector<float> sep_g(d_ff), sep_u(d_ff), fus_g(d_ff), fus_u(d_ff);
                if (is_2bit) {
                    matvec_q4_0_bitsliced_2bit(cpu_pool, scales, q_hi, 0, x_q8.data(), x_d.data(), sep_g.data(), d_ff, hidden);
                    matvec_q4_0_bitsliced_2bit(cpu_pool, scales, q_hi, gate_blocks, x_q8.data(), x_d.data(), sep_u.data(), d_ff, hidden);
                    matvec_q4_0_bitsliced_gate_up_2bit(cpu_pool, scales, q_hi, 0, gate_blocks, x_q8.data(), x_d.data(),
                                                       fus_g.data(), fus_u.data(), d_ff, hidden);
                } else {
                    matvec_q4_0_bitsliced_full(cpu_pool, scales, q_hi, q_lo, 0, x_q8.data(), x_d.data(), sep_g.data(), d_ff, hidden);
                    matvec_q4_0_bitsliced_full(cpu_pool, scales, q_hi, q_lo, gate_blocks, x_q8.data(), x_d.data(), sep_u.data(), d_ff, hidden);
                    matvec_q4_0_bitsliced_gate_up_full(cpu_pool, scales, q_hi, q_lo, 0, gate_blocks, x_q8.data(), x_d.data(),
                                                       fus_g.data(), fus_u.data(), d_ff, hidden);
                }
                float mdg = 0.0f, mdu = 0.0f;
                const double cosg = cosine_sim(sep_g.data(), fus_g.data(), d_ff, mdg);
                const double cosu = cosine_sim(sep_u.data(), fus_u.data(), d_ff, mdu);
                const float mdf = std::max(mdg, mdu);
                const double cosf = std::min(cosg, cosu);
                const bool gu_ok = (cosf >= 0.9999999 && mdf <= 1e-6f);
                printf("[%s] CPU fused gate+up (%s) cos=%.7f max_diff=%.6f\n",
                       gu_ok ? "PASS" : "FAIL", is_2bit ? "HOBBIT-2bit" : "4-bit", cosf, mdf);
                if (!gu_ok) all_ok = false;
            }
        }

        // Verify matvec_multi parity and quantize_f32_to_q4_0 accuracy
        {
            const uint32_t mr_q8 = 64, mr_f32 = 256, mc = hidden;
            const uint32_t nblk_mc = mc / 32;
            std::vector<uint8_t> w_q8(static_cast<size_t>(mr_q8) * nblk_mc * 34ULL);
            for (size_t r = 0; r < mr_q8; ++r) {
                for (size_t b = 0; b < nblk_mc; ++b) {
                    uint8_t* blk = w_q8.data() + (r * nblk_mc + b) * 34;
                    const uint16_t sc = ((r + b) % 2 == 0) ? 0x3800u : 0x3C00u;
                    std::memcpy(blk, &sc, 2);
                    for (int k = 0; k < 32; ++k) {
                        blk[2 + k] = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>((r * 7 + b * 11 + k * 3) % 51) - 25));
                    }
                }
            }
            std::vector<float> w_f32(static_cast<size_t>(mr_f32) * mc);
            for (size_t r = 0; r < mr_f32; ++r) {
                for (size_t c = 0; c < mc; ++c) {
                    w_f32[r * mc + c] = std::sin(static_cast<float>(r * 13 + c) * 0.017f);
                }
            }
            std::vector<float> ref_q8(mr_q8), ref_f32(mr_f32), mul_q8(mr_q8), mul_f32(mr_f32);
            matvec(cpu_pool, DType::Q8_0, w_q8.data(), x.data(), x_q8.data(), x_d.data(), ref_q8.data(), mr_q8, mc);
            matvec(cpu_pool, DType::F32, w_f32.data(), x.data(), x_q8.data(), x_d.data(), ref_f32.data(), mr_f32, mc);
            const MatvecTask tasks[2] = {
                {DType::Q8_0, w_q8.data(),  mul_q8.data(),  mr_q8},
                {DType::F32,  w_f32.data(), mul_f32.data(), mr_f32},
            };
            matvec_multi(cpu_pool, tasks, 2, x.data(), x_q8.data(), x_d.data(), mc);
            float md_mm = 0.0f;
            for (size_t i = 0; i < mr_q8; ++i) md_mm = std::max(md_mm, std::fabs(ref_q8[i] - mul_q8[i]));
            for (size_t i = 0; i < mr_f32; ++i) md_mm = std::max(md_mm, std::fabs(ref_f32[i] - mul_f32[i]));
            const bool mm_ok = (md_mm <= 1e-6f);
            printf("[%s] CPU matvec_multi (Q8_0+F32) max_diff=%.3e\n", mm_ok ? "PASS" : "FAIL", static_cast<double>(md_mm));
            if (!mm_ok) all_ok = false;

            std::vector<uint8_t> w_q4(static_cast<size_t>(mr_f32) * nblk_mc * 18ULL);
            quantize_f32_to_q4_0(w_f32.data(), w_q4.data(), mr_f32, mc);
            std::vector<float> y_q4(mr_f32);
            q4e::matvec_q4_0(cpu_pool, w_q4.data(), x_q8.data(), x_d.data(), y_q4.data(), mr_f32, mc);
            float md_q4 = 0.0f;
            const double cos_q4 = cosine_sim(ref_f32.data(), y_q4.data(), mr_f32, md_q4);
            const bool q4_ok = (cos_q4 >= 0.99);
            printf("[%s] CPU quantize_f32_to_q4_0 [256x2048] cos=%.6f max_diff=%.6f\n",
                   q4_ok ? "PASS" : "FAIL", cos_q4, md_q4);
            if (!q4_ok) all_ok = false;
        }

        // Verify CPU batched bitsliced matmul (M=1..4) vs per-row matvec
        {
            const size_t nblk_h = hidden / 32;
            const size_t q8_stride = nblk_h * 32;
            const size_t maxM = 4;
            std::vector<int8_t> xm_q8(maxM * q8_stride);
            std::vector<float> xm_d(maxM * nblk_h);
            for (size_t t = 0; t < maxM; ++t) {
                std::vector<float> xt(hidden);
                for (uint32_t i = 0; i < hidden; ++i) {
                    xt[i] = std::sin(static_cast<float>(i + 11u * t) * 0.019f) * (0.4f + 0.1f * static_cast<float>(t));
                }
                quantize_row_q8_0(xt.data(), xm_q8.data() + t * q8_stride, xm_d.data() + t * nblk_h, hidden);
            }
            for (int is_2bit : {0, 1}) {
                for (size_t M : {size_t(1), size_t(2), size_t(3), size_t(4)}) {
                    std::vector<float> ym_mm(M * d_ff, 0.0f), ym_mv(M * d_ff, 0.0f);
                    if (is_2bit) {
                        matmul_q4_0_bitsliced_2bit(cpu_pool, scales, q_hi, 0,
                                                   xm_q8.data(), xm_d.data(), q8_stride, nblk_h,
                                                   ym_mm.data(), M, d_ff, hidden);
                        for (size_t t = 0; t < M; ++t) {
                            matvec_q4_0_bitsliced_2bit(cpu_pool, scales, q_hi, 0,
                                                       xm_q8.data() + t * q8_stride,
                                                       xm_d.data() + t * nblk_h,
                                                       ym_mv.data() + t * d_ff, d_ff, hidden);
                        }
                    } else {
                        matmul_q4_0_bitsliced_full(cpu_pool, scales, q_hi, q_lo, 0,
                                                   xm_q8.data(), xm_d.data(), q8_stride, nblk_h,
                                                   ym_mm.data(), M, d_ff, hidden);
                        for (size_t t = 0; t < M; ++t) {
                            matvec_q4_0_bitsliced_full(cpu_pool, scales, q_hi, q_lo, 0,
                                                       xm_q8.data() + t * q8_stride,
                                                       xm_d.data() + t * nblk_h,
                                                       ym_mv.data() + t * d_ff, d_ff, hidden);
                        }
                    }
                    float md_bs = 0.0f;
                    const double cos_bs = cosine_sim(ym_mv.data(), ym_mm.data(), M * d_ff, md_bs);
                    const bool bs_ok = (cos_bs >= 0.999999 && md_bs <= 1e-4f);
                    printf("[%s] CPU matmul_q4_0_bitsliced_%s [M=%zu, %ux%u] cos=%.7f max_diff=%.3e\n",
                           bs_ok ? "PASS" : "FAIL",
                           is_2bit ? "2bit" : "full", M, d_ff, hidden, cos_bs, static_cast<double>(md_bs));
                    if (!bs_ok) all_ok = false;
                }
            }
        }

        auto run_cpu_exp = [&](int is_2bit, float rw, std::vector<float>& y_cpu) {
            std::vector<float> eg(d_ff), eu(d_ff);
            if (is_2bit) {
                matvec_q4_0_bitsliced_gate_up_2bit(cpu_pool, scales, q_hi, 0, gate_blocks,
                                                   x_q8.data(), x_d.data(), eg.data(), eu.data(), d_ff, hidden);
            } else {
                matvec_q4_0_bitsliced_gate_up_full(cpu_pool, scales, q_hi, q_lo, 0, gate_blocks,
                                                   x_q8.data(), x_d.data(), eg.data(), eu.data(), d_ff, hidden);
            }
            silu_mul_inplace(eg.data(), eu.data(), d_ff);
            quantize_row_q8_0(eg.data(), inter_q8.data(), inter_d.data(), d_ff);
            y_cpu.assign(hidden, 0.0f);
            if (is_2bit) {
                matvec_q4_0_bitsliced_2bit(cpu_pool, scales, q_hi, gate_blocks + up_blocks,
                                           inter_q8.data(), inter_d.data(), y_cpu.data(), hidden, d_ff);
            } else {
                matvec_q4_0_bitsliced_full(cpu_pool, scales, q_hi, q_lo, gate_blocks + up_blocks,
                                           inter_q8.data(), inter_d.data(), y_cpu.data(), hidden, d_ff);
            }
            for (uint32_t j = 0; j < hidden; ++j) y_cpu[j] *= rw;
        };

        for (int is_2bit : {0, 1}) {
            std::vector<float> y_cpu, y_npu(hidden, 0.0f);
            const float rw = 0.75f;
            run_cpu_exp(is_2bit, rw, y_cpu);

            const uint64_t vas[1] = {exp_va};
            const float rws[1] = {rw};
            const int32_t flags[1] = {is_2bit};
            const auto t0 = std::chrono::steady_clock::now();
            const bool ok = htp.run_experts_swiglu_batch(
                vas, rws, flags, 1,
                slice0_bytes, total_blocks, gate_blocks, up_blocks, down_blocks,
                hidden, d_ff, x.data(), y_npu.data());
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

            float md = 0.0f;
            const double cos = cosine_sim(y_cpu.data(), y_npu.data(), hidden, md);
            printf("[%s] HTP Expert SwiGLU (%s) [h=%u d_ff=%u] cos=%.6f max_diff=%.6f (%.2f ms)\n",
                   (ok && cos >= 0.9999) ? "PASS" : "FAIL",
                   is_2bit ? "HOBBIT-2bit" : "4-bit",
                   hidden, d_ff, cos, md, ms);
            if (!ok || cos < 0.9999) all_ok = false;
        }

        // Batch-scaling benchmark (count = 1, 2, 4, 8) + CPU 1-expert baseline
        {
            std::vector<float> y_cpu_1(hidden, 0.0f);
            run_cpu_exp(0, 1.0f, y_cpu_1);
            // Warmup CPU 1-expert
            {
                std::vector<float> y_tmp(hidden, 0.0f);
                run_cpu_exp(0, 1.0f, y_tmp);
            }
            const int cpu_iters = 10;
            const auto ct0 = std::chrono::steady_clock::now();
            for (int it = 0; it < cpu_iters; ++it) {
                std::vector<float> y_tmp(hidden, 0.0f);
                run_cpu_exp(0, 1.0f, y_tmp);
            }
            const double cpu_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - ct0).count() / cpu_iters;
            printf("[Bench] CPU 1-expert SwiGLU (4-bit, %d threads): %.3f ms/expert\n",
                   cpu_pool.size(), cpu_ms);

            for (int cnt : {1, 2, 4, 8}) {
                std::vector<uint64_t> b_vas(static_cast<size_t>(cnt), exp_va);
                std::vector<float> b_rws(static_cast<size_t>(cnt), 1.0f);
                std::vector<int32_t> b_flags(static_cast<size_t>(cnt), 0);
                std::vector<float> b_out(hidden, 0.0f);
                std::vector<float> ref_sum(hidden, 0.0f);
                for (uint32_t j = 0; j < hidden; ++j) ref_sum[j] = static_cast<float>(cnt) * y_cpu_1[j];

                // Warmup
                bool ok_b = htp.run_experts_swiglu_batch(
                    b_vas.data(), b_rws.data(), b_flags.data(), cnt,
                    slice0_bytes, total_blocks, gate_blocks, up_blocks, down_blocks,
                    hidden, d_ff, x.data(), b_out.data());
                const int iters = 10;
                const auto bt0 = std::chrono::steady_clock::now();
                for (int it = 0; it < iters && ok_b; ++it) {
                    ok_b = htp.run_experts_swiglu_batch(
                        b_vas.data(), b_rws.data(), b_flags.data(), cnt,
                        slice0_bytes, total_blocks, gate_blocks, up_blocks, down_blocks,
                        hidden, d_ff, x.data(), b_out.data());
                }
                const double b_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - bt0).count() / iters;
                float md = 0.0f;
                const double cos = cosine_sim(ref_sum.data(), b_out.data(), hidden, md);
                printf("[%s] HTP batch=%d (4-bit): %.3f ms/batch (%.3f ms/expert) cos=%.6f max_diff=%.6f\n",
                       (ok_b && cos >= 0.9999) ? "PASS" : "FAIL",
                       cnt, b_ms, b_ms / cnt, cos, md);
                if (!ok_b || cos < 0.9999) all_ok = false;
            }
        }
    }

    return all_ok;
}

} // namespace q4e

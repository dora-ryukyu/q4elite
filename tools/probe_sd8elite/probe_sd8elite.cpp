// Phase 0 standalone Android ARM64 hardware probe for Snapdragon 8 Elite (SM8750)
// Pure Bionic NDK C++20 binary (zero Termux/vendor link-time dependencies).

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <arm_neon.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/system_properties.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

double elapsed_sec(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double>(t1 - t0).count();
}

std::string get_sys_prop(const char* name) {
    char buf[PROP_VALUE_MAX] = {0};
    int len = __system_property_get(name, buf);
    if (len <= 0) return "<unset>";
    return std::string(buf, static_cast<size_t>(len));
}

std::string read_small_file(const char* path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return "";
    char buf[4096];
    ssize_t n = read(fd, buf, sizeof(buf) - 1);
    close(fd);
    if (n <= 0) return "";
    buf[n] = '\0';
    std::string s(buf);
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == '\0')) {
        s.pop_back();
    }
    return s;
}

struct MemInfo {
    double total_mb = 0.0;
    double available_mb = 0.0;
    double swap_total_mb = 0.0;
    double swap_free_mb = 0.0;
};

MemInfo read_meminfo() {
    MemInfo m;
    std::ifstream ifs("/proc/meminfo");
    std::string line;
    while (std::getline(ifs, line)) {
        std::istringstream iss(line);
        std::string key;
        double kb = 0.0;
        if (!(iss >> key >> kb)) continue;
        if (key == "MemTotal:") m.total_mb = kb / 1024.0;
        else if (key == "MemAvailable:") m.available_mb = kb / 1024.0;
        else if (key == "SwapTotal:") m.swap_total_mb = kb / 1024.0;
        else if (key == "SwapFree:") m.swap_free_mb = kb / 1024.0;
    }
    return m;
}

struct ProbeConfig {
    bool quick = false;
    bool skip_io = false;
    bool keep_io_file = false;
    bool mem_probe = false;
    size_t io_mb = 512;
    size_t mem_max_gb = 11;
    std::string io_file = "./q4probe_io.tmp";
    std::string json_path;
};

struct ProbeSummary {
    std::string model;
    std::string soc;
    std::string hyperos;
    std::string android_rel;
    std::string selinux_ctx;
    bool has_asimddp = false;
    bool has_i8mm = false;
    bool has_bf16 = false;
    bool has_sve = false;
    double mem_total_gb = 0.0;
    double mem_avail_gb = 0.0;

    bool cdsp_dlopen_ok = false;
    int cdsp_arch_ver = -1;
    int cdsp_unsigned_pd_cap = -1;
    int cdsp_unsigned_pd_ctrl_ret = -1;
    size_t rpcmem_max_mb = 0;
    bool opencl_ok = false;
    std::string opencl_device;
    bool qnn_htp_dlopen_ok = false;

    double cpu_peak_bw_gbs = 0.0;
    double cpu_q4_expert_ms_8t = 0.0;
    std::string io_uring_status = "unknown";
    bool io_odirect_ok = false;
    double engram_16x4k_p50_ms_4t = 0.0;
    double cold_q4_1t_gbs = 0.0;
    double cold_q4_4t_gbs = 0.0;
    double cold_2b_4t_gbs = 0.0;
    double mem_probe_max_ok_gb = 0.0;
};

void print_section(const char* title) {
    printf("\n====================================================================\n");
    printf(" %s\n", title);
    printf("====================================================================\n");
    fflush(stdout);
}

bool contains_token(const std::string& haystack, const char* token) {
    std::istringstream iss(haystack);
    std::string w;
    while (iss >> w) {
        if (w == token) return true;
    }
    return false;
}

// -----------------------------------------------------------------------------
// 1. System / CPU / ISA / SELinux / Memory Info
// -----------------------------------------------------------------------------
void probe_system_and_cpu(ProbeSummary& sum) {
    print_section("1. SYSTEM, CPU, ISA & MEMORY INFO");

    sum.model = get_sys_prop("ro.product.model");
    sum.soc = get_sys_prop("ro.soc.model");
    std::string platform = get_sys_prop("ro.board.platform");
    sum.android_rel = get_sys_prop("ro.build.version.release");
    std::string sdk = get_sys_prop("ro.build.version.sdk");
    sum.hyperos = get_sys_prop("ro.miui.ui.version.name");
    std::string fp = get_sys_prop("ro.build.fingerprint");
    sum.selinux_ctx = read_small_file("/proc/self/attr/current");
    if (sum.selinux_ctx.empty()) sum.selinux_ctx = "<unreadable>";

    printf("Model          : %s\n", sum.model.c_str());
    printf("SoC / Platform : %s / %s\n", sum.soc.c_str(), platform.c_str());
    printf("Android / OS   : Android %s (SDK %s) | HyperOS/MIUI: %s\n",
           sum.android_rel.c_str(), sdk.c_str(), sum.hyperos.c_str());
    printf("Fingerprint    : %s\n", fp.c_str());
    printf("UID / EUID     : %u / %u\n", static_cast<unsigned>(getuid()),
           static_cast<unsigned>(geteuid()));
    printf("SELinux Context: %s\n", sum.selinux_ctx.c_str());

    // Parse /proc/cpuinfo
    std::ifstream cpu_ifs("/proc/cpuinfo");
    std::string line;
    int cpu_count = 0;
    std::string features;
    while (std::getline(cpu_ifs, line)) {
        if (line.rfind("processor", 0) == 0) {
            cpu_count++;
        } else if (features.empty() && line.rfind("Features", 0) == 0) {
            auto colon = line.find(':');
            if (colon != std::string::npos) {
                features = line.substr(colon + 1);
            }
        }
    }

    sum.has_asimddp = contains_token(features, "asimddp");
    sum.has_i8mm = contains_token(features, "i8mm");
    sum.has_bf16 = contains_token(features, "bf16");
    bool has_asimdhp = contains_token(features, "asimdhp");
    bool has_fphp = contains_token(features, "fphp");
    sum.has_sve = contains_token(features, "sve") || contains_token(features, "sve2") ||
                  contains_token(features, "sme");

    printf("CPU Cores      : %d\n", cpu_count);
    printf("ISA Flags      : asimddp(SDOT)=%s | i8mm(SMMLA)=%s | bf16=%s | fp16(fphp/asimdhp)=%s/%s | SVE/SVE2/SME=%s\n",
           sum.has_asimddp ? "YES" : "NO",
           sum.has_i8mm ? "YES" : "NO",
           sum.has_bf16 ? "YES" : "NO",
           has_fphp ? "YES" : "NO",
           has_asimdhp ? "YES" : "NO",
           sum.has_sve ? "YES" : "NO (Expected on Oryon!)");
    if (!features.empty()) {
        printf("Raw Features   :%s\n", features.c_str());
    }

    printf("Core Max Freqs : ");
    bool printed_any_freq = false;
    for (int i = 0; i < std::max(cpu_count, 8); ++i) {
        std::string p = "/sys/devices/system/cpu/cpu" + std::to_string(i) + "/cpufreq/cpuinfo_max_freq";
        std::string f = read_small_file(p.c_str());
        if (!f.empty()) {
            long khz = std::atol(f.c_str());
            printf("cpu%d=%.2fGHz ", i, static_cast<double>(khz) / 1e6);
            printed_any_freq = true;
        }
    }
    if (!printed_any_freq) printf("<unreadable via sysfs>");
    printf("\n");

    MemInfo mi = read_meminfo();
    sum.mem_total_gb = mi.total_mb / 1024.0;
    sum.mem_avail_gb = mi.available_mb / 1024.0;
    printf("Memory         : Total=%.2f GB | Available=%.2f GB | Swap=%.2f / %.2f GB\n",
           mi.total_mb / 1024.0, mi.available_mb / 1024.0,
           mi.swap_free_mb / 1024.0, mi.swap_total_mb / 1024.0);
    fflush(stdout);
}

// -----------------------------------------------------------------------------
// 2. Hexagon HTP / FastRPC / QNN / Adreno OpenCL Probe
// -----------------------------------------------------------------------------
// Exact ABI constants verified from qualcomm/fastrpc/main/inc/remote.h & rpcmem.h
constexpr uint32_t kCdspDomainId = 3;
constexpr uint32_t kDsprpcGetDspInfo = 2;
constexpr uint32_t kDsprpcControlUnsignedModule = 2;
constexpr int kRpcmemHeapIdSystem = 25;
constexpr uint32_t kRpcmemDefaultFlags = 1;

struct RemoteDspCapability {
    uint32_t domain;
    uint32_t attribute_ID;
    uint32_t capability;
};

struct RemoteRpcControlUnsignedModule {
    int domain;
    int enable;
};

void check_path_access(const char* path) {
    struct stat st{};
    if (stat(path, &st) != 0) {
        printf("  [MISS] %-44s (errno=%d: %s)\n", path, errno, strerror(errno));
        return;
    }
    bool r = (access(path, R_OK) == 0);
    bool w = (access(path, W_OK) == 0);
    printf("  [OK]   %-44s (mode=%04o, R=%d, W=%d, size=%lld)\n",
           path, st.st_mode & 07777, r ? 1 : 0, w ? 1 : 0,
           static_cast<long long>(st.st_size));
}

void probe_npu_and_gpu(ProbeSummary& sum) {
    print_section("2. HEXAGON HTP v79 (FASTRPC / QNN) & ADRENO OPENCL PROBE");

    printf("Device nodes & vendor libraries:\n");
    const char* paths[] = {
        "/dev/fastrpc-cdsp",
        "/dev/fastrpc-cdsp-secure",
        "/dev/adsprpc-smd",
        "/dev/adsprpc-smd-secure",
        "/vendor/dsp/cdsp/fastrpc_shell_unsigned_3",
        "/vendor/dsp/cdsp/fastrpc_shell_3",
        "/vendor/lib64/libcdsprpc.so",
        "/vendor/lib64/libQnnHtp.so",
        "/vendor/lib64/libQnnHtpV79Stub.so",
        "/vendor/lib64/libQnnHtpV79Skel.so",
        "/vendor/lib64/libOpenCL.so",
        "/vendor/lib64/libOpenCL_adreno.so",
    };
    for (const char* p : paths) check_path_access(p);

    // Explicit dlopen without polluting LD_LIBRARY_PATH
    printf("\nFastRPC CDSP Probe (explicit dlopen):\n");
    void* cdsp_handle = dlopen("/vendor/lib64/libcdsprpc.so", RTLD_NOW);
    if (!cdsp_handle) {
        const char* e1 = dlerror();
        printf("  dlopen(/vendor/lib64/libcdsprpc.so) failed: %s\n", e1 ? e1 : "unknown");
        cdsp_handle = dlopen("libcdsprpc.so", RTLD_NOW);
        if (!cdsp_handle) {
            const char* e2 = dlerror();
            printf("  dlopen(libcdsprpc.so) failed: %s\n", e2 ? e2 : "unknown");
        }
    }

    if (cdsp_handle) {
        sum.cdsp_dlopen_ok = true;
        printf("  dlopen(libcdsprpc.so) : SUCCESS\n");

        using fn_handle_ctrl_t = int (*)(uint32_t, void*, uint32_t);
        using fn_sess_ctrl_t = int (*)(uint32_t, void*, uint32_t);
        auto fn_handle_ctrl = reinterpret_cast<fn_handle_ctrl_t>(
            dlsym(cdsp_handle, "remote_handle_control"));
        auto fn_sess_ctrl = reinterpret_cast<fn_sess_ctrl_t>(
            dlsym(cdsp_handle, "remote_session_control"));

        if (fn_handle_ctrl) {
            struct AttrItem { uint32_t id; const char* name; };
            const AttrItem attrs[] = {
                {0,  "DOMAIN_SUPPORT"},
                {1,  "UNSIGNED_PD_SUPPORT"},
                {2,  "HVX_SUPPORT_64B"},
                {3,  "HVX_SUPPORT_128B"},
                {4,  "VTCM_PAGE"},
                {5,  "VTCM_COUNT"},
                {6,  "ARCH_VER"},
                {7,  "HMX_SUPPORT_DEPTH"},
                {8,  "HMX_SUPPORT_SPATIAL"},
                {9,  "ASYNC_FASTRPC_SUPPORT"},
                {10, "STATUS_NOTIFICATION_SUPPORT"},
                {14, "DSP_IMAGE_CONFIG"},
            };
            for (const auto& a : attrs) {
                RemoteDspCapability cap{kCdspDomainId, a.id, 0};
                int ret = fn_handle_ctrl(kDsprpcGetDspInfo, &cap, sizeof(cap));
                if (ret == 0) {
                    printf("  CDSP %-28s (id=%2u): %u (0x%x)\n",
                           a.name, a.id, cap.capability, cap.capability);
                    if (a.id == 1) sum.cdsp_unsigned_pd_cap = static_cast<int>(cap.capability);
                    if (a.id == 6) sum.cdsp_arch_ver = static_cast<int>(cap.capability);
                } else {
                    printf("  CDSP %-28s (id=%2u): ERR ret=%d (0x%08x)\n",
                           a.name, a.id, ret, static_cast<uint32_t>(ret));
                }
            }
        } else {
            printf("  remote_handle_control symbol NOT FOUND\n");
        }

        if (fn_sess_ctrl) {
            RemoteRpcControlUnsignedModule req{static_cast<int>(kCdspDomainId), 1};
            int ret = fn_sess_ctrl(kDsprpcControlUnsignedModule, &req, sizeof(req));
            sum.cdsp_unsigned_pd_ctrl_ret = ret;
            printf("  remote_session_control(UNSIGNED_MODULE, domain=3, enable=1): ret=%d (0x%08x) -> %s\n",
                   ret, static_cast<uint32_t>(ret), (ret == 0) ? "SUCCESS (Unsigned PD READY!)" : "FAILED/BLOCKED");
        } else {
            printf("  remote_session_control symbol NOT FOUND\n");
        }

        // rpcmem DMA-BUF allocation probe
        printf("\nrpcmem DMA-BUF Allocation Probe (HEAP_ID_SYSTEM=25, CACHED=1):\n");
        using fn_rpcmem_init_t = void (*)(void);
        using fn_rpcmem_alloc2_t = void* (*)(int, uint32_t, size_t);
        using fn_rpcmem_alloc_t = void* (*)(int, uint32_t, int);
        using fn_rpcmem_to_fd_t = int (*)(void*);
        using fn_rpcmem_free_t = void (*)(void*);

        auto fn_init = reinterpret_cast<fn_rpcmem_init_t>(dlsym(cdsp_handle, "rpcmem_init"));
        auto fn_alloc2 = reinterpret_cast<fn_rpcmem_alloc2_t>(dlsym(cdsp_handle, "rpcmem_alloc2"));
        auto fn_alloc = reinterpret_cast<fn_rpcmem_alloc_t>(dlsym(cdsp_handle, "rpcmem_alloc"));
        auto fn_to_fd = reinterpret_cast<fn_rpcmem_to_fd_t>(dlsym(cdsp_handle, "rpcmem_to_fd"));
        auto fn_free = reinterpret_cast<fn_rpcmem_free_t>(dlsym(cdsp_handle, "rpcmem_free"));

        if (fn_init) fn_init();
        if ((fn_alloc2 || fn_alloc) && fn_free) {
            const size_t test_mbs[] = {64, 256, 512, 1024, 2048};
            for (size_t mb : test_mbs) {
                size_t bytes = mb * 1024ULL * 1024ULL;
                void* ptr = nullptr;
                if (fn_alloc2) {
                    ptr = fn_alloc2(kRpcmemHeapIdSystem, kRpcmemDefaultFlags, bytes);
                } else if (fn_alloc && bytes < (2048ULL * 1024ULL * 1024ULL)) {
                    ptr = fn_alloc(kRpcmemHeapIdSystem, kRpcmemDefaultFlags, static_cast<int>(bytes));
                } else {
                    printf("  %4zu MB : skipped (no rpcmem_alloc2 for >=2GB)\n", mb);
                    break;
                }
                if (!ptr) {
                    printf("  %4zu MB : FAILED (nullptr)\n", mb);
                    break;
                }
                int fd = fn_to_fd ? fn_to_fd(ptr) : -1;
                // Touch first and last page to ensure physical backing works
                volatile uint8_t* vp = static_cast<volatile uint8_t*>(ptr);
                vp[0] = 0x5A;
                vp[bytes - 1] = 0xA5;
                printf("  %4zu MB : OK (ptr=%p, dma_fd=%d)\n", mb, ptr, fd);
                sum.rpcmem_max_mb = mb;
                fn_free(ptr);
            }
        } else {
            printf("  rpcmem_alloc/free symbols NOT FOUND in libcdsprpc.so\n");
        }
        dlclose(cdsp_handle);
    }

    // QNN HTP dlopen test
    printf("\nQNN HTP Library Load Probe:\n");
    void* qnn_handle = dlopen("/vendor/lib64/libQnnHtp.so", RTLD_NOW);
    if (qnn_handle) {
        sum.qnn_htp_dlopen_ok = true;
        void* sym = dlsym(qnn_handle, "QnnInterface_getProviders");
        printf("  dlopen(/vendor/lib64/libQnnHtp.so): SUCCESS (QnnInterface_getProviders=%p)\n", sym);
        dlclose(qnn_handle);
    } else {
        const char* qe = dlerror();
        printf("  dlopen(/vendor/lib64/libQnnHtp.so): FAILED (%s)\n", qe ? qe : "unknown");
    }

    // Adreno OpenCL dlopen & device query
    printf("\nAdreno OpenCL Probe:\n");
    void* ocl = dlopen("/vendor/lib64/libOpenCL.so", RTLD_NOW);
    if (!ocl) ocl = dlopen("/vendor/lib64/libOpenCL_adreno.so", RTLD_NOW);
    if (!ocl) ocl = dlopen("libOpenCL.so", RTLD_NOW);
    if (!ocl) {
        const char* oe = dlerror();
        printf("  OpenCL dlopen FAILED: %s\n", oe ? oe : "unknown");
    } else {
        using cl_int = int32_t;
        using cl_uint = uint32_t;
        using cl_ulong = uint64_t;
        using cl_platform_id = void*;
        using cl_device_id = void*;

        auto fn_get_plats = reinterpret_cast<cl_int(*)(cl_uint, cl_platform_id*, cl_uint*)>(
            dlsym(ocl, "clGetPlatformIDs"));
        auto fn_get_devs = reinterpret_cast<cl_int(*)(cl_platform_id, cl_ulong, cl_uint, cl_device_id*, cl_uint*)>(
            dlsym(ocl, "clGetDeviceIDs"));
        auto fn_get_info = reinterpret_cast<cl_int(*)(cl_device_id, cl_uint, size_t, void*, size_t*)>(
            dlsym(ocl, "clGetDeviceInfo"));

        if (fn_get_plats && fn_get_devs && fn_get_info) {
            cl_platform_id plats[4]{};
            cl_uint num_plats = 0;
            if (fn_get_plats(4, plats, &num_plats) == 0 && num_plats > 0) {
                cl_device_id devs[4]{};
                cl_uint num_devs = 0;
                // CL_DEVICE_TYPE_GPU = 1 << 2 = 4
                if (fn_get_devs(plats[0], 4, 4, devs, &num_devs) == 0 && num_devs > 0) {
                    char name[256]{};
                    char ver[256]{};
                    cl_ulong global_mem = 0, max_alloc = 0, local_mem = 0;
                    cl_uint cu = 0;
                    fn_get_info(devs[0], 0x102B, sizeof(name), name, nullptr);        // CL_DEVICE_NAME
                    fn_get_info(devs[0], 0x102F, sizeof(ver), ver, nullptr);          // CL_DEVICE_VERSION
                    fn_get_info(devs[0], 0x101F, sizeof(global_mem), &global_mem, nullptr); // CL_DEVICE_GLOBAL_MEM_SIZE
                    fn_get_info(devs[0], 0x1010, sizeof(max_alloc), &max_alloc, nullptr);   // CL_DEVICE_MAX_MEM_ALLOC_SIZE
                    fn_get_info(devs[0], 0x1023, sizeof(local_mem), &local_mem, nullptr);   // CL_DEVICE_LOCAL_MEM_SIZE
                    fn_get_info(devs[0], 0x1002, sizeof(cu), &cu, nullptr);                 // CL_DEVICE_MAX_COMPUTE_UNITS
                    sum.opencl_ok = true;
                    sum.opencl_device = name;
                    printf("  OpenCL GPU     : %s (%s)\n", name, ver);
                    printf("  Compute Units  : %u | GlobalMem=%.2f GB | MaxAlloc=%.2f GB | LocalMem=%.1f KB\n",
                           cu,
                           static_cast<double>(global_mem) / (1024.0 * 1024.0 * 1024.0),
                           static_cast<double>(max_alloc) / (1024.0 * 1024.0 * 1024.0),
                           static_cast<double>(local_mem) / 1024.0);
                } else {
                    printf("  clGetDeviceIDs(GPU) returned no devices\n");
                }
            } else {
                printf("  clGetPlatformIDs returned no platforms\n");
            }
        } else {
            printf("  OpenCL entry points missing\n");
        }
        dlclose(ocl);
    }
    fflush(stdout);
}

// -----------------------------------------------------------------------------
// 3. Oryon CPU LPDDR5X Bandwidth & Simulated Q4_0 Expert GEMV Benchmark
// -----------------------------------------------------------------------------
// Repacked Q4_0-style structure (contiguous scales & nibbles in groups of 32)
// For clean aligned NEON SDOT microbenchmark: 16B nibbles + separate scales
void probe_cpu_benchmarks(const ProbeConfig& cfg, ProbeSummary& sum) {
    print_section("3. ORYON CPU LPDDR5X BANDWIDTH & Q4_0 EXPERT GEMV BENCHMARK");

    const size_t bw_mb = cfg.quick ? 128 : 256;
    const size_t bw_bytes = bw_mb * 1024ULL * 1024ULL;
    void* raw_buf = nullptr;
    if (posix_memalign(&raw_buf, 4096, bw_bytes) != 0 || !raw_buf) {
        printf("posix_memalign(%zu MB) failed!\n", bw_mb);
        return;
    }
    uint8_t* buf = static_cast<uint8_t*>(raw_buf);
    for (size_t off = 0; off < bw_bytes; off += 4096) {
        buf[off] = static_cast<uint8_t>((off >> 12) ^ 0x5Au);
    }

    printf("LPDDR5X Streaming Read Bandwidth (%zu MB buffer):\n", bw_mb);
    const int bw_threads[] = {1, 2, 4, 6, 8};
    volatile uint64_t global_sink = 0;

    for (int nt : bw_threads) {
        auto run_once = [&]() -> double {
            std::vector<std::thread> ths;
            std::atomic<uint64_t> acc{0};
            auto t0 = Clock::now();
            size_t chunk = (bw_bytes / static_cast<size_t>(nt)) & ~63ULL;
            for (int t = 0; t < nt; ++t) {
                ths.emplace_back([&, t]() {
                    const uint64_t* p = reinterpret_cast<const uint64_t*>(buf + t * chunk);
                    size_t n64 = chunk / sizeof(uint64_t);
                    uint64x2_t s0 = vdupq_n_u64(0);
                    uint64x2_t s1 = vdupq_n_u64(0);
                    uint64x2_t s2 = vdupq_n_u64(0);
                    uint64x2_t s3 = vdupq_n_u64(0);
                    for (size_t i = 0; i + 8 <= n64; i += 8) {
                        s0 = vaddq_u64(s0, vld1q_u64(p + i));
                        s1 = vaddq_u64(s1, vld1q_u64(p + i + 2));
                        s2 = vaddq_u64(s2, vld1q_u64(p + i + 4));
                        s3 = vaddq_u64(s3, vld1q_u64(p + i + 6));
                    }
                    uint64x2_t tot = vaddq_u64(vaddq_u64(s0, s1), vaddq_u64(s2, s3));
                    acc.fetch_add(vgetq_lane_u64(tot, 0) + vgetq_lane_u64(tot, 1),
                                  std::memory_order_relaxed);
                });
            }
            for (auto& th : ths) th.join();
            auto t1 = Clock::now();
            global_sink ^= acc.load(std::memory_order_relaxed);
            return static_cast<double>(bw_bytes) / (1e9 * elapsed_sec(t0, t1));
        };

        // Warmup + 5 iterations
        (void)run_once();
        double best_gbs = 0.0, sum_gbs = 0.0;
        const int iters = cfg.quick ? 3 : 5;
        for (int it = 0; it < iters; ++it) {
            double g = run_once();
            best_gbs = std::max(best_gbs, g);
            sum_gbs += g;
        }
        sum.cpu_peak_bw_gbs = std::max(sum.cpu_peak_bw_gbs, best_gbs);
        printf("  %d threads : avg = %6.2f GB/s | peak = %6.2f GB/s\n",
               nt, sum_gbs / iters, best_gbs);
    }
    free(raw_buf);

    // Simulated Qwen4 Single-Expert Q4_0 MatVec:
    // 3 projections (gate, up: 2048 -> 512, down: 512 -> 2048) = 3 * 2048 * 512 = 3,145,728 weights.
    // Repacked Q4_0 layout: 98,304 blocks of 32 weights = 1,572,864 B nibbles + 196,608 B scales = ~1.77 MB.
    constexpr size_t kNumRows = 3 * 512;       // 1536 output rows total (each of length 2048)
    constexpr size_t kRowK = 2048;             // 64 blocks of 32 per row
    constexpr size_t kBlocksPerRow = kRowK / 32;
    constexpr size_t kPackedBytes = kNumRows * kBlocksPerRow * 16; // 1.57 MB nibbles
    constexpr size_t kScaleElems = kNumRows * kBlocksPerRow;       // 98,304 floats/fp16s

    // Use a 64-expert rotating ring (64 * 1.77 MB = ~113 MB) so L2/L3 cache is defeated!
    constexpr size_t kRingExperts = 64;
    void* raw_q = nullptr;
    void* raw_d = nullptr;
    if (posix_memalign(&raw_q, 4096, kRingExperts * kPackedBytes) != 0 ||
        posix_memalign(&raw_d, 4096, kRingExperts * kScaleElems * sizeof(float)) != 0) {
        printf("Expert ring allocation failed\n");
        return;
    }
    uint8_t* w_q = static_cast<uint8_t*>(raw_q);
    float* w_d = static_cast<float*>(raw_d);
    for (size_t i = 0; i < kRingExperts * kPackedBytes; i += 4096) {
        w_q[i] = static_cast<uint8_t>(i * 7u + 3u);
    }
    for (size_t i = 0; i < kRingExperts * kScaleElems; i += 1024) {
        w_d[i] = 0.015625f;
    }

    std::vector<int8_t> act_q8(kRowK, 3);
    std::vector<float> act_d(kBlocksPerRow, 0.125f);
    std::vector<float> out(kNumRows, 0.0f);

    printf("\nSimulated Qwen4 Single-Expert Q4_0 GEMV (3 x 2048x512 = 1.77 MB, cache-busting 64-expert ring):\n");
    const int gemv_threads[] = {1, 4, 8};
    const int rounds = cfg.quick ? 32 : 64;

    for (int nt : gemv_threads) {
        auto run_expert = [&](size_t e_idx) {
            const uint8_t* eq = w_q + (e_idx % kRingExperts) * kPackedBytes;
            const float* ed = w_d + (e_idx % kRingExperts) * kScaleElems;
            std::vector<std::thread> ths;
            for (int t = 0; t < nt; ++t) {
                size_t r0 = (kNumRows * static_cast<size_t>(t)) / static_cast<size_t>(nt);
                size_t r1 = (kNumRows * static_cast<size_t>(t + 1)) / static_cast<size_t>(nt);
                ths.emplace_back([&, r0, r1]() {
                    const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
                    const int8x16_t bias = vdupq_n_s8(8);
                    for (size_t r = r0; r < r1; ++r) {
                        const uint8_t* rq = eq + r * kBlocksPerRow * 16;
                        const float* rd = ed + r * kBlocksPerRow;
                        float row_sum = 0.0f;
                        for (size_t b = 0; b < kBlocksPerRow; ++b) {
                            uint8x16_t qbytes = vld1q_u8(rq + b * 16);
                            int8x16_t lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(qbytes, mask_lo)), bias);
                            int8x16_t hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(qbytes, 4)), bias);
                            int8x16_t x0 = vld1q_s8(act_q8.data() + b * 32);
                            int8x16_t x1 = vld1q_s8(act_q8.data() + b * 32 + 16);
                            int32_t dot = 0;
#if defined(__ARM_FEATURE_DOTPROD)
                            int32x4_t acc = vdupq_n_s32(0);
                            acc = vdotq_s32(acc, lo, x0);
                            acc = vdotq_s32(acc, hi, x1);
                            dot = vaddvq_s32(acc);
#else
                            int16x8_t p0 = vmull_s8(vget_low_s8(lo), vget_low_s8(x0));
                            int16x8_t p1 = vmull_s8(vget_high_s8(lo), vget_high_s8(x0));
                            int16x8_t p2 = vmull_s8(vget_low_s8(hi), vget_low_s8(x1));
                            int16x8_t p3 = vmull_s8(vget_high_s8(hi), vget_high_s8(x1));
                            dot = vaddlvq_s16(vaddq_s16(vaddq_s16(p0, p1), vaddq_s16(p2, p3)));
#endif
                            row_sum += static_cast<float>(dot) * rd[b] * act_d[b];
                        }
                        out[r] = row_sum;
                    }
                });
            }
            for (auto& th : ths) th.join();
        };

        // Warmup
        for (int i = 0; i < 4; ++i) run_expert(static_cast<size_t>(i));
        auto t0 = Clock::now();
        for (int i = 0; i < rounds; ++i) run_expert(static_cast<size_t>(i));
        auto t1 = Clock::now();
        double ms_per_exp = elapsed_ms(t0, t1) / static_cast<double>(rounds);
        double eff_gbs = (static_cast<double>(kPackedBytes + kScaleElems * sizeof(float)) / 1e9) /
                         (ms_per_exp / 1e3);
        if (nt == 8) sum.cpu_q4_expert_ms_8t = ms_per_exp;
        printf("  %d threads : %.3f ms / expert | eff = %5.2f GB/s (sink=%.2f)\n",
               nt, ms_per_exp, eff_gbs, out[0]);
    }
    (void)global_sink;
    free(raw_q);
    free(raw_d);
    fflush(stdout);
}

// -----------------------------------------------------------------------------
// 4. UFS 4.1 Storage I/O Probe (safe fork()ed io_uring + O_DIRECT pread64)
// -----------------------------------------------------------------------------
std::string check_io_uring_safe() {
    int pfd[2]{-1, -1};
    if (pipe(pfd) != 0) return "pipe_failed";

    pid_t pid = fork();
    if (pid == 0) {
        close(pfd[0]);
        uint8_t params[120];
        memset(params, 0, sizeof(params));
        // __NR_io_uring_setup is 425 on Linux aarch64
        long ret = syscall(425L, 8U, params);
        int err = (ret < 0) ? errno : 0;
        if (ret >= 0) close(static_cast<int>(ret));
        (void)write(pfd[1], &err, sizeof(err));
        close(pfd[1]);
        _exit(ret >= 0 ? 0 : 1);
    }

    close(pfd[1]);
    int child_err = -1;
    ssize_t nread = read(pfd[0], &child_err, sizeof(child_err));
    close(pfd[0]);

    int status = 0;
    waitpid(pid, &status, 0);

    if (WIFSIGNALED(status)) {
        int sig = WTERMSIG(status);
        std::ostringstream oss;
        oss << "BLOCKED_BY_SECCOMP (signal=" << sig << ")";
        return oss.str();
    }
    if (WIFEXITED(status) && WEXITSTATUS(status) == 0) {
        return "ALLOWED (io_uring_setup succeeded!)";
    }
    if (nread == sizeof(child_err)) {
        std::ostringstream oss;
        oss << "BLOCKED_OR_UNSUPPORTED (errno=" << child_err << ": " << strerror(child_err) << ")";
        return oss.str();
    }
    return "UNKNOWN";
}

double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    size_t idx = static_cast<size_t>(std::floor(p * static_cast<double>(v.size() - 1)));
    return v[std::min(idx, v.size() - 1)];
}

void probe_storage_io(const ProbeConfig& cfg, ProbeSummary& sum) {
    print_section("4. UFS 4.1 STORAGE I/O & SECCOMP io_uring PROBE");

    sum.io_uring_status = check_io_uring_safe();
    printf("io_uring_setup(425) : %s\n", sum.io_uring_status.c_str());

    if (cfg.skip_io) {
        printf("Storage I/O benchmark skipped (--skip-io).\n");
        return;
    }

    const size_t total_bytes = cfg.io_mb * 1024ULL * 1024ULL;
    const size_t write_chunk = 4ULL * 1024ULL * 1024ULL;
    void* wbuf_raw = nullptr;
    if (posix_memalign(&wbuf_raw, 4096, write_chunk) != 0 || !wbuf_raw) {
        printf("Failed to allocate write buffer\n");
        return;
    }
    uint64_t* wbuf = static_cast<uint64_t*>(wbuf_raw);

    printf("Preparing %zu MB aligned test file at %s ...\n", cfg.io_mb, cfg.io_file.c_str());
    fflush(stdout);

    int wfd = open(cfg.io_file.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (wfd < 0) {
        printf("ERROR opening %s for write: errno=%d (%s)\n",
               cfg.io_file.c_str(), errno, strerror(errno));
        free(wbuf_raw);
        return;
    }

    uint64_t rng = 0x9E3779B97F4A7C15ULL;
    auto t_w0 = Clock::now();
    for (size_t done = 0; done < total_bytes; done += write_chunk) {
        size_t nwords = write_chunk / sizeof(uint64_t);
        for (size_t i = 0; i < nwords; ++i) {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            wbuf[i] = rng | 1ULL;
        }
        size_t written = 0;
        while (written < write_chunk) {
            ssize_t w = write(wfd, reinterpret_cast<const uint8_t*>(wbuf) + written,
                              write_chunk - written);
            if (w <= 0) {
                printf("Write error: errno=%d (%s)\n", errno, strerror(errno));
                close(wfd);
                free(wbuf_raw);
                return;
            }
            written += static_cast<size_t>(w);
        }
    }
    fsync(wfd);
    posix_fadvise(wfd, 0, static_cast<off_t>(total_bytes), POSIX_FADV_DONTNEED);
    close(wfd);
    free(wbuf_raw);
    printf("Test file written & page-cache dropped in %.1f ms\n",
           elapsed_ms(t_w0, Clock::now()));

    int rfd = open(cfg.io_file.c_str(), O_RDONLY | O_DIRECT);
    if (rfd >= 0) {
        sum.io_odirect_ok = true;
        printf("Opened test file with O_DIRECT: SUCCESS\n");
    } else {
        printf("WARNING: O_DIRECT open failed (errno=%d: %s); falling back to O_RDONLY + DONTNEED\n",
               errno, strerror(errno));
        rfd = open(cfg.io_file.c_str(), O_RDONLY);
        if (rfd < 0) {
            printf("ERROR opening test file for read: errno=%d (%s)\n", errno, strerror(errno));
            if (!cfg.keep_io_file) unlink(cfg.io_file.c_str());
            return;
        }
    }

    // Helper for parallel pread64
    auto next_rng = [](uint64_t& s) -> uint64_t {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    };

    // 4a. Engram Sim: 16 x 4KB random reads per batch
    {
        constexpr size_t kBlock = 4096;
        constexpr size_t kHeads = 16;
        const int batches = cfg.quick ? 40 : 100;
        const size_t max_blocks = total_bytes / kBlock;
        const int thread_counts[] = {1, 2, 4, 8};

        printf("\n[A] Engram Lookup Sim (16 x 4KB random O_DIRECT pread64 per batch, %d batches):\n",
               batches);
        void* rbuf_raw = nullptr;
        if (posix_memalign(&rbuf_raw, 4096, kHeads * kBlock) != 0) {
            close(rfd);
            return;
        }
        uint8_t* rbuf = static_cast<uint8_t*>(rbuf_raw);

        uint64_t off_rng = 0x123456789ABCDEF1ULL;
        std::vector<off_t> all_offsets(static_cast<size_t>(batches) * kHeads);
        for (size_t i = 0; i < all_offsets.size(); ++i) {
            all_offsets[i] = static_cast<off_t>((next_rng(off_rng) % max_blocks) * kBlock);
        }

        for (int nt : thread_counts) {
            std::vector<double> lats;
            lats.reserve(static_cast<size_t>(batches));
            for (int b = 0; b < batches; ++b) {
                if (!sum.io_odirect_ok) {
                    posix_fadvise(rfd, 0, static_cast<off_t>(total_bytes), POSIX_FADV_DONTNEED);
                }
                std::atomic<size_t> idx{0};
                auto t0 = Clock::now();
                std::vector<std::thread> ths;
                for (int t = 0; t < nt; ++t) {
                    ths.emplace_back([&]() {
                        while (true) {
                            size_t k = idx.fetch_add(1, std::memory_order_relaxed);
                            if (k >= kHeads) break;
                            off_t off = all_offsets[static_cast<size_t>(b) * kHeads + k];
                            ssize_t r = pread64(rfd, rbuf + k * kBlock, kBlock, off);
                            (void)r;
                        }
                    });
                }
                for (auto& th : ths) th.join();
                lats.push_back(elapsed_ms(t0, Clock::now()));
            }
            double p50 = percentile(lats, 0.50);
            double p95 = percentile(lats, 0.95);
            double p99 = percentile(lats, 0.99);
            double iops = (static_cast<double>(kHeads) / (p50 / 1000.0));
            if (nt == 4) sum.engram_16x4k_p50_ms_4t = p50;
            printf("  %d threads : p50 = %.3f ms | p95 = %.3f ms | p99 = %.3f ms | ~%.0f IOPS\n",
                   nt, p50, p95, p99, iops);
        }
        free(rbuf_raw);
    }

    // Helper for Cold Expert Streaming (Full Q4 vs Bit-Sliced HOBBIT 2-bit)
    auto bench_expert_stream = [&](const char* label, size_t chunk_bytes, bool record_q4) {
        const int num_reads = cfg.quick ? 24 : 64;
        const size_t max_slots = total_bytes / chunk_bytes;
        const int thread_counts[] = {1, 2, 4};

        printf("\n%s (%zu bytes = %zu x 4KB aligned, %d reads):\n",
               label, chunk_bytes, chunk_bytes / 4096, num_reads);

        uint64_t slot_rng = 0xCAFEBABE1337BEEFULL;
        std::vector<off_t> offs(static_cast<size_t>(num_reads));
        for (int i = 0; i < num_reads; ++i) {
            offs[static_cast<size_t>(i)] =
                static_cast<off_t>((next_rng(slot_rng) % std::max<size_t>(max_slots, 1)) * chunk_bytes);
        }

        for (int nt : thread_counts) {
            void* buf_raw = nullptr;
            if (posix_memalign(&buf_raw, 4096, static_cast<size_t>(nt) * chunk_bytes) != 0) return;
            uint8_t* tbuf = static_cast<uint8_t*>(buf_raw);

            if (!sum.io_odirect_ok) {
                posix_fadvise(rfd, 0, static_cast<off_t>(total_bytes), POSIX_FADV_DONTNEED);
            }

            std::atomic<int> next_i{0};
            std::vector<double> single_lats(static_cast<size_t>(num_reads), 0.0);

            auto t0 = Clock::now();
            std::vector<std::thread> ths;
            for (int t = 0; t < nt; ++t) {
                ths.emplace_back([&, t]() {
                    uint8_t* dst = tbuf + static_cast<size_t>(t) * chunk_bytes;
                    while (true) {
                        int idx = next_i.fetch_add(1, std::memory_order_relaxed);
                        if (idx >= num_reads) break;
                        auto r0 = Clock::now();
                        size_t done = 0;
                        off_t base = offs[static_cast<size_t>(idx)];
                        while (done < chunk_bytes) {
                            ssize_t r = pread64(rfd, dst + done, chunk_bytes - done,
                                                base + static_cast<off_t>(done));
                            if (r <= 0) break;
                            done += static_cast<size_t>(r);
                        }
                        single_lats[static_cast<size_t>(idx)] = elapsed_ms(r0, Clock::now());
                    }
                });
            }
            for (auto& th : ths) th.join();
            double total_sec = elapsed_sec(t0, Clock::now());
            double agg_gbs = (static_cast<double>(num_reads) * static_cast<double>(chunk_bytes)) /
                             (1e9 * total_sec);
            double p50 = percentile(single_lats, 0.50);
            double p95 = percentile(single_lats, 0.95);
            double avg_ms = (total_sec * 1000.0) / static_cast<double>(num_reads);

            if (record_q4) {
                if (nt == 1) sum.cold_q4_1t_gbs = agg_gbs;
                if (nt == 4) sum.cold_q4_4t_gbs = agg_gbs;
            } else {
                if (nt == 4) sum.cold_2b_4t_gbs = agg_gbs;
            }

            printf("  %d threads : amortized = %.3f ms/exp | single p50 = %.3f ms (p95=%.3f) | agg = %.2f GB/s\n",
                   nt, avg_ms, p50, p95, agg_gbs);
            free(buf_raw);
        }
    };

    // 1,712,128 B = 418 * 4096 (Full Q4_0 expert: 3 * 2048 * 512)
    bench_expert_stream("[B] Cold Expert Full Q4 Sim", 418ULL * 4096ULL, true);
    // 860,160 B = 210 * 4096 (HOBBIT 2-bit base slice)
    bench_expert_stream("[C] Cold Expert HOBBIT 2-bit Slice Sim", 210ULL * 4096ULL, false);

    close(rfd);
    if (!cfg.keep_io_file) {
        unlink(cfg.io_file.c_str());
        printf("\nRemoved temporary I/O file %s\n", cfg.io_file.c_str());
    }
    fflush(stdout);
}

// -----------------------------------------------------------------------------
// 5. Optional Safe HyperOS LMKD RAM Ceiling Probe (--mem-probe)
// -----------------------------------------------------------------------------
void probe_ram_ceiling(const ProbeConfig& cfg, ProbeSummary& sum) {
    if (!cfg.mem_probe) return;
    print_section("5. HYPEROS LMKD SAFE RAM CEILING PROBE (512 MB STEPS)");

    constexpr size_t kStepBytes = 512ULL * 1024ULL * 1024ULL;
    size_t max_steps = cfg.mem_max_gb * 2ULL;
    std::vector<void*> maps;
    maps.reserve(max_steps);

    for (size_t s = 1; s <= max_steps; ++s) {
        void* p = mmap(nullptr, kStepBytes, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) {
            printf("  Step %2zu (%.1f GB): mmap FAILED (errno=%d: %s)\n",
                   s, static_cast<double>(s) * 0.5, errno, strerror(errno));
            break;
        }
        volatile uint8_t* vp = static_cast<volatile uint8_t*>(p);
        for (size_t off = 0; off < kStepBytes; off += 4096) {
            vp[off] = static_cast<uint8_t>(((off >> 12) * 131u) | 1u);
        }
        maps.push_back(p);
        sum.mem_probe_max_ok_gb = static_cast<double>(s) * 0.5;
        MemInfo mi = read_meminfo();
        printf("  Allocated = %4.1f GB | MemAvailable = %5.2f GB | SwapFree = %4.2f GB\n",
               sum.mem_probe_max_ok_gb, mi.available_mb / 1024.0, mi.swap_free_mb / 1024.0);
        fflush(stdout);
    }

    for (void* p : maps) {
        munmap(p, kStepBytes);
    }
    printf("All probe RAM cleanly released via munmap.\n");
    fflush(stdout);
}

void write_json_summary(const std::string& path, const ProbeSummary& sum) {
    if (path.empty()) return;
    std::ofstream ofs(path);
    if (!ofs) {
        printf("WARNING: Could not write JSON summary to %s\n", path.c_str());
        return;
    }
    ofs << "{\n"
        << "  \"model\": \"" << sum.model << "\",\n"
        << "  \"soc\": \"" << sum.soc << "\",\n"
        << "  \"hyperos\": \"" << sum.hyperos << "\",\n"
        << "  \"android\": \"" << sum.android_rel << "\",\n"
        << "  \"selinux\": \"" << sum.selinux_ctx << "\",\n"
        << "  \"isa\": {\"asimddp\": " << (sum.has_asimddp ? "true" : "false")
        << ", \"i8mm\": " << (sum.has_i8mm ? "true" : "false")
        << ", \"bf16\": " << (sum.has_bf16 ? "true" : "false")
        << ", \"sve\": " << (sum.has_sve ? "true" : "false") << "},\n"
        << "  \"mem_total_gb\": " << std::fixed << std::setprecision(2) << sum.mem_total_gb << ",\n"
        << "  \"mem_avail_gb\": " << sum.mem_avail_gb << ",\n"
        << "  \"cdsp_dlopen_ok\": " << (sum.cdsp_dlopen_ok ? "true" : "false") << ",\n"
        << "  \"cdsp_arch_ver\": " << sum.cdsp_arch_ver << ",\n"
        << "  \"cdsp_unsigned_pd_cap\": " << sum.cdsp_unsigned_pd_cap << ",\n"
        << "  \"cdsp_unsigned_pd_ctrl_ret\": " << sum.cdsp_unsigned_pd_ctrl_ret << ",\n"
        << "  \"rpcmem_max_mb\": " << sum.rpcmem_max_mb << ",\n"
        << "  \"qnn_htp_dlopen_ok\": " << (sum.qnn_htp_dlopen_ok ? "true" : "false") << ",\n"
        << "  \"opencl_ok\": " << (sum.opencl_ok ? "true" : "false") << ",\n"
        << "  \"opencl_device\": \"" << sum.opencl_device << "\",\n"
        << "  \"cpu_peak_bw_gbs\": " << sum.cpu_peak_bw_gbs << ",\n"
        << "  \"cpu_q4_expert_ms_8t\": " << sum.cpu_q4_expert_ms_8t << ",\n"
        << "  \"io_uring_status\": \"" << sum.io_uring_status << "\",\n"
        << "  \"io_odirect_ok\": " << (sum.io_odirect_ok ? "true" : "false") << ",\n"
        << "  \"engram_16x4k_p50_ms_4t\": " << sum.engram_16x4k_p50_ms_4t << ",\n"
        << "  \"cold_q4_1t_gbs\": " << sum.cold_q4_1t_gbs << ",\n"
        << "  \"cold_q4_4t_gbs\": " << sum.cold_q4_4t_gbs << ",\n"
        << "  \"cold_2b_4t_gbs\": " << sum.cold_2b_4t_gbs << ",\n"
        << "  \"mem_probe_max_ok_gb\": " << sum.mem_probe_max_ok_gb << "\n"
        << "}\n";
    printf("JSON summary written to %s\n", path.c_str());
}

void print_usage(const char* argv0) {
    printf("Usage: %s [options]\n"
           "  --quick              Smaller I/O file (128MB) & fewer iterations\n"
           "  --io-file <path>     Temp file path for UFS probe (default ./q4probe_io.tmp)\n"
           "  --io-mb <N>          Temp file size in MB (default 512)\n"
           "  --keep-io-file       Do not delete temp file after probe\n"
           "  --skip-io            Skip UFS storage write/read benchmarks\n"
           "  --mem-probe          Run safe 512MB-step RAM ceiling probe (may trigger LMKD)\n"
           "  --mem-max-gb <N>     Max GB for --mem-probe (default 11)\n"
           "  --json <path>        Save JSON summary\n"
           "  --help               Show this message\n", argv0);
}

} // namespace

int main(int argc, char** argv) {
    ProbeConfig cfg;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--quick") {
            cfg.quick = true;
            if (cfg.io_mb == 512) cfg.io_mb = 128;
        } else if (a == "--io-file" && i + 1 < argc) {
            cfg.io_file = argv[++i];
        } else if (a == "--io-mb" && i + 1 < argc) {
            cfg.io_mb = static_cast<size_t>(std::stoul(argv[++i]));
        } else if (a == "--keep-io-file") {
            cfg.keep_io_file = true;
        } else if (a == "--skip-io") {
            cfg.skip_io = true;
        } else if (a == "--mem-probe") {
            cfg.mem_probe = true;
        } else if (a == "--mem-max-gb" && i + 1 < argc) {
            cfg.mem_max_gb = static_cast<size_t>(std::stoul(argv[++i]));
        } else if (a == "--json" && i + 1 < argc) {
            cfg.json_path = argv[++i];
        } else if (a == "--help" || a == "-h") {
            print_usage(argv[0]);
            return 0;
        } else {
            fprintf(stderr, "Unknown argument: %s\n", a.c_str());
            print_usage(argv[0]);
            return 1;
        }
    }

    printf("q4elite Phase 0 Hardware Probe (Snapdragon 8 Elite / SM8750)\n");
    ProbeSummary sum;
    probe_system_and_cpu(sum);
    probe_npu_and_gpu(sum);
    probe_cpu_benchmarks(cfg, sum);
    probe_storage_io(cfg, sum);
    probe_ram_ceiling(cfg, sum);

    print_section("SUMMARY & NPU PATH RECOMMENDATION");
    if (sum.cdsp_unsigned_pd_ctrl_ret == 0 && sum.cdsp_arch_ver > 0) {
        printf("=> NPU Status : Direct FastRPC Unsigned PD SUCCEEDED (arch=0x%x)! Custom HTP v79 Skel path is OPEN.\n",
               sum.cdsp_arch_ver);
    } else if (sum.qnn_htp_dlopen_ok) {
        printf("=> NPU Status : Direct Unsigned PD blocked (ctrl_ret=%d, cap=%d), but libQnnHtp.so loads. Try QNN Signed/System HTP or Adreno OpenCL.\n",
               sum.cdsp_unsigned_pd_ctrl_ret, sum.cdsp_unsigned_pd_cap);
    } else if (sum.opencl_ok) {
        printf("=> NPU Status : CDSP Unsigned PD unavailable from this context; Adreno OpenCL (%s) is READY as accelerator fallback.\n",
               sum.opencl_device.c_str());
    } else {
        printf("=> NPU Status : Neither CDSP nor OpenCL initialized from this context; check SELinux/Termux vs ADB/APK domain.\n");
    }
    write_json_summary(cfg.json_path, sum);
    return 0;
}

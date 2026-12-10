#define VK_NO_PROTOTYPES 1
#include <vulkan/vulkan.h>

#include "cpu_oryon/oryon_kernels.h"
#include "cpu_oryon/thread_pool.h"

#include <dlfcn.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace {

// ---------------------------------------------------------------------------
// Minimal OpenCL C ABI declarations (dynamically loaded from libOpenCL.so)
// ---------------------------------------------------------------------------
using cl_int                     = int32_t;
using cl_uint                    = uint32_t;
using cl_ulong                   = uint64_t;
using cl_bitfield                = uint64_t;
using cl_bool                    = uint32_t;
using cl_platform_id             = struct _cl_platform_id*;
using cl_device_id               = struct _cl_device_id*;
using cl_context                 = struct _cl_context*;
using cl_command_queue           = struct _cl_command_queue*;
using cl_mem                     = struct _cl_mem*;
using cl_program                 = struct _cl_program*;
using cl_kernel                  = struct _cl_kernel*;
using cl_event                   = struct _cl_event*;
using cl_device_type             = cl_bitfield;
using cl_platform_info           = cl_uint;
using cl_device_info             = cl_uint;
using cl_mem_flags               = cl_bitfield;
using cl_command_queue_properties= cl_bitfield;
using cl_map_flags               = cl_bitfield;
using cl_program_build_info      = cl_uint;
using cl_profiling_info          = cl_uint;
using cl_kernel_work_group_info  = cl_uint;
using cl_context_properties      = intptr_t;

constexpr cl_int  CL_SUCCESS                     = 0;
constexpr cl_bool CL_TRUE                        = 1;
constexpr cl_device_type CL_DEVICE_TYPE_GPU      = (1ULL << 2);
constexpr cl_device_type CL_DEVICE_TYPE_ALL      = 0xFFFFFFFFULL;

constexpr cl_platform_info CL_PLATFORM_VERSION   = 0x0901;
constexpr cl_platform_info CL_PLATFORM_NAME      = 0x0902;
constexpr cl_platform_info CL_PLATFORM_VENDOR    = 0x0903;

constexpr cl_device_info CL_DEVICE_MAX_COMPUTE_UNITS   = 0x1002;
constexpr cl_device_info CL_DEVICE_MAX_WORK_GROUP_SIZE = 0x1004;
constexpr cl_device_info CL_DEVICE_MAX_CLOCK_FREQUENCY = 0x100C;
constexpr cl_device_info CL_DEVICE_MAX_MEM_ALLOC_SIZE  = 0x1010;
constexpr cl_device_info CL_DEVICE_GLOBAL_MEM_SIZE     = 0x101F;
constexpr cl_device_info CL_DEVICE_LOCAL_MEM_SIZE      = 0x1023;
constexpr cl_device_info CL_DEVICE_NAME                = 0x102B;
constexpr cl_device_info CL_DEVICE_VENDOR              = 0x102C;
constexpr cl_device_info CL_DRIVER_VERSION             = 0x102D;
constexpr cl_device_info CL_DEVICE_VERSION             = 0x102F;
constexpr cl_device_info CL_DEVICE_EXTENSIONS          = 0x1030;

constexpr cl_mem_flags CL_MEM_READ_WRITE     = (1ULL << 0);
constexpr cl_mem_flags CL_MEM_WRITE_ONLY     = (1ULL << 1);
constexpr cl_mem_flags CL_MEM_READ_ONLY      = (1ULL << 2);
constexpr cl_mem_flags CL_MEM_USE_HOST_PTR   = (1ULL << 3);
constexpr cl_mem_flags CL_MEM_ALLOC_HOST_PTR = (1ULL << 4);
constexpr cl_mem_flags CL_MEM_COPY_HOST_PTR  = (1ULL << 5);

constexpr cl_command_queue_properties CL_QUEUE_PROFILING_ENABLE = (1ULL << 1);
constexpr cl_map_flags CL_MAP_WRITE = (1ULL << 1);

constexpr cl_program_build_info CL_PROGRAM_BUILD_LOG       = 0x1183;
constexpr cl_kernel_work_group_info CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE = 0x11B3;
constexpr cl_profiling_info CL_PROFILING_COMMAND_START     = 0x1282;
constexpr cl_profiling_info CL_PROFILING_COMMAND_END       = 0x1283;

struct ClApi {
    void* handle = nullptr;
    cl_int (*getPlatformIDs)(cl_uint, cl_platform_id*, cl_uint*) = nullptr;
    cl_int (*getPlatformInfo)(cl_platform_id, cl_platform_info, size_t, void*, size_t*) = nullptr;
    cl_int (*getDeviceIDs)(cl_platform_id, cl_device_type, cl_uint, cl_device_id*, cl_uint*) = nullptr;
    cl_int (*getDeviceInfo)(cl_device_id, cl_device_info, size_t, void*, size_t*) = nullptr;
    cl_context (*createContext)(const cl_context_properties*, cl_uint, const cl_device_id*,
                                void (*)(const char*, const void*, size_t, void*), void*, cl_int*) = nullptr;
    cl_int (*releaseContext)(cl_context) = nullptr;
    cl_command_queue (*createCommandQueue)(cl_context, cl_device_id, cl_command_queue_properties, cl_int*) = nullptr;
    cl_command_queue (*createCommandQueueWithProperties)(cl_context, cl_device_id, const cl_ulong*, cl_int*) = nullptr;
    cl_int (*releaseCommandQueue)(cl_command_queue) = nullptr;
    cl_mem (*createBuffer)(cl_context, cl_mem_flags, size_t, void*, cl_int*) = nullptr;
    cl_int (*releaseMemObject)(cl_mem) = nullptr;
    cl_program (*createProgramWithSource)(cl_context, cl_uint, const char**, const size_t*, cl_int*) = nullptr;
    cl_int (*buildProgram)(cl_program, cl_uint, const cl_device_id*, const char*,
                           void (*)(cl_program, void*), void*) = nullptr;
    cl_int (*getProgramBuildInfo)(cl_program, cl_device_id, cl_program_build_info, size_t, void*, size_t*) = nullptr;
    cl_int (*releaseProgram)(cl_program) = nullptr;
    cl_kernel (*createKernel)(cl_program, const char*, cl_int*) = nullptr;
    cl_int (*getKernelWorkGroupInfo)(cl_kernel, cl_device_id, cl_kernel_work_group_info, size_t, void*, size_t*) = nullptr;
    cl_int (*releaseKernel)(cl_kernel) = nullptr;
    cl_int (*setKernelArg)(cl_kernel, cl_uint, size_t, const void*) = nullptr;
    cl_int (*enqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint, const size_t*,
                                   const size_t*, const size_t*, cl_uint, const cl_event*, cl_event*) = nullptr;
    void*  (*enqueueMapBuffer)(cl_command_queue, cl_mem, cl_bool, cl_map_flags, size_t, size_t,
                               cl_uint, const cl_event*, cl_event*, cl_int*) = nullptr;
    cl_int (*enqueueUnmapMemObject)(cl_command_queue, cl_mem, void*, cl_uint, const cl_event*, cl_event*) = nullptr;
    cl_int (*enqueueReadBuffer)(cl_command_queue, cl_mem, cl_bool, size_t, size_t, void*,
                                cl_uint, const cl_event*, cl_event*) = nullptr;
    cl_int (*enqueueWriteBuffer)(cl_command_queue, cl_mem, cl_bool, size_t, size_t, const void*,
                                 cl_uint, const cl_event*, cl_event*) = nullptr;
    cl_int (*finish)(cl_command_queue) = nullptr;
    cl_int (*waitForEvents)(cl_uint, const cl_event*) = nullptr;
    cl_int (*getEventProfilingInfo)(cl_event, cl_profiling_info, size_t, void*, size_t*) = nullptr;
    cl_int (*releaseEvent)(cl_event) = nullptr;

    template <typename Fn>
    bool load_sym(const char* name, Fn& dst) {
        dst = reinterpret_cast<Fn>(dlsym(handle, name));
        if (!dst) {
            fprintf(stderr, "  dlsym(%s) missing: %s\n", name, dlerror());
            return false;
        }
        return true;
    }

    bool init() {
        handle = dlopen("/vendor/lib64/libOpenCL.so", RTLD_NOW);
        if (!handle) {
            const char* err1 = dlerror();
            fprintf(stderr, "[OpenCL] dlopen(/vendor/lib64/libOpenCL.so) failed: %s\n", err1 ? err1 : "unknown");
            handle = dlopen("libOpenCL.so", RTLD_NOW);
            if (!handle) {
                const char* err2 = dlerror();
                fprintf(stderr, "[OpenCL] dlopen(libOpenCL.so) failed: %s\n", err2 ? err2 : "unknown");
                return false;
            }
        }
        bool ok = true;
        ok &= load_sym("clGetPlatformIDs", getPlatformIDs);
        ok &= load_sym("clGetPlatformInfo", getPlatformInfo);
        ok &= load_sym("clGetDeviceIDs", getDeviceIDs);
        ok &= load_sym("clGetDeviceInfo", getDeviceInfo);
        ok &= load_sym("clCreateContext", createContext);
        ok &= load_sym("clReleaseContext", releaseContext);
        ok &= load_sym("clCreateBuffer", createBuffer);
        ok &= load_sym("clReleaseMemObject", releaseMemObject);
        ok &= load_sym("clCreateProgramWithSource", createProgramWithSource);
        ok &= load_sym("clBuildProgram", buildProgram);
        ok &= load_sym("clGetProgramBuildInfo", getProgramBuildInfo);
        ok &= load_sym("clReleaseProgram", releaseProgram);
        ok &= load_sym("clCreateKernel", createKernel);
        ok &= load_sym("clGetKernelWorkGroupInfo", getKernelWorkGroupInfo);
        ok &= load_sym("clReleaseKernel", releaseKernel);
        ok &= load_sym("clSetKernelArg", setKernelArg);
        ok &= load_sym("clEnqueueNDRangeKernel", enqueueNDRangeKernel);
        ok &= load_sym("clEnqueueMapBuffer", enqueueMapBuffer);
        ok &= load_sym("clEnqueueUnmapMemObject", enqueueUnmapMemObject);
        ok &= load_sym("clEnqueueReadBuffer", enqueueReadBuffer);
        ok &= load_sym("clEnqueueWriteBuffer", enqueueWriteBuffer);
        ok &= load_sym("clFinish", finish);
        ok &= load_sym("clWaitForEvents", waitForEvents);
        ok &= load_sym("clGetEventProfilingInfo", getEventProfilingInfo);
        ok &= load_sym("clReleaseEvent", releaseEvent);
        createCommandQueueWithProperties = reinterpret_cast<cl_command_queue(*)(cl_context, cl_device_id, const cl_ulong*, cl_int*)>(
            dlsym(handle, "clCreateCommandQueueWithProperties"));
        createCommandQueue = reinterpret_cast<cl_command_queue(*)(cl_context, cl_device_id, cl_command_queue_properties, cl_int*)>(
            dlsym(handle, "clCreateCommandQueue"));
        releaseCommandQueue = reinterpret_cast<cl_int(*)(cl_command_queue)>(dlsym(handle, "clReleaseCommandQueue"));
        if (!releaseCommandQueue || (!createCommandQueue && !createCommandQueueWithProperties)) {
            fprintf(stderr, "[OpenCL] Missing command queue entrypoints.\n");
            ok = false;
        }
        return ok;
    }

    ~ClApi() {
        if (handle) dlclose(handle);
    }
};

// ---------------------------------------------------------------------------
// Utility helpers
// ---------------------------------------------------------------------------
double read_vm_rss_mb() {
    FILE* f = std::fopen("/proc/self/status", "r");
    if (!f) return -1.0;
    char line[256];
    double mb = -1.0;
    while (std::fgets(line, sizeof(line), f)) {
        if (std::strncmp(line, "VmRSS:", 6) == 0) {
            long kb = 0;
            if (std::sscanf(line + 6, "%ld", &kb) == 1) {
                mb = static_cast<double>(kb) / 1024.0;
            }
            break;
        }
    }
    std::fclose(f);
    return mb;
}

double median_val(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

double cosine_sim(const float* a, const float* b, size_t n, double& max_diff) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    max_diff = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double va = a[i];
        const double vb = b[i];
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
        max_diff = std::max(max_diff, std::abs(va - vb));
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

uint16_t f32_to_f16_bits(float v) {
    __fp16 h = static_cast<__fp16>(v);
    uint16_t b = 0;
    std::memcpy(&b, &h, sizeof(b));
    return b;
}

void fill_deterministic_q8_0(uint8_t* dst, size_t rows, size_t cols, uint32_t seed) {
    const size_t nblk = cols / 32;
    const size_t row_bytes = nblk * 34;
    std::vector<uint8_t> base_row(row_bytes);
    uint32_t s = seed;
    auto rng = [&]() -> uint32_t {
        s = s * 1664525u + 1013904223u;
        return s;
    };
    // Build a 16-row pattern and tile it fast with per-row scale tweaks so fill takes ~50ms instead of seconds
    constexpr size_t kTile = 16;
    std::vector<uint8_t> tile(kTile * row_bytes);
    for (size_t tr = 0; tr < kTile; ++tr) {
        for (size_t b = 0; b < nblk; ++b) {
            uint8_t* blk = tile.data() + (tr * nblk + b) * 34;
            const float sc = 0.01f + 0.002f * static_cast<float>((tr * 7 + b) % 15);
            const uint16_t h = f32_to_f16_bits(sc);
            std::memcpy(blk, &h, 2);
            for (size_t i = 0; i < 32; ++i) {
                const int val = static_cast<int>((rng() >> 24) & 0xFFu) - 128;
                blk[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(std::clamp(val, -120, 120)));
            }
        }
    }
    for (size_t r = 0; r < rows; ++r) {
        uint8_t* row_dst = dst + r * row_bytes;
        std::memcpy(row_dst, tile.data() + (r % kTile) * row_bytes, row_bytes);
        // Slightly vary first block scale per row so rows aren't identical copies
        const float sc0 = 0.015f + 0.0001f * static_cast<float>(r & 255u);
        const uint16_t h0 = f32_to_f16_bits(sc0);
        std::memcpy(row_dst, &h0, 2);
    }
}

void pack_soa_from_q8_0(const uint8_t* src, uint8_t* dst_q, uint16_t* dst_d, size_t rows, size_t cols) {
    const size_t nblk = cols / 32;
    const size_t row_bytes = nblk * 34;
    for (size_t r = 0; r < rows; ++r) {
        const uint8_t* sr = src + r * row_bytes;
        uint8_t* dq = dst_q + r * cols;
        uint16_t* dd = dst_d + r * nblk;
        for (size_t b = 0; b < nblk; ++b) {
            const uint8_t* blk = sr + b * 34;
            std::memcpy(dd + b, blk, 2);
            std::memcpy(dq + b * 32, blk + 2, 32);
        }
    }
}

std::string get_cl_str(const ClApi& cl, cl_device_id dev, cl_device_info param) {
    size_t sz = 0;
    if (cl.getDeviceInfo(dev, param, 0, nullptr, &sz) != CL_SUCCESS || sz == 0) return {};
    std::string s(sz, '\0');
    cl.getDeviceInfo(dev, param, sz, s.data(), nullptr);
    while (!s.empty() && s.back() == '\0') s.pop_back();
    return s;
}

std::string get_plat_str(const ClApi& cl, cl_platform_id plat, cl_platform_info param) {
    size_t sz = 0;
    if (cl.getPlatformInfo(plat, param, 0, nullptr, &sz) != CL_SUCCESS || sz == 0) return {};
    std::string s(sz, '\0');
    cl.getPlatformInfo(plat, param, sz, s.data(), nullptr);
    while (!s.empty() && s.back() == '\0') s.pop_back();
    return s;
}

// ---------------------------------------------------------------------------
// 1. Vulkan Compute Probe
// ---------------------------------------------------------------------------
void probe_vulkan() {
    printf("=== [1] Vulkan Compute Probe ===\n");
    void* vk_lib = dlopen("/system/lib64/libvulkan.so", RTLD_NOW);
    if (!vk_lib) {
        printf("  dlopen(/system/lib64/libvulkan.so) failed: %s\n\n", dlerror());
        return;
    }
    auto vkGetInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
        dlsym(vk_lib, "vkGetInstanceProcAddr"));
    if (!vkGetInstanceProcAddr) {
        printf("  vkGetInstanceProcAddr missing\n\n");
        dlclose(vk_lib);
        return;
    }
    auto vkCreateInstance = reinterpret_cast<PFN_vkCreateInstance>(
        vkGetInstanceProcAddr(nullptr, "vkCreateInstance"));
    if (!vkCreateInstance) {
        printf("  vkCreateInstance missing\n\n");
        dlclose(vk_lib);
        return;
    }

    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "q4e_gpu_probe";
    app.apiVersion = VK_API_VERSION_1_3;

    VkInstanceCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ci.pApplicationInfo = &app;

    VkInstance inst = VK_NULL_HANDLE;
    VkResult res = vkCreateInstance(&ci, nullptr, &inst);
    if (res != VK_SUCCESS) {
        app.apiVersion = VK_API_VERSION_1_1;
        res = vkCreateInstance(&ci, nullptr, &inst);
    }
    if (res != VK_SUCCESS || inst == VK_NULL_HANDLE) {
        printf("  vkCreateInstance failed: %d\n\n", static_cast<int>(res));
        dlclose(vk_lib);
        return;
    }

    auto vkDestroyInstance = reinterpret_cast<PFN_vkDestroyInstance>(
        vkGetInstanceProcAddr(inst, "vkDestroyInstance"));
    auto vkEnumeratePhysicalDevices = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(
        vkGetInstanceProcAddr(inst, "vkEnumeratePhysicalDevices"));
    auto vkGetPhysicalDeviceProperties = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(
        vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceProperties"));
    auto vkGetPhysicalDeviceProperties2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
        vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceProperties2"));
    auto vkGetPhysicalDeviceMemoryProperties = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
        vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceMemoryProperties"));
    auto vkEnumerateDeviceExtensionProperties = reinterpret_cast<PFN_vkEnumerateDeviceExtensionProperties>(
        vkGetInstanceProcAddr(inst, "vkEnumerateDeviceExtensionProperties"));

    uint32_t dev_count = 0;
    vkEnumeratePhysicalDevices(inst, &dev_count, nullptr);
    std::vector<VkPhysicalDevice> devs(dev_count);
    if (dev_count > 0) vkEnumeratePhysicalDevices(inst, &dev_count, devs.data());
    printf("  Physical devices: %u\n", dev_count);

    for (uint32_t di = 0; di < dev_count; ++di) {
        VkPhysicalDeviceProperties props{};
        VkPhysicalDeviceSubgroupProperties sg{};
        sg.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
        VkPhysicalDeviceProperties2 p2{};
        p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        p2.pNext = &sg;
        if (vkGetPhysicalDeviceProperties2) {
            vkGetPhysicalDeviceProperties2(devs[di], &p2);
            props = p2.properties;
        } else {
            vkGetPhysicalDeviceProperties(devs[di], &props);
        }
        printf("  [%u] %s | API %u.%u.%u | driver=0x%08x\n",
               di, props.deviceName,
               VK_API_VERSION_MAJOR(props.apiVersion),
               VK_API_VERSION_MINOR(props.apiVersion),
               VK_API_VERSION_PATCH(props.apiVersion),
               props.driverVersion);
        printf("      maxStorageBufferRange=%u MB | maxComputeWGInv=%u | sharedMem=%u KB | subgroupSize=%u ops=0x%x\n",
               props.limits.maxStorageBufferRange / (1024u * 1024u),
               props.limits.maxComputeWorkGroupInvocations,
               props.limits.maxComputeSharedMemorySize / 1024u,
               sg.subgroupSize, sg.supportedOperations);

        VkPhysicalDeviceMemoryProperties mp{};
        vkGetPhysicalDeviceMemoryProperties(devs[di], &mp);
        for (uint32_t h = 0; h < mp.memoryHeapCount; ++h) {
            printf("      Heap %u: %.1f MB (flags=0x%x)\n",
                   h, static_cast<double>(mp.memoryHeaps[h].size) / (1024.0 * 1024.0),
                   mp.memoryHeaps[h].flags);
        }
        for (uint32_t t = 0; t < mp.memoryTypeCount; ++t) {
            printf("      MemType %u: heap=%u flags=0x%x%s%s%s\n",
                   t, mp.memoryTypes[t].heapIndex, mp.memoryTypes[t].propertyFlags,
                   (mp.memoryTypes[t].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) ? " DEVICE_LOCAL" : "",
                   (mp.memoryTypes[t].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) ? " HOST_VISIBLE" : "",
                   (mp.memoryTypes[t].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) ? " HOST_COHERENT" : "");
        }

        uint32_t ext_cnt = 0;
        vkEnumerateDeviceExtensionProperties(devs[di], nullptr, &ext_cnt, nullptr);
        std::vector<VkExtensionProperties> exts(ext_cnt);
        vkEnumerateDeviceExtensionProperties(devs[di], nullptr, &ext_cnt, exts.data());
        auto has_ext = [&](const char* name) {
            for (const auto& e : exts) if (std::strcmp(e.extensionName, name) == 0) return true;
            return false;
        };
        const char* keys[] = {
            "VK_EXT_external_memory_host",
            "VK_ANDROID_external_memory_android_hardware_buffer",
            "VK_KHR_shader_float16_int8",
            "VK_KHR_8bit_storage",
            "VK_KHR_16bit_storage",
            "VK_KHR_shader_integer_dot_product",
        };
        printf("      Key extensions:");
        for (const char* k : keys) printf(" %s=%s", k, has_ext(k) ? "YES" : "NO");
        printf("\n");
    }

    if (vkDestroyInstance) vkDestroyInstance(inst, nullptr);
    dlclose(vk_lib);
    printf("\n");
}

// ---------------------------------------------------------------------------
// OpenCL C Kernel Source
// ---------------------------------------------------------------------------
const char* kOpenClSource = R"CLC(
#ifdef cl_khr_fp16
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#endif

#ifdef USE_ARM_DOT
#pragma OPENCL EXTENSION cl_arm_integer_dot_product_int8 : enable
#define DOT4_I8(a, b) arm_dot((a), (b))
#elif defined(USE_KHR_DOT)
#pragma OPENCL EXTENSION cl_khr_integer_dot_product : enable
#define DOT4_I8(a, b) dot((a), (b))
#else
inline int dot4_i8_fallback(char4 a, char4 b) {
    return (int)a.s0 * (int)b.s0 + (int)a.s1 * (int)b.s1 +
           (int)a.s2 * (int)b.s2 + (int)a.s3 * (int)b.s3;
}
#define DOT4_I8(a, b) dot4_i8_fallback((a), (b))
#endif

inline int dot16_i8(char16 a, char16 b) {
    return DOT4_I8(a.s0123, b.s0123) + DOT4_I8(a.s4567, b.s4567) +
           DOT4_I8(a.s89ab, b.s89ab) + DOT4_I8(a.scdef, b.scdef);
}

inline float load_f16_bits(ushort bits) {
#ifdef cl_khr_fp16
    return (float)as_half(bits);
#else
    uint s = ((uint)bits & 0x8000u) << 16;
    uint e = (bits >> 10) & 0x1Fu;
    uint m = bits & 0x03FFu;
    uint f = 0u;
    if (e == 0u) {
        if (m == 0u) f = s;
        else {
            int exp = -14;
            while ((m & 0x0400u) == 0u) { m <<= 1; exp--; }
            m &= 0x03FFu;
            f = s | ((uint)(exp + 127) << 23) | (m << 13);
        }
    } else if (e == 31u) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e + 112u) << 23) | (m << 13);
    }
    return as_float(f);
#endif
}

__kernel void touch_u32(__global const uint* a, uint count, __global uint* out) {
    uint gid = get_global_id(0);
    if (gid < count) {
        uint v = a[gid];
        if (gid == 0) out[0] = v;
    }
}

__kernel void stream_read_uint4(__global const uint4* data, uint n_vec4, __global uint* sink) {
    uint gid = get_global_id(0);
    uint gsz = get_global_size(0);
    uint4 acc = (uint4)(0u, 0u, 0u, 0u);
    uint idx = gid;
    uint stride4 = gsz * 4u;
    for (; idx + gsz * 3u < n_vec4; idx += stride4) {
        acc ^= data[idx];
        acc ^= data[idx + gsz];
        acc ^= data[idx + gsz * 2u];
        acc ^= data[idx + gsz * 3u];
    }
    for (; idx < n_vec4; idx += gsz) {
        acc ^= data[idx];
    }
    if ((acc.x ^ acc.y ^ acc.z ^ acc.w) == 0x13579BDFu) {
        sink[gid] = acc.x;
    }
}

// V1: Q8_0 matvec, 1 work-group (64 lanes) per row, unmodified 34-byte Q8_0 blocks.
__kernel void q8_0_matvec_wg64(__global const ushort* w_u16,
                               __global const char16* x_q8,
                               __global const float* x_d,
                               __global float* y,
                               uint rows,
                               uint n_blocks,
                               uint row_offset) {
    uint r = get_group_id(0);
    if (r >= rows) return;
    uint tid = get_local_id(0);
    ulong blk_stride_u16 = 17UL;
    ulong row_base_u16 = (ulong)(r + row_offset) * (ulong)n_blocks * blk_stride_u16;

    float partial = 0.0f;
    for (uint b = tid; b < n_blocks; b += 64u) {
        __global const ushort* bp = w_u16 + row_base_u16 + (ulong)b * blk_stride_u16;
        float dw = load_f16_bits(bp[0]);
        char16 qw0 = as_char16(vload8(0, bp + 1));
        char16 qw1 = as_char16(vload8(1, bp + 1));
        char16 qx0 = x_q8[b * 2u + 0u];
        char16 qx1 = x_q8[b * 2u + 1u];
        int dot = dot16_i8(qw0, qx0) + dot16_i8(qw1, qx1);
        partial += (float)dot * dw * x_d[b];
    }

    __local float lsum[64];
    lsum[tid] = partial;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 32u) lsum[tid] += lsum[tid + 32u];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 16u) lsum[tid] += lsum[tid + 16u];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 8u)  lsum[tid] += lsum[tid + 8u];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 4u)  lsum[tid] += lsum[tid + 4u];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid == 0u) {
        y[r] = lsum[0] + lsum[1] + lsum[2] + lsum[3];
    }
}

// V2: Q8_0 matvec, 1 work-group (64 lanes) handles 4 rows (loads x once in registers!).
__kernel void q8_0_matvec_4row(__global const ushort* w_u16,
                               __global const char16* x_q8,
                               __global const float* x_d,
                               __global float* y,
                               uint rows,
                               uint n_blocks,
                               uint row_offset) {
    uint r_base = get_group_id(0) * 4u;
    if (r_base >= rows) return;
    uint tid = get_local_id(0);
    ulong row_u16 = (ulong)n_blocks * 17UL;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint b = tid; b < n_blocks; b += 64u) {
        char16 qx0 = x_q8[b * 2u + 0u];
        char16 qx1 = x_q8[b * 2u + 1u];
        float xd = x_d[b];
        ulong off = (ulong)(r_base + row_offset) * row_u16 + (ulong)b * 17UL;

        __global const ushort* p0 = w_u16 + off;
        s0 += (float)(dot16_i8(as_char16(vload8(0, p0 + 1)), qx0) +
                      dot16_i8(as_char16(vload8(1, p0 + 1)), qx1)) * load_f16_bits(p0[0]) * xd;
        if (r_base + 1u < rows) {
            __global const ushort* p1 = p0 + row_u16;
            s1 += (float)(dot16_i8(as_char16(vload8(0, p1 + 1)), qx0) +
                          dot16_i8(as_char16(vload8(1, p1 + 1)), qx1)) * load_f16_bits(p1[0]) * xd;
        }
        if (r_base + 2u < rows) {
            __global const ushort* p2 = p0 + 2UL * row_u16;
            s2 += (float)(dot16_i8(as_char16(vload8(0, p2 + 1)), qx0) +
                          dot16_i8(as_char16(vload8(1, p2 + 1)), qx1)) * load_f16_bits(p2[0]) * xd;
        }
        if (r_base + 3u < rows) {
            __global const ushort* p3 = p0 + 3UL * row_u16;
            s3 += (float)(dot16_i8(as_char16(vload8(0, p3 + 1)), qx0) +
                          dot16_i8(as_char16(vload8(1, p3 + 1)), qx1)) * load_f16_bits(p3[0]) * xd;
        }
    }

    __local float ls0[64], ls1[64], ls2[64], ls3[64];
    ls0[tid] = s0; ls1[tid] = s1; ls2[tid] = s2; ls3[tid] = s3;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint step = 32u; step >= 4u; step >>= 1u) {
        if (tid < step) {
            ls0[tid] += ls0[tid + step];
            ls1[tid] += ls1[tid + step];
            ls2[tid] += ls2[tid + step];
            ls3[tid] += ls3[tid + step];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (tid < 4u && r_base + tid < rows) {
        if (tid == 0u) y[r_base + 0u] = ls0[0] + ls0[1] + ls0[2] + ls0[3];
        if (tid == 1u) y[r_base + 1u] = ls1[0] + ls1[1] + ls1[2] + ls1[3];
        if (tid == 2u) y[r_base + 2u] = ls2[0] + ls2[1] + ls2[2] + ls2[3];
        if (tid == 3u) y[r_base + 3u] = ls3[0] + ls3[1] + ls3[2] + ls3[3];
    }
}

// V3 (diagnostic): 16B-aligned SoA weights (w_q separate from w_d) vs 34B unaligned blocks.
__kernel void q8_0_matvec_aligned_soa(__global const char16* w_q,
                                      __global const ushort* w_d,
                                      __global const char16* x_q8,
                                      __global const float* x_d,
                                      __global float* y,
                                      uint rows,
                                      uint n_blocks) {
    uint r_base = get_group_id(0) * 4u;
    if (r_base >= rows) return;
    uint tid = get_local_id(0);
    ulong row_c16 = (ulong)n_blocks * 2UL;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint b = tid; b < n_blocks; b += 64u) {
        char16 qx0 = x_q8[b * 2u + 0u];
        char16 qx1 = x_q8[b * 2u + 1u];
        float xd = x_d[b];

        ulong qoff0 = (ulong)(r_base + 0u) * row_c16 + (ulong)b * 2UL;
        ulong doff0 = (ulong)(r_base + 0u) * (ulong)n_blocks + (ulong)b;
        s0 += (float)(dot16_i8(w_q[qoff0], qx0) + dot16_i8(w_q[qoff0 + 1UL], qx1))
              * load_f16_bits(w_d[doff0]) * xd;

        if (r_base + 1u < rows) {
            ulong qoff1 = qoff0 + row_c16;
            s1 += (float)(dot16_i8(w_q[qoff1], qx0) + dot16_i8(w_q[qoff1 + 1UL], qx1))
                  * load_f16_bits(w_d[doff0 + n_blocks]) * xd;
        }
        if (r_base + 2u < rows) {
            ulong qoff2 = qoff0 + 2UL * row_c16;
            s2 += (float)(dot16_i8(w_q[qoff2], qx0) + dot16_i8(w_q[qoff2 + 1UL], qx1))
                  * load_f16_bits(w_d[doff0 + 2UL * n_blocks]) * xd;
        }
        if (r_base + 3u < rows) {
            ulong qoff3 = qoff0 + 3UL * row_c16;
            s3 += (float)(dot16_i8(w_q[qoff3], qx0) + dot16_i8(w_q[qoff3 + 1UL], qx1))
                  * load_f16_bits(w_d[doff0 + 3UL * n_blocks]) * xd;
        }
    }

    __local float ls0[64], ls1[64], ls2[64], ls3[64];
    ls0[tid] = s0; ls1[tid] = s1; ls2[tid] = s2; ls3[tid] = s3;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint step = 32u; step >= 4u; step >>= 1u) {
        if (tid < step) {
            ls0[tid] += ls0[tid + step];
            ls1[tid] += ls1[tid + step];
            ls2[tid] += ls2[tid + step];
            ls3[tid] += ls3[tid + step];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (tid < 4u && r_base + tid < rows) {
        if (tid == 0u) y[r_base + 0u] = ls0[0] + ls0[1] + ls0[2] + ls0[3];
        if (tid == 1u) y[r_base + 1u] = ls1[0] + ls1[1] + ls1[2] + ls1[3];
        if (tid == 2u) y[r_base + 2u] = ls2[0] + ls2[1] + ls2[2] + ls2[3];
        if (tid == 3u) y[r_base + 3u] = ls3[0] + ls3[1] + ls3[2] + ls3[3];
    }
}

// Batched Q8_0 GEMM: 1 WG (64 lanes) computes 1 weight row x M_TILE=4 tokens.
__kernel void q8_0_matmul_mt4(__global const ushort* w_u16,
                              __global const char16* x_q8,
                              __global const float* x_d,
                              __global float* y,
                              uint M,
                              uint rows,
                              uint n_blocks,
                              uint x_c16_stride,
                              uint x_d_stride) {
    uint r = get_group_id(0);
    uint t0 = get_group_id(1) * 4u;
    if (r >= rows || t0 >= M) return;
    uint tid = get_local_id(0);
    ulong row_u16 = (ulong)n_blocks * 17UL;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint b = tid; b < n_blocks; b += 64u) {
        __global const ushort* bp = w_u16 + (ulong)r * row_u16 + (ulong)b * 17UL;
        float dw = load_f16_bits(bp[0]);
        char16 qw0 = as_char16(vload8(0, bp + 1));
        char16 qw1 = as_char16(vload8(1, bp + 1));

        {
            ulong qoff = (ulong)t0 * x_c16_stride + (ulong)b * 2UL;
            s0 += (float)(dot16_i8(qw0, x_q8[qoff]) + dot16_i8(qw1, x_q8[qoff + 1UL]))
                  * dw * x_d[(ulong)t0 * x_d_stride + b];
        }
        if (t0 + 1u < M) {
            ulong qoff = (ulong)(t0 + 1u) * x_c16_stride + (ulong)b * 2UL;
            s1 += (float)(dot16_i8(qw0, x_q8[qoff]) + dot16_i8(qw1, x_q8[qoff + 1UL]))
                  * dw * x_d[(ulong)(t0 + 1u) * x_d_stride + b];
        }
        if (t0 + 2u < M) {
            ulong qoff = (ulong)(t0 + 2u) * x_c16_stride + (ulong)b * 2UL;
            s2 += (float)(dot16_i8(qw0, x_q8[qoff]) + dot16_i8(qw1, x_q8[qoff + 1UL]))
                  * dw * x_d[(ulong)(t0 + 2u) * x_d_stride + b];
        }
        if (t0 + 3u < M) {
            ulong qoff = (ulong)(t0 + 3u) * x_c16_stride + (ulong)b * 2UL;
            s3 += (float)(dot16_i8(qw0, x_q8[qoff]) + dot16_i8(qw1, x_q8[qoff + 1UL]))
                  * dw * x_d[(ulong)(t0 + 3u) * x_d_stride + b];
        }
    }

    __local float ls0[64], ls1[64], ls2[64], ls3[64];
    ls0[tid] = s0; ls1[tid] = s1; ls2[tid] = s2; ls3[tid] = s3;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint step = 32u; step >= 4u; step >>= 1u) {
        if (tid < step) {
            ls0[tid] += ls0[tid + step];
            ls1[tid] += ls1[tid + step];
            ls2[tid] += ls2[tid + step];
            ls3[tid] += ls3[tid + step];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (tid < 4u && t0 + tid < M) {
        if (tid == 0u) y[(ulong)(t0 + 0u) * rows + r] = ls0[0] + ls0[1] + ls0[2] + ls0[3];
        if (tid == 1u) y[(ulong)(t0 + 1u) * rows + r] = ls1[0] + ls1[1] + ls1[2] + ls1[3];
        if (tid == 2u) y[(ulong)(t0 + 2u) * rows + r] = ls2[0] + ls2[1] + ls2[2] + ls2[3];
        if (tid == 3u) y[(ulong)(t0 + 3u) * rows + r] = ls3[0] + ls3[1] + ls3[2] + ls3[3];
    }
}

// Batched Q8_0 GEMM: 1 WG (64 lanes) computes 1 weight row x M_TILE=8 tokens.
__kernel void q8_0_matmul_mt8(__global const ushort* w_u16,
                              __global const char16* x_q8,
                              __global const float* x_d,
                              __global float* y,
                              uint M,
                              uint rows,
                              uint n_blocks,
                              uint x_c16_stride,
                              uint x_d_stride) {
    uint r = get_group_id(0);
    uint t0 = get_group_id(1) * 8u;
    if (r >= rows || t0 >= M) return;
    uint tid = get_local_id(0);
    ulong row_u16 = (ulong)n_blocks * 17UL;

    float acc[8];
    for (uint k = 0; k < 8u; ++k) acc[k] = 0.0f;

    for (uint b = tid; b < n_blocks; b += 64u) {
        __global const ushort* bp = w_u16 + (ulong)r * row_u16 + (ulong)b * 17UL;
        float dw = load_f16_bits(bp[0]);
        char16 qw0 = as_char16(vload8(0, bp + 1));
        char16 qw1 = as_char16(vload8(1, bp + 1));

        for (uint k = 0; k < 8u; ++k) {
            if (t0 + k < M) {
                ulong qoff = (ulong)(t0 + k) * x_c16_stride + (ulong)b * 2UL;
                acc[k] += (float)(dot16_i8(qw0, x_q8[qoff]) + dot16_i8(qw1, x_q8[qoff + 1UL]))
                          * dw * x_d[(ulong)(t0 + k) * x_d_stride + b];
            }
        }
    }

    __local float ls[8][64];
    for (uint k = 0; k < 8u; ++k) ls[k][tid] = acc[k];
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint step = 32u; step >= 4u; step >>= 1u) {
        if (tid < step) {
            for (uint k = 0; k < 8u; ++k) ls[k][tid] += ls[k][tid + step];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (tid < 8u && t0 + tid < M) {
        y[(ulong)(t0 + tid) * rows + r] = ls[tid][0] + ls[tid][1] + ls[tid][2] + ls[tid][3];
    }
}
)CLC";

double event_ms(const ClApi& cl, cl_event ev) {
    if (!ev) return 0.0;
    cl_ulong t0 = 0, t1 = 0;
    if (cl.getEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, sizeof(t0), &t0, nullptr) != CL_SUCCESS ||
        cl.getEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, sizeof(t1), &t1, nullptr) != CL_SUCCESS ||
        t1 <= t0) {
        return 0.0;
    }
    return static_cast<double>(t1 - t0) * 1e-6;
}

bool build_cl_program(const ClApi& cl, cl_context ctx, cl_device_id dev, const char* options, cl_program& out_prog) {
    cl_int err = CL_SUCCESS;
    size_t len = std::strlen(kOpenClSource);
    cl_program prog = cl.createProgramWithSource(ctx, 1, &kOpenClSource, &len, &err);
    if (!prog || err != CL_SUCCESS) {
        fprintf(stderr, "[OpenCL] clCreateProgramWithSource failed: %d\n", err);
        return false;
    }
    err = cl.buildProgram(prog, 1, &dev, options, nullptr, nullptr);
    if (err != CL_SUCCESS) {
        size_t log_sz = 0;
        cl.getProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, 0, nullptr, &log_sz);
        std::string log(log_sz + 1, '\0');
        if (log_sz > 0) cl.getProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, log_sz, log.data(), nullptr);
        printf("[OpenCL] Build failed (opts='%s', err=%d):\n%s\n", options ? options : "", err, log.c_str());
        cl.releaseProgram(prog);
        return false;
    }
    out_prog = prog;
    return true;
}

} // namespace

int main() {
    printf("Adreno 830 GPU & LPDDR5X Micro-Benchmark (Initial RSS = %.1f MB)\n\n", read_vm_rss_mb());

    // 1. Vulkan Compute Probe
    probe_vulkan();

    // 2. OpenCL Probe
    printf("=== [2] OpenCL Device & Extension Probe ===\n");
    ClApi cl;
    if (!cl.init()) {
        fprintf(stderr, "OpenCL initialization failed; aborting GPU bench.\n");
        return 1;
    }

    cl_uint n_plat = 0;
    cl.getPlatformIDs(0, nullptr, &n_plat);
    if (n_plat == 0) {
        fprintf(stderr, "No OpenCL platforms found.\n");
        return 1;
    }
    std::vector<cl_platform_id> plats(n_plat);
    cl.getPlatformIDs(n_plat, plats.data(), nullptr);

    cl_platform_id plat = plats[0];
    cl_device_id dev = nullptr;
    cl_uint n_dev = 0;
    if (cl.getDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 1, &dev, &n_dev) != CL_SUCCESS || !dev) {
        cl.getDeviceIDs(plat, CL_DEVICE_TYPE_ALL, 1, &dev, &n_dev);
    }
    if (!dev) {
        fprintf(stderr, "No OpenCL device found.\n");
        return 1;
    }

    printf("  Platform: %s (%s) | %s\n",
           get_plat_str(cl, plat, CL_PLATFORM_NAME).c_str(),
           get_plat_str(cl, plat, CL_PLATFORM_VENDOR).c_str(),
           get_plat_str(cl, plat, CL_PLATFORM_VERSION).c_str());

    cl_uint cu = 0, freq = 0;
    cl_ulong gmem = 0, max_alloc = 0;
    size_t lmem = 0, max_wg = 0;
    cl.getDeviceInfo(dev, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cu), &cu, nullptr);
    cl.getDeviceInfo(dev, CL_DEVICE_MAX_CLOCK_FREQUENCY, sizeof(freq), &freq, nullptr);
    cl.getDeviceInfo(dev, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(gmem), &gmem, nullptr);
    cl.getDeviceInfo(dev, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof(max_alloc), &max_alloc, nullptr);
    cl.getDeviceInfo(dev, CL_DEVICE_LOCAL_MEM_SIZE, sizeof(lmem), &lmem, nullptr);
    cl.getDeviceInfo(dev, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(max_wg), &max_wg, nullptr);

    const std::string exts = get_cl_str(cl, dev, CL_DEVICE_EXTENSIONS);
    printf("  Device: %s (%s)\n",
           get_cl_str(cl, dev, CL_DEVICE_NAME).c_str(),
           get_cl_str(cl, dev, CL_DEVICE_VENDOR).c_str());
    printf("  Version: %s | Driver: %s\n",
           get_cl_str(cl, dev, CL_DEVICE_VERSION).c_str(),
           get_cl_str(cl, dev, CL_DRIVER_VERSION).c_str());
    printf("  CUs=%u maxFreq=%u MHz globalMem=%.1f MB maxAlloc=%.1f MB localMem=%zu KB maxWG=%zu\n",
           cu, freq, static_cast<double>(gmem) / (1024.0 * 1024.0),
           static_cast<double>(max_alloc) / (1024.0 * 1024.0), lmem / 1024u, max_wg);

    auto has_cl_ext = [&](const char* e) { return exts.find(e) != std::string::npos; };
    const bool has_arm_dot = has_cl_ext("cl_arm_integer_dot_product_int8");
    const bool has_khr_dot = has_cl_ext("cl_khr_integer_dot_product");
    const bool has_fp16 = has_cl_ext("cl_khr_fp16");
    printf("  Extensions: arm_dot_i8=%s khr_dot=%s fp16=%s subgroups=%s qcom_reqd_sg=%s qcom_ext_host=%s qcom_ion=%s\n",
           has_arm_dot ? "YES" : "NO",
           has_khr_dot ? "YES" : "NO",
           has_fp16 ? "YES" : "NO",
           has_cl_ext("cl_khr_subgroups") ? "YES" : "NO",
           has_cl_ext("cl_qcom_reqd_sub_group_size") ? "YES" : "NO",
           has_cl_ext("cl_qcom_ext_host_ptr") ? "YES" : "NO",
           has_cl_ext("cl_qcom_ion_host_ptr") ? "YES" : "NO");
    printf("  Full extensions: %s\n\n", exts.c_str());

    cl_int err = CL_SUCCESS;
    cl_context ctx = cl.createContext(nullptr, 1, &dev, nullptr, nullptr, &err);
    if (!ctx || err != CL_SUCCESS) {
        fprintf(stderr, "clCreateContext failed: %d\n", err);
        return 1;
    }

    cl_command_queue q = nullptr;
    if (cl.createCommandQueueWithProperties) {
        const cl_ulong props[] = {0x1093 /* CL_QUEUE_PROPERTIES */, CL_QUEUE_PROFILING_ENABLE, 0};
        q = cl.createCommandQueueWithProperties(ctx, dev, props, &err);
    }
    if (!q && cl.createCommandQueue) {
        q = cl.createCommandQueue(ctx, dev, CL_QUEUE_PROFILING_ENABLE, &err);
    }
    if (!q) {
        fprintf(stderr, "clCreateCommandQueue failed: %d\n", err);
        return 1;
    }

    cl_program prog = nullptr;
    const char* dot_mode = "scalar";
    if (has_khr_dot && build_cl_program(cl, ctx, dev, "-cl-std=CL3.0 -DUSE_KHR_DOT", prog)) {
        dot_mode = "cl_khr_integer_dot_product";
    } else if (has_arm_dot && build_cl_program(cl, ctx, dev, "-DUSE_ARM_DOT", prog)) {
        dot_mode = "cl_arm_integer_dot_product_int8";
    } else {
        if (!build_cl_program(cl, ctx, dev, "", prog)) {
            fprintf(stderr, "Fatal: OpenCL kernel build failed even with scalar dot4.\n");
            return 1;
        }
    }
    printf("  [Kernel Build] OK (dot_mode=%s)\n", dot_mode);

    cl_kernel k_touch = cl.createKernel(prog, "touch_u32", &err);
    cl_kernel k_stream = cl.createKernel(prog, "stream_read_uint4", &err);
    cl_kernel k_mv_v1 = cl.createKernel(prog, "q8_0_matvec_wg64", &err);
    cl_kernel k_mv_v2 = cl.createKernel(prog, "q8_0_matvec_4row", &err);
    cl_kernel k_mv_v3 = cl.createKernel(prog, "q8_0_matvec_aligned_soa", &err);
    cl_kernel k_mm_mt4 = cl.createKernel(prog, "q8_0_matmul_mt4", &err);
    cl_kernel k_mm_mt8 = cl.createKernel(prog, "q8_0_matmul_mt8", &err);

    size_t pref_wg = 0;
    cl.getKernelWorkGroupInfo(k_mv_v2, dev, CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE, sizeof(pref_wg), &pref_wg, nullptr);
    printf("  Preferred WG size multiple (q8_0_matvec_4row): %zu\n\n", pref_wg);

    cl_mem sink_buf = cl.createBuffer(ctx, CL_MEM_READ_WRITE, 131072 * sizeof(cl_uint), nullptr, &err);

    // -----------------------------------------------------------------------
    // 3. Zero-Copy & Large Allocation Feasibility Tests
    // -----------------------------------------------------------------------
    printf("=== [3] Zero-Copy & 2.55 GB Capacity Feasibility ===\n");
    const size_t k540Mb = 540ULL * 1024ULL * 1024ULL;
    const char* bb_path = "/data/local/tmp/q4elite/model/qwen4_backbone.q4e";
    void* mapped_bb = MAP_FAILED;
    int bb_fd = open(bb_path, O_RDONLY);
    if (bb_fd >= 0) {
        struct stat st{};
        fstat(bb_fd, &st);
        const size_t map_sz = std::min(k540Mb, static_cast<size_t>(st.st_size));
        const double rss0 = read_vm_rss_mb();
        mapped_bb = mmap(nullptr, map_sz, PROT_READ, MAP_PRIVATE, bb_fd, 0);
        const double rss_mmap = read_vm_rss_mb();
        if (mapped_bb != MAP_FAILED) {
            cl_mem uptr = cl.createBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_USE_HOST_PTR, map_sz, mapped_bb, &err);
            const double rss_buf = read_vm_rss_mb();
            printf("  Test A (mmap 540MB + CL_MEM_USE_HOST_PTR): create err=%d | RSS: base=%.1f -> mmap=%.1f -> createBuf=%.1f MB\n",
                   err, rss0, rss_mmap, rss_buf);
            if (uptr && err == CL_SUCCESS) {
                const cl_uint cnt = static_cast<cl_uint>(map_sz / 4);
                cl.setKernelArg(k_touch, 0, sizeof(cl_mem), &uptr);
                cl.setKernelArg(k_touch, 1, sizeof(cl_uint), &cnt);
                cl.setKernelArg(k_touch, 2, sizeof(cl_mem), &sink_buf);
                const size_t gsz = 1024, lsz = 64;
                cl_int kerr = cl.enqueueNDRangeKernel(q, k_touch, 1, nullptr, &gsz, &lsz, 0, nullptr, nullptr);
                cl.finish(q);
                const double rss_after_kern = read_vm_rss_mb();
                printf("    after kernel touch (err=%d): RSS=%.1f MB (delta vs createBuf = %+.1f MB)\n",
                       kerr, rss_after_kern, rss_after_kern - rss_buf);

                // Section 4b: measure pure streaming BW from mmap+USE_HOST_PTR while still mapped!
                const cl_uint n_vec4 = static_cast<cl_uint>(map_sz / 16);
                cl.setKernelArg(k_stream, 0, sizeof(cl_mem), &uptr);
                cl.setKernelArg(k_stream, 1, sizeof(cl_uint), &n_vec4);
                cl.setKernelArg(k_stream, 2, sizeof(cl_mem), &sink_buf);
                const size_t s_gsz = 32768, s_lsz = 128;
                for (int i = 0; i < 2; ++i) {
                    cl.enqueueNDRangeKernel(q, k_stream, 1, nullptr, &s_gsz, &s_lsz, 0, nullptr, nullptr);
                    cl.finish(q);
                }
                std::vector<double> wall_ms, prof_ms;
                for (int i = 0; i < 10; ++i) {
                    cl_event ev = nullptr;
                    const auto t0 = std::chrono::steady_clock::now();
                    cl.enqueueNDRangeKernel(q, k_stream, 1, nullptr, &s_gsz, &s_lsz, 0, nullptr, &ev);
                    cl.finish(q);
                    const auto t1 = std::chrono::steady_clock::now();
                    wall_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
                    prof_ms.push_back(event_ms(cl, ev));
                    if (ev) cl.releaseEvent(ev);
                }
                const double mw = median_val(wall_ms), mp = median_val(prof_ms);
                const double gb = static_cast<double>(map_sz) / 1e9;
                printf("  Stream uint4 (mmap + USE_HOST_PTR 540MiB): wall=%.2f ms (%.1f GB/s) | prof=%.2f ms (%.1f GB/s)\n",
                       mw, gb / (mw * 1e-3), mp, gb / (mp * 1e-3));
                cl.releaseMemObject(uptr);
            }
            munmap(mapped_bb, map_sz);
        } else {
            printf("  Test A: mmap failed.\n");
        }
        close(bb_fd);
    } else {
        printf("  Test A: could not open %s\n", bb_path);
    }

    // Test B: 5 x 512 MiB ALLOC_HOST_PTR (2.56 GiB)
    {
        const double rss_start = read_vm_rss_mb();
        const size_t k512Mb = 512ULL * 1024ULL * 1024ULL;
        std::vector<cl_mem> bufs;
        for (int i = 0; i < 5; ++i) {
            cl_mem b = cl.createBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_ALLOC_HOST_PTR, k512Mb, nullptr, &err);
            if (!b || err != CL_SUCCESS) {
                printf("  Test B: failed on buffer %d/5 (err=%d) at RSS=%.1f MB\n", i + 1, err, read_vm_rss_mb());
                break;
            }
            // Touch first 4 bytes via map so pages back
            void* p = cl.enqueueMapBuffer(q, b, CL_TRUE, CL_MAP_WRITE, 0, 4096, 0, nullptr, nullptr, &err);
            if (p) {
                std::memset(p, i + 1, 4096);
                cl.enqueueUnmapMemObject(q, b, p, 0, nullptr, nullptr);
                cl.finish(q);
            }
            bufs.push_back(b);
            printf("  Test B alloc %d/5 (512MiB ALLOC_HOST_PTR): OK | RSS=%.1f MB (delta=%.1f MB)\n",
                   i + 1, read_vm_rss_mb(), read_vm_rss_mb() - rss_start);
        }
        for (cl_mem b : bufs) cl.releaseMemObject(b);
        cl.finish(q);
        printf("  Test B released -> RSS=%.1f MB\n\n", read_vm_rss_mb());
    }

    // -----------------------------------------------------------------------
    // 4. Pure LPDDR5X Streaming Roof (ALLOC_HOST_PTR 540 MiB)
    // -----------------------------------------------------------------------
    printf("=== [4] Pure LPDDR5X Streaming Bandwidth Roof (540 MiB ALLOC_HOST_PTR) ===\n");
    {
        cl_mem sbuf = cl.createBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_ALLOC_HOST_PTR, k540Mb, nullptr, &err);
        void* p = cl.enqueueMapBuffer(q, sbuf, CL_TRUE, CL_MAP_WRITE, 0, k540Mb, 0, nullptr, nullptr, &err);
        std::memset(p, 0x3C, k540Mb);
        cl.enqueueUnmapMemObject(q, sbuf, p, 0, nullptr, nullptr);
        cl.finish(q);

        const cl_uint n_vec4 = static_cast<cl_uint>(k540Mb / 16);
        cl.setKernelArg(k_stream, 0, sizeof(cl_mem), &sbuf);
        cl.setKernelArg(k_stream, 1, sizeof(cl_uint), &n_vec4);
        cl.setKernelArg(k_stream, 2, sizeof(cl_mem), &sink_buf);
        const size_t s_gsz = 32768, s_lsz = 128;
        for (int i = 0; i < 2; ++i) {
            cl.enqueueNDRangeKernel(q, k_stream, 1, nullptr, &s_gsz, &s_lsz, 0, nullptr, nullptr);
            cl.finish(q);
        }
        std::vector<double> wall_ms, prof_ms;
        for (int i = 0; i < 10; ++i) {
            cl_event ev = nullptr;
            const auto t0 = std::chrono::steady_clock::now();
            cl.enqueueNDRangeKernel(q, k_stream, 1, nullptr, &s_gsz, &s_lsz, 0, nullptr, &ev);
            cl.finish(q);
            const auto t1 = std::chrono::steady_clock::now();
            wall_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            prof_ms.push_back(event_ms(cl, ev));
            if (ev) cl.releaseEvent(ev);
        }
        const double mw = median_val(wall_ms), mp = median_val(prof_ms);
        const double gb = static_cast<double>(k540Mb) / 1e9;
        printf("  Stream uint4 (ALLOC_HOST_PTR 540MiB): wall=%.2f ms (%.1f GB/s) | prof=%.2f ms (%.1f GB/s)\n\n",
               mw, gb / (mw * 1e-3), mp, gb / (mp * 1e-3));
        cl.releaseMemObject(sbuf);
    }

    q4e::ThreadPool cpu_pool(6);

    // -----------------------------------------------------------------------
    // 5A. Shape 1: lm_head (N=248320, K=2048, Q8_0 = 540.3 MB) GPU vs CPU 6T
    // -----------------------------------------------------------------------
    printf("=== [5A] lm_head Q8_0 Matvec M=1 (N=248320, K=2048, 540.3 MB) ===\n");
    {
        constexpr size_t N = 248320;
        constexpr size_t K = 2048;
        constexpr size_t nblk = K / 32;
        constexpr size_t row_bytes = nblk * 34;
        const size_t w_bytes = N * row_bytes;
        const double w_gb = static_cast<double>(w_bytes) / 1e9;

        std::vector<float> x_f32(K);
        for (size_t i = 0; i < K; ++i) x_f32[i] = 0.05f * std::sin(static_cast<float>(i) * 0.17f);
        std::vector<int8_t> x_q8(K);
        std::vector<float> x_d(nblk);
        q4e::quantize_row_q8_0(x_f32.data(), x_q8.data(), x_d.data(), K);

        std::vector<uint8_t> cpu_w(w_bytes);
        fill_deterministic_q8_0(cpu_w.data(), N, K, 42u);

        std::vector<float> y_cpu(N, 0.0f);
        for (int i = 0; i < 2; ++i) q4e::matvec_q8_0(cpu_pool, cpu_w.data(), x_q8.data(), x_d.data(), y_cpu.data(), N, K);
        std::vector<double> cpu_ms;
        for (int i = 0; i < 7; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            q4e::matvec_q8_0(cpu_pool, cpu_w.data(), x_q8.data(), x_d.data(), y_cpu.data(), N, K);
            cpu_ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        const double mc = median_val(cpu_ms);
        printf("  CPU Oryon 6T : %.2f ms (%.1f GB/s)\n", mc, w_gb / (mc * 1e-3));

        cl_mem d_w = cl.createBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_ALLOC_HOST_PTR, w_bytes, nullptr, &err);
        void* h_w = cl.enqueueMapBuffer(q, d_w, CL_TRUE, CL_MAP_WRITE, 0, w_bytes, 0, nullptr, nullptr, &err);
        std::memcpy(h_w, cpu_w.data(), w_bytes);
        cl.enqueueUnmapMemObject(q, d_w, h_w, 0, nullptr, nullptr);
        cl_mem d_xq = cl.createBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, K, x_q8.data(), &err);
        cl_mem d_xd = cl.createBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, nblk * sizeof(float), x_d.data(), &err);
        cl_mem d_y  = cl.createBuffer(ctx, CL_MEM_WRITE_ONLY | CL_MEM_ALLOC_HOST_PTR, N * sizeof(float), nullptr, &err);
        cl.finish(q);

        auto run_matvec = [&](const char* label, cl_kernel kern, size_t gsz, size_t lsz) {
            const cl_uint rows_u = N, nblk_u = nblk, roff_u = 0;
            cl.setKernelArg(kern, 0, sizeof(cl_mem), &d_w);
            cl.setKernelArg(kern, 1, sizeof(cl_mem), &d_xq);
            cl.setKernelArg(kern, 2, sizeof(cl_mem), &d_xd);
            cl.setKernelArg(kern, 3, sizeof(cl_mem), &d_y);
            cl.setKernelArg(kern, 4, sizeof(cl_uint), &rows_u);
            cl.setKernelArg(kern, 5, sizeof(cl_uint), &nblk_u);
            cl.setKernelArg(kern, 6, sizeof(cl_uint), &roff_u);
            for (int i = 0; i < 2; ++i) {
                cl.enqueueNDRangeKernel(q, kern, 1, nullptr, &gsz, &lsz, 0, nullptr, nullptr);
                cl.finish(q);
            }
            std::vector<double> wms, pms;
            for (int i = 0; i < 7; ++i) {
                cl_event ev = nullptr;
                const auto t0 = std::chrono::steady_clock::now();
                cl.enqueueNDRangeKernel(q, kern, 1, nullptr, &gsz, &lsz, 0, nullptr, &ev);
                cl.finish(q);
                wms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
                pms.push_back(event_ms(cl, ev));
                if (ev) cl.releaseEvent(ev);
            }
            std::vector<float> y_gpu(N);
            cl.enqueueReadBuffer(q, d_y, CL_TRUE, 0, N * sizeof(float), y_gpu.data(), 0, nullptr, nullptr);
            double md = 0.0;
            const double cos = cosine_sim(y_cpu.data(), y_gpu.data(), N, md);
            const double mw = median_val(wms), mp = median_val(pms);
            printf("  %-14s: wall=%.2f ms (%.1f GB/s) | prof=%.2f ms (%.1f GB/s) | cos=%.7f max_diff=%.3e [%s]\n",
                   label, mw, w_gb / (mw * 1e-3), mp, w_gb / (mp * 1e-3),
                   cos, md, (cos >= 0.9999) ? "PASS" : "FAIL");
        };

        run_matvec("GPU V1 (1row)", k_mv_v1, N * 64u, 64u);
        run_matvec("GPU V2 (4row)", k_mv_v2, (N / 4u) * 64u, 64u);

        // V3: aligned SoA diagnostic
        {
            cl_mem d_wq = cl.createBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_ALLOC_HOST_PTR, N * K, nullptr, &err);
            cl_mem d_wd = cl.createBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_ALLOC_HOST_PTR, N * nblk * sizeof(uint16_t), nullptr, &err);
            uint8_t* h_wq = static_cast<uint8_t*>(cl.enqueueMapBuffer(q, d_wq, CL_TRUE, CL_MAP_WRITE, 0, N * K, 0, nullptr, nullptr, &err));
            uint16_t* h_wd = static_cast<uint16_t*>(cl.enqueueMapBuffer(q, d_wd, CL_TRUE, CL_MAP_WRITE, 0, N * nblk * 2, 0, nullptr, nullptr, &err));
            pack_soa_from_q8_0(cpu_w.data(), h_wq, h_wd, N, K);
            cl.enqueueUnmapMemObject(q, d_wq, h_wq, 0, nullptr, nullptr);
            cl.enqueueUnmapMemObject(q, d_wd, h_wd, 0, nullptr, nullptr);
            cl.finish(q);
            cpu_w.clear();
            cpu_w.shrink_to_fit();

            const cl_uint rows_u = N, nblk_u = nblk;
            const size_t gsz = (N / 4u) * 64u, lsz = 64u;
            cl.setKernelArg(k_mv_v3, 0, sizeof(cl_mem), &d_wq);
            cl.setKernelArg(k_mv_v3, 1, sizeof(cl_mem), &d_wd);
            cl.setKernelArg(k_mv_v3, 2, sizeof(cl_mem), &d_xq);
            cl.setKernelArg(k_mv_v3, 3, sizeof(cl_mem), &d_xd);
            cl.setKernelArg(k_mv_v3, 4, sizeof(cl_mem), &d_y);
            cl.setKernelArg(k_mv_v3, 5, sizeof(cl_uint), &rows_u);
            cl.setKernelArg(k_mv_v3, 6, sizeof(cl_uint), &nblk_u);
            for (int i = 0; i < 2; ++i) {
                cl.enqueueNDRangeKernel(q, k_mv_v3, 1, nullptr, &gsz, &lsz, 0, nullptr, nullptr);
                cl.finish(q);
            }
            std::vector<double> wms, pms;
            for (int i = 0; i < 7; ++i) {
                cl_event ev = nullptr;
                const auto t0 = std::chrono::steady_clock::now();
                cl.enqueueNDRangeKernel(q, k_mv_v3, 1, nullptr, &gsz, &lsz, 0, nullptr, &ev);
                cl.finish(q);
                wms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
                pms.push_back(event_ms(cl, ev));
                if (ev) cl.releaseEvent(ev);
            }
            std::vector<float> y_gpu(N);
            cl.enqueueReadBuffer(q, d_y, CL_TRUE, 0, N * sizeof(float), y_gpu.data(), 0, nullptr, nullptr);
            double md = 0.0;
            const double cos = cosine_sim(y_cpu.data(), y_gpu.data(), N, md);
            const double mw = median_val(wms), mp = median_val(pms);
            printf("  %-14s: wall=%.2f ms (%.1f GB/s) | prof=%.2f ms (%.1f GB/s) | cos=%.7f max_diff=%.3e [%s]\n\n",
                   "GPU V3 (SoA)", mw, w_gb / (mw * 1e-3), mp, w_gb / (mp * 1e-3),
                   cos, md, (cos >= 0.9999) ? "PASS" : "FAIL");
            cl.releaseMemObject(d_wq);
            cl.releaseMemObject(d_wd);
        }

        cl.releaseMemObject(d_w);
        cl.releaseMemObject(d_xq);
        cl.releaseMemObject(d_xd);
        cl.releaseMemObject(d_y);
    }

    // -----------------------------------------------------------------------
    // 5B. Shape 2: 30x gdn_proj (N=8192, K=2048, total 534.8 MB > SLC)
    // -----------------------------------------------------------------------
    printf("=== [5B] 30x gdn_proj Simulation (30 x [8192 x 2048] Q8_0 = 534.8 MB) ===\n");
    {
        constexpr size_t L = 30, N = 8192, K = 2048, nblk = K / 32, row_bytes = nblk * 34;
        const size_t total_rows = L * N;
        const size_t w_bytes = total_rows * row_bytes;
        const double w_gb = static_cast<double>(w_bytes) / 1e9;

        std::vector<float> x_f32(K);
        for (size_t i = 0; i < K; ++i) x_f32[i] = 0.05f * std::cos(static_cast<float>(i) * 0.11f);
        std::vector<int8_t> x_q8(K);
        std::vector<float> x_d(nblk);
        q4e::quantize_row_q8_0(x_f32.data(), x_q8.data(), x_d.data(), K);

        std::vector<uint8_t> cpu_w(w_bytes);
        fill_deterministic_q8_0(cpu_w.data(), total_rows, K, 123u);

        std::vector<float> y_cpu(N, 0.0f);
        for (int warm = 0; warm < 1; ++warm) {
            for (size_t l = 0; l < L; ++l)
                q4e::matvec_q8_0(cpu_pool, cpu_w.data() + l * N * row_bytes, x_q8.data(), x_d.data(), y_cpu.data(), N, K);
        }
        std::vector<double> cpu_ms;
        for (int it = 0; it < 5; ++it) {
            const auto t0 = std::chrono::steady_clock::now();
            for (size_t l = 0; l < L; ++l)
                q4e::matvec_q8_0(cpu_pool, cpu_w.data() + l * N * row_bytes, x_q8.data(), x_d.data(), y_cpu.data(), N, K);
            cpu_ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        const double mc = median_val(cpu_ms);
        printf("  CPU Oryon 6T (30 sequential) : %.2f ms (%.1f GB/s)\n", mc, w_gb / (mc * 1e-3));

        cl_mem d_w = cl.createBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_ALLOC_HOST_PTR, w_bytes, nullptr, &err);
        void* h_w = cl.enqueueMapBuffer(q, d_w, CL_TRUE, CL_MAP_WRITE, 0, w_bytes, 0, nullptr, nullptr, &err);
        std::memcpy(h_w, cpu_w.data(), w_bytes);
        cl.enqueueUnmapMemObject(q, d_w, h_w, 0, nullptr, nullptr);
        cpu_w.clear();
        cpu_w.shrink_to_fit();

        cl_mem d_xq = cl.createBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, K, x_q8.data(), &err);
        cl_mem d_xd = cl.createBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, nblk * sizeof(float), x_d.data(), &err);
        cl_mem d_y  = cl.createBuffer(ctx, CL_MEM_WRITE_ONLY, N * sizeof(float), nullptr, &err);
        cl.finish(q);

        const cl_uint rows_u = N, nblk_u = nblk;
        const size_t gsz = (N / 4u) * 64u, lsz = 64u;
        cl.setKernelArg(k_mv_v2, 0, sizeof(cl_mem), &d_w);
        cl.setKernelArg(k_mv_v2, 1, sizeof(cl_mem), &d_xq);
        cl.setKernelArg(k_mv_v2, 2, sizeof(cl_mem), &d_xd);
        cl.setKernelArg(k_mv_v2, 3, sizeof(cl_mem), &d_y);
        cl.setKernelArg(k_mv_v2, 4, sizeof(cl_uint), &rows_u);
        cl.setKernelArg(k_mv_v2, 5, sizeof(cl_uint), &nblk_u);

        // GPU Sync-per-layer
        std::vector<double> sync_ms, batch_ms;
        for (int it = 0; it < 6; ++it) {
            const auto t0 = std::chrono::steady_clock::now();
            for (size_t l = 0; l < L; ++l) {
                const cl_uint roff = static_cast<cl_uint>(l * N);
                cl.setKernelArg(k_mv_v2, 6, sizeof(cl_uint), &roff);
                cl.enqueueNDRangeKernel(q, k_mv_v2, 1, nullptr, &gsz, &lsz, 0, nullptr, nullptr);
                cl.finish(q);
            }
            const double dt = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (it >= 1) sync_ms.push_back(dt);
        }
        // GPU Single-flush batched
        for (int it = 0; it < 6; ++it) {
            const auto t0 = std::chrono::steady_clock::now();
            for (size_t l = 0; l < L; ++l) {
                const cl_uint roff = static_cast<cl_uint>(l * N);
                cl.setKernelArg(k_mv_v2, 6, sizeof(cl_uint), &roff);
                cl.enqueueNDRangeKernel(q, k_mv_v2, 1, nullptr, &gsz, &lsz, 0, nullptr, nullptr);
            }
            cl.finish(q);
            const double dt = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (it >= 1) batch_ms.push_back(dt);
        }
        const double ms = median_val(sync_ms), mb = median_val(batch_ms);
        printf("  GPU V2 sync-per-layer (30x)  : %.2f ms (%.1f GB/s, +%.2f ms/sync overhead)\n",
               ms, w_gb / (ms * 1e-3), (ms - mb) / L);
        printf("  GPU V2 single-flush (30x)    : %.2f ms (%.1f GB/s)\n\n",
               mb, w_gb / (mb * 1e-3));

        cl.releaseMemObject(d_w);
        cl.releaseMemObject(d_xq);
        cl.releaseMemObject(d_xd);
        cl.releaseMemObject(d_y);
    }

    // -----------------------------------------------------------------------
    // 6. Batched Q8_0 GEMM (M=4 Verify & M=64 Prefill) GPU vs CPU 6T
    // -----------------------------------------------------------------------
    printf("=== [6] Batched Q8_0 GEMM (N=8192, K=2048 = 17.8 MB) GPU vs CPU 6T ===\n");
    {
        constexpr size_t N = 8192, K = 2048, nblk = K / 32, row_bytes = nblk * 34;
        const size_t w_bytes = N * row_bytes;
        cl_mem d_w = cl.createBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_ALLOC_HOST_PTR, w_bytes, nullptr, &err);
        uint8_t* h_w = static_cast<uint8_t*>(cl.enqueueMapBuffer(q, d_w, CL_TRUE, CL_MAP_WRITE, 0, w_bytes, 0, nullptr, nullptr, &err));
        fill_deterministic_q8_0(h_w, N, K, 999u);
        std::vector<uint8_t> cpu_w(h_w, h_w + w_bytes);
        cl.enqueueUnmapMemObject(q, d_w, h_w, 0, nullptr, nullptr);
        cl.finish(q);

        for (size_t M : {size_t(4), size_t(64)}) {
            std::vector<int8_t> x_q8(M * K);
            std::vector<float> x_d(M * nblk);
            for (size_t t = 0; t < M; ++t) {
                std::vector<float> xr(K);
                for (size_t i = 0; i < K; ++i) xr[i] = 0.04f * std::sin(static_cast<float>(t * 37 + i) * 0.13f);
                q4e::quantize_row_q8_0(xr.data(), x_q8.data() + t * K, x_d.data() + t * nblk, K);
            }
            std::vector<float> y_cpu(M * N, 0.0f);
            for (int i = 0; i < 2; ++i)
                q4e::matmul_q8_0(cpu_pool, cpu_w.data(), x_q8.data(), x_d.data(), K, nblk, y_cpu.data(), M, N, K);
            std::vector<double> cpu_ms;
            for (int i = 0; i < 7; ++i) {
                const auto t0 = std::chrono::steady_clock::now();
                q4e::matmul_q8_0(cpu_pool, cpu_w.data(), x_q8.data(), x_d.data(), K, nblk, y_cpu.data(), M, N, K);
                cpu_ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            }
            const double mc = median_val(cpu_ms);

            cl_mem d_xq = cl.createBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, M * K, x_q8.data(), &err);
            cl_mem d_xd = cl.createBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, M * nblk * sizeof(float), x_d.data(), &err);
            cl_mem d_y  = cl.createBuffer(ctx, CL_MEM_WRITE_ONLY, M * N * sizeof(float), nullptr, &err);
            cl.finish(q);

            auto bench_gemm = [&](const char* label, cl_kernel kern, size_t m_tile) {
                const cl_uint m_u = static_cast<cl_uint>(M), r_u = N, b_u = nblk;
                const cl_uint xq_s = K / 16u, xd_s = nblk;
                cl.setKernelArg(kern, 0, sizeof(cl_mem), &d_w);
                cl.setKernelArg(kern, 1, sizeof(cl_mem), &d_xq);
                cl.setKernelArg(kern, 2, sizeof(cl_mem), &d_xd);
                cl.setKernelArg(kern, 3, sizeof(cl_mem), &d_y);
                cl.setKernelArg(kern, 4, sizeof(cl_uint), &m_u);
                cl.setKernelArg(kern, 5, sizeof(cl_uint), &r_u);
                cl.setKernelArg(kern, 6, sizeof(cl_uint), &b_u);
                cl.setKernelArg(kern, 7, sizeof(cl_uint), &xq_s);
                cl.setKernelArg(kern, 8, sizeof(cl_uint), &xd_s);
                const size_t n_tiles = (M + m_tile - 1) / m_tile;
                const size_t gsz[2] = {N * 64u, n_tiles};
                const size_t lsz[2] = {64u, 1u};
                for (int i = 0; i < 2; ++i) {
                    cl.enqueueNDRangeKernel(q, kern, 2, nullptr, gsz, lsz, 0, nullptr, nullptr);
                    cl.finish(q);
                }
                std::vector<double> wms, pms;
                for (int i = 0; i < 7; ++i) {
                    cl_event ev = nullptr;
                    const auto t0 = std::chrono::steady_clock::now();
                    cl.enqueueNDRangeKernel(q, kern, 2, nullptr, gsz, lsz, 0, nullptr, &ev);
                    cl.finish(q);
                    wms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
                    pms.push_back(event_ms(cl, ev));
                    if (ev) cl.releaseEvent(ev);
                }
                std::vector<float> y_gpu(M * N);
                cl.enqueueReadBuffer(q, d_y, CL_TRUE, 0, M * N * sizeof(float), y_gpu.data(), 0, nullptr, nullptr);
                double md = 0.0;
                const double cos = cosine_sim(y_cpu.data(), y_gpu.data(), M * N, md);
                const double mw = median_val(wms), mp = median_val(pms);
                printf("  M=%-2zu %-10s: wall=%.2f ms (%.2fx vs CPU %.2f ms) | prof=%.2f ms | cos=%.7f [%s]\n",
                       M, label, mw, mc / mw, mc, mp, cos, (cos >= 0.9999) ? "PASS" : "FAIL");
            };

            bench_gemm("CPU+MT4", k_mm_mt4, 4);
            if (M >= 8) bench_gemm("CPU+MT8", k_mm_mt8, 8);
            cl.releaseMemObject(d_xq);
            cl.releaseMemObject(d_xd);
            cl.releaseMemObject(d_y);
        }
        printf("\n");
        cl.releaseMemObject(d_w);
    }

    // -----------------------------------------------------------------------
    // 7. UMA Contention Check (CPU 6T + GPU Concurrent on Shared LPDDR5X)
    // -----------------------------------------------------------------------
    printf("=== [7] UMA Contention Check (2x 270 MB Q8_0 Simultaneous CPU 6T + GPU) ===\n");
    {
        constexpr size_t N = 124160, K = 2048, nblk = K / 32, row_bytes = nblk * 34;
        const size_t w_bytes = N * row_bytes;
        const double w_gb = static_cast<double>(w_bytes) / 1e9;

        std::vector<float> x_f32(K);
        for (size_t i = 0; i < K; ++i) x_f32[i] = 0.05f * std::sin(static_cast<float>(i) * 0.21f);
        std::vector<int8_t> x_q8(K);
        std::vector<float> x_d(nblk);
        q4e::quantize_row_q8_0(x_f32.data(), x_q8.data(), x_d.data(), K);

        std::vector<uint8_t> w_cpu(w_bytes);
        fill_deterministic_q8_0(w_cpu.data(), N, K, 777u);
        std::vector<float> y_cpu(N, 0.0f);

        cl_mem d_w = cl.createBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_ALLOC_HOST_PTR, w_bytes, nullptr, &err);
        uint8_t* h_w = static_cast<uint8_t*>(cl.enqueueMapBuffer(q, d_w, CL_TRUE, CL_MAP_WRITE, 0, w_bytes, 0, nullptr, nullptr, &err));
        fill_deterministic_q8_0(h_w, N, K, 888u);
        cl.enqueueUnmapMemObject(q, d_w, h_w, 0, nullptr, nullptr);
        cl_mem d_xq = cl.createBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, K, x_q8.data(), &err);
        cl_mem d_xd = cl.createBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, nblk * sizeof(float), x_d.data(), &err);
        cl_mem d_y  = cl.createBuffer(ctx, CL_MEM_WRITE_ONLY, N * sizeof(float), nullptr, &err);
        cl.finish(q);

        const cl_uint rows_u = N, nblk_u = nblk, roff_u = 0;
        const size_t gsz = (N / 4u) * 64u, lsz = 64u;
        cl.setKernelArg(k_mv_v2, 0, sizeof(cl_mem), &d_w);
        cl.setKernelArg(k_mv_v2, 1, sizeof(cl_mem), &d_xq);
        cl.setKernelArg(k_mv_v2, 2, sizeof(cl_mem), &d_xd);
        cl.setKernelArg(k_mv_v2, 3, sizeof(cl_mem), &d_y);
        cl.setKernelArg(k_mv_v2, 4, sizeof(cl_uint), &rows_u);
        cl.setKernelArg(k_mv_v2, 5, sizeof(cl_uint), &nblk_u);
        cl.setKernelArg(k_mv_v2, 6, sizeof(cl_uint), &roff_u);

        // Solo CPU
        q4e::matvec_q8_0(cpu_pool, w_cpu.data(), x_q8.data(), x_d.data(), y_cpu.data(), N, K);
        std::vector<double> c_solo, g_solo;
        for (int i = 0; i < 7; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            q4e::matvec_q8_0(cpu_pool, w_cpu.data(), x_q8.data(), x_d.data(), y_cpu.data(), N, K);
            c_solo.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        // Solo GPU
        cl.enqueueNDRangeKernel(q, k_mv_v2, 1, nullptr, &gsz, &lsz, 0, nullptr, nullptr);
        cl.finish(q);
        for (int i = 0; i < 7; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            cl.enqueueNDRangeKernel(q, k_mv_v2, 1, nullptr, &gsz, &lsz, 0, nullptr, nullptr);
            cl.finish(q);
            g_solo.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        const double mcs = median_val(c_solo), mgs = median_val(g_solo);
        printf("  Solo CPU 6T : %.2f ms (%.1f GB/s)\n", mcs, w_gb / (mcs * 1e-3));
        printf("  Solo GPU V2 : %.2f ms (%.1f GB/s)\n", mgs, w_gb / (mgs * 1e-3));

        // Concurrent CPU + GPU
        constexpr int kIters = 10;
        std::atomic<int> ready{0};
        std::atomic<bool> cpu_done{false};
        double cpu_total_ms = 0.0, gpu_total_ms = 0.0;
        int gpu_iters_done = 0;
        std::thread cpu_thr([&]() {
            ready.fetch_add(1);
            while (ready.load() < 2) {}
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < kIters; ++i) {
                q4e::matvec_q8_0(cpu_pool, w_cpu.data(), x_q8.data(), x_d.data(), y_cpu.data(), N, K);
            }
            cpu_total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            cpu_done.store(true);
        });
        ready.fetch_add(1);
        while (ready.load() < 2) {}
        const auto gt0 = std::chrono::steady_clock::now();
        while (!cpu_done.load() && gpu_iters_done < 40) {
            cl.enqueueNDRangeKernel(q, k_mv_v2, 1, nullptr, &gsz, &lsz, 0, nullptr, nullptr);
            cl.finish(q);
            ++gpu_iters_done;
        }
        gpu_total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - gt0).count();
        cpu_thr.join();

        const double mc_con = cpu_total_ms / kIters;
        const double mg_con = gpu_total_ms / std::max(1, gpu_iters_done);
        const double bw_c = w_gb / (mc_con * 1e-3);
        const double bw_g = w_gb / (mg_con * 1e-3);
        printf("  Concurrent  : CPU=%.2f ms (%.1f GB/s, %.0f%%) + GPU=%.2f ms (%.1f GB/s, %.0f%%) -> Combined=%.1f GB/s\n\n",
               mc_con, bw_c, 100.0 * (mcs / mc_con),
               mg_con, bw_g, 100.0 * (mgs / mg_con),
               bw_c + bw_g);

        cl.releaseMemObject(d_w);
        cl.releaseMemObject(d_xq);
        cl.releaseMemObject(d_xd);
        cl.releaseMemObject(d_y);
    }

    cl.releaseKernel(k_touch);
    cl.releaseKernel(k_stream);
    cl.releaseKernel(k_mv_v1);
    cl.releaseKernel(k_mv_v2);
    cl.releaseKernel(k_mv_v3);
    cl.releaseKernel(k_mm_mt4);
    cl.releaseKernel(k_mm_mt8);
    cl.releaseProgram(prog);
    cl.releaseMemObject(sink_buf);
    cl.releaseCommandQueue(q);
    cl.releaseContext(ctx);
    return 0;
}

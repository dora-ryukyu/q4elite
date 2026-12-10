#include "cdsprpc_dl.h"
#include "host_inc/AEEStdErr.h"
#include "host_inc/remote.h"

#include <dlfcn.h>
#include <errno.h>
#include <linux/dma-buf.h>
#include <sys/ioctl.h>

#include <cstring>
#include <mutex>
#include <string>

#ifndef DMA_BUF_IOCTL_SYNC
struct dma_buf_sync {
    uint64_t flags;
};
#define DMA_BUF_SYNC_READ  (1ULL << 0)
#define DMA_BUF_SYNC_WRITE (2ULL << 0)
#define DMA_BUF_SYNC_RW    (DMA_BUF_SYNC_READ | DMA_BUF_SYNC_WRITE)
#define DMA_BUF_SYNC_START (0ULL << 2)
#define DMA_BUF_SYNC_END   (1ULL << 2)
#define DMA_BUF_BASE       'b'
#define DMA_BUF_IOCTL_SYNC _IOW(DMA_BUF_BASE, 0, struct dma_buf_sync)
#endif

namespace {

using FnHandleOpen      = int (*)(const char*, remote_handle*);
using FnHandle64Open    = int (*)(const char*, remote_handle64*);
using FnHandleInvoke    = int (*)(remote_handle, uint32_t, remote_arg*);
using FnHandle64Invoke  = int (*)(remote_handle64, uint32_t, remote_arg*);
using FnHandleClose     = int (*)(remote_handle);
using FnHandle64Close   = int (*)(remote_handle64);
using FnHandleControl   = int (*)(uint32_t, void*, uint32_t);
using FnHandle64Control = int (*)(remote_handle64, uint32_t, void*, uint32_t);
using FnSessionControl  = int (*)(uint32_t, void*, uint32_t);
using FnMemMap          = int (*)(int, int, int, uint64_t, size_t, uint64_t*);
using FnMemUnmap        = int (*)(int, uint64_t, size_t);
using FnMmap64          = int (*)(int, uint32_t, uint64_t, int64_t, uint64_t*);
using FnMunmap64        = int (*)(uint64_t, int64_t);
using FnMmap            = int (*)(int, uint32_t, uint32_t, int, uint32_t*);
using FnMunmap          = int (*)(uint32_t, int);

using FnRpcmemInit      = void (*)(void);
using FnRpcmemDeinit    = void (*)(void);
using FnRpcmemAlloc     = void* (*)(int, uint32_t, int);
using FnRpcmemAlloc2    = void* (*)(int, uint32_t, size_t);
using FnRpcmemFree      = void (*)(void*);
using FnRpcmemToFd      = int (*)(void*);

struct CdsprpcDispatch {
    void* lib = nullptr;
    std::string last_err;

    FnHandleOpen      handle_open = nullptr;
    FnHandle64Open    handle64_open = nullptr;
    FnHandleInvoke    handle_invoke = nullptr;
    FnHandle64Invoke  handle64_invoke = nullptr;
    FnHandleClose     handle_close = nullptr;
    FnHandle64Close   handle64_close = nullptr;
    FnHandleControl   handle_control = nullptr;
    FnHandle64Control handle64_control = nullptr;
    FnSessionControl  session_control = nullptr;
    FnMemMap          mem_map = nullptr;
    FnMemUnmap        mem_unmap = nullptr;
    FnMmap64          mmap64 = nullptr;
    FnMunmap64        munmap64 = nullptr;
    FnMmap            mmap = nullptr;
    FnMunmap          munmap = nullptr;

    FnRpcmemInit      rpcmem_init = nullptr;
    FnRpcmemDeinit    rpcmem_deinit = nullptr;
    FnRpcmemAlloc     rpcmem_alloc = nullptr;
    FnRpcmemAlloc2    rpcmem_alloc2 = nullptr;
    FnRpcmemFree      rpcmem_free = nullptr;
    FnRpcmemToFd      rpcmem_to_fd = nullptr;
};

CdsprpcDispatch g_disp;
std::once_flag g_init_once;

template <typename Fn>
void resolve_sym(void* lib, const char* name, Fn& out) {
    out = reinterpret_cast<Fn>(dlsym(lib, name));
}

void init_cdsprpc_once() {
    const char* paths[] = {
        "/vendor/lib64/libcdsprpc.so",
        "libcdsprpc.so",
        "/system/vendor/lib64/libcdsprpc.so"
    };
    for (const char* p : paths) {
        g_disp.lib = dlopen(p, RTLD_NOW);
        if (g_disp.lib) break;
        const char* e = dlerror();
        if (e) g_disp.last_err = e;
    }
    if (!g_disp.lib) {
        if (g_disp.last_err.empty()) g_disp.last_err = "Failed to dlopen libcdsprpc.so";
        return;
    }

    resolve_sym(g_disp.lib, "remote_handle_open", g_disp.handle_open);
    resolve_sym(g_disp.lib, "remote_handle64_open", g_disp.handle64_open);
    resolve_sym(g_disp.lib, "remote_handle_invoke", g_disp.handle_invoke);
    resolve_sym(g_disp.lib, "remote_handle64_invoke", g_disp.handle64_invoke);
    resolve_sym(g_disp.lib, "remote_handle_close", g_disp.handle_close);
    resolve_sym(g_disp.lib, "remote_handle64_close", g_disp.handle64_close);
    resolve_sym(g_disp.lib, "remote_handle_control", g_disp.handle_control);
    resolve_sym(g_disp.lib, "remote_handle64_control", g_disp.handle64_control);
    resolve_sym(g_disp.lib, "remote_session_control", g_disp.session_control);
    resolve_sym(g_disp.lib, "remote_mem_map", g_disp.mem_map);
    resolve_sym(g_disp.lib, "remote_mem_unmap", g_disp.mem_unmap);
    resolve_sym(g_disp.lib, "remote_mmap64", g_disp.mmap64);
    resolve_sym(g_disp.lib, "remote_munmap64", g_disp.munmap64);
    resolve_sym(g_disp.lib, "remote_mmap", g_disp.mmap);
    resolve_sym(g_disp.lib, "remote_munmap", g_disp.munmap);

    resolve_sym(g_disp.lib, "rpcmem_init", g_disp.rpcmem_init);
    resolve_sym(g_disp.lib, "rpcmem_deinit", g_disp.rpcmem_deinit);
    resolve_sym(g_disp.lib, "rpcmem_alloc", g_disp.rpcmem_alloc);
    resolve_sym(g_disp.lib, "rpcmem_alloc2", g_disp.rpcmem_alloc2);
    resolve_sym(g_disp.lib, "rpcmem_free", g_disp.rpcmem_free);
    resolve_sym(g_disp.lib, "rpcmem_to_fd", g_disp.rpcmem_to_fd);

    if (g_disp.rpcmem_init) {
        g_disp.rpcmem_init();
    }
    if (!g_disp.handle64_open || !g_disp.handle64_invoke || !g_disp.handle64_close) {
        g_disp.last_err = "libcdsprpc.so missing required remote_handle64 symbols";
    }
}

const CdsprpcDispatch& disp() {
    std::call_once(g_init_once, init_cdsprpc_once);
    return g_disp;
}

} // namespace

extern "C" {

int remote_handle_open(const char* name, remote_handle* ph) {
    const auto& d = disp();
    return d.handle_open ? d.handle_open(name, ph) : AEE_EUNSUPPORTED;
}

int remote_handle64_open(const char* name, remote_handle64* ph) {
    const auto& d = disp();
    return d.handle64_open ? d.handle64_open(name, ph) : AEE_EUNSUPPORTED;
}

int remote_handle_invoke(remote_handle h, uint32_t dwScalars, remote_arg* pra) {
    const auto& d = disp();
    return d.handle_invoke ? d.handle_invoke(h, dwScalars, pra) : AEE_EUNSUPPORTED;
}

int remote_handle64_invoke(remote_handle64 h, uint32_t dwScalars, remote_arg* pra) {
    const auto& d = disp();
    return d.handle64_invoke ? d.handle64_invoke(h, dwScalars, pra) : AEE_EUNSUPPORTED;
}

int remote_handle_close(remote_handle h) {
    const auto& d = disp();
    return d.handle_close ? d.handle_close(h) : AEE_EUNSUPPORTED;
}

int remote_handle64_close(remote_handle64 h) {
    const auto& d = disp();
    return d.handle64_close ? d.handle64_close(h) : AEE_EUNSUPPORTED;
}

int remote_handle_control(uint32_t req, void* data, uint32_t datalen) {
    const auto& d = disp();
    return d.handle_control ? d.handle_control(req, data, datalen) : AEE_EUNSUPPORTED;
}

int remote_handle64_control(remote_handle64 h, uint32_t req, void* data, uint32_t datalen) {
    const auto& d = disp();
    return d.handle64_control ? d.handle64_control(h, req, data, datalen) : AEE_EUNSUPPORTED;
}

int remote_session_control(uint32_t req, void* data, uint32_t datalen) {
    const auto& d = disp();
    return d.session_control ? d.session_control(req, data, datalen) : AEE_EUNSUPPORTED;
}

int remote_mem_map(int domain, int fd, int flags, uint64_t virtAddr, size_t size, uint64_t* remoteVirtAddr) {
    const auto& d = disp();
    return d.mem_map ? d.mem_map(domain, fd, flags, virtAddr, size, remoteVirtAddr) : AEE_EUNSUPPORTED;
}

int remote_mem_unmap(int domain, uint64_t remoteVirtAddr, size_t size) {
    const auto& d = disp();
    return d.mem_unmap ? d.mem_unmap(domain, remoteVirtAddr, size) : AEE_EUNSUPPORTED;
}

int remote_mmap64(int fd, uint32_t flags, uint64_t vaddrin, int64_t size, uint64_t* vaddrout) {
    const auto& d = disp();
    return d.mmap64 ? d.mmap64(fd, flags, vaddrin, size, vaddrout) : AEE_EUNSUPPORTED;
}

int remote_munmap64(uint64_t vaddrout, int64_t size) {
    const auto& d = disp();
    return d.munmap64 ? d.munmap64(vaddrout, size) : AEE_EUNSUPPORTED;
}

int remote_mmap(int fd, uint32_t flags, uint32_t vaddrin, int size, uint32_t* vaddrout) {
    const auto& d = disp();
    return d.mmap ? d.mmap(fd, flags, vaddrin, size, vaddrout) : AEE_EUNSUPPORTED;
}

int remote_munmap(uint32_t vaddrout, int size) {
    const auto& d = disp();
    return d.munmap ? d.munmap(vaddrout, size) : AEE_EUNSUPPORTED;
}

} // extern "C"

namespace q4e {

bool q4e_cdsprpc_available() {
    const auto& d = disp();
    return d.lib != nullptr && d.handle64_open != nullptr && d.handle64_invoke != nullptr &&
           d.handle64_close != nullptr && (d.rpcmem_alloc2 != nullptr || d.rpcmem_alloc != nullptr) &&
           d.rpcmem_free != nullptr && d.rpcmem_to_fd != nullptr;
}

const char* q4e_cdsprpc_last_error() {
    return disp().last_err.c_str();
}

void* q4e_rpcmem_alloc(int heapid, uint32_t flags, size_t size) {
    const auto& d = disp();
    if (d.rpcmem_alloc2) return d.rpcmem_alloc2(heapid, flags, size);
    if (d.rpcmem_alloc && size <= 0x7fffffffULL) {
        return d.rpcmem_alloc(heapid, flags, static_cast<int>(size));
    }
    return nullptr;
}

void q4e_rpcmem_free(void* ptr) {
    if (!ptr) return;
    const auto& d = disp();
    if (d.rpcmem_free) d.rpcmem_free(ptr);
}

int q4e_rpcmem_to_fd(void* ptr) {
    if (!ptr) return -1;
    const auto& d = disp();
    return d.rpcmem_to_fd ? d.rpcmem_to_fd(ptr) : -1;
}

bool q4e_dma_buf_sync(int fd, bool start, bool write) {
    if (fd < 0) return false;
    struct dma_buf_sync s {};
    s.flags = (write ? DMA_BUF_SYNC_RW : DMA_BUF_SYNC_READ) |
              (start ? DMA_BUF_SYNC_START : DMA_BUF_SYNC_END);
    int r = 0;
    do {
        r = ioctl(fd, DMA_BUF_IOCTL_SYNC, &s);
    } while (r == -1 && errno == EINTR);
    return r == 0;
}

} // namespace q4e

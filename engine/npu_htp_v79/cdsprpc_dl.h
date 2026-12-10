#pragma once

#include <cstddef>
#include <cstdint>

namespace q4e {

constexpr int kRpcmemHeapIdSystem = 25;
constexpr uint32_t kRpcmemDefaultFlags = 1;

bool q4e_cdsprpc_available();
const char* q4e_cdsprpc_last_error();

void* q4e_rpcmem_alloc(int heapid, uint32_t flags, size_t size);
void  q4e_rpcmem_free(void* ptr);
int   q4e_rpcmem_to_fd(void* ptr);

bool  q4e_dma_buf_sync(int fd, bool start, bool write);

} // namespace q4e

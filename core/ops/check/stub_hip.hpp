#pragma once
#include <hip/hip_runtime.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace stub {
inline std::atomic<int> busy{0}, early{0};
inline int bad = 0;
inline void expect(const std::string& name, bool ok, const std::string& more = "") {
    bad += !ok;
    std::printf("%s %-64s %s\n", ok ? "ok  " : "FAIL", name.c_str(), more.c_str());
}
inline hipError_t made(void** to, size_t bytes) {
    *to = _aligned_malloc(bytes ? bytes : 1, 4096);
    return *to ? hipSuccess : hipErrorOutOfMemory;
}
}

extern "C" {
hipError_t hipSetDevice(int) { return hipSuccess; }
hipError_t hipGetDeviceCount(int* n) {
    *n = 3;
    return hipSuccess;
}
hipError_t hipDeviceSynchronize(void) {
    stub::busy.store(0);
    return hipSuccess;
}
hipError_t hipDeviceCanAccessPeer(int* can, int, int) {
    *can = 1;
    return hipSuccess;
}
hipError_t hipDeviceEnablePeerAccess(int, unsigned int) { return hipSuccess; }
hipError_t hipDeviceGetStreamPriorityRange(int* least, int* greatest) {
    *least = 1;
    *greatest = -1;
    return hipSuccess;
}
hipError_t hipStreamCreateWithPriority(hipStream_t* s, unsigned int, int) {
    *s = nullptr;
    return hipSuccess;
}
hipError_t hipStreamDestroy(hipStream_t) { return hipSuccess; }
hipError_t hipStreamSynchronize(hipStream_t) {
    stub::busy.store(0);
    return hipSuccess;
}
hipError_t hipStreamQuery(hipStream_t) {
    int was = stub::busy.load();
    while (was > 0 && !stub::busy.compare_exchange_weak(was, was - 1)) {}
    return was > 0 ? hipErrorNotReady : hipSuccess;
}
hipError_t hipMalloc(void** p, size_t bytes) { return stub::made(p, bytes); }
hipError_t hipFree(void* p) {
    _aligned_free(p);
    return hipSuccess;
}
hipError_t hipHostMalloc(void** p, size_t bytes, unsigned int) { return stub::made(p, bytes); }
hipError_t hipHostFree(void* p) {
    _aligned_free(p);
    return hipSuccess;
}
hipError_t hipHostGetDevicePointer(void** to, void* from, unsigned int) {
    *to = from;
    return hipSuccess;
}
hipError_t hipHostRegister(void*, size_t, unsigned int) { return hipSuccess; }
hipError_t hipHostUnregister(void*) { return hipSuccess; }
hipError_t hipMemset(void* p, int v, size_t bytes) {
    if (stub::busy.load()) ++stub::early;
    std::memset(p, v, bytes);
    return hipSuccess;
}
hipError_t hipMemcpy(void* to, const void* from, size_t bytes, hipMemcpyKind) {
    std::memcpy(to, from, bytes);
    return hipSuccess;
}
hipError_t hipMemcpyAsync(void* to, const void* from, size_t bytes, hipMemcpyKind, hipStream_t) {
    std::memcpy(to, from, bytes);
    return hipSuccess;
}
const char* hipGetErrorName(hipError_t) { return "a stubbed error"; }
}

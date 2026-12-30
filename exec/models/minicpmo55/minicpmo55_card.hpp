#pragma once
#include "../../../core/launch.cuh"
#include "../../../mem/card_memory.hpp"
#include "../../paced_read.hpp"
#ifdef FORGE_MO55_TIMED
#include <chrono>
#include <string>
#include <vector>
#endif

namespace forge::minicpmo55 {

struct CallersCard {
    int dev = -1;
    CallersCard() {
        if (hipGetDevice(&dev) != hipSuccess) dev = -1;
    }
    ~CallersCard() {
        if (dev >= 0) (void) hipSetDevice(dev);
    }
    CallersCard(const CallersCard&) = delete;
    CallersCard& operator=(const CallersCard&) = delete;
};

struct HipCard {
    CardMemory<> mem;
    layer::Launch go;
    long launches = 0;
#ifdef FORGE_MO55_TIMED
    int timed = 0;
    std::vector<std::pair<std::string, double>> spent;
#endif

    ~HipCard() {
        if (go.stream) {
            (void) hipSetDevice(mem.card.dev);
            (void) hipStreamSynchronize(go.stream);
            (void) hipStreamDestroy(go.stream);
        }
    }
    void open(int bus) {
        mem.card = bus::pick(bus);
        mem.here();
        check_hip(hipStreamCreate(&go.stream), "hipStreamCreate");
    }
    template <class... P> void run(int blocks, int threads, void (*kernel)(P...), std::type_identity_t<P>... args) {
        ++launches;
        mem.here();
#ifdef FORGE_MO55_TIMED
        if (timed) {
            settle();
            const auto from = std::chrono::steady_clock::now();
            for (int i = 0; i < timed; ++i) go(blocks, threads, kernel, args...);
            settle();
            const char* const name = hipKernelNameRefByPtr((const void*) kernel, go.stream);
            spent.push_back({name ? name : "?", std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - from).count() / timed});
        }
#endif
        go(blocks, threads, kernel, args...);
        check_hip(go.status, "a launch");
    }
    template <class T> T* get(size_t n) { return mem.get<T>(n); }
    template <class T> T* pinned(size_t n) { return mem.shared<T>(n); }
    template <class T> T* here(T* host) { return mem.shared_dev(host); }
    void put(void* to, const void* from, size_t n) { mem.put(to, from, n); }
    void copy(void* to, const void* from, size_t n) {
        mem.here();
        check_hip(hipMemcpyAsync(to, from, n, hipMemcpyDeviceToDevice, go.stream), "a card copy");
    }
    void zero(void* p, size_t n) {
        mem.here();
        check_hip(hipMemsetAsync(p, 0, n, go.stream), "a card clear");
    }
    void kick() { (void) idle(); }
    void settle() {
        mem.here();
        check_hip(hipStreamSynchronize(go.stream), "hipStreamSynchronize");
    }
    bool idle() {
        mem.here();
        const hipError_t e = hipStreamQuery(go.stream);
        if (e != hipSuccess && e != hipErrorNotReady) check_hip(e, "hipStreamQuery");
        return e == hipSuccess;
    }
    size_t held() const { return mem.pool().ledger().held; }
};

}

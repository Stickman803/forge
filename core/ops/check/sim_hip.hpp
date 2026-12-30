#pragma once
#define FORGE_SIM_HIP 1
#include <hip/hip_runtime.h>

#include <atomic>
#include <condition_variable>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <thread>

enum hipError_t { hipSuccess = 0, hipErrorOutOfMemory = 2, hipErrorNotReady = 600, hipErrorPeerAccessAlreadyEnabled = 704 };
enum hipMemcpyKind { hipMemcpyHostToDevice = 1, hipMemcpyDeviceToHost = 2 };
constexpr unsigned hipHostMallocPortable = 1, hipHostMallocMapped = 2, hipHostMallocCoherent = 4;

namespace sim {

struct Queue {
    int device;
    std::mutex lock;
    std::condition_variable moved;
    std::deque<std::function<void()>> work;
    size_t put = 0, sent = 0, done = 0;
    bool over = false;
    std::thread hand;

    explicit Queue(int d);
    ~Queue() {
        {
            const std::lock_guard g(lock);
            sent = put;
            over = true;
        }
        moved.notify_all();
        hand.join();
    }
    void add(std::function<void()> f) {
        const std::lock_guard g(lock);
        work.push_back(std::move(f));
        ++put;
    }
    void send() {
        {
            const std::lock_guard g(lock);
            sent = put;
        }
        moved.notify_all();
    }
    bool idle() {
        const std::lock_guard g(lock);
        return done == put;
    }
    void finish() {
        send();
        std::unique_lock g(lock);
        moved.wait(g, [&] { return done == sent; });
    }
};

inline thread_local int device = 0;
inline thread_local bool on_card = false;
inline bool peers = true;
inline std::atomic<size_t> crossed = 0, through_ram = 0;
inline std::mutex book;
inline std::map<uintptr_t, std::pair<size_t, int>> rooms;
inline std::vector<Queue*> queues;

inline int owner(const volatile void* p) {
    const std::lock_guard g(book);
    auto it = rooms.upper_bound((uintptr_t) p);
    if (it == rooms.begin()) return -2;
    --it;
    return (uintptr_t) p < it->first + it->second.first ? it->second.second : -2;
}
inline bool readable(const volatile void* p) {
    if (!on_card) return true;
    const int o = owner(p);
    return o == device || o == -1;
}
inline void wrote(const volatile void* p) {
    if (!on_card) return;
    const int o = owner(p);
    crossed += o >= 0 && o != device;
    through_ram += o == -1;
}
inline Queue::Queue(int d) : device(d) {
    hand = std::thread([this] {
        sim::device = device;
        on_card = true;
        for (;;) {
            std::function<void()> f;
            {
                std::unique_lock g(lock);
                moved.wait(g, [&] { return done < sent || over; });
                if (done == sent) return;
                f = std::move(work.front());
                work.pop_front();
            }
            f();
            {
                const std::lock_guard g(lock);
                ++done;
            }
            moved.notify_all();
        }
    });
}
inline Queue* own_queue(int d) {
    static Queue q[4] = {Queue(0), Queue(1), Queue(2), Queue(3)};
    return &q[d];
}
inline hipError_t room(void** to, size_t bytes, int who) {
    *to = _aligned_malloc(bytes, 4096);
    if (!*to) return hipErrorOutOfMemory;
    memset(*to, 0xa5, bytes);
    const std::lock_guard g(book);
    rooms[(uintptr_t) *to] = {bytes, who};
    return hipSuccess;
}
inline hipError_t leave(void* p) {
    {
        const std::lock_guard g(book);
        rooms.erase((uintptr_t) p);
    }
    _aligned_free(p);
    return hipSuccess;
}
}

typedef sim::Queue* hipStream_t;

namespace sim {
inline hipError_t launch(hipStream_t s, int blocks, int threads, std::function<void()> body) {
    (s ? s : own_queue(device))->add([=] { lanes::run(blocks, threads, body, (uint64_t) blocks * 77 + (uint64_t) threads); });
    return hipSuccess;
}
}

inline hipError_t hipSetDevice(int d) {
    sim::device = d;
    return hipSuccess;
}
inline hipError_t hipGetDevice(int* d) {
    *d = sim::device;
    return hipSuccess;
}
inline hipError_t hipStreamCreate(hipStream_t* s) {
    *s = new sim::Queue(sim::device);
    const std::lock_guard g(sim::book);
    sim::queues.push_back(*s);
    return hipSuccess;
}
inline hipError_t hipStreamDestroy(hipStream_t s) {
    {
        const std::lock_guard g(sim::book);
        std::erase(sim::queues, s);
    }
    delete s;
    return hipSuccess;
}
inline hipError_t hipStreamQuery(hipStream_t s) {
    if (!s) s = sim::own_queue(sim::device);
    s->send();
    return s->idle() ? hipSuccess : hipErrorNotReady;
}
inline hipError_t hipStreamSynchronize(hipStream_t s) {
    (s ? s : sim::own_queue(sim::device))->finish();
    return hipSuccess;
}
inline hipError_t hipDeviceSynchronize() {
    std::vector<sim::Queue*> all;
    {
        const std::lock_guard g(sim::book);
        for (sim::Queue* q : sim::queues)
            if (q->device == sim::device) all.push_back(q);
    }
    sim::own_queue(sim::device)->finish();
    for (sim::Queue* q : all) q->finish();
    return hipSuccess;
}
inline hipError_t hipDeviceCanAccessPeer(int* can, int, int) {
    *can = sim::peers;
    return hipSuccess;
}
inline hipError_t hipDeviceEnablePeerAccess(int, unsigned) { return hipSuccess; }
inline hipError_t hipMalloc(void** p, size_t bytes) { return sim::room(p, bytes, sim::device); }
inline hipError_t hipFree(void* p) { return sim::leave(p); }
inline hipError_t hipHostMalloc(void** p, size_t bytes, unsigned) { return sim::room(p, bytes, -1); }
inline hipError_t hipHostFree(void* p) { return sim::leave(p); }
inline hipError_t hipHostGetDevicePointer(void** to, void* from, unsigned) {
    *to = from;
    return hipSuccess;
}
inline hipError_t hipMemset(void* p, int v, size_t bytes) {
    sim::own_queue(sim::device)->add([=] { memset(p, v, bytes); });
    return hipSuccess;
}
inline hipError_t hipMemcpy(void* to, const void* from, size_t bytes, hipMemcpyKind) {
    sim::own_queue(sim::device)->finish();
    memcpy(to, from, bytes);
    return hipSuccess;
}

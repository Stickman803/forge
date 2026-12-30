#include "../core/ops/check/stub_hip.hpp"
#include "relay.hpp"

#include <vector>

using namespace forge;
using stub::expect;

extern "C" {
hipError_t hipLaunchKernel(const void*, dim3, dim3, void**, size_t, hipStream_t) {
    return hipSuccess;
}
hipError_t __hipPushCallConfiguration(dim3, dim3, size_t, hipStream_t) { return hipSuccess; }
hipError_t __hipPopCallConfiguration(dim3*, dim3*, size_t*, hipStream_t*) { return hipSuccess; }
void** __hipRegisterFatBinary(const void*) {
    static void* none = nullptr;
    return &none;
}
void __hipRegisterFunction(void**, const void*, char*, const char*, unsigned int, void*, void*, void*, void*, int*) {}
void __hipUnregisterFatBinary(void**) {}
}

constexpr uint32_t kMost = 0xe0000000u, kNext = 0x10000000u;

static void stain(const relay::Relay& r, uint32_t read) {
    for (int c = 0; c < 2; ++c) {
        const uint32_t note[4] = {read, relay::kLate, read, 3};
        std::memcpy(const_cast<uint32_t*>(r.ledger(c)), note, sizeof note);
    }
}

static void relays() {
    relay::Relay r;
    expect("two cards open", r.open({0}, {1}, 4, 65536));
    expect("the first read is number one", r.begin(kMost, 1000) && r.read() == 1);
    stain(r, 1);
    expect("a failure of this read is told", !r.verdict().ok);
    expect("the numbers start over", r.begin(kNext, 1000) && r.read() == 1);
    expect("an old failure is not the new read's", r.verdict().ok, "why " + std::to_string(r.verdict().why));

    relay::Relay q;
    expect("two more cards open", q.open({0}, {1}, 4, 65536) && q.begin(kMost, 1000));
    stain(q, 1);
    stub::busy = 5;
    stub::early = 0;
    const bool went = q.begin_behind(kNext, 1000);
    expect("a read queued behind another starts over too", went && q.read() == 1, "read " + std::to_string(q.read()));
    expect("nothing is cleared under a running card", stub::early.load() == 0 && stub::busy.load() == 0, std::to_string(stub::early.load()) + " cleared early");
    expect("and it carries no old failure", q.verdict().ok, "why " + std::to_string(q.verdict().why));
    expect("later reads are queued as before", q.begin_behind(4, 1000) && q.read() == 1 + kNext);
}

int main() {
    relays();
    std::printf(stub::bad ? "ROLLOVER FAILED\n" : "ROLLOVER OK\n");
    return stub::bad ? 1 : 0;
}

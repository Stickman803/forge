#include "../core/bus_select.hpp"
#include "../core/full_layer_glimmer.cuh"
#include <fstream>
#include <vector>

namespace forge::layer {

constexpr int B = 16, H = 6656, F = 19968, V = 202048;
using Model = Glimmer<B, H, F>;

void check(hipError_t e) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "HIP: %s\n", hipGetErrorName(e));
        std::exit(2);
    }
}

struct Weights {
    std::ifstream input;
    std::vector<void*> device;
    explicit Weights(const char* path) : input(path, std::ios::binary) {
        input.exceptions(std::ios::badbit | std::ios::failbit);
    }
    ~Weights() {
        for (auto p : device) (void) hipFree(p);
    }
    template <class T> T* allocate(size_t n) {
        void* p = nullptr;
        check(hipMalloc(&p, sizeof(T) * n));
        device.push_back(p);
        return (T*) p;
    }
    template <class T = float> T* load(size_t n) {
        T* p = allocate<T>(n);
        constexpr size_t chunk = (16 << 20) / sizeof(T);
        std::vector<T> host(n < chunk ? n : chunk);
        for (size_t i = 0; i < n; i += chunk) {
            const size_t bytes = sizeof(T) * (n - i < chunk ? n - i : chunk);
            input.read((char*) host.data(), bytes);
            check(hipMemcpy(p + i, host.data(), bytes, hipMemcpyHostToDevice));
        }
        return p;
    }
    Int4 matrix(size_t rows, size_t cols) {
        return {load<uint4>(rows * cols / 32), load<SO>(rows * cols / 256)};
    }
};

__global__ void __launch_bounds__(256) softcap(float* logits, const float* scale) {
    const int j = blockIdx.x * 256 + threadIdx.x;
    if (j < B * V) logits[j] = 20.f * tanhf(logits[j] * scale[j / V] * (0.19611613513818404f / 20.f));
}

void save(std::ofstream& out, float* p, int count) {
    std::vector<float> v(count);
    check(hipMemcpy(v.data(), p, count * sizeof(float), hipMemcpyDeviceToHost));
    out.write((char*) v.data(), count * sizeof(float));
}

int execute(const char* path, const char* result) {
    int n = 0;
    check(hipGetDeviceCount(&n));
    bus::Card cards[2];
    if (n == 1) bus::select({3}, cards);
    else bus::select({3, 6}, cards);
    bus::bind(cards[0]);
    std::printf("Glimmer layer 51, bus %d (%s), %d positions, %d logits each\n", cards[0].spec->bus, cards[0].arch, B, V);
    Weights io(path);
    float* res = io.load(B * H);
    const GlimmerWeights w{io.matrix(Model::QKV, H), io.matrix(H, Model::A), io.matrix(2 * F, H), io.matrix(H, F),
                           io.load(H), nullptr, nullptr, io.load(H), io.load(H), io.load(H)};
    const Int4 gate = io.matrix(Model::A, H);
    const float* norm = io.load(H);
    const Int4 head = io.matrix(V, H);
    if (io.input.peek() != EOF) return 3;
    auto& scratch = *io.allocate<Model::Scratch>(1);
    float* logits = io.allocate<float>(B * V);
    Launch run;
    Model::global(run, w, gate, scratch, res);
    auto& q = scratch.h;
    run(B, 256, normalize<H, B, 0, false, true>, res, nullptr, nullptr, nullptr, norm, nullptr, q.x, q.sums, q.scale, 1e-5f);
    gemv<V, 2>(run, head, q, logits);
    run((B * V + 255) / 256, 256, softcap, logits, q.scale);
    check(run.status);
    check(hipDeviceSynchronize());
    std::ofstream out(result, std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    save(out, res, B * H);
    save(out, logits, B * V);
    out.close();
    return 0;
}
}

int main(int argc, char** argv) {
    if (argc != 3) return 1;
    return forge::layer::execute(argv[1], argv[2]);
}

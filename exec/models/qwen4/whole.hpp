#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include "qwen4_shape.hpp"

namespace forge::qwen4::whole {

struct Part {
    void* live;
    size_t bytes;
};

struct Shape {
    static constexpr int rows = 8, hidden = Model::hidden, vocab = Model::vocab, context = Model::context, held = 32768, searched = 64, cells = 4;
};

struct Layer {
    float *state = nullptr, *past = nullptr, *tail = nullptr, *spare = nullptr, *pooled_scale = nullptr;
    int8_t* pooled_bytes = nullptr;
    void *k = nullptr, *v = nullptr, *k_scale = nullptr, *v_scale = nullptr;
    void *near_k = nullptr, *near_v = nullptr, *near_k_scale = nullptr, *near_v_scale = nullptr;
    const int32_t* seat = nullptr;
};
struct Experts {
    const uint8_t* base;
    const int32_t* slot;
    int each;
};

void open(int hub_device, int twin_device, int aid_device, hipStream_t hub_queue, hipStream_t twin_queue, hipStream_t aid_queue, const std::string& folder);
void finish();
std::shared_ptr<void> start(const std::string& folder);
void close();
bool holds(const std::string& folder);
float* words_in();
float* tables_in();
float* scores();
const std::vector<Part>& parts();
Layer layer(int l);
float* table_past();
const void* weight(const std::string& name);
const void* twin_gate(int l);
Experts experts(int card);
void tap(float* to, long long stride);
void reset();
void stand(int position);
void see();
void plain(int from, int upto);
void load(int position, int kept, int width, const uint32_t* places);
void seat(int blocks);
int32_t* places();
void keep_early(int kept);
void hold_back(bool on);
void prepare();
void draft_words(const std::vector<int>& words, const uint8_t* on_card);
void draft_find(const float* rows, const float* look, const uint32_t* err, int most, int* ids, float* values, float* out);
void submit(int most, int some, int* ids, float* values);
void note(bool on_hub, volatile uint32_t* to, uint32_t key);
void settle(int kept);
bool aided();
bool borrows();
bool due();
void turn();
void timed(int rows, double spent);
void drop();
void lend(bool on);
bool lost();

}

#include "sim_cards.hpp"

#include <cstdio>
#include <map>

using namespace forge::exec;

namespace {

using Args = std::map<std::string, std::string>;

double num(const Args& a, const char* key, double other) {
    const auto it = a.find(key);
    return it == a.end() ? other : std::stod(it->second);
}
std::vector<double> nums(const std::string& text) {
    std::vector<double> out;
    std::stringstream s(text);
    for (std::string v; std::getline(s, v, ',');) out.push_back(std::stod(v));
    return out;
}
std::string joined(const std::vector<int>& v) {
    std::string out = "[";
    for (size_t i = 0; i < v.size(); ++i) out += (i ? "," : "") + std::to_string(v[i]);
    return out + "]";
}

int cpu() {
    const std::vector<Core> cores = this_cpu();
    const CpuShare s = share_cpu(cores, {}, {});
    std::printf("{\"cores\":%zu,\"pool\":%s,\"quiet\":%s}\n", cores.size(), joined(s.pool).c_str(), joined(s.quiet).c_str());
    return 0;
}

int show(const Args& a) {
    const Plan p = Plan::load(a.at("plan"));
    const CpuShare s = share_cpu(this_cpu(), p.pool, p.quiet);
    const char* mode = p.read == Plan::Read::split ? "split" : p.read == Plan::Read::stages ? "stages" : "relay";
    std::printf("{\"cards\":%zu,\"mode\":\"%s\",\"width\":%d,\"edges\":%zu,\"pool\":%s,\"quiet\":%s,\"largest\":%d}\n", p.cards.size(), mode, p.width(), p.edges.size(), joined(s.pool).c_str(), joined(s.quiet).c_str(), p.classes.back());
    return 0;
}

int sim(const Args& a) {
    const Plan p = Plan::load(a.at("plan"));
    SimLoad load;
    load.stage_us = nums(a.at("stage-us"));
    load.jitter = num(a, "jitter", 0);
    load.wire_us = num(a, "wire-us", 100);
    load.launch_us = num(a, "launch-us", 120);
    load.seed = static_cast<u64>(num(a, "seed", 1));
    load.broken_card = static_cast<int>(num(a, "break", -1));
    load.broken_after = static_cast<int>(num(a, "after", 0));
    load.wedge = num(a, "wedge", 0) != 0;
    std::vector<SimWork> works;
    const int slots = static_cast<int>(num(a, "slots", 1));
    for (int i = 0; i < static_cast<int>(num(a, "chunks", 8)); ++i) works.push_back({i % slots, i < slots, i});
    SimCards cards(p, load);
    const SimRun r = simulate(p, cards, works);
    std::printf("{\"finished\":%d,\"wedged\":%d,\"in_order\":%d,\"landed\":%d,\"failures\":%d,\"us\":%.1f,\"overwritten\":%d,\"longest_wait_us\":%.1f,\"busy_us\":[", r.finished, r.wedged, r.in_order, r.landed, r.failures, r.us, cards.overwritten(), cards.longest_wait_us());
    for (size_t i = 0; i < r.busy_us.size(); ++i) std::printf("%s%.1f", i ? "," : "", r.busy_us[i]);
    std::printf("],\"spans\":[");
    for (size_t i = 0; i < cards.spans().size(); ++i) {
        const SimSpan& s = cards.spans()[i];
        std::printf("%s[%d,%d,%.1f,%.1f,%.1f]", i ? "," : "", s.card, s.id, s.began, s.waited, s.ended);
    }
    std::printf("]}\n");
    return 0;
}

}

int main(int argc, char** argv) {
    Args a;
    const std::string what = argc > 1 ? argv[1] : "";
    for (int i = 2; i + 1 < argc; i += 2) a[std::string(argv[i]).substr(2)] = argv[i + 1];
    try {
        if (what == "cpu") return cpu();
        if (what == "plan") return show(a);
        if (what == "sim") return sim(a);
        std::fprintf(stderr, "mock_engine cpu | plan | sim\n");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
    }
    return 2;
}

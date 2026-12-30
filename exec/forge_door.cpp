#include <windows.h>
#include <tlhelp32.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
constexpr int kReaderRoomMiB = 1024, kMostRoomMiB = 6144;

struct Lines {
    HANDLE from = nullptr;
    std::string held;
    size_t at = 0;
    bool next(std::string& line) {
        for (;;) {
            if (const size_t end = held.find('\n', at); end != std::string::npos) {
                line.assign(held, 0, end);
                held.erase(0, end + 1);
                at = 0;
                while (!line.empty() && line.back() == '\r') line.pop_back();
                return true;
            }
            at = held.size();
            char block[1 << 16];
            DWORD got = 0;
            if (!ReadFile(from, block, sizeof block, &got, nullptr) || !got) return false;
            held.append(block, got);
        }
    }
};

bool put(HANDLE to, const std::string& text) {
    for (size_t at = 0; at < text.size();) {
        DWORD done = 0;
        if (!WriteFile(to, text.data() + at, DWORD(std::min<size_t>(text.size() - at, 1 << 20)), &done, nullptr) || !done) return false;
        at += done;
    }
    return true;
}

std::string field(const std::string& json, const char* name) {
    const std::string key = "\"" + std::string(name) + "\"";
    size_t at = json.find(key);
    if (at == std::string::npos) return {};
    at = json.find(':', at + key.size());
    if (at == std::string::npos) return {};
    at = json.find_first_not_of(' ', at + 1);
    if (at == std::string::npos) return {};
    if (json[at] != '"') return json.substr(at, json.find_first_of(",}]", at) - at);
    const size_t end = json.find("\"", at + 1);
    return json.substr(at + 1, end == std::string::npos ? end : end - at - 1);
}
double number(const std::string& json, const char* name) { return std::atof(field(json, name).c_str()); }

std::wstring wide(const std::string& s) {
    std::wstring out(size_t(MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), nullptr, 0)), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), out.data(), int(out.size()));
    return out;
}
std::string narrow(const wchar_t* s) {
    const int n = WideCharToMultiByte(CP_UTF8, 0, s, -1, nullptr, 0, nullptr, nullptr);
    std::string out(size_t(std::max(n, 1)), '\0');
    WideCharToMultiByte(CP_UTF8, 0, s, -1, out.data(), n, nullptr, nullptr);
    out.pop_back();
    return out;
}
std::wstring quoted(const std::wstring& s) {
    if (!s.empty() && s.find_first_of(L" \t\"") == std::wstring::npos) return s;
    std::wstring out = L"\"";
    size_t slashes = 0;
    for (const wchar_t c : s) {
        if (c == L'\\') {
            ++slashes;
            continue;
        }
        out.append(c == L'"' ? slashes * 2 + 1 : slashes, L'\\');
        slashes = 0;
        out += c;
    }
    out.append(slashes * 2, L'\\');
    return out + L'"';
}

std::wstring lending_desk() {
    const DWORD me = GetCurrentProcessId();
    DWORD parent = 0;
    PROCESSENTRY32W one{};
    one.dwSize = sizeof one;
    const HANDLE all = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    for (BOOL more = Process32FirstW(all, &one); more && !parent; more = Process32NextW(all, &one))
        if (one.th32ProcessID == me) parent = one.th32ParentProcessID;
    CloseHandle(all);
    return L"\\\\.\\pipe\\forge_door_" + std::to_wstring(parent);
}

struct Picture {
    int rows = 0;
    std::string path;
};

struct Ask {
    int64_t id = 0;
    int prompt = 0, most = 0, made = 0, last = -1, slot = -1, read = 0;
    bool silent = false, stopped = false, parked = false;
    std::vector<int> ids, kept;
    std::vector<std::string> spare;
    std::string over;
    Clock::time_point born, left;
};

struct Door {
    HANDLE out = GetStdHandle(STD_OUTPUT_HANDLE), to = nullptr, child = nullptr, job = nullptr;
    std::mutex say_mu, ask_mu, send_mu;
    std::vector<int> stops{2};
    std::map<int, Picture> pictures;
    std::map<int64_t, Ask> asks;
    int64_t count = 0;
    int patch = 10, ctx = 0, failures = 0, slots = 1;
    bool shows = false, warned = false;
    std::atomic<bool> ready{false}, leaving{false}, broken{false};
    std::mutex room_mu, answer_mu;
    std::condition_variable answer_cv;
    int asked = 0, answered = 0, refused = 0;
    bool ended = false, lent = false;

    bool room(char what, bool on) {
        std::lock_guard<std::mutex> turn(room_mu);
        std::unique_lock<std::mutex> lk(answer_mu);
        const int n = ++asked;
        const auto line = [&](bool way) { return std::string(1, what) + (way ? " 1 " : " 0 ") + std::to_string(n) + "\n"; };
        if (shows && send(line(on)) && answer_cv.wait_for(lk, std::chrono::seconds(30), [&] { return answered >= n || refused >= n || ended; }) && answered >= n) return true;
        if (shows && on) send(line(false));
        return false;
    }
    void lend_to_readers() {
        const HANDLE desk = CreateNamedPipeW(lending_desk().c_str(), PIPE_ACCESS_DUPLEX | FILE_FLAG_FIRST_PIPE_INSTANCE, PIPE_TYPE_BYTE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS, 1, 4096, 4096, 0, nullptr);
        if (desk == INVALID_HANDLE_VALUE) {
            std::fprintf(stderr, "forge_door: no desk for the picture reader: Windows error %lu\n", GetLastError());
            return;
        }
        while (ConnectNamedPipe(desk, nullptr) || GetLastError() == ERROR_PIPE_CONNECTED) {
            Lines in;
            in.from = desk;
            bool held = false, given = false;
            for (std::string line; in.next(line);) {
                bool ok = false;
                if (line == "H 1" || line == "H 0") {
                    ok = room('H', line[2] == '1');
                    held = ok && line[2] == '1';
                } else if (line == "V 1") {
                    ok = given = room('V', true);
                }
                if (!put(desk, ok ? "OK\n" : "ERR\n")) break;
            }
            DisconnectNamedPipe(desk);
            if (held) room('H', false);
            if (given) {
                Sleep(300);
                room('V', false);
            }
        }
    }

    void say(const std::string& line) {
        std::lock_guard<std::mutex> lk(say_mu);
        put(out, line + "\n");
    }
    bool send(const std::string& text) {
        std::lock_guard<std::mutex> lk(send_mu);
        return to && put(to, text);
    }
    void leave() {
        if (leaving.exchange(true)) return;
        {
            std::lock_guard<std::mutex> lk(ask_mu);
            for (const auto& a : asks) send("X@" + std::to_string(a.first) + "\n");
        }
        send("Q\n");
        std::lock_guard<std::mutex> lk(send_mu);
        CloseHandle(to);
        to = nullptr;
    }

    bool start(const std::vector<std::wstring>& argv) {
        SECURITY_ATTRIBUTES pass{sizeof pass, nullptr, TRUE};
        HANDLE in_r = nullptr, in_w = nullptr, out_r = nullptr, out_w = nullptr;
        if (!CreatePipe(&in_r, &in_w, &pass, 1 << 20) || !CreatePipe(&out_r, &out_w, &pass, 1 << 20)) return false;
        SetHandleInformation(in_w, HANDLE_FLAG_INHERIT, 0);
        SetHandleInformation(out_r, HANDLE_FLAG_INHERIT, 0);
        std::wstring line;
        for (const std::wstring& a : argv) line += (line.empty() ? L"" : L" ") + quoted(a);
        job = CreateJobObjectW(nullptr, nullptr);
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION rule{};
        rule.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        SetInformationJobObject(job, JobObjectExtendedLimitInformation, &rule, sizeof rule);
        STARTUPINFOW how{};
        how.cb = sizeof how;
        how.dwFlags = STARTF_USESTDHANDLES;
        how.hStdInput = in_r;
        how.hStdOutput = out_w;
        how.hStdError = GetStdHandle(STD_ERROR_HANDLE);
        SetHandleInformation(how.hStdError, HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT);
        PROCESS_INFORMATION got{};
        const BOOL ok = CreateProcessW(argv[0].c_str(), line.data(), nullptr, nullptr, TRUE, CREATE_SUSPENDED | CREATE_NO_WINDOW, nullptr, nullptr, &how, &got);
        const DWORD why = GetLastError();
        CloseHandle(in_r);
        CloseHandle(out_w);
        if (!ok) {
            std::fprintf(stderr, "forge_door: cannot start %s: Windows error %lu\n", narrow(argv[0].c_str()).c_str(), why);
            return false;
        }
        AssignProcessToJobObject(job, got.hProcess);
        ResumeThread(got.hThread);
        CloseHandle(got.hThread);
        child = got.hProcess;
        to = in_w;
        from.from = out_r;
        return true;
    }

    Lines from;

    static void drop(std::vector<std::string>& files) {
        for (const std::string& p : files) DeleteFileW(wide(p).c_str());
        files.clear();
    }
    Ask* named(const std::string& id) {
        const auto a = asks.find(std::strtoll(id.c_str(), nullptr, 10));
        return a == asks.end() ? nullptr : &a->second;
    }
    Ask* seated(int slot) {
        for (auto& a : asks)
            if (a.second.slot == slot) return &a.second;
        return nullptr;
    }
    static std::string token(const Ask& a, int t) { return (a.slot < 0 ? "T " : "BT " + std::to_string(a.slot) + " ") + std::to_string(t); }
    void accept(const Ask& a) { say("DONE 0 " + std::to_string(a.prompt) + " 0 0 slot 0 0 0\nBADM " + std::to_string(a.slot) + " 1"); }
    void end(Ask& a, const std::string& line) {
        if (a.parked) {
            a.over = line;
            return;
        }
        say(line);
        asks.erase(a.id);
    }
    void stop(Ask* a) {
        if (!a || a->stopped) return;
        a->stopped = true;
        send("X@" + std::to_string(a->id) + "\n");
    }
    void give_way(int slot) {
        std::lock_guard<std::mutex> lk(ask_mu);
        Ask* a = seated(-1);
        if (!a || a->made || a->silent || a->stopped || slot < 0 || slot >= slots || seated(slot)) return;
        a->slot = slot;
        a->parked = true;
        a->left = Clock::now();
        say("YIELDED " + std::to_string(slot) + " " + std::to_string(a->read) + "\nDONE 0 " + std::to_string(a->prompt) + " 0 0 cancel 0 0 0");
    }
    void sweep() {
        std::lock_guard<std::mutex> lk(ask_mu);
        for (auto a = asks.begin(); a != asks.end();) {
            if (!a->second.parked || Clock::now() - a->second.left < std::chrono::seconds(10)) {
                ++a;
                continue;
            }
            stop(&a->second);
            a = asks.erase(a);
        }
    }

    void finish(const std::string& id, const std::string& json) {
        std::lock_guard<std::mutex> lk(ask_mu);
        Ask* a = named(id);
        if (!a) return;
        drop(a->spare);
        const std::string seat = "BDONE " + std::to_string(a->slot) + " " + std::to_string(a->made) + " ";
        const std::string error = field(json, "error");
        if (!error.empty()) {
            const std::string text = field(json, "message");
            if (error == "engine" && ++failures > 1) {
                broken = true;
                say("ERR fatal GPU error: " + text);
                asks.erase(a->id);
            } else {
                if (a->slot >= 0) std::fprintf(stderr, "forge_door: slot %d: %s\n", a->slot, text.c_str());
                end(*a, a->slot < 0 ? "ERR " + text : seat + "error 0");
            }
            return;
        }
        failures = 0;
        const bool ended = std::find(stops.begin(), stops.end(), a->last) != stops.end();
        const char* how = ended ? "stop" : a->stopped ? "cancel" : "length";
        const int cached = int(number(json, "cached_n"));
        const long long kept = static_cast<long long>(number(json, "accepted")), offered = static_cast<long long>(number(json, "drafted"));
        const double read_ms = number(json, "prompt_ms"), write_ms = number(json, "predicted_ms");
        char line[256];
        if (a->slot < 0) std::snprintf(line, sizeof line, "RESUME %d\nDONE %d %d %.3f %.3f %s %lld %lld %d", cached, a->made, a->prompt, read_ms, write_ms, how, kept, offered, cached);
        else std::snprintf(line, sizeof line, "%s%s %.3f read=%.3f drafts=%lld:%lld cached=%d", seat.c_str(), how, write_ms, read_ms, offered, kept, cached);
        end(*a, line);
    }

    void listen() {
        std::string line;
        while (from.next(line)) {
            const size_t sp = line.find(' ');
            const std::string rest = sp == std::string::npos ? "" : line.substr(sp + 1);
            if (line.rfind("T@", 0) == 0) {
                std::string text;
                std::istringstream words(rest);
                std::lock_guard<std::mutex> lk(ask_mu);
                Ask* a = named(line.substr(2, sp - 2));
                for (int t; words >> t;) {
                    if (!a || a->silent) continue;
                    ++a->made;
                    a->last = t;
                    if (a->parked) a->kept.push_back(t);
                    else text += (text.empty() ? "" : "\n") + token(*a, t);
                }
                if (!text.empty()) say(text);
            } else if (line.rfind("P ", 0) == 0) {
                const int read = int(number(rest, "read")), all = int(number(rest, "prompt"));
                std::lock_guard<std::mutex> lk(ask_mu);
                Ask* a = named(field(rest, "id"));
                if (a) a->read = read;
                if (a && a->slot < 0) say("PP " + std::to_string(read) + " " + std::to_string(all) + " " + std::to_string(std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - a->born).count()));
            } else if (line.rfind("E@V ", 0) == 0 || line.rfind("E@H ", 0) == 0) {
                std::fprintf(stderr, "%s\n", line.c_str());
                std::lock_guard<std::mutex> lk(answer_mu);
                refused = asked;
                answer_cv.notify_all();
            } else if (line.rfind("E@", 0) == 0) {
                finish(line.substr(2, sp - 2), rest);
                if (broken) leave();
            } else if (line.rfind("R ", 0) == 0 && !ready) {
                ctx = int(number(rest, "ctx"));
                shows = field(rest, "pictures") == "true";
                say("INFO engine=forge backend=" + field(rest, "backend") + " drafter=" + field(rest, "drafter") + " rows=" + field(rest, "rows") + " pictures=" + (shows ? "1 vram_elastic=1 picture_list=1" : "0") + (slots > 1 ? " batch_slots=" + std::to_string(slots) + " slot_read=1" : ""));
                ready = true;
                say("READY " + std::to_string(ctx) + " stop");
            } else if (line.rfind("V ", 0) == 0) {
                std::lock_guard<std::mutex> lk(answer_mu);
                answered = std::max(answered, int(number(rest, "n")));
                answer_cv.notify_all();
            } else {
                std::fprintf(stderr, "%s\n", line.c_str());
            }
        }
        {
            std::lock_guard<std::mutex> lk(answer_mu);
            ended = true;
            answer_cv.notify_all();
        }
        std::lock_guard<std::mutex> lk(ask_mu);
        if (!asks.empty() && !leaving) say("ERR fatal GPU error: the engine ended during the request");
        for (auto& a : asks) drop(a.second.spare);
        asks.clear();
    }

    bool split(const std::string& path, int64_t id, std::vector<std::string>& spare, std::string& say_to) {
        FILE* f = _wfopen(wide(path).c_str(), L"rb");
        if (!f) return false;
        bool ok = false;
        char list[6] = {};
        if (std::fread(list, 1, sizeof list, f) == sizeof list && !std::memcmp(list, "SVEL1\n", sizeof list)) {
            std::string all;
            char block[4096];
            for (size_t got; (got = std::fread(block, 1, sizeof block, f)) > 0;) all.append(block, got);
            std::fclose(f);
            std::istringstream lines(all);
            for (std::string line; std::getline(lines, line);) {
                int rows = 0, at = 0;
                if (std::sscanf(line.c_str(), "%d %n", &rows, &at) < 1 || rows <= 0 || !at || size_t(at) >= line.size()) return false;
                say_to += "M@" + std::to_string(id) + " " + std::to_string(rows) + " " + line.substr(size_t(at)) + "\n";
                ok = true;
            }
            return ok;
        }
        std::rewind(f);
        for (int32_t head[5]; std::fread(head, 4, 5, f) == 5;) {
            ok = head[0] == 0x31455653 && head[1] > 0 && head[1] <= 1 << 20 && head[4] > 0 && head[4] <= 1 << 16;
            if (!ok) break;
            std::vector<float> rows(size_t(head[1]) * size_t(head[4]));
            ok = std::fread(rows.data(), 4, rows.size(), f) == rows.size();
            if (!ok) break;
            const std::string name = path + "." + std::to_string(id) + "." + std::to_string(spare.size());
            FILE* g = _wfopen(wide(name).c_str(), L"wb");
            ok = g && std::fwrite(head, 4, 5, g) == 5 && std::fwrite(rows.data(), 4, rows.size(), g) == rows.size();
            if (g) std::fclose(g);
            spare.push_back(name);
            if (!ok) break;
            say_to += "M@" + std::to_string(id) + " " + std::to_string(head[1]) + " " + name + "\n";
        }
        std::fclose(f);
        return ok;
    }

    void generate(const std::string& line, bool embedded, int slot = -1) {
        std::vector<std::string> parts;
        std::istringstream words(line);
        for (std::string w; words >> w;) parts.push_back(w);
        if (parts.size() < 3) return say("ERR expected: GEN <max_new> [key=value ...] <id,id,...>");
        int most = std::atoi(parts[1].c_str());
        double temp = 0, top_p = 1, min_p = 0;
        int top_k = 0;
        uint64_t seed = uint64_t(Clock::now().time_since_epoch().count()) & 0x7fffffff;
        size_t at = 2;
        for (; at + 1 < parts.size(); ++at) {
            const size_t eq = parts[at].find('=');
            if (eq == std::string::npos) break;
            const std::string key = parts[at].substr(0, eq), value = parts[at].substr(eq + 1);
            if (key == "temperature") temp = std::atof(value.c_str());
            else if (key == "top_p") top_p = std::atof(value.c_str());
            else if (key == "min_p") min_p = std::atof(value.c_str());
            else if (key == "top_k") top_k = std::atoi(value.c_str());
            else if (key == "seed") seed = std::strtoull(value.c_str(), nullptr, 10);
            else if (key.rfind("penalty_", 0) == 0 && !warned) {
                warned = true;
                std::fprintf(stderr, "forge_door: Forge has no penalties; %s is not applied\n", parts[at].c_str());
            }
        }
        std::string file;
        for (; embedded && at + 1 < parts.size(); ++at) file += (file.empty() ? "" : " ") + parts[at];
        if (at + 1 != parts.size()) return say("ERR the request line has something before its ids that is not a key");
        std::vector<int> ids;
        for (const char* p = parts.back().c_str(); *p;) {
            char* end = nullptr;
            ids.push_back(int(std::strtol(p, &end, 10)));
            if (end == p) return say("ERR bad token id");
            p = *end == ',' ? end + 1 : end;
        }
        if (int(ids.size()) >= ctx) return say("ERR the prompt has " + std::to_string(ids.size()) + " tokens and the context holds " + std::to_string(ctx));

        Ask now;
        now.id = ++count;
        now.prompt = int(ids.size());
        now.silent = most <= 0;
        now.most = std::max(1, most);
        now.born = Clock::now();
        now.slot = slot;
        now.ids = ids;
        std::string text;
        if (embedded) {
            if (!shows) return say("ERR this engine reads no pictures yet");
            if (!split(file, now.id, now.spare, text)) {
                drop(now.spare);
                return say("ERR the pictures' file could not be read");
            }
        }
        for (int& t : ids) {
            if (t >= 0) continue;
            const int idx = (-t - 1) / 8192, row = (-t - 1) % 8192;
            const auto p = pictures.find(idx);
            if (p == pictures.end()) {
                drop(now.spare);
                return say("ERR picture " + std::to_string(idx) + " was not sent");
            }
            if (!row) text += "M@" + std::to_string(now.id) + " " + std::to_string(p->second.rows) + " " + p->second.path + "\n";
            t = patch;
        }
        if (temp <= 0) temp = 0, top_p = 1, top_k = 1, min_p = 0;
        else if (top_k <= 0 || top_k > 256) top_k = 256;
        const std::string id = std::to_string(now.id);
        text += "O@" + id + " {\"stops\":[";
        for (size_t i = 0; i < stops.size(); ++i) text += (i ? "," : "") + std::to_string(stops[i]);
        char keys[160];
        std::snprintf(keys, sizeof keys, "],\"min_p\":%.6g}\nG@%s %d %.6g %.6g %d %llu %zu", min_p, id.c_str(), now.most, temp, top_p, top_k, static_cast<unsigned long long>(seed), ids.size());
        text += keys;
        for (const int t : ids) text += " " + std::to_string(t);
        text += "\n";
        {
            std::lock_guard<std::mutex> lk(ask_mu);
            Ask* held = seated(slot);
            if (held && held->parked && !held->stopped && held->ids == now.ids) {
                drop(now.spare);
                held->parked = false;
                accept(*held);
                std::string late;
                for (const int t : held->kept) late += (late.empty() ? "" : "\n") + token(*held, t);
                if (!late.empty()) say(late);
                held->kept.clear();
                if (!held->over.empty()) end(*held, std::string(held->over));
                return;
            }
            if (held && held->parked) {
                stop(held);
                asks.erase(held->id);
            } else if (held) {
                drop(now.spare);
                return say(slot < 0 ? "ERR a request is still running" : "ERR BGEN: slot " + std::to_string(slot) + " is still running");
            }
            if (slot >= 0) accept(now);
            asks[now.id] = std::move(now);
        }
        if (!send(text)) {
            std::lock_guard<std::mutex> lk(ask_mu);
            if (!asks.empty()) say("ERR fatal GPU error: the engine has ended");
            asks.clear();
        }
    }

    void take(const std::string& line) {
        if (line == "STOP") {
            std::lock_guard<std::mutex> lk(ask_mu);
            stop(seated(-1));
        } else if (line.rfind("BSTOP ", 0) == 0) {
            std::lock_guard<std::mutex> lk(ask_mu);
            stop(seated(std::max(0, std::atoi(line.c_str() + 6))));
        } else if (line.rfind("BYIELD ", 0) == 0) {
            give_way(std::atoi(line.c_str() + 7));
        } else if (line.rfind("BGEN ", 0) == 0 || line.rfind("BGENI ", 0) == 0) {
            const bool embedded = line[4] == 'I';
            int slot = -1, at = 0;
            if (std::sscanf(line.c_str() + (embedded ? 6 : 5), "%d %n", &slot, &at) < 1 || slot < 0 || slot >= slots || !at) return say("ERR no such slot here");
            generate((embedded ? "GENI " : "GEN ") + line.substr(size_t((embedded ? 6 : 5) + at)), embedded, slot);
        } else if (line.rfind("GENI ", 0) == 0) {
            generate(line, true);
        } else if (line.rfind("GEN ", 0) == 0) {
            generate(line, false);
        } else if (line.rfind("IMG ", 0) == 0) {
            int idx = 0, rows = 0, at = 0;
            if (std::sscanf(line.c_str(), "IMG %d %d %n", &idx, &rows, &at) < 2 || rows <= 0 || !at) return say("ERR expected: IMG <idx> <rows> <path>");
            if (!shows) return say("ERR this engine reads no pictures yet");
            pictures[idx] = {rows, line.substr(size_t(at))};
            say("IMGOK " + std::to_string(idx));
        } else if (shows && (line == "VRAM" || line.rfind("VRAM ", 0) == 0)) {
            const int want = std::atoi(line.c_str() + 4);
            const bool on = want >= kReaderRoomMiB;
            if (want > kMostRoomMiB) return say("ERR Forge makes room for a picture reader, not " + std::to_string(want) + " MiB");
            if (on != lent && !room('V', on)) return say("ERR the engine did not answer about room for the picture reader");
            lent = on;
            say(std::string("VRAM lent=") + (on ? "1" : "0"));
        } else {
            say("ERR no such command here: " + line.substr(0, line.find(' ')));
        }
    }
};

int read_pictures(const std::wstring& reader) {
    static Door eyes;
    const std::wstring where = lending_desk();
    HANDLE desk = INVALID_HANDLE_VALUE;
    do desk = CreateFileW(where.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, 0, nullptr);
    while (desk == INVALID_HANDLE_VALUE && GetLastError() == ERROR_PIPE_BUSY && WaitNamedPipeW(where.c_str(), 35000));
    Lines heard;
    heard.from = desk;
    const auto room = [&](const char* what) {
        std::string answer;
        return put(desk, std::string(what) + "\n") && heard.next(answer) && answer == "OK";
    };
    if (desk == INVALID_HANDLE_VALUE || !room("H 1") || !room("V 1")) {
        eyes.say("ERR the engine made no room for the picture reader");
        return 1;
    }
    if (!eyes.start({reader})) {
        eyes.say("ERR the picture reader did not start");
        return 1;
    }
    std::thread([desk] {
        DWORD waiting = 0;
        while (PeekNamedPipe(desk, nullptr, 0, nullptr, &waiting, nullptr)) Sleep(200);
        TerminateJobObject(eyes.job, 3);
        WaitForSingleObject(eyes.child, 5000);
        ExitProcess(1);
    }).detach();
    const auto answer = [&] {
        std::string line;
        bool ok = true;
        while (ok && line.empty()) ok = eyes.from.next(line);
        room("H 0");
        if (ok) eyes.say(line);
        return ok;
    };
    bool on = answer();
    Lines in;
    in.from = GetStdHandle(STD_INPUT_HANDLE);
    for (std::string line; on && in.next(line) && line != "Q";) {
        if (line.empty()) continue;
        if (!room("H 1")) {
            eyes.say("ERR the engine made no room for this picture");
            continue;
        }
        on = eyes.send(line + "\n") && answer();
    }
    room("H 1");
    eyes.leave();
    if (WaitForSingleObject(eyes.child, 3000) == WAIT_TIMEOUT) {
        TerminateJobObject(eyes.job, 3);
        WaitForSingleObject(eyes.child, 5000);
    }
    room("H 0");
    return on ? 0 : 1;
}

}

int wmain(int argc, wchar_t** argv) {
    if (argc == 1) {
        wchar_t here[1024];
        const DWORD n = GetModuleFileNameW(nullptr, here, 1024);
        const std::wstring self(here, n < 1024 ? n : 0);
        const size_t cut = self.find_last_of(L'\\');
        if (cut != std::wstring::npos && self.find(L"eyes", cut) != std::wstring::npos) return read_pictures(self.substr(0, cut + 1) + L"m5eyes.exe");
    }
    static Door door;
    std::vector<std::wstring> engine;
    bool inside = false;
    for (int i = 1; i < argc; ++i) {
        const std::wstring a = argv[i];
        if (a == L"--forge") inside = true;
        else if (a == L"--forge-end") inside = false;
        else if (inside) engine.push_back(a);
        else if (a == L"--stops" && i + 1 < argc) {
            door.stops.clear();
            std::istringstream words(narrow(argv[++i]));
            for (std::string w; std::getline(words, w, ',');) door.stops.push_back(std::atoi(w.c_str()));
        } else if (a == L"--patch" && i + 1 < argc) door.patch = _wtoi(argv[++i]);
    }
    if (engine.empty()) {
        std::fprintf(stderr, "usage: forge_door --serve [--stops id,id] [--patch id] --forge <forge_engine.exe> <its arguments> [--forge-end]\n");
        return 2;
    }
    for (size_t i = 0; i + 1 < engine.size(); ++i)
        if (engine[i] == L"--slots") door.slots = std::max(1, _wtoi(engine[i + 1].c_str()));
    if (!door.start(engine)) return 1;
    std::thread listener([] { door.listen(); });
    std::thread([] { door.lend_to_readers(); }).detach();
    std::thread([] {
        wchar_t path[1024];
        const DWORD n = GetEnvironmentVariableW(L"STRATA_STOP_FILE", path, 1024);
        while (n && n < 1024 && !door.leaving) {
            if (GetFileAttributesW(path) != INVALID_FILE_ATTRIBUTES) door.leave();
            Sleep(200);
        }
    }).detach();
    std::thread([] {
        Lines in;
        in.from = GetStdHandle(STD_INPUT_HANDLE);
        for (std::string line; !door.leaving && in.next(line);) {
            if (line.empty()) continue;
            if (line == "QUIT") break;
            door.take(line);
        }
        door.leave();
    }).detach();
    while (WaitForSingleObject(door.child, 200) == WAIT_TIMEOUT) {
        door.sweep();
        if (door.leaving) {
            if (WaitForSingleObject(door.child, 15000) == WAIT_TIMEOUT) {
                std::fprintf(stderr, "forge_door: the engine did not end within 15 s of Q; ending it\n");
                TerminateJobObject(door.job, 3);
                WaitForSingleObject(door.child, 5000);
            }
            break;
        }
    }
    listener.join();
    DWORD code = 1;
    GetExitCodeProcess(door.child, &code);
    if (!door.ready) std::fprintf(stderr, "forge_door: the engine ended before it was ready, exit %lu\n", code);
    std::fflush(stderr);
    ExitProcess(door.broken ? 1 : code);
}

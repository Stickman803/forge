#pragma once
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

namespace forge {

inline std::string env_or(const char* name, const char* otherwise) {
    const char* const v = std::getenv(name);
    return v && *v ? v : otherwise;
}

inline std::string model_path(const char* tail) { return env_or("FORGE_MODELS_DIR", "models") + "/" + tail; }

inline std::vector<std::filesystem::path> hip_dirs() {
    std::vector<std::filesystem::path> out;
    const auto add = [&out](const std::string& root, const char* tail) {
        if (root.empty()) return;
        std::error_code failed;
        const auto dir = std::filesystem::absolute(std::filesystem::path(root) / tail, failed);
        if (!failed && std::filesystem::exists(dir, failed)) out.push_back(dir);
    };
    add(env_or("FORGE_HIP_BIN", ""), "");
    add(env_or("FORGE_ROCM", ""), "bin");
    add(env_or("HIP_PATH", ""), "bin");
    return out;
}

}  // namespace forge

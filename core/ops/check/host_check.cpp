#include "host_check.hpp"

int main(int argc, char** argv) {
    const std::string only = argc > 1 ? argv[1] : "";
    const std::pair<const char*, void (*)()> all[] = {{"norms", check::norms}, {"attention", check::attention}, {"recurrence", check::recurrence}, {"experts", check::experts}, {"gemm_i4", check::gemm_i4}, {"steps", check::steps}, {"split", check::split_heads}, {"pair", check::collectives}};
    for (const auto& [name, f] : all)
        if (only.empty() || only == name) {
            const auto t0 = std::chrono::steady_clock::now();
            f();
            printf("     %s took %.1f s\n", name, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        }
    printf("%s\n", check::bad ? "HOST_CHECK FAILED" : "HOST_CHECK OK");
    return check::bad ? 1 : 0;
}

// Compile against the measured Goldcrest header. The fixture contains no token IDs.
// c++ -std=c++17 -O2 -I"$SOURCE/engine/include" check_windows.cpp -o check_windows
// ./check_windows < windows.tsv
#include <strata/core/halo_window.hpp>

#include <cmath>
#include <cstdint>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

using strata::core::HaloWindow;

static void require(bool valid, const std::string& msg) {
    if (!valid) throw std::runtime_error(msg);
}

static void limits() {
    HaloWindow policy;
    float confidence[7] = {};
    int32_t parents[8] = {};
    require(policy.choose(confidence, 8, parents) == 1, "zero reach");
    for (float& x : confidence) x = 1.0f;
    for (int cap = 1; cap <= 8; ++cap) {
        require(policy.choose(confidence, cap, nullptr) == cap, "linear cap");
        require(policy.choose(confidence, cap, parents) == cap, "tree cap");
    }
    require(policy.choose(confidence, 12, parents) == 8, "hard cap");
    parents[1] = 1;
    require(policy.choose(confidence, 8, parents) == 1, "parent must precede the child");
    const auto original = policy;
    policy.observe(0, 0);
    policy.observe(9, 0);
    policy.observe(4, 4);
    policy.observe(3, -1);
    require(policy.earned == original.earned && policy.elapsed == original.elapsed, "invalid observation");
}

int main() try {
    limits();
    std::string line, last;
    HaloWindow policy;
    int position = 0, requests = 0, rows = 0, seen = 0;
    while (std::getline(std::cin, line)) {
        std::istringstream input(line);
        std::string name;
        int offset, start, expected, accepted, cap;
        require(bool(input >> name >> offset >> start >> expected >> accepted >> cap), "missing fields");
        if (last != name) {
            last = name;
            ++requests;
            position = start;
            policy = HaloWindow{};
        }
        require(offset == position && offset >= start && start > 0, "position mismatch");
        require(0 <= accepted && accepted < expected && expected <= cap && cap <= 8, "invalid window");
        float confidence[7] = {};
        int32_t parents[8] = {};
        for (int i = 1; i < cap; ++i) {
            require(bool(input >> parents[i] >> confidence[i - 1]), "incomplete proposal");
            require(parents[i] >= 0 && parents[i] < i, "invalid parent");
            const float p = confidence[i - 1];
            require(std::isfinite(p) && p >= 0 && p <= 1, "invalid probability");
        }
        require((input >> std::ws).eof(), "extra fields");
        const int chosen = policy.choose(confidence, cap, parents);
        require(chosen == expected, name + " changed width at " + std::to_string(offset));
        policy.observe(chosen, accepted);
        position += 1 + accepted;
        ++rows;
        seen |= 1 << (chosen - 1);
    }
    require(requests == 4 && rows == 135 && seen == 255, "incomplete diagnostic replay");
    std::cout << "All 135 tree decisions reproduced on four prompts, covering widths 1 to 8.\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}

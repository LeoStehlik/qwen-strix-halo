// Replays recorded proposal trees. Requires the v2026.12.6 Goldcrest header.
// The decision is independent of the match labels until the width has been chosen.
#include <strata/core/halo_window.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using strata::core::HaloWindow;

struct Tree {
    std::array<double, 8> reach{1.0};
    std::array<int32_t, 8> parent{};
    std::array<int, 8> depth{}, hit{};
    std::array<bool, 8> side{};
};
struct Task {
    std::string name;
    int start;
    std::vector<Tree> trees;
};

static void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}

static std::vector<Task> read_tasks() {
    std::vector<Task> tasks;
    std::string line, name;
    while (std::getline(std::cin, line)) {
        std::istringstream input(line);
        int pos, logged_width, logged_advance;
        require(bool(input >> name >> pos >> logged_width >> logged_advance), "missing location");
        if (tasks.empty() || tasks.back().name != name)
            tasks.push_back({name, pos, {}});
        Task& task = tasks.back();
        require(pos == task.start + int(task.trees.size()), "non-contiguous positions");
        require((logged_width == 0 && logged_advance == 0) ||
                (logged_width >= 1 && logged_width <= 8 && logged_advance >= 1 && logged_advance <= logged_width),
                "bad historical width");
        Tree e;
        bool seen[8]{}, matched[8]{};
        for (int i = 1; i < 8; ++i) {
            require(bool(input >> e.parent[i] >> e.reach[i] >> e.hit[i]), "missing proposal");
            const int parent = e.parent[i];
            require(parent >= 0 && parent < i, "parent order");
            require(e.reach[i] > 0 && e.reach[i] <= 1 && e.reach[i] <= e.reach[parent] + 1e-5, "probability");
            require(!e.hit[i] || (e.hit[i] == 1 && !matched[parent] && (!parent || e.hit[parent])), "match path");
            e.depth[i] = e.depth[parent] + 1;
            e.side[i] = e.side[parent] || seen[parent];
            seen[parent] = true;
            if (e.hit[i]) matched[parent] = true;
        }
        require((input >> std::ws).eof(), "extra proposal fields");
        task.trees.push_back(e);
    }
    const char* names[] = {"prose_4k", "code_4k", "prose_32k", "code_32k", "prose_128k", "code_128k",
                           "chat", "reason", "code", "tools"};
    require(tasks.size() == 10, "missing task");
    for (size_t i = 0; i < tasks.size(); ++i)
        require(tasks[i].name == names[i] && tasks[i].trees.size() == (i < 6 ? 511u : 512u), "incomplete task");
    return tasks;
}

static void replay_release(const Task& t) {
    HaloWindow policy;
    for (int k = 0; k < int(t.trees.size());) {
        const Tree& e = t.trees[k];
        float confidence[7];
        for (int j = 1; j < 8; ++j) confidence[j - 1] = float(e.reach[j]);
        const int chosen = policy.choose(confidence, 8, e.parent.data());
        require(chosen >= 1 && chosen <= 8, "width outside the tree");
        int advance = 1;
        for (int j = 1; j < chosen; ++j) advance += e.hit[j];
        advance = std::min(advance, int(t.trees.size()) - k);
        std::cout << t.name << '\t' << (k + t.start) << '\t' << chosen << '\t' << (advance - 1) << '\n';
        policy.observe(chosen, advance - 1);
        k += advance;
    }
}

// One common scoring table for all rules. Rules can use this or the earlier
// table in HaloWindow::cost() when making their decisions.
constexpr double score_ms[] = {0, 20.95, 24.6, 27.2, 29.9, 31.95, 34.2, 36.4, 38.5};

struct Params {
    double power, drop, alternative, scale, mix, decay;
    bool reorder, new_cost;
};
struct Estimate {
    double ms = 0;
    int steps = 0, rows = 0, changed = 0;
};

static Estimate simulate(const Task& t, const Params& p) {
    auto cost = [&](int width) { return p.new_cost ? score_ms[width] : HaloWindow::cost(width); };
    double earned = 7, spent = 88;
    Estimate s;
    for (int k = 0; k < int(t.trees.size());) {
        const Tree& e = t.trees[k];
        double weight[8] = {1};
        for (int i = 1; i < 8; ++i) {
            const double q = std::pow(e.reach[i], p.power + p.drop * (e.depth[i] - 1));
            weight[i] = std::min(weight[e.parent[i]], q * (e.side[i] ? p.alternative : 1.0));
        }
        const double rate = std::clamp(earned / spent, .048, .157);
        int used = 1, order[8]{};
        double expected[9] = {0, 1};
        double local = 1.0 / cost(1);
        for (int i = 1; i < 8; ++i) {
            int pick = i;
            if (p.reorder) {
                pick = -1;
                for (int v = 1; v < 8; ++v) {
                    if ((used & (1 << v)) || !(used & (1 << e.parent[v]))) continue;
                    if (pick < 0 || weight[v] > weight[pick]) pick = v;
                }
                if (pick < 1) throw std::runtime_error("invalid order");
            }
            used |= 1 << pick;
            order[i] = pick;
            expected[i + 1] = expected[i] + weight[pick];
            local = std::max(local, expected[i + 1] / cost(i + 1));
        }
        const double price = p.scale * ((1.0 - p.mix) * rate + p.mix * local);
        double best = 0;
        int choice = 1;
        for (int w = 2; w <= 8; ++w) {
            const double gain = expected[w] - 1.0 - price * (cost(w) - cost(1));
            if (gain > best) {
                best = gain;
                choice = w;
            }
        }
        int got = 1;
        for (int w = 1; w < choice; ++w) {
            got += e.hit[order[w]];
            s.changed += order[w] >= choice;
        }
        // No subsequent decision depends on an advance past the final budget.
        k += std::min(got, int(t.trees.size()) - k);
        earned = earned * p.decay + got;
        spent = spent * p.decay + cost(choice);
        s.ms += score_ms[choice];
        ++s.steps;
        s.rows += choice;
    }
    return s;
}

int main(int argc, char** argv) try {
    const auto tasks = read_tasks();
    if (argc == 2 && std::string(argv[1]) == "--walk") {
        for (size_t i = 0; i < 6; ++i) replay_release(tasks[i]);
        return 0;
    }
    require(argc == 1, "usage: sweep [--walk] < trees.tsv");
    for (bool reorder : {false, true})
    for (bool new_cost : {false, true})
    for (double power : {.9, 1., 1.15, 1.3, 1.45})
    for (double drop : {0., .05, .1, .15, .2})
    for (double alternative : {.8, 1., 1.2, 1.4})
    for (double scale : {.8, .9, 1., 1.1, 1.2})
    for (double mix : {0., .25, .5, .75, 1.})
    for (double decay : {.82, .94, 1.}) {
        const Params p{power, drop, alternative, scale, mix, decay, reorder, new_cost};
        std::printf("%g %g %g %g %g %g %d %d", power, drop, alternative, scale, mix, decay, int(reorder), int(new_cost));
        for (const auto& task : tasks) {
            const auto v = simulate(task, p);
            std::printf(" %.3f %d %d %d", v.ms, v.steps, v.rows, v.changed);
        }
        std::printf("\n");
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}

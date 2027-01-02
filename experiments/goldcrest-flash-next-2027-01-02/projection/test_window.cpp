// Read the held-out and calibration confidences in order. Streaming the
// decisions through the C++ rule must reproduce the Python width sequence.
#include "strata/core/flash_window.hpp"
#include <cstdio>
#include <limits>
#include <cmath>

int main() {
    using strata::core::flash::Window;
    Window w;
    float p[7] = {1,1,1,1,1,1,1};
    for (int cap = 1; cap <= 12; ++cap)
        if (w.choose(p, cap) != std::min(cap, 8)) return 1;
    p[0] = 0;
    if (w.choose(p, 8) != 1) return 1;
    p[0] = std::numeric_limits<float>::quiet_NaN();
    if (w.choose(p, 8) != 1) return 1;
    p[0] = 0.6f;
    for (int j = 0; j < 80; ++j) w.observe(8, 7);
    if (w.choose(p, 2) != 1) return 1;
    for (int j = 0; j < 80; ++j) w.observe(8, 0);
    if (w.choose(p, 2) != 2) return 1;
    for (int i = 0; i < 48; ++i) {
        Window policy;
        int pos = 0;
        while (pos < 255) {
            int accepted, expected;
            if (std::scanf("%d%d", &accepted, &expected) != 2) return 2;
            for (float& x : p) if (std::scanf("%f", &x) != 1) return 2;
            const int width = policy.choose(p, 8);
            if (expected != width) return 3;
            policy.observe(width, accepted);
            pos += 1 + accepted;
        }
        if (pos != 255) return 4;
    }
    std::puts("C++ and Python chose identical widths on 48 replayed trajectories");
}

// Feed the pinned Goldcrest suffix drafter a prompt, then one committed prefix at a time.
// The comparison code never passes a future token to propose().
#include "strata/spec/suffix_drafter.hpp"
#include <cstdint>
#include <iostream>

int main() {
    int prompt_len = 0, output_len = 0;
    if (!(std::cin >> prompt_len >> output_len) || prompt_len < 1 || output_len < 2 ||
        prompt_len + int64_t(output_len) > 32768) return 2;
    strata::spec::SuffixDrafter drafter(3, 64, 32768 + 4096);
    drafter.configure_from_env();
    auto append = [&] {
        int32_t tok;
        if (!(std::cin >> tok) || tok < 0) return false;
        drafter.append(tok);
        return true;
    };
    for (int i = 0; i < prompt_len; ++i) if (!append()) return 3;
    drafter.set_prompt_len(prompt_len);
    if (!append()) return 4;  // initial one-row decode
    int done = 1;
    while (done < output_len) {
        int32_t offered[15] = {};
        const int n = drafter.propose(15, offered);
        if (n < 0 || n > 15) return 5;
        std::cout << done << ' ' << drafter.last_match() << ' ' << n;
        for (int j = 0; j < n; ++j) std::cout << ' ' << offered[j];
        std::cout << '\n';
        int width, accepted, lookup;
        if (!(std::cin >> width >> accepted >> lookup) || width < 1 || width > 16 ||
            accepted < 0 || accepted >= width || (lookup != 0 && lookup != 1)) return 6;
        if (lookup) drafter.observe(width - 1, accepted);
        for (int i = 0; i <= accepted && done < output_len; ++i, ++done)
            if (!append()) return 7;
    }
    return 0;
}

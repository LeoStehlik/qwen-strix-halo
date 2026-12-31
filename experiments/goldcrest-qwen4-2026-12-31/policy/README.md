# Replaying the 1,186 decisions behind 90.17 tok/s

[Six-prompt study](../README.md) · [Experimental record](../LAB_NOTES.md#what-the-remaining-gap-buys) · [Original release header](https://github.com/LeoStehlik/goldcrest/blob/v2026.12.6/engine/include/strata/core/halo_window.hpp)

One short diagnostic can check individual score vectors. To test **every verification step in the 512-token measurement**, we also saved the proposal tree at positions that an ordinary speculative run skips. The released controller chose the recorded width and advanced the recorded number of positions at all 1,186 steps on the six prompts. The C++ replay and independent Python calculation agree with the [timed trace](../rounds.jsonl).

This is an offline analysis of the December 31 measurements. It requires no model, token IDs, GPU or server. Changing a policy can change subsequent proposals on a real model. The replay holds them fixed.

## Where the 34 seconds went

Each step emits one token plus any accepted draft tokens, subject to the remaining answer budget. We split the [observed inter-token gaps](../timing.jsonl) into consecutive groups of exactly that size. The first interval in each group starts at the preceding output token. All 3,066 intervals occur once. The result includes host delays, drafting, verification, state updates and output handling.

| Rows checked | Calls | Output intervals | Median group, ms | Total, s |
|---:|---:|---:|---:|---:|
| 1 | 155 | 155 | 21.562 | 3.3515 |
| 2 | 221 | 356 | 24.417 | 5.4132 |
| 3 | 268 | 527 | 27.126 | 7.3133 |
| 4 | 178 | 433 | 29.969 | 5.3357 |
| 5 | 188 | 560 | 31.898 | 6.0063 |
| 6 | 21 | 102 | 34.792 | 0.7467 |
| 7 | 95 | 480 | 36.307 | 3.4746 |
| 8 | 60 | 453 | 38.627 | 2.3598 |

Widths two through five accounted for **855 calls and 70.79% of elapsed time**. The first gap in every group lasted at least 20.612 ms. The longest subsequent gap was 1.493 ms. A 5 ms threshold therefore separates these groups exactly in this trace. That threshold need not apply to other workloads.

All 1,880 later gaps together took 26.406 ms. Even subtracting that entire duration from the measured total would yield only 90.24 tok/s. Output spacing inside a group cannot explain the remaining gap to 91 tok/s. The trace alone cannot separate time inside the first gap into individual kernel costs.

| Target tok/s | Maximum decode time, s | Saving required, s | Mean saving per step at unchanged count, ms |
|---:|---:|---:|---:|
| 91 | 33.692308 | 0.308739 | 0.260 |
| 95 | 32.273684 | 1.727362 | 1.456 |
| 105 | 29.200000 | 4.801047 | 4.048 |

## What the simulator found

Each of 30,000 settings selects a verification width based on draft confidence, branch depth, cost and recent acceptance. A common time estimate scores the resulting schedule. Every rule sees identical trees. The two short prompts and four separate requests form the selection set. The four medium and long prompts are held out during that selection.

| Rule selection | All six, estimated s | Four longer, estimated s | Change on four longer | Calls on six | Rows on six |
|---|---:|---:|---:|---:|---:|
| Shipped rule | 33.78845 | 22.99865 | reference | 1,186 | 4,324 |
| Fastest on the six in hindsight | 33.58220 | 22.80560 | −0.84% | 1,163 | 4,421 |
| Selected separately, original node order | 33.90560 | 23.18635 | +0.82% | 1,204 | 4,199 |
| Selected separately, reordered nodes | 33.74955 | 23.03300 | +0.15% | 1,210 | 4,110 |

The hindsight result saves an estimated 0.20625 s in the model. Both separately selected rules took longer on the held-out four. The notebook’s +0.15% is the reordered case. The results support keeping the simpler controller and profiling the cost per verification step, particularly at widths two through five.

For each width from one to eight, the release uses a fixed price of 21.8, 25.6, 28.5, 31.0, 33.1, 35.9, 37.5 and 40.8 ms respectively when choosing how much to verify. The sweep also tries a second table of 20.95, 24.6, 27.2, 29.9, 31.95, 34.2, 36.4 and 38.5 ms. It uses this second table to score all configurations. The [earlier five-rule comparison](../LAB_NOTES.md#how-much-of-a-proposal-should-the-verifier-check) used a third cost estimate. This accounts for the different simulated totals for the same schedule. Only the client record measures the actual 34.001046646 s.

## Check the records

Run these commands from this directory. The first repeats the recorded decisions using Python 3.10 or later. To exercise the actual release implementation, set `SOURCE` to a checkout of [Goldcrest v2026.12.6](https://github.com/LeoStehlik/goldcrest/tree/v2026.12.6). Use a C++17 compiler without fast math.

```bash
set -euo pipefail
python3 -ISB report.py
work=$(mktemp -d)
c++ -std=c++17 -O3 -Wall -Wextra -Werror -pedantic \
    -I"$SOURCE/engine/include" sweep.cpp -o "$work/sweep"
"$work/sweep" --walk < trees.tsv > "$work/walk.tsv"
"$work/sweep" < trees.tsv > "$work/grid.txt"
python3 -ISB report.py --walk "$work/walk.tsv" --grid "$work/grid.txt"
```

The [checker](report.py) compares the walk to the release trace and checks the full grid against the original SHA-256. The reproduced grid on a second CPU host matched all 6,545,406 bytes. Other implementations of floating-point powers or formatting can affect exact reproduction.

## Reading the files

- [trees.tsv](trees.tsv) contains 5,114 positions and 35,798 candidate nodes. Each line starts with the task, absolute position, width in the earlier logged walk and delivered advance in that walk. Two zeros mark a skipped position. Seven triples follow, giving parent index, reach probability and a 0/1 label for whether the whole branch matches the target continuation. The root is row zero. The labels enter scoring only after the choice.
- [The diagnostic records](../measurements/windows/positions.json) identify the separate all-positions run P and the original logged walk B. They have identical prompt and output digests on all ten requests. The six speed tasks have 511 transitions each. Chat, reasoning, code and tools have 512 each. The older B walk visited 1,807 positions. Eight advances needed clipping at the output limit. B used an earlier rule and has a different schedule from the release.
- [sweep.cpp](sweep.cpp) enumerates probability exponent, extra exponent by depth, side-branch multiplier, price scale, local-rate weight, history decay, node reordering and cost-table selection, in that order. Each output row starts with those eight settings. For each of the ten tasks in file order it then reports estimated milliseconds, calls, rows and nodes brought in from outside the original prefix. The release control is `1 0.1 1 1 0 0.94 0 0`.

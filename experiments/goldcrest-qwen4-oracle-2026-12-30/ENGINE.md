# Where Goldcrest spends a verification round

[Benchmark](README.md) · [Scheduling and drafts](ADAPTIVE.md) · [Protocol](METHOD.md)

## Where the milliseconds go

A separate instrumented process rotated widths on the same saved paths. Each layer routes eight experts per position. At sixteen rows the layer made 128 selections but used only 46.7 distinct experts on Python and 58.0 on the tool prompt. There is real overlap. It still took about 31–37 ms to execute the resident routed expert kernels. The profiler's `VRAM hits` label is a duration for that work.

| Prompt | Rows | Mean ms | Distinct experts per layer | Routed expert ms | Hyper-connection ms | Output head ms | All other ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Python | 7 | 42.27 | 29.10 | 18.91 | 6.78 | 2.55 | 14.03 |
| Python | 8 | 51.41 | 31.69 | 20.91 | 8.39 | 4.52 | 17.60 |
| Python | 16 | 70.93 | 46.67 | 30.72 | 14.61 | 4.91 | 20.69 |
| Tools | 7 | 45.03 | 33.63 | 21.50 | 6.78 | 2.56 | 14.19 |
| Tools | 8 | 54.83 | 37.04 | 23.98 | 8.40 | 4.73 | 17.73 |
| Tools | 16 | 77.75 | 57.99 | 36.89 | 14.65 | 5.13 | 21.08 |

The profiler includes extra synchronization. Use it to find the expensive stages. Use the unprofiled fixed-width runs for the actual rates. At sixteen rows the routed experts took 43–47% of traced time and the hyper-connections took another 19–21%. On these two traces **everything except the routed expert kernels already cost 40.2–40.9 ms**. Even eliminating the routed work entirely leaves no room for a drafter in the 40 ms budget needed for 400 tok/s at this width.

At eight columns, [the HIP dispatch](https://github.com/LeoStehlik/goldcrest/blob/5e4005bb91e3364f56bad1de4648ff3a251799d9/engine/src/kernels/cuda/native_mmvq.cu#L5071-L5077) can switch from [DPP to WMMA](https://github.com/LeoStehlik/goldcrest/blob/5e4005bb91e3364f56bad1de4648ff3a251799d9/engine/src/kernels/cuda/rdna_mmvq.cu#L521-L555). Head time in the Python trace rose from 2.55 to 4.52 ms. The total rose by more, so this switch alone cannot explain the difference.

We disabled `STRATA_RDNA_Q80_WMMA` in a private control. At eight rows one Python pair went from 159.7 to 175.0 tok/s, but target disagreements rose from 10 to 17. An earlier pair recorded 120.3 and 145.7 with individual rounds of 613 and 548 ms. Both remain in the data. At sixteen rows the control fell from 227.3 to 222.9 and increased disagreements from 14 to 17. We left the release settings alone.

## Does context or run length change the answer?

- The primary four-way sixteen-row arm used a 32,768-token allocation and retained file pages. Repeating those short prompts with the normal 262,144-token allocation and release page eviction produced **222.0** versus **222.3 tok/s**, both with 65 differing target choices. A larger allocation alone says nothing about a longer prompt.
- A separate 32,768-token input quoted public C++ source before the Python ticket. The engine read 32,767 tokens in prefill and used the last for its first decode step. For 256 further tokens, undrafted Qwen4 ran at 45.1, ordinary MTP at 68.7, perfect seven-row replay at 158.7 and perfect sixteen-row replay at 217.1 tok/s. That last trial disagreed at 12 of 257 positions. Prefill alone took 9.01–13.28 s across the four fresh workers. One trial per arm cannot explain that spread.
- At 6,144 post-first tokens on the Python prompt, matching the same text gave 73.6 tok/s with current MTP, 121.0 with 10% simulated mistakes at seven rows and 221.8 with perfect proposals at sixteen. The undrafted run reproduced the earlier 513- and 2,049-token prefixes. It stayed in reasoning. We have no evidence from that prompt about how long a working patch would take.

### Doubling a wide window

The 64-row build ran a separate trace on two prompts. These are service times in ms for one batch. The last column collects every other profiled stage.

| Request | Rows | Total | Routed experts | Hyper-connections | Output head | Remainder |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Python | 32 | 115.98 | 45.87 | 28.53 | 9.54 | 32.05 |
| Python | 64 | 200.54 | 69.01 | 55.26 | 19.20 | 57.08 |
| Tools | 32 | 121.85 | 52.44 | 27.81 | 9.68 | 31.93 |
| Tools | 64 | 202.20 | 73.47 | 53.36 | 19.44 | 55.94 |

Going from 32 to 64 rows on the Python prompt added 23.14 ms of routed computation, 26.74 ms of hyper-connections and 9.66 ms in the output head. The last two together grew by more than the experts. At 400 tok/s, 64 perfect rows would need to finish within 160 ms including the draft. The unprofiled average was 206.39 ms before paying for the draft, a gap of 46.39 ms. Even if every guess were right, the next engineering problem would be getting rid of substantial verification work.

The engine's per-layer counters for distinct experts [stop at sixteen rows](https://github.com/LeoStehlik/goldcrest/blob/5e4005bb91e3364f56bad1de4648ff3a251799d9/engine/src/core/verify.cpp#L5630-L5647). Those fields stay empty for 32 and 64 in [summary.json](summary.json). The time counters still work.

### Were the differences just the drafter making mistakes?

We repeated the 513-position Python test with the worker's own pre-substitution top choices recorded. At fixed seven the clean and 10% error cases had exactly the same sequence of target choices. At fixed sixteen the same held. Changing the width changed the choices.

| Verification | First differing output, 1-based | Differences versus one row | Sequence digest starts with |
| --- | ---: | ---: | --- |
| One row | None | 0 | `6725b5add9f` |
| Seven, both patterns | 146 | 9 | `3a209b68949` |
| Eight, perfect | 8 | 10 | `20dae095ec7` |
| Sixteen, both patterns | 8 | 14 | `c1c84e182c1` |
| Usual MTP, same input history | 146 | 9 | `a2ec9f28de6` |

Seven and ordinary MTP had the same count and the same first differing position. Their digests still differed. Comparing totals alone can conceal different choices. We counted only predictions at positions that reached the output. The verifier discarded the remainder of each rejected block. See `code-check*` in [the round data](rounds.jsonl). This check cannot tell us which choice made for a better answer.

### Why the table stops at 64

The [build system](https://github.com/LeoStehlik/goldcrest/blob/5e4005bb91e3364f56bad1de4648ff3a251799d9/engine/CMakeLists.txt#L150-L155) accepts 128 as a general capacity setting. We compiled it. The ten standard HIP checks passed. Its one-row Python control reproduced all 513 reference IDs. A 64-row control completed at 232.8 tok/s, with one 781 ms round among seven 193–220 ms rounds. Then the first 128-row attempt failed in HIP routing before it produced a timed round. The [resident expert router](https://github.com/LeoStehlik/goldcrest/blob/5e4005bb91e3364f56bad1de4648ff3a251799d9/engine/src/kernels/cuda/verify_kernels.cu#L3396-L3403) specifies an upper limit of 64 rows. We stopped there. The benchmark now refuses widths beyond sixteen for the release or 64 for the lab. No 128-row throughput figure exists. The failed phase remains in [the process log](phases.json) under `maximum`.

Capacity and runtime width are separate. On the 64-capacity executable a sixteen-row Python control returned 179.5 tok/s, including one 681 ms round. A second cold run recorded 225.4. The matching release control (`code-default16`) recorded 227.3. We retain all three instead of removing the slow window. [Individual trials](trials.csv) include the worker capacity and the actual widths.

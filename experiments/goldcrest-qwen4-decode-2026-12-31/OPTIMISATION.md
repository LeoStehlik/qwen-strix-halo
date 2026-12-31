# Faster target execution on gfx1151

We compared [decode.patch](decode.patch) with the released worker. The [plan](paired-plan.txt) and [run order](paired-order.txt) were fixed before this comparison. The table uses an independent control next to each trial. The controls differ slightly from the earlier six-mode screen. We retain all samples.

| Mode | Released tok/s | Patched tok/s | Change | Faster pairs | Same IDs | Same schedule and IDs | Gain on matching pairs |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | 44.90 | 45.49 | +1.30% | 18/18 | 18/18 | 18/18 | +1.30% |
| MTP | 62.05 | 63.24 | +1.91% | 17/18 | 18/18 | 18/18 | +1.91% |
| DFlash-2 | 67.21 | 68.97 | +2.62% | 16/18 | 18/18 | 14/18 | +2.91% |

Rates pool all token intervals. The final column narrows the comparison to pairs with the same output IDs and the same sequence of widths, accepted counts and text-lookup flags. A lookup can change its decision when the observed price of verification changes. The scheduler [uses observed costs](https://github.com/LeoStehlik/goldcrest/blob/5e4005bb91e3364f56bad1de4648ff3a251799d9/engine/src/spec/draft_policy.cpp#L596-L617). A changed schedule prevents attributing the entire timing difference to kernel speed alone.

### Did reversing the order change the result?

In the outer blocks we ran the release first for ordinary and DFlash-2 and the candidate first for MTP. The middle block reversed those choices. Each entry covers the six timed, uncached requests. Seconds are the sum of decode intervals only.

| Mode | First block | Reversed block | Third block | Total saved over 18 requests |
|---|---:|---:|---:|---:|
| Ordinary | +1.37% | +1.10% | +1.44% | 0.655 s |
| MTP | +1.17% | +2.24% | +2.34% | 0.692 s |
| DFlash-2 | +3.22% | +2.76% | +1.89% | 0.868 s |

See the [case-by-case deltas](candidate.json). The three blocks test repeatability on one machine with these six prompts. Repeating the same inputs does not create 18 independent tasks.

## What changed in the target

We made [one patch](decode.patch) against Goldcrest v2026.12.5. We kept the weights, draft models, precision settings and verification policy unchanged. The new path runs only when enabled in a separate build. The [build procedure](REPLAY.md) uses the released worker as the control.

**Give the expert gate and up projections a bigger workgroup.** The Q8_0 expert takes 2,048 inputs and produces 512 hidden values. A 512-thread block divides the gate and up work among twice as many waves. The existing switch for larger blocks also touched the down projection, where changing the reduction can change the answer. We separated the two decisions. The new gate uses the existing arithmetic and the down projection keeps its old reduction.

**Assign adjacent hyper-connection columns to adjacent lanes.** The old handoff had the GPU mix the same four residual streams in a scattered order. We pass one dot product per stream and column through local data share. The next wave consumes a contiguous stripe of 32 columns of one token, reusing the previous block output across all four streams. We keep the original sequence of operations per output.

**Shorten the life of temporary values.** At widths seven and eight, keeping several slices of weights, activations and residuals live at once forced the compiler to spill registers into private memory. A new down projection consumes each slice across four output rows before loading the next. The order of each dot product is unchanged.

| Target hyper-connection down projection | Vector registers | Reported vector spills | Private bytes per work-item |
|---|---:|---:|---:|
| Width 7, released | 256 | 120 | 196 |
| Width 7, new | 119 | 0 | 0 |
| Width 8, released | 256 | 222 | 448 |
| Width 8, new | 127 | 0 | 0 |

These are compiler metadata for the chosen specialisations in the [release](metadata/release.json) and [candidate](metadata/decode.json), not memory traffic counters. Other specialisations are still available. Width six also spills. The [tile measurements](tiles.json) gave us little reason to use the new down path at that width.

## What we measured in isolation

The [operator timing log](mark.txt) compares the candidate with its switch off and on, in that order and then in reverse. Each cell below uses the midpoint of the two session medians. Each session contains seven HIP event measurements per shape. The expert fixture rotates through eight banks. Its phase-one timer stops after the gate, up, activation and Q8_1 pack. It excludes the subsequent down projection. The table shows disjoint routing, where each input uses eight distinct experts. The [full record](mark.json) also includes shared routing and a mixture of both.

| Rows | Hyper-connection off, µs | On, µs | Gate/up off, µs | On, µs |
|---:|---:|---:|---:|---:|
| 1 | 35.84 | 33.43 | 86.43 | 81.29 |
| 2 | 35.78 | 34.27 | 169.58 | 156.74 |
| 3 | 41.76 | 36.12 | 243.57 | 224.35 |
| 7 | 69.52 | 59.22 | 567.75 | 532.96 |
| 8 | 86.70 | 77.73 | 647.17 | 607.55 |

The least favourable expert result was eight rows with every row choosing the same experts. Time increased from 116.67 to 117.47 µs. A routed model rarely presents the same combination of widths and expert reuse twice across different questions. Multiplying the biggest microbenchmark gain by the layer count would overstate what users get.

## How we caught a one-bit difference

Moving a multiply out of shared memory let the compiler contract it with the following addition. The first changed FP32 word went from `bde32fb0` to `bde32fb1`. There were **12,645 differing words** even in the one-row check. The [failed run](tiles.txt) is labelled `tile03`. We added a register barrier that forces the product to round before it participates in the sum. The successive `tile04` variant passed. The probes check both floating-point data and packed activations. Matching only the winning token misses precisely this sort of error.

One other prototype changed the shared expert. Its first mismatch in the score dump was already at row index four. We discarded it. Larger gains from switches that change the arithmetic do not count as speed results for this patch.

## Whole-worker comparison

We ran a separate full-vocabulary comparison on two short prompts plus warm-up for each mode. We compared the sequence of verification shapes first, then SHA-256 digests of the raw FP32 rows, including scores for proposals the verifier might later discard.

| Release against candidate in the same mode | Rows checked | Vocabulary scores | Different rows |
|---|---:|---:|---:|
| Ordinary | 311 | 77,227,520 | 0 |
| MTP | 382 | 94,858,240 | 0 |
| DFlash-2 | 421 | 104,542,720 | 0 |

The [row records](numeric-logits.json) cover 1,114 rows of 248,320 logits. These are intermediate scores, not generated tokens. Cross-mode comparisons are a different question. See [quality and first divergent tokens](QUALITY.md).

## Does the target itself run faster at the same width?

We repeated the [16 fixed inputs](width-inputs.json) at the same three widths in reverse orders. Each comparison starts at the first target hyper-connection and ends at the target output projection. Both rows in each pair must receive identical input IDs, check the requested number of rows and accept the same complete token prefix. These are new measurements of matched Goldcrest workers, separate from the Gufo comparison. Time values are medians, in milliseconds.

| Width | Matched pairs | Release | Patch | Median paired saving | Patch faster | Saving in first order | Saving in reverse |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 32/32 | 22.311 | 22.034 | 0.300 | 32 | 0.301 | 0.285 |
| 3 | 32/32 | 29.161 | 28.537 | 0.656 | 32 | 0.701 | 0.632 |
| 7 | 20/32 | 41.222 | 39.093 | 2.138 | 20 | 2.148 | 2.123 |

[All windows](repeat-widths.json) and the [per-operation breakdown](repeated.json) retain the excluded comparisons. The median of differences can differ from the difference of medians.

## Longer answers on a separate set of prompts

We gave each worker the same four inputs for chat, reasoning, code and tools, once in each mode. We allowed up to 513 tokens. These questions were held out of the kernel screens. They provide a transfer check, with no claim about the accuracy of the responses. Different output lengths can make a paired throughput change hard to interpret.

| Mode | Released tok/s | Patched tok/s | Change | Faster pairs | Same IDs | Same schedule and IDs | Gain on matching pairs |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | 46.55 | 47.17 | +1.32% | 4/4 | 4/4 | 4/4 | +1.32% |
| MTP | 74.66 | 76.19 | +2.05% | 4/4 | 4/4 | 4/4 | +2.05% |
| DFlash-2 | 79.39 | 81.07 | +2.11% | 4/4 | 4/4 | 1/4 | +1.99% |

[Individual results and output lengths](fresh.json)

### The longer code prompt changed the schedule

On the 175,533-token code prompt in both of the first two blocks, a text lookup reached the nineteenth round with the same proposed token IDs. The control checked six rows and the candidate checked seven. Both rejected every proposed token in that round. Each version finished in 36 rounds. In the third block the first change came earlier and the candidate needed 37 rounds. A single lookup also changed width in the short code case in that block. All four replies still matched the corresponding release outputs token for token.

## A second pass over the target kernels

We tested ten thread layouts for each half of a routed expert. Each test starts from identical packed inputs. We tested distinct experts, partial reuse and complete reuse separately, using widths one through eight. At width one there is only one possible reuse pattern. The control for these operators already includes the 512-thread gate change from the first patch.

An early harness selected the gate-only phase and tried to inspect the down result. The check for a written output failed. We discarded those invocations, switched to the full operator for validation and captured each phase separately for timing. The corrected harness checks graph size, compares every output in each bank and checks the end of the output buffer. The whole-worker runs use the normal engine and never enter these harness modes.

**Down projection.** A 64-thread block with two rows per group of 16 lanes loads the weights straight into registers. It reads the packed activations in place. The former path staged them in shared memory and synchronised the block. The new path preserves the four dot products per lane and reduction order. It finished sooner in both orders of all 22 shapes. Repeating the idea on the gate and up projections lost time in the typical case. We kept the earlier gate.

**Small BF16 projections.** We compiled a separate version for each row count. The first reduction leaves eight valid partial sums. The last wave reads those eight and supplies zeros for the other lanes. This saves one synchronisation point. The router keeps four output rows per block and a separate auxiliary result. The other shapes get more blocks with one output row each. The check covers 1,550,016 output words per full pass over padded and contiguous strides.

| Operation and shape | Width one | Width two | Width three | Width seven |
|---|---:|---:|---:|---:|
| Q8_0 down, distinct experts | 38.15 → 30.72 | 92.26 → 79.12 | 124.32 → 111.99 | 240.09 → 223.97 |
| BF16, 256 outputs plus one | 5.15 → 3.83 | 5.62 → 3.99 | 6.15 → 4.17 | 9.02 → 5.00 |
| BF16, 128 outputs | 3.47 → 2.78 | 4.37 → 2.94 | 4.95 → 3.06 | 7.54 → 3.88 |
| BF16, 512 outputs | 20.88 → 13.72 | 32.55 → 13.28 | 36.67 → 14.23 | 46.99 → 18.78 |

Times are microseconds per operation. The [operator data](inner.json) uses the median of the two order-specific medians. Option 0 is the control. We chose option 5 for down, option 4 for the router and option 1 for the other BF16 shapes. The [raw down](down-events.txt), [gate](gate-events.txt) and [BF16 measurements](rows-events.txt) include every layout. Width one in the BF16 table is a control for the multi-row operator. The worker keeps its existing dedicated single-row BF16 path. The table gives no evidence that the worker calls every shape on every layer.

## What the two extra kernels change for a full reply

We kept the three changes in [decode.patch](decode.patch) and added [next-stage.patch](next-stage.patch). This version checks that each matrix has the expected layout before choosing the specialised kernel. An [independent trace](refined-symbols.json) confirms dispatch of the 64-thread expert down projection and both BF16 layouts, including widths two and three. In [each of the two three-row windows](refined-trace.json.gz), the GPU ran 40 register down projections and 60 specialised BF16 projections. One BF16 operation still used the general kernel.

We compared all [1,114 verification rows](refined-logits.json) with the original release again. All 276,628,480 FP32 scores matched. We then timed the complete five-change candidate against the release. The [plan](refined-plan.txt) and [order](refined-order.txt) specify the six original prompts, twelve separate worker launches, two orders per mode and the same settings on both sides. These timings do not isolate the effect of either new kernel.

Across all twelve worker lifetimes, free and reclaimable memory reported by the host stayed above 64.13 GiB in 954 samples. GPU edge temperature peaked at 83°C. System swap in use ranged from 0.84 to 1.50 GiB. These [system readings](sensors.jsonl.gz) cover both arms, including startup. They cannot establish how much RAM either patch saved or whether any worker paged during a particular reply.

| Mode | Released tok/s | Patched tok/s | Change | Faster pairs | Same IDs | Same schedule and IDs | Gain on matching pairs |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | 44.75 | 46.21 | +3.27% | 12/12 | 12/12 | 12/12 | +3.27% |
| MTP | 62.16 | 64.94 | +4.49% | 12/12 | 12/12 | 11/12 | +4.46% |
| DFlash-2 | 67.22 | 70.49 | +4.87% | 12/12 | 12/12 | 10/12 | +5.08% |

| Mode | First order | Reverse order | Time saved across both sets of six answers |
|---|---:|---:|---:|
| Ordinary | +2.82% | +3.72% | 1.078 s |
| MTP | +4.59% | +4.38% | 1.053 s |
| DFlash-2 | +4.98% | +4.76% | 1.053 s |

[All 36 same-mode comparisons](refined.json) include the three pairs where the verification schedule changed. These timings measure generation after the first token. The timings do not include the time to load the model or read the prompt.

### How large is the difference when you wait for an answer?

We pooled elapsed time separately for prose and code. Each group contains three prompt lengths in both orders. The last three columns use all six answers and show mean seconds per set. Every row covers 762 token intervals per set. All times start after the first token.

| Mode | Prose tok/s, release → candidate | Code tok/s, release → candidate | Release (s) | Candidate (s) | Gufo (s) |
|---|---:|---:|---:|---:|---:|
| Ordinary | 44.72 → 46.40 | 44.78 → 46.02 | 17.029 | 16.490 | 14.931 |
| MTP | 53.78 → 56.24 | 73.63 → 76.83 | 12.259 | 11.733 | 9.193 |
| DFlash-2 | 53.53 → 55.76 | 90.31 → 95.82 | 11.336 | 10.809 | 9.039 |

For DFlash-2 the mean saving across the six answers was **87.8 ms per answer**. The candidate would need to save another **295.0 ms per answer** to match Gufo here. We used the original three repeats of Gufo as a reference. Only the release and the candidate were paired in this experiment. [Per-group arithmetic](sensitivity.json) uses the measured seconds before rounding.

Changing from prose to code has a much larger effect on speculative decoding than any of these patches. An actual session with different prompts, long reasoning or tool calls can put a different value on each of those milliseconds.

### Which widths saved time in actual replies?

The target-only comparison above held the input and acceptance fixed. This time we followed the worker through complete replies with its own choice of widths. We kept only reply pairs with the same output IDs and the same recorded proposals and decisions throughout. This check compares the **five changes** to the release.

We read the [round start](https://github.com/LeoStehlik/goldcrest/blob/5e4005bb91e3364f56bad1de4648ff3a251799d9/engine/src/program/generate.cpp#L33488-L33491) and [round log](https://github.com/LeoStehlik/goldcrest/blob/5e4005bb91e3364f56bad1de4648ff3a251799d9/engine/src/program/generate.cpp#L34141-L34151) in the serving loop. The interval includes work beyond the target kernel, such as preparing the next drafts. The table excludes the initial window. Median savings are paired differences. Total savings include every round of the matching pairs, even slow rounds.

| Mode | Matching replies | Rows in one round | Rounds | Median saving per round (ms) | Total saved (ms) |
|---|---:|---:|---:|---:|---:|
| Ordinary | 12/12 | 1 | 1524 | +0.692 | +1078.0 |
| MTP | 11/12 | 1 | 147 | +0.732 | +112.5 |
| MTP | 11/12 | 2 | 121 | +1.305 | +215.0 |
| MTP | 11/12 | 3 | 425 | +1.441 | +621.5 |
| MTP | 11/12 | 5 | 10 | +1.931 | +21.5 |
| DFlash-2 | 10/12 | 1 | 120 | +0.810 | +61.1 |
| DFlash-2 | 10/12 | 2 | 216 | +1.282 | +343.6 |
| DFlash-2 | 10/12 | 3 | 118 | +1.434 | +175.6 |
| DFlash-2 | 10/12 | 4 | 56 | +1.700 | +96.0 |
| DFlash-2 | 10/12 | 5 | 28 | +1.849 | +52.7 |
| DFlash-2 | 10/12 | 6 | 30 | +1.921 | +60.9 |
| DFlash-2 | 10/12 | 7 | 12 | +3.211 | +39.2 |
| DFlash-2 | 10/12 | 8 | 30 | +3.699 | +127.3 |

In DFlash-2 we saved **519.2 ms** across 334 rounds at widths two and three, and **166.5 ms** across 42 rounds at widths seven and eight. The sum across all widths is 956.5 ms. The same replies saved 956.8 ms from first token to last on the client clock. A difference between those totals can include streaming and work between round timers.

The [reducer](rounds.py) checks the position, width, acceptance, suffix choice, recorded draft and lookup IDs, and committed IDs via the path digest in [the recorded streams](local.jsonl). The worker logs up to seven draft and sixteen lookup IDs per round. This establishes agreement on what was recorded. No assumption about hidden state is required. [Both versions of the patch](rounds.json) include the per-width totals, pair names and the difference between the two clocks. Rounds in a reply are dependent observations.


## Did concurrent work help Goldcrest?

Gufo [tests two ways to schedule expert work at startup](https://github.com/gufo-org/gufo/blob/b4ffa663343bc76d565d554a91a4985e8fe005e7/src/families/qwen/qwen4exp_engine/rocm/executor.cpp#L1350-L1412). The worker tries a single input row across the layers with and without concurrent execution. It discards the first round and keeps the best of the remaining three for each layout. The [Goldcrest defaults](https://github.com/LeoStehlik/goldcrest/blob/5e4005bb91e3364f56bad1de4648ff3a251799d9/engine/src/core/arch_defaults.cpp#L127-L136) remove the separate shared-expert stream for the Halo Qwen4 profile.

We tested two changes independently on the two shortest prompts, 3,669 tokens of prose and 5,079 tokens of code. All rows use an 8,192-token context and 128 generated tokens per answer. We used the same ready flag on both sides. The worker [can set it before every graph launch](https://github.com/LeoStehlik/goldcrest/blob/5e4005bb91e3364f56bad1de4648ff3a251799d9/engine/src/core/verify.cpp#L573-L588) with `STRATA_VERIFY_EARLY_PLE_FLAG=1`. That differs from the longer trials. Only compare left to right within a row.

* **Shared expert.** Use a second stream for the shared expert in the five-change worker. We reversed launch order in a second pair for each mode.
* **Read ahead.** Ask another stream to fetch the next output projection and hyper-connection weights early. We ran one pair per mode on the [exploratory build](replay/patches/ahead.patch), using that binary for both sides.

| Trial | Mode | Off tok/s | On tok/s | Change | Same IDs | Same schedule and IDs | Gain with same schedule |
|---|---|---:|---:|---:|---:|---:|---:|
| Shared expert | Ordinary | 47.34 | 49.08 | +3.67% | 4/4 | 4/4 | +3.67% |
| Shared expert | MTP | 67.15 | 68.67 | +2.26% | 4/4 | 4/4 | +2.26% |
| Shared expert | DFlash-2 | 75.02 | 76.62 | +2.13% | 4/4 | 4/4 | +2.13% |
| Read ahead | Ordinary | 46.85 | 47.07 | +0.46% | 2/2 | 2/2 | +0.46% |
| Read ahead | DFlash-2 | 73.32 | 73.65 | +0.45% | 2/2 | 2/2 | +0.45% |

In separate traces we timed the first three-row target window for each fixed input. With the shared-expert stream enabled, two or more target kernels ran together for 2.744 ms on average across 3 windows. With the read-ahead stream enabled, two or more target kernels ran together for 2.944 ms on average across 3 windows. The trace recorded 105 calls to the prefetch kernel. Overlap alone cannot tell us whether the reply finished earlier.

Two earlier exploratory configurations stalled on the 14-token warm-up. We cancelled them after 43.15 and 41.38 seconds with zero output. The [launch log](launch.json) identifies them as `ar-x-setside2-small-fast` and `ar-k-usenext-setboth-small`. Neither is a throughput result. We used the earlier ready signal as a precaution for the short pairs here. The stalls alone cannot identify the cause.

We would take the shared-expert stream into the next test on long replies. All 12 short pairs finished sooner and kept the same token IDs, widths, accepted counts and text-lookup choices. We would leave read-ahead out. Both read-ahead gains were under half a percent on one pair per mode, far too little evidence to justify another queue and its synchronisation. Neither trial changes the five-change measurements.

We checked the shared-expert variant against the original release on the short probes plus warm-up, in a separate set of diagnostic launches. We compared the raw score files byte for byte and verified the row digests. All 311 ordinary, 382 MTP and 421 DFlash-2 rows matched. That is [276,628,480 FP32 values](queue-logits.json) on the same fixtures used for the earlier score checks. Repeating these fixtures does not add independent questions. We made no such claim for the read-ahead variant.

[Short trial design](queue-plan.txt) · [Paired records, exclusions and independent traces](queues.json) · [Recalculate the trial](queues.py)

## How much do the outliers matter?

The primary comparison retains every timed answer. For the check below, we dropped a pair if either worker logged that the graphics driver paused during that request. A notice covers the whole request and can include input processing. The driver reports an upper bound. We never subtract its estimate from decode time.

The next column also requires identical IDs, widths, acceptance and lookup decisions. The last column removes one of the six prompts at a time, including all its repeats, from the **original** comparison. It gives the range over those six recalculations. This checks whether one favourable prompt drives the result.

| Build and mode | All pairs | No notice | No notice and same schedule | Omit one prompt |
|---|---:|---:|---:|---:|
| Three changes, Ordinary | +1.30% (18) | +1.30% (15) | +1.30% (15) | +1.28% to +1.33% |
| Three changes, MTP | +1.91% (18) | +1.79% (12) | +1.79% (12) | +1.73% to +2.01% |
| Three changes, DFlash-2 | +2.62% (18) | +2.45% (13) | +2.60% (10) | +2.23% to +2.86% |
| Five changes, Ordinary | +3.27% (12) | +2.97% (10) | +2.97% (10) | +2.91% to +3.53% |
| Five changes, MTP | +4.49% (12) | +4.20% (9) | +4.14% (8) | +4.25% to +4.62% |
| Five changes, DFlash-2 | +4.87% (12) | +4.47% (8) | +4.71% (6) | +4.29% to +5.18% |

Counts in parentheses are reply pairs. These subsets are diagnostics. They can change the mix of code, prose and prompt lengths. They do not give a confidence interval. [Recalculation](sensitivity.py) · [Results by prompt, genre and mode](sensitivity.json) · [Driver notices](pauses.json)

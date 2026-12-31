# Why does Goldcrest take longer between tokens?

With DFlash-2 we waited almost exactly as many times for the two engines to send us more text. The cost of the wait differed by 6.62 ms. We measured the same problem with the drafter switched off, then compared the cost of checking the same tokens.

## Six prompts, 128 generated tokens each

We ran Qwen4-35B-A3B Q8_0 with BF16 PLE on one AMD Ryzen AI Max+ 395. The prompts come from the [pinned benchmark](https://github.com/JohannesBertens/strix-benchmarks/tree/2b048ecd0f2e9a0936e390e605890e3b55034d17). Each includes a closed thinking block. These are short, direct completions, including code. A 128-token sample of code can end halfway through a statement.

Each cell below is the median of three launches in tokens per second. We time the 127 intervals between the first and last generated tokens. All six requested completions reached the 128-token cap in every baseline run.

| Input | Tokens | Goldcrest ordinary | MTP | DFlash-2 | Gufo ordinary | MTP | DFlash-2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Prose | 3,669 | 45.9 | 54.7 | 53.9 | 51.6 | 64.9 | 68.9 |
| Code | 5,079 | 45.8 | 77.0 | 104.9 | 51.5 | 123.1 | 122.6 |
| Prose | 31,269 | 45.3 | 54.0 | 52.6 | 51.3 | 63.1 | 62.9 |
| Code | 43,441 | 45.0 | 72.9 | 84.4 | 51.2 | 119.2 | 123.6 |
| Prose | 126,126 | 44.1 | 53.3 | 54.5 | 50.5 | 69.1 | 66.4 |
| Code | 175,533 | 43.5 | 72.1 | 87.8 | 50.1 | 98.8 | 105.5 |

The biggest local improvement from switching Goldcrest to DFlash-2 came on the 5,079-token code prompt. On two of the prose prompts, MTP won. Across prose, DFlash-2 averaged 53.64 tok/s against MTP's 52.46. Across code the rates were 91.40 and 73.91. These pooled figures include slow samples.

Goldcrest v2026.12.5 used the native worker protocol and INT8 KV. Gufo v0.43.0 used its local HTTP stream and FP16 KV. We pinned the same source prompt IDs and target weights. Draft formats, policies, KV arithmetic, batching, delivery and some answers differ. This is a comparison of the two systems on this machine. A controlled test further down narrows the comparison to their target paths.

[Raw local measurements](local.jsonl) cover the baseline and separately labelled diagnostics. The [series](series.json) file picks out the baseline. The [summary](summary.json) also contains the separate [published panel](published.jsonl). Gufo's published medians were 51.93, 87.78 and 91.89. The corresponding Gufo medians on this machine were 51.28, 83.97 and 87.21. We use only local runs for gaps.

## How long did we wait?

Mean per set of six responses across three launches. A wait is a gap above five milliseconds in the token stream. Two and ten milliseconds give the same counts. Dividing the entire decode interval by that count assigns short intervals to the same budget.

| Mode | Goldcrest seconds | Gufo seconds | Extra seconds | Goldcrest waits | Gufo waits | Goldcrest ms/wait | Gufo ms/wait |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | 16.967 | 14.931 | 2.035 | 762 | 762 | 22.27 | 19.60 |
| MTP | 12.418 | 9.193 | 3.224 | 376 | 320 | 33.03 | 28.73 |
| DFlash-2 | 11.271 | 9.039 | 2.232 | 341 | 342 | 33.05 | 26.43 |

**2.035 / 2.232 = 91.2%.** The undrafted gap was almost as large as the DFlash-2 gap. It would be a mistake to attribute 91.2% of speculative runtime to a particular kernel. Both the number of target evaluations and their widths change when drafting is enabled.

Splitting the elapsed difference symmetrically gives a useful check. Multiply the difference in wait counts by the average cost per wait, then multiply the difference in costs by the average count. The two products add to the observed difference. In DFlash-2, the count saved Goldcrest 0.030 s and the cost per wait added 2.262 s. For MTP, the count added 1.729 s and cost added 1.495 s.

Across the three repeats DFlash-2 processed 342 two-row windows and 204 three-row windows. Widths seven and eight together accounted for 96 of the 1,023 windows. In MTP, widths two and three accounted for 879 of 1,128 windows. A fast wide kernel alone can only reach a small fraction of those calls.

### Why 121 extra rows when we proposed 125 extra tokens?

The engines account for the first prediction differently. Goldcrest counts the 127 transitions after the seed. Gufo's round accounting covers 128. Per six answers, Goldcrest accepted 421 of 708 proposals and ran 341 target windows, giving **1,049 rows**. Gufo accepted 423 of 583 and accounted for 345 target windows, giving **928 rows**. The four-window difference offsets four of the extra proposals. Stream wait counts and internal window counts have different boundaries.

## Timings inside the two engines

We captured GPU dispatch and host HIP events on an additional run. These figures are milliseconds for all six decodes. Tracing affects throughput. Use the tables above for end-to-end speed.

| Exclusive elapsed time | Goldcrest MTP | Gufo MTP | Goldcrest DFlash-2 | Gufo DFlash-2 |
|---|---:|---:|---:|---:|
| Target body | 8,919.7 | 7,232.9 | 8,845.3 | 7,209.6 |
| Target vocabulary projection | 864.4 | 747.7 | 816.9 | 799.2 |
| Draft work incl. its vocabulary | 1,447.2 | 712.3 | 719.7 | 545.0 |
| Transfers alone | 9.3 | 62.0 | 8.2 | 33.7 |
| Concurrent categories | 391.7 | 31.4 | 323.9 | 42.8 |
| Host synchronising without recorded compute or copy | 1,000.2 | 404.2 | 921.5 | 368.2 |
| Remaining interval | 115.8 | 144.8 | 91.9 | 162.0 |
| **Total** | **12,748.2** | **9,335.3** | **11,727.4** | **9,160.5** |

Target body includes embeddings, target verification, sampler and state management outside the final vocabulary matrix multiply. Draft vocabulary time is already in the draft category. In DFlash-2 that component alone covered 374.9 ms on Goldcrest and 123.5 ms on Gufo. Eliminating the whole difference there would still leave most of the gap. The overlap row counts intervals where multiple categories ran together exactly once. Queues within a category also count once.

On Goldcrest DFlash-2 the host spent 11,616 ms in synchronisation calls. Recorded device work occupied 10,695 of those milliseconds. We assign only the remaining 921 ms to uncovered synchronisation. Even that figure includes dispatch gaps and any activity missing from the trace. A faster host alone would not necessarily recover it.

The [activity records](activity/) preserve relative intervals, queue overlap and first-to-last timing. [Timing code](timing.py) clips and merges intervals to rebuild the [wall-time split](phases.json). [Width accounting](costs.py) applies the symmetric decomposition inside each verification width. Of the 2,567 ms profiled DFlash-2 gap, 296 ms came from the number of rounds at each width and 2,271 ms from the elapsed cost at like widths. This split is descriptive. MTP lacks corresponding observations at four widths and the [unmatched term](costs.json) matters.

## Hold the work constant

We asked both engines to copy from the same 16 small fixtures twice, reversing engine order. The first target window processes the seed plus up to six proposed tokens. We matched the observed width and all input IDs, requiring every proposal in the window to be accepted. For widths 3 and 7 we used DFlash-2 with a constrained first window. Gufo's emitted text had to round-trip through the same tokenizer. Goldcrest returned the IDs directly. The timer starts at the first target hyper-connection and ends at the target output projection. That excludes the drafter and initial embedding, and includes the intervening gaps. This is a kernel comparison, so dividing the requested output length by these times would be misleading.

| Width | Matched pairs | Goldcrest median | Gufo median | Median paired difference |
|---:|---:|---:|---:|---:|
| 1 | 32 of 32 | 22.331 ms | 18.887 ms | 3.430 ms |
| 3 | 32 of 32 | 29.175 ms | 25.245 ms | 4.011 ms |
| 7 | 20 of 32 | 41.172 ms | 34.354 ms | 7.128 ms |

Gufo won all 84 matched comparisons. The twelve excluded width-seven pairs are in the [pairing record](bypair.json). A 91.7 ms Goldcrest sample at width three remains in the data. The median of differences can differ from the difference of medians. A first attempt at the reversed block completed its workers but the shell wrapper failed after an edit during the run. We reran that entire block with a fixed wrapper, matching the original plan. All figures above use the clean repeat.

[Copy fixtures](width-inputs.json), [per-window checks](matched.json), [compressed dispatches](controlled/) and [kernel classification](shapes.py) let readers reconstruct the grouping. The ordinary long-prompt results cover full answers, including rejected drafts and state replay.

### Which operations grow expensive?

Median covered milliseconds per matched window. Each column counts the time when at least one operation in that family was running. Different columns can overlap, especially in Gufo. Times exclude operations outside the named families.

| Width | System | Routed experts | Hyper-connections | GDN output | Attention output | Other dense | Vocabulary head |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | Goldcrest | 5.522 | 2.727 | 1.264 | 0.418 | 6.009 | 2.277 |
| 1 | Gufo | 5.018 | 2.421 | 1.169 | 0.257 | 5.139 | 2.299 |
| 3 | Goldcrest | 10.857 | 3.227 | 1.291 | 0.432 | 6.392 | 2.300 |
| 3 | Gufo | 10.403 | 2.698 | 1.094 | 0.221 | 5.125 | 2.318 |
| 7 | Goldcrest | 18.538 | 5.636 | 1.385 | 0.457 | 6.914 | 2.351 |
| 7 | Gufo | 17.608 | 3.488 | 0.981 | 0.213 | 5.157 | 2.350 |

The vocabulary head is about level at these three widths. The difference in hyper-connection time grows from 0.31 to 2.15 ms. Routed experts are expensive in both engines, particularly when several rows use different experts. The routing decision itself is outside the routed column.

Our [real response traces](shapes.json) gave a second constraint. Widths two and three accounted for 182 of 341 DFlash-2 target windows and 293 of 376 MTP windows. Width eight accounted for 18 DFlash-2 windows. Saving a millisecond on common short windows can be worth much more than making a rare wide kernel spectacular.

### What gets written, read and overlapped?

One [Goldcrest Q8 hyper-connection](https://github.com/LeoStehlik/goldcrest/blob/5e4005bb91e3364f56bad1de4648ff3a251799d9/engine/src/kernels/cuda/fused_gr.cu#L2498-L2514) has 256 low-rank values. Four streams of 2,048 elements are split into eight chunks. The down projection writes eight FP32 partials per value, or 8 KiB per input row. Each of 64 up-projection groups owns 32 output columns and reads those same partials. That is 512 KiB of logical reads per pair per row. Across 81 pairs this particular intermediate accounts for 40.5 MiB at width one and 283.5 MiB at width seven. This count excludes the small injection and normalisation arrays.

Those are accesses implied by the code. Caches, coalescing and reuse determine how much reaches DRAM. We have no measured memory-controller byte counts here. An extra reduction pass made the logical read count much smaller but failed to save time. [Gufo's fused mixer](https://github.com/gufo-org/gufo/blob/b4ffa663343bc76d565d554a91a4985e8fe005e7/src/families/qwen/qwen4exp_kernels/hc_mix_fused.hip.hpp) uses a different reduction and handoff. Its [prefetch implementation](https://github.com/gufo-org/gufo/blob/b4ffa663343bc76d565d554a91a4985e8fe005e7/src/families/qwen/qwen4exp_engine/rocm/executor_layers.cpp#L2270-L2337) runs on additional streams.

In a separate trace of the 5,079-token code prompt we kept the last 15 steady ordinary-decode intervals. The two workers returned matching text on the short sample. We measured the union of active compute intervals, merging overlapping dispatches before calculating gaps.

| Mean per interval | Goldcrest | Gufo |
|---|---:|---:|
| Compute dispatches | 975 | 612 |
| Distinct observed compute queues | 1 | 6 |
| Sum of kernel durations | 20.588 ms | 23.725 ms |
| Sum minus union | 0.000 ms | 5.082 ms |
| Time with a running compute kernel | 20.588 ms | 18.643 ms |
| Time without a recorded compute kernel | 2.379 ms | 0.986 ms |
| Elapsed | 22.967 ms | 19.629 ms |

Gufo recorded **more summed GPU time and less elapsed time**. Independent work ran concurrently. Its roughly five milliseconds of overlap are the sum of durations in excess of the union. One cannot delete a queue and claim that much extra wall time. The uncovered interval can include copies, dependencies and runtime activity. The [per-step record](intervals.json) and [union calculation](subtimeline.py) give all 30 intervals.

The chart shows the middle interval, separately from the means in the table. The timing bars come directly from the [Goldcrest](timeline-ar-t-clr.json.gz) and [Gufo](timeline-u43ar-t-clr.json.gz) records. GPU queues have local IDs. The numbers to the left of the bars identify those queues.

![Gufo finishes a matching token interval in 19.61 ms on six queues. Goldcrest takes 22.97 ms on one. Orange bars identify the prefetch kernel.](lanes.svg)

### Which work actually coincided?

We walked every start and end timestamp in each target interval. At each point we recorded the set of running kernels, including two copies of a name if it occurred twice. This is a separate calculation from the sum of family times. It excludes CPU waits, transfers, the drafter and any prefill. The intervals in these traces never contain more than two recorded target compute kernels at once. The duration of coincident work therefore equals the sum of compute durations minus their union.

| Gufo trace | Windows | Concurrent compute | Involves prefetch | Routed expert with activation packing |
|---|---:|---:|---:|---:|
| One row | 32 | 5.880 ms | 4.692 ms | 0.529 ms |
| Three rows | 32 | 7.168 ms | 4.573 ms | 1.784 ms |
| Seven rows | 20 | 8.678 ms | 4.555 ms | 3.305 ms |
| Steady ordinary decode | 15 | 5.082 ms | 3.954 ms | 0.470 ms |

These are arithmetic means per window. The final two columns show two disjoint subsets of concurrent work. Goldcrest recorded zero simultaneous target kernels in the corresponding traces. The first three rows use the full-acceptance filter from the engine comparison. The last row uses the separate 15-step capture above. The [sweep](concurrency.py) and [names of the overlapping operations](parallel.json) cover both engines.

In ordinary decoding, 78% of Gufo’s overlapping compute time involved PrefetchRangesKernel. At width seven, packing Q8_1 activations coincided with the grouped expert for 3.305 ms. That second pairing grew by a factor of six from width one. Fetching weights early and scheduling independent expert work are two different experiments. Neither has a guaranteed payoff. Reading ahead competes for bandwidth, and kernels can take longer when they share the GPU. Measure end-to-end time with the same accepted tokens before assigning any saving.

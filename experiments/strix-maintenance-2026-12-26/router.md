# We cut GPU routing time by 28% and saved 48 milliseconds

**26 December 2026 · Qwen4 35B-A3B · Q8_0 and BF16 PLE · native MTP · Linux HIP on gfx1151**

The change worked. I left it out of [Qwen R2.2](README.md) anyway.

A mixture-of-experts model has to choose which experts to use and arrange the work for them. We already combined selection and planning. We adapted [Alon-W's projection fusion](https://github.com/Niko1221/Strata/pull/10818) so that one GPU launch could also calculate the scores for those choices.

![GPU routing time fell 27.86%. Six replies took 0.41% less time.](router.svg)

## Start with the people waiting

Six prompts, 128 generated tokens each, after a 48-token warm-up in each process. We alternated the switch on **one experimental executable**. Greedy generation, one model slot and 8,192 context. Four quiet runs per setting.

| Time for six replies | Existing path | Fused projection | Saving |
| --- | ---: | ---: | ---: |
| Mean wall time | 11.651 s | 11.603 s | **47.65 ms** |
| Observed wall range | 11.594–11.712 s | 11.561–11.676 s | Ranges overlap |
| Mean generation | 10.04485 s | 10.00330 s | 41.55 ms |

The difference is about **0.41%** of elapsed time. The quiet order was off, on, on, off, on, off, off, on. Glimmer handled another request during the original last pair. We retained that pair separately and repeated it in order. With the overlap, the two runs took 26.36 and 26.17 seconds. Including them as if they were normal noise would swamp what we set out to measure. Quiet here means we observed no Glimmer progress during the test.

The six answers matched the reference token for token. Each run accepted 453 draft tokens out of 768 total emitted IDs. The number proposed varied. Dividing 453 by 768 would tell you what fraction of the output came from accepted drafts. An acceptance rate needs the number proposed.

## Now look at the GPU

The profiler paired each planning launch with the preceding projection on its own queue and stream. The candidate combined both.

| Rows verified together | Calls per path | Separate, median µs | Fused, median µs |
| ---: | ---: | ---: | ---: |
| 1 | 320 | 13.385 | 13.425 |
| 2 | 480 | 22.321 | 15.388 |
| 3 | 2,480 | 23.203 | 17.351 |
| 4 | 120 | 27.370 | 19.035 |
| 5 | 400 | 24.946 | 21.299 |

Summing actual durations across 3,800 calls gives **90.827 → 65.526 ms**, 27.9% less GPU time. Multiplying the medians by the counts gives a different answer. Profiling and the uninstrumented timing comparison were separate experiments. Don't add these savings together.

A second build ran both implementations on the same activations. Across 15,640 calls we saw bitwise agreement on 11,991,040 router logits, 46,840 auxiliary scores and 374,720 expert selections with their weights. At width five there were **11,268 changes in row position within expert groups**. The baseline uses an atomic rank. Group membership and boundaries agreed. That's why claiming the entire execution plan was bit-identical would go too far.

We also found two misleading options in the raw benchmark input. The pinned Qwen parser ignores `cache_prompt=0` and `ignore_eos=1`. We inspected the worker records for all 144 requests, including warm-ups and trace runs. Every one reported zero reuse and generated its requested length. If you rerun it, check what the worker did. The command line alone can't tell you.

## Another very fast operation we didn't ship

We tried the [newline-aware tokenizer change](https://github.com/Niko1221/Strata/pull/11498) on 43,105 characters of code from seven files. Altering the last question in one long, multiline message let the tokenizer resume near the end. Our usual next turn already had a message boundary.

| Median CPU encoding time, 14 samples after two warm-ups | Qwen4 before → trial | Glimmer before → trial |
| --- | ---: | ---: |
| Change the end of one multiline message | 3.042 → 0.102 ms | 4.167 → 0.097 ms |
| Send a normal follow-up | 0.046 → 0.049 ms | 0.071 → 0.073 ms |
| Flatten the source into one line | 3.067 → 3.605 ms | 4.181 → 4.706 ms |
| Edit the beginning | 3.066 → 3.546 ms | 3.998 → 4.480 ms |

All 160 encodings, including warm-ups and a short control, agreed with full tokenisation. A 40-fold difference on one Glimmer input bought four milliseconds. That's CPU encoding alone. It doesn't save the GPU from reading an altered prefix.

## Other upstream leads we checked

* **Selection at 131,072 cells.** We split the [published selector samples](https://github.com/LeoStehlik/skeptikal-strata/blob/483ec223db2e9d01476873f40cd1fb4979241864/docs/bench-results/2026-12-22-qwen-r2-gfx1151/windows.json) in half, chose a workgroup count for each width and evaluated on the other half. Swapping halves gave estimated savings of 0.40–0.43 ms for 210 Qwen4 launches and 0.33–0.48 ms for 192 Flash-Next launches. We kept the existing settings. These are sums of isolated differences.
* **Pack and device checks.** Neither the Flash-Next shards nor the Qwen4 trunk contained the Q2_K or Q3_K tensors targeted by [#11185](https://github.com/Niko1221/Strata/pull/11185). The device guard in [#11156](https://github.com/Niko1221/Strata/pull/11156) didn't cover gfx1151. An AMD benchmark still needs a kernel that actually runs on this APU.
* **Loading and memory.** A combined startup read aimed at a different expert load path offers little evidence for our memory-mapped worker. The [pinned host KV accounting fix](https://github.com/Niko1221/Strata/commit/f7ab8eb4de273399f6bd002b713a3dd82ba2b066) matters when streaming KV. We used resident KV. Keep those conditions with any future measurement.

For this build I'd spend the next maintenance hour on a wrong tool argument or stale draft state. Both have a reproducible failure and a test that can tell us when it's gone. The router is worth reopening if a workload spends more of its time routing.

[Quiet and overlapping runs](raw/router.json) · [Trace aggregates](raw/router-trace.json) · [Recalculate locally](README.md#verify-the-records) · [Lab patch and replay inputs](https://github.com/LeoStehlik/skeptikal-strata/tree/f55a28b7fa34eba6270416e3033d5db2b338b1b2/docs/bench-results/2026-12-26-strix-api/lab)

# Gufo 0.46 on Qwen4 · What changed with depth and weight precision?

[Study overview](README.md) · [Halogen and the historical comparison](HALOGEN.md) · [80 single-user measurements](gufo.csv)

**Source and data review, 31 December 2026.** The 135 and 146 tok/s figures in the [release](https://github.com/gufo-org/gufo/releases/tag/v0.46.0) use UD-Q4_K_XL plus DFlash2. At the same depths, UD-Q8_K_XL with DFlash2 recorded **80.79 and 81.18 tok/s**. Neither series ranks against the 90.17 tok/s [Goldcrest Q8_0 measurement](../goldcrest-qwen4-2026-12-31/) because the files, prompts, response length, KV formats and clocks differ.

## What the Gufo runner measures

At [bfb658d4](https://github.com/gufo-org/gufo/tree/bfb658d4fc406042e2bac270613df935a41678f9) the [benchmark recipe](https://github.com/gufo-org/gufo/blob/bfb658d4fc406042e2bac270613df935a41678f9/docs/internal/models/qwen4-35b-a3b/artifacts/bench.json) identifies the model files and tests. The [depth sweep](https://github.com/gufo-org/gufo/blob/bfb658d4fc406042e2bac270613df935a41678f9/tools/gufo/model_bench/llm.py#L496-L581) treats depth as cached conversation history. Each measured request then adds about 2,048 new tokens and produces 128 tokens at greedy settings with thinking off. The recorded long-context server capacity is 1,048,576 tokens. Each cell has one warm-up, one timed run and no standard deviation estimate.

The runner labels synthetic prose as `mixed`. It asks for a summary and a story of at least 500 words, then times just 128 tokens. Its repetitive workload measures copying separately. [Prompt construction](https://github.com/gufo-org/gufo/blob/bfb658d4fc406042e2bac270613df935a41678f9/tools/gufo/model_bench/llm.py#L690-L815) adjusts counts within a tolerance and can retry a short reply with a new passage. A shared depth label therefore leaves both input and output identity uncertain.

The [timing code](https://github.com/gufo-org/gufo/blob/bfb658d4fc406042e2bac270613df935a41678f9/tools/gufo/serving_bench.py#L538-L648) uses server-reported stages. The prefill rate describes the added turn. Decode divides the completion count by server decode seconds. Goldcrest counts the 511 first-to-last intervals of each 512-token answer and keeps all intervening stalls.

## Release data versus measured builds

The [December 24 record](https://github.com/gufo-org/gufo/blob/3b440f2445c2901626220821dc0f0ebb7b6a52c1/docs/internal/models/qwen4-35b-a3b/benchmarks.json) uses build `33cb475f` on Linux 7.3.7. The [December 30 record](https://github.com/gufo-org/gufo/blob/bfb658d4fc406042e2bac270613df935a41678f9/docs/internal/models/qwen4-35b-a3b/benchmarks.json) uses Nix release build `28444b8d` on 7.3.9. The newer benchmark was run on the merge candidate with engine changes at `76e50187`, before final packaging. Both identify Ryzen AI Max+ 395, Radeon 8060S, 128 GB and ROCm 10.1. The published rows do not resolve exact sustained power.

Each cell gives the older and newer single-user rates in tok/s. The four depths in the original review are included here alongside all six intervening or additional measurements. The [extraction](verify.py) selects exact run names to exclude older builds, duplicated host aliases and repetitive prompts.

| Cached depth | Q4 ordinary | Q4 DFlash2 | Q8 ordinary | Q8 DFlash2 |
|---:|---:|---:|---:|---:|
| 4,096 | 63.11 → 74.61 | 96.63 → 135.20 | 49.04 → 54.95 | 88.09 → 80.79 |
| 8,192 | 63.58 → 74.61 | 116.85 → 134.48 | 49.96 → 54.84 | 88.73 → 94.76 |
| 12,288 | 63.99 → 74.55 | 93.70 → 107.75 | 49.10 → 54.77 | 81.92 → 84.77 |
| 16,384 | 64.64 → 74.50 | 99.33 → 120.89 | 49.88 → 54.74 | 97.71 → 89.68 |
| 32,768 | 64.01 → 74.04 | 101.44 → 145.57 | 49.51 → 51.49 | 78.73 → 81.18 |
| 65,536 | 63.69 → 73.27 | 103.57 → 116.05 | 49.70 → 51.15 | 82.45 → 84.86 |
| 131,072 | 63.07 → 71.38 | 108.79 → 98.93 | 48.42 → 53.22 | 79.49 → 78.14 |
| 262,144 | 60.64 → 68.54 | 111.47 → 107.91 | 47.86 → 51.71 | 76.46 → 74.55 |
| 524,288 | 58.48 → 64.54 | 120.62 → 101.32 | 46.45 → 49.28 | 72.05 → 70.66 |
| 1,000,000 | 53.78 → 56.35 | 78.11 → 107.11 | 43.34 → 45.26 | 78.64 → 77.20 |

Ordinary decode increased at **all ten depths** for both precisions. With DFlash2 it increased at seven depths for Q4 and four for Q8. At 32K ordinary Q4 rose 15.7% and Q4 DFlash2 rose 43.5%. At 128K and 512K ordinary Q4 rose 13.2% and 10.4% while Q4 DFlash2 fell 9.1% and 16.0%. The same target can show a different direction of change once drafting enters the measurement.

The published model artifacts supply the recipe and rates. They lack the individual output hashes and draft-acceptance counters needed to assign those changes to target cost, draft accuracy or a change of continuation. The runner records more detail locally. A precise decomposition would need those original records.

## The model files changed too

[PR 2662](https://github.com/gufo-org/gufo/pull/2662), merged as [ccb7761](https://github.com/gufo-org/gufo/commit/ccb7761f705bfb9bf66d0f33db4674ada9d03603), switched the manifests to Unsloth Dynamic v3.5, from `400b9113` to `b068eecc`. Q4 changed the head and embedding formats and altered values in 451 other tensors. Q8 moved 114 tensors from Q8_0 to BF16, including the head, embeddings, recurrent projections and hyper-connection mixers. Gufo now keeps the stored precisions for those tensors. This can change both the chosen tokens and the work per window.

[PR 2722](https://github.com/gufo-org/gufo/pull/2722) separates a few effects in its multi-user suite at concurrency one.

| File and workload | Earlier engine | Newer engine | With a different file |
|---|---:|---:|---|
| New Q4, new prose | 89 | 97 | Earlier engine and earlier file reached 108 |
| Earlier Q8, copied text | 245 | 249 | Newer engine and newer file reached 228 |

On unchanged files, new text improved about 2–9% and copied text stayed within about ±1.7% in these controls. The maintainers suggest the extra BF16 tensors explain some copied-text and multi-user Q8 regressions. The controls support a model-file effect but leave the individual depth changes unresolved.

## Which ideas warrant an experiment?

### Packed narrow projections

[PR 2656, c887aed](https://github.com/gufo-org/gufo/pull/2656) combines entropy coding of narrow BF16-derived projections at about 10.9 bits per weight with staged output screening, shared-expert reads across rows and fewer launches. The [C11 encoder](https://github.com/gufo-org/gufo/blob/bfb658d4fc406042e2bac270613df935a41678f9/src/families/qwen/qwen4exp_engine/rocm/c11_weights.cpp#L25-L37) works after the existing HalfProjection conversion to F16. Losslessness refers to reproducing that execution path. It does not cover every BF16 arithmetic operation or the whole population of Q8 experts.

For the combined change the PR reports 10.2% more tok/s without drafting, 5.6% with MTP and 4.8% with DFlash2 on UD-Q8. The effect of packing alone is unknown.

### Read ahead over an entire step

[StepReader](https://github.com/gufo-org/gufo/blob/bfb658d4fc406042e2bac270613df935a41678f9/src/families/qwen/qwen4exp_engine/rocm/step_reader.hpp) uses a second stream to bring upcoming weights into the 32 MiB cache while the main stream marks its progress. A bounded lead aims to use idle memory bandwidth between dependent launches. The [reader kernel](https://github.com/gufo-org/gufo/blob/bfb658d4fc406042e2bac270613df935a41678f9/src/families/qwen/qwen4exp_engine/rocm/kernels_step_reader.hip.cpp) includes timeouts and the implementation accounts for competing work. Goldcrest’s [shorter read-ahead trial](https://github.com/LeoStehlik/goldcrest/blob/3964ab7e497281e249cf0d3675f92da0c9fda300/docs/QWEN4_DECODE.md) gained less than 0.5%. A new test would need to isolate the effect of progress tracking and full-step coverage.

### Persistent expert waves

The [fused expert kernel](https://github.com/gufo-org/gufo/blob/bfb658d4fc406042e2bac270613df935a41678f9/src/families/qwen/qwen4exp_mmq/moe_fused.hip.cpp#L1-L16) keeps gate, up and down operations in one launch for supported formats and widths. Persistent waves overlap reads and multiplication, with shared reads across token rows. [PR 2701, 76e5018](https://github.com/gufo-org/gufo/pull/2701) includes non-temporal loads and the step reader. Its single-user drafted UD-Q8 gains were about 1.6–1.8%, with larger gains on Q4. The PR describes an early hang with two processes, a subsequent fix and the scheduling risk that a new implementation must test.

### Existing work and the next comparison

The [Goldcrest patch](https://github.com/LeoStehlik/qwen-strix-halo/blob/e6bba2a8665427f8362d0a957976a7ac55738197/experiments/goldcrest-qwen4-2026-12-31/decode-release.patch) already includes target and expert changes, small-row BF16 specialisation, exact target-head screening and a screened draft projection. The improvements in different Gufo PRs apply to different combinations of work. Adding the percentages would overstate what is known.

1. Pin [Goldcrest v2026.12.6](https://github.com/LeoStehlik/goldcrest/releases/tag/v2026.12.6) and Gufo 0.46 to the same Q8_0 source weights, BF16 PLE and six public token sequences. Record loader conversions. Keep the newer UD-Q8_K_XL file separate.
2. Disable drafting. Measure target cost at widths 1, 3 and 7 over short, 32K and long histories. Also run complete 512-token replies and keep the exact cold 32K prefill baseline separate.
3. Isolate packing, progress-controlled read-ahead and supported expert fusion in turn. Hold the model, arithmetic controls and decisions fixed. Compare full target score vectors separately from timing.
4. Enable each drafter and report proposed and accepted counts, verified rows, schedules and pauses. Replay high-effort quality tasks independently.

This is a proposed test plan. The review used existing data and left the live service available.

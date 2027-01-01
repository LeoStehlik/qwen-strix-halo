# Candidate selection and the vocabulary projection

[Study](../README.md) · [Experiment index](README.md) · [Run plans](plans.jsonl) · [Timing records](timing.jsonl)

These are the observations in the order they were made on 1 January 2027. In these notes “the release” means v2026.12.6 unless stated otherwise. The paths, plan names and build IDs identify experiments on Tiercel. Use the [public replay instructions](../REPLAY.md) in a fresh checkout. Some observations concern variants that were rejected.

## Sorting only the candidates that survived

In the released draft the early screen keeps four of every 256 vocabulary entries for a precise score. The later ranking kernels still scan all 66,856 entries at each of seven positions. I added a compact copy of the 1,048 survivors per position as the scorer writes them. The original scores stay available to the probability calculation.

The new ranking pass matched 10,752 selected IDs and their score bits per configuration on synthetic inputs. Replaying all ten recorded sequences, including the warmup, produced a byte-for-byte match over 5,129 draft decisions. This comparison included the conditional scores and proposed branches. In the worker trace the new pass took 17 µs. The two old ranking kernels had averaged 77 µs in the earlier short-context trace.

There is a separate ranking step in the target model. It selects groups of four earlier context tokens, with a special case for the incomplete group at the end. I divided the work among waves of 32 lanes and kept the count of equal scores separate from the count of higher scores. The order of ties and the order of the selected tokens matter. Tests against a CPU implementation covered ten lengths from 2,048 through 262,144 tokens, partial groups, equal scores, signed zeros and non-finite inputs. The released decode kernel and 17 new configurations passed. At four query rows the old kernel took 28.7 and 35.0 µs at 4,381 and 33,015 tokens. The selected one took 5.6 and 9.5 µs. This revision keeps the existing long-context path from 65,536 tokens onward.

A stress test also tried a prefill helper outside its supported range. It failed on the standalone GPU test at a long length with tied scores. Its packed signed count has insufficient range there. Production restricts that helper to at most 8,192 blocks. The new implementation has separate counters.

| Input | Prose tok/s | Code tok/s |
| --- | ---: | ---: |
| 4K | 76.33 | 139.95 |
| 32K | 72.37 | 127.20 |
| 128K | 74.40 | 120.54 |

The first full run took 32.531821 s for 3,066 timed intervals, or **94.25 tok/s**. The longest interval was 291 ms on 4K code. The run kept all 3,072 ordinary tokens and the same 1,186 verification steps. Compared with the average of the two previous revised runs, 1,047 matched steps were quicker and the median saving was 201 µs. The improvement in the total was only 23 ms. The evidence for a gain in the whole run is weak.

The separate score check matched all 118,200,320 FP32 values at 476 decisions. The 112 quality cases also matched all 4,491 ordinary tokens. In the separate tracing run each prompt was capped at 112 tokens. Its timings have instrumentation overhead. The traces confirmed that both selection kernels ran.

The earlier experimental changes remain on. Use `sel14.patch` with `GC_SHORT=2` and `GC_CELLS=1`. See `ss1.log`, `rc2.log` and `runs/runsel` in the January workspace. Workers one through four hold the speed, score, trace and quality results in that order. The worker SHA-256 is `1c85e31f41c3fad4c9a4eabdfa7cc3211a6ee37e1d361f3c28b45cf84355f088`.

## Computing recurrent gates with fewer serial operations

Each recurrent layer calculates two gate values for every head and every proposed token. The kernel now gives a separate group of 32 lanes to each pair of head and token. It reads a fixed 2,048 input values. The previous kernel made the same lanes work through the different tokens in sequence. Both preserve the original order of floating-point multiply-add operations for each answer.

I compared 13 variants against the released kernel on 96 sets of inputs at each width. The outputs were bit-identical, including the locations that must remain untouched. Weighted by the frequencies on the six speed prompts, the mean time per standalone call fell from 6.36 to 3.20 µs. At width eight it fell from 16.92 to 3.62 µs. The worker already runs this calculation while another projection reads weights, so the two savings do not add directly.

| Two short prompts, in order | First pass in seconds | Repeat in seconds |
| --- | ---: | ---: |
| Existing calculation | 4.628658 | 4.560040 |
| Two waves per workgroup | 4.611682 | 4.547478 |
| Eight waves per workgroup, grouped by head | 4.611029 | 4.556685 |
| Existing calculation | 4.618403 | 4.557516 |

All eight passes reproduced 448 output tokens and the same 176 verification steps. I carried the two-wave version forward. On the repeated pair it saved 11 ms overall against the mean of the controls. The median saving was 45 µs per step and 129 of 176 steps were faster. The comparison covers two relatively short prompts and cannot establish sustained speed.

In a separate experiment, rearranging the expert weights or using ten-bit indices for their scale values cost time. On 13 synthetic group shapes the best rearranged layout took 12.63 µs per group versus 9.84 for the original arrangement. The ten-bit trial used a synthetic scale table. I left the true weights in their existing layout.

The reproduction files are `fastab.cpp`, `fab1.log`, `ab16.patch`, `runs/contab16` and `pg1.log`. Run the new gate kernel with `GC_AB=2` on the preceding configuration. The short-prompt test did not use the optional change for long-context ranking.

## Trying more drafts at the same memory cost

I tried two further checkpoints and three blends of the draft weights. The blends average the original floating-point tensors before converting the result to the same Q4_0 format. All use five target layers, the same draft vocabulary and the same selector policy. I also tested alternative scales for the original draft. Only the small draft model changes in these experiments.

The four scale fits try both signs for the scale of each block of 32 values. Each one refines the scale by least squares and uses the actual FP16 scale when measuring the residual. The third and fourth fits weight the input channels by their observed activations on 48 new prompts. Those prompts contributed 9,216 generated tokens. All matched the start of the earlier independent runs on those prompts. None of the ten evaluation prompts supplied the weights.

These times are **replay estimates** using the same fixed costs as the first draft comparison. They help decide which changes deserve a full worker run. The tools example is included in the other four. The precision shown allows small differences to be checked against the logs.

| Draft | Steps on six | Rows on six | Six inputs, s | Other four, s | Tools, s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Released pack | 1,186 | 4,324 | 33.062 | 20.163 | 5.042 |
| [Universal stage 2](https://huggingface.co/KyokoTanaami/Universal-Qwen4-35B-A3B-DFlash2/tree/db1dc8bc3b92aceb7aba106a2013310b9550bd63/variants) | 1,152 | 5,015 | 34.125 | 18.360 | 2.908 |
| [Shunmoridev on-policy distillation](https://huggingface.co/shunmoridev/Qwen4-35B-A3B-DFlash2-OnPolicy-Distill/tree/85c302b03cbc4ccfd607fa64af0f0a9691f819a1) | 1,177 | 4,490 | 33.316 | 20.329 | 5.196 |
| Released and Universal stage 2, equal amounts | 1,163 | 4,680 | 33.510 | 18.269 | 3.118 |
| Three-way blend | 1,158 | 4,565 | 33.115 | 18.340 | 3.159 |
| Four-way blend | 1,164 | 4,583 | 33.274 | 18.279 | 3.106 |
| Least squares | 1,180 | 4,359 | 33.040 | 20.450 | 5.259 |
| Weight by magnitude | 1,182 | 4,409 | 33.198 | 20.705 | 5.449 |
| Weight by root mean square activation | 1,181 | 4,389 | 33.128 | 20.447 | 5.309 |
| Weight by mean square activation | 1,189 | 4,382 | 33.268 | 20.493 | 5.324 |

The three-way blend used equal parts of the released draft, Inco AI and DBlaze. The four-way blend used 40% of the released weights and 20% each of those two and Universal stage 2. All the source revisions are linked here or in the first draft comparison.

On a sample of 32-value blocks, least squares reduced the squared weight error by 11.2% compared with the standard conversion. That changed estimated time on the six inputs by just 21 ms and added 286 ms on the four others. Universal stage 2 needed 691 more target rows on the six than the released draft did. On the other four it saved 1.80 s overall, largely due to the tools example. One tool example cannot establish a general advantage for tool use. The original draft remains the default.

I also checked a simple alternative based on the longest matching sequence in the preceding text, considering the last 128 occurrences of the current token. Where at least three tokens matched, substituting the most frequent continuation for the first unadjusted draft guess would have corrected 10 guesses on the six prompts and spoiled 220. The comparison used only text already available at that position. I dropped this shortcut.

The reproduction files are `soups.py`, `qmse.cpp`, `fitq.py`, `camfit.py`, `gramdata.py`, the calibration inputs in `runs/contab16/6-tapper` and the per-variant results in `offline`. The calibration runner records sums of squares and row counts at 47 projections. It leaves generated outputs untouched. `comparison.py` reads the first replay row for each choice.

## Testing how the HIP graph schedules work

I changed one runtime setting at a time for the test process. Forcing two graph queues changed the very first 192-token prose answer. The worker stopped on that mismatch, and Tiercel restored the normal service. I discarded the result and removed the queue-count experiments. I have not established why that setting changed the answer.

The [ROCm runtime source](https://github.com/ROCm/rocm-systems/blob/develop/projects/clr/rocclr/utils/flags.hpp) describes the two choices for scheduling segments as round-robin and depth-first. The following trials keep the default queue count. The table shows two 192-token prompts, 382 timed intervals, 150 verification groups and two passes in each fresh worker. All 3,840 tokens agreed with ordinary decoding.

| Schedule, in order | First pass in seconds | Repeat in seconds |
| --- | ---: | ---: |
| Default | 4.001479 | 3.892093 |
| Round-robin | 4.013478 | 3.877953 |
| Depth-first | 3.887970 | 3.865440 |
| Batch size 1,024 | 3.945254 | 3.873559 |
| Default | 3.998934 | 3.880102 |

The depth-first setting improved 148 of 150 steps on the first pass and 127 on the second, comparing each step with the mean of the controls. The median savings were 272 and 138 µs. Pauses of 110 and 82 ms inflated the first control timings. The repeat comparison is more informative.

The failed run is in `runs/hip17`. The five successful comparisons are in `runs/sch18`. They use the two-wave gate implementation. The setting for further investigation is `DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING=2`. It belongs to this particular ROCm build. The deployed service retains the original environment.

## 96.23 tok/s across two complete passes

The same build ran all six prompts in two fresh workers. One worker read the list forwards and the other read it backwards. Both generated the same 3,072 tokens in the same 1,186 verification steps as the release, matching each prompt by name. I included every gap after the first token of each response.

| Prompt | Forward, s | Reverse, s | Both, tok/s |
| --- | ---: | ---: | ---: |
| Prose 4K | 6.579212 | 6.550813 | 77.84 |
| Code 4K | 3.360160 | 3.351637 | 152.27 |
| Prose 32K | 6.999488 | 7.023363 | 72.88 |
| Code 32K | 3.941766 | 3.979265 | 129.02 |
| Prose 128K | 6.775944 | 6.721100 | 75.72 |
| Code 128K | 4.209086 | 4.232369 | 121.07 |
| All six | 31.865657 | 31.858546 | **96.23** |

The separate rates were 96.2164 and 96.2379 tok/s. Together they give 6,132 timed token intervals in 63.724203 s, a 6.7% gain over the published 90.17. The longest single gap was 53.1 ms. The two 4K prompts alone gave 103.01 tok/s. Using only those would overstate the result. Across the six inputs the remaining savings needed per pass are 1.2021 s for 100 tok/s and 2.6621 s for 105.

### Recurrent state verification

In a straight speculative window one workgroup now handles all 128 output columns of a value head. The four partial dot products stay in their original order. The group records each correction in FP32 before normalizing the output and packing the next input. The existing logic still commits only the accepted tokens. Branching windows keep their original code.

An early kernel let the compiler combine a square and the first addition during normalization. On the width-one check alone 5,609 values differed. Requiring the square to round separately removed the mismatch. The reduced kernel passed comparisons of intermediate corrections, FP32 outputs, Q8 blocks and untouched storage across widths one through eight. The weighted standalone cost fell from 24.14 to 20.80 µs per call. The full result also includes two-wave gate projection, the depth-first HIP schedule and the extension of the rank counter to long contexts with a 32-entry register tile. The end-to-end gain cannot be assigned to any one change.

### Checks and reproduction

On the separate score comparison, 476 positions on accepted paths agreed bit for bit with ordinary decoding across the whole vocabulary. That is 118,200,320 FP32 scores. The ordinary decoder is Goldcrest v2026.12.5.

Worker 4 matched all 4,491 generated tokens across the 112 quality prompts, including the reference mistakes. Worker 5 matched another 2,052 tokens across four different tasks covering chat, reasoning, code and tools. These four produced 2,048 timed intervals in 19.184128 s, or 106.75 tok/s. That result uses a different prompt mix and does not clear the 100 tok/s goal on the six-prompt benchmark. These are checks of agreement with the reference on the tested examples. They do not prove equal quality on all tasks or against Strata.

The lab record is `fast/runs/state19`. Workers 1 and 3 supply the speed measurements, worker 2 the score check. The patch is `st19.patch` against Goldcrest `f9e946e510394565c47e8d0bbc15dbb6af940935`. The test binary has SHA-256 `604f1d5580ad94810d17f2546f69d260ed1936c5c02a302a004654a0b4f4ce39`. The preparation and checks are in `st19.py`, `statefinal.cpp`, `fin1.log`, `longrun.py`, `pool.py` and `proofmatch.py`. Use `32 156 6 2` in `read.cfg` and these settings in the isolated worker.

`GC_Q8=1 GC_PICK=1 GC_READER=1 GC_HCDN=1 GC_SHORT=2 GC_CELLS=1 GC_AB=2 GC_LRANK=1 GC_GDN=1 DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING=2`

The public release and Tiercel deployment remain v2026.12.6.

## A larger draft vocabulary reaches 97.35 tok/s on the six inputs

Instead of scoring fewer possible tokens, the draft now screens **99,624** candidates in a 256-dimensional space. The published draft screens 66,856 candidates in 2,048 dimensions. Both retain four entries from each group of 256 and calculate their original Q8 scores before choosing a proposal. A separate verifier still uses the complete 248,320-token target vocabulary.

This is a lossy shortcut **inside the proposal process**. It can miss a good draft candidate and change the tree sent to the target. An incorrect suggestion still costs time, even when the target corrects it. The next table uses recorded draft inputs at 5,114 positions plus 15 warmup positions. For each proposal policy, the simulation walks the actual continuation and charges a fixed cost by verification width. The measured draft time in the final column is separate from those estimates. It includes recording the draft’s intermediate values.

| Screen | Candidates | Steps on six | Target rows on six | Estimated seconds on six | Estimated seconds on other four | Draft µs per position |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original, with compact selection | 66,856 | 1,186 | 4,324 | 33.062 | 20.163 | 1,788 |
| Rank 512 | 66,856 | 1,184 | 4,326 | 33.027 | 20.163 | 1,634 |
| Rank 256 | 83,240 | 1,178 | 4,334 | 32.931 | 19.936 | 1,619 |
| Rank 256, square-root scaling | 99,624 | 1,177 | 4,313 | 32.861 | 19.733 | 1,653 |
| Rank 512 | 99,624 | 1,177 | 4,298 | 32.822 | 19.769 | 1,718 |
| Rank 256 | 116,008 | 1,177 | 4,305 | 32.840 | 19.790 | 1,686 |
| Rank 256 | 131,072 | 1,177 | 4,298 | 32.823 | 19.756 | 1,721 |

I fitted the projection on 33,537 draft vectors from 36 of the independent prompts. I held out the remaining 12 prompts. I used the covariance of the first 99,000 centered vocabulary rows to weight the directions by how much they affect draft scores. At rank 256, the retained directions accounted for 91.08% of the weighted variance. The candidate tables use Q4_0 and the input transform uses Q8_0. The table shows six of the 17 variants and the control. Scaling uses the fourth root of each eigenvalue unless specified. The chosen variant balances the two sides with square-root scaling.

The six speed prompts and the four other tasks did not supply the calibration vectors. I did compare the candidate configurations on those ten tasks, so the four other tasks are a comparison set and cannot serve as a blind test of speed.

### Combining eight routed outputs

The same build specializes the weighted sum of eight expert outputs and a gated shared output. It issues the eight reads together and accumulates the products in the same order. A test of 24 configurations checked 96 sets of inputs per width, including storage past the last token. The result matched the original bit for bit with the shared gate both enabled and disabled. At the widths in the published speed run, the weighted cost of a gated call fell from 4.84 to 3.05 µs.

### Full worker

The first full run with both changes generated the same 3,072 tokens as ordinary decoding. It took **31.493043 seconds for 3,066 timed intervals**, including a 71.44 ms gap. The worker used precisely the predicted number of steps for each of the six prompts. That is nine fewer verification steps overall. The remaining time to save is 0.833 s for 100 tok/s or 2.293 s for 105 tok/s.

| Context | Prose, tok/s | Code, tok/s |
| --- | ---: | ---: |
| 4K | 78.13 | 153.79 |
| 32K | 74.06 | 130.81 |
| 128K | 76.27 | 123.90 |

The score comparison on 476 accepted positions matched every one of the 118,200,320 FP32 scores. The separate answer check matched the ordinary decoder on all 4,491 tokens across 112 cases, including its errors.

The four other prompts took 18.638530 s for 2,048 intervals with 2,052 generated tokens, all matching. The rate was 109.88 tok/s, compared with 106.75 on the previous build. This separate result does not clear the six-prompt target. Dumping every score bypasses the production shortcut used to find the largest vocabulary score. The speed and answer checks run with the shortcut active.

### Where the two savings came from

I ran three fresh workers with the same executable, enabling one change at a time. Each pass on the two 4K prompts produced 384 tokens in 150 steps. All outputs matched the ordinary decoder. The first passes included pauses of 74, 85 and 114 ms respectively.

| Configuration | First pass in seconds | Repeat in seconds |
| --- | ---: | ---: |
| Neither change | 3.925379 | 3.856315 |
| Eight-expert mix | 3.922134 | 3.842805 |
| Mix and new draft screen | 3.987484 | 3.819995 |

On the repeats, the weighted sum saved 13.5 ms. The draft change saved a further 22.8 ms. The distribution of accepted tokens across steps changed with the new draft, so a direct step-by-step comparison would be misleading. The final repeat is within five microseconds of exactly 100 tok/s over 382 intervals. That is a short pair, well below a full six-prompt trial.

### Reproduction

The Tiercel test files are in `fast/runs/pc21`. The implementation is `pm21.patch`, with the same base and switches as the 96.23 build plus `GC_MIX=1`, `GC_PC=256` and `GC_PC_FILE` pointing at the projection. Build the draft table with `pcahead.py` and `pcpack.py 256/.50/98304`. The vocabulary consists of IDs 0 through 98,303 and 247,000 through 248,319 inclusive. Supply that list via `--mtp-draft-vocab`. The table is specific to the model, row order and vocabulary. The lab checks both hashes before starting.

| File | SHA-256 |
| --- | --- |
| Test binary | `cdfa6fe92cefe289a6b3ae08b30d5468ef3f8bc8757ee39b7eceaebd41f0db03` |
| Candidate IDs | `babbc134538fd9a85f9ee812cdcf51c910ea324d7acf94a94cc1afee981617d9` |
| 14,902,912-byte projection | `2671958e5e6c95614bc1e19c9335173bb055f2b1d6d401f41ce06e98a2bc4c3a` |

The synthetic expert test uses `mixtest.py`, `mix.inc` and `mix1.log`. The draft comparison uses `pcfire.py`, `pcparse.py`, `replayexact` and `pctable.py`. The full-worker plan uses `pcplan.py`. This was an experiment at this point.

## Testing the cost of longer guesses

A draft can be quick on its own and still slow down the answer if it makes the verifier do more work. I kept the 99,624-row screen and repeated the same 5,129 draft positions. I also checked whether changing the draft’s attention window or the number of candidates retained made a difference.

| Draft change | Draft µs per step | Steps on six | Target rows on six | Estimated time on six, s | Estimated time on other four, s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Control | 1,651.5 | 1,177 | 4,313 | 32.861 | 19.733 |
| Keep two per 256 | 1,628.0 | 1,170 | 4,364 | 32.860 | 19.774 |
| Keep one per 256 | 1,607.6 | 1,170 | 4,524 | 33.268 | 19.868 |
| Window of 1,536 | 1,634.1 | 1,180 | 4,348 | 33.014 | 19.733 |
| Window of 1,024 | 1,620.3 | 1,187 | 4,351 | 33.141 | 19.733 |
| Window of 512 | 1,600.4 | 1,182 | 4,367 | 33.097 | 19.946 |
| Allow attention to later draft positions | 1,653.2 | 1,180 | 4,312 | 32.915 | 19.825 |

The estimated times use the same fixed costs as the earlier tables. They exclude the differences in draft time shown separately. Cutting the window to 512 saved 51 µs per draft step. That would save about 60 ms across the run and cost about 236 ms in extra verification. I kept the original window, causal attention and four candidates per group.

### Updating the verification costs

I recovered all 9,168 positions before the last token in each answer from the 48 existing calibration runs of 192 tokens. The stored target vectors were contiguous even where several tokens had been accepted at once. I checked the positions and anchor tokens and fed each vector back in order. This needed no new answers from the target.

The previous policy charges a fixed time for each speculative width. I compared 3,231 settings including changes to the time table, memory of previous steps, depth adjustment and the preference for a single path. For each policy the simulation advanced through the original tokens, using only the draft’s estimates and the results of preceding steps to choose how far to look ahead. On the ten comparison prompts, the simulation of the current rule reproduced every observed step length across both sets.

The simple replacement below uses measured medians from the two 4K inputs for each width and applies that same table everywhere. It keeps the original prediction and history rules.

| Width | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Existing charge, ms | 21.80 | 25.60 | 28.50 | 31.00 | 33.10 | 35.90 | 37.50 | 40.80 |
| Revised charge, ms | 19.94 | 21.93 | 24.55 | 26.91 | 29.13 | 31.32 | 33.18 | 35.78 |

Using fixed estimates of execution cost for each context length, the revised rule saved 0.23% on the 36 calibration prompts, 0.86% on the 12 validation prompts, 0.56% on the six speed prompts and 0.58% on the other four. The simulation estimated 1,174 steps and 4,265 target rows on the six inputs. These are small estimated gains. The best setting for total time on the 36 prompts cost an extra 0.32% on the six. I chose to test the simpler table in the worker.

The files are `spread.py`, `draft24.py`, `window24`, `cost24.py`, `width24.py`, `width24.cpp`, `widthtab.py` and `price25.py`. The settings and timings are in `width24.log` and `window24.out`. A value of `GC_PRICE=1` requests the updated table in the next lab build.

## Faster screening of the full target vocabulary

The verifier has to select a winner among 248,320 tokens. It uses the high bits of the weights to bound the possible scores of 15,520 groups of 16 rows. Only the groups that could still win need exact scoring. I changed how the GPU reads and multiplies the high four bits. The new implementation shifts those bits into the high half of a signed byte and divides the result by 16. The integral product is exact. Swapping the two matrix operands lets each lane use more of the scales it has already read.

I compared 20 configurations in both orders at widths 1 through 8. The tests compared the upper bounds, the initial winner and the lower bound against the existing implementation on synthetic Q8 data. The second pass through the remaining groups is unchanged.

| Build settings | Original µs | Revised µs | Saving µs |
| --- | ---: | ---: | ---: |
| Standalone build | 1,725.72 | 1,369.82 | 355.90 |
| Worker flags, search | 1,454.80 | 1,367.43 | 87.37 |
| Worker flags, final kernel | 1,459.52 | 1,374.57 | 84.95 |

These times use the same width frequencies in every column. I used the last row for planning. I also estimated what dropping one more bit would do. On 59 sample vectors inferred from saved scores, a three-bit screen would have kept roughly 5,482 groups per position, compared with 581 for four bits. The cost of the second pass rules that out for now.

### Testing inside the worker

The short test uses the first 192 tokens on each of the 4K prose and code inputs. All 14 pairs reproduced their 384 reference tokens in the same 150 steps. Each rate covers 382 token intervals. The three workers ran in the order shown. One step on the first cold pass took 851 ms. That pause is included.

| Worker and settings | First pass tok/s | Warm control tok/s | Warm change tok/s |
| --- | ---: | --- | --- |
| New vocabulary scan, several prefetch settings | 81.85 | 100.33 | 100.68 and 100.62 |
| Existing scan | 97.29 | 100.00 and 99.95 | — |
| New scan | 98.88 | 100.43 and 100.40 | — |

The new scan saved about 0.10 ms per step on the final two warm passes. Reading the next feed-forward projection sooner and selectively reading the other projection during sparse attention saved a further 0.06–0.08 ms. The two-prompt values above 100 are useful for choosing settings. The six-prompt trial still has to cover the longer inputs and include all pauses.

To reproduce the comparisons, see `vtest.py`, `v23.py`, `vt1.log` through `vt3.log`, `rcand.log`, `reader22.py`, `reader23plan.py`, `runs/read22` and `runs/hc23`. The candidate uses `vh23.patch` with `GC_V23=1`. The prefetch settings are `32 1049244 6 2` compared with `32 156 6 2`. The live worker returned to the published configuration after both test sessions.

# Recurrent layers, graphs and memory traffic

[Study](../README.md) · [Experiment index](README.md) · [Run plans](plans.jsonl) · [Timing records](timing.jsonl)

These are the observations in the order they were made on 1 January 2027. In these notes “the release” means v2026.12.6 unless stated otherwise. The paths, plan names and build IDs identify experiments on Tiercel. Use the [public replay instructions](../REPLAY.md) in a fresh checkout. Some observations concern variants that were rejected.

## Retesting draft variants with the larger vocabulary

I replayed 5,129 saved draft positions for ten alternative packs using the 99,624-row projection, the compact ring and the revised signed dot products. The control uses the released draft weights with this same projection. It uses the previously recorded decisions, which matched the new dot kernel byte for byte. The results are **simulated verification times**, priced with the medians by width and context from the 101.94 tok/s forward pass.

| Draft pack | Six, policy 1, s | Six, policy 2, s | Other four, policy 1, s | Other four, policy 2, s |
| --- | ---: | ---: | ---: | ---: |
| Released weights | 29.914 | 29.939 | 17.435 | 17.442 |
| Weighted by RMS activation | 29.852 | 29.929 | 17.624 | 17.681 |
| Weighted by mean square activation | 29.760 | 29.913 | 17.699 | 17.641 |
| Three-way blend | 29.992 | 29.834 | 15.874 | 15.833 |
| Four-way blend | 29.976 | 29.838 | 15.948 | 15.831 |
| Equal parts released and stage 2 | 30.039 | 29.990 | 15.867 | 15.773 |
| Shunmoridev | 29.980 | 30.125 | 17.535 | 17.445 |
| Inco AI | 30.100 | 29.972 | 16.933 | 16.914 |
| Universal stage 2 | 30.652 | 30.576 | 16.135 | 15.918 |
| Least squares | 29.968 | 29.963 | 17.689 | 17.617 |
| Magnitude weighting | 30.090 | 30.128 | 17.926 | 17.725 |

The mean square fit saved 154 ms on the six with the current policy. It gave back 264 ms on the other four. The three-way blend with policy 2 looks more promising at first sight. Against the released weights with policy 1, its estimated saving is 80 ms on the six and 1,602 ms on the other four. A single tools answer accounts for about 1,570 ms. The changes are too small on the six and too concentrated on the other four to justify changing the default draft at this point.

See the earlier draft sections for the source checkpoints, licenses and weight recipes. The new measurements are in `a34.out` and `offline/pc99624_34_*`. The scripts are `alt34`, `sub34.py`, `check34.py`, `cost33.py` and `trends34.py`. The timing estimates printed directly by `alt34` use the previous price table. The comparison above uses `trends34.log`.

## Fewer barriers in the recurrent calculation

The previous filter kernel paused the workgroup at three points while processing each proposed token. The next version alternates between two buffers for the key products. Every token has its own output slot. Once the filtered inputs are ready, the workgroup needs just one barrier per proposed token, plus the final reduction. I also used a single lane in the wave to supply each query and key component. The computation retains the original order of the four partial dot products and the FP32 rounding of the following normalization.

I tested 12 variants and the control on the same sequence of 30 rounds, 30 layers, straight and branched paths. All agreed on filtered values, corrections, outputs, Q8 blocks and final matrices in both orders. With one barrier per node and ordinary loads the time was 974.12 µs, compared with 990.92 µs for the control. Also reading the coefficients from the appropriate lane with `__builtin_amdgcn_readlane` brought it to 934.02 µs. Using a general lane shuffle for these same coefficients took 1,088.36 µs.

### Projected draft scores

For a 256-dimensional draft screen there are eight quantization blocks per vocabulary row. I assigned four rows and all seven draft positions to each wave. A reduction now assigns different results to different lanes. The first reduction still uses the two adjacent lanes, followed by distances of 2, 4, 8 and 16. The GPU gets 28 scores per wave. The screen only decides which draft scores to refine.

The test used 12 banks of 99,624 rows with independent inputs. All 32 variants matched the original score bits and the guard areas around the outputs. The two control medians were 120.1 and 126.9 µs. Variant 31 took 79.5 and 79.4 µs. It retains the original Q4 conversion, with 128 threads per workgroup.

Four passes over 5,129 saved positions matched the 120,449,436-byte draft reference exactly, including scores and branch decisions. The controls took 7,652.8 and 7,570.2 ms of recorded draft time. The modified passes took 7,386.2 and 7,365.2 ms. The average saving was 46.0 µs per position. These times exclude copying the records back to the host.

### Component timings on the two short inputs

Six workers each made three passes of the same two 4K prompts with 192 output tokens each. The two outer workers were controls with the same draft and recurrent implementations as cf31. All 18 passes matched the reference. The first column of timings shows the first pass separately. The last column compares the average of each worker's second and third passes to the four warm control passes, matching verification steps by position. These rates are for 382 intervals on a short pair.

| Order | Change | First, s | Repeat 1, s | Repeat 2, s | Warm tok/s | Mean saved per step, µs |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Control | 3.662335 | 3.621906 | 3.629292 | 105.36 | 24.8 |
| 2 | Both | 3.716462 | 3.627191 | 3.615563 | 105.48 | 53.3 |
| 3 | Recurrence only | 3.659309 | 3.617645 | 3.618142 | 105.59 | 76.8 |
| 4 | Draft only | 3.683610 | 3.622094 | 3.622868 | 105.45 | 45.8 |
| 5 | Both | 3.651655 | 3.615415 | 3.622779 | 105.55 | 68.7 |
| 6 | Control | 3.661932 | 3.628613 | 3.637245 | 105.15 | -24.8 |

Both changes together saved 61.0 µs per verification step on average. The median saving was 44.1 µs and 117 of 148 steps were quicker. The timings above include the new ability to change reader triggers but keep them at the original thresholds. This trial uses only the first 192 tokens on two inputs.

The client infers the start of a new verification step from an interval longer than 5 ms. On the first pass of worker 4, code had an extra 22.56 ms gap after the first token of a predicted six-token group. Client timings cannot tell us whether this was an extra step or a pause in delivery. The first-pass time includes the gap. Every one of the twelve repeat passes matched all 148 predicted group boundaries.

The synthetic tests use `wave36.py`, `wv36a.log`, `convtab.py`, `rank38.py`, `bs38a.log`, `rank38opts` and `r38tab.py`. The two options in `mix40.patch` are `GC_WAVE=1` with `GC_FILTER=1`, and `GC_PC_POLICY=5`. See `flow40.py`, `dftest40.py`, `rtest40`, `rtest40.out` and `ab40.py`.

## Two experiments that stay out of the candidate

I tested whether a small neural network could predict how much work to give the verifier. Each candidate gets a score from information the host already has about the draft tree. The inputs include position in the tree, confidence and the available alternatives. The model never sees the answer being verified.

I used 36 independent prompts for fitting (46,116 candidate rows), 12 for validation (15,372 rows), four network configurations and four seeds per configuration. The replay tried 9,600 choices of predictor, blend, threshold and loading cost. I priced every decision twice, using the old cost estimates and a second set based on the more recent timings. The six speed prompts and four extra conversations played no role in fitting.

Only 15 choices improved estimated time on both fitting and validation prompts under both price tables. On the recent table, every one of those 15 was slower on the six speed prompts by at least 0.195% and slower on the other four conversations by at least 0.294%. The average penalties were 0.434% and 0.945%. These estimates exclude the cost of running the new network. The simpler rule stays. See `net43.py`, `policy43.py`, `policy43.cpp`, `report43.py`, `fit43.log` and `summary43.log`.

Separately, I tried 18 layouts and read patterns for the deferred recurrent state. The fastest used four consecutive row values per load, a four-value history fetch and a lane broadcast. This required changing the layout inside each head and undoing that change at flush. The test covered 30 layers over 30 mixed-width rounds in each order. All 18 matched the outputs, corrections, quantised values, convolution and final state. The best isolated time fell from 933.47 to 922.81 μs for all 30 layers. Saving 10.66 μs per step is too small to justify another state layout at every flush and handover. See `state42.py`, `state42.cpp`, `st42a.log` and `convtab.py`.

## Choosing when to start the next weight read

The reader can now receive separate signals for the projection at the start and end of an attention or recurrent calculation. The setting is how many output rows remain when a designated workgroup signals the reader. A separate setting controls the threshold in groups for the expert projection. The signals mark work dispatched to the GPU. They do not measure precisely how much time is left before the calculation completes.

A first sweep ran 38 pairs of the 96-token excerpts. All reproduced the reference. The five warm controls ranged from 1.837656 to 1.842733 s, averaging 1.840004 s. Moving the first trigger from 1,024 to 1,536 rows took 1.837027 s. Moving the last trigger from 256 to 64 took 1.837550 s. Waiting for one expert group instead of six took 1.837731 s. Those differences are within or close to the variation between controls. I repeated the combinations in both orders using the 192-token excerpts.

The first 192-token pair took 3.667957 s. After that warmup, these are the two passes for each setting. All 30 completions and all 148 step boundaries per pair matched.

| QKV and output trigger rows for both block types | Expert groups | First order (s) | Reverse order (s) | Mean (s) |
| --- | ---: | ---: | ---: | ---: |
| 1,024 and 256 | 6 | 3.621923 | 3.618889 | 3.620406 |
| 1,536 and 64 | 1 | 3.622254 | 3.625675 | 3.623965 |
| 1,536 and 64 | 6 | 3.617648 | 3.616135 | 3.616891 |
| 1,024 and 64 | 1 | 3.622436 | 3.617085 | 3.619761 |
| 1,536 and 256 | 1 | 3.617913 | 3.617739 | 3.617826 |
| 768 and 64 | 1 | 3.616542 | 3.618607 | 3.617574 |
| 1,536 and 128 then 1,024 and 256 | 4 | 3.620879 | 3.618359 | 3.619619 |

I carried forward `48 1049276 6 6 1536 64 1536 64` to the next combined test. Both runs were faster than the two control runs, with 88 of 148 matched steps faster on average. Treat this as a trial setting. The measured difference was just 3.515 ms per pair, or 23.7 μs per step.

### Runtime settings on the same pair

Each row is a new process. Each process ran three pairs and checked all generated IDs. The last column is the difference from the four warm control passes averaged across their 148 matched steps. A positive value saves time. A runtime variable applies only to its own process.

| Setting | First (s) | Warm 1 (s) | Warm 2 (s) | Warm saving (μs/step) |
| --- | ---: | ---: | ---: | ---: |
| Default before | 3.654134 | 3.619306 | 3.618583 | −6.6 |
| `HIP_FORCE_DEV_KERNARG=0` | 3.653475 | 3.616832 | 3.614121 | 16.8 |
| `ROC_USE_FGS_KERNARG=0` | 3.652034 | 3.616346 | 3.616062 | 11.9 |
| Both argument settings | 3.649974 | 3.614121 | 3.613895 | 26.7 |
| `ROC_AQL_QUEUE_SIZE=32768` | 3.648602 | 3.612783 | 3.613938 | 31.1 |
| `DEBUG_HIP_GRAPH_BATCH_SIZE=1024` | 3.660143 | 3.618100 | 3.616546 | 4.3 |
| `DEBUG_HIP_GRAPH_BATCH_SIZE=128` | 3.654203 | 3.614236 | 3.619257 | 8.2 |
| Default after | 3.653552 | 3.618911 | 3.615057 | 6.6 |

The best pair averaged 3.613361 s with the larger queue, about 0.13% below the default mean. The warm controls alone span 4.25 ms, close to the entire 4.60 ms difference. This screen cannot establish whether a runtime variable caused a gain. Keep the defaults.

See `lead37.py`, `r37plan.py`, `ab40.py`, `leads40.py`, `trigs40.log`, `flags38.py`, `clocks44.py`, `plans/times44.json` and `tim44.py`. The timing probe uses `mix40` on Tiercel. I made no system-wide changes.

## Reordering the residual update

The verifier projects the four input streams into a smaller vector, computes the gates and mixes the residuals. The update from the preceding layer can start once the down projection has read the old residual. Each warp owns 32 columns of the updated vector. This lets that work overlap the reads for the up projection.

I tried 24 variants including earlier weight reads, different reduction orders, workgroup sizes and several places to calculate the residual. Each matched the original outputs at all widths from 1 to 8. The best on this screen kept the 512-thread workgroup and started updating after loading the low-rank vectors, before the next projection. It led at every width in the first test.

| Isolated test of both projections | Original μs | Earlier update μs | Saving across 81 calls μs |
| --- | ---: | ---: | ---: |
| Search | 33.987 | 32.765 | 98.91 |
| Extracted implementation for the worker | 34.218 | 33.016 | 97.41 |

I used the 1,173 observed width counts for weighting. A further 48 comparisons used the same storage for the input and output residual, as in the actual worker. They covered all eight widths, both test orders and three implementations. I restored the input before each comparison and checked the output memory byte by byte. All passed.

A separate search tried 33 variations of the quantised attention kernel. Splitting the eight heads between different workgroups or changing the number of waves never clearly beat the original layout. All matched. Even the best result (44.497 μs against 44.583) used the same eight heads and eight waves as the current implementation. I kept the original.

Reproduction uses `up41.py`, `up41a.log`, `blend45.py`, `up45.cpp`, `alias45.cpp`, `u45a.log`, `al45a.log`, `up41tab.py`, `q46.py`, `q46a.log` and `q46tab.py`. The earlier update is enabled by `GC_RESIDUAL=1`.

## Scoring pooled attention keys across queries

The indexer reads a pooled key and scores it against four heads for each query. The original implementation reduces the heads together for one query at a time. This version does the first stages of the reduction for all queries together and lets the remaining lanes finish the different queries. I kept the original sequence of rounded products and additions, including the alternating order used by even and odd heads. The partial block at the end uses its own key and bonus.

I compared 34 alternatives and the control at widths 1 through 8 in both test orders. The eight synthetic contexts included the six benchmark lengths, a fresh context and one that reaches 262,144 tokens. Every output byte matched, including untouched score slots. The best setting used 8,192 waves of 32 threads, with four waves per workgroup. The average fell from 52.699 to 50.217 μs per layer.

I repeated the comparison with only the six input lengths and the code extracted for the worker. Again all values matched. The best setting remained 8,192 waves, taking 40.626 μs against 42.493 μs. For ten layers this suggests a saving of about 19 μs per step. The difference is largest for wider verification batches.

The test files are `idx47.py`, `idx47.inc`, `i47a.log`, `idx48.py`, `idx48.inc`, `i48a.log` and `q46tab.py`. In the new worker this is `GC_JOINT=1`. The pair of tests measured this operation in isolation.

## Two passes with early residuals and joint index scoring

The two complete passes produced **102.47 tok/s** on the six inputs, 13.6% above the 90.17 tok/s checkpoint. The timed interval starts at the first output token and ends at the last for each answer. The combined rate is 6,132 intervals divided by their total time. The two workers started separately and used the same settings. I counted all delays between tokens.

| Prompt | Forward, s | Reverse, s | Combined tok/s |
| --- | ---: | ---: | ---: |
| Prose 4K | 6.182999 | 6.154711 | 82.835 |
| Code 4K | 3.173189 | 3.233945 | 159.510 |
| Prose 32K | 6.501154 | 6.506793 | 78.567 |
| Code 32K | 3.712151 | 3.751389 | 136.932 |
| Prose 128K | 6.327652 | 6.250359 | 81.253 |
| Code 128K | 4.001705 | 4.047241 | 126.973 |
| All six | 29.898851 | 29.944437 | **102.468** |

In order the rates were 102.5457 tok/s and 102.3896 tok/s. The longest gaps were 50.74 ms and 97.53 ms. Each pass had 1173 verification steps.
The averages by context length were 109.04 tok/s at 4K, 99.85 tok/s at 32K, 99.09 tok/s at 128K.

The average time per pass was 29.921644 seconds. The change from 101.55 tok/s saved 0.271 seconds per pass. The 105 tok/s target would require another 0.722 seconds, or roughly 615 μs per step at the same acceptance rate. Comparing the mean duration of each step across both prompt orders, 1,092 of the 1,173 steps were faster than before. The median saving was 158.4 μs.

### Correctness

Both passes matched the 3,072 ordinary tokens, 1,173 verification calls and 4,248 projected rows. The last two figures come from the draft records. I checked every group length against the actual delivery times. The independent four conversations took 17.664434 seconds (115.94 tok/s). They matched all 2,052 tokens and the 649 predicted groups. These conversations are excluded from the six-prompt timing.

The 112 quality cases covered 64 direct JSON, eight high-effort JSON, 20 direct maths and 20 high-effort maths requests. All 4,491 output tokens matched ordinary v2026.12.5, including its errors. Four separate comparisons against the same reference matched all 476 committed FP32 score vectors. Each has 248,320 entries, totalling 118,200,320 scores. Those tests are evidence for the checked inputs and decoding settings only.

### Reproducing the worker

The worker is based on `f9e946e510394565c47e8d0bbc15dbb6af940935` with the additions in `fast45.patch`. Relative to the 101.55 build, the changes are `GC_WAVE=1`, `GC_PC_POLICY=5`, `GC_RESIDUAL=1` and `GC_JOINT=1`, with reader settings `48 1049276 6 6 1536 64 1536 64`. The draft weights, projection, width policy, greedy sampling, target and actual prompt IDs are unchanged.

| Lab file | SHA-256 |
| --- | --- |
| `binaries/fast45` | `1adcb392388a8456079c1af8c1fb348ba78e3ad68fa2eb7fb6bb02f3fa73f63b` |
| `fast45.patch` | `b2389ba6f3dbf1998bdeb7e287cded7ddbaf7029054418deebfad96d8bba2f3a` |
| `checkpoint45.sha256` | `133798ae467ebcafbf1c4fa315753521f126355a16d8d01c5db765a44bd39aaf` |

The complete plan is `plans/r45.json`. In the January workspace, run `python3 -B bundle45.py` and `sha256sum -c checkpoint45.sha256` to check the results. `compare45.py` compares each step with the preceding build. No new release or installation was made.

## Trying the alternative draft weights on more prompts

The proposed quantisation change on the released draft saved time on the six speed inputs in the earlier replay. I combined the same activation-based weighting with blends of the draft checkpoints to see if the gain held up more broadly. I evaluated the two existing verification rules. The recorded target inputs stayed fixed.

For this check I used the 48 development prompts, the six speed prompts and the four extra conversations. The activation statistics used to convert weights include all 48 development prompts. I treated them as development data throughout. The original weights reproduced the earlier draft decisions **byte for byte** on 9,168 development positions and the other 5,129 positions including warmup.

The table reports changes to estimated elapsed time in milliseconds against the released draft with policy 1, using the median costs by context and verification width from the 102.55 forward pass. A negative number saves time. The four extra conversations are split to show how one repetitive tool example affects the totals. A reader should not interpret this table as a new throughput measurement.

| Draft and policy | 48 development | Six speed | Chat, reasoning, code | Tools |
| --- | ---: | ---: | ---: | ---: |
| Released, 2 | −230 | +21 | −3 | +12 |
| Released, mean-square weights, 1 | −109 | −153 | −6 | +271 |
| Three-way, 2 | −133 | −85 | −32 | −1,558 |
| Four-way, 2 | −504 | −81 | +16 | −1,611 |
| Three-way, mean-square weights, 1 | −133 | +54 | −48 | −1,657 |
| Three-way, root-mean-square weights, 1 | +379 | −89 | +51 | −1,612 |
| Four-way, mean-square weights, 2 | −421 | +117 | −2 | −1,662 |
| Equal parts released and stage 2, mean-square weights, 2 | +73 | +88 | −23 | −1,561 |
| 60% released and 20% each Inco AI and DBlaze, mean-square weights, 1 | +20 | +187 | +56 | −1,173 |
| 75% released and 25% stage 2, mean-square weights, 2 | +17 | +126 | +16 | −797 |

None of the new weighted blends showed convincing gains across workloads. The unweighted three-way blend with policy 2 still merits investigation for repetitive tasks. The gain on each of the other groups was under 0.3%. I kept the original weights for testing the verifier.

See `blends50.py`, `mix50.log`, `sub50.py`, `alt50`, `alt50.out` and `test50.py`. Both policies and every combination are in the full replay output. The new packs are local experiments only.

## Rechecking how many bits the vocabulary screen needs

I estimated the cost of replacing some of the four-bit values in the target screen with three-bit values. The difference from the previous test was a tighter bound. If a positive weight scales the squared error for each channel, the reciprocal weight can scale the squared input. The product of those two vector norms still bounds the error. I kept the smallest of three such bounds per row.

I inferred query vectors from the previous FP32 score recording, used the first 189 vectors to estimate channel scales and sampled 112 later vectors. The largest error in reconstructing the checked score sample had to stay under 0.002. For each of 13 configurations, every upper bound covered its recorded score to within 0.001. These checks are a cost study on inferred inputs. They cannot establish exact arithmetic in an implementation.

The table reports an optimistic lower estimate of memory traffic in decimal MB for a batch of four. It uses the actual winning score as the cutoff. It assumes each needed target row or tile need only be read once across all four positions. For mixed precision the selected blocks are those with the largest product of weight scale and estimated activation size. The estimates omit the cost of encoding that choice, storing extra bounds and decoding the format.

| Four-bit blocks out of 64 | Bound | Screen MB | Extra MB for individual rows | Extra MB for groups of 16 |
| --- | --- | ---: | ---: | ---: |
| 64 | Original | 290.04 | 3.88 | 29.34 |
| 64 | Weighted | 290.04 | 3.10 | 25.16 |
| 48 | Weighted | 274.15 | 9.55 | 42.21 |
| 32 | Weighted | 258.25 | 23.06 | 62.69 |
| 16 | Weighted | 242.36 | 41.88 | 102.60 |
| 0 | Weighted | 226.47 | 76.04 | 177.35 |

With the current grouping into tiles of 16, even the most favourable mixed format saves little. Scoring exact rows individually deserves a separate test. I retained the four-bit screen. Reproduction is in `scope51.py`, `scope51.log`, `rcand.py` and `offline/v_test.npy`.

## Testing memory reads with a larger working set

The down projection of the routed experts reads a different set of weights from one layer to the next. With a short loop over 12 recorded patterns, streaming the Q8 weights and scales looked worth 263 μs per step. A larger run over 60 layers reversed that result. The dense projection tests showed a similar effect. I repeated those with 45 matrices. The following times are per layer in μs, weighted by the 1,173 step widths.

| Matrix and input → output | Short control | Short alternate | Larger control | Larger alternate |
| --- | ---: | ---: | ---: | ---: |
| Expert down | 88.336 | 81.772 | 88.054 | 88.595 |
| Dense 2,048 → 8,192 | 80.490 | 66.877 | 79.774 | 79.689 |
| Dense 2,048 → 4,096 | 43.159 | 32.715 | 41.735 | 41.977 |
| Dense 4,096 → 2,048 | 43.101 | 32.803 | 42.665 | 42.467 |

The expert gate and up projection did improve. I compared 38 alternatives with the 512-thread path that the serving profile actually selects. A preliminary 256-thread baseline was too slow to serve as a fair comparison. The selected kernel keeps 512 threads, uses a fixed 2,048 → 512 layout and works on four columns and four unrolled rows at a time. The extracted implementation took 168.983 μs against 171.563 μs per layer. Its quantised output also matched.

### Checking both changes in the worker

Each of seven processes ran the same two short inputs three times at 192 tokens. I kept the first pass separately to show startup variation. The two warm passes were aligned by token offsets across 148 steps. The first and last processes ran with both switches off. A positive saving is relative to the average of all four warm control passes.

| Gate / down switches | First pass s | Warm mean s | Mean saving μs | Median saving μs | Width 1–3 μs | Width 4–8 μs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 / 0 | 5.046212 | 3.605427 | −7.6 | 2.1 | −15.0 | 4.5 |
| 1 / 1 | 3.643206 | 3.598427 | 39.7 | 56.1 | 81.2 | −28.6 |
| 1 / 0 | 3.716987 | 3.592824 | 77.5 | 66.3 | 62.6 | 102.1 |
| 2 / 0 | 3.657982 | 3.593441 | 73.4 | 68.1 | 57.7 | 99.1 |
| 0 / 1 | 3.648067 | 3.604666 | −2.5 | 6.0 | 29.3 | −54.7 |
| 1 / 2 | 3.658029 | 3.593700 | 71.6 | 82.3 | 70.7 | 73.2 |
| 0 / 0 | 3.649606 | 3.603172 | 7.6 | −2.1 | 15.0 | −4.5 |

All 42 responses matched, including the first pass with a 1.32 s gap. Gate 1 uses the fixed layout with regular loads. Gate 2 adds streaming reads. Down 1 enables streaming at all widths, down 2 only at widths 1 to 3. On this evidence I kept gate 1 with the original down projection. It won 128 of the 148 paired steps. The small differences between the three leading combinations do not establish which one is fastest in general.

The synthetic inputs are for testing kernel choices. Only the worker comparisons used model prompts. Reproduction starts with `dn49.py`, `core54.py`, `larger56.py`, `cols53.py`, `gu52.py`, `gu57.py` and `gu58.py`. Use `gu52b.log` for the 512-thread reference. The worker plan and recorded results are `ab58.py`, `plans/ab58.json`, `ab58.out` and `tab58.py`.

## Does the previous guess help pick the next width?

The verifier already tracks how many tokens it produced recently. I also tested a short history of the errors in the draft's predictions. The rule could see the accepted tokens, the previous tree and where the previous guess stopped. For instance, if the previous tree contained a correct guess that was left out of the verified subset, the new rule could reward the next proposal when both trees agreed. The policy never used future outcomes.

I tried 5,184 variations and replayed the current control. Sixty alternatives saved estimated time on both fitting and validation prompts under both cost estimates. Just nine also saved time on the six speed inputs and the other four conversations under both sets of prices.

The choice based on the 36 fitting prompts and 12 validation prompts, with a penalty for variation across prompts, gave a saving of **0.006%** on the six with the current costs. The most attractive result on the six alone, 0.743%, actually cost 0.121% on fitting and 0.273% on validation. I kept the original policy.

This is an offline comparison with `offline/rep35.dat`, `memory59.cpp`, `rep59.log`, `t59.py` and `t59.log`. The control reproduced the number of verification calls and rows in each group.

## Comparing reads in the two vocabulary paths and in the draft

The target must still find its winner from all 248,320 rows. The new first pass uses two waves per block and asks the compiler for streaming reads of both the weight and scale. The down and up projections used for the residuals and the Q4 draft calculations were separate experiments.

| Kernel and screening condition | Control μs | Alternative μs | Decision |
| --- | ---: | ---: | --- |
| Residual projections together, per call | 32.741 | 32.720 | Keep original |
| Target upper nibbles, repeated matrix | 1,366.432 | 1,328.810 | Check with other traffic first |
| Target upper nibbles, after reading another 128 MiB | 1,368.027 | 1,340.356 | Test in worker |
| Q4 projections in draft, weighted total | 847.88 | 763.90 | Replay separately |

The residual test covered 42 alternatives and a control at widths 1 to 8. I tried reducing several rows in parallel as well as changing the cache hints. All matched, but saving 0.021 μs across 81 calls would only recover 1.7 μs in a step. I left the previous code in place. The target test used 23 alternatives and a control, then repeated the comparison with intervening memory traffic outside the timed interval. All the target tests also matched.

### The advantage in the draft was smaller than the projection timings suggested

I tested 42 configurations on each of 11 shapes. The best overall kept the existing one-wave group, a single output row per wave and an unroll factor of two. It streamed the packed weight words and loaded scales normally. I tested the result with the real Q4 draft over the same 5,129 saved positions in each run.

| Run | Setting | Recorded draft time, ms |
| --- | --- | ---: |
| 1 | Original | 7,386.4 |
| 2 | Streaming weights | 7,274.0 |
| 3 | Streaming weights | 7,219.0 |
| 4 | Original | 7,381.9 |

The four output files matched the previous draft byte for byte. The mean saving was **26.8 μs per step** on the real draft. I used this estimate when deciding what to test. The totals exclude transfers to the host. A launch attempt between the first two runs failed the low GPU utilisation check before any test ran. The guard stayed in place for the retry and all four recordings.

Use `streams61.py`, `s61a.log`, `v55.py`, `v55b.log`, `v60.py`, `v60a.log` and `head62.py` for the first two tests. For the draft, use `draft63.py`, `dg63tab.py`, `dg63a.log`, `draft64.py` and `rtest64` with the order `1 12 22 11`. The draft uses `GC_DOT=2`, the target `GC_HEAD_READ=1`.

## Full worker with the revised gate, vocabulary scan and draft reads

This build measured **102.88 tok/s** on the combined six-prompt trial, 14.1% above the 90.17 tok/s checkpoint. The two workers started separately with identical settings. Each generated 512 tokens for every prompt. The total rate counts all 6,132 intervals from the first output token to the last of each answer, including interruptions. Prefill is excluded.

| Prompt | Forward, s | Reverse, s | Combined tok/s |
| --- | ---: | ---: | ---: |
| Prose 4K | 6.150715 | 6.131333 | 83.211 |
| Code 4K | 3.169425 | 3.210044 | 160.201 |
| Prose 32K | 6.476384 | 6.485509 | 78.847 |
| Code 32K | 3.692738 | 3.736322 | 137.568 |
| Prose 128K | 6.305774 | 6.223317 | 81.570 |
| Code 128K | 3.989345 | 4.034268 | 127.374 |
| All six | 29.784382 | 29.820792 | **102.877** |

In order the rates were 102.9399 tok/s and 102.8142 tok/s. The longest gaps were 50.28 ms and 81.43 ms. Each pass had 1173 verification steps.
The averages by context length were 109.53 tok/s at 4K, 100.24 tok/s at 32K, 99.45 tok/s at 128K.

The average time per pass was 29.802587 seconds. The saving relative to 102.47 tok/s was 0.119 seconds. The 105 tok/s target requires saving 0.603 seconds per pass or roughly 514 μs per step at unchanged acceptance. I compared the mean time per step over both orders. Of 1,173 matched steps, 988 were faster with the new build. The median saving was 85.5 μs.

### Exactness checks

Both orders reproduced the 3,072 ordinary tokens per pass. The actual group lengths matched all 1,173 recorded verification calls and the corresponding 4,248 rows in each order. Four further conversations outside the timing set took 17.601878 seconds (116.35 tok/s), with all 2,052 tokens and 649 groups matching.

The outputs on 112 quality cases matched all 4,491 ordinary v2026.12.5 token IDs, including the errors. Four separate tests of committed scores matched all 476 FP32 vectors with 248,320 entries each. This supports equivalence on the tested inputs and greedy settings. The comparison does not imply a quality gain or equivalence to every other backend.

### Reproducing this build

The binary was built from `f9e946e510394565c47e8d0bbc15dbb6af940935` with `dt64.patch`. The differences from `fast45` are `GC_GATE_READ=1`, `GC_DOT=2` and `GC_HEAD_READ=1`. The reader schedule, draft weights, projection, policy and target stayed the same.

| Lab file | SHA-256 |
| --- | --- |
| `binaries/dt64` | `de3c8780dff8bd23a6aba25bc694c651d96145bd2c4d3e19550862dfa6b173f1` |
| `dt64.patch` | `4db17e1269ad3aa27ac5e9ab3e19bba315ef12ed86939ccfe7fe6b1aab2dfe8d` |
| `checkpoint64.sha256` | `3016431c3eb40f039174e7e0e22bd4d0adfb5d890fb6525b0013440d1fa8b690` |

The plan is `plans/r64.json`. From the January lab directory, `python3 -B bundle-next.py r64 r45` and `sha256sum -c checkpoint64.sha256` verify the data and the comparison against the previous build. This test did not change the live release.

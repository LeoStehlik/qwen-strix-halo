# Read-ahead and proposal scoring

[Study](../README.md) · [Experiment index](README.md) · [Run plans](plans.jsonl) · [Timing records](timing.jsonl)

These are the observations in the order they were made on 1 January 2027. In these notes “the release” means v2026.12.6 unless stated otherwise. The paths, plan names and build IDs identify experiments on Tiercel. Use the [public replay instructions](../REPLAY.md) in a fresh checkout. Some observations concern variants that were rejected.

## Reading the next weights during verification

The processor has room to read more data while it is applying the recurrent state or combining projection outputs. I tried using those intervals to bring the next read-only weights into cache. The reader runs beside the existing verification graph. It has no writers into the model, no role in token selection and a timeout. The verifier never waits for a signal from the reader. A missed signal wastes a chance to warm the cache.

I first measured the stages with four markers per layer. Launching the reader inside the same graph could leave it waiting until its timeout. Launching on a separate high-priority HIP stream worked with a small number of workgroups. The first and last controls included the same timing instructions as the tests. The last control makes a more conservative comparison because the first run also paid for graph preparation.

| Diagnostic with 192 tokens per prompt | Seconds for 382 intervals | Pooled tok/s |
| --- | ---: | ---: |
| Reader off, first | 4.337575 | 88.07 |
| Read output projections, feed-forward hyper-connections, router and shared weights | 4.117108 | 92.78 |
| Also read attention inputs and part of the next layer | 4.107510 | 93.00 |
| More independent workgroups, 28 | 4.353773 | 87.74 |
| Reader off, last | 4.184914 | 91.28 |

The 160 extra launches per step made this an expensive way to signal progress. I moved the signals into existing Q8 projections. An additional projection near the start of the network could send a repeated stage number out of order. The first version stopped after two stages. The next one uses a monotonically increasing counter and groups several waves into each workgroup.

| Diagnostic with 128 tokens per prompt | Workgroups | Seconds for 254 intervals | Pooled tok/s |
| --- | ---: | ---: | ---: |
| 24 waves, first | 24 | 2.790326 | 91.03 |
| 48 waves | 12 | 2.655406 | 95.65 |
| 80 waves | 10 | 2.679433 | 94.80 |
| 32 waves | 16 | 2.655257 | 95.66 |
| Reader off, last | 0 | 2.728187 | 93.10 |

For the first full test I took the smaller of the two nearly equal configurations, stopped after the last useful stage and removed the per-step diagnostic copies. The extra queue and termination logic are experimental. A production version needs safe handling of graph replay, teardown, worker lifetime, timeout and unsupported shapes. None of these short diagnostics measure six-prompt or live Discord performance.

On Tiercel, the short controls are under `fast/runs/shortq/3-reader1`, `fast/runs/rd3` and `fast/runs/rd4`. The prototype patches `reader1.patch` through `reader4.patch` refer to [the released source](https://github.com/LeoStehlik/goldcrest/commit/f9e946e510394565c47e8d0bbc15dbb6af940935).

## First six-prompt reader test on Tiercel

Each test started a new worker, warmed up with 16 tokens, disabled the conversation cache and used the [same six fixed inputs and client](https://github.com/LeoStehlik/goldcrest/blob/v2026.12.6/tools/tiercel/bench_decode.py). All three matched the 3,072 ordinary output IDs. Every interval counts, including the first arm’s 140.6 ms pause. The cases ran in the same order as the published pass. The table follows the order of the three workers.

| Worker | Output groups | Decode seconds | Pooled tok/s | Longest group, ms |
| --- | ---: | ---: | ---: | ---: |
| Reader with the released draft | 1,186 | 33.395090 | 91.81 | 140.62 |
| Reader with Inco AI | 1,137 | 33.591780 | 91.27 | 97.20 |
| Released binary | 1,186 | 34.014295 | 90.14 | 54.88 |

| Input tokens | Task | Original draft, tok/s | Inco AI, tok/s | Release, tok/s |
| ---: | --- | ---: | ---: | ---: |
| 3,669 | prose | 72.37 | 71.85 | 71.97 |
| 5,079 | code | 146.08 | 150.66 | 142.95 |
| 31,269 | prose | 69.71 | 68.47 | 67.93 |
| 43,441 | code | 123.98 | 127.15 | 121.39 |
| 126,126 | prose | 72.65 | 71.39 | 70.85 |
| 175,533 | code | 117.47 | 114.89 | 116.26 |

The first worker took 0.619 seconds less than the control. Group the gaps at pauses over 5 ms, as in the [December replay](https://github.com/LeoStehlik/qwen-strix-halo/tree/f4b6a33fcb8318c227f226261af75abe40bc3c4a/experiments/goldcrest-qwen4-2026-12-31/policy). The original pack and control reproduced all 1,186 published group lengths. The reader was faster on 1,147 of those pairs. The median paired time difference was -0.729 ms. This method checks the delivery pattern. It cannot establish exact verification widths. The first run beat both the earlier 91.56 forced-continuation and 91.62 natural-stop Gufo recordings by less than 0.3 tok/s. The engines returned different text and used different clients. Gufo’s earlier repeated run varied substantially more than this difference.

The [Inco AI draft](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2/tree/c57d1bbcaafd9d1f76926faeec721d46328d4272) used the same target, tap points, draft vocabulary and pack format. Fewer groups did not make the run faster. It needed 49 fewer groups, but the average group cost increased from 28.16 to 29.54 ms. The two shorter coding cases improved. All three prose cases cost more. The remaining distance from the first test to 100 tok/s is 2.735 s and to 105 tok/s is 4.195 s. Single passes are exploratory. Some draft weight downloads ran in the background. The deployed service and the published figure remain unchanged.

On Tiercel, `fast/runs/full1` holds the three launches and timestamps. From the lab run `ONE=1 python3 -B timelog.py published runs/full1/*-*` after loading the environment. The prototype SHA-256 is `dc226a9efc68a08eb29c0198ab0f3d6cab4f5c558bcc8571670a7d19afff9708`. The comparison executable matches the released binary by digest. The packed candidate used the project’s Q4_0 and Q4 selector converter. Its SHA-256 is `6c783393d76cbcc15551bfb374c65b814a49d41d181b92d41723b3016cc2d980`.

## Replaying the draft before changing the target

I took the target model's hidden states at 5,114 positions on Tiercel. These cover the six speed inputs and four different examples of chat, reasoning, code and tool use. The target ran one token at a time. Every response matched ordinary decoding. The small standalone draft runner reproduced the original candidate IDs, scores, conditional choices and trees byte for byte, including warmup. The replay then reconstructed all 1,186 verification groups on the six speed inputs with the original policy.

The times below are **estimates**. I priced a verification width of one through eight at 20.90, 23.75, 26.35, 29.25, 31.35, 34.20, 35.80 and 38.20 ms. The two measured six-input totals above give a cross-check. Estimated times were 0.33 and 0.16 s shorter than those observations. No fitted cost accounts for all pauses, differences in context or the particular experts selected. The last column is part of the four-example total.

| Q4_0 draft with Q4 selector | Groups on six | Rows on six | Six inputs, s | Other four, s | Tools alone, s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Goldcrest 2026.12.6 pack | 1,186 | 4,324 | 33.06 | 20.16 | 5.04 |
| [Inco AI](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2/tree/c57d1bbcaafd9d1f76926faeec721d46328d4272) | 1,137 | 4,842 | 33.43 | 19.36 | 4.28 |
| [Universal stage 1](https://huggingface.co/KyokoTanaami/Universal-Qwen4-35B-A3B-DFlash2/tree/db1dc8bc3b92aceb7aba106a2013310b9550bd63) | 1,155 | 4,975 | 34.08 | 18.18 | 2.93 |
| [Dari AI Agent](https://huggingface.co/dari-ai/Qwen4-35B-A3B-DFlash2-Agent/tree/3c4b6387b3e90fd0bf0cf4b1fbb0a6ae4d26d8f9) | 1,277 | 4,000 | 33.93 | 18.11 | 2.88 |
| [DBlaze](https://huggingface.co/nxtlvltech/DBlaze-FT-Qwen4-35B-A3B/tree/4f54d2e66098c7875f8a507e6e45e29dc35318e8) | 1,172 | 4,660 | 33.62 | 18.00 | 2.86 |

The original draft remains the choice for the speed test. The potential gain with tools rests on one example. Before considering a different draft for real calls, we would need varied held-out schemas, responses and end-to-end timings.

On the released pack, changing the selector weight from 0.75 to 0.5 and temperature from 1 to 1.5 raised estimated six-input time to 33.90 s. This isolates those two changes on the eight-row Halo implementation. It does not measure the upstream CUDA decoder. Searching 900 combinations saved less than 0.2% on these six inputs even with hindsight. I kept the original settings.

## Repeating the six inputs and checking ordinary decoding

With the reader and original draft, the second run took 33.314662 s across 3,066 output intervals, or **92.03 tok/s**. The longest interval was 107.07 ms. The two complete runs together reached **91.92 tok/s**. Pooled throughput was 2.0% above the 90.14 control in this lab. With 1,186 verification steps in both runs, another 2.24 ms per step would bring the second run to 100 tok/s. Reaching 105 requires about 3.47 ms per step.

| Second pass | 4K | 32K | 128K |
| --- | ---: | ---: | ---: |
| Prose, tok/s | 74.18 | 69.91 | 72.19 |
| Code, tok/s | 143.82 | 123.58 | 117.46 |

The second pass reproduced the 3,072 ordinary IDs. The separate quality check matched each response and length in all 64 direct JSON, eight high-effort JSON, 20 direct maths and 20 high-effort maths cases. This accounts for all 4,491 generated tokens. Any original mistakes stayed in the replies.

For a separate diagnostic at 8,192 context capacity I checked 476 decisions in prose, code, tools and maths, following only the committed branches. All 118,200,320 FP32 scores matched ordinary v2026.12.5 bit for bit. This diagnostic writes full logits. It does not time the bounded output head used for the speed test. I corrected a comparison in the first test driver that did not assign the expected digest when a 92-token answer ended before its 128-token cap. The hash already agreed on that attempt. I ran the whole check again with the corrected driver.

The lab record is `fast/runs/audit2` on Tiercel, with `proofmatch.py` and `qascan.py` in its parent lab. The reader remains experimental. The published 90.17 video still refers to v2026.12.6.

## Reading across layers and sharing draft scores

A short trace of the release and the first reader covered 116 corresponding steps at the same widths. Five steps in each run included more than four milliseconds before the target, at the same positions. I separated them for the following breakdown. On the other 111 steps, the reader saved about 685 µs per step. The time between the end of the second hyper-connection and the start of the routed experts dropped by about 638 µs. The hyper-connection itself took about 232 µs longer. This trade-off suggested giving the two reads different priorities.

I added a signal as each layer finishes its groups of expert outputs. I tried different lead times, orders and amounts of data on short pairs of 128 and 192 tokens. The selected reader starts when six active down-projection groups remain. It reads the next attention up matrix, then part of the gates or keys and values. It retains the output and shared-expert reads. For the 128-token pair it took 2.619 s for 254 intervals. The two warm controls with the previous selection in that worker took 2.657 and 2.644 s. Those controls also have the new signalling code.

I also combined two uses of the same draft calculation. One codebook lookup now supplies both the linear draft and the branch ranking. The two selectors still use their respective weights and comparison rules. On the stored 5,114 positions plus 15 warmup positions, the records of candidate IDs, scores, selected tokens, parents, depths, ancestry, reach probabilities, tail values and quantized inputs matched byte for byte. The independent GPU draft timer fell from 9.939 to 9.498 s for those 5,129 positions in one comparison. These times exclude the target model.

| Complete test with both changes | 4K | 32K | 128K |
| --- | ---: | ---: | ---: |
| Prose, tok/s | 75.03 | 70.29 | 73.11 |
| Code, tok/s | 147.07 | 124.74 | 118.26 |

This worker took **32.961990 s for 3,066 intervals, or 93.02 tok/s**. The longest output gap was 53.0 ms. Every 512-token answer and the sizes of all 1,186 output groups matched the release. All pauses count here. This is a first six-prompt observation of the combination. It cannot separate how much each change contributed.

I also tried using older draft scores to adjust a new proposal where the two predictions overlapped. Across 224 combinations, even the best estimate in hindsight saved just 0.25% on the six inputs and cost 0.03% on the four others. The best on those other four saved 0.02% on the six. I kept no such change.

The Tiercel lab records are `fast/runs/rx5`, `fast/runs/rd6` and `fast/runs/pickfull`. The patch `pick7.patch` includes experimental switches. Reproducing the full pass requires `GC_READER=1`, `GC_PICK=1` and `32 156 6 2` in `read.cfg` for this worker. The standalone draft records both hash to `24abf9b3d28f821e70a0d9f25cc1316f58dadbaf583a622d2b542673a559ab7a`. None of these builds have been deployed.

## Reading keys and values together in the attention kernel

I kept the INT8 key and value cache, FP32 accumulation and the original order of the dot products. The new kernel fetches keys and values together. The workgroup stores the packed values and scales in shared memory while it scores the keys. Each thread then folds four adjacent columns into two heads in the original cell order. This removes a second sequence of reads from the KV cache. The router and selected context stay unchanged.

I compared the complete scratch outputs, including partial sums, maxima and untouched buffer regions. Tests covered one to eight queries in both orders across six synthetic banks. They included short, empty, full and partially masked chunks and nonsequential page mappings. All 24 candidate layouts in the second screen matched the original buffers. I added an explicit skip for missing cells to the worker version and tested it again. The table gives microseconds per layer. Each cell averages the median of seven GPU timings in each test order.

| Kernel | Width 1 | Width 3 | Width 5 | Width 8 | Weighted mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| Released INT8 attention | 26.03 | 67.33 | 104.25 | 159.87 | 81.30 |
| Four columns, two heads, zero fill | 14.84 | 39.51 | 62.92 | 91.42 | 46.11 |
| With explicit skip on missing cells | 16.11 | 46.56 | 72.95 | 106.90 | 54.13 |

Weighting by the released verification widths and multiplying by ten attention layers and 1,186 steps suggests 0.322 s saved by the version with the explicit skip. In a separate complete run, elapsed decode time fell by 0.334 s, from 32.961990 to **32.628046 s**. This run reached **93.97 tok/s** with every pause included. The longest output gap was 53.23 ms.

| First pass with the revised attention kernel | 4K | 32K | 128K |
| --- | ---: | ---: | ---: |
| Prose, tok/s | 75.36 | 71.19 | 74.03 |
| Code, tok/s | 147.56 | 126.38 | 119.92 |

The 3,072 output IDs and the sizes of all 1,186 groups matched. In the separate diagnostic all 476 committed score vectors matched ordinary v2026.12.5 exactly, including all 248,320 FP32 values per vector. All 112 graded replies and their lengths matched, or 4,491 generated tokens. These results cover the tested prompts only. They do not establish parity with upstream Strata or an improvement in the error rate.

The local reproduction uses Tiercel, Goldcrest v2026.12.6 and `fast/qs8.patch`, with `GC_Q8=1` added to the settings for the 93.02 test. Records are `fast/q8vt1.log`, `fast/runs/qs8` and the matching plan `fast/plans/qs8.json`. The experimental worker digest is `a0d23d0c15e514488060197e10879d7f99b7b494f098dda4d7903c892b7982b3`.

## What overlapping the draft changed

For a speculative step, the target updates the recurrent state for the accepted tokens. The next draft can read the hidden states independently. A smaller replay grid can leave space for the draft, although both workloads still have to read memory.

I kept the same Q8 target, draft, reader, selector and attention code for all rows below. Attention here uses the version that stages a complete unmasked chunk separately. The table shows two 4K prompts with 224 tokens each, 446 timed intervals and 176 verification steps. Each row is a new worker. The second pass repeats the same prompts in that worker. Both output hashes and the sequence of accepted lengths matched at every pass. The times include all pauses.

| Scheduling change | First pass in seconds | Warm pass in seconds |
| --- | ---: | ---: |
| Control before | 4.722784 | 4.619679 |
| Raise draft priority | 4.689584 | 4.621250 |
| Raise priority and limit replay to eight workgroups | 4.693889 | 4.612634 |
| Eight hardware queues and eight replay workgroups | 5.375459 | 4.639379 |
| Eight hardware queues | 4.725741 | 4.622384 |
| Control after | 4.680476 | 4.612420 |

In separate 144-token traces, the first draft matrix multiplication started before the end of replay in 77 of 89 eligible steps with high draft priority and the smaller grid. With the larger queue limit and the same grid, this happened in zero of 89. The median replay itself grew from 548 to 1,087 µs during overlap. The best timed variant took essentially the same time as the faster control. I kept the original schedule.

I also moved the gate projection to overlap the recurrent calculation and waited for its result just before normalization. On the two warm 192-token pairs with the reader enabled for output weights, that added 118 and 157 µs per step at the median relative to the average of the two controls. Delaying only the wait made little difference. I removed both changes.

## Does a better confidence estimate speed up the draft?

I wrote 48 new prompts covering narrative and explanatory prose, code, reasoning and structured output. I captured the original model’s greedy continuations for 384 tokens each, including the draft scores at 6,393 decision points. Training and validation use separate prompts. I reserved every fourth prompt starting with number four for validation. The six speed inputs and the four other tasks stayed outside both sets.

At each candidate depth I used the correct previous token while that path still existed. The next token can be one of the 16 candidates or fall outside the list. The correction adjusts only those probabilities. It leaves all model weights untouched. The loss is the mean negative log probability of the observed outcome on 7,042 validation rows. Lower is better.

| Estimate | Validation loss | First choice correct | Average confidence of first choice |
| --- | ---: | ---: | ---: |
| Existing draft | 1.0810 | 61.43% | 67.12% |
| Linear adjustment for depth and scores | 1.0082 | 61.47% | 61.23% |
| Also use agreement, rank and repetition | 0.9914 | 61.46% | 61.41% |
| Also use statistics of the next draft position | 0.9917 | 61.49% | 61.20% |

The third row had the best validation loss. In a separate replay on the ten fixed sequences, the correction made the tree more cautious. It asked for 4,060 target rows instead of 4,324 on the speed inputs. It needed 1,228 rounds instead of 1,186 to cover the same tokens. Under the same cost estimates used for draft comparison, that moved the six inputs from 33.062 to 33.168 seconds and the four others from 20.163 to 20.278 seconds. These estimates omit the cost of calculating the extra features.

I kept the released choice of draft probabilities. Calibration reduced overconfidence, but choosing the right token more often would be more useful here. The draft accuracy percentages describe guesses before verification. They do not measure answer quality.

## Two small changes bring the six prompts to 94.18 tok/s

The attention kernel now batches the same dot products more efficiently. Using the frequency of each verification width in the six prompts, the standalone cost per call fell from 79.27 µs on the released code to 52.44 µs on the first revision and 44.96 µs on the next. Those figures are kernel times. The measurements below include generating the full answers.

For the next change I tried 20 ways to run the down projection in the residual stream. I compared the intermediate values and final outputs across eight widths and 32 sets of weights, running the variants in both orders. Staging the 1,024 FP32 input values once per workgroup saved time at widths one through four. It cost time at the larger widths, which still use the original kernel.

I ran four fresh workers on Tiercel in the order shown. All four included the new attention kernel. Each generated 512 tokens for each of the same six prompts, with all 3,066 timed intervals included. Each matched the ordinary output and the same 1,186 verification groups. All four used the same target, draft and selection policy.

| Run | Small-width projection | Decode time, s | Combined tok/s | Longest pause, ms |
| --- | --- | ---: | ---: | ---: |
| 1 | Original | 32.690 | 93.79 | 130.3 |
| 2 | Revised | 32.613 | 94.01 | 142.4 |
| 3 | Revised | 32.497 | 94.35 | 104.9 |
| 4 | Original | 32.521 | 94.28 | 54.5 |

Pooling elapsed time gives **94.18 tok/s** with the revised projection and **94.03** without it. The difference is small relative to whole-run variation. In the paired comparison, 743 of 822 eligible groups got quicker, versus 166 of 364 groups at the wider settings. The median time saved was 112, 151, 195 and 130 µs at widths one, two, three and four respectively.

The two revised runs together delivered 73.77 tok/s on prose and 130.21 on code. By context the figures were 99.25 at 4K, 91.69 at 32K and 91.98 at 128K. The mix matters. These results belong to a laboratory build. The published checkpoint remains 90.17 tok/s.

For the revised build the 112 quality checks matched all 4,491 ordinary output tokens, including the same mistakes. A separate comparison at 476 decisions matched all 118,200,320 FP32 vocabulary scores bit for bit. These checks cover only the tested inputs. The revised build needs another 1.90 seconds off the six-prompt total to reach 100 tok/s and 3.36 seconds for 105.

Reproduction references in the January workspace are `qmore1.log`, `fd1.log`, `fd12.patch` and `runs/dntrial`. Set `GC_Q8=1`, `GC_PICK=1`, `GC_READER=1`, reader settings `32 156 6 2` and toggle `GC_HCDN`. Workers five and six hold the score and quality checks.

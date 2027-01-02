# Qwen3.8 Flash-Next · Goldcrest v2027.1.2

[Linux release](https://github.com/LeoStehlik/goldcrest/releases/tag/v2027.1.2) · [Package checks](RELEASE.md) · [Install and enable fast decoding](https://github.com/LeoStehlik/goldcrest/blob/v2027.1.2/docs/FLASH_NEXT_DECODE.md) · [Reproduce the measurements](REPLAY.md) · [Check the answers](checks/) · [Earlier builds and experiments](lab/)

**On one 128 GB Ryzen AI Max+ 395, Goldcrest averaged 42.966 generated tokens/s, up 27.589% from 33.675 on [Flash-Next R2.2](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/skeptikal-techie-v0.2.34-gfx1151-r2.2).** The change varied by task. Prose reached 32.036 tok/s and code 65.213 tok/s. The fast worker matched ordinary two-pass decoding on all **6,144 generated tokens** in the timed comparison.

This result uses Qwen3.8 Flash-Next UD-Q4_K_XL, Alexey Fateev’s gated workspace adapter, tiled value heads, two passes and greedy decoding on the Radeon 8060S. Run this model with `--fast-decode`. The [Qwen4 release](https://github.com/LeoStehlik/goldcrest/releases/tag/v2027.1.1) uses a separate worker, model and draft projection.

The code addresses three different questions.

- **What does a user gain over R2.2?** The download comparison below keeps the model, prompts, device, memory budget and loading hint fixed. The workers can produce different text.
- **What about identical answers?** Four older replies matched ordinary decoding. On these four paired requests, Goldcrest was 19.720% faster. They were all prose.
- **Did the model make fewer mistakes?** The ordinary and fast workers both passed 67 of 112 focused JSON and arithmetic tasks. They made the same mistakes. These tasks test a narrow part of model behaviour.

## Timing the two downloads

We downloaded the previous release, rebuilt the new engine from the pinned source and confirmed that its executable matched the release worker byte for byte. We rebuilt the model pack and checked the public runtime files. The [input checks](measurements/inputs.json), [machine and model identity](identity.json) and [five runs](measurements/release/) record the inputs to this comparison.

Each worker saw six [speed prompts](https://github.com/JohannesBertens/strix-benchmarks/tree/2b048ecd0f2e9a0936e390e605890e3b55034d17) in both orders. We ran R2.2 forward, Goldcrest in reverse, Goldcrest forward and R2.2 in reverse. Each pass started a fresh worker, used a 16-token warm-up, then separated the requests with an unrelated prompt. The conversation cache stayed off. Every timed input had zero reused tokens. An ordinary worker ran the same prompts with all neural and lookup drafting disabled. We used its answers as the reference.

| Selection | R2.2 tok/s | Goldcrest tok/s | Change | Decode seconds saved |
|---|---:|---:|---:|---:|
| All prompts | 33.675 | 42.966 | +27.589% | 39.375 |
| Forward order | 33.407 | 43.012 | +28.749% | 20.493 |
| Reverse order | 33.947 | 42.920 | +26.431% | 18.882 |
| Prose | 26.818 | 32.036 | +19.459% | 18.623 |
| Code | 45.243 | 65.213 | +44.138% | 20.752 |
| 4K pair | 34.735 | 44.652 | +28.550% | 13.069 |
| 32K pair | 33.152 | 41.963 | +26.577% | 12.945 |
| 128K pair | 33.185 | 42.378 | +27.699% | 13.360 |

The rate divides the count of gaps between output tokens by their total duration. There were 512 generated tokens per request and 511 measured intervals. We retained all 6,132 intervals per arm, including the longest waits. The labels 4K, 32K and 128K come from the benchmark. The largest input contained 175,533 tokens. Each order read 385,117 input tokens.

| Prompt | Input tokens | R2.2 pooled tok/s | Goldcrest forward | Goldcrest reverse | Goldcrest pooled tok/s | Change |
|---|---:|---:|---:|---:|---:|---:|
| `prose_4k` | 3,669 | 27.553 | 33.110 | 33.110 | 33.110 | +20.17% |
| `code_4k` | 5,079 | 46.980 | 67.603 | 69.516 | 68.546 | +45.90% |
| `prose_32k` | 31,269 | 25.948 | 30.870 | 30.869 | 30.869 | +18.97% |
| `code_32k` | 43,441 | 45.895 | 65.622 | 65.385 | 65.503 | +42.72% |
| `prose_128k` | 126,126 | 27.002 | 32.220 | 32.199 | 32.210 | +19.28% |
| `code_128k` | 175,533 | 43.041 | 63.158 | 60.743 | 61.927 | +43.88% |

Goldcrest was faster in 12 of the 12 matched requests. The smallest individual change was +18.945%. Each cell covers two prompt orders at most. A different prompt mix, a longer continuation, a warm chat or a second model using memory can change the rates.

### How long did a user wait?

| Worker | Total to first token, s | Decoding, s | Total request time, s | Prefill tok/s | 99th percentile gap, ms | Longest gap, ms |
|---|---:|---:|---:|---:|---:|---:|
| Flash-Next R2.2 | 1,234.304 | 182.094 | 1,416.427 | 624.387 | 140.468 | 150.240 |
| Goldcrest v2027.1.2 | 1,238.004 | 142.719 | 1,380.729 | 622.491 | 95.658 | 103.881 |

Time through the last `DONE` message fell by 35.698 seconds (2.520%) over the twelve requests. The longer prompts spend much of their time reading the input. This limits the effect of faster generation on total response time. The [latency report](checks/#read-the-release-timings) separates first-token time, generation time and the final wait. It excludes loading weights, HTTP overhead, warm-up and separators.

### What changed inside a round?

Each round verifies proposals and commits one target decision plus any accepted draft prefix. The trace starts after the first token. Our [trace reader](checks/windows.py) checks all 511 remaining positions per prompt and reconciles the acceptance counts with the engine log.

| Worker | Rounds | Accepted drafts | Acceptance | Tokens per round | Elapsed ms per round | Suffix rounds |
|---|---:|---:|---:|---:|---:|---:|
| Flash-Next R2.2 | 2,120 | 4,012 of 6,477 | 61.94% | 2.8925 | 85.893 | 74 |
| Goldcrest v2027.1.2 | 2,120 | 4,012 of 6,042 | 66.40% | 2.8925 | 67.320 | 61 |

The workers took **exactly the same number of rounds** and accepted exactly the same number of tokens. Goldcrest proposed 435 fewer tokens. That explains the higher acceptance percentage. The entire pooled speed ratio (1.27589×) comes from finishing each round faster on average. This measure includes both proposal and verification work, plus time spent returning tokens. Each arm can have its own mix of easy and difficult continuations.

The wait between output tokens reached 100 ms on **495 occasions with R2.2 and 7 with Goldcrest**. The first token is outside this count. View the [window records](measurements/release-windows.jsonl.gz) with `python3 -ISB checks/windows.py`. The [raw timing records](measurements/release/) give every individual gap.

### Comparing identical output

Only four of the twelve R2.2 replies matched the ordinary worker. The 4K and 128K prose replies were identical in both orders. On just those four requests, R2.2 reached 27.275 tok/s and Goldcrest 32.654 tok/s. This subset holds the output fixed. It cannot tell us how fast the old worker would have been on the new code replies.

We used the existing ordinary T2 run (`pureall`) for the token reference. Its six responses also matched the earlier ordinary R2.2 run (`ref22`). Its original automatic cache request is preserved in the records. The four timing runs above used freshly prepared inputs, with the old and new binaries in opposite orders.

### Memory and host settings

We used one client, the native single-GPU worker, 262,144 tokens of context, INT8 KV storage, a prefill chunk of 16,384 tokens, three OpenMP threads and one OpenBLAS thread. Both arms used the same `--ssd-experts` hint. They read the same mmap-backed expert weights on a 128 GB host. The automatic cache held 24,575 experts on R2.2 and all 24,576 on Goldcrest. The ordinary token reference used automatic sizing and held 24,575 experts. The separate score-vector comparisons held all experts resident in both workers.

Across these four benchmark processes, the largest observed GPU translation table allocation was 90.860 GiB. System memory available never fell below 26.368 GiB at a sample. The maximum edge sensor reading was 89.0 °C. These are device and system counters, so they include other activity on the machine. On this unified-memory system adding GPU and host usage together can count the same page twice.

The [raw samples](measurements/resources/) include loading, warm-up, benchmark and shutdown. Sampling used Linux `MemAvailable`, `SwapTotal` minus `SwapFree`, the GPU’s `mem_info_gtt_used` and the hwmon `temp1_input` and `power1_average` counters at roughly 0.28 s intervals. Run `python3 -ISB checks/resources.py` to inspect each process. The [machine record](identity.json) includes the OS, compiler, driver and power settings.

## Did the faster worker change the answers?

We tested three separate properties. The [question sheet](checks/answers.json) defines a grading rule for each task. The [request log](measurements/quality.jsonl) gives the length, grade and digest of each output. For the numerical checks we hash the full vector of 248,320 FP32 target scores at each committed position. Two runs can have the same number of right answers and still produce different tokens. Two identical token streams can also hide numerical differences.

### Graded answers

| Section | Ordinary T2 | Goldcrest fast | Identical answers |
|---|---:|---:|---:|
| Direct JSON | 29/64 | 29/64 | 64/64 |
| High-effort JSON | 6/8 | 6/8 | 8/8 |
| Direct arithmetic | 13/20 | 13/20 | 20/20 |
| High-effort arithmetic | 19/20 | 19/20 | 20/20 |
| Total | 67/112 | 67/112 | 112/112 |

All 10,947 generated token IDs matched. This includes a high-effort answer that repeated until the 4,096-token limit. A user who needs correct JSON still has to check the result. In an earlier control with the unmodified local draft path, 15 answers changed, yet the total stayed at 67. One high-effort JSON task recovered while another became wrong. [Compare the changed questions](checks/#the-same-score-can-hide-different-answers) with `python3 -ISB checks/tasks.py`.

### Full target scores

The table uses ordinary decoding with the same model, prompt history, cache splits and all experts resident. The forced case uses single-row verification in a diagnostic build. Each row represents a distinct check. None of the runs that saved full scores contribute to the speed figure.

| Check | Matched decisions | What the check exercises |
|---|---:|---|
| Forced widths | 354/354 | Single-row through eight-row verification, rejection and acceptance |
| Switching passes | 302/302 | Switching from two passes to one and back in the same process |
| Warm sessions | 1,921/1,921 | Reuse, branching, saving, restoring, cancellation and retry |
| Fixed-seed sampling | 1,792/1,792 | The sampler chose a token below the highest score 166 times |
| Solid-colour images | 404/404 | Eight requests with different pixels and repeated text |
| Prompt boundaries | 60/60 | A 4,097-token prompt with ten different prefix cuts and two cold reads |

The cancellation command travels asynchronously. We check the common prefix up to cancellation, then every token in the retry and continuation. For sessions we also checked the committed recurrent, attention and embedding states. State hashes can flush pending work. These checks cover the instrumented requests. The two timed orders ran without score or state dumps.

Every fast image request identified its colour correctly. A second check sent PNGs through the optional projector and the HTTP server. This is a controlled test of image handling and cache reuse. It says little about difficult images.

The [checks directory](checks/) explains the ordinary, diagnostic and service runs, the [per-position fingerprints](measurements/scores/) and [measured differences](measurements/drift.jsonl). Changing where the prompt is split can change even the ordinary scores. The equality statement applies to the tested prompts under matching conditions on this machine.

## Why the result changed

The two-pass adapter runs layers 16 through 31 twice. It uses 48 recurrent value heads, an embedding width of 2,560 and a different attention layout from Qwen4. The Qwen4 work suggested a shortlist for the draft, a way to avoid copying the recurrent state at each accepted token and a policy for choosing how many tokens to verify. The shapes, recorded draft inputs and verification times all had to come from Flash-Next.

### 1. Make verification width independent of the answer

The first clear failure was ten tokens into the 4K code answer. In the baseline adapter, one through seven rows went through a narrow matrix-vector kernel. At eight rows the adapter switched to BLAS, which grouped the arithmetic differently. Even if a proposed token is rejected, the target score depends on the way the verification batch was evaluated. A speculative window could therefore change an answer.

We held the expert cache and model fixed. In [one worker](lab/patches/r7.patch), the unaligned run (`unfixed`) first differed from ordinary generation at zero-based offset 9. Enabling aligned decode alone (`fixed`) recovered the entire 512-token answer. In a separate forced-width check, the old path changed 23 out of 24 score vectors at width eight. On the final diagnostic build, all 354 scored decisions matched the width-one references across the tested combinations of prompt and width.

A blanket change to all eight-row operations also changed how the worker read a short prompt. We kept the original prompt calculation and placed eight-row decode in its own graph. The one-pass request path has its own check too. An early build reused a graph across the two pass counts. The [pass-switch test](checks/) caught it before the performance comparison.

### 2. Keep the whole vocabulary available to the draft

The old worker copied 106,299 rows of the output head into a separate 289,133,280-byte table. Our first rank-256 projection screened those same rows. It reproduced 4,889 of 4,942 top choices in the initial held-out check, but no amount of re-ranking could recover a token outside that subset.

We switched to a 36,454,400-byte projection over all 248,320 native rows. For each of seven draft positions, a Q4 screen keeps four candidates in each permuted group of 256. We re-score the resulting 3,880 candidates at the original 2,560 dimensions and give the best 16 to DFlash2. The target uses its existing output weights. We did not retrain the model, draft or adapter.

For the comparison below we replayed every possible anchor in 12 held-out prompts, 255 positions apiece. Each variant saw the same committed target history. The **next-token** column counts a correct first proposed token. The [timings](lab/probes/logs/wider.txt) come from a separate replay of complete draft calls. They measure the drafter alone. Scoring the original subset exhaustively took 3.444 ms per call.

| Draft head | Next-token matches out of 3,060 | GPU ms per draft call |
|---|---:|---:|
| Subset screen, four survivors per group | 2,469 | 1.924 and 1.931 |
| Full vocabulary, four survivors per group | 2,599 | 2.172 |
| Full vocabulary with exhaustive scoring | 2,613 | 5.561 |

The full screen predicted 130 more next tokens correctly than the subset screen. Exhaustive scoring of every native row added another 14 matches at more than twice the draft time. The [projection study](projection/) contains the full counts, holdout split, calibration matrix, fitting code and the difference between selecting a high-scoring token and predicting the next target token.

### 3. Spend less time on each group of proposals

We changed the adapter mixer, narrowed the BF16 and recurrent gate launches, combined key and value reads, and specialised the routed Q4_K gate and Q5_1 down projections. The recurrent path records updates while verifying a window and applies only the committed prefix. That removes work when proposals are rejected. The HIP test compares partial commits and flushed state with the eager reference.

The final width rule measures the cost of checking one through eight rows and estimates the conditional probability of each additional hit. It uses those prices and the recent acceptance history within the request to decide when to stop. It changes the number of proposals. The two-pass target still checks them. A manual `--draft-conf` selects a fixed threshold. See the [fit and width sweeps](projection/) and the [short comparisons](lab/).

### 4. Separate the expert cache from the arithmetic

One expert appeared to be missing on a machine that had room for all 24,576. The automatic budget multiplied the integer part of an average expert size by the number of experts. That left 77,017,890,816 bytes for 77,017,907,200 bytes of data. The opt-in worker restores those 16,384 bytes only when the original budget covers them. On tighter budgets it still uses a partial cache.

That difference can matter even if a rounded hit rate displays 100%. In two warm-session requests we found one missed lookup apiece and two changed score vectors. The winning token stayed the same. Asking the ordinary worker to keep all experts resident removed both differences. This is why the numerical comparisons specify actual slots and the boundary between cached and freshly read input.

## What we left out

- **Weight read-ahead.** The instrumented version touched the intended ranges. Several schedules still gave little change in the short end-to-end trials. The release keeps the shared-expert stream and omits the extra reader.
- **Fusing the router and plan.** The standalone mean fell from 8.913 to 6.010 µs. The alternating short-worker comparison went from 47.9446 to 47.8576 tok/s. We kept the original route.
- **A different recurrent reduction.** The standalone operator improved by 10.109%. Across the worker the gain was 0.277%. Eight combinations that also changed the convolution failed exact checks. The [timing tool](lab/probes/times.py) excludes every variant with any failed case.
- **Draft trees and reuse of earlier proposals.** The [experiments](lab/probes/) show the small gains in replay, regressions on some inputs and added state. The release uses a linear draft.

The [lab notebook](lab/) identifies each build. It includes the incomplete runs, [source changes](lab/patches/), [operator tests](lab/probes/) and [profile summaries](measurements/timelines/). Some probes deliberately force wrong guesses or change arithmetic. Use those binaries only for the corresponding experiment.

## Reproduction and scope

- Start with [the command sequence](REPLAY.md). To audit the recorded numbers locally, this directory needs only Python’s standard library. Run `python3 -ISB verify.py`.
- The [engine commit](https://github.com/LeoStehlik/goldcrest/commit/0e4e172a721a56ac6cf45c551e401d8014355257) defines the worker. The [launcher checkout](https://github.com/LeoStehlik/goldcrest/tree/6ec41a2945a1fcb255bcdfe7d52e214d048c8b29) pins that source and contains the release commands used for the benchmark. The [release tag](https://github.com/LeoStehlik/goldcrest/tree/v2027.1.2) includes the installation guide, package script and copies of the timing records.
- The [lab record](lab/) lists the measured binaries and changes relative to the common source. The [projection record](projection/) contains the calibration inputs, holdout split, code to rebuild the table and replay of the width policy. The [probe record](lab/probes/) includes trials we did not ship.
- The [Qwen4 work from 1 January](../goldcrest-qwen4-2027-01-01/) led us to the projection and adaptive verification experiments. Its rates belong to a different target and a different computation. The [earlier Flash-Next work](../../by-model/qwen3.8-flash-next/) explains the choice of adapter, quantisation and value head layout.

These are inference and serving measurements on one machine. We did not retrain the weights. We did not benchmark other GPUs, concurrent throughput, or other Flash-Next model packs in this comparison.

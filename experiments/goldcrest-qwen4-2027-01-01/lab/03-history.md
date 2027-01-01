# Target decisions and conversation state

[Study](../README.md) · [Experiment index](README.md) · [Run plans](plans.jsonl) · [Timing records](timing.jsonl)

These are the observations in the order they were made on 1 January 2027. In these notes “the release” means v2026.12.6 unless stated otherwise. The paths, plan names and build IDs identify experiments on Tiercel. Use the [public replay instructions](../REPLAY.md) in a fresh checkout. Some observations concern variants that were rejected.

## Checking alternative paths in one pass

The earlier recurrent kernel handles a straight line of proposed tokens. A branch needs to save the state of a common ancestor, follow one child and then return to the saved state. For windows of up to eight nodes, two saved states suffice with the existing visit order. I kept them in registers and combined the update, normalization and Q8 conversion. Each value head has its own workgroup.

The device test used 40 sets of states and inputs per width, eight implementations and two test orders. It included chains, stars, balanced and randomly generated trees, both encodings of the visit order, and widths 1 through 8. The saved corrections, FP32 outputs and Q8 bytes all matched the split reference. The weighted time per call fell from 34.47 µs to 20.08 µs with two slots. Specializing the shorter windows to one slot gave 20.00 µs. I kept the simpler two-slot version.

### Repeating the six-prompt trial

Both fresh workers used the 99,624-row projected draft, the revised cost table, the faster full-vocabulary screen, the revised prefetch schedule and the two-slot branch kernel. A small change to how the GPU reads the projected draft rows produced identical recorded decisions across 5,129 positions.

| Input | Forward, s | Reverse, s | Combined tok/s |
| --- | ---: | ---: | ---: |
| Prose 4K | 6.435523 | 6.403334 | 79.602 |
| Code 4K | 3.310996 | 3.300640 | 154.576 |
| Prose 32K | 6.801137 | 6.813804 | 75.065 |
| Code 32K | 3.838047 | 3.888111 | 132.278 |
| Prose 128K | 6.583979 | 6.522911 | 77.974 |
| Code 128K | 4.077242 | 4.121128 | 124.659 |
| All six | 31.046924 | 31.049928 | **98.749** |

The rates were 98.7537 tok/s and 98.7442 tok/s. The longest gaps were 52.06 ms and 46.13 ms. Each pass had 1,174 verification steps.
The averages by context length were 105.09 tok/s at 4K, 95.78 tok/s at 32K, 95.94 tok/s at 128K. The mean time still has to fall by 0.388 seconds for 100 tok/s and 1.848 seconds for 105.

Both passes included the same 236 branching steps and 938 straight steps. The simulator’s predicted advance matched the observed number of tokens on all 1,174 steps in each run, covering 4,265 rows. The two speed passes matched all 6,144 generated tokens. These results include pauses.

### Independent checks

The comparison with ordinary Goldcrest covered 118,200,320 FP32 scores across 476 decisions. Every bit matched on the accepted paths. Exporting the full scores bypasses the vocabulary shortcut. With that shortcut active, the answer test matched 4,491 tokens on all 112 questions, preserving the reference errors. There is no evidence of an improvement in the quality score.

| Other prompt | Intervals | Seconds | Tok/s |
| --- | ---: | ---: | ---: |
| Chat | 512 | 5.651642 | 90.59 |
| Reasoning | 512 | 3.740647 | 136.87 |
| Code | 512 | 4.274017 | 119.79 |
| Tools | 512 | 4.770235 | 107.33 |
| All four | 2,048 | 18.436541 | 111.08 |

The four prompts also matched all 2,052 generated tokens and the simulator matched all 655 steps. They remain a separate check.

The Tiercel artifacts are `tr25.patch`, `tree25.py`, `t25.py`, `tt1.log`, `pcfull.py`, `plans/r25.json` and `runs/r25`. The lab executable has SHA-256 `b7e04bfeb17a634c7c02fa1e50b9f48aac849d39e6c3f916baf0444edc426237`. Use the same projected table as in the 97.35 run, with `GC_V23=1`, `GC_PRICE=1`, `GC_PC_POLICY=3`, `GC_TREE=1` and `32 1049244 6 2`. Check the step lengths with `newproof.py` and the scores and answers with `proofmatch.py` and `qascan.py`.

## Keeping a short history of accepted recurrent updates

After each speculative round the verifier knows which tokens the target accepted. The previous implementation reads and writes 30 recurrent matrices, each 2 MiB, to commit that path. The next verification reads those matrices again. Instead I stored the key, decay and correction for each accepted token. The next round applies the previous corrections in their original order while reading the state into registers. The convolutions still commit immediately.

The test build writes the updated matrix back when at least eight corrections have accumulated. A window can add at most eight entries to at most seven retained ones. The session owns the records and clears them on reset. An export or an incompatible computation has to apply the remaining entries first. The update uses the original multiply and FP32 fused multiply-add for each accepted node. Combining the decays into a single expression could change the rounding.

### Testing the recurrent matrices

I built a 30-round test with 30 layers, straight paths, forks and accepted nodes that are not consecutive in the tree. Each variant ran in both orders. I compared the saved corrections, FP32 outputs, Q8 blocks and the final contents of all 30 matrices after writing back the remaining changes. All 15 combinations matched the original bit for bit.

| Minimum accumulated corrections for a write | Shared keys, µs | Direct reads, µs | Wave broadcast, µs |
| --- | ---: | ---: | ---: |
| 1 | 1,178 | 1,176 | 1,174 |
| 2 | 1,085 | 1,082 | 1,080 |
| 4 | 1,006 | 1,002 | 1,001 |
| 6 | 926 | 915 | 914 |
| 8 | 931 | 918 | 918 |

The original separate update took 1,277 µs per round in the same graph. These figures are for the isolated recurrent calculation including the final write. I chose direct reads and eight as the initial setting for the worker. On the six-prompt traces that means writing back on 329 of 1,174 steps, with 5.54 corrections to read on average.

### Results in the worker

| Input | Forward, s | Reverse, s | Combined tok/s |
| --- | ---: | ---: | ---: |
| Prose 4K | 6.355661 | 6.328854 | 80.571 |
| Code 4K | 3.302394 | 3.335957 | 153.954 |
| Prose 32K | 6.732519 | 6.739242 | 75.862 |
| Code 32K | 3.826560 | 3.872081 | 132.751 |
| Prose 128K | 6.519218 | 6.459845 | 78.742 |
| Code 128K | 4.108145 | 4.156356 | 123.661 |
| All six | 30.844497 | 30.892335 | **99.325** |

The rates were 99.4018 tok/s and 99.2479 tok/s. The longest gaps were 51.37 ms and 62.54 ms. Each pass had 1,174 verification steps.
The averages by context length were 105.78 tok/s at 4K, 96.55 tok/s at 32K, 96.22 tok/s at 128K. The mean time still has to fall by 0.208 seconds for 100 tok/s and 1.668 seconds for 105.

Averaging the two orders and comparing the same verification steps with the 98.75 build, the three prose prompts saved 213 ms. Code took 33 ms longer. The 845 steps that kept the updates in the short history saved 225 ms. The 329 steps that wrote the matrices back cost an extra 45 ms. That leaves a net saving of 180 ms.

The six-prompt timing runs generated the same 6,144 tokens in total. The score comparison matched the original on all 118,200,320 FP32 values at 476 accepted decisions. The separate answer test matched 4,491 tokens on all 112 examples. The four additional tasks generated 2,052 matching tokens and took 18.333568 seconds for 2,048 intervals, or 111.71 tok/s. Full agreement on these inputs does not establish parity across every prompt. Production would also need explicit checks of session export, restore, cancellation, repeated calls and fallback paths.

### A layout that did not pay off

I also packed each down-projection row into 1,024-column segments, grouping four successive pieces for one lane into a single 16-byte load. For the other projection, one 16-byte load supplies the two halves of two output rows. All 23 alternatives matched the reference outputs and intermediate buffers across all eight widths and 32 banks. The weighted cost of a combined call was 34.24 µs before the change. The best rearrangement of the down projection was slower at 35.96 µs. Packing the other projection alone lowered it to 33.93 µs, a saving of about 25 µs across 81 calls before allowing for cache interactions. I left both layouts out of the worker.

To reproduce the comparisons, see `pack26.py`, `pc26a.log`, `hist27.py`, `hs1.log`, `htab.py`, `flow27.py 1` and `h27.patch`. The plan is `plans/r27.json` and the results are in `runs/r27`. Use the same switches as for the two-slot branch test and add `GC_HISTORY=8`. The test binary has SHA-256 `c393891ec70ad7a354eb43cde9b1909f16a19ae941bb88f07328f743bac663f6`.

## Rounding the draft cache entries once

The draft model already converted stored keys and values to FP16 each time its gfx11 attention kernel read them. I moved that same conversion to the write after key normalization and rotation. The current block is unchanged, as are the epoch checks and FP32 accumulation. This does not change the target model's cache. The worker now reports 523 MiB for the drafter, down from 533 MiB.

I replayed 5,129 saved draft decisions in both directions. Each run produced exactly the same 120,449,436 bytes as the earlier reference, including the candidate scores, token choices and tree. The table gives the sum of recorded draft times per replay, before copying the records to the host.

| Draft cache | First run, ms | Second run, ms | Saving per decision, µs |
| --- | ---: | ---: | ---: |
| FP32, round on read | 8,518.1 | 8,418.0 | 0 |
| FP16, round on write | 8,208.7 | 8,183.5 | 53.0 |
| FP16, known 2,064 slots | 8,137.5 | 8,133.2 | 64.9 |

### Short trials in the full worker

Each worker processed the same pair of 4K prompts three times at 192 generated tokens per prompt. For the comparison I matched 149 verification steps on each warm pass with the mean of the four warm control passes. The first call of each worker is shown separately. One interval in the first control took 1.28 seconds. No cold call enters the warm comparison.

| Cache mode | State write threshold | Cold, s | Warm 1, s | Warm 2, s | Mean saving per step, µs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 8 | 5.068799 | 3.755536 | 3.751314 | 0.5 |
| Compact | 8 | 3.776127 | 3.741802 | 3.741949 | 78.1 |
| Compact | 6 | 3.774560 | 3.740565 | 3.742406 | 80.7 |
| Compact | 4 | 3.789383 | 3.753929 | 3.748914 | 14.0 |
| Compact | 8 | 3.772945 | 3.746462 | 3.741535 | 63.8 |
| Original | 8 | 3.791439 | 3.753532 | 3.753639 | −0.5 |

I retained a threshold of eight. Six is close enough to justify revisiting it on a longer trace. I also repeated the weight reader sweep at 128 tokens per prompt with the compact cache. Grouping four GPU waves per workgroup at 32, 40 and 48 waves gave 2.4393, 2.4377 and 2.4353 seconds respectively. The two warm controls at 32 waves in groups of two took 2.4559 and 2.4569 seconds. At 64 waves in groups of four the time rose to 2.4595 seconds. The next full run uses 48 waves in groups of four. These are tuning measurements on short prompts.

Reproduction uses `df28.py`, `fetch28.inc` and `kv28.patch`. Set `GC_HALF_KV=1` for the runtime ring size or `GC_HALF_KV=2` to specialize when the count is 2,064. For the saved decisions see `dftest28.py`, `rtest28.out` and `rtest28b.out`. An idle check interrupted the sequence between runs and the remaining five ran after the GPU was idle. For the worker and reader tests see `r28.py`, `plans/k28.json`, `pairtable.py` and `readertimes.py`. Binary SHA-256 is `668699b473e12be3bc41ddfb0fca466f84a32e33c5b45c11b52c653edfccdc0c`.

## When is another proposed token worth checking?

Accepting one more token can move the next call past a difficult prediction, or it can move it past an easy one. The benefit in milliseconds is different. I tested a rule that estimates both the chance of a correct proposal and the time it could save. It only changes how many of the draft tree's first eight rows go to the verifier. The target still makes every final choice.

For training, I computed the least possible remaining verification time at each position on a saved continuation. This calculation can see the future. If accepting a node at depth d from position i moves the next call from i+d to i+d+1, the difference between the two remaining times estimates the value of that node. Another variant uses the average cost of following two randomized rules. Neither table of future outcomes is available to the worker.

At run time, a logistic regression adjusts the draft's probability. A second regression estimates the saving conditional on a correct prediction. The inputs describe the current tree, including reach probabilities, branch structure, rough token ranges and repetition. They do not identify the prompt. The selected rule gives three quarters of the weight to the product of those two estimates and one quarter to the existing confidence rule. It then subtracts the estimated cost of a wider verification, with a price based on recent progress.

### Estimating the effect before timing

I used 36 independent prompts to fit 6,588 eligible positions, with seven candidate nodes each. The last eight positions of each sequence are excluded from fitting. The other 12 prompts are for model selection. All 48 are the 192-token recordings used in the earlier calibration work. I compared 6,480 settings and the control. The selected setting minimizes the average percentage change across fitting and validation, with a penalty of 0.1 times the sum of the two standard deviations across prompts.

| Simulated policy | Fit, s | Validation, s | Six inputs, s | Other four, s | Calls on six | Rows on six |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Existing cost rule | 65.228 | 22.112 | 31.454 | 18.252 | 1,174 | 4,265 |
| Best total time on fitting data | 64.614 | 22.015 | 31.406 | 18.142 | 1,185 | 4,172 |
| Selected using fit and validation | 64.916 | 21.922 | 31.381 | 18.135 | 1,173 | 4,248 |

The selected rule saved an estimated 0.23% on the six inputs and 0.64% on the other four. A rule chosen retrospectively for the speed test alone would have shown a 0.93% saving. I excluded it from selection. The top tenth on fitting time actually cost an extra 0.17% on the six on average. These estimates use fixed costs by context and verification width. They are useful for choosing what to run, with no guarantee of a gain in the worker.

I also checked copying the continuation of the longest earlier matching sequence in the same response. At the six-input control's 65 decisions with a match of at least three tokens, copying never beat the best path already present in the eight-row draft tree. In the four other tasks, this approach had potential on the repetitive tool example. I left it out of this build.

For reproduction see `policy29.py`, `util29.py`, `util29.cpp`, `util29tab.py`, `offline/u29.log`, `export29.py`, `compare29.cpp`, `policyapply.py` and `proof29.py`. The selected rule is row 6,084 counting from zero, exposed as `GC_VALUE=1`. Rule 2 is row 5,370. The separate suffix check is in `suffix30.py` and `sfx30.log`.

## Crossing 100 tok/s on the six-prompt mix

Tiercel's single Radeon 8060S produced **100.43 tok/s** across two fresh lab workers. Each pass generated 512 tokens on each of the six fixed prompts. The second pass reversed their order. I added up all 6,132 intervals after the first token of each response, including pauses. The result is 11.4% above the published 90.17 tok/s checkpoint on the same inputs. That is a comparison to a historical run with the same model and outputs. The two new passes measure repeatability within this session.

| Input | Forward, s | Reverse, s | Combined tok/s |
| --- | ---: | ---: | ---: |
| Prose 4K | 6.300975 | 6.269648 | 81.301 |
| Code 4K | 3.267752 | 3.254588 | 156.692 |
| Prose 32K | 6.621610 | 6.640466 | 77.062 |
| Code 32K | 3.799510 | 3.851182 | 133.583 |
| Prose 128K | 6.441378 | 6.372718 | 79.756 |
| Code 128K | 4.103876 | 4.135297 | 124.042 |
| All six | 30.535101 | 30.523899 | **100.427** |

In order the rates were 100.4090 tok/s and 100.4459 tok/s. The longest gaps were 58.39 ms and 48.17 ms. Each pass had 1173 verification steps.
The averages by context length were 107.06 tok/s at 4K, 97.74 tok/s at 32K, 97.09 tok/s at 128K.

The nominal lengths are the benchmark's labels. Prose uses 3,669, 31,269 and 126,126 input tokens. Code uses 5,079, 43,441 and 175,533. The average pass took 30.529500 seconds, 0.339 seconds less than the preceding history build. The remaining distance to 105 tok/s is 1.330 seconds per pass or about 1133 µs per step at this step count. The figure above 100 belongs to the aggregate. Individual prose answers are still slower.

### Results and limitations

Both passes matched the 3,072 ordinary tokens in full. The simulation predicted all 1,173 step lengths on each run, with 4,248 planned target rows. This latter figure comes from the simulation. The client can observe the token groups and their timings. The verification widths are internal to the engine.

The four additional prompts produced 2,052 matching tokens. Their 2,048 intervals took 18.111763 seconds, or 113.08 tok/s. All 649 step lengths matched the simulation. They are separate from the six-prompt result.

The QA pass matched all 4,491 tokens on the 112 comparisons to ordinary Goldcrest v2026.12.5. The four groups have 64 direct JSON tests, 8 high-effort JSON tests, 20 direct maths tests and 20 high-effort maths tests. The candidate inherited the reference errors. A separate score check compared the complete FP32 target vectors at 476 accepted decisions, covering 118,200,320 values. Every vector matched the reference bit for bit. These observations support unchanged answers on the tested cases. They cannot establish an unchanged error rate on new inputs or equivalence to another engine.

### How to identify the build

This is a worktree on the [published Goldcrest revision](https://github.com/LeoStehlik/goldcrest/commit/f9e946e510394565c47e8d0bbc15dbb6af940935), using the Qwen4-35B-A3B Q8_0 target, Q4_0 DFlash2, the projected 99,624-row draft vocabulary and the full target vocabulary. It combines the compact draft cache, the reader at `48 1049244 6 4` and the first value policy. These changes went in together. Their separate contributions cannot be inferred by subtracting the previous pass.

| January lab item | SHA-256 |
| --- | --- |
| `binaries/v29` | `fcee5e0f9385f622f8ecc31304b3c0bdd6eda5d04832b0349e58f8128fc895ab` |
| `v29.patch` | `a7a1d26463fd7211501ea1c768d0cd3272f43f0e91f1431b7369f50eb20c6852` |
| `checkpoint29.sha256` | `31b112e735bd3391f82ef22036a194c11eb740fdf9e05dc38849ff33fd75dfda` |

The plan is `plans/r29.json` generated by `plan29.py`. It pins the projection and vocabulary digests. The driver validates those files and the normal prompts. To verify the evidence, use `sha256sum -c checkpoint29.sha256` and `python3 -B bundle29.py` in the existing lab environment. The two timing folders are `runs/r29/1-v29` and `runs/r29/5-v29`. Workers 2, 3 and 4 hold the score, QA and separate four-prompt checks respectively. The tests use disabled conversation caching and a warm-up. They do not measure prefill or a live Discord session. This candidate has not been deployed.

## Reusing a conversation and restarting an answer

The first session test stopped on the **released** v2026.12.6 executable. I asked for 73 prose tokens and then sent the full input with those tokens appended. The next 81 tokens diverged at the second token from the corresponding part of the uninterrupted answer. The engine reused 3,664 tokens and processed the remaining 78 as prompt input.

I had used uninterrupted generation as the reference for a different request. I kept that result and ran two comparisons. First I repeated identical requests on the release, the 100.43 build and the combined filter and signed draft prototype. Then I replayed each of the ten extended prompts with conversation caching disabled and checked that every input token was processed again.

### Identical requests across builds

Each worker processed 30 requests with the 8 GiB conversation cache. The test included continuing four responses and editing a previous turn, saving two conversations to private temporary files, displacing the active conversation and restoring each file, plus four cancellations followed by retries and continuations. The new workers had to match the released worker on the same input IDs. I checked the shared prefix for cancelled outputs in case the stop command arrived at a different token.

Both candidates matched all 1,629 output tokens in the 26 completed calls. The four interrupted calls ended at 6, 21, 41 and 52 tokens in all three workers, with all 120 emitted tokens matching. Twenty-four calls reused at least one token. The restore checks read back the recorded token count and then compared answers. The saved files were temporary and were removed after use.

### Identical extended prompts with and without caching

| Extended prompt | Total input | Reused when enabled | New tokens | First difference from uninterrupted generation |
| --- | ---: | ---: | ---: | ---: |
| Prose | 3,742 | 3,664 | 81 | 2 |
| Code | 5,161 | 5,074 | 75 | None |
| Chat | 165 | 13 | 65 | 25 |
| Tools | 418 | 214 | 72 | None |
| Prose after restore | 3,732 | 3,664 | 67 | 20 |
| Code after restore | 5,142 | 5,074 | 67 | 52 |
| Chat after retry | 190 | 13 | 34 | None |
| Reasoning after retry | 231 | 13 | 34 | 8 |
| Code after retry | 179 | 13 | 34 | 12 |
| Tools after retry | 434 | 214 | 34 | None |

All ten cold replays on each executable agreed with their corresponding cached requests, covering 563 new tokens per worker. The three workers also agreed with each other. On each executable, six of the ten extended requests differed from leaving the original generation running. The table counts the first output token of the new request as one.

I can reproduce the difference by feeding generated tokens back through prompt processing. These tests do not isolate the numerical operation responsible. They show why exact agreement with a reference needs the same request boundaries. They also leave open cases such as restoring a file written by a different version or moving a session to a different device.

The original stopped comparison is `runs/sess32/1-base`. The paired session test uses `clones33.py`, `calls33.py` and `sessiondiff.py` with `runs/sess33`. The independent replays use `cold33.py` and `coldcmp.py` with `runs/cold33`. The three workers are in the same order in both runs. No live conversations entered these checks.

## Combining the temporal filter with the recurrent calculation

The old worker ran the short convolution and normalization in one kernel and the recurrent calculation in another. I tried having one workgroup do both for a value head, using shared memory for the filtered values. Two value heads can share a query and a key, so only one of them writes those results to the session. The branch version reads the three ancestors of the proposed token. The straight version advances the window in registers.

The same 30-round test with 30 layers now includes both calculations and comparison of the filtered values. The control averaged 1,046.10 µs per round. Writing only the keys needed for commit gave 977.55 µs. I retained the complete intermediate buffer for other consumers. That version took 991.99 µs and matched all outputs, saved corrections, Q8 blocks, filtered values and final recurrent matrices. Four of the eight alternatives forced the squared norm contributions to round before the first addition. That changed results in the convolution, so I rejected them all. The normalization at the other end of the recurrence has a different rounding requirement.

### Signed draft products

The existing draft converts each Q4_0 weight to a signed byte by subtracting eight. Instead I moved the nibble into the upper half of a byte and flipped the sign bit. The result is the same signed integer multiplied by 16, exactly compensated by dividing the FP32 block scale by 16. The GPU can also specialize the loop for each matrix width and the number of draft rows.

I tested 16 alternatives on 11 matrix shapes, including the 10,240-column feature projection and the large feed-forward layers. I checked the output and untouched guard areas at both ends of each set of weight banks. All alternatives passed. Weighting the timings by the number of calls of each shape in a typical step gave 940.7 µs for the existing path and 847.9 µs for variant 15. This uses approximate proportions of 32%, 53% and 15% for the one-, three- and eight-row samples of the variable-width calls.

With the compact cache and the real draft pack, all four replays produced exactly the same bytes across 5,129 saved decisions. The two controls took 8,218.5 and 8,154.7 ms. The two modified runs took 7,578.2 and 7,572.8 ms. The recorded draft time fell by 119.1 µs per decision. These figures exclude the time to transfer the records back to the host.

### Reader workgroups

With 48 active waves, the 96-token pair took 1.8671, 1.8682 and 1.8702 seconds on warm controls with four waves per workgroup. Six and eight waves per group took 1.8588 and 1.8589 seconds respectively. All 34 pairs reproduced all 192 tokens in the same 76 steps. I used six per group in the next test. This is a choice based on the short pair.

### Component timings on the two short inputs

Six workers each made three passes of the same two 4K prompts with 192 output tokens each. The two outer workers were controls with the same six-wave workgroups as the candidates. All 18 passes matched the reference. The first column of timings shows the first pass separately. The last column compares the average of each worker's second and third passes to the four warm control passes, matching verification steps by position. These rates are for 382 intervals on a short pair.

| Order | Change | First, s | Repeat 1, s | Repeat 2, s | Warm tok/s | Mean saved per step, µs |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Control | 3.765876 | 3.653797 | 3.655905 | 104.52 | -3.4 |
| 2 | Both | 3.689385 | 3.634085 | 3.633133 | 105.13 | 140.2 |
| 3 | Draft only | 3.717134 | 3.644026 | 3.642684 | 104.85 | 74.3 |
| 4 | Filter only | 3.689000 | 3.648393 | 3.650448 | 104.67 | 33.3 |
| 5 | Both | 3.729515 | 3.635690 | 3.635220 | 105.08 | 127.7 |
| 6 | Control | 3.735520 | 3.654055 | 3.653658 | 104.55 | 3.4 |

A final worker tried 28 changes in which layers were read early. I used the same two short inputs, generating 96 tokens per answer. All 32 passes matched the reference and made 76 verification steps. Warm runs of the original setting took 1.850316, 1.849868, 1.854567 seconds. Requesting an early read of the next query or combined query, key and value matrix, mask 1049276, took 1.845497 s. Limiting that read to 4 MiB, mask 1049246, took 1.847264 s. These are single trials. I selected the first setting for a longer test. The changes above are small compared to a single pause. The longest gap on the first cold control in the 192-token series was 92.28 ms.

The synthetic tests and the replay are in `conv30.py`, `cv30a.log`, `convtab.py`, `draft31.py`, `dg31a.log`, `dg31tab.py`, `dftest31.py` and `rtest31.out`. See also `group30.py`, `flow31.py`, `cf31.patch`, `r31plan.py` and `runs/ab31`. The new switches are `GC_FILTER=1` and `GC_DOT=1`. Binary SHA-256 is `8ff3497a7420711de69701238a13ee3f9b6759d8f9116ffc40433f73f7fb430a`.

## Longer runs with the two kernel changes

With both changes enabled, two fresh workers on Tiercel's Radeon 8060S produced **101.55 tok/s** on the six-prompt mix. The Qwen4-35B-A3B Q8_0 target, DFlash2 Q4_0 draft, projected vocabulary, prompts and selection rule are the same as in the first run above 100. The reader now uses six waves per group. It has configuration `48 1049276 6 6`. The timing includes every pause between consecutive output tokens. Each pass has 3,066 of those intervals from six answers of 512 tokens each.

| Prompt | Forward, s | Reverse, s | Combined tok/s |
| --- | ---: | ---: | ---: |
| Prose 4K | 6.219202 | 6.186324 | 82.383 |
| Code 4K | 3.187768 | 3.419366 | 154.681 |
| Prose 32K | 6.529866 | 6.553556 | 78.114 |
| Code 32K | 3.729748 | 3.777775 | 136.130 |
| Prose 128K | 6.372251 | 6.289893 | 80.713 |
| Code 128K | 4.036347 | 4.084036 | 125.856 |
| All six | 30.075181 | 30.310949 | **101.546** |

In order the rates were 101.9445 tok/s and 101.1516 tok/s. The longest gaps were 50.99 ms and 262.71 ms. Each pass had 1173 verification steps.
The averages by context length were 107.51 tok/s at 4K, 99.27 tok/s at 32K, 98.35 tok/s at 128K.

Comparing the mean of each corresponding step across the two orders, 1,108 of 1,173 were faster than the preceding build. The median saving was 316 µs.

The average time of 30.193065 seconds per pass is 0.336 seconds below the 100.43 tok/s build. The next target of 105 tok/s would require a further 0.993 seconds per pass, or about 847 µs per step for the same decisions.

### Checks on answers and target scores

Both orders reproduced all 3,072 ordinary tokens and each of the 1,173 group lengths predicted from the draft records. The additional four tasks matched another 2,052 tokens and all 649 group lengths. They took 17.774888 seconds and are excluded from the table.

The score comparison against ordinary Goldcrest v2026.12.5 matched every bit of 476 full FP32 vectors. The 112 QA answers matched all 4,491 tokens including the errors. See the separate conversation tests for the distinction between resubmitting text and continuing an interrupted generation.

| Lab file | SHA-256 |
| --- | --- |
| `binaries/cf31` | `8ff3497a7420711de69701238a13ee3f9b6759d8f9116ffc40433f73f7fb430a` |
| `cf31.patch` | `fbbc6be0177aaa929b017464f3c62f93654e6c1836d3b7fcf549bbf19bf306b6` |
| `checkpoint31.sha256` | `1a7596273f8e87383d02b13246eadba69e44f13c3b93d5fe280f60a7879da14a` |

Reproduction uses `plans/r31.json`, with `GC_DOT=1` and `GC_FILTER=1` on top of the cost rule and the compact draft cache. The plan was generated with `plan29.py`. Check the saved evidence with `sha256sum -c checkpoint31.sha256` and run `python3 -B bundle31.py` in the January lab. This experiment used separate workers. The public release and installation are unchanged.
## Which alternatives are worth checking?

The verifier can take the first few rows of the draft tree. It could also skip an unpromising branch and keep a later one, provided it includes all ancestors of every row it selects. With seven optional rows, only 128 subsets need consideration. I tested both policies offline. This study leaves the contents of the tree and the target's choices fixed.

I tried 5,760 settings plus the current rule. These include two estimators of the value of a proposal, four tables of costs, different prices per extra branch and different weights on recent progress. I checked the results under two estimates of verification time. One uses the earlier cost table. The other uses median times for each width and context from the forward pass of the 101.94 tok/s worker. Both ignore differences between expert choices and the cost of the new selection algorithm.

Only six settings saved time on both the 36 fitting prompts and the 12 validation prompts under both price tables. Three allowed skipped branches. All six were slower on the six speed inputs. With the new timing table they added 0.15% to 0.55%, averaging 0.35%. The best choice in hindsight for the six inputs alone saved an estimated 0.60%, but was slower on validation. The current rule stays in place. These are replay estimates using `cost39.py`, `utility39.hpp`, `mask39.cpp`, `mask39.log` and `tab39.py`.

### Using matches in the preceding text

I also tried overlaying a match from the preceding prompt or generated text on the current draft. The last three to twelve tokens must match, depending on the setting. The algorithm can only copy tokens that precede the current position. I tested different boosts, decay by distance, degrees of agreement with the draft and policies for combining the two guesses. The control was fastest by the sum of percentage changes in fit and validation time across the control and 13,824 alternatives.

The apparent saving on the four extra tasks deserves caution. Choosing for that set alone could reduce estimated time by about 4.1%. The same rule increased the predicted time on fitting, validation and the six inputs. Repetition in one tool example makes it easy to overestimate the benefit. The inputs and scripts are `offline/rep35.dat`, `suffix35.py`, `suffix35.cpp`, `suffix35.hpp`, `rep35.log` and `tab35.py`.

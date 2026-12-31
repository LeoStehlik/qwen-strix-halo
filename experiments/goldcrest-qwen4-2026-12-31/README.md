# Goldcrest Qwen4 on one Strix Halo · Sustained decode

**90.17 tok/s** across six prompts, with all **3,072 generated token IDs** identical to ordinary Goldcrest 2026.12.5. The two shortest prompts reached **95.78 tok/s** together. These are first-to-last generation rates on Tiercel, a Ryzen AI Max+ 395 with 128 GB and a 40-CU Radeon 8060S.

[Download Goldcrest 2026.12.6](https://github.com/LeoStehlik/goldcrest/releases/tag/v2026.12.6) · [Verify the download and serving checks](RELEASE.md) · [Full experiment log](LAB_NOTES.md) · [Reproduce the measurements](REPLAY.md) · [Supporting measurements](measurements/) · [Earlier 128-token study](../goldcrest-qwen4-decode-2026-12-31/) · [Model guide](../../by-model/qwen4-35b-a3b/)

## Six prompts, 512 output tokens each

We loaded Qwen4-35B-A3B Q8_0 and the BF16 per-layer embeddings. Each worker received the same six prompts from [Johannes Bertens’s Strix benchmarks](https://github.com/JohannesBertens/strix-benchmarks/tree/2b048ecd0f2e9a0936e390e605890e3b55034d17/data/speed) with thinking closed. Every reply reached the limit. The pooled rate divides the 3,066 inter-token intervals by the time they took, including every pause. The comparison excludes loading, prompt reading and the first token of each answer.

| Configuration | Prose tok/s | Code tok/s | Six prompts tok/s | Decode seconds | Matches to ordinary |
|---|---:|---:|---:|---:|---:|
| Goldcrest 2026.12.5 ordinary, width three | 45.10 | 44.77 | 44.93 | 68.235 | reference |
| Same worker, fixed DFlash2 settings | 57.19 | 97.42 | 72.07 | 42.544 | 0/6 |
| Goldcrest 2026.12.6, optional DFlash2 | 70.25 | 125.86 | **90.17** | 34.001 | 6/6 |
| Gufo 0.43.0 DFlash2, natural stop | 70.72 | 130.06 | 91.62 | 33.465 | different engine |
| Gufo 0.43.0 DFlash2, natural stop repeat | 60.66 | 124.84 | 81.65 | 37.551 | different engine |
| Gufo 0.43.0 DFlash2, forced continuation | 70.67 | 129.96 | 91.56 | 33.487 | different engine |

A [replay of the full six-prompt schedule](policy/) matched the width and acceptance of all 1,186 steps. It also reproduces the 30,000 simulated settings in the notebook and separates them from observed client times.

The new DFlash2 setting was 25.1% faster than the fixed one on these inputs. The earlier setting also changed every continuation, so the two drafters had different work to do. The comparison with ordinary decoding holds the generated tokens fixed. The previous binary selects MTP by default. Ordinary decoding here explicitly disables speculation.

Gufo used FP16 KV, a Q4_K_M draft and a local HTTP stream. Goldcrest used INT8 KV, a Q4_0 draft with a Q4 selector and the worker pipe. The two natural-stop Gufo runs returned identical texts to each other. Their rates varied by almost 10 tok/s. The stronger Gufo result was 0.536 seconds faster than the 90.17 run. We have yet to demonstrate sustained parity on these six prompts or 105 tok/s.

The 90.17 tok/s result is one timed pass. It recorded draft verification counts and retained all pauses, including the longest at 52.62 ms. The two default MTP runs produced the same 3,072 tokens as each other, with different continuations from ordinary decoding on all six prompts. Low-priority CPU tests were running during those two MTP checks, so the 0.47 tok/s difference tells us little about changes in speed. The MTP rates were 62.79 tok/s with 2026.12.5 and 63.26 tok/s with 2026.12.6.

## Where the time went

| Prompt | Input tokens | First token, s | Decode tok/s | Longest pause, ms | Request to finish, s |
|---|---:|---:|---:|---:|---:|
| Short prose | 3,669 | 1.78 | 71.99 | 42.2 | 8.88 |
| Short code | 5,079 | 1.94 | 143.04 | 52.1 | 5.52 |
| Medium prose | 31,269 | 9.04 | 68.00 | 42.9 | 16.55 |
| Medium code | 43,441 | 12.71 | 121.59 | 41.1 | 16.92 |
| Long prose | 126,126 | 39.55 | 70.89 | 42.9 | 46.76 |
| Long code | 175,533 | 59.14 | 116.01 | 52.6 | 63.54 |

The draft model proposes a tree. The target verifies between one and eight rows at a time. At each step the worker chooses a width using recent acceptance, branch depth and elapsed costs from the measurements. The draft screens a vocabulary of 66,856 token IDs and re-scores the shortlist. The target retains the full 248,320-token vocabulary. Reusing the recurrent updates and fusing part of the hyper-connection calculation saved work without changing the selected scores in our diagnostic.

For 3,066 intervals the [trace](rounds.jsonl) records 1,186 verification steps and 4,324 rows. Of those rows, 1,186 are the starting rows. The model accepted 1,880 of the other 3,138. Gufo reported 1,841 accepted tokens out of 2,670 drafts and 996 draft rounds. Its stream had 1,228 gaps over 5 ms. The two counters cover different operations. We keep the [reported counts](gufo-counts.jsonl) separate from the observed waits.

## What happened to answer quality?

We checked the DFlash2 worker and independently replayed the same 112 greedy requests through the new launcher. Each run matched ordinary 2026.12.5. All 4,491 generated tokens matched, preserving every observed correct answer and every error. Direct answers were weak, particularly on the strict JSON checks. The speed workload closes the thinking section. The server normally uses high effort.

| Test | Correct in each Goldcrest run | Same answers | Gufo 0.43.0 |
|---|---:|---:|---:|
| Strict JSON, direct | 17/64 | 64/64 | untested |
| Strict JSON, high effort | 7/8 | 8/8 | untested |
| GSM8K, direct | 4/20 | 20/20 | 4/20 |
| GSM8K, high effort | 19/20 | 20/20 | 19/20 |

In each maths mode Gufo solved one question that Goldcrest missed and missed one that Goldcrest solved. See [the Gufo grades](gufo-math.jsonl). Compared with the older fixed DFlash2 setup, the new configuration recovered `fresh_25` and lost no previously correct JSON cases. The direct score rose from 16 to 17 out of 64. The early width-eight configurations lost a previously correct answer. The [experiment log](LAB_NOTES.md#a-quality-regression-hidden-by-token-agreement) explains the correction.

A separate score capture matched all 476 selected vectors, or **118,200,320 FP32 scores**, including non-sequential branches. The diagnostic materializes the dense output. We checked the normal bounded greedy choice separately via the emitted IDs. This sample leaves other prompts, sampling policies and machines untested.

With the server cache enabled, the launcher reproduced all six cold replies on prefix reuse, three per mode. The alternating HTTP test produced 18 correct answers across the earlier default and both new profiles. The first return to each thread reread the entire prompt in every configuration. See the [cache counts](LAB_NOTES.md#release-checks-with-the-conversation-cache-enabled).

## Cold prompt reads

We also timed prompt processing with exact 32,768- and 131,072-token inputs. Each profile started a fresh worker and read both prompts without a cache hit. The replies stopped after four tokens and matched across all four runs for each input.

| Profile in run order | 32,768 tokens | 131,072 tokens |
|---|---:|---:|
| 2026.12.5 MTP | 10.69 s | 40.70 s |
| 2026.12.6 DFlash2, first | 9.70 s | 42.66 s |
| 2026.12.6 MTP | 10.64 s | 40.44 s |
| 2026.12.6 DFlash2, second | 12.56 s | 40.53 s |

Other CPU tests ran in the background. Treat these as functional checks. The 32K DFlash2 readings varied by 2.86 seconds on unchanged inputs. See [each read](reads.jsonl).

## Files and checks

Run these commands from this directory. The checks use just the Python standard library and GNU Coreutils.

```bash
sha256sum --strict --quiet -c SHA256SUMS
python3 -ISB verify.py
```

- [Experiment log](LAB_NOTES.md) covers all 36 sections and 32 tables through the release cache checks. It includes the earlier reference mistake, pauses, failed approaches and the surviving configuration.
- [Timing](timing.jsonl), [Gufo](comparators.jsonl) and the [19 intermediate configurations](progression.jsonl) retain individual gaps in nanoseconds. The [measurement index](measurements/README.md) organizes the raw comparisons and estimated costs.
- [Worker and hardware identities](identity.json), [engine patch](decode-release.patch) and [licence](GOLDCREST-LICENSE) tie the results to the tested sources. No model or runtime binaries are redistributed.
- [Question definitions](questions.json), [grading program](grade.py), [reference checks](quality.jsonl), [launcher replay](repeat.jsonl) and [score row digests](scores.jsonl) keep the checks separate from the speed prompts.
- [Prefix pairs](cache.jsonl) and [HTTP visits](conversations.jsonl) include actual reuse and timing. None of these warm requests contributes to the headline rate.
- [Build and test record](runs.json) identifies the worker, draft and vocabulary, ten HIP tests, two self-tests and seven sets of measurements.
- [Controller replay](REPLAY.md#replay-the-choice-of-verification-width) reproduces 135 decisions from [four recorded trees and their updates](windows.tsv).
- [Rebuild the four draft variants](REPLAY.md#rebuild-the-alternative-drafts) and compare [hashes and scale-fit statistics](draft-packs.json). Every pack and its statistics reproduced byte for byte.

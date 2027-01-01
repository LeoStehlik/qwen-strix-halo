# Goldcrest v2027.1.1 on one Radeon 8060S

[Linux release](https://github.com/LeoStehlik/goldcrest/releases/tag/v2027.1.1) · [Package and serving checks](RELEASE.md) · [Run the study](REPLAY.md) · [Lab notebook](lab/) · [Calibration](projection/) · [Strata comparisons](STRATA.md) · [Identities](identity.json)

**100.597 generated tokens/s** across four full runs of Qwen4-35B-A3B Q8_0 and BF16 per-layer embeddings. This is the pooled decode rate for six fixed prompts, a single 128 GB Ryzen AI Max+ 395 and the optional DFlash2 pack. The full passes varied from 98.836 to 104.501 tok/s. The download keeps three-token MTP as its default.

## Two different results

The lab checkpoint reached **103.569 tok/s** across a forward and reverse pass. That was the build we froze. The release includes the same settings behind the supported launcher. It removes the per-experiment switches and the working-directory configuration file. Its binary has a different hash. We measured the actual release worker independently in both orders twice.

| Worker and launch | Intervals | Decode seconds | tok/s | Longest gap, ms |
|---|---:|---:|---:|---:|
| [December DFlash2 checkpoint](../goldcrest-qwen4-2026-12-31/) | 3,066 | 34.001047 | 90.174 | 52.62 |
| January lab, forward | 3,066 | 29.843037 | 102.738 | 347.03 |
| January lab, reverse | 3,066 | 29.363746 | 104.414 | 39.19 |
| Release, forward 1 | 3,066 | 30.658027 | 100.006 | 1,287.29 |
| Release, reverse 1 | 3,066 | 31.020988 | 98.836 | 40.88 |
| Release, reverse 2 | 3,066 | 30.894383 | 99.241 | 55.94 |
| Release, forward 2 | 3,066 | 29.339377 | 104.501 | 38.96 |
| **Four release runs** | **12,264** | **121.912774** | **100.597** | **1,287.29** |
| Release, MTP | 3,066 | 48.084861 | 63.762 | 49.86 |

The [raw intervals](measurements/timing.jsonl) cover the time between the first and last output tokens of each answer. There was a warm-up, followed by 512 greedy output tokens per prompt, with no reused input and no active thinking section. We did not include model loading, prefill, time to the first token, HTTP or any Discord work. The waits for first tokens alone totalled about two minutes per pass. Long inputs still take time to read.

The December comparison is a single published pass on the same six prompts. The release rate improved by **11.56%**. The first release run includes a 1,287 ms gap in the 4K code answer. The engine reported a 1,254 ms GPU pause for Linux memory movement during that request. The two reverse runs had broadly slower steps on all six prompts. We cannot assign the entire difference to one stall or establish its cause. No intervals were trimmed.

| Input | Tokens | Release tok/s pooled over four runs |
|---|---:|---:|
| Prose 4K | 3,669 | 81.688 |
| Code 4K | 5,079 | 146.736 |
| Prose 32K | 31,269 | 77.275 |
| Code 32K | 43,441 | 136.530 |
| Prose 128K | 126,126 | 80.182 |
| Code 128K | 175,533 | 127.378 |

Code averaged 136.43 tok/s and prose 79.67. Both groups contribute exactly half the token intervals. Dividing the combined counts by the combined time keeps the slower replies in the result. A simple average of per-prompt rates would give a misleading number.

## What changed

The [release patch](decode-release.patch) applies to [v2026.12.6](https://github.com/LeoStehlik/goldcrest/commit/f9e946e510394565c47e8d0bbc15dbb6af940935). It produces the engine in [b5726838c](https://github.com/LeoStehlik/goldcrest/commit/b5726838c66b1706b148e7fdbe2348ec7f27c0c0). The full model and external Q4_0 DFlash2 draft pack are unchanged.

- The draft uses a rank-256 projection to screen 99,624 tokens, up from 66,856. This trades exact draft ranking for speed. It can miss promising candidates. The target still checks the full 248,320-token vocabulary.
- The worker chooses a tree width of up to eight rows from confidence, branch structure and estimated cost. All four release runs accepted 1,893 proposed tokens out of 3,075. There were 1,173 verification calls per pass. Replaying those decisions predicts 4,248 target rows. The [group lengths](measurements/rounds.jsonl) match every observed burst.
- The verifier reads upcoming weights on another stream. It separates Q8 values from scales in device memory, leaving model files untouched. The conversion and kernels check themselves at startup. A short ordered history cuts repeated transfers of recurrent state.

The [experiment index](lab/) covers 56 plans, including six incomplete ones. It distinguishes whole-worker measurements, diagnostic traces, isolated kernels and cost estimates. The [47 patches](lab/patches.jsonl) are independent snapshots. We retained rejected drafts, the graph setting that changed a reply, the extra allocation that crossed the swap guard, and the post-checkpoint experiments excluded by the freeze.

## Did answer quality change?

All **12,288 generated IDs** across the four release passes matched ordinary v2026.12.5 at the corresponding positions. The separate [112-question panel](measurements/quality.jsonl) matched all 4,491 generated tokens. These results preserve the reference errors.

| Exact grading protocol | Both correct | Same output |
|---|---:|---:|
| JSON, direct | 17/64 | 64/64 |
| JSON, high effort | 7/8 | 8/8 |
| Integer maths, direct | 4/20 | 20/20 |
| Integer maths, high effort | 19/20 | 20/20 |

In a separate trace with an 8,192-token context, [476 committed FP32 rows](measurements/scores.jsonl) matched the ordinary decoder byte for byte. Each had 248,320 values. The workload differs from the timed path because the trace writes full scores. Four [additional tasks](measurements/other.jsonl) reproduced 2,052 tokens from the lab worker. We used those tasks in development.

The [session records](measurements/sessions.jsonl) compare the same 30 requests on v2026.12.6 and v2027.1.1. Both launchers recorded the same reuse on every request, with 20 cache hits. A separate direct-engine run on the old version recorded 24 hits. The 26 completed calls matched all 1,629 output tokens. All four cancellations matched the 120 emitted tokens. The test covered editing an earlier turn, saving two conversations, restoring them, cancelling and retrying. All ten extended prompts reproduced the same 563 tokens after a full read with the cache disabled.

Six of those ten answers differed from uninterrupted generation. Submitting a prefix as a prompt changes which tokens the engine processes as input. Request boundaries must match. These results cannot establish identical outputs on arbitrary prompts, sampling settings, devices or upstream engines. The [direct Strata comparison](STRATA.md) shows why the choice of reference matters.

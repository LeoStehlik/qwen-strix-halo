# Qwen4 changed its answer after a short append

28 December 2026 · Skeptikal Strata 2026.12.3 preview · AMD Radeon 8060S (gfx1151)

A developer pastes a file, asks a question and appends a few lines. Should the answer depend on whether the server remembers the first paste? We asked the same final question twice. We first read the entire prompt from scratch. Then we primed the worker with a related prompt and gave it the final one again.

The R2 worker produced a different token sequence on **7 of 17** repeats. Even on the ten matching replies, the first score vector changed. Our preview reproduced the fresh result in all 17 cases, down to all 141 generated IDs, the reported top five log probabilities at each step and the digest of each initial FP32 score vector.

A useful distinction here is that two answers can be identical and both be wrong. This check measures consistency.

## The 16-row boundary on two different models

The [earlier boundary check](boundary.json) used one 4,097-token prompt and a 16K context. We held the final IDs fixed and varied how much remained to read. A correct answer to this ledger was 86.

| Qwen4 before the fix | 16 rows left | 17 rows left | 129 rows left |
| --- | ---: | ---: | ---: |
| MTP on | 47 | 86 | 86 |
| MTP off | 47 | 86 | 86 |
| MTP off and short reads disabled | 86 | 86 | 86 |

The pattern also held with the first two cuts reversed and the output allowance raised from eight to 48 without drafting. Disabling short reads recovered the number, yet the first score vectors still differed from a full read.

**Flash-Next two-pass** returned the same five IDs on all five reads of that input. There were four distinct first-score vectors. Swapping the R2 executable for R2.2 left the output and score digests unchanged at each split. We did not grade the five IDs as a correct answer. These controls demonstrate why it is worth checking scores as well as text. They cannot establish a shared cause or a speed ranking. We constrained the Flash-Next expert cache to 4,096 for this diagnostic. See the [original experiment](https://github.com/LeoStehlik/skeptikal-strata/tree/v2026.12.2/docs/bench-results/2026-12-27-glimmer-ordered-attention).

## How we fixed it

Qwen4 Q8_0 with BF16 PLE can take different numerical paths for a short suffix and a fresh batch. The preview calculates the cuts it would use for a fresh read. It checks both the tokens and those cuts before accepting saved state. A short tail can use the wide projection and scan kernels. Only independent projection scratch gets padding. Attention and recurrent state still advance over real tokens.

With `STRATA_HALO_Q4_ORDERED=padded` the smaller cut uses 16-row alignment within a 4,096-row prefill span when the final segment has at least 512 rows and there are at most 4,096 rows before the last token. Longer prompts face stricter reuse checks. The cost of this decision became much clearer in [a real coding session](https://github.com/LeoStehlik/openclaw-local-inference-research/tree/main/docs/findings/2026-12-29-qwen4-tools).

## A better median hid a larger bill

| Worker | Repeat IDs match | First score vector matches | Median repeat | Median fresh | All primers and repeats |
| --- | ---: | ---: | ---: | ---: | ---: |
| R2 | 10/17 | 0/17 | 157.4 ms | 980.3 ms | 20.88 s |
| 2026.12.3 | 17/17 | 17/17 | 148.9 ms | 1,190.0 ms | 24.83 s |
| Preview without vector capture | 17/17 | Unrecorded | 149.3 ms | 1,106.6 ms | 24.85 s |

These are single runs of **worker prefill**. The combined column sums all 17 primers and 17 repeats and excludes the reference reads. It rose **18.91%**. Three of the preview repeats had to start over. The median for a repeat still exceeds our 100 ms goal.

On ten other prompt variations the old worker matched 6/10 replies. The preview matched 10/10. We also alternated between conversations with four parked slots and an 8 GiB limit. All six returns matched fresh output. Five cache hits had a median of 204.6 ms and the full read took 818.6 ms. These are short prompts under a 262,144-token context limit. There is no 262K latency result here.

## Check the records

Run `python3 -ISB verify.py` here with Python 3.10 or later. No GPU or weights are needed. The script aligns requests by prompt digest, length and output cap, compares generated IDs and scores to the R2 fresh read and recomputes the timings.

* [Primary runs](release.json), [prompt variations](release-variation.json) and [alternating returns](parked.json) are copies of the [tagged measurements and fixtures](https://github.com/LeoStehlik/skeptikal-strata/tree/v2026.12.3/docs/bench-results/2026-12-28-qwen4-order).
* The [source and run guide](https://github.com/LeoStehlik/skeptikal-strata/blob/v2026.12.3/docs/QWEN4_ORDER.md) covers the experimental policy and its limits. The [preview release](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/v2026.12.3) is a single-pass build.
* The [two-pass study](../qwen4-t2-2026-12-29/) asks a different question. What happens when we train the extra pass to change the answer?

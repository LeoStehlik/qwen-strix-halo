# Why does Qwen4 take longer to answer in Goldcrest than in Gufo?

**31 December 2026 · Qwen4-35B-A3B Q8_0 and BF16 PLE · one AMD Strix Halo**

I thought we needed a better drafter. Then I turned drafting off.

Across the same six prompts, Goldcrest took **2.23 seconds longer** to generate the answers with DFlash-2. With neither engine drafting, the gap was already **2.04 seconds**. That is a good reason to start with the target model. It does work on every turn, even when the drafter guesses perfectly.

[Five changes to how the target runs](#the-five-change-candidate) raised decode throughput by **3.27% without drafting, 4.49% with MTP and 4.87% with DFlash-2** in a paired comparison against the release. All 36 replies matched their controls token for token. Gufo still leads.

![Six timed prompts and three fixed target widths compared on Strix Halo](waits.svg)

## How fast did they write?

All rates below are pooled decode tokens per second on the same machine. We ran each engine and mode three times with six prompts from [Johannes Bertens' speed suite](https://github.com/JohannesBertens/strix-benchmarks/tree/2b048ecd0f2e9a0936e390e605890e3b55034d17). Each answer had 128 tokens. We timed the 127 intervals after the first token. Prefill has its [own measurements](PREFILL.md).

| Released worker | Mode | Prose | Code | All six | Proposed | Accepted |
|---|---|---:|---:|---:|---:|---:|
| Goldcrest 2026.12.5 | Ordinary | 45.08 | 44.74 | 44.91 | 0 | 0 |
| Goldcrest 2026.12.5 | MTP | 52.46 | 73.91 | 61.36 | 1,659 | 1,158 |
| Goldcrest 2026.12.5 | DFlash-2 | 53.64 | 91.40 | 67.60 | 2,124 | 1,263 |
| Gufo 0.43.0 | Ordinary | 51.13 | 50.93 | 51.03 | 0 | 0 |
| Gufo 0.43.0 | MTP | 65.58 | 112.60 | 82.89 | 2,262 | 1,338 |
| Gufo 0.43.0 | DFlash-2 | 65.99 | 116.67 | 84.30 | 1,749 | 1,269 |

Proposal and acceptance counts span all three repeats. MTP uses the model's multi-token prediction path. DFlash-2 drafts several tokens in parallel with a separate small model. The target checks the proposals in batches. Those extra guesses were worth most on code. On prose Goldcrest gained just 1.18 tok/s from switching MTP to DFlash-2.

**The 91.9 tok/s Gufo number comes from a different panel.** It is the median across published cases. On our box the corresponding median was 87.21. Pooling the actual seconds on our box gives 84.30. We kept each comparison on one machine with one denominator.

## Where did the time go?

Gufo made **612 compute dispatches** per ordinary decode step in one short code trace. Goldcrest made **975**. Gufo also ran independent kernels concurrently across six observed queues. Goldcrest used one. Gufo finished sooner even though its individual kernel times added up to a larger total.

The two engines make different numerical choices. Their KV caches use different precisions and the generated texts often differ. To get closer to equal work, we fed the same IDs to both workers and compared only first windows where they accepted the same proposed IDs. Gufo was faster in **84 of 84 matched windows**. At widths one, three and seven the median gaps were 3.43, 4.01 and 7.13 ms. Twelve further windows failed the matching rule and remain in the data.

[See the target, draft, vocabulary and host timings](DECODE.md) and the separate measurements of expert kernels, hyper-connections and output projections.

## A patch for the target model

We changed three things in the GPU kernels. We gave the expert gate more threads, changed which lanes mix adjacent residual values and reduced register pressure at widths seven and eight. The draft model and controller stayed the same.

| Mode | Released tok/s | Patched tok/s | Change | Faster pairs | Same IDs | Same schedule and IDs | Gain on matching pairs |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | 44.90 | 45.49 | +1.30% | 18/18 | 18/18 | 18/18 | +1.30% |
| MTP | 62.05 | 63.24 | +1.91% | 17/18 | 18/18 | 18/18 | +1.91% |
| DFlash-2 | 67.21 | 68.97 | +2.62% | 16/18 | 18/18 | 14/18 | +2.91% |

These are separate, adjacent pairs of workers. The last column holds the sequence of verification widths, acceptances, lookup flags and output IDs constant. The change is modest. The [patch and operator results](OPTIMISATION.md) show which parts helped, what failed and how we detected a one-bit error.

## The five-change candidate

The next build also changed the routed down projection and specialised the small BF16 projections for the number of tokens being checked. We compared the combined change to fresh launches of the release, twice per mode. The comparison uses the same six prompts and the same output allowance.

| Mode | Released tok/s | Patched tok/s | Change | Faster pairs | Same IDs | Same schedule and IDs | Gain on matching pairs |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | 44.75 | 46.21 | +3.27% | 12/12 | 12/12 | 12/12 | +3.27% |
| MTP | 62.16 | 64.94 | +4.49% | 12/12 | 12/12 | 11/12 | +4.46% |
| DFlash-2 | 67.22 | 70.49 | +4.87% | 12/12 | 12/12 | 10/12 | +5.08% |

The [results in both orders](OPTIMISATION.md#what-the-two-extra-kernels-change-for-a-full-reply) include a separate score check. All 1,114 full-vocabulary rows matched the release on the two short probes and warm-up. These rates apply to the measured prompts on this machine.

**36 of 36 decodes finished sooner. All 4,608 generated IDs matched their same-mode release runs.** With DFlash-2 we saved 0.527 seconds per six answers. That leaves 1.77 seconds to find to match the separately measured Gufo time. These are research patches. We kept the running service on the release.

## Did the answers improve?

Changing the draft mode and optimising the same mode are two different experiments. Each released Goldcrest mode repeated its own six answers across all three launches. MTP and DFlash-2 each matched two of the six ordinary answers by token ID. On a separate set of 32 graded direct-answer questions, each mode solved the same five. No full C++ answer passed the entire check. Those results are poor, and provide no basis for claiming a quality gain.

[Compare the first changed token, both scores and task outcomes](QUALITY.md). These direct completions have no extended reasoning or coding harness. A 128-token speed test cannot tell us which programmer we want to work with.

## Reproduce the result

Run `python3 -ISB verify.py` from this directory. The offline checks need Python 3.11 or later. [Replay instructions](REPLAY.md) include a separate lab profile, source and model pins, and the commands for the GPU measurements.

The [previous experiment](../goldcrest-qwen4-oracle-2026-12-30/) supplied perfect draft tokens for free. This one includes the actual drafter's cost. The [Goldcrest release](https://github.com/LeoStehlik/goldcrest/releases/tag/v2026.12.5) is the baseline. This research makes no change to the downloadable package or serving defaults.

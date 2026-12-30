# How fast could Qwen4 write with a perfect drafter?

**Goldcrest 2026.12.5 · Qwen4-35B-A3B Q8_0 and BF16 PLE · one AMD Strix Halo · 30 December 2026**

We handed Qwen4 the answer in advance. On four short prompts the [release worker](https://github.com/LeoStehlik/goldcrest/releases/tag/v2026.12.5) checked and committed **222.3 tokens per second**. Its usual multi-token prediction (MTP) configuration generated its own text at **73.9 tok/s**. A lab build took the same test to **310.1 tok/s** with 64 rows. Give that build a 5% chance of a wrong guess at each position and it fell to **83.1 tok/s**. We still hadn’t charged it a single millisecond to make those guesses.

Then we changed **where** it was wrong. On the Python prompt, 51 evenly spaced mistakes in 512 positions gave us **137.6 tok/s**. The same number of mistakes in three runs of seventeen gave us **90.1 tok/s**. The verifier still paid for sixteen rows when the very first guess was wrong.

The scheduler also got trapped delivering seven tokens, then three, then seven, then three. [Trying one wide batch](ADAPTIVE.md) got it out on every affected offset. Across all ten placements the same 5,120 tokens needed 536 verification rounds instead of 924. Time fell from 42.11 to 37.54 seconds. **That 10.9% saving is on a controlled periodic replay.** Then we checked whether the built-in text lookup could supply a wide block when that trigger occurred on real drafts. **Zero offers in three opportunities.** The installed worker keeps its existing policy.

Could a weaker drafter win with better scheduling? We gave the fixed drafter nine more correct positions on each request. When mistakes arrived in bursts the weaker drafter won four times out of four. Scatter the mistakes and it lost all four. [The chart shows both cases](placement.svg).

[Accepted prefixes and adaptive scheduling](ADAPTIVE.md) · [GPU profile and numerical checks](ENGINE.md) · [Reproduce the trials](METHOD.md) · [Every process](trials.csv)

![Measured verification throughput on four prompts with perfect proposals and three simulated error rates](verification.svg)

## What is real in that chart?

Qwen4 ran on the GPU for every token. We saved each greedy, one-row continuation and passed those token IDs to Goldcrest as guesses. We held the accepted text fixed for the bars, so we could change the errors without changing the job. The [worker records](https://github.com/LeoStehlik/goldcrest/blob/5e4005bb91e3364f56bad1de4648ff3a251799d9/engine/src/program/generate.cpp#L36917-L36946) when its independent choice differs. A perfect replay here means **perfect proposals and zero generation cost for those proposals**. It measures the verifier on a controlled path.

Each rate pools four 512-token decodes after the first token. The prompts requested Python, a workshop schedule, a photography programme and structured tool calls. The first three were still reasoning at the cap. Every condition used greedy decoding, one stream and an empty prompt cache. Loading, prompt processing and the first token are outside these numbers. The [earlier 3,577 tok/s measurement](../goldcrest-qwen4-2026-12-30/) timed reading a 32K prompt.

| Release comparison | Tokens per round | Round, ms | Decode, tok/s |
| --- | ---: | ---: | ---: |
| Undrafted, one target row | 1.00 | 21.44 | 46.6 |
| Standard MTP and suffix lookup, own continuation | 2.34 | 31.61 | 73.9 |
| The same MTP configuration following the saved text | 2.25 | 31.32 | 71.9 |
| Perfect replay, 7 rows | 6.92 | 42.12 | 164.3 |
| Perfect replay, 8 rows | 8.00 | 51.39 | 155.7 |
| Perfect replay, 16 rows | 16.00 | 71.98 | 222.3 |

The native worker first emits one token from the last prompt position. Each subsequent window includes one position supplied by Qwen4. Seven rows mean up to six guesses. When Qwen4 rejects a guess, we keep the consecutive matches and Qwen4's correction. Later guesses do no useful work. This also explains why 512 positions take 74 rounds at width seven, with only one position needed in the final window.

## Did the verifier accept a perfect draft on its own?

**Yes, on a specific tool call sequence.** We offered the saved one-row result to the sixteen-row worker with no forced answers. The first 241 output IDs agreed. At output 242 the model went another way. The remaining suggestions came from a stale continuation and the rate for that whole run fell to 26.9 tok/s. That number measures how badly a fixed replay can go wrong. An online drafter could start afresh after every correction.

We then saved what the sixteen-row worker had actually written and offered it back to that same worker. It independently accepted **480 of 480 guesses**. With 32 of Qwen4's own tokens, that gave us 512 tokens in 2.423 s, **211.3 tok/s**, all IDs identical to the preceding sixteen-row output. The seven-row worker reproduced all 513 IDs from the one-row reference at **157.1 tok/s**. All three are single runs. None paid to generate the supplied draft.

The main sixteen-row forced replay disagreed with the one-row first choice at **65 of 2,052 positions**. Seven rows disagreed at 72 and the matched current MTP at 62. Even the usual unforced MTP runs first separated from the one-row continuations at tokens 146, 244, 42 and 39 in Python, tools, schedule and chat order. A repeated single-row control matched every ID. These counts measure sensitivity to the execution path. We did not grade the answers.

## What happens when the guesses get worse?

For each case we changed token IDs at fixed, seeded positions, then used those same positions at each width. A nominal 90% drafter here means each position had a 10% chance of alteration. Early errors discard later proposals. A real model's probability of continuing a correct prefix can change at every step.

| Probability of an error | 5 rows | 7 rows | 8 rows | 16 rows | 7 rows plus 4 ms | 16 rows plus 4 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0% | — | 164.3 | 155.7 | 222.3 | 150.0 | 210.6 |
| 5% | — | 139.6 | — | 151.6 | 127.5 | 143.7 |
| 10% | — | 123.2 | 110.6 | 110.6 | 112.6 | 104.8 |
| 20% | 94.2 | 91.9 | — | 66.8 | 84.0 | 63.3 |

All rates are tok/s. The last two columns add a hypothetical four milliseconds per batch, an illustration close to the built-in drafter's own 4.13 ms average. It buys far fewer guesses today. At 10% errors, seven rows beat sixteen on all four prompts. At 5%, the order reversed on all four.

For a new six-guess drafter the interesting budget is **9.88 ms per round**. At 10% errors the verifier advanced 5.238 tokens every 42.50 ms. To deliver 100 tok/s, it must do the whole job in 52.38 ms. Six serial guesses would get about **1.65 ms each**, including any transfers and synchronization. A parallel proposal head or cheap retrieval can spend the whole 9.88 ms on a block. At fifteen guesses and 5% errors, only **0.78 ms** remains for drafting to reach 150 tok/s.

## How far does a perfect drafter scale?

The release can test up to sixteen rows in this path. We built the pinned engine again for the lab with a larger compile-time limit. These runs use the wider verifier from those separate builds, with the original model and the same saved text. We did not install those workers on the serving path.

| Capacity tested | Mean round, ms | Perfect replay, tok/s | Same 5% error draw, tok/s | Correct next guesses needed for 250 tok/s with 4 ms to draft |
| --- | ---: | ---: | ---: | ---: |
| 16, release | 71.98 | 222.3 | 151.6 | Impossible at this cost |
| 32, lab | 118.37 | 270.3 | 126.7 | 99.71% |
| 64, lab | 206.39 | 310.1 | 83.1 | 99.36% |

The percentage in the last column comes from the [calculator](estimate.py), assuming a constant conditional probability at each depth and only 4 ms to propose the whole block. The third and fourth columns are timed GPU trials. The 5% draw changed the same 113 positions out of 2,048 in all three arms. With that much noise, widening from 32 to 64 bought only **1.76 more useful tokens per round** and took another **83.9 ms**. All three perfect replays disagreed with the one-row choice at 65 positions out of 2,052. The count alone cannot establish that the differing positions were the same.

We repeated the unforced tool replay on the wider build using the same sixteen-row continuation. At 32 rows Qwen4 independently accepted 496 of 496 suggestions at **259.2 tok/s**. At 64 it accepted 504 of 504 at **303.2 tok/s**. Here the verifier supplied sixteen or eight of the 512 tokens, respectively. All the guesses still came from a file.

The 128-capacity lab build passed its compile-time and parity checks. Its first attempt to verify 128 rows failed in the HIP expert router before a timed round completed. The [router supports up to 64](ENGINE.md). The benchmark now enforces that limit.

## What I would build next

I’d keep the current release settings. I’d work first on detecting the **next repeated span** cheaply. The worker already knows how to check a wider lookup. Repeated tool fields gave it something useful to check. Ordinary prose often cost us an entire round for a single token.

My first target for a new drafter would be **100 tok/s including its own work**. On the ten-percent error replay that leaves just under 10 ms to supply six guesses. I’d measure that cost, the number of consecutive matches and answer changes separately for each kind of output. I’d use the escape probe when a drafter encounters that cycle and has a long proposal ready. The current text lookup had none at all three observed triggers.

[The calculator](estimate.py) exposes the cost per batch, cost per guess and conditional match probability. [The offline verifier](verify.py) checks the published numbers against the round evidence using only Python. These measurements do not change the [downloadable release](https://github.com/LeoStehlik/goldcrest/releases/tag/v2026.12.5).

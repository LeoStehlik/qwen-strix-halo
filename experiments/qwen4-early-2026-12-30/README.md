# Did we train Qwen4 past its best checkpoint?

30 December 2026 · Qwen4-35B-A3B Q8_0 and BF16 PLE · one AMD Strix Halo

We chose update 900 because it got **57 of 60** development answers right. Update 25 got **nine**. When we asked both to write 14 little programs, the order reversed. Update 25 passed **14/14**. Update 900 passed **12/14**.

In our development test the reasoning section was already closed. It gave the model the correct preceding tokens and asked what came next. A coding agent has to work out when to stop thinking, call a tool and change a file. We had selected the adapter without testing that decision.

On a fresh SQLite ticket, **single pass left a patch that passed 19/20 checks**. Updates 25, 100 and 900 left empty patches. So did a separate 97-update adapter we trained after the first two failures. All five attempts hit the same 25-minute limit. [Read the ticket and inspect the submitted work.](https://github.com/LeoStehlik/local-llm-coding-bakeoff/tree/e2f2927925a44d59bcb3fd1138c2f57f9351337e/results/qwen4-early-2026-12-30/)

## The request that started this

On 29 December, our [two-pass coding agent](https://github.com/LeoStehlik/local-llm-coding-bakeoff/blob/3e2aa72cef703fbd469823de1bdc7798af65562c/docs/qwen4-two-pass.md) repeated a 2,174-token passage nine times in a row during one SQLite turn. We went back to the same 26,844 input tokens, including the original cache state. We tried stock Qwen4, a neutral second pass and every saved export from the original run. Each got two attempts with the same pair of sampling seeds and a limit of 8,192 output tokens. No draft model. No part of the old answer in the input.

![Development accuracy climbed to 57/60. Only updates 25 and 100 requested a tool within both 8,192-token budgets.](checkpoints.svg)

| Profile | Training examples seen | Development answers / 60 | Output IDs, seed 1 | Output IDs, seed 2 | Turns with a valid tool request | Time for both |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Single pass | — | — | 6,223 | 8,192* | 1/2 | 341.42 s |
| Neutral two-pass | — | — | 6,223 | 8,192* | 1/2 | 485.10 s |
| Update 0 | 0 | 4 | 6,223 | 8,192* | 1/2 | 484.83 s |
| **25** | 100 | 9 | 8,135 | 4,026 | **2/2** | 415.06 s |
| **100** | 400 | 32 | **341** | **235** | **2/2** | **52.49 s** |
| 225 | 900 | 51 | 7,685 | 8,192* | 1/2 | 530.56 s |
| 450 | 1,800 | 55 | 7,865 | 8,192* | 1/2 | 536.63 s |
| 675 | 2,700 | 55 | 8,192* | 8,192* | 0/2 | 546.50 s |
| 900 | 3,600 | 57 | 4,585 | 8,192* | 1/2 | 434.13 s |

`*` The output hit our cap. We do not know how long it would have continued. Times include processing the remaining 19,394 prompt tokens after reuse. They exclude loading the worker and priming the cache.

**Only 25 and 100 asked for a tool on both seeds.** There were no direct source or test edits in any of the 18 replies. On seed 2, update 100 asked to run tests after 235 tokens. Update 450 on seed 1 requested the same action after 7,865 tokens. The final 51 token IDs matched exactly. Different seeds, same tool call. We checked the proposed calls here without executing them.

**None of the 18 replies reproduced the original back-to-back loop.** The original seed was unavailable. The detector still finds the loop when we cut the old response to the same 8,192-token budget. On the new samples we also checked repeats separated by other text. On seed 2, stock, neutral and update 0 each reused 1,969 positions in repeated reasoning spans of at least 256 tokens. Those three profiles generated identical IDs on each seed. Update 675 repeated 623 positions on seed 1.

## One token explained most of an alarming number

We also gave each checkpoint the **actual failed history** through output token 5,931. We then calculated the probability of copying the exact next 248 tokens, always supplying the original preceding tokens. At update 100 that probability was **0.079%**. At 900 it was **80.82%**.

| Update | Exact 248 tokens given the lead-in | Target was first choice | Product of the other 247 factors |
| --- | ---: | ---: | ---: |
| 100 | 0.079% | 247/248 | 99.72% |
| 225 | 3.39% | 247/248 | 99.74% |
| 450 | 47.34% | 247/248 | 99.87% |
| 675 | 47.47% | 247/248 | 99.94% |
| 900 | 80.82% | 248/248 | 99.91% |

All five were most uncertain at offset **5,977**. At that point the choice was between a colon and “into”. The other factors still assume the original word choice throughout. That is why the enormous difference in the product tells us very little about how often an agent gets stuck. The [conditional scores](conditional/) and the [free replies’ measurements](replays.json) answer different questions.

On the new SQLite ticket, update 100 found a different 669-token passage and repeated it 35 times. Update 900 repeated a 1,071-token passage 18 times. Then it spent nearly eight minutes alternating between two file reads with unchanged results. Update 25 made 31 distinct tool calls and still left no code. Choosing the checkpoint that looked least likely to copy the old passage would have missed all of this.

## What passed the short tests

We ran updates 25, 100 and a separate continuation from 25 through the original 63 checks and compared them with the archived stock and 900 runs. All 14 programming requests used **xhigh** with a 2,048-token limit. The earlier saved turn and the new OpenCode ticket both used **low**. We compare profiles within each workload.

| Profile | Programs / 14 | Original checks / 281 | Extra checks / 896 | Distinct inputs passed / 1,138 | Output tokens for the 14 | Time for the 14 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Single pass | 10 | 204 | 670 | 845 | 11,703 | 258.30 s |
| Single pass with MTP | 11 | 217 | 704 | 884 | 12,151 | 168.77 s |
| **25** | **14** | **281** | **896** | **1,138** | 12,335 | 385.57 s |
| 100 | 11 | 230 | 731 | 932 | 6,359 | 203.67 s |
| 900 | 12 | 261 | 839 | 1,061 | 7,239 | 237.03 s |
| Follow-up, 25 + 72 | 12 | 242 | 798 | 1,010 | 11,206 | 349.28 s |

The extra checks reuse the same 14 submissions. We counted distinct inputs within each problem so repeated fixtures cannot inflate the last score. Update 100 passed all the original invoice checks, then failed three extra ones. Update 900 missed calendar and running-total cases. Both single-pass profiles ran out of room on the invoice and calendar tasks.

| Profile | Harder choices / 8 | Tool choice / 8 | Direct answer / 12 | Typed calls / 12 | Images / 4 | Cache returns / 5 | Separate chart checks / 12 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Single pass | 6 | 8 | 5 | 12 | 4 | 5 | 8 |
| Single pass with MTP | 7 | 8 | 5 | 12 | 4 | 5 | 8 |
| 25 | 6 | 8 | 5 | 12 | 4 | 5 | 8 |
| 100 | 6 | 8 | 8 | 12 | 4 | 5 | 12 |
| 900 | 8 | 8 | 5 | 12 | 4 | 5 | 12 |
| Follow-up, 25 + 72 | 8 | 8 | 5 | 12 | 4 | 5 | 9 |

Update 25 took **2.28 times** as long as stock with MTP on those 14 programs. Update 900 got all eight harder choices right. The earliest checkpoint did best on one particular coding test, with a real time cost.

### How many tokens would pay for the extra work?

On the 14 short programs, stock with MTP accepted 7,054 of 8,765 draft tokens. It decoded 12,151 tokens in 159.63 seconds, or 76.12 tokens/s. Update 100 decoded at 32.66 tokens/s. At that rate it had room for about **5,214 tokens** to tie on decode time. It used **6,359**, nearly 48% fewer than stock, and still spent 194.68 seconds generating. The target would have been about 57% fewer. This calculation excludes prefill and tool time.

## The same retraining rule hit a different limit

We took update 25 and applied [the same 72 updates we tried on 900 yesterday](../qwen4-t2-2026-12-29/continuation/). We wanted to see whether it could learn to end reasoning, act and recover after repetition with 97 updates in total. We chose the parent after the two early agents had left empty checkouts on the new ticket. We fixed the extra run before scoring 900. This result is exploratory.

| Starting checkpoint | Close at the right point / 8 | Recover after copying / 3 | Other tokens correct / 292 | Output rows at the cap after 72 updates |
| --- | ---: | ---: | ---: | ---: |
| 25 | 1 → 1 | 0 → 1 | 280 → 282 | 130,599 / 131,072 (99.64%) |
| 900 | 1 → 7 | 0 → 3 | 281 → 291 | 39,354 / 131,072 (30.02%) |

We supplied the preceding history on each of the eight examples. The recovery cases are a subset of the eight. At 25 the one correct decision changed. It lost `dev-0` and gained `dev-7`. The starting measurements already include the initial 55% scaling of the mixer output rows. See [the checks for update 25](action-25/) and [those for update 900](../qwen4-t2-2026-12-29/continuation/).

Every mixer row could grow to at most 65% of its own length in the parent. The combined L2 norm of the parent’s 16 output matrices was **0.181** at update 25 and **3.397** at update 900. The same percentage applied to weights that differed by 18.8× in aggregate. After only 24 additional updates from 25, all but one of the 131,072 rows had reached the limit. The limit applies to length. The rows can still change direction.

The continuation took 34m04s on the training clock, using the existing captures. On the short tasks it gained two harder choices and lost two programs. Its calendar answer had a syntax error. Its path solution passed 33 of 46 original cases and 30 of 64 extra cases. Both replies ended with a stop signal. Each problem had passed at update 25. On the new agent ticket, the continuation made 33 distinct tool calls and still left an empty patch.

This gives us a reason to check how we set those limits before reusing a continuation recipe. The two parents also have different learned weights throughout the adapter. These runs cannot tell us whether relaxing the limit would improve the coding result.

## Why we can’t infer a best update count

We used the [original training run](../qwen4-t2-2026-12-29/), before the separate [72-update continuation](../qwen4-t2-2026-12-29/continuation/). Both 25 and 100 were still warming up on the 900-update learning-rate schedule. The first 100 examples already covered all 22 task families. The longest example in the entire run had 4,344 tokens.

The [optimiser log](../qwen4-t2-2026-12-29/training/updates.jsonl) reached update 25 after **11m25s**, update 100 after **42m34s** and update 900 after **6h00m39s**. These elapsed times include validation at earlier checkpoints. They exclude preparing the input activations and validating the checkpoint just reached.

There was **no Qwen4 export at 150**. Our Glimmer adapter came from update 150 of a 225-update schedule. The same update number on a 900-update run would represent a different learning rate and a different model. A short training run with its own decay schedule would be a new experiment.

## Check the numbers

Read the [method and limits](METHOD.md), the [training records](adapter-progress.json), [short control results](controls/), [extra fixtures’ grades](supplement/) and [the new SQLite ticket and patches](https://github.com/LeoStehlik/local-llm-coding-bakeoff/tree/e2f2927925a44d59bcb3fd1138c2f57f9351337e/results/qwen4-early-2026-12-30/).

Keep the December 29 study alongside this one. From this directory in the checkout, with Python 3.11 or later, run

```bash
python3 -ISB verify.py
python3 -ISB count_windows.py
python3 -ISB chart.py --check
```

The verifier checks file digests, recalculates the sampling products, checks the matched inputs and tallies the scores. Repeating the private model runs would require the original worker, weights and tool histories. The new SQLite patches can be tested independently with no model.

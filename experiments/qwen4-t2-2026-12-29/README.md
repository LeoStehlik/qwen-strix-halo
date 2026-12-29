# We taught Qwen4 to answer after reasoning had already stopped

29 December 2026 · Skeptikal Strata on Strix Halo · Experimental Q8_0 and BF16 PLE two-pass adapter

**The second pass solved 12 of 14 short coding tasks. Then it spent nearly an hour in OpenCode before making its first edit.** Both results came from the same adapter. The prompt format explains why our development score gave us so little warning.

[Controls](controls/) · [Training measurements](training/) · [HTTP checks](http/) · [OpenCode results and repetition diagnosis](https://github.com/LeoStehlik/local-llm-coding-bakeoff/blob/main/docs/qwen4-two-pass.md)

**Follow-up.** We [continued for 72 updates](continuation/) with longer examples, explicit decisions about when to act and a limit on each mixer's output weights. On a new caption ticket the first edit took 54 seconds and all 298 independent checks passed. We then [repeated the original SQLite ticket](https://github.com/LeoStehlik/local-llm-coding-bakeoff/tree/main/results/qwen4-t2-2026-12-29/retry) and got a patch in 18m26s. It passed 13/14 acceptance checks.

## What ran

One AMD Radeon 8060S (gfx1151), Qwen4-35B-A3B with frozen Q8_0 weights and BF16 PLE. We run layers 12 through 27 twice with separate inference state. The adapter has 16 rank-32 mixers between passes and 56 rank-16 low-rank updates. We trained 12,320,768 parameters locally. The sidecar occupies 49,301,200 bytes. The [identity record](identities.json) pins the base files, executable and sidecar.

Before measuring the trained adapter we compared three controls. We ran the published worker, the new binary in single-pass mode and the new binary with the second pass enabled and its learned contributions zeroed. They agreed on the recorded checks across 98 probes and 421 generated tokens. We also [tested prompt reuse](replay/) independently. All 17 direct replays and all six returns agreed with their fresh references. Fourteen direct replays and five returns had positive reuse.

## What 900 updates bought us

We used 3,600 distinct prompts across 22 task families, four examples per update, once through the data. There were 900 examples with a tool result in the conversation and 301 that required a tool call. Only 17 sequences exceeded 4,096 tokens. The longest was 4,344.

**Every training example supplied the closing reasoning marker.** We rendered the xhigh template and provided an empty, closed reasoning span. The loss covered the answer and its terminator. The model received no signal about when to finish thinking. Our failed SQLite turn later began at 26,844 tokens, with reasoning open.

| Update | Examples used | Complete sequences out of 60 | Target tokens correct out of 2,785 |
| ---: | ---: | ---: | ---: |
| 0 | 0 | 4 | 2,446 |
| 25 | 100 | 9 | 2,486 |
| 100 | 400 | 32 | 2,699 |
| 225 | 900 | 51 | 2,743 |
| 450 | 1,800 | 55 | 2,772 |
| 675 | 2,700 | 55 | 2,778 |
| 900 | 3,600 | 57 | 2,781 |

This table uses teacher forcing. At each position the model sees the correct preceding tokens. We used the 60 examples to choose the checkpoint, ranking complete sequences first. They share wording with training exercises. The 99.86% figure applies only to these target positions. With free generation after the same closing marker, the native worker produced 5/60 exact replies on [one pass](development/one.jsonl) and 57/60 on [two](development/two.jsonl).

The HIP input capture took about 1h04 and training including validation took 6h02m31s. Integrating the AMD PPT sensor gave 0.127 kWh for capture and 0.720 kWh for training. The sensor covers the processor package. A wall meter would also include the rest of the machine. PyTorch peaked at 61.92 GiB allocated. Available system memory stayed above 28 GiB in the samples.

## Ask the same question at the same effort

For the HTTP comparison we fixed the prompts, effort and output limits **within each row**. We ran one process at a time. The first two columns isolate the extra pass with drafting off. The last column is the ordinary single-pass configuration with a multi-token predictor (MTP) at depth three.

| Task | Effort | One pass | Two passes | One pass + MTP |
| --- | --- | ---: | ---: | ---: |
| Python and SQLite, all checks required | xhigh | 10/14 | 12/14 | 11/14 |
| Harder multiple choice | xhigh | 6/8 | 8/8 | 7/8 |
| Multiple-choice tool decisions | xhigh | 8/8 | 8/8 | 8/8 |
| Short direct replies | Off | 5/12 | 5/12 | 5/12 |
| **Subtotal above** | Paired | **29/42** | **33/42** | **31/42** |
| Calls with actual tool schemas | xhigh | 12/12 | 12/12 | 12/12 |
| Solid colour images | Off | 4/4 | 4/4 | 4/4 |
| Repeat, follow-up, correction and return | Off | 5/5 | 5/5 | 5/5 |
| Reading three benchmark tables | xhigh | 8/12 | 12/12 | 8/12 |

The chart score demands the exact requested string. All four misses on each single-pass arm began with the right value. Three added Markdown bold and the fourth also added an explanation. The four gains reflect format compliance. We have no evidence here of better visual recognition.

There are 75 responses per arm. Several use the same picture or conversation. Treat them as related probes. The [paired records](http/comparison.json) and [program checks](http/two/returns.checked.json) preserve the breakdown.

| Same 14 coding tasks | One pass | Two passes | One pass + MTP |
| --- | ---: | ---: | ---: |
| Individual checks passed | 204/281 | 261/281 | 217/281 |
| Generated tokens | 11,703 | 7,239 | 12,151 |
| Reasoning within that total | 8,006 | 5,644 | 8,699 |
| Aggregate decode, tokens/s | 46.80 | 32.77 | 76.12 |
| Total wall time | 258.30 s | 237.03 s | 168.77 s |

Against plain one pass, the loop gained three programs and lost one. It recovered invoice allocation, missing keys in a parent chain and a latest-revision query. It lost a running balance test when the first change was NULL. Both failed the calendar problem. A program counted only when it finished normally and every test passed.

The two-pass worker needed fewer tokens. That saved 21.27 seconds against plain one pass, yet it took 68.26 seconds longer than stock with MTP. Holding token counts and all other costs fixed, it would need 47.42 decode tokens/s to match the latter.

## Why we left drafting off for two passes

On eleven direct requests [the existing drafter](draft/two-ab.json) lifted two-pass decode from 32.97 to 54.20 tokens/s and accepted 610 of 746 proposals. The first score vector matched in 10/11 and the entire output in 7/11. The [single-pass control](draft/one-ab.json) also matched 7/11 complete outputs. These were capped probes. We never measured an end-to-end drafted two-pass coding run, so 54.20 cannot be substituted into the table above.

## What changed our decision

Both hour-long OpenCode attempts timed out. Stock with MTP left a useful patch. The two-pass build left six TypeScript errors. Lowering effort on another job still produced consecutive verbatim copies thousands of tokens long. That observation changed the next training objective. The [coding report](https://github.com/LeoStehlik/local-llm-coding-bakeoff/blob/main/docs/qwen4-two-pass.md) separates the first wrong turn from the probability of continuing a copy already in progress.

**Keep single pass as the daily Qwen4 configuration.** These are research results. The [public 2026.12.3 preview](../qwen4-replay-2026-12-28/) addresses consistent prompt replay and contains no such two-pass adapter.

## Recheck without a GPU

Run `python3 -ISB verify.py` here with Python 3.11 or later. It checks the training counts, checkpoint selection, sensor integrals, three controls, replay results, HTTP measurements, program scores and drafting experiment. Run `python3 -ISB continuation/verify.py` to check the follow-up. Files contain measurements, hashes and per-position match flags. Private conversations, generated code, original model inputs and weights are excluded. This lets you verify the published calculations. A fresh training run would require the original data and code.

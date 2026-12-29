# Teaching Qwen4 when to stop and act

29 December 2026 · Qwen4-35B-A3B · Skeptikal Strata on AMD Strix Halo

The [initial run](../) trained every example with the reasoning span already closed. During an OpenCode job the model spent 31,557 positions on [exact consecutive copies](https://github.com/LeoStehlik/local-llm-coding-bakeoff/blob/9f3a7b918ce348a77797afe9eab616e18230c310/docs/qwen4-two-pass.md). Reducing the reasoning setting had left room for a 24,576-token reasoning segment.

## One continuation from update 900

We fixed the stopping point at **72 more updates** before starting. We did not change the Q8_0 backbone, BF16 PLE, inference binary, sampler or number of passes. The first run's 900 updates and this run's 72 use different data and objectives.

| Problem | Training change | What it can tell us |
| --- | --- | --- |
| The model saw only closed reasoning in the original corpus | Supervise the closing token at an action point and score the following tool call or answer. Include a penalty for closing before a pending status note. | Whether the model learns the labelled transition without giving up the target answer |
| The learned mixers increased the probability of copying a supplied passage | Freeze the mixer inputs, normalisation and gates. Start output rows at 55% of their original L2 norm and cap each row individually at 65%. Penalise starting another copy of a repeated note. | Whether less feedback and a direct competing target can work together |
| The failed request was longer than anything in training | Include 24 new sequences above 4,096 positions, four at least as long as 26,844. The longest sequence including its final target is 27,618 tokens. | Whether the training path carries the full prefix and a long job can reach an edit |

Each update uses three new examples plus one anchor from the original training split. The new examples comprise 72 actions, 72 recoveries and 72 cases that discourage closing prematurely. Of the 216 new examples, 173 require tool calls. The state notes and repeated lines are synthetic. None of the observed SQLite output was used as training material.

We drew 72 distinct anchors from the original 3,600 training rows. The new examples contribute 524,858 model input positions and the anchors add 90,116. This is a count of **614,974 input positions** across updates, not the number of supervised labels. We included low, high and xhigh templates. The frozen model's distribution regularises the answer after the closing token.

For inputs above 4,096 positions we compute the full prefix with the current weights and preserve convolution, attention and recurrent state. Only the final 512–575 positions contribute gradients. The 32,768-token capture limit is independent of the larger serving limit. The instrumented capture executable is distinct from the inference executable. Both digests are recorded in [plan.json](plan.json).

## Reading the evidence

[Examples](examples.jsonl) lists lengths, prefix hashes, effort, action families and whether each example uses a tool. [Updates](updates.jsonl) contains one row per optimiser update. `stop_top` counts correct closing-token decisions among the three new examples. `hits` and `n` refer to the other supervised tokens, which include the anchor.

The [starting diagnostic](check-0.json) already includes the 55% scaling. The [end diagnostic](check-72.json) uses the same eight held-out fixtures. We give the model the preceding tokens at each decision. We never selected a checkpoint by this small set. A closing marker in the right place on supplied history cannot guarantee that free generation ever reaches it.

Run `python3 -ISB verify.py` with Python 3.11 or later. It checks all 72 batches against the original training index, the checkpoint summaries and the development decisions. The integrated [capture](actcapture.csv) and [training](acttrain.csv) readings are AMD package power over the sampled intervals. They exclude other components and cannot establish electricity consumption at the socket.

## What moved

| Eight held-out cases with the preceding tokens supplied | Scaled at step 0 | After 72 updates |
| --- | ---: | ---: |
| Closing marker ranked first at the labelled point | 1/8 | 7/8 |
| After a repeated synthetic note | 0/3 | 3/3 |
| Answer tokens correct given the expected history | 281/292 | 291/292 |
| Mean negative log probability of the closing marker | 6.056 | 1.579 |

The closing decision got better on seven examples and worse on one. The loss is worth keeping visible. On a low-effort action case the closing marker's negative log probability rose from 0.07 to 12.03 even though the next 67 answer tokens were all correct when we supplied that marker. Getting the answer right after a forced transition can still hide a bad decision about when to act.

All 131,072 mixer output rows respected the cap within rounding tolerance at export. The final mean ratio was 60.07%. This is a weight norm ratio. The injected signal also depends on the input. The original, unscaled update-900 adapter was not evaluated on these eight cases.

The optimiser ran for 34m05s. The measured training interval including setup and final checks lasted 35m45s. Capturing the new examples took another 6m46s. The two sampled intervals together account for 0.083 kWh of package energy. The device stayed at or below 84°C at the sampled edge sensor. No rented GPU was used.

The tested sidecar is 49,301,288 bytes, SHA-256 `f950b67f8393ce57b9ab2fe603c066ea620c0ddaffecea777f5dd859f7dd4a72`. The exports at 24 and 48 are records of training progress. They were never competing candidates on the coding ticket.

## Did it make a real edit?

Yes. On [one fresh OpenCode caption ticket](https://github.com/LeoStehlik/local-llm-coding-bakeoff/tree/main/results/qwen4-t2-2026-12-29/action), the second task call carried 27,814 tokens after reading the case file. The first edit appeared at 54 seconds and handover at 1m55s. The patch passed all 298 independent checks. All three new tests caught faults in the original implementation.

## Did the same SQLite job finish?

Yes. In a separate [repeat of the original SQLite ticket](https://github.com/LeoStehlik/local-llm-coding-bakeoff/tree/main/results/qwen4-t2-2026-12-29/retry), the first task request matched the initial attempt byte for byte. The original run reached the 25-minute limit without editing. The revised adapter finished in 18m26s. Worker output fell from 42,439 to 21,464 task tokens. The short caption run had no sufficiently long reasoning segments to test for copies. The SQLite repeat had 16. We found no long exact copies in those segments.

The patch passed 13/14 acceptance checks, all 157 existing regressions and 104/104 write-order checks. It tried to read a generated primary key from an input that never contained it. One paired run cannot establish a reliable completion rate. We changed three training choices together. The adapter stays experimental and the daily Qwen4 service remains single pass.

## Does the improvement hold at high reasoning?

The [high-effort attempt on the same ticket](https://github.com/LeoStehlik/local-llm-coding-bakeoff/tree/main/results/qwen4-t2-2026-12-29/high) brought back long exact repeats. Two calls reproduced the same 1,382-token cycle at different offsets. Qwen4 generated 91,904 task tokens and reached the hour limit without a handover. Its patch passed the 14 acceptance checks but left wrong final values in 22/104 additional cases. Low passed 13/14 and preserved all 104 final values. Both used the same worker and adapter. The clean repeat scan above applies to the low run only.

## What did the mixers change?

In the [five-way replay](https://github.com/LeoStehlik/local-llm-coding-bakeoff/tree/main/results/qwen4-t2-2026-12-29/mixers), we disabled twelve mixer outputs, all 56 layer updates, or both. The runtime still executed the same second-pass operations. The two-pass variants decoded at 31.35–31.39 tok/s and stock single pass at 44.36 tok/s across the eight failure probes per condition, with the drafter off for all five. Removing weights from the computation graph would require a separate performance experiment.

All five conditions reproduced the later 384-token continuations. The preceding reply already contained five complete copies of the passage. Holding the prompt at 92,390 tokens and keeping one prior copy instead of five reduced exact matching positions from 320 to 91 on both seeds. No tool call followed in the measured window. We kept the per-layer updates and mixers intact in the research artifact and left the daily service on single pass.

# What does a second pass buy Qwen4 with a 2.85 MiB adapter?

30 December 2026 · Qwen4-35B-A3B Q8_0 and BF16 PLE · Goldcrest lab build based on [2026.12.5](https://github.com/LeoStehlik/goldcrest/tree/b448e7ee97749090d8f13c1dade78a0b9902281a) · AMD Strix Halo, Radeon 8060S

We asked Qwen4 to add Table.get_many to sqlite-utils. At 25 minutes neither worker had changed a file. We kept both running with 65,536 tokens each. One pass ran out with an empty patch. Two passes put a working SQLite method on disk at **33m50s**, after 59,967 generated tokens. It passed all 20 original checks. It also missed a name collision we found afterwards. Even at 45 minutes it had left us without tests or a handoff.

We trained five connections from scratch in 40 updates on one AMD Strix Halo. The earlier adapter changed the transformer layers. This one leaves all 40 layers frozen. On eight smaller repairs with two seeds each, the initial score was 10/16 against 7/16 for stock. When we answered shell lookups that our original test could not handle, that became **12/16 against 10/16**. Two passes took 448.4 seconds in model calls against 326.7. We kept the new adapter in the lab.

[OpenCode ticket, patches and test replay](https://github.com/LeoStehlik/local-llm-coding-bakeoff/tree/main/results/qwen4-light-2026-12-30/)

## Why start over?

Our previous adapter could [repeat a passage for most of a coding turn](https://github.com/LeoStehlik/local-llm-coding-bakeoff/blob/e2f2927925a44d59bcb3fd1138c2f57f9351337e/docs/qwen4-two-pass.md). [Turning twelve of its sixteen mixers off](https://github.com/LeoStehlik/local-llm-coding-bakeoff/blob/e2f2927925a44d59bcb3fd1138c2f57f9351337e/docs/qwen4-two-pass.md#did-fewer-mixers-help) left the learned updates inside the model in place. Even [choosing an earlier checkpoint](https://github.com/LeoStehlik/qwen-strix-halo/tree/b437cfb0ab7540e73f9d86df433950ba9b34cbc4/experiments/qwen4-early-2026-12-30/) left four empty SQLite patches under a 25-minute cutoff.

We kept the backbone and per-layer embeddings frozen. We trained an entry at layer 12 and four mixers from scratch. Each uses rank 16. The entire adapter has 1,490,944 parameters and no changes inside a transformer layer. We borrowed the positions from [Jason Titus's controlled Qwen4 work](https://blog.tiltastech.com/projects/looped-qwen4-controlled-reanalysis/). His published tests and our coding runs used different weights, data and serving software.

## Should two passes ever give exactly the same answer?

![Pass two takes the original input and five learned connections to the first result](loop.svg)

Imagine that layers 12 through 27 calculate `F(x)`. Feeding their result directly back would give `F(F(x))`. We instead save their result, restart at the original `x`, and let the adapter decide how much of that result to bring back in. With all five connections closed, we compute `F(x)` twice. We use separate attention and recurrent state. The original weights do the same work on the same inputs.

That gives us a test we can run before training. At first, **none of five next-token score vectors matched**, even though the same token ranked first every time. One 16-token continuation changed. We found two places where saving state changed the arithmetic. We matched the fast sigmoid used in the ordinary read and reused the ordinary fused normalisation for the batched path.

| Input tokens | First worker | After the sigmoid change | After both changes |
| ---: | ---: | ---: | ---: |
| 1 | 2.45% | Exact | Exact |
| 31 | 6.65% | Exact | Exact |
| 129 | 11.94% | 11.94% | Exact |
| 687 | 17.77% | 17.77% | Exact |
| 1,537 | 19.34% | 19.55% | Exact |

Each percentage is the relative RMS difference across a first-step score vector. Exact means the bytes matched. All 1,241,600 scores and all 80 generated IDs matched after both changes. Four more cold pairs matched around the 4,096-token batch size. [The method and intermediate values](METHOD.md) explain what changed. No evidence here identifies the cause of the old adapter's repetition.

Training opened the connections. The learned adapter changed the score vector on all five inputs and the continuation on three. Bypassing the second pass restored all five stock results. In an independent CPU calculation we held the input to layer 12 fixed and swapped the saved first-pass outputs between positions. This changed the trained entry at all 7,900 positions. It changed none with the gates closed.

## Forty updates

The worker generated three attempts on each of 32 small Python maintenance problems. Of 96 attempts, 62 passed and 60 were eligible for training. We sampled two trajectories per update for 40 updates. The schedule drew 46 distinct examples from 31 tasks, with extra weight on tasks where stock sometimes failed.

We chose update 40 by the [rule set before training](protocol.txt). On the 13 successful trajectories reserved for development, loss fell about 3.9% and agreement with the recorded top token fell from 7,285 to 7,263 out of 7,900. The two measures ask different questions. Neither scores a new program. The [training replay](METHOD.md) also has measurable arithmetic error. We used the actual HIP worker for both coding comparisons.

## Did we reproduce the Titus loop?

We found the same place to send the result back in. The amount of feedback is different. We checked the step-40 Titus checkpoint used in [our earlier Talus runs](https://github.com/LeoStehlik/local-llm-coding-bakeoff/tree/e2f2927925a44d59bcb3fd1138c2f57f9351337e/results/qwen4-t2-2026-12-29/talus/). It has a rank-128 entry, four rank-128 mixers and 202 zero LoRA output matrices. It also learns normalisation gains and can change the scale of the state already moving through layer 15, 19, 23 or 27. Our smaller adapter holds both of those fixed.

We took the same 7,900 saved first-pass positions from Q8_0 and evaluated both sets of connections on the CPU in FP32. We measured how large a correction each one would add, relative to the scale of the state receiving it.

| Point of feedback | Titus, rank 128 | Goldcrest, rank 16 | Goldcrest / Titus |
| --- | ---: | ---: | ---: |
| Layer 12, total change | 1.451% | 1.651% | 1.14× |
| Layer 12, state term | 1.415% | 1.020% | 0.72× |
| Layer 12, projected term | 0.257% | 1.250% | 4.87× |
| Layer 15, projected term | 0.169% | 1.249% | 7.39× |
| Layer 19, projected term | 0.155% | 1.387% | 8.97× |
| Layer 23, projected term | 0.156% | 1.404% | 9.00× |
| Layer 27, projected term | 0.148% | 1.419% | 9.60× |

At layer 12, two terms combine to change the input. Their RMS values do not add directly. The total changes look close, but the projected part is nearly five times larger in our adapter. At each later point the table measures the contribution from the first pass in units of each receiving stream's RMS. It excludes the separate rescaling of the current state in the Titus adapter. The [Talus combine kernel](https://github.com/aiordanescu/talus-public/blob/c3b7e597b4641f0a8494b22bb47d51c26a590f4e/src/kernels/cuda/loop_adapter.cu#L497-L532) shows both terms.

That comparison holds the inputs still. It measures neither the direction of the correction nor its effect on a finished answer. We did not run Titus end to end on our Q8_0 model. Our two earlier Talus runs took about 22 minutes each. They used UD-Q4_K_XL on a different SQLite task, UPSERT. We cannot put those times beside this get_many result as a race.

If we change one thing next, hold the entry fixed and reduce only the four later feedback terms. That would test the difference we actually measured. A new long training run would change several things at once.

## Eight unseen repairs

Both arms had two seeds per task, xhigh reasoning and 2,048 generated tokens per attempt, including tool calls. Each solution had to pass two sets of checks in a fresh container. The two attempts on each problem share a prompt. We have eight distinct tasks.

| Same unseen problems | One pass | Two passes |
| --- | ---: | ---: |
| Verified attempts | 7/16 | 10/16 |
| Solved with both seeds | 2/8 | 4/8 |
| At least one seed | 5/8 | 6/8 |
| Generated tokens | 11,120 | 10,875 |
| Worker calls | 27 | 32 |
| Time in calls | 254.6 s | 344.1 s |

Two passes kept all seven stock successes. The new successes were `render_span` (3109), `top_runs` (6431), `clamp_order` (6431). The check for consecutive copies at least 64 tokens long found none within an individual generation. Total call time increased 89.4 s (35.1%) despite generating 245 fewer tokens.

## What the short test missed

The harness advertised a shell, yet it supplied only file reads. Four stock attempts and five two-pass attempts asked for a shell instead. **Two of the three apparent gains came on attempts that had stopped at that gap.**

We froze the original scores. We then wrote [a separate protocol](follow-up.txt) after seeing stock and part of the second arm. We answered the nine lookups in a read-only two-file checkout with no network. The original generated tokens stayed fixed. Only the unused part of each 2,048-token allowance remained. The limit of two tool responses per attempt also stayed in place. This diagnostic uses reviewed commands and only two files. OpenCode had the full repository and a functioning shell.

| Same generated prefixes | Stock | Rank 16 |
| --- | ---: | ---: |
| Shell lookups answered | 4 | 5 |
| Extra attempts passing | 3 | 2 |
| All passes after continuation | 10/16 | 12/16 |
| Patches submitted | 12 | 12 |
| Total generated tokens | 14,287 | 14,162 |
| Time in calls | 326.7 s | 448.4 s |

With those calls answered, the two-pass worker produced three new successes and lost one that stock had solved. Both workers submitted twelve patches. Stock passed ten. All twelve two-pass patches passed. The loop used 125 fewer tokens and spent 121.7 extra seconds in inference, a 37.3% increase. These times combine the original calls with the extra calls. Each pair of seeds shares one task, so sixteen attempts cover only eight problems.

After these replies, two-pass gains were `join_catalogue` (3109), `top_runs` (6431), `clamp_order` (6431). Its losses were `group_pairs` (3109). Arrows below show only the changes resulting from answering a shell request. A failed patch reached the tests. A limit means no usable edit before the cap. A remaining shell request could not advance further.

| Repair | Seed | Stock | Rank 16 |
| --- | ---: | --- | --- |
| `best_streak` | 3109 | Pass | Pass |
| `best_streak` | 6431 | Pass | Pass |
| `render_span` | 3109 | Shell → Pass | Pass |
| `render_span` | 6431 | Pass | Pass |
| `join_catalogue` | 3109 | Fail | Shell → Pass |
| `join_catalogue` | 6431 | Shell → Pass | Shell → Pass |
| `bucket_lines` | 3109 | Limit | Limit |
| `bucket_lines` | 6431 | Limit | Shell → Limit |
| `apply_path` | 3109 | Pass | Pass |
| `apply_path` | 6431 | Pass | Pass |
| `top_runs` | 3109 | Pass | Pass |
| `top_runs` | 6431 | Shell | Pass |
| `clamp_order` | 3109 | Fail | Shell |
| `clamp_order` | 6431 | Limit | Pass |
| `group_pairs` | 3109 | Shell → Pass | Shell |
| `group_pairs` | 6431 | Pass | Pass |

## Check the evidence

Run from this directory with Python 3.10 or later. The first command checks the measurements and their hashes using the standard library. The other two execute the proposed fixes in disposable containers. Supply a local Docker image with Python 3.12 or 3.13 on its PATH. Docker will not pull an image.

```sh
python3 -ISB verify.py
python3 -ISB fixtures/replay.py --image "$PYTHON_IMAGE"
python3 -ISB fixtures/replay.py --image "$PYTHON_IMAGE" --follow-up
```

[Methods and selection](METHOD.md) · [Hardware and build identities](identity.json) · [Tiny repair results](blind.json) · [Shell follow-up](follow-up.json) · [System samples](resources.json)

This is a research result. The public Goldcrest build and its defaults are unchanged. The study contains test code and aggregate measurements. It omits generated reasoning, model weights, user conversations, activations and timings from unrelated traffic. Replaying a grade does not rerun inference.

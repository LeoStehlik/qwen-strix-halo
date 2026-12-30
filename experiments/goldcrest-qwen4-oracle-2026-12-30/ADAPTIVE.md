# Can changing batch size beat a better drafter?

[Benchmark](README.md) · [GPU profile](ENGINE.md) · [How to reproduce](METHOD.md)

Give Qwen4 a draft with a mistake every ten positions. On one starting offset our scheduler took 102 rounds for 512 tokens. Move that first mistake one position later and the same rule took 52 rounds. We made one change to the scheduler. After it committed a full seven followed by a partial seven twice in a row, we gave it one try at sixteen. That brought the slow case down to **54 rounds**.

![Why the probe breaks the seven, three loop](timeline.svg)

A coloured box is one token we kept. Blue is a matching guess. Gold is the token Qwen4 supplies, including corrections. A pink mark shows a mistake in the proposal file. The numbers below each batch give rows checked, tokens kept and measured round time. The first two timelines start at the ninth timed token on the Python request. The last starts at the first timed token on a second replay.

## When paying for fewer rows works

Leo suggested dropping the width on a rejection and growing it again on a clean round. We tested the idea twice. First we specified exactly which tokens an imaginary drafter would get wrong and paid the GPU to verify every round. Then we made the real MTP drafter choose a new width inside the worker.

For the simulated drafter we started at five rows, then climbed through seven, twelve and sixteen. The first wrong guess sent the next round back to five. We skipped eight because the timing sweep shows a jump there. We computed the schedule from past decisions only and checked every transition against the GPU trace. This version still hands the proposals to the verifier for free.

| Injected mistakes | Fixed 5 | Fixed 7 | Fixed 16 | Adaptive 5 to 16 |
| --- | ---: | ---: | ---: | ---: |
| 5% at random, four prompts | — | 139.6 | 151.6 | 135.8 |
| 10% at random, four prompts | — | 123.2 | 110.6 | 114.1 |
| 20% at random, four prompts | 94.2 | 91.9 | 66.8 | 91.8 |
| One every ten positions, Python prompt | — | 118.7 | 137.6 | 128.4 |
| Three runs of seventeen wrong, same prompt | — | 105.3 | 90.1 | 126.3 |

All rates are committed tok/s. The last two rows each have 51 wrong positions out of 512. We used the original Python request here, whose continuation was still reasoning. The scheduled mistakes were in the same places for every policy within a row.

**The sixteen-row worker lost 3.485 seconds on 48 batches that failed on the first token.** The adaptive policy hit the same number of immediate rejections and lost **1.741 seconds** on them. Its full run took 4.055 seconds against 5.681. These breakdowns count only fully observable offers. A run of bad guesses is a strong reason to get cheaper fast. A single random rejection told us very little about the next batch.

The [sensitivity sweep](scenarios.json) used 128 new placements per error count and a fixed cost per width. At 51 errors in groups of up to eight, the schedule averaged about 123 tok/s against 106 for the best of the four fixed widths. Random locations gave 117 against 124. Those are projections using the measured mean times.

### Did the last round tell us when to go wide?

The usual yes or no test for a rejection throws away useful information. A sixteen-row batch takes 72 ms. At a target of 120 tok/s, delivering nine tokens already pays for that round. That suggests keeping sixteen after a late miss, even if some of the guesses were wrong.

We turned this into a second controller. It starts at sixteen, drops to seven below nine delivered tokens and drops to two after two consecutive first-guess failures. A single correct guess gets it out of two. Two clean rounds of seven promote it to sixteen. [The controller](guard.py) only sees the previous width and the number of consecutive matches.

With the first error at position ten the two rates came within 0.1 tok/s of each other.

| Schedule | Three bursts, tok/s | Every ten positions, tok/s |
| --- | ---: | ---: |
| Fixed sixteen | 90.13 | 137.62 |
| Reset to five after any rejection | 126.26 | 128.42 |
| Keep profitable wide rounds, protect against first-token failures | 137.95 | 138.04 |

The neat result hid a flaw. Move the first mistake from position ten to eight, keeping the ten-position spacing, and the controller stays at seven after its first downshift. It keeps delivering **seven, three, seven, three**. The second clean seven it needs to go wide never comes.

### One experimental round

Leo's suggestion was to wait for two consecutive clean–partial cycles at seven, then try sixteen once. A partial means accepting at least one guess but fewer than six. Keep sixteen if that probe delivers nine or more tokens. An immediate failure breaks the pattern. All the previous protection against successive first-guess failures stays in place.

![GPU timing for all ten rotations of the 51-error pattern](offsets.svg)

At offset eight, **102 rounds became 54**. That is a 47.1% drop in rounds. Elapsed time went from **4.306 to 3.742 seconds**, a 13.1% drop. At the same length that raised throughput from **118.9 to 136.8 tok/s**. The original 4,305.8 ms allowed 79.74 ms per round at 54 rounds. The new schedule used 69.30 ms.

It also offered 774 draft tokens instead of 621. With zero fixed draft cost the extra 153 proposals can each cost at most 3.68 ms before the saving disappears. With a fixed overhead per batch the schedule gets some time back because it makes 48 fewer batches. **There is no real fifteen-token drafter in these measurements.**

### Did it get out every time?

**Yes.** On each of the eight stuck schedules, one probe accepted nine guesses and committed ten tokens. No probes fired at offsets nine and ten. In those two controls, every measured width, acceptance and commit count matched the original schedule. Timing still varied by up to 100 ms over about 3.7 seconds.

| First mistake | Rounds before → after | Elapsed before → after | Pooled tok/s before → after |
| --- | ---: | ---: | ---: |
| Positions 1–8 | 820 → 432 | 34.715 → 30.037 s | 118.0 → 136.4 |
| Positions 9–10 | 104 → 104 | 7.398 → 7.506 s | 138.4 → 136.4 |
| All ten | **924 → 536** | **42.113 → 37.543 s** | **121.6 → 136.4** |

Each row pools independent worker processes. Every offset uses the **same** 512 positions of the same Python continuation. This tests where a periodic error lands. It gives us ten phases of one workload. The two inactive controls show why I would ignore a small timing difference on an unchanged schedule.

Across all ten, an average **78.57 ms per new round** would have tied the original. We measured **70.04 ms**. Width selection changed how the GPU calculated some scores. Before substituting the reference text, the top choice differed from the one-row reference at 137 of 5,130 positions without the probe and 141 with it. The counts include each process's first token. Comparing 137 with 141 cannot tell us whether either answer would be better.

The important caveat for a real drafter is what it charges per round and per extra guess. The probe avoided 388 rounds, requested 1,200 additional guesses, and saved 4,570.6 ms of verification. If each round has fixed drafting cost F and each candidate adds C milliseconds, the projected saving in milliseconds is **4,570.6 + 388 × F − 1,200 × C**. With F at zero that gives us **3.81 ms per extra guess** to break even. At 2 ms we still save 2.17 seconds. At 4 ms we lose 0.23 seconds. A parallel drafter whose entire additional cost is 4 ms per round would save 6.12 seconds. These are cost projections on a fixed sequence.

The smallest break-even allowance across the eight affected offsets was **3.27 ms per extra guess**, at offset seven. A 2 ms marginal cost would have kept all eight ahead, with savings of 194–356 ms apiece. [Price the measured rounds](probe_cost.py) with a different fixed or per-guess cost.

### Moving the mistakes

We then moved **each** mistake independently by up to two positions. Four prompts got four new patterns. The original controller ran 350 rounds, the probe ran 282. It helped on all four, but the margin narrowed. We counted 29 probes, of which 22 delivered at least nine tokens. The crossover with zero fixed cost dropped to **2.51 ms per extra guess**.

| Width policy | Rounds across four prompts | Python | Tools | Schedule | Chat | Pooled tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed seven | 387 | 128.8 | 119.9 | 124.4 | 123.9 | 124.2 |
| Fixed ten | 285 | 117.4 | 118.8 | 125.3 | 126.3 | 121.8 |
| Original controller | 350 | 123.6 | 118.4 | 127.2 | 126.1 | 123.7 |
| Controller with probe | 282 | 130.5 | 122.9 | 131.1 | 131.0 | 128.8 |
| Fixed sixteen | 205 | 140.1 | 131.6 | 137.7 | 138.2 | 136.8 |

Here fixed sixteen can reach the next disagreement in one round even at the longest gap of fourteen. **Fixed ten** was a deliberate hindsight check. On the exact ten-position rhythm starting at position ten, it ran at 173.7 tok/s. All nine guesses matched in each of 51 full rounds. That is **459 of 459**, even though the proposal file contains 51 mistakes. Each of the 51 happened to be the tenth position, where Qwen4 supplies its own token. On three bursts, fixed ten managed 91.1 tok/s. This is a good reason to publish the underlying positions as well as an acceptance percentage.

[All ten pairs, actual probes, first-choice disagreements and cost calculations](escape.json)

### A profitable round can be a bad forecast

We measured how much a batch earned and separately projected what another batch would earn **starting from the same next token**. These projections use 128 fresh masks per family and the measured mean verification cost for each width. We first keep the current width at sixteen to avoid selecting only the wide rounds that an adaptive policy already liked.

| After a late miss at sixteen | Events | Previous tok/s | Next guess fails immediately | Next seven, tok/s | Next sixteen, tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Independent 10% errors | 1,753 | 160.9 | 10.1% | 123.4 | 112.4 |
| Separated groups of seventeen | 187 | 165.6 | 100% | 23.7 | 13.9 |
| Periodic every ten | 6,247 | 138.9 | 0% | 166.2 | 138.9 |

A late miss accepts eight to fourteen guesses. At the start of a long burst, even a profitable round can end with the first of seventeen errors. At regular ten-token intervals, the next seven looks superb on its own. It leaves three tokens to the next mistake. The extra verification needed for those three is exactly what kept the controller stuck. The [full conditional breakdown](prediction.json) also scores width two and shows what the adaptive controller actually visited.

The escape test got its own unseen error locations, 256 sequences of 512 positions per family. It held the text still and charged a mean measured cost per width. The independent family draws each position with 10% probability. The scattered family keeps the count at 51. The shifted family moves **each error** up to two positions either side of its periodic mark.

| Error locations | No probe | With probe | Sequences faster | Slower | Tied |
| --- | ---: | ---: | ---: | ---: | ---: |
| Every ten, varying first offset | 121.0 | 136.1 | 207 | 0 | 49 |
| Ten apart, each shifted up to two | 123.3 | 129.0 | 256 | 0 | 0 |
| Independent | 118.5 | 118.2 | 61 | 135 | 60 |
| Exactly 51 scattered | 119.3 | 119.1 | 64 | 122 | 70 |
| Three bursts of seventeen | 138.8 | 138.8 | 0 | 0 | 256 |

Rates are projected tok/s. The independent draws produced 346 fully observed probes. Of the 149 probes that delivered at least nine tokens, **47 still made the remaining answer slower** than declining that one probe. Another 25 fell short of nine and still saved time overall. To score that one decision, we ran the rest of the same output under the base rule in both branches, with further probes disabled. The table instead enables every qualifying probe throughout each sequence. [Paired results and counterfactuals](escape.json)

### How long does it take to get out of two?

One clean two followed by two clean sevens spends **16 tokens** below full width. For 384 simulated 17-error bursts, the controller got back to sixteen 346 times. In 28 cases another burst intervened, and in ten the output ended. It recovered in every case with at least 17 clean positions left, including the first position of the next wide round.

We tried allowing the first clean seven immediately after leaving two to promote the controller. That cut the narrow stretch to nine tokens and increased completed recoveries from 346 to 364. In the 128 projected traces it averaged 139.7 versus 138.8 tok/s. The direct GPU check on the original three bursts measured **138.16 versus 137.95**. That single difference is too small to prefer the faster exit.

### Which periods get stuck?

With seven rows, a clean round commits seven tokens. A partial with at least one match commits two to six. Together that is **nine to thirteen**. In the simulator we ran every offset for each nearby interval. All 40 of the stuck offsets across periods 9, 10, 11, 12 and 13 escaped. Period eight produces a first-guess failure and period fourteen already gives two full sevens. The probe leaves both unchanged.

We tried one extra restriction on fresh simulated patterns. What if the two partial rounds must pay the same number of tokens? At a constant interval, the original and restricted schedules took exactly the same number of rounds. On 256 new independent error patterns, requiring equality cut probes from 332 to 65, with the projected rate going from 118.71 to 118.94 tok/s. But when each mistake moved up to two places, it gave up part of the improvement, from 128.80 to 125.49 tok/s. We would leave that extra condition out. [All offsets, costs and the one-token tolerance control](recurrence.json)

## Can better scheduling beat better guesses?

We started with 51 wrong positions in 512. We gave the fixed-width competitor nine extra correct guesses **by correcting nine of those 51 positions**, leaving it with 42 mistakes. This is roughly 90.0% versus 91.8% of positions right. Both candidates got their drafts free. We compared them once with mistakes scattered randomly and once with the weaker drafter's mistakes in three runs of seventeen. In the latter test we corrected the last three errors of each run for the stronger drafter.

First we simulated 128 new pairs per family with measured mean verification costs. We tried every fixed width from two to sixteen. The best **single** width for the stronger candidate across each family was seven. Using that width, the results split cleanly.

| Proposal cost | Scattered, 42 wrong at fixed seven | Scattered, 51 wrong with probe | Bursts, 42 wrong at fixed seven | Bursts, 51 wrong with probe |
| --- | ---: | ---: | ---: | ---: |
| Free | 129.5 | 118.4 | 112.3 | 138.7 |
| 4 ms per round | 118.3 | 109.6 | 102.5 | 127.0 |
| 1.5 ms per guess | 106.7 | 94.6 | 92.5 | 113.5 |

These are projected tok/s. All five adaptive variants lost to the stronger fixed drafter on **every scattered pair** and won on **every burst pair**, for each of the three draft costs. On these bursts enabling the probe left the protective schedule unchanged. Dropping straight to two on any miss was particularly good at this one job. [Costs, wins and each policy](headroom.json)

### Four fresh pairs per family on the GPU

The experiments below keep the stronger competitor at seven, pick **fresh locations**, and run the actual verifier. All six schedules for a given prompt and placement take the same 512 steps through the answer. They differ in how many verification rounds they need. The last two columns test the original protective controller and its quicker exit from two. We measured the separate one-probe change on the ten offsets and shifted cases above.

![Real verification times with nine extra correct guesses on one side and variable widths on the other](placement.svg)

| Errors | Request | Seven, 42 wrong | Seven, 51 wrong | Reset to five | Reset to two | Protect | Quick exit |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Three bursts | Python | 113.6 | 105.3 | 128.0 | 141.3 | 136.3 | 138.8 |
| Three bursts | Tools | 109.1 | 101.3 | 122.8 | 133.8 | 131.6 | 133.9 |
| Three bursts | Schedule | 111.9 | 105.1 | 124.4 | 139.4 | 138.6 | 138.0 |
| Three bursts | Chat | 113.9 | 105.7 | 126.5 | 137.9 | 139.8 | 138.2 |
| Three bursts | **Pooled** | 112.1 | 104.3 | 125.4 | 138.1 | 136.5 | 137.2 |
| Scattered | Python | 129.1 | 119.8 | 109.4 | 104.6 | 116.1 | 116.2 |
| Scattered | Tools | 127.3 | 122.1 | 111.0 | 101.7 | 115.0 | 114.0 |
| Scattered | Schedule | 132.5 | 125.4 | 116.5 | 102.8 | 116.3 | 115.4 |
| Scattered | Chat | 130.5 | 123.7 | 117.0 | 106.9 | 123.6 | 123.4 |
| Scattered | **Pooled** | 129.8 | 122.7 | 113.4 | 104.0 | 117.7 | 117.1 |

Rates are tok/s with the draft supplied for free. Each pooled row divides 2,048 tokens by total elapsed verification time. The last four columns all have **51 wrong positions**. Reset to two uses 2, 5, 7, 12, 16. Protect drops to two on the second consecutive first-token miss. Quick exit needs only one clean seven after leaving two.

With three bursts, dropping straight to two won **4/4** pairs against the stronger seven-row drafter. Pooled throughput was **138.1 versus 112.1 tok/s**. Scatter the errors and the same policy won **0/4**. Throughput was **104.0 versus 129.8 tok/s**.

Charge both candidates 1.5 ms for each proposed token, including guesses discarded after a miss. The burst comparison becomes 114.7 versus 92.4 tok/s. The scattered comparison becomes 88.4 versus 107.1. These last numbers are projections from the measured GPU times and actual offer counts.

## What the real drafter gets right in a row

The output makes a big difference. A prompt asking for code can spend the entire test **thinking** about the code. To get actual visible text, we also gave it the start of a gallery invitation, a Python function and a catalogue tool call. We used the workshop scheduling prompt for reasoning. Those four samples give us 512 reasoning tokens and 384 each of prose, code and tool calls after the first token. [Exact inputs and starters](content.py) are public. One sample of each kind tells us where to look next.

We asked the built-in MTP head for **six guesses on every round**, with confidence filtering and suffix lookup disabled. Goldcrest checked them against a fixed one-row continuation. The counts below show consecutive correct guesses before the first error. A zero costs a whole verification round and delivers just Qwen4's own correction. A six delivers seven tokens. We exclude windows that run into the end of the output allowance from these counts and include them in the timing.

| Output | 0 | 1 | 2 | 3 | 4 | 5 | 6 | Full rounds observed | Mean prefix |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Reasoning | 29 | 27 | 25 | 11 | 9 | 11 | 28 | 140 | 2.64 |
| Prose | 64 | 48 | 27 | 13 | 8 | 4 | 3 | 167 | 1.26 |
| Python | 21 | 8 | 13 | 14 | 10 | 7 | 22 | 95 | 2.98 |
| Tool calls | 3 | 2 | 3 | 0 | 1 | 4 | 48 | 61 | 5.25 |

With real MTP and all six guesses, **48 of 61 tool-call rounds** landed the lot. Only **3 of 167** did that in prose. The prompt requested eight calls with the same fields. The sample covered four complete calls and the start of the fifth, a particularly friendly job for a drafter. An arbitrary web search or shell command could look very different.

[Full prefix histograms by candidate, type and source](prefixes.csv) · [Conditional success by depth, streaks and timing](prefixes.json)

### How much does a miss tell us?

In the original four free-running requests, 734 rounds offered a fully observable draft. After a clean round the next offer failed immediately **43 times in 451**. After a rejection that rose to **32 in 176**. After a first-token miss it was **21 in 77**. We count only adjacent eligible rounds within the same request. The longest run of first-token misses was three.

The usual policy can propose a match from earlier text. It can also decline to draft. In 142 rounds it did the latter, and one final round had too little room to judge. Lookup supplied 89 of the 734 observable offers. It proposed four guesses in 83 rounds and got all four right 46 times. Count only neighbouring MTP offers and the immediate miss rate is 11.0% after a clean round, 21.4% after a rejection and 27.4% after an empty prefix. Some of this association could come from mixing easy and hard passages.

We can hold both the number of guesses and the output history fixed to check that last point. For the six-guess experiment each cell below counts the number of **immediate misses in the next round** over the number of eligible pairs. The last column is a subset of rejections.

| Output | After six matches | After any rejection | After zero matches |
| --- | ---: | ---: | ---: |
| Reasoning | 3/27 | 26/112 | 9/29 |
| Prose | 0/3 | 64/163 | 24/63 |
| Python | 0/21 | 20/73 | 6/21 |
| Tool calls | 2/47 | 1/13 | 0/3 |

A stretch of Python where all six guesses worked often stayed easy. But prose barely offered a chance to see what happened after six matches. Every one of these rows comes from a single continuation. Adjacent pairs overlap and the counts give us little basis for extrapolating to other conversations.

### Did the trigger show up in the real six-guess traces?

We looked for the same two clean–partial cycles in the measured data. We kept seven rows throughout, counted overlapping groups of four rounds and required room for sixteen more output tokens. There were **three matches in 439 opportunities**.

| Output | Eligible stretches | Rounds ending in the trigger | Next actual accepted prefixes |
| --- | ---: | --- | --- |
| Reasoning | 135 | None | — |
| Prose | 158 | None | — |
| Python | 90 | 60, 81 | 0, 1 |
| Tool calls | 56 | 7 | 6 |

The Python histories were 6, 1, 6, 2 and 6, 3, 6, 3. In both, a longer draft starting with the same guesses would have rejected early. On tool calls we know only that the next six matched. The remaining nine were never produced. Two consecutive clean sevens, the ordinary way back to sixteen, appeared 53 times under the same counting rule.

These are opportunities observed along a fixed-width history. Changing width earlier could change all the later opportunities. The [six-guess evidence](prefixes.json) is under `escape_on_fixed_seven`. The GPU phase study uses simulated proposals. This distinction matters because on the ordinary single-stream path the [MTP head](https://github.com/LeoStehlik/goldcrest/blob/5e4005bb91e3364f56bad1de4648ff3a251799d9/engine/src/core/mtp.cpp#L466-L472) uses a [narrow window](https://github.com/LeoStehlik/goldcrest/blob/5e4005bb91e3364f56bad1de4648ff3a251799d9/engine/include/strata/kernels/window_limits.hpp#L19-L24). The verifier can take a longer proposal from somewhere else.

### Did Goldcrest have a longer draft at those three points?

**No.** We replayed the same prompt and committed output through [the release suffix drafter](https://github.com/LeoStehlik/goldcrest/blob/5e4005bb91e3364f56bad1de4648ff3a251799d9/engine/src/spec/suffix_drafter.cpp#L2462-L2473) on the CPU. At Python output indices 202 and 311, and catalogue index 44, the lookup offered **nothing**. We counted the first output token as index zero. None of the three triggers could have used this source to go wide.

| Fixed seven history | Eligible points | Offered 15 guesses | At least 8 correct in a row | All 15 correct |
| --- | ---: | ---: | ---: | ---: |
| Reasoning | 135 | 19 | 3 | 0 |
| Prose | 158 | 5 | 0 | 0 |
| Python | 90 | 16 | 3 | 2 |
| Tool calls | 56 | 40 | 20 | 12 |
| Total | **439** | **80** | **26** | **14** |

We compared each full proposal with the saved continuation, stopping at the first mismatch. Eight matches plus the target's next token would meet the controller's nine-token threshold if the target followed that continuation. In the 53 histories ending in two full sevens we found 38 long offers. Seventeen cleared the threshold. In the other 386 we found 42 long offers and nine cleared it. **Fourteen of those first seventeen came from the catalogue alone.** The easy passage accounts for much of the apparent signal.

We checked the CPU reconstruction against all **78** selected lookup rounds from eight separate GPU runs with a lookup cap of sixteen. All 78 committed lengths agreed, including every one of the 39 sixteen-row selections. This checks how a source would have filled a request on a recorded history. Changing width could still change later tokens. [Counts by position](lookup.json) · [Replay method](METHOD.md)

### Leo's downshift rule, implemented in the worker

The [small standalone patch](prefix-ramp.patch) changes how many guesses the MTP head makes **before** it runs. It starts at three rows and adds a row after each clean round, to a maximum of seven. A single disagreement resets it to three. Every test includes drafting time. We verified the next width against the previous recorded outcome on every round. A fixed three and fixed seven use the identical weights with both confidence filtering and lookup off. The release controls keep the filters, with the usual cap of three or a cap of seven for MTP. Lookup can independently extend a short round.

![Number of accepted tokens by content and throughput under five real MTP policies](distribution.svg)

### Did it pay for the extra draft work?

For each of the five settings we measured two runs on each of four continuations, with 1,664 timed tokens per pass. The second pass reverses the order within each prompt. The text is held fixed and Qwen4 computes its own scores before each substitution. Throughput includes verification time and the cost of preparing new guesses inside the timed rounds. We retained every slow round.

| Configuration | First pass | Second pass | Pooled tok/s | Draft ms per round | Tokens per round | Longest round, ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Usual cap three, filters and lookup | 70.14 | 70.43 | 70.28 | 4.46 | 2.35 | 817 |
| Cap seven, filters and lookup | 67.72 | 72.51 | 70.04 | 11.19 | 3.16 | 704 |
| Fixed three, MTP only | 72.73 | 70.17 | 71.43 | 4.26 | 2.37 | 325 |
| Fixed seven, MTP only | 63.82 | 68.54 | 66.10 | 11.48 | 3.53 | 1,248 |
| Adaptive three to seven, MTP only | 71.01 | 72.98 | 71.98 | 6.35 | 2.78 | 246 |

The adaptive patch gained **2.4%** over the normal policy on this four-continuation mix. It gained only **0.8%** over the fixed three-row arm with the same filters turned off. That second comparison better isolates the change in width. A third pass or a different mix could easily change this order.

On Python, fixed seven made the same decisions in both runs. Its longest first-pass round took **1,248 ms**, which helps explain 59.3 versus 76.7 tok/s. On the repeated catalogue calls it held 113.3 tok/s both times. On prose it averaged 44.5. We have no case for enabling a constant seven on that evidence.

On identical tool-call text the usual policy picked lookup 79 times on the first pass, 28 times on the second. Its own first choice agreed with the target at all 385 positions both times. The policy [estimates costs from measured times](https://github.com/LeoStehlik/goldcrest/blob/5e4005bb91e3364f56bad1de4648ff3a251799d9/engine/include/strata/spec/draft_policy.hpp#L7-L24) and the [worker supplies new observations](https://github.com/LeoStehlik/goldcrest/blob/5e4005bb91e3364f56bad1de4648ff3a251799d9/engine/src/program/generate.cpp#L37050-L37067). It can take different routes through the same continuation.

The usual settings disagreed with the one-row choice at 86 positions across the two passes, and the ramp at 100. There were 3,336 scored positions per setting including first tokens. Repeating the same inputs doubles these counts without doubling the evidence. The [repeat report](repeats.json) records the first and second pass, the pooled times, and whether the two sequences of widths, matches and proposal sources agreed.

### What if we include the first token?

Add the [worker's first decode step](https://github.com/LeoStehlik/goldcrest/blob/5e4005bb91e3364f56bad1de4648ff3a251799d9/engine/src/program/generate.cpp#L37239-L37244) back on each of the eight identical-text runs per setting. That step can include initial setup and the first draft. The order changes. For 3,336 output tokens ordinary MTP took **48.33 s** and the adaptive patch took **48.51 s**. Fixed three without filtering took 47.70 s. This is the worker's own decode counter. It excludes loading and prompt processing. A long-lived service may amortise some of that first-step cost.

There is also a limit to what a cheaper drafter alone can do. The fixed seven-row arm took 51.49 s including those first steps and reported spending 10.83 s drafting. Subtract the entire draft timer while keeping the same guesses, timings elsewhere and acceptance history. Even this generous calculation gives **82.1 tok/s**. To reach 100 across this mix we need better guesses or cheaper verification as well.

### When Qwen4 chooses the answer

For the unforced comparison we ran the same four requests twice per configuration. Each policy produced identical token IDs across its own repeats. Across policies, two outputs matched all the way through and two changed.

| Output | Usual tok/s | Adaptive tok/s | First difference between policies, counting from one |
| --- | ---: | ---: | --- |
| Reasoning | 74.30 | 85.61 | All 513 IDs matched |
| Prose | 60.79 | 59.56 | 111 |
| Python | 79.68 | 75.75 | 144 |
| Tool calls | 90.28 | 94.52 | All 385 IDs matched |
| All four, pooled | **74.68** | **77.18** | Two of four matched per pass |

For the same 3,328 timed tokens, 1,373 rounds became 1,130. Throughput rose by 3.3%, saving 1.44 seconds in total. The first pair was 76.73 against 78.81, the repeat 72.74 against 75.62. The usual second reasoning run included a 718 ms round. The usual first reasoning run also used a different context allocation. Both details matter for such a small difference.

Counting the first decode step as well, the free-running times were 45.52 s and 44.12 s. Including the entire life of each fresh command-line process they were 168.41 s and 170.81 s. This last number is sensitive to process startup and has little to say about a persistent server.

On the two prompts where the two policies generated identical sequences, the comparison was 80.4 versus 89.2 tok/s. That subset is selected after the fact. Matching the other policy also says nothing about whether an answer is correct. On the reasoning prompt both diverged from one-row Qwen4 at the 42nd token. On the catalogue calls all three paths matched. Each test stopped at a token cap.

### When does Goldcrest itself choose sixteen?

We left the ordinary MTP cap at three and let the existing suffix lookup suggest up to fifteen tokens. No worker patch is required for this. A width limit gives the engine a choice. On the four unforced runs it chose sixteen **18 times in 678 rounds**. The first two columns below give whole-continuation tok/s. The last three count only the sixteen-row rounds when the model generated its own answer.

| Output | Fixed text | Own answer | Offered 15 | Kept all 15 | Delivered at least 9 tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reasoning | 73.77 | 77.66 | 6 | 0 | 3 |
| Prose | 61.96 | 58.37 | 1 | 0 | 0 |
| Python | 75.86 | 78.14 | 2 | 0 | 0 |
| Tool calls | 99.31 | 99.65 | 9 | 5 | 7 |
| Pooled rates and total counts | **75.41** | **75.84** | 18 | 5 | 10 |

The nine wide catalogue rounds delivered 115 tokens in 733 ms. In that run Goldcrest reproduced all 385 IDs of the one-row reference. The other three outputs differed from the one-row reference and from ordinary MTP. With the answer held fixed, the engine tried sixteen 21 times in 676 rounds. This time one of the Python rounds also accepted all fifteen. These runs test the lookup cap. The controller that broke the seven–three cycle was separate.

There is only one lookup trial per prompt in each mode. We also let the confidence-filtered seven-row control generate its own answers once. It pooled 66.2 tok/s, including a 2.213-second Python round. This is a good reason to keep the slow rounds in [the process table](trials.csv) and be wary of small differences between single measurements.

## What we would keep

**Keep the probe in the benchmark.** It reliably broke an observed cycle, left the two good offsets alone and retained the fallback on a first-guess failure. A real drafter has to encounter the cycle often enough and offer the extra guesses cheaply enough for this to matter.

I would keep the shipping policy on Tiercel. I’d try using recurring text to decide when to widen before spending six serial guesses on every block of prose. The five wide catalogue lookups that matched all fifteen guesses give us one reason to test this. The other three continuations and the two changed outputs in the MTP comparison give us good reasons to check it on more than one example.

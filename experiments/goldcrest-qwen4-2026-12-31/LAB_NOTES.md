# From 72.07 to 90.17 tok/s on Qwen4

**31 December 2026 · Qwen4-35B-A3B Q8_0 · BF16 PLE · Single pass · Tiercel, gfx1151**

These notes record the experiments as they happened. Later entries revisit the choice of reference, correct an early assumption about draft trees, and test the release candidate. Numbers from isolated kernels and short prompts describe only those tests.

[Baseline](#establishing-the-checkpoint) · [Quality regression](#a-quality-regression-hidden-by-token-agreement) · [Six prompts](#first-six-prompt-comparison-with-the-restored-reference) · [Gufo](#comparing-the-same-target-steps-again) · [State reuse](#reusing-recurrent-updates-and-combining-reductions) · [Draft policy](#how-much-of-a-proposal-should-the-verifier-check) · [Maths](#twenty-separate-maths-questions-with-two-reasoning-settings) · [Release worker](#first-build-with-one-optional-dflash2-setting) · [Cache](#release-checks-with-the-conversation-cache-enabled)

## The goal

Goldcrest reached **90.17 tok/s** on the six-prompt workload and **95.78 tok/s** on the short pair. These entries follow the work in time order. They include hypotheses that later tests ruled out. The baseline is 2026.12.5 with the [five earlier changes](../goldcrest-qwen4-decode-2026-12-31/OPTIMISATION.md) carried into the experiments. The targets were to catch Gufo on the same six prompts and then sustain 105 tok/s. [Results and reproduction](README.md).

## Establishing the checkpoint

The opening pass gave Gufo 91.56 tok/s and Goldcrest 77.06 tok/s with the shared expert on a second stream. Across six answers the measured first-to-last intervals totalled 33.49 and 39.79 seconds respectively. Matching Gufo would save 6.30 seconds. Reaching 105 tok/s would require 29.20 seconds for those same 3,066 token intervals. We selected the second stream for a reverse-order check.

| First pass with DFlash-2 | Prose tok/s | Code tok/s | Pooled tok/s |
| --- | ---: | ---: | ---: |
| Goldcrest released worker, lab settings | 57.19 | 97.42 | 72.07 |
| Goldcrest with five changes | 59.76 | 103.18 | 75.68 |
| Five changes and an earlier PLE signal | 59.72 | 103.02 | 75.61 |
| Five changes, earlier signal and second stream | 60.98 | 104.67 | 77.06 |
| Gufo 0.43.0 | 70.67 | 129.96 | 91.56 |

Each engine received the same token IDs from the six public prompts in the [earlier study](../goldcrest-qwen4-decode-2026-12-31/), spanning 3,669 to 175,533 input tokens. We used one active request, a 262,144-token context and no prompt reuse. All 30 replies reached 512 output tokens. Each contributes the 511 intervals after its first token. The pooled rate divides total intervals by total elapsed time. The previous 128-token results remain a separate measurement. The timing excludes loading and prompt processing.

Goldcrest used its direct worker interface, INT8 KV and a Q4_0 DFlash-2 pack with a Q4 selector. Gufo used local HTTP, FP16 KV and its Q4_K_M draft. Answers can differ between engines. This comparison measures the systems people can run. The installed v2026.12.5 profile remains at spec 3. The lab runs above used a maximum DFlash-2 window of eight. Two small kernel probes were compiled at low priority during parts of the opening batch. We keep this separate from quiet repeats.

All four Goldcrest arms produced the same 3,072 output IDs. With the five changes, all six verification schedules also matched when we changed the two stream settings. On the released binary one lookup changed width. The five-change run took 890 rounds for 1,536 prose tokens and 378 for the same amount of code. Improving prose matters most for elapsed time.

## Separating correctness from speed

An exact speed change must match its own control. Record every generated ID and compare complete FP32 target scores, including rejected proposals, in separate instrumented runs. A change to draft policy or arithmetic may alter the answer. Measure agreement with ordinary decoding, score known answers, and count improvements and regressions separately. Matching answers on a small sample cannot establish quality on unseen work.

The original verifier uses wave reductions through width seven and matrix instructions at eight. On the first eight-row check, two inputs produced differences as small as 0.000000022 and 0.000000060 in the first layer. On the prose input, the largest final score difference on that row was 1.56. A separate experimental path uses the narrow arithmetic at width eight. With the maximum prompt window held at eight, verification widths two, three, four, seven and eight agreed on all 39 recorded layer outputs and all 248,320 scores at each of 32 positions per prompt. Ordinary decoding still differed in that comparison.

## Making the answer independent of the window

The first ordinary discrepancy on the short prose input came from the shared expert. Its input, router and routed result agreed. In layer 34 the paired gate and up projections differed in 337 and 341 of their 512 values. The difference reached 0.00031 at the shared output. The new paired projection uses the same order of operations as two separate projections. That made all 39 recorded layer outputs and all final scores agree at every one of 64 steps on both short inputs. The controls included ordinary generation and MTP with forced widths.

We must align the last partial window of the prompt too. Switching only the speculative arm left every score vector different on the short code prompt, even though its first 128 IDs agreed. Applying the same arithmetic to both arms gave ordinary generation, MTP and DFlash-2 identical greedy choices and identical vectors of 248,320 FP32 scores on all 256 decisions across the two short prompts. This test compares the final decision for each emitted token. Different proposals create different rejected rows.

The old arithmetic can turn a timing change into a new answer. In an earlier 512-token check on code a lookup verified eight rows instead of five. Each accepted one proposal. The first changed output ID came at token 160. We keep this separate from arithmetic-preserving speed measurements. The new common arithmetic is a candidate for improving consistency and may change an answer relative to v2026.12.5.

For quality checks we froze the previous 32 direct questions, 32 new direct questions and eight separate high-effort questions before generating the new answers. The test allows one attempt with no format constraints. We check JSON syntax, types and values, and count missing or truncated answers as failures. We record changes in both directions for each comparison.

## Can a different proposal save a verification round?

We first held the two shortest inputs fixed at 3,669 tokens of prose and 5,079 of code and generated 512 tokens on each. All fourteen completed Goldcrest configurations gave exactly the same 1,024 IDs. The opening Gufo comparison on those two inputs alone was 92.13 tok/s. A short screen can help choose a candidate. Only the six-input comparison can settle the checkpoint.

| Selected early runs | Prose tok/s | Code tok/s | Pooled tok/s | Rounds | Verified rows |
| --- | ---: | ---: | ---: | ---: | ---: |
| Aligned arithmetic, width eight | 63.82 | 124.86 | 84.47 | 408 | 1,337 |
| Cap at seven | 63.93 | 127.45 | 85.15 | 409 | 1,312 |
| Shipped English draft vocabulary | 65.19 | 126.56 | 86.06 | 408 | 1,337 |
| HybridSpec controller | 56.96 | 128.11 | 78.86 | 386 | 1,484 |
| KQP Strix linear proposals, full target head | 60.77 | 128.00 | 82.42 | 373 | 1,750 |
| KQP Strix linear proposals, bit-plane head | 58.48 | 127.33 | 80.15 | 375 | 2,005 |
| KQP Strix tree, bit-plane head | 65.06 | 131.43 | 87.04 | 356 | 1,776 |

A branch gives the verifier another candidate after an uncertain choice. In the last run it took 52 fewer rounds than the aligned linear control. The target still had to check 439 additional rows. The difference in rate includes the schedule and other KQP settings, including a Q4 draft vocabulary projection. Target weights stayed Q8_0. A standalone tree switch failed at warm-up because this build requires the KQP path to run that verifier on the APU. The three KQP runs used the supported path.

Four earlier arms had an isolated wait between 0.50 and 0.94 seconds, including the HybridSpec run above. Some compilation took place during this screen. We retain every interval and make no causal claim about these waits. The initial cost table is another source of uncertainty. It was designed for a discrete GPU. The controller can reject its first observation at a width when it exceeds the estimate for the preceding width by more than 12 milliseconds. A normal APU observation can cross that threshold.

To see where the drafter lost opportunities, we independently reconstructed its conditional choices from the top 16 scores and the selector. On the two shorter lengths of prose, 314 of 598 first choices matched the answer. Another 68 had the right token in second place, and 86 missed the top 16 entirely. On the corresponding code samples 188 of 224 matched in first place and 13 more in second. These counts exclude text lookups and rounds near the output cap. They describe recorded positions and cannot predict the full speed of a different schedule.

## Direct answers and exact agreement

We froze 64 direct requests before collecting these answers. There are 32 earlier embedded systems and output-order tasks, then eight each on quantities, short programs, records and multilingual instructions. No retries, answer constraints or cached prompts. The scorer requires one plain JSON value with the requested types and keys. Invalid JSON and repeated keys fail. It counts a valid object in place of a number as a wrong value. We checked the answer keys independently. The following comparisons use complete output token sequences, including the stop token.

| Configuration | Passed of 64 | Wrong value | Invalid format | Identical answers to aligned ordinary |
| --- | ---: | ---: | ---: | ---: |
| Release ordinary, width 3 | 17  | 40  | 7   | 54  |
| Release ordinary, width 8 | 16  | 39  | 9   | 55  |
| Release DFlash-2, width 8 | 16  | 39  | 9   | 50  |
| Release MTP, width 3 | 17  | 40  | 7   | 51  |
| Aligned ordinary, width 8 | 18  | 38  | 8   | 64  |
| Aligned DFlash-2, width 8 | 18  | 38  | 8   | 64  |
| Aligned MTP, width 8 | 18  | 38  | 8   | 64  |
| Aligned KQP tree with APU timing estimates and Q8 draft head | 18  | 38  | 8   | 64  |

All four aligned paths produced the same 1,139 tokens on these requests. They retained every passing answer from each of the four release controls. On the first 32 questions all eight runs passed the same five. The two extra passes over release DFlash-2 came on a tray count and a Czech book count. The release returned objects containing the right numbers. The aligned paths returned the bare numbers requested, 72 and 4. We treat this as a change in response format on two examples. The remaining 46 failures and the absence of a demonstrated gain in reasoning are material limitations. Exact agreement between engines alone would not reveal them.

## Shortlisting and pricing a wider window

The 11 comparisons below use the same two short inputs at a 512-token cap. Every run emitted the same 1,024 token IDs. No interval exceeded 55 ms. This is a mechanism check. The checkpoint remains the six-input comparison. Each row uses KQP Strix and the aligned arithmetic above. Full denotes all 106,299 entries in the standard draft subset. The target still has 248,320 entries. The smaller subsets contain 40,525 entries for English or 66,856 entries comprising the first 65,536 IDs and the last 1,320.

| Proposal policy and draft vocabulary | Target projection | Prose | Code | Pooled tok/s | Rounds | Verified rows |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Linear, 0.35, full | Dense | 63.65 | 125.24 | 84.41 | 408 | 1,333 |
| Linear, 0.35, full | Bounded | 66.06 | 126.81 | 86.87 | 408 | 1,329 |
| Linear, 0.35, English | Bounded | 67.37 | 130.53 | 88.88 | 408 | 1,331 |
| Linear, APU estimates, full | Bounded | 64.53 | 131.04 | 86.47 | 379 | 1,567 |
| Tree, original estimates, full | Bounded | 65.14 | 131.89 | 87.21 | 350 | 1,756 |
| Tree, APU estimates, full | Dense | 62.93 | 124.70 | 83.65 | 383 | 1,513 |
| Tree, APU estimates, full | Bounded | 65.55 | 128.56 | 86.83 | 382 | 1,471 |
| Tree, APU estimates, English | Bounded | 66.96 | 132.24 | 88.91 | 385 | 1,454 |
| Tree, APU estimates, full, rank history | Bounded | 65.45 | 130.79 | 87.25 | 376 | 1,516 |
| Tree, APU estimates, 66,856 entries | Bounded | 67.39 | 134.47 | 89.78 | 376 | 1,442 |
| Tree, APU estimates, full, Q4 draft projection | Bounded | 66.04 | 130.48 | 87.70 | 375 | 1,556 |

The first ten arms keep the draft vocabulary projection at Q8. The bounded target projection reads high bits to eliminate tiles and evaluates the remaining candidates from Q8 weights. We checked its winning score separately because a different summation order can change low bits. The new APU estimates alone did not improve this screen. The tree examined 285 fewer rows with the new estimates, yet it needed 32 more rounds and lost 0.38 tok/s.

In a separate experiment, combining small dense projections removed 90 operations from a three-row verification. Across 15 traced windows of that width per arm, the median interval between vocabulary projections fell from 29.71 to 29.59 ms. In ordinary unprofiled runs with the shared input the rates were 84.49 and 84.44 tok/s. The extra code has no demonstrated end-to-end benefit.

## A quality regression hidden by token agreement

We also froze eight maths questions with high reasoning effort and a 4,096-token cap. We graded only the final answer after the closing thinking tag. All 32 generations closed the tag and stopped naturally. The questions require numbers, with one fraction as a two-element list. Each failed answer in this table put the right number inside an object, which fails the requested JSON type. We did not change the scorer after seeing this.

| Width 8 | Strict passes | Incorrect response shape | Generated tokens | Full sequences shared with aligned ordinary |
| --- | ---: | --- | ---: | ---: |
| Release ordinary | 7/8 | Digit count | 2,137 | 3/8 |
| Release DFlash-2 | 7/8 | Box combinations | 1,588 | 3/8 |
| Aligned ordinary | 6/8 | Box combinations and team selection | 1,717 | 8/8 |
| Aligned DFlash-2 | 6/8 | Box combinations and team selection | 1,717 | 8/8 |

The four-way split matters for selection. The release modes had equal pass counts but matched each other on only four full sequences. The two aligned runs agreed throughout and both failed a previously passing question. Counting the direct and high-effort questions together would have hidden that regression. We kept the comparison open and started testing whether the verifier could preserve ordinary prompt arithmetic while using the aligned path for new tokens.

## The winning score

A separate replay paired quantized inputs to the target vocabulary projection with full FP32 outputs, including warm-up and prompt windows. We compared 427 rows from 134 calls across widths one through eight. The full projection reproduced every recorded row byte for byte. The original bounded search picked all 427 correct IDs but differed in the winning score on 158 rows. Its largest absolute difference was 0.000003815. Changing the seed and candidate dot products to the ordinary wave reduction gave 427 identical winners and 427 bit-for-bit matches on their scores. No result was nonfinite.

For the 28 calls of width three the median GPU time was 2.296 ms for the full projection and 1.488 ms for the revised search. Cost varies with the input. The median number of surviving 16-row tiles per token was 19, the 95th percentile was 2,389 and the maximum was 12,383. The only width-seven case took 3.815 ms against 2.341 ms for the full projection. The comparison covers observed winners. A search which prunes rows cannot substitute for full logits when the caller asks for them.

## Long pauses in complete answers

In the second comparison of target projections, two code requests hit multi-second pauses. The driver accounted for 8,728 and 8,667 ms of queue eviction during those requests. Linux can move pages that the driver maps for the GPU. The resulting waits affect users, so every interval stays in the figures below. We did not change system memory settings. Later Goldcrest runs record the process eviction counter and Linux migration counters outside each request’s timing interval.

| Full draft subset with APU timing estimates | Target projection | Longest client interval in ms | Pooled tok/s |
| --- | --- | ---: | ---: |
| Linear | Dense | 8,761 | 48.00 |
| Linear | Revised bounded | 45  | 86.17 |
| Linear | Original bounded | 46  | 85.43 |
| Tree | Original bounded | 8,699 | 49.93 |
| Tree | Revised bounded | 278 | 85.16 |
| Tree | Dense | 49  | 84.45 |

These six runs all produced the same 1,024 IDs. The 278 ms interval has no corresponding driver warning in the log. This table cannot rank the projection kernels by speed. The score replay above is the basis for using the revised projection where a single greedy winner suffices.

## Short prompts and the ordinary reference

For the main quality check, the reference is release ordinary decoding at width three, the setting carried by the installation. Its 64 direct answers include 17 strict passes. On the high-effort set it passed seven and missed the box count. MTP at the same width passed the same 24 questions with ten complete sequences different. The unmodified DFlash-2 path at width eight matched 54 of these 72 sequences.

| Input handling | Direct out of 64 | High effort out of 8 | Full matches out of 72 |
| --- | ---: | ---: | ---: |
| Release ordinary at width three | 17  | 7   | 72  |
| Release DFlash-2 at width eight | 16  | 7   | 54  |
| Aligned ordinary at width three | 18  | 6   | 57  |
| Aligned DFlash-2 with a 66,856-entry draft vocabulary and the revised bounded projection | 18  | 6   | 57  |
| Aligned DFlash-2, short-read limit 512 | 19  | 6   | 40  |
| Aligned DFlash-2, short-read limit zero | 19  | 7   | 49  |

The 66,856-entry run matched aligned ordinary on all 2,856 generated IDs across these checks. Sending every short input to the bulk prefill path recovered the lost high-effort pass and retained all release ordinary passes. Both new direct passes were in multilingual response formatting. This option used 468 ms median time to first token, against 276 ms for the 66,856-entry arm. It changed 23 of the 72 responses. We kept both alternatives separate from a test of preserving the original prompt calculation.

## Shortlisting draft tokens on the GPU

The draft model scores 106,299 possible tokens at seven positions in parallel. I tried a first pass at lower precision, followed by the ordinary Q8_0 dot product on the survivors. The first pass mixes token IDs across groups to reduce competition between similar tokens. It only changes how the draft proposes a continuation. The target still checks every proposal.

The replay covers 846 recorded rounds including four from warm-up and 842 from the two shorter context bands, or 5,922 next-token choices. The comparison checks the scores of all 16 original candidates at each position. Timings cover projection and selection on the GPU. They omit the one-off packing step, just as the dense measurement omits loading the matrix.

| First pass | Re-score in each group | Time per call | Original candidates lost out of 94,752 | Chosen tokens lost |
| --- | ---: | ---: | ---: | ---: |
| Dense Q8_0 | All | 1.006 ms | 0   | 0   |
| Two bits | 4 of 256 | 0.465 ms | 9   | 0   |
| Two bits | 4 of 128 | 0.475 ms | 2   | 0   |
| Three bits | 4 of 256 | 0.523 to 0.524 ms | 0   | 0   |
| Three bits | 2 of 128 | 0.523 ms | 183 | 9   |
| Four bits | 2 of 256 | 0.609 ms | 94  | 3   |

Every surviving candidate matched the original FP32 score bit for bit. I selected three bits and four entries per group of 256 for the next comparison. This result applies to the recorded inputs only. The first pass can miss useful candidates on new text, and reducing the vocabulary can change the confidence estimate even when all 16 survive. The end-to-end comparison must include that cost.

## Preserving the ordinary decoder’s answers

I separated short-prompt calculation from response generation. During a prompt, the lab worker can now use the release’s original width and order of floating-point operations. During generation, it uses the aligned operations from width one through eight. The bulk prefill path stays the same. Both sets of graphs live in the worker, so one request cannot turn a prompt graph into a decoding graph for the next request.

My first attempt passed two new switches to a configuration reader that only tracked selected names. Neither took effect. Those runs repeated the earlier result, so I excluded them from comparisons of the two prompt widths. I fixed the lookup and repeated the panel with each width. In this table, the output reference is the released ordinary decoder at the **same prompt width**.

| Short-prompt width | Draft proposal | Matching replies out of 72 | Direct correct out of 64 | High effort correct out of 8 |
| --- | --- | ---: | ---: | ---: |
| 3   | Original linear | 72  | 17  | 7   |
| 3   | Tree with 66,856 draft rows and bounded target head | 72  | 17  | 7   |
| 8   | Original linear | 72  | 16  | 7   |
| 8   | Tree with 66,856 draft rows and bounded target head | 72  | 16  | 7   |

The width-three pair reproduced all 2,571 generated tokens of the release’s ordinary decoder. That includes the strict formatting case the earlier aligned path missed. Median time to the first token across these short requests was 307 ms for released ordinary and 295 ms for the tree. At width eight both candidates matched all 3,301 tokens from ordinary decoding at that width, but only 61 of 72 responses matched ordinary width three.

I selected width three as the reference for the next comparisons. The earlier extra direct success did not survive that choice. Preserving the original 17 and 7 correct responses leaves the underlying errors visible. These scores say nothing about the many types of questions outside this small panel.

## First six-prompt comparison with the restored reference

All four new paths reproduced all 3,072 generated token IDs of the released ordinary decoder at width three. This includes both long prompts and every answer reached 512 tokens. The prior five changes with the extra stream and Gufo produced different continuations. Each worker processed the same six input sequences with no prompt reuse. Rates below use the 3,066 client intervals from first to last token. The two shorter inputs had suggested 89.78 tok/s for one tree configuration. The full comparison gives a lower rate.

| Worker | Prose tok/s | Code tok/s | Pooled tok/s | Decode seconds | Gaps over 5 ms | Largest gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Released ordinary | 45.10 | 44.77 | 44.93 | 68.235 | 3,066 | 24.9 ms |
| Five changes and the early second stream | 60.98 | 104.67 | 77.06 | 39.787 | 1,268 | 65.8 ms |
| Aligned verification, original draft policy | 61.25 | 98.24 | 75.46 | 40.631 | 1,276 | 1537.8 ms |
| Linear proposals, full draft subset, bounded head | 63.21 | 113.12 | 81.10 | 37.805 | 1,275 | 61.2 ms |
| Tree proposals, 66,856 draft rows, bounded head | 64.46 | 115.75 | 82.81 | 37.025 | 1,173 | 74.8 ms |
| Tree proposals, three-bit filter on 106,299 draft rows | 65.11 | 113.44 | 82.74 | 37.056 | 1,171 | 201.1 ms |
| Gufo 0.43.0 DFlash-2 | 70.67 | 129.96 | 91.56 | 33.487 | 1,228 | 70.2 ms |

The 66,856-row tree ran 1,173 verification calls and checked 4,600 rows. It often chose widths two and four on prose, and eight on code. Gufo had 1,228 gaps over five milliseconds. Its own counters imply about 1,231 target calls and 3,901 rows when a call accounts for one generated token plus accepted drafts. The Gufo accounting includes the initial prediction. Goldcrest counts the subsequent intervals. The stream gaps provide an independent check, since the wait count held at two, five and ten milliseconds. Gufo uses a different transport, draft format and KV precision.

I kept the 1.54-second pause in the original-policy result. The AMD compute queue’s eviction counter advanced by 1.50 seconds across that long code request. Linux recorded swap traffic in the same interval. These observations cannot identify which operation caused the pause. The client timing includes the entire delay.

The three-bit filter came within 0.032 seconds of the smaller dense draft on this six-response pool. That is too close to select a winner from one pass. The filter reduced a kernel cost on the same vocabulary, but it also changed the draft widths. This end-to-end comparison changes both vocabulary and filtering. The fastest of these runs still needed to save 3.54 seconds for Gufo parity or 7.82 seconds to reach 105 tok/s.

## Checking the branch that produced each answer

A tree can put two siblings in consecutive rows. The first comparison treated them as successive tokens and flagged 24 score differences. Every reference score vector was present in the correct verification window. We added a trace of the path actually selected and independently walked each tree using its parent links, proposed token IDs and emitted IDs. This replaces the earlier assumption about row order.

The four inputs were the short code and prose cases, a tool request and one high-effort answer. These produced 128, 128, 128 and 92 tokens. All 476 decisions matched the released ordinary width-three reference in each of five configurations. For each decision we checked the token and the SHA-256 digest of all 248,320 finite FP32 scores. The checks include 68 selections across the five runs where the selected slot differed from the token's depth in the tree. Rejected rows are excluded. Recording the full vocabulary disables the bounded output head, so the separate head replay above is still necessary.

| Draft search | Revised four-bit multiply | Matching decisions | Selected slot differed from depth |
| --- | --- | ---: | ---: |
| 66,856 rows | Off | 476 / 476 | 21  |
| 66,856 rows | On  | 476 / 476 | 22  |
| Three-bit filter and adaptive width | Off | 476 / 476 | 10  |
| Three-bit filter and adaptive width | On  | 476 / 476 | 10  |
| Prompt-specific vocabulary and three-bit filter | On  | 476 / 476 | 5   |

## What a better proposal could save

We forced one target step at a time, capturing draft choices at all 3,070 positions after the first token of six responses. These are two short public inputs and four separate requests for chat, reasoning, code and tools. All three draft packs produced the same 3,076 target tokens. We then replayed the possible paths using the same estimated cost for each width across all packs. The calculation charges 21.8 to 40.8 ms per round at widths one through eight. It omits the extra cost of a larger draft. These estimates do not measure throughput.

| Draft pack | Linear with 0.35 cutoff, estimated tok/s | Best simulated tree, estimated tok/s | Choosing widths with future answers known, estimated tok/s |
| --- | ---: | ---: | ---: |
| Original four-bit weights and selector | 91.47 | 93.23 | 114.70 |
| Fitted four-bit weights and BF16 selector | 91.76 | 93.46 | 114.12 |
| Eight-bit weights and BF16 selector | 91.92 | 93.35 | 114.27 |

The 10.93% reduction in weight reconstruction error translated into a small predicted difference in accepted tokens. The last column needs advance knowledge of the answers and helps estimate how much timing might matter. No such information is available to the decoder. We will compare actual worker timings before keeping a different set of draft weights.

## Comparing the same target steps again

On the copy tasks, the time from the first target hyper-connection to the end of the vocabulary projection is now within three tenths of a millisecond of Gufo at all three measured widths. The older five-change project started with release gaps of 3.43, 4.01 and 7.13 ms. We retained the original Gufo 0.43.0 traces and took two new Goldcrest passes in opposite width orders. This is a comparison with an earlier measurement on the same host. We still need paired repeats of full answers.

| Verified rows | Matched pairs | Goldcrest median ms | Gufo median ms | Median paired difference ms | Goldcrest faster |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1   | 32 of 32 | 19.164 | 18.887 | +0.226 | 7   |
| 3   | 32 of 32 | 25.445 | 25.245 | +0.167 | 5   |
| 7   | 20 of 32 | 34.276 | 34.354 | −0.081 | 12  |

The pairing requires equal input IDs, equal observed widths, acceptance of every draft in the window and equal first output IDs through that width. The 12 other seven-row comparisons are excluded only from this diagnostic. We timed one target step on 16 fixtures in each pass. The interval includes internal waits and excludes drafting, the initial embedding and prompt processing. Each paired difference is computed before taking the median.

At width three the output head now takes 1.46 ms versus 2.32 for Gufo. The routed experts take 10.26 versus 10.40 ms and the hyper-connections 2.74 versus 2.70 ms. Goldcrest still issued 992 compute dispatches to Gufo's 683, leaving 1.53 versus 1.04 ms with no recorded compute. Operation times can overlap. The next comparison needs to account for the number of steps, unnecessary rows, state updates and draft cost across whole answers.

## Shorter windows and memory pauses

Eleven width policies on the two short prompts all reproduced the reference's 1,024 token IDs. Charging extra rows using the recent rate and reducing the weight of low-confidence branches gave 89.79 tok/s with the 66,856-row vocabulary. This used 410 target steps and 1,236 rows. The earlier 89.78 tok/s result was already about as fast. One linear policy fell to 60.68 tok/s after a 5.07 s gap. The worker's GPU eviction counter increased by 5.03 s during that request.

We compared the released RAM setting with faulting in the same BF16 table on demand. The wide prefill path originally required RAM and declined the first on-demand attempt. An isolated build let us compare both readers without changing the model, prefill kernels or the installed service. Each new worker received the same two short inputs. The 1,024 generated tokens, 374 verification steps and 1,545 verified rows matched in every pass.

| Reader, in run order | Prose tok/s | Code tok/s | Pooled tok/s | Longest decode gap | GPU eviction during requests |
| --- | ---: | ---: | ---: | ---: | ---: |
| On demand, first | 63.71 | 103.19 | 78.78 | 1,139 ms | 1,588 ms |
| RAM, first | 67.02 | 136.75 | 89.95 | 55 ms | 0 ms |
| RAM, second | 67.11 | 135.35 | 89.73 | 49 ms | 3,448 ms |
| On demand, second | 66.37 | 131.91 | 88.31 | 141 ms | 79 ms |

The worker's file-backed resident set after the code request was about 2.7 GiB on demand and 38.4 GiB with RAM. The system can still cache file pages outside that resident set. The RAM pair pooled 89.84 tok/s and the on-demand pair 83.27. RAM worker startup took 58.3 and 18.7 s respectively. The 3.45 s eviction increment in the second RAM run coincided with time to first token growing to 5.42 s on code. A request-level counter cannot locate a pause precisely. We retain all timed intervals and keep the normal RAM setting.

In another diagnostic the swap guard stopped a worker start while a CPU build was running. The original worker and picker passed the automatic restoration checks. We separated subsequent builds from all GPU runs. This interrupted diagnostic contributes no speed result.

## Six answers with fewer speculative rows

We repeated the 512-token mixed workload with the newer four-bit DFlash2 projections and two schedules. We also let Gufo stop at EOS. All six Gufo requests still reached the cap with zero cached input tokens. Both Goldcrest schedules matched ordinary release decoding for all 3,072 generated tokens. Gufo generated different answers. Rates pool 3,066 output intervals and include all pauses.

| Schedule | Prose tok/s | Code tok/s | Pooled tok/s | Seconds | Steps | Rows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Recent rate, three-bit screening of 106,299 draft rows | 65.33 | 116.49 | 83.71 | 36.625 | 1,167 | 4,835 |
| Recent rate with less weight on uncertain branches, 66,856 draft rows | 66.12 | 117.33 | 84.58 | 36.249 | 1,286 | 3,796 |
| Gufo 0.43.0, natural stopping | 70.72 | 130.06 | 91.62 | 33.465 | about 1,231 | about 3,901 |

The narrower configuration traded 119 more calls for 1,039 fewer rows. Both the schedule and the draft vocabulary changed. The 0.376 s saving cannot be assigned to either one alone. The elapsed time still needs to fall by 2.784 s to catch this Gufo run or by 7.049 s to reach 105 tok/s. Gufo counts use its reported accepted and proposed tokens and include an initial step. We also counted 1,228 gaps over 5 ms, unchanged at thresholds of 2 and 10 ms.

As a sensitivity check, substituting Gufo's earlier median time at each width for each of the 1,286 Goldcrest steps gives 34.69 s. About 1.00 s of the 1.56 s difference from actual time falls on the two longest prompts. Those earlier medians combine contexts and come from a different run. The calculation helps prioritize further profiling and cannot predict a speedup.

Six additional configurations of the second stream, fused work and AMD kernels matched all 476 selected score vectors, including 248,320 FP32 values per vector. These tests use full scores with the bounded output head disabled. The head has a separate replay check. The swap interruption described above occurred before the remaining variants were run separately.

## Where the extra time goes on long prompts

Two further traces cover all six prompts, with 128 generated tokens per prompt. We timed each interval from the completion of one target output head to the next. To isolate changes with context, we grouped the steps by verification width, combined the two short prompts and separately combined the two longest. We took the median at each width, then weighted both contexts by the counts at that width on the long inputs. This calculation omits the first step of each answer and widths with fewer than three observations in either group. It leaves out no pauses in the separate throughput results.

| Change from short to long, in ms per step | Long steps used | Before target | Context selection | Selected attention | Entire target |
| --- | ---: | ---: | ---: | ---: | ---: |
| Narrower tree, 66,856 draft rows | 107 | −0.01 | +1.27 | +0.02 | +1.68 |
| Wider tree, three-bit filtering on the same vocabulary and extra AMD kernels | 100 | −0.05 | +1.35 | +0.02 | +1.53 |
| Gufo, earlier trace on this workload | 116 | −0.01 | +0.40 | +0.02 | +0.46 |

Goldcrest spends most of its extra time scoring candidate blocks before it chooses the context cells to attend to. In the first trace, those scoring kernels alone grew from 0.10 to 1.35 ms. The second trace used another scoring kernel at widths four and above. The combined increase for its two kernels was 1.29 ms. The target runs ten attention layers. The selected set has a fixed limit even as the index grows. Gufo's scorer reads half-precision pooled keys. Goldcrest uses FP32 pooled keys. The next comparison keeps the existing FP32 scores and their order.

The time between the previous output head finishing and the first hyper-connection of the next step was about 3.05 ms in the first trace, 2.75 ms in the second and 1.90 ms for Gufo. That interval can include state updates, the draft, embedding and host work. These are profiled measurements. The workloads have different widths and continuations. The per-kernel changes need not sum to the change in total time because work overlaps and medians are taken separately.

## Reusing recurrent updates and combining reductions

The verifier has already computed the update to each recurrent state column when it scores a candidate. We saved that update in FP32, then replayed the accepted path across all 30 recurrent layers in one launch. The scratch buffer takes 3.75 MiB at eight rows. This works for straight sequences and for tree branches whose rows are not consecutive. A separate dense kernel combines independent column reductions while retaining the same floating-point addition order within each column.

In a synthetic test with finite inputs, every element of the state and convolution history matched the old replay at lengths one through eight. At length three the previous replay took 987 µs for all 30 layers. Saved updates brought that to 663 µs, while collecting the updates added 22 µs to verification. The full decoder can do some of this work while drafting. A device trace confirmed that both tree and straight sequences ran the new code. The three diagnostics for saved updates alone, together with the column reduction, and with both plus the AMD decode kernels all matched the 476 reference decisions and all their FP32 scores.

On the two short prompts, ten fresh workers produced the same 1,024 release tokens, 372 verification steps and 1,539 rows each. Each used the 66,856-row vocabulary with three-bit draft filtering. This was the fastest of ten earlier vocabulary trials, ranging from 87.83 to 90.48 tok/s, all with the same tokens.

| Test in run order | Prose tok/s | Code tok/s | Pooled tok/s | Largest gap in ms |
| --- | ---: | ---: | ---: | ---: |
| Control | 67.65 | 139.19 | 91.04 | 45.3 |
| Saved updates | 67.87 | 139.09 | 91.23 | 76.5 |
| Combined column reduction | 67.27 | 138.15 | 90.48 | 55.0 |
| Both | 68.11 | 138.47 | 91.31 | 70.4 |
| Both and AMD decode kernels | 68.03 | 141.82 | 91.95 | 52.9 |
| Both with routing and convolution changes | 67.77 | 138.98 | 91.11 | 54.0 |
| Both with shared activations and convolution changes | 67.84 | 139.30 | 91.25 | 54.4 |
| Both and AMD dense matrix kernels | 67.91 | 139.49 | 91.35 | 45.8 |
| Both | 68.00 | 139.67 | 91.47 | 53.8 |
| Control | 67.20 | 138.54 | 90.50 | 69.8 |

The first and last controls pooled 90.77 tok/s. The two runs with both changes pooled 91.39. The AMD decode combination reached 91.95 once. The comparable short Gufo runs were 92.13 and 92.10. These differences are small. The checkpoint still requires repeated results on all six inputs.

## Keeping the long-context scores in FP32

The previous profiles pointed to the search for context blocks. Each of the ten attention layers ranks blocks of four tokens using four dot products. The new kernel holds the queries in registers and reduces the four heads together within each group of 32 lanes. It still reads the original FP32 pooled keys once for all the proposals in a step.

The first version produced small numerical changes. Examination of the compiled reference showed that the initial rounded product alternates between two components depending on the head. We made that rounding explicit before the subsequent fused multiply-adds. The revised test ran five context lengths at eight verification widths in both orders, with one control and thirteen alternatives. All 1,040 alternative comparisons and 80 control checks passed for all six independent synthetic input banks, including unwritten storage and guards.

The table reports microseconds per layer. Each cell compares the original kernel with a fixed dispatch using 256 threads up to six queries and 128 threads above that. We took the median of seven GPU timings per order and averaged the two medians.

| Context tokens | One query | Three queries | Five queries | Eight queries |
| ---: | ---: | ---: | ---: | ---: |
| 3,669 | 5.3 → 3.3 | 7.7 → 4.1 | 10.2 → 4.8 | 13.8 → 6.5 |
| 43,441 | 28.0 → 12.9 | 51.7 → 18.8 | 79.4 → 26.7 | 118.2 → 37.1 |
| 126,126 | 84.0 → 71.5 | 143.6 → 76.5 | 221.8 → 85.5 | 328.4 → 101.1 |
| 175,533 | 113.3 → 98.3 | 196.4 → 104.9 | 299.1 → 118.4 | 446.8 → 143.3 |
| 262,136 | 166.5 → 145.6 | 293.8 → 156.6 | 421.1 → 173.7 | 620.5 → 198.3 |

The rate of improvement depends on width. At 175,533 tokens the three-query calculation saves about 0.92 ms across ten layers in isolation. One query saves only 0.15 ms. Whole-answer measurements include other work and the AMD decode switch can also select a different baseline above three queries.

## Release threshold and the six-prompt repeat

The initial release target was 91 tok/s sustained. The 105 tok/s target remains for later work. At 512 generated tokens per answer, 91 tok/s allows 33.692 s across the 3,066 output intervals. We will verify any qualifying result with fresh workers, reversed order, a longer output allowance, quality checks and cold prefill. The installation stays on Goldcrest v2026.12.5 during the lab work.

For this comparison we kept the saved recurrent updates, combined reductions and the additional AMD decode kernels. All three Goldcrest schedules used a 66,856-row draft vocabulary with three-bit filtering. Each reproduced all 3,072 ordinary release tokens. Results below include all pauses.

| Schedule, in launch order | Prose tok/s | Code tok/s | Pooled tok/s | Seconds | Steps | Rows | Longest gap, ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Gufo, natural stopping | 60.66 | 124.84 | 81.65 | 37.551 | about 1,231 | about 3,901 | 68.4 |
| Goldcrest, recent rate | 67.20 | 121.60 | 86.56 | 35.420 | 1,158 | 4,760 | 70.3 |
| Goldcrest, lower weight on uncertain branches | 67.08 | 121.25 | 86.38 | 35.496 | 1,282 | 3,824 | 82.3 |
| Goldcrest, runtime-based scheduling | 67.08 | 117.60 | 85.43 | 35.888 | 1,132 | 4,967 | 587.6 |

Gufo produced the same six texts and the same counts as its previous natural-stop run. Its elapsed time rose by 4.086 s. The longest prose answer accounted for 2.980 s of that change. Timings throughout that answer rose, with no driver eviction reported. The previous 91.62 tok/s remains the stronger comparison. Surpassing a slower repeat would be insufficient evidence for parity.

The best Goldcrest run needs another 1.728 s to reach 91 tok/s. That is 1.49 ms per verification step at its current schedule. Matching the previous Gufo run requires a 1.955 s saving. The two schedules using fixed costs differ by just 0.076 s. The change to narrower trees saved 936 rows and added 124 steps. We will test both with the revised index scorer.

## Scoring in the running decoder

I checked the final context scorer against each of the two previous paths. The original FP32 path and the optional AMD decode path both agreed with the new one on all 40 combinations of width and length, in both test orders and across six input banks. At 175,533 tokens, three queries saved 1.00 ms across ten layers relative to the AMD configuration in isolation. The separate end-to-end logit check covered 476 decisions. Every selected target row, including all 248,320 FP32 values per decision, matched the ordinary release.

We then repeated both fixed-cost schedules in the opposite order, keeping the other options unchanged. All four runs used fresh workers. The new kernel preserved the verification counts, the total rows and all 3,072 generated tokens in each comparison.

| Schedule | Original tok/s | Revised tok/s | Revised prose | Revised code | Time saved | Steps and rows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Lower weight on uncertain branches | 86.38 | 87.21 | 67.74 | 122.37 | 0.338 s | 1,282 and 3,824 |
| Recent rate | 86.56 | 87.36 | 67.72 | 123.05 | 0.324 s | 1,158 and 4,760 |

The best run took 35.096 s, a further 1.404 s from the 91 tok/s release threshold. That requires an average saving of 1.21 ms per verification step at the same acceptance rate. The largest gap on that run was 77.1 ms. The two schedules are close enough that their ordering should be treated as provisional.

## Ruling out individual output tokens

The bounded output projection excluded groups of 16 vocabulary rows. If even one might beat the best known score, it evaluated the whole group exactly. The new path stores one byte per token instead. It multiplies each upper bound and the current threshold by four, then clamps both to the same integer range. The mapping is monotone. If a bound could beat or equal the threshold, its byte cannot be smaller. We keep all equal bytes and evaluate the remaining rows using the same full Q8_0 computation as before. The bytes are temporary bounds. The weights, activations and winning scores retain their precision.

In a standalone GPU replay I compared six versions with the group method on 427 real rows across 134 steps, widths one through eight. All winning IDs and score bits matched the dense scores. No byte bound fell below the corresponding dense score converted in the same way, across 106,032,640 values. The test ran twice in opposite order, timing two calls at a time. The table uses the mean for each step across both orders.

| GPU time in ms | Mean | Median | 95th percentile | Worst |
| --- | ---: | ---: | ---: | ---: |
| Groups of 16 | 1.631 | 1.491 | 2.737 | 3.916 |
| Individual bounds, 256 groups of 128 threads per position | 1.483 | 1.460 | 1.638 | 2.068 |

The selected variant was faster on 131 of 134 steps. It can reuse the existing device scratch area. We still need to measure the effect on complete answers.

## Comparing extra draft work with shorter verification

I tried the worker's existing hybrid of multi-token prediction and DFlash2 on the same pair of short inputs. Enabling the extra proposer required keeping the MTP layer. Each measured run produced the ordinary release's 1,024 token IDs. The table keeps pauses in the pooled rate. It compares configurations, since enabling the hybrid also changed the limits on a window.

| Draft configuration, 512 per prompt | Verification calls | Rows evaluated | Pooled tok/s |
| --- | ---: | ---: | ---: |
| Eight-row control | 372 | 1,539 | 91.51 |
| Nine-row limit with eight-row MTP cap, no lookup | 372 | 1,539 | 91.40 |
| Nine-row limit with chaining off | 373 | 1,614 | 90.03 |
| Hybrid with one step | 351 | 1,640 | 52.47 |
| Hybrid with two steps | 340 | 1,838 | 84.90 |
| Two steps with confidence thresholds | 341 | 1,805 | 86.20 |
| Hybrid with four steps | 331 | 2,064 | 77.89 |

The one-step run included a 7.96 s wait, with 8.08 s of GPU process eviction time recorded over the requests. Its speed alone would be a poor basis for a decision. Even with the shorter waits in the other three runs, the extra rows and drafting time cost more than the saved calls. I kept the original drafter. I also left the existing history log enabled. Removing it in a diagnostic gave 89.84 tok/s and would sacrifice a recovery mechanism.

An independent GPU experiment on the two expert input projections tried 24 variants. They matched the control across the test set. One variant gained 4% when all rows shared experts, with small losses when routing was mixed or disjoint. Real prompts use both patterns, so I left that kernel alone.

## Short runs and history recovery

The integrated one-byte output bound matched 427 of 427 original winning IDs and FP32 score bits. The replay covered 134 steps at widths one through eight. For draft history I tested an alternative that writes the two small updates directly to mapped host memory. The history test passed both with the normal prefill chunks and with writes cycling through sizes one to eight. Each test rebuilt 578 evicted rows without a missing row or a misplaced slot. The tests also checked branch changes, image history and recovery after a reset.

I measured the two changes on the short pair in both orders. Each line pools two fresh workers. In a separate round I changed the suffix matcher, stream choices and synchronization one at a time. Every one of the eleven runs returned the same 1,024 IDs as ordinary v2026.12.5 and took 372 verification steps covering 1,539 rows.

| Setting | First run | Return run | Pooled tok/s |
| --- | ---: | ---: | ---: |
| Unchanged control | 92.22 | 92.15 | 92.19 |
| Individual output bounds | 91.99 | 92.14 | 92.06 |
| Bounds plus mapped updates | 91.87 | 92.32 | 92.09 |
| Both changes with GPU suffix matching disabled | 92.09 | 92.37 | 92.23 |

The standalone output timing gain did not produce a repeatable advantage for this pair. Three additional single runs measured 92.31 with lookup disabled, 91.94 with synchronous commit and 92.27 with a separate stream for draft context. Each also included the previous three changes. These differences are small. The release decision still uses complete six-input runs.

The separate path audit with all three changes compared all 248,320 FP32 values at 476 selected decisions. They matched the serial reference bit for bit. This diagnostic writes full logits, so the 427-row bounded-projection check remains separate.

## How much of a proposal should the verifier check?

A normal run skips the positions reached by an accepted draft. To study the alternatives, I made a separate diagnostic build that still asks the drafter for its tree at each position but advances by one token. The temperature, prompt arithmetic and target remain fixed. This produced plans for all 3,066 transitions in the six prompts, plus 2,048 transitions from a chat, a reasoning task, a coding task and a tool fixture. The extra four prompts let us see how each rule behaves on a different mix.

For a proposed width, I add the chances of accepting each extra node, then subtract the time it costs multiplied by the recent generation rate. This trades the chance of another useful token now against what the next step could generate in the same time. The replay starts each request with an empty history. It chooses the width before looking at the actual next tokens. Those tokens are used only to score the choice and advance to the next position. Longer, less certain branches can be discounted more heavily than short ones.

The table shows simulated times. I scored each with the same estimate of verification cost at widths one through eight. The values in milliseconds were 21.35, 25.1, 27.7, 30.3, 32.5, 35, 37 and 39.4. The estimates leave out stalls, changes in prompt length and variations in expert reuse. I considered 729 settings including controls. Differences within this search can reflect the examples we happened to use.

| Rule | Calls on six | Rows on six | Estimated seconds on six | Estimated seconds on four other tasks |
| --- | ---: | ---: | ---: | ---: |
| Original, using reach probabilities | 1,158 | 4,760 | 34.872 | 21.011 |
| Original, probabilities raised to 1.5 | 1,282 | 3,824 | 34.870 | 21.210 |
| More weight on side branches | 1,205 | 4,189 | 34.332 | 21.136 |
| Discount by depth | 1,186 | 4,324 | 34.397 | 20.924 |
| Update confidence after each step | 1,209 | 4,240 | 34.485 | 20.826 |

The two original rules reproduce the counts in the earlier mixed runs. The depth rule raises each reach probability to the power 1 + 0.1 × (depth − 1). It needs no model changes or extra per-request statistics. The adaptive rule tracks accepted and rejected candidates in six probability ranges, separately for the main path and other branches. Both improved the replay estimate on both sets. The next comparison measures them on the GPU.

I checked the saved plans against a normal speculative walk with logging enabled. All 1,807 visited positions across the ten tasks had the same probabilities, structure and match labels in the logs. Eight final calls verified beyond the output limit. I count only tokens delivered to the client. The two runs produced identical 5,124 output IDs. With logging, the six prompts measured 87.60 tok/s and the other four 99.58 tok/s. I keep those pools separate.

The five rules reproduced the simulated step and row counts in the compiled scheduler. I corrected an assertion in the offline test that initially counted one extra prediction for each answer ending on a matched draft. Clipping the final step to the output cap gave 3,066 transitions in each case. The live timing and simulation already used the delivered count.

## Twenty separate maths questions with two reasoning settings

I froze the first 20 public GSM8K test questions and their integer answers before the comparison. I used the same text twice per question, once with thinking closed and once with high effort. Each request asked for one integer without units or punctuation. A passing response had to stop naturally, finish reasoning if enabled, and return just the correct integer. The limits were 512 and 4,096 tokens. All 120 responses stopped naturally. The questions played no part in choosing the window rule.

| Worker and setting | Correct | Wrong number | Wrong format | Tokens returned |
| --- | ---: | ---: | ---: | ---: |
| Goldcrest 2026.12.5 ordinary, direct | 4/20 | 9   | 7   | 386 |
| Goldcrest depth rule, direct | 4/20 | 9   | 7   | 386 |
| Gufo 0.43.0, direct | 4/20 | 11  | 5   | 349 |
| Goldcrest 2026.12.5 ordinary, high effort | 19/20 | 1   | 0   | 1,534 |
| Goldcrest depth rule, high effort | 19/20 | 1   | 0   | 1,534 |
| Gufo 0.43.0, high effort | 19/20 | 1   | 0   | 2,191 |

The candidate matched all 1,920 release IDs, preserving every correct answer and every error. Gufo solved one different question and lost one in each setting. Its high-effort answer lengths also differed. These short tasks help check answer quality. They do not measure progress toward the sustained speed target. The low direct score remains a limitation. The release plan keeps high reasoning effort as the default.

## Bringing the six-prompt run below 35 seconds

The down projection of each hyper-connection writes partial sums. The following two kernels normalized the input, formed a 256-element intermediate vector and projected it back up. On the integrated GPU the vector is small enough to recompute once in each workgroup handling the up projection. This removes a launch and the read back of the intermediate vector in each of 81 places per verification step. Only workgroup zero writes the shared results. The two 1,024-column sums and four streams keep their original arithmetic order.

The worker projection and its reference agreed bit for bit at all eight widths over 32 sets of weights, with injection and activation quantization on and off. The table averages the median microseconds per operation in each of two run orders. The final column scales the difference to 81 invocations. It excludes any additional savings in the time between graph operations.

| Width | Original µs | Combined µs | Saving per step in ms |
| ---: | ---: | ---: | ---: |
| 1   | 33.02 | 30.15 | 0.232 |
| 3   | 35.96 | 32.64 | 0.269 |
| 5   | 41.48 | 37.19 | 0.348 |
| 8   | 48.54 | 42.89 | 0.458 |

The combination with the depth rule passed the separate full-vector comparison. All 476 reached decisions matched ordinary v2026.12.5 at all 248,320 FP32 scores. Enabling score capture bypasses the bounded output projection. That part has its own replay test above.

Each line below is one fresh worker on the unchanged six public inputs, 512 output tokens each. The two depth runs took the same steps on the same tokens. Their total difference was 0.593 s. The mix pools all 3,066 timed intervals. Code and prose each contribute 1,533.

| Window choice | Combined kernel | Steps | Rows | Prose tok/s | Code tok/s | Mix tok/s | Seconds | Longest pause in ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Depth | Off | 1,186 | 4,324 | 68.98 | 123.15 | 88.43 | 34.671 | 124 |
| Depth | On  | 1,186 | 4,324 | 70.18 | 125.29 | 89.97 | 34.078 | 82  |
| Adaptive | On  | 1,209 | 4,240 | 69.17 | 118.48 | 87.35 | 35.100 | 840 |
| More weight on alternative branches | On  | 1,205 | 4,189 | 70.28 | 119.93 | 88.63 | 34.595 | 658 |
| Original price rule | On  | 1,158 | 4,760 | 67.09 | 125.06 | 87.33 | 35.108 | 582 |

All 15,360 output IDs matched the ordinary release. The last three timings include long pauses that make fine ranking unreliable. The fastest full run remains 0.386 s short of the 33.692 s needed for 91 tok/s. I am testing a clean opt-in implementation of the depth rule and the combined kernel. The installed worker stays on v2026.12.5.

## First build with one optional DFlash2 setting

I removed the trial scheduling modes and assembled the selected code in a clean checkout based on [Goldcrest 3964ab7](https://github.com/LeoStehlik/goldcrest/commit/3964ab7e497281e249cf0d3675f92da0c9fda300). The new setting keeps the Q8_0 backbone, BF16 engram, INT8 KV cache and original Q4_0 DFlash2 pack with Q4 selector. It only uses the 66,856 token subset for proposals. The full vocabulary remains available to the verifier. The default launcher still uses MTP at width three.

| First clean build | Input tokens | Prose tok/s | Input tokens | Code tok/s |
| --- | ---: | ---: | ---: | ---: |
| Short | 3,669 | 71.99 | 5,079 | 143.04 |
| Medium | 31,269 | 68.00 | 43,441 | 121.59 |
| Long | 126,126 | 70.89 | 175,533 | 116.01 |
| Pooled by type |     | 70.25 |     | 125.86 |

The six responses took 34.001 s of decode time, **90.17 tok/s**. The first pair alone reached 95.78 tok/s. All 3,072 output IDs matched ordinary v2026.12.5. All 1,186 verification steps agreed with the experimental depth run on position, width, accepted length and suffix count. All 476 decisions in the independent score test again matched the reference across the entire vector. The clean worker digest is `9b68898cf6c3944eb6ced518295f5c73f3e4aa09742417012b5b6d32997306ac`. This is a lab build, still 0.309 s short of the release target.

I verified the resolved launcher commands for wide prefill, both 4K fallbacks tested here (parallel and reference with replay off and persistence on), and the optional draft mode with the normal RAM cache and with the cache disabled. It refused a wrong pack digest, a nonresident prefill mode with this draft option, persistence with wide prefill, and a rebuild lacking the new switch. The reference persistence check initially used the default replay mode. The launcher refused it as intended and passed with replay off.

### What the remaining gap buys

I replayed 30,000 combinations of fixed prices, recent acceptance, local confidence, depth, branch weighting and node order against the recorded positions. The depth control reproduced 1,186 steps and 4,324 rows. Even selecting the fastest combination in hindsight saved only 0.206 s on this model of the six prompts. Choosing a combination from the two short cases and four other tasks increased estimated time by 0.15% on the four longer cases. I kept the simpler schedule.

Across 155 diagnostic requests with timing and memory counters, all five inter-token pauses over 500 ms fell in one of the first two measured prompts after startup. Linux scanned pages for reclaim during all five requests. The driver reported evictions in only two. Reclaim was common in faster requests as well, so these counters cannot establish a cause. I am retaining the original single warm-up and all pauses.

## Release decision on 31 December

We selected the 90.17 tok/s build for the release checks. The 95.78 result covers the first two prompts only. The six-prompt workload is still the primary result. Neither 91 sustained nor 105 sustained has been established. The lab tests leave Tiercel’s installed release at v2026.12.5.

The frozen source retains the original DFlash2 pack and the 66,856 draft token IDs. It leaves out the following trials. The 16 additional runs on the short pair reproduced all 16,384 ordinary reference tokens. Timing includes pauses, including two longer than nine seconds, so the slowest trials cannot isolate kernel cost.

| Additional short-pair trial | Pooled tok/s in each run | Longest pause, ms |
| --- | ---: | ---: |
| Unchanged controls | 95.69, 95.48 | 73  |
| Start the shared expert after the router projection or after routing | 90.02, 65.92 | 4,671 |
| Change the same two timings for widths up to four | 95.72, 95.52 | 52  |
| Change draft clearing and result transfer with one or two streams | 95.72, 95.83 | 52  |
| Change only the number of draft streams or only clearing | 95.42, 95.45 | 52  |
| First 32K, 48K, 56K or 80K draft IDs plus special tokens | 88.51, 94.88, 50.33, 94.64 | 9,190 |
| BF16 selector with original or refitted Q4 draft weights | 94.63, 50.71 | 9,259 |

Fifteen further layouts for the Q8 hyper-connection down projection reproduced the isolated control at each width. None reduced the estimated total time across the measured mix of 1,186 steps. The nearest one added an estimated 0.100 seconds. We did not add it to the worker.

## Freezing the worker for Goldcrest 2026.12.6

The measured release candidate and the first rebuild from the committed engine were byte-identical. The full repository check then exposed a pre-existing build error in the generic HIP preset. Three blocks in the previous release’s prefill code referred to the Halo Q8 workspace or GPU functions even in builds without that feature. Restricting those blocks to builds with the corresponding definitions fixed the generic build. I rebuilt the Halo worker with the correction. All 77,787,792 bytes still matched the 90.17 tok/s executable.

The launcher's optional DFlash2 configuration resolves to the same worker settings as the measured run. I checked the generated expert profile, the reduced draft vocabulary and the original 222,655,488-byte Q4_0 pack by digest. The new benchmark omits diagnostic tracing. The offline grading program reproduced all 112 original prompt hashes, response hashes and grades from the saved reference runs.

| What the six-prompt run measured | Result |
| --- | ---: |
| Answers with exactly 512 generated tokens | 6 of 6 |
| First-to-last intervals | 3,066 |
| Verification calls after the first token of each answer | 1,186 |
| Rows in those calls | 4,324 |
| Prose time across three answers | 21.82 s |
| Code time across three answers | 12.18 s |
| Full FP32 scores matched in separate diagnostics | 118,200,320 |

The previous worker with the fixed DFlash2 settings produced six different answers from ordinary decoding. It reached 72.07 tok/s. The new 90.17 result is 25.1% higher on these same inputs and output budgets. That comparison includes changes in the answers. Only the comparison with ordinary v2026.12.5 holds those answers fixed, at 44.93 and 90.17 tok/s.

## Release checks with the conversation cache enabled

The second clean build from the corrected engine again produced the measured worker byte for byte. The generic gfx1151 build without the Qwen4 options passed from scratch. All ten HIP parity tests passed on Tiercel. The two additional recurrent-state and hyper-connection self-tests passed too.

For each draft mode I ran a cold prompt, primed the prefix up to 16 tokens before the end, then sent the full prompt again. Every warm reply matched its own cold reply, including the stop reason. At 32,768 tokens the answer stopped naturally after four tokens. The prose reply differed between MTP and DFlash2, even though each mode reproduced its own answer.

| Prompt | Total tokens | Reused by both modes | Fresh | Output tokens |
| --- | ---: | ---: | ---: | ---: |
| Short code | 5,079 | 5,074 | 5   | 96  |
| Exact 32K | 32,768 | 32,761 | 7   | 4   |
| Longer prose | 31,269 | 31,264 | 5   | 96  |

I also alternated two synthetic conversations over the loopback HTTP API. The installed v2026.12.5, the v2026.12.6 default and the optional DFlash2 profile all returned the correct five digits on all six requests. All 18 responses had the same reuse counts for the corresponding turns.

| Thread and visit | Prompt tokens | Reused | Fresh | DFlash2 first visible reply, s |
| --- | ---: | ---: | ---: | ---: |
| A, initial | 180,029 | 0   | 180,029 | 62.02 |
| B, initial | 44,030 | 13  | 44,017 | 13.19 |
| A, first return | 180,055 | 0   | 180,055 | 61.41 |
| B, first return | 44,056 | 0   | 44,056 | 13.46 |
| A, second return | 180,082 | 163,840 | 16,242 | 7.95 |
| B, second return | 44,083 | 32,768 | 11,315 | 4.53 |

My first test expected every return to reuse tokens and both initial turns to start at zero. The actual data above disprove that assumption. The old worker reproduced both full rereads. These API checks measure correctness and reuse, with other CPU tests active. They do not establish an API throughput rate. Two attempts to start the new MTP comparison stopped at the swap guard before the first answer. The separate complete run stayed inside the original limits. The lab restored the installed services and verified the worker digest and idle status.

## Reproduction starting points

The [Goldcrest implementation at handover](https://github.com/LeoStehlik/goldcrest/tree/3964ab7e497281e249cf0d3675f92da0c9fda300) and [earlier research snapshot](https://github.com/LeoStehlik/qwen-strix-halo/tree/902167e8de7d1d327994fd2316dbef359c2e1bdc) pin the starting files. New work uses separate laboratory binaries. Track operator timings, full-worker timing and grading independently.

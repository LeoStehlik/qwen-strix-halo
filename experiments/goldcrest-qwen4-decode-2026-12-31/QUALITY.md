# Do the faster modes give the same answer?

We checked three things separately. How long did it take? Did the generated IDs match? Where they changed, could we grade the answers independently?

## Repeatable completions can still disagree

The six baseline prompts each produced 128 tokens in every arm. Goldcrest repeated every answer across the three launches of a given mode. Relative to ordinary decoding, MTP matched all 128 IDs on two prompts and DFlash-2 on two. The two speculative modes matched one another on one prompt. Gufo's three local modes returned the same **text** in all 18 prompt-by-repeat comparisons per pair. Its separate published panel also agreed internally. We have a text stream for Gufo, so we do not claim access to every internal token ID or any Gufo logit vector.

Goldcrest and Gufo matched each other's ordinary output text on the 5,079-token code prompt only. The prompt inputs, models and caps are controlled. Subsequent trajectories and caches differ. Treat the speed comparison as a workload result.

## The first choice that changed

We reran the original Goldcrest sequence with full score capture, aligning each committed token with its actual verifier row. The displayed lead is the top logit minus the runner-up at that point. All eight first differences were top-two reversals. In every case, the two runs had emitted the same preceding IDs. Leading spaces are omitted from words in the table for legibility.

| Prompt | Mode vs ordinary | Output position | Ordinary winner | Lead | Other winner | Lead | Other width |
|---|---|---:|---|---:|---|---:|---:|
| Prose 3,669 | MTP | 83 | fewer | 0.06411 | less | 0.12148 | 1 |
| Prose 31,269 | MTP | 7 | operational | 0.05216 | the | 0.01411 | 1 |
| Prose 126,126 | MTP | 79 | sites | 0.06275 | racks | 0.18723 | 3 |
| Code 175,533 | MTP | 76 | All | 0.06128 | newline | 0.04449 | 1 |
| Prose 3,669 | DFlash-2 | 83 | fewer | 0.06411 | less | 0.14197 | 3 |
| Code 5,079 | DFlash-2 | 19 | one newline | 0.61769 | two newlines | 0.11819 | 3 |
| Prose 31,269 | DFlash-2 | 7 | operational | 0.05216 | the | 0.01411 | 3 |
| Prose 126,126 | DFlash-2 | 12 | sustained | 0.11852 | chronic | 0.07088 | 2 |

The biggest initial margin was a whitespace choice. Lead size tells us how strongly the numerical ranking moved. It says little about the importance of the edit for the task. Three of the four MTP changes landed on a single-row round, just like ordinary decoding at the decision itself. Earlier state and the path taken through previous windows also deserve attention.

We captured each complete vector before alignment, verified the output argmax and retained the [top eight, competitor identity, rank, signed gap, row digest and deltas](margins.json). [Token spellings](tokens.json) include whitespace. [Full baseline answer IDs](outputs.json) let us compare prefixes without interpreting prose.

### One different answer from changing the request sequence

All 18 instrumented completions matched the timed outputs. In 16 cases the widths, accepted counts and lookup decisions also matched. On the 175,533-token prompt, the lookup path differed at step position 73 under MTP and 51 under DFlash-2. This is why we report the [actual verification schedules](paths.json) separately.

We repeated that prompt directly after warm-up in new workers, omitting the previous five prompts. The MTP output stayed the same. DFlash-2 now produced the MTP answer. Its first change was at output position 76, where the candidate words were the token for a leading space followed by “All” and a newline. In the full instrumented sequence a six-row window preferred “All” by 0.16683. On the separate replay a five-row window preferred the newline by 0.14744. [Replay comparison](extra-margin.json)

This shows sensitivity to execution history in that example. The replay changed more than one variable, so it cannot identify a single offending instruction or establish that a specific width was at fault.

## A grading check with known answers

We fixed [32 prompts and expected values](tasks.json) before the runs. Eight each asked for exact SQLite results, Python values, LRU behaviour and tool arguments. We used the same direct-answer wrapper and a 513-token cap across the three Goldcrest modes. The [grader](replay/metric.py) strips terminal markers and reads JSON, rejects duplicate keys, requires exact values and types, and allows any object key order.

| Mode | Correct | Same IDs as ordinary | Gains | Losses | Different IDs, both wrong |
|---|---:|---:|---:|---:|---:|
| Ordinary | 5/32 | 32/32 | — | — | — |
| MTP | 5/32 | 27/32 | 0 | 0 | 5 |
| DFlash-2 | 5/32 | 24/32 | 0 | 0 | 8 |

The same five tool-argument cases passed. In each mode two replies failed the JSON format check and 25 gave the wrong value. We [cross-checked the 32 expected answers](keycheck.py) using a second calculation, including stack distance for the cache questions. None of the expected answers changed. That is a poor absolute result. An unchanged score on this set offers little reassurance about more capable reasoning runs. The tests force immediate JSON answers, with no tool execution or repair. The [actual outputs](answers.json) preserve wrong values and unexpected response formats.

## Did the generated C++ work?

The fixed 128-token speed samples are too short to judge a full program. We gave the three code prompts up to 2,048 tokens in each mode and graded the nine answers separately. Three stopped mid-program at the cap, two failed to compile and four compiled but failed their own assertions. **No program passed the full test.** The [graded submissions, independent checks and compiler results](completions/) include an additional breakdown for the four programs that compiled.

Two of the nine longer code answers had already changed within the initial 128 tokens compared with the short speed run. We retained the two measurements separately. A short timing run is a poor way to choose the best coding model. These results do not rank OpenCode, Discord or extended reasoning sessions.

## Comparing the optimisation to its own baseline

The [first patch](decode.patch) and [second patch](next-stage.patch) have a narrower requirement. For each mode separately, compare the released worker with the patched worker using the same inputs and settings. This distinguishes existing cross-mode behaviour from a change caused by the patch. [Row digests and first mismatches](numeric-logits.json) include rejected experiments. The [five-change score check](refined-logits.json) repeats this comparison against the same release. The timing runs use separate workers with the score dumps disabled.

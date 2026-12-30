# How to run and audit the Goldcrest drafter benchmark

The archive contains **334 completed runs and 54,227 timed rounds**. It includes repeated controls, traces, and lab builds on the same small set of prompts. We used one stream on an AMD Ryzen AI Max+ 395 with a Radeon 8060S (gfx1151), 128 GB of unified memory, Linux and ROCm 7.14.1. The processor has 16 CPU cores. The release ran with the existing governor and GPU power policy, recorded in [identity.json](identity.json). We stopped other inference services. The controller sampled available memory, swap, GPU temperature, APU power and GTT roughly every two seconds. [The readings](sensors.csv) cover the machine, including startup and shutdown. A sample can miss a short peak. Available memory and GPU allocation on a unified-memory machine can overlap.

## Which binary?

We ran the installed text executable of [Goldcrest v2026.12.5](https://github.com/LeoStehlik/goldcrest/releases/tag/v2026.12.5), SHA-256 `9cc8a1b4912251da157ca715b94a85c11c35fc5b99d186e4e1b7135b7c40499a`. [The package](https://github.com/LeoStehlik/goldcrest/blob/b448e7ee97749090d8f13c1dade78a0b9902281a/docs/QWEN4_GOLDCREST.md) pins [engine 5e4005b](https://github.com/LeoStehlik/goldcrest/tree/5e4005bb91e3364f56bad1de4648ff3a251799d9). The text worker has its own command-line verification loop. These runs exclude the HTTP front end, network, streaming and Discord.

Our model was Qwen4-35B-A3B, Q8_0 backbone with the separate BF16 per-layer embeddings. One model pass, all 10,240 experts resident, 32,768-row prefill, RAM embeddings, INT8 KV. We used the release arguments and environment in the manifest, removed vision, and set OpenMP and OpenBLAS to three threads each. Launch parameters that affect each arm are in [probe.py](probe.py). We tested no loop adapter and trained no drafter.

## Check the archive offline

Use a stock Python interpreter with assertions enabled. These commands do not run the model. The first checks the file manifest, recomputes the tables, validates the round and stop counts, and independently reconstructs the scheduled mistakes and accepted prefixes.

```bash
python3 -ISB verify.py
python3 -ISB test_rules.py
python3 -ISB probe_cost.py --token-ms 2
python3 -ISB probe_cost.py --round-ms 4 --token-ms 1.5
python3 -ISB stats.py
python3 -ISB estimate.py --hit 90 --round-ms 4 --goal 100
python3 -ISB estimate.py --hit 95 --round-ms 0 --token-ms 1 --goal 150
python3 -ISB estimate.py --extra --hit 99 --round-ms 4 --goal 250
```

`estimate.py` predicts throughput from a constant probability that the *next* proposal is correct, conditional on previous ones matching. Multiply it once per position. For a width of T, expected committed tokens are 1 + p + … + p^(T−1). Add the cost of the whole draft to verification time. The calculator uses the full fixed-width trials at 7, 8 and 16 and the full warm windows of the width sweep elsewhere. It assumes no hidden overlap, no change in verifier time under contention and no penalty outside the timed rounds. A real drafter has to prove all three assumptions.

## Replay on your own gfx1151

Use the [Goldcrest setup instructions](https://github.com/LeoStehlik/goldcrest/blob/v2026.12.5/docs/QWEN4_GOLDCREST.md). Keep the source checkout at the tag. Use the Python environment that can import the release tokenizer. The installed release directory contains your own `profile.json`. Keep it private. The runner reads the executable, model locations, environment and arguments from that profile. Check the manifest against your installation, especially if you override worker settings.

Run in this directory on an idle GPU. Use a new private output directory on each invocation. Replace the three paths below.

```bash
export SOURCE=/path/to/goldcrest
export RELEASE=/path/to/installed/release
export WORK=/path/to/private/work
umask 077
"$RELEASE/runtime/bin/python3" -IB run.py --source "$SOURCE" --release "$RELEASE" \
    --out "$WORK/input-check" --prepare-only release
"$RELEASE/runtime/bin/python3" -IB run.py --source "$SOURCE" --release "$RELEASE" \
    --out "$WORK/example" code-mtp code-ideal16 code-w7err10
python3 -IB inspect_runs.py "$WORK/example" > "$WORK/example.jsonl"
python3 -ISB verify.py "$WORK/example.jsonl"
```

The runner adds required references, checks the executable digest and prompt IDs, and restarts the worker for every condition. `release` selects the release-only series. Give it individual names from [rounds.jsonl](rounds.jsonl) for shorter runs. Place a file named `STOP` in the working output directory to pause between workers. A full rerun repeatedly maps tens of gigabytes and needs its own resource monitoring. We stopped at run boundaries to review memory use and treated completed workers individually. We never cleared the system page cache.

## How a run works

The four [public prompts](inputs.py) use the release chat template with high reasoning. They ask for a Python interval merger, structured tool calls for a print catalogue, a workshop schedule, and a gallery invitation. No external tools were executed. Each worker starts with an empty KV state. The filesystem may already hold weights. Both prompt and output digests hash the decimal token IDs joined by single spaces, with no trailing newline. Private raw completions and reasoning do not form part of this archive.

1. Generate a reference with greedy decoding and stop at EOS or the limit. The native pack requires the speculative driver. We select `--spec 2` with one row per round, no MTP and no lookup. That executes one target row at a time without drafts.
2. Run the package MTP configuration without supplying an answer. `--spec 3 --spec-min-p 0.5` lets the MTP chain propose up to two tokens. Its ordinary suffix lookup can produce wider rounds. Run a second MTP control with the reference held fixed. The first comparison tests real output, the second keeps subsequent work on the same tokens.
3. For the oracle, `--spec-oracle` supplies the saved continuation as proposals. `--spec-follow` substitutes the reference for the target's picks **after** it computes every score and **before** the acceptance test. This gives a known cost for the specified acceptance pattern. The target still runs its real GPU kernels and commits real states. The forced token digest must match by construction. We retain the count of independent target choices that disagreed. Free replays omit `--spec-follow` and can depart from the saved text.
4. Force a width with `STRATA_SPEC_T_CYCLE`. We remove MTP for oracle trials. Above eight rows we request the larger lookup allocation and require a suffix match longer than the entire sequence. Every oracle trace has zero lookup rounds. Each extra row is one more candidate. Candidate verification stops crediting guesses after the first rejection, even if later guesses happen to match.
5. For imperfect guesses, change a reference token to its successor modulo 240,000 at independently sampled positions after token zero. Use Python's `random.Random` with seeds 21763 to 21766 in code, tools, schedule and chat order. The same masks apply across widths, so a change skipped by a bonus token or revisited after a rejection retains its position. The nominal error probability differs from the fraction of offered candidates that the engine accepted. The fixed-pattern stress cases are separate.

## Where the clocks start and stop

- The [width controls](https://github.com/LeoStehlik/goldcrest/blob/5e4005bb91e3364f56bad1de4648ff3a251799d9/engine/src/program/generate.cpp#L36432-L36466) enable the existing engine counters. We made no timing edits. Each public trace row stores `[width, accepted, lookup, ms]`. It covers the [main timed loop](https://github.com/LeoStehlik/goldcrest/blob/5e4005bb91e3364f56bad1de4648ff3a251799d9/engine/src/program/generate.cpp#L36696-L37060), including state handling, verification, acceptance, commit and any next-draft work inside the round. The proposal file is already in RAM. We retain any cost of rejected rows in full. State handling has no separate rollback timer in this run.
- In the native pack the prompt path reads all but the last input token. The first, untimed, single-row window consumes that token, emits token zero and can prepare the first draft. For steady decode we sum the remaining *committed* tokens, respecting the output cap, and divide by the sum of those round times. Divide total tokens by total seconds, never average per-request rates. This includes first uses of each width and the last clipped window in each fixed-width run. In `repeats.json` the `clock` section shows the full worker decode counter including the initial step. Its draft subtraction uses the rounded MTP milliseconds per call times the call count. Assume that removing all that work also removes the time it reported and keeps the remaining work unchanged. This arithmetic is a what-if estimate only. The separate `including_first_tps` uses all worker-reported decode time. `first_ms`, `prefill_ms` and `process_s` include varying amounts of startup and are available separately.
- `offered` and `accepted` follow the controller counters. A window that runs into a length cap can have more accepted rows than reach the caller. `used_accepted` counts accepted output positions after clipping. `without_offer` counts rounds for which the drafter made no proposal. `empty_prefix` counts rounds in which it offered at least one proposal and got the first one wrong. Index zero in each output is the first token. The first timed position has index one. Tables in the article label differences in the full output starting at one. `first_end_thought` is the first end-of-reasoning marker. We exclude the window spanning it from both parts of the split.
- The width sweeps rotate widths within a worker. For the sweep table only, discard the first sample of each width per process and all clipped windows. The separate `cycle` and `tall` series overlap at seven and eight rows. The primary table uses the narrow sweep there. The profiler and window hashes run separately from the comparative timing trials.
- The main arms have one fresh process per condition and prompt. The undrafted and default MTP order reverses on alternate prompts, as do the matched error pairs. Other groups ran later. This is a staged experiment with some repeated controls. Every individual round shares process state with others in the same run. Thousands of rounds still give us only four main prompts.

## Files and audit limits

| File | What it contains |
| --- | --- |
| [trials.csv](trials.csv) | One row per process, including prefill, committed throughput, draft cost, acceptance and first differing position |
| [repeats.json](repeats.json) | First, reverse-order and pooled MTP runs, with confirmation of the actual width sequence |
| [prediction.json](prediction.json), [escape.json](escape.json) | Same-position alternatives, recovery after bursts, simulated probes and measured phase results |
| [timeline.svg](timeline.svg) | Which tokens each worker committed in the first two clean–partial cycles and after the probe |
| [offsets.svg](offsets.svg), [placement.svg](placement.svg) | All ten phases and the stronger fixed drafter comparison |
| [probe_cost.py](probe_cost.py) | Project the cost of the probe by offset from the measured timings, round counts and proposals |
| [test_rules.py](test_rules.py) | Guard, recovery and no-lookahead tests |
| [identity.json](identity.json) | Build, model files, digests and machine settings |
| [inputs.py](inputs.py), [long_case.py](long_case.py) | Public prompts and exact 32K token construction |
| [run.py](run.py), [probe.py](probe.py) | Dependency order, launch options, masks, trace capture |
| [inspect_runs.py](inspect_runs.py) | Compare private token streams to the local reference, export counts and hashes |
| [rounds.jsonl](rounds.jsonl) | Trial settings, timings, mutation locations, controller counters and profile summaries in execution order |
| [phases.json](phases.json), [sensors.csv](sensors.csv) | Phase membership, process status and sensor readings |
| [stats.py](stats.py), [summarize.py](summarize.py), [summary.json](summary.json) | Pooled and per-prompt rates, budgets, stage costs and derived scenarios |
| [estimate.py](estimate.py), [figure.py](figure.py) | Change the accuracy and drafting cost assumptions or regenerate the chart |
| [prefixes.csv](prefixes.csv), [prefixes.json](prefixes.json) | Accepted counts by output type, proposal source, streak lengths and next-step success |
| [policy.py](policy.py), [prefix-ramp.patch](prefix-ramp.patch) | Synthetic schedule and standalone online MTP controller |
| [scenarios.json](scenarios.json), [headroom.json](headroom.json) | Paired error-placement and accuracy simulations |
| [distribution.svg](distribution.svg), [verification.svg](verification.svg) | Reproducible charts of matched MTP and controlled verification |
| [verify.py](verify.py), [SHA256SUMS](SHA256SUMS) | Offline integrity and arithmetic checks |

The offline verifier can check replay lengths, scheduled errors, digests against one another and the reported arithmetic. You need a working model installation to independently reproduce the digests and raw argmax counts. A digest says whether two outputs match. It cannot say which one was right.

## The three lab builds

**Stop at 64 rows on this HIP path.** A larger compile-time limit by itself cannot change the [router’s supported shapes](https://github.com/LeoStehlik/goldcrest/blob/5e4005bb91e3364f56bad1de4648ff3a251799d9/engine/src/kernels/cuda/verify_kernels.cu#L3396-L3403). The capacity build below is included solely to validate the two smaller control runs archived from it.

Use the same pinned source, matching compiler and static liburing as for the original build. The [Goldcrest release instructions](https://github.com/LeoStehlik/goldcrest/blob/v2026.12.5/tools/tiercel/build-pinned.sh) include the supported ROCm configuration. Supply the liburing paths explicitly if the development files live outside the default locations. With `SOURCE` set to the tag and `U` set to the liburing installation prefix we used the following commands.

```bash
opts=(-DSTRATA_URING_INCLUDE:PATH="$U/include" -DSTRATA_URING_LIBRARY:FILEPATH="$U/lib/x86_64-linux-gnu/liburing.a")
JOBS=6 bash "$SOURCE/tools/tiercel/build-pinned.sh" qwen4-wide "$WORK/w64" -DSTRATA_WINDOW_MAX_T=64 "${opts[@]}"
JOBS=6 bash "$SOURCE/tools/tiercel/build-pinned.sh" qwen4-wide "$WORK/w128" -DSTRATA_WINDOW_MAX_T=128 "${opts[@]}"
JOBS=6 bash build-ramp.sh "$SOURCE" "$WORK/ramp" "${opts[@]}"
"$RELEASE/runtime/bin/python3" -IB run.py --source "$SOURCE" --release "$RELEASE" \
    --wide-worker "$WORK/w64/out/strata" --ultra-worker "$WORK/w128/out/strata" --ramp-worker "$WORK/ramp/out/strata" \
    --out "$WORK/full-check" --prepare-only all
```

The first two builds raise the compile-time verification capacity. The 128-row run failed before its first timed round. The resident HIP router supports up to 64 rows. We reject wider requests in the public runner, even on the capacity build. The third rebuilds the default release with a binary hash check, then adds a [standalone MTP experiment](prefix-ramp.patch). It has a separate executable. Each runs from its own build directory. We left the installed package alone. The [build checks](build-checks.json) ran on both wider builds and on the unchanged release rebuild before patching. The [round verifier](verify.py) checks the patched worker against the actual histories it produced.

The patch and surrounding code retain the [Goldcrest MIT notice](GOLDCREST-LICENSE). Credit to Niko1221 and the Strata contributors for the underlying inference, profiling and speculative replay infrastructure.

## Prefixes and adaptive policies

There are two distinct experiments. Both are causal, in that the width decision for the next round uses only the result of the preceding round.

1. For the simulated drafter we set possible row counts to 5, 7, 12 and 16. Start at five, move up one rung after accepting every guess, and go straight to five after a rejection. We skip the eight-row cost step. With a fixed reference and known errors the accepted prefix is deterministic. [policy.py](policy.py) computes the sequence one outcome at a time. The release worker replays it via the existing width-cycle hook. The timed loop does the real verification. The schedule calculation and the hypothetical drafter cost no measured GPU time. The verifier checks each width again using only the preceding observed acceptance. The rule never looks ahead to the next mistake.
2. For the real MTP drafter the research patch chooses its next cap **inside** the worker before running the drafter. Start at three rows, return to three on rejection and add one after a fully accepted round, up to seven. This changes how many proposals the real MTP head produces. A guard checks the number it actually made. The fixed three, fixed seven and adaptive three-to-seven controls all disable suffix lookup and set the confidence cutoff to zero. They use the same MTP weights. The package's normal policy keeps its 0.5 cutoff and lookup. It can choose to offer no draft. The clean policy comparisons are between the three controls. The normal policy answers the separate question of what we would gain over what runs today. The `gated7` control changes only its MTP row limit to seven. It keeps both the probability threshold and lookup. `fixed3` and `fixed7` disable both so that every round actually offers two or six guesses.

For matched text, `--spec-follow` keeps the same target IDs between tests. We also let the normal policy and the research patch choose their own output. Those two conditions ran twice. The first unforced release reasoning run used the full context allocation while its counterpart used the smaller one. The second pair and the other free pairs use the smaller allocation on both sides. The seven-row confidence and lookup control also has one free run per type (`gatedfree`).

A final release-only comparison uses the usual `--spec 3 --spec-min-p 0.5` and explicitly permits `--lookup-max-t 16`. The [CLI](https://github.com/LeoStehlik/goldcrest/blob/5e4005bb91e3364f56bad1de4648ff3a251799d9/engine/src/program/generate.cpp#L5982-L6006) can enlarge the lookup window separately from MTP. We use `lookup16` with the text held fixed and `lookupfree16` without it. The order alternates by prompt. We log the actual source and width because a maximum does not force any particular number of guesses. No model or policy is trained here.

We repeated each five-way matched-text comparison in reverse order after observing stalls. The two runs share the same continuation. We pool their rates and count the first trace only for prefix statistics. [Repeats](repeats.json) contains both passes and a check for identical sequences of width, match count, source and emitted length. Unforced comparisons can legitimately generate different text. Their token-identical subset is reported separately.

The output breakdown uses [three supplied assistant starters](content.py) and the original high-reasoning workshop request. The latter stayed in reasoning. For prose, Python and tool calls we closed the empty reasoning section in the input and prefixed the visible answer with a partial sentence, a fenced function signature or the first tool marker. We did not change model weights, use a second external model or send a tool call. This isolates continuation types. It cannot measure how long Qwen4 would decide to think before it starts a reply.

A prefix of length zero means the first proposed token failed. For the [histograms](prefixes.csv) we count only rounds that actually offer guesses and have enough remaining output budget for every row. The [full record](prefixes.json) distinguishes no offer from a zero-length match and counts terminal windows excluded from the histogram. We count those windows in throughput up to the exact output cap. A clean round means every *offered* draft token was accepted, even when the policy offered only one. We break streaks at request boundaries, skipped sources, no-offer and terminal censored windows.

The first-depth success rate is conditional on a first guess being offered. At depth j, [prefixes.py](prefixes.py) counts a match only among windows that offered at least j tokens and got through j−1. For example, a width of seven permits six guesses. A prefix length of three advances the output by four tokens, since Qwen4 also supplies the correction. The MTP and lookup counts are available separately in the CSV. Blank cells beyond the maximum offer have no meaning for that configuration. A zero is an observed count of zero. Shorter offers make an all-accepted round easier, so compare like widths for draft quality.

[scenarios.py](scenarios.py) holds each width's verification time fixed to its measured mean. Each of 128 seeds generates 512 positions, with exactly 26, 51 or 102 errors. Each policy sees the same positions. In one family the locations are sampled without replacement. In the other, errors are placed in non-overlapping groups of eight with a shorter final group. This sensitivity calculation tests error placement under a simplified time model. It is separate from the on-GPU runs.

To print the compact comparisons, the raw prefix counts or the sensitivity table, run the following from the benchmark folder.

```bash
python3 -ISB report-calcs.py
python3 -ISB prefixes.py rounds.jsonl --csv
python3 -ISB scenarios.py
python3 -ISB headroom.py
```

## Counting the escape trigger on real offers

In each `fixed7` MTP trace look at four consecutive rounds of six guesses, starting from every possible round in that trace. Retain the stretch if at least sixteen output positions remain afterwards. Count the two clean–partial cycles and separately two consecutive clean rounds at the end of the stretch. Record the number of matches among the six actual guesses in the next round. The counts in `escape_on_fixed_seven` refer to the first measurement per type. The second pass repeats the same inputs. We cannot score guesses seven through fifteen with these records.

## Can a weaker drafter win?

[headroom.py](headroom.py) starts with 51 wrong positions in 512, then fixes nine of those exact errors for a second candidate. That gives the stronger drafter a 1.76 percentage point advantage. The two error families deliberately represent different situations.

- Scattered errors choose 51 distinct positions uniformly and keep 42 of them.
- Bursts choose three random, separated runs of 17. The stronger proposal file gets the last three in each run right.

For each family we try the fixed competitor at every width from 2 through 16. We select **one** width that minimises total measured-cost-model time across 128 placements. It gets hindsight over the family. For the weaker candidate we also try two schedules that reset on any rejection. One resets to five rows and climbs through seven, twelve and sixteen. The second resets to two rows, then follows the same steps. Both require a fully accepted round to climb. We later included the protective controller, its faster exit and the single-probe alternative on those same seeds. The model uses per-width mean times from the measured controls with either zero extra cost, 4 ms per batch or 1.5 ms per guess. These are three separate assumptions about a future drafter.

For the hardware check we kept the winning fixed width from the zero-cost calculation, seven, and changed to **four unused seeds** (91730 through 91733). The four original prompts each get both error families. Within each family, we rotate the order of the six conditions by prompt. We alternate which family goes first. In the raw data, `pairburst` and `pairspread` identify these runs. Their final suffixes are `better` (42 errors), `fixed` (51 errors), `reset5`, `reset2`, `guard` and `quick` (each with 51 errors). No GPU run in this comparison pays to generate the proposal file. The location of every injected error is in [rounds.jsonl](rounds.jsonl). The first 128 placements for each family used seeds 76741 through 76868. The separate error-count sensitivity study used 65201 through 65328.

The count of wrong **positions** differs from the count of **rejections**. A mistake can land in the mandatory target position and never become a guess. A mistake further down a rejected batch may be tested in another round. Count accepted prefixes at the windows the worker actually saw.

## Separating the value of the last batch from its predictive value

A sixteen-row check costs about 72 ms. We chose a 120 tok/s target before timing the new schedule. Nine committed tokens pay for that window. The [controller](guard.py) therefore starts at sixteen, stays there after at least eight accepted guesses and goes to seven on a smaller return. Two consecutive empty prefixes anywhere drop it to two. At two, one match goes straight back to seven. Two fully accepted sevens promote to sixteen. The accelerated exit tests one clean seven instead of two immediately after leaving width two. We count the exposure of every policy, including censored final batches.

For a separate escape test Leo proposed a single sixteen-row probe after **two consecutive clean–partial cycles at seven**. A clean seven accepts six. A partial seven accepts one to five. An immediate failure breaks the pattern and never earns a probe. A clean or late-hit probe stays wide under the usual nine-token rule. This policy keeps the ordinary two-clean-round recovery. It uses no accelerated exit.

For the phase test, move the first mistake from position one to ten while keeping all 51 mistakes ten positions apart and keeping the answer length at 512. The 20-worker order alternates which policy goes first. We deliberately start with offsets eight and nine, the two sides of the lock-in boundary. For the irregular test we move each of the 51 marked positions independently by up to two positions to either side. Gaps can be six to fourteen. The GPU uses seeds 419001 through 419004, with one seed per original prompt. The four settings on each are fixed seven, fixed sixteen, the base controller and the controller with the probe. Their order rotates with the prompt. After inspecting the period we added fixed ten as a hindsight control on the original Python patterns and all four shifted inputs. That arm was run later.

[Prediction study](prediction.json) uses 128 held-out seeds per error family from 148201 through 148328. It computes the rate the last batch delivered, then forks the calculation from the exact same next position, at widths two, seven and sixteen. Require at least sixteen remaining output positions so every candidate gets the same opportunity. We report the comparison both for opportunities under fixed sixteen and for the positions the controller actually visited. The estimate uses the empirical mean verification cost per width and a zero-cost drafter. It measures the next decision in isolation. Different widths consume different numbers of tokens and can place the next round at very different points in the error sequence.

The recovery counter walks every maximal run of at least two adjacent wrong positions. After the last error it counts whole small rounds until a wide round begins in a clean stretch. If another error arrives first, mark it interrupted. Keep end-of-answer censoring separate. At two, the regular rule needs sixteen clean positions to climb through 2, 7 and 7. A seventeenth clean position lets us observe the first wide start before another error. The accelerated exit needs nine positions for 2 then 7.

[Escape probe study](escape.json) uses a separate 256 seeds per family from 309107 through 309362. The periodic family uses 51 wrong positions for all offsets. In the prediction study we continue the ten-position pattern right to the end, permitting 52 wrong positions on the two earliest offsets. For every eligible probe we record three different quantities.

1. Did this probe commit at least nine tokens? This is the short-term payout.
2. Starting at the same position, would making just this one probe save time compared with staying at seven? Continue both branches to the same output length under the base policy, with further probes disabled. End-censored windows are excluded from this particular probe count. There is no assumption that a probe that paid for its own round also improved the full answer.
3. Did enabling every eligible probe help this entire 512-token sequence? We compare total cost with and without the trigger, including any terminal windows. The effects of individual forks do not add.

[Recurrence sensitivity](recurrence.py) enumerates periods eight through fourteen at every offset, holding the number of errors at the integer part of 512 divided by the period. It then tests two alternative triggers on an additional 256 seeds per family, 411323 through 411578. One requires the last two partial rounds to have identical numbers of matches. The other allows a difference of one. These are exploratory simulations, with the original rule retained in every GPU test.

The independent error family draws each position with probability 0.1. The scattered family draws exactly 51 distinct positions. The three burst families place groups of three, eight or seventeen with the last group shortened where necessary. The mixed family starts with three groups of eight then adds 27 uniformly chosen other positions. In every case the calculation can see past errors only when choosing a width. It sees the future solely to score alternatives after the choice.

### Can an existing source supply the probe?

The CPU control uses the unmodified suffix implementation from the exact pinned engine. The [small driver](check_lookup.cpp) primes it with the prompt and the first output token. It calls `propose(15, ...)` before appending each subsequent committed span. The process sees no future token through the drafter interface. On runs with a real lookup selection we report acceptance using `observe` just as the [command line worker does](https://github.com/LeoStehlik/goldcrest/blob/5e4005bb91e3364f56bad1de4648ff3a251799d9/engine/src/program/generate.cpp#L36989-L37002). For the six-guess MTP histories there are no selected lookups. We measure the alternative source's proposals without accepting any. There is no cost estimate or width change in this CPU check.

The [reader](check_lookup.py) compares the suggestions to the recorded next IDs while keeping those IDs private. For the lookup controls the offered draft must cover the selected width and have exactly the observed committed length after clipping to the selected width and token allowance. For fixed seven we score only the 439 eligible points defined above. The two rightmost columns of the article's source table refer only to proposals of length fifteen. For an independent check, run the subset below with the same variables as in the main replay. The C++ build uses a temporary export of the pinned engine tree.

```bash
mkdir "$WORK/pinned"
git -C "$SOURCE" archive 5e4005bb91e3364f56bad1de4648ff3a251799d9 engine | tar -xf - -C "$WORK/pinned"
E="$WORK/pinned/engine"
g++ -std=c++17 -O0 -I"$E/include" check_lookup.cpp "$E/src/spec/suffix_drafter.cpp" -o "$WORK/check_lookup"
"$RELEASE/runtime/bin/python3" -IB run.py --source "$SOURCE" --release "$RELEASE" \
    --out "$WORK/suffix" {reason,prose,python,calls}-{fixed7,lookup16,lookupfree16}
python3 -IB inspect_runs.py "$WORK/suffix" > "$WORK/suffix.jsonl"
python3 -ISB check_lookup.py "$WORK/suffix" "$WORK/check_lookup" "$WORK/suffix.jsonl" > "$WORK/lookup.json"
```

The offline verifier checks that the [published counts](lookup.json) line up with the corresponding GPU rounds. Recomputing the suffixes requires the private run's prompt and output files. A new measurement may choose different lookup windows because the live policy uses timings.

Costs of real guesses are separate from verification. In the offset pairs the saved time is the original measured time minus the new time plus the avoided rounds times the cost per round, minus the extra guesses times the cost per guess. We charge every offered guess including clipped terminal guesses. The cost model assumes serial work without overlap. The original measurements pay nothing for generating those guesses.

## Width and time controls

A cycle of widths in each worker gives a quick check on where verification stops scaling smoothly. We alternated direction by prompt. The table shows only complete windows after the first use at that width. The timing for a fixed-width request includes startup of that width and the last partial batch, so it can differ. The two sweeps share widths seven and eight. The table uses the narrow sweep at both overlapping points.

| Rows checked | Guesses | Full rounds | Mean ms | Perfect tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 52 | 22.47 | 44.5 |
| 2 | 1 | 54 | 25.48 | 78.5 |
| 3 | 2 | 54 | 29.36 | 102.2 |
| 4 | 3 | 52 | 32.41 | 123.4 |
| 5 | 4 | 52 | 35.70 | 140.1 |
| 6 | 5 | 52 | 39.03 | 153.7 |
| 7 | 6 | 54 | 42.09 | 166.3 |
| 8 | 7 | 52 | 50.63 | 158.0 |
| 9 | 8 | 14 | 55.21 | 163.0 |
| 10 | 9 | 14 | 57.46 | 174.0 |
| 11 | 10 | 14 | 59.87 | 183.7 |
| 12 | 11 | 14 | 62.06 | 193.4 |
| 13 | 12 | 14 | 64.76 | 200.7 |
| 14 | 13 | 14 | 67.42 | 207.7 |
| 15 | 14 | 14 | 70.06 | 214.1 |
| 16 | 15 | 12 | 70.61 | 226.6 |

A two-proposal drafter has three rows. Under the ideal assumptions in this sweep, only 0.64 ms remains to draft both guesses for 100 tok/s. That argues for trying a longer correct prefix. By contrast, the difference between verifying seven and eight rows eats the entire extra token's benefit.

### Repeats and exceptions

Every numbered measurement in the summary has a row-level record. We excluded one 257-token launch smoke check before starting the four-request study. The early sequence stopped when it tried to create an already completed condition. The harness refused to overwrite the previous result. We resumed at the next missing condition. We also paused a later sequence at a process boundary to review swap use. No half-completed worker contributed tokens. The first wide configuration step stopped before building because CMake did not locate the static liburing installation. Passing the original build's two liburing paths fixed configuration.

In `repeatmatched` the command supervisor returned status 143. Its child continued in a separate process group. There is one 39.086-second gap between sensor samples. We reattached monitoring and checked all 28 results, process output, complete round traces, output lengths and digests. Throughput comes from the workers’ own timers. We make no claim about peak temperatures between readings.

During early full-context controls, swap use on the machine rose from roughly 0.73 GiB to 1.71 GiB. Most short controls subsequently used a smaller allocation and retained file pages. Across the complete series, sampled swap use peaked at 2.10 GiB. The lowest available memory we observed was 68.77 GiB. The highest GPU edge reading was 75 °C. These are machine-wide samples. They do not identify the process using swap. The [phase log](phases.json) includes the interruptions and the [sensor log](sensors.csv) includes those readings. Worker logs confirmed all 10,240 experts resident. The command-line worker has no concurrent clients or shared conversation state. The desktop remained in use for light analysis, documentation and a single-threaded build of the CPU lookup reader. The GPU tests ran serially. We did not isolate host CPU activity.

The 32K input is a single matched case. Its prompt rates reflect a cold worker invocation in this benchmark, including one MTP path that took appreciably longer. The [release prefill study](../goldcrest-qwen4-2026-12-30/) covers the 4K fallback, six 32K reads and first-score differences under its own protocol.

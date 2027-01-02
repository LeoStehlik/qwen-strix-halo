# Which Qwen4 changes helped Flash-Next?

[Results](../README.md) · [Reproduction](../REPLAY.md) · [Kernel probes](probes/) · [Draft projection](../projection/) · [Quality checks](../checks/)

The first version applied the Qwen4 rank-256 method to the 106,299-token draft vocabulary. The larger gains came from changing how the target handles two passes, getting all the experts into memory and using the target’s full vocabulary for drafting. Several proposed changes had little effect on actual generation.

## Read the records

- [Worker ledger](workers.jsonl) lists the binary hash, expanded command, relevant environment, harness plan and high-water marks for each experiment. `run` identifies a job. `worker` identifies a build. Installed R2 and published R2.2 have their own hashes in [identity.json](../identity.json). A probe name is local to this investigation. For example, `r2` is the installed release control and `r20` is a later experimental build.
- [Request ledger](timing.jsonl) is keyed by run and zero-based request index. It keeps prompt and output digests, token counts, time to first token, elapsed time and every measured inter-token gap in nanoseconds. Warm-up, separators and unsaved sweep trials are absent. A digest covers decimal token IDs separated by one space, with no trailing newline.
- [Source changes](patches/) are independent, cumulative patches against [one Goldcrest checkout](https://github.com/LeoStehlik/goldcrest/commit/ec3b440e6fa0ba48020d2276871242a92d1f96ac). Choose one patch per build. [The manifest](patches.jsonl) gives each patch hash and the executable it produced on the test host. The unmodified checkout is `stock`. The suffix `d` on a candidate means a separate diagnostic binary.
- [Short traces](short.json.gz) hold the verification width, accepted drafts, suffix-source flag and engine time in milliseconds at each round. [short.py](short.py) checks the answers and reports both client rates and engine round times. Paired comparisons keep rounds with the same prompt, token offset, width, acceptance and source. An order can have different suffix proposals even with identical replies. The pooled client rate includes all gaps.
- [Full traces](../measurements/timing.jsonl) add the same round information and cache counts for each request in the six long prompts. [The prefix record](../measurements/prefixes.jsonl) compares token sequences before any generated content is removed. [Score fingerprints](../measurements/scores/) use the complete target vocabulary at each committed position.

Keep the exploratory binaries away from live sessions. Several contain file taps, test-only draft overrides or intentionally incorrect arithmetic. The public engine build has its own compile-time and runtime switches. Use [the main instructions](../REPLAY.md) to measure that worker.

## Replay a worker

Use the absolute paths from [REPLAY.md](../REPLAY.md). The build tool extracts a Git archive, applies the requested variant, builds a HIP binary and checks for session hashing and liburing support. The local binary hash is printed alongside the recorded one. Toolchains and library versions can affect that hash.

```bash
cd "$STUDY"
export JOBS=4
common=(--goldcrest "$GOLD" --model "$MODEL" --hip "$HIP" --inputs "$INPUTS")
bash lab/build.sh "$GOLD" r18 "$WORK/r18"
python3 -IB lab/replay.py both18 "${common[@]}" \
    --worker "$WORK/r18/out/r18" --projection "$WORK/tables/f248320.bin" \
    --output "$WORK/r18/runs/both18"
python3 -ISB lab/short.py
```

`short.py` reads the published records. A fresh worker replay writes `requests.jsonl` and a log under the new output path. Use `--check` to resolve inputs without running inference. Choose a completed label and read `worker` and `plan.projection` in the ledger before replaying another row. Omit `--projection` when absent. Supply `--pictures` for image probes. For `r2` or `r22` use the corresponding release executable directly. The path names `PACK`, `SHARD_1`, `PROFILE`, `VOCAB`, `DRAFT`, `ADAPTER`, `TABLE` and `RUN` refer to the model pack, first shard, profile, draft vocabulary, draft pack, loop adapter, table directory and fresh working directory.

### Recreate the draft captures

The first command sequence reproduces the calibration capture. The other two collect the draft inputs for [the GPU comparisons](probes/#capture-and-replay-draft-calls). Run these commands separately from timed generation. Keep all intermediate files local. They can contain sums, activations, model rows and generated tokens.

```bash
cd "$STUDY"
bash lab/build.sh "$GOLD" tapsched "$WORK/tapsched"
python3 -IB lab/replay.py train "${common[@]}" --worker "$WORK/tapsched/out/tapsched" \
    --capture-windows --output "$WORK/tapsched/runs/train"
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python3 -IB projection/calibrate.py \
    "$WORK/tapsched/runs/train" "$WORK/local_moment.npy"
cmp "$WORK/local_moment.npy" projection/second_moment.npy

bash lab/build.sh "$GOLD" r13 "$WORK/r13"
python3 -IB lab/replay.py dtaps "${common[@]}" --worker "$WORK/r13/out/r13" \
    --output "$WORK/r13/runs/dtaps"
bash lab/build.sh "$GOLD" r16 "$WORK/r16"
python3 -IB lab/replay.py cstep "${common[@]}" --worker "$WORK/r16/out/r16" \
    --projection "$WORK/tables/f248320.bin" --output "$WORK/r16/runs/cstep"
```

The historical `tapper` build ran `train` with live suffix lookup. Its source policy used measured timings. To exercise that path, build `tapper` and run `train` without `--capture-windows`. In a fresh replay the timing-dependent policy selected different windows on eight of the first 48 prompts. Four draft captures changed and one of the 50 answers changed. The calibration matrix changed as well. The controlled replay reads the [recorded position, width and proposal source](../projection/windows.txt) for each verification. It never reads target tokens, winning candidates or acceptance lengths from that file. This isolates capture reproducibility. Use the live policy for timings.

## Short development runs

Each row here covers four 192-token requests, then the 4K prose and code pair at 512 tokens each. The 1,792 output IDs match the aligned control. The rate pools 1,786 intervals. These are individual experiments at short context. Some differ by several switches, and machine load varies. Keep the two-order, full-context comparison separate.

| Run | Change under study | tok/s |
| --- | --- | ---: |
| `a7same` | Resident experts and aligned verification, original mixer, original draft vocabulary | 38.934 |
| `a7loop` | Faster adapter mixer | 41.374 |
| `r5perf` | Add the rank-256 subset projection | 42.121 |
| `r6perf` | Add deferred recurrent history | 42.621 |
| `hcup8` | Try the striped hyper-connection up projection without history | 42.550 |
| `branch8` | Branching draft on the preceding configuration | 42.009 |
| `down9off` | Combine the striped projection and history | 43.335 |
| `down9` | Specialise Q5_1 down projections | 44.829 |
| `down9b` | Alternative launch for the same operation | 44.668 |
| `tau9` | Keep the first launch, change draft confidence to 0.60 | 46.464 |
| `more14` | Faster index scores, ranking and joint K and V reads | 46.911 |
| `full15` | Full vocabulary screen, native rescoring and optimised draft attention and dots | 47.822 |
| `nohist18` | Add narrow adapter and Q4_K gate kernels with history disabled | 47.519 |
| `both18` | Restore history with the other changes present | 48.480 |

### Why the ordinary worker matters

The unmodified draft worker changed the 4K code answer at zero-based offset 9. Both `unfixed` and `fixed` run the same `r7` binary with all 24,576 experts resident, the original draft vocabulary, a 0.35 threshold and the faster mixer disabled. They differ in one arithmetic switch. With the original eight-row BLAS path we again got nine correct prefix IDs. With the narrow calculation through width eight all 512 IDs agreed with ordinary decoding. The forced tests separately exercise full acceptance and immediate rejection.

We kept the original BLAS calculation for short eight-row prompt reads. The first attempt to use the narrow calculation everywhere also changed a short prompt. A later test exposed another boundary. In `toggle02`, changing a live worker between two passes and one allowed a one-pass request to reuse the two-pass prompt graph. The subsequent build confines the extra prompt graph to T2. [The score tests](../checks/) include both changes.

A separate error affected residency. The average expert size was truncated before multiplication. The automatic cache grant stopped 16,384 bytes short of fitting every expert. The opt-in worker uses the exact total when it fits the original memory budget. In the equal-residency controls, `--expert-cache 24576` requests the exact count directly. Reporting a rounded 100% hit rate can conceal a miss.

### Paths we left out

- `r4probe` reached the packed dense weights. `rsw` tested twelve read-ahead schedules in two orders. The small gain on one prompt did not justify keeping the second reader. The shared-expert stream was already active.
- `sched` tried a different HIP scheduling mode. `fuse` combined additional fusion and commit switches. Neither earned a place in the candidate.
- `tree1` hit a platform guard. For `branch8` we built a separate experimental tree path. It trailed the linear arm on the short set. The shipping-style build requires a linear selector because its sparse draft scorer only produces the entries that selector consumes.
- `taus`, `econ10`, `pol19` and `pol19b` compare fixed and adaptive widths. The [projection notebook](../projection/#simulations-and-actual-workers) distinguishes replay prices from measured worker rates.
- In `gd0` through `gd3`, a faster isolated recurrent kernel moved the pooled short result from 47.7842 to 47.9167 tok/s. That was a small end-to-end difference. The [operator logs](probes/) retain the alternatives, including the convolution variants that failed the equality check.
- The incomplete rows are intentional. `ord` used a speculation capacity too small for the native loader. `cap7` dropped a position the seven-draft selector needed. `tree1` failed the platform check. `togglebase` stopped at a valid early end because the initial harness assumed a fixed answer length. The corrected harness accepts a genuine stop.

## From the prototype to the release worker

[`short.py`](short.py) checks that the four-run comparisons below generate the same output in each arm. Each rate pools two complete passes over the short set. To compare like-for-like work the script matches a round only if the prompt, committed position, verification width, accepted length and proposal source agree. A timing delta above zero means the experimental arm took less time. The median of those deltas need not predict the pooled rate change. The width policy can change which rounds occur.

| Experiment | Control tok/s | Trial tok/s | Change | Matched rounds | Median saving per matched round |
|---|---:|---:|---:|---:|---:|
| Recurrent launch | 47.7842 | 47.9167 | +0.277% | 1,054 | 0.1485 ms |
| Router and work plan | 47.9446 | 47.8576 | −0.181% | 1,057 | −0.0560 ms |
| Adapter workspace alone | 48.1641 | 48.0505 | −0.236% | 1,062 | −0.0040 ms |
| Four projection changes together | 47.4724 | 48.7699 | +2.733% | 1,069 | 0.6440 ms |
| Adaptive widths against a fixed 0.60 threshold | 47.1546 | 48.7365 | +3.355% | 476 | 0.1160 ms |

The [combined prototype](patches/r28.patch) changed the adapter workspace projection, recurrent gates, wide hyper-connection up projection and short BF16 products. The adapter workspace alone did not improve the full worker. The combined result supports using the four changes together. It does not specify each one's individual contribution.

The adaptive comparison includes a slow fixed-threshold run. Its median saving is small, and only 476 round shapes coincided. For that reason we would not quote 3.355% as a stand-alone benefit of the width policy. The [calibration record](../projection/) describes what the policy learns and how it chooses a width. See the [complete paired results](../#timing-the-two-downloads) for the release claim.

The release code is [`p06`](patches/p06.patch). The [`p06d` diagnostic](patches/p06d.patch) also reads a test schedule. The release executable has no such injection point. Build the production worker through [the pinned helper](../REPLAY.md) and reserve the diagnostic for [the forced tests](../checks/#force-acceptance-and-rejection).

## What we retained

The engine has a separate opt-in path and a full set of checks around it. The adapter reader keeps the original eight-row prompt calculation, the draft selector can propose any vocabulary entry and the verifier still uses the original target head. The [main study](../) reports the measured performance and the cases where the old draft, cache and prompt boundaries mattered. The [probe log](probes/) is the place to compare isolated kernel times.

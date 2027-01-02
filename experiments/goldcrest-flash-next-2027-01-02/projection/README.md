# A draft shortlist for Qwen3.8 Flash-Next

[Study](../) · [Full reproduction](../REPLAY.md) · [Worker experiments](../lab/) · [Raw screen counts](../measurements/screen.jsonl)

The first question was whether the Qwen4 rank-256 method would transfer to a 2,560-wide draft head. The starting worker copied a 106,299-row vocabulary into a separate 289,133,280-byte Q8_0 head. A projection over those rows worked, but it still excluded useful tokens. We got better proposals by screening the **entire 248,320-row native head** and reading selected rows straight from that head. This also avoided the separate copy.

## What changes during decoding

1. DFlash2 supplies seven hidden vectors. Each has 2,560 elements in 80 Q8_1 blocks.
2. A 256 by 2,560 Q8_0 transform projects each vector into 256 dimensions. The Q4 screen then estimates a score for every vocabulary entry.
3. We permute rows with an index stride of 4,099, coprime to 248,320. Each of the 970 groups of 256 contributes four candidates. The permutation spreads neighbouring vocabulary entries across the groups.
4. The worker evaluates these **3,880 candidates per position** against all 2,560 dimensions of the original Q8_0 weights. It passes the top 16 to the existing linear DFlash2 selector. Only this selector can use the compact output. A tree with a tail probability needs more scores.
5. The target evaluates the proposed sequence and commits only the verified prefix. No projected scores enter the target distribution.

The transform takes 696,320 bytes and the Q4 rows take 35,758,080. The table totals **36,454,400 bytes**. The seven sets of estimates and compact entries use another 7,170,240 bytes of scratch. The full native weights are already present for the target.

## Calibration

The [48 synthetic prompts](../checks/prompts.json) include prose, code, logical problems and structured output. The original tap captured the input to the draft head at every actual draft call. We used the first 48 requests of the recorded training job, excluding warm-up, separators and the two extra benchmark prompts. Every fourth prompt, starting with `synth03`, was held out in full. This gave 16,170 positions for the transform and 4,942 for the initial projection check.

[calibrate.py](calibrate.py) dequantises only the 36 calibration prompts and stores the lower triangle of the uncentred input second moment as FP32. That is the [matrix in this directory](second_moment.npy). [build.py](build.py) centres the output weight covariance, whitens using the input second moment and retains the 256 largest components in the resulting basis. It balances the component scales before quantisation. [qmse.cpp](qmse.cpp) fits the Q4 rows using the same routine as the [January Qwen4 study](../../goldcrest-qwen4-2027-01-01/projection/). The target, draft and adapter parameters remain unchanged. The repository excludes model weights, output embeddings, raw activations and generated responses.

### Why record the verification windows?

In the old worker, live timings helped decide when to propose a suffix from the input. Running the same capture binary twice changed the window sequence on eight of 48 synthetic prompts and the draft inputs on four. On `synth32`, the answers first diverged at output index 94. That worker could take a different arithmetic path at width eight. The second capture had 16,156 calibration positions instead of 16,170, and it produced a different matrix.

To reproduce the first capture, follow the [controlled replay](../lab/#replay-a-worker). [windows.txt](windows.txt) specifies only the input position, verification width and suffix flag at each step. No target choice or accepted length comes from that file. We reran all 50 measured requests with the diagnostic worker and checked all 3,106 steps, including five warm-up steps. The new capture reproduced every answer hash, the complete draft input file and the matrix byte for byte. The [three capture records](../measurements/calibration.json.gz) include counts and digests for the original, the unconstrained repeat and the controlled repeat. This table is only for reconstructing the earlier training inputs. The release runs the live policy.

## Build the table on the CPU

Use the verified second GGUF shard from [the worker instructions](../REPLAY.md). The measured toolchain used GNU C++ 15.2, Python 3.12.16 and NumPy 2.5.3 with four OpenBLAS and OpenMP threads on a Ryzen AI Max+ 395. From this directory, set `MODEL` to the prepared model folder, `GOLD` to the Goldcrest checkout, and `WORK` to a new scratch folder.

```bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
shard="$MODEL/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00002-of-00004.gguf"
mkdir -p "$WORK/tables"
g++ -O3 -march=native -fopenmp -fPIC -shared qmse.cpp -o "$WORK/fit.so"
python3 -IB build.py "$shard" "$WORK/fit.so" "$WORK/tables/f248320.bin"
sha256sum "$WORK/tables/f248320.bin"
```

The required digest is `6b56fc591a7db057c54e8c3d7c1a8d49e39ba8fd4891b71273c54912081d2c22`. The builder verifies the local head and calibration matrix, refuses an existing output, and writes the file only after checking its length and digest. Different eigensolvers, BLAS thread counts, CPU features or floating-point reductions can produce a different basis. Treat that as a different experiment. Keep both checks in place.

Only the exploratory probes need the following smaller tables. The last command also emits the identity vocabulary for the full-head replay.

```bash
vocab="$GOLD/terminal/data/draft_vocab.bin"
python3 -IB build.py "$shard" "$WORK/fit.so" "$WORK/tables/p1.bin" --subset "$vocab"
python3 -IB ../lab/probes/tables.py "$shard" "$vocab" "$WORK/fit.so" "$WORK/tables"
```

The initial screen is 16,003,376 bytes, SHA-256 `ce5e4bb4db828692823d92d62d8b0452e125610c4b0ffc6d2db188933a78633d`. On the [held-out subset test](../measurements/subset.jsonl) it retrieved the same best row as the exhaustive subset head at 4,889 of 4,942 positions. One German prompt accounted for 38 of the 53 misses.

## Separate retrieval accuracy from draft usefulness

We then captured a longer trajectory on the same 48 prompts and asked the drafter to predict from every committed position. Each run generated 256 tokens, yielding 255 anchors per prompt and 12,240 in total. We never supplied future output to the drafter. The held-out group has 3,060 anchors with seven draft positions apiece.

| Held-out comparison | Result |
| --- | ---: |
| Screen retrieved the exhaustive native head's best row | 21,324 / 21,420 |
| Screen and exhaustive head proposed the same first token | 3,040 / 3,060 |
| Screen and exhaustive head proposed identical seven-token chains | 2,889 / 3,060 |
| Subset screen predicted the next target token | 2,469 / 3,060 |
| Full screen predicted the next target token | 2,599 / 3,060 |
| Exhaustive native head predicted the next target token | 2,613 / 3,060 |

These counts answer different questions. Matching the exhaustive draft head measures retrieval. Matching the next token actually produced by the target measures draft usefulness. Neither measures whether the answer is correct. The [quality suite](../checks/) tests that separately.

## Replay the width calculation without the model

Each compressed CSV holds the seven confidence scores, the length of the matching prefix and the number of future positions available. The file names identify the subset screen, full screen and exhaustive full head. A suffix of `_4` means four rows per group. A suffix of `_0` means exhaustive scoring.

```bash
python3 -ISB replay.py
```

The simulator jumps to the next position after the accepted prefix and the target token. It charges every width its observed median cost in the calibration job. A projected rate from this calculation is an estimate. It ignores prompt time, launch variation and the different cost of exhaustive scoring. Use the complete worker timings for performance claims.

The odds rule halves the drafter's estimated odds of a hit. For confidence `p` this gives `p / (2 − p)`. It multiplies these conditional probabilities along the draft chain. Each extra row earns its probability of being reached and costs its extra verification time multiplied by the recent tokens per millisecond. The best cumulative gain determines the width. The moving totals start at 16 tokens in 380 ms, retaining 94% on each update. They reset at each request.

### Reproduce the fitted policy

The other adaptive rule in [replay.py](replay.py) uses a five-coefficient logistic fit. It models the probability that proposal *i* matches, conditional on reaching it with the correct prefix. Include the first wrong guess and stop. Omit the untested guesses after it. Truncate a trajectory at its last observed token. This leaves 34,822 labels from 36 prompts. [fit_width.py](fit_width.py) uses a unit quadratic penalty, including the intercept. Only the width policy uses these coefficients. They do not appear in the model or the target sampler.

To compare the worker's C++ decision rule with the published Python replay, use a checkout containing the Flash-Next changes. From this directory run

```bash
OPENBLAS_NUM_THREADS=1 python3 -IB fit_width.py
g++ -std=c++17 -O2 -Wall -Wextra -I"$GOLD/engine/include" test_window.cpp -o "$WORK/window"
python3 -ISB test_window.py | "$WORK/window"
```

The check includes invalid confidences, width caps, the same confidence after a fast and a slow history, then every decision encountered in 48 trajectories. In the fitted rule, the marginal cost is the difference of adjacent width medians. The recent rate is clamped between 0.023 and 0.072 tokens per millisecond. Each request starts with a fresh history.

### Simulations and actual workers

| Rule | Simulated held-out tok/s | 12-prompt worker tok/s | Mixed worker tok/s |
| --- | ---: | ---: | ---: |
| Fixed confidence 0.35 | 47.1502 | 47.147 | — |
| Fixed confidence 0.50 | 47.7428 | 47.954 | 50.287 |
| Fixed confidence 0.60 | 47.8889 | 48.053 | 50.385 |
| Halved odds | 48.5128 | 48.681 | 50.549 |
| Fitted conditional probabilities | 48.4942 | 48.764 | 51.159 |
| Fitted at a constant 0.044 tokens/ms | 48.2549 | 48.490 | — |

The first simulation column prices the same 3,060 held-out positions for every rule. The second column comes from `pol19`, nine policies on each of 12 prompts at 184 output tokens. The final column comes from `pol19b`, four policies in two orders on each of six prompts at 256 tokens. All policies returned a single shared output digest per prompt within each experiment. Consult the [worker arguments](../lab/workers.jsonl) and [timestamp gaps](../lab/timing.jsonl). Each worker rate pools the gaps for that rule. A dash means we did not include that arm.

The held-out prompts did not enter the fit. We used them to compare policies, so the results on these prompts are development evidence. The two adaptive policies trade places between simulation and live runs. The small spread is a reason to compare them on the longer workload as well. The nominal prices ignore varying expert reuse, draft agreement and changes in the cost of a long-context read.

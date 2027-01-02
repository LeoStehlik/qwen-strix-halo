# Isolated Flash-Next measurements

[Study](../../) · [Worker experiments](../) · [Command records](commands.jsonl) · [Probe source](src/) · [Raw output](logs/)

These tests answer narrowly defined questions about a kernel or a set of draft calls. Each microsecond measurement refers to the work inside the probe. For example, the attention test times many heads and the mixer test times a whole set of layers. Do not add these times to predict complete worker throughput. Several operations overlap.

## Reproduce a probe

Use the model directory, checkout, HIP runtime and scratch directory from [the reproduction guide](../../REPLAY.md). Set `STUDY` to the absolute path of this experiment, `ROCM_PATH` to the SDK and `HIP` to the directory of runtime libraries. Stop competing GPU work. Every variant gets a fresh directory. Run each label once per directory.

```bash
set -euo pipefail
lab="$STUDY/lab"
bash "$lab/build.sh" "$GOLD" stock "$WORK/stock"
bash "$lab/probes/build.sh" "$WORK/stock"
for label in att1 mb1 lora1 expd1 gate0; do
    python3 -IB "$lab/probes/run.py" "$label" --work "$WORK/stock" --hip "$HIP" --model "$MODEL"
done
```

The runner writes `runs/LABEL/output` and `runs/LABEL/engine.log` under that build. Add `--check` to resolve the inputs without running the probe. For a different row in the table, replace the variant in both builds and select the corresponding label. The programs use the ordinary Linux wave32 gfx1151 build. The numerical references and the candidates run on the same GPU.

| Worker variant | Probe labels | Comparison |
| --- | --- | --- |
| `stock` | `att1` | Joint K and V reads for 12-head attention, all eight widths, both orders |
| `stock` | `mb1`, `lora1` | The T2 mixer and low-rank projections at different shapes and widths |
| `stock` | `eg1`, `eg2`, `expd1` through `expd3` | Expert down kernels using rows from the local GGUF |
| `stock` | `gate0` through `gate5` | Q4_K gate and up kernel variants, including different numbers of groups and repeated inputs |
| `v1` | `micro` | Actual GPU projection on the captured subset draft inputs |
| `r5`, `r7`, `r17`, `r26` | `hc5`, `hc7`, `h17x`, `h26x` respectively | Hyper-connection down and up projections |
| `r11` | `select1` | QSA index scores and cell selection, up to 262,144 cells |
| `r13` | `draft1` | Captured draft calls with different ring, dot and projection settings |
| `r15` | `wider` | Same calls with different vocabulary sizes and numbers of survivors |
| `r16` | `steps1`, `steps16` | Replay a single-token advance at each possible anchor |
| `p03` | `gdn20`, `gdn21`, `gdn22`, `route23` | Recurrent-state and router variants, with a reference comparison inside each run |
| `p03` | `h29x`, `q32` | Q8_0 loads in the hyper-connections and dense projections |
| `p03` | `ws24`, `ab25`, `bf27` | Adapter entry projections, recurrent gates and BF16 matrix-vector products |

The `rerun*` records repeat selected probes using an independent archive build. Each `repeat` argument identifies the original command. The runs in [commands.jsonl](commands.jsonl) use `OUT` for the worker build's output directory, `SHARD2` for the second model shard, `HEAD` and `RANK` for files captured in `train`, `VOCAB` for the control vocabulary, and `TABLE` for locally generated projections.

## Capture and replay draft calls

First use the [worker instructions](../) to run `train` on `tapsched` with `--capture-windows`, `dtaps` on `r13` and `cstep` on `r16`. Use the table names in the [projection instructions](../../projection/). All captures are private scratch files. They include activations or model rows. Give the runner a writable scratch directory for each capture. It may add a local expansion of a trajectory.

```bash
python3 -IB "$lab/probes/run.py" micro --work "$WORK/v1" --model "$MODEL" --hip "$HIP" \
    --capture "$WORK/tapsched/runs/train" --tables "$WORK/tables"
python3 -IB "$lab/probes/run.py" draft1 --work "$WORK/r13" --model "$MODEL" --hip "$HIP" \
    --capture "$WORK/r13/runs/dtaps" --tables "$WORK/tables"
python3 -IB "$lab/probes/run.py" wider --work "$WORK/r15" --model "$MODEL" --hip "$HIP" \
    --capture "$WORK/r13/runs/dtaps" --tables "$WORK/tables"
python3 -IB "$lab/probes/run.py" steps1 --work "$WORK/r16" --model "$MODEL" --hip "$HIP" \
    --capture "$WORK/r13/runs/dtaps" --tables "$WORK/tables"
python3 -IB "$lab/probes/run.py" steps16 --work "$WORK/r16" --model "$MODEL" --hip "$HIP" \
    --capture "$WORK/r16/runs/cstep" --tables "$WORK/tables"
```

The variants in [dtime.sh](src/dtime.sh) encode ring, dot and projection from left to right. In [dtables.sh](src/dtables.sh), `base` uses the control vocabulary, `p1` uses its projection and `fN` uses a vocabulary of size N. The final integer is the number of candidates kept per group. Zero requests an exhaustive head. The timings printed by the drafter are GPU milliseconds per call. The adjacent wall and capture times cover different work.

[expand.py](src/expand.py) splits the committed hidden rows into single-token updates and uses the actual output at each anchor. The next token is never passed in as a hint. [stepfit.py](src/stepfit.py) reconstructs the linear selection from the 16-way scores. From the `r16` build directory, `python3 -B eval16.py` reproduces the ranking and width analysis. The four scripts [simcap.py](src/simcap.py), [look.py](src/look.py), [treestat.py](src/treestat.py) and [evaltree.py](src/evaltree.py) explore caps, re-ranking and alternative draft branches. Their computations use recorded candidates, not a second run of the target.

The calibration comparison in [rate.txt](logs/rate.txt) needs only the public CSV. It compares a fixed odds adjustment with online corrections and a look-ahead term. The training improvement did not carry to the held-out prompts.

```bash
g++ -std=c++17 -O3 "$lab/probes/src/calibrate_rate.cpp" -o "$WORK/rate"
python3 -IB "$lab/probes/src/rate.py" "$STUDY/projection/f248320_4.csv.gz" "$WORK/rate"
```

## Reading the raw logs

* [Attention](logs/att1.txt) has one line per width, variant and order. The first field records parity. [astats.py](src/astats.py) computes the mean of per-width medians.
* [The mixer](logs/mb1.txt) reports the width and variant, timing samples, then the mismatch fields. [The low-rank test](logs/lora1.txt) reports projection side, input size, rank, width, variant and differences before the timings. [loperf.py](src/loperf.py) groups the rows by shape.
* [Down](logs/expd1.txt) and [gate and up](logs/gate0.txt) report the mode and mismatch count before the minimum and median microseconds and effective bandwidth. The variants compare against the native kernels on the same data. Run [guperf.py](src/guperf.py) after all six gate probes for the ratios. A value below one means less time.
* [History](logs/gdn20.txt) reports width, pending count, order, variant, mismatches and microseconds. [g20stat.py](src/g20stat.py) compares medians by width and pending count. The convolution work is included in `gdn22` only. Compare each variant to its own reference.
* [Router](logs/route23.txt) reports width, numerical test count, order, variant, mismatches and microseconds. One reference and 18 fused variants see the same inputs, including ties and invalid logits. The two timing orders share the same numerical tests.

* [Gated workspace](logs/ws24.txt), [recurrent gates](logs/ab25.txt) and [BF16 reads](logs/bf27.txt) follow the same layout as the history test. The second field in the BF16 test is the output dimension. Tests for the 512-row router include an extra gate when there are two or more tokens. The other two tests use a constant second field.
* [The joint convolution sweep](logs/gdn22.txt) preserves **failed** candidates as well as successful ones. Its executable returns 2 if any numerical check fails. The runner verifies that the return code agrees with the recorded comparisons and the control passes. Variants 7 to 10 and 15 to 18 failed every one of their 80 comparisons. Reject them regardless of timing.

## Reuse a previous draft

From the `r16` probe directory after `steps16` and `steps1`, run `python3 -B stitch31.py`. The [simulation](src/stitch31.py) uses the newly committed anchor to look up a row in the previous draft’s selector. If the anchor is absent or the prior draft has run out of positions, the current selector works alone. A previous score can only affect the next choice within the current top 16.

In [the replay](logs/stitch31.txt), the lightest positive adjustment changed three choices on the held-out prompts, with a projected 48.516 tok/s against 48.494. The larger adjustments hurt prose. We left this out. The same directory contains [a separate check](logs/first29.txt) that gives more weight to the native vocabulary score at the first position. Reproduce it with `python3 -B first29.py`. The adjusted rule matched more short inputs but lost a next-token match on the 4K prose prompt. These are replay estimates, with no speed claim for either rule.

## How the GPU time splits

[Timeline summaries](../../measurements/timelines/) contain one record per interval from a draft selection to the next selection. The final round has no following selection and is omitted. Each record links the request position, width, acceptance and source from the worker trace to elapsed device time. [timeline.py](timeline.py) sums launch durations by kernel. It also clips launches to the interval and counts the union of active spans, so simultaneous work cannot double the elapsed time. All durations in the files use nanoseconds except the worker's `trace_ms` field.

```bash
cd "$STUDY/lab/probes"
python3 -ISB timeline.py ../../measurements/timelines/p06sync.jsonl.gz
python3 -ISB timeline.py ../../measurements/timelines/prof06.jsonl.gz
# After replaying a profiled worker locally
python3 -ISB timeline.py "$WORK/p06/runs/p06sync" --save "$WORK/my-profile.jsonl.gz"
```

The single-stream `p06sync` and concurrent `prof06` workers each returned the same 72 tokens for `synth00`. They both exercised the new gate, down projection, recurrent gates and BF16 kernel. In the six width-four intervals of `p06sync` the median interval was 69.096 ms, including 63.107 ms covered by GPU operations. Median gate time was 14.249 ms and median down time was 7.924 ms. In `prof06` the corresponding interval was 69.663 ms. Profiling on multiple streams changes how the runtime attributes duration to individual launches. Use a single stream to examine the breakdown and the [unprofiled workers](../) for speed comparisons. Each table row gives a separate median. Adding the rows cannot recover the median elapsed time.

## From operator tests to decoding

[Calculate the table](times.py) with `python3 -ISB times.py`. Each cell starts with the median of the recorded batch timings in both orders for one width and shape. Each shape and each of the eight widths has equal weight in the mean. Times are microseconds per measured operation. The shape for `gdn20` is the starting history length. For `bf27` and `q32` it is the output dimension. Use `python3 -ISB times.py q32 --group 10240` to inspect every variant at one dimension. Each variant is local to its own test. Mode zero is the control for that test.

| Test | Mode | Control µs | Candidate µs | What happened |
|---|---:|---:|---:|---|
| [Recurrent history](logs/gdn20.txt) | 6 | 57.767 | 51.927 | The full worker moved by 0.277% on the short set. We kept the earlier implementation. |
| [Router and plan](logs/route23.txt) | 8 | 8.913 | 6.010 | The full worker slowed by 0.181%. We kept the separate operations. |
| [Adapter workspace](logs/ws24.txt) | 10 | 419.583 | 91.010 | The largest change was at width eight, from 1,034.781 to 101.114 µs. |
| [Recurrent gates](logs/ab25.txt) | 9 | 6.237 | 4.183 | Reuse the narrow kernel with the Flash-Next input and head counts. |
| [Hyper-connection up](logs/h26x.txt) | 2 | 61.040 | 54.859 | Change the layout of the reduction for the wide launches. |
| [BF16 projections](logs/bf27.txt) | 2 | 16.562 | 11.803 | Reuse the short kernel at the 2,560-wide input. |
| [Additional Q8_0 load variants](logs/h29x.txt) | 2 | 53.792 | 53.371 | The difference was under one percent in isolation. |
| [Dense Q8_0 projections](logs/q32.txt) | 5 | 113.911 | 107.853 | A smaller grid and vector loads helped in isolation. The release keeps the original implementation. |

The four changes from `ws24` through `bf27` went through a combined comparison. Restricting the workspace change to width eight had alone moved decode from 48.1641 to 48.0505 tok/s. Using the four changes together across supported widths gave **47.4724 → 48.7699 tok/s** on the short set with 1,792 matching tokens per run. The two comparisons used different control runs. [short.py](../short.py) also checks common windows where both arms began at the same token position and chose the same width. For the combined changes, the median saving across 1,069 such windows was 0.644 ms. The times in this table describe isolated work. They do not predict the size of a throughput gain.

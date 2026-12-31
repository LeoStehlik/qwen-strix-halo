# Reproduce the Goldcrest decode comparison

## Check the records first

Run these commands from this study's directory in the research repository. Python 3.11 or later is sufficient for the offline analysis. No weights, GPU, network or third-party packages are needed.

```bash
python3 -ISB verify.py
python3 -ISB report.py
python3 -ISB decode_compare.py
python3 -ISB repeated.py
python3 -ISB concurrency.py
python3 -ISB decode_compare.py refined
python3 -ISB sensitivity.py
python3 -ISB rounds.py
python3 -ISB queues.py
```

[Checksums](SHA256SUMS) cover the portable files. [Machine, release and input hashes](identity.json), [worker arguments](launch.json), [baseline groups](series.json) and [per-request data](local.jsonl) distinguish the released workers, instrumented diagnostics and candidate builds. A SHA-256 comparison checks recorded identities. The calculations independently reconstruct the timings, comparisons and exclusions. Verifying actual model execution requires rerunning the workers.

## Set up an isolated GPU lab

Use a Strix Halo gfx1151 host with 128 GB RAM, space for both target layouts and the runtime, and no competing GPU traffic. The measurements used Ubuntu 26.04.1, kernel 7.0.0-56-generic, ROCm 7.14.1 and a Ryzen AI Max+ 395 with its Radeon 8060S. Run one worker at a time. Check available memory, swap and temperatures before starting and during each run. Profile dumps can be large. The portable scripts never start or stop installed services.

The next commands assume Bash. Use absolute paths. Work in a new directory so the archived measurements stay intact. Set SOURCE to a full [Goldcrest v2026.12.5 checkout](https://github.com/LeoStehlik/goldcrest/tree/v2026.12.5), PACKAGE to the extracted [Qwen4 release](https://github.com/LeoStehlik/goldcrest/releases/tag/v2026.12.5) and RUNTIME to the matching library directory with its tuning file. Follow the package's Q8_0 and BF16 PLE preparation instructions. MODEL holds pack, trunk40.gguf and mtp. PLE points to the BF16 table. Use the Python environment for the release with NumPy installed.

```bash
set -euo pipefail
umask 077
STUDY="$PWD"
WORK=$(mktemp -d)
cp -R "$STUDY/replay/." "$WORK/"
cd "$WORK"
export SOURCE PACKAGE RUNTIME MODEL PLE
export RELEASE="$WORK/local" OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
python -ISB make_profile.py --package "$PACKAGE" --runtime "$RUNTIME" \
  --model "$MODEL" --ple "$PLE" --new "$RELEASE" --hash-large
python -IB fetch.py
python -IB run.py prepared
```

The profile generator reconstructs the expert order, tokenizer path, flags and tuning configuration with no gateway credentials. The last command checks the [pinned public inputs](https://github.com/JohannesBertens/strix-benchmarks/tree/2b048ecd0f2e9a0936e390e605890e3b55034d17). It validates the 23 file digests, encodes each prompt and compares every ID with the supplied list. Gufo must also tokenize each request to the same IDs. The six prompts already contain the end of the thinking section. No chat wrapper or new reasoning prompt is added.

Goldcrest uses the [RadixArk DFlash-2 files](https://huggingface.co/RadixArk/Qwen4-35B-A3B-DFlash2/tree/e2d573467f835d61d460885e34eb2b0fdd52f187). Set RADIX to the local download directory.

```bash
export GOLD_DRAFT="$WORK/qwen4-35b-a3b-dflash2.q4_0-selq4.pack"
python "$SOURCE/terminal/tools/dflash2_pack.py" \
  "$RADIX/model.safetensors" "$RADIX/config.json" "$GOLD_DRAFT" \
  --q4_0 --q4_0-selector
sha256sum "$GOLD_DRAFT"
```

The packed file starts with digest `5998c27230a7`. The runner checks the entire hash. Gufo uses its [Q4_K_M DFlash-2 GGUF](https://huggingface.co/gufo-org/Qwen4-35B-A3B-DFlash2-GGUF) at the hash in identity.json. Use the [Gufo 0.43.0 Linux release](https://github.com/gufo-org/gufo/releases/tag/v0.43.0) with its own libraries. The [earlier shard assembly and equality check](../gufo-qwen4-prefill-2026-12-29/REPLAY.md) show how to prepare its separate BF16 second shard. Keep the original GGUFs intact. Use the first shard of this matched set. The earlier study used a different Gufo release.

```bash
export GUFO GUFO_LIBS GUFO_SHARD_ONE GUFO_DRAFT
sha256sum "$GUFO" "$GUFO_SHARD_ONE" "$GUFO_DRAFT"
mkdir runs
python -IB run.py runs/gold1 ar-A mtp-A df8-A
python -IB run.py runs/gufo1 u43ar-A u43mtp-A u43df-A
python -IB run.py runs/repB u43mtp-B u43df-B u43ar-B mtp-B df8-B ar-B
python -IB run.py runs/repC df8-C ar-C mtp-C u43df-C u43ar-C u43mtp-C
python -ISB read_rates.py runs/{gold1,gufo1,repB,repC}
```

GUFO is the executable path and GUFO_LIBS is the colon-separated library path. We used the native Goldcrest pipe and Gufo's loopback HTTP stream. Each name launches a fresh process, warms up on a separate short prompt and runs all six requests. Each measured answer contains 128 tokens. Its rate uses 127 token intervals. The pooled rate divides total intervals by summed decode seconds. The median gives equal weight to each case after taking the median across repeats. Never mix a profiled launch into these figures.

### Check the exact source changes

If you have the full Goldcrest repository, `python3 -ISB "$STUDY/check_source.py" "$SOURCE"` extracts just three files from the pinned engine revision using Git, applies both patches in order inside a temporary directory, and checks [the recorded hashes](source.json) at each step. This works without an AMD device. Your checkout stays untouched.

## Build the target-only patch

Use the tag's pinned build instructions, including its ROCm and liburing dependencies. The release control commit is `b448e7ee97749090d8f13c1dade78a0b9902281a`. Its build selects engine `5e4005bb91e3364f56bad1de4648ff3a251799d9`. A clean build on our host reproduced the shipped hash before we patched the disposable engine checkout.

```bash
BUILD="$WORK/build"
(cd "$SOURCE" && bash tools/tiercel/build-pinned.sh qwen4-wide "$BUILD")
sha256sum "$BUILD/out/strata"
patch -d "$BUILD/strata" -p1 --fuzz=0 <"$STUDY/decode.patch"
cmake --build "$BUILD/build/out" -j 6 --target strata
mkdir -p binaries
cp "$BUILD/out/strata" binaries/decode
sha256sum binaries/decode
mapfile -t pair < <(tr ' ' '\n' <"$STUDY/paired-order.txt" | sed '/^$/d')
python -IB run.py runs/contender "${pair[@]}"
python -ISB read_rates.py runs/contender
python3 -ISB "$STUDY/compare_lab.py" runs/contender > contender-comparison.json
mapfile -t fresh < <(tr ' ' '\n' <"$STUDY/fresh-order.txt" | sed '/^$/d;s/$/:chat,reason,code,tools/')
python -IB run.py runs/fresh "${fresh[@]}"
python -ISB read_rates.py runs/fresh
python3 -ISB "$STUDY/compare_lab.py" runs/fresh > fresh-comparison.json
```

The released file starts with `9cc8a1b49122`. Our patched file starts with `e3f9dc8b9434`. Toolchain differences can change the binary. The worker suffix `-usedecode-settrial` selects that local file and sets `GOLDCREST_Q4_DECODE=1`. All other model and drafting settings stay paired. This patch is a research build. Do not apply the earlier exploratory patches in replay/patches to this build.

## Separate execution speed from changed work

- [paired-plan.txt](paired-plan.txt) defines the primary endpoint. [decode_compare.py](decode_compare.py) reconstructs all paired deltas, including a subset with equal IDs, widths, accepted counts and lookup decisions. Compare each mode with its own control first.
- [QUALITY.md](QUALITY.md) describes the separate logit dumps, short grading fixtures and C++ runs. The row digests come from whole FP32 vocabulary vectors. The hashes reveal changes even when the most likely token does not change. The score dumps themselves and the model files stay outside this repository.
- [DECODE.md](DECODE.md) defines the fixed-width intervals. A `-clr` worker records a device timeline. `ar-x1-clr-fixed1`, `df3-x1-dc0-p0-clr-fixed3` and `df7-x1-dc0-p0-clr-fixed7` illustrate the three Goldcrest widths. Use the exact names and flags in launch.json. Append a colon followed by comma-separated fixture names from `held/fixed_00.ids` through `held/fixed_15.ids`, omitting the extension. Measure only the first target window. Profile separate workers after the uninstrumented timing run.
- [replay](replay/) includes operator probes, the runner, its flag translations, row comparisons and processing scripts. Some diagnostic scripts expect the disposable build's Ninja layout, the original directory naming or the lab traces. [verify.py](verify.py) needs only the public data. It does not need those private directories or an installed engine.

### Launch and memory notes

The primary worker comparisons used one active slot with a 262,144-token context and no prompt reuse. Diagnostic launches marked `-small` reduced the limit to 8,192. Goldcrest used three OpenMP threads, one OpenBLAS thread and a maximum prefill batch of 32,768 rows. Ordinary mode used the native greedy request with speculative and lookup proposals disabled. Gufo used greedy sampling with temperature zero. There is no random sampling seed to sweep. [All switches](launch.json) and [input file sizes and digests](identity.json) include the Q8_0 backbone, BF16 PLE, packed draft and runtime tuning file. The two engines use their own internal tile and microbatch shapes.

During the four unprofiled baseline groups the lowest sampled host MemAvailable was 64.10 GiB. System GTT peaked at 52.84 GiB, system swap use at 0.96 GiB and the GPU edge sensor at 84°C. These are sampled system counters. Unified memory makes adding GTT to host RSS misleading. [Sensor samples](sensors.jsonl.gz) and [pause reports](pauses.json) retain the slow intervals. No pause was subtracted from the wall clock.

## Reproduce the optional second patch

Start with the exact source and build directory used to produce `binaries/decode`. The two patches apply in order. Never mix the diagnostic chain in replay/patches with this pair.

```bash
patch -d "$BUILD/strata" -p1 --fuzz=0 <"$STUDY/next-stage.patch"
cmake --build "$BUILD/build/out" -j 3 --target strata
cp "$BUILD/out/strata" binaries/refined
sha256sum binaries/refined
python -IB run.py runs/nextscores \
  {ar,mtp,df8}-s-userefined-addr2-small-dump:prose_4k,code_4k \
  df3-s-userefined-addr2-dc0-p0-clr-fixed3:fixed_03,fixed_08
```

This suffix enables `GOLDCREST_Q4_DECODE=1`, `GOLDCREST_EXPERT_DOWN=1` and `GOLDCREST_ROWS=1`. The first switch enables the three changes in the first patch. The others change the Q8_0 down projection and short BF16 projections. The verification launch uses the same restricted 8,192-token capacity as the three `-j-small-dump` controls. Check the SHA-256 digest of every FP32 score row and its sequence of positions and widths. The dump includes speculative rows. The [comparison script](replay/scores.py) reads the files. If testing only the second patch, produce the control files with the following command first.

```bash
python -IB run.py runs/controls {ar,mtp,df8}-j-small-dump:prose_4k,code_4k
```

Use a dedicated diagnostic trace to confirm the new kernels were called. The symbol counts depend on the trace writer. They are evidence of dispatch only. Use separate workers without tracing or score dumps for timing.

```bash
mapfile -t pair < <(tr ' ' '\n' <"$STUDY/refined-order.txt" | sed '/^$/d')
python -IB run.py runs/panel2 "${pair[@]}"
python -ISB read_rates.py runs/panel2
python3 -ISB "$STUDY/compare_lab.py" runs/panel2 > panel2-comparison.json
```

[compare_lab.py](compare_lab.py) reads new worker logs directly and checks prompt hashes against the archived inputs. It reports throughput, token and verification schedule agreement for each pair. The two six-prompt runs also give [per-width timings](rounds.py) for pairs with matching recorded paths. The script checks launch names and data completeness. Check the actual binary hashes, flags, launch sequence and hardware state separately before comparing your machine to these numbers.

### Reproduce the isolated projections

For these, use the tree with **only** decode.patch applied. Keep the environment of the pinned HIP build, including the compiler and library paths. The scripts obtain compile flags and linked objects from the build’s Ninja files. Run them in the writable replay directory.

```bash
python -IB rowsbuild.py "$BUILD"
python -IB gatebuild.py "$BUILD"
python -IB downbuild.py "$BUILD"
STRATA_HALO_Q4=1 STRATA_HALO_Q4_EXACT=0 STRATA_RDNA_Q6K=1 STRATA_TSUM=1 \
 STRATA_LFUSE=1 STRATA_MMVF_ROWS=1 ./rows_probe >rows-events.txt
for test in gate down; do
  STRATA_HALO_Q4=1 STRATA_HALO_Q4_EXACT=0 GOLDCREST_Q4_DECODE=1 \
    "./${test}_probe" >"${test}-events.txt"
done
```

Each operator probe must exit successfully and print `checked` on its final line. The reducer [inner.py](inner.py) reads the three event files next to itself. For the grouped tests each sample times two graph replays of eight banks and divides by sixteen. The full expert produces the reference buffers before we time either phase. The down projection and gate pass have distinct graph captures.

## Optional overlap screen

Use the [recorded plan](queue-plan.txt) and [launch list](queue-order.txt). The shared-expert portion uses the five-change worker above. The prefetch portion uses a separate exploratory binary. Apply the following sequence only to a **fresh** v2026.12.5 engine build. The cumulative prototype contains several alternatives. The [flag mapping](replay/settings.json), [additional switches](replay/more.json) and each worker's [stripped launch record](launch.json) show which ones actually ran.

```bash
EXPLORE="$WORK/exploration"
(cd "$SOURCE" && bash tools/tiercel/build-pinned.sh qwen4-wide "$EXPLORE")
for step in early expert ahead dense exact8 next handoff shared register fork stripe tile round; do
  patch -d "$EXPLORE/strata" -p1 --fuzz=0 <"patches/$step.patch"
done
cmake --build "$EXPLORE/build/out" -j 3 --target strata
cp "$EXPLORE/out/strata" binaries/rounding
mapfile -t pair < <(tr ' ' '\n' <"$STUDY/queue-order.txt" | sed '/^$/d;s/$/:prose_4k,code_4k/')
python -IB run.py runs/screen3 "${pair[@]}" \
 df3-V4-userefined-addr2-addforkple-dc0-p0-clr-fixed3:fixed_00,fixed_03,fixed_08 \
 df3-V4-userounding-setpair7-addaheadple-dc0-p0-clr-fixed3:fixed_00,fixed_03,fixed_08
```

The two final workers collect separate device traces. The timed arms use no profiler. This diagnostic uses `STRATA_VERIFY_EARLY_PLE_FLAG=1` on both sides so the prompt-layer embedding ready flag is raised before launching each graph. The original measurements used the release default. Do not compare absolute rates across these two experiments.

Use separate diagnostic workers to compare the second stream plus the early ready flag to the release control already recorded for the five-change worker. The score dumps never enter the timed comparison.

```bash
python -IB run.py runs/queuescores \
  {ar,mtp,df8}-s-userefined-addr2-addforkple-small-dump:prose_4k,code_4k
mkdir -p deliver
python3 -ISB scores.py runs/controls/{ar,mtp,df8}-j-small-dump \
  runs/queuescores/{ar,mtp,df8}-s-userefined-addr2-addforkple-small-dump
mv deliver/logits.json deliver/queue-logits.json
```

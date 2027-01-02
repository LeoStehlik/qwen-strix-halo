# Reproduce the Flash-Next measurement

[Results](README.md) · [Hardware and input hashes](identity.json) · [Quality checks](checks/) · [Earlier builds and experiments](lab/)

The measured configuration is a single Ryzen AI Max+ 395 with 128 GB of unified memory, a 40-CU Radeon 8060S (gfx1151), Linux and ROCm 7.14.1. The target is Qwen3.8 Flash-Next UD-Q4_K_XL. We load Alexey Fateev’s gated workspace adapter with tiled value heads, run both passes and keep the eight-row verification limit. The serving protocol is the engine’s local standard input and output. There is no network server in the test.

## Start with the records

From this directory the following checks take no GPU, model downloads or Python packages.

```bash
sha256sum -c SHA256SUMS
python3 -ISB verify.py
```

For a fresh measurement use an idle 128 GB host, with room for the model, the pack and fresh work directories. The four GGUF shards alone take about 111 GB. The score dumps in the optional numerical checks can add several GiB each. Use a private scratch directory. The worker log and traces there can contain generated tokens.

## Prepare the checkouts

Use a full history of [Goldcrest](https://github.com/LeoStehlik/goldcrest). The pinned build helper extracts its source into a new directory. It leaves the working checkout alone. Use a fresh shell with Bash, Python 3.12, Git, CMake, Ninja, GNU C++, OpenMP, the ROCm SDK, OpenSSL and liburing development files. Set `ROCM_PATH` to the SDK root and `HIP` to the directory containing the runtime libraries for this target. The measured compiler and runtime identities are in [identity.json](identity.json). The worker subprocess sets its library path to `HIP`. Keep the compatible runtime libraries together there.

```bash
set -euo pipefail
umask 077
export STUDY="$PWD"
export WORK="$(mktemp -d "$HOME/flash-next.XXXXXXXX")"
export GOLD="$WORK/goldcrest" MODEL="$WORK/model"
export ROCM_PATH=/opt/rocm
export PATH="$ROCM_PATH/llvm/bin:$ROCM_PATH/bin:$PATH"
export LD_LIBRARY_PATH="$ROCM_PATH/lib:$ROCM_PATH/lib/rocm_sysdeps/lib"
git clone https://github.com/LeoStehlik/goldcrest.git "$GOLD"
git -C "$GOLD" checkout --detach 6ec41a2945a1fcb255bcdfe7d52e214d048c8b29
git clone https://github.com/JohannesBertens/strix-benchmarks.git "$WORK/prompts"
git -C "$WORK/prompts" checkout --detach 2b048ecd0f2e9a0936e390e605890e3b55034d17
export INPUTS="$WORK/prompts/data/speed"
python3.12 -m venv "$WORK/venv"
source "$WORK/venv/bin/activate"
python -m pip install -r "$GOLD/terminal/requirements.txt"
```

Use the six unmodified [speed input files](https://github.com/JohannesBertens/strix-benchmarks/tree/2b048ecd0f2e9a0936e390e605890e3b55034d17/data/speed). Each file contains comma-separated token IDs. The runner checks the token count and the SHA-256 of the space-separated decimal IDs.

## Prepare the same model

If you already have this installation, point `MODEL` at the directory containing `UD-Q4_K_XL`, `adapter`, `pack` and `dflash2`. Existing installations can use symbolic links to these directories. To make a fresh copy follow the [Flash-Next T2 preparation steps](https://github.com/LeoStehlik/goldcrest/blob/6ec41a2945a1fcb255bcdfe7d52e214d048c8b29/docs/SKEPTIKAL_TECHIE.md#flash-next-t2). The steps below use the same pinned shards, adapter, packer and tuned selector. They require the `hf` command for the two model downloads.

```bash
cd "$GOLD"
mkdir "$MODEL"
hf download unsloth/Qwen3.8-Flash-Next-GGUF --include 'UD-Q4_K_XL/*.gguf' \
    --revision 38bb39ee97821de2c9009abb7e93950eec396e66 --local-dir "$MODEL"
hf download alesha-pro/Looped-Qwen3.8-Flash-Next ckpt_final.safetensors ckpt_final.json \
    --revision 6dd1db3e9e66ae80e29cfc816f604cc0960e0cec --local-dir "$MODEL/adapter"
export SHARD1="$MODEL/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf"
python3 -B terminal/tools/iq_pack.py --gguf "$SHARD1" --out "$MODEL/pack" --compat-bf16
PYTHONPATH=terminal python3 -B - "$MODEL" <<'PY'
from strata_control.drafting_fetch import ensure_tuned
import sys
path = ensure_tuned(sys.argv[1], backend="hip")
if not path:
    raise SystemExit("The tuned Flash-Next drafter is missing")
print(path)
PY
```

The tuned drafter is `dflash2/qwen3.8-flash-next-dflash2.strata1.q4_0-selq4.pack`, SHA-256 `4df2e5ab2b47c064afbe662e16e4f06569877125c2d0e2123a4ac755266c664c`. The draft vocabulary for stock runs and the expert profile come from `terminal/data` in the pinned checkout.

We rebuilt the pack from the four shards and checked it against the setup used for timing. The dense weights, expert index and vocabulary matched. The compatibility manifest contains a local source path. The validator normalises just its directory and checks the rest of the manifest. The two accepted `tokenizer.json` files differ in whether the field `ignore_merges` explicitly carries its default value of `false`. Their byte counts and hashes are pinned separately. See [the file list](https://github.com/LeoStehlik/goldcrest/blob/6ec41a2945a1fcb255bcdfe7d52e214d048c8b29/tools/tiercel/flash_next_files.json).

## Build the workers and screen

```bash
cd "$GOLD"
JOBS=4 bash tools/tiercel/build-pinned.sh flash-next-decode "$WORK/fast"
export FAST="$WORK/fast/out/strata"
cat "$WORK/fast/engine-source.txt"
sha256sum "$FAST"

cd "$STUDY"
JOBS=4 bash lab/build.sh "$GOLD" stock "$WORK/original"
export REFERENCE="$WORK/original/out/stock"

cd "$STUDY/projection"
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
mkdir "$WORK/tables"
g++ -O3 -march=native -fopenmp -fPIC -shared qmse.cpp -o "$WORK/fit.so"
shard="$MODEL/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00002-of-00004.gguf"
python3 -IB build.py "$shard" "$WORK/fit.so" "$WORK/tables/f248320.bin"
```

The [projection notes](projection/) explain how to regenerate the calibration matrix and fit the timing policy. This procedure uses the measured calibration matrix and your local output head. It produces a 36,454,400-byte file. Both the builder and the worker check the exact digest. The reference build extracts the [starting source](https://github.com/LeoStehlik/goldcrest/commit/ec3b440e6fa0ba48020d2276871242a92d1f96ac) with the new option absent.

## Use the same runtime

We compiled with ROCm 7.14.1. At run time we used the libraries from [Strata’s v0.2.25 Halo archive](https://github.com/Niko1221/Strata/releases/tag/v0.2.25) for all three workers. The compile tools still use `ROCM_PATH`. The benchmark gives its worker only the selected directory in `LD_LIBRARY_PATH`. Extract the archive into a separate directory and leave the worker beside its original files.

```bash
runtime=strata-engine-0.1.73-linux-x86_64-hip-halo.tar.gz
curl --fail --location --retry 3 -o "$WORK/$runtime" \
    "https://github.com/Niko1221/Strata/releases/download/v0.2.25/$runtime"
echo "0f23bf7e320f691dd4f4ddeaebee827f9d7fa456da57318da94502a2ebb18454  $WORK/$runtime" | sha256sum -c -
export HIP="$WORK/halo"
mkdir "$HIP"
tar -xzf "$WORK/$runtime" -C "$HIP"
```

Keep the runtime's `tuning` directory where it is. The engine looks for a matching hipBLASLt table beside the **executable**. We did not add a gfx1151 table to that directory. A log message about `STRATA_HCD_EXACT` and falling back to hipBLAS on large prompt chunks is expected in this layout. A different BLAS algorithm can change the prompt state, so compare workers with the same layout.

## Get the published control

```bash
control=skeptikal-strata-v0.2.34-gfx1151-r2.2-flash-next-t2
url=https://github.com/LeoStehlik/skeptikal-strata/releases/download/skeptikal-techie-v0.2.34-gfx1151-r2.2
curl -fL --retry 3 -o "$WORK/$control.tar.gz" "$url/$control.tar.gz"
echo "9d93e413def56dc1019175b52cfa03b4d86373c240ace32ee0baf83eb5d7e8a8  $WORK/$control.tar.gz" | sha256sum -c -
tar -xzf "$WORK/$control.tar.gz" -C "$WORK"
(cd "$WORK/$control" && sha256sum -c --strict --quiet SHA256SUMS)
export R22="$WORK/$control/bin/strata"
echo "6f0a25857de7fddeff3e8acf1cb9e3cc46305cdb96b4396fd3da04c110dd4c54  $R22" | sha256sum -c -
```

The historical R2.2 source is `d643f3e485723edc14c16d8d53af200aedc077af`. The older [R2 executable](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/skeptikal-techie-v0.2.34-gfx1151-r2) has a different hash. Keep them separate.

The [published archive](https://github.com/LeoStehlik/skeptikal-strata/releases/download/skeptikal-techie-v0.2.34-gfx1151-r2.2/skeptikal-strata-v0.2.34-gfx1151-r2.2-flash-next-t2.tar.gz) contains 29,845,235 bytes. Its SHA-256 is `9d93e413def56dc1019175b52cfa03b4d86373c240ace32ee0baf83eb5d7e8a8`. We downloaded it again, checked its internal and external checksums and compared the worker byte for byte with the lab copy. The build descriptors differed only in the Control commit. The same worker, launch arguments, expert profile and draft vocabulary were in both. The final comparison uses the worker extracted from the public download. [The identities](identity.json) record both Control commits.

## Verify the inputs and run

The archived ordinary reference is the earlier `pureall` run. It used the same target, both loop passes and automatic expert capacity. Its original timestamps and response hashes appear in the benchmark folder. For a fresh reproduction, the example runs that control after the four timed passes. The first invocation only checks the files. Use `--hash-all` at least once for each model directory. It adds a sequential read of all four shards. Without that flag the runner still checks file sizes, manifests and the digests of files smaller than 1 GiB. Keep setup and verification time separate from decode time.

```bash
cd "$STUDY"
tool="$GOLD/tools/tiercel/flash_next.py"
local_files=(--model "$MODEL" --hip "$HIP" --inputs "$INPUTS")
fast=(--mode fast --worker "$FAST" --projection "$WORK/tables/f248320.bin")
stock=(--mode stock --worker "$R22")
ordinary=(--mode ordinary --worker "$REFERENCE")
python3 -ISB "$tool" "${local_files[@]}" "${fast[@]}" --hash-all --check
python3 -ISB "$tool" "${local_files[@]}" "${stock[@]}" --hash-all --check
python3 -ISB "$tool" "${local_files[@]}" "${stock[@]}" --output "$WORK/stock-a"
python3 -ISB "$tool" "${local_files[@]}" "${fast[@]}" --reverse --output "$WORK/fast-b"
python3 -ISB "$tool" "${local_files[@]}" "${fast[@]}" --output "$WORK/fast-a"
python3 -ISB "$tool" "${local_files[@]}" "${stock[@]}" --reverse --output "$WORK/stock-b"
python3 -ISB "$tool" "${local_files[@]}" "${ordinary[@]}" --output "$WORK/ordinary"
python3 -ISB checks/bench.py "$WORK/fast-a" "$WORK/fast-b" \
    --against "$WORK/stock-a" "$WORK/stock-b" --ordinary "$WORK/ordinary" --expect-match
```

Each `--output` directory must be new. The runner records the actual worker hash, mode and order in `plan.json`, a line for each cold request in `timing.jsonl` and the engine log and trace. The [comparison script](checks/bench.py) verifies the two orders, reports the pooled rates, counts all gaps at least 100 ms long and names every changed reply. The flag `--expect-match` fails on any changed candidate reply. It permits changed replies on the older draft control. Omit `--ordinary` to use the archived ordinary reference.

The three modes share the quantised target, the tiled T2 adapter, int8 KV, 16,384-token prefill chunks and a 262,144-token context ceiling. The measured prompts range from 3,669 to 175,533 tokens. The worker uses mapped experts, mapped PLE and no prefill borrowing. Conversation reuse and spill are off. The common `--ssd-experts` hint speeds up loading here. To reproduce the original mapped-only loader, add `--mmap-only` on every arm. Avoid comparing a warm process with a newly loaded one. Check the reported expert slot counts. `--all-experts` requests 24,576 slots explicitly and is intended for a free host with sufficient memory.

- `ordinary` turns off neural drafting, suffix proposals and lookup, so the verifier takes a single row at a time.
- `stock` uses the original 106,299-entry draft vocabulary and the original 0.35 confidence threshold.
- `fast` enables the opt-in kernels, native output head, calibrated screen and adaptive widths. The target still makes the final token decision.

A process receives a 16-token warm-up and a one-token separator before the measured requests. Each measured request also ends with an unmeasured separator. The client times every token on receipt with a monotonic clock. For a 512-token answer it records 511 intervals after the first token. Pool all 3,066 intervals in one order, or 6,132 across both, and divide by their summed elapsed time. This counts every stall. Initial prompt processing, time to first token, process startup and idle time between requests are separate. Report the individual orders and split prose and code as well as the pooled rate.

For stronger tests of the computation use the [score, cache, sampling, image and task checks](checks/). A match on the timing prompts alone cannot establish equal model quality on other inputs.

# Reproducing the sustained decode study

[Results](README.md) · [Trial notes](LAB_NOTES.md) · [Hardware, normalized worker arguments and hashes](identity.json)

## Start with the recorded measurements

Use a clone of this repository so that the [preceding study](../goldcrest-qwen4-decode-2026-12-31/) is alongside this one. From this directory use Bash and Python 3.10 or later. These checks do not launch the model.

```bash
HERE="$PWD"
sha256sum --strict --quiet -c SHA256SUMS
python3 -ISB verify.py
```

Each speed row records the prompt hash, actual input and output lengths, stopping condition, prompt reuse, worker prefill time, first token, request wall time and all inter-token intervals. Timestamps are client monotonic times in nanoseconds relative to the request. The first run converts monotonic seconds to rounded nanoseconds before differencing. For each configuration divide the total number of intervals times 1,000,000,000 by their sum. Average rates per prompt would weight unequal durations differently. A token digest hashes the ASCII decimal IDs in order, separated by one space, with no trailing space. Gufo rows instead hash the emitted UTF-8 text.

Goldcrest ran on Ubuntu 26.04.1 LTS, Linux 7.0.0-56-generic, amdgpu and ROCm 7.14.1. Tiercel used the performance CPU governor and high GPU policy. The 128 GB host used a single 40-CU gfx1151. The first candidate group reached 83 °C at the GPU edge and 52.32 GiB of system GTT. Available host memory stayed above 63.66 GiB in those samples. The group included separate diagnostics. The [identity record](identity.json) gives the sampled ranges and the exact sizes and SHA-256 values of the model shards, BF16 PLE, packed experts, tokenizer, draft files and worker binaries.

## Check the engine patch

Use a full Goldcrest checkout. The starting commit already contains the five changes from the previous work. The patch covers the 18 engine files that changed after that point. This verification uses a temporary Git index and leaves the working tree unchanged.

```bash
git clone https://github.com/LeoStehlik/goldcrest.git "$WORKSPACE/goldcrest"
SOURCE="$WORKSPACE/goldcrest"
(
  set -e
  scratch=$(mktemp -d)
  export GIT_INDEX_FILE="$scratch/index"
  git -C "$SOURCE" read-tree 3964ab7e497281e249cf0d3675f92da0c9fda300
  git -C "$SOURCE" apply --cached --check "$HERE/decode-release.patch"
  git -C "$SOURCE" apply --cached "$HERE/decode-release.patch"
  test "$(git -C "$SOURCE" write-tree --prefix=engine/)" = cfd4e0dc9acc59d1ddddaa67f0c88ae36a18abb6
)
```

Set `WORKSPACE` to an existing scratch directory first. The resulting engine tree matches `3f242502a4162d3dc62cda2cbab8d51aa55304c3`. The measured executable has 77,787,792 bytes and SHA-256 `9b68898cf6c3944eb6ced518295f5c73f3e4aa09742417012b5b6d32997306ac`. A different toolchain can produce different bytes. The patch incorporates the generic HIP prefill guard. We verified the gfx1151 worker before and after that guard byte for byte.

## Models and controls

Use the [earlier preparation instructions](../goldcrest-qwen4-decode-2026-12-31/REPLAY.md). Set absolute paths for `SOURCE`, `PACKAGE` (the previous 2026.12.5 archive), `RUNTIME`, `MODEL`, `PLE` and `GOLD_DRAFT`. The earlier helper creates an isolated `WORK` directory, local `RELEASE` profile and checks the public fixtures. The two exact-size cold inputs in that study’s `replay/held` directory have the same token IDs as the ones used here. Keep model files and GPU libraries outside the research tree. Stop any other inference process on the device first.

Use [RadixArk’s checkpoint](https://huggingface.co/RadixArk/Qwen4-35B-A3B-DFlash2/tree/e2d573467f835d61d460885e34eb2b0fdd52f187) with `dflash2_pack.py --q4_0 --q4_0-selector`. Check the packed SHA-256 `5998c27230a728413d0011a3f9522ea9f856b1ccd8d7f078c4a3335b62ff008b`. The reduced vocabulary contains IDs 0 through 65,535 and 247,000 through 248,319 inclusive, as little-endian 32-bit integers. It applies to drafting only.

Use the earlier helper in its scratch copy. It checks the hashes of all six input files. This command requests the longer budget for the two 2026.12.5 controls. Each experiment needs a new output directory.

```bash
cd "$WORK"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 OUTPUT_CAP=512
python -IB run.py runs/reference-512 ar-D df8-A
```

The ordinary worker kept `--spec 3` for the prompt and graph arithmetic. The runner removed `--mtp` and supplied `--suffix-draft 0 --lookup-max-t 0`. The fixed control used `--draft dflash2 --draft-conf 0.35 --draft-fallback none --spec 8 --draft-cap 8`. Both used `--max-context 262144 --prefill 32768 --expert-cache 10240 --ple-io ram --kv int8`. The release measurement records separate trace switches in [identity.json](identity.json). The public launcher omits those diagnostics.

For Gufo use [v0.43.0](https://github.com/gufo-org/gufo/releases/tag/v0.43.0) and its [Q4_K_M draft](https://huggingface.co/gufo-org/Qwen4-35B-A3B-DFlash2-GGUF) from the earlier study. Set `GUFO`, `GUFO_LIBS`, `GUFO_SHARD_ONE` and `GUFO_DRAFT` there. The previous runner forces continuation. For natural stopping, change the one setting in a fresh scratch copy after the forced run.

```bash
python -IB run.py runs/gufo-512 u43df-A
python - <<'PY'
from pathlib import Path
p = Path("gufo_local.py")
s = p.read_text()
assert s.count("ignore_eos=True") == 1
p.write_text(s.replace("ignore_eos=True", "ignore_eos=False"))
PY
python -IB run.py runs/gufo-natural u43df-N
python -IB run.py runs/gufo-repeat u43df-N
```

Gufo used one session, `--context 262144 --cache-ram-bytes off --speculative dflash2`. Temperature was zero and prompt caching was off. The timing uses the first and last streamed completion events. Both engines used greedy decoding, with no sampling seed. Each engine controls its own microbatches.

## Candidate runs

Set `APP` to the extracted Goldcrest 2026.12.6 package with its Python dependencies installed. Set `INPUTS` to the checked `bertens/data/speed` directory. The [standalone copy of the benchmark](bench_decode.py) verifies the ID files, uses a private state directory and invokes the package launcher. It requests a 16-token warm-up on a 14-token prompt and an unmeasured one-token separator between requests. Each measured request sets `ckpt=0`. Only one request runs at a time. The server and conversation cache are outside this timed path.

```bash
args=(--runtime "$RUNTIME" --pack "$MODEL/pack" --native "$MODEL/trunk40.gguf"
      --ple "$PLE" --mtp "$MODEL/mtp" --dflash2 "$GOLD_DRAFT")
python -B "$HERE/bench_decode.py" --package "$APP" --inputs "$INPUTS" \
  --output forward.jsonl -- "${args[@]}"
python -B "$HERE/bench_decode.py" --package "$APP" --inputs "$INPUTS" \
  --reverse --output reverse.jsonl -- "${args[@]}"
python -B "$HERE/bench_decode.py" --package "$APP" --inputs "$INPUTS" \
  --limit 1024 --output longer.jsonl -- "${args[@]}"
```

The 112 requests use the 32 [previous strict JSON fixtures](../goldcrest-qwen4-decode-2026-12-31/tasks.json), [40 more cases](questions.json) and the [first 20 GSM8K test questions](https://github.com/aiordanescu/talus-public/blob/c3b7e597b4641f0a8494b22bb47d51c26a590f4e/bench/loop/gsm8k20.json) in each of two reasoning modes. Set `MATH` to that exact JSON file. Its SHA-256 is `804ae609f3a3752158bfaf81c7de219b9484d222607252a643eb88068290b8d2`.

```bash
python -B "$HERE/grade.py" --package "$APP" --pack "$MODEL/pack" --math "$MATH"
python -B "$HERE/grade.py" --package "$APP" --math "$MATH" --output answers.jsonl "${args[@]}"
```

The first command verifies the prompt hashes without GPU inference. The second runs the questions and saves hashes and grades only. JSON checks require natural termination, exact key sets, correct value types and no duplicate keys. High effort must close the thinking tag. Integer tasks accept only the correct signed decimal integer. Budgets are 513 tokens for the earlier direct questions, 512 for the new direct questions and 4,096 for high effort. A changed answer requires inspection even when its grade is unchanged.

For cache tests, start each package with a fresh state directory and its normal 8 GiB conversation cache. Run `python tools/tiercel/replay_cache.py PATH_TO_PROFILE` against the resulting local profile. Keep the profile private. The three direct worker pairs use the short code prompt, the exact 32,768-token fixture and medium prose. Request up to 96 tokens, send a one-token separator with checkpointing disabled, prime the prompt without its final 16 IDs for one token, then request the complete prompt again. Compare reuse counts, stop reason and the generated ID digest within each mode.

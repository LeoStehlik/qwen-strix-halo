# Replaying the 17 December Strata comparison

[Results](README.md) · [Measured profiles](profiles.json) · [Binary, model and test identities](checks.json)

## Read the evidence offline

Keep the repository layout. The adjacent 16 December [request fixture](../qwen4-fused-injection-2026-12-16/) holds the exact prompt IDs, output caps, expert profile hash and follow-up suffix. Its name records where we created the prompts. The rejected fusion switch is off in this study. The manifest request hashes come from the [R2 HTTP check](../qwen4-exact-injection-2026-12-16/r2-live.json).

From the repository root, use Python 3.10 or later.

```bash
study="$PWD/experiments/strata-v0.2.33-2026-12-17"
python3 -B "$study/verify.py"
(cd "$study" && sha256sum --check SHA256SUMS)
```

You can also pass `--archives /path/to/archives` to `verify.py`. It checks the archive hashes before opening them, reads the manifest and engine without extracting the tarball, and compares them to the live records. Both distribution files must be present. The default verifier needs no model, accelerator or network connection.

## Streamed tool test

Use the matching Control, launcher, API model name and executable. Follow the [build guide](https://github.com/LeoStehlik/Strata/blob/skeptikal-techie-v0.2.33-gfx1151/docs/SKEPTIKAL_TECHIE.md) in the selected archive through `--check`. Use an idle GPU. Start one worker at a time with an empty state directory and a temporary API key shared only with your local test client. The server binds to loopback. Keep the key out of the command line, terminal logs and captures.

In the server terminal use the model-specific `args` array from the guide. The benchmark arms used the same executable and profile. For each run choose a fresh directory, start the worker, wait for the model to be ready and send the two-turn test once. Stop that worker before the next arm.

```bash
# With STRATA_API_KEY already exported and the guide's args array in scope.
state=$(mktemp -d)
# First and fourth starts
python start.py --state-dir "$state" --no-tool-args-as-written "${args[@]}"
# Second and third starts, each in a fresh directory
# python start.py --state-dir "$state" "${args[@]}"
```

In a second terminal with the same key and the absolute `study` path, run `python3 -B "$study/http_replay.py" --family q4 --port 8083`. For the Flash-Next check use `--family flash`. Each invocation posts the synthetic request, reads streamed tool-call deltas, validates the requested arguments, supplies a fixed lookup result and checks the final answer. It executes no external tool. The request prompt asks for a Boolean and a specific order. A model can choose a spelling that already survives a round trip, so look at the cache counters as well as the answer.

Compare the first body hash with [http.json](http.json), then compare the **second** request’s `cached`, `fresh` and completion time. The tool call ID changes between fresh runs. Preserve it exactly inside the two-turn sequence. A fresh process matters because the previous call history and cache could otherwise survive. In our experiment all four first requests started with zero cached tokens. An earlier client request can change that, even in a new chat. The run did not test concurrent sessions.

For a separate CPU-only template check, run this inside the extracted `terminal` directory with that Control’s Python dependencies installed. Set the two pack paths to the directories containing `tokenizer/chat_template.jinja`.

```bash
STRATA_TOOL_ARGS_AS_WRITTEN=0 python -B "$study/tool_render.py" "$Q4_PACK" "$FLASH_PACK"
STRATA_TOOL_ARGS_AS_WRITTEN=1 python -B "$study/tool_render.py" "$Q4_PACK" "$FLASH_PACK"
```

Each invocation must be a fresh interpreter. The frontend reads the setting at import. We also ran with the flag set in the previous R2 archive. Compare [old](tool-render-old.txt), [disabled](tool-render-off.txt) and [enabled](tool-render-on.txt).

## Raw Qwen4 test

This tests the engine directly, bypassing Control’s HTTP recovery and tool history. Use the Q8_0 trunk plus BF16 PLE recipe in the build guide, with the same weight digests, exact binaries, 10,240 expert slots and gfx1151 tuning. Run `start.py --check` once with a private `--state-dir` to make `qwen4-q8-bf16/expert-profile.bin`. Set `Q4` to the extracted v0.2.33 archive, `R2` to its Qwen4 predecessor, `D` to the prepared weights directory and `STATE` to the state root. `HIP` is the absolute directory holding the tested shared libraries, hipBLASLt data and tuning, normally `$Q4/halo`. Use the package Python environment for preparing model files.

Start from an idle machine with no other serving workload. We paused ACE Music and used one single-slot worker at a time. We made no attempt to flush the Linux page cache. Cold means **zero reused prompt tokens**. Engine start and weight loading are outside the timed interval. Each worker sends a smoke request after READY, which counts in its eight-request series. The protocol is `GEN <cap> <comma-separated IDs>` with greedy decoding, no sampled seed. The two warm inputs append the fixture suffix to the exact preceding input and generated IDs.

```bash
common=(--runtime "$HIP" --tuning "$HIP/tuning/gfx1151-hipblaslt-100401.txt"
        --pack "$D/pack" --trunk "$D/trunk40.gguf"
        --ple "$D/engram/Qwen4-35B-A3B-engram-BF16.gguf_file"
        --expert-profile "$STATE/qwen4-q8-bf16/expert-profile.bin" --mtp "$D/mtp")
out=$(mktemp -d)
python3 -B "$study/replay.py" a-r2 --binary "$R2/bin/strata" "${common[@]}" --run "$out/a-r2"
python3 -B "$study/replay.py" a-mtp3 --binary "$Q4/bin/strata" "${common[@]}" --run "$out/a-mtp3"
python3 -B "$study/replay.py" a-mtp4 --binary "$Q4/bin/strata" "${common[@]}" --run "$out/a-mtp4"
```

The DFlash2 arm requires its own [pinned drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/e2d573467f835d61d460885e34eb2b0fdd52f187). For an offline conversion, copy the verified `config.json` and `model.safetensors` into `$LAB/dflash2/src-qwen4/` in a scratch directory. Keep the originals elsewhere. The converter removes its input copies after success. Their SHA-256 values are `62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f` and `50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d` respectively.

```bash
(
  cd "$Q4/terminal"
  PYTHONPATH="$PWD:$PWD/tools" python -B - "$LAB" "$Q4/bin/strata" <<'PY'
import sys
from strata_control import drafting_fetch as df

def offline(*args, **kwargs):
    raise RuntimeError("The two verified files are required for an offline conversion")

df.online = df.transfer.download = offline
print(df.ensure_qwen4(sys.argv[1], engine=sys.argv[2]))
PY
)
draft="$LAB/dflash2/qwen4-35b-a3b-dflash2.q4_0-selq4.pack"
echo "5998c27230a728413d0011a3f9522ea9f856b1ccd8d7f078c4a3335b62ff008b  $draft" | sha256sum -c -
python3 -B "$study/replay.py" a-df5 --dflash "$draft" --binary "$Q4/bin/strata" "${common[@]}" --run "$out/a-df5"
```

The complete order was `a-r2 a-mtp3 a-mtp4 a-df5`, `b-df5 b-mtp4 b-mtp3 b-r2`, `bigA-r2 bigA-mtp3 bigB-mtp3 bigB-r2` and `sql-r2 sql-mtp3 sql-mtp4 sql-df5`. Use the corresponding executable, drafter and a new output directory per label. The actual draft limits are in `mtp_max`. The engine’s `spec` field includes extra capacity. For example, an MTP 3 worker reports `spec=5`.

`replay.py` checks expert residency, generated counts and exact token IDs against the selected run. The first changed response fails the check. It saves stdout and stderr separately. You can recheck an existing worker transcript with `python3 -B "$study/replay.py" a-mtp3 --capture "$out/a-mtp3/stdout"`. Wall times cannot be recovered from stdout alone.

[requests.csv](requests.csv) records prompt length, reused prefix, timings, accepted and offered drafts, and the first ten characters of SHA-256 over Python’s list representation of the generated IDs. Full IDs are in [outputs.json](outputs.json). Cold prefill and decode rates divide total tokens by summed engine times. Wall time runs from submitting each request to its final DONE line. Guard comparisons and memory samples came from worker logs and host counters, outside the replay client. A repeat on a different SDK, power profile or thermal state may differ.

# Reproduce the January decode results

[Results](README.md) · [Experiment index](lab/) · [Calibration](projection/) · [Earlier questions and grading](../goldcrest-qwen4-2026-12-31/REPLAY.md)

## Check the records without a GPU

Use a checkout containing this study and the 31 December Goldcrest study. From this directory run the following commands.

```bash
sha256sum --strict --quiet -c SHA256SUMS
python3 -ISB verify.py
```

The verifier recomputes rates from every nanosecond interval. It checks ordered prompt IDs and hashes, output lengths, stopping reasons, the ordinary and MTP references, recorded quality grades, per-position score digests, cache hits, and the six incomplete-plan labels. The verifier can detect changes to the recorded answers and rerun the arithmetic. Checking the raw logits requires running the model.

The [release checks](RELEASE.md) also compare the archived worker and recorded evidence against the public download. The verifier compares the API and cache samples with the previous release.

## Reproduce the supported worker

Use [Goldcrest v2027.1.1](https://github.com/LeoStehlik/goldcrest/releases/tag/v2027.1.1) on one 40-CU Radeon 8060S. Follow the [install and model preparation instructions](https://github.com/LeoStehlik/goldcrest/blob/v2027.1.1/docs/QWEN4_SUSTAIN.md#install-on-linux-x86-64) and define `args` and `PACK` there. Set `INPUTS` to the directory containing the [six public .ids files](https://github.com/JohannesBertens/strix-benchmarks/tree/2b048ecd0f2e9a0936e390e605890e3b55034d17/data/speed). Stop all other model workers before timing. Use the extracted release as the working directory.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for run in forward-1 reverse-1 reverse-2 forward-2; do
  order=()
  if [[ "$run" == reverse-* ]]; then order=(--reverse); fi
  python tools/tiercel/bench_decode.py --inputs "$INPUTS" --package . \
    --output "$run.jsonl" "${order[@]}" -- "${args[@]}" --dflash2 "$PACK"
  python3 -ISB tools/tiercel/qwen4_sustain.py --compare "$run.jsonl"
done
python tools/tiercel/bench_decode.py --inputs "$INPUTS" --package . \
  --output mtp.jsonl -- "${args[@]}"
python3 -ISB tools/tiercel/qwen4_sustain.py --compare mtp.jsonl --mtp
```

The benchmark starts a new process for each timed pass and measures single-user stdio, one active sequence and greedy selection. No random seed is needed. It warms with 16 tokens, then issues an unmeasured one-token separator between requests. All six timed replies generate 512 tokens. Cache reuse must be zero. Every interval from the first output token to the last counts, including stalls. The peak reported graphics translation table allocation was 53.22 GiB. See [raw system samples](measurements/telemetry/) for the range and the per-process [configuration and host manifest](identity.json) for the exact inputs, tuning file, kernel, driver, runtime, power policy and draft settings.

The model uses a 262,144-token context and INT8 KV cache. The GPU holds 10,240 experts. Wide prefill uses 32,768-row chunks with 4,096-row replay points. The existing external DFlash2 pack has SHA-256 `5998c27230a728413d0011a3f9522ea9f856b1ccd8d7f078c4a3335b62ff008b`. The draft vocabulary and the projection are version-specific. The launcher creates the former and verifies the latter. The [calibration recipe](projection/) regenerates the projection without raw prompts.

## Verify the engine patch

Set `GOLDCREST` to a clone of Goldcrest with history through v2027.1.1. This procedure compares the patched base with the exact engine tree in the tag. It leaves the checkout unchanged.

```bash
study=$PWD
base=f9e946e510394565c47e8d0bbc15dbb6af940935
engine=b5726838c66b1706b148e7fdbe2348ec7f27c0c0
scratch=$(mktemp -d)
mkdir "$scratch/base" "$scratch/frozen"
git -C "$GOLDCREST" archive "$base" engine | tar -xf - -C "$scratch/base"
git -C "$GOLDCREST" archive "$engine" engine | tar -xf - -C "$scratch/frozen"
for patch in "$study"/lab/patches/*.patch; do
  (cd "$scratch/base" && git apply --check "$patch")
done
(cd "$scratch/base" && git apply "$study/decode-release.patch")
diff -qr "$scratch/base/engine" "$scratch/frozen/engine"
git -C "$GOLDCREST" diff --exit-code "$engine" v2027.1.1 -- engine
```

The ordinary engine and MTP modes keep their previous launch profile. The release activation switch is `GOLDCREST_Q4_SUSTAIN=1` inside the DFlash2 launch profile. Use the launcher to supply the associated table, vocabulary and graph settings together. Use [the pinned build](https://github.com/LeoStehlik/goldcrest/blob/v2027.1.1/docs/QWEN4_SUSTAIN.md#rebuild) for the supported worker.

## Replay the original laboratory checkpoint

Only use this section to inspect the earlier 103.569 tok/s result. The laboratory worker was compiled from [sm84.patch](lab/patches/sm84.patch). The application tests the working directory for a fixed reader configuration. The [runner](run_checkpoint.py) supplies that file and the launch environment from the original records inside an isolated temporary directory. Historical variants used other configurations. They are outside the release.

Set `ROCM_PATH` to the ROCm 7.14.1 SDK and use compatible liburing and OpenSSL development packages. `RUNTIME` points to the matching libraries and `PROJECTION` to the released or regenerated table. `PACK` and `args` are the same Bash variables defined in the release guide.

```bash
bash build_checkpoint.sh "$GOLDCREST" "$scratch/checkpoint"
lab=(--worker "$scratch/checkpoint/build/out/strata" --inputs "$INPUTS"
     "${args[@]}" --draft "$PACK" --projection "$PROJECTION")
python3 -ISB run_checkpoint.py "${lab[@]}" --check
python3 -ISB run_checkpoint.py "${lab[@]}" --output lab-forward.jsonl
python3 -ISB run_checkpoint.py "${lab[@]}" --reverse --output lab-reverse.jsonl
```

The driver requires the original binary digest. A different toolchain can produce a different binary. The lab used three OpenMP threads and one OpenBLAS thread. The four release passes used one of each. The laboratory and release timings are separate. The records do not isolate the effect of the host-thread setting.

## Compare answers and scores

The [December reference](../goldcrest-qwen4-2026-12-31/quality.jsonl) contains the ordinary decoder's digests and grades. Use the [questions](../goldcrest-qwen4-2026-12-31/questions.json) and [grading code](../goldcrest-qwen4-2026-12-31/grade.py). The direct cases cap generation at 512, and the high-effort cases at 4,096. A single worker handles the 112 cases with the conversation cache disabled.

For the score diagnostic, capture the launch command and environment with `start.py --check`. Limit the context to 8,192. In the new worker process only, set `STRATA_LOGITS_DUMP=scores.bin`, `STRATA_SPEC_TRACE=trace`, `STRATA_R9700_Q4_DRAFT_TRACE=1`, `STRATA_DRAFT_LOG=1` and `GOLDCREST_WINDOW_TRACE=1`. Generate up to 128 tokens on `prose_4k`, `code_4k`, `tools` and `effort_05` in that order. The last one stops at 92. Read the selected path indices from the trace. Compare only committed rows at their actual slot, hashing all 248,320 little-endian FP32 scores before any conversion. Large local score dumps and session files are excluded from this repository.

The [session records](measurements/sessions.jsonl) and the [conversation chapter](lab/03-history.md) distinguish a fresh request, an identical request with a cached prefix and uninterrupted decoding. The worker saved and restored each session under one binary. Cross-version session file compatibility was not tested.

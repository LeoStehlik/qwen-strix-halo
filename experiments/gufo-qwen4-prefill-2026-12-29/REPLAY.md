# Replay the Qwen4 prefill experiment

The measurements are from one Ryzen AI Max+ 395 with 128 GB of unified memory, Radeon 8060S (`gfx1151`), Ubuntu 26.04.1 LTS, kernel `7.0.0-56-generic`, amdgpu high performance level and CPU performance governor. We used the Skeptikal HIP build environment (ROCm 7.14.1, rocBLAS `5.5.0.cd957402`) and Gufo's own Linux bundle. Each engine had the machine to itself. Disk pages could be warm. The cold condition means zero **prompt tokens** reused. Both servers had already loaded the model.

## Audit without hardware

Run in this directory with Python 3.10 or later. These commands read the supplied data without downloading weights.

```bash
python3 -ISB verify.py
python3 -ISB timeline.py
```

`verify.py` checks the file manifest, recomputes rates from the individual observations, compares the recorded tokens, log probabilities, prefix counts and score hashes, and checks the GPU event arithmetic. To validate weight bytes or repeat an inference, use the inputs below. A recorded hash alone cannot recover or assess a vector.

## Sources and builds

Use a fresh scratch directory with enough disk space for weights, conversion, runtime and builds. Set `STUDY` to this directory before changing directory. No files here contain model weights.

```bash
export STUDY="$PWD"
export LAB="$(mktemp -d)"
cd "$LAB"
git clone --branch v2026.12.3 https://github.com/LeoStehlik/skeptikal-strata.git strata
python3 -ISB "$STUDY/trees.py" "$LAB/strata"
git -C strata apply "$STUDY/qwen4-prefill.patch"
```

The base tag resolves to `0381ccf80c71f96ff5b3f8522ec8cb76c35a623b`. Its engine subtree matches the release's engine revision `865b40578e2ef070308b92182b75a6d061690e28`. The measured baseline is the [published worker](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/v2026.12.3), SHA-256 `d5e10b15…`. A rebuild can have a different file hash. `trees.py` checks all four source trees using a temporary Git index and object directory. The working tree stays untouched until the explicit `git apply`.

Set `ROCM_PATH` to the ROCm SDK root and `URING` to a prefix providing liburing headers and its static Linux x86_64 library. The following commands show the HIP release configuration used in the lab. Keep the matching HIP, rocBLAS and hipBLASLt data files together.

```bash
export HIP_PATH="$ROCM_PATH"
export PATH="$ROCM_PATH/llvm/bin:$ROCM_PATH/bin:$PATH"
export LD_LIBRARY_PATH="$ROCM_PATH/lib:$ROCM_PATH/lib/rocm_sysdeps/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
cmake -S "$LAB/strata/engine" -B "$LAB/build/out" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_GEOMETRY=q4_lite -DSTRATA_HALO_Q4_BUILD=ON -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_ENABLE_HIP=ON -DSTRATA_FLASH_NEXT_HIP_LOOP=OFF \
  -DCMAKE_HIP_ARCHITECTURES=gfx1151 -DSTRATA_BUILD_TESTS=OFF -DSTRATA_BUILD_CONVERSATION_TESTS=OFF \
  -DSTRATA_AMD_COMMUNITY_TUNING=ON -DCMAKE_PREFIX_PATH="$ROCM_PATH" \
  -DSTRATA_URING_INCLUDE="$URING/include" -DSTRATA_URING_LIBRARY="$URING/lib/x86_64-linux-gnu/liburing.a" \
  -DCMAKE_HIP_COMPILER="$ROCM_PATH/lib/llvm/bin/clang++" -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROCM_PATH" \
  -DCMAKE_HIP_FLAGS="--rocm-path=$ROCM_PATH -ffile-prefix-map=$LAB/strata/=./ -ffile-prefix-map=$LAB/build/src/=./" \
  -DCMAKE_HIP_COMPILER_LAUNCHER="python3;-ISB;$LAB/strata/tools/tiercel/hip_cuid.py;$LAB"
cmake --build build/out -j 6 --target strata hip_halo_inject_parity hip_halo_down_parity \
  hip_select_long_parity hip_attn_v3_parity hip_halo_q8_parity hip_halo_gates_parity
cp build/out/strata "$LAB/qg1"
ctest --test-dir build/out --output-on-failure --timeout 120 \
  -R '^hip_(halo_(q8|gates|down|inject)_(parity|verify)|attn_v3_parity_[01]|select_long_parity(_n3)?)$'
STRATA_HALO_Q4=1 STRATA_HALO_Q4_GATES=2 build/out/hip_halo_gates_parity
build/out/hip_halo_q8_parity
git -C strata apply "$STUDY/side.patch"
cmake --build build/out -j 4 --target strata
cp build/out/strata "$LAB/qgs"
```

For the optional `resident.patch` and `input-pitch.patch` branches, independently start from the first patch and apply **one** branch. Do not stack those with `side.patch`. Each experiment has its own binary hash in [files.json](files.json) and launch flags in [runs.json](runs.json). The two older tuning binaries `v1-run` and `v16-run` and the early `trial8k` result are historical timing records only. Use `group16` versus `group8` for the controlled chunk comparison.

## Prepare the same inputs

Use the [Qwen4 package instructions](https://github.com/LeoStehlik/skeptikal-strata/blob/v2026.12.3/docs/SKEPTIKAL_TECHIE.md#qwen4-q8-with-bf16) with the pinned [Q8_0 and BF16 PLE source](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad). Prepare `trunk40.gguf`, `pack/` and `mtp/` in `D`. Use the Python environment with the tokenizer dependencies from the package. Prompt construction reads the pinned source history. Keep a full checkout.

```bash
export PLE="$D/engram/Qwen4-35B-A3B-engram-BF16.gguf_file"
python3 -B "$STUDY/prompts.py" "$LAB/strata" "$D/pack/tokenizer" "$LAB/inputs"
python3 -ISB "$STUDY/ranks.py" "$LAB/profile.bin"
python3 -ISB "$STUDY/emit.py" "$LAB/strata" "$LAB/inputs" overlapA > "$LAB/overlapA.gen"
```

The `.txt` and `.ids` files round-trip. The short question refers to a ticket number embedded in code. The longer replay suite uses the [existing 17 cold/return cases](https://github.com/LeoStehlik/skeptikal-strata/blob/v2026.12.3/docs/bench-results/2026-12-28-qwen4-order/pairs.jsonl). `emit.py` checks the SHA-256 of each input ID list before any worker starts.

## Native Strata

Set `RELEASE` to the published `bin/strata` file. Put the matching HIP runtime directory first on `LD_LIBRARY_PATH`. Use one process at a time. The release launcher strips inherited `STRATA_*` settings, so the script invokes the worker directly and reconstructs its environment. A comparison uses a new output directory. It records any difference in the first score hash, generated IDs, log probability fields or number of reused tokens and returns failure on a difference.

```bash
cd "$LAB"
export LD_LIBRARY_PATH="$HALO_RUNTIME:$LD_LIBRARY_PATH"
for run in originalA trialA trialB originalB overlapA overlapB; do
  case "$run" in
    original*) worker="$RELEASE" ;;
    trial*) worker="$LAB/qg1" ;;
    overlap*) worker="$LAB/qgs" ;;
  esac
  python3 -ISB "$STUDY/replay.py" "$LAB/strata" "$LAB/inputs" "$run" \
    "$worker" "$D" "$PLE" "$LAB/profile.bin" "$LAB/run-$run" || break
done
```

Append `--limit 8` to a replay command to stop after the first 32K read and its spacer. Use the `qg1` binary for `same00`, `same10`, `same01`, `same11` and `g1-verify`. Use `qgs` for `side00`, `side11`, `side01` and `side10`. All four side controls keep both kernel changes on.

## Gufo

Use the [Gufo 0.45.0 Linux x86_64 release](https://github.com/gufo-org/gufo/releases/tag/v0.45.0) in a separate environment with its own runtime. Gufo expects the embedding table in the second split shard. The stock Q8_0 second shard supplies **only the split header**. Download it from the same revision into `D/Q8_0/`. The following creates a separate comparison directory with a symlink to shard one and a new 40.96 GB file. Original shards remain intact.

```bash
python3 -ISB "$STUDY/assemble.py" "$D/Q8_0" "$PLE" "$LAB/matched"
name=Qwen4-35B-A3B-Q8_0
python3 -ISB "$STUDY/equiv.py" "$D/Q8_0/$name-00001-of-00002.gguf" "$D/trunk40.gguf" \
  "$PLE" "$LAB/matched/$name-00002-of-00002.gguf" --json "$LAB/lineage.json"
cmp "$LAB/lineage.json" "$STUDY/weights.json"
"$GUFO/bin/gufo" serve --host 127.0.0.1 --port 18361 llm \
  -m "$LAB/matched/$name-00001-of-00002.gguf" -c 262144 -j 1 \
  --cache-ram-bytes off --speculative mtp --served-model-name qwen4-35b-a3b
```

In a second terminal with the same `LAB` and `STUDY`, use `python3 -ISB "$STUDY/gufo_http.py" "$LAB/inputs" gufo1 "$LAB/gufo1.jsonl" --port 18361`. Restart Gufo before `gufo2`. The replay verifies the IDs through `/tokenize` and submits plain text through `/v1/completions`. It checks prompt length, zero cache hits and the expected text. Gufo's six-token separator and Strata's four-token separator are excluded from the timing comparison.

## Timeline evidence

For each profiling process, set `GPU_CLR_PROFILE_OUTPUT` to a new absolute JSON filename and `GPU_FORCE_QUEUE_PROFILING=1`. Run the separate `clr-gufo-serve`, `clr-trial`, `clr-resident` and `clr-side` sequences. The Strata runs additionally use `STRATA_PREFILL_TIMING=1` from their manifests. Set the CLR variables on the Gufo server. The runtime appends a PID to each file.

```bash
python3 -ISB "$STUDY/trace.py" "$LAB/windows.json" --gufo "$GUFO_TRACE" \
  --trial "$TRIAL_TRACE" --resident "$RESIDENT_TRACE" --side "$SIDE_TRACE"
```

The event windows exclude other requests, process IDs and paths. `timeline.py` recomputes the table from the published windows. `kernels.json` and `phases.json` are separate diagnostic runs using rocprofv3 and Strata phase timing. Keep all profiled runs out of the uninstrumented timing averages.

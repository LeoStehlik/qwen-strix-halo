# What did the faster worker change?

[Study](../) · [Prepare the worker](../REPLAY.md) · [Per-decision fingerprints](../measurements/scores/) · [Question results](../measurements/quality.jsonl)

We ask three questions independently. Did the answer pass the task? Did every emitted token agree with ordinary two-pass generation? Did the complete target score vector agree at each decision? A score can move without changing its winning token. Two different replies can pass the same test. A matching reply can also repeat the same error.

## Run a paired check

Use the paths from [the replay guide](../REPLAY.md). The reference worker uses the same quantised target, the same tiled adapter and the same two passes. It disables DFlash2, suffix drafts and prompt lookup. `--all-experts` requests all 24,576 experts explicitly. Use it on an otherwise free 128 GB machine with room for this profile. The fast worker uses its automatic budget. Check `engine.log` for the actual slot counts. Start each process separately.

```bash
cd "$STUDY/checks"
common=(--goldcrest "$GOLD" --model "$MODEL" --hip "$HIP" --inputs "$INPUTS")
for suite in qa short six passes stress sessions sampling cuts
do
    python3 -IB run.py "${common[@]}" --suite "$suite" --mode ordinary --all-experts \
        --worker "$REFERENCE" --output "$WORK/ref-$suite"
    python3 -IB run.py "${common[@]}" --suite "$suite" --mode fast \
        --worker "$FAST" --projection "$WORK/tables/f248320.bin" --output "$WORK/new-$suite"
    python3 -ISB compare.py "$WORK/new-$suite" --against "$WORK/ref-$suite"
done
```

Choose new output directories on every run. The score dumps can use several GiB each. Use Python 3.12 with NumPy for these checks. To repeat a session or sampling pair with diagnostics off, add `--no-dumps` to both generation commands. This matters because hashing an active state can materialise deferred updates. Use the same switch on both sides. A mismatch or a missing score makes the comparator fail.

For the old draft control, use `--mode stock`, the corresponding worker and no projection. Omit `--all-experts` to exercise the old automatic budget. Keep this arm separate from the equal-residency comparison. The first calculation of the automatic budget in the old worker missed one expert by 16,384 bytes. A file-tier lookup can give the same output token with a different score vector.

## What each suite covers

| Suite | Inputs and decision criteria |
| --- | --- |
| `qa` | 64 direct JSON tasks, eight JSON tasks with reasoning, and 20 integer questions in each of two thinking modes. Each question starts cold. |
| `six` | All six speed prompts at 512 output tokens each with full vocabulary scores. Check every committed score and confirm that the selected IDs equal the argmax. These runs are for comparison only. |
| `short` | Four 192-token requests, then prose and code at 512 tokens each. The two large inputs are the 4K pair in the six-prompt workload. |
| `passes` | Seven short inputs. Ask for two, one, one and two passes in the same worker. This tests that a one-pass request cannot use a graph captured for two passes. |
| `stress` | Ten more prefixes at 7, 8, 9, 16, 24 and 33 tokens. Repeat the same four pass counts. |
| `sessions` | 44 requests including extensions, forks, save, displacement and restore, short splits, four cancellations, retries and continuations. The prefix tests include both 4K inputs. |
| `sampling` | Eight settings, each run twice in opposite prompt orders. Fixed seeds with temperature, top-p, top-k, min-p and penalties. |
| `cuts` | Read the same 4,097-token ledger cold, after ten saved prefixes, then cold again. Leave 17, 16, 129, 8, 9, 7, 2, 15, 32 and 128 IDs for the last read. Assert the exact prefix reuse for each split. |
| `pictures` | Reuse the same text and image-token positions with alternating and repeated red and blue inputs. Verify the embedding hashes, the grade, the answer tokens and target score digests. |
| `forced` | Change the drafter's proposals with a diagnostic build. Compare all tested widths against single-row verification. |

[The question manifest](answers.json) binds the expected answers, caps and original prompt hashes to the [input IDs](prompts.json). It uses the same small panel as the [Qwen4 study](../../goldcrest-qwen4-2027-01-01/). The input vocabularies and merges agree. We use the exact saved IDs and decode the replies with the Flash-Next vocabulary. [The grader](quality.py) requires a stop. A length limit fails. Reasoning prompts require a closing thinking marker. Only the final answer is graded. JSON comparison rejects duplicate keys, type substitutions and extra text. Integers must fill the stripped answer. Scores on this panel do not establish overall model quality.

The ledger comes from the earlier [prompt-boundary investigation](../../qwen4-replay-2026-12-28/#the-16-row-boundary-on-two-different-models). The loader checks its original little-endian uint32 digest. The reference for each split is ordinary decoding at **that same split**. Equality between different prompt splits is a separate, stronger property. The check uses a 16,384-token context, 4,096 prefill chunk, two prompt checkpoints and a 1,024 MiB conversation cache.

## The same score can hide different answers

Run `python3 -ISB tasks.py` in this directory to read the [per-question results](../measurements/quality.jsonl). Use `--against qa06 --json` for a machine-readable comparison with the release worker. Each comparison reports new correct answers, lost correct answers, changed output hashes and the number of generated tokens. The offline checks verify the records and comparisons. To grade fresh model responses, run the GPU suite above. [quality.py](quality.py) decodes and marks those locally.

| Task | Correct with ordinary two-pass decoding | Correct with fast decoding | Other outcomes in both runs |
|---|---:|---:|---|
| Direct JSON | 29/64 | 29/64 | 34 wrong values and one format error |
| High-effort JSON | 6/8 | 6/8 | One wrong value and one answer at the length limit |
| Direct arithmetic | 13/20 | 13/20 | Seven incorrect results |
| High-effort arithmetic | 19/20 | 19/20 | One incorrect result |

The ordinary worker (`pureqa`) and the fast worker (`qa06`) both scored 67/112. Their 10,947 response tokens matched exactly. For example, `effort_06` hit the 4,096-token cap on both. On the local baseline build with its original draft settings (`dfqa`), a different answer to that task passed in 708 tokens, while `effort_03` changed from a pass to an incorrect value. The total stayed at 67, but only 97 of the 112 complete responses matched ordinary decoding. None of these scores alone establishes whether two inference paths generated the same text.

## What a full comparison checks

For each committed position the reader covers all 248,320 entries, or 993,280 bytes in FP32. We retain SHA-256 digests, the verification width, row number, prefix length and cache counts. The [fingerprints](../measurements/scores/) let a CPU check equality without storing multi-gigabyte arrays or publishing generated replies.

Some drift changes a winning token and some only changes lower scores. For example, the default ordinary worker with 24,575 expert slots and the same worker with 24,576 slots produced the same answers in the warm-session check. Two score vectors differed, each at a request with one expert miss. With all experts resident the fast worker matched the ordinary worker at all 1,921 shared decision positions. It emitted nine more in-flight tokens across the four stops. Every retry and continuation matched. The state comparisons cover the committed recurrent, embedding, attention and tail data after completed requests.

The width tests also distinguish the prompt reader from decoding. The 4,097-token prompt produced the same five output IDs at all 12 tested boundaries, but the fully resident ordinary worker produced 45 distinct full score vectors across those 60 decisions. Comparing workers requires the same prefix split.

## Read the evidence

Each run writes `requests.jsonl`, a worker log and, where requested, `ranges.jsonl`, `scores.bin` and `vectors.jsonl`. Keep the working directory private. The study publishes digests, counts and timings. It excludes generated text, raw activations, verifier dumps and model weights.

[The score reader](scores.py) checks the width, the 248,320 FP32 entries per row, finite values and the exact byte ranges. A later evaluation overwrites rejected speculative positions. Only the last row for each emitted decision counts. The first decision is at input length minus one. Fingerprints are SHA-256 over little-endian FP32 bytes. Prompt and output fingerprints use space-separated decimal IDs, with no trailing newline. This encoding differs from the original ledger fixture hash.

A STOP can arrive part-way through a speculative window. The worker may finish different numbers of in-flight tokens. Compare the entire common output prefix and every target vector on that prefix. Require the complete output and reuse count again for retry and continuation. For a state comparison use only active slots, the committed length and the live recurrent, PLE, tail, pooled and KV state. Unused capacity can contain rejected speculative rows.

## Force acceptance and rejection

The diagnostic worker is a separate build, never a service binary. Use [the archived variants](../lab/) to build the diagnostic specified in the study. With the projection, native draft head and two-pass adapter in place, run

```bash
python3 -IB run.py "${common[@]}" --mode fast --worker "$DIAGNOSTIC" --suite forced \
    --projection "$WORK/tables/f248320.bin" --output "$WORK/forced"
python3 -ISB compare.py "$WORK/forced" --forced
```

For each prompt, save a width-one answer locally. Supply previously verified tokens as proposed continuations for all widths one through eight on a short prompt and widths one, seven and eight on the 4K code prompt. Supply the constant proposal ID 42 for the rejection exercise. Only the diagnostic drafter can see the file. The target still computes all decisions. This is a numerical test. None of its timings count toward the speed result.

## Check the vision path

Use the Flash-Next GPU image reader and matching BF16 projector from the [Halo runtime](https://github.com/Niko1221/Strata/releases/download/v0.2.25/strata-engine-0.1.73-linux-x86_64-hip-halo.tar.gz). The [reader and projector hashes](../measurements/images.json) identify the exact pair. The helper also needs Pillow. The encoder writes 16 vectors of 2,560 dimensions for each 112 by 112 image. [pictures.py](pictures.py) checks the SVE1 layout and rejects identical red and blue embeddings.

```bash
(
cd "$WORK"
curl -fL --retry 3 -o halo.tar.gz \
  https://github.com/Niko1221/Strata/releases/download/v0.2.25/strata-engine-0.1.73-linux-x86_64-hip-halo.tar.gz
echo '0f23bf7e320f691dd4f4ddeaebee827f9d7fa456da57318da94502a2ebb18454  halo.tar.gz' | sha256sum -c -
mkdir halo
tar -xzf halo.tar.gz -C halo
)
READER="$WORK/halo/strata-vision-hip"
echo "57d508f4653ed2d93d1268d56702171620d636123e2c3307d1e94866f48c376e  $READER" | sha256sum -c -
file=mmproj-Qwen3.8-Flash-Next-BF16.gguf
hf download ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF "$file" \
  --revision ed59f92082b1e93c0e96d60a8b11aab089b52f09 --local-dir "$MODEL"
echo "b1a82259702816a5330d7bd7607cd9676b11780e79ff7348c21103ff3ce49bd0  $MODEL/$file" | sha256sum -c -
MMPROJ="$MODEL/$file"
SHARD1="$MODEL/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf"
LD_LIBRARY_PATH="$WORK/halo" python3 -IB pictures.py --reader "$READER" --mmproj "$MMPROJ" --shard "$SHARD1" \
    --gpu --output "$WORK/images"
python3 -IB run.py "${common[@]}" --suite pictures --pictures "$WORK/images" \
    --mode ordinary --all-experts --worker "$REFERENCE" --output "$WORK/ref-images"
python3 -IB run.py "${common[@]}" --suite pictures --pictures "$WORK/images" \
    --mode fast --worker "$FAST" --projection "$WORK/tables/f248320.bin" --output "$WORK/new-images"
python3 -ISB compare.py "$WORK/new-images" --against "$WORK/ref-images"
```

A matching result checks this specific path and these two images. It says little about recognition accuracy on difficult pictures. Compare the grades as well as equality.

## Read the release timings

The [release records](../measurements/release/) contain a plan and one row per prompt for each worker and order. The [latency tool](latency.py) groups those rows and reports the time saved both during generation and across the whole request.

```bash
python3 -ISB latency.py
python3 -ISB latency.py --json
```

An output of 512 tokens has 511 intervals after its first token. The throughput calculation divides the total interval count by the sum of their durations. We retain pauses, bursty arrivals and the last interval. Fast verification can emit several tokens close together. The p95 and p99 columns give the gap at the nearest rank, in milliseconds. A slowest gap says how long a particular request waited. A percentile says how common that kind of wait was.

The clock starts before the client sends the request to the worker. `first_s` includes the time spent reading the input and reaching the first output. `decode_s` runs from the first output to the last output. `final_s` covers the remaining wait for `DONE`. These quantities sum to `wall_s` apart from rounding. The runner omits process startup, warm-up, separators, model loading and network latency. Engine-reported prefill occupies part of the wait for the first output. Adding it to `first_s` would count it twice.

Use [`bench.py`](bench.py) for your own paired runs. The [guide](../REPLAY.md#verify-the-inputs-and-run) includes the command. Use [`series.py`](series.py) for the development runs with target traces.

```bash
python3 -ISB series.py published fitted
```

This example compares the original R2.2 worker with the earlier fitted candidate. Their answers can differ. `series.py` splits the speed ratio into a change in the number of rounds and a change in elapsed time per round. Each round includes proposal and verification work, plus its share of other time between output tokens. Multiplying the two ratios gives the observed speed ratio.

## Try the service on loopback

The [startup record](../measurements/launch.json) separates requests sent to `start.py --stdio` from the HTTP tests. The older Flash-Next package and the new default launch used the same arguments and environment after normalising the installation and state paths. All four 192-token replies agreed between those launches. On the chat and reasoning inputs they differed from the worker running ordinary T2. With `--fast-decode` all four replies matched the aligned control.

To exercise a local HTTP server, start the [Flash-Next release](https://github.com/LeoStehlik/goldcrest/blob/v2027.1.2/docs/FLASH_NEXT_DECODE.md#check-the-two-modes) with the model files installed. In a separate shell, set `ARCHIVE` to the extracted folder containing `start.py` and use the same local `STRATA_API_KEY` and Python environment. Run this from the study directory.

```bash
python3 -IB checks/service.py --archive "$ARCHIVE" --port 8083
```

The client checks the advertised model ID, asks for the sum of 20 and 22, repeats it with streaming, and asks for the product of seven and nine. It verifies the answers, the final stream marker and the usage report. It connects only to `127.0.0.1`. The output shows digests, counts and whether each reply was correct.

For images, start the same server with the optional projector enabled and add `--images` to the client command. It runs the packaged four-image check, then sends four more requests in the same order. The launcher record covers the checks performed on the release staging directory. In the default-mode image test, the second set of four contributes rows to `launch.json`. The client varies the pixels and keeps the words fixed. Each HTTP request includes 46 prompt tokens in this setup. These requests exercise image handling, service state and the chat template. The earlier raw image test uses a different 87-token input with a longer answer and checks the full score vectors.

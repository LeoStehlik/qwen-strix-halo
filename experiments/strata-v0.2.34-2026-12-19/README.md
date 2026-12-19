# Qwen4 and Flash-Next on Strix Halo with Strata v0.2.34

[Download the two Linux builds](https://github.com/LeoStehlik/Strata/releases/tag/skeptikal-techie-v0.2.34-gfx1151) · [Install and run](https://github.com/LeoStehlik/Strata/blob/skeptikal-techie-v0.2.34-gfx1151/docs/SKEPTIKAL_TECHIE.md) · [Check the numbers](#verify-the-results) · [All models](../../README.md)

**19 December 2026.** I want to be able to leave a long conversation, get a few quick jobs done and pick up where I left off. I don't want to sit there for another 23 seconds while the model reads the same conversation again.

I tested that on Tiercel. Qwen4 answered in **0.66 s instead of 23.70 s** after five smaller jobs. I swapped the order of the tests and got **0.71 s instead of 23.53 s**. The first job was expensive to reconstruct. The four parking slots filled up before the machine ran out of memory. Which conversation Strata chose to throw away made all the difference.

Then I asked my Discord agent to audit the claims I could make about this release. He spotted several exaggerations, argued with a second reviewer and eventually caught a mistake in his own investigation. His last call reused **133,202 of 133,465 input tokens**. Reading 263 fresh tokens took 400 ms. He still spent another 64.88 seconds generating the answer.

Those are two different measurements. The first comes from a repeatable HTTP experiment. The second comes from a real conversation through OpenClaw.

## What shipped

I rebased the [v0.2.33 R2 fork](https://github.com/LeoStehlik/Strata/tree/65b9b82599332047ce27453d7d77b0609d37c7f4) onto [upstream v0.2.34](https://github.com/Niko1221/Strata/tree/eb6613fa60b2cf8ce565bd240950988ff67baf22). Both Linux binaries report engine 0.1.84. Each has a different model geometry. Use one at a time on this machine.

| Build | Profile tested on Tiercel | Role |
| --- | --- | --- |
| [Qwen4-35B-A3B](../../by-model/qwen4-35b-a3b/) | Unsloth Q8_0 backbone, BF16 per-layer embeddings, native Q8 MTP depth 3 at 0.5, 4,096-token prefill chunks, exact HIP injection, wave32 router | Boot default. One pass. |
| [Qwen3.8 Flash-Next](../../by-model/qwen3.8-flash-next/) | UD-Q4_K_XL, Alexey Fateev's HIP adapter repeating layers 16–31, DFlash2 up to eight tokens, 16,384-token prefill chunks | On demand for coding. Two passes. |

The host is a Ryzen AI Max+ 395 with 128 GB unified RAM and Radeon 8060S (gfx1151), Ubuntu 26.04.1 x86-64, Linux 7.0.0-48-generic. Both services used HIP, one active slot, INT8 KV and a 262,144-token context. The CPU governor read `performance` during publication. We did not record power in watts. [Model sources, hashes, drafter and runtime](https://github.com/LeoStehlik/Strata/blob/skeptikal-techie-v0.2.34-gfx1151/docs/SKEPTIKAL_TECHIE.md#runtime).

| Change | Decision |
| --- | --- |
| [#10192](https://github.com/Niko1221/Strata/pull/10192) via [#10198](https://github.com/Niko1221/Strata/pull/10198) | Enable GDSF on Qwen4. The policy accounts for the cost of rebuilding parked conversations and the limiting resource. We counted the nested change once. |
| [#10061](https://github.com/Niko1221/Strata/pull/10061) | Enable short prefix checkpoints on Qwen4. They can rescue a shared prefix when a previous assistant message changes. |
| [#10108](https://github.com/Niko1221/Strata/pull/10108) | Omit unused index storage for the dense MTP draft layer. The tested allocation fell from 1,188 to 1,156 MiB. |
| [#10246](https://github.com/Niko1221/Strata/pull/10246) | Offer `--hybridspec` on Flash-Next. Keep the existing controller as the default. |

We excluded [#10195](https://github.com/Niko1221/Strata/pull/10195). The deployment keeps the existing tool-argument and early-stop handling. All five included PR revisions and the excluded revision are recorded under `source` in [measurements.json](measurements.json).

## Which conversation survives?

The first synthetic manifest took 37,463 input tokens. Five other manifests added 2,483 tokens each in independent requests. On return the original prompt had grown to 37,532 tokens. We asked for the original reference, then changed that reference near the beginning and checked again.

There were four parking slots, 8,192 MiB for parked sessions, six checkpoints, a 1,024-token admission threshold, a 16,384 MiB free-memory floor and no SSD spill. The table follows execution order. Each row used a fresh worker. The timer covered the complete HTTP response, including the 34 generated tokens. Temperature was zero, seed 41, maximum output 512, reasoning effort high.

| Run | GDSF | Short prefix | Read on return | Reused | Complete return |
| --- | --- | --- | ---: | ---: | ---: |
| `standard` | Off | Off | 37,532 | 0 | 23.695 s |
| `gdsf` | On | Off | 23 | 37,509 | 0.662 s |
| `joint`, shipping defaults | On | On | 23 | 37,509 | 0.712 s |
| `selected` | On | Off | 23 | 37,509 | 0.711 s |
| `standard2` | Off | Off | 37,532 | 0 | 23.533 s |

All eight input hashes and all eight model message hashes matched across the five sequences. After the early edit, each run reused at most 32 tokens and returned the changed reference. The highest logged parked byte count in any sequence was 2,138,871,824 bytes, well under 8 GiB. Even the short jobs were large enough to park.

**About 33× applies to one complete return in this workload.** Two comparisons, one machine. GDSF alone was sufficient here. The short-only setting has no row for this particular workload. Four 150K conversations could hit the byte ceiling and behave differently. Four parking slots do not mean four simultaneous generations.

## Where does the next prompt diverge?

We offered a synthetic `read` tool, checked its name and path, and executed none of the proposed calls. Each condition made 18 requests across three registries. We counted 15 warm opportunities after the initial requests. A hit reused at least 1,024 tokens. Medians include the whole response.

| Changed message | Both runs used | Short off | Short on |
| --- | --- | ---: | ---: |
| Last user message | GDSF off | 15/15 · 0.748 s | 15/15 · 0.746 s |
| Previous assistant message | GDSF on | 0/15 · 1.815 s | 15/15 · 0.704 s |

All 72 calls selected the right path. One completion changed length. The existing final-turn checkpoint already covered the first row.

**A useful mistake from the review.** Our agent initially searched for an explicit `STRATA_CONV_CACHE_GDSF=0`. That missed the `prefix` worker because the variable was absent. The [flag reader](https://github.com/LeoStehlik/Strata/blob/5f626d20f0fac1a3ce5326ea04a0fd69d040291d/engine/include/strata/core/conversation_cache.hpp#L45-L52) enable GDSF only for the exact value `1`. The [worker records](switches.json) keep absent variables as `null` and count GDSF activation lines. Short-only was tested on the last-user workload. Its effect on the eviction sequence is still an open question.

## Live OpenClaw conversation

Five user turns in one Discord conversation. We matched the OpenClaw usage records to the Qwen4 worker counters. The [26 individual calls](openclaw.json) contain counts and timings only. The table excludes unrelated work in between. Wall time runs from the user event to the final assistant event, so it includes tool execution, queueing and orchestration. Read and generation times are sums from the engine.

| Task | Model calls | Tool calls | Wall time | Input reuse | Read | Generated tokens | Decode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Investigate the claims | 15 | 24 | 6m58s | 92.13% | 37.631 s | 24,703 | 75.34 tok/s |
| Challenge the eviction policy | 4 | 4 | 4m09s | 98.71% | 3.880 s | 14,173 | 70.19 tok/s |
| Decide whether to publish | 1 | 0 | 2m20s | 98.93% | 0.989 s | 8,678 | 65.71 tok/s |
| Check the initial objection | 2 | 1 | 3m14s | 98.64% | 2.519 s | 12,610 | 69.83 tok/s |
| Check the absent flag | 4 | 4 | 4m22s | 99.35% | 3.347 s | 17,609 | 71.33 tok/s |

The last four calls reused 502,414 of 505,703 cumulative input tokens. They generated 17,609 tokens in 246.862 s. Most of the time went into generation. The 505,703 includes repeated prefixes across requests, so it would be wrong to call it a single half-million-token context. The published counts include internal generation and tool calls as well as visible text.

There was no matched old-build replay of this conversation. These counters show reuse on the running service. They cannot isolate the contribution of either cache setting. The conversation remains private.

## What stayed the same

Before the rebase we ran the v0.2.32 R2 lane-cell switch on, off, off and on. Both matched pairs agreed across 4,608 generated token IDs. Mean decode changed by less than 0.4% at each depth. We left the v0.2.34 default in place.

Next we compared the rebased v0.2.34 base to the five integrated changes. We disabled both optional cache policies for this test. Each worker saw the same three synthetic depot manifests with zero reuse. It generated 768 greedy tokens per case. Rates are prefill / generation in tokens per second. The one trial at each depth measures throughput. We did not grade the generated code from these capped runs.

| Input | Rebased base | Five changes | Final elapsed |
| ---: | ---: | ---: | ---: |
| 16,384 | 1,593.00 / 65.27 | 1,597.72 / 66.89 | 21.74 s |
| 65,536 | 1,614.31 / 65.30 | 1,626.85 / 65.41 | 52.04 s |
| 143,360 | 1,535.32 / 59.14 | 1,525.41 / 59.08 | 107.01 s |

Total elapsed time was 180.80 s and 180.79 s. All 2,304 token positions matched the earlier reference. Both v0.2.34 runs kept all 10,240 expert slots resident.

## A correctness check that still fails

We asked for the two missing assignments in four versions of a half-open binary search. We parsed the proposed assignments and compared syntax trees. We never executed model output. [Inputs](synthetic-requests.json) · [Returned assignments](assignments.json)

| Build | Correct | Reuse after the first case |
| --- | ---: | ---: |
| v0.2.32 R2 | 2/4 | 0 |
| v0.2.34, short checkpoints off | 2/4 | 0 |
| v0.2.34, short checkpoints on | 3/4 | 2,159 tokens per call |

On the remaining failure, the comparison was `values[mid] >= x`. The correct updates are `hi = mid` on the true branch and `lo = mid + 1` on the false branch. The model still supplied `lo = mid` and `hi = mid`. One of the four answers improved. Splitting prefill can change rounding, but this test cannot establish what caused the different answer. A general improvement in coding accuracy would need a much larger study.

## Flash-Next window comparison

Each run started a fresh worker with the two-pass adapter. The three timed prompts asked for a SQLite repository, a film-scanner maintenance plan and a JSON array. Temperature was zero, seed 41, reasoning effort high. Every run reached the 512-token cap on all three prompts before returning visible text. The measured times cover those three calls together. We compared full message hashes including the generated reasoning.

| Order | Controller | Elapsed | Generation |
| ---: | --- | ---: | ---: |
| 1 | Standard | 51.236 s | 31.89 tok/s |
| 2 | HybridSpec | 49.379 s | 33.16 tok/s |
| 3 | HybridSpec | 50.886 s | 32.13 tok/s |
| 4 | Standard | 54.012 s | 30.19 tok/s |

HybridSpec finished in 100.27 s across both runs versus 105.25 s for the standard controller. The standard repeat had two driver pauses of up to 1.908 s and 0.979 s during requests. The two HybridSpec launches also logged pauses before timing. Three of three full message hashes matched between standard runs, versus one of three with HybridSpec. I want a cleaner comparison before changing the default.

Both controllers completed a separate multiplication question and an ordered SQLite upsert question correctly. Both handled a streamed tool follow-up. Those checks allowed enough tokens for visible answers. This experiment provides no coding benchmark score.

## Deployment and limits

Both authenticated services ran in turn. Anonymous requests were rejected. Qwen4 is enabled at boot and Flash-Next is available on demand. On Qwen4 a 19,144-token cold manifest took 12.008 s. The next three replies took 0.246 s, 0.243 s and 0.272 s, reading 21, 22 and 24 new tokens. A separate streamed tool return reused 5,821 of 5,863 tokens. Flash-Next reused 309 of 356 in its installed-service tool check.

Qwen4 uses RAM only for conversations. We leave history restoration to OpenClaw. The [R2 restart tests](../qwen4-conversation-cache-2026-12-18/) used the optional SSD mode. Their timing belongs to that earlier setup.

One early Flash-Next launch tripped our lab memory guard. A later lab load took system swap to 1,990 MiB, falling to 536 MiB after exit. The final deployed Qwen4 and music workers showed zero swap at the last installation check, with 62,098 MiB available and 532 MiB of system swap in use. These snapshots say little about long-term memory pressure. We started each service on the hardware and rehearsed rollback offline. We did not reboot the host.

The [Linux runs](check-summary.json) recorded **15,705 passed, zero failed, 297 skipped**. CUDA, Metal and the optional DFlash2 check requiring separate Windows reference files were unavailable. Four focused Qwen4 GPU tests passed, including 403,584 bit-identical FP32 injection results in 114 trials. Flash-Next passed 24 targeted checks and two adapter comparisons. These software tests are separate from the model answers above.

## Verify the results

Use a checkout of this research repo. The offline checks require Python 3 and the files here. For the archive check, download both tarballs and `SHA256SUMS` from [the release](https://github.com/LeoStehlik/Strata/releases/tag/skeptikal-techie-v0.2.34-gfx1151) to a separate directory. The reader checks the outer digests, every file in both manifests, executable identities, source pins, default flags and GPU module hashes. It reads the archives without executing their contents.

```bash
study=experiments/strata-v0.2.34-2026-12-19
python3 -B "$study/verify.py"
python3 -B "$study/verify.py" --archives /path/to/downloads
```

- [Build identification](package.json) · [Installation](install.json) · [Per-run switches](switches.json) · [All measured lab cases](measurements.json) · [Computed checks](verification.json) · [Live counters](openclaw.json)
- [Tag](https://github.com/LeoStehlik/Strata/tree/5f626d20f0fac1a3ce5326ea04a0fd69d040291d) · [Packaged and tested commit](https://github.com/LeoStehlik/Strata/tree/965cdee75d99c42a15741f7b9443c39a2497f74e) · [Engine](https://github.com/LeoStehlik/Strata/commit/d89b7618621b832d855e49e545b89e7d32b5d4be) · [Control](https://github.com/LeoStehlik/Strata/commit/2b341eb72f3734b8199207f785186db840eeef9c). Only the root README and AGENTS guide changed between packaging and tagging.

### Published downloads

GitHub published [the annotated tag and release](https://github.com/LeoStehlik/Strata/releases/tag/skeptikal-techie-v0.2.34-gfx1151) on 19 December 2026 at 02:43:43 UTC. The [GitHub record](public-release.json) includes the release ID, commit, asset IDs, sizes, direct URLs and SHA-256 digests.

| Archive | Bytes | Files covered by the internal manifest | SHA-256 |
| --- | ---: | ---: | --- |
| Flash-Next T2 | 30,237,466 | 1,208 | `3d4135498140ff2bf44cbffb3f2103585f5939a33b4bc22c7e13bca039ca1ce6` |
| Qwen4 Q8_0 + BF16 | 30,786,037 | 1,211 | `a705cac4297360de705dffcd9a781d40f6cb35353ddea17bec0b9134c081139e` |

A second machine packaged both tested executables from the tagged source tree and reproduced both tarballs byte for byte. It fetched the drafts and then the public downloads independently. All three public files, including `SHA256SUMS`, matched the originals. The verifier checked the two binary hashes, launch defaults and 2,419 inner files. On Tiercel the compiled injection module from the identical Qwen4 archive passed 114 trials with 403,584 bit-identical FP32 values and 1,368 CPU samples. This verifies the specific kernel on gfx1151. It cannot certify every generated answer.

### Repeat the tests

To regenerate the synthetic cold inputs, use Python with the package dependencies installed. Set `archive` to the extracted Qwen4 directory and `pack` to the model pack. This step checks the three input hashes before writing any token arrays.

```bash
PYTHONPATH="$archive/terminal/tools" python3 "$study/cold_inputs.py" "$pack/tokenizer" --out cold.json
```

The [replay guide](https://github.com/LeoStehlik/Strata/blob/skeptikal-techie-v0.2.34-gfx1151/docs/SKEPTIKAL_TECHIE.md#reproduce-the-cache-tests) covers the eviction and short-turn experiments. Start a fresh worker for each setting. Pass switches to `start.py` because it clears inherited tuning variables. Check the effective settings with `--check`. Keep profiles private because they contain an API key.

For the additional model checks, [synthetic-requests.json](synthetic-requests.json) contains the original JSON requests in execution order. Use the `binary-on` list for both Qwen4 settings and `flash2` for both Flash-Next controllers. Send each item to the matching worker's authenticated `/v1/chat/completions` endpoint. The first three Flash-Next items time capped generation. The last two expect `3071` and `56`. Exact timing and wording can vary.

**The missing comparison.** On a fresh worker, run the same `--burst` with `--no-gdsf --short-prefix`. Compare both fresh tokens and answer hashes against the existing three combinations. A separate, longer test would rotate four 150K conversations through one serving slot, measuring retention under byte pressure. Neither result is implied by the four-slot setting.

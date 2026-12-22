# Qwen R2 on Strix Halo

22 December 2026 · [Linux downloads](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/skeptikal-techie-v0.2.34-gfx1151-r2) · [Setup and rollback](https://github.com/LeoStehlik/skeptikal-strata/blob/skeptikal-techie-v0.2.34-gfx1151-r2/docs/SKEPTIKAL_TECHIE.md#what-changed-in-qwen-r2) · [Hardware procedure](https://github.com/LeoStehlik/skeptikal-strata/blob/skeptikal-techie-v0.2.34-gfx1151-r2/docs/QWEN_R2.md) · [Verify the results](#verify-the-results)

**Qwen4 saved 7.90 seconds across 15 requests. Flash-Next put 46 of 48 value heads back in the right slots.** Those are separate findings. The speed measurement belongs to Qwen4. The small Flash-Next accuracy check ended in a tie.

## Qwen4 through the packaged launcher

I wanted to know how much of a **38.7% reduction in projection time** someone would notice after downloading the build. So I ran the same Qwen4 executable four times through `start.py --stdio`, in A, B, B, A order. Each process got 12 cold prompts containing 304,135 tokens of source code in total. I inserted a short follow-up immediately after each of the three longest reads. Every cold read started with zero reused tokens.

A used the previous paths via `--no-attn-v3 --no-select-long --hc-down library`. B used the R2 defaults. Both kept exact four-column injection. The numbers below include first-use checks and exclude process startup, model loading and pauses between requests.

| Measurement | A | B | Time saved |
| --- | ---: | ---: | ---: |
| 4,096 tokens, median cold prefill, 12 per setting | 2.722 s | 2.622 s | 3.7% |
| 8,192 tokens, median cold prefill, 4 per setting | 5.113 s | 4.929 s | 3.6% |
| 65,536 tokens, median cold prefill, 4 per setting | 41.294 s | 39.604 s | 4.1% |
| 131,072 tokens, median cold prefill, 2 per setting | 85.696 s | 82.446 s | 3.8% |
| All 12 cold reads, mean prefill per run | 196.282 s | 188.409 s | 4.0% |
| All 15 requests, mean elapsed per run | 200.716 s | 192.814 s | **3.9%** |

Elapsed time sums each GEN request through DONE, including generation. All four runs returned the expected answers, matching all 240 generated token IDs per run. These numbered tickets and short sequences test repeatability. They tell us little about long-form coding or Discord latency.

| Process | Cold prefill total | All requests | Peak GPU | Swap growth |
| --- | ---: | ---: | ---: | ---: |
| A1 | 195.909 s | 200.347 s | 85 °C | 6 MiB |
| B1 | 188.357 s | 192.757 s | 84 °C | 0 MiB |
| B2 | 188.462 s | 192.871 s | 84 °C | 0 MiB |
| A2 | 196.655 s | 201.085 s | 84 °C | 3 MiB |

**Three long reads account for 6.60 of the 7.90 seconds saved.** That is 83.6% of the difference. Someone mostly revisiting cached conversations should expect a much smaller gain from this change.

| Request group, mean elapsed per run | A | B | Difference |
| --- | ---: | ---: | ---: |
| Two 65,536-token reads and one 131,072-token read | 168.568 s | 161.965 s | 6.603 s |
| The other nine cold reads | 28.539 s | 27.271 s | 1.267 s |
| Three cached follow-ups together | 3.610 s | 3.578 s | 0.032 s |

Differences use unrounded timings. Each follow-up added 47 uncached tokens. Two runs per arm give little evidence about a 32-millisecond difference.

[Launcher records](measurements/launcher.json) include the initial 1,031-token reads, the three follow-ups and per-request timing. The [direct worker run](measurements/cold.json) with a lab page-cache hint saved 5.5%. The packaged launcher strips that hint. We kept the runs separate.

### Where the larger saving comes from

At 4,096 rows the existing exact injection and the library down projection took 4.4627 ms per pair. Keeping that injection and using the new 256-column kernel took 2.7365 ms. An [independent repeat](measurements/checks.json) saved 38.5%. The pair runs twice per layer. Attention, the experts and the rest of each request still cost time.

- Fixed inputs and 80 real weight pairs produced **191,547,200** identical FP32 outputs at 1,024, 4,089 and 4,096 rows. A separate comparison checked **272,343,040** down-projection values on real activations.
- R2 backports the final [HIP safeguards from #10533](https://github.com/Niko1221/Strata/pull/10533). The first eligible use of each shape checks against the library. A numerical mismatch disables that path and recomputes before the model consumes the result.
- In separate test binaries we flipped one bit in each projection. Both checks caught it and the matching fallback returned all 144 original IDs over eight requests. Neither fault injection is present in the downloads.

## Flash-Next head order

The adapter lists the three values belonging to each of 16 keys together. The model stores them in three sets of 16. Head 1 goes to slot 16, head 2 to slot 32 and head 3 to slot 1. Only 0 and 47 stay put. R2 remaps the affected rows and columns once on upload. The original weights and adapter files stay unchanged.

An independent GPU check covered **17,918,976 floats in 210 factor pairs** per layout. The expected 90 pairs changed. The other 120 stayed identical. In a layer 16 calculation with the base quantisation held fixed, the median relative L2 distance fell from 3.291% to about 10⁻¹⁵. A higher-precision comparison still had a 1.37% residual.

The two layouts scored **9/12 each** on [short questions](measurements/checks.json), with the same 52 generated IDs. Both missed the same questions on cache eviction, SQL ordering and Sunday dates. We closed the thinking block and allowed 20 tokens per answer. Earlier coding results still describe the earlier loader. A blind coding comparison with the corrected adapter remains open.

**Use a fresh state directory.** The default tiled order rejects legacy sessions. We confirmed the old session still opened under `--loop-vhead-order asis` and that a corrected session restored in a second process. Keep the previous executable and state together if you need to roll back. The legacy switch controls layout. Longer transcripts can still differ across builds.

## Long contexts on both profiles

| Operation, four queries | Previous path | R2 path | Time saved |
| --- | ---: | ---: | ---: |
| Qwen4 selection, 131,072 cells, auto | 55.194 µs | 31.590 µs | 42.8% |
| Flash-Next selection, 131,072 cells, 16 workgroups | 54.370 µs | 32.828 µs | 39.6% |
| Qwen4 Wave32 INT8 attention, width 2,051 | 124.537 µs | 94.504 µs | 24.1% |
| Flash-Next Wave32 INT8 attention, width 2,051 | 109.902 µs | 106.037 µs | 3.5% |

These medians time individual GPU operations. Qwen4 enables long selection at 65,536 cells with automatic sizing. At eight queries and that length, automatic sizing took 46.838 µs against 39.639 µs. Its actual trace used one, three or five queries. Flash-Next enables long selection at 131,072 with 16 workgroups. Eight queries accounted for 144 of 192 top-k output launches in its 131K trace. See the [complete grid](measurements/gpu.json) and [width sweep](measurements/windows.json).

We [restored saved prefixes](measurements/replay.json) at 4,096, 65,536, 131,072 and 260,096 tokens with neither decode switch, each one alone and both together. The answers matched within each model. Qwen4 also answered an edited question at each length. Flash-Next used reduced expert residency with direct storage reads. Its first two baseline returns completed before the lab memory guard interrupted the run. The other two completed in a second process with the same binary and flags. These tests establish what got restored. They cannot establish dedicated Flash-Next throughput.

## Build and environment

Tiercel runs a Ryzen AI Max+ 395 with Radeon 8060S, 40 compute units, 128 GB unified memory and Linux HIP. At publication the host reported Ubuntu 26.04.1 LTS, Linux 7.0.0-48-generic, amdgpu and the performance governor. The build used ROCm 7.14.1. We ran one test worker at a time with Glimmer and ACE Music still resident. No user sessions or private prompts are in the data.

| Profile | Model files and draft settings | Worker SHA-256 prefix |
| --- | --- | --- |
| [Qwen4-35B-A3B](release/qwen4-q8-bf16.json) | Q8_0 backbone, BF16 PLE, one pass, native MTP depth 3 | `d71f9a5952a5` |
| [Qwen3.8 Flash-Next](release/flash-next-t2.json) | UD-Q4_K_XL, Alexey Fateev’s T2 adapter, DFlash2 up to eight tokens | `bd978cd973f1` |

Both use one slot, INT8 KV and a 262,144-token context. [Model filenames, byte counts and hashes](model-files.json) were collected from the local files after the runs. The [release record](public-release.json) pins the public source, asset digests and sizes. The [build checks](release-gates.json) include skipped platform checks. Both engine binaries report 0.1.84, so use the hashes to identify the builds.

The downloads require glibc 2.43, libstdc++ with `GLIBCXX_3.4.32` and OpenSSL 3. We checked the [runtime archive and its shared libraries](runtime-libraries.json) separately. All 21 libraries selected from that archive matched the corresponding files in both test installations. With an empty inherited environment and that library directory, the two packaged executables reported `q4_lite` and `flash_next`. The [install guide](https://github.com/LeoStehlik/skeptikal-strata/blob/skeptikal-techie-v0.2.34-gfx1151-r2/docs/SKEPTIKAL_TECHIE.md#runtime) uses the upstream archive for its libraries only.

The serving suite reported one thread warning from its blocked-console control. We ran that class separately on the 19 December public build and R2. Both used the same test file, passed all three cases and logged the same `BrokenPipeError` when cleanup closed the reader while a test thread was writing. The terminal suite also reported two Python syntax warnings in a fixture and three pseudo-terminal deprecation warnings. Both test files predate R2. The [test record](release-gates.json) includes the revisions and test-file hashes.

The [R2 tag](https://github.com/LeoStehlik/skeptikal-strata/tree/skeptikal-techie-v0.2.34-gfx1151-r2) retains the v0.2.34 base and selects changes from v0.2.37. The public rebuild pins engine `027fa4393` and Control `0eff505cf`. Both rebuilt workers were byte-identical to the timed workers. Only the package README, source pins in BUILD.json and internal checksum list changed. In [gpu.json](measurements/gpu.json), `archive` identifies the public download and `benchmark_archive` identifies the earlier local package.

## Verify the results

From the repository root, with Python 3.10 or later, the first command verifies the evidence offline. The second additionally checks both downloaded tarballs. Supply the directory containing the unopened archives.

```bash
python3 -B experiments/strata-v0.2.34-r2-2026-12-22/verify.py
python3 -B experiments/strata-v0.2.34-r2-2026-12-22/verify.py --archives /path/to/downloads
```

The [evidence verifier](qwen_r2_report.py) is the copy from [the release](https://github.com/LeoStehlik/skeptikal-strata/blob/skeptikal-techie-v0.2.34-gfx1151-r2/tools/tiercel/qwen_r2_report.py), under the [Strata MIT licence](STRATA-LICENSE). The local [wrapper](verify.py) selects this directory’s data, verifies the file inventory and matches the public assets against the recipes. No GPU or model files are required for these checks.

To repeat the experiment on hardware, use the [pinned input generator](https://github.com/LeoStehlik/skeptikal-strata/blob/skeptikal-techie-v0.2.34-gfx1151-r2/tools/tiercel/qwen_r2_inputs.py) with the matching tokenizer and follow the [replay procedure](https://github.com/LeoStehlik/skeptikal-strata/blob/skeptikal-techie-v0.2.34-gfx1151-r2/docs/QWEN_R2.md#repeat-the-source-prompt-or-the-two-pass-probes). It verifies each tokenized input before emitting commands. The source reads cap the reply at 12 tokens and the follow-ups at 80. The commands use native worker defaults without sampler or seed overrides.

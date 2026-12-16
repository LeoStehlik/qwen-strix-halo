# Qwen4 Q8_0 and Flash-Next T2 on Strix Halo · 16 December 2026

**Skeptikal Techie Strata v0.2.32** now ships two builds for the same 128 GB Ryzen AI Max+ 395 (Radeon 8060S, gfx1151). Qwen4 Q8_0 with BF16 PLE is the interactive deployment. Qwen3.8 Flash-Next with the Fateev adapter stays available for isolated coding. Each package includes its own HIP engine, matching Control code and a fixed launch profile.

[Release and checksums](https://github.com/LeoStehlik/Strata/releases/tag/skeptikal-techie-v0.2.32-gfx1151) · [Installation](https://github.com/LeoStehlik/Strata/blob/skeptikal-techie-v0.2.32-gfx1151/docs/SKEPTIKAL_TECHIE.md) · [Live OpenClaw trace](https://github.com/LeoStehlik/openclaw-local-inference-research/blob/main/docs/findings/2026-12-16-strata-qwen4.md) · [Scored tasks on earlier engines](https://github.com/LeoStehlik/qwen4-vs-qwen3.8-flash-next-coding-bakeoff/blob/main/docs/strata-gfx1151-2026-12-16.md)

## Why the choice changed

We wanted to recover the cold prompt speed of patched llama.cpp Vulkan while keeping Strata’s smaller observed memory footprint. With the conservative preset, two upstream changes got Qwen4 from 489 to 724 prompt tokens/s. The next step was looking at where the GPU spent time. The dense projection switch alone took the instrumented run from 712 to 1,159 tokens/s. The full Halo fast set and native INT8 prompt experts went further.

Every row below uses the **same Qwen4-35B-A3B input of 16,384 tokens, zero prefix reuse and a 256-token reply**. Wall time runs from request submission to final token accounting. It excludes process startup and first load. The final row pools time and tokens over two repeats and averages their wall times.

| Qwen4 configuration | Prefill tok/s | Decode tok/s | Wall s | Minimum host available GiB | Swap written MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Shared fork before Qwen4 patches | 489.0 | 50.7 | 38.56 | 60.0 | 0 |
| Both patches, exact preset and packing | 723.6 | 58.7 | 27.01 | 61.5 | 0 |
| Earlier patched llama.cpp Vulkan repeat | 1,176.3 | **68.3** | 17.71 | 14.3 | 12.1 |
| **Strata Halo fast, native INT8** | **1,536.7** | 62.9 | **14.73** | 61.6 | 0 |

Prefill was 30.6% faster than the Vulkan repeat. The complete request took 16.8% less time. The Vulkan engine decoded faster. For the two comparable 4K prompts with 256-token replies, wall time was much closer at 6.79 versus 6.94 s. Warm follow-ups on the selected profile read only 26 new tokens and returned the correct six-token response in 0.309 and 0.308 s.

Both engines used the same Q8_0 source weights and BF16 per-layer embeddings. Vulkan used FP16 KV, a Q4 draft and HTTP. Strata used INT8 KV, native Q8 MTP and its line protocol. The comparisons were sequential. We did not isolate a universal HIP or Vulkan advantage. The samples cover the whole host, including loading and exit, and Linux counts reclaimable file pages as available. Zero swap writes during a short run cannot establish long-term memory stability or diagnose a leak.

## What we kept and what we ruled out

- **Qwen4** uses [ee501b6ca](https://github.com/LeoStehlik/Strata/tree/ee501b6caa2d9d02cfa23518ff9358db252b082d), including [#9012](https://github.com/Niko1221/Strata/pull/9012) and [#9013](https://github.com/Niko1221/Strata/pull/9013). The in-place option saved a duplicate 1,275 MiB allocation in the reference experiment. Its on/off timing difference was tiny. It stays unset in production. The best full profile uses `STRATA_HALO_Q4=1`, `STRATA_HALO_Q4_EXACT=0` and `STRATA_PF_FUSED=0`. All 10,240 experts fit and all 40 prompt layers used native INT8 experts.
- **Precision matters.** The tuned repeats agreed on every one of 1,045 generated token IDs. Against the conservative reference, all four free-text opening tokens differed. A separate three-switch experiment passed the four fixed checks and still refused a benign SQL prompt. No SQL or code from the timing fixtures was graded.
- **Flash-Next T2** uses [40a9f8be2](https://github.com/LeoStehlik/Strata/tree/40a9f8be265d981a401612bdcd221af81f364f68) with its own expert path, loop module and tuned DFlash2. One restore loaded 210 two-pass hooks and filled 22,931 expert slots in 96.9 s. The arithmetic probe passed. The host wrote 1.60 GiB to swap across that restart. [Verification, backports and known failures](flash-next.md)
- **Serving** subsequently moved to Qwen4, one slot at a 262,144-token engine limit. A real OpenClaw request read 143,066 tokens cold at 1,400 tok/s. After a tool result, the client and engine both counted 144,034 cached and 403 fresh tokens. That follow-up still spent 25.11 s generating 1,662 tokens.

## Evidence and reproduction

1. Read [the first six runs](initial.md) and [the kernel sweep](prefill.md). The [initial CSV](initial.csv) contains 48 requests. The [sweep CSV](prefill.csv) has 108 rows including 24 reused baseline rows, 30 short instrumentation rows and six logit-reference rows. Count the overlapping runs `base-2`, `pr-1` and `vk-2` once. There are 19 distinct engine runs.
2. Run `sha256sum --check SHA256SUMS` and `python3 verify.py` from this directory. The standard-library checker recalculates rates, compares the full [synthetic output ID lists](output-ids.json), checks token accounting and reads [host memory counters](memory.csv). Each swap page was 4 KiB. [GPU stage lines](stages.json) cover only the instrumented, short runs. KL values in the CSV use the first-token distributions of the diagnostic reference as the first argument. Raw vocabulary logits are omitted.
3. For a live reproduction, extract the Qwen4 release and complete [the weight preparation recipe](https://github.com/LeoStehlik/Strata/blob/skeptikal-techie-v0.2.32-gfx1151/docs/SKEPTIKAL_TECHIE.md#qwen4-q8-with-bf16). Use that environment and an idle machine. Set `pkg` to its extracted directory and `D` to its model directory.

```bash
source "$pkg/.venv/bin/activate"
args=(--package "$pkg" --runtime "$pkg/halo" --model-dir "$D")
python replay.py "${args[@]}" --profile fast-int8 --check
python replay.py "${args[@]}" --profile fast-int8 --run > local-fast-int8.jsonl
```

The replay helper starts a separate engine only with `--run`. It sends the [frozen synthetic token IDs](cases.json) in order and appends the previous answer plus the follow-up question wherever the input is null. Each run starts cold. Choose `reference`, `fast`, `lean` or `fast-int8`. The helper uses the release’s binary, runtime, rank file and raw parameters. It omits the original optional first-logit dumps and timing instrumentation. We verified its input checks against the extracted package and replayed the protocol parser against all eight recorded responses of `fastplain1`. The published timings come from the original experiment.

Next, compare time to accepted work on the same coding fixture and measure reuse after alternating unrelated long sessions. Keep that separate from the short timing suite. Watch swap counters before and after each load as well as over sustained use.

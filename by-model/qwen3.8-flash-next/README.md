# Qwen3.8 Flash-Next on Strix Halo

[All models](../../README.md) · [Qwen4 for chat](../qwen4-35b-a3b/) · [Earlier Flash-Next research](research.md)

I use Flash-Next for coding in OpenCode. On AMD Strix Halo I run the UD-Q4_K_XL weights with Alexey Fateev’s loop adapter, two passes (T2) and DFlash2. The [Qwen4 release](https://github.com/LeoStehlik/goldcrest/releases/tag/v2027.1.1) and [dense Qwen3.8-27B setup](../qwen3.8-27b/) are separate.

## 2 January · Goldcrest v2027.1.2 for Qwen3.8 Flash-Next

[Linux download](https://github.com/LeoStehlik/goldcrest/releases/tag/v2027.1.2) · [Install and run](https://github.com/LeoStehlik/goldcrest/blob/v2027.1.2/docs/FLASH_NEXT_DECODE.md) · [Performance and limits](../../experiments/goldcrest-flash-next-2027-01-02/) · [Reproduction](../../experiments/goldcrest-flash-next-2027-01-02/REPLAY.md)

Use `goldcrest-v2027.1.2-gfx1151-qwen3.8-flash-next-t2.tar.gz` with `--fast-decode`. This switches on the native vocabulary screen, aligned verification and the fitted width policy. The archive includes the draft projection. The weights, runtime, tuned draft pack and loop adapter stay separate. The standard launch keeps the original fixed threshold and reduced vocabulary.

We saw 43 tok/s on the six-prompt mix, 28% above R2.2 on the same host. This includes 32 tok/s for prose and 65 tok/s for code. We checked both prompt orders. The 6,144 generated tokens matched ordinary decoding. [The other checks](../../experiments/goldcrest-flash-next-2027-01-02/checks/) cover scores, warm sessions, cancellations, image content, sampling and 112 JSON and arithmetic questions.

## December 27 · Same output, different scores

[Five reads with different prompt splits](../../experiments/qwen4-replay-2026-12-28/#the-16-row-boundary-on-two-different-models) produced one sequence of five output IDs and four first-score vectors. The corrected two-pass adapter gave the same result at each split with the R2 and R2.2 executables. The experiment did not grade the answer.

## Qwen R2.2 · Matching the image

[Download Qwen R2.2](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/skeptikal-techie-v0.2.34-gfx1151-r2.2) · [Tests and hashes](../../experiments/strix-maintenance-2026-12-26/#verify-the-records)

Flash-Next uses the corrected two-pass adapter. [The draft worker now checks image content](../../experiments/strix-maintenance-2026-12-26/#why-flash-next-needed-a-new-executable) before reusing old rows. Five alternating red and blue requests answered correctly. In a separate short text comparison one order matched **3/7** replies and the reverse order matched **7/7**. The candidate alone produced both variants. [Read the controls](../../experiments/strix-maintenance-2026-12-26/#we-couldnt-explain-four-short-replies) before assuming identical text output. R2.1 shipped a Qwen4 archive only.

## Qwen R2 · Corrected head order

The model and the adapter numbered 46 of the 48 recurrent value heads differently. The [R2 loader](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/skeptikal-techie-v0.2.34-gfx1151-r2) puts the factors in the base model’s order. Keep the existing adapter and start with a fresh state directory. Keep old saved sessions with the previous build.

We compared all 17,918,976 GPU values per layout. Both layouts got 9 of 12 short questions right. The earlier coding scores below used the original loader. The [later R2 coding run](https://github.com/LeoStehlik/local-llm-coding-bakeoff/blob/1c4b78ecc4730f2ad2a318c8674e7748430a759e/docs/glimmer-r5-qwen4-r2.md) passed 14/14 on partial upserts and 13/15 on schema changes. The runs do not isolate the effect of the loader.

[Measurements](../../experiments/strata-v0.2.34-r2-2026-12-22/#flash-next-head-order) · [Setup](https://github.com/LeoStehlik/skeptikal-strata/blob/skeptikal-techie-v0.2.34-gfx1151-r2/docs/SKEPTIKAL_TECHIE.md#flash-next-t2) · [Long-context results](../../experiments/strata-v0.2.34-r2-2026-12-22/#long-contexts-on-both-profiles)

<a id="current-profile-on-tiercel--v0234"></a>

## 19 December profile · v0.2.34

On 19 December we ran Flash-Next on demand. The original archive uses engine 0.1.84, Alexey Fateev’s two-pass adapter and DFlash2 at a maximum window of eight. A streamed tool follow-up on the installed build reused 309 of 356 input tokens. It completed in 0.976 s. The previous 5,962-token example below used a different prompt.

Use `--hybridspec` to try adaptive windows. Six capped generations took 100.27 s against 105.25 s with the standard controller. All hit the output limit before producing visible text. Standard mode reproduced three of three message hashes and HybridSpec reproduced one. Driver pauses complicated the timings. I kept the standard controller enabled.

[Download v0.2.34](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/skeptikal-techie-v0.2.34-gfx1151) · [Model setup](https://github.com/LeoStehlik/skeptikal-strata/blob/skeptikal-techie-v0.2.34-gfx1151/docs/SKEPTIKAL_TECHIE.md#flash-next-t2) · [Window comparison](../../experiments/strata-v0.2.34-2026-12-19/#flash-next-window-comparison) · [Offline checks](../../experiments/strata-v0.2.34-2026-12-19/#verify-the-results)

## Previous profile · v0.2.33

Flash-Next ran on demand. The 17 December build keeps the two-pass HIP adapter and DFlash2 window 8. A streamed tool follow-up reused **5,915 of 5,962 tokens** and returned `38` in 1.0225 s. The package now matches the tested service by leaving `STRATA_GDN_CHUNKED` unset. The hardware probe and both template checks passed. We have one live Flash-Next result and no new coding score.

[Live checks and limits](../../experiments/strata-v0.2.33-2026-12-17/#live-checks-on-tiercel) · [Archive digests](../../experiments/strata-v0.2.33-2026-12-17/deployment.json) · [Download v0.2.33](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/skeptikal-techie-v0.2.33-gfx1151) · [Install Flash-Next T2](https://github.com/LeoStehlik/skeptikal-strata/blob/skeptikal-techie-v0.2.33-gfx1151/docs/SKEPTIKAL_TECHIE.md#flash-next-t2)

## Earlier v0.2.32 build

1. Download the `flash-next-t2` archive and `SHA256SUMS` from [Strata v0.2.32 for gfx1151](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/skeptikal-techie-v0.2.32-gfx1151).
2. Follow the [Flash-Next T2 instructions](https://github.com/LeoStehlik/skeptikal-strata/blob/skeptikal-techie-v0.2.32-gfx1151/docs/SKEPTIKAL_TECHIE.md#flash-next-t2) for the base weights, drafter and adapter. Use the matching engine and Control from the package.
3. Keep the worker on two passes throughout the coding session. In the [mixed-client trial](../../experiments/strata-flash-next-loop/interleaved-clients-2026-12-02.md), changing pass counts forced four reloads of 101–144 seconds each. A tool call could spend minutes waiting for a model switch.

The [December 16 load check](../../experiments/strata-gfx1151-2026-12-16/flash-next.md#live-load-and-remaining-measurements) confirmed 210 active adapter hooks and a correct authenticated response. The restart filled 22,931 slots in 96.9 s. The host wrote 1.60 GiB to swap during that interval. We have no fresh coding score or matched speed comparison for this revision.

## What we measured on earlier builds

| Test | Result |
| --- | --- |
| [Two passes vs one](../../experiments/strata-flash-next-loop/) · 2 Dec | On a 4,860-token prompt, prefill went from 996 to 656 tok/s and generation from 42.3 to 30.6 tok/s. One run per setting. |
| [Tool turns and compaction](../../experiments/strata-flash-next-loop/production-2026-12-02.md) · 2 Dec | The first request after compaction had to read 43,178 tokens. The [turn log](../../experiments/strata-flash-next-loop/production-2026-12-02.csv) separates fresh reads from cache hits. |
| [Single pass with DFlash2](../../docs/STRATA-RELEASE-TRIAL-2026-11-20.md) · 20 Nov | Cold prefill at 64K / 128K / 192K reached 1,383 / 1,331 / 1,281 tok/s. Generation at 64K / 128K reached 42.1 / 43.1 tok/s. [Raw records](../../evidence/strata-release-2026-11-20/) |
| [OpenClaw prefix reuse](../../docs/STRATA-CACHE-MISSES-2026-11-08.md) · 8 Nov | Preserving the history checkpoint reduced follow-up latency by 28–42% on the public controls. Captured requests needed 72–84% fewer fresh input tokens. |

For the coding comparison, use [the scored tickets](https://github.com/LeoStehlik/local-llm-coding-bakeoff) and [the build map](https://github.com/LeoStehlik/local-llm-coding-bakeoff/blob/main/docs/strata-gfx1151-2026-12-16.md). They distinguish time to a correct patch from raw generation speed.

[Kernel experiments, older deployments and rejected changes](research.md) · [Full v0.2.32 verification](../../experiments/strata-gfx1151-2026-12-16/flash-next.md) · [Operating history](../../handoff.md)

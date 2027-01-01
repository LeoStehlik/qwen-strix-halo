# Qwen4-35B-A3B on Strix Halo

[All models](../../README.md) · [Flash-Next for coding](../qwen3.8-flash-next/) · [Deployment history](../../handoff.md)

[Goldcrest 2027.1.1](https://github.com/LeoStehlik/goldcrest/releases/tag/v2027.1.1) is the current Qwen4 release for AMD Strix Halo. Use [the installation and rollback guide](https://github.com/LeoStehlik/goldcrest/blob/v2027.1.1/docs/QWEN4_SUSTAIN.md) and the existing Q4_0 DFlash2 pack from December. The Linux archive includes the projected draft table. Leave out `--dflash2` to use three-token MTP.

## January 1 · Sustained decode

[Four runs on one Radeon 8060S](../../experiments/goldcrest-qwen4-2027-01-01/) averaged 101 tok/s. All 12,288 generated IDs and all 112 scored replies matched ordinary v2026.12.5. The reference made the same mistakes. The earlier lab checkpoint used a different binary. The [experiment index](../../experiments/goldcrest-qwen4-2027-01-01/lab/) and [rebuild instructions](../../experiments/goldcrest-qwen4-2027-01-01/REPLAY.md) separate the two.

## December 31 · Previous release

[Goldcrest 2026.12.6](https://github.com/LeoStehlik/goldcrest/releases/tag/v2026.12.6) runs Qwen4-35B-A3B on Linux with one AMD Strix Halo, 128 GB of unified memory and a 262,144-token context. It uses one pass, a Q8_0 backbone, BF16 per-layer embeddings and INT8 KV. The default uses MTP at depth three. Pass `--dflash2 PACK` for the faster draft mode. The wide expert kernels use FP16 activations and accumulate in FP32.

[Install, verify and roll back](https://github.com/LeoStehlik/goldcrest/blob/v2026.12.6/docs/QWEN4_DECODE.md). The wide profile uses 32,768-row prefill batches and retains replay points every 4,096 rows. The conversation cache has an 8 GiB ceiling, four slots and a 16 GiB admission floor. Use `--prefill-mode parallel` for the older 4K batch and file-backed embedding path. The download contains the text worker. The vision component on Tiercel is separate.

[On Tiercel](../../experiments/goldcrest-qwen4-2026-12-31/RELEASE.md) the December 31 deployment enables DFlash2 and retains high reasoning effort, the vision helper and the existing conversation cache. The direct speed benchmark closes the thinking section.

## December 31 · Reading the Halogen and Gufo reports

[The Halogen review](../../experiments/qwen4-halogen-gufo-2026-12-31/HALOGEN.md) traces the older comparison with Gufo 0.40, HT4 and HT5 settings, timing methods and a matched test. [The Gufo 0.46 analysis](../../experiments/qwen4-halogen-gufo-2026-12-31/GUFO.md) covers the cached prefix, the Q4 and Q8 files, the full depth sweep and the target kernel changes. These are reported results from other systems. Our local Gufo comparison below used 0.43.0.

## December 31 · Sustained decode with the original target answers

[The 512-token comparison](../../experiments/goldcrest-qwen4-2026-12-31/) measured **90.17 tok/s** with optional DFlash2 across six prompts from 3,669 to 175,533 tokens. The short pair alone reached 95.78. We measured 70.25 tok/s on prose and 125.86 on code. The comparison counts every gap from the first to last token in each response.

[The full notebook](../../experiments/goldcrest-qwen4-2026-12-31/LAB_NOTES.md) traces the move from 72.07 tok/s, including a quality regression with the wrong reference width and the fix. All six final answers, all 112 separate grading cases and all 476 selected score vectors matched ordinary Goldcrest 2026.12.5. [Reproduction and scope](../../experiments/goldcrest-qwen4-2026-12-31/REPLAY.md).

## December 31 · Checking the same tokens in Goldcrest and Gufo

[Gufo was quicker in all 84 matched target windows](../../experiments/goldcrest-qwen4-decode-2026-12-31/DECODE.md) at one, three and seven rows. With DFlash-2, Goldcrest averaged 53.64 tok/s on prose and 91.40 on code. The [first different token and task outcomes](../../experiments/goldcrest-qwen4-decode-2026-12-31/QUALITY.md) explain why a faster decode rate alone cannot predict a better answer.

[The research patch](../../experiments/goldcrest-qwen4-decode-2026-12-31/) changes five target operations. It uses the 2026.12.5 release as the baseline. Installation instructions on this page still refer to the unchanged release.

### Where the patches landed

| Goldcrest source | Archived evidence | What it changes |
|---|---|---|
| [65aea1e](https://github.com/LeoStehlik/goldcrest/commit/65aea1edf0f9ca1bcc95dc620eed8e73a5b81272) | [decode.patch](../../experiments/goldcrest-qwen4-decode-2026-12-31/decode.patch) | Gate and up launch, residual mixing and register pressure |
| [594eb86](https://github.com/LeoStehlik/goldcrest/commit/594eb86a7c69bb4a3f2ac7a40d9fecdb0902feaa) | [next-stage.patch](../../experiments/goldcrest-qwen4-decode-2026-12-31/next-stage.patch) | Expert down and small BF16 projections |

The [worker settings](https://github.com/LeoStehlik/goldcrest/blob/3964ab7e497281e249cf0d3675f92da0c9fda300/docs/QWEN4_DECODE.md) select the new paths. Start at the second commit for all five changes. The [pinned replay instructions](../../experiments/goldcrest-qwen4-decode-2026-12-31/REPLAY.md) start from the earlier engine and apply the two patches in sequence. Use one route only. Source publication leaves the installed worker, download and default settings alone.

The shared-expert queue experiment is a separate comparison. Its two short prompts used an 8,192-token context and an earlier PLE-ready signal. The [recorded timings and score checks](../../experiments/goldcrest-qwen4-decode-2026-12-31/OPTIMISATION.md#did-concurrent-work-help-goldcrest) explain why those gains stay separate from the main table.

## December 30 · How fast can Qwen4 check a draft?

[We timed every verification round](../../experiments/goldcrest-qwen4-oracle-2026-12-30/). At 10% simulated mistakes, seven rows beat sixteen on all four prompts. At 5%, sixteen won on all four. The [calculator](../../experiments/goldcrest-qwen4-oracle-2026-12-30/estimate.py) shows how much time a real drafter has left. The installed model, MTP and service settings stayed the same.

## December 30 · How much faster does Qwen4 read a long prompt?

[Six cold reads per build](../../experiments/goldcrest-qwen4-2026-12-30/) averaged **9.16 seconds at 32K**, down from 16.50 seconds in a rerun of [2026.12.4](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/v2026.12.4). A single 131,072-token pair went from 68.71 to 40.77 seconds. At 1,031 tokens there was no gain. The [first-token comparisons](../../experiments/goldcrest-qwen4-2026-12-30/delta.jsonl) show where the scores changed even though the generated IDs matched.

## December 30 · What happens when only five connections learn?

[The 2.85 MiB adapter](../../experiments/qwen4-light-2026-12-30/) repeated layers 12 to 27. With every gate closed, the private worker matched all 1,241,600 next-token scores across five prompts after two fixes. The learned adapter reached 20/20 on the original SQLite checks after 33m50s. Stock spent its 65,536 tokens without editing a file. The patch still missed a table-name collision and lacked tests. The one-pass release stays in service.

## December 30 · How much training did two passes need?

[Seven checkpoints on the same failed turn](../../experiments/qwen4-early-2026-12-30/). Only updates 25 and 100 requested a tool on both seeds within 8,192 output tokens. Update 100 took 52 seconds for both replies together, yet update 25 was the one that passed all 14 short programs. We used the original December 29 inference binary throughout. The [OpenCode comparison](https://github.com/LeoStehlik/local-llm-coding-bakeoff/tree/e2f2927925a44d59bcb3fd1138c2f57f9351337e/results/qwen4-early-2026-12-30/) includes the passing and failing checks for each submitted patch.

## December 29 · Qwen4 prefill with all experts resident

[Read the Gufo comparison](../../experiments/gufo-qwen4-prefill-2026-12-29/) · [Rebuild the four experimental paths](../../experiments/gufo-qwen4-prefill-2026-12-29/REPLAY.md)

At 32,768 tokens the 2026.12.3 release averaged 1,760 tok/s. The Q8 expert and BF16 projection changes reached 2,003. Overlapping the independent work brought it to 2,044. Gufo reached 3,468 on the same input IDs. At 131,072 tokens 2026.12.4 saved 10.84 seconds over 2026.12.3. All 21 cold/return pairs matched, of which 17 reused a prefix.

Two cold reads per length on one Strix Halo. [Release results, upstream comparison and returns](../../experiments/gufo-qwen4-prefill-2026-12-29/RELEASE.md) · [Setup and fallback modes](https://github.com/LeoStehlik/skeptikal-strata/blob/v2026.12.4/docs/QWEN4_PREFILL.md). The Qwen4 two-pass experiment has ended.

## December 28–29 · One preview and one training experiment

The [2026.12.3 preview](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/v2026.12.3) still uses one pass and MTP. It reproduces [17/17 fresh reads](../../experiments/qwen4-replay-2026-12-28/) with an ordered prefill schedule. Total primer and replay time rose 18.9%.

The [two-pass adapter experiment](../../experiments/qwen4-t2-2026-12-29/) uses separate inference state for the repeated layers and a locally trained sidecar. The short programming score improved, but the [long coding sessions](https://github.com/LeoStehlik/local-llm-coding-bakeoff/blob/main/docs/qwen4-two-pass.md) exposed severe repetition. Keep single pass for daily use. A [short continuation](../../experiments/qwen4-t2-2026-12-29/continuation/) passed a new job at 29,681 tokens. The [SQLite repeat](https://github.com/LeoStehlik/local-llm-coding-bakeoff/tree/main/results/qwen4-t2-2026-12-29/retry) finished with 13/14 acceptance checks and all 157 regressions passing.

Our [mixer comparison](../../experiments/qwen4-t2-2026-12-29/continuation/#what-did-the-mixers-change) replayed the two long failures. Reducing the number of mixers from sixteen to four did not solve the copying.

## December 26 · What made the cut

[Qwen R2.2](../../experiments/strix-maintenance-2026-12-26/) retains the measured R2 worker. The new server enforces strict verdicts and preserves response order across tool calls. The shipped router already combines expert selection and planning. [Adding the projection](../../experiments/strix-maintenance-2026-12-26/router.md) saved 47.65 ms across six replies in a separate trial. We left that change out.

[The Apple M5 Max comparison](../../experiments/qwen4-yukon-2026-12-22/) measures a different device and verification strategy. [OpenCode on Strix Halo](https://github.com/LeoStehlik/local-llm-coding-bakeoff/blob/1c4b78ecc4730f2ad2a318c8674e7748430a759e/docs/glimmer-r5-qwen4-r2.md) measures the time to finish a real job.

## Which build?

| Build | How to get it | What we measured |
| --- | --- | --- |
| **2026.12.3** · 28 December | [Single-pass preview](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/v2026.12.3) | [17/17 repeat sequences matched](../../experiments/qwen4-replay-2026-12-28/). Median repeat prefill 148.9 ms. |
| **v0.2.34 R2.2** · 26 December | [Release](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/skeptikal-techie-v0.2.34-gfx1151-r2.2) · [Verify](../../experiments/strix-maintenance-2026-12-26/#verify-the-records) | [Strict verdicts and stream order](../../experiments/strix-maintenance-2026-12-26/). The worker is still `d71f9a5952a5…`. |
| **v0.2.34 R2.1** · 25 December | [Release](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/skeptikal-techie-v0.2.34-gfx1151-r2.1) | [Queue age across keep-alives](../../experiments/strix-maintenance-2026-12-26/#why-the-first-caller-went-fifth) and literal tool text. |
| **v0.2.34 R2** · 22 December | [Release](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/skeptikal-techie-v0.2.34-gfx1151-r2) · [Setup](https://github.com/LeoStehlik/skeptikal-strata/blob/skeptikal-techie-v0.2.34-gfx1151-r2/docs/SKEPTIKAL_TECHIE.md#qwen4-q8-with-bf16) · [Check the files](../../experiments/strata-v0.2.34-r2-2026-12-22/#verify-the-results) | [15 packaged worker requests](../../experiments/strata-v0.2.34-r2-2026-12-22/#qwen4-through-the-packaged-launcher) took 192.81 s with the new paths and 200.72 s with the previous ones. All 240 generated IDs per run matched. |
| **v0.2.34** · 19 December | [Release](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/skeptikal-techie-v0.2.34-gfx1151) · [Setup](https://github.com/LeoStehlik/skeptikal-strata/blob/skeptikal-techie-v0.2.34-gfx1151/docs/SKEPTIKAL_TECHIE.md#qwen4-q8-with-bf16) · [Verify](../../experiments/strata-v0.2.34-2026-12-19/#verify-the-results) | [Returning to a 37K conversation](../../experiments/strata-v0.2.34-2026-12-19/#which-conversation-survives) after five short jobs took 0.712 s with shipping defaults. [A live Discord turn](../../experiments/strata-v0.2.34-2026-12-19/#live-openclaw-conversation) reused 99.35% of cumulative input over four calls. |
| **v0.2.33 R2** · earlier release | [Release](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/skeptikal-techie-v0.2.33-gfx1151-r2) · [Setup](https://github.com/LeoStehlik/skeptikal-strata/blob/skeptikal-techie-v0.2.33-gfx1151-r2/docs/SKEPTIKAL_TECHIE.md#qwen4-q8-with-bf16) · [Check the files](../../experiments/qwen4-conversation-cache-2026-12-18/#verify-the-results) | [180K returns](../../experiments/qwen4-conversation-cache-2026-12-18/) fell from 119.478 s to 0.447 s on average when the larger RAM budget could hold the snapshot. The SSD run reached first content in 0.889 s after service readiness. |
| **v0.2.33** · original | [Download v0.2.33](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/skeptikal-techie-v0.2.33-gfx1151) · [Install Qwen4](https://github.com/LeoStehlik/skeptikal-strata/blob/skeptikal-techie-v0.2.33-gfx1151/docs/SKEPTIKAL_TECHIE.md#qwen4-q8-with-bf16) · [Download checks](../../experiments/strata-v0.2.33-2026-12-17/#checking-the-public-release) | [Tool reuse](../../experiments/strata-v0.2.33-2026-12-17/#the-tool-turn) recovered 5,639 tokens on a 5,863-token follow-up. [MTP 3 matched R2](../../experiments/strata-v0.2.33-2026-12-17/#which-drafter-for-qwen4) on 31 requests. |
| **v0.2.32 R2** · previous build | [Release and checksums](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/skeptikal-techie-v0.2.32-gfx1151-r2) · [Install](https://github.com/LeoStehlik/skeptikal-strata/blob/skeptikal-techie-v0.2.32-gfx1151-r2/docs/SKEPTIKAL_TECHIE.md) · [Verify the download](../../experiments/qwen4-exact-injection-2026-12-16/R2.md) | [Exact HC injection](../../experiments/qwen4-exact-injection-2026-12-16/) saved 3.66 s at 64K. The launcher enables it by default. [Source `7a3dfa8fd`](https://github.com/LeoStehlik/skeptikal-strata/commit/7a3dfa8fd1de783b85afa3d22f2a1f1391f9cd49) |
| v0.2.32 · original | [Release and checksums](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/skeptikal-techie-v0.2.32-gfx1151) · [Prepare Qwen4 weights](https://github.com/LeoStehlik/skeptikal-strata/blob/skeptikal-techie-v0.2.32-gfx1151/docs/SKEPTIKAL_TECHIE.md#qwen4-q8-with-bf16) | [16K comparison with Vulkan](../../experiments/strata-gfx1151-2026-12-16/). Strata read the prompt faster. Vulkan generated the answer faster. Strata finished the whole request in 14.73 s against 17.71 s. |

**Leave `STRATA_PF_FUSE_INJECT` off.** The [first attempt](../../experiments/qwen4-fused-injection-2026-12-16/) was fast enough, but it changed answers and repeatedly refused a harmless SQL request. The replacement preserves the order of the library’s floating-point sums. The checks matched 40,654,080 FP32 values and 3,925 generated token IDs. These are two different counts.

## Read the measurements

| Question | Evidence |
| --- | --- |
| What if a tool changes a previous assistant message? | [Short checkpoints](../../experiments/strata-v0.2.34-2026-12-19/#where-does-the-next-prompt-diverge) rescued 15/15 returns. [One of four code answers changed](../../experiments/strata-v0.2.34-2026-12-19/#a-correctness-check-that-still-fails). Use `--no-short-prefix` to compare. |
| Does a long chat survive a switch? | [RAM comparison](../../experiments/qwen4-conversation-cache-2026-12-18/#coming-back-to-a-long-conversation) · [SSD restart and corruption tests](../../experiments/qwen4-conversation-cache-2026-12-18/#saving-a-conversation-on-a-clean-stop). The smaller thread was about 75 ms slower on return. |
| Did the router or the MTP change account for this? | [Routing](../../experiments/qwen4-conversation-cache-2026-12-18/#expert-routing) improved generation by 0.39% over 31 pairs, including prototypes. [Draft threshold sweep](../../experiments/qwen4-conversation-cache-2026-12-18/#tuning-the-draft-threshold) kept depth 3 and threshold 0.5. The RAM test used the original executable for both arms. |
| How did cold prefill go from 489 to 1,537 tok/s? | [Initial HIP runs](../../experiments/strata-gfx1151-2026-12-16/initial.md) · [Changes and controls](../../experiments/strata-gfx1151-2026-12-16/prefill.md) · [Raw timings](../../experiments/strata-gfx1151-2026-12-16/prefill.csv) |
| What did exact injection add? | [Matched pairs at 4K, 16K and 64K](../../experiments/qwen4-exact-injection-2026-12-16/#what-changes-for-a-user) · [Per-request data](../../experiments/qwen4-exact-injection-2026-12-16/cases.csv). The 16K pair went from 1,533.3 to 1,674.9 prompt tok/s. Both arms used the same rebuilt executable. |
| What happened through the live endpoint? | [Deployment check](../../experiments/qwen4-exact-injection-2026-12-16/#live-deployment) · [Request hashes and timings](../../experiments/qwen4-exact-injection-2026-12-16/live.json). A synthetic 19,144-token request reached 1,637.3 tok/s. The next request reused 19,149 of 19,170 tokens. |
| What about a real tool call? | [OpenClaw trace](https://github.com/LeoStehlik/openclaw-local-inference-research/blob/main/docs/findings/2026-12-16-strata-qwen4.md). The earlier build read 143,066 tokens cold, then only 403 new tokens after the tool returned. |
| Does that make a better coding agent? | [Scored tasks and engine versions](https://github.com/LeoStehlik/local-llm-coding-bakeoff/blob/main/docs/strata-gfx1151-2026-12-16.md). A throughput measurement cannot answer that question. |

## Verify the studies

Run these offline checks from the repository root, from the original HIP comparison through R2.2.

```sh
python3 experiments/strata-gfx1151-2026-12-16/verify.py
python3 experiments/qwen4-fused-injection-2026-12-16/verify.py
python3 experiments/qwen4-exact-injection-2026-12-16/verify.py
python3 -B experiments/strata-v0.2.33-2026-12-17/verify.py
python3 -B experiments/qwen4-conversation-cache-2026-12-18/verify.py
python3 -B experiments/strata-v0.2.34-2026-12-19/verify.py
python3 -B experiments/strata-v0.2.34-r2-2026-12-22/verify.py
python3 -B experiments/qwen4-yukon-2026-12-22/verify.py
python3 -B experiments/strix-maintenance-2026-12-26/verify.py
```

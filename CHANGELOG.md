# Changelog

## 2027-01-02

- Added [Goldcrest v2027.1.2 for Qwen3.8 Flash-Next](experiments/goldcrest-flash-next-2027-01-02/). The opt-in two-pass worker reached 43 tok/s across the six prose and code prompts, 28% ahead of R2.2. Both prompt orders matched ordinary decoding.
- Published [the draft projection recipe](experiments/goldcrest-flash-next-2027-01-02/projection/), [development patches and kernel tests](experiments/goldcrest-flash-next-2027-01-02/lab/) and [checks for numerical drift and answer quality](experiments/goldcrest-flash-next-2027-01-02/checks/).

## 2027-01-01

- Added [Goldcrest v2027.1.1](experiments/goldcrest-qwen4-2027-01-01/) performance, quality and session checks. The DFlash2 worker averaged 101 tok/s across four complete passes on Strix Halo.
- Published [the calibration recipe](experiments/goldcrest-qwen4-2027-01-01/projection/), [research patches and rejected experiments](experiments/goldcrest-qwen4-2027-01-01/lab/) and [the scope of the upstream Strata comparison](experiments/goldcrest-qwen4-2027-01-01/STRATA.md).

- Added the [archive verifier and API results](experiments/goldcrest-qwen4-2027-01-01/RELEASE.md) for both Qwen4 draft modes.

## 2026-12-31

- Linked the two [Qwen4 decode patches](by-model/qwen4-35b-a3b/README.md#where-the-patches-landed) to their [Goldcrest implementation](https://github.com/LeoStehlik/goldcrest/blob/3964ab7e497281e249cf0d3675f92da0c9fda300/docs/QWEN4_DECODE.md). The measurement archive at `028caaf` is unchanged.

- Compared [ordinary, MTP and DFlash-2 decoding on Goldcrest and Gufo](experiments/goldcrest-qwen4-decode-2026-12-31/). Timed target windows at widths 1, 3 and 7. Added two incremental patches, paired checks on the released worker and a replay tool. The serving configuration remains unchanged.

## 2026-12-30

- Measured [Qwen4 speculative verification on Strix Halo](experiments/goldcrest-qwen4-oracle-2026-12-30/) using the release worker, repeated the same errors at different widths and tested the effect of clustering. Added the ten-position escape test, a standalone MTP patch, accepted prefix counts by output type, per-round data and a budget calculator. The installed worker is unchanged.

- Trained a [2.85 MiB Qwen4 adapter](experiments/qwen4-light-2026-12-30/) on Strix Halo. Compared five feedback terms with the Titus checkpoint, corrected two arithmetic differences in the private worker and tested one and two passes on the same SQLite task with equal token allowances.

- Compared [seven Qwen4 two-pass checkpoints](experiments/qwen4-early-2026-12-30/) on a recorded SQLite request and linked the fresh coding attempts. Reported a 72-update continuation from update 25, its mixer limits and coding results. Added a replay chart, per-token conditional scores and an offline verifier. No serving changes.

- Published [Goldcrest’s six-read Qwen4 comparison](experiments/goldcrest-qwen4-2026-12-30/), the first-token margins, the CPU affinity trials and an offline verifier. Linked the released binary separately from the earlier prototypes.

## 2026-12-29

- Added the [SQLite repeat](https://github.com/LeoStehlik/local-llm-coding-bakeoff/tree/main/results/qwen4-t2-2026-12-29/retry) on the revised two-pass adapter. It completed the job and missed one generated-key case.
- Recorded [72 more Qwen4 updates](experiments/qwen4-t2-2026-12-29/continuation/) and the one-ticket result at low effort. The two-pass adapter stays in the lab.
- Added the [Qwen4 two-pass training and HTTP trials](experiments/qwen4-t2-2026-12-29/), with training telemetry, output and worker digests, controls and CPU checks.
- Added the [Qwen4 and Flash-Next split comparison](experiments/qwen4-replay-2026-12-28/), the 2026.12.3 preview replay measurements and a verifier for the latency trade-off.

## 2026-12-26

- Added the [Qwen R2.1 and R2.2 maintenance study](experiments/strix-maintenance-2026-12-26/), including the cross-model API checks, Flash-Next image control and short text disagreement.
- Published the [Qwen4 routing experiment](experiments/strix-maintenance-2026-12-26/router.md), [M5 Max timing reconstruction](experiments/qwen4-yukon-2026-12-22/) and offline checks. The extra routing change remains experimental.

## 2026-12-22

- Published [Skeptikal Strata v0.2.34 R2](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/skeptikal-techie-v0.2.34-gfx1151-r2) for both gfx1151 profiles. Flash-Next now maps adapter heads to the correct recurrent state. Use fresh session state.
- Added [Qwen4 and Flash-Next measurements](experiments/strata-v0.2.34-r2-2026-12-22/), file hashes and offline checks. The 15-request Qwen4 sequence saved 7.90 s. The two Flash-Next layouts tied at 9/12 on short questions.

## 2026-12-19

- Published [Skeptikal Techie Strata v0.2.34](https://github.com/LeoStehlik/Strata/releases/tag/skeptikal-techie-v0.2.34-gfx1151) for both gfx1151 profiles. Qwen4 enables GDSF and short prefix checkpoints. Flash-Next T2 keeps HybridSpec optional.
- Added [five cache sequences, 72 tool selections, the binary-search regression and 26 live OpenClaw calls](experiments/strata-v0.2.34-2026-12-19/). Included synthetic fixtures, worker settings, anonymised timing and token counts and an offline verifier for the evidence and both packages.

## 2026-12-18

- Published [Skeptikal Techie Strata v0.2.33 R2](https://github.com/LeoStehlik/Strata/releases/tag/skeptikal-techie-v0.2.33-gfx1151-r2) with the tested Qwen4 binary, an 8 GiB RAM budget and fused wave32 router. SSD persistence requires explicit opt-in. The original Flash-Next T2 archive is unchanged.
- Added [conversation tests](experiments/qwen4-conversation-cache-2026-12-18/) with 266 native and 50 HTTP request records including warm-ups and prototypes, service counters, a threshold sweep, two clean restarts, invalidation tests, offline arithmetic and archive checks. A replay utility regenerates 177 deep-context input sequences from the pack tokenizer.

## 2026-12-17

- Deployed [Skeptikal Techie Strata v0.2.33 on Tiercel](experiments/strata-v0.2.33-2026-12-17/). Both profiles preserve tool histories and include the two thinking recovery changes. Kept Qwen4 at MTP 3 after measuring MTP 4 and DFlash2 window 5. Retained the Flash-Next two-pass adapter and removed the packaging override that differed from the running service.
- Added the 108-request engine comparison, paired HTTP trial, model-switch trace, archive verifier and [hardware replay instructions](experiments/strata-v0.2.33-2026-12-17/REPLAY.md).

## 2026-12-16

- Published [Skeptikal Techie Strata v0.2.32 R2](https://github.com/LeoStehlik/Strata/releases/tag/skeptikal-techie-v0.2.32-gfx1151-r2). The Qwen4 launcher now enables exact HC injection. Flash-Next is byte-identical to the first release. [Check the GPU code in the archive and inspect the four-turn replay](experiments/qwen4-exact-injection-2026-12-16/R2.md).
- Renamed `qwen3.8-strix-halo` to `qwen-strix-halo`. [Browse the results by model](README.md#pick-a-model). Existing measurement files and replay paths stay in place. The [Strata fork](https://github.com/LeoStehlik/Strata/releases) publishes the binaries.
- Deployed [exact HC injection on Tiercel](experiments/qwen4-exact-injection-2026-12-16/#live-deployment). The same 19K prompt went from 1,492 to 1,637 tok/s. Follow-up reuse stayed at 99.89%.
- Reproduced the rocBLAS summation order for [Qwen4 HC injection](experiments/qwen4-exact-injection-2026-12-16/). The opt-in kernel kept 8.7–9.2% faster cold prefill across 4K, 16K and 64K with identical generated token IDs. Added replay and fallback tests.
- Measured [fused Qwen4 injection on gfx1151](experiments/qwen4-fused-injection-2026-12-16/). Cold prefill improved by 9–10%. The service kept its existing arithmetic after a repeated SQL refusal.
- Published the [two-build Strata study](experiments/strata-gfx1151-2026-12-16/) with the Qwen4 HIP sweep, matched input IDs, host counters, replay helper, Flash-Next checks and links to the release.
- Recorded the interactive switch to Qwen4 Q8_0 with BF16 PLE, retaining Flash-Next T2 for coding.

## Unreleased

- Prepared the working deployment as a portable local Git repository.
- Licensed the repository's original scripts and documentation under MIT.
- Added pinned and checksummed runtime/model download scripts.
- Added a portable systemd user-service installer.
- Documented architecture, installation, security, benchmarks and roadmap.
- Made launchers independent of `/home/less`.
- Enabled preservation of Qwen reasoning across compatible tool histories.
- Retained DFlash2 width 4 after Q4 and Q5 width sweeps.
- Retained temperature 0.2 as the conservative agent/tool starting point.
- Added a streaming exact-request coalescer for concurrent retries.
- Tested one, two and four continuously batched slots with four simultaneous
  cold prompts. Retained one 245,760-token slot because it produced the first
  result and drained the queue sooner than either multi-slot configuration.
- Increased the host-RAM prompt cache from its 8 GiB default to 24 GiB after
  observing repeated eviction of approximately 6 GiB OpenClaw snapshots.
- Added a sanitized real OpenClaw trace: a 152,781-token cold prompt took
  9m32s, while ten prefix-cached tool turns had a 47.5-second median.
- Documented Discord partial-preview streaming so readers can see generated
  text before a long agent turn completes.
- Added later 43K--50K-context live decode measurements ranging from 17.25 to
  24.38 tok/s, including a 2,668-token turn at 17.97 tok/s.
- Recorded the local persistent-slot candidate: a 35,074-token snapshot saved
  in 399.65 ms, restored in 327.73 ms and retained useful prefix reuse after a
  service restart.
- Corrected the DFlash2 roadmap after confirming that `p_split` and `p_min` are
  not useful tuning controls for the selector-lattice path.
- Recorded the Wave32 override, power/scheduling observations, draft-precision
  tests and the practical 30 tok/s target.
- Added a separate ROCm/vLLM investigation plan covering `gfx1151`, AMD
  MXFP4/MXFP6, DFlash2, tools, vision, prefix caching and rollback.
- Added a shared real-agent benchmark plan for OpenClaw, OpenCode and OpenWork.
- Added a complete OpenCode/Q5 case study: four merged security pull requests,
  72,053 generated tokens, 155,534 final context tokens and context-bucketed
  decode declining from 21.68 tok/s below 25K to about 14 tok/s above 100K.

## 2026-10-30 — Local deployment

- Deployed UD-Q4_K_XL and UD-Q5_K_XL behind one on-demand router.
- Added Q4_K_M DFlash2 speculative decoding and matching F16 vision projector.
- Configured one 245,760-token slot with Q8_0 target K/V cache.
- Enabled a persistent localhost-only systemd user service.
- Validated Q4 to Q5 to Q4 routing, text, tools and basic vision.

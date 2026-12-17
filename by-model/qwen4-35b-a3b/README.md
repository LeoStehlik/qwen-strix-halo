# Qwen4-35B-A3B on Strix Halo

[All models](../../README.md) · [Flash-Next for coding](../qwen3.8-flash-next/) · [Deployment history](../../handoff.md)

On 17 December 2026 I moved Tiercel’s default Qwen4 service to Skeptikal Techie Strata v0.2.33. One pass, Q8_0 weights, BF16 per-layer embeddings (PLE), INT8 KV cache, native INT8 prompt experts and three-token MTP. The context limit is 262,144 tokens.

## Which build?

| Build | How to get it | What we measured |
| --- | --- | --- |
| **v0.2.33** · live on Tiercel | [Download v0.2.33](https://github.com/LeoStehlik/Strata/releases/tag/skeptikal-techie-v0.2.33-gfx1151) · [Install Qwen4](https://github.com/LeoStehlik/Strata/blob/skeptikal-techie-v0.2.33-gfx1151/docs/SKEPTIKAL_TECHIE.md#qwen4-q8-with-bf16) · [Download checks](../../experiments/strata-v0.2.33-2026-12-17/#checking-the-public-release) | [Tool reuse](../../experiments/strata-v0.2.33-2026-12-17/#the-tool-turn) recovered 5,639 tokens on a 5,863-token follow-up. [MTP 3 matched R2](../../experiments/strata-v0.2.33-2026-12-17/#which-drafter-for-qwen4) on 31 requests. |
| **v0.2.32 R2** · previous build | [Release and checksums](https://github.com/LeoStehlik/Strata/releases/tag/skeptikal-techie-v0.2.32-gfx1151-r2) · [Install](https://github.com/LeoStehlik/Strata/blob/skeptikal-techie-v0.2.32-gfx1151-r2/docs/SKEPTIKAL_TECHIE.md) · [Verify the download](../../experiments/qwen4-exact-injection-2026-12-16/R2.md) | [Exact HC injection](../../experiments/qwen4-exact-injection-2026-12-16/) saved 3.66 s at 64K. The launcher enables it by default. [Source `7a3dfa8fd`](https://github.com/LeoStehlik/Strata/commit/7a3dfa8fd1de783b85afa3d22f2a1f1391f9cd49) |
| v0.2.32 · original | [Release and checksums](https://github.com/LeoStehlik/Strata/releases/tag/skeptikal-techie-v0.2.32-gfx1151) · [Prepare Qwen4 weights](https://github.com/LeoStehlik/Strata/blob/skeptikal-techie-v0.2.32-gfx1151/docs/SKEPTIKAL_TECHIE.md#qwen4-q8-with-bf16) | [16K comparison with Vulkan](../../experiments/strata-gfx1151-2026-12-16/). Strata read the prompt faster. Vulkan generated the answer faster. Strata finished the whole request in 14.73 s against 17.71 s. |

**Leave `STRATA_PF_FUSE_INJECT` off.** The [first attempt](../../experiments/qwen4-fused-injection-2026-12-16/) was fast enough, but it changed answers and repeatedly refused a harmless SQL request. The replacement preserves the order of the library’s floating-point sums. The checks matched 40,654,080 FP32 values and 3,925 generated token IDs. These are two different counts.

## Read the measurements

| Question | Evidence |
| --- | --- |
| How did cold prefill go from 489 to 1,537 tok/s? | [Initial HIP runs](../../experiments/strata-gfx1151-2026-12-16/initial.md) · [Changes and controls](../../experiments/strata-gfx1151-2026-12-16/prefill.md) · [Raw timings](../../experiments/strata-gfx1151-2026-12-16/prefill.csv) |
| What did exact injection add? | [Matched pairs at 4K, 16K and 64K](../../experiments/qwen4-exact-injection-2026-12-16/#what-changes-for-a-user) · [Per-request data](../../experiments/qwen4-exact-injection-2026-12-16/cases.csv). The 16K pair went from 1,533.3 to 1,674.9 prompt tok/s. Both arms used the same rebuilt executable. |
| What happened through the live endpoint? | [Deployment check](../../experiments/qwen4-exact-injection-2026-12-16/#live-deployment) · [Request hashes and timings](../../experiments/qwen4-exact-injection-2026-12-16/live.json). A synthetic 19,144-token request reached 1,637.3 tok/s. The next request reused 19,149 of 19,170 tokens. |
| What about a real tool call? | [OpenClaw trace](https://github.com/LeoStehlik/openclaw-local-inference-research/blob/main/docs/findings/2026-12-16-strata-qwen4.md). The earlier build read 143,066 tokens cold, then only 403 new tokens after the tool returned. |
| Does that make a better coding agent? | [Scored tasks and engine versions](https://github.com/LeoStehlik/qwen4-vs-qwen3.8-flash-next-coding-bakeoff/blob/main/docs/strata-gfx1151-2026-12-16.md). A throughput measurement cannot answer that question. |

## Verify the three studies

From the repository root, run these offline checks. The first covers the packaged comparison, the second the rejected experiment, and the third the deployed fix.

```sh
python3 experiments/strata-gfx1151-2026-12-16/verify.py
python3 experiments/qwen4-fused-injection-2026-12-16/verify.py
python3 experiments/qwen4-exact-injection-2026-12-16/verify.py
```

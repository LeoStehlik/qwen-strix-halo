# Qwen4 on Strix Halo · 3.66 seconds back at 64K, with identical answers

**16 December 2026 · Skeptikal Techie Strata v0.2.32 · Tiercel · Qwen4-35B-A3B Q8_0 with BF16 PLE**

**The useful part of the speedup survived.** The new HIP kernel cut an average 64K request from 44.55 to 40.89 seconds through the last token. The earlier fusion saved 3.68 seconds on its own pair and changed the answers to several other prompts. This version saved 3.66 seconds on two matched pairs. Timing variation is bigger than that 0.02-second gap.

The important result is the arithmetic. We compared **40,654,080 individual FP32 outputs** against the existing library on real model inputs. Every bit matched. In ordinary fast mode, all 3,925 generated token IDs and all first-token scores across 44 requests matched the deployed controls. That includes the control’s mistakes.

[HIP kernel and guards](https://github.com/LeoStehlik/Strata/blob/7a3dfa8fd1de783b85afa3d22f2a1f1391f9cd49/engine/src/prefill/halo_inject.inc) · [GPU regression test](https://github.com/LeoStehlik/Strata/blob/7a3dfa8fd1de783b85afa3d22f2a1f1391f9cd49/engine/tests/hip/halo_inject_parity.cpp) · [Original experiment](../qwen4-fused-injection-2026-12-16/) · [Request data](cases.csv) · [Verification](verify.py)

**[Download v0.2.32 R2](https://github.com/LeoStehlik/Strata/releases/tag/skeptikal-techie-v0.2.32-gfx1151-r2)** · [Verify the shipped kernel](R2.md) · [Live service](#live-deployment) · The 19K service check reached 1,637 tok/s with identical answers and 99.89% follow-up reuse.

## What changes for a user

| Cold prompt | Pairs | Stock tok/s | Exact tok/s | Gain | Prefill, s | Through last token, s | Seconds saved |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 6 | 1,503.1 | 1,633.7 | +8.69% | 2.725 → 2.507 | 6.712 → 6.491 | 0.222 |
| 16,384 | 2 | 1,533.3 | 1,674.9 | +9.24% | 10.686 → 9.782 | 14.753 → 13.849 | 0.905 |
| 65,536 | 2 | 1,484.4 | 1,618.5 | +9.03% | 44.151 → 40.492 | 44.548 → 40.888 | 3.660 |

Stock means this fork’s deployed arithmetic with the new switch unset. Both timed arms used the **same rebuilt executable**. We checked them against the earlier deployed binary independently. Rates use total freshly read tokens divided by total prefill seconds. The wall clock starts when the prompt goes in, after loading. The last column uses unrounded times.

At 16K the model generated the same 256 tokens at 63.02 and 63.03 tok/s. On the 64K task it returned the same three codes in the same order, in 25 tokens. The immediate follow-up reused 65,560 of 65,586 tokens and took about 0.31 seconds either way. The gain is in reading a cold prompt.

There is one messy result worth keeping. At 6,151 tokens the first exact run took 4.437 seconds against 4.218 on stock. The reverse-order repeat took 3.879 against 4.231. Both answers matched. With two pairs we cannot pin down the cause of the slower run. These edge cases are separate from the table.

## Why the first version changed the answers

Qwen4 computes four injection values for each token, twice per layer over 40 layers. Each value is a dot product of 8,192 BF16 inputs and weights with a float accumulator. At 4,096 tokens that is 16,384 output values per call, repeated 80 times per chunk.

The first experiment used `STRATA_PF_FUSE_INJECT=1`. Its threads sum partial results and combine them across the GPU workgroup. Floating-point addition rounds at each step. A different grouping can therefore produce slightly different values even when the input bits stay the same. The old diagnostic saw an absolute difference up to 0.0001297. On the JADE logistics prompt the fusion repeatedly declined a request where the control began writing SQL.

We traced the reference call with rocprofv3. The deployed hipBLASLt table had no calibrated entry for this four-output shape. Strata fell through to rocBLAS `5.5.0.cd957402`, which selected a `128 × 32 × 16` tile with `GlobalSplitU=3` and a separate `PostGSU3` reduction. Only four of the tile’s 128 output columns were needed. The [trace and probes](micro.json) identify both kernels.

## The arithmetic that mattered

Divide the 8,192 coefficients into 512 consecutive tiles of 16. Deal those tiles to three accumulators in round-robin order. Within each one, accumulate in ascending coefficient order. Two accumulators get 171 tiles, the third gets 170.

```text
s0 takes tiles 0, 3, 6, …, 510
s1 takes tiles 1, 4, 7, …, 511
s2 takes tiles 2, 5, 8, …, 509
result = (s0 + s1) + s2
```

On deterministic BF16 input, the CPU probe compared all 16,384 outputs against the live library.

| Calculation | Values with different bits |
| --- | ---: |
| One sequential accumulator | 16,076 |
| Three splits, `(s0 + s1) + s2` | **0** |
| Three splits, `(s1 + s2) + s0` | 5,051 |
| Three splits, `(s2 + s0) + s1` | 4,993 |

Our kernel assigns three adjacent threads to each token. Each thread reuses the same activation across all four outputs. The three threads preserve the library’s accumulation order and complete the final addition in one workgroup. This avoids computing a wide output tile for a four-column result. The model weights, quantisation, normalisation and sampling settings stay the same.

In a separate instrumented 16K replay, the injection stage fell from **1,092 to 126 ms** across the 16,377 batched tokens. The GPU timeline fell from 10,650 to 9,781 ms. The original fusion charged 28 ms to injection and moved most of that calculation into the preceding write. Use the end-to-end timings above for the actual comparison.

We also tried overlapping injection with the adjacent down projection. In a separate two-operation probe, sequential execution took a median 4.35 ms. The two ways of scheduling a second stream took 5.00 and 4.92 ms. We kept the single stream.

## Did the answers stay the same?

- **Full comparison mode** ran 2,720 projections over the short and long fixtures. All 40,654,080 output values matched bit for bit, including single-row tails and both row strides. The [per-call record](checks.csv) separates these checks from the 28 checks made when fast mode encountered a new shape.
- **Fast mode** matched the control on all 44 requests, with 3,925 identical generated token IDs and 10,926,080 identical first-token scores across those requests. We compared the raw score buffers locally and published their SHA-256 digests. We did not record the logits at every later generation step.
- **SQL behaviour** returned to the original pattern for all five fictitious customer names. JADE and CORAL began the original SQL answers again. AMBER still missed the supplied rows. The [answers and IDs](outputs.json) let you inspect both successes and failures. This establishes parity on these prompts. It does not certify the SQL or establish general model quality.
- **Deliberately broken build** changed only the last addition to `s0 + (s1 + s2)`. The guard caught 3,219 differences among 16,356 values on the first eligible call, disabled the fast path for that GEMM instance and reran the library projection. All five responses and first-score buffers matched stock after recovery. See the [negative control](guard.json).
- **Independent tests** passed 114 GPU cases with 403,584 bitwise comparisons and 1,368 sampled CPU checks. They cover 19 row counts, two strides, cancellation, a wide exponent range and the output boundary. The adjacent FP16 and exact HC-down tests also passed.

## What runs on Tiercel

**Keep the old fusion off.** The [deployed commit](https://github.com/LeoStehlik/Strata/tree/7a3dfa8fd1de783b85afa3d22f2a1f1391f9cd49) adds `STRATA_HALO_Q4_INJECT_EXACT`. Use `2` for qualification, then `1` for serving on this build. Mode 1 compares the first eligible call whenever the chunk length or stride changes. On a mismatch it falls back to the library. It does not compare every subsequent call of the same shape. Unset the variable and restart the worker to return to the original path.

The kernel is restricted to the Halo Qwen4 HIP build, the tested rocBLAS version and BF16 input with the tested dimensions and strides. Other library versions need fresh evidence.

## Live deployment

At **22:03 UTC on 16 December**, Tiercel switched to [the tested build](https://github.com/LeoStehlik/Strata/commit/7a3dfa8fd1de783b85afa3d22f2a1f1391f9cd49). The running binary matches the SHA-256 of the measured B1 worker. The user service loads it at startup. We restarted the service and verified boot settings without rebooting the host. The original build remains available for rollback. The [original archive](https://github.com/LeoStehlik/Strata/releases/tag/skeptikal-techie-v0.2.32-gfx1151) predates this change. [R2](https://github.com/LeoStehlik/Strata/releases/tag/skeptikal-techie-v0.2.32-gfx1151-r2) includes the measured binary with the switch enabled in the Qwen4 launcher.

We sent the same synthetic manifest twice from the Mac mini through OpenClaw’s configured Tiercel endpoint, once on each build. Both runs started with 13 cached tokens, read 19,131 new ones and returned the correct reference on both turns. The test used the provider API directly and sent no Discord messages.

| One matched pair | Previous build | Exact injection |
| --- | ---: | ---: |
| Prefill rate | 1,491.9 tok/s | 1,637.3 tok/s |
| Prefill time | 12.823 s | 11.685 s |
| Time through the last token | 13.001 s | 11.855 s |
| Follow-up cache reuse | 19,149 / 19,170 | 19,149 / 19,170 |
| Follow-up wall time | 0.308 s | 0.845 s |

**Prefill improved 9.7%.** The first follow-up took longer end to end despite similar engine prefill times (173 and 175 ms). Three more follow-ups with slightly different wording took 0.355–0.371 s. This pair does not establish a warm-turn speedup.

The live guard matched all 27,984 FP32 values across three checked shapes. A separate streamed request generated the expected function name and arguments, then answered correctly from a simulated tool result. Real session switching remains a separate test.

[Live measurements and settings](live.json) · [Rebuild the request bodies and verify the hashes](verify.py)

## Release verification

We downloaded the GitHub assets and compared the Qwen4 binary with the running process. We also loaded the compiled HIP kernel directly from the archive and checked it against rocBLAS. The 114 trials matched on all 403,584 FP32 results. These are separate checks from the 40.65 million comparisons above.

A later authenticated request from Tiercel itself read all 19,144 tokens in a cold prompt. The request completed in 12.218 s. Three follow-ups took 252, 257 and 285 ms. All four replies contained the correct reference. See [the download checks and client differences](R2.md) and [four-turn data](r2-live.json) before comparing these with the Mac mini timings.

## How we measured it

Tiercel is a Ryzen AI Max+ 395 with Radeon 8060S (`gfx1151`), 128 GB unified memory, Ubuntu 26.04.1 LTS, Linux 7.0.0-48-generic and amdgpu. We used the performance CPU governor and high GPU power profile, one isolated model worker, a 262,144-token context, 4,096-token chunks, INT8 KV, native INT8 experts, one model pass and three-token MTP. All 10,240 expert slots were resident. ACE Music stayed loaded. The recorded workers reported zero swap-out pages during the experiment.

The order for each timed family was exact, stock, stock, exact. Each arm started a fresh engine, warmed the matrix libraries, loaded the expert cache and answered a short arithmetic prompt. The 4K row pools three different 256-token tasks per worker. The 16K and 64K rows each cover one fixed prompt twice per arm. The second 64K pair also repeated the five boundary prompts and omitted the final SQL variants. Diagnostic runs are excluded from the timing table. These are small, controlled runs on one machine.

The [reproduction guide](REPRODUCE.md) includes the command lines, fixture map, independent probe and guard test. The [offline verifier](verify.py) checks 102 recorded answers across 11 processes against the [previous deployment evidence](../qwen4-fused-injection-2026-12-16/). Those 102 include controls, repeats and diagnostics. The deliberately broken binary is recorded separately.

[Run order and memory](runs.json) · [Stage timings](profiles.json) · [Request data](cases.csv) · [Replay helper](replay.py) · [Integrity hashes](SHA256SUMS)

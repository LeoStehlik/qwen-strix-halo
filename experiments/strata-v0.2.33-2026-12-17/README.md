# Strata v0.2.33 on Strix Halo

17 December 2026 · [Qwen4](../../by-model/qwen4-35b-a3b/) · [Flash-Next](../../by-model/qwen3.8-flash-next/) · [Verify the results](#verify-the-results)

**The biggest saving came after a tool call.** Qwen4 took **3.779 s** to answer when Strata had to read 5,681 tokens again. With the original tool arguments preserved it read **42** and answered in **0.383 s**. Same request, same tool result, same correct answer. That is a 9.88× ratio for this particular follow-up. We got virtually the same speed as yesterday’s build on the raw engine test.

I kept **Qwen4-35B-A3B Q8_0 with BF16 PLE, one pass and MTP depth 3** as Tiercel’s default. It matched every one of R2’s 3,795 generated token IDs across 31 paired requests. Flash-Next keeps the Fateev adapter at two passes for coding. It loads on demand.

[Download both v0.2.33 builds and checksums](https://github.com/LeoStehlik/Strata/releases/tag/skeptikal-techie-v0.2.33-gfx1151) · [Setup and source build guide](https://github.com/LeoStehlik/Strata/blob/skeptikal-techie-v0.2.33-gfx1151/docs/SKEPTIKAL_TECHIE.md) · [What we verified after publication](#checking-the-public-release) · [Previous R2 release](https://github.com/LeoStehlik/Strata/releases/tag/skeptikal-techie-v0.2.32-gfx1151-r2)

## The tool turn

The prompt asks for a dispatch lookup using three arguments, including a Boolean written as `True`. A typical client hands the server JSON on the next turn. It can change the spelling to `true` and change the order of the fields. With this model, a perfectly sensible reserialization can turn a warm request into an almost cold read.

[PR #9857](https://github.com/Niko1221/Strata/pull/9857) remembers the model’s original argument text and order. The server checks the call ID, function and argument values before reusing them. The lookup holds up to 4,096 calls per process. Changing the arguments, losing the ID, eviction or restarting the process can still give you an ordinary render. This lookup cannot restore missing GPU cache entries.

We started four separate authenticated HTTP workers from the Qwen4 package, in **off → on → on → off** order. The first request had the same SHA-256 every time, with 5,766 cold tokens. Each streamed call asked for the same reference, 32 units and an urgent flag. The synthetic tool returned a crate count of 38. We returned the original call ID, sent the result and asked for the number alone. The table covers the **second request**, including its three output tokens.

| UTC worker start | Preserve arguments | Reused / 5,863 | Fresh | Wall time | Answer |
| --- | --- | ---: | ---: | ---: | ---: |
| 00:54:53 | Off | 182 | 5,681 | 3.7881 s | 38 |
| 00:55:17 | On | 5,821 | 42 | 0.3817 s | 38 |
| 00:56:05 | On | 5,821 | 42 | 0.3836 s | 38 |
| 00:56:26 | Off | 182 | 5,681 | 3.7697 s | 38 |

The two means differ by **3.396 s**. Reuse went from 3.10% to 99.28%. No tool execution time is included. This was an intentionally sensitive input. It measures the cost of one broken prefix. It gives no estimate of how often real clients hit this problem. The [HTTP receipts](http.json) keep the turn counters, timings and request hashes.

As a separate check, we took four written forms through both installed templates and tokenizers. The normal control survived in every configuration. The Boolean, object and mixed cases drifted under [the previous Control](tool-render-old.txt) and [the new Control with the feature off](tool-render-off.txt), giving 2/8 exact histories in both. With [the feature on](tool-render-on.txt), 8/8 were token-identical. This tests history rendering without a running model.

## Both requests together

A user also waits for the first request. The tool follow-up alone took 89.9% less time. How much does that save including the cold call? We added the two recorded HTTP durations for each worker before averaging. A real tool's own run time would add to both totals.

| Preserve arguments | First pair | Second pair | Mean for both requests |
| --- | ---: | ---: | ---: |
| Off | 4.4587 + 3.7881 = 8.2468 s | 4.5369 + 3.7697 = 8.3066 s | 8.277 s |
| On | 4.4764 + 0.3817 = 4.8581 s | 4.4984 + 0.3836 = 4.8820 s | 4.870 s |

That saves **3.407 s, or 41.2%**, on these two HTTP requests. All four follow-ups returned 38. The [raw records](http.json) are `q4-off`, `q4-on`, `q4b-on` and `q4b-off` in chronological order. Each pair starts in its own worker, so these are two observations per setting.

## Three changes in both builds

| Upstream work and reviewed head | Setting in the fork | What we verified |
| --- | --- | --- |
| [#9857](https://github.com/Niko1221/Strata/pull/9857) · `774444b88` | `STRATA_TOOL_ARGS_AS_WRITTEN=1` | Both templates, two live model profiles, and a controlled on/off HTTP test on Qwen4. |
| [#10013](https://github.com/Niko1221/Strata/pull/10013) · `096d1db11` | `think_eos_ban=true` | If thinking terminates prematurely, a supported engine with budget left masks stop tokens for one step. At most 16 such steps per answer. Covered by regression fixtures. |
| [#9998](https://github.com/Niko1221/Strata/pull/9998) · `caaf06007` | `reasoning_close_retry=true` | The fallback parser recognizes a server-injected closing marker even with an unmatched backtick. Covered by regression fixtures. |

We verified both live profiles carried the options. The controlled HTTP prompts had thinking off. We have no measured frequency of premature stops, or evidence that either recovery path fired naturally in a live conversation. The raw engine comparison below bypasses this HTTP logic.

The launcher clears inherited `STRATA_*` tuning variables and applies the profile. For an A/B test use `start.py --no-tool-args-as-written`. For a recovery control use `--no-thinking-recovery`. The latter turns off both recovery settings. It leaves the parser correction in the code.

## Which drafter for Qwen4?

Each series used fresh processes in opposite order. The eight requests were a small arithmetic check, three cold 4,096-token prompts, one cold 16,384-token prompt, two follow-ups and a changed prompt. Each of the four long responses stopped at the 256-token cap. Each series generated 1,045 IDs. Rows show the mean sum of eight request times, excluding model load. Rates and accepted/offered counts use the four cold prompts pooled across both repeats. Changed counts compare those four responses with R2.

| Engine and drafter | Series A | Series B | Mean | Prefill tok/s | Decode tok/s | Drafts accepted / offered | Changed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v0.2.32 R2 · MTP 3 | 34.535 s | 34.678 s | 34.606 s | 1,663.6 | 63.8 | 1,034 / 1,494 (69.2%) | 0/4 |
| **v0.2.33 · MTP 3** | **34.521 s** | **34.678 s** | **34.600 s** | **1,662.9** | **63.8** | **1,034 / 1,494 (69.2%)** | **0/4** |
| v0.2.33 · MTP 4 | 34.547 s | 34.573 s | 34.560 s | 1,670.9 | 63.2 | 1,124 / 1,844 (61.0%) | 2/4 |
| v0.2.33 · DFlash2 window 5 | 33.179 s | 33.287 s | 33.233 s | 1,676.0 | 68.2 | 1,128 / 1,868 (60.4%) | 4/4 |

MTP depth 4 saved about 40 ms on the series. That is smaller than the spread of the two depth-3 runs. DFlash2 saved **1.37 s** or about **4%**. It accepted a smaller fraction of a larger number of proposals. All four settings repeated their own outputs exactly. A changed output can be better or worse. These runs establish a speed trade-off and a difference in behavior, with no comparative quality grade. Changing the draft depth is separate from changing the number of loop passes.

### 64K and SQL checks

Only R2 and the selected MTP 3 profile ran the long comparison. Each had two cold 65,536-token reads, in reverse order on the repeat. Both produced the exact 25-token response with `RED-7281`, `BLUE-4137` and `GREEN-6954`. The next request reused 65,560 of 65,586 tokens in all four cases.

| 64K read | Prefill tok/s | Cold wall times | Mean to last token | Warm wall times |
| --- | ---: | --- | ---: | --- |
| R2 | 1,610.6 | 41.0831 / 41.0840 s | 41.0835 s | 0.3103 / 0.3150 s |
| v0.2.33 MTP 3 | 1,617.6 | 40.9368 / 40.8785 s | 40.9077 s | 0.3109 / 0.3102 s |

The difference is about 0.18 s on a 41 s request. The [earlier 3.66 s improvement](../qwen4-exact-injection-2026-12-16/) compared the library with the new exact kernel. Both sides here already have that kernel.

The five SQL prompts each contain 4,096 tokens. We scanned for a `CREATE TABLE` phrase within 384 generated tokens. R2 and MTP 3 both reached it on 4/5, including JADE. Both incorrectly said the AMBER records were missing and stopped after 80 tokens. MTP 4 and DFlash2 reached it on 5/5. Every answer containing that phrase hit the cap. This is a check for a known refusal pattern. We did not execute migrations, grade a patch or rerun the coding bake-off.

In total, the 16 raw workers handled **108 requests**, 1,005,016 input tokens including 430,160 reused tokens, and 15,628 generated IDs. The 31 matched R2 versus v0.2.33 MTP 3 pairs cover two eight-request series, two four-request long runs and seven SQL-series requests. Their **3,795 identical IDs** count one side of the comparison. The other configurations are excluded from that equality claim.

## Live checks on Tiercel

We loaded each service separately. Both rejected unauthenticated model discovery with HTTP 401. Authenticated clients could select the expected model, stream the lookup and get the correct answer. ACE Music Flash was ready before the final switch. We started Flash-Next on demand, ran its checks and restored Qwen4 as the running model and boot default. We checked the enabled state and service starts without rebooting the box.

| Model | Request | Cached / input | New tokens read | Wall time | Result |
| --- | --- | ---: | ---: | ---: | --- |
| Flash-Next two-pass | Long tool request | 0 / 5,860 | 5,860 | 11.0096 s | Three correct arguments |
| Flash-Next two-pass | Tool result | 5,915 / 5,962 | 47 | 1.0225 s | 38 |
| Qwen4 | Cold manifest | 0 / 19,144 | 19,144 | 11.8919 s | 73192 |
| Qwen4 | Follow-up 1 | 19,149 / 19,170 | 21 | 0.2555 s | 73192 |
| Qwen4 | Follow-up 2 | 19,175 / 19,197 | 22 | 0.2443 s | 73192 |
| Qwen4 | Follow-up 3 | 19,202 / 19,226 | 24 | 0.2728 s | 73192 |

The manifest had the same request body hashes as the [R2 live check](../qwen4-exact-injection-2026-12-16/r2-live.json). The new cold read alone took 11.781 s, about **1,625 tok/s**. The live checks used synthetic prompts on the authenticated endpoint. We did not send messages on Discord. Flash-Next also returned 1,141 on the arithmetic check. Its tool result has no disabled-feature control.

### Memory and the rollout

For the isolated Qwen4 runs we paused music inference, used a single slot and restarted the worker for each series. All 10,240 expert slots were resident, all requests reported zero streamed experts, peak sampled GTT was 41,991 MiB and the OS recorded zero pages swapped out across those worker intervals.

The first deployment check stopped and rolled back. The previous Flash-Next package set `STRATA_GDN_CHUNKED=1` but the service deliberately cleared it. The [older measurements](../../docs/STRATA-PERFORMANCE-2026-11-07.md) found a change in summation order without a speed advantage. The new package leaves the setting unset. We checked the corrected package and repeated the switch with ACE Music active.

[The switch trace](switch.csv) covers 01:00:14–01:04:17 UTC. Flash-Next first appeared active at 01:02:01, and Qwen4 at 01:02:37 after the switch back at 01:02:19. Free capacity measured by MemAvailable bottomed at 12,033 MiB. System swap use went from 785 MiB to a peak of 1,329 MiB and settled at 578 MiB. The host wrote 202,800 pages to swap over the interval. These are host counters, including other jobs. There is real pressure during the switch. This short run cannot establish a leak or long-term stability.

## Build and evidence

- **Target** · Ubuntu 26.04.1, Linux 7.0.0-48-generic, amdgpu, Ryzen AI Max+ 395, Radeon 8060S `gfx1151`, 128 GB unified memory. ROCm 7.14.1 SDK, HIP libraries and tuning as pinned in the build guide. CPU governor read `performance` at audit time. We did not measure power or change the power limit.
- **Source** · The fork incorporates [upstream v0.2.33](https://github.com/Niko1221/Strata/tree/4f07a6b1821ddb9f367ed113d68341d7761b1ceb) and the three PR heads by ancestry. Both HIP executables were built from `b4bd0fcae4d0f794a1887889ebec1cac7da0a0e9`. Both use Control `0226ef00085f01da7c6fcedd4830aeced7681c6e`. The later package commit `c40f3a3cb7108eceb4e03d9015995f737737f17a` holds the final guide, tests and packaging. Tag name `skeptikal-techie-v0.2.33-gfx1151`. Each engine prints `0.1.83`. Check the hash and geometry as well. The archive builds link to the same external HIP library bundle as R2. We reused the installed libraries and did not download the upstream runtime archive again.
- **Qwen4** · Q8_0 trunk, separate BF16 per-layer embeddings, 262,144 context, one pass, INT8 KV, 4,096-token prefill, 15 pool workers and 2,048 MiB conversation cache. MTP uses a 0.5 minimum probability. DFlash2 uses a 0.35 confidence threshold, no drafter fallback and [this pinned source](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/e2d573467f835d61d460885e34eb2b0fdd52f187). See [input sizes and hashes](../qwen4-fused-injection-2026-12-16/setup.json) and [resolved arguments](profiles.json).
- **Flash-Next** · UD-Q4_K_XL, Fateev HIP loop adapter at T2, 210 hooks, tuned DFlash2 window 8 with confidence 0.35, 16,384-token prefill, INT8 KV and 262,144 context. The packaged recipe is text-only. Tiercel also has local vision files. We did not retest image input.
- **GPU checks** · 3/3 Qwen4 tests passed, including 114 trials comparing 403,584 FP32 values bit for bit plus 1,368 CPU samples. Runtime guards checked a further 589,152 intermediate values across the raw workers with zero differences. Flash-Next passed 24/24 focused tests and both reference probes with the real adapter. T3 ran only in the adapter probe.
- **Software checks** · [Test counts and exclusions](checks.json). We corrected hardware-sensitive test fixtures and a test assuming two Unix commands always have different machine code. Unmodified upstream reproduced those failures on this host. We verified the fallback path and the explicit AMD routes. No CUDA, macOS or Windows certification is implied.

## Checking the public release

[Skeptikal Techie Strata v0.2.33](https://github.com/LeoStehlik/Strata/releases/tag/skeptikal-techie-v0.2.33-gfx1151) was published on 17 December 2026 at 12:32 UTC. Its annotated tag points to [`c40f3a3cb`](https://github.com/LeoStehlik/Strata/commit/c40f3a3cb7108eceb4e03d9015995f737737f17a). The [release metadata](public-release.json) records the asset URLs, byte counts and GitHub digests. The [deployment record](deployment.json) pins the archives and the executables inside them.

We downloaded all three public files without signing in. Both archives matched the checksums. Every one of the 1,194 internal checksums per build passed. Both binaries reported `strata 0.1.83` and matched their respective serving records. We also compared the Qwen4 binary directly with the running process.

From each public archive we ran [the argument rendering check](tool_render.py) on both installed tokenizers. Both downloads reproduced [2/8 exact histories with preservation off](tool-render-off.txt) and [8/8 with it on](tool-render-on.txt). This checks the published code without repeating the timed inference experiment.

We also ran the exact injection kernel **from the public Qwen4 download** on the Radeon 8060S. We repeated the 114 synthetic trials above, using the [same host program as R2](../qwen4-exact-injection-2026-12-16/r2-gpu.cpp). All 403,584 FP32 results matched rocBLAS bit for bit and all 1,368 CPU samples passed. These are intermediate values. The separate 3,795 count above measures generated token IDs.

The Qwen4 injection module’s file hash changed between R2 and v0.2.33. Only symbol, string and hash tables differed. Both modules had the same 8,452 bytes of GPU instructions in `.text` (SHA-256 `f64fbd0fd1f420d74d0ec4166281d1fccf72c53cc2551cf622d6f8fa73c6c62c`). The verifier pins v0.2.33’s own module hash.

## Verify the results

From the repository root, with Python 3.10 or later and no model weights, check the frozen records and sums.

```bash
d=experiments/strata-v0.2.33-2026-12-17
python3 -B "$d/verify.py"
(cd "$d" && sha256sum --check SHA256SUMS)
```

The verifier prints the four fresh-token counts, the 9.88× follow-up ratio and the 41.2% saving across the two HTTP requests. It uses the frozen logs. See [REPLAY.md](REPLAY.md) for a fresh hardware run.

If you have both archives, run `python3 -B "$d/verify.py" --archives /path/to/archives`. It checks the public release metadata, both tarball digests, the optional downloaded `SHA256SUMS`, each `BUILD.json`, the embedded executables against the [serving records](deployment.json) and the Qwen4 injection module. These checks run on CPU.

To run the injection kernel itself, use an idle `gfx1151` GPU with the [pinned runtime](https://github.com/LeoStehlik/Strata/blob/skeptikal-techie-v0.2.33-gfx1151/docs/SKEPTIKAL_TECHIE.md#runtime). Set `ROCM_PATH` to the SDK, `RUNTIME` to the directory containing the runtime libraries and `ARCHIVES` to the download directory. We used GCC 15 and rocBLAS `5.5.0.cd957402`. The probe runs without weights or a server.

```bash
g++ -O3 -std=c++17 -mfma -D__HIP_PLATFORM_AMD__ \
  -I"$ROCM_PATH/include" experiments/qwen4-exact-injection-2026-12-16/r2-gpu.cpp \
  -L"$ROCM_PATH/lib" -lamdhip64 -lrocblas -o injection-probe
LD_LIBRARY_PATH="$RUNTIME:$ROCM_PATH/lib:$ROCM_PATH/lib/rocm_sysdeps/lib" \
  python3 -B "$d/verify.py" --archives "$ARCHIVES" --gpu-check ./injection-probe
```

[Request timings and draft counters](requests.csv) · [Generated IDs and decoded synthetic output](outputs.json) · [Worker telemetry and guard checks](runs.json) · [HTTP receipts](http.json) · [Model switch](switch.csv)

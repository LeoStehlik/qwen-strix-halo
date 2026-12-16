# Qwen4 on Tiercel · Closing the prefill gap
16 December 2026 UTC · Ryzen AI Max+ 395 · Radeon 8060S (gfx1151) · 128 GB unified memory · Linux

**Halo fast + native INT8 reached 1,537 tokens/s across two cold runs of one 16,384-token prompt**, 30.6% above the earlier Vulkan repeat. Mean time to return 256 generated tokens fell from 17.71 to 14.73 seconds. Decode alone measured 62.9 tokens/s versus Vulkan’s 68.3. The speed result applies to this workload. A longer generated answer or a warm prefix changes the trade-off.

## Full runs
Rates are tokens/s. The 4K columns combine three independent prompts, dividing total token count by total engine time. The 16K columns cover one cold prompt in each run, with zero prefix reuse. PP measures prompt processing. Wall time includes generation. Output was capped at 256 tokens. All 16K runs returned 256. On the third 4K prompt Vulkan stopped at 169 and the three-switch profile stopped at 14. The generation timings include the effect of draft acceptance on each reply.

| Profile | 4K PP | 4K gen | 16K PP | 16K gen | 16K PP s | 16K wall s | Warm s | Avail GiB¹ | Swap MiB¹ | Checks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Strata before patches | 529.1 | 55.0 | 489.0 | 50.7 | 33.504 | 38.561 | 0.371 | 60.0 | 0.0 | 4/4 |
| Strata patched reference | 722.6 | 62.2 | 723.6 | 58.7 | 22.641 | 27.007 | 0.327 | 61.5 | 0.0 | 4/4 |
| llama.cpp Vulkan | 1183.5 | 73.0 | 1176.3 | 68.3 | 13.928 | 17.712 | 0.47 | 14.3 | 12.1 | 4/4 |
| Halo fast A | 1436.5 | 67.9 | 1471.0 | 61.2 | 11.138 | 15.328 | 0.309 | 61.7 | 0.0 | 4/4 |
| Halo fast B | 1427.9 | 67.9 | 1478.6 | 61.2 | 11.081 | 15.270 | 0.309 | 61.8 | 0.0 | 4/4 |
| Halo fast, FP16 KV | 1370.3 | 70.0 | 1400.2 | 61.6 | 11.701 | 15.865 | 0.311 | 58.9 | 0.0 | 4/4 |
| Three prompt switches | 1437.7 | 61.4 | 1467.5 | 60.0 | 11.165 | 15.440 | 0.328 | 61.4 | 0.0 | 4/4 |
| Halo fast + native INT8 A | 1505.2 | 64.3 | 1540.5 | 63.0 | 10.636 | 14.707 | 0.309 | 61.6 | 0.0 | 4/4 |
| Halo fast + native INT8 B | 1492.9 | 64.3 | 1532.9 | 62.9 | 10.688 | 14.762 | 0.308 | 61.7 | 0.0 | 4/4 |

¹ Lowest system MemAvailable in one-second samples and total host swap writes during each run, including model load. Linux counts reclaimable file-backed pages as available. These are host observations. They cannot establish a leak or predict a day of continuous use. Warm time covers a six-token validation-code reply after the 16K request.

The two 4K prompts with 256-token replies on both engines averaged 6.79 s on the highlighted profile versus 6.94 s on Vulkan. These are averages of equal output lengths, with different content. At 16K the mean prefill saving was 3.27 s, which outweighed the extra generation time. The follow-up reused 16,639 of 16,665 input tokens on both engines. For the winner both runs returned the correct code in about 0.31 s. The warm comparison also includes the difference between HTTP and the local Strata protocol.

## What changed
The original Qwen4 Linux launch kept the Halo exact preset and packed Q8 in place. Flash-Next already explicitly enables matrix multiplication, attention, the hyper-connection up projection and other tuned kernels on this host. In the Qwen4 build, Halo fast enables a wider set automatically. Q4 in the Halo switch names identifies the Qwen4 architecture. The trunk weights are Q8_0 and the engram table stays BF16 throughout.

The stage table uses separate, instrumented runs, each with a 32-token reply limit. The stage times are GPU milliseconds for the 16,377-token batched portion of a 16,384-token request. PP includes the remaining tokens and engine overhead. Instrumentation affects timing. Use the full runs for serving speed.

| Profile | 16K PP | GDN | QSA proj | QSA attn | HC | Experts + combine | PLE | Other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Patched reference | 711.5 | 8462 | 2088 | 2719 | 4702 | 2923 | 205 | 1756 |
| Attention only | 775.3 | 8344 | 1996 | 1075 | 4689 | 2920 | 204 | 1738 |
| GEMM only | 1159.2 | 2029 | 369 | 2674 | 4753 | 2866 | 89 | 1215 |
| iGPU prompt set | 1481.4 | 2024 | 326 | 770 | 3696 | 2877 | 93 | 1132 |
| Halo fast | 1418.6 | 1879 | 330 | 788 | 3662 | 3505 | 93 | 1151 |
| Halo fast + native INT8 | 1513.7 | 1822 | 329 | 778 | 3653 | 2889 | 89 | 1131 |

GDN includes the projections, convolution, gates, recurrence and output projection. QSA is the attention path. HC collects the hyper-connection reads, mixing and writes. The expert column combines grouping, gathering, dequantization, gate/up computation and the combine operation. Other includes the shared expert, router and selection. These stage totals localise the savings. They do not measure Vulkan kernel times.

On the same reference engine, enabling only STRATA_PF_GEMM raised 16K prefill from 711.5 to 1159.2 tokens/s. Attention alone reached 775.3. The dense projection switch selects an FP16 matrix-core kernel when eligible and enables an existing padded layout for suitable dimensions. This lets the GPU reuse blocks of weights across many input tokens. It changes floating-point summation order. The model still reads the same BF16 PLE file.

In Halo fast, disabling fused experts sent all 40 layers through the native INT8 prompt expert path. In this profile the expert and combine stages took 2,889 ms versus 3,505 ms with fusion. All 10,240 experts fit in memory in both cases. This result is specific to Q8_0 on this build. Flash-Next uses different expert formats.

## Output checks and precision
**One fast configuration failed a basic behaviour check.** The three-switch profile refused a benign request to design a SQL schema and migration plan after 14 tokens. Its four fixed-answer checks still passed. The two full Halo fast runs started a schema, as did both fast runs with native INT8 experts. The earlier Vulkan reply stopped after a plan. The reference began writing SQL. No schema was executed or scored. A faster response is only useful if it does the work.

Each complete run checked two arithmetic answers (1,141 and 531) and recall of two validation codes (82047 and 82050) after long prompts. The two Halo fast repeats produced identical output token sequences on 8/8 requests. For the highlighted profile the repeats matched on 8/8. The highlighted profile and the earlier Strata reference matched on 4/8. Greedy generations can diverge when a different kernel changes the order of arithmetic. The four open-ended samples had a 256-token limit for timing and carry no task-quality score.

For the same cold prompts we collected the vocabulary scores for the first generated token. The table shows how often the top token stayed the same and the shift of the distribution relative to the patched reference. Lower KL means closer to the reference. These prompts admit multiple valid openings. This comparison checks numerical drift only. No fixed acceptance threshold or coding verdict follows from it.

| Run | Top token matches | Mean KL (nats) | Max KL (nats) |
| --- | ---: | ---: | ---: |
| GEMM only | 0/2 | 0.209501 | 0.277562 |
| iGPU prompt set | 0/2 | 0.235845 | 0.284258 |
| Three prompt switches | 0/4 | 0.219190 | 0.283822 |
| Halo fast B | 0/4 | 0.307902 | 0.771351 |
| Halo fast, FP16 KV | 1/4 | 0.303191 | 0.829865 |
| Halo fast + native INT8 A | 0/4 | 0.223349 | 0.333112 |
| Halo fast + native INT8 B | 0/4 | 0.223349 | 0.333112 |

The reference run with diagnostics reproduced the first eight tokens of each earlier reference answer. The two native INT8 fast runs agreed on all 1,045 generated token IDs and their four first-token distributions matched. Compared with the reference, the winning profile chose a different opening token for every free-text prompt. We selected this profile for interactive use. The earlier coding scores belong to other engines.

## Configuration and reproduction
Tiercel v0.2.32 fork at 40a9f8be2, Strata engine 0.1.81, HIP gfx1151, q4_lite. The [exact Qwen4 source](https://github.com/LeoStehlik/Strata/tree/ee501b6caa2d9d02cfa23518ff9358db252b082d) includes [attention PR 9012](https://github.com/Niko1221/Strata/pull/9012) and [in-place packing PR 9013](https://github.com/Niko1221/Strata/pull/9013). Both are compiled in, but Halo fast leaves in-place packing off. These experiments switch kernels on the same candidate binary. See the [architecture defaults](https://github.com/Niko1221/Strata/blob/v0.2.32/engine/src/core/arch_defaults.cpp) and the [dense projection code](https://github.com/Niko1221/Strata/blob/v0.2.32/engine/src/prefill/gemm.cu).

All Strata runs used a 4,096 prefill chunk, one slot, a 262,144 context limit, greedy generation and three-token MTP. The native Q8 trunk was prepared from the Q8_0 shard, including 303 small compatibility tensors converted with rounding. The BF16 PLE file was memory mapped. Strata used a native Q8 draft and INT8 KV except for the FP16 KV check. The earlier patched llama.cpp Vulkan repeat on this host had FP16 KV and its Q4 draft. The token IDs supplied to cold prompts were identical. Follow-ups include each engine’s own prior answer. Strata used its stdin/stdout protocol and Vulkan a loopback HTTP endpoint. The earlier baselines were measured separately. No interleaved Vulkan rerun was performed during this sweep.

The [release launcher](https://github.com/LeoStehlik/Strata/blob/skeptikal-techie-v0.2.32-gfx1151/docs/SKEPTIKAL_TECHIE.md) packages the fast-int8 profile. It clears inherited Strata kernel switches. For a comparison run, use [the replay script](replay.py) in a separate process. The table shows each experiment relative to the same candidate, with STRATA_HALO_Q4=1 throughout.

| Launcher profile | Settings |
| --- | ---: |
| reference | STRATA_HALO_Q4_EXACT=1, STRATA_Q8_PACKED=1, STRATA_Q8_INPLACE=1 |
| lean | reference plus STRATA_PF_GEMM=1, STRATA_HIP_WMMA=1, STRATA_HC_UPMIX=1 |
| fast | STRATA_HALO_Q4_EXACT=0 with packing overrides unset |
| fast-int8 | fast plus STRATA_PF_FUSED=0 |

The iGPU prompt set diagnostic adds STRATA_IGPU_PROMPT_SET=1 to the reference, enabling five prompt switches. Explicit prompt switches can alter answers even when the Halo exact preset remains selected. The full runs had stage profiling off. Most runs also wrote the first-token scores to disk, about one megabyte per request. The first Halo fast run omitted this diagnostic. The CSV lists the input, reuse, time, output count and token digest of every request. It also labels instrumented and reduced-output runs separately.

Checksums (SHA-256)
~~~
617b09255ea12ffed58e653b1beb54d10f608ac5cc45b9f604f5cd40ed75f3df  cases.json
aba2afb7fc9072a607ca75c715690cca441b1bf6cb7bf51effa662decdf21250  prbuild/strata
2986789890ea3de1ec086cdcfdeefccd55f95b71e140f127d080b074de1f8050  9012.diff
d910b63ea85e07dc009044e77b0cb205d7ff9c5b07e9fc9cd64ef021098293ba  9013.diff
~~~

## Flash-Next restore immediately after this phase

Qwen3.8 Flash-Next loaded its two-pass adapter and filled 22,931 expert slots in 96.9 seconds. The authenticated endpoint returned the expected 1,141 at 00:20:54 UTC. ACE Music Flash remained active. This restoration took place before the subsequent [Qwen4 deployment](README.md).

The system swap-out counter held steady through both winning Qwen4 runs. Between the end of the final Qwen4 run and the Flash-Next health check it rose by 419,603 pages of 4 KiB (1.60 GiB written), then remained flat for at least 27 seconds. Occupied swap increased from 445 MiB to about 1.84 GiB. This isolates a period of pressure during startup. The counters cover the whole host and do not identify a leaking process.

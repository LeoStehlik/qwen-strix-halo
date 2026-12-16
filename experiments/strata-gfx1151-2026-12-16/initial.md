# Qwen4 Q8_0 and BF16 PLE on Tiercel

15 December 2026 UTC · AMD Ryzen AI Max+ 395 · Radeon 8060S · Linux · 128 GB unified memory

**Phase 1, before the kernel sweep.** This report describes the original comparison. The [subsequent sweep](prefill.md) changed the ranking for cold prefill. Vulkan completed the cold 16K request in 17.71 s versus 27.01 s for patched Strata. The same correct short follow-up took 0.470 s on Vulkan and 0.327 s on patched Strata. The tests use synthetic logistics records and measure serving performance only.

The patched profile raised 16K prefill from 489 to 724 tokens/s and decode from 50.7 to 58.7 tokens/s against the quiet baseline. All 1,045 generated token IDs matched across the four Strata runs. Switching in-place packing on removed a 1,275 MiB duplicate allocation with negligible effect on throughput. A build containing only the attention patch would be needed to isolate its contribution.

## Throughput and memory

The first run of each engine overlapped the candidate build. Use the repeats for comparison. Each 4K rate divides total tokens by the respective total engine time for three independent 4,096-token inputs. The 16K columns cover one 16,384-token input per run. Rates are tokens per second. Wall time includes generation. Memory is the lowest system-wide MemAvailable sample in GiB. Swap is system-wide pages written, converted to MiB. Both include loading and shutdown.

| Run | 4K prefill | 4K decode | 16K prefill | 16K decode | 16K wall (s) | Available GiB | Swap out MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Strata, first run | 515.0 | 54.4 | 476.7 | 50.1 | 39.49 | 58.7 | 0.0 |
| Vulkan, first run | 1170.4 | 72.3 | 1173.7 | 67.7 | 17.78 | 13.1 | 202.1 |
| Strata, both PRs, in-place on | 722.6 | 62.2 | 723.6 | 58.7 | 27.01 | 61.5 | 0.0 |
| Strata, both PRs, in-place off | 723.9 | 62.2 | 724.4 | 58.7 | 26.99 | 60.1 | 0.0 |
| Vulkan, repeat | 1183.5 | 73.0 | 1176.3 | 68.3 | 17.71 | 14.3 | 12.1 |
| Strata, repeat | 529.1 | 55.0 | 489.0 | 50.7 | 38.56 | 60.0 | 0.0 |

## Follow-up and validity checks

| Run | Reused after 4K | Seconds | Reused after 16K | Seconds | Correct | Same output IDs as first Strata run |
|---|---:|---:|---:|---:|---:|---:|
| Strata, first run | 4,351/4,377 | 0.367 | 16,639/16,665 | 0.374 | 4/4 | 8/8 |
| Vulkan, first run | 4,351/4,377 | 0.283 | 16,639/16,665 | 0.493 | 4/4 | 4/8 |
| Strata, both PRs, in-place on | 4,351/4,377 | 0.321 | 16,639/16,665 | 0.327 | 4/4 | 8/8 |
| Strata, both PRs, in-place off | 4,351/4,377 | 0.321 | 16,639/16,665 | 0.327 | 4/4 | 8/8 |
| Vulkan, repeat | 4,351/4,377 | 0.276 | 16,639/16,665 | 0.470 | 4/4 | 4/8 |
| Strata, repeat | 4,351/4,377 | 0.361 | 16,639/16,665 | 0.371 | 4/4 | 8/8 |

Four exact-answer checks cover arithmetic, two validation codes from the first line of long inputs, and a fresh arithmetic prompt after the long session. The other four prompts generate free text. Equality counts exact output token sequences, including stop tokens. A difference on a free-text answer does not indicate a quality failure.

## Method and limitations

- The 38.23 GB Q8_0 first shard supplied 40 trunk layers and the MTP layer. Both engines used the same 40.96 GB BF16 engram table. Strata split merged tensors, retained native Q8 experts and converted 303 smaller tensors with rounding. All 10,240 experts fit. The BF16 table used mmap on Strata. Linux can reclaim file-backed pages. Vulkan held about 39 GiB of anonymous resident memory during the first run.
- Single-pass, 262,144 configured context, greedy sampling, one slot and three-token MTP. Strata used HIP 0.1.81 from the Tiercel v0.2.32 fork at 40a9f8be2, q4_lite geometry, Halo exact mode, INT8 KV and a native Q8 MTP pack. The patched llama.cpp Vulkan profile used FP16 KV and its existing Q4_0 draft settings. These are operational profiles with different precision and cache policies.
- Cold inputs use identical token IDs across engines. Each follow-up appends a question to that engine’s own reply. Strata ran through its local line protocol and Vulkan through a loopback completion API. The common output limit was 256. Vulkan stopped after 169 tokens on the third 4K input in both runs. The 16K run generated 256 tokens for every engine. The token counts are in the CSV.
- [PR #9012](https://github.com/Niko1221/Strata/pull/9012) separates INT8 and FP8 attention kernels. [PR #9013](https://github.com/Niko1221/Strata/pull/9013) enables HIP in-place packing. The candidate contains both diffs. The toggle separates the effect of enabling in-place packing. Each toggle has one full pass. Small differences need repeated interleaved controls.
- This is a short serving experiment. It cannot establish a leak, day-long stability, quality equivalence or performance at the full context limit. Swap activity elsewhere on the host counts too. ACE Music Flash remained running.

## Flash-Next restore immediately after this phase

After the benchmark, Flash-Next two-pass was restored and passed an authenticated arithmetic check. During that separate restart, the system swap-out counter rose by 66,566 pages (260 MiB on this host), then held steady through the check. Startup pressure can also occur with Strata. The short Qwen4 runs offer no proof of a Vulkan leak.

## Binary and patch SHA-256

~~~
aba2afb7fc9072a607ca75c715690cca441b1bf6cb7bf51effa662decdf21250  prbuild/strata
a06eb4c1e32f90f97994e923005df51bb304a622b23912041d40061f7c49bdb8  build/strata
2986789890ea3de1ec086cdcfdeefccd55f95b71e140f127d080b074de1f8050  9012.diff
d910b63ea85e07dc009044e77b0cb205d7ff9c5b07e9fc9cd64ef021098293ba  9013.diff
~~~

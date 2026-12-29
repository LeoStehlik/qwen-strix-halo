# Qwen4 2026.12.4 on Strix Halo

**29 December 2026 · Skeptikal Techie**

At 128K, upstream Strata read the prompt in **66.07 seconds**, our release in **68.48 seconds** and Gufo in **39.71 seconds**. Upstream closed 2.41 seconds of a 28.77-second gap. We are keeping our single-pass Strata implementation and working on the time it takes to read new text.

[Download 2026.12.4](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/v2026.12.4) · [Install and rebuild](https://github.com/LeoStehlik/skeptikal-strata/blob/v2026.12.4/docs/QWEN4_PREFILL.md) · [Original experiment](README.md) · [Recompute this comparison](recheck.py)

## Three workers on one machine

Qwen4-35B-A3B Q8_0 and BF16 PLE on a Ryzen AI Max+ 395 with 128 GB. The columns give prompt tokens per second. Each rate divides the token count by the mean of two cold prompt reads. All three workers had the model loaded, shared the same input token hashes and reported zero reused tokens on these reads.

| Tokens | Our 2026.12.3 | Our 2026.12.4 | Upstream 0.2.45 | Gufo 0.45.0 | Gufo lead over 2026.12.4 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,031 | 1,093.8 | 1,330.0 | 1,522.0 | 2,514.3 | 0.365 s |
| 4,096 | 1,520.6 | 1,963.3 | 2,057.5 | 3,364.1 | 0.869 s |
| 8,192 | 1,689.4 | 1,971.6 | 2,067.5 | 3,443.1 | 1.776 s |
| 32,768 | 1,760.3 | **2,043.8** | 2,134.7 | 3,468.1 | 6.584 s |
| 131,072 | 1,652.5 | **1,914.2** | 1,983.9 | 3,301.0 | 28.769 s |

[Niko’s published table](https://github.com/Niko1221/Strata/releases/tag/v0.2.45) gives 2,271 tok/s at 32K and 2,184 at 128K on a Strix Halo using GSQ-RCO Q4_K_S. We ran the upstream HIP Halo executable with our Q8_0 input files to control that variable. We did not import its changes into this release.

The two Strata workers returned the same short ticket IDs on all ten cold source requests. Their first-score hashes differed on all ten. The unrelated cache-clearing requests are excluded from that answer comparison. It is possible to reach the same answer by different arithmetic. See the [earlier weight audit](README.md#the-same-input-weights-still-allow-different-maths) for the differences between Strata and Gufo. Source tensors and input token IDs match. Packed representations, kernels, cache handling, generation and timing boundaries can differ. The upstream runs came last. The small sample and run order limit fine comparisons.

## What we kept and what we measured

The `overlapA` and `overlapB` worker in [the study](README.md) is the default in 2026.12.4. The Q8 expert and BF16 gate kernels account for most of our speedup. The extra stream overlaps independent projections. Across 131 paired calls, including 55 one-token spacers, the 2026.12.3 and 2026.12.4 workers matched on first-score hashes, all 442 generated token IDs, 366 log probability rows and reuse counts.

| Component | SHA-256 |
| --- | --- |
| [2026.12.4 Linux archive](https://github.com/LeoStehlik/skeptikal-strata/releases/download/v2026.12.4/skeptikal-strata-v2026.12.4-gfx1151-qwen4-q8-bf16.tar.gz) | `15124d7cc7a3afa8b5c63614e4e5d7c2c189aad5a198888485532f311d8ec1b4` |
| Measured, packaged, rebuilt and running Qwen4 worker | `4b473d30278a6ac3eaf65b43e09cbb3a14c64bd48883d46e3ec1288b655e91e0` |
| [Upstream Linux HIP Halo archive](https://github.com/Niko1221/Strata/releases/download/v0.2.45/strata-q4-lite-0.1.97-linux-x86_64-hip-halo.tar.gz) | `514b5f1f2ef7cb632bd5278ed1eac63aa9ee49591188c10a29423a3c0e7dcc8a` |
| Upstream engine 0.1.97 | `46d9c664db5ada5760fdc0eff3b14dabbb64a4fc3636632484419b74d8b6efd7` |

**Runtime qualification.** On this machine the upstream executable exited with a segmentation fault before it was ready with its bundled libraries, including on `--help`. We ran the unmodified upstream executable with our working ROCm 7.14.1 library directory first on the loader path. This tests that worker with our runtime. The failing combination was never timed.

For reproduction, follow the [input and runtime recipe](REPLAY.md). Use `emit.py` with `overlapA` for the five alternating source and spacer requests on each fresh process. For upstream use the binary above with the arguments and environment in [upstream.json](upstream.json), restoring local paths, the same tuning file and first-score dump setting. We kept both Strata workers at MTP depth 3, 262,144 context, 4,096-token chunks, prompt warmup off and parking disabled for the cold test. They each loaded all 10,240 experts. The engine-specific switches differ. The published Qwen4 release is the single-pass fork with its checked arithmetic and replay. No two-pass adapter is used.

## What a return can save

We exercised the installed package through the serving proxy using synthetic label lookups. The proxy had one active worker, six prompt checkpoints, four parked slots and an 8 GiB parking budget. The test did not send messages to Discord. These are individual requests, measured at the client including generation. The [13 timing rows](picker.json) also include one two-colour vision check through the separately installed helper.

| Sequence | Input tokens | Reused | Read | Worker prefill | End to end |
| --- | ---: | ---: | ---: | ---: | ---: |
| A, fresh | 2,649 | 0 | 2,649 | 1.760 s | 2.028 s |
| A, same request | 2,649 | 2,625 | 24 | 0.221 s | 0.488 s |
| A, same request after B | 2,649 | 2,625 | 24 | 0.247 s | 0.514 s |
| A, added another user turn | 2,695 | 0 | 2,695 | 1.879 s | 2.180 s |

All four answers matched the intended labels. We also saw full reads on the changed 8,113- and 8,649-token prompts. A parked entry alone cannot guarantee reuse. The rendered prefix and the saved prefill order must both be compatible. OpenClaw decides which messages to send. The inference worker can only check the resulting inputs. These tests do not isolate which condition rejected each changed turn, or measure Gufo on the same traffic.

## Where to go next

On the separate 8K [GPU timeline](windows.json), 5,848 of the 5,874 intervals with no active grid kernel lasted less than 0.1 ms. The median was 2.565 microseconds. The largest interval of 90.139 ms followed a normalization kernel near the start. The intervals totalled **166.078 ms of 4,169.775 ms**. They include possible copies, waits and library setup. They are inside the measured computation. The trace alone cannot identify the cause of the longest gap.

G++ 15.2 compiled the host C++ at `-O3`. ROCm Clang 23 compiled the HIP units. A useful host-compiler comparison would keep those HIP objects fixed, change only the host C++ objects, reverse the run order and compare scores and wall time. Eliminating the 166 ms of gaps alone would leave almost two seconds between our traced 8K path and Gufo's. Dense projections and the hyper-connection read and write operations deserve profiling first.

Run `python3 -ISB verify.py` for the original study and file checksums and `python3 -ISB recheck.py` for the matched upstream, trace and served request comparisons. The [tagged release verifier](https://github.com/LeoStehlik/skeptikal-strata/blob/v2026.12.4/tools/tiercel/qwen4_prefill.py) also checks an extracted package against the measured worker.

# All 10,240 experts fit. Why does Gufo still read Qwen4 faster?

**29 December 2026 · Skeptikal Techie · One AMD Strix Halo · Qwen4-35B-A3B Q8_0 and BF16 PLE · Single pass**

On a cold 131,072-token read, Skeptikal Strata 2026.12.3 took **79.32 s**. Two new HIP kernels brought that to **69.84 s**. Running independent work on a second GPU queue brought it to **68.48 s**. Gufo 0.45.0 still finished in **39.71 s**.

All 10,240 routed experts were in Strata's GPU cache before we started the clock. We also built a path that skips the usual walk through groups of 16 experts. It cut the number of routed matrix launches by 93.5% in an 8K trace. At 32K it saved **0.17 seconds**. The most useful change was how the GPU performed each product.

[Reproduce the experiment](REPLAY.md) · [Check the numbers offline](verify.py) · [HIP kernels](qwen4-prefill.patch) · [Second queue](side.patch) · [Resident experts](resident.patch)

**[Release follow-up](RELEASE.md)** · The combined worker is now the default in 2026.12.4. We checked upstream v0.2.45 with the same Q8_0 weights and measured returns through the serving proxy.

## What the user waits for

Cold prompt processing in seconds. Each cell is the mean of two first reads at that length. Throughput divides tokens by mean time. All prompts used the same token IDs across engines, with zero prefix reuse. These are native worker and HTTP server prompt timings. They exclude loading and generation. They say nothing about decode speed.

| Input tokens | 2026.12.3 | New kernels | Kernels + overlap | Gufo 0.45.0 | Saved vs release |
|---:|---:|---:|---:|---:|---:|
| 1,031 | 0.943 | 0.779 | 0.775 | 0.410 | 0.167 |
| 4,096 | 2.694 | 2.112 | 2.086 | 1.218 | 0.607 |
| 8,192 | 4.849 | 4.209 | 4.155 | 2.379 | 0.694 |
| 32,768 | 18.615 | 16.360 | 16.033 | 9.448 | 2.583 |
| 131,072 | 79.317 | 69.843 | 68.475 | 39.706 | 10.842 |

| Input tokens | Release tok/s | Kernels tok/s | Kernels + overlap tok/s | Gufo tok/s | Remaining gap tok/s |
|---:|---:|---:|---:|---:|---:|
| 8,192 | 1,689.4 | 1,946.3 | 1,971.6 | 3,443.1 | 1,471.5 |
| 32,768 | 1,760.3 | 2,002.9 | 2,043.8 | 3,468.1 | 1,424.3 |
| 131,072 | 1,652.5 | 1,876.7 | 1,914.2 | 3,301.0 | 1,386.9 |

The 128K prototype gained **15.83% throughput** and took **13.67% less time**. The individual reads were 79.451 and 79.184 seconds for the release, 70.082 and 69.603 for the new kernels, then 68.242 and 68.708 with overlap. That last step saved about 1.37 seconds on average. Gufo's remaining lead was 28.77 seconds. At 32K the corresponding savings were 2.25 seconds from the kernels and 0.33 seconds from overlap.

The first requests at 1K and 4K include bring-up and per-shape checks. We kept both readings. Two observations per length on one machine cannot predict every workload or establish a precise percentage for a small change.

## Test Leo's hypothesis directly

Strata can serve models whose experts exceed available GPU memory. That made its routing and staging a reasonable suspect on a 128 GB machine with room for this whole model.

The measured release loaded **34,225,520,640 bytes** of routed experts (31.88 GiB) into 10,240 slots before accepting requests. The profile uses 40 layers × 256 experts, with no eviction. All the native request records reported `experts_streamed=0`. The startup fill still cost about 4.8–4.9 seconds. It sits outside all the numbers above. The evidence rules out repeatedly fetching routed weights during these prompts. It leaves GPU bandwidth, data layout and the cost of processing every activation very much in play.

We tested the remaining scheduling cost in the [resident branch](resident.patch). It passes all available expert pointers and a compact tile map to the GPU at once, then submits a gate/up and a down projection per layer per chunk. A missing resident pointer, another layout or an oversized batch takes the existing path. The default 4,096-token chunk kept both kernel changes enabled.

| Single binary, one cold 32K read per setting | Groups of 16 | Whole resident layer | Saved |
|---|---:|---:|---:|
| 4,096-token chunk | 16.281 s | 16.114 s | 0.167 s |
| 8,192-token chunk | 18.897 s | 18.704 s | 0.194 s |

Doubling the chunk hurt both schedules. It also took the full tiles outside the narrow projection shape list. This comparison measures the combined effect of that setting. The resident variant retains Strata's routing decisions, gathering, quantisation, output layout and combination step. It tests a specific part of Strata's design. Larger changes to routing or fusion could still matter.

## Where the useful gains came from

Credit to the [Gufo authors](https://github.com/gufo-org/gufo/releases/tag/v0.45.0) for the [routed Q8 tiling](https://github.com/gufo-org/gufo/blob/v0.45.0/src/families/qwen/qwen4exp_engine/rocm/kernels_routed_q8.hip.hpp#L12-L58), the [integer-to-float idea](https://github.com/gufo-org/gufo/blob/v0.45.0/src/families/qwen/qwen4exp_engine/rocm/kernels_gemm.hip.cpp#L47-L59) and the [independent projection schedule](https://github.com/gufo-org/gufo/blob/v0.45.0/src/families/qwen/qwen4exp_engine/rocm/executor_layers.cpp#L1280-L1312). We wrote a Strata implementation for its own arithmetic and buffers.

1. **Routed Q8 products.** The gfx1151 workgroups process 128-token tiles. Two signed 16-wide matrix operations form each 32-value integer dot. Biasing the accumulator lets the kernel convert the bounded sum to FP32 exactly. It applies the existing per-block scales in the same order and keeps the intermediate quantisation and SwiGLU rounding. Groups averaging fewer than 48 rows per expert retain the original path.
2. **BF16 gates and router.** Small projections now follow the measured rocBLAS reduction order on supported shapes. The first call of each shape compares active output bytes against the library. On mismatch, the worker recomputes the output through the library and skips that shape thereafter. Mode 2 runs the comparison every time. The fast path checks the GPU and rocBLAS version. We discarded a wider selection after small shapes disagreed during development.
3. **Independent GPU work.** A private BLAS handle and scratch buffer let the gated-delta Z projection run alongside QKV work and the shared expert alongside routed experts. HIP events order the inputs and join before the result is consumed. The path adds a 32 MiB workspace and about 16.5 MiB of projection scratch plus runtime state. It has only been exercised on this single-pass text workload.

Two separate switch tests held the executable constant within each block. Each number below is one 32K read. The order and earlier prompts differ between blocks, so compare switches within a block.

| Kernel switches, `qg1` | Seconds | Queue switches, `qgs` with kernels on | Seconds |
|---|---:|---|---:|
| Neither | 18.717 | One queue | 16.454 |
| Q8 experts | 16.840 | Z only | 16.171 |
| BF16 projections | 18.126 | Shared expert only | 16.130 |
| Both | 16.292 | Both | 15.913 |

The separate [input padding trial](input-pitch.patch) recorded 15.879 s at 32K and 69.331 s at 128K in one pass. Its 1K result was slower. We kept it separate. Combining the fastest readings from different executables would invent a result we never ran.

## The GPU timeline explains the apparent contradiction

The separate 8,192-token trace covers the main transformer work. Gufo processed all 8,192 rows in one group. Strata processed 4,096 + 4,089 in the bulk path and handled seven tail tokens elsewhere. We used the first embedding through the last full block write in each trace. The small boundary difference and tracing overhead are reasons to use the table for diagnosis only. The end-to-end prompt comparison above includes the tails.

| 8K trace | GPU queues | Kernel launches | Routed launches | Sum of kernel times | Overlap | Time outside kernels | Elapsed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gufo | 2 | 1,417 | 80 | 2,450.7 ms | 316.1 ms | 113.6 ms | 2,248.3 ms |
| Strata, new kernels | 1 | 6,791 | 2,464 | 4,265.0 ms | 0.0 ms | 181.3 ms | 4,446.3 ms |
| Strata, whole resident layer | 1 | 4,411 | 160 | 4,229.0 ms | 0.0 ms | 198.4 ms | 4,427.4 ms |
| Strata, second queue | 2 | 6,791 | 2,464 | 4,520.9 ms | 517.2 ms | 166.1 ms | 4,169.8 ms |

Elapsed time equals the sum of kernel durations minus their overlap plus the intervals with no grid kernel executing. The latter can include copies, barriers or host waits. We compute busy time from the union of intervals in [the recorded windows](windows.json).

The one-queue gap of 2,198 ms divides into 1,814 ms more summed kernel time, 316 ms less overlap and 68 ms more time outside grid kernels. Those numbers describe the time intervals. A causal speedup needs a separate experiment. Concurrent kernels can slow one another down. In fact our second queue overlapped 517 ms but increased summed kernel duration by 256 ms, leaving a 277 ms reduction in that traced window.

For the next pass I would profile **dense projections and the hyper-connection read/write path**. In the one-queue trace the two `pfg` projection families totalled 1,066 ms. `halo_down_tile`, `gr_upmix_kernel` and `gr_write_norm_rs_kernel` totalled another 1,148 ms. Routed Q8 products occupied 874 ms. Gufo fuses some of these operations and uses different intermediate representations, so those labels do not map one-to-one. The next controlled test should remove a write and re-read of an intermediate while keeping the same reduction order and comparing every output. There is little reason here to rewrite the cache manager.

## What matched

* The two Strata prototypes each matched the release on all **131 worker calls**, including 55 deliberately short spacers. All 131 first-step FP32 score vector hashes (248,320 entries each), 442 generated token IDs, 366 reported log-probability rows and prefix reuse counts matched. Excluding spacers leaves 76 calls and 387 IDs. These calls include primes and repeats.
* Four source-code pairs and 17 existing replay pairs matched their own cold results. Of 21 returns, 17 actually reused tokens. Four reread the prompt. We include all four misses.
* Verification mode checked **323,528,400 FP32 projection outputs** across 800 real-model calls. The separate Q8 expert test matched 60,434,432 FP32 outputs and 16,997,184 intermediate bytes across 18 cases. The whole-layer variant matched a further 390,428,672 outputs against the group implementation. Ten targeted HIP tests passed on the kernel build.
* Across engines we checked the exact prompt IDs, zero cold reuse and the short ticket text. Gufo did not supply a comparable first-score vector here. The test measures prompt processing and catches drift versus our release on this set. It cannot establish coding quality, equivalence on all inputs, vision compatibility or generation performance.

## The same input weights still allow different maths

The [input audit](weights.json) compared all 1,021 trunk tensors, splitting 140 fused source tensors to reconstruct the prepared trunk layout. The extra prediction block is excluded from that comparison. The separately supplied BF16 PLE table matched all 40,960,917,504 payload bytes. We retained the second split header for Gufo and used that same BF16 table in both engines.

Strata's pack [converts 303 Q8_0 and 80 F32 tensors](rounded.json) to BF16. The conversion log marks the 303 as rounded. Gufo takes the GGUF path, including W8A8 and Q8/F16 kernels. The two workers also have different prompt scheduling, KV implementations and prediction settings. Matching input weight payloads and token IDs controls two major variables. It leaves the engine implementations free to compute different results.

## What is available

The [2026.12.3 worker](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/v2026.12.3) is the baseline throughout this study. [2026.12.4](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/v2026.12.4) now includes the measured combined worker. The Qwen4 two-pass experiment is closed.

* [All native calls](strata.jsonl), [Gufo requests](gufo.jsonl), [launch settings and startup fills](runs.json), [file hashes](files.json) and [input hashes](prompts.json).
* [Source and timing replay](REPLAY.md), [expert checks](expert-checks.json), [whole-layer checks](resident-checks.json), [test summary](tests.json), [phase records](phases.json), [kernel summaries](kernels.json) and [trace arithmetic](timeline.py).
* The main order was Gufo A, release A, development, kernel A, kernel B, release B, Gufo B. The two overlap runs came later. All engines ran sequentially in separate processes. The short output cap was eight tokens, with greedy decoding on the timed source prompts. Strata used native stdio, Gufo used local HTTP. Changing the API wrapper alone cannot explain a gap already visible inside the GPU windows.

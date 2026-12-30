# Goldcrest on Strix Halo · about 3,600 tok/s prefill

Qwen4 Q8_0 read **32,768 tokens in 9.16 seconds** on a single Ryzen AI Max+ 395. That’s **3,577 tok/s across six cold reads**. On the same machine and input, [upstream Strata v0.2.45](../gufo-qwen4-prefill-2026-12-29/RELEASE.md) took **15.35 seconds at 2,135 tok/s** across two earlier cold reads. The difference is 6.19 seconds of prefill, or 40.3% less time.

| Engine on Tiercel | Cold 32K reads | Mean prefill | Tokens per second |
| --- | ---: | ---: | ---: |
| Goldcrest 2026.12.5 | 6 | 9.1599 s | 3,577.32 |
| Upstream Strata v0.2.45 | 2 | 15.35035 s | 2,134.67 |

The two upstream reads took 15,362.6 and 15,338.1 ms on 29 December. The six Goldcrest reads followed on 30 December. We checked the prompt digest, zero reuse and all four output IDs on each of the eight reads. Both engines returned ticket 736. [Upstream records](../gufo-qwen4-prefill-2026-12-29/upstream.json) include the upstream HIP worker’s digest and settings. We used the Q8_0 and BF16 PLE files for both engines. The Q4_K_S figures on the upstream release page cover a different quantisation.

**A bonus from the prefill work.** Compared with our own previous INT8 expert path, relative RMS error against FP64 fell from **1.223% to 0.052%**. That is a measurement of expert calculations on the same weights. We did not grade the model’s answers or compare upstream’s expert error.

## How our own build got 7.34 seconds back

We cut 5,852 GPU launches from one prompt and saved about a fifth of a second. That was the first useful surprise. The second was finding 32 threads trying to read the embedding table on CPU 0.

Our previous build, Skeptikal Strata 2026.12.4, took **16.50 seconds** when we reran it. Both of our builds ran Qwen4-35B-A3B in one pass with the same Q8_0 backbone and BF16 per-layer embeddings. We changed how the engine moved the data and how it calculated the result.

[Download Goldcrest](https://github.com/LeoStehlik/goldcrest/releases/tag/v2026.12.5)

[Build and check the worker](https://github.com/LeoStehlik/goldcrest/blob/v2026.12.5/docs/QWEN4_GOLDCREST.md)

[Read the original comparison with Gufo](../gufo-qwen4-prefill-2026-12-29/)

## The six-read comparison with our previous release and Gufo

We loaded each worker twice. Each time it read prompts of 1,031, 4,096 and 8,192 tokens, then the same 32,768 tokens three times. We separated the reads with unrelated input. All 36 timed requests report zero reused tokens. A cold read here starts with the model loaded and no usable prompt prefix. The first 32K read of each launch counts.

| Worker | Six 32K reads, shortest to longest | Mean prefill | Tokens per second |
| --- | ---: | ---: | ---: |
| Skeptikal Strata 2026.12.4 | 16.424 to 16.577 s | 16.5002 s | 1,985.92 |
| Gufo 0.45.0 | 9.227 to 9.515 s | 9.3339 s | 3,510.63 |
| Goldcrest 2026.12.5 | 9.111 to 9.208 s | 9.1599 s | 3,577.32 |

The rate is 196,608 tokens divided by the six measured prefill times added together. The same change looks different on a stopwatch. **80.13% more tokens per second means 44.49% less time reading the prompt.** The person waiting still has to wait for any queue, reasoning, tools and output.

Goldcrest ran first, then Gufo twice, then Goldcrest again. Both launches of 2026.12.4 came last. [Yesterday’s two reads](../gufo-qwen4-prefill-2026-12-29/RELEASE.md) put the old build at 2,044 tok/s, about 16.03 seconds. That would give a 6.87-second saving. We kept both baselines. **3,599.8 tok/s** came from a three-read development trial. The released binary averaged 3,577.32.

Gufo was 174 ms behind on the six-read means. Each engine reports its own prefill timer. That gap on one repeated input is too small to settle which engine people will prefer in a chat.

## Where the time went

The machine has 128 GB of unified memory. All 10,240 experts already fitted before we changed anything. The useful question was how often the GPU had to move the same values around.

1. **Keep the experts ready for the GPU.** In an early 32K trace, launching the gate and up projections together and the down projection once per resident group cut routed launches from 6,252 to 400. That saved about 0.22 seconds in the development pair. It put a price on reducing the launch count alone.
2. **Use a wider batch.** The old path processed 4,096 rows at a time. Goldcrest can process up to 32,768. We kept the replay points 4,096 rows apart. Otherwise a conversation that needed a small edit could lose the very prefix we wanted to reuse. The last few tokens can still take a separate path.
3. **Write values where the next kernel needs them.** We combined the expert output with the next layer’s input processing, avoiding an intermediate write and read. The router can read BF16 inputs in 64-channel panels. Qwen4 groups eight query heads per key and value head. The matrix operation has room for sixteen rows. On this GPU the two halves can work on different keys for the same eight queries.
4. **Change the arithmetic deliberately.** The earlier expert path rounded activations and intermediate values to INT8. The wide path uses FP16 for both and accumulates in FP32. We also changed the order of some sums. The same model files can give different scores.

These changes overlap. Adding up isolated timings would count some of the same work twice.

## CPU 0 finds its colleagues

The host thread was pinned to CPU 0. All 32 embedding readers inherited its mask. We kept the host where it was and allowed the readers to run on logical CPUs 16 through 31. The 38.1 GiB BF16 embedding table could stay in RAM. We wanted to know whether the worker had already mapped the pages it needed.

We replayed the 458,752 row indices from the first 28,672 prompt rows against deterministic data at the same offsets. Each row held 256 bytes. We checked residency on all 220,442 pages touched, reversed the order between successive pairs and checked all 117,440,512 output bytes after each copy.

| State at the start of the gather | CPU 0 only | Spare CPUs |
| --- | ---: | ---: |
| Pages already mapped by this worker | 12.59 ms | 5.37 ms |
| Pages in the file cache, fresh mapping | 192.70 ms | 33.00 ms |
| Pages fetched from storage | 1,461.86 ms | 1,469.31 ms |

Those are medians from four pairs using [32 readers](readers32.txt). The 160 ms difference applies to the middle row. With the pages on disk the extra cores bought us nothing reliable. [Eight readers](readers8.txt) took 2.61 ms on the spare CPUs when the pages were mapped, yet 2.86 seconds when they had to fetch them from storage. This measures a gather in isolation. Some of it can overlap GPU work.

## Did the answers change?

Across the two releases we compared **71 requests covering 41 distinct inputs**. All **367 generated token IDs** matched. We also ran 50 one-token separators, which bring the full count to 417. These short tests include repeated prompts, requests that prime a prefix and returns to a previous prompt. They are a poor substitute for a long coding session.

The full first-token score vector changed on 17 requests covering eight distinct inputs. Fourteen requests had different reported log probabilities. We went back to the saved vectors and looked at the score gap between the winning token and its closest competitor. A larger gap favours the winner more strongly.

| Source fixture | First two token IDs in both builds | Old gap | New gap |
| --- | --- | ---: | ---: |
| 8,192 tokens | 22, 332 | 0.8075 | 0.1022 |
| 32,768 tokens | 22, 332 | 0.9992 | 1.2197 |

On the 8K ticket, token 22 came much closer to losing. On the 32K ticket it pulled further ahead. Across the 71 requests the winning ID never changed. The runner-up changed once, from 1076 to 14, while priming a prefix. A margin is a difference between two scores. It cannot tell us whether either answer is right.

We also took **2,812 routed rows across 40 layers** in an isolated development test at 4,089 input rows. Using the same quantised weights and input, we compared each expert output with a scalar FP64 calculation. Relative RMS error fell from **1.22277% to 0.05200%**, including the final FP16 rounding. Every sampled row had lower squared error. The **23.51×** ratio applies to this component error. We have no corresponding measurement of reasoning or coding accuracy.

## Where a wide batch could have cost us

One development build produced the same short answer with different scores after a cache hit at lengths such as 8,193 and 12,290. It chose the last partial batch using the end of the prompt even when a turn boundary ended the read earlier. We fixed the split and let the worker save replay points inside the large batch.

On the released worker all **21 cold and return pairs** matched on output IDs, first-token score digests and reported log probabilities. Seventeen returns reused a total of 33,720 tokens. The other four reread the entire prompt. A separate development worker matched on 33 boundary pairs, 25 with reuse. Seven boundary labels recur. The verifier consumes each cold record once in sequence.

For a separate length check we used the saved 2026.12.4 run and replayed the cases on Goldcrest. Each row below is the first cold pair at that size, separate from the six-read comparison.

| Tokens | 2026.12.4 | Goldcrest 2026.12.5 |
| ---: | ---: | ---: |
| 1,031 | 782.9 ms | 783.3 ms |
| 4,096 | 2,092.9 ms | 1,280.4 ms |
| 8,192 | 4,191.7 ms | 2,404.4 ms |
| 32,768 | 16,085.9 ms | 9,179.3 ms |
| 131,072 | 68,708.2 ms | 40,768.4 ms |

At 1,031 tokens there was no gain. At 131,072 tokens we saved 27.94 seconds in one pair. If most requests in your application reuse a prefix, the number to watch is how many **fresh** tokens it has to read.

## Check the figures

Run this from a checkout of this research repository. The checks use the Python standard library and the previous study’s [public fixture digests and expected answers](../gufo-qwen4-prefill-2026-12-29/prompts.json).

```sh
python3 -ISB experiments/goldcrest-qwen4-2026-12-30/verify.py
```

| Evidence | What it contains |
| --- | --- |
| [Timed reads](reads.jsonl) | All 36 prompt records in launch order, including all 18 reads at 32K |
| [Release comparison](replay.jsonl) | Both 121-request sequences. Match by sequence number |
| [First-token margins](delta.jsonl) | First and second token IDs, gap, count of changed elements, RMS difference and largest absolute difference for each non-separator pair |
| [Boundary study](boundaries.jsonl) | Development worker only, ordered cold, prime and return triples |
| [Expert error](expert-error.jsonl) | Per-row squared error and reference energy. Divide the sum of errors by the sum of energies, then take the square root |
| [Build and memory](runs.json) | Worker digests, engine commit, ten HIP checks, worker ready times and sampled memory counters |
| [Reader checks](readers32.txt) and [eight-reader repeat](readers8.txt) | Per-copy timings in microseconds, residency and CPU masks |

The five original release data files (`reads`, `replay`, `boundaries`, `expert-error` and `runs`) match [the versioned release data](https://github.com/LeoStehlik/goldcrest/tree/v2026.12.5/docs/bench-results/2026-12-30-goldcrest-qwen4) byte for byte. The score summary and reader logs are additional evidence. [score_delta.py](score_delta.py) uses NumPy to derive the summaries from two directories of raw `first.N` buffers. It checks every buffer against the stored digest. The raw vectors are separate from this download. [verify.py](verify.py) checks the summaries against the IDs, score changes and input digests. A digest alone cannot reconstruct a score margin.

## Test setup

- Ryzen AI Max+ 395, Radeon 8060S, `gfx1151`, 128 GB. Ubuntu 26.04.1 LTS, Linux 7.0.0-56-generic, amdgpu high performance level and CPU performance governor. Our HIP build used ROCm 7.14.1. Gufo used its bundled runtime.
- [Goldcrest engine revision](https://github.com/LeoStehlik/goldcrest/tree/5e4005bb91e3364f56bad1de4648ff3a251799d9) and [2026.12.5 release tag](https://github.com/LeoStehlik/goldcrest/tree/v2026.12.5). The measured, published and deployed worker SHA-256 starts with `9cc8a1b49122`. [Previous binary](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/v2026.12.4) starts with `4b473d30278a`. Gufo 0.45.0 starts with `c4f6aa8610f7`.
- [Model files and hashes](../gufo-qwen4-prefill-2026-12-29/files.json) and [source prompt generator](../gufo-qwen4-prefill-2026-12-29/REPLAY.md#prepare-the-same-inputs). Keep the fixture source revision fixed when testing newer binaries.
- One slot, 262,144-token context. Our workers used INT8 KV, 10,240 expert slots, six prompt checkpoints, no conversation parking during timing, MTP depth 3 with minimum probability 0.5. We passed token IDs directly and requested up to eight output tokens with five log probabilities. No GPU profiler was active. The old worker used `--prefill 4096 --ple-io mmap` and the new one `--prefill 32768 --ple-io ram`. The installed service also supports vision and uses an 8 GiB conversation cache ceiling.
- Gufo used one slot, MTP, `--cache-ram-bytes off`, temperature zero and an eight-token cap. The [HTTP client](../gufo-qwen4-prefill-2026-12-29/gufo_http.py) sends text. We checked the full list of IDs from `/tokenize` against the fixture, then checked `prompt_n` and `cache_n` on the completion response. The comparison uses Gufo’s `prompt_ms` and our native prefill timer. It excludes network, tokenisation, worker startup and generation.
- The two timed Goldcrest workers reported ready in 27.484 and 27.192 seconds. The lowest available memory sample during those runs was 65,915 MiB. Neither timed run recorded a swap-out. The separate output comparison recorded 45 pages swapped out system-wide. None of these short runs establishes long-term memory behaviour.

# How Qwen4 got 590 tok/s and a 611.6% score on the same run

**22 December 2026 · Recalculation of a public Yukon run on an Apple M5 Max**

I wanted to know which part of this result we could borrow for Strix Halo. The first clue was that the slowest prompt consumed **82.1% of the time spent generating**. Every prompt produced exactly 128 timed tokens.

| Prompt pair | Serial tok/s | Candidate tok/s | Candidate decode time | Pair score |
| --- | ---: | ---: | ---: | ---: |
| 1 | 132.25 | 239.51 | 534.44 ms | 1.819× |
| 2 | 132.38 | 1,889.54 | 67.74 ms | 8.557× |
| 3 | 132.27 | 2,627.34 | 48.72 ms | 10.971× |

Here are three numbers you can calculate from those rows.

* **590.0 tok/s** answers how fast the whole job generated its 384 tokens. Divide by the total time, 0.650895 s. The serial job ran at 132.3 tok/s, so throughput increased by a factor of **4.46**.
* **1,585.46 tok/s** is the arithmetic mean of the three candidate rates. It gives each prompt equal weight, even though one took eleven times as long as another. Using that number to estimate the time for all 384 tokens would tell me to expect 0.242 s.
* **11.98×** is the mean of the three individual decode speed ratios. You can reproduce the record's `decode_speedup` field this way. It uses a different denominator from the 4.46× above.

The [scoring contract](https://github.com/Layr-Labs/mlxfast-qwen4-35b-a3b-engine/blob/2b8a1ee6c8ae333b216c66273ae08a62ca27d05c/docs/scoring-contract.md) includes prefill. The three candidate prefill rates were much closer together, 6,787, 6,798 and 6,855 tok/s. The aggregate went from 3,693.3 to 6,813.4. For each prompt pair, divide serial time per token by candidate time per token for each phase. Then compute

```text
pair score = prefill speedup ^ 0.25 × decode speedup ^ 0.75
score      = mean of the three pair scores = 7.1156425
uplift     = (score − 1) × 100 = 611.6%
```

That's a valid answer to the competition question. I'd use 0.651 seconds to schedule those three outputs.

## What I'd try on the Radeon

The [context-copy implementation](https://github.com/Layr-Labs/mlxfast-qwen4-35b-a3b-engine/blob/2b8a1ee6c8ae333b216c66273ae08a62ca27d05c/Vendor/mlx-swift-lm/Libraries/MLXLLM/Models/Qwen4Exp/Qwen4ExpMTPContextCopy.swift) searches for a continuation in the existing input. Imagine returning a source file after changing two lines. The original file can supply the unchanged function bodies. The target still has to verify the proposed output. A mismatch ends the accepted run, and the engine can look again after the edit.

The [verification path](https://github.com/Layr-Labs/mlxfast-qwen4-35b-a3b-engine/blob/2b8a1ee6c8ae333b216c66273ae08a62ca27d05c/Vendor/mlx-swift-lm/Libraries/MLXLMCommon/ContinuousBatchingV2/MTP/EngineLoopV2%2BMTPExecution.swift#L134-L172) can handle up to 128 rows on suitable continuations. Our [Qwen R2 build](../strata-v0.2.34-r2-2026-12-22/) has a 16-row limit. The timing record does not identify how much each prompt copied. It would be easy to mistake an explanation consistent with the results for a measurement of how they happened.

Before widening the HIP verifier, I'd run four cases with our existing Q8_0 and BF16 PLE worker. Ask for an exact copy, a two-line change, a fresh solution and a tool response. Count accepted lengths, rejected proposals, time spent verifying and total latency. If hardly any accepted runs fill 16 rows, widening to 32 buys little. If many do, keep the same target tokens as the first check on a wider implementation.

This is separate from reusing a conversation prefix. Prompt lookup proposes **output** tokens. A prefix cache saves work on **input** tokens. Neither number tells me how quickly a coding agent hands over a passing patch.

## Recalculate

[Input timings](timings.json) are a numeric extract of `officialMetrics.paired_legs` from [akki-rock05's Yukon submission](https://www.yukon.org/mlxfast?benchmark=qwen4-35b-a3b&platform=mlx) `77d09dd8-f1a7-4dcb-bffe-35cd655d748c`. The result contains three timed pairs and a separate `case_count` of two. We used the three records in `paired_legs` because they reproduce the published composite exactly. The file records the submitted and [promoted source](https://github.com/Layr-Labs/mlxfast-qwen4-35b-a3b-engine/commit/2b8a1ee6c8ae333b216c66273ae08a62ca27d05c) revisions separately. The test used the challenge's mixed oQ4e weights, Metal, one stream, greedy generation and a 512-token seed. We analysed the recorded run. We did not reproduce it on a Mac or run the same challenge on AMD.

```sh
python3 -B experiments/qwen4-yukon-2026-12-22/verify.py
```

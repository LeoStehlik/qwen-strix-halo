# Goldcrest decode experiment index, 1 January 2027

[Release measurements](../README.md) · [Replay](../REPLAY.md) · [Build the projection](../projection/) · [Earlier Strata controls](../STRATA.md)

## Read the notebook

| Chapter | What the tests answer |
|---|---|
| [Read-ahead](01-reader.md) | Can a second stream fetch immutable weights while the verifier works? Does higher acceptance make a different draft faster? |
| [Vocabulary](02-projection.md) | How many draft rows can a compressed screen handle? What happens if the graph scheduling policy or draft probabilities change? |
| [State and verification](03-history.md) | How much recurrent state can be deferred? Are generated IDs and scores preserved when requests branch, stop and resume? |
| [Kernels](04-kernels.md) | How do recurrent calculations, the attention index, memory reads and the full-vocabulary target interact? |
| [Expert layout](05-experts.md) | What does moving scales out of the byte stream save? Which prefill and panel variants survived? |

The notebook uses original experiment IDs, filenames and chronological decisions. It includes both measured worker timings and estimates from replay. The headings and tables label the distinction. Machine-specific control scripts, private model locations, raw conversations, unfiltered engine logs, calibration text and full dumps of model activations are excluded. Use the published [moment matrix](../projection/) for the calibration step.

## Read the data

Each line is one JSON record. Join on `experiment` and the one-based `worker_index`. The index is the position in `jobs`. Within a worker, `step` is zero-based when present. Input and output hashes cover decimal token IDs joined with one ASCII space and no trailing newline. The six public prompt labels, lengths and hashes live in [the client](../bench_decode.py).

| File | Contents |
|---|---|
| [plans.jsonl](plans.jsonl) | 56 plans, including 50 completed plans. Each specifies job ordering, test subsets, process switches and draft table identities where applicable. |
| [workers.jsonl](workers.jsonl) | 193 recorded worker identities. The command replaces paths with names such as `PACK`, `DRAFT` and `PROFILE`. |
| [timing.jsonl](timing.jsonl) | 3,140 recorded requests, including partial runs. Ordinary timing records retain all inter-token intervals. Session operations carry hashes and reuse counts. |
| [scores.jsonl](scores.jsonl) | 14 comparisons of 476 committed FP32 score rows each. Each record identifies the row, width, slot, position and both digests. |
| [patches.jsonl](patches.jsonl) | SHA-256 values for the [individual lab patches](patches/), each relative to [Goldcrest v2026.12.6](https://github.com/LeoStehlik/goldcrest/commit/f9e946e510394565c47e8d0bbc15dbb6af940935). Apply one patch to a clean base. |
| [checkpoint.jsonl](../measurements/checkpoint.jsonl) | The two full `sm84` lab passes with acceptance counts. See [the release patch](../decode-release.patch) for the frozen selection. |

`base` is the v2026.12.6 worker. `strata` is the earlier upstream control. Neither has a lab patch. The code in the patches is experimental and carries the [Goldcrest license](../GOLDCREST-LICENSE). Do not use the test switch combinations as deployment profiles. Application of a patch alone does not reproduce a calibration file or a worker's environment.

## Incomplete attempts

| Plan | Why it ended |
|---|---|
| `audit1` | The test driver lacked an expected digest for a 92-token answer that ended before the 128-token cap. Its actual output hash matched. The corrected run is `audit2`. |
| `hip17` | Forcing two graph queues changed the first prose answer. The queue-count override was discarded. |
| `sess32` | Feeding a generated prefix back as a new prompt differed from uninterrupted generation on the old release. `sess33` and `cold33` compare equivalent requests. |
| `ab72` | The extra full expert allocation crossed the swap guard during load. The later panel conversion works in place. |
| `prof85` | The ROCm queue profiler failed before the worker was ready. It produced no useful timing. |
| `ab91b` | The release freeze stopped the final exploration. It is outside the release. |

A failed or interrupted plan can contain valid records before the stopping point. `verify.py` in the parent directory uses complete passes for the checkpoint comparison and checks the partial status separately.

# Did switching the drafter cost the 3,600 tok/s prefill?

No measurable loss on the matched 32,768-token release workload. The six DFlash-2 reads averaged **3,600.46 tok/s**, alongside 3,570.84 with MTP and 3,633.88 with ordinary decoding. The earlier MTP result was 3,577.32. The 248,320 first-token scores matched for all 18 new reads. This is a check of the first token. Later tokens can diverge.

The [release replay](first-scores.json) used the original preconditioning prompts, checkpoint settings, eight-token request and first-score dump. The [older measurements](reference.json) cover the same input IDs. This protocol differs from the cold-start run below.

## Same prompt IDs, zero prompt reuse

| Token count | Mode | Engine tok/s | Request to first token | Process start to first token |
|---:|---|---:|---:|---:|
| 32,768 | Ordinary | 3,621 | 9.077 s | 27.693 s |
| 32,768 | MTP | 3,550 | 9.262 s | 28.202 s |
| 32,768 | DFlash-2 | 3,625 | 9.071 s | 27.788 s |
| 131,072 | Ordinary | 3,252 | 40.337 s | 58.986 s |
| 131,072 | MTP | 3,231 | 40.604 s | 59.628 s |
| 131,072 | DFlash-2 | 3,224 | 40.705 s | 59.767 s |

Each combination has six cold requests. Only the three times it went first in a fresh process count towards the last column. The request clock starts when the client sends the request to a ready worker. The process clock starts just before launching the executable and includes initialization of the target and drafter, prompt processing and the first token. Neither includes downloading the weights or rebuilding an empty operating-system page cache. We alternated prompt order, disabled conversation parking and verified zero reused tokens. All modes returned the expected values, 736 and 738, respectively.

The 32K DFlash-2 requests beat MTP in six of six pairs. At 131K the median paired difference favoured DFlash-2 by roughly 56 ms. One DFlash-2 request included a reported pause of about 1.49 seconds. The table retains it, which moves the mean the other way. The differences here are small against 40 seconds.

[Exact input hashes](cold-inputs.json) · [Per-request numbers](prefill.json) · [Worker pause reports](pauses.json)

## Does the difference grow with prompt length?

Median client time to first generated token, in seconds, over the three launches of the six-prompt speed panel per mode. Positive values in the last column favour DFlash-2. The scale of each row comes from the actual tokenizer count.

| Engine | Tokens | Ordinary | MTP | DFlash-2 | MTP minus DFlash-2 | Saved µs/token |
|---|---:|---:|---:|---:|---:|---:|
| Goldcrest | 3,669 | 1.688 | 1.778 | 1.711 | +67.8 ms | +18.48 |
| Goldcrest | 5,079 | 1.967 | 1.971 | 1.974 | -3.6 ms | -0.71 |
| Goldcrest | 31,269 | 9.066 | 9.186 | 9.098 | +88.7 ms | +2.84 |
| Goldcrest | 43,441 | 12.722 | 12.858 | 12.791 | +67.2 ms | +1.55 |
| Goldcrest | 126,126 | 39.524 | 39.604 | 39.545 | +58.7 ms | +0.47 |
| Goldcrest | 175,533 | 58.927 | 59.056 | 58.983 | +73.4 ms | +0.42 |
| Gufo | 3,669 | 1.138 | 1.187 | 1.136 | +50.5 ms | +13.77 |
| Gufo | 5,079 | 1.583 | 1.661 | 1.592 | +69.3 ms | +13.65 |
| Gufo | 31,269 | 9.274 | 9.718 | 9.315 | +403.8 ms | +12.91 |
| Gufo | 43,441 | 12.870 | 13.532 | 12.921 | +610.9 ms | +14.06 |
| Gufo | 126,126 | 38.355 | 40.397 | 38.476 | +1,920.9 ms | +15.23 |
| Gufo | 175,533 | 54.399 | 57.467 | 54.593 | +2,874.3 ms | +16.37 |

In the Gufo pairs the change measured by the client and the change in the engine timer agreed within 0.5 ms. That leaves very little of the difference for HTTP to explain.

## Why the engines behave differently

The 2,112 positions in Gufo describe the size of a circular buffer. How often Gufo fills it matters more.

* [Gufo allocates a 2,048-position window plus headroom](https://github.com/gufo-org/gufo/blob/b4ffa663343bc76d565d554a91a4985e8fe005e7/src/families/qwen/qwen4exp_engine/dflash2.hpp#L48-L52). [The call to Inject](https://github.com/gufo-org/gufo/blob/b4ffa663343bc76d565d554a91a4985e8fe005e7/src/families/qwen/qwen4exp_engine/engine.cpp#L1799-L1813) clips to the last 2,048 available rows **of a pass**. This happens again as the engine advances through a long prompt. For 43,441 tokens, three full windows plus an 817-token tail give 6,961 positions.
* [MTP consumes known successors](https://github.com/gufo-org/gufo/blob/b4ffa663343bc76d565d554a91a4985e8fe005e7/src/families/qwen/qwen4exp_engine/rocm/executor_passes.cpp#L418-L427). Each chunk supplies one fewer bulk update than input tokens. A separate single-position update bridges adjacent chunks.
* With MTP disabled, Gufo can skip almost all of the final layer's [attention queries](https://github.com/gufo-org/gufo/blob/b4ffa663343bc76d565d554a91a4985e8fe005e7/src/families/qwen/qwen4exp_engine/rocm/executor_passes.cpp#L708-L716) and [feed-forward rows](https://github.com/gufo-org/gufo/blob/b4ffa663343bc76d565d554a91a4985e8fe005e7/src/families/qwen/qwen4exp_engine/rocm/executor_passes.cpp#L741-L749). DFlash-2 and ordinary decoding share this advantage. All three still ingest the prompt.
* On Goldcrest, [MTP needs only recent activations](https://github.com/LeoStehlik/goldcrest/blob/5e4005bb91e3364f56bad1de4648ff3a251799d9/engine/include/strata/core/mtp.hpp#L283-L290). The [prefill filter](https://github.com/LeoStehlik/goldcrest/blob/5e4005bb91e3364f56bad1de4648ff3a251799d9/engine/src/prefill/prefill.cpp#L3782-L3795) skips older blocks. The last five prompt tokens take a separate path. That leaves at most 32,827 bulk rows.

These counts come from launch dimensions on the actual binaries. For Goldcrest the counts cover the measured bulk work, with the five-token tail reported separately. DFlash-2 on Goldcrest uses 2,047 positions for the recorded history injection. Five layers consume the same positions. Counting kernel invocations as token positions would overstate the work.

| Prompt tokens | Gufo passes | Gufo MTP bulk + bridges | Gufo DFlash-2 | Gufo final FFN rows with DFlash-2 | Goldcrest MTP bulk | Goldcrest DFlash-2 |
|---:|---:|---:|---:|---:|---:|---:|
| 3,669 | 1 | 3,668 + 0 | 2,048 | 213 | 3,664 | 2,047 |
| 5,079 | 1 | 5,078 + 0 | 2,048 | 215 | 5,074 | 2,047 |
| 31,269 | 3 | 31,266 + 2 | 6,144 | 421 | 31,264 | 2,047 |
| 43,441 | 4 | 43,437 + 3 | 6,961 | 561 | 32,827 | 2,047 |
| 126,126 | 9 | 126,117 + 8 | 18,432 | 1,198 | 32,827 | 2,047 |
| 175,533 | 13 | 175,520 + 12 | 26,624 | 1,709 | 32,827 | 2,047 |

Gufo processes all final feed-forward rows with MTP enabled. In the 175,533-token trace, the biggest changes were 1.294 s in bulk draft preparation, 1.142 s in the final attention region and 0.538 s in the final feed-forward region. The three differences add to 2.974 s. The uninstrumented engine saved 2.874 s. They are separate measurements.

Those spans measure elapsed time between selected kernels on separate profiled runs. They omit the small MTP bridges and some feature capture and include the last DFlash-2 insertion after the first target output projection. That insertion can cross into decode. The draft calculation alone cannot explain the entire observed saving. An experiment disabling one shortcut at a time would be needed to isolate individual causal effects.

For comparison, the two longest Goldcrest MTP bulk preparations took roughly 111 and 114 ms. The two DFlash-2 ring preparations each took about 10 ms. The client saw a smaller improvement. A mostly fixed saving on those prompts fits the bounded work.

[Recompute counts and spans](counts.py) · [Per-prompt figures](counts.json) · [Goldcrest launch grids](mtp-v-clr-prefill.json) · [Gufo launch grids](u43df-v-clr-prefill.json)

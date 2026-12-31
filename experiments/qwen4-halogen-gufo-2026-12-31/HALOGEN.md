# Qwen4 performance on Strix Halo across three benchmark recipes

[Study overview](README.md) · [Gufo 0.46 analysis](GUFO.md) · [Goldcrest release measurements](../goldcrest-qwen4-2026-12-31/)

**31 December 2026.** This compares published measurements. The original reviewer and the engine developers ran different workloads. We did no new GPU timing for this review.

## The December 6 comparison

Sébastien Chandonnet summarised the test in a [Framework forum reply](https://community.frame.work/t/qwen4-35b-a3b-on-strix-halo-build-thinking-switch-speed/86692/4). His [full notes, updated December 14](https://github.com/chandotnet/strix-halo-notes/blob/8d85449c9184d9c419a02da8e4a8976924e58dfe/posts/2026-12-05-qwen4-35b-a3b.md#update-2-qwen4-on-halogen-0220) describe one Framework Desktop running Fedora 44, a Ryzen AI Max+ 395, Radeon 8060S and 128 GB. The engines ran one at a time, in Halogen, Gufo, Gufo, Halogen order with an idle GPU between runs. The prompts were in French. Both used greedy decoding with thinking off. The paired pass means agreed within 3%.

Halogen used its HT4 weights with a trained draft head. Gufo used ggml-org Q4_K_M weights, a separate MTP head, prompt lookup and zero presence penalty. The table gives tok/s and recomputes the Halogen-to-Gufo ratio from the published rates.

| Workload | Halogen 0.22.0 | Gufo 0.40 | Ratio |
|---|---:|---:|---:|
| Prefill, about 7,200 tokens | 3,935 | 1,898 | 2.073× |
| Prefill, about 28,800 tokens | 3,696 | 1,997 | 1.851× |
| Prose decode | 100 | 68 | 1.471× |
| Code decode | 142 | 96 | 1.479× |
| Copy-heavy file edit | 228 | 305 | 0.748× |

The [benchmark client](https://github.com/chandotnet/strix-halo-notes/blob/8d85449c9184d9c419a02da8e4a8976924e58dfe/bench/speed.py) divides the prompt length by elapsed time to first streamed content. That time includes work outside the prefill kernel. Decode divides the completion count minus one by first-to-last content time. The client can count chunks when the server omits usage, so a reproduction needs to verify token counts. A random leading string and filler discourage prompt reuse. Disk and OS cache state remain unknown.

The editing request calls for an entire Python file with one function renamed. Gufo accepted 23–24 tokens per step and Halogen 7.5. That advantage applies to this highly repetitive edit. On the prose and new-code tasks, Halogen led by about 47–48%.

The same author later measured 3,719 tok/s for about 28.8K prompt tokens with 0.22.4. He recorded 99 for prose, 159 for code and 236 for editing. On a small private voice-agent exercise he saw less reliable tool use than Flash-Next. One of five runs fabricated a price table instead of searching. Those observations predate HT5. The 0.23.4 speed claim came from the vendor, without a new measurement from the author.

## What changed in Halogen

The [December 31 repository snapshot](https://github.com/peonist-ai/halogen-flash-server/tree/56deb020b71222360adabfb564f419882372851c) documents image 0.27.1. The [changelog](https://github.com/peonist-ai/halogen-flash-server/blob/56deb020b71222360adabfb564f419882372851c/CHANGELOG.md) places the Qwen4 changes relevant here in 0.23.6–0.24.2. The subsequent Loom and NPU work through 0.27.1 does not establish a new throughput figure for native Qwen4.

- HT4 has an 18.4 GB checkpoint. Its default since 0.23.13 is a trained MTP-style head. Block drafting is available.
- HT5 arrived in 0.24.0 with a 23.4 GB checkpoint. It defaults to a 305 MB block drafter with additional training based on DFlash2.
- Both use a 20.5 GB lookup table and offer vision. The proprietary trellis-coded HT files differ from the GGUF quantisations in the other tests. The project documents gfx1151 ROCm/HIP kernels but keeps their implementation private.

The [HT5 model card](https://huggingface.co/peonist-ai/halogen-qwen4-35b-a3b-ht5) gives these **vendor measurements** over HTTP with 0.24.0 at roughly 117 W sustained.

| Workload | Greedy tok/s | Sampled tok/s |
|---|---:|---:|
| Short coding, 256 tokens per reply | 126 | 113 |
| Recorded chat, code, tools and agent requests, one stream | 145 | 137 |

The short coding rate includes total request time. The vendor’s cold prompt rates from time to first token are 4,480 tok/s at 12,181 tokens and 4,340 at 30,391. Its 32-stream results count the total work across users. The older 161 greedy and 134 sampled rates on the general performance page used 0.22.0, a native socket, a different workload and about 85 W.

From HT4 to HT5 the card reports KL divergence from BF16 falling from 0.067 to 0.035 and top-token agreement rising from 89.4% to 92.3%. These measure distributional fidelity. They leave tool use, task accuracy and a comparison with Q8_0 open. The project’s general Flash-Next checks answer a different question.

Memory figures also have different boundaries. Documented HT4 defaults pin roughly 17 GiB of weights and reserve about 25 GiB for KV and working memory. File cache for the table can add up to 20.5 GB. Linux includes reclaimable cache in available memory, so a 16 GiB fall in that counter alone understates the whole footprint.

## The newer Gufo comparison

[Gufo v0.46.0](https://github.com/gufo-org/gufo/releases/tag/v0.46.0) appeared at 11:32:56 UTC on December 31. Its headline results use Unsloth UD-Q4_K_XL with DFlash2. The single-user rows use a cached conversation prefix, roughly 2,048 new input tokens and 128 generated tokens. These rounded tok/s figures preserve the release presentation.

| Context label or concurrency | 0.45 | 0.46 |
|---|---:|---:|
| 4K | 96.6 | 135 |
| 32K | 101 | 146 |
| 128K | 109 | 98.9 |
| 512K | 121 | 101 |
| 8 users, total | 364 | 328 |

The server reports time by stage. It ran synthetic prose, greedy and thinking off, one timed run after one warm-up per cell. At a 32K prefix the prefill comparison of 3,494 and 3,432 tok/s covers only the fresh turn. UD-Q8_K_XL with DFlash2 reached 80.79 tok/s at 4K and 81.18 at 32K on the newer run. The [full review](GUFO.md) covers the different model files, matched-file comparisons, kernel changes and the depth points that slowed down.

## What would make this comparable?

Goldcrest 2026.12.5 [read 32,768 uncached tokens at 3,577 tok/s](../goldcrest-qwen4-2026-12-30/) across six reads. The [2026.12.6 run](../goldcrest-qwen4-2026-12-31/) produced six 512-token answers at 90.17 tok/s, 70.25 on prose and 125.86 on code. The two shortest together reached 95.78. Our local 91.56 tok/s Gufo comparison used **0.43.0** with forced continuation. The two natural-stop runs were 91.62 and 81.65.

1. Reuse all six frozen prompts and the 512-token budget. Verify the input text and tokenisation and keep sampling and reasoning settings explicit. Include an exact 32K cold read and a long prompt.
2. Run Goldcrest and Gufo 0.46 on the same Q8_0 and BF16 PLE source files. Record every conversion, file identity, drafter and KV precision. Test Gufo’s newer recommended file separately.
3. Compare Halogen 0.27.1 HT4 and HT5 as complete systems. Match measured power, temperatures, clock conditions and initial GPU load. Alternate order. Distinguish cold disk startup, already loaded weights with a fresh prompt, and follow-ups with prefix reuse.
4. Report client time to first token, first-to-last decode, total request time, actual response length, natural stops, pauses and memory. Separate target-only tests from assisted decoding.
5. Replay the frozen grading cases alongside real tool calls and executable edit tests. Score high-effort answers separately. Compare arithmetic and token identity within each model against its own reference. Different quantisations can legitimately choose different tokens.

The historical comparison makes Halogen worth including. It leaves the ranking on today’s common workload unresolved.

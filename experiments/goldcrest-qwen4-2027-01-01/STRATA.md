# Strata and Goldcrest before the January release

[January study](README.md) · [Published December data](../goldcrest-qwen4-2026-12-31/) · [Direct comparison records](measurements/strata/)

The earlier comparison for the film used Goldcrest v2026.12.6 and Strata v0.2.45. The two 3090s appear in a different author's measurements. That result cannot predict the gain on one integrated GPU with a resident model.

## About the timings

The earlier film used the published December pass of 90.174 tok/s and the [Strata v0.2.45 capture](measurements/strata/Strata-A.jsonl) of 73.164 tok/s. An [additional Goldcrest v2026.12.6 capture](measurements/strata/Goldcrest-A.jsonl) reached 88.710 tok/s. The supplemental capture remains here for audit. None of these passes contributes to the v2027.1.1 average.

## Direct answer check against the Strata version in the film

The 112 labelled questions support a precise statement. **The accelerated worker returned exactly the same answers as ordinary Goldcrest.** Against upstream Strata v0.2.45 we saw a two-question deficit in direct JSON. Each engine also solved one high-effort maths question that the other missed. A general claim of equal quality would be misleading.

| Protocol | Goldcrest | Strata | Both correct | Only Goldcrest | Only Strata | Identical token sequences |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Strict JSON, direct | 17/64 | 19/64 | 16 | 1 | 3 | 37/64 |
| Strict JSON, high effort | 7/8 | 7/8 | 7 | 0 | 0 | 3/8 |
| GSM8K, direct | 4/20 | 4/20 | 4 | 0 | 0 | 12/20 |
| GSM8K, high effort | 19/20 | 19/20 | 18 | 1 | 1 | 12/20 |

Only Goldcrest passed `fresh_12` and `mathwide_12`. Only Strata passed `check10`, `fresh_02`, `fresh_32` and `mathwide_16`. Of 112 complete generated sequences, 64 matched exactly across the engines. Strata emitted 5,598 tokens and Goldcrest emitted 4,491. Different lengths, including reasoning, are compatible with the same final grade. This small panel cannot establish an expected difference on other work. The sample combines different settings, so keep the four results separate.

I ran the [published grading code](https://github.com/LeoStehlik/qwen-strix-halo/blob/f4b6a33fcb8318c227f226261af75abe40bc3c4a/experiments/goldcrest-qwen4-2026-12-31/grade.py) with the same upstream Strata binary, flags and model inputs as the film. The driver verified that the launch identity matched, checked every prompt digest against the original and rejected cache hits. The JSON and maths groups used separate fresh workers with the original warm-up and separators. The Goldcrest results come from the [release replay](https://github.com/LeoStehlik/qwen-strix-halo/blob/f4b6a33fcb8318c227f226261af75abe40bc3c4a/experiments/goldcrest-qwen4-2026-12-31/repeat.jsonl). I checked its hashes and grades again against the ordinary reference.

The comparison uses each engine as configured. It cannot say which code change caused a different answer. Keep the two-engine quality comparison separate from the six ungraded timing prompts and from the answer-preservation check within Goldcrest. The January check collected no new speed result for the film.

## What changed upstream after the recording baseline

[Ruben Torney’s 31 December post](https://x.com/RubenTorney/status/2138663172894507352) compared Strata 0.2.47 using one RTX 3090 and host memory with Strata 0.2.48 using two RTX 3090s. His Qwen4 Ultra run fit across the two cards. He reported up to 1.64× faster generation, 143.9 tok/s at 32K, 129.8 at 128K and 115.6 at 256K. The separate 1,024-token CUDA coding task rose from 114.0 to 157.6 tok/s. The reported controls included temperature zero, seed 42, no reused tokens and a 280 W power limit. The hardware, model tier and requests differ from the film.

The [upstream release history](https://github.com/Niko1221/Strata/releases) confirms three releases after 0.2.45. We used the version in the preceding film to keep that baseline identifiable.

| Version | What matters for this comparison |
| --- | --- |
| [0.2.46, 29 Dec](https://github.com/Niko1221/Strata/releases/tag/v0.2.46) | Rebuilt Linux HIP packages on ROCm 7.14.1 and improved Windows Halo prompt reading. Its Windows Q4_K_S chat row reports 66.6 tok/s. |
| [0.2.47, 30 Dec](https://github.com/Niko1221/Strata/releases/tag/v0.2.47) | AMD tuning discovery and quantized KV fixes. The 8060S numbers use Windows and GSQ-RCO-Q4_K_S. |
| [0.2.48, 31 Dec](https://github.com/Niko1221/Strata/releases/tag/v0.2.48) | Automatic two-GPU tensor parallelism and changes to HIP drafting. On Windows 11 with Q4_K_S, the release table lists 202.4 tok/s for DFlash2 at a 128K setting and 158.4 for MTP at 512K. |

The cited [Halo issue](https://github.com/Niko1221/Strata/issues/12411) documents an MTP crash on Windows and the maintainers’ confirmation that 0.2.48 addressed it. I could not verify the actual input length, generated text, token budget or timestamp series for 202.4 from the issue or release table. A context setting can exceed the actual input length. Neither the 202.4 nor the two-card result tells us how fast 0.2.48 is at our Linux Q8_0 workload.

The [HIP draft projection change](https://github.com/Niko1221/Strata/commit/18f5d9a916a3689afd0acfe3e7834463aafa1633) reuses quantized activations and packs the draft output into a four-bit layout. The author reports a 22.2% decode increase for an RX 7900 XT. The new layout has eligibility conditions including the tree setting at preparation time. Goldcrest already screens the draft with three bits and refines a shortlist. A proposal change needs fresh checks of acceptance and target fidelity.

The [BF16 default change](https://github.com/Niko1221/Strata/commit/f2b51992a04483a6b6fc980241c94063971b812d) responds to different scores on discrete RDNA3. Preserving ordinary Goldcrest’s selected scores on Tiercel establishes a specific reference. It cannot establish full BF16 model accuracy. The [calibrated tree of 16](https://github.com/Niko1221/Strata/commit/b2f155e9c21a671770f94c2b06aabc19feca16d5) has a CUDA-specific gate in the inspected code. Neither that path nor splitting across two cards is a switch we can enable on this single APU.

## Reading the chart in Ruben’s video

The comparison at ten seconds in [Ruben Torney’s video](https://x.com/RubenTorney/status/2138663172894507352) shows the old worker using one 3090 plus system RAM. The new one uses both cards. It splits the expert set across them and holds all 10,240 in video memory. It lists 26.15 GiB for Ultra and another 10.73 GiB for PLE-Q4. The 1,024-token coding examples finish in 8.98 and 6.50 seconds. The visible source code differs between the two panels. Those timings cannot establish output equivalence.

The chart at 30 seconds distinguishes the mode used for the last point. These are Qwen4 decode numbers from that chart, rounded as shown. I computed the relative gains from the displayed rates.

| Context label | 0.2.47, tok/s | 0.2.48, tok/s | Gain | Mode in 0.2.48 |
| --- | ---: | ---: | ---: | --- |
| 4K | 98.2 | 141.4 | 44.0% | Auto TP=2 |
| 32K | 92.9 | 143.9 | 54.9% | Auto TP=2 |
| 64K | 86.5 | 141.8 | 63.9% | Auto TP=2 |
| 128K | 79.0 | 129.8 | 64.3% | Auto TP=2 |
| 256K | 79.2 | 115.6 | 46.0% | Peer-Pool |

The best relative gain came at 128K. The highest absolute speed came at 32K. Tiercel already keeps all experts resident. The closest comparison for a Goldcrest change is to keep the same hardware, expert residency, Q8_0 backbone, INT8 context and input token IDs.

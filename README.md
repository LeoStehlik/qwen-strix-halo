# Qwen on AMD Strix Halo

I run Qwen on **Tiercel**, an AMD Ryzen AI Max+ 395 with a Radeon 8060S (`gfx1151`) and 128 GB of unified memory. This is where I keep the measurements, the scripts to check them and the experiments that made things worse.

**[Download Goldcrest 2027.1.1 for Qwen4](https://github.com/LeoStehlik/goldcrest/releases/tag/v2027.1.1)** · **[Download Goldcrest v2027.1.2 for Flash-Next](https://github.com/LeoStehlik/goldcrest/releases/tag/v2027.1.2)** · [Which model?](#pick-a-model) · [Deployment history](handoff.md)

## 2 January · Qwen3.8 Flash-Next gains 28% in two-pass decoding

On the six-prompt mix, [Goldcrest v2027.1.2](experiments/goldcrest-flash-next-2027-01-02/) averaged **43 generated tokens/s** against **34 tok/s** for [R2.2](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/skeptikal-techie-v0.2.34-gfx1151-r2.2). Prose averaged 32 tok/s and code 65 tok/s. All 6,144 tokens across both prompt orders matched ordinary two-pass decoding. We kept the tiled adapter and changed how the draft proposes tokens and how the target checks them.

Use `--fast-decode` for this result. The [Qwen4 worker](https://github.com/LeoStehlik/goldcrest/releases/tag/v2027.1.1) has its own release. [Install Flash-Next](https://github.com/LeoStehlik/goldcrest/blob/v2027.1.2/docs/FLASH_NEXT_DECODE.md) · [Check the Linux archive](experiments/goldcrest-flash-next-2027-01-02/RELEASE.md) · [Repeat the comparison](experiments/goldcrest-flash-next-2027-01-02/REPLAY.md) · [Check output agreement](experiments/goldcrest-flash-next-2027-01-02/checks/) · [See the experiments](experiments/goldcrest-flash-next-2027-01-02/lab/)

## 1 January · Goldcrest averages 101 tok/s on Qwen4

[Goldcrest v2027.1.1](experiments/goldcrest-qwen4-2027-01-01/) is 12% faster than the December checkpoint on the six-prompt mix. The four complete passes ranged from 99 to 105 tok/s, including all pauses. With the optional DFlash2 pack, all 12,288 generated token IDs matched ordinary decoding. The 112 quality answers also matched, including the reference errors. The download still defaults to MTP.

[Check the Linux archive](experiments/goldcrest-qwen4-2027-01-01/RELEASE.md) · [Reproduce the result](experiments/goldcrest-qwen4-2027-01-01/REPLAY.md) · [Inspect all 56 experiments](experiments/goldcrest-qwen4-2027-01-01/lab/) · [Build the draft table](experiments/goldcrest-qwen4-2027-01-01/projection/) · [Compare Strata](experiments/goldcrest-qwen4-2027-01-01/STRATA.md)

## 31 December · 90.17 tok/s across six Qwen4 prompts

[The December deployment enabled DFlash2 on Tiercel](experiments/goldcrest-qwen4-2026-12-31/RELEASE.md) with its existing vision helper. The Linux download keeps three-token MTP as its default.

[Goldcrest 2026.12.6 with optional DFlash2](experiments/goldcrest-qwen4-2026-12-31/) generated 512 tokens for each of three prose and three code prompts on Tiercel. All 3,072 token IDs matched ordinary 2026.12.5. The two shortest prompts reached **95.78 tok/s** together. Gufo 0.43.0 reached 91.62 and 81.65 tok/s in two natural-stop runs.

[Lab notes and rejected changes](experiments/goldcrest-qwen4-2026-12-31/LAB_NOTES.md) · [Check the timings and 112 answers](experiments/goldcrest-qwen4-2026-12-31/REPLAY.md) · [Detailed measurements](experiments/goldcrest-qwen4-2026-12-31/measurements/)

## 31 December · What changed in Gufo 0.46 and Halogen?

[The comparison](experiments/qwen4-halogen-gufo-2026-12-31/) separates Sébastien Chandonnet’s historical test, the Halogen HT5 model card and Gufo’s newer release data from our measurements. Across [all ten published depths](experiments/qwen4-halogen-gufo-2026-12-31/GUFO.md#release-data-versus-measured-builds), Gufo’s ordinary Q8 decode improved at ten and its Q8 DFlash2 rate improved at four. The proposed same-weight test would isolate engine changes.

## 31 December · Why does Gufo write faster?

[We timed the gaps between tokens](experiments/goldcrest-qwen4-decode-2026-12-31/). With DFlash-2, Goldcrest paused 341 times and Gufo paused 342. Gufo finished the six replies **2.23 seconds sooner**. With both drafters off, 2.04 seconds of that gap was already there.

[Five changes to Goldcrest’s target kernels](experiments/goldcrest-qwen4-decode-2026-12-31/OPTIMISATION.md) improved DFlash-2 decode by 4.87% on the paired runs. All 12 replies matched the release token for token. Gufo still leads.

[Goldcrest source and worker switches](https://github.com/LeoStehlik/goldcrest/blob/3964ab7e497281e249cf0d3675f92da0c9fda300/docs/QWEN4_DECODE.md) are available for the five-change build. The packaged 2026.12.5 worker remains the baseline.

## 30 December · What if Qwen4 guessed every token correctly?

[We gave Goldcrest the answers in advance](experiments/goldcrest-qwen4-oracle-2026-12-30/). The released verifier reached **222.3 tok/s** on four forced replays with free, perfect suggestions. The built-in drafter managed 73.9 tok/s generating its own text. In one test we put the same 51 mistakes in different places and got 137.6 or 90.1 tok/s. That changed which batch size won.

A scheduler kept alternating between seven tokens and three. [Trying one wide batch](experiments/goldcrest-qwen4-oracle-2026-12-30/ADAPTIVE.md) broke the cycle on all eight starting positions that got stuck. Over ten controlled GPU replays the same 5,120 tokens took 37.54 seconds instead of 42.11. The real drafter still has to pay for those extra guesses.

## 30 December · Goldcrest on Strix Halo, about 3,600 tok/s prefill

[Goldcrest read 32,768 tokens in 9.16 seconds](experiments/goldcrest-qwen4-2026-12-30/). Qwen4 Q8_0 averaged **3,577 tok/s** across six cold reads. Upstream Strata v0.2.45 averaged **2,135 tok/s** across two earlier reads on the same box and input. Our previous fork averaged 1,986 on the six-read rerun.

We went after speed and got more accurate expert calculations too. Relative RMS error against FP64 fell from 1.223% on our previous expert path to 0.052% on the new one. [Check both comparisons and the first-token margins](experiments/goldcrest-qwen4-2026-12-30/verify.py).

## 30 December · The second pass needed almost nine more minutes

[We trained five connections in Qwen4](experiments/qwen4-light-2026-12-30/). Forty updates on Strix Halo produced a 2.85 MiB adapter. At 25 minutes neither worker had made an edit. With equal token budgets, two passes scored 20/20 on the SQLite checks at 33m50s. One pass left an empty patch. An extra check found a table-name collision. On eight smaller repairs with two seeds each, two passes solved 12/16 against 10/16 for stock once we answered missing tool requests. The extra pass cost 37% more time in model calls.

## 30 December · Did we train Qwen4 past its best checkpoint?

[We went back to all seven saved adapters.](experiments/qwen4-early-2026-12-30/) Update 25 scored **9/60** on development answers and **14/14** on short programs. Update 900 scored **57/60** and **12/14**. On [a new SQLite ticket](https://github.com/LeoStehlik/local-llm-coding-bakeoff/tree/e2f2927925a44d59bcb3fd1138c2f57f9351337e/results/qwen4-early-2026-12-30/), both left empty patches. So did update 100 and an adapter we retrained for 72 steps from update 25. Stock single pass scored **19/20** at the same time limit.

## 29 December · All 10,240 experts fit. Why does Gufo still read Qwen4 faster?

[We tested the memory hypothesis on Tiercel](experiments/gufo-qwen4-prefill-2026-12-29/). A 131,072-token read took **79.32 s** on Skeptikal Strata 2026.12.3, **68.48 s** with two new HIP kernels and a second GPU queue, and **39.71 s** on Gufo 0.45.0. All the routed experts already fit. Bypassing the groups of 16 saved about 1% at 32K.

**[The 29 December deployment of 2026.12.4](experiments/gufo-qwen4-prefill-2026-12-29/RELEASE.md).** The combined path reads 32K at 2,044 tok/s, 16.1% faster than 2026.12.3. We verified the public binary against the measured worker. [Check cold reads and the serving proxy test](experiments/gufo-qwen4-prefill-2026-12-29/recheck.py). Single-pass Qwen4 remains the default for this model.

## 29 December · 900 updates and a very long first edit

[We trained a Qwen4 two-pass adapter on one Strix Halo](experiments/qwen4-t2-2026-12-29/). On 14 short coding tasks it solved 12, up from 10 with both drafters off. On a real OpenCode ticket it took **57m54s to make its first edit**. We found a gap in the 3,600 training examples. Every one began the answer with reasoning already closed.

[We added 72 updates](experiments/qwen4-t2-2026-12-29/continuation/) to teach the model when to act. One new subtitle ticket passed all 298 independent checks in a separate grading run. The coding agent handed back the patch in 1m55s. The [same SQLite ticket](https://github.com/LeoStehlik/local-llm-coding-bakeoff/tree/main/results/qwen4-t2-2026-12-29/retry) now finished in 18m26s with 13/14 acceptance checks and no detected long exact repeats. The legacy backend still failed on a generated key.

[What the coding agent repeated](https://github.com/LeoStehlik/local-llm-coding-bakeoff/blob/main/docs/qwen4-two-pass.md) · [Why a 159-token tool call spent ten seconds reading the prompt](https://github.com/LeoStehlik/openclaw-local-inference-research/tree/main/docs/findings/2026-12-29-qwen4-tools)

## 28 December · Should a short append change the answer?

[Qwen4 replay consistency](experiments/qwen4-replay-2026-12-28/) improved from **10/17 to 17/17** identical replies. The median repeat got quicker while the total cost of priming and replaying rose 18.9%. We kept both numbers. The [2026.12.3 single-pass preview](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/v2026.12.3) contains the replay change. The two-pass experiment remains separate.

## 26 December · Which answers could we trust?

**[A server accepted an integer as a merge verdict](experiments/strix-maintenance-2026-12-26/)**. R2.2 enforces the requested schema and preserves text after tool calls. Flash-Next now checks the image as well as its placeholder tokens before reusing draft history. We kept the [unexplained 3/7 short replay](experiments/strix-maintenance-2026-12-26/#we-couldnt-explain-four-short-replies) in the results.

**[28% less GPU routing time saved 48 ms across six Qwen4 replies](experiments/strix-maintenance-2026-12-26/router.md)**. The candidate matched 11,991,040 router scores. Its 0.41% elapsed advantage was too small to replace the R2 executable. The release includes the server changes.

[Qwen4 and two-pass Flash-Next coding results](https://github.com/LeoStehlik/local-llm-coding-bakeoff/blob/1c4b78ecc4730f2ad2a318c8674e7748430a759e/docs/glimmer-r5-qwen4-r2.md) · [API, image and queue tests](experiments/strix-maintenance-2026-12-26/#verify-the-records) · [Earlier builds](handoff.md)

## 22 December · Faster Qwen4 prefill and a Flash-Next correction

**7.90 seconds saved on 15 requests.** On Qwen4 the new projection pair took 38.7% less time at 4,096 rows. Through the packaged launcher the whole sequence went from **200.72 to 192.81 seconds**. The answers matched down to all 240 generated token IDs in each run.

The Flash-Next adapter and the model numbered 46 of 48 value heads differently. R2 corrects the order when loading the adapter. Both layouts scored **9/12** on the short probes. Use fresh session state for the new layout. Earlier coding results belong to the old one.

[Measurements and files](experiments/strata-v0.2.34-r2-2026-12-22/) · [Head order](experiments/strata-v0.2.34-r2-2026-12-22/#flash-next-head-order) · [Long-context checks](experiments/strata-v0.2.34-r2-2026-12-22/#long-contexts-on-both-profiles) · [Setup and rollback](https://github.com/LeoStehlik/skeptikal-strata/blob/skeptikal-techie-v0.2.34-gfx1151-r2/docs/SKEPTIKAL_TECHIE.md#what-changed-in-qwen-r2)

## 22 December · Reading a 590 tok/s Qwen4 result

[Three equal-length answers and one 611.6% competition score](experiments/qwen4-yukon-2026-12-22/). We recomputed a public Apple M5 Max run and looked at what the Radeon could borrow. The slowest prompt consumed 82% of generation time. These numbers belong to the Mac.

## 19 December · Five short jobs and a long conversation

I started a Qwen4 conversation, ran five small jobs and came back. With four parking slots, the oldest conversation was the first one out. Reading it again cost almost 24 seconds. With GDSF, Strata kept the costly one and read **23 fresh tokens out of 37,532**.

| Synthetic HTTP test | First comparison | Reverse order |
| --- | ---: | ---: |
| Oldest first, full reply | 23.695 s | 23.533 s |
| GDSF, full reply | 0.662 s | 0.711 s |

The 19 December Qwen4 build also enabled short checkpoints. It returned in **0.712 s**. Cold throughput was essentially unchanged. Flash-Next keeps the two-pass adapter and DFlash2. We tested the optional HybridSpec controller separately.

On a separate **live Discord turn** through OpenClaw, Qwen4 reused 502,414 of 505,703 cumulative input tokens over four calls. The final call needed **400 ms of prefill** and **64.88 s of generation**. The counters include repeated prefixes.

[Five cache runs](experiments/strata-v0.2.34-2026-12-19/#which-conversation-survives) · [Live timings](experiments/strata-v0.2.34-2026-12-19/#live-openclaw-conversation) · [Code case that still fails](experiments/strata-v0.2.34-2026-12-19/#a-correctness-check-that-still-fails) · [Flash-Next results](experiments/strata-v0.2.34-2026-12-19/#flash-next-window-comparison)

## 18 December · Coming back to a 180K Qwen4 conversation

I left a long conversation, asked a question in another one and came back. Qwen4 had to read 180,042 tokens again. Its snapshot needed **2,659 MiB** and the cache limit was **2,048 MiB**.

With an 8 GiB limit it read just **21 and 22 new tokens** on the two returns. Mean time to first visible content went from **119.478 s to 0.447 s** on the same executable. The smaller thread cost about 75 ms more on return. A new 180K prompt still took about two minutes.

[All six requests](experiments/qwen4-conversation-cache-2026-12-18/#coming-back-to-a-long-conversation) · [Restart tests](experiments/qwen4-conversation-cache-2026-12-18/#tiercel-service-check) · [Why I kept the draft threshold at 0.5](experiments/qwen4-conversation-cache-2026-12-18/#tuning-the-draft-threshold) · [Verify the release](experiments/qwen4-conversation-cache-2026-12-18/#verify-the-results)

**v0.2.33 R2** enabled the larger Qwen4 RAM budget and the wave32 expert router. The [SSD option](https://github.com/LeoStehlik/skeptikal-strata/blob/skeptikal-techie-v0.2.33-gfx1151-r2/docs/SKEPTIKAL_TECHIE.md#switching-conversations) is off in the download. Tiercel used it during that experiment and returned to RAM only afterwards. Its 180K first response after a clean restart took **0.889 s** once the service was ready. The restart itself took about 17 seconds. Flash-Next T2 is the same archive as v0.2.33.

## 17 December · Qwen4 reread 42 tokens instead of 5,681 after a tool call

A Qwen4 tool call came back as slightly different JSON. The engine read 5,681 tokens again to answer with a single number. Preserving how the model wrote the arguments cut that to 42 tokens. **3.779 s → 0.383 s** on the follow-up, two runs each way. [Check the four requests](experiments/strata-v0.2.33-2026-12-17/#the-tool-turn).

Counting the cold request and the follow-up together, mean time fell from **8.277 s to 4.870 s**. That is a 41.2% saving on the two HTTP requests. It excludes tool execution. [Timing breakdown](experiments/strata-v0.2.33-2026-12-17/#both-requests-together) · [Public download checks](experiments/strata-v0.2.33-2026-12-17/#checking-the-public-release).

Both v0.2.33 builds passed on Tiercel. For this run Qwen4 was the default and Flash-Next was available on demand. I kept MTP depth 3 on Qwen4. The eight-request run took 34.600 s against R2’s 34.606 s. DFlash2 at window 5 was about 4% faster and changed four answers. [See the same-day comparison](experiments/strata-v0.2.33-2026-12-17/#which-drafter-for-qwen4) and [the two model checks](experiments/strata-v0.2.33-2026-12-17/#live-checks-on-tiercel).

## Pick a model

| Model | What I use it for | Where to start |
| --- | --- | --- |
| **[Qwen4-35B-A3B](by-model/qwen4-35b-a3b/)** | Chat through OpenClaw. Q8_0 weights, BF16 per-layer embeddings, one pass. | [Goldcrest 2026.12.6](experiments/goldcrest-qwen4-2026-12-31/) · [2026.12.5 prefill](experiments/goldcrest-qwen4-2026-12-30/) · [R2.2 server](experiments/strix-maintenance-2026-12-26/) · [R2 prefill](experiments/strata-v0.2.34-r2-2026-12-22/#qwen4-through-the-packaged-launcher) · [v0.2.34](experiments/strata-v0.2.34-2026-12-19/) · [180K returns](experiments/qwen4-conversation-cache-2026-12-18/) · [Strata vs Vulkan](experiments/strata-gfx1151-2026-12-16/) · [Faster prefill with identical answers](experiments/qwen4-exact-injection-2026-12-16/) |
| **[Qwen3.8 Flash-Next](by-model/qwen3.8-flash-next/)** | Coding in OpenCode. Two passes with the Fateev adapter and DFlash2, in an isolated coding session. | [Goldcrest v2027.1.2](experiments/goldcrest-flash-next-2027-01-02/) · [R2.2 image check](experiments/strix-maintenance-2026-12-26/#why-flash-next-needed-a-new-executable) · [R2 adapter](experiments/strata-v0.2.34-r2-2026-12-22/#flash-next-head-order) · [v0.2.34](experiments/strata-v0.2.34-2026-12-19/#flash-next-window-comparison) · [Loop tests](experiments/strata-flash-next-loop/) · [Coding results](https://github.com/LeoStehlik/local-llm-coding-bakeoff) |
| **[Qwen3.8-27B](by-model/qwen3.8-27b/)** | Earlier dense model on llama.cpp Vulkan. The launch scripts at the root of this repo belong to this setup. | [Install](docs/INSTALL.md) · [Q4 and Q5 measurements](docs/BENCHMARKS.md) |
| **[Qwen3.6-35B-A3B](by-model/qwen3.6-35b-a3b/)** | Earlier ROCm FP4 and MTP experiments. Retired from daily use. | [Original setup](docs/QWEN36-ROCMFP4-MTP.md) · [Why we stopped using it](https://github.com/LeoStehlik/qwen3.6-35b-a3b-strix-halo/blob/main/docs/OPERATIONAL-SETBACK.md) |

## Earlier download · v0.2.32 R2

The [Strata fork](https://github.com/LeoStehlik/skeptikal-strata/releases) publishes the binaries and checksums. The [R2 release](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/skeptikal-techie-v0.2.32-gfx1151-r2) packages the [Qwen4 engine](https://github.com/LeoStehlik/skeptikal-strata/commit/7a3dfa8fd1de783b85afa3d22f2a1f1391f9cd49) used on 16 December. The [first release](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/skeptikal-techie-v0.2.32-gfx1151) predates exact HC injection. R2 kept the original Flash-Next archive. The v0.2.33 study rebuilt both executables.

On Tiercel, Qwen4 cold prefill improved **8.7–9.2%** across 4K, 16K and 64K. A 65,536-token request finished in **40.89 seconds**, down from **44.55**. [Check the matched runs](experiments/qwen4-exact-injection-2026-12-16/). In a [separate live check](experiments/qwen4-exact-injection-2026-12-16/#live-deployment) the engine reached **1,637 tok/s** on a 19,144-token request and reused **99.89%** on the next turn. [Run the downloaded kernel without loading the model](experiments/qwen4-exact-injection-2026-12-16/R2.md).

## Check the numbers

These scripts check the Qwen measurements, request hashes and recorded outputs with Python 3.10 or later. No GPU or model weights are required.

```sh
git clone https://github.com/LeoStehlik/qwen-strix-halo.git
cd qwen-strix-halo
python3 -B experiments/strata-v0.2.34-r2-2026-12-22/verify.py
python3 -B experiments/qwen4-yukon-2026-12-22/verify.py
python3 -B experiments/strix-maintenance-2026-12-26/verify.py
python3 -ISB experiments/qwen4-replay-2026-12-28/verify.py
python3 -ISB experiments/qwen4-t2-2026-12-29/verify.py
python3 -ISB experiments/qwen4-t2-2026-12-29/continuation/verify.py
python3 -ISB experiments/gufo-qwen4-prefill-2026-12-29/verify.py
python3 -ISB experiments/gufo-qwen4-prefill-2026-12-29/recheck.py
python3 -ISB experiments/goldcrest-qwen4-2026-12-30/verify.py
python3 -ISB experiments/goldcrest-qwen4-2026-12-31/verify.py
python3 -ISB experiments/qwen4-halogen-gufo-2026-12-31/verify.py
python3 -ISB experiments/qwen4-light-2026-12-30/verify.py
python3 -ISB experiments/qwen4-early-2026-12-30/verify.py
python3 -B experiments/strata-v0.2.34-2026-12-19/verify.py
python3 -B experiments/qwen4-conversation-cache-2026-12-18/verify.py
python3 -B experiments/strata-v0.2.33-2026-12-17/verify.py
python3 -B experiments/qwen4-exact-injection-2026-12-16/verify.py
```

For a fresh hardware run, try the [Qwen R2 procedure](https://github.com/LeoStehlik/skeptikal-strata/blob/skeptikal-techie-v0.2.34-gfx1151-r2/docs/QWEN_R2.md#reproducing-the-checks), the [v0.2.34 fixtures](experiments/strata-v0.2.34-2026-12-19/#repeat-the-tests), the [two-thread replay](experiments/qwen4-conversation-cache-2026-12-18/#reproducing-the-conversation-test), the [v0.2.33 replay guide](experiments/strata-v0.2.33-2026-12-17/REPLAY.md) or the [R2 reproduction guide](experiments/qwen4-exact-injection-2026-12-16/REPRODUCE.md). For real workloads, see the [OpenClaw tool call at 144K](https://github.com/LeoStehlik/openclaw-local-inference-research/blob/main/docs/findings/2026-12-16-strata-qwen4.md) and [time to a working patch](https://github.com/LeoStehlik/local-llm-coding-bakeoff).

[Change log](CHANGELOG.md) · [Contributing measurements](CONTRIBUTING.md) · [Security](SECURITY.md) · [MIT licence](LICENSE) for our code and documentation. Model weights and third-party runtimes keep their own licences.

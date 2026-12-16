# Qwen on AMD Strix Halo

I run Qwen on **Tiercel**, an AMD Ryzen AI Max+ 395 with a Radeon 8060S (`gfx1151`) and 128 GB of unified memory. This is where I keep the measurements, the scripts to check them and the experiments that made things worse.

**[Download the Skeptikal Techie Strata builds](https://github.com/LeoStehlik/Strata/releases/tag/skeptikal-techie-v0.2.32-gfx1151)** · [Install them](https://github.com/LeoStehlik/Strata/blob/skeptikal-techie-v0.2.32-gfx1151/docs/SKEPTIKAL_TECHIE.md) · [See what runs on Tiercel](handoff.md)

## Pick a model

| Model | What I use it for | Where to start |
| --- | --- | --- |
| **[Qwen4-35B-A3B](by-model/qwen4-35b-a3b/)** | Francis on Discord through OpenClaw. Q8_0 weights, BF16 per-layer embeddings, one pass. | [Strata vs Vulkan](experiments/strata-gfx1151-2026-12-16/) · [Faster prefill with identical answers](experiments/qwen4-exact-injection-2026-12-16/) |
| **[Qwen3.8 Flash-Next](by-model/qwen3.8-flash-next/)** | Coding in OpenCode. Two passes with the Fateev adapter and DFlash2, in an isolated coding session. | [Loop tests](experiments/strata-flash-next-loop/) · [Coding results](https://github.com/LeoStehlik/qwen4-vs-qwen3.8-flash-next-coding-bakeoff) |
| **[Qwen3.8-27B](by-model/qwen3.8-27b/)** | Earlier dense model on llama.cpp Vulkan. The launch scripts at the root of this repo belong to this setup. | [Install](docs/INSTALL.md) · [Q4 and Q5 measurements](docs/BENCHMARKS.md) |
| **[Qwen3.6-35B-A3B](by-model/qwen3.6-35b-a3b/)** | Earlier ROCm FP4 and MTP experiments. Retired from daily use. | [Original setup](docs/QWEN36-ROCMFP4-MTP.md) · [Why we stopped using it](https://github.com/LeoStehlik/qwen3.6-35b-a3b-strix-halo/blob/main/docs/OPERATIONAL-SETBACK.md) |

## What’s in the download?

I publish the binaries and checksums in **[LeoStehlik/Strata Releases](https://github.com/LeoStehlik/Strata/releases)**. The v0.2.32 release has separate Linux packages for Qwen4 and Flash-Next. This repository holds the research.

On 16 December 2026, we deployed a [later Qwen4 source build](https://github.com/LeoStehlik/Strata/commit/7a3dfa8fd1de783b85afa3d22f2a1f1391f9cd49) on Tiercel. The **v0.2.32 archives do not include** its exact HC injection kernel. On a cold 65,536-token prompt it cut the time through the last token from **44.55 to 40.89 seconds**. The [separate live check](experiments/qwen4-exact-injection-2026-12-16/#live-deployment) reached **1,637 tok/s** on a 19,144-token request. The **99.89% reuse** was on the follow-up.

## Check the numbers

This checks the Qwen4 measurements, request hashes and recorded outputs with Python 3. It needs neither a GPU nor model weights.

```sh
git clone https://github.com/LeoStehlik/qwen-strix-halo.git
cd qwen-strix-halo
python3 experiments/qwen4-exact-injection-2026-12-16/verify.py
```

For a fresh hardware run, follow the [reproduction guide](experiments/qwen4-exact-injection-2026-12-16/REPRODUCE.md). For real workloads, see the [OpenClaw tool call at 144K](https://github.com/LeoStehlik/openclaw-local-inference-research/blob/main/docs/findings/2026-12-16-strata-qwen4.md) and [time to a working patch](https://github.com/LeoStehlik/qwen4-vs-qwen3.8-flash-next-coding-bakeoff).

[Change log](CHANGELOG.md) · [Contributing measurements](CONTRIBUTING.md) · [Security](SECURITY.md) · [MIT licence](LICENSE) for our code and documentation. Model weights and third-party runtimes keep their own licences.

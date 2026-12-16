# Qwen on AMD Strix Halo

I run Qwen on **Tiercel**, an AMD Ryzen AI Max+ 395 with a Radeon 8060S (`gfx1151`) and 128 GB of unified memory. This is where I keep the measurements, the scripts to check them and the experiments that made things worse.

**[Download Skeptikal Techie Strata v0.2.32 R2](https://github.com/LeoStehlik/Strata/releases/tag/skeptikal-techie-v0.2.32-gfx1151-r2)** · [Install it](https://github.com/LeoStehlik/Strata/blob/skeptikal-techie-v0.2.32-gfx1151-r2/docs/SKEPTIKAL_TECHIE.md) · [Check the binary](experiments/qwen4-exact-injection-2026-12-16/R2.md) · [See what runs on Tiercel](handoff.md)

## Pick a model

| Model | What I use it for | Where to start |
| --- | --- | --- |
| **[Qwen4-35B-A3B](by-model/qwen4-35b-a3b/)** | Francis on Discord through OpenClaw. Q8_0 weights, BF16 per-layer embeddings, one pass. | [Strata vs Vulkan](experiments/strata-gfx1151-2026-12-16/) · [Faster prefill with identical answers](experiments/qwen4-exact-injection-2026-12-16/) |
| **[Qwen3.8 Flash-Next](by-model/qwen3.8-flash-next/)** | Coding in OpenCode. Two passes with the Fateev adapter and DFlash2, in an isolated coding session. | [Loop tests](experiments/strata-flash-next-loop/) · [Coding results](https://github.com/LeoStehlik/qwen4-vs-qwen3.8-flash-next-coding-bakeoff) |
| **[Qwen3.8-27B](by-model/qwen3.8-27b/)** | Earlier dense model on llama.cpp Vulkan. The launch scripts at the root of this repo belong to this setup. | [Install](docs/INSTALL.md) · [Q4 and Q5 measurements](docs/BENCHMARKS.md) |
| **[Qwen3.6-35B-A3B](by-model/qwen3.6-35b-a3b/)** | Earlier ROCm FP4 and MTP experiments. Retired from daily use. | [Original setup](docs/QWEN36-ROCMFP4-MTP.md) · [Why we stopped using it](https://github.com/LeoStehlik/qwen3.6-35b-a3b-strix-halo/blob/main/docs/OPERATIONAL-SETBACK.md) |

## What’s in the download?

The [Strata fork](https://github.com/LeoStehlik/Strata/releases) publishes the binaries and checksums. **R2** packages the [Qwen4 engine](https://github.com/LeoStehlik/Strata/commit/7a3dfa8fd1de783b85afa3d22f2a1f1391f9cd49) running on Tiercel. The [first release](https://github.com/LeoStehlik/Strata/releases/tag/skeptikal-techie-v0.2.32-gfx1151) predates exact HC injection. Its Flash-Next archive carries over unchanged.

On Tiercel, Qwen4 cold prefill improved **8.7–9.2%** across 4K, 16K and 64K. A 65,536-token request finished in **40.89 seconds**, down from **44.55**. [Check the matched runs](experiments/qwen4-exact-injection-2026-12-16/). In a [separate live check](experiments/qwen4-exact-injection-2026-12-16/#live-deployment) the engine reached **1,637 tok/s** on a 19,144-token request and reused **99.89%** on the next turn. [Run the downloaded kernel without loading the model](experiments/qwen4-exact-injection-2026-12-16/R2.md).

## Check the numbers

This checks the Qwen4 measurements, request hashes and recorded outputs with Python 3. It needs neither a GPU nor model weights.

```sh
git clone https://github.com/LeoStehlik/qwen-strix-halo.git
cd qwen-strix-halo
python3 experiments/qwen4-exact-injection-2026-12-16/verify.py
```

For a fresh hardware run, follow the [reproduction guide](experiments/qwen4-exact-injection-2026-12-16/REPRODUCE.md). For real workloads, see the [OpenClaw tool call at 144K](https://github.com/LeoStehlik/openclaw-local-inference-research/blob/main/docs/findings/2026-12-16-strata-qwen4.md) and [time to a working patch](https://github.com/LeoStehlik/qwen4-vs-qwen3.8-flash-next-coding-bakeoff).

[Change log](CHANGELOG.md) · [Contributing measurements](CONTRIBUTING.md) · [Security](SECURITY.md) · [MIT licence](LICENSE) for our code and documentation. Model weights and third-party runtimes keep their own licences.

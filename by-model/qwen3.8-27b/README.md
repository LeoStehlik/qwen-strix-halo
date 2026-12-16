# Qwen3.8-27B on Strix Halo

[All models](../../README.md) · [Qwen3.8 Flash-Next on Strata](../qwen3.8-flash-next/) · [Qwen4 on Strata](../qwen4-35b-a3b/)

This is the earlier **dense 27B** deployment. The root launchers, `models.ini`, `models/SHA256SUMS` and the `qwen38-dflash2` service reproduce this llama.cpp Vulkan setup. The current Strata packages have their own launchers.

## Reproduce the Vulkan setup

Read the [installation cookbook](../../docs/INSTALL.md) for the Linux requirements, pinned weights and storage needs. The commands below fetch the runtime and both targets, then verify the local files.

```sh
git clone https://github.com/LeoStehlik/qwen-strix-halo.git
cd qwen-strix-halo
./scripts/download-runtime.sh
./scripts/download-models.sh
./scripts/verify-install.sh
```

To install and start the user service, run `./scripts/install-service.sh`. It exposes an OpenAI-compatible API on `http://127.0.0.1:8080/v1` by default. Check it from the repository root.

```sh
systemctl --user status qwen38-dflash2
curl http://127.0.0.1:8080/health
./smoke-test.py qwen3.8-27b-q4-fast
./make-vision-card.py
./smoke-test.py qwen3.8-27b-q4-fast --image vision-test-card.bmp
```

The router keeps one target resident. Both share a Q4_K_M DFlash2 drafter and an F16 vision projector.

| API model | Target | When it loads |
| --- | --- | --- |
| `qwen3.8-27b-q4-fast` | UD-Q4_K_XL | At startup |
| `qwen3.8-27b-q5-quality` | UD-Q5_K_XL | On demand |

## What worked

| DFlash2 width | Q4 decode | Q5 decode |
| ---: | ---: | ---: |
| 2 | 21.61 tok/s | 18.59 tok/s |
| **4** | **24.87 tok/s** | **20.73 tok/s** |
| 6 | 20.36 tok/s | 17.23 tok/s |

The [benchmark record](../../docs/BENCHMARKS.md) explains why we used width four and a single 245,760-token slot. In the four-client test, the first answer took 25.1 seconds with one slot, 52.7 with two and 102.6 with four. The [proxy](../../coalescing-proxy.py) lets simultaneous identical requests share a generation.

- [OpenClaw session](../../docs/OPENCLAW-LIVE-TRACE.md). The initial 152,781-token request took 9m32s. The next ten cached tool turns had a median of 47.5s.
- [OpenCode Q5 case study](../../docs/OPENCODE-Q5-CASE-STUDY.md). Four merged pull requests, 122 model turns and 72,053 generated tokens. Weighted decode fell from 21.68 tok/s below 25K context to about 14 above 100K.
- [Dense prefill investigation](../../docs/PREFILL-RETURN-2026-11-05.md) and [raw profiles](../../evidence/prefill-2026-11-05/). On the 64K diagnostic, quantised dense matrix multiplication used 62.65% of GPU time.

## Reference configuration

| Setting | Value |
| --- | --- |
| Portable runtime | llama.cpp Vulkan v0.8.0, build 11001, commit `629d2f7b4`. The later checkpoint trial used `a82001bd3`. |
| KV cache | Q8_0 target, F16 draft, 24 GiB host prompt cache |
| Batches and threads | 2,048 logical and physical batch, 16 generation and 16 batch threads |
| Vision and attention | 1,024 image-token minimum, flash attention on |
| Client sampling for tool calls | Temperature 0.2, top-p 0.95, top-k 20, min-p 0, presence penalty 0, repeat penalty 1.0 |

[Architecture](../../docs/ARCHITECTURE.md) · [Tuning](../../docs/TUNING.md) · [OpenClaw integration](../../docs/OPENCLAW.md) · [ROCm and vLLM investigation](../../docs/ROCM-VLLM.md) · [Client comparison plan](../../docs/AGENT-CLIENT-BENCHMARKS.md) · [Troubleshooting](../../docs/TROUBLESHOOTING.md) · [Sources](../../docs/REFERENCES.md)

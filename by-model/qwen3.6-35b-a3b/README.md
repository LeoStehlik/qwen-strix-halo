# Qwen3.6-35B-A3B on Strix Halo

[All models](../../README.md) · [Dedicated Qwen3.6 repository](https://github.com/LeoStehlik/qwen3.6-35b-a3b-strix-halo) · [The dense model that followed](../qwen3.8-27b/)

We tested ROCm FP4 weights with multi-token prediction (MTP). In the [31 October setup](../../docs/QWEN36-ROCMFP4-MTP.md), a 28,761-token prompt in the 32K test reached 838.91 tok/s prefill and 101.16 tok/s decode. Draft acceptance mattered. Across other continuations, generation ranged from 69.79 to 129.92 tok/s.

We took it out of daily OpenClaw use on 5 November. One real turn generated 32,768 tokens without giving the user an answer. The [incident report](https://github.com/LeoStehlik/qwen3.6-35b-a3b-strix-halo/blob/main/docs/OPERATIONAL-SETBACK.md) separates the observed failures from possible causes.

The original deployment snapshot stays here. The dedicated repository holds the [patches and experiments](https://github.com/LeoStehlik/qwen3.6-35b-a3b-strix-halo/blob/main/docs/EXPERIMENTS.md), [validation results](https://github.com/LeoStehlik/qwen3.6-35b-a3b-strix-halo/blob/main/docs/VALIDATION.md) and [handoff](https://github.com/LeoStehlik/qwen3.6-35b-a3b-strix-halo/blob/main/handoff.md).

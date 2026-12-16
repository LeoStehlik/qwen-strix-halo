# Flash-Next experiments by question

[Flash-Next builds and timings](README.md) · [All models](../../README.md)

These November 2026 measurements used earlier versions of Strata. The [December loop study](../../experiments/strata-flash-next-loop/) added a second pass. Keep those results separate when comparing speeds.

## Where did the time go?

- **Reading long prompts.** [The 7 November baseline](../../docs/STRATA-PERFORMANCE-2026-11-07.md), [performance targets](../../docs/STRATA-NEXT-TARGETS-2026-11-07.md), [optimisation decisions](../../docs/STRATA-OPTIMIZATION-CHECKPOINT-2026-11-07.md) and [raw controls](../../evidence/strata-performance-2026-11-07/) show how we chose the first profile.
- **Generating tokens.** [Repeated runs at 49K and 197K](../../docs/STRATA-DECODE-ASSESSMENT-2026-11-08.md) measured about 40–41 tok/s. [Raw decode data](../../evidence/strata-decode-2026-11-08/) · [Draft window](../../docs/STRATA-MTP-WINDOW-2026-11-07.md) · [Cost-aware MTP](../../docs/STRATA-MTP-COST-2026-11-07.md)
- **Reusing context.** The [checkpoint design](../../docs/STRATA-CACHE-BOUNDARY-2026-11-07.md) and [first live trial](../../docs/STRATA-CACHE-LIVE-TRIAL-2026-11-07.md) led to the [8 November fix](../../docs/STRATA-CACHE-MISSES-2026-11-08.md). [Prefix data](../../evidence/strata-cache-2026-11-08/) · [Short reads](../../docs/STRATA-SHORT-READ-2026-11-07.md) · [Small batches](../../docs/STRATA-SMALL-BATCH-2026-11-07.md)
- **Waiting for tools.** The [turn timeline](../../docs/STRATA-TURN-LATENCY-2026-11-07.md) separates model time from tool and client waits. A [compact-tool interface failure](../../docs/OPENCLAW-TOOL-SURFACE-FAILURE-2026-11-08.md) had a separate cause. [Parser evidence](../../evidence/openclaw-tool-surface-2026-11-08/)

## What did the GPU tests rule out?

| Question | Finding and evidence |
| --- | --- |
| How close were we to the memory limit? | [Measured performance envelope](../../docs/STRATA-PERFORMANCE-ENVELOPE-2026-11-12.md). The host sustained roughly 242 GB/s of reads. The estimated 8 GB of work per speculative window counts logical payload. [Tools](../../experiments/strata-envelope/) · [Measurements](../../evidence/strata-envelope-2026-11-12/) |
| Did scheduling help? | The [Q5_1 prototype](../../experiments/strata-decode-q51/) gained 2.00% at 49K and 1.73% at 197K. We kept it experimental. [Research plan](../../docs/STRATA-KERNEL-RESEARCH.md) · [External profiling](../../docs/STRATA-RESEARCH-PROGRAM-2026-11-11.md) · [Results](../../evidence/strata-research-2026-11-11/) |
| Could we improve projections? | [Row padding](../../docs/STRATA-PROJECTION-PADDING-2026-11-07.md) already ran by default. [Projection profile](../../docs/STRATA-PROJECTION-PROFILE-2026-11-07.md) · [Block grouping](../../experiments/strata-projection-grouping/) · [GPU clock policy](../../docs/STRATA-CLOCK-POLICY-2026-11-07.md) |
| Could we speed up expert execution? | [Instruction trace](../../docs/STRATA-EXPERT-ATT-2026-11-07.md) · [Routing replay](../../experiments/strata-expert-profile/) · [Cooperative epilogue](../../experiments/strata-cooperative-epilogue/) · [Persistent dispatch](../../experiments/strata-f16-persistent-dispatch/) |
| Was spare RAM enough? | [Capacity](../../docs/STRATA-EXPERT-WEIGHT-CAPACITY-2026-11-07.md) was only part of the cost. [Prepared activations](../../docs/STRATA-EXPERT-PREPARED-2026-11-07.md), the [FP16 loader](../../docs/STRATA-EXPERT-PREPARED-WEIGHTS-2026-11-07.md) and [compact weights](../../docs/STRATA-EXPERT-COMPACT-WEIGHTS-2026-11-07.md) failed to deliver a repeatable gain including preparation. |
| How did we test attention? | [Captured selections](../../experiments/strata-attention-replay/) · [Prepared rows](../../experiments/strata-attention-rows/) · [Native INT8 conversion](../../experiments/strata-attention-native-i8/) |

## Reproduce an earlier deployment

- **6–7 November.** [Recovery plan](../../docs/STRATA-RECOVERY-2026-11-06.md) · [GPU recovery](../../docs/STRATA-RECOVERY-RESULT-2026-11-06.md) · [Host evidence](../../evidence/strata-2026-11-06/) · [First GPU load](../../docs/STRATA-FIRST-LOAD-2026-11-07.md) · [OpenClaw connection](../../docs/STRATA-OPENCLAW-2026-11-07.md) · [Load evidence](../../evidence/strata-2026-11-07/)
- **8 November.** [Packaged installation and restart checks](../../docs/STRATA-FLASH-NEXT.md)
- **20 November.** [Engine survey](../../docs/ECOSYSTEM-REVIEW-2026-11-20.md) · [DFlash2 vs MTP](../../docs/STRATA-RELEASE-TRIAL-2026-11-20.md) · [Raw results](../../evidence/strata-release-2026-11-20/)

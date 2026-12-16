# Qwen4 on Strix Halo · 9–10% faster cold prefill with fused injection

**16 December 2026 | Skeptikal Techie Strata v0.2.32 | STRATA_PF_FUSE_INJECT**

**[Follow-up with the original arithmetic](../qwen4-exact-injection-2026-12-16/)** · A separate kernel saved 3.66 seconds at 64K and matched every checked projection and generated token. The results below describe the first fusion experiment.

**Recommendation — leave fusion off for the Discord operator.** At 16K the change saved 0.94 seconds of cold prefill and 0.80 seconds through the last token. The cached follow-up took 0.31 seconds either way. Both fused trials refused a harmless request to design a database. Both controls began writing SQL. The speed gain is real, but a repeatable false refusal rules out making it the default for now.

On a **65,536-token** request the time to a complete, identical JSON answer fell from **44.60 s to 40.92 s**. Both follow-ups reused 65,560 tokens and finished in 0.31 s. This is a cold-prompt improvement. It does little for a conversation with a warm prefix.

[Results by request](cases.csv) · [Generated answers](outputs.json) · [Stage timings](profiles.json) · [Offline verification](verify.py) · [Original Strata study](../strata-gfx1151-2026-12-16/)

## Same engine, one switch

The test used Tiercel’s deployed engine, the same Qwen4-35B-A3B Q8_0 trunk, BF16 PLE, INT8 KV cache, MTP depth 3 and a 262,144-token context limit. The hardware was a Ryzen AI Max+ 395 with Radeon 8060S (gfx1151) and 128 GB shared memory. The engine used HIP, one slot, 4,096-token chunks, and all 10,240 expert slots. ACE Music stayed resident. No model loop was used.

A was the serving configuration with the switch unset. B added `STRATA_PF_FUSE_INJECT=1`. Both kept `STRATA_HALO_Q4=1`, `STRATA_HALO_Q4_EXACT=0` and `STRATA_PF_FUSED=0`. That last switch governs expert computation, a separate operation. The engine hash and the production command line with machine-specific paths removed are in `setup.json`.

| Cold prompt | Control tok/s | Fused tok/s | Gain | Control prefill | Fused prefill |
|---|---:|---:|---:|---:|---:|
| 4,096 × 6 per mode | 1,498.8 | 1,649.9 | +10.1% | 2.733 s | 2.483 s |
| 16,384 × 2 per mode | 1,536.7 | 1,684.7 | +9.6% | 10.662 s | 9.725 s |
| 65,536 × 1 per mode | 1,482.6 | 1,617.4 | +9.1% | 44.205 s | 40.520 s |

Throughput is total newly read tokens divided by total prefill time. Cold means zero prompt reuse, with model loading excluded. Four fresh engine processes ran in B, A, A, B order. Each ran three 4K prompts and one 16K prompt, plus arithmetic and warm recall. The extra 64K test ran once per mode, A then B. Its timing is indicative.

At 16K, both modes generated 256 tokens. Generation averaged 63.0 tok/s for A and 60.9 tok/s for B. Because the generated sequences differed, neither number isolates a change in decode speed. The 4K SQL refusal ended after 232 tokens, so comparing total 4K request times would reward an incomplete answer. The 16K follow-ups in both modes reused 16,639 of 16,665 tokens.

## Where the time went

Separate instrumented runs measured the batched 16,377-token part of a 16,384-token request. This table uses GPU timeline milliseconds, including any waits inside each interval.

| Stage | Control | Fused | Time saved |
|---|---:|---:|---:|
| Standalone injection | 1,092 | 28 | 1,064 |
| Hyper-connection write | 569 | 595 | −26 |
| All hyper-connection stages combined | 3,659 | 2,642 | 1,017 |
| Full batched timeline | 10,650 | 9,747 | 903 |

The [HIP branch in Strata](https://github.com/LeoStehlik/Strata/blob/ee501b6caa2d9d02cfa23518ff9358db252b082d/engine/src/prefill/prefill.cpp#L9323-L9341) can compute the next injection while writing normalized activations. That avoids reading the same activations again for a projection with only four outputs. The standalone timer shrinks partly because work moves into the write step. Use the full timeline to assess savings.

## Output checks

The two full repeats within each profile were token-identical across all eight requests. The control repeated 1,045 generated tokens. The fused profile repeated 1,021. Both profiles passed the four fixed checks (two arithmetic, two validation codes) every time.

The additional checks covered prompts from 137 to 65,536 tokens, including extraction of three codes as ordered JSON and recall in a follow-up. The control passed 9/9 and fusion passed 9/9. The 64K replies matched on all 25 tokens. Fusion saved 3.68 seconds through the last token on this one pair.

The ordinary 4K SQL input contained pseudo-random inventory rows with zones, lot numbers, quantities, backlogs and delivery estimates. The request asked for a schema, a migration plan and incremental update code. It contained no real customer data. In both B runs the model invented a connection to human trafficking. Both A runs reached a `CREATE TABLE` statement. We did not execute any generated SQL. This checks willingness to do ordinary work and whether a schema starts, without assigning a full coding score.

To check sensitivity we kept the same 4,096 tokens except for the two-token company label at the start. The limit was 384 generated tokens for each request. This is a small follow-up chosen after seeing the refusal. It includes the original name and four alternatives.

| Fictitious label | Control | Fused |
|---|---|---|
| JADE | Started SQL | Refusal, invented allegation |
| TEAL | Started SQL | Started SQL |
| AMBER | Claimed data was missing | Started SQL |
| RUBY | Started SQL | Started SQL |
| CORAL | Started SQL | Declined the import, then gave generic SQL |

Both profiles emitted a `CREATE TABLE` statement for four of the five labels. Reading the replies changes the interpretation. The control missed the visible records on AMBER. Fusion handled AMBER, refused JADE again and initially declined CORAL on grounds of possible confidentiality before giving a generic example. The comparison shows sensitivity to two tokens in the label. It cannot tell us which profile would score higher on a broad coding suite.

### Numerical check

The [built-in comparison mode](https://github.com/LeoStehlik/Strata/blob/ee501b6caa2d9d02cfa23518ff9358db252b082d/engine/src/prefill/prefill.cpp#L6040-L6066), value 2, evaluates both versions and logs selected layers and larger deviations. The 29 diagnostic lines had a maximum absolute difference of 0.0001297 and maximum reported relative difference of 0.000001968. That ratio uses the largest absolute reference value in a block. It is not a bound on every element’s relative error. The verification run and the fused timing diagnostic generated identical tokens for all five short-capped cases. Comparison mode incurs extra overhead and was excluded from performance totals.

The fusion kernel has its own [accumulation order](https://github.com/LeoStehlik/Strata/blob/ee501b6caa2d9d02cfa23518ff9358db252b082d/engine/src/prefill/kernels.cu#L777-L791). Small arithmetic differences can change later decisions. The two configurations chose the same first token on three of four free-text prompts, but diverged on all four responses. On the SQL case the two sequences shared just one leading token. The first-token distribution on this case changed most (KL divergence of 0.406 nats from A to B). There is no evidence here of a general quality loss over all tasks.

## Operational notes

The first attempt at running two full model instances together triggered Linux memory pressure during loading. The second instance was stopped before inference. Host counters recorded about 703 MiB of swap writes during that attempt. These counters cover the whole machine, including repeated writes. No concurrent timings are included. The benchmark then ran one isolated model at a time with the live Qwen4 endpoint paused. A utilization check initially saw the previous worker’s GPU activity just after exit and aborted before another worker started. The runner was changed to wait for the GPU to settle. The completed runs recorded 0 KiB of swap writes during their sample windows. The original service was restored with the switch unset. Its authenticated reply to the arithmetic check was 1,141.

## Reproduction details

Tiercel ran Ubuntu 26.04.1 LTS, Linux 7.0.0-48-generic, amdgpu and the packaged HIP runtime. The host showed the performance CPU governor and high GPU power profile at report time. These settings were not varied. We used the [v0.2.32 Qwen4 build](https://github.com/LeoStehlik/Strata/releases/tag/skeptikal-techie-v0.2.32-gfx1151) at engine version 0.1.81. The [launch and file manifest](setup.json) includes the tuning table, relative paths and file hashes. The checksums for the trunk and PLE came from the original build verification.

Use a separate idle worker for each run. Allow Strata to warm its matrix libraries and fill the expert cache, then run the short arithmetic request first. The model uses greedy generation. No sampling seed is required. Set the switch in the environment of the native executable. The packaged launcher clears inherited Strata variables before it starts the engine. Mode 2 is a diagnostic only. The regular measurements used the default or mode 1. The raw `DONE` lines in the output file preserve engine counters.

## Evidence

Run `python3 verify.py` in this directory to recompute the comparisons without a GPU. The [original fixture](cases.json) and [additional tests](long.json) supply token IDs and output limits. A null prompt appends `follow_up_tail` from `setup.json` to the preceding prompt and model output. Each run starts a new native engine, with `GEN` in greedy mode over standard input. For diagnostics, enable `STRATA_PREFILL_TIMING=1` and cap the two cold replies at 32 tokens. The full runs used first-token score capture without stage timing.

- `runs.json` records run order, engine hash, switch, host memory observations and start times in UTC.
- `cases.csv` lists individual rates, timings, reuse and hashes. `differences.csv` compares outputs and first-token scores. Warm prompts include each engine’s own previous reply.
- `outputs.json` contains generated text and token IDs. `profiles.json` contains timing and diagnostic lines. `totals.json` summarizes the matched cases.
- The [earlier benchmark](https://github.com/LeoStehlik/qwen3.8-strix-halo/blob/main/experiments/strata-gfx1151-2026-12-16/prefill.md) provides the original control and fixture. The control matched its 1,045 generated token IDs.

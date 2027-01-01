# Expert layouts, final checkpoint and rejected changes

[Study](../README.md) · [Experiment index](README.md) · [Run plans](plans.jsonl) · [Timing records](timing.jsonl)

These are the observations in the order they were made on 1 January 2027. In these notes “the release” means v2026.12.6 unless stated otherwise. The paths, plan names and build IDs identify experiments on Tiercel. Use the [public replay instructions](../REPLAY.md) in a fresh checkout. Some observations concern variants that were rejected.

## Separating the weights from their scales

In the resident Q8_0 format each block has two scale bytes followed by 32 signed bytes. Moving all the scale bytes to the end of a small panel lets the GPU load the values using aligned eight-byte reads. This is a rearrangement of the existing bytes. It preserves the half-precision scale and each signed integer.

I tested 48 alternative layouts and launch configurations in the expert gate and up projection, 54 in the expert down projection and 50 on each of three dense projection shapes. The checks included the quantised intermediate output of the gate and up operation, all eight widths, the final outputs or scratch buffers, and signals used by the reader. Each configuration passed the tests. The weighted timings use the width counts from the previous complete worker pass.

| Projection | Panel in Q8 blocks | Control μs | Selected μs |
| --- | ---: | ---: | ---: |
| Expert gate and up, typical groups | 256 | 170.323 | 160.788 |
| Expert down | 64 | 89.347 | 87.255 |
| Dense 2,048 → 8,192 | 256 | 79.724 | 78.660 |
| Dense 2,048 → 4,096 | 256 | 41.706 | 39.252 |
| Dense 4,096 → 2,048 | 256 | 42.695 | 39.911 |

Two qualifications matter. First, the gate and up test regressed at widths seven and eight when one expert handled a large group. In those cases the kernel reads both matrices a second time for entries beyond four. Second, one of the two width-one runs of the selected down kernel included several long pauses. I have kept it in the table. The other test order gave 85.688 μs over the eight widths. These are isolated estimates and cannot be added to predict the worker speed.

Reproduction uses `split66.py`, `split67.py` and `split68.py`. Run `bash b68 66 67 68` and `bash probes68 66a 67a 68a` in a fresh lab directory. The captures are `sp66a.log`, `sp67a.log` and `sp68a.log`. The selected rows are 40, 14 and 12/11/11. Use the same numbering in `modes66`, `modes67` and `modes68`.

## Can we store the Q8 scales in fewer bits?

I counted the original 16-bit scale fields in all 676 Q8_0 tensors in the model. In each case I also multiplied by 127, rounded to the closest BF16 value and converted back to FP16 after division by 127. That recovered every scale. The table shows how many fall outside a direct 10-bit encoding of the BF16 values with exponent fields from 120 through 127.

| Tensor group | Q8 blocks | Distinct scales | Outside direct range |
| --- | ---: | ---: | ---: |
| Routed experts | 1,006,632,960 | 989 | 9 |
| Output | 15,892,480 | 592 | 0 |
| Other Q8 tensors | 71,278,592 | 1,704 | 96,173 |
| All | 1,093,804,032 | 1,704 | 96,182 |

A 1,024-entry dictionary could represent all the expert scales. Direct truncation would lose information. Before implementing a dictionary I tested how much it might save using synthetic weights with scales deliberately restricted to 256 encodable values. I compared arithmetic reconstruction and a lookup table. The best 16-bit layout took 161.264 μs per gate and up call. The best 8-bit layout took 166.359 μs and the best 10-bit layout took 170.742 μs. I kept all 16 bits.

The first version of the synthetic test used the old byte stride between weight banks. The equality check failed on the second bank. I corrected the stride and reran all 42 configurations and the control. The figures above come from that complete pass only. The synthetic scale restriction was never applied to the model.

Sources in the lab include `bits65.py`, `entropy65.py`, `scale69.py`, `allscales71.cpp`, `allscales71.py`, `scale71.log`, `offline/scale71.npz`, `split70.py` and `sp70b.log`.

## Checking panel layouts in the worker

The first worker tried a second complete copy of the experts. It would have required another 31.875 GiB. During allocation, swap use increased from 0.971 to 2.012 GiB, above the 1 GiB increase allowed by the benchmark guard. The trial stopped before timing. The guard restored the original service and confirmed it was healthy. I kept the threshold unchanged.

I then changed the layout in place in the test process's private GPU allocation. Each workgroup transposes 256 blocks after loading all the original values. A scratch buffer of 816 MiB holds two chunks. For every chunk I compared the original bytes with a copy unpacked from the new representation. All **34,225,520,640 bytes** matched. The scratch buffer let the prompt kernels continue reading their usual layout one layer at a time. This adds prompt processing time, a separate cost outside the decode intervals.

I also tried the dense layout alone. Both the reader and the matrix multiplication read from the same packed buffers. I checked the bytes of all 110 dense matrices, 1,336,934,400 bytes in total.

| Worker, two 192-token outputs | First pass s | Subsequent passes s | Warm mean s | Mean saving μs per step | Median saving μs per step |
| --- | ---: | --- | ---: | ---: | ---: |
| In-place experts | 4.344871 | 3.598577, 3.586748 | 3.592663 | −18.2 | 98.1 |
| Control from the 102.88 build | 3.823819 | 3.591691, 3.586857, 3.591352 | 3.589967 | 0 | 0 |
| Dense only | 4.687729 | 3.620637, 3.626344, 3.626129 | 3.624370 | −232.5 | −230.2 |

All 22 answers matched. The first-pass delays are reported separately because the question here is whether the kernels still help once loaded. The dense change lost time across all widths. I removed it. The expert change saved 81–186 μs per step for widths one through four but cost 379–693 μs per step at widths five through eight. The next test checks groups where several tokens use the same expert.

Reproduction starts with `split72.py`, `in73.py`, `in73.inc` and `dense75.py`. Use `pair73.py` with `runs/ab74/1-dt64`, `runs/ab73/1-ps73` and `runs/ab75/1-ps75` in that order. The interrupted run is in `ab72.out`. For these short trials the cold and warm columns include each gap between output tokens. None of them replaces a full six-prompt trial.

## Reading an expert only once for a group of up to eight

A token can route to the same expert as several other proposed tokens. The previous kernel staged four activation vectors for the gate and up matrices. If five or more tokens selected an expert, it would revisit the same weights. I tested 41 alternatives, including conditional cache hints and a single pass covering all eight rows. The selected version stages the first four activation vectors and reads any remaining vectors directly. It still uses the original arithmetic and Q8_1 conversion.

Across the typical synthetic groups the control took 168.931 μs per gate and up call. The best single pass took 153.534 μs. All configurations matched on each of the 14 group patterns and both test orders. I then compared the workers on the same pair of short prompts, with all eight outputs matching their reference tokens.

| Worker | First pass s | Three repeats s | Warm mean s |
| --- | ---: | --- | ---: |
| 102.88 control | 3.823819 | 3.591691, 3.586857, 3.591352 | 3.589967 |
| Single pass | 3.634879 | 3.556438, 3.562003, 3.554050 | 3.557497 |

The mean saving over 148 aligned steps was 219.4 μs and the median was 187.8 μs. Gains ranged from 80 μs at width one to 498 μs at width eight.

### Repeating the six-prompt trial

The measured decode rate was **101.96 tok/s** across both orders, 13.1% above the 90.17 tok/s release checkpoint. These are fresh workers using the same fixed inputs and settings with conversation caching disabled. The rate counts every interval between the first and last token of each answer, including pauses. It excludes prefill.

| Prompt | Forward, s | Reverse, s | Combined tok/s |
| --- | ---: | ---: | ---: |
| Prose 4K | 6.107077 | 6.164849 | 83.280 |
| Code 4K | 3.226719 | 3.134887 | 160.651 |
| Prose 32K | 6.421007 | 6.543614 | 78.830 |
| Code 32K | 3.652677 | 3.742673 | 138.195 |
| Prose 128K | 6.251987 | 6.262431 | 81.666 |
| Code 128K | 3.947759 | 4.686283 | 118.369 |
| All six | 29.607226 | 30.534737 | **101.959** |

In order the rates were 103.5558 tok/s and 100.4102 tok/s. The longest gaps were 116.32 ms and 686.65 ms. Each pass had 1173 verification steps.
The averages by context length were 109.69 tok/s at 4K, 100.39 tok/s at 32K, 96.65 tok/s at 128K.

The mean time was 30.070981 seconds per pass. That was 0.268 seconds longer than the 102.88 control. Reaching 105 tok/s would require a further saving of 0.871 seconds or 743 μs per step with the same acceptance. Averaging the two orders for each build, 747 of the 1,173 matched steps ran faster. The median saving was 60.7 μs.

One 686.62 ms gap occurred after the nineteenth output token on the first prompt of the reverse pass, code at 128K. While this was happening, total system swap occupancy rose from 1.000 GiB to 1.178 GiB and APU power fell. This correlation does not establish a cause. The forward run had a 116.32 ms gap on code at 4K. Both remain in the measured totals.

Across the six prompts the sum of the times to first token, averaged over both orders, increased from 124.020 to 130.508 seconds, an increase of 6.488 seconds. These figures are separate from the decode rate. Reproduce the comparison with `python3 -B overhead79.py r64 r77`.

### Checking the result

Both orders matched all 3,072 ordinary tokens per pass. Both also matched the group lengths from all 1,173 verification calls and 4,248 rows in the draft replay. Four separate conversations produced the expected 2,052 tokens and 649 groups in 17.438002 seconds (117.44 tok/s). Those conversations are excluded from the timing set.

All 4,491 tokens from the 112 quality cases matched ordinary v2026.12.5, including its mistakes. The four committed score checks matched all 476 FP32 vectors of 248,320 entries each. The equality claims apply to these tests.

The worker converted the weights once in the private device allocation and checked the reverse conversion byte for byte. It used the 816 MiB scratch buffer for prompt processing. The extra cost of rebuilding the original layout during prefill is a reason to keep this build experimental.

### Reproduction

The additions to `f9e946e510394565c47e8d0bbc15dbb6af940935` are in `ps77.patch`. Relative to `dt64` the switches are `GC_SPLIT_GATE=2` and `GC_SPLIT_DOWN=1`. The draft pack, greedy settings, target and width policy are unchanged. The small test is `split76.py` with `sp76a.log`, row 22. Integration uses `grp77.py`. Compare the workers with `pair73.py runs/ab74/1-dt64 runs/ab77/1-ps77`.

| Lab file | SHA-256 |
| --- | --- |
| `binaries/ps77` | `5c20dd9412d3c91cbb01767cc3b64fe43399d3f3683372b585f809b4c192ded1` |
| `ps77.patch` | `0bb534cad27f0b10a85de0f8c09d1bbe45e49c0149860f3e8ca09720f4adf90f` |
| `checkpoint77.sha256` | `50227f93e023a041a67b4a455fdd9468af00b068d65f4a77fd99551c4c925bfe` |

The plan is `plans/r77.json`. From the January lab directory, `python3 -B bundle-next.py r77 r64` and `sha256sum -c checkpoint77.sha256` verify the data and the comparison against the previous build. This test did not change the live release.

## Do we still need the panel conversion?

I tried keeping the gate and up weights in the original 34-byte blocks while processing up to eight tokens together. I also rearranged rows within the new panels, including grouped loads of all four scales needed by a lane in the down projection. Each timed test ran in both orders. The gate and up column uses the typical routing groups. The down test cycles through 60 layers. All candidates matched their respective control buffers.

| Test | Alternatives | Control μs | Fastest alternative μs | Row |
| --- | ---: | ---: | ---: | ---: |
| Single pass on original storage vs older kernel | 48 | 168.891 | 168.068 | 37 |
| Gate and up, rearrange separated panels | 48 | 153.794 | 153.292 | 44 |
| Down, rearrange separated panels | 53 | 86.050 | 86.466 | 12 |

Keeping the original storage recovered little of the gain seen with aligned loads. Row 44 striped eight blocks across four successive rows and staged all eight activations. It would change both the prefill and decode readers to save an estimated 20 μs per step. I kept the simpler panel layout for the next worker.

Reproduce with `split78.py`, `split80.py` and `split81.py`, in that order. Build via `bash b68 78 80 81` and run `bash probes68 78a 80a 81a` in a clean lab directory. The captures are `sp78a.log`, `sp80a.log` and `sp81a.log`. Use `read52.py` to apply the eight measured width frequencies.


## Reading the rearranged expert weights during prefill

The original in-place experiment reconstructed the old format for every prompt chunk. That work happened before the first output token. I changed the two Q8 prefill kernels to read the separate panels in place. The 3,669-token prose input then recovered almost all the time it had lost. The 5,079-token code input still paid for a conversion on the smaller trailing chunk.

I then allowed the resident integer kernel to handle smaller groups in this mode. It uses the original 32-value dot products and FP32 scale sequence. The path for very few rows keeps Q8_1 inputs and now hands the gate and down kernels one record for all of the layer's routed entries. A generic fallback can still request the original layout.

I also extended the server's existing startup warmup to prepare the additional graphs used for branches and longer contexts. Building these graphs before the worker becomes ready makes startup longer. It avoids doing this work in a conversation.

| Worker | Mean prose time to first token, ms | Mean code time to first token, ms | First pair decode, s | Warm pair decode, s |
| --- | ---: | ---: | ---: | ---: |
| 102.88 control | 1,656.256 | 1,941.309 | 3.651629 | 3.594946 |
| Panels, conversion per chunk | 1,982.333 | 2,445.998 | 3.634879 | 3.557497 |
| Panels, direct large chunks | 1,663.221 | 2,189.690 | 3.612250 | 3.562242 |
| Panels, direct small chunks and graph warmup | 1,671.619 | 1,891.942 | 3.558176 | 3.554936 |

Each row uses four passes, each with a fresh prompt and 192 tokens out. The first-token means include all four passes. The warm comparison counts all gaps on passes two to four. These are isolated short tests. The last row used a diagnostic counter for the prompt path.

Compare `runs/ab79/2-dt64`, `runs/ab77/1-ps77`, `runs/ab79/1-pf79` and `runs/ab84/1-sm84` with `prefix82.py` and `pair73.py`. Use `pf79.py`, `eager83.py` and `tiny84.py` for the changes.

In the short test, startup window warmup went from 1,522 ms to 1,627 ms. The revised worker prepared 29 graphs and used them for all eight replies. On the repeated pairs it saved 270.3 μs per step on average, with a median of 249.9 μs relative to the 102.88 control. Each output matched the released reference. The diagnostic confirmed that the final code chunk contained 978 tokens and that neither prompt used the few-row path. That path needs a separate check on the shorter questions.

## Testing both prompt lengths and decode in fresh workers

The two passes delivered **103.57 tok/s** across 6,132 timed token intervals. That is 14.9% above the 90.17 tok/s checkpoint. The six cases have the same weight because each generated 512 tokens, with 511 timed intervals. The figure includes all gaps, and prefill is measured separately. Each pass used its own newly loaded worker, with the conversation cache disabled.

| Prompt | Forward, s | Reverse, s | Combined tok/s |
| --- | ---: | ---: | ---: |
| Prose 4K | 6.113209 | 6.075164 | 83.850 |
| Code 4K | 3.443660 | 3.117782 | 155.758 |
| Prose 32K | 6.455838 | 6.417794 | 79.387 |
| Code 32K | 3.664571 | 3.655862 | 139.609 |
| Prose 128K | 6.230917 | 6.170302 | 82.411 |
| Code 128K | 3.934843 | 3.926841 | 129.998 |
| All six | 29.843037 | 29.363746 | **103.569** |

In order the rates were 102.7375 tok/s and 104.4145 tok/s. The longest gaps were 347.03 ms and 39.19 ms. Each pass had 1173 verification steps.
The averages by context length were 109.01 tok/s at 4K, 101.22 tok/s at 32K, 100.87 tok/s at 128K.

The mean time was 29.603392 seconds per pass. The saving relative to 102.88 tok/s was 0.199 seconds. Reaching 105 tok/s would require a further saving of 0.403 seconds or 344 μs per step with the same acceptance. Averaging the two orders for each build, 1,012 of the 1,173 matched steps ran faster. The median saving was 176.9 μs.

The two rates were 102.74 and 104.41 tok/s. The forward run had one 347.01 ms gap after the 83rd code token at 4K. In the surrounding samples there was a burst of swap reads, with no change in the system count of allocation stalls or memory compactions. Those counters are system-wide and do not identify the cause of the gap. The reverse run had a largest gap of 39.18 ms. The two workers built 28 graphs during startup and two more later.

### Checking the result

Both orders matched all 3,072 ordinary tokens per pass. Both also matched the group lengths from all 1,173 verification calls and 4,248 rows in the draft replay. Four separate conversations produced the expected 2,052 tokens and 649 groups in 17.382949 seconds (117.82 tok/s). They are excluded from the six-prompt timing.

The 112 quality cases matched all 4,491 ordinary v2026.12.5 tokens including the original errors. The four committed score checks matched all 476 FP32 vectors of 248,320 entries each. Those tests establish equality on the inputs checked.


### Time to first token

On the 112 quality cases the waits for the first output token totalled 38.645 seconds, compared with 39.608 for the 102.88 control and 51.032 with the original panel conversion.

The figures below are the mean of the forward and reverse runs. Negative changes mean the first output token arrived sooner.

| Prompt | 102.88 control, s | Current worker, s | Change, s |
| --- | ---: | ---: | ---: |
| Prose 4K | 1.683 | 1.717 | +0.033 |
| Code 4K | 1.944 | 1.913 | -0.030 |
| Prose 32K | 9.117 | 9.113 | -0.003 |
| Code 32K | 12.775 | 12.771 | -0.004 |
| Prose 128K | 39.652 | 39.508 | -0.144 |
| Code 128K | 58.849 | 58.925 | +0.076 |
| All six | 124.020 | 123.948 | -0.072 |

Use `python3 -B overhead79.py r64 r84` to check this comparison.

### Reproduction

The additions to `f9e946e510394565c47e8d0bbc15dbb6af940935` are in `sm84.patch`. Relative to `dt64` the switches are `GC_SPLIT_GATE=2`, `GC_SPLIT_DOWN=1`, `GC_EAGER=1` and `GC_SMALL=3`. The draft pack, greedy settings, target and width policy are unchanged.

| Lab file | SHA-256 |
| --- | --- |
| `binaries/sm84` | `803d0749653bb645e0b6dd5fea9ac467788f3019d4fa4455d9adbf9c15ab83dd` |
| `sm84.patch` | `9f194d075b3fc81269c35132caa0d0b4d4e738de14b0f4c1b40c7159e79ff86a` |
| `checkpoint84.sha256` | `c560f634ef9d90291f16cf63b87a2e59c75aeb6c5b5cf9cfab78aa9f5c1d4cd5` |

The plan is `plans/r84.json`. From the January lab directory, `python3 -B bundle-next.py r84 r64` and `sha256sum -c checkpoint84.sha256` verify the data and comparison. This test did not change the live release.

## The dense projections work differently when the reader is active

I repeated the layout change for the Q8 dense projections using ordinary cached loads. Previously these reads had used a streaming hint. Each worker prepared the selected matrices once and verified their contents. The preparation involved 110 matrices and 1,336,934,400 bytes for the combined setting. The reader and projection both used the rearranged copy.

The two control workers bracketed the four alternatives. All 36 answers reproduced the first 192 tokens on the two short prompts. I compared the two repeated passes to the mean of the repeated controls by matching up their 148 verification steps. Positive values mean time saved.

| Matrices changed | First, s | Repeat 1, s | Repeat 2, s | Repeats, mean s | Mean saving, μs per step | Median saving, μs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Control | 4.131439 | 3.560392 | 3.556794 | 3.558593 | -3.9 | -3.9 |
| All three | 3.598360 | 3.558761 | 3.559440 | 3.559101 | -7.3 | +28.6 |
| Output, 2,048 rows | 3.568528 | 3.560457 | 3.565784 | 3.563121 | -34.5 | -27.8 |
| Gate, 4,096 rows | 3.561635 | 3.559004 | 3.553725 | 3.556364 | +11.2 | +11.4 |
| Input, 8,192 rows | 3.579788 | 3.550982 | 3.551049 | 3.551016 | +47.3 | +53.8 |
| Control | 3.566154 | 3.560907 | 3.553971 | 3.557439 | +3.9 | +3.9 |

Only the 8,192-row choice was faster on both repeats than any of the four control repeats. It saved 47.3 μs per step or about 0.20%. The gain is concentrated in widths one through four, with slower results at widths five, seven and eight. It also needs 713,031,680 extra bytes. I kept it as a candidate for another test.

The first control had a single 594 ms gap after the 24th code token. The surrounding worker samples show 21 major page faults, 240 KiB of storage reads and a peak of 20,664 KiB swapped out. Inference was running without simultaneous builds or GPU tests. These measurements do not identify a single cause. The table keeps this pass separate throughout.

On the first pass with just the 8,192-row matrices there was also a 10.27 ms gap after the 25th token within a predicted group. It is included in the cold total. All repeat passes matched the expected group lengths.

The source is `dense87.py`, the worker `de87` and plan `plans/ab87.json`. The modified timing harness `vm86.py` adds process-specific memory counters. Compare `python3 -B agg87.py runs/ab87/*-de87` and `python3 -B view86.py runs/ab87/1-de87`.

## Preparing normalized residuals just once

I tested a separate kernel to update each residual, calculate its squared norm contributions and store a scaled copy. That avoids recomputing them for each group of weight rows. I tried 30 combinations of direct and staged reads, different row counts, early weight reads and loop unrolling. All matched the full intermediate and output buffers on 32 sets of inputs in both orders at every width.

The original path averaged 32.796 μs per pair of projections. The fastest alternative averaged 34.781 μs. At widths five and six a few alternatives saved under 0.7 μs, too little to justify another activation buffer. Reproduce from `prep88.py`, `modes88`, `h88a.log` and `up41tab.py`.

## Sharing prompt weights across streams

The 3,669-token prose input and the first large chunk of the 5,079-token code input use two streams for some of the projections. The shorter code tail can run those same projections on just the main stream. Each stream previously kept its own converted FP16 weights. A trace showed another 170 allocations on that tail, 30 × 16.5 MiB, 40 × 2.25 MiB and 100 × 2.0625 MiB. That adds up to 791.25 MiB.

I checked this with a second trace. HIP's queue profiler crashed inside the runtime before the split worker was ready. The service recovered. A separate trace with the original expert layout and normal scheduling completed and matched all 672 output tokens. It reproduced the allocation counts. Its kernel names and timings were inconsistent with the graph dependencies, so I excluded it from all speed comparisons.

The new worker checks for an existing weight with the same device pointer, format, dimensions and padded stride. On a hit, it orders the first use on the new stream after the producing stream with a HIP event. The original owner keeps the allocation. The worker reported borrowing exactly 170 weights or 829,685,760 bytes.

The temporary buffer for checking the panel conversion held another 816 MiB. I made it possible to give that back after checking every expert. If a prompt needs the general-purpose path, it can reserve the buffer on first use.

I used six fresh workers and checked all 34 × 192 outputs against the short reference prefixes. All matched. The first and fifth workers bracket the candidate. Peak GPU use of system memory is from the device counter. It includes allocations made outside the worker. The sum of the two known allocation savings is 1,607.25 MiB. The larger change in the counter can include allocation rounding.

| Test in run order | Peak GTT GiB | First pair s | Repeated pairs s | Mean on repeats s |
| --- | ---: | ---: | --- | ---: |
| Control | 53.218 | 5.059127 | 3.552493, 3.552398 | 3.552445 |
| Shared weights | 52.144 | 3.586077 | 3.558478, 3.562039 | 3.560258 |
| Shared weights and release buffer | 51.347 | 3.559387 | 3.554866, 3.551978 | 3.553422 |
| Both and 8,192-row panels | 52.050 | 3.557820 | 3.549056, 3.551558 | 3.550307 |
| Control | 53.218 | 3.570779 | 3.552770, 3.564298 | 3.558534 |
| Both, force fallback on smaller chunks | 52.144 | 3.827493 | 3.551537 | 3.551537 |

The last worker requested the 855,638,016-byte workspace once. It reproduced every output. The first control had a single 1,516 ms gap at the 45th prose token, with zero new major page faults, zero swap used by this process and zero bytes read from storage during the surrounding samples. The worker used about a full CPU core through that gap while the GPU temperature and package power declined. A 245 ms gap also occurred on the first pass of the fallback test. None of these observations proves the cause of the pauses.

The small difference in repeated decode times is within the spread of the controls. I retained the two memory changes to reduce the live allocation. I kept the extra panels as a separate test option. Reproduce with `alloc89.py`, `runs/prof89/1-sm84`, `pad90.py` then `lazy90.py`, `ab90.py`, `summary90.py ab90 0 4` and `view86.py`. Worker `pad90` SHA-256 is `c79f9444905794bc42f46f8292ce30cd2db0e29b1d94485871bd28b390a3dd56`.

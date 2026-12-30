# How the rank-16 experiment ran

One AMD Strix Halo, Radeon 8060S, gfx1151. [Goldcrest 2026.12.5](https://github.com/LeoStehlik/goldcrest/tree/b448e7ee97749090d8f13c1dade78a0b9902281a) was the source baseline. We built a private Qwen4 worker from that revision and added the rank-16 reader, its HIP operators and two changes at the points where an extra pass forces the engine to save a layer output. The release on GitHub still runs its original code.

## How we chose the design

The earlier [four-mixer test](https://github.com/LeoStehlik/local-llm-coding-bakeoff/blob/e2f2927925a44d59bcb3fd1138c2f57f9351337e/docs/qwen4-two-pass.md#did-fewer-mixers-help) disabled twelve trained connections at inference. The other changes were still in place. That intervention cannot tell us what would happen if the smaller model had learned from zero.

We used the five positions in [Jason Titus's approach](https://blog.tiltastech.com/projects/looped-qwen4-controlled-reanalysis/), along with his approach to selecting verified traces. His [original step-40 checkpoint](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) and [later controlled analysis](https://blog.tiltastech.com/projects/looped-qwen4-controlled-reanalysis/) describe different training runs. We chose the first run's short schedule and borrowed the second study's idea of focusing on problems with mixed results. We did our own training on small Python maintenance problems. His benchmark numbers, training corpus and adapter files played no part in scoring this run.

Both paths load the same Q8_0 backbone and BF16 PLE. Both use a 4,096-token prefill batch, with wide prefill, speculative decoding and suffix drafting off. The fresh repair runs use no prompt or conversation cache. The OpenCode trial uses normal in-memory prefix caching. No files belonging to the deployed service were edited.

## Where the first pass enters the second

Call the input of layer 12 `x` and the function computed by layers 12 through 27 `F`. Save `m = F(x)`. Restart at `x` with a separate set of attention and recurrent states. An entry link uses both `m` and `x`. Four more before layers 15, 19, 23 and 27 can also read `m`. Only the output of the second traversal goes on to layer 28.

With every gate closed, both traversals compute `F(x)`. Feeding the exit straight back to the start would compute `F(F(x))`. We therefore expect equality for this specific initialisation when arithmetic and state handling agree. After training, the learned connections change the input of the second traversal.

The input has four 2,048-wide streams. Each low-rank map uses two randomly initialised factors. Two elementwise gates control the entry, and each later mixer has one gate. This is `(3 + 4 × 2) × 16 × 8,192 + 6 × 8,192 = 1,490,944` trainable parameters. We matched each correction to the recipient stream's RMS and applied bounded gates, following the [open-channel guide](https://github.com/jasontitus/loopedqwen-next/blob/8288d80a2ae6c81ce73a7fc45cfa6f6723b5f2fe/docs/OPEN_CHANNEL_V4_GUIDE.md). The base weights stayed frozen. There are no trainable changes within any of the 40 layers. No stop bonus, special close-token loss or output rewriting.

## The control that caught two arithmetic differences

The first five cases use 1, 31, 129, 687 and 1,537 input tokens. We compared the 248,320 FP32 scores before choosing a first token. Relative error below is the Euclidean norm of the score difference divided by the norm of the stock scores. Exact means the SHA-256 digests of the raw score arrays match.

| Input tokens | First worker | After the sigmoid change | After both changes |
| ---: | ---: | ---: | ---: |
| 1 | 2.45% | Exact | Exact |
| 31 | 6.65% | Exact | Exact |
| 129 | 11.94% | 11.94% | Exact |
| 687 | 17.77% | 17.77% | Exact |
| 1,537 | 19.34% | 19.55% | Exact |

On a one-token input, the first 12 layers agreed through the measured fields. At layer 12, 258 of 8,192 values differed. The largest absolute difference was 1.5e-08. Normally the next layer updates these streams with a fast sigmoid as part of the read. Saving them for the extra traversal used a different exponential. The new path uses the same fast exponential and fused multiply-add as the ordinary read.

The 129-token case sent 128 rows through the batch path. Just before layer 12, all 1,048,576 residual values agreed. Eight of the 512 inverse RMS values differed. We reused the stock fused normalisation kernel with a zero addend at boundaries where the residual had already been written. This preserved the arithmetic on this GPU. We did not independently identify an instruction inside the normalisation kernel as the cause.

In the original closed control the top token agreed on all five inputs, yet one of five 16-token continuations differed. After both changes all 1,241,600 first-step values and all 80 generated IDs matched. A nonzero test fixture changed all five first-step score arrays. Forcing a single pass in that loaded worker recovered stock. This is a control for the new rank-16 route. We have no evidence attributing the old adapter's repetition to either difference.

## How the training set was built

All 32 training problems were authored for this run. For each, the single-pass model received a Python maintenance request, one failing example and the broken source. It could read a fixture or the source before submitting one edit. We used the Qwen4 chat template at xhigh with sampling temperature 0.67, top-p 0.95 and top-k 20. The total output allowance was 2,048 generated tokens, shared across calls. Read results did not spend that budget. An early harness that stopped after one tool call could not handle an initial request to read tests. We let those attempts continue with the same first action and returned the requested fixture. All final arms used the same policy of up to two reads and one edit.

We used seeds 1171, 8117 and 5903 for training, 6043, 1553 and 737 for development, 3109 and 6431 for testing. Each follow-up used the original seed plus 127 times the number of returned tool results. The three groups have disjoint problem names. We did not include either SQLite ticket. The hidden checks compared outputs to independent reference implementations and checked that a known broken implementation failed and the reference passed. A second set of uncued inputs checked successful edits. Generated patches ran in an isolated offline container.

Of 96 training attempts, 62 passed both sets of checks. We kept 60 complete, distinct trajectories of 100 or more generated tokens on 31 tasks. Of the 24 attempts on eight separate development problems, 13 verified trajectories covering seven tasks were eligible. The loss is conditional on successful traces. It cannot measure free generation on failed tasks.

The sample schedule gave mixed-success tasks twice the weight. Forty updates at two sequences per update used 46 distinct trajectories, all 31 admitted tasks and 57,110 labelled positions including repeats. We supervised assistant-generated reasoning and tool actions, masking the input and tool results. Each token was weighted by `0.25 + 0.75 × (1 − p)` where `p` was the frozen projection's probability of the target token. The training loss was normalised per sequence. We used AdamW, four warm-up steps and a cosine decay. Peak gate learning rate was 0.0025 and peak matrix rate 0.00025. The gradients reached just the six zero gate vectors at update one and all 16 parameter tensors at update two.

## How close was the training calculation?

We captured the input of layer 12, output of layer 27 and final state from the real single-pass worker. The differentiable replay used Q8_0-derived frozen weights with FP16 expert maths. On one training sequence, FP16 replay was closer than simulated INT8 to both the middle and final states. Even the closer replay differed by 9.70% and 8.23% in relative RMS. Those are hidden-state errors on a single calibration sequence. The closed-adapter equality test above ran in the native binary, independent of this PyTorch approximation.

We exported each checkpoint to BF16, loaded it again and measured unweighted per-token negative log likelihood over 7,900 positions with fixed prefixes. The [protocol](protocol.txt) chooses the lowest mean loss among updates 8, 20 and 40, using the earlier update to break a tie. Comparing to zero is a separate check. All three of the candidates beat zero on this measure. No held-out coding result influenced selection.

| Update | Mean loss | Recorded token ranked first | File size |
| ---: | ---: | ---: | ---: |
| 0 | 0.236949 | 7,285/7,900 | 2.85 MiB |
| 8 | 0.234699 | 7,272/7,900 | 2.85 MiB |
| 20 | 0.229320 | 7,264/7,900 | 2.85 MiB |
| 40 (selected) | 0.227602 | 7,263/7,900 | 2.85 MiB |

At step 40, mean loss was 3.94% lower than at step zero. The top choice was the recorded token at 22 fewer positions. A model can put more probability on the target without making it its first choice. The recorded answer is one valid path through a problem. There can be several others.

The trainer took 10m49s, including model loading, calibration, validation and exports. The timed updates themselves took 8m47s. The training clock excludes generating the examples, grading, the capture pass, builds and the later evaluations. Peak PyTorch allocation reached 54.3 GiB.

## Does the trained entry actually read the first pass?

After selection we ran the exported entry on CPU against the 7,900 development positions. We left each layer-12 input alone and rotated its saved first-pass outputs by half a sequence within each example. With the closed adapter the entry returned the input exactly in both conditions. With update 40, every position changed. The RMS difference between the normal and rotated conditions was 1.29% of the original input RMS. With the correct states, the normal entry correction itself measured 1.65%. This shows sensitivity at the entry point. Whether the extra information helps is a separate question.

[Training evidence](training.json) includes the evaluation by sequence, schedule, gradient magnitudes, software versions and exported digests. [Closed controls](closed.json) record hashes of full score arrays and generated ID sequences. [Layer observations](boundary.json) give the first point of divergence. [Entry observations](entry.json) record sums of squares. [Native checks](device.json) compare the actual HIP bridge operations with the FP32 reference. No activations, private outputs, model weights, credentials or conversations are distributed.

## Measuring feedback in isolation

The [gate statistics](gates.json) describe the step-40 file `ckpt_best_alesha_v3.safetensors` and all four Goldcrest checkpoints. We loaded the verified files on CPU. For pass two of two we added the pass and remaining-depth offsets (both at slot zero) to the Titus base gates before tanh. Goldcrest has a fixed second pass and six direct gate vectors. We checked all 202 Titus LoRA output arrays and found no nonzero elements.

[The comparison](signals.json) includes sums of squares by development trajectory. We used the original input `x` and saved workspace `m` from the same 13 sequences on both sides. Each contains four streams of width 2,048. We used per-stream RMS with epsilon 0.000001. For the Titus side we applied the corresponding learned normalisation gains. The entry's state contribution is the gate times the difference between the rescaled workspace and the original input. The projection contribution uses the concatenated normalised workspace and normalised original input in that order. We normalised the output of the low-rank map, matched it to the original RMS and multiplied by its gate. Entry RMS divides the combined correction norm by the original norm across all positions.

For a later mixer we projected the normalised workspace, normalised the result per stream and applied the effective gate. Before adding this term to the residual, the engine scales it by the current residual RMS. Reporting it in units of that RMS cancels the scale. The table therefore pools squared values over 7,900 × 8,192 elements for each later location. We checked this expression against our adapter's actual training operator on a unit input. This diagnostic omits the independent carry rescale and uses the same first-pass data for both adapters. It cannot predict their final states. The aggregate verifier can reproduce the table from the sums. It cannot recover activations or adapter weights from them.

## Controls for the coding worker

The [four cold comparisons](ticket-zero.json) used the serving arithmetic with caches disabled. On 31, 687, 4,097 and 5,409 input tokens the closed adapter and one pass matched across the full next-token arrays and eight generated IDs per case. The latter two inputs crossed the coding worker's 4,096-token prefill batch. The separate five-prompt instrumented comparison used sixteen generated IDs per case.

[System samples](resources.json) cover individual jobs. Each row has its own wall clock. Available memory and swap are machine totals. The power readings cover the processor sensor. They do not measure energy at the socket. The first preparation attempt stopped before training, and the first OpenCode setup stopped on title accounting. Both remain in the record. The two-pass continuation restarted the worker and is listed separately.

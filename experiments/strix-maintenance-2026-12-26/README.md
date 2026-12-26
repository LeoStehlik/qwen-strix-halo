# A server that accepted the wrong verdict and a drafter that remembered the wrong image

**23–26 December 2026 · Qwen4 and two-pass Qwen3.8 Flash-Next · Skeptikal Strata on AMD gfx1151**

I gave the server a choice of two strings, `merge` and `hold`. A scripted worker returned `{"outcome":3}`. The client received HTTP 200.

I could reproduce it on all three Strix Halo profiles. Testing with a more obedient model would have made this remarkably easy to miss.

[Qwen R2.2 downloads](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/skeptikal-techie-v0.2.34-gfx1151-r2.2) · [Glimmer R5.3 preview](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/skeptikal-techie-v0.2.34-glimmer-1.5-gfx1151-r5.3) · [The Qwen4 optimisation we left out](router.md) · [Verify the records](#verify-the-records)

## Which part changed?

| Profile | Before the 26 December release | Published on 26 December | Executable SHA-256 prefix |
| --- | --- | --- | --- |
| Qwen4 35B-A3B, Q8_0 and BF16 PLE, one pass, MTP depth 3 | R2.1 using the R2 executable | R2.2 server and checks | `d71f9a5952a5` throughout |
| Flash-Next, UD-Q4_K_XL, two passes, DFlash-2 width 8 | R2 worker with a local R2.1 server overlay | R2.2 server and image-aware drafter | `bd978cd973f1` → `6f0a25857de7` |
| Muse Glimmer 1.5 INT4, DFlash-2 | R5.1 with the native override, also packaged as R5.2 | R5.3 server, including explicit cold reads | `6bd448028c03` throughout this comparison |

Both new tags point to [f55a28b7](https://github.com/LeoStehlik/skeptikal-strata/tree/f55a28b7fa34eba6270416e3033d5db2b338b1b2). The fork stays on its v0.2.34 base. We reviewed upstream v0.2.41 through v0.2.44 and selected specific changes. R2.1 was a **Qwen4-only archive**. Flash-Next kept its R2 two-pass worker and the [corrected value-head order](../strata-v0.2.34-r2-2026-12-22/#flash-next-head-order). The local server overlay let us test literal file arguments on Flash-Next before R2.2.

The new Qwen downloads are published. At the end of the deployment check on 26 December, Glimmer R5.3 was running on our machine and both Qwen services were idle. No R2.2 coding score follows from these checks.

## Three failures a successful HTTP request can hide

**1. The file contents changed.** In an argument containing the literal text of a closing parameter tag, a parser could mistake that text for the end of the argument. Qwen4 R2 reconstructed 72 of 192 complete XML cases correctly. R2.1 passed 192. The streaming subset went from 36/96 to 96/96. We counted it once. Glimmer had a related typing problem. A nullable string such as `"123"` could become a number. The corresponding suite went from 13/28 on the local R5 baseline to 28/28 on R5.1. Literal markup preservation went from 4/32 to 32/32. [Qwen evidence](raw/r2.1.json) · [Glimmer evidence](raw/r5.1.json)

**2. A valid JSON object broke the contract.** Our older runners caught incomplete JSON, yet accepted a number, a missing field, a verdict outside the allowed set and an unexpected extra field. The pinned validator in the R2.2 and R5.3 server checks the completed object.

| Client case | Previous server | Released server |
| --- | --- | --- |
| Valid verdict | 200 | 200 |
| Four invalid objects per endpoint | All four returned 200 | All four returned 502 |
| Incomplete JSON | 502 | 502 |
| Strict schema, validator unavailable | Accepted a shape check | 400 before inference |
| Stream with wrong field type | Answer delivered | Error event, answer withheld |

We exercised Chat Completions and Responses separately. Streaming headers can already say 200 when the error occurs. A client must inspect the terminal event. In our Python SDK test a bad Chat stream raised `APIError` and a Responses stream ended in `response.failed`. With the validator installed, the supplied schema is checked even if `strict` is false or omitted. Use `json_object` when any object is acceptable.

**3. The tool calls survived and the explanation moved.** In Responses JSON mode, `before → A → between → B → after` could arrive as `before → A → B → betweenafter`. The final order went from 224/480 to 480/480. Text delivered immediately after a call in the same event went from 0/804 to 804/804. Ordinary text mode already passed 480/480. No tools were executed in these tests. [Before](raw/before.json) · [After](raw/after.json) · [Missing dependency](raw/unavailable.json) · [Upstream ordering change](https://github.com/Niko1221/Strata/pull/11613)

With actual weights each worker also streamed 391 for 23 × 17, returned the only permitted verdict and refused unsupported `video_url` input with HTTP 400. The one-choice test checks the plumbing. We used the scripted replies above to test rejection reliably.

## Why the first caller went fifth

When a client waited through a keepalive, it could lose its original queue age. We held one serving slot, staggered six arrivals and released the slot at about 10.8 seconds. Qwen4 R2 and the local Glimmer R5 returned **2, 3, 4, 5, 1, 6**. The R2.1 and R5.1 servers retained the original arrival time and returned **1, 2, 3, 4, 5, 6**.

That is one schedule for direct server clients. A caller away sending a keepalive cannot reserve an empty slot. In our normal OpenClaw setup the model picker already serialises requests before they reach this queue. This experiment measured no change in Discord delivery time. [Keepalive fix](https://github.com/Niko1221/Strata/pull/11411)

## A client has to be able to cancel, too

For the December 25 packages we ran OpenCode 2.6.7 and OpenClaw 2026.12.12-beta.1 in temporary homes. We gave them a file with a unique value. A scripted worker waited for the actual read tool to supply it, then returned a UTF-8 reply. We cut a second stream while it was running. On both clients and both packages the server observed the cancellation, released the worker and left no caller waiting. The underlying [worker command change](https://github.com/Niko1221/Strata/pull/11478) holds the write lock through the flush and handles a closed pipe.

Glimmer also kept non-finite numeric values as text, including inside structured arguments. A loaded DFlash-2 assistant now shows up in the metrics. The counter used to say it was off. We [tested the pinned tokenizer](https://github.com/LeoStehlik/skeptikal-strata/commit/7b3fe651d15035d2d5d2cfd32c70018474126d8c) with 2,048 controls at every split.

On December 26 we checked both normal and streamed replies with the OpenAI Python client 2.54.0, retries disabled. The sequence `before → one → mezi 🌊 → two → after` survived in both modes on all three packaged servers. Those checks use scripted output. A model following the instruction perfectly would never exercise the failure that opened this article.

### How far the memory evidence goes

Two earlier private Qwen4 launches with 1,024 expert slots reached our external swap guard while another worker was resident. The final package test ran 512 slots, a 1,024-token prefill batch and 8,192 context with the original guard. These are functional checks under a shared load.

In a separate development tree we tested saturating the expert-cache budget calculation at the actual unified-memory reserve. We also exercised five disjoint 2 MiB HIP mappings. The 10 MiB readback matched and mapping the neighbours preserved the middle allocation. Both are useful controls for our next engine build. The Qwen4 executable in R2.2 is still the measured R2 worker. We have no long-running memory result from these checks.

## Why Flash-Next needed a new executable

Two same-sized pictures can produce exactly the same run of placeholder token IDs. The target model already checked the images. When its assistant resumed draft history it compared the placeholders alone. In other words, the target could be looking at a blue card while the drafter restored work for a red one.

We changed the draft comparison to include image position and content hash. Then we changed just that comparison back to token-only for a negative control. On the same 1,661-row GPU test it failed one check with draft history off and three with it on. The image-aware build passed both. We demonstrated incorrect draft state. Whether that state ever changed a delivered answer is an open question.

* **Small exhaustive control.** Six positions, each empty or containing A or B, produce 729 histories. Every ordered pair at 14 cuts gives 7,440,174 comparisons. Those and 10,206 individual cuts agreed with an independent array reference on GCC 12, GCC 15 and AMD Clang 23.
* **Five real requests.** Red, blue, red, blue, red. Each used 87 tokens. Each answer was correct. After the first request the worker reused exactly the 42 tokens preceding the image.
* **Scope.** The test supplied a separate v0.2.27 vision helper. The Qwen download launches in text mode. We used an isolated 8,192-token context and 1,024-token chunks. Under the 42 GiB test threshold Flash-Next repeatedly fetched experts from disk. The extra disk reads make these timings unsuitable for a performance comparison.

[GPU control log](raw/flash-ring.json) · [Card counters](raw/flash.json) · [Original test and source](https://github.com/LeoStehlik/skeptikal-strata/tree/f55a28b7fa34eba6270416e3033d5db2b338b1b2/docs/bench-results/2026-12-26-strix-api) · [Upstream draft work](https://github.com/Niko1221/Strata/pull/10884)

## We couldn't explain four short replies

We compared seven greedy prompts per process with 32 output tokens each. In one short comparison, requests 4–7 first differed at generated indices 29, 4, 9 and 4, counting from zero.

| Prompts | Draft policy and order | Identical output sequences |
| --- | --- | ---: |
| 305–365 tokens | Adaptive, R2 first | 7/7 |
| 46–57 tokens | Adaptive, R2.2 first | **3/7** |
| Same short set | Adaptive, R2 first | 7/7 |
| Same | Fixed costs, both orders | 7/7 and 7/7 |
| Same | Drafting off | 7/7 |
| Same | Adaptive with tracing, both orders | 7/7 and 7/7 |

The candidate itself produced both sets of answers. Short-run reuse counts matched. All 63 GPU code objects contained the same 45,715,236 bytes of device instructions across the two executables. Host code differed. The same GPU instructions can receive different inputs or different batch shapes. Changing order and adding tracing both changed the experiment, so we can't assign cause to the image fix or the scheduler. We left adaptive scheduling enabled. [All token IDs, order, reuse and draft rounds](raw/flash-text.json)

## Verify the records

```sh
python3 -B experiments/strix-maintenance-2026-12-26/verify.py
# Optional independent byte comparison with the same commit in a fork checkout
python3 -B experiments/strix-maintenance-2026-12-26/verify.py --source /path/to/skeptikal-strata
```

Python 3.10+ and the standard library suffice. The script compares the five release receipts against [archived GitHub asset digests](releases.json), checks the package identities and reconstructs the ordering, replay and router comparisons from the recorded data. These are offline checks. To verify a download itself, use [the install and upgrade checks](https://github.com/LeoStehlik/skeptikal-strata/blob/f55a28b7fa34eba6270416e3033d5db2b338b1b2/docs/STRIX_MAINTENANCE.md#upgrade-and-verify) in a fresh directory. Copying an executable alone skips the server and its dependencies.

The release receipts retain the original sources and test scopes. [Qwen R2.1](raw/r2.1.json) · [Qwen R2.2](raw/r2.2.json) · [Glimmer R5.1](raw/r5.1.json) · [R5.2](raw/r5.2.json) · [R5.3](raw/r5.3.json)

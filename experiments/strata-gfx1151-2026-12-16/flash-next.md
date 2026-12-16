# Strata v0.2.32 on Tiercel · Verification

15 December 2026 · Qwen3.8 Flash-Next · Linux gfx1151 · ROCm 7.14.1 · Release

**Build checks on 15 December, followed by a live load on 16 December.** This table covers the build and synthetic tests. The last section covers the separate load test. See the [complete change list](https://github.com/LeoStehlik/Strata/blob/skeptikal-techie-v0.2.32-gfx1151/docs/TIERCEL_FLASH_NEXT.md).

| Item | Result |
| --- | --- |
| Source | `tiercel/flash-next-0.2.32` at `40a9f8be265d981a401612bdcd221af81f364f68` |
| Base | [Niko1221/Strata v0.2.32](https://github.com/Niko1221/Strata/releases/tag/v0.2.32) at `5b5df5c206da229f3b68069034b8f85d7eff482b` |
| Engine | Both executables identify as `strata 0.1.81` |
| Requested work | Seven pull requests replayed, #9686 present in the base, #9486 included as a dependency of #9703. The complete change list above pins each reviewed head. |
| Baseline SHA-256 | `1dd87b7650b626e4b1b587047b9322f7442b73a682d3dde17df0d6d586ead2a2` |
| Loop SHA-256 | `2ffe754bfd8a579d8ad20239a245b96c8b063a7590a7cc8c68700cffdb673ac0` |

## Gates

| Check | Passed | Failed | Skipped | Notes |
| --- | ---: | ---: | ---: | --- |
| Focused HIP, loop | 24 | 0 | 0 | Includes pass isolation and both long-selection configurations |
| Focused HIP, baseline | 23 | 0 | 0 | Loop support compiled out |
| CPU | 220 | 0 | 3 | io_priority_test, expert_parity and pool_test skipped |
| Python serving | 2,858 | 0 | 27 | 34,963 subtests passed. A blocked-console fixture produced one thread warning. It passed cleanly on separate reruns on the candidate and stock. |
| Configuration snapshots | 80 | 0 | 0 | 550 subtests passed |
| Desktop host | 2,686 | 0 | 150 | Six failures in the first high-concurrency run. Full rerun with five workers passed. Typecheck and build passed. |
| Documentation | 7 | 0 | 0 | Includes settings register and link checks |
| Python tools | 2,907 | 1 | 32 | 1,315 subtests passed. The symbol fixture assumes different binaries for ls and cat. |
| Python Terminal | 6,431 | 4 | 83 | 2,632 subtests passed. The same four failures reproduce in the stock release. |

The optional Python suite and the CUDA and Metal builds were outside this verification. Both HIP builds used the dedicated Flash-Next scripts in place of the generic compiler smoke test. The tests ran in stages. The standard all-platform checker did not pass as a single run.

## What the checks prove

- The API parser accepted all 26 switches in the running two-pass invocation with the paths replaced and help requested before loading. Both executables return exit code 2 on an invalid option. The source correction escapes a literal percent in help text.
- The adapter and all hooks matched the old build byte for byte with fixed FP32 inputs. The 210 two-pass hooks and 350 three-pass hooks ran with both one row and sixteen rows. These probes do not establish full-model parity.
- Each cache publication suite exercised 5,592 cases, including 80 injected failures. The looped SSD suite passed 227 checks. The persistent test restored separate stock and looped snapshots of the same prompt and rejected a different deployment manifest.
- The original HIP copy test charged 145,492 KiB to the first copy on stock and the candidate. A standalone experiment found 145,480 KiB at the first stream creation. An independent HIP stream initialized the runtime, keeping the copy pool empty until the measured restore. The cache stream and event used 24 KiB and satisfied the existing 16 MiB threshold. This does not diagnose the earlier swap growth.
- **Leave STRATA_SCORES_DX unset.** With the default HIP scorer the long-selection tests matched the reference in 172 of 172 synthetic cases in each configuration. Forcing DX yielded small differences in all 35 score cases. The 137 independent top-k fixtures still matched. This is insufficient to claim end-to-end equivalence with DX enabled.
- All packaged files passed checksum verification after extraction. The [public release](https://github.com/LeoStehlik/Strata/releases/tag/skeptikal-techie-v0.2.32-gfx1151) ships the loop executable with matching Control sources. The baseline can be compiled separately. The package excludes the runtime, model weights and adapter files.

## Upstream comparison

The packaging test compares /bin/ls with /bin/cat. Tiercel supplies byte-identical copies. Stock v0.2.32 fails the same test. The detector distinguished the baseline executable from the loop executable and matched the extracted loop executable with its build output.

All five failed Python cases were re-run together on both commits. Both produced the same failures. These are the four Terminal checks.

- Simulated CUDA hardware with 24 GiB. First-load drafting selects MTP where the test expects DFlash2.
- A simulated HIP package architecture test sees the real gfx1151 host.
- A custom Inkling installation with no sidecar writes auto where the test expects off.
- A source-text check for the Qwen4 installer looks for an assignment absent from the current installer.

The main relevance to Tiercel is the HIP package test. The candidate uses a dedicated gfx1151 build. The engine parsed the current Flash-Next switches and ran its GPU tests on the physical Radeon 8060S. Generic package selection through the desktop installer is outside this handoff.

## Live load and remaining measurements

The two-pass service ran on this revision using UD-Q4_K_XL, DFlash2, an isolated spill directory and 210 active adapter hooks. A restart filled 22,931 slots in 96.9 s. An authenticated request returned the correct 1,141. The host wrote 1.60 GiB to swap across the restart interval. ACE Music Flash remained active. Qwen4 took over the interactive service afterwards.

We have no new matched Flash-Next prefill, decode or scored coding result from this revision. For that comparison, measure the same prompts, passes, draft and cache state on the same host. Record swap I/O around each load. Test optional kernel switches separately after the default run.

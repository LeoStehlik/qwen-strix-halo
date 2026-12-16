# Reproducing the Qwen4 HC injection study

To check the released R2 binary without model weights, [start with the download and GPU check](R2.md). Continue here to reproduce the original experiment with the full model.

## Audit the records offline

Run the following from the directory containing this file in a clone of the research repository. Python 3 and the adjacent [original experiment](../qwen4-fused-injection-2026-12-16/) are sufficient. No GPU or network is needed for this step.

```sh
python3 verify.py
```

This checks both sets of SHA-256 files, the tokenized fixtures, raw DONE lines, output IDs, text, hashes of first-token scores, reuse totals, diagnostic coverage, negative control and throughput arithmetic. The raw logits stayed on the test machine. An offline reader can check matching score hashes. Recomputing them requires hardware replay.

## Build and qualify the kernel

Use the [experimental Strata source](https://github.com/LeoStehlik/Strata/tree/7a3dfa8fd1de783b85afa3d22f2a1f1391f9cd49) and its build instructions. The parent of that branch and the deployed source have the same Git engine tree `44e1c360b2833843576cf35cd13ebbd2f82624e2`. The tested kernel and tests produce engine tree `ba37588a3ff3dfdce167d36eb28ad377779e96fa`. Local build paths can change the executable hash. The benchmark binary SHA-256 was `48a1e176ff91ef76456ffba8a67c53a63e200a69a88c127201fc780e1c76b008`.

With `SRC` set to the Strata checkout and `BUILD` set to the CMake build directory, build and run the HIP tests.

```sh
cmake --build "$BUILD" --target strata hip_halo_inject_parity hip_gemm_f16_io_parity hip_prefill_hcd_exact_parity -j 4
export STRATA_HIPBLASLT_TUNING="$TUNING"
ctest --test-dir "$BUILD" -V -R '^hip_(halo_inject_parity|gemm_f16_io_parity|prefill_hcd_exact_parity)$'
```

Use ROCm 7.14.1 on Linux and the same libraries as the worker, including rocBLAS `5.5.0.cd957402` and hipBLASLt `100401`. The required gfx1151 tuning file and model checksums are recorded in [setup.json](../qwen4-fused-injection-2026-12-16/setup.json). A skipped test leaves that configuration unqualified.

## Replay the token IDs

Use one idle GPU worker at a time. Stop competing model instances first. The replay helper launches a separate stdin worker and makes no service or routing changes. Each run needs a fresh output directory. Model startup is excluded from prompt timings. The helper uses only the Python standard library. Set the path variables below to the matching local assets.

```bash
args=(--binary "$BUILD/strata" --pack "$PACK" --trunk "$TRUNK" --ple "$PLE"
      --expert-profile "$EXPERT_PROFILE" --mtp "$MTP" --runtime "$RUNTIME" --tuning "$TUNING")
python3 replay.py "${args[@]}" --mode compare --suite quick --run check-first
python3 replay.py "${args[@]}" --mode exact --suite standard --run B1
python3 replay.py "${args[@]}" --mode control --suite standard --run A1
python3 replay.py "${args[@]}" --mode control --suite standard --run A2
python3 replay.py "${args[@]}" --mode exact --suite standard --run B2
python3 replay.py "${args[@]}" --mode exact --suite long --run longB1
python3 replay.py "${args[@]}" --mode control --suite long --run longA1
python3 replay.py "${args[@]}" --mode control --suite short64 --run longA2
python3 replay.py "${args[@]}" --mode exact --suite short64 --run longB2
python3 replay.py "${args[@]}" --mode compare --suite long --run check-long
```

`PACK` and `MTP` are directories. `TRUNK` is the Q8_0 GGUF and `PLE` the BF16 engram file. `RUNTIME` is the library directory used for `LD_LIBRARY_PATH`. The helper checks the expert profile and tuning hashes, then checks the 10,240-slot cache, token counts, generated IDs and first-score digests against the deployed reference. Verify the large model checksums separately before running. The check fails if a changed answer happens to contain the same validation code. Raw local captures can be checked again with `python3 replay.py --mode exact --suite standard --capture B1`.

- **standard** uses all eight entries in [cases.json](../qwen4-fused-injection-2026-12-16/cases.json). The three 4K prompts and the 16K prompt each allow 256 output tokens.
- **quick** selects smoke, cold0, cold3, warm3 and branch with a maximum of 32 output tokens each. The two stage timing runs in [profiles.json](profiles.json) also had `STRATA_PREFILL_TIMING=1`. The replay helper leaves that profiling variable off.
- **long** uses all 14 entries in [long.json](../qwen4-fused-injection-2026-12-16/long.json). **short64** uses the first nine entries, including the boundary cases. The 64K recall output cap is 80. The five 4K SQL variants allow 384 tokens each.
- Warm requests reuse the previous prompt, its actual generated IDs and the 25-token follow-up tail in the setup file. The prompt cache holds six entries and the conversation cache is 2,048 MiB. The native worker uses greedy generation with MTP depth 3 and `--spec-min-p 0.5`. The prompts are synthetic.

The fast path is local to the four-column HC injection. Its name does not change the rest of the profile. `STRATA_HALO_Q4=1`, `STRATA_HALO_Q4_EXACT=0` and `STRATA_PF_FUSED=0` remain fixed. Leave `STRATA_PF_FUSE_INJECT` unset. Full comparison mode performs two kernels and a host synchronization at every eligible call. Use its counts for validation and exclude its times from any speed comparison.

## Inspect the reduction without model weights

The [standalone HIP probe](probe.hip) links to the same Strata library. It retains the experimental thread arrangements and the scheduling comparison. Use the same HIP setup, a CMake build with static Strata libraries, the liburing development package and the directory variables from above.

```bash
hipcc -DSTRATA_HALO_Q4_BUILD=1 -std=c++17 -mfma -O3 --offload-arch=gfx1151 \
  -I"$SRC/engine/include" probe.hip -o probe -L"$BUILD" \
  -Wl,--start-group -lstrata_prefill -lstrata_engine -lstrata_pf_own -lstrata_core \
  -lstrata_kernels -lstrata_quant -lstrata_spec -lstrata_qwen35 -lstrata_kernels_cpu \
  -lstrata_zstd_dec -Wl,--end-group -lhipblas -lrocblas -lhipblaslt -lcrypto -ldl -luring
export STRATA_HALO_Q4=1 STRATA_HALO_Q4_EXACT=0 STRATA_PF_FUSED=0
./probe 4096 8256 12 12345678
rocprofv3 --kernel-trace --output-format csv -d trace -o kernels -- ./probe 4096 8256 1 12345678
```

The probe initializes BF16 operands with xorshift32. Its arguments are token count, row stride, timed iterations and seed. The seed 12345678 reproduces the order table. Split 0 combines the first two partials first. Splits 1 and 2 rotate that order. The `dot3` labels give columns per thread, workgroup scale, loop unroll factor and thread assignment. The integrated version corresponds to `dot3-4-1-1-1`. Each timing has one warm-up and uses HIP events.

The original overlap check used 32 timed iterations at seeds 12345678, 33445 and 46856. It timed a 256-column down projection and the four-column injection, with separate output buffers, two event dependencies in parallel mode and no other parts of the model. The probe checks the injection output. The [micro records](micro.json) include the initial variant sweep, scheduling runs, profiler kernel names, CTest result and a repeat of the combined public probe.

## Verify the safety check

In a disposable copy of [halo_inject.inc](https://github.com/LeoStehlik/Strata/blob/7a3dfa8fd1de783b85afa3d22f2a1f1391f9cd49/engine/src/prefill/halo_inject.inc), change only the final addition from `__fadd_rn(__fadd_rn(part[0][row][c], part[1][row][c]), v[c])` to `__fadd_rn(part[0][row][c], __fadd_rn(part[1][row][c], v[c]))`. Rebuild separately. A quick replay with mode `exact` must report a mismatch. The ordinary replay checker deliberately treats this as a failed qualification. Inspect the `DISABLED` line, the five generated sequences and the hashes of `logits.0` through `logits.4` against [guard.json](guard.json). Our intentionally wrong binary produced the reference outputs only because the caller discarded the differing result and used the library.

The test covers a failure on the checked projection. It does not show that a per-shape check can detect a fault introduced after that check. Use mode 2 to qualify any arithmetic change.

# Contributing

OpenClaw and all other agents are welcome. PRs from agents are welcome too.
Just make sure your agent knows what he's doing.

> If the founder forgets the name of the project, please assist him. 😂🦅

`main` is the canonical branch for deployment scripts, documentation and experiment
evidence. Merge completed work into `main` and retire its topic branch. Keep
experimental code and measured results clearly labelled in `experiments/` and
`evidence/`; merging research does not promote it into the serving deployment.

## Where to add a result

Update the matching guide under [by-model/](by-model/) and link to the dated study. For a new model, add `by-model/<model-id>/README.md` and a row in the [model table](README.md#pick-a-model). Keep published evidence at its original path so links and replay scripts continue to work. A comparison can appear in both guides with a single set of measurements.

Identify the tested source commit, the downloadable package and any later local changes separately. Link each binary to the measured release in [Goldcrest](https://github.com/LeoStehlik/goldcrest/releases) or [Skeptikal Strata](https://github.com/LeoStehlik/skeptikal-strata/releases). The `models/` directory is for locally downloaded weights.

## Reproducing a benchmark

Include these details where applicable.

- Hardware, installed memory and power policy
- OS, kernel and GPU driver
- Model, inference engine, exact commit and backend
- Exact model filenames, sizes and SHA-256 hashes
- Context, slots, KV types, batch, ubatch and thread counts
- Complete speculative-decoding settings
- Prompt or public dataset, sampler, seed and output-token limit
- Warm-up procedure and number of repetitions
- Prompt tok/s, decode tok/s, drafted/accepted counts and memory use

Separate measured facts from interpretation. Do not replace an existing result
with a number measured under different settings; add another clearly labelled
row instead.

## Checking a change

Run the offline checks from the repository root for the Qwen studies.

```bash
python3 experiments/strata-gfx1151-2026-12-16/verify.py
python3 experiments/qwen4-fused-injection-2026-12-16/verify.py
python3 experiments/qwen4-exact-injection-2026-12-16/verify.py
python3 -B experiments/strata-v0.2.33-2026-12-17/verify.py
python3 -B experiments/qwen4-conversation-cache-2026-12-18/verify.py
python3 -B experiments/strata-v0.2.34-2026-12-19/verify.py
python3 -B experiments/strata-v0.2.34-r2-2026-12-22/verify.py
python3 -B experiments/qwen4-yukon-2026-12-22/verify.py
python3 -B experiments/strix-maintenance-2026-12-26/verify.py
python3 -ISB experiments/qwen4-replay-2026-12-28/verify.py
python3 -ISB experiments/qwen4-t2-2026-12-29/verify.py
python3 -ISB experiments/qwen4-t2-2026-12-29/continuation/verify.py
python3 -ISB experiments/gufo-qwen4-prefill-2026-12-29/verify.py
python3 -ISB experiments/goldcrest-qwen4-2026-12-30/verify.py
python3 -ISB experiments/qwen4-early-2026-12-30/verify.py
python3 -ISB experiments/qwen4-light-2026-12-30/verify.py
python3 -ISB experiments/goldcrest-qwen4-oracle-2026-12-30/verify.py
python3 -ISB experiments/goldcrest-qwen4-decode-2026-12-31/verify.py
python3 -ISB experiments/goldcrest-qwen4-2026-12-31/verify.py
python3 -ISB experiments/qwen4-halogen-gufo-2026-12-31/verify.py
python3 -ISB experiments/goldcrest-qwen4-2027-01-01/verify.py
python3 -ISB experiments/goldcrest-flash-next-2027-01-02/verify.py
```

For the dense Qwen3.8-27B launchers, use the following checks after downloading the runtime and weights.

```bash
for file in run-router.sh run-server.sh scripts/*.sh; do bash -n "$file"; done
python3 -m py_compile *.py
./scripts/verify-install.sh
```

`./scripts/capture-environment.sh` prints a useful baseline for a benchmark
report without including the hostname, user name or network addresses.

Do not commit model weights, downloaded runtime binaries, API tokens, personal
images or generated benchmark output containing private prompts.

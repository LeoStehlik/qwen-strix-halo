"""Reproduce Goldcrest's single-stream verifier measurements. Use an idle GPU."""

import hashlib
import json
import os
import re
import subprocess as sp
import time
from pathlib import Path


def seqhash(seq):
    return hashlib.sha256(" ".join(map(str, seq)).encode()).hexdigest()


def check_widths(widths, wide):
    # The all-resident HIP routing path is specified only through 64 tokens.
    # A larger compile-time limit does not expand that contract.
    cap = 64 if wide else 16
    if not widths or min(widths) < 1 or max(widths) > cap:
        raise ValueError(f"Supported range for this verifier is 1 through {cap} rows")


def launch(
    base,
    out,
    name,
    case,
    widths,
    limit,
    mode="replay",
    ref=None,
    corrupt=0,
    prof=False,
    follow=False,
    errors=0,
    seed=0,
    hashes=False,
    no_wmma=False,
    extra=False,
    other_bin=None,
    pattern=None,
    fixed_mtp=False,
    ramp=False,
    adaptive=False,
    ultra=False,
    lookup_cap=0,
):
    check_widths(widths, extra)
    base, out = Path(base).resolve(), Path(out).resolve()
    cfg = json.loads((base / "profile.json").read_text())
    if ultra:
        assert extra and not ramp
    if ramp and other_bin is None:
        other_bin = Path(os.environ["RAMP_EXE"]).resolve()
    if other_bin is not None:
        assert extra or ramp
        cfg["exe"] = str(other_bin)
    folder = out / name
    if (out / "STOP").exists():
        raise SystemExit("Paused at run boundary")
    folder.mkdir()
    args = list(cfg["args"])

    def setarg(k, val=None):
        i = args.index(k)
        args[i : i + 2] = [k, str(val)] if val is not None else []

    args.remove("--vision")
    limit_context = int(
        os.environ.get("TEST_CONTEXT", args[args.index("--max-context") + 1])
    )
    setarg("--max-context", limit_context)
    env = {
        k: v for k, v in os.environ.items() if not k.startswith(("STRATA_", "Q4BENCH_"))
    }
    env.update(cfg["env"])
    env.pop("GOLDCREST_BENCH_RAMP", None)
    if ramp:
        assert mode == "mtp" and fixed_mtp and widths == [7] and not extra
        env["GOLDCREST_BENCH_RAMP"] = "1"
    if adaptive:
        assert mode == "replay" and follow and not extra
    keep_pages = os.environ.get("KEEP_PAGES") == "1"
    if keep_pages:
        env["STRATA_EVICT_VRAM_PAGE_CACHE"] = "0"
    if no_wmma:
        env["STRATA_RDNA_Q80_WMMA"] = "0"
    env["LD_LIBRARY_PATH"] = ":".join(cfg["lib_dirs"])
    env["STRATA_SPEC_TRACE"] = str(folder / "trace")
    ids = out / "inputs" / (case + ".ids")
    expected = out / ref / "output.ids" if ref else None
    if mode != "mtp":
        setarg("--mtp")
        if max(widths) > 8:
            # Use the long prompt lookup allocation, but never let lookup draft.
            # The minimum match exceeds the whole history for these cases.
            never = max(2048, len(ids.read_text().split()) + limit + 2)
            args += [
                "--suffix-draft",
                str(never),
                "--lookup-max-t",
                str(max(16, max(widths))),
            ]
            setarg("--spec", 8)
        else:
            args += ["--suffix-draft", "0", "--lookup-max-t", "0"]
            setarg("--spec", max(2, max(widths)))
        env["STRATA_SPEC_T_CYCLE"] = ",".join(map(str, widths))
    elif fixed_mtp:
        assert widths in ([3], [7])
        setarg("--spec", widths[0])
        setarg("--spec-min-p", 0)
        args += ["--suffix-draft", "0", "--lookup-max-t", "0"]
    elif widths == [7]:
        # Release threshold and lookup, with room for a longer MTP continuation.
        setarg("--spec", 7)
    elif widths != [3]:
        raise ValueError(widths)
    if lookup_cap:
        if lookup_cap != 16 or mode != "mtp" or fixed_mtp or widths != [3] or extra:
            raise ValueError(
                "The lookup comparison uses only the default MTP head and 16-row verifier"
            )
        args += ["--lookup-max-t", "16"]
    if hashes:
        args += ["--window-hashes", str(folder / "hashes")]
    if mode == "replay":
        proposed = expected
        if errors or pattern:
            import random

            rng = random.Random(seed)
            truth = list(map(int, expected.read_text().split()))
            noisy = list(truth)
            positions = None
            if pattern is not None:
                assert len(truth) == 513 and not errors and not corrupt
                if pattern.startswith(
                    ("peer-", "protect-", "quick-", "phase-", "shift-")
                ):
                    from policy import positions as mask

                    positions = mask(len(truth), seed, errors, pattern)
                elif pattern == "spaced":
                    positions = set(range(10, 511, 10))
                elif pattern == "clustered":
                    positions = {k for j in (118, 248, 405) for k in range(j, j + 17)}
                else:
                    raise ValueError(pattern)
            for i in range(1, len(truth)):
                if (
                    i in positions
                    if positions is not None
                    else rng.random() < errors / 100
                ):
                    noisy[i] = (truth[i] + 1) % 240000
            proposed = folder / "noisy.ids"
            proposed.write_text(" ".join(map(str, noisy)) + "\n")
        args += ["--spec-oracle", str(proposed)]
        if corrupt:
            args += ["--spec-corrupt", str(corrupt)]
    if follow:
        args += ["--spec-follow", str(expected)]
    if prof:
        env.update(STRATA_VERIFY_PROFILE="1", STRATA_ROUTE_STATS="1")
    args += [
        "--greedy",
        "--stop-eos",
        "--max-new",
        str(limit),
        "--tokens-file",
        str(ids),
    ]
    start = time.monotonic()
    with (folder / "stdout").open("xb") as so, (folder / "stderr").open("xb") as se:
        proc = sp.run(
            [cfg["exe"], *args],
            stderr=se,
            stdout=so,
            env=env,
            cwd=cfg["cwd"],
            timeout=300,
            check=False,
        )
    elapsed = time.monotonic() - start
    if proc.returncode:
        raise RuntimeError((name, proc.returncode))
    txt = (folder / "stdout").read_text()

    def parse(label):
        return list(
            map(
                int,
                re.search("^" + label + r"\s*:\s*([0-9 ]+)$", txt, re.MULTILINE)
                .group(1)
                .split(),
            )
        )

    inp = list(map(int, ids.read_text().split()))
    assert parse("prompt") == inp
    output = parse("output")
    (folder / "output.ids").write_text(" ".join(map(str, output)) + "\n")
    spec = []
    for line in (folder / "trace").read_text().splitlines():
        t, a, s, ms, *_rest = line.split()
        spec.append([int(t), int(a), int(s), float(ms)])
    assert spec
    if mode != "mtp":
        assert all(s == 0 and t in widths for t, a, s, ms in spec)
    if mode == "ref":
        assert (
            all((t, a) == (1, 0) for t, a, _, _ in spec)
            and len(spec) == len(output) - 1
        )
    prev = list(map(int, expected.read_text().split())) if ref else output
    first = next((i for i, (l, r) in enumerate(zip(prev, output)) if l != r), None)
    if first is None and len(prev) != len(output):
        first = min(len(prev), len(output))
    result = {
        "name": name,
        "ultra": ultra,
        "lookup_cap": lookup_cap,
        "ramp": ramp,
        "adaptive": adaptive,
        "fixed_mtp": fixed_mtp,
        "pattern": pattern,
        "extra": extra,
        "case": case,
        "context": limit_context,
        "inputs": len(inp),
        "prompt_sha256": seqhash(inp),
        "mode": mode,
        "widths": widths,
        "limit": limit,
        "ref": ref,
        "corrupt": corrupt,
        "profile": prof,
        "keep_pages": keep_pages,
        "no_wmma": no_wmma,
        "errors": errors,
        "seed": seed,
        "hashes": hashes,
        "follow": follow,
        "tokens": len(output),
        "token_sha256": seqhash(output),
        "end_id": output[-1] if output[-1] in (248044, 248046) else None,
        "first_difference": first,
        "process_s": round(elapsed, 4),
        "rounds": spec,
    }
    (folder / "result.json").write_text(json.dumps(result) + "\n")
    print(
        name,
        len(output),
        round(elapsed, 1),
        len(spec),
        sum(a + 1 for t, a, _, ms in spec),
        first,
        round(1000 * (len(output) - 1) / sum(ms for t, a, _, ms in spec), 2),
        flush=True,
    )
    return result


def run(*a, **k):
    return launch(os.environ["GC"], os.environ.get("DEST", "raw"), *a, **k)

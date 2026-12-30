"""Replay only committed histories through Goldcrest's own suffix drafter on the CPU."""

import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prefixes import labels
from probe import seqhash
from stats import counted, load


def ids(file):
    return [int(i) for i in file.read_text().split()]


def inspect(root, row, exe):
    prompt = ids(root / "inputs" / (row["case"] + ".ids"))
    stream = ids(root / row["name"] / "output.ids")
    assert (
        seqhash(prompt) == row["prompt_sha256"]
        and seqhash(stream) == row["token_sha256"]
    )
    wire = [len(prompt), len(stream), *prompt, stream[0]]
    start = 1
    for w, k, s, x, y in counted(row):
        wire.extend((w, k, s, *stream[start : start + y]))
        start += y
    assert start == len(stream)
    proc = subprocess.run(
        [exe.resolve()],
        input=" ".join(map(str, wire)) + "\n",
        text=True,
        capture_output=True,
        env={},
        timeout=30,
        check=True,
    )
    lines = proc.stdout.splitlines()
    assert len(lines) == len(row["rounds"])
    start = 1
    history = []
    records = []
    for i, ((w, k, s, x, y), line) in enumerate(zip(counted(row), lines)):
        offset, matched, n, *proposals = map(int, line.split())
        assert start == offset and len(proposals) == n
        accepted = 0
        for a, b in zip(proposals, stream[start:]):
            if a != b:
                break
            accepted += 1
        if s:
            # A selected proposal may have been shortened by the control policy.
            assert n >= w - 1 and min(accepted + 1, w, len(stream) - start) == y, (
                row["name"],
                start,
                n,
                w,
                k,
                y,
                accepted,
            )
        if w == 16:
            assert s
        if row["fixed_mtp"] and len(history) >= 4 and len(stream) - start >= 16:
            a, b, c, d = history[-4:]
            flag = a == c == 6 and 0 < b < 6 and 0 < d < 6
            records.append(
                {
                    "after_round": i,
                    "start": start,
                    "suffix_length": matched,
                    "offered": n,
                    "matched": accepted,
                    "next_mtp": k,
                    "trigger": flag,
                    "two_clean": c == d == 6,
                }
            )
        elif s:
            records.append(
                {
                    "after_round": i,
                    "start": start,
                    "rows": w,
                    "accepted": k,
                    "offered": n,
                    "matched": accepted,
                    "suffix_length": matched,
                    "committed": y,
                }
            )
        history.append(k)
        start += y
    return records


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("check_lookup.py PRIVATE_RUN_DIRECTORY EXE ROUNDS_JSONL")
    root, exe, trace = map(Path, sys.argv[1:])
    data = load(trace)
    out = {}
    for c in labels:
        for tag in ("fixed7", "lookup16", "lookupfree16"):
            name = f"{c}-{tag}"
            out[name] = inspect(root, data[name], exe)
    print(json.dumps(out, indent=2))

#!/usr/bin/env python3
"""Separate the number of draft rounds from the elapsed time per round."""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
M = HERE.parent / "measurements"
sys.path.insert(0, str(HERE))
import bench


def digest(ids):
    return sha256(" ".join(map(str, ids)).encode("ascii")).hexdigest()


def read_worker(directory):
    """Inspect one private worker log locally and yield only counts and hashes."""
    plan, rows = bench.read_run(directory)
    content = (directory / "engine.log").read_text(encoding="utf-8", errors="replace")
    found = re.search(r"expert cache (\d+) slots,", content)
    if not found:
        raise ValueError("Missing expert count")
    slots = int(found[1])
    pattern = (r"strata serve: prompt (\d+) tokens = (\d+) reused \+ (\d+) read in .*? ms .*?, "
               r"(\d+) generated in .*? ms .*?, drafts accepted (\d+) of (\d+)")
    stats = [tuple(map(int, x)) for x in re.findall(pattern, content)]
    traces = (directory / "trace").read_text().split("# request ")[1:]
    if len(stats) != 14 or len(traces) != 14 or stats[0][:4] != (14, 0, 14, 16):
        raise ValueError("Missing warm-up or incomplete benchmark")
    if any(s[0] != 4 or s[3] != 1 for s in stats[1::2]):
        raise ValueError("Unexpected separator")
    for row, trace, facts in zip(rows, traces[2::2], stats[2::2], strict=True):
        case = row["case"]
        lines = trace.splitlines()
        expected = f"prompt {row['inputs']} df2 {int(plan['mode'] != 'ordinary')} spec 8"
        if lines[0] != expected or facts[:4] != (row["inputs"], 0, row["inputs"], 512):
            raise ValueError(f"Different worker settings for {case}")
        tail, windows = [], []
        for line in lines[1:]:
            if not line.startswith("R "):
                continue
            fields = line.split("|")
            _, pos, width, hits, suffix, ms, *_ = fields[0].split()
            ids = list(map(int, fields[-1].split()))
            if len(ids) != int(hits) + 1 or int(pos) != len(tail) + row["inputs"]:
                raise ValueError(f"Non-consecutive committed positions for {case}")
            tail.extend(ids)
            windows.append([int(width), int(hits), int(suffix), float(ms)])
        record = dict(case=case, expert_slots=slots, output_hash=row["output_hash"],
                      tail_hash=digest(tail), windows=windows)
        if len(tail) != 511 or facts[4:] != (sum(r[1] for r in windows), sum(r[0] - 1 for r in windows)):
            raise ValueError(f"Draft totals disagree for {case}")
        check(record, row, plan)
        yield record, tail


def check(record, row, plan):
    if (row["case"], row["output_hash"]) != (record["case"], record["output_hash"]):
        raise ValueError("Window record does not match the timed output")
    if not re.fullmatch("[0-9a-f]{64}", record["tail_hash"]):
        raise ValueError("Bad trace digest")
    if not 0 < record["expert_slots"] <= 24576:
        raise ValueError("Expert count")
    windows = record["windows"]
    if sum(r[1] + 1 for r in windows) != len(row["gaps_ns"]):
        raise ValueError("Each round emits its accepted prefix plus one target decision")
    for w, a, s, ms in windows:
        if not (0 <= a < w <= 8 and s in (0, 1) and 0 <= ms and math.isfinite(ms)):
            raise ValueError("Bad timing or verification width")
        if plan["mode"] == "ordinary" and (w != 1 or s):
            raise ValueError("Ordinary control used speculative proposals")


def recorded():
    cache = {}
    with gzip.open(M / "release-windows.jsonl.gz", "rt", encoding="utf-8") as f:
        for record in map(json.loads, f):
            tag = record["run"]
            cache.setdefault(tag, []).append(record)
    targets = {"ordinary", "fast-forward", "fast-reverse", "published-forward", "published-reverse"}
    if set(cache) != targets:
        raise ValueError("Missing release trace")
    for key, rows in cache.items():
        plan, raw = bench.read_run(M / "release" / key)
        for record, row in zip(rows, raw, strict=True):
            check(record, row, plan)
            yield key, record, row


def summary(pairs):
    rounds = [w for record, _ in pairs for w in record["windows"]]
    widths = Counter(r[0] for r in rounds)
    n = len(rounds)
    hits = sum(r[1] for r in rounds)
    proposed = sum(r[0] - 1 for r in rounds)
    seconds = sum(sum(row["gaps_ns"]) for _, row in pairs) / 1e9
    return dict(rounds=n, intervals=n + hits, elapsed_s=seconds, accepted=hits, proposed=proposed,
                accept_pct=100 * hits / proposed if proposed else None, ms_per_round=1000 * seconds / n,
                tokens_per_round=(n + hits) / n, suffix=sum(r[2] for r in rounds), widths=dict(sorted(widths.items())),
                expert_slots=sorted({rec["expert_slots"] for rec, _ in pairs}))


def profiles():
    groups = {}
    for tag, record, row in recorded():
        p = tag.split("-")[0]
        groups.setdefault(p, []).append((record, row))
        for kind in row["case"].split("_"):
            groups.setdefault(p + "/" + kind, []).append((record, row))
    return {k: summary(v) for k, v in groups.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--run", type=Path, help="directory with the original trace, timing and log")
    args = parser.parse_args()
    if args.run:
        _, rows = bench.read_run(args.run)
        data = summary(list(zip((r for r, tail in read_worker(args.run)), rows, strict=True)))
    else:
        data = profiles()
    print(json.dumps(data, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

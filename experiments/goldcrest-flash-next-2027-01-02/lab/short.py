#!/usr/bin/env python3
"""Compare the six short development cases at common target positions."""
from collections import defaultdict
import gzip
import json
import math
from pathlib import Path
from statistics import median, mean

HERE = Path(__file__).resolve().parent
PAIRS = [
    (["gd0", "gd3"], ["gd1", "gd2"]),
    (["routeperf1", "routeperf2"], ["routeperf0", "routeperf3"]),
    (["workperf1", "workperf2"], ["workperf0", "workperf3"]),
    (["perf281", "perf282"], ["perf280", "perf283"]),
    (["static06", "stats06"], ["quick06", "qrep06"]),
]


def check(test, *msg):
    if not test:
        raise ValueError(msg)


def rate(gaps):
    return len(gaps) * 1e9 / sum(gaps)


def measure(ledger, windows):
    control = [(r["case"], r["prompt_hash"], r["output_hash"]) for r in ledger["a7same"]]
    all_gaps, points = {}, {}
    check(len(control) == 6 and len(set(control)) == 6, "short set")
    for run, traces in windows.items():
        rows = ledger[run]
        check([(r["case"], r["prompt_hash"], r["output_hash"]) for r in rows] == control, run, "replies")
        check([r["case"] for r in rows] == list(traces), run, "order")
        marks = {}
        for r in rows:
            key = r["case"]
            n = 0
            for width, hits, copy, ms in traces[key]:
                check(0 <= hits < width <= 8 and copy in (0, 1) and 0 <= ms < math.inf, run, key)
                marks[key, n, width, hits, copy] = ms
                n += 1 + hits
            check(n == len(r["gaps_ns"]) == r["output_tokens"] - 1 and not r["cached"], run, key)
        gaps = [t for r in rows for t in r["gaps_ns"]]
        check(len(gaps) == 1786 and all(0 <= t for t in gaps), run)
        all_gaps[run], points[run] = gaps, marks
        print(f"{run:16s} {rate(gaps):8.4f} tok/s  {len(marks):4d} rounds  {max(gaps) / 1e6:8.3f} ms max gap")
    for old, new in PAIRS:
        if not set(old+new).issubset(windows):
            continue
        def pooled(labels):
            return rate([v for tag in labels for v in all_gaps[tag]])

        left, right = pooled(old), pooled(new)
        deltas = []
        for a, b in zip(old, new, strict=True):
            for k, ms in points[a].items():
                if k in points[b]:
                    deltas.append((k[2], ms - points[b][k]))
        check(deltas, old, new, "no common windows")
        change = [v for _, v in deltas]
        print(f"{old} -> {new}: {left:.4f} -> {right:.4f} tok/s, {100 * (right/left - 1):+.3f}%")
        print(f"  {len(change)} common windows, saved {mean(change):+.4f} ms mean, {median(change):+.4f} ms median")
        for width in range(1, 9):
            by_width = [ms for w, ms in deltas if w == width]
            if by_width:
                print(f"  width {width}: {len(by_width):4d} common, {median(by_width):+.4f} ms median")


def main():
    ledger = defaultdict(list)
    for row in map(json.loads, (HERE / "timing.jsonl").read_bytes().splitlines()):
        ledger[row["run"]].append(row)
    measure(ledger, json.loads(gzip.decompress((HERE / "short.json.gz").read_bytes())))


if __name__ == "__main__":
    main()

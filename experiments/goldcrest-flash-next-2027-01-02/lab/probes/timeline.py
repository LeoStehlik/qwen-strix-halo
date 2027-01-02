#!/usr/bin/env python3
"""Summarise the HIP timeline between consecutive DFlash2 selections in one profiled request."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import re
from statistics import median

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "measurements/timelines"


def launches(path):
    # The CLR writer emits one event per line. Ignore API calls and stream addresses.
    with path.open("rb") as f:
        for line in f:
            if b'"pid":1,' not in line or b'"ph":"X"' not in line:
                continue
            event = json.loads(line.strip().rstrip(b","))
            if event["dur"] <= 0:
                continue
            full = re.sub(r"\(anonymous namespace\)::|__hip_cuid_[a-f0-9]+|\bvoid ", "", event["name"])
            name = full.split("(")[0].split("<")[0].strip().split(" ")[-1].split("::")[-1]
            name = name.removesuffix("_kernel")
            if name.startswith("Cijk_"):
                name = "blas"
            if not re.fullmatch(r"[a-zA-Z0-9_]+", name):
                name = "other"
            start = round(event["ts"] * 1000)
            end = round((event["ts"] + event["dur"]) * 1000)
            if start < end:
                yield start, end, name


def capture(path):
    [profile] = list(path.glob("clr*.json"))
    trace = (path / "trace").read_text(encoding="utf-8").splitlines()
    if sum(t.startswith("# request") for t in trace) != 1:
        raise ValueError("Choose a single request profile")
    rows = [t.split(" |")[0].split() for t in trace if t.startswith("R ")]
    gpu = sorted(launches(profile))
    anchors = [i for i, t in enumerate(gpu) if t[-1] == "select_walk"]
    if len(anchors) != len(rows) or len(anchors) < 2:
        raise ValueError(f"{len(anchors)} selections, {len(rows)} trace rows")
    # Include any work from other streams crossing a boundary. Never count
    # overlapping launches twice in the union of active device intervals.
    left = 0
    for i, j, row in zip(anchors, anchors[1:], rows):
        start, stop = gpu[i][0], gpu[j][0]
        if start >= stop:
            raise ValueError("Non-increasing selection clock")
        while left < i and gpu[left][1] <= start:
            left += 1
        busy, cursor = 0, start
        ns, counts = Counter(), Counter()
        for a, b, name in gpu[left:j]:
            a, b = max(a, start), min(b, stop)
            if a >= b:
                continue
            busy += max(0, b - max(cursor, a))
            cursor = max(cursor, b)
            ns[name] += b - a
            counts[name] += 1
        yield dict(position=int(row[1]), width=int(row[2]), accepted=int(row[3]), suffix=int(row[4]),
                   trace_ms=float(row[5]), elapsed_ns=stop-start, busy_ns=busy,
                   durations_ns=dict(ns), intervals=dict(counts))


def read(path):
    if path.is_dir():
        return list(capture(path))
    with gzip.open(path, "rt", encoding="ascii") as f:
        return [json.loads(t) for t in f]


def check(rows):
    if not rows:
        raise ValueError("No timeline intervals")
    next_position = rows[0]["position"]
    for row in rows:
        spans, counts = row["durations_ns"], row["intervals"]
        if not (0 <= row["accepted"] < row["width"] <= 8 and row["position"] == next_position):
            raise ValueError("Invalid trace")
        next_position += 1 + row["accepted"]
        if not (spans.keys() == counts.keys() and counts["select_walk"] == 1
                and all(0 < n <= row["elapsed_ns"] * counts[k] for k, n in spans.items())
                and 0 < row["busy_ns"] <= min(row["elapsed_ns"], sum(spans.values()))):
            raise ValueError("Invalid device intervals")


def display(rows, limit=18):
    by_width = defaultdict(list)
    totals = Counter()
    for r in rows:
        by_width[r["width"]].append(r)
        totals.update(r["durations_ns"])

    def values(label, measure):
        print(f"{label[:35]:35}", end="")
        for width in range(1, 9):
            numbers = [measure(x) for x in by_width[width]]
            print(f" {median(numbers) / 1e6:7.3f}" if numbers else "       -", end="")
        print()

    print(f"{'width':35}", " ".join(f"{n:7d}" for n in range(1, 9)))
    print(f"{'intervals':35}", " ".join(f"{len(by_width[n]):7d}" for n in range(1, 9)))
    values("elapsed (ms)", lambda r: r["elapsed_ns"])
    values("active (union)", lambda r: r["busy_ns"])
    values("uncovered", lambda r: r["elapsed_ns"] - r["busy_ns"])
    values("overlap (sum minus union)", lambda r: sum(r["durations_ns"].values()) - r["busy_ns"])
    for kernel, _ in totals.most_common(limit):
        values(kernel, lambda r: r["durations_ns"].get(kernel, 0))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("profile", type=Path, help="directory with trace and CLR JSON, or published .jsonl.gz file")
    parser.add_argument("--save", type=Path, help="new .jsonl.gz file for the interval summary")
    parser.add_argument("--limit", type=int, default=18)
    args = parser.parse_args()
    rows = read(args.profile)
    check(rows)
    if args.save:
        with args.save.open("xb") as fp, gzip.GzipFile(filename="", fileobj=fp, mode="wb", mtime=0) as f:
            for r in rows:
                f.write((json.dumps(r, separators=(",", ":"), sort_keys=True) + "\n").encode())
    display(rows, args.limit)


if __name__ == "__main__":
    main()

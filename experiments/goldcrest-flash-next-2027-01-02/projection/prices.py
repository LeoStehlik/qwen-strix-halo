#!/usr/bin/env python3
"""Check width measurements and replay a different cost table on the same recorded proposals."""
import gzip
import json
import math
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import replay


def costs(label, ledger=None):
    path = HERE.parent / "measurements" / (label + "-cost.jsonl.gz")
    with gzip.open(path, "rt", encoding="ascii") as f:
        rows = [json.loads(line) for line in f]
    if len(rows) != 48:
        raise ValueError(f"{label} needs all 48 requests")
    for i, record in enumerate(rows):
        if record["run"] != label or record["case"] != f"synth{i:02}":
            raise ValueError(f"Unexpected request in {label}")
        if ledger is not None:
            row = ledger[label][i]
            if any(row[key] != record[key] for key in ("case", "prompt_hash", "output_hash")):
                raise ValueError(f"{label} request {i} differs from timing record")
        total = 0
        for width, n, ms in record["windows"]:
            if not (0 <= n < width <= 8 and math.isfinite(ms) and ms > 0):
                raise ValueError("Invalid window")
            total += n + 1
        if total != 255:
            raise ValueError(f"{label} request {i} has {total} transitions")
    return rows


def medians(rows):
    by_width = [[] for _ in range(8)]
    for record in rows:
        for width, _, ms in record["windows"]:
            by_width[width - 1].append(ms)
    return tuple(median(a) for a in by_width), tuple(map(len, by_width))


def rate(groups, policy, budget, measured):
    tokens, elapsed = 0, 0.0
    for rows in groups:
        pos, made, spent = 0, 16.0, 380.0
        while pos < len(rows):
            match, confidence = rows[pos]
            width = replay.choose(policy, confidence, min(0.072, max(0.023, made / spent)), budget)
            step = min(width, match + 1, len(rows) - pos)
            tokens += step
            elapsed += measured[width - 1]
            pos += step
            made = 0.94 * made + step
            spent = 0.94 * spent + budget[width - 1]
    return tokens * 1e3 / elapsed


def run(label, ledger=None):
    base = costs("cstep", ledger)
    prices, counts = medians(base)
    if sum(counts) != 4119 or any(abs(v - p) > 1e-8 for v, p in zip(prices, replay.PRICE)):
        raise ValueError("Recorded development costs have changed")
    new = costs(label, ledger)
    same = sum(z["output_hash"] == y["output_hash"] for z, y in zip(base, new))
    if any(z["prompt_hash"] != y["prompt_hash"] for z, y in zip(base, new)):
        raise ValueError("Different prompt")
    actual, counts = medians(new)
    train = medians([r for i, r in enumerate(new) if i % 4 != 3])[0]
    print(f"{label}   {same}/48 replies equal to cstep")
    print("width count  original   updated   fit split  (ms)")
    for i, (n, old_ms, ms, fit) in enumerate(zip(counts, prices, actual, train), 1):
        print(f"{i:5} {n:5}  {old_ms:8.4f}  {ms:8.4f}  {fit:8.4f}")
    groups = list(replay.load("f248320_4").values())
    print("Simulated tok/s on fixed proposals with updated latency charges")
    print("split          confidence 0.60  original fit  new fit  training prices")
    for split in ("training", "development", "all"):
        part = [r for i, r in enumerate(groups) if split == "all" or (i % 4 == 3) == (split == "development")]
        if not math.isclose(rate(part, "fit", replay.PRICE, replay.PRICE), replay.simulate(part, "fit")):
            raise ValueError("Replay consistency")
        options = [(0.60, prices), ("fit", prices), ("fit", actual), ("fit", train)]
        values = [rate(part, method, table, actual) for method, table in options]
        print(f"{split:14s} {values[0]:14.4f}  {values[1]:12.4f} {values[2]:8.4f}  {values[3]:15.4f}")


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "cstep")

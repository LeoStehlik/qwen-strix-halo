#!/usr/bin/env python3
"""Replay width decisions on recorded candidate confidence and target-prefix matches.

Each position was drafted on the GPU with the exact preceding target tokens.
The time charge below is a median from cstep, so the resulting rates are model
estimates. Timed sequential runs are in the measurements directory.
"""
from pathlib import Path
import csv
import gzip
import math


ROOT = Path(__file__).resolve().parent
PRICE = (48.824, 55.501, 61.5615, 67.5745, 73.9825, 80.3725, 89.129, 96.8945)
VARIANTS = ("p1_4", "f248320_4", "f248320_0")


def load(variant):
    groups = {f"synth{i:02}": [] for i in range(48)}
    with gzip.open(ROOT / (variant + ".csv.gz"), "rt", encoding="ascii") as f:
        for record in csv.DictReader(f):
            rows = groups[record["case"]]
            pos, hit, left = (int(record[k]) for k in ("pos", "hits", "available"))
            p = [float(record[f"p{i}"]) for i in range(1, 8)]
            if pos != len(rows) or left != min(7, 255 - pos) or not 0 <= hit <= left or not all(0 <= x <= 1 for x in p):
                raise ValueError(f"Malformed row for {variant}, {record['case']}, position {pos}")
            rows.append((hit, p))
    if any(len(rows) != 255 for rows in groups.values()):
        raise ValueError("Short replay dataset")
    return groups


def choose(policy, prob, rate, price=PRICE):
    reach = 1.0
    best, total = 0.0, 0.0
    width = 1
    for i, x in enumerate(prob):
        if policy == "odds":
            q = x / (2.0 - x)
        elif policy in ("fit", "fixed"):
            f = (-0.9811 - 0.0438 * i + 2.4719 * (x - 0.8) + 4.19 * math.sqrt(1 - x)
                 + 1.403 * (-math.log(1.005 - x) - 2.0))
            q = 1.0 / (1.0 + math.exp(-f))
            if policy == "fixed":
                rate = 0.044
        else:
            reach *= x
            if reach < float(policy):
                break
            width += 1
            continue
        reach *= q
        total += reach - rate * (price[i + 1] - price[i])
        if total > best:
            best, width = total, i + 2
    return width


def simulate(groups, policy):
    charged, tokens = 0.0, 0
    for rows in groups:
        pos, made, spent = 0, 16.0, 380.0
        while pos < len(rows):
            match, p = rows[pos]
            width = choose(policy, p, min(0.072, max(0.023, made / spent)))
            accepted = min(width, match + 1, len(rows) - pos)
            charged += PRICE[width - 1]
            tokens += accepted
            pos += accepted
            made = 0.94 * made + accepted
            spent = 0.94 * spent + PRICE[width - 1]
    return tokens * 1000 / charged


def results():
    for variant in VARIANTS:
        groups = load(variant)
        for label in ("calibration", "held"):
            part = [r for i, r in enumerate(groups.values()) if (i % 4 == 3) == (label == "held")]
            matches = [hit for items in part for hit, p in items]
            estimates = {p: simulate(part, p) for p in (0.35, 0.5, 0.6, "odds", "fit", "fixed")}
            yield variant, label, len(matches), sum(x > 0 for x in matches), sum(matches), estimates


if __name__ == "__main__":
    print("screen split positions next_hits sum_prefixes | estimated tok/s at .35 .50 .60 odds fit fixed")
    for table, split, n, first, prefix, rates in results():
        print(table, split, n, first, prefix, "|", *(f"{v:.4f}" for v in rates.values()))

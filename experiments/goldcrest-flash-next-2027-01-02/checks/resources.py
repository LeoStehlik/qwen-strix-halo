#!/usr/bin/env python3
"""Read system samples for the complete benchmark processes, including model loading."""
import argparse
import csv
import gzip
import json
import math
from pathlib import Path


FOLDER = Path(__file__).resolve().parents[1] / "measurements" / "resources"
COLUMNS = ["elapsed", "available_gib", "swap_gib", "edge_c", "apu_w", "gtt_gib"]


def profile(reader):
    if reader.fieldnames != COLUMNS:
        raise ValueError("Different telemetry schema")
    data = [[float(v[k]) for k in COLUMNS] for v in reader]
    if len(data) < 2 or not all(math.isfinite(x) and x >= 0 for row in data for x in row):
        raise ValueError("Incomplete telemetry")
    elapsed, available, swap, temp, power, gtt = zip(*data)
    intervals = [b - a for a, b in zip(elapsed, elapsed[1:])]
    if min(intervals) <= 0:
        raise ValueError("Invalid sample order")
    return dict(samples=len(data), elapsed=elapsed[-1], max_sample_gap_s=max(intervals),
                min_available_gib=min(available), max_swap_gib=max(swap), init_swap_gib=swap[0],
                peak_c=max(temp), peak_w=max(power), peak_gtt_gib=max(gtt))


def summaries():
    data = {}
    for path in sorted(FOLDER.glob("*.csv.gz")):
        with gzip.open(path, "rt", encoding="ascii", newline="") as f:
            data[path.name.split(".")[0]] = profile(csv.DictReader(f))
    if len(data) != 5:
        raise ValueError("Missing resource log")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    rows = summaries()
    if args.json:
        print(json.dumps(rows, indent=2))
        return
    print("Run                 Min available GiB   Max GTT GiB   Max swap GiB   Max edge °C   Peak APU W")
    for run, row in rows.items():
        print(f"{run:18s} {row['min_available_gib']:18.3f} {row['peak_gtt_gib']:13.3f}"
              f" {row['max_swap_gib']:14.3f} {row['peak_c']:13.1f} {row['peak_w']:12.3f}")


if __name__ == "__main__":
    main()

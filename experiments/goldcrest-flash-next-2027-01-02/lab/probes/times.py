#!/usr/bin/env python3
"""Compare operator timings, in microseconds, at each verification width."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
import argparse
import math

LOGS = Path(__file__).resolve().parent / "logs"
PICKS = {"gdn20": 6, "route23": 8, "ws24": 10, "ab25": 9, "h26x": 2, "bf27": 2, "h29x": 2, "q32": 5}


def collect(lines):
    vals = defaultdict(list)
    failed = Counter()
    seen = set()
    for line in lines:
        fields = line.split()
        if fields[0] == "sha256":
            continue
        if fields[0] == "mode":
            _, mode, _, err, *times = fields
            if len(times) != 8:
                raise ValueError(line)
            for width, t in enumerate(times, 1):
                vals[int(mode), 1, width].append(float(t))
            if int(err):
                failed[int(mode)] += 1
            continue
        w, n, order, mode, err = map(int, fields[:5])
        key = mode, n, w, order
        if key in seen or order not in (0, 1) or w not in range(1, 9):
            raise ValueError(line)
        seen.add(key)
        if err:
            failed[mode] += 1
        vals[mode, n, w].extend(map(float, fields[5:]))
    if failed[0] or not vals:
        raise ValueError("Missing or incomplete reference")
    if seen and any((m, n, w, 1 - r) not in seen for m, n, w, r in seen):
        raise ValueError("Missing reverse run")
    shapes = sorted({n for m, n, w in vals})
    table = {}
    for m in sorted({m for m, n, w in vals}):
        if failed[m]:
            continue
        cells = {}
        for n in shapes:
            row = []
            for w in range(1, 9):
                samples = vals[m, n, w]
                if not samples or not all(t > 0 and math.isfinite(t) for t in samples):
                    raise ValueError((m, n, w, samples))
                row.append(median(samples))
            cells[n] = row
        table[m] = cells
    return table, +failed


def means(cells):
    by_width = [mean(values) for values in zip(*cells.values(), strict=True)]
    return [mean(by_width), *by_width]


def view(path, mode=None, shape=None):
    rows, failed = collect(path.read_text().splitlines())
    if shape is not None and shape not in rows[0]:
        raise ValueError(f"Choose a shape in {sorted(rows[0])}")
    result = {k: means({shape: v[shape]} if shape is not None else v) for k, v in rows.items()}
    if mode is not None and mode not in result:
        raise ValueError(f"Choose a passing mode in {sorted(result)}")
    choices = sorted(result, key=lambda k: result[k][0]) if mode is None else [0, mode]
    print(f"{path.stem}  group {shape if shape is not None else 'mean'}  excluded {sum(failed.values())} failed cases")
    print("mode", *(f"{name:>9}" for name in ["mean", *range(1, 9)]), "     change")
    for k in dict.fromkeys(choices):
        t = result[k]
        print(f"{k:4d}", *(f"{x:9.3f}" for x in t), f"{100 * (t[0] / result[0][0] - 1):+10.3f}%")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("run", nargs="?", choices=[*PICKS, "gdn21", "gdn22"])
    parser.add_argument("--mode", type=int)
    parser.add_argument("--group", type=int)
    args = parser.parse_args()
    if args.run:
        view(LOGS / (args.run + ".txt"), args.mode, args.group)
    elif args.mode is not None or args.group is not None:
        parser.error("Choose a run for --mode or --group")
    else:
        for tag, mode in PICKS.items():
            view(LOGS / (tag + ".txt"), mode)


if __name__ == "__main__":
    main()

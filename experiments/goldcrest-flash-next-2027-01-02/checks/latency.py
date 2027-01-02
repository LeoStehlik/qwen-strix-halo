#!/usr/bin/env python3
"""Check all orders and include the time spent waiting for the first token."""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench


def profile(rows, reference):
    gaps = sorted(t for r in rows for t in r["gaps_ns"])
    n = len(gaps)
    wall_ns = sum(r["wall_ns"] for r in rows)
    first_ns = sum(r["first_ns"] for r in rows)
    decode_ns = sum(gaps)
    if n != 511 * len(rows) or not n or decode_ns + first_ns > wall_ns:
        raise ValueError("Check token and request boundaries")

    def nearest_rank(p):
        return gaps[(p * n + 99) // 100 - 1] / 1e6

    return dict(
        requests=len(rows), inputs=sum(r["inputs"] for r in rows),
        equal=sum(r["output_hash"] == reference[r["case"]] for r in rows),
        gaps=n, first_s=first_ns / 1e9, decode_s=decode_ns / 1e9,
        final_s=(wall_ns - first_ns - decode_ns) / 1e9, wall_s=wall_ns / 1e9,
        decode_tps=1e9 * n / decode_ns, p95_ms=nearest_rank(95), p99_ms=nearest_rank(99),
        longest_ms=gaps[-1] / 1e6, over_100_ms=sum(x >= 100000000 for x in gaps),
        prefill_tps=1000 * sum(r["inputs"] for r in rows) / sum(r["prefill_ms"] for r in rows),
    )


def compare(a, b, target):
    if not a or len(a) != len(b):
        raise ValueError("Incomplete comparison")
    for x, y in zip(a, b):
        if any(x[key] != y[key] for key in ("case", "prompt_hash", "inputs", "cap", "output_tokens")):
            raise ValueError("Different tasks")
        if y["output_hash"] != target[y["case"]]:
            raise ValueError(f"{y['case']} candidate differs from the ordinary answer")
    old, new = profile(a, target), profile(b, target)
    return dict(
        published=old, fast=new, gain_pct=100 * (new["decode_tps"] / old["decode_tps"] - 1),
        decode_saved_s=old["decode_s"] - new["decode_s"],
        wall_saved_s=old["wall_s"] - new["wall_s"],
        wall_reduction_pct=100 * (1 - new["wall_s"] / old["wall_s"]),
    )


def summary(root):
    controls = bench.CASES
    ref, rows = bench.read_run(root / "ordinary")
    if ref["mode"] != "ordinary":
        raise ValueError("Use the ordinary control")
    target = {r["case"]: r["output_hash"] for r in rows}
    workers = set()
    pairs = []
    orders = ("forward", "reverse")
    for order in orders:
        ck, a = bench.read_run(root / ("published-" + order))
        fk, b = bench.read_run(root / ("fast-" + order))
        if (ck["mode"], fk["mode"]) != ("stock", "fast"):
            raise ValueError("Different decode profiles")
        if any(p["reverse"] != (order == "reverse") or p["mmap_only"] or p["all_experts"] for p in (ck, fk)):
            raise ValueError("Different prompt order, cache request or loading hint")
        workers.add((ck["worker"], fk["worker"]))
        if len(workers) != 1 or ck["worker"] == fk["worker"]:
            raise ValueError("Check worker identities across orders")
        pairs.extend((order, x, y) for x, y in zip(a, b, strict=True))
    groups = {"all": pairs}
    for o in orders:
        groups[o] = [p for p in pairs if p[0] == o]
    for k in ("prose", "code", "4k", "32k", "128k"):
        groups[k] = [p for p in pairs if k in p[1]["case"].split("_")]
    for case in controls:
        groups[case] = [p for p in pairs if p[1]["case"] == case]
    for order, x, y in pairs:
        groups[order + "/" + x["case"]] = [(order, x, y)]
    return {k: compare([x for _, x, _ in grp], [y for _, _, y in grp], target) for k, grp in groups.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--root", type=Path, default=HERE.parent / "measurements/release")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    data = summary(args.root)
    if args.json:
        print(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))
        return
    print("Group                    R2.2 tok/s  New tok/s     Gain   Decode s saved   Wall s saved   Gap p99 ms (old/new)")
    for name, row in data.items():
        a, b = row["published"], row["fast"]
        print(f"{name:25} {a['decode_tps']:9.3f} {b['decode_tps']:10.3f} {row['gain_pct']:+7.2f}%"
              f" {row['decode_saved_s']:16.3f} {row['wall_saved_s']:14.3f}"
              f" {a['p99_ms']:9.3f} / {b['p99_ms']:.3f}")


if __name__ == "__main__":
    main()

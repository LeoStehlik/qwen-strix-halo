#!/usr/bin/env python3
"""Compare matched orders in the recorded six-prompt runs using only measured gaps."""
import argparse
from collections import Counter
import json
from pathlib import Path


M = Path(__file__).resolve().parents[1] / "measurements"


def summaries():
    config = json.loads((M / "series.json").read_bytes())
    by_run = {r["run"]: r for r in config["runs"]}
    data = {s: {} for s in config["series"]}
    for line in (M / "timing.jsonl").read_bytes().splitlines():
        item = json.loads(line)
        meta = by_run[item["run"]]
        key = meta["order"], item["case"]
        rows = data[meta["series"]]
        if key in rows or len(item["gaps_ns"]) != 511 or item["output_tokens"] != 512:
            raise ValueError(f"Duplicate or short row at {key}")
        rows[key] = item
    return data


def profile(block, target):
    rows = list(block)
    intervals = [v for r in rows for v in r["gaps_ns"]]
    seconds = sum(intervals) * 1e-9
    checks = sum(r["verified"] for r in rows)
    first = sum(r["first_ns"] for r in rows) * 1e-9
    prompt = sum(r["prefill_ms"] for r in rows) * 1e-3
    read = sum(r["inputs"] for r in rows)
    done = sum(r["output_hash"] == target[r["case"]] for r in rows)
    n = len(intervals)
    delays = Counter(w for r in rows for w, _, _, _ in r["windows"])
    if n != checks + sum(r["accepted"] for r in rows) or sum(delays.values()) != checks:
        raise ValueError("Incomplete verification trace")
    return dict(prompts=len(rows), same=done, decode_intervals=n, decode_s=seconds, decode_tps=n / seconds,
                verified=checks, tokens_per_round=n / checks, ms_per_round=1000 * seconds / checks,
                widths=dict(sorted(delays.items())), worst_gap_ms=max(intervals) * 1e-6,
                reads=read, prefill_s=prompt, prefill_tps=read / prompt, first_s=first,
                sum_request_s=sum(r["wall_ns"] for r in rows) * 1e-9)


def comparison(data, control, candidate, same=False):
    if control == candidate:
        raise ValueError("Choose different series")
    ref = {r["case"]: r["output_hash"] for r in data["local-reference"].values()}
    a, b = data[control], data[candidate]
    if not a or a.keys() != b.keys() or len(a) % 6:
        raise ValueError("Use the same set of prompts and orders on both workers")
    for k in a:
        if a[k]["prompt_hash"] != b[k]["prompt_hash"] or a[k]["cached"] or b[k]["cached"]:
            raise ValueError(f"Prompt or cache mismatch at {k}")
    groups = {"all": list(a)}
    for order in ["forward", "reverse"]:
        if keys := [k for k in a if k[0] == order]:
            groups[order] = keys
    for part in ["prose", "code", "4k", "32k", "128k"]:
        groups[part] = [k for k in a if part in k[1].split("_")]
    for name in ref:
        groups[name] = [k for k in a if k[1] == name]
    result = {}
    for name, keys in groups.items():
        before, after = [profile((table[k] for k in keys), ref) for table in (a, b)]
        if after["same"] != len(keys) or (same and before["same"] != len(keys)):
            raise ValueError(f"Ordinary reply mismatch in group {name}")
        # A speed ratio is distinct from a percentage reduction in elapsed time.
        ratio = after["decode_tps"] / before["decode_tps"]
        rounds = before["verified"] / after["verified"]
        price = before["ms_per_round"] / after["ms_per_round"]
        if abs(ratio - price * rounds) > 1e-10:
            raise ValueError("Inconsistent decomposition")
        result[name] = dict(before=before, after=after, ratio=ratio, rounds_factor=rounds,
                            price_factor=price, change_pct=100 * (ratio - 1),
                            saved_s=before["decode_s"] - after["decode_s"])
    return result


def main():
    data = summaries()
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("control", choices=data)
    parser.add_argument("candidate", choices=data)
    parser.add_argument("--same", action="store_true", help="require the control to match ordinary decoding too")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = comparison(data, args.control, args.candidate, args.same)
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    print(args.control, "vs", args.candidate)
    print("group         tok/s before and after     gain     seconds saved   ordinary replies")
    for key, r in result.items():
        a, b = r["before"], r["after"]
        print(f"{key:14s} {a['decode_tps']:8.3f} {b['decode_tps']:10.3f} {r['change_pct']:+9.3f}% "
              f"{r['saved_s']:13.5f}     {a['same']}/{a['prompts']}   {b['same']}/{b['prompts']}")
    for label, x in zip((args.control, args.candidate), ("before", "after")):
        row = result["all"][x]
        print(f"{label}  {row['verified']} rounds  {row['tokens_per_round']:.4f} tokens/round  "
              f"{row['ms_per_round']:.4f} ms/round  prefill {row['prefill_tps']:.3f} tok/s  "
              f"worst gap {row['worst_gap_ms']:.3f} ms")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Pool cold benchmark intervals and check the replies against ordinary T2."""
import argparse
import json
import math
from pathlib import Path
import re
import sys


HERE = Path(__file__).resolve().parents[1]
CASES = json.loads((HERE / "identity.json").read_bytes())["inputs_hashes"]


def require(test, *detail):
    if not test:
        raise ValueError(detail)


def records(path):
    return [json.loads(row) for row in path.read_bytes().splitlines()]


def read_run(path):
    plan = json.loads((path / "plan.json").read_bytes())
    rows = records(path / "timing.jsonl")
    cases = list(CASES)
    if plan["reverse"]:
        cases.reverse()
    require([r["case"] for r in rows] == cases, path, "incomplete or different prompt order")
    require(plan["mode"] in ("ordinary", "fast", "stock"), path, "unexpected profile")
    require(re.fullmatch("[0-9a-f]{64}", plan["worker"]), path, "worker digest")
    for r in rows:
        key = r["case"]
        require([r["inputs"], r["prompt_hash"]] == CASES[key], path, key, "prompt")
        require(r["output_tokens"] == r["cap"] == 512 and r["finish"] == "length", path, key, "stop")
        require(re.fullmatch("[0-9a-f]{64}", r["output_hash"]), path, key, "response digest")
        gaps = r["gaps_ns"]
        require(r["cached"] == 0 and len(gaps) == 511, path, key, "cache or interval count")
        require(all(type(g) is int and g >= 0 for g in gaps) and sum(gaps) > 0, path, key, "intervals")
        require(math.isfinite(r["prefill_ms"]) and r["prefill_ms"] > 0 and r["first_ns"] > 0 and
                r["first_ns"] + sum(gaps) <= r["wall_ns"], path, key, "timing")
    return plan, rows


def rate(rows, kind=None):
    gaps = [n for row in rows if kind is None or kind in row["case"].split("_") for n in row["gaps_ns"]]
    return len(gaps) * 1e9 / sum(gaps)


def summarize(paths, reference):
    results = [read_run(p) for p in paths]
    plan = results[0][0]
    for config, _ in results:
        require(all(config[k] == plan[k] for k in ("mode", "worker", "mmap_only", "all_experts")),
                "pool only runs of the same worker, mode, residency request and loading hint")
    require(len(results) <= 2 and len({p["reverse"] for p, _ in results}) == len(results),
            "supply one order or one forward and one reverse run")
    rows = [r for _, case in results for r in case]
    gaps = [n for r in rows for n in r["gaps_ns"]]
    diffs = [f"{i + 1}/{r['case']}" for i, (_, w) in enumerate(results) for r in w
             if r["output_hash"] != reference[r["case"]]]
    return dict(mode=plan["mode"], worker=plan["worker"], mmap_only=plan["mmap_only"],
                all_experts=plan["all_experts"], orders=["reverse" if p["reverse"] else "forward" for p, _ in results],
                prompts=len(rows), decode_gaps=len(gaps), decode_tps=rate(rows),
                longest_gap_ms=max(gaps) / 1e6, gaps_at_least_100ms=sum(n >= 100000000 for n in gaps),
                prefill_tps=1000 * sum(r["inputs"] for r in rows) / sum(r["prefill_ms"] for r in rows),
                parts={k: rate(rows, k) for k in ("prose", "code", "4k", "32k", "128k")},
                identical_replies=len(rows)-len(diffs), different_replies=diffs)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("run", nargs="+", type=Path)
    parser.add_argument("--against", type=Path, nargs="+", help="control from the same benchmark")
    parser.add_argument("--ordinary", type=Path, help="override the recorded ordinary reference with a local run")
    parser.add_argument("--expect-match", action="store_true", help="fail if any candidate reply differs")
    args = parser.parse_args()
    if args.ordinary:
        plan, raw = read_run(args.ordinary)
        require(plan["mode"] == "ordinary", "--ordinary needs a no-draft run")
    else:
        raw = [r for r in records(HERE / "measurements/timing.jsonl") if r["run"] == "pureall"]
    reference = {r["case"]: r["output_hash"] for r in raw}
    require(len(reference) == len(raw) == 6 and reference.keys() == CASES.keys(), "reference incomplete")
    candidate = summarize(args.run, reference)
    result = {"candidate": candidate}
    if args.against:
        control = summarize(args.against, reference)
        require(sorted(candidate["orders"]) == sorted(control["orders"]), "different run orders")
        require(candidate["mmap_only"] == control["mmap_only"], "different loading hints")
        result["control"] = control
        result["decode_change_pct"] = 100 * (candidate["decode_tps"] / control["decode_tps"] - 1)
    print(json.dumps(result, indent=2, allow_nan=False))
    return int(args.expect_match and bool(candidate["different_replies"]))


if __name__ == "__main__":
    sys.exit(main())

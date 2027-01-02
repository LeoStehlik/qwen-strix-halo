#!/usr/bin/env python3
"""Compare grades and output fingerprints on the same JSON and arithmetic tasks."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "measurements/quality.jsonl"
GROUPS = ("json-direct", "json-high", "math-direct", "math-high")


def runs():
    cases = json.loads((HERE / "answers.json").read_bytes())
    grouped = defaultdict(dict)
    for line in DATA.read_bytes().splitlines():
        row = json.loads(line)
        key = row["case"]
        question = cases[key]
        target = grouped[row["run"]]
        if (key in target or row["group"] != question["group"] or row["cap"] != question["cap"]
                or row["prompt_hash"] != question["digest"]):
            raise ValueError(f"Unexpected task {key} in {row['run']}")
        target[key] = row
    if not grouped or any(tasks.keys() != cases.keys() for tasks in grouped.values()):
        raise ValueError("Missing or incomplete runs")
    return grouped


def changes(reference, candidate):
    result = {}
    for group in (*GROUPS, "all"):
        rows = [r for r in candidate.values() if group == "all" or r["group"] == group]
        counts = Counter(r["grade"] for r in rows)
        matches, gains, losses = [], [], []
        for row in rows:
            key = row["case"]
            ref = reference[key]
            if row["output_hash"] == ref["output_hash"]:
                if (row["grade"], row["finish"], row["output_tokens"]) != (
                        ref["grade"], ref["finish"], ref["output_tokens"]):
                    raise ValueError(f"Identical output received different grades on {key}")
                matches.append(key)
            if ref["grade"] == "pass" and row["grade"] != "pass":
                losses.append(key)
            elif ref["grade"] != "pass" and row["grade"] == "pass":
                gains.append(key)
        result[group] = dict(tasks=len(rows), passed=counts["pass"], grades=dict(counts),
                             output_tokens=sum(r["output_tokens"] for r in rows),
                             unchanged=len(matches), changed=len(rows)-len(matches), gained=gains, lost=losses)
    return result


def main():
    data = runs()
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--against", choices=sorted(data), default="pureqa")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    table = {tag: changes(data[args.against], records) for tag, records in data.items()}
    if args.json:
        print(json.dumps(table, indent=2))
        return
    print("Ordinary reference" if args.against == "pureqa" else "Reference", args.against)
    print("worker       JSON       JSON-high  math       math-high   all        same      tokens")
    for tag, result in table.items():
        total = result["all"]
        cells = [f"{result[k]['passed']}/{result[k]['tasks']}" for k in (*GROUPS, "all")]
        print(f"{tag:12}", *(f"{v:10}" for v in cells), f"{total['unchanged']:4d}   {total['output_tokens']:7d}")
        for key in ("gained", "lost"):
            if total[key]:
                print(f"  {key} " + ", ".join(total[key]))


if __name__ == "__main__":
    main()

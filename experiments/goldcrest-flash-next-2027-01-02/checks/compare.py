#!/usr/bin/env python3
"""Compare GPU checks with an ordinary run or with width one of the forced test."""
import argparse
import collections
import hashlib
import json
from pathlib import Path


def load(path):
    def records(key):
        with (path / (key + ".jsonl")).open(encoding="utf-8") as f:
            yield from map(json.loads, f)

    rows = {}
    vectors = collections.defaultdict(list)
    for row in records("requests"):
        key = row["case"]
        if key in rows or not row["output_tokens"]:
            raise ValueError(f"Bad request {key}")
        rows[key] = row
    if not rows:
        raise ValueError("Missing requests")
    if (path / "vectors.jsonl").exists():
        for item in records("vectors"):
            key = item["case"]
            if item["offset"] != len(vectors[key]) or item["pos"] != rows[key]["inputs"] - 1 + item["offset"]:
                raise ValueError(f"Non-consecutive scores for {key}")
            vectors[key].append(item)
        for key in rows:
            if len(vectors[key]) != rows[key]["output_tokens"]:
                raise ValueError(f"Incomplete decision record for {key}")
    return rows, vectors


def compare(key, left, right, u, v):
    for field in ("prompt_hash", "inputs", "cap", "finish", "grade"):
        if left.get(field) != right.get(field):
            raise ValueError(f"{key} changed {field}")
    if left.get("cached", 0) != right.get("cached", 0) and "cancel" not in key:
        raise ValueError(f"{key} changed prefix reuse")
    # STOP is asynchronous. Compare every pre-stop decision on the shorter path.
    if left["output_tokens"] != right["output_tokens"]:
        if not key.endswith("-cancel"):
            raise ValueError(f"{key} changed length")
        n = min(left["output_tokens"], right["output_tokens"])
        common = []
        for row, scores in ((left, u), (right, v)):
            if "prefixes" in row:
                prefixes = row["prefixes"]
                if len(prefixes) != row["output_tokens"] or prefixes[-1] != row["output_hash"]:
                    raise ValueError(f"{key} has incomplete prefix digests")
                common.append(prefixes[n - 1])
            else:
                predicted = [str(x["argmax"]) for x in scores]
                if hashlib.sha256(" ".join(predicted).encode()).hexdigest() != row["output_hash"]:
                    raise ValueError(f"{key} is missing the output prefix")
                common.append(hashlib.sha256(" ".join(predicted[:n]).encode()).hexdigest())
        if common[0] != common[1]:
            raise ValueError(f"{key} changed the shared prefix")
    elif left["output_hash"] != right["output_hash"]:
        raise ValueError(f"{key} changed output tokens")
    if bool(u) != bool(v):
        raise ValueError(f"{key} is missing one score dump")
    for a, b in zip(u, v):
        if a["vector"] != b["vector"] or a["argmax"] != b["argmax"]:
            raise ValueError(f"{key} changed decision {a['offset']}")
    return min(len(u), len(v))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("run", type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--against", type=Path)
    action.add_argument("--forced", action="store_true")
    args = parser.parse_args()
    rows, vectors = load(args.run)
    if args.forced:
        ref, known = rows, vectors
        if not vectors:
            raise ValueError("Missing score dump")
    else:
        ref, known = load(args.against)
        if rows.keys() != ref.keys():
            raise ValueError("Mismatched case lists")
    checked = total = 0
    for key, row in rows.items():
        other = key.rsplit("_", 1)[0] + "_1" if args.forced else key
        checked += compare(key, ref[other], row, known.get(other, []), vectors.get(key, []))
        total += min(row["output_tokens"], ref[other]["output_tokens"])
    print(f"{len(rows)} requests, {total} shared output positions, {checked} FP32 decision vectors")
    if "grade" in next(iter(rows.values())):
        print(dict(collections.Counter(r["grade"] for r in rows.values())))


if __name__ == "__main__":
    main()

"""Summarise the saved first-token vectors from two matching runs.

Optional. Requires NumPy and the worker's first.* files. Those buffers are not
included in the public dataset. Use verify.py to audit the compact records.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def read(directory, row):
    raw = (directory / f"first.{row['seq']}").read_bytes()
    if hashlib.sha256(raw).hexdigest() != row["scores"]:
        raise ValueError(f"{directory}, request {row['seq']}: different score digest")
    v = np.frombuffer(raw, dtype="<f4").astype(np.float64)
    if len(v) != 248_320 or not np.isfinite(v).all():
        raise ValueError(f"invalid scores in {directory}, request {row['seq']}")
    return v


def leaders(v):
    best = int(v.argmax())
    other = v.copy()
    other[best] = -np.inf
    second = int(other.argmax())
    return dict(first=best, second=second, margin=float(v[best] - v[second]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old", type=Path)
    parser.add_argument("new", type=Path)
    args = parser.parse_args()
    pairs = (Path(__file__).parent / "replay.jsonl").read_text().splitlines()
    if len(pairs) != 242:
        raise ValueError("expected two runs of 121 requests")
    for x, y in zip(map(json.loads, pairs[:121]), map(json.loads, pairs[121:])):
        if x["seq"] != y["seq"] or x["prompt"] != y["prompt"]:
            raise ValueError("mismatched request")
        a = read(args.old, x)
        b = read(args.new, y)
        if x["name"] == "spacer":
            continue
        d = b - a
        delta = dict(seq=x["seq"], old=leaders(a), new=leaders(b),
                     changed=int(np.count_nonzero(d)), rms=float(np.sqrt(np.mean(d*d))),
                     max_abs=float(np.max(np.abs(d))))
        print(json.dumps(delta, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Measure differences between complete committed score vectors, without printing answers."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import numpy as np


def locate(path, span, row):
    first = row["inputs"] - 1
    count = row["output_tokens"]
    offsets = {}
    with path.open("rb") as f:
        f.seek(span["start"])
        while f.tell() < span["end"]:
            magic, width, size, _, pos = struct.unpack("<4iq", f.read(24))
            if magic != 0x53474F4C or size != 248320 or not 1 <= width <= 16:
                raise ValueError(f"Unknown logit record at {f.tell() - 24}")
            for j in range(width):
                offset = pos + j - first
                if 0 <= offset < count:
                    offsets[offset] = f.tell() + j * size * 4
            f.seek(width * size * 4, 1)
        if f.tell() != span["end"] or len(offsets) != count:
            raise ValueError("Incomplete decision dump")
    return offsets


def index(run):
    def load(name):
        return list(map(json.loads, (run / (name + ".jsonl")).read_bytes().splitlines()))
    path = run / "scores.bin"
    result = {}
    for r, s in zip(load("requests"), load("ranges"), strict=True):
        if r["case"] != s["case"] or r["case"] in result:
            raise ValueError("Mismatched or duplicate case")
        result[r["case"]] = r, locate(path, s, r)
    return path, result


def compare(x, y):
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Non-finite score")
    def logp(v):
        v = v.astype(np.float64) - float(v.max())
        return v - np.log(np.exp(v).sum())
    a, b = logp(x), logp(y)
    return dict(left=hashlib.sha256(x).hexdigest(), right=hashlib.sha256(y).hexdigest(),
                same_winner=bool(x.argmax() == y.argmax()), max_abs=float(np.max(np.abs(x-y))),
                kl=float(np.dot(np.exp(a), a-b)))


def run(files, key):
    rows = [r[key] for f, r in files]
    if len({r["prompt_hash"] for r, p in rows}) != 1:
        raise ValueError(f"Different prompts for {key}")
    n = min(len(p) for r, p in rows)
    # Once different tokens win, further vectors may have different histories.
    # This diagnostic is intended for ordinary greedy pairs.
    with files[0][0].open("rb") as first, files[1][0].open("rb") as second:
        for i in range(n):
            pair = []
            for stream, (_, pos) in zip([first, second], rows, strict=True):
                stream.seek(pos[i])
                vec = np.fromfile(stream, "<f4", 248320)
                if vec.size != 248320 or not np.isfinite(vec).all():
                    raise ValueError("Invalid vector")
                pair.append(vec)
            if np.array_equal(pair[0].view("<u4"), pair[1].view("<u4")):
                continue
            d = compare(*pair)
            yield dict(case=key, offset=i, pos=rows[0][0]["inputs"] + i - 1, **d)
            if not d["same_winner"]:
                break


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    a = parser.parse_args()
    pair = list(map(index, [a.reference, a.candidate]))
    if pair[0][1].keys() != pair[1][1].keys():
        raise ValueError("Mismatched cases")
    for key in pair[0][1]:
        for row in run(pair, key):
            print(json.dumps(row, allow_nan=False))


if __name__ == "__main__":
    main()

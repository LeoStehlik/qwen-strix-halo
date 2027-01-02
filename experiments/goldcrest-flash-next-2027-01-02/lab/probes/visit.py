#!/usr/bin/env python3
"""Check that only the third tapped vector changed, then optionally combine the two readings."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import numpy as np


HEADER = struct.Struct("<5q")
N = 2560
NTAP = 5


def emit(last, first, dst, fraction):
    if not 0 <= fraction <= 1:
        raise ValueError("Fraction of first-pass values must be in [0, 1]")
    at = changed = unchanged = steps = prompts = 0
    digest = hashlib.sha256()
    with last.open("rb") as a, first.open("rb") as b, dst.open("xb") as out:
        while True:
            x, y = a.read(HEADER.size), b.read(HEADER.size)
            if x != y:
                raise ValueError(f"Different packet at {at}")
            if not x:
                break
            op, pos, n, rows, token = HEADER.unpack(x)
            if op not in range(4) or not 0 <= rows <= 2064 or not 0 < n <= 262144:
                raise ValueError("Invalid packet")
            out.write(x)
            digest.update(x)
            steps += (op == 3)
            prompts += (op == 0)
            at += 1
            if rows == 0:
                continue
            size = rows * N * NTAP * 4
            def values(file):
                return np.frombuffer(file.read(size), dtype="<f4").reshape(rows, NTAP, N)
            u, v = values(a), values(b)
            if not np.isfinite(u).all() or not np.isfinite(v).all():
                raise ValueError("Invalid tap")
            same = (u.view("<u4") == v.view("<u4")).all(axis=2)
            if not same[:, [0, 1, 3, 4]].all():
                raise ValueError(f"Change outside layer 25 in packet {at}")
            changed += int((~same[:, 2]).sum())
            unchanged += int(same[:, 2].sum())
            if fraction == 1:
                result = v
            elif fraction == 0:
                result = u
            else:
                result = u.copy()
                result[:, 2] += np.float32(fraction) * (v[:, 2] - u[:, 2])
            raw = result.tobytes()
            out.write(raw)
            digest.update(raw)
    if min(prompts, steps, changed) == 0:
        raise ValueError("No complete layer comparison")
    return dict(packets=at, steps=steps, cases=prompts, changed=changed, unchanged=unchanged,
                first_fraction=fraction, sha256=digest.hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("last", type=Path)
    parser.add_argument("first", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fraction", type=float, required=True)
    opt = parser.parse_args()
    print(json.dumps(emit(opt.last, opt.first, opt.output, opt.fraction)))

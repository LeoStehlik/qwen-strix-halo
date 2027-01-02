#!/usr/bin/env python3
"""Exploratory vocabulary sizes used in the draft replay. The release builder is separate."""
import argparse
import hashlib
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "projection"))
import build

SUMS = {
    49152: "7617e9f631a5258b23c4c6cd39f09135b74a6694d00996ec50cff99d580d8ab1",
    65536: "dd63863421e1ce7da419d68690a36306c0073a936be3e0d808d5ddfc69b5df29",
    131072: "c63815393826cf2dcef698ab5a50b2aedd7c3fb59b51c8475dc26aac1dac3448",
}


def vocabulary(n, vocab):
    if n < len(vocab):
        specials = vocab[vocab >= 248044]
        ids = np.r_[vocab[vocab < 248044][:n - len(specials)], specials]
    else:
        gap = np.arange(248320)[~np.isin(np.arange(248320), vocab)]
        ids = np.sort(np.r_[vocab, gap[:n - len(vocab)]])
    if len(np.unique(ids)) != n:
        raise ValueError("Wrong number of unique tokens")
    return ids.astype("<i4")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("shard", "vocabulary", "library", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--full-only", action="store_true", help="just write the identity mapping")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True)
    identity = args.out / "f248320.voc"
    data = np.arange(248320, dtype="<i4").tobytes()
    if not identity.exists():
        with identity.open("xb") as f:
            f.write(data)
    if identity.read_bytes() != data:
        raise ValueError("Unexpected identity vocabulary")
    if args.full_only:
        return
    if os.environ.get("OPENBLAS_NUM_THREADS") != "4":
        parser.error("Use OPENBLAS_NUM_THREADS=4")
    if hashlib.sha256(args.vocabulary.read_bytes()).hexdigest() != build.VOCAB:
        parser.error("Unexpected draft vocabulary")
    base = np.fromfile(args.vocabulary, "<i4")
    head = build.weights(args.shard, None)
    moment = build.moment()
    for n, digest in SUMS.items():
        ids = vocabulary(n, base)
        w = head[ids]
        transform, basis = build.fit_projection(w, moment)
        projected = np.ascontiguousarray(w @ basis, dtype="f4")
        rows = projected[np.arange(n) * 4099 % n]
        table = build.q8(transform) + build.q4(rows, args.library)
        if hashlib.sha256(table).hexdigest() != digest:
            raise ValueError(f"{n} rows did not reproduce the local screen")
        with (args.out / f"f{n}.bin").open("xb") as f:
            f.write(table)
        with (args.out / f"f{n}.voc").open("xb") as f:
            ids.tofile(f)
        print(n, len(table), digest)


if __name__ == "__main__":
    main()

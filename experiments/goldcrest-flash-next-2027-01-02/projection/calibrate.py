#!/usr/bin/env python3
"""Regenerate the activation second moment from a local tapper trace."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import numpy as np


DTYPE = np.dtype([("meta", "<i4", 16), ("tokens", "<i4", (7, 16)), ("logits", "<f4", (7, 16)),
                  ("q81", [("ds", "<f2", 2), ("q", "i1", 32)], (7, 80))])
HERE = Path(__file__).resolve().parent


def capture(run):
    records = np.memmap(run / "rank.bin", mode="r", dtype=DTYPE)
    if DTYPE.itemsize != 21120 or len(records) * DTYPE.itemsize != (run / "rank.bin").stat().st_size:
        raise ValueError("Invalid trace")
    labels = json.loads((HERE.parent / "checks/prompts.json").read_text())["synth"]
    rows = list(map(json.loads, (run / "timing.jsonl").read_text().splitlines()))[:48]
    take, held = [], []
    last = 0
    for i, row in enumerate(rows):
        label = f"synth{i:02}"
        digest = hashlib.sha256(" ".join(map(str, labels[label])).encode("ascii")).hexdigest()
        if row["case"] != label or row["prompt_hash"] != digest or row["cap"] != 192:
            raise ValueError(f"Different calibration question at index {i}")
        start, end = row["rank_first"], row["rank_last"]
        if start < last or end <= start or start % DTYPE.itemsize or end % DTYPE.itemsize:
            raise ValueError("Invalid byte ranges")
        indices = held if i % 4 == 3 else take
        indices.extend(range(start // DTYPE.itemsize, end // DTYPE.itemsize))
        last = end
    if len(rows) != 48 or not take or not held:
        raise ValueError("Incomplete 36/12 split")
    print("Draft positions", 7 * len(take), "calibration,", 7 * len(held), "held out")
    chosen = records[take]
    if not ((chosen["meta"][:, 4] == 106299) & (chosen["meta"][:, 15] == 8)).all():
        raise ValueError("Wrong drafter geometry")
    q = chosen["q81"]
    x = (q["q"] * q["ds"][:, :, :, :1].astype("<f4")).reshape(-1, 2560)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite activation")
    return (x.T @ x / len(x))[np.tril_indices(2560)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if os.environ.get("OPENBLAS_NUM_THREADS") != "4":
        parser.error("Use OPENBLAS_NUM_THREADS=4")
    result = capture(args.run)
    with args.output.open("xb") as f:
        np.save(f, result, allow_pickle=False)
    raw = args.output.read_bytes()
    print("SHA-256", hashlib.sha256(raw).hexdigest())
    if raw != (HERE / "second_moment.npy").read_bytes():
        raise SystemExit("Local capture differs. Keep the published moment for the pinned worker.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Regenerate the two solid-colour vision fixtures from the December experiment."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess

from PIL import Image


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def validate(record):
    data = record.read_bytes()
    magic, n, x, y, d = struct.unpack_from("<4s4i", data)
    if magic != b"SVE1" or (n, x, y, d) != (16, 4, 4, 2560) or len(data) != 20 + n*d*4:
        raise ValueError(f"Unexpected image data {magic} {n} {x} {y} {d} {len(data)}")
    return n


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for k in ("reader", "mmproj", "shard", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(mode=0o700)
    command = [args.reader.resolve(), "--mmproj", args.mmproj.resolve(), "--model", args.shard.resolve(),
               "--max-tokens", "1024"]
    if args.gpu:
        command.append("--gpu")
    records = dict(gpu=args.gpu, reader=digest(args.reader), mmproj=digest(args.mmproj))
    for label in ("red", "blue"):
        Image.new("RGB", (112, 112), label).save(out / (label + ".png"))
    with (out / "reader.log").open("xb") as err:
        proc = subprocess.run(command, input=b"ENC red.png red.sve\nENC blue.png blue.sve\nQUIT\n",
                              cwd=out, stdout=subprocess.PIPE, stderr=err, timeout=180, check=True)
    result = proc.stdout.decode("utf-8").splitlines()
    if len([line for line in result if line.startswith("OK ")]) != 2:
        raise ValueError(result)
    for label in ("red", "blue"):
        path = out / (label + ".sve")
        validate(path)
        records[label] = digest(path)
    if records["red"] == records["blue"]:
        raise ValueError("Both pictures have the same encoded rows")
    (out / "pictures.json").write_text(json.dumps(records, indent=2) + "\n")
    print(json.dumps(records))


if __name__ == "__main__":
    main()

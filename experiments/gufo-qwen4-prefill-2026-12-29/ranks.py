"""Reproduce the release's deterministic expert ordering. No model files needed."""

import argparse
import hashlib
import json
import struct
from pathlib import Path


def data():
    entries = [(layer, expert) for expert in range(256) for layer in range(40)]
    positions = {(l, e): i for i, (l, e) in enumerate(entries)}
    header = struct.pack("<4s5I", b"STRP", 1, 40, 256, len(entries), len(entries))
    table = b"".join(struct.pack("<HH", *r) for r in entries)
    rev = b"".join(struct.pack("<I", positions[k]) for k in sorted(positions))
    return header + table + rev


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    a = cli.parse_args()
    raw = data()
    profile = json.loads(Path(__file__).with_name("files.json").read_text())["profile"]
    if hashlib.sha256(raw).hexdigest() != profile["sha256"]:
        raise ValueError("unexpected profile hash")
    with a.output.open("xb") as f:
        f.write(raw)

"""Retain the hash, maximum absolute score change and winning token of each 32K read."""

import array
import hashlib
import json
import sys
from pathlib import Path


def sha(x):
    return hashlib.sha256(x).hexdigest()


def decode(raw):
    v = array.array("f", raw)
    if sys.byteorder != "little":
        v.byteswap()
    assert len(v) == 248320
    return v


def measure(source, base):
    refs = list(
        map(
            json.loads,
            (source / "docs/bench-results/2026-12-30-goldcrest-qwen4/reads.jsonl")
            .read_text()
            .splitlines(),
        )
    )
    out = []
    refv = {}
    for p in sorted(base.glob("*-paper")):
        for i, t in enumerate(
            map(json.loads, (p / "data.jsonl").read_text().splitlines())
        ):
            value = (p / ("first." + str(i * 2))).read_bytes()
            d = decode(value)
            if t["inputs"] != 32768:
                continue
            digests = set(
                r["scores"]
                for r in refs
                if r["n"] == 32768 and r["worker"] == "2026.12.5"
            )
            assert len(digests) == 1
            ref = next(iter(digests))
            h = sha(value)
            out.append(
                dict(
                    run=p.name,
                    case=t["case"],
                    n=t["inputs"],
                    winner=d.index(max(d)),
                    count=len(d),
                    scores=h,
                    reference=ref,
                    match=h == ref,
                )
            )
            refv[h] = d
    if ref in refv:
        for a in out:
            d = refv[a["scores"]]
            v = refv[a["reference"]]
            a.update(
                max_abs=max(abs(x - y) for x, y in zip(d, v)),
                changed=sum(x != y for x, y in zip(d, v)),
                rms=(sum((x - y) ** 2 for x, y in zip(d, v)) / len(v)) ** 0.5,
            )
    return out


if __name__ == "__main__":
    print(
        json.dumps(
            measure(Path(sys.argv[1]), Path(sys.argv[2])), indent=2, sort_keys=True
        )
    )

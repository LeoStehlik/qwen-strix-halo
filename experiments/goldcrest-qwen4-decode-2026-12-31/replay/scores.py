"""Compare complete logit records including speculative rows, without exporting any text."""

import hashlib
import json
import struct
import sys
from pathlib import Path


def extract(p):
    rows = []
    windows = []
    h = hashlib.sha256()
    with (p / "scores.bin").open("rb") as f:
        while a := f.read(24):
            magic, t, vocab, num, pos = struct.unpack("<4iq", a)
            assert (
                magic == 0x53474F4C
                and vocab == 248320
                and 0 < t <= 128
                and num == len(windows)
            )
            h.update(a)
            windows.append([pos, t])
            for _ in range(t):
                b = f.read(4 * vocab)
                assert len(b) == 4 * vocab
                h.update(b)
                rows.append(hashlib.sha256(b).hexdigest())
    return dict(
        run=p.name,
        windows=windows,
        rows=rows,
        bytes_sha256=h.hexdigest(),
        n_output=len(rows) * 248320,
    )


def comparison(a, b):
    z = a["windows"]
    q = b["windows"]
    rows = a["rows"]
    other = b["rows"]
    diffs = [i for i, (l, r) in enumerate(zip(rows, other)) if l != r]
    return dict(
        a=a["run"],
        b=b["run"],
        matched=sum(l == r for l, r in zip(rows, other)),
        same_shape=z == q,
        first_diff=diffs[0] if diffs else None,
        identical=a["bytes_sha256"] == b["bytes_sha256"],
    )


def main(paths):
    data = [extract(p) for p in paths]
    results = []
    for a in data:
        if "use" in a["run"]:
            continue
        for b in data:
            if "use" in b["run"] and a["run"].split("-")[0] == b["run"].split("-")[0]:
                x = comparison(a, b)
                print(x, a["n_output"])
                results.append(x)
    Path("deliver/logits.json").write_text(
        json.dumps(dict(records=data, results=results), indent=2) + "\n"
    )


if __name__ == "__main__":
    main([Path(p) for p in sys.argv[1:]])

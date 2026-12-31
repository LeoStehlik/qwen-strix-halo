"""Stop at the first differing raw score vector in otherwise identical request schedules."""

import itertools
import json
from pathlib import Path

import numpy as np

from margins import raw
from scores import comparison, extract


def diff(a, b):
    windows = 0
    rows = 0
    for r, s in itertools.zip_longest(raw(a / "scores.bin"), raw(b / "scores.bin")):
        if r is None or s is None or r[:2] != s[:2] or r[2].shape != s[2].shape:
            return dict(shape_change=windows, rows=rows)
        windows += 1
        for x, y in zip(r[2], s[2]):
            z = x.view(np.uint32) != y.view(np.uint32)
            if z.any():
                delta = np.abs(x.astype("f8") - y)
                return dict(
                    first_change=rows,
                    record=r[1],
                    position=r[0],
                    width=len(r[2]),
                    different_words=int(z.sum()),
                    max_abs=float(delta.max()),
                    rms=float(np.mean(delta**2) ** 0.5),
                    gold=int(x.argmax()),
                    new=int(y.argmax()),
                )
            rows += 1
    return dict(identical_rows=rows, windows=windows)


def calc(dataset):
    names = sorted(Path("runs", dataset).glob("*-dump"))
    rec = {p: extract(p) for p in names}
    trials = []
    for p, r in rec.items():
        if "-use" in p.name:
            continue
        for q, z in rec.items():
            if "-use" not in q.name or p.name.split("-")[0] != q.name.split("-")[0]:
                continue
            pair = comparison(r, z)
            pair.update(diff(p, q))
            print(
                q.name,
                pair.get("identical_rows", 0),
                pair.get("first_change"),
                pair.get("different_words"),
                pair.get("shape_change"),
            )
            trials.append(pair)
    Path("deliver", dataset + "-logits.json").write_text(
        json.dumps(dict(records=list(rec.values()), results=trials), indent=2) + "\n"
    )


if __name__ == "__main__":
    import sys

    calc(sys.argv[1])

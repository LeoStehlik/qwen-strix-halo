"""Reconstruct paired first-window records from the raw worker trace."""

import json
from pathlib import Path

from window import make

rows = []
for bk in ("p", "q"):
    release = make(bk + "0")
    candidate = make(bk + "1")
    assert len(release) == len(candidate) == 48
    for x, y in zip(release, candidate):
        k = ("case", "width", "input_sha256")
        assert all(x[n] == y[n] for n in k)
        assert x["g"]["run"].split("-")[1] == bk + "0" and "-use" not in x["g"]["run"]
        assert (
            y["g"]["run"].split("-")[1] == bk + "1"
            and "-usedecode-settrial-" in y["g"]["run"]
        )
        rows.append(
            dict({n: x[n] for n in k}, block=bk, control=x["g"], candidate=y["g"])
        )
Path("deliver/repeat-widths.json").write_text(json.dumps(rows, indent=2) + "\n")

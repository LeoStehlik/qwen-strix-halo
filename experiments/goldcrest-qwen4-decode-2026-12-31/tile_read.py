"""Preserve failures as well as timings for each independently launched operator."""

import json
import statistics as S
import sys
from pathlib import Path


def parse(src):
    d = []
    digest = None
    for ln in src.read_text().splitlines():
        f = ln.split()
        if len(f) == 1 and (f[0].startswith("tile") or f[0] == "reference"):
            cost = {}
            d.append(dict(arm=f[0], cost=cost))
        elif f[0] == "sha256":
            digest = f[1]
        elif len(f) == 8 and f[0].isdigit():
            cost[f[0]] = list(map(float, f[1:]))
        else:
            d[-1].setdefault("failure", []).append(ln)
    for run in d:
        if len(run["cost"]) != 8:
            assert run["failure"][-1] == "REJECT"
        else:
            assert "failure" not in run
    for r in d[1:]:
        assert r["arm"].startswith("tile")
    assert len(d) == 24 and len(digest) == 64
    t = {}
    for r in d:
        if "failure" in r:
            continue
        by = t.setdefault(r["arm"], {})
        for w, u in r["cost"].items():
            by.setdefault(w, []).extend(u)
    return dict(
        sha256=digest,
        results=d,
        median_us={k: {w: S.median(u) for w, u in z.items()} for k, z in t.items()},
    )


if __name__ == "__main__":
    print(json.dumps(parse(Path(sys.argv[1])), indent=2))

"""Summarise HIP event times per matrix for the wave and issue-depth sweep."""

import collections
import json
import statistics
import sys
from pathlib import Path


def tables(p):
    results = collections.defaultdict(dict)
    for row in p.read_text().splitlines():
        f = row.split()
        t, k, n, depth, w, pack, r = map(int, f[:-1])
        assert depth in (6, 10, 48) and w in (0, 1, 2, 4, 8) and pack in (0, 1, 2, 4, 8)
        a = results[t, k, n].setdefault((w, pack), {})
        assert r not in a
        a[r] = float(f[-1])
    output = {}
    for t, k, n in results:
        res = results[t, k, n]
        assert all(set(v) == set(range(7)) for v in res.values())
        m = {p: statistics.median(v.values()) for p, v in res.items()}
        ref = m[0, 0]
        fast = min(m, key=m.get)
        output[f"{t}/{k}/{n}"] = {
            "ref": ref,
            "best": list(fast),
            "median_us": m[fast],
            "delta_us": ref - m[fast],
            "each": {f"{w}/{p}": y for (w, p), y in m.items()},
        }
    assert len(output) == 20
    return output


if __name__ == "__main__":
    p = Path(sys.argv[1])
    print(json.dumps(tables(p), indent=2, sort_keys=True))

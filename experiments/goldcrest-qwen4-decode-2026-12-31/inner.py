"""Recompute the small-batch operator screens from the HIP event records."""

import json
from collections import defaultdict
from pathlib import Path
from statistics import median

root = Path(__file__).absolute().parent


def summary(raw):
    stats = {}
    for key, by_option in raw.items():
        assert all(len(q) == 2 for q in by_option.values())
        ctrl = by_option[0]
        m = median(ctrl)
        scores = {}
        for option, t in sorted(by_option.items()):
            v = median(t)
            assert all(x > 0 for x in t)
            scores[str(option)] = {
                "us": round(v, 5),
                "laps_us": t,
                "delta_pct": round(100 * (v / m - 1), 3),
                "wins": sum(a < b for a, b in zip(t, ctrl)),
            }
        stats[key] = dict(
            options=scores, minimum=min(scores, key=lambda a: scores[a]["us"])
        )
    return stats


def rows(path):
    raw = defaultdict(lambda: defaultdict(list))
    strides = {}
    lines = path.read_text().splitlines()
    assert lines[-1] == "checked"
    for l in lines[:-1]:
        fields = l.split()
        if fields[0] == "stride":
            t, n, a, gap, words = map(int, fields[1:])
            assert gap == 16 and a == (n == 256) and words == t * 24 * (n + a)
            assert (t, n) not in strides
            strides[t, n] = words
            continue
        t, n, a, r, q = map(int, fields[:5])
        assert len(fields) == 12 and a == (n == 256)
        assert [0, 1, 2, 4, 4, 2, 1, 0][q - 1] == r
        raw[f"{t}-{n}"][r].append(median(map(float, fields[5:])))
    shapes = {(t, n) for t in range(1, 9) for n in (128, 256, 512)}
    assert set(strides) == shapes
    assert set(raw) == {f"{t}-{n}" for t, n in shapes}
    assert all(set(v) == {0, 1, 2, 4} for v in raw.values())
    return dict(
        by_shape=summary(raw), elements_per_complete_pass=sum(strides.values()) * 2
    )


def grouped(path):
    raw = defaultdict(lambda: defaultdict(list))
    arithmetic = set()
    lines = path.read_text().splitlines()
    assert lines[-1] == "checked"
    for l in lines[:-1]:
        if l.startswith(("reject ", "round ")):
            continue
        fields = l.split()
        t, k, n, lap, key, variant = map(int, fields[:6])
        arithmetic.add(variant)
        assert len(fields) == 11 and 8 <= n <= t * 8
        assert n == 8 * t if k == 0 else n == 8 if k == 2 else n > 0
        data = raw[f"{t}-{k}"][key]
        assert len(data) == lap
        data.append(median(map(float, fields[6:])))
    assert set(raw) == {
        f"{t}-{k}" for t in range(1, 9) for k in range(1 if t == 1 else 3)
    }
    assert all(set(v) == set(range(11)) for v in raw.values())
    return dict(by_shape=summary(raw), rounding=sorted(arithmetic))


def measure():
    return {
        f: (rows if f == "rows" else grouped)(root / (f + "-events.txt"))
        for f in ("rows", "gate", "down")
        if (root / (f + "-events.txt")).is_file()
    }


if __name__ == "__main__":
    print(json.dumps(measure(), indent=2, sort_keys=True))

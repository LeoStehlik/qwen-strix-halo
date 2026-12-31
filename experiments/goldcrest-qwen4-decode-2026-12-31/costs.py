"""Accounting at shared observed verification widths. There is no fitted cost model."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).absolute().parent))
import json
from collections import Counter, defaultdict

import timing

root = Path(__file__).resolve().parent


def group(rows):
    grouped = defaultdict(list)
    for r in rows:
        for w in r["steps"]:
            grouped[w["width"]].append(w["cost"])
    return grouped


def decompose(a, b):
    # A positive term is extra Goldcrest time. Use only observed means.
    left = group(a)
    right = group(b)
    shared = set(left) & set(right)

    def totals(rows, key):
        return {w: sum(z[key] for z in lst) / 1e6 for w, lst in rows.items()}

    by = {}
    for key in ("ns", *timing.buckets):
        x = totals(left, key)
        y = totals(right, key)
        change = sum(x.values()) - sum(y.values())
        mix = cost = 0
        for w in sorted(shared):
            n, m = len(left[w]), len(right[w])
            l, r = x[w] / n, y[w] / m
            mix += (n - m) * (l + r) / 2
            cost += (n + m) * (l - r) / 2
        rest = sum(x[w] for w in set(x) - shared) - sum(y[w] for w in set(y) - shared)
        assert abs(change - mix - cost - rest) < 1e-6
        by[key] = dict(
            change_ms=change, counts_ms=mix, within_width_ms=cost, unmatched_ms=rest
        )
    return dict(
        widths=sorted(shared),
        gold_counts={str(w): len(s) for w, s in left.items()},
        gufo_counts={str(w): len(s) for w, s in right.items()},
        ms=by,
    )


def split_pairs(a, b):
    # Count and price are symmetric with respect to the choice of baseline.
    v = decompose(a, b)
    for key in ("change_ms", "counts_ms", "within_width_ms", "unmatched_ms"):
        assert (
            abs(sum(v["ms"][lab][key] for lab in timing.buckets) - v["ms"]["ns"][key])
            < 1e-5
        )
    weighted = Counter()
    for c in sorted({r["case"] for r in a}):
        p = decompose(
            [r for r in a if r["case"] == c], [r for r in b if r["case"] == c]
        )
        weighted.update(p["ms"]["ns"])
    v["per_prompt_then_summed"] = dict(weighted)
    v["client_gap_ms"] = (
        sum(q["client_ns"] for q in a) - sum(q["client_ns"] for q in b)
    ) / 1e6
    for label, rows in [("gufo", b), ("gold", a)]:
        widths = [w["width"] for r in rows for w in r["steps"]]
        v[label + "_proposals"] = sum(i - 1 for i in widths)
        v[label + "_rows"] = sum(widths)
        v[label + "_timed_windows"] = len(widths)
    v["rows_extra"] = v["gold_rows"] - v["gufo_rows"]
    return v


def compute(path):
    cases = {}
    for p in sorted(path.glob("*-v-clr.json.gz")):
        cases[p.name.split("-")[0]] = timing.data(p)
    return {
        k: split_pairs(cases[k], cases[u])
        for k, u in [("df8", "u43df"), ("mtp", "u43mtp")]
        if k in cases and u in cases
    }


if __name__ == "__main__":
    print(json.dumps(compute(root / "activity"), sort_keys=True, indent=2))

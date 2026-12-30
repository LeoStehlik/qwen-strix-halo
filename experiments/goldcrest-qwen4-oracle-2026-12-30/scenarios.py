"""Paired sensitivity to error location. These are projections, separate from GPU trials."""

import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from policy import controlled

HERE = Path(__file__).resolve().parent


def masks(n, wrong, pattern, seed):
    """Same number of wrong positions. Clustered errors come in blocks of up to eight."""
    rng = random.Random(seed)
    if pattern == "scattered":
        return set(rng.sample(range(1, n + 1), wrong))
    assert pattern == "runs8"
    bad = set()
    while len(bad) < wrong:
        k = min(8, wrong - len(bad))
        start = rng.randint(1, n - k + 1)
        if bad.isdisjoint(range(start - 1, start + k + 1)):
            bad.update(range(start, start + k))
    return bad


def costs(rows):
    # Same mean time for a given width for every policy. Only the width sequence changes.
    return {
        5: rows["sweeps"]["cycle5"]["mean_ms"],
        7: rows["by_condition"]["ideal7"]["mean"],
        12: rows["sweeps"]["tall12"]["mean_ms"],
        16: rows["by_condition"]["ideal16"]["mean"],
    }


def generate(rows):
    policies = {
        "fixed5": [5],
        "fixed7": [7],
        "fixed12": [12],
        "fixed16": [16],
        "reset": [5, 7, 12, 16],
    }
    ms = costs(rows)
    n = 512
    samples = 128
    start = 65201
    out = []
    for wrong in (26, 51, 102):
        for pattern in ("scattered", "runs8"):
            digest = {label: Counter() for label in policies}
            for seed in range(start, start + samples):
                bad = masks(n, wrong, pattern, seed)
                assert len(bad) == wrong
                for label, levels in policies.items():
                    trace = controlled(n + 1, bad, levels)
                    assert sum(1 + a for w, a in trace) == n
                    digest[label].update(w for w, a in trace)
            for label, count in digest.items():
                base_ms = sum(ms[w] * c for w, c in count.items())
                spare = sum(count.values())
                out.append(
                    {
                        "wrong": wrong,
                        "positions": n,
                        "placement": pattern,
                        "policy": label,
                        "widths": {str(w): count[w] for w in ms},
                        "rounds": spare,
                        "tok_per_s": {
                            str(cost): round(
                                1000 * samples * n / (base_ms + cost * spare), 3
                            )
                            for cost in (0, 4, 8)
                        },
                    }
                )
    return {
        "model": "fixed mean verification time per width, zero to eight ms added per round",
        "seeds": [start, start + samples - 1],
        "traces_per_row": samples,
        "ms": {str(k): v for k, v in ms.items()},
        "results": out,
    }


if __name__ == "__main__":
    print(
        json.dumps(generate(json.loads((HERE / "summary.json").read_text())), indent=2)
    )

"""Pair a less accurate dynamic drafter with a better fixed one on the same error locations.

Projections only. The better candidate fixes nine of the weaker candidate's 51 errors.
The fixed competitor gets the best SINGLE width in hindsight for each family and cost.
No controller can inspect errors in the next round when deciding the next width.
"""

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from policy import controlled

HERE = Path(__file__).resolve().parent


def paired(seed, burst):
    rng = random.Random(seed)
    if burst:
        # Keep the three positions separated so there is no overlap or merger.
        sites = []
        while len(sites) < 3:
            at = rng.randint(1, 496)
            if all(abs(at - s) >= 18 for s in sites):
                sites.append(at)

        def mistakes(size):
            return {i for start in sites for i in range(start, start + size)}

        poorer, better = mistakes(17), mistakes(14)
    else:
        errors = rng.sample(range(1, 513), 51)
        poorer, better = set(errors), set(errors[:42])
    assert len(poorer) == 51 and len(better) == 42 and better < poorer
    return poorer, better


def project(rows):
    costs = {
        q["width"]: q["mean_ms"]
        for key, q in rows["sweeps"].items()
        if key.startswith("cycle") or q["width"] > 8
    }
    for t in (7, 8, 16):
        costs[t] = rows["by_condition"][f"ideal{t}"]["mean"]
    from guard import Controller, Escape, schedule
    from prediction import QuickExit

    adaptive = {"guard": Controller, "quick": QuickExit, "escape": Escape}
    start = 76741
    count = 128
    out = []
    ladders = {"reset5": [5, 7, 12, 16], "reset2": [2, 5, 7, 12, 16]}
    options = {str(i): [i] for i in range(2, 17)}
    for burst in (False, True):
        data = []
        for seed in range(start, start + count):
            less, more = paired(seed, burst)
            tests = {}
            for wrong, mask, policies in [
                (42, more, options),
                (51, less, options | ladders | adaptive),
            ]:
                for key, levels in policies.items():
                    steps = (
                        schedule(513, mask, levels())
                        if key in adaptive
                        else controlled(513, mask, levels)
                    )
                    assert sum(a + 1 for t, a in steps) == 512
                    tests[wrong, key] = (
                        sum(costs[w] for w, a in steps),
                        len(steps),
                        sum(w - 1 for w, a in steps),
                    )
            data.append(tests)
        for fixed, per in ((0, 0), (4, 0), (0, 1.5)):

            def money(v, fixed=fixed, per=per):
                verify, rounds, guesses = v
                return verify + fixed * rounds + per * guesses

            def time(k, key, data=data, money=money):
                return sum(money(m[k, key]) for m in data)

            best = min(options, key=lambda k: time(42, k))
            same = min(options, key=lambda k: time(51, k))
            candidates = {}
            for name in ladders | adaptive:
                pairs = sum(money(m[51, name]) < money(m[42, best]) for m in data)
                candidates[name] = {
                    "rate": round(512000 * count / time(51, name), 3),
                    "wins": pairs,
                }
            out.append(
                {
                    "placement": "bursts" if burst else "scattered",
                    "fixed_ms": fixed,
                    "per_guess_ms": per,
                    "best_42": {
                        "width": int(best),
                        "rate": round(512000 * count / time(42, best), 3),
                    },
                    "best_51": {
                        "width": int(same),
                        "rate": round(512000 * count / time(51, same), 3),
                    },
                    "adaptive_51": candidates,
                }
            )
    return {
        "seed": [start, start + count - 1],
        "trials": count,
        "masked_positions": 512,
        "ladder": ladders,
        "costs_ms": {str(w): t for w, t in costs.items() if w > 1},
        "results": out,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            project(
                json.loads(
                    (
                        Path(sys.argv[1])
                        if len(sys.argv) > 1
                        else HERE / "summary.json"
                    ).read_text()
                )
            ),
            indent=2,
        )
    )

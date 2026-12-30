"""What the last round bought, what it predicts, and what it costs to climb back.

Use held-out masks and fixed mean verification times. No model evaluation here.
"""

import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parent))
from guard import Controller, schedule
from headroom import paired
from policy import controlled
from scenarios import masks


class QuickExit(Controller):
    """Only accelerate the first clean seven immediately after leaving width two."""

    def accept(self, k):
        old = self.width
        shortcut = getattr(self, "leaving_two", False) and old == 7 and k == 6
        self.leaving_two = old == 2 and k == 1
        super().accept(k)
        if shortcut:
            self.width = 16
        return self.width


def make(kind, seed):
    rng = random.Random(seed)
    if kind == "iid":
        return {i for i in range(1, 513) if rng.random() < 0.1}
    if kind == "even":
        start = rng.randint(1, 10)
        return set(range(start, 513, 10))
    if kind == "jitter":
        return {j * 10 + rng.randint(-2, 2) for j in range(1, 52)}
    if kind == "spread":
        return paired(seed, False)[0]
    if kind == "burst":
        return paired(seed, True)[0]
    if kind == "runs8":
        return masks(512, 51, kind, seed)
    assert kind in ("runs3", "mixed")
    size, count = (3, 17) if kind == "runs3" else (8, 3)
    bad = set()
    while len(bad) < size * count:
        start = rng.randint(1, 513 - size)
        if bad.isdisjoint(range(start - 1, start + size + 1)):
            bad.update(range(start, start + size))
    if kind == "mixed":
        bad.update(rng.sample(sorted(set(range(1, 513)) - bad), 51 - len(bad)))
    assert len(bad) == 51
    return bad


def costs(rows):
    return {
        2: rows["sweeps"]["cycle2"]["mean_ms"],
        5: rows["sweeps"]["cycle5"]["mean_ms"],
        7: rows["by_condition"]["ideal7"]["mean"],
        12: rows["sweeps"]["tall12"]["mean_ms"],
        16: rows["by_condition"]["ideal16"]["mean"],
    }


def prefixes(bad, start, width):
    # Number committed at the next start position, including the target token.
    for i in range(width - 1):
        if start + i in bad:
            return i + 1
    return width


def sample_credit(bad, trace, groups):
    idx = 1
    for w, a in trace:
        idx += a + 1
        # Always leave room for the wider counterfactual, regardless of the actual next width.
        if idx + 15 > 512:
            continue
        if w == 16:
            key = (
                "empty"
                if not a
                else "short"
                if a <= 7
                else "late"
                if a < 15
                else "clean"
            )
        elif w == 7:
            key = "7-empty" if not a else "7-partial" if a < 6 else "7-clean"
        elif w == 2:
            key = "2-hit" if a else "2-miss"
        else:
            continue
        last = groups[key]
        last["n"] += 1
        last["row"] = w
        last["tokens"] += a + 1
        last["next_empty"] += int(idx in bad)
        for t in (2, 7, 16):
            last[t] += prefixes(bad, idx, t)
    assert idx == 513


def earnings(groups, cost):
    out = {}
    for k, g in sorted(groups.items()):
        n = g["n"]
        out[k] = {
            "events": n,
            "earned_tps": round(1000 * g["tokens"] / n / cost[g["row"]], 2),
            "next_empty_pct": round(100 * g["next_empty"] / n, 2),
            "same_next_position_tps": {
                str(t): round(1000 * g[t] / n / cost[t], 2) for t in (2, 7, 16)
            },
        }
    return out


def recovery(bad, trace, ms):
    """Exact clean positions after an error run until a 16-row round starts, including censoring."""
    starts = {}
    at = 1
    for w, a in trace:
        starts[at] = (w, a)
        at += 1 + a
    assert at == 513
    out = []
    for end in sorted(bad):
        if end + 1 in bad or end - 1 not in bad:
            continue
        first = end
        while first - 1 in bad:
            first -= 1
        # The final wrong position of a consecutive run cannot be an accepted draft.
        # It was either rejected or supplied by the target token in the current window.
        idx = end + 1
        assert idx == 513 or idx in starts
        cost = 0.0
        widths = []
        while idx <= 512 and starts[idx][0] != 16:
            w, a = starts[idx]
            if any(j in bad for j in range(idx, idx + 1 + a)):
                break
            widths.append(w)
            cost += ms[w]
            idx += a + 1
        if idx == 513:
            status = "end"
        elif starts[idx][0] != 16 or idx in bad:
            status = "interrupted"
        else:
            status = "wide"
        gap = 0
        while end + 1 + gap <= 512 and end + 1 + gap not in bad:
            gap += 1
        # The first word after the burst is offset end+1.
        out.append(
            {
                "first": first,
                "last": end,
                "clean_gap": gap,
                "after_width": starts.get(end + 1, (None,))[0],
                "status": status,
                "narrow_rounds": widths,
                "positions": idx - end - 1,
                "ms": round(cost, 3),
            }
        )
    return out


def recovered(rows):
    stop = Counter(d["status"] for d in rows)
    won = [d for d in rows if d["status"] == "wide"]
    clear = [d for d in rows if d["clean_gap"] >= 17]
    return {
        "observed": len(rows),
        "outcome": dict(stop),
        "starts_at_two": sum(r["after_width"] == 2 for r in rows),
        "clean_gap_ge17": len(clear),
        "wide_if_ge17": sum(r["status"] == "wide" for r in clear),
        "delay_in_positions": dict(
            sorted(Counter(str(d["positions"]) for d in won).items())
        ),
        "median_success_ms": round(median([d["ms"] for d in won]), 3) if won else None,
    }


def experiment(rows):
    ms = costs(rows)
    seed = 148201
    count = 128
    out = {}
    for kind in ("even", "jitter", "iid", "spread", "runs3", "runs8", "burst", "mixed"):
        agg = defaultdict(Counter)
        agg16 = defaultdict(Counter)
        times = defaultdict(list)
        delays = defaultdict(list)
        nbad = 0
        for i in range(seed, seed + count):
            bad = make(kind, i)
            nbad += len(bad)
            traces = {
                "seven": controlled(513, bad, [7]),
                "sixteen": controlled(513, bad, [16]),
                "reset5": controlled(513, bad),
                "reset2": controlled(513, bad, [2, 5, 7, 12, 16]),
                "guard": schedule(513, bad),
                "quick": schedule(513, bad, QuickExit()),
            }
            sample_credit(bad, traces["guard"], agg)
            sample_credit(bad, traces["sixteen"], agg16)
            for name, tr in traces.items():
                assert sum(a + 1 for w, a in tr) == 512
                times[name].append(sum(ms[w] for w, a in tr))
                if name in ("guard", "quick"):
                    delays[name].extend(recovery(bad, tr, ms))
        out[kind] = {
            "positions": 512 * count,
            "errors": nbad,
            "rates": {
                name: round(512000 * count / sum(t), 3) for name, t in times.items()
            },
            "quick_faster": sum(
                x < y - 1e-8 for x, y in zip(times["quick"], times["guard"])
            ),
            "quick_slower": sum(
                x > y + 1e-8 for x, y in zip(times["quick"], times["guard"])
            ),
            "recovery": {name: recovered(x) for name, x in delays.items()},
            "after_guard": earnings(agg, ms),
            "after_fixed16": earnings(agg16, ms),
        }
    return {
        "seed": [seed, seed + count - 1],
        "samples": count,
        "ms": {str(k): v for k, v in ms.items()},
        "results": out,
    }


if __name__ == "__main__":
    path = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path(__file__).with_name("summary.json")
    )
    print(json.dumps(experiment(json.loads(path.read_text())), indent=2))

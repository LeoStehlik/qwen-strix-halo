"""Recompute the evidence in the article. Run directly or use verify.py."""

import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stats import breakeven, counted, group, load, predicted, profiles, rate, table


def rounded(o):
    if isinstance(o, float):
        assert math.isfinite(o)
        return round(o, 4)
    if isinstance(o, list):
        return list(map(rounded, o))
    if isinstance(o, dict):
        return {str(k): rounded(v) for k, v in o.items()}
    return o


def group_record(rows):
    a = rate(rows)
    windows = [r for d in rows for r in counted(d)]
    a["including_first_tps"] = (
        1000 * sum(r["tokens"] for r in rows) / sum(r["decode_ms"] for r in rows)
    )
    a["median_ms"] = statistics.median(t[3] for t in windows)
    a["peak_ms"] = max(t[3] for t in windows)
    a["actual_runs"] = len(rows)
    a["without_offer"] = sum(t == 1 for t, ok, source, ms, n in windows)
    a["empty_prefix"] = sum(t > 1 and ok == 0 for t, ok, source, ms, n in windows)
    a["accepted"] = sum(d["controller"]["accepted"] for d in rows)
    a["offered"] = sum(d["controller"]["offered"] for d in rows)
    a["used_accepted"] = a["tokens"] - a["rounds"]
    a["suffix_rounds"] = sum(s for w, k, s, ms, y in windows)
    a["draft_ms_per_round"] = (
        sum((d["draft_ms"] or 0) * d["draft_rounds"] for d in rows) / a["rounds"]
    )
    if rows[0]["follow"]:
        a["positions"] = sum(r["tokens"] for r in rows)
        a["argmax_disagreements"] = sum(r["off_path"] for r in rows)
        a["mutations"] = sum(len(r.get("mutations", [])) for r in rows)
    else:
        a["match_count"] = sum(r["first_difference"] is None for r in rows)
    if rows[0]["mode"] == "replay" and rows[0]["follow"]:
        a["with_4ms"] = 1000 * a["tokens"] / (a["ms"] + a["rounds"] * 4)
        a["with_8ms"] = 1000 * a["tokens"] / (a["ms"] + a["rounds"] * 8)
    return a


def split_rounds(row):
    """Time complete windows only when they fall wholly on one side of end-of-reasoning."""
    bound = row["first_end_thought"]
    first = 1
    splits = {}
    for width, ok, src, ms, n in counted(row):
        if bound is None or first + n <= bound:
            label = "before"
        elif first > bound:
            label = "after"
        else:
            label = "boundary"
        f = splits.setdefault(label, {"tokens": 0, "ms": 0, "rounds": 0})
        f["tokens"] += n
        f["ms"] += ms
        f["rounds"] += 1
        first += n
    for part in splits.values():
        part["tps"] = part["tokens"] * 1000 / part["ms"]
    assert first == row["tokens"]
    return splits


def unforced(row):
    """Only score full windows up to the first divergence from the proposal file."""
    lcp = row["proposal_lcp"]
    used = n = 0
    ms = 0
    for w, a, s, duration, actual in counted(row):
        if used + actual >= lcp or actual != w:
            break
        assert a == w - 1
        used += actual
        ms += duration
        n += 1
    return {
        "tokens": used,
        "rounds": n,
        "ms": ms,
        "tps": used * 1000 / ms if used else None,
    }


def plans(records):
    scenarios = {}
    for k, g in records.items():
        if not (
            k.startswith(
                (
                    "ideal",
                    "w5err",
                    "w7err",
                    "w16err",
                    "plus",
                    "ultra",
                    "full16",
                    "miss10",
                    "adaptive",
                    "pair",
                )
            )
            and g["actual_runs"] == 4
        ):
            continue
        targets = {}
        for goal in [100, 120, 150, 180, 200, 250, 300, 400]:
            budget = g["advance"] * 1000 / goal
            targets[goal] = {
                "budget_ms": budget,
                "draft_room_ms": budget - g["mean"],
                "needed_time_reduction_pct": max(0, 100 * (1 - budget / g["mean"])),
            }
        scenarios[k] = targets
    return scenarios


def placement(records):
    """Fixed-cost thought experiment with the same 51 wrong positions in every 512."""
    vals = {}
    for t in (5, 7, 8, 16, 32, 64):
        if t == 5:
            key = "w5err20"
        elif t <= 16:
            key = f"ideal{t}"
        else:
            key = f"plus{t}"
        if key not in records:
            continue
        row = records[key]
        ms = row["mean"]
        probs = {}
        for name, bad in (
            ("spaced", set(range(10, 511, 10))),
            ("clustered", {k for j in (118, 248, 405) for k in range(j, j + 17)}),
        ):
            assert len(bad) == 51
            f = 1
            rounds = 0
            while f <= 512:
                count = 1
                while count < t and f + count - 1 not in bad and f + count <= 512:
                    count += 1
                f += count
                rounds += 1
            probs[name] = {"rounds": rounds, "tps": 512000 / (ms * rounds)}
        vals[t] = {"time_source": key, "mean_ms": ms, "placements": probs}
    return vals


def summary(d):
    records = {}
    for tag in dict.fromkeys(k.split("-", 1)[1] for k in d):
        g = group(d, tag)
        if g:
            records[tag] = group_record(g)
    per = {name: group_record([v]) for name, v in d.items()}
    baseline = records["mtp"]["tps"]
    # Preserve the original sweep separately. On widths 7 and 8 the extension has lookup allocation.
    windows = {}
    for series in ("cycle", "tall"):
        for t, (count, ms, tps) in table(group(d, series)).items():
            record = {"samples": count, "width": t, "mean_ms": ms, "ideal_tps": tps}
            record["break_even_no_cost"] = breakeven(t, ms, baseline)
            record["break_even_plus4"] = breakeven(t, ms, baseline, 4)
            record["efficiency"] = {
                str(p): {str(tax): predicted(t, ms, p / 100, tax) for tax in (0, 4, 8)}
                for p in (50, 60, 70, 75, 80, 85, 90, 95, 98, 100)
            }
            windows[series + str(t)] = record
    stages = {}
    for key in ("profile", "profilealt", "split", "beyond"):
        for row in group(d, key):
            res = profiles(row)
            stages[row["name"]] = {}
            for t, vals in res.items():
                total = vals["total"]
                expert = vals["VRAM hits"]
                shared = sum(
                    vals.get(k, 0)
                    for k in (
                        "hc0 norm",
                        "hc0 down",
                        "hc0 up",
                        "hc1 norm",
                        "hc1 down",
                        "hc1 up",
                        "hc-read0",
                    )
                )
                stages[row["name"]][t] = {
                    "total": total,
                    "expert": expert,
                    "expert_pct": 100 * expert / total,
                    "other": total - expert,
                    "output_head": vals["head"],
                    "hyperconnections": shared,
                    "output_projections": vals.get("out-proj", 0),
                    "distinct": vals.get("distinct"),
                    "fraction_repeated": 1 - vals["distinct"] / (8 * t)
                    if "distinct" in vals
                    else None,
                    "routed": t * 8,
                    "increment": vals.get("new", [None])[-1],
                }
    for tag, row in records.items():
        row["draft_budget_to_beat_unforced_mtp_ms"] = (
            row["advance"] * 1000 / baseline - row["mean"]
        )
    phases = {
        k: split_rounds(r) for k, r in d.items() if r["first_end_thought"] is not None
    }
    free = {k: unforced(r) for k, r in d.items() if r["proposal_lcp"] is not None}
    return rounded(
        {
            "by_condition": records,
            "runs": per,
            "sweeps": windows,
            "profile": stages,
            "phase_rates": phases,
            "unforced_prefix": free,
            "targets": plans(records),
            "placement_scenarios": placement(records),
        }
    )


if __name__ == "__main__":
    print(
        json.dumps(
            summary(load(sys.argv[1])), indent=2, sort_keys=True, allow_nan=False
        )
    )

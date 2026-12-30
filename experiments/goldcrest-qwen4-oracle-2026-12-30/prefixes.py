"""Count accepted draft tokens per round. Width includes one extra target position."""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stats import counted, load, rate

HERE = Path(__file__).resolve().parent

labels = {
    "reason": "Reasoning",
    "prose": "Prose",
    "python": "Python",
    "calls": "Tool calls",
}
controls = [
    "mtp",
    "rampfree",
    "matched",
    "fixed3",
    "fixed7",
    "ramp",
    "gated7",
    "gatedfree",
    "lookup16",
    "lookupfree16",
    "ideal16",
    "w7err10",
    "w16err10",
    "adaptive10",
]


def conditional(values):
    return {
        "numerator": sum(values),
        "denominator": len(values),
        "rate": round(sum(values) / len(values), 5) if values else None,
    }


def report(rows, select=None):
    """Use only fully observable proposals, and never link two independent requests."""
    population = []
    following = {False: [], True: []}
    recovery = []
    dropped = 0
    none = 0
    chain = 0
    longest = 0
    runs = []
    for row in rows:
        last = None
        previous_zero = False
        left = row["tokens"] - 1
        for t, ok, lookup, ms, n in counted(row):
            room = left
            left -= n
            if (select is not None and lookup != select) or room < t or t == 1:
                if select is None or select == lookup:
                    if t == 1:
                        none += 1
                    else:
                        dropped += 1
                last = None
                if chain:
                    runs.append(chain)
                chain = 0
                continue
            assert ok == n - 1 and ok < t
            population.append((t - 1, ok, ms))
            if last is not None:
                following[last].append(ok == 0)
                if previous_zero:
                    recovery.append(ok == 0)
            previous_zero = ok == 0
            last = ok == t - 1
            if ok == 0:
                chain += 1
                longest = max(longest, chain)
            else:
                if chain:
                    runs.append(chain)
                chain = 0
        if chain:
            runs.append(chain)
        chain = 0
    if not population:
        return None
    h = Counter(a for k, a, ms in population)
    kmax = max(k for k, a, ms in population)
    cut = sum(ms for k, a, ms in population if a <= 1)
    whole = sum(ms for k, a, ms in population)
    return {
        "observed": len(population),
        "without_offer": none,
        "censored": dropped,
        "histogram": [h[i] for i in range(kmax + 1)],
        "offer_histogram": {
            str(i): sum(k == i for k, a, _ in population) for i in range(1, kmax + 1)
        },
        "mean_prefix": round(sum(h[i] * i for i in h) / len(population), 4),
        "zero": conditional([a == 0 for k, a, _ in population]),
        "full": conditional([a == k for k, a, _ in population]),
        "zero_after_full": conditional(following[True]),
        "zero_after_reject": conditional(following[False]),
        "zero_after_zero": conditional(recovery),
        "longest_zero_run": longest,
        "zero_streaks": {str(x): runs.count(x) for x in sorted(set(runs))},
        "observed_round_ms": round(whole, 5),
        "time_at_most_one_ms": round(cut, 5),
        "time_share_at_most_one": round(cut / whole, 5),
        "time_at_zero_ms": round(sum(ms for k, a, ms in population if a == 0), 5),
        "by_width": {
            str(k + 1): [
                sum(offer == k and matched == i for offer, matched, ms in population)
                for i in range(k + 1)
            ]
            for k in sorted({k for k, a, ms in population})
        },
        "conditional_match": [
            conditional([a >= i for k, a, _ in population if k >= i and a >= i - 1])
            for i in range(1, kmax + 1)
        ],
    }


def escape_opportunities(record):
    """Where would the trigger be visible on a constant-width MTP path?

    Count sliding groups of four in a real six-guess trace. The following
    round must have room for a full 16. Nothing is extrapolated past the
    six guesses that the head actually supplied.
    """
    assert record["fixed_mtp"] and record["widths"] == [7]
    left = record["tokens"] - 1
    seq = list(counted(record))
    groups = {"clean_partial_twice": [], "two_clean": [], "other": []}
    events = []
    for i, (w, k, source, ms, n) in enumerate(seq):
        assert w == 7 and source == 0
        left -= n
        if i < 3 or left < 16:
            continue
        a, b, c, d = [x[1] for x in seq[i - 3 : i + 1]]
        suffix = seq[i + 1][1]
        assert 0 <= suffix <= 6
        event = "other"
        if a == c == 6 and 0 < b < 6 and 0 < d < 6:
            event = "clean_partial_twice"
            events.append(
                {
                    "after_round": i + 1,
                    "matched": [a, b, c, d],
                    "next_match": suffix,
                    "committed_before_next": record["tokens"] - 1 - left,
                    "remaining": left,
                }
            )
        elif c == d == 6:
            event = "two_clean"
        groups[event].append(suffix)
    return {
        "eligible": sum(map(len, groups.values())),
        "events": events,
        "next_observed_histogram": {
            name: [matches.count(k) for k in range(7)]
            for name, matches in groups.items()
        },
    }


def build(data):
    groups = {}
    allrows = {}
    for tag in controls:
        series = []
        for c, label in labels.items():
            name = c + "-" + tag
            if name not in data:
                continue
            r = data[name]
            series.append(r)
            allrows[name] = {
                "content": label,
                "candidate": tag,
                "all_sources": report([r]),
            }
            if r["mode"] == "mtp" and not r["fixed_mtp"]:
                for flag, key in [(0, "mtp"), (1, "lookup")]:
                    allrows[name][key] = report([r], flag)
        if series:
            groups[tag] = {
                "categories": len(series),
                "all_sources": report(series),
                "tps": round(rate(series)["tps"], 5),
                "tokens": rate(series)["tokens"],
                "rounds": rate(series)["rounds"],
            }
    original = {}
    for tag in (
        "mtp",
        "matched",
        "ideal7",
        "ideal16",
        "w7err5",
        "w16err5",
        "w7err10",
        "w16err10",
        "w7err20",
        "w16err20",
        "adaptive5",
        "adaptive10",
        "adaptive20",
    ):
        trials = [
            data[c + "-" + tag]
            for c in ("code", "tools", "reason", "chat")
            if c + "-" + tag in data
        ]
        if trials:
            original[tag] = {"all_sources": report(trials)}
            if tag in ("mtp", "matched"):
                original[tag].update(mtp=report(trials, 0), lookup=report(trials, 1))
    stress = {}
    for name in (
        "code-spaced7",
        "code-spaced16",
        "code-adaptivespaced",
        "code-clustered7",
        "code-clustered16",
        "code-adaptiveclustered",
        "code-fifth",
        "code-spaced10",
        "code-clustered10",
        "code-guardspaced",
        "code-guardclustered",
        "code-quickclustered",
    ):
        if name in data:
            stress[name] = report([data[name]])
    paired_runs = {
        name: report([r])
        for name, r in data.items()
        if name.split("-", 1)[1].startswith("pair")
    }
    details = {}
    for tag in (
        "fixed3",
        "fixed7",
        "ramp",
        "rampfree",
        "matched",
        "mtp",
        "gated7",
        "gatedfree",
        "lookup16",
        "lookupfree16",
    ):
        trial = [data[c + "-" + tag] for c in labels if c + "-" + tag in data]
        if trial:
            details[tag] = {"mtp": report(trial, 0), "lookup": report(trial, 1)}
    return {
        "types": labels,
        "escape_on_fixed_seven": {
            c: escape_opportunities(data[c + "-fixed7"])
            for c in labels
            if c + "-fixed7" in data
        },
        "runs": allrows,
        "pooled": groups,
        "original": original,
        "stress": stress,
        "paired": paired_runs,
        "by_source": details,
    }


def export_csv(stats, out):
    write = csv.writer(out, lineterminator="\n").writerow
    write(
        [
            "content",
            "arm",
            "source",
            "rounds",
            "no_offer",
            "excluded_tail",
            "all_accepted",
            "max_zero_streak",
            "prefix_mean",
        ]
        + ["accept_" + str(i) for i in range(16)]
    )
    for row in stats["runs"].values():
        for key in ("all_sources", "mtp", "lookup"):
            h = row.get(key)
            if not h:
                continue
            ns = h["histogram"]
            write(
                [
                    row["content"],
                    row["candidate"],
                    key,
                    h["observed"],
                    h["without_offer"],
                    h["censored"],
                    h["full"]["numerator"],
                    h["longest_zero_run"],
                    h["mean_prefix"],
                ]
                + ns
                + [""] * (16 - len(ns))
            )


if __name__ == "__main__":
    result = build(load(sys.argv[1] if len(sys.argv) > 1 else HERE / "rounds.jsonl"))
    if len(sys.argv) > 2 and sys.argv[2] == "--csv":
        export_csv(result, sys.stdout)
    else:
        print(json.dumps(result, indent=2))

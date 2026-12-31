"""Recompute the aggregate, accounting and cross-worker comparisons from the recorded streams."""

from __future__ import annotations

import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

root = Path(__file__).resolve().parent
six = tuple(t + "_" + c for c in ("4k", "32k", "128k") for t in ("prose", "code"))
probes = ("chat", "reason", "code", "tools")
modes = ("ar", "mtp", "df")


def load(name):
    return json.loads((root / name).read_text())


def lines(name):
    return [json.loads(l) for l in (root / name).read_text().splitlines() if l.strip()]


def scaled(a):
    if isinstance(a, dict):
        return {k: scaled(v) for k, v in a.items()}
    if isinstance(a, list):
        return [scaled(v) for v in a]
    if isinstance(a, float):
        return round(a, 6)
    return a


def groups(rows, key="case"):
    out = defaultdict(list)
    for r in rows:
        out[r[key]].append(r)
    return out


def seconds(rows):
    return sum(r["decode_s"] for r in rows)


def rate(r):
    return (r["output"] - 1) / r["decode_s"]


def pooled(rows):
    return sum(r["output"] - 1 for r in rows) / seconds(rows)


def intervals(r):
    a = r["arrival_us"]
    return [y - x for x, y in zip(a, a[1:])]


def count_waits(r, cut=5000):
    return sum(v > cut for v in intervals(r))


def summarize(rows, detail=False):
    by = groups(rows)
    ordered = [v for v in six + probes if v in by]
    agg = [median(map(rate, by[n])) for n in ordered]
    d = dict(
        requests=len(rows),
        median_tps=median(agg),
        pooled_tps=pooled(rows),
        decode_s=seconds(rows),
        min_tps=min(map(rate, rows)),
        max_tps=max(map(rate, rows)),
        accepted=sum(r["accepted"] for r in rows),
        proposed=sum(r["proposed"] for r in rows),
        prefill_tps=sum(r["n"] for r in rows)
        / (sum(r["prefill_ms"] for r in rows) / 1000),
        total_output=sum(r["output"] for r in rows),
    )
    if "arrival_us" in rows[0]:
        waits = sum(count_waits(r) for r in rows)
        d.update(
            wait_count=waits,
            ms_per_wait=seconds(rows) * 1000 / waits,
            tokens_per_wait=sum(r["output"] - 1 for r in rows) / waits,
            max_gap_ms=max(r["max_gap_ms"] for r in rows),
            over100ms=sum(x > 100000 for r in rows for x in intervals(r)),
            reported_ms=sum(r["reported_ms"] for r in rows),
        )
        d["wait_cutoff_ms"] = {
            str(v): sum(count_waits(r, 1000 * v) for r in rows) for v in (2, 5, 10)
        }
        # There is one first prediction per prompt. The two workers attach it
        # to opposite sides of verification. Do not equate streams to cycles.
        d["target_windows"] = (
            d["total_output"]
            - d["accepted"]
            - int(rows[0]["engine"] == "goldcrest") * len(rows)
        )
        d["target_rows"] = d["target_windows"] + d["proposed"]
        if "rounds" in rows[0]:
            d.update(
                rounds=sum(r["rounds"] for r in rows),
                widths=dict(
                    sorted(Counter(a for r in rows for a in r["widths"]).items())
                ),
                accepted_prefix=dict(
                    sorted(Counter(a for r in rows for a in r["kept"]).items())
                ),
            )
            if all("draft_ms" in r for r in rows):
                draft = sum(r["draft_ms"] for r in rows) / 1000
                d.update(
                    drafter_s=draft,
                    free_draft_accounting_tps=(d["total_output"] - len(rows))
                    / (d["decode_s"] - draft),
                )
    if detail:
        d["cases"] = {
            name: dict(
                median_tps=rate0,
                samples=[rate(r) for r in by[name]],
                accepted=[r["accepted"] for r in by[name]],
                proposed=[r["proposed"] for r in by[name]],
                first_s=[r["first_s"] for r in by[name]],
                texts=len(set(r["text_sha256"] for r in by[name])),
            )
            for name, rate0 in zip(ordered, agg)
        }
        if "arrival_us" in rows[0]:
            for k in ordered:
                d["cases"][k]["wait_count"] = [count_waits(r) for r in by[k]]
                d["cases"][k]["wall_s"] = [r["decode_s"] for r in by[k]]
        if "code_4k" in by:
            d["subsets"] = {
                s: summarize([r for r in rows if r["case"].startswith(s)])
                for s in ("code", "prose")
            }
            d["by_repeat"] = {
                k: dict(median_tps=median(map(rate, v)), pooled_tps=pooled(v))
                for k, v in groups(rows, "run").items()
            }
    return d


def parity(a, b):
    z, w = groups(a), groups(b)
    ns = [k for k in six + probes if k in z and k in w]

    def keys(lst, field):
        return {r[field] for r in lst}

    def collect(field):
        return [k for k in ns if len(keys(z[k], field) | keys(w[k], field)) == 1]

    d = {"cases": len(ns), "all_text_identical": collect("text_sha256")}
    if all("ids_sha256" in x for row in (a, b) for x in row):
        d["all_token_ids_identical"] = collect("ids_sha256")
    return d


def breakdown(g, u):
    # Symmetric factorization. Positive values are extra time on Goldcrest.
    a = summarize(g)
    b = summarize(u)
    total = a["decode_s"] - b["decode_s"]
    countpart = (
        (a["wait_count"] - b["wait_count"])
        * (a["ms_per_wait"] + b["ms_per_wait"])
        / 2000
    )
    timepart = (
        (a["wait_count"] + b["wait_count"])
        * (a["ms_per_wait"] - b["ms_per_wait"])
        / 2000
    )
    assert abs(total - countpart - timepart) < 1e-8
    return dict(extra_s=total, from_wait_count_s=countpart, from_ms_per_wait_s=timepart)


def timeline(name):
    d = json.loads(gzip.decompress((root / name).read_bytes()))
    a = []
    busy_by_family = Counter()
    for step in d["steps"]:
        T = step["duration_ns"]
        occ, total, end, qs = 0, 0, 0, set()
        for lo, hi, i, q in step["kernels"]:
            assert 0 <= lo <= hi <= T
            qs.add(q)
            occ += max(hi - max(lo, end), 0)
            end = max(end, hi)
            total += hi - lo
            busy_by_family[d["families"][i]] += hi - lo
        a.append(
            [
                len(step["kernels"]),
                len(qs),
                T / 1e6,
                total / 1e6,
                occ / 1e6,
                (total - occ) / 1e6,
                (T - occ) / 1e6,
            ]
        )
    assert len(a) == 15
    v = dict(
        zip(
            (
                "dispatches",
                "queues",
                "elapsed_ms",
                "sum_ms",
                "occupied_ms",
                "overlap_ms",
                "uncovered_ms",
            ),
            map(mean, zip(*a)),
        )
    )
    v["mean_ms_by_family"] = {
        k: x / len(a) / 1e6 for k, x in busy_by_family.most_common()
    }
    return v


def aggregation(rows):
    y = {}
    for key, rs in rows.items():
        if not rs:
            continue
        y[key] = summarize(rs, True)
    return y


def compute():
    local = lines("local.jsonl")
    pub = lines("published.jsonl")
    plans = load("series.json")
    by = groups(local, "run")
    tests = {k: [r for n in rs for r in by.get(n, [])] for k, rs in plans.items()}
    for mode in modes:
        tests["published-" + mode] = [r for r in pub if r["mode"] == mode]
    summary = aggregation(tests)
    splits = {}
    for k, rs in tests.items():
        if not (
            rs
            and "arrival_us" in rs[0]
            and rs[0]["engine"] == "goldcrest"
            and "code_4k" in groups(rs)
        ):
            continue
        u = tests["gufo-" + rs[0]["mode"]]
        if len(rs) != len(u) or any(n not in groups(rs) for n in six):
            continue
        splits[k] = {
            s or "all": breakdown(
                [r for r in rs if r["case"].startswith(s)],
                [r for r in u if r["case"].startswith(s)],
            )
            for s in ("", "code", "prose")
        }
    outputs = {}
    for name, v in tests.items():
        if not v:
            continue
        for other, x in tests.items():
            if name < other and x and groups(x).keys() == groups(v).keys():
                outputs[name + " vs " + other] = parity(v, x)
    streams = {
        label: timeline("timeline-" + label + "-t-clr.json.gz")
        for label in ("ar", "u43ar")
    }
    temps = defaultdict(list)
    for l in gzip.decompress((root / "sensors.jsonl.gz").read_bytes()).splitlines():
        r = json.loads(l)
        temps[r["batch"]].append(r)
    mem = {
        batch: dict(
            samples=len(v),
            min_available_GiB=min(x["available_gib"] for x in v),
            peak_GTT_GiB=max(x["gtt_gib"] for x in v),
            peak_edge_C=max(x["edge_c"] for x in v),
            peak_swap_GiB=max(x["swap_gib"] for x in v),
            initial_swap_GiB=v[0]["swap_gib"],
            last_swap_GiB=v[-1]["swap_gib"],
        )
        for batch, v in temps.items()
    }
    return scaled(
        dict(
            results=summary,
            gap_seconds=splits,
            equality=outputs,
            undrafted_device=streams,
            telemetry=mem,
        )
    )


if __name__ == "__main__":
    print(json.dumps(compute(), ensure_ascii=False, indent=2, sort_keys=True))

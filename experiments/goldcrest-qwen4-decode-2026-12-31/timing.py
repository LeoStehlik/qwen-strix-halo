"""Rebuild a non-overlapping wall-time partition from HIP dispatches and host calls."""

import gzip
import json
import sys
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).absolute().parent
gpu = ("body", "draft", "head", "move")
buckets = ("body", "draft", "head", "move", "overlap", "sync_only", "other")


def split(w, names):
    n = w["ns"]
    edges = []
    dispatch = Counter()
    for a, b, g, name in w["events"]:
        assert 0 <= a < b <= n and g in (*gpu, "sync", "vocab")
        edges.append((a, g, 1))
        edges.append((b, g, -1))
        if g != "sync":
            dispatch[g + "/" + names[name]] += b - a
    sub = Counter()
    active = Counter()
    prev = 0
    edges.extend([(n, "sync", 0)])
    for t, events in groupby(sorted(edges), key=lambda x: x[0]):
        delta = t - prev
        busy = [k for k in gpu if active[k]]
        if active["vocab"]:
            sub["draft_vocab_covered"] += delta
            if not active["draft"]:
                busy.append("draft")
            if len(busy) == 1:
                sub["draft_vocab_solo"] += delta
        if active["sync"]:
            sub["sync_total"] += delta
            if busy:
                sub["sync_busy"] += delta
        if len(busy) > 1:
            bucket = "overlap"
        elif len(busy) == 1:
            bucket = busy[0]
        elif active["sync"]:
            bucket = "sync_only"
        else:
            bucket = "other"
        if "head" in busy or "body" in busy:
            sub["target_active"] += delta
        sub[bucket] += delta
        for k in busy:
            sub[k + "_covered"] += delta
        for _, label, d in events:
            active[label] += d
        prev = t
    assert not any(active.values())
    assert sum(sub[k] for k in buckets) == n
    assert sub["sync_total"] == sub["sync_busy"] + sub["sync_only"]
    sub["ns"] = n
    sub["compute_union"] = n - sub["sync_only"] - sub["other"]
    return sub, dispatch


def data(path):
    p = json.loads(gzip.decompress(path.read_bytes()))
    result = []
    for r in p["cases"]:
        sets = []
        for w in r["windows"]:
            b, d = split(w, p["symbols"])
            sets.append(dict(width=w["width"], cost=b, dispatch=d))
        result.append(
            dict(run=p["run"], case=r["case"], client_ns=r["client_ns"], steps=sets)
        )
    return result


def summarize(items):
    n = len(items)
    v = Counter()
    groups = defaultdict(list)
    dispatch = Counter()
    for z in items:
        v.update(z["cost"])
        groups[z["width"]].append(z["cost"])
        dispatch.update(z["dispatch"])

    def fields(lst, stat):
        return {
            key: round(stat(s[key] for s in lst) / 1e6, 6)
            for key in (
                "ns",
                *buckets,
                "sync_total",
                "sync_busy",
                "body_covered",
                "draft_covered",
                "head_covered",
                "draft_vocab_covered",
                "draft_vocab_solo",
            )
        }

    return dict(
        windows=n,
        rows=sum(r["width"] for r in items),
        total_ms={k: round(q / 1e6, 6) for k, q in sorted(v.items())},
        mean_ms=fields([r["cost"] for r in items], mean),
        by_width={
            str(k): dict(
                count=len(sets),
                median_ms=fields(sets, median),
                mean_ms=fields(sets, mean),
            )
            for k, sets in sorted(groups.items())
        },
        dispatch_sum_ms={k: round(q / 1e6, 6) for k, q in dispatch.most_common()},
    )


def aggregates(path):
    items = data(path)
    R = {}
    for row in items:
        d = summarize(row["steps"])
        d["client_ms"] = row["client_ns"] / 1e6
        R[row["case"]] = d
    R["all"] = summarize([w for r in items for w in r["steps"]])
    R["all"]["client_ms"] = sum(z["client_ns"] for z in items) / 1e6
    return R


def compute(path):
    return {p.name.split(".")[0]: aggregates(p) for p in sorted(path.glob("*.json.gz"))}


if __name__ == "__main__":
    print(
        json.dumps(
            compute(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "activity"),
            sort_keys=True,
            indent=2,
        )
    )

"""Compute pooled decode rates and counterfactual costs from public traces."""

import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

cases = ["code", "tools", "reason", "chat"]


def load(file):
    records = list(map(json.loads, Path(file).read_text().splitlines()))
    result = {r["name"]: r for r in records}
    if len(result) != len(records):
        raise ValueError("Duplicate run name")
    return result


def counted(d):
    left = d["tokens"] - 1
    for width, ok, lookup, ms in d["rounds"]:
        assert 0 <= ok < width and left > 0 and ms > 0
        # The trace logs accepted candidates even if a terminal cap clips the window.
        actual = min(left, 1 + ok)
        left -= actual
        yield width, ok, lookup, ms, actual
    assert left == 0


def rate(rows):
    used = ms = n = 0
    for d in rows:
        for t, a, s, x, num in counted(d):
            used += num
            ms += x
            n += 1
    return {
        "tokens": used,
        "rounds": n,
        "ms": ms,
        "tps": 1000 * used / ms,
        "advance": used / n,
        "mean": ms / n,
    }


def table(rows):
    windows = defaultdict(list)
    for d in rows:
        seen = set()
        for t, a, s, x, num in counted(d):
            if t in seen and num == t:
                windows[t].append(x)
            seen.add(t)
    return {
        k: (len(v), statistics.mean(v), k * 1000 / statistics.mean(v))
        for k, v in sorted(windows.items())
    }


def predicted(t, ms, p, draft_ms=0):
    return 1000 * sum(p**i for i in range(t)) / (ms + draft_ms)


def breakeven(t, ms, tps, draft_ms=0):
    if predicted(t, ms, 1, draft_ms) < tps:
        return None
    l, h = 0, 1
    for i in range(60):
        m = (l + h) / 2
        if predicted(t, ms, m, draft_ms) >= tps:
            h = m
        else:
            l = m
    return h


def stage(s):
    t, n = map(int, re.match(r"T(\d+) \(n=(\d+)\):", s).groups())
    if "new per row:" in s:
        vals = list(map(float, s.split("row:")[1].split()))
        return (
            t,
            n,
            {"distinct": float(s.split("per layer ")[1].split(";")[0]), "new": vals},
        )
    tmp = defaultdict(float)
    names = [
        "hc-read0",
        "qkv gemv",
        "conv",
        "ab",
        "z",
        "rec",
        "q8+kv-idx",
        "k/v+norm-rope",
        "kv+idx append",
        "q+q-idx",
        "scores+topk",
        "kv-resolve",
        "attention",
        "gate",
        "out-proj",
        "router+plan",
        "shared+quant",
        "waitA",
        "VRAM hits",
        "waitB",
        "PCIe grp",
        "waitCPU",
        "copy+combine",
        "(gap)",
        "head",
        "hc0 norm",
        "hc0 down",
        "hc0 up",
        "hc1 norm",
        "hc1 down",
        "hc1 up",
        "router",
    ]
    for group in re.findall(r"\[([^\]]+)\]", s):
        while group.strip():
            group = group.strip()
            name = next(k for k in names if group.startswith(k + " "))
            v, _, group = group[len(name) + 1 :].partition(" ")
            tmp[name] += float(v)
    total = float(s.split(" total ")[1].split()[0])
    assert abs(sum(tmp.values()) - total) < 0.06
    return t, n, dict(tmp, total=total)


def profiles(d):
    by = defaultdict(dict)
    for s in d["stages"]:
        t, _n, rec = stage(s)
        by[t].update(rec)
    return by


def group(d, tag, keys=cases):
    return [d[c + "-" + tag] for c in keys if c + "-" + tag in d]


def show(d):
    for tag in dict.fromkeys(k.split("-", 1)[1] for k in d):
        g = group(d, tag)
        if not g:
            continue
        r = rate(g)
        details = ", ".join(
            f"{v['case']} {rate([v])['tps']:.1f} {v['off_path'] if v['follow'] else v['first_difference']}"
            for v in g
        )
        print(
            f"{tag} n{len(g)} {r['tps']:.2f} t/s {r['advance']:.3f} t/rd {r['mean']:.3f} ms ({details})"
        )
    for row in d.values():
        if row["case"] not in cases:
            r = rate([row])
            print(row["name"], round(r["tps"], 2), "tok/s")
    print("width n average_ms tps no_cost_min_acceptance p95 p90 p80 p70")
    mtp = rate(group(d, "mtp"))["tps"]
    sweep = table(group(d, "tall"))
    sweep.update(table(group(d, "cycle")))
    for t, (n, ms, tps) in sorted(sweep.items()):
        print(
            t,
            n,
            round(ms, 2),
            round(tps, 2),
            round(breakeven(t, ms, mtp) or -1, 3),
            *[round(predicted(t, ms, p), 1) for p in (0.95, 0.9, 0.8, 0.7)],
        )


if __name__ == "__main__":
    import sys

    show(
        load(
            sys.argv[1]
            if len(sys.argv) > 1
            else Path(__file__).with_name("rounds.jsonl")
        )
    )

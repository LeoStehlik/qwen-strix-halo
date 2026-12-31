"""Measure device timeline intervals inside selected generation rounds."""

import collections as C
import json
import re
import sys
from pathlib import Path


def short(s):
    s = re.sub(
        r"(\(anonymous namespace\)::|__hip_cuid_[a-f0-9]+|\bvoid |gufo::models::qwen4exp::rocm::|strata::kernels::|strata::prefill::)",
        "",
        s,
    )
    return s.split("(")[0].split("<")[0].strip().split(" ")[-1]


def rows(p):
    a = json.loads(next(p.glob("clr*.json")).read_text())["traceEvents"]
    return sorted(
        [
            (
                e["ts"],
                e["dur"],
                short(e["name"]),
                e["args"].get("queue_id", -1),
                e["args"].get("grid", ""),
                e["name"],
            )
            for e in a
            if e["ph"] == "X" and e["pid"] == 1 and e.get("dur", 0) > 0 and e["name"]
        ]
    )


def summary(events, n=14):
    a = C.Counter()
    b = C.Counter()
    for t, d, f, q, z, _ in events:
        a[f] += d
        b[f] += 1
    print(
        "n",
        len(events),
        "dur",
        round((events[-1][0] + events[-1][1] - events[0][0]) / 1000, 1),
        "sum",
        round(sum(a.values()) / 1000, 2),
        "ms",
    )
    for k, d in a.most_common(n):
        print(f"{d * 1e-3:7.2f} {b[k]:6d} {k}")


def find(e, pat, grid=None):
    return [
        i
        for i, (_, _, fn, q, g, _) in enumerate(e)
        if re.search(pat, fn) and (not grid or grid == g)
    ]


def bounds(e):
    return [
        (i, x[2], x[4])
        for i, x in enumerate(e)
        if re.search("Greedy|argmax|ArgMax|Argmax|Embed|embed|Top1|top1", x[2])
    ]


if __name__ == "__main__":
    for d in sys.argv[1:]:
        e = rows(Path(d))
        print(d, len(e), bounds(e)[-8:])
        summary(e[-3000:])

"""Measure time with coincident dispatches, counted once per active family set."""

import gzip
import json
import sys
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
from statistics import mean, median

sys.path.insert(0, str(Path(__file__).absolute().parent))
import shapes

root = Path(__file__).absolute().parent


def sweep(spans, lo, hi):
    changes = []
    for a, b, name in spans:
        left = max(a, lo)
        right = min(b, hi)
        if left < right:
            changes.append((left, 1, name))
            changes.append((right, -1, name))
    dy = Counter()
    groups = Counter()
    extra = Counter()
    active = Counter()
    last = lo
    for ns, events in groupby(sorted(changes), key=lambda x: x[0]):
        diff = ns - last
        lines = sorted(active.elements())
        if diff:
            dy[str(len(lines))] += diff
            if len(lines) > 1:
                group = " + ".join(lines)
                groups[group] += diff
                extra[group] += (len(lines) - 1) * diff
        for t, op, label in events:
            active[label] += op
            assert active[label] >= 0
            if active[label] == 0:
                del active[label]
        last = ns
    assert not active
    dy["0"] += hi - last
    assert sum(dy.values()) == hi - lo
    assert sum(groups.values()) == sum(val for key, val in dy.items() if int(key) > 1)
    assert sum(extra.values()) == sum(
        (int(k) - 1) * v for k, v in dy.items() if int(k) > 1
    )
    ms = lambda t: t / 1e6
    return dict(
        elapsed=ms(hi - lo),
        empty=ms(dy["0"]),
        busy=ms(hi - lo - dy["0"]),
        sum=ms(sum(int(k) * v for k, v in dy.items())),
        concurrent=ms(sum(groups.values())),
        excess=ms(sum(extra.values())),
        wall_by_set={k: ms(v) for k, v in groups.items()},
        excess_by_set={k: ms(v) for k, v in extra.items()},
        wall_by_count={k: ms(v) for k, v in dy.items()},
    )


def desc(x):
    d = dict(windows=len(x))
    for k in ["elapsed", "empty", "busy", "sum", "concurrent", "excess"]:
        d[k + "_mean"] = mean(q[k] for q in x)
        d[k + "_median"] = median(q[k] for q in x)
    for k in ["wall_by_set", "excess_by_set", "wall_by_count"]:
        pairs = [
            (name, mean(q[k].get(name, 0) for q in x))
            for name in sorted(set().union(*(q[k] for q in x)))
        ]
        d[k + "_mean"] = dict(sorted(pairs, key=lambda p: -p[1]))
    return d


def calc():
    def read(rel):
        return json.loads((root / rel).read_text())

    matches = read("matched.json")
    exclude = {
        (d["block"], d["case"], d["width"]) for d in read("bypair.json")["excluded"]
    }
    cache = {}
    data = defaultdict(list)
    for row in matches:
        w = row["width"]
        if (row["block"], row["case"], w) in exclude:
            continue
        for engine, tag in [("Goldcrest", "g"), ("Gufo", "u")]:
            run = row[tag]["run"]
            if run not in cache:
                fp = root / "controlled" / (run + ".json.gz")
                o = json.loads(gzip.decompress(fp.read_bytes()))
                cache[run] = (
                    o["symbols"],
                    {q["case"]: q["windows"][0] for q in o["cases"]},
                )
            names, items = cache[run]
            v = items[row["case"]]
            classified, _, _ = shapes.classify(v, names, tag == "u")
            spans = []
            raw = []
            for (a, b, part), (i, j, t, n) in zip(classified, v["events"], strict=True):
                assert a == i and b == j
                if t in ("body", "head"):
                    spans.append((a, b, "ple" if names[n].startswith("Ple") else part))
                    raw.append((a, b, names[n]))
            lo = min(
                a
                for a, b, k, n in v["events"]
                if k == "body"
                and names[n].startswith(
                    (
                        "gr_down_q8_",
                        "halo_q8_dn_",
                        "HcMixQ8FusedKernel",
                        "qwen4exp_q8_hc_down_kernel",
                    )
                )
            )
            res = sweep(spans, lo, v["ns"])
            data[engine + str(w)].append(res)
            rawset = sweep(raw, lo, v["ns"])
            assert rawset["excess"] == res["excess"] and rawset["sum"] == res["sum"]
            data[engine + str(w) + "Names"].append(rawset)
    for f in root.glob("timeline-*.json.gz"):
        obj = json.loads(gzip.decompress(f.read_bytes()))
        engine = "Gufo" if f.name.startswith("timeline-u") else "Goldcrest"
        for step in obj["steps"]:
            spans = ((a, b, obj["families"][n]) for a, b, n, queue in step["kernels"])
            data[engine + "Steady"].append(sweep(spans, 0, step["duration_ns"]))
    return {k: desc(data[k]) for k in sorted(data)}


if __name__ == "__main__":
    print(json.dumps(calc(), indent=2))

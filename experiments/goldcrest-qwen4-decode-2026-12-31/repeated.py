"""Paired first verification windows with identical inputs and accepted proposals."""

import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

root = Path(__file__).absolute().parent
sys.path.insert(0, str(root))
import bypair


def pairs(dataset):
    rows = []
    checks = []
    for r in dataset:
        w = r["width"]
        a = r["control"]
        b = r["candidate"]
        same_output = a["ids"] == b["ids"]
        assert a["observed"] == b["observed"] == w
        t = dict(block=r["block"], case=r["case"], width=w, g=a, u=b)
        rows.append(t)
        checks.append(
            dict(
                case=r["case"],
                width=w,
                block=r["block"],
                identical=same_output,
                same_draft=a["proposals"] == b["proposals"],
            )
        )
    table, exc = bypair.paired(rows, ("release", "candidate"))
    v = {
        "excluded": [
            dict(case=case, width=w, block=block, reason=reason)
            for (block, case, w), reason in exc.items()
        ],
        "checks": checks,
        "widths": {},
    }
    for w in [1, 3, 7]:
        # The helper's two dictionary slots refer to the first and second
        # side. Kernel classification comes from each trace, independently.
        base = table["release", str(w)]
        trial = table["candidate", str(w)]
        delta = []
        pt = defaultdict(list)
        by = defaultdict(list)
        for x, y in zip(base, trial):
            assert (
                x["case"] == y["case"]
                and x["run"].split("-")[1][0] == y["run"].split("-")[1][0]
            )
            block = x["run"].split("-")[1][0]
            d = x["from_hc_ms"] - y["from_hc_ms"]
            delta.append(d)
            by[block].append(d)
            for k in set(x["cover"]) | set(y["cover"]):
                pt[k].append((x["cover"].get(k, 0) - y["cover"].get(k, 0)) * 1e-6)
        assert len(base) == len(trial) == len(delta)

        def times(vs):
            return dict(median_ms=median(vs), mean_ms=mean(vs), values=vs)

        def describe(ts):
            return dict(
                target=times([x["from_hc_ms"] for x in ts]),
                by_scope={
                    k: median(r["cover"].get(k, 0) for r in ts) * 1e-6
                    for k in sorted(pt)
                },
            )

        v["widths"][str(w)] = dict(
            pairs=len(delta),
            faster=sum(z > 0 for z in delta),
            control=describe(base),
            candidate=describe(trial),
            paired=times(delta),
            by_order={k: times(z) for k, z in by.items()},
            paired_median_by_scope={k: median(z) for k, z in sorted(pt.items())},
        )
    return v


def compute():
    return pairs(json.loads((root / "repeat-widths.json").read_text()))


if __name__ == "__main__":
    print(json.dumps(compute(), indent=2, sort_keys=True))

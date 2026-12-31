"""Measure the union of active compute intervals, independent of concurrent queues."""

import collections
import gzip
import json
import statistics
from pathlib import Path

root = Path(__file__).absolute().parent


def calc(src):
    r = json.loads(gzip.decompress(src.read_bytes()))
    assert len(r["steps"]) == 15
    pairs = []
    waste = collections.Counter()
    for d in r["steps"]:
        top = 0
        active = 0
        busy = 0
        qids = set()
        for a, b, i, q in sorted(d["kernels"]):
            assert 0 <= a <= b <= d["duration_ns"]
            if a > top:
                waste[r["families"][i]] += a - top
            active += max(0, b - max(a, top))
            busy += b - a
            top = max(top, b)
            qids.add(q)
        pairs.append(
            dict(
                wall=d["duration_ns"],
                active=active,
                queue_sum=busy,
                overlap=busy - active,
                gap=d["duration_ns"] - active,
                kernels=len(d["kernels"]),
                queues=len(qids),
            )
        )
    return dict(
        means={
            k: statistics.mean(v[k] for v in pairs)
            * (1e-6 if k not in ("queues", "kernels") else 1)
            for k in pairs[0]
        },
        steps_ns=pairs,
        mean_gap_before_kernel_us={k: v / 15e3 for k, v in waste.items()},
    )


def compute():
    return {f.name: calc(f) for f in root.glob("timeline-*-t-clr.json.gz")}


if __name__ == "__main__":
    print(json.dumps(compute(), sort_keys=True, indent=2))

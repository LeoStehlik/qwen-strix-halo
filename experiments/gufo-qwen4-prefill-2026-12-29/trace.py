"""Trim a fresh ROCm CLR JSON timeline to the cold 8K transformer-body events."""

import argparse
import json
import re
from pathlib import Path


def short(s):
    s = re.sub(
        r"(\(anonymous namespace\)::|__hip_cuid_[a-f0-9]+|\bvoid |gufo::models::qwen4exp::rocm::|strata::kernels::|strata::prefill::)",
        "",
        s,
    )
    return s.split("(")[0].split("<")[0].strip().split(" ")[-1]


def extract(path, gufo):
    data = json.loads(path.read_text())["traceEvents"]
    events = sorted(
        [
            (
                round(u["ts"] * 0.001, 6),
                round(u["dur"] * 0.001, 6),
                short(u["name"]),
                u["args"].get("queue_id", -1),
                u["args"].get("grid", ""),
            )
            for u in data
            if u["ph"] == "X" and u["pid"] == 1 and u.get("dur", 0) > 0 and u.get("name")
        ],
        key=lambda t: t[0],
    )
    entry, target, n = (
        (("EmbedKernel", "8192x1x1"), ("HcCombineMoeF16Kernel", "4096x1x1"), 40)
        if gufo
        else (("embed_rows_kernel", "8x4096x1"), ("gr_write_kernel", "130848x1x1"), 2)
    )
    a = next(j for j, i in enumerate(events) if (i[2], i[4]) == entry)
    b = [j for j, i in enumerate(events) if j > a and (i[2], i[4]) == target][n - 1]
    sub = events[a : b + 1]
    funcs = sorted({u[2] for u in sub})
    elapsed = round((events[b][0] + events[b][1] - events[a][0]) * 1e6)
    time0 = round(events[a][0] * 1e6)
    return dict(
        duration_ns=elapsed,
        symbols=funcs,
        schema=["start_ns", "duration_ns", "symbol", "queue", "grid"],
        events=[[round(t * 1e6) - time0, round(d * 1e6), funcs.index(f), q, z] for t, d, f, q, z in sub],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gufo", type=Path, required=True)
    parser.add_argument("--trial", type=Path, required=True)
    parser.add_argument("--resident", type=Path, required=True)
    parser.add_argument("--side", type=Path, required=True)
    a = parser.parse_args()
    records = {"clr-gufo-serve": extract(a.gufo, True)}
    for arm in ("trial", "resident", "side"):
        records["clr-" + arm] = extract(getattr(a, arm), False)
    with a.output.open("x") as out:
        print(json.dumps(records, separators=(",", ":")), file=out)


if __name__ == "__main__":
    main()

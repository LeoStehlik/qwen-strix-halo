"""Read device and host intervals in the CLR trace. Keep stream numbers, times and kernel names only."""

import json

from clr import short


def ns(v):
    return round(1000 * v)


def scan(path):
    cpu = []
    gpu = []
    with next(path.glob("clr*.json")).open("rb") as f:
        for line in f:
            if not (
                b'"ph":"X"' in line and (b'"pid":1,' in line or b'"pid":1024,' in line)
            ):
                continue
            a = json.loads(line.strip().rstrip(b","))
            t = ns(a["ts"])
            d = ns(a["dur"])
            detail = a.get("args", {})
            if d <= 0:
                continue
            if a["pid"] == 1:
                fn = short(a["name"]).rsplit("::", 1)[-1]
                if fn:
                    gpu.append(
                        (
                            t,
                            t + d,
                            fn,
                            detail.get("queue_id", -1),
                            detail.get("grid", ""),
                        )
                    )
            else:
                cpu.append((t, t + d, a["name"], a["tid"]))
    return sorted(gpu), sorted(cpu)


def label(e):
    t, b, k, q, g = e
    return f"{k[:24]}({g})={round((b - t) / 1000, 1)}"

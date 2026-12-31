"""Preserve the device intervals of the last fifteen full undrafted token steps."""

import gzip

from timeline import *


def compact(folder, path):
    e, markers = selected(folder)
    markers = markers[-16:]
    names = sorted({r[2] for r in e[markers[0] - 128 : markers[-1] + 1]})
    queues = sorted({r[3] for r in e})
    groups = []
    for lo, hi in zip(markers, markers[1:]):
        t0, t1 = e[lo][0], e[hi][0]
        take = []
        for t, d, f, q, z, _ in e[max(0, lo - 1400) : hi]:
            if t + d <= t0 or t >= t1:
                continue
            if "Barrier" in f or f.startswith(("Fill", "Copy", "__amd_rocclr")):
                continue
            if f not in names:
                names.append(f)
            take.append(
                (
                    round(1000 * (max(t0, t) - t0)),
                    round(1000 * (min(t1, t + d) - t0)),
                    names.index(f),
                    queues.index(q),
                )
            )
        groups.append(dict(duration_ns=round((t1 - t0) * 1000), kernels=take))
    data = dict(
        condition=folder.name,
        case="code_4k",
        events=["start_ns", "end_ns", "family", "queue"],
        families=names,
        steps=groups,
    )
    path.write_bytes(
        gzip.compress(json.dumps(data, separators=(",", ":")).encode(), mtime=0)
    )


if __name__ == "__main__":
    for name in sys.argv[1:]:
        folder = Path(name)
        p = Path("deliver") / ("timeline-" + folder.name + ".json.gz")
        compact(folder, p)
        e, markers = selected(folder)
        t, counts, ns = stats(e, markers[-16:])
        print(
            p,
            len(t),
            " ".join(f"{S.mean(x):.3f}" for x in zip(*t)),
            [i for i in C.Counter(a[0] for a in t).items()],
        )

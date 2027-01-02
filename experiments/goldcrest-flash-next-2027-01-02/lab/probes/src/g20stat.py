from pathlib import Path
import collections as C, statistics as st, sys


def scan(tag):
    D = C.defaultdict(list)
    p = C.Counter()
    modes = set()
    widths = set()
    hist = set()
    fails = C.Counter()
    cnt = 0
    for line in (Path("runs") / tag / "output").read_text().splitlines():
        w, n, rev, m, err, *vals = line.split()
        w, n, m = map(int, (w, n, m))
        hist.add(n)
        widths.add(w)
        modes.add(m)
        D[w, n, m].extend(map(float, vals))
        fails[m] += int(err)
        cnt += 1
    print(tag, "cases", cnt, "modes", len(modes), "widths", len(widths), "history", len(hist))
    vals = []
    for k in sorted(modes):
        cases = [
            (w, n, st.median(v), st.median(D[w, n, 0]))
            for (w, n, m), v in D.items()
            if m == k and D.get((w, n, 0))
        ]
        if not cases:
            continue
        total = sum(x for w, n, x, b in cases) / len(cases)
        base = sum(b for w, n, x, b in cases) / len(cases)
        vals.append((total, base, k, cases))
    for total, base, k, cases in sorted(vals):
        print(
            k,
            round(total, 3),
            round(total / base, 4),
            "err",
            fails[k],
            *[
                round(st.mean([x / b for w, n, x, b in cases if n == j]), 3)
                for j in sorted(set(h for w, h, x, b in cases))
            ],
            *[
                round(st.mean([x / b for w, n, x, b in cases if w == i]), 3)
                for i in sorted(set(w for w, n, x, b in cases))
            ],
        )


if __name__ == "__main__":
    scan(sys.argv[1])

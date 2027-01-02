import os, sys, collections as C, statistics as st
from pathlib import Path

src = sys.argv[1:] or ["gate" + str(i) for i in range(6)]
a = C.defaultdict(list)
k = C.defaultdict(list)
drift = C.Counter()
for i, n in enumerate(src):
    p = Path("runs") / n / "output"
    if not p.exists():
        continue
    t = C.defaultdict(list)
    for row in p.read_text().splitlines():
        if not row.startswith("G "):
            continue
        tag, l, g, b, m, x, z, mn, md, bw = row.split()
        t[int(x)].append(float(md))
        drift[int(x)] += int(z)
    if not t:
        continue
    base = st.median(t[-1])
    k[-1].append(base)
    for x, w in t.items():
        a[x].append(st.median(w) / base)
print("stock us", *[round(x, 3) for x in k[-1]])
for x, y in sorted(a.items(), key=lambda z: sum(z[1]) / len(z[1])):
    print("%2d" % x, drift[x], *[round(v, 3) for v in y])

from pathlib import Path
import collections, statistics as st, sys

tab = collections.defaultdict(list)
err = collections.Counter()
states = collections.Counter()
for l in Path("runs/" + sys.argv[1] + "/output").read_text().splitlines():
    if not l.startswith("test "):
        continue
    _, opt, c, w, a, b, z, t, d = l.split()
    err[opt] += int(a) + int(b) + int(z)
    states[opt] += 1
    tab[(int(c), opt)].append([int(w), float(t), float(d)])
print("cases", dict(states), "diffs", dict(err))
for c in sorted({c for c, d in tab}):
    print(
        c,
        " ".join(
            "%.2f/%.2f" % (st.mean(x[1] for x in tab[c, opt]), st.mean(x[2] for x in tab[c, opt]))
            for opt in ("00", "10", "01", "11")
            if (c, opt) in tab
        ),
    )

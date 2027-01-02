import numpy as np, sys

d = np.loadtxt("runs/" + sys.argv[1] + "/output")
for a in [0, 1]:
    for n in np.unique(d[d[:, 0] == a, 1]):
        z = d[(d[:, 0] == a) & (d[:, 1] == n)]
        if len(z) != 128:
            continue
        t = z[:, 7].reshape(8, 16)
        bad = z[:, 5].reshape(8, 16).sum(0)
        t[:, bad != 0] = np.inf
        mean = t.mean(0)
        j = mean.argmin()
        print(
            ("B" if a else "A"),
            "%5d" % n,
            "%2d" % j,
            "%4.0f->%4.0f min %4.0f" % (1000 * mean[0], 1000 * mean[j], t.min(1).mean() * 1000),
            list(map(int, t.argmin(1))),
            int(bad.sum()),
            list(map(int, np.argsort(mean)[:4])),
        )

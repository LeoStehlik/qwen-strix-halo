from blend29 import *


def analyze(d, c, weights):
    full = []
    for w in weights:
        t, pk, orig = blend(d.z, [w] + [0] * 6)
        g = on_target(t, d.truth)
        full.append((g, pk))
        a, z = simulate(d, c, fitted(pk), "rolling", g, details=True)
        print(
            w,
            "first matches",
            *[np.sum(g[s] > 0) for s in (d.train, d.held)],
            "prefix count",
            *[np.sum(g[s]) for s in (d.train, d.held)],
            "sim",
            *a.round(3),
        )
    first, p0 = full[0]
    last, p1 = full[-1]
    for k, l, u in d.k:
        e = (last[l:u] > 0) * 1 - (first[l:u] > 0) * 1
        if e.sum() or k.startswith(("prose", "code", "tools", "chat")):
            print(k, e.sum(), sum(last[l:u] - first[l:u]), round(p0[l:u, 0].mean() - p1[l:u, 0].mean(), 4))


if __name__ == "__main__":
    for src, z in [("cstep", "steps16"), ("dtaps", "steps1")]:
        print(src)
        d = Data(src, z, "f248320_4")
        analyze(d, clock("cstep"), [0, 2, 4, 1e6])

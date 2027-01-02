"""Measure the effect of using more of the original vocabulary logit at a position."""

from stepfit import *


def blend(z, weights):
    n = len(z)
    rows = np.arange(n)
    j = np.zeros(n, dtype=int)
    t = np.empty((n, 7), dtype=int)
    pk = np.empty((n, 7))
    base = np.empty((n, 7))
    for i, v in enumerate(weights):
        a = z["score"][rows, j].astype(float)
        p = a + v * z["val"][:, i]
        k = p.argmax(axis=1)
        t[:, i] = z["tok"][rows, i, k]
        pk[:, i] = 1 / np.exp((p - p.max(axis=1)[:, None]) / (1 + v)).sum(axis=1)
        base[:, i] = np.exp(a[rows, k] - a.max(axis=1)) / np.exp(a - a.max(axis=1)[:, None]).sum(axis=1)
        j = 1 + i * 16 + k
    return t, pk, base


def fitted(prob):
    p = np.clip(prob, 0.0, 1.0)
    w = np.array([-0.9811, -0.0438, 2.4719, 4.19, 1.403])
    return 1 / (1 + np.exp(-fit_feats(p, 0) @ w))


def bl(d, c, dump=False):
    weights = {
        "first": [1] + [0] * 6,
        "decay": [1, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625],
        "all": [1] * 7,
        "late": [0] + [1] * 6,
    }
    for k, l in weights.items():
        for v in [0, 0.25, 0.5, 1, 2, 4] if k == "first" else [0.25, 1]:
            t, pk, orig = blend(d.z, np.array(l) * v)
            hits = on_target(t, d.truth)
            if v == 0:
                assert (hits == d.hit).all()
            a = simulate(d, c, fitted(pk), "rolling", hits)
            b = simulate(d, c, fitted(orig), "rolling", hits)
            f = lambda s: [np.mean((hits[s] > 0) * 100), hits[s].mean()]
            if not dump:
                print(k, v, *(round(x, 4) for x in [*f(d.train), *f(d.held), *a, *b]))
            else:
                yield dict(rule=k, weight=v, train=f(d.train), held=f(d.held), normal=list(a), raw=list(b))


if __name__ == "__main__":
    d = Data("cstep", "steps16", "f248320_4")
    list(bl(d, clock("cstep")))

from stepfit import *


def schedule(d, c, w, h):
    m = len(d.z)
    n = np.empty(m)
    e = np.empty(m)
    vals = []
    for tag, l, u in d.k:
        i = l
        elapsed = 0.0
        rounds = 0
        while i < u:
            v = w[i]
            elapsed += c[v - 1]
            rounds += 1
            i += min(h[i] + 1, v)
        vals.append((int(d.held[l]), u - l, elapsed, rounds))
    out = []
    for t in (0, 1):
        a, b, j = np.array([v[1:] for v in vals if v[0] == t]).sum(axis=0)
        out.extend([1000 * a / b, j])
    return np.array(out)


def result(d, c, p, r, h):
    a = np.c_[np.ones(len(d.z)), 1 + np.cumsum(np.cumprod(p, 1), 1)]
    w = 1 + (a - c * r).argmax(axis=1)
    return schedule(d, c, w, h)


if __name__ == "__main__":
    d = Data("cstep", "steps16", "f248320_4")
    c = clock("cstep")
    print(c)
    for alpha in [0, 0.15, 0.25, 0.35, 0.5]:
        if not alpha:
            pr = d.prob
            h = d.hit
        else:
            t, pr, mg, ch = walk(d.z, alpha)
            h = on_target(t, d.truth)
        for tag in ["linear", "exponent", "logit", "scaled", "flat", "deep", "fit"]:
            out = []
            adj = 1 + alpha
            if tag in ("fit", "deep"):
                from copy import copy

                train = copy(d)
                train.hit = h
                wfit, qfit = logistic(train, pr, 0 if tag == "fit" else 2)
            for s in {
                "linear": np.linspace(0.35, 0.8, 10),
                "exponent": np.arange(1.4, 4.2, 0.3),
                "scaled": np.arange(1.25, 4.8, 0.25),
                "logit": np.linspace(0.45, 1.05, 9),
                "flat": np.arange(1.25, 4.0, 0.25),
                "fit": [1.0],
                "deep": [1.0],
            }[tag]:
                if tag == "linear":
                    out.append((s, 0, schedule(d, c, 1 + (np.cumprod(pr, 1) >= s).sum(axis=1), h)))
                    continue
                if tag == "exponent":
                    q = pr**s
                if tag in ("scaled", "flat"):
                    q = pr / (pr + s * (1 - pr))
                if tag == "logit":
                    q = 1 / (1 + ((1 - pr) / np.maximum(pr, 0.001)) ** s)
                if tag in ("deep", "fit"):
                    q = qfit
                if tag == "flat":
                    out.append((s, 0, simulate(d, c, p=q, rule="rolling", hit=h).repeat(2)))
                    continue
                for r in np.arange(0.034, 0.060, 0.002):
                    out.append((s, r, result(d, c, q, r, h)))
            win = max(out, key=lambda a: a[-1][0])
            print(
                "%g %-10s s %5.2f r %5.3f tr %6.3f val %6.3f"
                % (alpha, tag, win[0], win[1], win[-1][0], win[-1][2])
            )

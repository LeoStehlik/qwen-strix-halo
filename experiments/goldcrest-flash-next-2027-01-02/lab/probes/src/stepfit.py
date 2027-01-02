"""Diagnostic single-step DFlash replay and length-policy calibration."""

from pathlib import Path
import math, json, sys, collections as C, os, itertools as it, hashlib
import numpy as np
from width import parse

pairtype = np.dtype(
    [("h", "<i4", 16), ("tok", "<i4", (7, 16)), ("val", "<f4", (7, 16)), ("score", "<f4", (97, 16))]
)
resulttype = np.dtype([("t", "<i4", 7), ("p", "<f4", 7)])


def target(x, m):
    return np.lib.stride_tricks.sliding_window_view(np.array(x[1:] + [-1] * 7, dtype="<i4"), 7)[:m]


def on_target(guess, future):
    return np.cumprod(guess == future, axis=1).sum(axis=1)


def walk(z, alpha=0):
    n = len(z)
    rows = np.arange(n)
    j = np.zeros(n, dtype=int)
    t = np.empty((n, 7), dtype=int)
    pk = np.empty((n, 7))
    margin = np.empty((n, 7))
    kk = np.empty((n, 7), dtype=int)
    for i in range(7):
        p = z["score"][rows, j].astype(float)
        if alpha:
            p += alpha * z["val"][:, i]
        k = p.argmax(axis=1)
        t[:, i] = z["tok"][rows, i, k]
        kk[:, i] = k
        a, b = np.partition(p, -2, axis=1)[:, -2:].T
        margin[:, i] = b - a
        p -= b[:, None]
        pk[:, i] = 1 / np.exp(p).sum(axis=1)
        j = 1 + i * 16 + k
    return t, pk, margin, kk


class Data:
    def __init__(self, src, other, variant, base=None, subset_only=False):
        self.path = Path("runs") / src
        self.src = src
        self.other = other
        self.rows = json.loads((self.path / "stepwise.json").read_text())
        p = Path("runs") / other / variant
        self.variant = variant
        n = sum(x["steps"] for x in self.rows)
        self.z = z = np.memmap(p / "pairs", dtype=pairtype, mode="r")
        d = np.fromfile(p / "results", dtype=resulttype)
        self.guess = d["t"]
        self.prob = d["p"].astype(float)
        assert len(d) == len(z) == n and np.array_equal(d["t"], z["h"][:, 5:12])
        assert np.all(z["h"][:, 0] == 0x44463254) and np.all(z["h"][:, 2] == 1)
        assert np.isfinite(z["score"]).all()
        self.k = []
        freq = []
        truth = []
        held = []
        tag = []
        cuts = []
        i = 0
        for r in self.rows:
            x = r["outputs"]
            m = r["steps"]
            q = r["case"]
            raw = z["h"][i : i + m]
            assert m == len(x) - 1 and np.array_equal(raw[:, 3], x[:m]), q
            assert np.array_equal(raw[:, 1], np.arange(m) + r["inputs"]), q
            truth.append(target(x, m))
            held.append(np.repeat(not q.startswith("synth") or int(q[-2:]) % 4 == 3, m))
            cuts.extend(i + np.array(r["calls"]))
            self.k.append((q, i, i + m))
            freq.extend(range(m))
            tag.extend([q] * m)
            i += m
        self.held = np.concatenate(held)
        self.train = ~self.held
        self.pos = np.array(freq)
        self.truth = np.concatenate(truth)
        self.available = (self.truth >= 0).sum(axis=1)
        self.tag = np.array(tag)
        self.cuts = np.array(cuts)
        t, pr, self.margin, self.choice = walk(z)
        assert np.array_equal(t, d["t"])
        self.eps = np.abs(pr - self.prob).max()
        assert self.eps < 2e-6, self.eps
        self.hit = on_target(self.guess, self.truth)
        if base:
            b = np.fromfile(Path("runs") / base, dtype=resulttype)
            assert len(self.cuts) + 5 == len(b)
            cb = b[-len(self.cuts) :]
            print(
                "replay",
                len(cb),
                "changed guesses",
                np.sum(cb["t"] != self.guess[self.cuts]),
                "probs",
                np.sum(cb["p"] != self.prob[self.cuts]),
            )

    def coverage(self):
        before = self.hit
        recall = (self.z["tok"] == self.truth[..., None]).any(axis=2)
        have = self.truth >= 0
        for tag, mask in zip(("calib", "holdout"), [self.train, self.held]):
            print(
                tag,
                "length",
                np.sum(mask),
                "top1",
                np.mean(before[mask] > 0).round(4),
                "avg",
                round(float(before[mask].mean()), 5),
                "found",
                round(float(recall[mask, 0].mean()), 5),
                "full",
                np.mean(before[mask] == 7).round(5),
                "greedy",
                np.mean(self.choice[mask, 0] == 0).round(4),
            )

    def summarize(self):
        print(
            self.variant,
            "records",
            len(self.z),
            "eps",
            round(float(self.eps), 8),
            "mean",
            round(float(self.hit.mean()), 4),
        )
        self.coverage()
        for alpha in [-0.5, -0.35, -0.2, -0.12, -0.06, 0, 0.06, 0.12, 0.2, 0.3, 0.5, 1.0, 2.0]:
            t, prob, _, k = walk(self.z, alpha)
            h = on_target(t, self.truth)
            print(
                "%6.2f |" % alpha,
                *[
                    "%6.4f %6.4f %6.4f"
                    % (
                        np.mean(h[b] > 0),
                        np.mean(h[b]),
                        np.mean(np.minimum(h[b], (np.cumprod(prob[b], axis=1) >= 0.6).sum(axis=1))),
                    )
                    for b in [self.train, self.held]
                ],
            )

    def raw(self, path):
        import csv, gzip

        with gzip.GzipFile(filename=path, mode="wb", mtime=0) as g:
            g.write(b"case,pos,hits,available,p1,p2,p3,p4,p5,p6,p7\n")
            for k, i, j, l, prob in zip(self.tag, self.pos, self.hit, self.available, self.prob):
                g.write(
                    ("%s,%d,%d,%d," % (k, i, j, l) + ",".join(format(x, ".9g") for x in prob) + "\n").encode()
                )


def fit_feats(p, depth, other=None):
    p = np.clip(p, 0.0, 1.0)
    aff = np.broadcast_to(np.arange(7), p.shape)
    last = np.c_[np.full(len(p), 0.8), p[:, :-1]]
    nxt = np.c_[p[:, 1:], np.full(len(p), 0.75)]
    f = [np.ones_like(p), aff, p - 0.8, np.sqrt(1 - p), -np.log(1.005 - p) - 2.0]
    if depth > 0:
        f += [last - 0.8, nxt - 0.75]
    if depth > 1:
        f += [
            np.log(0.002 + p) - 0.1,
            (p - 0.8) ** 2,
            np.sqrt(1 - nxt) - 0.5,
            np.minimum.accumulate(p, 1) - 0.7,
            np.cumprod(p, 1) - 0.5,
        ]
    if depth > 2:
        f += [(aff == j).astype(float) for j in range(1, 7)]
    if other is not None:
        f.extend(other)
    return np.stack(f, axis=-1)


def logistic(d, p, depth=1, reg=1, other=None):
    f = fit_feats(p, depth, other)
    rows = np.arange(7)[None, :]
    known = (rows <= d.hit[:, None]) & (rows < d.available[:, None]) & d.train[:, None]
    a = f[known]
    y = (d.hit[:, None] > rows)[known].astype(float)
    w = np.zeros(a.shape[1])
    for i in range(20):
        r = 1 / (1 + np.exp(-a @ w))
        step = np.linalg.solve((a.T * (r * (1 - r))) @ a + np.eye(len(w)) * reg, a.T @ (r - y) + reg * w)
        w -= step
        if np.linalg.norm(step) < 1.0e-6:
            break
    return w, 1 / (1 + np.exp(-f @ w))


def clock(src):
    rs = parse("runs/" + src)[2:]
    c = np.array([np.median([q["ms"] for g in rs for q in g if q["w"] == i]) for i in range(1, 9)])
    return c


def simulate(
    d, c, p=None, rule=0.6, hit=None, alpha=0.94, initial=(16, 380), cap=8, special=False, details=False
):
    """Advance along the actual target response, paying for every verified row."""
    q = np.cumprod(d.prob if p is None else p, axis=1)
    earned = np.c_[np.ones(len(q)), 1 + np.cumsum(q, axis=1)]
    h = d.hit if hit is None else hit
    if rule in ("rolling", "instant", "static"):
        widths = (
            None
            if rule == "rolling"
            else (earned[:, :cap] / c[:cap]).argmax(axis=1) + 1
            if rule == "instant"
            else (earned[:, :cap] - (initial[0] / initial[1]) * c[:cap]).argmax(axis=1) + 1
        )
    elif rule == "max":
        widths = np.minimum(h + 1, cap)
    else:
        widths = 1 + (q[:, : cap - 1] >= rule).sum(axis=1)
    sums = np.zeros((2, 6))
    info = []
    for tag, l, u in d.k:
        made, time = initial
        n = 0
        z = 0
        t = 0
        idx = l
        hist = []
        while idx < u:
            if widths is not None:
                w = widths[idx]
            else:
                ratio = min(0.072, max(0.023, made / time))
                w = 1 + (earned[idx, :cap] - c[:cap] * ratio).argmax()
            if special:
                w = min(w, u - idx)
            count = min(int(w), int(h[idx]) + 1, u - idx)
            charge = c[w - 1]
            if details:
                hist.append((idx - l, int(w), count))
            z += w
            t += charge
            n += 1
            idx += count
            made = made * alpha + count
            time = time * alpha + charge
        sums[int(d.held[l])] += [u - l, t, n, z, 1, (u - l) * 1000 / t]
        info.append((tag, n, z, t, (u - l) * 1000 / t, hist))
    return (sums[:, 0] * 1000 / sums[:, 1], info) if details else sums[:, 0] * 1000 / sums[:, 1]


def compare(d, c):
    p = d.prob
    print("price ms", c.round(2))
    report = lambda tag, z: print(str(tag), *(round(float(x), 3) for x in z))
    for t in [0.35, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.80, "max"]:
        report(t, simulate(d, c, rule=t))
    for depth in range(4):
        w, q = logistic(d, p, depth)
        print("weights", w.round(4))
        for mode in ("rolling", "instant", "static"):
            report(mode, simulate(d, c, p=q, rule=mode))
    for scale in [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]:
        q = p / (p + scale * (1 - p))
        report("bias " + str(scale), simulate(d, c, p=q, rule="rolling"))


if __name__ == "__main__":
    d = Data(*sys.argv[1:])
    d.summarize()
    compare(d, np.array([48, 54, 60, 66, 73, 80, 87, 94], float))

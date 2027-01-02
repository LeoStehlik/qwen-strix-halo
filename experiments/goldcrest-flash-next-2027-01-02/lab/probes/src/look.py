"""Linear chain re-ranking without changing the verifier, explorations on calibration splits."""

from stepfit import *


def normalized(scores, temperature=1.0):
    vals = np.exp((scores - scores.max(axis=-1, keepdims=True)) * temperature)
    return vals / vals.sum(axis=-1, keepdims=True)


def variant(d, score):
    n = len(d.z)
    rows = np.arange(n)
    j = np.zeros(n, dtype=int)
    t = np.empty((n, 7), dtype=int)
    pk = np.empty((n, 7))
    for i in range(7):
        p = score[rows, j].astype(float)
        k = p.argmax(axis=1)
        t[:, i] = d.z["tok"][rows, i, k]
        p -= p.max(axis=-1, keepdims=True)
        pk[:, i] = 1 / np.exp(p).sum(axis=1)
        j = 1 + i * 16 + k
    return t, pk


def lift(d, m, k):
    a = d.z["score"].astype(np.float32)
    z = a[:, 1:].reshape(-1, 6, 16, 16)
    p = normalized(z)
    adj = np.zeros_like(a)
    y = adj[:, 1:].reshape(z.shape)
    prev = np.zeros((len(a), 16), dtype=float)
    for i in reversed(range(6)):
        g = p[:, i]
        if k == "mean":
            v = (g * (1 + m * prev[:, None, :])).max(-1)
        elif k == "entropy":
            v = np.sum(g * (np.log(g + 1e-14) + m * prev[:, None, :]), axis=-1)
        elif k == "logmat":
            v = (np.log(g + 1e-14) + m * prev[:, None, :]).max(axis=-1)
        elif k == "score":
            v = (z[:, i] + m * prev[:, None, :]).max(axis=-1)
        elif k == "sum":
            b = z[:, i] + m * prev[:, None, :]
            c = b.max(-1)
            v = c + np.log(np.exp(b - c[:, :, None]).sum(axis=-1))
        elif k == "sq":
            v = (g * g).sum(-1)
        else:
            raise KeyError(k)
        prev = v - v.mean(-1, keepdims=True)
        if i:
            y[:, i - 1] = prev[:, None, :]
        else:
            adj[:, 0] = prev
    return adj


def grade(d, c, t, p, opt):
    h = on_target(t, d.truth)
    scoreh = (h[d.train].mean(), h[d.held].mean())
    best = simulate(d, c, p / (2.0 - p), "rolling", h)
    if opt == "return":
        return h, best
    print(
        round(100 * (t[:, 0] != d.guess[:, 0]).mean(), 3), *np.round(scoreh, 5), *np.round(best, 3), flush=True
    )


def sweep(d, c):
    print("default", 0, end=" ")
    grade(d, c, d.guess, d.prob, "print")
    for k in ["mean", "entropy", "logmat", "sum", "score", "sq"]:
        for deep in [0, 0.6] if k != "sq" else [0]:
            adj = lift(d, deep, k)
            for w in (
                [0.075, -0.075, 0.2, -0.2, 0.4]
                if k in ["score", "sum", "entropy", "logmat"]
                else [0.15, -0.15, 0.4, -0.4, 0.7]
            ):
                t, p = variant(d, d.z["score"] + w * adj)
                print(k, deep, w, end=" ")
                grade(d, c, t, p, "print")


if __name__ == "__main__":
    d = Data("cstep", "steps16", "f248320_4")
    sweep(d, clock("cstep"))

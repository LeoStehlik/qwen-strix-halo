from stepfit import *


def tree(d, alpha=0.0, power=1.0, margin=1.0, temp=1.0, mode=0):
    # Full normalized probability over all transitions, best-first traversal
    # Keep a mass bound for missing proposals. Fit on independent training cases.
    n = len(d.z)
    out = []
    for l in range(0, n, 2048):
        r = min(n, l + 2048)
        z = d.z[l:r]
        scores = z["score"].astype(float)
        if alpha:
            scores[:, 0] += alpha * z["val"][:, 0]
            scores[:, 1:].reshape(-1, 6, 16, 16)[:] += alpha * z["val"][:, 1:, None, :]
        v = np.exp((scores - scores.max(axis=-1, keepdims=True)) * temp)
        p = v / v.sum(axis=-1, keepdims=True)
        p = np.power(p, power)
        if margin != 1:
            if mode == 1:
                p /= 1 + (margin - 1) * (1 - p.max(axis=-1, keepdims=True))
            else:
                p /= 1 + (margin - 1) * (1 - p)
        conf = np.zeros((r - l, 8, 16))
        hit = np.zeros((r - l, 8), bool)
        hit[:, 0] = True
        group = np.zeros((r - l, 8), int)
        branch = np.zeros_like(group)
        cum = np.zeros_like(group, dtype=float)
        cum[:, 0] = 1
        depth = np.zeros_like(group)
        t = np.arange(r - l)
        conf[:, 0] = p[:, 0]
        for k in range(1, 8):
            ix = conf[:, :k].reshape(len(t), -1).argmax(axis=1)
            parent, child = ix // 16, ix % 16
            step = depth[t, parent]
            pr = conf[t, parent, child]
            cum[:, k] = pr
            hit[:, k] = hit[t, parent] & (z["tok"][t, step, child] == d.truth[l:r][t, step])
            group[:, k] = parent
            branch[:, k] = child
            depth[:, k] = step + 1
            conf[t, parent, child] = 0
            if k < 7:
                conf[:, k] = pr[:, None] * p[t, 1 + step * 16 + child]
        out.append((cum, hit.cumsum(axis=1), group, depth))
    return tuple(np.concatenate(v) for v in zip(*out))


def trial(d, C0, t, price=0.043, time_penalty=0, steps=None):
    reach, hits, parent, level = t
    bonus = reach.cumsum(1)
    extra = np.maximum.accumulate(parent != np.maximum(0, np.arange(8) - 1), axis=1)
    c = C0[None, :] + time_penalty * extra
    index = (bonus - c * price).argmax(axis=1)
    idx = np.arange(len(reach))
    data = hits[idx, index]
    if steps is not None:
        assert steps.shape == data.shape
    z = np.zeros((2, 6))
    for name, l, u in d.k:
        i = l
        num = 0
        lat = 0
        tree = 0
        diff = 0
        while i < u:
            count = min(int(data[i]), u - i)
            j = index[i]
            num += 1
            lat += c[i, j]
            tree += extra[i, j]
            diff += max(0, count - min(j + 1, 1 + d.hit[i]))
            i += count
        z[int(d.held[l])] += [num, tree, lat, u - l, diff, 1]
    return z[:, 3] * 1e3 / z[:, 2], z


def run(d, C0):
    print("price", C0)
    for s in [0.35, 0.55, 0.6, 0.65, 0.7, "max"]:
        print(s, simulate(d, C0, rule=s).round(2))
    print(
        "power,margin,temperature | projected throughput no cost | use | relative gain | slowdown for 3 ms | projected throughput cost"
    )
    for power, margin, temp in [
        (1, 1, 1),
        (1, 1.5, 1),
        (1, 2.0, 1),
        (1, 2.5, 1),
        (1, 3, 1),
        (1.6, 1, 1),
        (2, 1, 1),
        (2.5, 1, 1),
        (1, 2.5, 0.9),
        (1, 2.5, 1.1),
        (1, 2.5, 1.5),
    ]:
        t = tree(d, power=power, margin=margin, temp=temp)
        rate, z = trial(d, C0, t)
        rate2, z2 = trial(d, C0, t, time_penalty=3)
        print(
            power,
            margin,
            temp,
            rate.round(2),
            (100 * z[:, 1] / z[:, 0]).round(1),
            (100 * z[:, 4] / z[:, 3]).round(2),
            (rate - rate2).round(2),
            rate2.round(2),
        )


def stat(d):
    z = d.z
    ids = np.arange(len(z))
    scores = z["score"][:, 0].astype(float)
    j = np.argsort(-scores, axis=1)
    rank = np.where(z["tok"][:, 0] == d.truth[:, 0:1], np.argsort(j, axis=1), 16).min(axis=1)
    for lo in range(10):
        m = (d.prob[:, 0] >= lo * 0.1) & (d.prob[:, 0] < (lo + 1) * 0.1)
        if not np.any(m):
            continue
        print(lo, int(m.sum()), (100 * np.bincount(rank[m], minlength=17)[:4] / m.sum()).round(1))


if __name__ == "__main__":
    d = Data(*sys.argv[1:])
    stat(d)
    run(d, np.array([48, 55, 61, 68, 75, 81, 89, 96], float))

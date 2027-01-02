"""Use the previously verified anchor to re-index the previous selector.
Only adjust the next candidate within its current original top-16 set.
There are never any lookaheads into future positions in the selector.
"""

from blend29 import *


def prior(d, back):
    idx = np.arange(len(d.pos))
    z = d.z
    # back is the distance from the *last* draft call. Only within a response.
    prev = np.maximum(idx - back, 0)
    ids = z["tok"][prev, back - 1]
    match = ids == z["h"][:, 3, None]
    pos = 1 + (back - 1) * 16 + match.argmax(axis=1)
    mask = (d.pos >= back) & match.any(axis=1)
    val = z["score"][prev, pos].astype("d")
    lookup = z["tok"][prev, back, None, :] == z["tok"][:, 0, :, None]
    floor = val.min(axis=1) - 0.5
    other = np.where(lookup.any(axis=2), val[idx[:, None], lookup.argmax(axis=2)], floor[:, None])
    # An uncovered alternative should only be charged up to 3 logits.
    other = np.maximum(-3.0, other - val.max(axis=1, keepdims=True))
    other[~mask] = 0.0
    return other


def proposal(d, a, v):
    # Change just the anchor-to-next-position logits, refreshing later predecessor choices.
    z = d.z
    n = len(z)
    rows = np.arange(n)
    j = np.zeros(n, dtype=int)
    t = np.empty((n, 7), dtype=int)
    pk = np.empty((n, 7))
    for i in range(7):
        p = z["score"][rows, j].astype(float)
        if i == 0:
            p += v * a
        k = p.argmax(axis=1)
        t[:, i] = z["tok"][rows, i, k]
        pk[:, i] = 1 / np.exp(p - p.max(axis=1)[:, None]).sum(axis=1)
        j = 1 + i * 16 + k
    return on_target(t, d.truth), pk, t[:, 0]


def price(d, c, answers):
    cost = []
    for hit, pk, t in answers:
        probs = np.cumprod(fitted(pk), axis=1)
        cost.append((hit, np.c_[np.ones(len(hit)), 1 + np.cumsum(probs, axis=1)], t))
    overall = np.zeros((4, 7))
    for tag, l, u in d.k:
        made, time = 16, 380
        t = n = change = succ = good = 0
        idx = l
        back = 0
        while idx < u:
            hit, earn, guess = cost[back if back < 7 else 0]
            rate = min(0.072, max(0.023, made / time))
            w = (earn[idx] - rate * c).argmax() + 1
            back = min(w, int(hit[idx]) + 1, u - idx)
            count = hit[idx] > 0
            change += guess[idx] != d.guess[idx, 0]
            good += int(count) - int(d.hit[idx] > 0)
            succ += count
            t += c[w - 1]
            n += 1
            idx += back
            made = 0.94 * made + back
            time = 0.94 * time + c[w - 1]
        split = 2 if tag.startswith("prose") else 3 if tag.startswith("code_") else int(d.held[l])
        overall[split] += [u - l, n, succ, change, good, t, 1]
    return overall


def run():
    d = [Data(src, z, "f248320_4") for src, z in [("cstep", "steps16"), ("dtaps", "steps1")]]
    c = clock("cstep")
    out = []
    for x in d:
        p = [prior(x, k) for k in range(1, 7)]
        origin = x.hit, x.prob, x.guess[:, 0]
        q = []
        for weight in [0, -0.2, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6]:
            q.append(
                price(x, c, [origin] + ([origin] * 6 if weight == 0 else [proposal(x, p0, weight) for p0 in p]))
            )
        out.append(np.array(q))
    print("weight | train/held/prose4/code4 | estimated tok/s, changed choices, delta correct on visited")
    # Keep the original 36 and 12 split and report the two longer prompts separately.
    for i, v in enumerate([0, -0.2, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6]):
        r = np.concatenate([out[0][i, :2], out[1][i, 2:]])
        print(v, "|", *[f"{x[0] * 1000 / x[5]:.3f} {x[3]:.0f} {x[4]:+.0f} |" for x in r])


if __name__ == "__main__":
    run()

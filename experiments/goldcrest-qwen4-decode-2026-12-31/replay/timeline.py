from clr import *


def selected(p):
    e = rows(p)
    u = p.name.startswith("u")
    mark = "^EmbedKernel$" if u else "^embed_rows_kernel$"
    bk = find(e, mark)
    # Locate the 19 post-first generation steps. Drop the last incomplete
    # interval and any separate one-token spacer requests on Goldcrest.
    a = bk[-20:-1] if u else bk[-22:-3]
    return e, a


def stats(e, a):
    from collections import Counter

    T = []
    cnt = Counter()
    ns = Counter()
    for i, j in zip(a, a[1:]):
        lo, hi = e[i][0], e[j][0]
        occupied = total = 0
        last = lo
        n = 0
        qs = set()
        for t, d, f, q, z, _ in e[max(i - 40, 0) : j]:
            if (
                t + d <= lo
                or t >= hi
                or ("Barrier" in f or f.startswith(("Fill", "Copy", "__amd_rocclr")))
            ):
                continue
            n += 1
            qs.add(q)
            x = max(lo, t)
            y = min(hi, t + d)
            occupied += max(y - max(last, x), 0)
            last = max(last, y)
            total += y - x
            cnt[f] += 1
            ns[f] += y - x
        T.append(
            [
                n,
                len(qs),
                (hi - lo) / 1e3,
                total / 1e3,
                occupied / 1e3,
                (total - occupied) / 1e3,
                (hi - lo - occupied) / 1e3,
            ]
        )
    return T, cnt, ns


if __name__ == "__main__":
    for d in sys.argv[1:]:
        e, a = selected(Path(d))
        t, c, n = stats(e, a)
        print(d, len(a), [j - i for i, j in zip(a, a[1:])])
        print(
            "kernels queues time sum occupied overlap gap",
            *(round(S.mean(v), 3) for v in zip(*t)),
        )
        print([(k, round(v / (len(t) * 1000), 2)) for k, v in n.most_common(5)])

from pathlib import Path
import json, sys, numpy as np, collections


def parse(src):
    file = Path(src) / "trace"
    positions = []
    req = []
    for l in file.read_text().splitlines():
        if l.startswith("# request"):
            req = []
            positions.append(req)
        if l.startswith("R "):
            seg = l.split(" |")
            if len(seg) != 5:
                continue
            _, p, t, a, s, ms, k, ok = seg[0].split()
            probs = list(map(float, seg[1].split()))
            guesses = list(map(int, seg[2].split()))
            out = list(map(int, seg[-1].split()))
            req.append(
                dict(p=int(p), w=int(t), a=int(a), s=int(s), ms=float(ms), pp=probs, gg=guesses, ids=out)
            )
    return positions


def examples(groups):
    examples = []
    for ri, g in enumerate(groups):
        if len(g) < 3:
            continue
        outputs = {z["p"] + k: t for z in g for k, t in enumerate(z["ids"])}
        for z in g:
            if not z["s"] and z["p"] + 6 in outputs and len(z["pp"]) == 7:
                score = 0
                for i, gg in enumerate(z["gg"]):
                    if gg != outputs.get(z["p"] + i):
                        break
                    score += 1
                examples.append(dict(**z, n=score, idx=ri))
    return examples


if __name__ == "__main__":
    for src in sys.argv[1:]:
        print(src)
        data = parse(src)
        rr = examples(data[2:])
        print(len(data), len(rr))
        w = np.array([r["w"] for r in rr])
        n = np.array([r["n"] for r in rr])
        ms = np.array([r["ms"] for r in rr])
        p = np.array([r["pp"] for r in rr])
        print(
            "mean width",
            w.mean(),
            "acc",
            np.minimum(n, w - 1).sum() / (w - 1).sum(),
            "reject",
            np.mean(n == 0),
            "mismatch",
            sum(r["a"] != min(r["w"] - 1, r["n"]) for r in rr),
        )
        cost = np.array([np.median(ms[w == i]) for i in range(1, 9)])
        print("counts", np.bincount(w), "cost", cost.round(2))
        for q in [
            0.7,
            0.5,
            0.4,
            0.35,
            0.3,
            0.25,
            0.225,
            0.2,
            0.17,
            0.15,
            0.125,
            0.1,
            0.075,
            0.05,
            0.025,
            0.01,
            0.005,
            0.001,
            0,
        ]:
            t = (p.cumprod(axis=1) >= q).sum(axis=1)
            print(
                q,
                round(t.mean() + 1, 3),
                round(np.minimum(n, t).mean() + 1, 3),
                round((np.minimum(t, n) + 1).sum() * 1e3 / cost[t].sum(), 3),
            )

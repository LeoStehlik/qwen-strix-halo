from diag import *
from width import parse


def compare(name, source="dtaps"):
    h = load(Path("runs") / source)["h"]
    r = parse("runs/" + source)
    expected = []
    pairs = []
    for group in r:
        answers = {a["p"] + k: t for a in group for k, t in enumerate(a["ids"])}
        for z in group:
            p = z["p"]
            a = [answers.get(p + j, -1) for j in range(7)]
            assert p == h[len(expected), 1]
            expected.append(a)
            pairs.append((len(group) >= 10, z["s"] == 0, a[-1] != -1))
    truth = np.array(expected)
    valid = np.all(pairs, axis=1)
    for d in sorted((Path("runs") / name).glob("*-*")):
        if not (d / "results").exists():
            continue
        rows = np.fromfile(d / "results", np.dtype([("t", "<i4", 7), ("p", "<f4", 7)]))
        if len(rows) != len(h):
            continue
        ids = rows["t"]
        hit = np.cumprod(ids == truth, axis=1)
        chosen = rows["p"].cumprod(axis=1) >= 0.6
        print(
            d.name,
            int(valid.sum()),
            int(hit[valid].sum()),
            int((hit * chosen)[valid].sum()),
            int(chosen[valid].sum()),
            int(hit[valid, 0].sum()),
        )


if __name__ == "__main__":
    compare(*sys.argv[1:])

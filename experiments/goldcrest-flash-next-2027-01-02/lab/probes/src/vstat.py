from blend29 import *


def analyze(old="cstep", reference="steps16", candidate="v30t"):
    c = clock("cstep")
    base = Data(old, reference, "f248320_4")
    for tag, d in [("second", base)] + [
        (tag.name, Data(old, candidate, tag.name))
        for tag in sorted(Path("runs", candidate).iterdir())
        if (tag / "results").exists()
    ]:
        r, more = simulate(d, c, fitted(d.prob), "rolling", details=True)

        def sumr(m):
            return [int(m.sum()), int((d.hit[m] > 0).sum()), int(d.hit[m].sum())]

        print(tag, *sumr(d.train), *sumr(d.held), *r.round(4))
        for j, (k, l, u) in enumerate(d.k):
            if k.startswith(("prose", "code", "tools", "chat")):
                print(k, *sumr((d.tag == k)), round(more[j][4], 4))


if __name__ == "__main__":
    analyze(*sys.argv[1:])

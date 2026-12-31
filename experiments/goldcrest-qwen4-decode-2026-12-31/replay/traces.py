import collections as c
import json
import sys
from pathlib import Path


def tracefile(f):
    allts = {}
    for line in (f / "trace").read_text().splitlines():
        if line.startswith("# request"):
            hdr = line.split()
            length = int(hdr[3])
            ls = allts[length] = []
            continue
        if not line.startswith("R "):
            continue
        z = line.split("|")
        head = z[0].split()
        ls.append(
            dict(
                pos=int(head[1]),
                width=int(head[2]),
                a=int(head[3]),
                lookup=int(head[4]),
                ms=float(head[5]),
                probs=list(map(float, z[1].split())),
                draft=list(map(int, z[2].split())),
                match=list(map(int, z[3].split())),
                ids=list(map(int, z[4].split())),
            )
        )
    return allts


def report(f):
    d = tracefile(f)
    for r in map(json.loads, (f / "data.jsonl").read_text().splitlines()[1:]):
        t = d.get(r["inputs"], [])
        if not t:
            continue
        ids = sum((a["ids"] for a in t), [])
        cns = r["ids"][1:]
        total_ms = sum(a["ms"] for a in t)
        print(
            f.name,
            r["case"],
            f"{r['decode_tps']:.1f}",
            len(t),
            round(len(cns) / len(t), 2),
            round(r["decode_wall"] * 1000 / len(t), 2),
            round(r["decode_wall"] * 1000 - total_ms, 1),
            len(ids),
            ids[: len(cns)] == cns,
            dict(sorted(c.Counter(a["width"] for a in t).items())),
            sum(a["lookup"] for a in t),
            sum(a["probs"][0] < 0.5 for a in t),
            sum(a["a"] for a in t),
        )


if __name__ == "__main__":
    for p in sys.argv[1:]:
        report(Path(p))

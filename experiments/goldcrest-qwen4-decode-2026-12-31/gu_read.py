"""Read the gate/up launch sweep. Timings are microseconds per layer."""

import json
import sys
from pathlib import Path
from statistics import median


def parse(src):
    arms = []
    digest = None
    for line in src.read_text().splitlines():
        p = line.split()
        if len(p) == 1:
            rows = []
            arms.append({"arm": p[0], "rows": rows})
        elif p[0] == "sha256":
            digest = p[1]
        else:
            assert len(p) == 10, line
            w, c, n = map(int, p[:3])
            rows.append(dict(width=w, group=c, groups=n, us=list(map(float, p[3:]))))
    names = ["reference"] + ["gu" + str(i) for i in [1, 2, 3, 4, 5, 5, 4, 3, 2, 1, 0]]
    assert [a["arm"] for a in arms] == names
    assert len(digest) == 64
    d = {}
    for arm in arms:
        key = arm["arm"][-1] if arm["arm"] != "reference" else "0"
        assert len(arm["rows"]) == 22
        for row in arm["rows"]:
            shape = f"{row['width']}-{row['group']}"
            d.setdefault(shape, {}).setdefault(key, []).extend(row["us"])
    assert len(d) == 22
    assert all(len(sl) == 14 for r in d.values() for sl in r.values())
    return dict(
        output_hash=digest,
        arms=arms,
        medians={k: {i: median(u) for i, u in v.items()} for k, v in d.items()},
    )


if __name__ == "__main__":
    print(json.dumps(parse(Path(sys.argv[1])), indent=2))

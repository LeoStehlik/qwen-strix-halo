"""Audit lookup paths, retaining the difference on a separate cold-process replay."""

import json
from pathlib import Path

from margins import compare, inspect

root = Path("deliver")
rs = list(map(json.loads, (root / "local.jsonl").read_text().splitlines()))
a = {(r["run"], r["case"]): r for r in rs}


def schedule(r):
    t = 1
    for j, (w, b) in enumerate(zip(r["widths"], r["kept"])):
        yield [t, w, b, j in r["lookup"]]
        t += b + 1


def check(capture, ref, name, require_output):
    x, y = (a[run, name] for run in (ref, capture))
    sa = list(schedule(x))
    sb = list(schedule(y))
    assert x["input_sha256"] == y["input_sha256"]
    same = x["ids_sha256"] == y["ids_sha256"]
    if require_output:
        assert same
    i = next((k for k in range(min(len(sa), len(sb))) if sa[k] != sb[k]), None)
    if i == None:
        assert sa == sb
    return dict(
        run=capture,
        ref=ref,
        case=name,
        output_identical=same,
        identical=i is None,
        change=None if i is None else [sa[i], sb[i]],
    )


names = ["ar", "mtp", "df8"]
diff = [
    check(m + "-m-dump", m + "-A", key, True)
    for m in names
    for key in [
        "prose_4k",
        "code_4k",
        "prose_32k",
        "code_32k",
        "prose_128k",
        "code_128k",
    ]
]
if Path("runs/remargin/restored").is_file():
    sets = {}
    key = "code_128k"
    for arm in names:
        test = Path("runs/margins") / (arm + "-m-dump")
        sets[test.name] = {key: inspect(test, Path("runs/gold1") / (arm + "-A"))[key]}
        if arm == "ar":
            continue
        # The two extra worker runs are independent observations. Check every
        # committed token against the fresh score stream, including when it diverges.
        test = Path("runs/remargin") / (arm + "-mm-dump")
        diff.append(check(test.name, arm + "-A", key, False))
        sets[test.name] = {key: inspect(test, test)[key]}
    more = compare(sets)
    Path("deliver/extra-margin.json").write_text(json.dumps(more, indent=2) + "\n")
    print(
        [
            (
                x["left"],
                x["right"],
                x["prefix"],
                [(s["width"], s["margin"]) for s in x.get("scores", [])],
            )
            for x in more
            if "-mm-" in x["right"] and x["left"][:3] == x["right"][:3]
        ]
    )
Path("deliver/paths.json").write_text(json.dumps(diff, indent=2) + "\n")
print([x for x in diff if not x["identical"]])

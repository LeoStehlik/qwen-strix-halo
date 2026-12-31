"""Recompute the target-only patch results without a GPU or a numerical library."""

import json
import sys
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parent))
import report as R


def kernels():
    file = R.root / "mark.txt"
    runs = []
    for line in file.read_text().splitlines():
        p = line.split()
        if len(p) == 1:
            block = dict(label=p[0], cases={})
            runs.append(block)
            continue
        if p[0] == "sha256":
            block["sha256"] = p[1]
            continue
        assert p[0].isdigit() and len(p) in (8, 10), line
        key = "-".join(p[:-7])
        t = list(map(float, p[-7:]))
        assert key not in block["cases"] and min(t) > 0
        block["cases"][key] = median(t)
    out = {}
    for name, i in [("hc", 0), ("gu", 5)]:
        grp = runs[i : i + 5]
        assert [x["label"] for x in grp] == [
            "reference-" + name,
            name + "0",
            name + "1",
            name + "1",
            name + "0",
        ]
        assert len(grp[0]["cases"]) == (8 if name == "hc" else 22)
        assert all(g["cases"].keys() == grp[0]["cases"].keys() for g in grp)
        out[name] = dict(reference_digest=grp[0]["sha256"], by_shape={})
        for key in grp[0]["cases"]:
            vals = [d["cases"][key] for d in grp]
            off = median((vals[1], vals[4]))
            on = median((vals[2], vals[3]))
            out[name]["by_shape"][key] = dict(
                median_us=vals,
                off=off,
                on=on,
                saved=off - on,
                pct_less=100 * (1 - on / off),
            )
    assert len(runs) == 10
    return R.scaled(out)


def bucket(pairs):
    if not pairs:
        return None
    ctrl, trial = zip(*pairs)
    a = R.pooled(ctrl)
    b = R.pooled(trial)
    scores = [median(map(R.rate, rows)) for rows in R.groups(ctrl).values()]
    trscores = [median(map(R.rate, rows)) for rows in R.groups(trial).values()]
    return dict(
        pairs=len(pairs),
        pairs_faster=sum(x["decode_s"] > y["decode_s"] for x, y in pairs),
        control_s=R.seconds(ctrl),
        trial_s=R.seconds(trial),
        saved_s=R.seconds(ctrl) - R.seconds(trial),
        control_rate=a,
        trial_rate=b,
        pct_rate=100 * (b / a - 1),
        control_median=median(scores),
        trial_median=median(trscores),
        same_ids=sum(same_ids(x, y) for x, y in pairs),
        same_work=sum(same_work(x, y) for x, y in pairs),
        changed_counts=sum(x["rounds"] != y["rounds"] for x, y in pairs),
    )


def same_ids(x, y):
    return x["ids_sha256"] == y["ids_sha256"]


def same_work(x, y):
    return (
        same_ids(x, y)
        and x["widths"] == y["widths"]
        and x["kept"] == y["kept"]
        and x["lookup"] == y["lookup"]
    )


def collate(rows, key="paired-order.txt", cases=R.six):
    result = {}
    arm = []
    lines = (R.root / key).read_text().splitlines()
    for line in lines:
        names = sorted(line.split())
        assert len(names) == 2
        arm.append(names)
    lookup = {(r["run"], r["case"]): r for r in rows}
    for model in ["ar", "mtp", "df8"]:
        groups = {}
        details = []
        for a, b in arm:
            if a.split("-")[0] != model:
                continue
            block = a.split("-")[1]
            assert block not in groups
            pairs = []
            for name in cases:
                x, y = lookup[a, name], lookup[b, name]
                assert (
                    x["input_sha256"] == y["input_sha256"]
                    and not x["cached"]
                    and not y["cached"]
                )
                if cases == R.six:
                    assert x["output"] == y["output"] == 128
                details.append(
                    dict(
                        block=block,
                        case=name,
                        output=[x["output"], y["output"]],
                        same_ids=same_ids(x, y),
                        same_schedule=same_work(x, y),
                        delta_ms=1000 * (x["decode_s"] - y["decode_s"]),
                    )
                )
                pairs.append((x, y))
            groups[block] = pairs
        all_pairs = sum(groups.values(), [])
        stable = [(x, y) for x, y in all_pairs if same_work(x, y)]
        result[model] = dict(
            pooled=bucket(all_pairs),
            paired_same_work=bucket(stable),
            blocks={k: bucket(v) for k, v in groups.items()},
            by_case={
                name: bucket([(x, y) for x, y in all_pairs if x["case"] == name])
                for name in cases
            },
            details=details,
        )
    return R.scaled(result)


if __name__ == "__main__":
    if "kernels" in sys.argv:
        data = kernels()
    elif "refined" in sys.argv:
        data = collate(R.lines("local.jsonl"), "refined-order.txt")
    elif "fresh" in sys.argv:
        data = collate(R.lines("local.jsonl"), "fresh-order.txt", R.probes)
    else:
        data = collate(R.lines("local.jsonl"))
    print(json.dumps(data, indent=2))

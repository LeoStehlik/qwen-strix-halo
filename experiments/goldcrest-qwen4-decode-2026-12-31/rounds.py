"""Measure elapsed time at each width on reply pairs with the same recorded proposals."""

import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parent))
import decode_compare as dc
import report as R


def group(items):
    assert items
    a, b = zip(*items)
    delta = [x - y for x, y in items]
    return dict(
        count=len(delta),
        faster=sum(x > 0 for x in delta),
        release_ms=sum(a) / 1000,
        candidate_ms=sum(b) / 1000,
        saved_ms=sum(delta) / 1000,
        median_saved_ms=median(delta) / 1000,
        mean_saved_ms=sum(delta) / (1000 * len(delta)),
    )


def analyse(data, order):
    selections = defaultdict(list)
    for line in (R.root / order).read_text().splitlines():
        a, b = sorted(line.split())
        mode = a.split("-")[0]
        for c in R.six:
            x, y = data[a, c], data[b, c]
            assert x["n"] == y["n"] and x["input_sha256"] == y["input_sha256"]
            for row in (x, y):
                assert re.fullmatch("[a-f0-9]{64}", row["recorded_path_sha256"])
            if (
                dc.same_work(x, y)
                and x["recorded_path_sha256"] == y["recorded_path_sha256"]
            ):
                selections[mode].append((x, y))
    result = {}
    for mode, cases in selections.items():
        widths = defaultdict(list)
        for x, y in cases:
            for w, a, b in zip(x["widths"], x["round_us"], y["round_us"], strict=True):
                widths[w].append((a, b))
        total = group(sum(widths.values(), []))
        client = 1000 * sum(x["decode_s"] - y["decode_s"] for x, y in cases)
        assert total["count"] == sum(x["rounds"] for x, y in cases)
        result[mode] = dict(
            same_path=len(cases),
            by_width={str(k): group(v) for k, v in sorted(widths.items())},
            windows=total,
            client_saved_ms=client,
            outside_rounds_ms=client - total["saved_ms"],
            cases=[[x["run"], x["case"]] for x, y in cases],
        )
    return R.scaled(result)


def calc(rows):
    return {
        k: analyse(rows, f)
        for k, f in [("three", "paired-order.txt"), ("five", "refined-order.txt")]
    }


if __name__ == "__main__":
    rows = {
        (r["run"], r["case"]): r
        for r in map(json.loads, (R.root / "local.jsonl").read_text().splitlines())
    }
    print(json.dumps(calc(rows), indent=2))

"""Follow-up screens for overlap at a fixed PLE setting."""

import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

root = Path(__file__).absolute().parent
sys.path.insert(0, str(root))
import concurrency as cc
import decode_compare as dc
import report as R


def activity():
    data = []
    for f in sorted((root / "branches").glob("*.json.gz")):
        d = json.loads(gzip.decompress(f.read_bytes()))
        names = d["symbols"]
        for case in d["cases"]:
            w = case["windows"][0]
            spans = [
                (a, b, names[i])
                for a, b, tag, i in w["events"]
                if tag in ("body", "head")
            ]
            start = min(
                a for a, b, n in spans if n.startswith(("gr_down_q8_", "halo_q8_dn_"))
            )
            cur = cc.sweep(spans, start, w["ns"])
            group = d["run"]
            assert w["width"] == 3
            data.append(
                dict(
                    run=group,
                    case=case["case"],
                    prefetch_count=sum(
                        n == "halo_q8_touch_kernel" for a, b, n in spans
                    ),
                    **cur,
                )
            )
    return data


def calc():
    rows = {
        (r["run"], r["case"]): r
        for r in R.lines("local.jsonl")
        if r["batch"] == "screen3"
    }
    conf = R.load("launch.json")
    pairs = defaultdict(list)
    info = []
    incomplete = []
    for line in (root / "queue-order.txt").read_text().splitlines():
        names = line.split()
        m, k = names[0].split("-")[:2]
        ahead = k == "V3"
        test = "ahead" if ahead else "fork"
        (alt,) = [n for n in names if "-add" + test + "ple-" in n]
        (base,) = [n for n in names if n != alt]
        if any((n, c) not in rows for n in names for c in ("prose_4k", "code_4k")):
            incomplete.append(line)
            continue
        a, b = conf[base], conf[alt]
        assert a["options"] == b["options"] and a["binary"] == b["binary"]
        s = a["settings"].copy()
        assert s["STRATA_VERIFY_EARLY_PLE_FLAG"] == "1"
        if ahead:
            s.update(
                GOLDCREST_READ_AHEAD="7",
                GOLDCREST_AHEAD_KIB="12288",
                GOLDCREST_AHEAD_BLOCKS="16",
            )
        else:
            assert s["STRATA_SH_STREAM"] == "0"
            s["STRATA_SH_STREAM"] = "1"
        assert s == b["settings"]
        for c in ("prose_4k", "code_4k"):
            x, y = rows[base, c], rows[alt, c]
            assert (
                x["input_sha256"] == y["input_sha256"]
                and x["output"] == y["output"] == 128
            )
            assert not x["cached"] and not y["cached"]
            pairs[test + "-" + m].append((x, y))
            info.append(
                dict(
                    case=c,
                    control=base,
                    other=alt,
                    normal=R.rate(x),
                    trial=R.rate(y),
                    same_ids=dc.same_ids(x, y),
                    same_schedule=dc.same_work(x, y),
                )
            )

    def reduce(p):
        z = [(x, y) for x, y in p if dc.same_work(x, y)]
        return dict(pooled=dc.bucket(p), stable=dc.bucket(z))

    out = {k: reduce(v) for k, v in sorted(pairs.items())}
    return R.scaled(
        dict(results=out, comparisons=info, traces=activity(), incomplete=incomplete)
    )


if __name__ == "__main__":
    print(json.dumps(calc(), indent=2))

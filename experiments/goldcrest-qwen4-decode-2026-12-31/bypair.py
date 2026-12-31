"""Match full first-window proposals to their ordinary controls for the same prompts."""

import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

root = Path(__file__).absolute().parent
sys.path.insert(0, str(root))
import shapes


def paired(rows, labels=("goldcrest", "gufo")):
    shards = {}
    result = defaultdict(list)
    excluded = {}
    for r in rows:
        w = r["width"]
        g = r["g"]
        u = r["u"]
        reason = []
        if u["observed"] != w or g["observed"] != w:
            reason.append("width")
        if g["accepted"] != w - 1 or u["accepted"] != w - 1:
            reason.append("accepted")
        if w > 1 and any(z["rounds"] != 1 for z in (g, u) if "rounds" in z):
            reason.append("rounds")
        if g["ids"][:w] != u["ids"][:w] or len(u["ids"]) < w:
            reason.append("tokens")
        if reason:
            excluded[(r["block"], r["case"], w)] = reason
        for who, cell in zip(labels, (g, u)):
            name = cell["run"]
            if name not in shards:
                fp = root / "controlled" / (name + ".json.gz")
                data = json.loads(gzip.decompress(fp.read_bytes()))
                spans = {}
                # Exclude first-window draft setup, firmware queues and the embedding
                # before the first target HC in both engines. Still include all costs,
                # including gaps, from the first mixer to the final vocabulary output.
                for q in data["cases"]:
                    w0 = q["windows"][0]
                    candidates = [
                        a
                        for a, b, k, f in w0["events"]
                        if k == "body"
                        and data["symbols"][f].startswith(
                            (
                                "gr_down_q8_",
                                "halo_q8_dn_",
                                "HcMixQ8FusedKernel",
                                "qwen4exp_q8_hc_down_kernel",
                            )
                        )
                    ]
                    assert candidates
                    spans[q["case"]] = (w0["ns"] - min(candidates)) * 1e-6
                shards[name] = {
                    t["case"]: dict(t, from_hc_ms=spans[t["case"]])
                    for t in shapes.extract(fp)
                }
            t = shards[name][r["case"]]
            assert t["j"] == 0 and t["width"] == cell["observed"]
            if reason:
                continue
            assert t["width"] == w
            result[who, str(w)].append(t)
    return result, excluded


def compute():
    rows = json.loads((root / "matched.json").read_text())
    result, excluded = paired(rows)
    v = dict(
        pairs=len(rows),
        excluded=[
            dict(block=x, case=c, width=w, why=why)
            for (x, c, w), why in excluded.items()
        ],
        groups={},
    )
    for (who, w), events in result.items():
        g = v["groups"].setdefault(w, {})
        g[who] = shapes.segment(events)
        g[who]["target_ms"] = dict(
            mean=mean(t["from_hc_ms"] for t in events),
            median=median(t["from_hc_ms"] for t in events),
            each=[
                dict(block=t["run"].split("-")[1], case=t["case"], ms=t["from_hc_ms"])
                for t in events
            ],
        )
        g[who]["median_ms_by_scope"] = {
            k: median(r["cover"].get(k, 0) for r in events) * 1e-6
            for k in sorted({k for r in events for k in r["cover"]})
        }
        g[who]["mean_by_order"] = {
            block: mean(q["ns"] for q in events if "-" + block + "-" in q["run"]) * 1e-6
            for block in ["x1", "x2"]
            if any("-" + block + "-" in q["run"] for q in events)
        }
    return v


if __name__ == "__main__":
    print(json.dumps(compute(), sort_keys=True, indent=2))

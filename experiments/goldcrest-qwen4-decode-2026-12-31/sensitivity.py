"""Recompute the observed savings with and without slow or different-work pairs."""

import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

root = Path(__file__).absolute().parent
sys.path.insert(0, str(root))
import decode_compare as dc
import report as R


def risk(rows):
    if not rows:
        return None
    ctrl, trial = zip(*rows)
    d = [x["decode_s"] - y["decode_s"] for x, y in rows]
    return dict(
        n=len(ctrl),
        gain_pct=100 * (R.pooled(trial) / R.pooled(ctrl) - 1),
        faster=sum(t > 0 for t in d),
        median_saved_ms=median(d) * 1000,
        mean_saved_ms=mean(d) * 1000,
        head_start_s=mean(x["first_s"] - y["first_s"] for x, y in rows),
        saved_s=sum(d),
        control=R.pooled(ctrl),
        candidate=R.pooled(trial),
    )


def calc():
    out = {}
    base = R.load("series.json")
    rows = {(r["run"], r["case"]): r for r in R.lines("local.jsonl")}
    pauses = {(r["run"], r["inputs"]) for r in R.load("pauses.json")}
    path = root / "sensors.jsonl.gz"
    with gzip.open(path) as f:
        samples = [json.loads(line) for line in f]
    for title, batch in (("paired", "contender"), ("refined", "panel2")):
        data = defaultdict(list)
        for t in (root / (title + "-order.txt")).read_text().splitlines():
            left, right = sorted(t.split())
            for key in R.six:
                if (right, key) not in rows:
                    break
                group = left.split("-")[0]
                x, y = rows[left, key], rows[right, key]
                assert (
                    x["batch"] == y["batch"] == batch
                    and x["output"] == y["output"] == 128
                )
                assert (
                    x["input_sha256"] == y["input_sha256"]
                    and not x["cached"]
                    and not y["cached"]
                )
                for r in x, y:
                    assert bool(r.get("request_pause_ms")) == (
                        (r["run"], r["n"]) in pauses
                    )
                data[group].append((x, y))
        if not data:
            continue
        selected = [v for v in samples if v["batch"] == batch]
        out[title] = dict(
            sampled=dict(
                samples=len(selected),
                peak_edge_c=max(v["edge_c"] for v in selected),
                min_available_gib=min(v["available_gib"] for v in selected),
                peak_swap_gib=max(v["swap_gib"] for v in selected),
                peak_gtt_gib=max(v["gtt_gib"] for v in selected),
            )
        )
        for key, pairs in sorted(data.items()):
            assert len(pairs) == (18 if title == "paired" else 12)
            clean = [
                (x, y)
                for x, y in pairs
                if not x.get("request_pause_ms") and not y.get("request_pause_ms")
            ]
            stable = [(x, y) for x, y in pairs if dc.same_work(x, y)]
            both = [z for z in clean if dc.same_work(*z)]
            control, trial = zip(*pairs)
            u = base["gufo-" + ("df" if key == "df8" else key)]
            other = [rows[name, c] for name in u for c in R.six]
            t = [762.0 / R.pooled(k) for k in (control, trial, other)]
            parts = {
                section: risk(
                    [(x, y) for x, y in pairs if x["case"].startswith(section + "_")]
                )
                for section in ("prose", "code")
            }
            per_case = {
                n: risk([(x, y) for x, y in pairs if x["case"] != n])["gain_pct"]
                for n in R.six
            }
            out[title][key] = dict(
                all=risk(pairs),
                no_notice=risk(clean),
                unchanged=risk(stable),
                unchanged_no_notice=risk(both),
                control_notices=len([x for x in control if x.get("request_pause_ms")]),
                candidate_notices=len([x for x in trial if x.get("request_pause_ms")]),
                by_genre=parts,
                omit_one_case_pct=per_case,
                six_request_s=dict(
                    control=t[0],
                    candidate=t[1],
                    gufo=t[2],
                    saved=t[0] - t[1],
                    gap_remaining=t[1] - t[2],
                    gap_closed_pct=100 * (t[0] - t[1]) / (t[0] - t[2]),
                ),
            )
    return R.scaled(out)


if __name__ == "__main__":
    print(json.dumps(calc(), indent=2))

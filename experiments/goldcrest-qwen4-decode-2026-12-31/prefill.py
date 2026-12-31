"""Recompute the elapsed and first-token comparisons, in seconds unless noted."""

import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

root = Path(__file__).absolute().parent


def obj(name):
    return json.loads((root / name).read_text())


def lines(name):
    return [json.loads(v) for v in (root / name).read_text().splitlines()]


def group(rs, k):
    d = defaultdict(list)
    for r in rs:
        d[r[k]].append(r)
    return d


def summary(rows):
    times = [r["first_s"] for r in rows]
    n = sum(r["n"] for r in rows)
    engines = [r["prefill_ms"] * 0.001 for r in rows]
    assert rows and all(not r["cached"] for r in rows)
    r = dict(
        reads=len(rows),
        engine_rate=n / sum(engines),
        client_rate=n / sum(times),
        engine_s=mean(engines),
        client_s=mean(times),
        mean_other_ms=mean((t - u) * 1e3 for t, u in zip(times, engines)),
        min_first=min(times),
        max_first=max(times),
        median_first=median(times),
        median_engine=median(engines),
    )
    if len({v["n"] for v in rows}) == 1:
        r["n"] = rows[0]["n"]
        r["median_client_rate"] = median(r["n"] / s for s in times)
        r["median_engine_rate"] = median(r["n"] / s for s in engines)
    return r


def panel(rs):
    d = {}
    for engine, rows in group(rs, "engine").items():
        z = d[engine] = {}
        for label, subset in group(rows, "mode").items():
            assert len(subset) == 18
            cases = {case: summary(sub) for case, sub in group(subset, "case").items()}
            assert len(cases) == 6 and all(v["reads"] == 3 for v in cases.values())
            z[label] = dict(
                cases=cases,
                total=summary(subset),
                median_client_rate=median(
                    v["median_client_rate"] for v in cases.values()
                ),
                median_engine_rate=median(
                    v["median_engine_rate"] for v in cases.values()
                ),
            )
        delta = z["delta"] = {}
        for k, a in z["mtp"]["cases"].items():
            b = z["df"]["cases"][k]
            assert a["n"] == b["n"]
            s = a["median_first"] - b["median_first"]
            h = a["median_engine"] - b["median_engine"]
            delta[k] = dict(
                n=a["n"],
                saved_ms=s * 1000,
                saved_engine_ms=h * 1000,
                us_per_token=s * 1e6 / a["n"],
                rate_gain=100 * (a["median_first"] / b["median_first"] - 1),
                outside_engine_ms=(s - h) * 1000,
            )
    return d


def match_input(r, op):
    a = op[r["case"]]
    assert (
        r["n"] == a["n"]
        and r["input_sha256"] == a["tokens"]
        and r["output_ids"] == a["expected"]
        and not r["cached"]
    )
    assert r["stop"] == "stop" and r["output"] == 4
    assert math.isclose(
        r["launch_to_first"],
        r["proc_ready"] + r["ready_to_write"] + r["first_s"],
        abs_tol=1e-6,
    )


def experiment(rows):
    op = obj("cold-inputs.json")
    result = {}
    assert len(rows) == 36
    assert len({r["run"] for r in rows}) == 18
    for r in rows:
        match_input(r, op)
    for mode, sub in group(rows, "mode").items():
        data = result[mode] = {}
        for key, rs in group(sub, "case").items():
            s = data[key] = summary(rs)
            fresh = [r for r in rs if not r["order"]]
            later = [r for r in rs if r["order"] == 1]
            assert len(rs) == 6 and len(fresh) == len(later) == 3
            s["fresh"] = dict(
                **summary(fresh),
                startup_s=mean(r["proc_ready"] for r in fresh),
                launch_to_first_s=mean(r["launch_to_first"] for r in fresh),
                median_launch_to_first_s=median(r["launch_to_first"] for r in fresh),
            )
            s["after_spacer"] = summary(later)
        data["startup_s"] = mean(r["proc_ready"] for r in sub if r["order"] == 0)
    # Matched by launch block, with long and short alternately first.
    for key in ("exact32768", "exact131072"):
        a, b = [
            [r for r in rows if r["case"] == key and r["mode"] == m]
            for m in ("mtp", "df")
        ]
        assert [r["run"].split("-")[1] for r in a] == [
            r["run"].split("-")[1] for r in b
        ]
        assert (
            [r["order"] for r in a]
            == [r["order"] for r in b]
            == ([0, 1, 0, 1, 0, 1] if key == "exact32768" else [1, 0, 1, 0, 1, 0])
        )
        first = [(x["first_s"] - y["first_s"]) * 1000 for x, y in zip(a, b)]
        result.setdefault("df_vs_mtp", {})[key] = dict(
            saved_first_ms=first,
            mean_ms=mean(first),
            median_ms=median(first),
            pooled_engine_gain_pct=100
            * (
                result["df"][key]["engine_rate"] / result["mtp"][key]["engine_rate"] - 1
            ),
        )
    return result


def paper(rows):
    op = obj("cold-inputs.json")
    result = {}
    for r in rows:
        match_input(r, op)
    assert len(rows) == 36
    for mode, sub in group(rows, "mode").items():
        at32 = [r for r in sub if r["n"] == 32768]
        groups = group(at32, "run")
        assert len(groups) == 2 and len(at32) == 6
        result[mode] = dict(
            **summary(at32),
            by_launch={run: summary(batch) for run, batch in groups.items()},
        )
    hist = obj("reference.json")
    result["previous"] = {
        str(n): len(batch) * n * 1000 / sum(r["ms"] for r in batch)
        for n, batch in group(hist, "n").items()
    }
    return result


def generate(rows):
    series = set(x for v in obj("series.json").values() for x in v)
    p = panel(
        [
            r
            for r in rows
            if r["run"] in series and r["batch"] in ("gold1", "gufo1", "repB", "repC")
        ]
        + lines("published.jsonl")
    )
    cold = [r for r in rows if r["batch"] in ("coldopen", "coldrepeat")]
    reps = [r for r in rows if r["batch"] == "papercheck"]
    return dict(
        panel=p,
        exact=experiment(cold) if cold else None,
        reproduction=paper(reps) if reps else None,
    )


if __name__ == "__main__":
    print(json.dumps(generate(lines("local.jsonl")), indent=2, sort_keys=True))

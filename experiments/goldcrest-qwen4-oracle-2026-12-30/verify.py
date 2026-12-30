"""Verify the machine results offline with a stock Python interpreter. No model or API keys."""

import hashlib
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import itertools

from stats import cases, counted, group, load, profiles

HERE = Path(__file__).resolve().parent


def check(d):
    assert d["end_id"] in [None, 248044, 248046]
    assert d["tokens"] == d["limit"] or d["end_id"] is not None
    assert d["tokens"] > 1 and d["inputs"] > 0
    assert 0 < d["context"] and d["inputs"] + d["tokens"] <= d["context"]
    assert (d["stop"] == "length") == (d["end_id"] is None)
    for k in ("token_sha256", "prompt_sha256"):
        assert re.fullmatch("[a-f0-9]{64}", d[k])
    assert d["prefill_n"] == d["inputs"] - 1 and d["prefill_ms"] > 0
    assert d["first_ms"] >= d["prefill_ms"]
    assert d["context"] in (32768, 262144)
    c = d["controller"]
    # Native pack uses one initial row to issue token 0. No second charge for that row.
    rows = list(counted(d))
    assert c["iterations"] == len(rows) + 1
    assert c["accepted"] == sum(a for w, a, s, ms, y in rows)
    assert c["offered"] == sum(w - 1 for w, a, s, ms, y in rows)
    assert all(
        1 <= w <= c["max_width"] <= (64 if d["extra"] else 16)
        and s in (0, 1)
        and 0 <= a < w
        for w, a, s, ms, y in rows
    )
    assert 0 <= d["decode_ms"] - sum(x[3] for x in rows) < d["process_s"] * 1000
    if d.get("lookup_cap"):
        assert d["mode"] == "mtp" and not d["fixed_mtp"] and d["widths"] == [3]
        assert c["max_width"] == d["lookup_cap"] == 16 and not d["extra"]
        assert d["follow"] == d["name"].endswith("-lookup16")
        assert all(w <= 3 or s for w, a, s, x, y in rows)
    if d["mode"] == "mtp":
        assert d["draft_ms"] > 0
        if d["fixed_mtp"]:
            assert d["widths"] in ([3], [7])
            if d["ramp"]:
                expected_width = 3
                for w, a, s, ms, y in rows:
                    assert w == expected_width and s == 0
                    expected_width = 3 if a < w - 1 else min(7, w + 1)
            else:
                assert all(w == d["widths"][0] and s == 0 for w, a, s, ms, y in rows)
        else:
            assert d["widths"] in ([3], [7])
    else:
        assert d["draft_ms"] is None
        assert all(w in d["widths"] and not s for w, a, s, ms, y in rows)
    if d["adaptive"]:
        from policy import cycle

        assert d["widths"] == cycle(d["tokens"], d["seed"], d["errors"], d["pattern"])
        assert d["follow"] and d["mode"] == "replay"
        tag = d["pattern"] or ""
        fast = tag.startswith("quick-") or tag.endswith("-quick")
        recent = []
        if (
            tag.startswith(("protect-", "phase-", "shift-"))
            or tag.endswith("-guard")
            or fast
        ):
            # Independent replay of the policy using the recorded history.
            prior_empty = False
            prior_seven = False
            prior_two_hit = False
            expected = 16
            for w, a, s, ms, y in rows:
                assert w == expected
                expected = 7
                if w == 16 and a + 1 >= 9:
                    expected = 16
                if (prior_seven or (fast and prior_two_hit)) and w == 7 and a == 6:
                    expected = 16
                prior_two_hit = w == 2 and a == 1
                if prior_empty and a == 0:
                    expected = 2
                recent = (recent + [(w, a)])[-4:]
                if (
                    tag in ("phase-escape", "shift-escape")
                    and len(recent) == 4
                    and recent[0] == recent[2] == (7, 6)
                    and all(ww == 7 and 0 < aa < 6 for ww, aa in recent[1::2])
                ):
                    expected = 16
                prior_empty = a == 0
                prior_seven = w == 7 and a == 6
        else:
            floor = 2 if d["pattern"] and d["pattern"].endswith("-reset2") else 5
            next_width = floor
            for w, a, s, ms, y in rows:
                assert w == next_width
                next_width = (
                    floor if a < w - 1 else {2: 5, 5: 7, 7: 12, 12: 16, 16: 16}[w]
                )
    if d["mode"] == "ref":
        assert all(w == 1 for w, a, s, ms, y in rows)
    if d["follow"]:
        assert 0 <= d["off_path"] <= d["tokens"]
        if d["hashes"]:
            assert (d["off_path"] == 0) == (
                d["model_argmax_sha256"] == d["token_sha256"]
            )
            assert (d["off_path"] == 0) == (d["first_disagreement"] is None)
    else:
        assert d["off_path"] is None
    if d["profile"]:
        by = profiles(d)
        assert set(by) == set(d["widths"]) | {1}
        for t, rec in by.items():
            assert 0 < rec["VRAM hits"] < rec["total"] and rec["head"] > 0
            # The pinned verify.cpp route_marginal_stats counters only exist through T=16.
            if t > 16:
                assert "new" not in rec and "distinct" not in rec
                continue
            assert len(rec["new"]) == t and 8 <= rec["distinct"] <= 8 * t
            assert rec["new"][0] == 8 and abs(rec["distinct"] - sum(rec["new"])) < 0.1
    if d["follow"] and d["mode"] == "replay":
        rng = random.Random(d["seed"])
        mutations = [
            j for j in range(1, d["tokens"]) if rng.random() < d["errors"] / 100
        ]
        if d["pattern"] in ("spaced", "protect-spaced"):
            mutations = [10 * i for i in range(1, 52)]
        elif d["pattern"] in ("clustered", "protect-clustered", "quick-clustered"):
            mutations = (
                list(range(118, 135)) + list(range(248, 265)) + list(range(405, 422))
            )
        elif d["pattern"] and d["pattern"].startswith("shift-"):
            assert d["tokens"] == 513 and not d["errors"] and not d["corrupt"]
            assert d["pattern"] in (
                "shift-guard",
                "shift-escape",
                "shift-7",
                "shift-10",
                "shift-16",
            )
            assert d["adaptive"] == (d["pattern"] in ("shift-guard", "shift-escape"))
            if not d["adaptive"]:
                assert d["widths"] == [int(d["pattern"].split("-")[1])]
            assert d["seed"] in range(419001, 419005)
            jitter = random.Random(d["seed"])
            mutations = [j + jitter.randint(-2, 2) for j in range(10, 511, 10)]
        elif d["pattern"] and d["pattern"].startswith("phase-"):
            assert (
                d["adaptive"]
                and d["pattern"] in ("phase-guard", "phase-escape")
                and d["tokens"] == 513
            )
            assert 1 <= d["seed"] <= 10
            mutations = [d["seed"] + 10 * i for i in range(51)]
        elif d["pattern"] and d["pattern"].startswith("peer-"):
            from headroom import paired

            _, kind, action = d["pattern"].split("-")
            assert d["tokens"] == 513 and not d["errors"] and not d["corrupt"]
            assert action in ("better", "fixed", "reset5", "reset2", "guard", "quick")
            assert d["adaptive"] == (
                action.startswith("reset") or action in ("guard", "quick")
            )
            if not d["adaptive"]:
                assert d["widths"] == [7]
            mutations = sorted(
                paired(d["seed"], kind == "burst")[int(action == "better")]
            )
            assert len(mutations) == (42 if action == "better" else 51)
        else:
            assert d["pattern"] is None
        assert mutations == d.get("mutations", [])
        bad = set(mutations)
        emitted = 1
        offered = 0
        for w, a, s, ms, y in rows:
            expected = 1
            for j in range(w - 1):
                if emitted + j >= d["tokens"] or emitted + j in bad:
                    break
                if d["corrupt"] and (offered + j + 1) % d["corrupt"] == 0:
                    break
                expected += 1
            expected = min(expected, d["tokens"] - emitted)
            assert y == expected, (d["name"], emitted, w, a, y, expected)
            offered += w - 1
            emitted += y
        assert emitted == d["tokens"]


def validate(data):
    for d in data.values():
        check(d)
        ref = data[d["case"] + "-ref"]
        assert ref["mode"] == "ref" and ref["prompt_sha256"] == d["prompt_sha256"]
        assert (d["first_difference"] is None) == (
            ref["token_sha256"] == d["token_sha256"]
        )
        if d["proposal_lcp"] is not None:
            reference = data[d["used_reference"]]
            assert d["proposal_agreement"] == (
                d["token_sha256"] == reference["token_sha256"]
            )
            if d["proposal_agreement"]:
                assert d["proposal_lcp"] == d["tokens"]
            if d["used_reference"] == d["ref"] and not d["proposal_agreement"]:
                assert d["proposal_lcp"] == d["first_difference"]
        if d["follow"]:
            assert (
                d["first_difference"] is None
                and d["tokens"] == ref["tokens"]
                and d["stop"] == ref["stop"]
            )
    return True


def check_suffix(rows):
    """Validate the join of the isolated suffix replays to the recorded rounds."""
    result = json.loads((HERE / "lookup.json").read_text())
    assert len(result) == 12
    actual = []
    shadows = []
    for name, evidence in result.items():
        trial = rows[name]
        history = []
        cursor = 1
        left = iter(evidence)
        for i, (w, k, s, x, y) in enumerate(counted(trial)):
            room = trial["tokens"] - cursor
            shadow = trial["fixed_mtp"] and i >= 4 and room >= 16
            if shadow or s:
                sample = next(left)
                assert sample["start"] == cursor and sample["after_round"] == i
                assert 0 <= sample["matched"] <= min(15, sample["offered"], room)
                assert sample["offered"] <= 15
                if shadow:
                    a, b, c, d = history[-4:]
                    assert sample["trigger"] == (
                        a == c == 6 and 0 < b < 6 and 0 < d < 6
                    )
                    assert sample["two_clean"] == (c == d == 6)
                    assert sample["next_mtp"] == k and w == 7 and s == 0
                    shadows.append(sample)
                else:
                    assert (
                        sample["rows"],
                        sample["accepted"],
                        sample["committed"],
                    ) == (w, k, y)
                    assert (
                        sample["offered"] >= w - 1
                        and min(w, sample["matched"] + 1, room) == y
                    )
                    actual.append(sample)
            cursor += y
            history.append(k)
        assert next(left, None) is None
    assert len(actual) == 78 and sum(e["rows"] == 16 for e in actual) == 39
    assert len(shadows) == 439
    assert [e["offered"] for e in shadows if e["trigger"]] == [0, 0, 0]
    full = [e for e in shadows if e["offered"] == 15]
    assert len(full) == 80 and sum(e["matched"] >= 8 for e in full) == 26
    assert sum(e["matched"] == 15 for e in full) == 14
    assert sum(e["two_clean"] for e in shadows) == 53
    assert sum(e["two_clean"] for e in full) == 38
    assert sum(e["matched"] >= 8 and e["two_clean"] for e in full) == 17


def main():
    if not __debug__:
        raise SystemExit("use Python with assertions enabled")
    p = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "rounds.jsonl"
    rows = load(p)
    assert len(rows) == len(p.read_text().splitlines())
    assert validate(rows)
    print(
        "Validated",
        len(rows),
        "runs and",
        sum(len(d["rounds"]) for d in rows.values()),
        "timed rounds",
    )
    if len(sys.argv) > 1:
        return
    archive(rows)


def archive(rows):
    check_suffix(rows)
    import csv
    from xml.etree import ElementTree as ET

    from estimate import result
    from figure import figure
    from run import plan
    from summarize import summary

    assert plan(rows, list(rows)) == list(rows)
    file_list = []
    for line in (HERE / "SHA256SUMS").read_text().splitlines():
        sha, name = line.split("  ", 1)
        assert re.fullmatch(r"[A-Za-z0-9._-]+", name)
        assert name not in file_list
        file_list.append(name)
        assert hashlib.sha256((HERE / name).read_bytes()).hexdigest() == sha, name
    assert {
        "identity.json",
        "rounds.jsonl",
        "phases.json",
        "sensors.csv",
        "summary.json",
        "verification.svg",
        "verify.py",
        "probe.py",
        "inspect_runs.py",
        "run.py",
        "stats.py",
        "figure.py",
        "estimate.py",
        "summarize.py",
        "inputs.py",
        "long_case.py",
    }.issubset(file_list)
    expect = json.loads((HERE / "summary.json").read_text())
    actual = summary(rows)

    def agree(a, b, loc):
        if isinstance(a, dict):
            assert a.keys() == b.keys(), loc
            for key in a:
                agree(a[key], b[key], loc + "/" + key)
        elif isinstance(a, float) and isinstance(b, float):
            # CPython 3.12 changed summation. Permit one last printed unit.
            assert abs(a - b) < 0.00010001, (loc, a, b)
        else:
            assert a == b, (loc, a, b)

    agree(actual, expect, "")
    groups = actual["by_condition"]
    for k in (
        "ref",
        "mtp",
        "matched",
        "ideal7",
        "ideal8",
        "ideal16",
        "full16",
        "w5err20",
        "w7err5",
        "w7err10",
        "w7err20",
        "w16err5",
        "w16err10",
        "w16err20",
    ):
        gg = group(rows, k)
        assert len(gg) == 4
        assert all(
            r["tokens"] == r["limit"] == 513 and not r["profile"] and not r["extra"]
            for r in gg
        )
        assert groups[k]["tokens"] == 2048
    for case in cases:
        for error in (5, 10, 20):
            masks = [
                rows[f"{case}-w{t}err{error}"]["mutations"]
                for t in ((5, 7, 16) if error == 20 else (7, 16))
            ]
            assert all(a == masks[0] for a in masks)
    for w in (7, 16):
        for label in ("spaced", "clustered"):
            r = actual["runs"][f"code-{label}{w}"]
            assert r["mutations"] == 51
            assert (
                r["rounds"]
                == actual["placement_scenarios"][str(w)]["placements"][label]["rounds"]
            )
    assert rows["code-rep"]["token_sha256"] == rows["code-ref"]["token_sha256"]
    assert rows["code-check1"]["off_path"] == 0
    for width in (7, 16):
        clean, noisy = [rows[f"code-check{width}p{error}"] for error in (0, 10)]
        assert clean["follow"] and noisy["follow"]
        assert clean["prompt_sha256"] == noisy["prompt_sha256"]
        assert clean["token_sha256"] == noisy["token_sha256"]
        assert noisy["mutations"] == rows[f"code-w{width}err10"]["mutations"]
        assert clean["model_argmax_sha256"] == noisy["model_argmax_sha256"]
        assert clean["first_disagreement"] == noisy["first_disagreement"]
        assert clean["off_path"] == noisy["off_path"]
    assert (
        rows["code-check7p0"]["model_argmax_sha256"]
        != rows["code-check16p0"]["model_argmax_sha256"]
    )
    for name in ("code", "chat"):
        assert (
            rows[name + "-ref"]["token_sha256"]
            == rows[name + "more-ref"]["prefix_sha256_513"]
        )
    assert (
        rows["codefull-ref"]["prefix_sha256_2049"]
        == rows["codemore-ref"]["token_sha256"]
    )
    assert {actual["sweeps"][k]["width"] for k in actual["sweeps"]} == set(range(1, 17))
    assert figure(expect["by_condition"]) == (HERE / "verification.svg").read_text()
    ET.parse(HERE / "verification.svg")
    assert result(7, 40, 1.0, 0, 100)["rate"] == 175.0
    assert result(16, 72, 1.0, 0, 250)["minimum"] is None
    assert result(7, 40, 0, 0, 100)["rate"] == 25
    identity = json.loads((HERE / "identity.json").read_text())
    assert identity["release"]["revision"] == "2026.12.5"
    assert (
        identity["files_bytes_sha256"]["strata"][1]
        == identity["release"]["binary_sha256"]
    )
    assert all(
        n > 0 and re.fullmatch("[a-f0-9]{64}", s)
        for n, s in identity["files_bytes_sha256"].values()
    )
    if any(v["extra"] for v in rows.values()):
        assert (
            identity["wide_build"]["engine_source"]
            == identity["release"]["engine_source"]
        )
        assert (
            identity["wide_build"]["binary_sha256"]
            != identity["release"]["binary_sha256"]
        )
    if any(v["ramp"] for v in rows.values()):
        assert (
            identity["ramp_build"]["engine_source"]
            == identity["release"]["engine_source"]
        )
        assert (
            identity["ramp_build"]["binary_sha256"]
            != identity["release"]["binary_sha256"]
        )
    phases = json.loads((HERE / "phases.json").read_text())
    with (HERE / "sensors.csv").open() as f:
        samples = list(csv.DictReader(f))
    assert [r for s in phases for r in s["completed"]] == list(rows)
    assert sum(s["rows"] for s in phases) == len(samples)
    for phase in phases:
        sample = [r for r in samples if r["phase"] == phase["phase"]]
        assert len(sample) == phase["rows"]
        times = [float(s["elapsed_s"]) for s in sample]
        assert (
            round(max((b - a for a, b in itertools.pairwise(times)), default=0), 3)
            == phase["largest_sample_gap_s"]
        )
        if phase["phase"] == "repeatmatched":
            assert phase["exit_code"] == 143 and len(phase["completed"]) == 28
        for field in (
            "min_available_gib",
            "peak_swap_gib",
            "max_gtt_gib",
            "max_edge_c",
            "max_apu_w",
        ):
            key = field.split("_", 1)[1]
            reduce = min if field.startswith("min") else max
            assert reduce(float(r[key]) for r in sample) == phase[field]
    import io

    from prefixes import build, export_csv
    from scenarios import generate

    prefixes = build(rows)
    assert prefixes == json.loads((HERE / "prefixes.json").read_text())
    windows = prefixes["escape_on_fixed_seven"]
    assert sum(v["eligible"] for v in windows.values()) == 439
    assert (
        sum(sum(v["next_observed_histogram"]["two_clean"]) for v in windows.values())
        == 53
    )
    assert [item["next_match"] for w in windows.values() for item in w["events"]] == [
        0,
        1,
        6,
    ]
    check_csv = io.StringIO()
    export_csv(prefixes, check_csv)
    assert check_csv.getvalue() == (HERE / "prefixes.csv").read_text()
    from trials import export as trial_table

    process_csv = io.StringIO()
    trial_table(rows, process_csv)
    assert process_csv.getvalue() == (HERE / "trials.csv").read_text()
    from escape import export as evaluate_probes
    from prediction import experiment

    assert experiment(expect) == json.loads((HERE / "prediction.json").read_text())
    escape_payload = json.loads((HERE / "escape.json").read_text())
    assert evaluate_probes(expect, rows) == escape_payload
    from offsets import chart as offset_chart

    assert (
        offset_chart(escape_payload["measured"]) == (HERE / "offsets.svg").read_text()
    )
    ET.parse(HERE / "offsets.svg")
    from timeline import chart as draw_timeline

    assert draw_timeline(rows) == (HERE / "timeline.svg").read_text()
    ET.parse(HERE / "timeline.svg")
    measured = escape_payload["measured"]
    assert measured["all_guard"]["rounds"] == 924
    assert measured["all_escape"]["rounds"] == 536
    assert measured["probe_cost_all"]["extra_proposals"] == 1200
    assert measured["probe_cost_shifted"]["extra_proposals"] == 258
    from probe_cost import price

    triggered = [v for v in measured["phases"] if v["probes"]]
    assert [v["start"] for v in triggered] == list(range(1, 9))
    assert all(
        v["guard"]["rounds"] in (102, 103) and v["escape"]["rounds"] == 54
        for v in triggered
    )
    assert all(v["probes"] == [[v["start"] + 21, 9]] for v in triggered)
    for v in triggered:
        assert price(v["probe_cost"], 0, 2)["saved_ms"] > 0
    assert price(measured["probe_cost_all"], 0, 4)["saved_ms"] < 0
    assert price(measured["probe_cost_all"], 0, 2)["saved_ms"] > 0
    assert price(measured["probe_cost_shifted"], 0, 2)["saved_ms"] > 0
    from recurrence import export as recurrence

    sensitivity = recurrence(expect)
    assert sensitivity == json.loads((HERE / "recurrence.json").read_text())
    for step, cases_by_step in sensitivity["rounds_by_period_and_offset"].items():
        old, revised = cases_by_step["none"], cases_by_step["original"]
        assert revised == cases_by_step["same"]
        assert len(old) == len(revised) == int(step)
        assert [
            i + 1
            for i, (before, after) in enumerate(zip(old, revised))
            if after < before
        ] == (list(range(1, 9)) if 9 <= int(step) <= 13 else [])
        assert all(y <= x for x, y in zip(old, revised))
    assert generate(expect) == json.loads((HERE / "scenarios.json").read_text())
    from headroom import project

    assert project(expect) == json.loads((HERE / "headroom.json").read_text())
    if any(v["ultra"] for v in rows.values()):
        assert (
            identity["ultra_build"]["engine_source"]
            == identity["release"]["engine_source"]
        )
        assert (
            identity["ultra_build"]["binary_sha256"]
            != identity["release"]["binary_sha256"]
        )
    for name, item in prefixes["runs"].items():
        n = item["all_sources"]
        assert (
            sum(n["histogram"]) == n["observed"] == sum(n["offer_histogram"].values())
        )
        assert n["zero"]["numerator"] == n["histogram"][0]
        if n["observed"]:
            assert (
                n["conditional_match"][0]["numerator"]
                == n["observed"] - n["histogram"][0]
            )
        assert n["without_offer"] + n["censored"] + n["observed"] == len(
            rows[name]["rounds"]
        )
        for w, h in n["by_width"].items():
            assert len(h) == int(w)
            assert sum(h) == n["offer_histogram"][str(int(w) - 1)]
        assert (
            sum(int(k) * v for k, v in n["zero_streaks"].items()) == n["histogram"][0]
        )
    from prefixes import controls, labels
    from repeats import build as repeats

    repeated = repeats(rows)
    assert repeated == json.loads((HERE / "repeats.json").read_text())
    for tag in ("fixed3", "fixed7", "ramp", "matched", "gated7"):
        packed = repeated[tag]["both"]
        clock = packed["clock"]
        assert packed["tokens"] == 3328 and clock["tokens_including_first"] == 3336
        assert clock["worker_decode_ms"] > packed["ms"]
        assert clock["hypothetical_tps_subtracting_mtp"] < 100
    assert repeated["matched"]["both"]["ms"] > repeated["ramp"]["both"]["ms"]
    assert (
        repeated["matched"]["both"]["clock"]["worker_decode_ms"]
        < repeated["ramp"]["both"]["clock"]["worker_decode_ms"]
    )
    assert repeated["unforced"]["same_output_categories"] == ["reason", "calls"]
    for tag in ("mtp", "rampfree"):
        assert repeated["unforced"]["pooled"][tag]["all"]["same_across_repeats"]
    for mark in ("first", "second"):
        assert repeated["unforced"][mark]["first_difference_zero_based"] == {
            "reason": None,
            "calls": None,
            "prose": 110,
            "python": 143,
        }
    observed = []
    for case in labels:
        r = rows[case + "-lookupfree16"]
        wide = [y for w, a, z, ms, y in counted(r) if w == 16]
        assert r["follow"] is False
        observed.append((len(wide), wide.count(16), sum(y >= 9 for y in wide)))
        assert (r["first_difference"] is None) == (case == "calls")
    assert observed == [(6, 0, 3), (1, 0, 0), (2, 0, 0), (9, 5, 7)]
    checks = json.loads((HERE / "build-checks.json").read_text())[
        "passed_tests_seconds"
    ]
    assert set(checks) == {"64", "128", "16-before-patch"}
    assert all(
        len(times) == 10 and min(times.values()) >= 0 for times in checks.values()
    )
    for tag in controls:
        assert prefixes["pooled"][tag]["categories"] == 4
    for name in labels:
        ref = rows[name + "-ref"]
        assert ref["tokens"] == (513 if name == "reason" else 385)
        for tag in controls:
            r = rows[name + "-" + tag]
            assert r["tokens"] == ref["tokens"]
            assert r["first_end_thought"] is None
            if tag in ["fixed3", "fixed7", "ramp"]:
                assert r["follow"] and r["fixed_mtp"]
            if tag in ("ramp", "rampfree"):
                assert r["ramp"]
            if tag in (
                "mtp",
                "matched",
                "gated7",
                "gatedfree",
                "lookup16",
                "lookupfree16",
            ):
                assert r["mode"] == "mtp" and not r["fixed_mtp"] and not r["ramp"]
            if tag in ("mtp", "rampfree", "gatedfree", "lookupfree16"):
                assert not r["follow"]
    for i, case in enumerate(cases):
        for style in ["burst", "spread"]:
            groupmap = {
                k: rows[case + "-pair" + style + "-" + k]
                for k in ("better", "fixed", "reset5", "reset2", "guard", "quick")
            }
            assert all(
                m["seed"] == 91730 + i and m["follow"] for m in groupmap.values()
            )
            assert set(groupmap["better"]["mutations"]) < set(
                groupmap["fixed"]["mutations"]
            )
            assert (
                groupmap["fixed"]["mutations"]
                == groupmap["reset5"]["mutations"]
                == groupmap["reset2"]["mutations"]
                == groupmap["guard"]["mutations"]
                == groupmap["quick"]["mutations"]
            )
        for err in (5, 10, 20):
            assert (
                rows[case + "-adaptive" + str(err)]["mutations"]
                == rows[case + "-w7err" + str(err)]["mutations"]
            )
        for t in (32, 64):
            assert (
                rows[f"{case}-plus{t}err5"]["mutations"]
                == rows[case + "-w7err5"]["mutations"]
            )
    if (HERE / "distribution.svg").exists():
        from distribution import chart

        assert chart(prefixes, repeats(rows)) == (HERE / "distribution.svg").read_text()
        ET.parse(HERE / "distribution.svg")
    from placement import chart as pair_figure

    assert pair_figure(expect, rows) == (HERE / "placement.svg").read_text()
    ET.parse(HERE / "placement.svg")
    print(
        "Checksums, sensor logs, forced paths, prefix counts, scenarios and chart agree."
    )


if __name__ == "__main__":
    main()

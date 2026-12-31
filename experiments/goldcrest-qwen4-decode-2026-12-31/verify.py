"""Offline cross-checks. Python standard library only. Does not launch any models."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root))
sys.path.insert(1, str(root / "replay"))
import costs
import report
import timing

import metric


def sha(buf):
    return hashlib.sha256(buf).hexdigest()


def checksum():
    manifest = root / "SHA256SUMS"
    files = {
        f.relative_to(root).as_posix()
        for f in root.rglob("*")
        if f.is_file() and f != manifest and "__pycache__" not in f.parts
    }
    seen = set()
    for line in manifest.read_text().splitlines():
        value, name = line.split("  ", 1)
        assert (
            name
            and name not in seen
            and name in files
            and not (root / name).is_symlink()
        ), name
        assert sha((root / name).read_bytes()) == value, name
        seen.add(name)
    assert seen == files, sorted(files ^ seen)


def same(x, y):
    if isinstance(x, dict):
        assert x.keys() == y.keys()
        for k in x:
            same(x[k], y[k])
    elif isinstance(x, list):
        assert len(x) == len(y)
        for a, b in zip(x, y):
            same(a, b)
    elif isinstance(x, float):
        assert math.isclose(x, y, abs_tol=1.0e-7, rel_tol=1.0e-12), (x, y)
    else:
        assert x == y, (x, y)


def token_hash(v):
    return sha(" ".join(map(str, v)).encode())


def streams():
    ls = report.lines("local.jsonl")
    pub = report.lines("published.jsonl")
    plans = report.load("series.json")
    launch = report.load("launch.json")
    ids = report.load("identity.json")
    release = ids["release"]["binary_sha256"]
    gufo = ids["files_bytes_sha256"]["gufo"][1]
    assert release == ids["files_bytes_sha256"]["strata"][1]
    sizes = dict(zip(report.six, (3669, 5079, 31269, 43441, 126126, 175533)))
    inputs = {}
    result = {}
    for r in ls:
        a, n, m = r["run"], r["case"], r["output"]
        assert (a, n) not in result, (a, n)
        result[a, n] = r
        assert r["cached"] == 0 and r["output"] > 0 and r["chunks"] == m
        assert len(r["arrival_us"]) == m and r["arrival_us"] == sorted(r["arrival_us"])
        for k, t in [("first_s", 0), ("last_s", -1)]:
            assert abs(r[k] * 1e6 - r["arrival_us"][t]) <= 0.501
        assert abs(r["last_s"] - r["first_s"] - r["decode_s"]) < 1e-8
        assert r["end_s"] >= r["last_s"] and 0 <= r["accepted"] <= r["proposed"]
        assert (
            r["n"] == sizes.get(n, r["n"])
            and inputs.setdefault(n, r["input_sha256"]) == r["input_sha256"]
        )
        for k in ("text_sha256", "ids_sha256", "input_sha256"):
            if k in r:
                assert re.fullmatch(r"[a-f0-9]{64}", r[k])
        assert a in launch
        if "widths" in r:
            w = r["widths"]
            assert len(w) == r["rounds"] == len(r["kept"]) == len(r["round_us"])
            assert all(0 <= u < v for u, v in zip(r["kept"], w))
            assert (
                sum(w) - len(w) == r["proposed"] and sum(r["kept"]) == r["accepted"]
            ), (a, n)
            assert r["accepted"] + len(w) == m - 1, (a, n)
        if r["engine"] == "gufo":
            assert launch[a]["binary"] == gufo
        else:
            assert r["engine"] == "goldcrest"
        if (
            r["batch"] in ("gold1", "repB", "repC", "margins", "complete6", "activity")
            and r["engine"] == "goldcrest"
        ):
            assert launch[a]["binary"] == release
    for n in (root / "replay" / "held").glob("*.ids"):
        if n.stem in inputs:
            assert token_hash(list(map(int, n.read_text().split()))) == inputs[n.stem]
    for site in ("release", "gufo"):
        for k in report.modes:
            reps = plans[site + "-" + k]
            assert len(set(reps)) == len(reps) == 3
            for c in report.six:
                vals = [result[a, c] for a in reps]
                assert all(v["mode"] == k and v["output"] == 128 for v in vals)
                assert len({v["text_sha256"] for v in vals}) == 1
                if site == "release":
                    assert len({v["ids_sha256"] for v in vals}) == 1
            assert all(launch[a] == launch[reps[0]] for a in reps)
    for r in pub:
        assert r["n"] == sizes[r["case"]] and r["output"] == 128 and r["cached"] == 0
    assert Counter((r["case"], r["mode"]) for r in pub) == Counter(
        {(c, k): 3 for k in report.modes for c in report.six}
    )
    for c in report.six:
        assert len({r["text_sha256"] for r in pub if r["case"] == c}) == 1
        assert (
            len(
                {
                    result[a, c]["text_sha256"]
                    for k in report.modes
                    for a in plans["gufo-" + k]
                }
            )
            == 1
        )
    s = report.load("summary.json")
    same(json.loads(json.dumps(report.compute())), s)
    for key, runs in plans.items():
        if any(k not in (n for n, _ in result) for k in runs):
            raise ValueError(key)
        rows = [r for r in ls if r["run"] in runs]
        rates = [
            [
                1e6 * (r["output"] - 1) / (r["arrival_us"][-1] - r["arrival_us"][0])
                for r in rows
                if r["case"] == k
            ]
            for k in sorted(set(r["case"] for r in rows))
        ]
        agg = s["results"][key]
        assert abs(agg["median_tps"] - median(map(median, rates))) < 0.0005
        assert (
            abs(
                agg["pooled_tps"]
                - sum(r["output"] - 1 for r in rows) / sum(r["decode_s"] for r in rows)
            )
            < 0.000001
        )
    print(
        len(pub),
        "published and",
        len(ls),
        "local records verified, including 108 fresh baseline answers.",
    )
    return result


def phases(rows):
    v = timing.compute(root / "activity")
    d = costs.compute(root / "activity")
    same(v, report.load("phases.json"))
    same(d, report.load("costs.json"))
    assert set(d) == {"df8", "mtp"}
    for tag, runs in v.items():
        for case in report.six:
            s = runs[case]
            r = rows[tag, case]
            w = r["output"] - r["accepted"] - int(r["engine"] == "goldcrest")
            assert w == s["windows"] and s["rows"] == w + r["proposed"]
            assert abs(s["client_ms"] - 1000 * r["decode_s"]) < 2e-6
            if "draft_rounds" in r:
                assert (
                    w - s["by_width"].get("1", {}).get("count", 0) == r["draft_rounds"]
                )
            m = s["total_ms"]
            assert abs(sum(m.get(k, 0) for k in timing.buckets) - m["ns"]) < 1e-5
            assert abs(m["sync_total"] - m["sync_busy"] - m.get("sync_only", 0)) < 1e-5
    for k, x in d.items():
        a = x.get("ms", {}).get("ns")
        assert math.isclose(
            a["change_ms"],
            a["counts_ms"] + a["within_width_ms"] + a["unmatched_ms"],
            abs_tol=1e-6,
        )
    print("Verified HIP activity partitions and row accounting.")


def grades(rows):
    grade = report.load("answers.json")
    prompts = report.load("tasks.json")
    assert (
        sha((root / "tasks.json").read_bytes())
        == "6d9e7bcf69fd2e9dbfa1f7d3a4e3f021685790a2cce4ea46422699564b36c814"
    )
    assert len(prompts) == 32
    same(metric.summarize(prompts, grade["samples"]), grade["scores"])
    for s in grade["samples"]:
        a = rows[s["run"], s["case"]]
        assert (
            sha(s["answer"].encode()) == a["text_sha256"]
            and token_hash(s["ids"]) == a["ids_sha256"]
        )
    for r in report.load("margins.json"):
        k = r["case"]
        arm = lambda m: rows[m + "-m-dump", k]
        for side in ("left", "right"):
            ar = arm(r[side])
            assert ar["ids_sha256"] == r[side + "_ids"]
            if k in report.six:
                assert rows[r[side] + "-A", k]["ids_sha256"] == ar["ids_sha256"]
        if r["left_ids"] == r["right_ids"]:
            assert "scores" not in r and r["prefix"] == arm(r["left"])["output"]
            continue
        assert r["prefix"] + 1 == r["first_output_index"] and len(r["scores"]) == 2
        for i, q in enumerate(r["scores"]):
            top = q["top"]
            assert (
                q["position"] + q["row"] + 1 == r["history"]
                and 0 <= q["row"] < q["width"]
            )
            assert q["other_winner"] == r["scores"][1 - i]["top"][0][0]
            assert (
                top == sorted(top, key=lambda z: (-z[1], z[0]))
                and top[0][1] - top[1][1] == q["margin"]
            )
            assert top[0][1] - q["other_logit"] == q["signed_advantage"]
            assert (
                q["other_rank"] > 8 or top[q["other_rank"] - 1][1] == q["other_logit"]
            )
    print("Exact keyed outcomes and first different token margins verified.")


def extra(rows):
    import bypair
    import counts
    import prefill
    import shapes

    import subtimeline

    pf = prefill.generate(list(rows.values()))
    same(pf, report.load("prefill.json"))
    same(counts.calc(pf), report.load("counts.json"))
    same(subtimeline.compute(), report.load("intervals.json"))
    same(shapes.compute(root / "activity"), report.load("shapes.json"))
    ref = {r["scores"] for r in report.load("reference.json") if r["n"] == 32768}
    old = report.load("first-scores.json")
    assert len(old) == 18 and len(ref) == 1
    for d in old:
        a = rows[d["run"], d["case"]]
        assert a["n"] == 32768 and a["output_ids"][0] == d["winner"]
        assert (
            d["scores"] in ref
            and d["match"]
            and d["changed"] == 0
            and d["count"] == 248320
        )
    group = report.load("matched.json")
    assert (
        len(group)
        == len(set((r["block"], r["width"], r["case"]) for r in group))
        == 2 * 16 * 3
    )
    for r in group:
        for tag in ["g", "u"]:
            c = r[tag]
            a = rows[c["run"], r["case"]]
            assert a["input_sha256"] == r["input_sha256"] and a["cached"] == 0
            assert a["text_sha256"] == sha(c["text"].encode()) and a["output"] == len(
                c["ids"]
            )
            if tag == "g":
                assert token_hash(c["ids"]) == a["ids_sha256"]
                assert (c["observed"], c["accepted"]) == (a["widths"][0], a["kept"][0])
            else:
                assert (
                    a["accepted"] == c["accepted"] and a["draft_rounds"] == c["rounds"]
                )
    same(bypair.compute(), report.load("bypair.json"))
    print("First tokens, prefill grids, steady steps and paired widths verified.")


def refinement(rows):
    if not (root / "refined-logits.json").exists():
        return
    import decode_compare

    import scores

    control = "9cc8a1b4912251da157ca715b94a85c11c35fc5b99d186e4e1b7135b7c40499a"
    build = "5fc5e4c017d66f8ff34f163a9ef0ced8547340d97478fba59ac6381475b819c0"
    flags = dict(GOLDCREST_Q4_DECODE="1", GOLDCREST_ROWS="1", GOLDCREST_EXPERT_DOWN="1")
    args = report.load("launch.json")

    def verify_config(a, b):
        x, y = args[a], args[b]
        assert x["binary"] == control and y["binary"] == build
        assert (
            x["options"] == y["options"]
            and dict(x["settings"], **flags) == y["settings"]
        )

    for f, digest in [
        (
            "refined-plan.txt",
            "ae1bb154c3884f8f44e7ec3503a8a7a84b964c9db8d9d07ed6cab480ff0a5f79",
        ),
        (
            "refined-order.txt",
            "05539b3c40639c763f4a916cd87a9b059888f5081bdeac15756802a2b2dc2bf7",
        ),
        (
            "next-stage.patch",
            "b84811a97abc1c21361a2c1ae7b19ead7b1e6b4154a170b88fd356f9ca0124ee",
        ),
    ]:
        assert sha((root / f).read_bytes()) == digest
    v = report.load("refined-logits.json")
    rec = {k["run"]: k for k in v["records"]}
    first = {k["run"]: k for k in report.load("numeric-logits.json")["records"]}
    assert len(rec) == 6 and len(v["results"]) == 3
    total = 0
    for r in v["results"]:
        a, b = r["a"], r["b"]
        verify_config(a, b)
        x, y = rec[a], rec[b]
        assert all(x[k] == first[a][k] for k in x)
        assert scores.comparison(x, y) == r
        assert r["same_shape"] and r["identical"] and x["rows"] == y["rows"]
        assert x["n_output"] == y["n_output"] == r["matched"] * 248320
        for c in ("code_4k", "prose_4k"):
            assert decode_compare.same_work(rows[a, c], rows[b, c])
        total += r["matched"]
    assert total == 1114
    dispatch = report.load("refined-symbols.json")
    assert args[dispatch["run"]]["binary"] == dispatch["worker"] == build
    for n in ("halo_q8_register_down", "halo_bf16_short"):
        assert any(
            x.startswith(n + "<") and k > 0
            for x, k in dispatch["symbol_occurrences"].items()
        )
    trace = json.loads(gzip.decompress((root / "refined-trace.json.gz").read_bytes()))
    assert trace["run"] == dispatch["run"] and len(trace["cases"]) == 2
    for case in trace["cases"]:
        first = case["windows"][0]
        assert (
            first["width"] == 3 and rows[trace["run"], case["case"]]["widths"][0] == 3
        )
        names = Counter(trace["symbols"][idx] for a, b, tag, idx in first["events"])
        assert names["halo_q8_register_down"] == 40 and names["halo_bf16_short"] == 60
    print("Checked the refined patch, paired row digests and recorded dispatch names.")
    if not (root / "refined.json").exists():
        return
    same(
        decode_compare.collate(list(rows.values()), "refined-order.txt"),
        report.load("refined.json"),
    )
    order = (root / "refined-order.txt").read_text().splitlines()
    assert len(order) == 6
    for line in order:
        a, b = sorted(line.split())
        assert b == a + "-userefined-addr2"
        verify_config(a, b)
        for c in report.six:
            x, y = rows[a, c], rows[b, c]
            assert x["n"] == y["n"] and x["input_sha256"] == y["input_sha256"]
            assert (
                x["batch"] == y["batch"] == "panel2"
                and x["output"] == y["output"] == 128
            )
            if decode_compare.same_ids(x, y):
                assert x["text_sha256"] == y["text_sha256"]
    print("Verified both orders of the refined worker panel.")
    import rounds

    checks = rounds.calc(rows)
    same(checks, report.load("rounds.json"))
    for builds, label in [("three", "candidate"), ("five", "refined")]:
        total = report.load(label + ".json")
        for k, data in checks[builds].items():
            assert 0 < data["same_path"] <= total[k]["pooled"]["same_work"]
    print("Recomputed round savings for reply pairs with matching recorded paths.")
    if (root / "queue-logits.json").exists():
        c = report.load("queue-logits.json")
        alt = {k["run"]: k for k in c["records"]}
        assert len(c["results"]) == 3 and len(alt) == 6
        matched = 0
        for r in c["results"]:
            a, b = r["a"], r["b"]
            x, y = args[a], args[b]
            assert x["binary"] == control and y["binary"] == build
            assert y["options"] == x["options"]
            configuration = dict(x["settings"], **flags)
            configuration.update(STRATA_VERIFY_EARLY_PLE_FLAG="1", STRATA_SH_STREAM="1")
            assert y["settings"] == configuration
            assert alt[a] == rec[a] and scores.comparison(alt[a], alt[b]) == r
            for key in ("code_4k", "prose_4k"):
                before, after = rows[a, key], rows[b, key]
                assert before["input_sha256"] == after["input_sha256"]
                if r["same_shape"] and r["identical"]:
                    assert decode_compare.same_work(before, after)
            matched += r["matched"]
        print(
            "Verified the shared expert stream check,",
            matched,
            "same-position rows with matching scores.",
        )


def matched_arms(rows):
    import keycheck

    keycheck.verify()
    print("All 32 answer keys passed an independent check.")
    import decode_compare
    import figure
    import inner
    import repeated

    assert figure.figure() == (root / "waits.svg").read_text()
    assert (root / "replay" / "identity.json").read_bytes() == (
        root / "identity.json"
    ).read_bytes()
    if (root / "inner.json").exists():
        data = inner.measure()
        assert data
        same(data, report.load("inner.json"))
        print("Checked small-batch operator pilots:", ", ".join(data))
    if (root / "repeat-widths.json").exists():
        group = report.load("repeat-widths.json")
        assert (
            len(group)
            == len(set((r["block"], r["width"], r["case"]) for r in group))
            == 2 * 16 * 3
        )
        for r in group:
            for which in ["control", "candidate"]:
                c = r[which]
                a = rows[c["run"], r["case"]]
                assert c["run"].split("-")[1] == r["block"] + (
                    "0" if which == "control" else "1"
                )
                assert ("-usedecode-settrial-" in c["run"]) == (which == "candidate")
                assert r["input_sha256"] == a["input_sha256"] and not a["cached"]
                assert sha(c["text"].encode()) == a["text_sha256"]
                assert (
                    len(c["ids"]) == a["output"]
                    and token_hash(c["ids"]) == a["ids_sha256"]
                )
                assert (c["observed"], c["accepted"], c["lookup"]) == (
                    a["widths"][0],
                    a["kept"][0],
                    int(0 in a["lookup"]),
                )
        same(repeated.compute(), report.load("repeated.json"))
        print(
            "Verified 96 paired target windows and reconstructed all width exclusions."
        )
    if (root / "candidate.json").is_file():
        args = report.load("launch.json")
        for fname, result, cases in [
            ("paired-order.txt", "candidate.json", report.six),
            ("fresh-order.txt", "fresh.json", report.probes),
        ]:
            if not (root / result).exists():
                continue
            checked = 0
            trials = report.load(result)
            for line in (root / fname).read_text().splitlines():
                base, test = sorted(line.split())
                assert test == base + "-usedecode-settrial"
                x, y = args[base], args[test]
                assert (
                    x["binary"]
                    == "9cc8a1b4912251da157ca715b94a85c11c35fc5b99d186e4e1b7135b7c40499a"
                )
                assert (
                    y["binary"]
                    == "e3f9dc8b94349a7eac3e77c29f119de420400c6e5962ec8ff02da37943c376d7"
                )
                assert x["options"] == y["options"]
                assert dict(x["settings"], GOLDCREST_Q4_DECODE="1") == y["settings"]
                for case in cases:
                    a = rows[base, case]
                    b = rows[test, case]
                    assert a["input_sha256"] == b["input_sha256"]
                    assert a["n"] == b["n"] and not a["cached"] and not b["cached"]
                    if decode_compare.same_ids(a, b):
                        assert a["text_sha256"] == b["text_sha256"]
                    checked += 1
            assert checked == sum(k["pooled"]["pairs"] for k in trials.values())
            print(
                "Verified matched arguments and binary identities for",
                checked,
                "comparisons in",
                result,
            )
    import concurrency
    import lanes

    assert lanes.figure() == (root / "lanes.svg").read_text()
    overlap = concurrency.calc()
    same(overlap, report.load("parallel.json"))
    for g in ["Goldcrest", "Gufo"]:
        for w, n in [(1, 32), (3, 32), (7, 20), ("Steady", 15)]:
            t = overlap[g + str(w)]
            assert t["windows"] == n
            assert abs(t["busy_mean"] + t["empty_mean"] - t["elapsed_mean"]) < 1e-8
            assert abs(t["sum_mean"] - t["busy_mean"] - t["excess_mean"]) < 1e-8
    print("Checked the partition of concurrent target kernels.")
    if (root / "queues.json").is_file():
        import queues

        assert (
            sha((root / "queue-order.txt").read_bytes())
            == "8722032a6e9a2861a22cd0cd0ccad938d48d5b077e3ec5e351282a9dc5c85210"
        )
        assert (
            sha((root / "queue-plan.txt").read_bytes())
            == "3e1f482296eb7fe386e0527fa8191e4d660a22164b4304e108eee60417be586e"
        )
        z = queues.calc()
        same(z, report.load("queues.json"))
        assert len(z["comparisons"]) + 2 * len(z["incomplete"]) == 16
        print("Recomputed overlap pilot and checked its plan and switches.")
    import sensitivity

    chart = sensitivity.calc()
    same(chart, report.load("sensitivity.json"))
    for key, source in (("paired", "candidate"), ("refined", "refined")):
        if key not in chart:
            continue
        totals = report.load(source + ".json")
        for opt in ["ar", "mtp", "df8"]:
            q = chart[key][opt]["all"]
            z = totals[opt]["pooled"]
            assert (
                q["gain_pct"] == z["pct_rate"]
                and q["n"] == z["pairs"]
                and q["faster"] == z["pairs_faster"]
            )
    print("Rebuilt the sensitivity checks and the readout without driver notices.")


def long_answers(rows):
    results = report.load("completions/results.json")
    assert len({(a["mode"], a["case"]) for a in results}) == len(results) == 18
    failures = Counter()
    flipped = []
    for a in results:
        k, c = a["mode"], a["case"]
        r = rows[k, c]
        short = rows[k.replace("-l", "-A"), c]
        assert a["prompt"] == r["input_sha256"] == short["input_sha256"]
        assert r["output"] == a["count"] == len(a["ids"]) and r["stop"] == a["stop"]
        assert token_hash(a["ids"]) == r["ids_sha256"]
        first = token_hash(a["ids"][:128]) == short["ids_sha256"]
        assert first == (a["first_change_vs_speed_1based"] is None)
        if not first:
            flipped.append((k, c, a["first_change_vs_speed_1based"]))
        data = (root / "completions" / a["name"]).read_bytes()
        assert sha(data) == a["hash"]
        assert (
            sha(data + (b"<|im_end|>" if a["ids"][-1] == 248046 else b""))
            == r["text_sha256"]
        )
        if c.startswith("code"):
            assert a["first_line"] and a["main_status"] in (3, 134)
            if a["compiled"]:
                assert a["main_status"] == 134 and a["assertions"] >= 5
                assert a["independent_status"] in (0, 124)
                failures["self-test"] += 1
            elif r["stop"] == "length":
                assert a["count"] == 2048
                failures["cap"] += 1
            else:
                assert a["main_status"] == 3
                failures["compiler"] += 1
        else:
            assert not a["has_block_or_list"] and all(a["mentions"].values())
            assert set(a["digits"]) <= {"p99"}
    assert failures == {"self-test": 4, "cap": 3, "compiler": 2}
    assert sorted(flipped) == [("df8-l", "code_128k", 76), ("df8-l", "code_4k", 75)]
    print("Verified 18 longer answers, compiler outcomes and 128-token prefix tests.")


def operators():
    import gu_read
    import tile_read
    import wave_read

    for name in ["waves", "planes"]:
        r = wave_read.tables(root / (name + ".txt"))
        same(r, report.load(name + ".json"))
    gu = gu_read.parse(root / "gu.txt")
    same(gu, report.load("gu.json"))
    tile = tile_read.parse(root / "tiles.txt")
    same(tile, report.load("tiles.json"))
    assert [r["arm"] for r in tile["results"] if "failure" in r] == ["tile03"]
    assert (
        tile["sha256"]
        == report.load("hcselect.json")["output_hash"]
        == report.load("localhc.json")["output_hash"]
    )
    assert all(
        len(u) == 7 and min(u) > 0 for r in tile["results"] for u in r["cost"].values()
    )
    release = report.load("metadata/release.json")
    assert release["sha256"] == report.load("identity.json")["release"]["binary_sha256"]
    assert [release["kernels"][f"gr_down_q8_fast-{n}.4.1"][1] for n in range(5, 9)] == [
        0,
        77,
        120,
        222,
    ]
    proto = report.load("metadata/rounding.json")
    assert all(proto["kernels"][f"halo_q8_dn-{n}.4.1"][1:3] == [0, 0] for n in [7, 8])
    print(
        "Recomputed projection timing sweeps, checked the rejection and compared GPU metadata."
    )


def prototypes(rows):
    import decode_compare

    v = decode_compare.kernels()
    same(v, report.load("mark.json"))
    assert v["hc"]["reference_digest"] == report.load("tiles.json")["sha256"]
    assert v["gu"]["reference_digest"] == report.load("gu.json")["output_hash"]
    meta = report.load("metadata/decode.json")
    for w in [7, 8]:
        assert meta["kernels"][f"halo_q8_dn-{w}"][1:3] == [0, 0]
    assert (
        sha((root / "decode.patch").read_bytes())
        == "244dadcf0215c0da334ae45eda37b26525b5324eee155c79b40a555aa641a3b9"
    )
    assert (
        sha((root / "paired-order.txt").read_bytes())
        == "015d027d09760811c9686c969fffa9d0ef5de15fecfbf93f5265c1dcf0cb078a"
    )
    import scores

    records = report.load("numeric-logits.json")
    record = {d["run"]: d for d in records["records"]}
    assert len(record) == 8 and len(records["results"]) == 5
    count = []
    for r in record.values():
        assert (
            len(r["rows"]) == sum(w for p, w in r["windows"]) == r["n_output"] // 248320
            and len(r["windows"]) > 0
        )
        assert all(re.fullmatch("[a-f0-9]{64}", s) for s in r["rows"])
    for r in records["results"]:
        a = record[r["a"]]
        b = record[r["b"]]
        expected = scores.comparison(a, b)
        for k, u in expected.items():
            assert r[k] == u
        if "-usedecode-" in r["b"]:
            assert r["identical"] and r["same_shape"] and a["rows"] == b["rows"]
            assert r["matched"] == r["identical_rows"] == len(a["rows"])
            for key in ["code_4k", "prose_4k"]:
                assert decode_compare.same_work(rows[r["a"], key], rows[r["b"], key])
            count.append(r["identical_rows"])
        elif "first_change" in r:
            assert r["first_diff"] == r["first_change"]
    assert sorted(count) == [311, 382, 421]
    print(
        "Checked per-row digests of",
        sum(count) * 248320,
        "FP32 scores in the pinned candidate.",
    )
    if (root / "candidate.json").is_file():
        raw = list(rows.values())
        same(decode_compare.collate(raw), report.load("candidate.json"))
        if (root / "fresh.json").is_file():
            same(
                decode_compare.collate(raw, "fresh-order.txt", report.probes),
                report.load("fresh.json"),
            )
        print("Recomputed all paired decode rates, ID and schedule comparisons.")


def replay_scores(rows):
    def plan(r):
        t = 1
        for i, (w, n) in enumerate(zip(r["widths"], r["kept"])):
            yield [t, w, n, i in r["lookup"]]
            t += 1 + n

    v = report.load("paths.json")
    assert len(v) == 20 and sum(z["identical"] for z in v[:18]) == 16
    for z in v:
        x, y = (rows[z[k], z["case"]] for k in ["ref", "run"])
        a, b = list(plan(x)), list(plan(y))
        assert (x["ids_sha256"] == y["ids_sha256"]) == z["output_identical"]
        assert z["identical"] == (a == b)
        assert z["change"] == next(([p, q] for p, q in zip(a, b) if p != q), None)
    ext = report.load("extra-margin.json")
    assert len(ext) == 10
    for r in ext:
        for side in ["left", "right"]:
            ref = rows[r[side], r["case"]]
            assert r[side + "_ids"] == ref["ids_sha256"]
        if r["left_ids"] == r["right_ids"]:
            assert r["prefix"] == 128
        else:
            assert r["first_output_index"] == 76 and r["prefix"] == 75
            for k, x in enumerate(r["scores"]):
                assert x["top"][0][1] - x["top"][1][1] == x["margin"]
                assert x["top"][1][0] == r["scores"][1 - k]["top"][0][0]
    print("Checked the independent 175,533-token replay and compared lookup decisions.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O.")
    checksum()
    measurements = streams()
    phases(measurements)
    grades(measurements)
    extra(measurements)
    refinement(measurements)
    matched_arms(measurements)
    long_answers(measurements)
    operators()
    prototypes(measurements)
    replay_scores(measurements)
    print("OK")

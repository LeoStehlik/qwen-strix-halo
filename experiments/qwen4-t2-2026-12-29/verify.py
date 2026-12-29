"""Recalculate the comparisons without a GPU, network or model weights."""

import collections
import csv
import hashlib
import itertools
import json
import math
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent


def check(ok, where):
    if not ok:
        raise ValueError(where)


def read(path):
    return json.loads((HERE / path).read_text(encoding="utf-8"))


def rows(path):
    return list(map(json.loads, (HERE / path).read_text(encoding="utf-8").splitlines()))


def training(ident):
    plan = read("training/recipe.json")
    table = read("training/panel.json")
    inputs = rows("training/inputs.jsonl")
    updates = rows("training/updates.jsonl")
    checks = rows("training/checks.jsonl")
    check(plan["base"] == ident["base"] and plan["device"] == "gfx1151", "training inputs")
    check(plan["steps"] == len(updates) == 900 and plan["accum"] == 4, "update count")
    check(len(inputs) == len({x["prompt_sha256"] for x in inputs}) == 3660, "prompt reuse")
    for split, batch, size in (("train", inputs[:3600], 3600), ("dev", inputs[3600:], 60)):
        meta = table["meta"][split]
        check(
            len(batch) == meta["n"] == size
            and all(x["split"] == split and x["ordinal"] == i for i, x in enumerate(batch))
            and all(0 < x["targets"] and 0 < x["prompt"] for x in batch)
            and meta["count"] == collections.Counter(x["task"] for x in batch)
            and meta["targets"] == sum(x["targets"] for x in batch)
            and meta["total"] == sum(x["prompt"] + x["targets"] for x in batch)
            and meta["packed"] == plan[split],
            split,
        )
    for k, row in enumerate(updates):
        group = inputs[4 * k : 4 * (k + 1)]
        check(
            row["step"] == k + 1
            and row["n"] == sum(r["targets"] for r in group)
            and row["tokens"] == sum(r["prompt"] + r["targets"] - 1 for r in group)
            and 0 <= row["hits"] <= row["n"]
            and all(math.isfinite(x) for x in row.values()),
            f"update {k + 1}",
        )
    check(
        len(checks) == 420 and plan["checkpoints"] == [0, 25, 100, 225, 450, 675, 900],
        "dev schedule",
    )
    trajectory = []
    for k, entry in zip(plan["checkpoints"], table["checks"], strict=True):
        panel = [r for r in checks if r["step"] == k]
        hits = 0
        correct = []
        for i, (row, example) in enumerate(zip(panel, inputs[3600:], strict=True)):
            check(
                row["id"] == f"dev-{i}"
                and row["task"] == example["task"]
                and 0 <= row["hits"] <= row["n"] == example["targets"]
                and row["hits"] == row["base"] + row["gains"] - row["losses"],
                f"development {k} at {i}",
            )
            hits += row["hits"]
            if row["hits"] == row["n"]:
                correct.append(i)
        check(
            entry["step"] == k
            and len(correct) == entry["exact"]
            and entry["hits"] == hits
            and sum(r["n"] for r in panel) == entry["target"] == 2785
            and math.isclose(statistics.mean(r["ce"] for r in panel), entry["mean_ce"]),
            f"checkpoint {k}",
        )
        trajectory.append((k, len(correct), hits))
    winner = min(
        table["checks"][1:], key=lambda r: (-r["exact"], -r["hits"], r["mean_ce"], r["step"])
    )
    check(winner["step"] == table["selected"] and winner["sha256"] == ident["adapter"], "winner")
    print(f"{len(updates)} updates, {len(updates) * 4} exercises, selected update {winner['step']}")
    print("Teacher-forced development checks (update, complete, target hits)", trajectory)
    return {i for i, x in enumerate(panel) if x["hits"] == x["n"]}


def telemetry():
    """Integrate adjacent hwmon/PPT readings over the two logged intervals."""
    for name in ("capture", "train"):
        with (HERE / "training" / (name + "-sensor.csv")).open(encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            check(
                next(reader)
                == ["elapsed_s", "ppt_w", "edge_c", "available_gib", "swap_gib", "gtt_gib"],
                "sensor header",
            )
            data = [list(map(float, row)) for row in reader]
        check(len(data) == {"capture": 1916, "train": 10906}[name], "sampling")
        check(
            data[0][0] == 0
            and all(len(r) == 6 and all(math.isfinite(x) and x >= 0 for x in r) for r in data),
            "sensor values",
        )
        intervals = [(b[0] - a[0], (a[1] + b[1]) / 2) for a, b in itertools.pairwise(data)]
        check(all(0 < dt < 5 for dt, _ in intervals), "sampling gap")
        elapsed = data[-1][0]
        joules = math.fsum(t * p for t, p in intervals)
        check(
            round(joules / 3600000, 5) == {"capture": 0.12677, "train": 0.72006}[name],
            "PPT integral",
        )
        print(
            name,
            "sensor interval",
            round(elapsed, 1),
            "s, mean",
            round(joules / elapsed, 2),
            "W,",
            round(joules / 3600000, 5),
            "kWh, max edge",
            max(r[2] for r in data),
            "C, minimum available",
            round(min(r[3] for r in data), 2),
            "GiB",
        )

    with (HERE / "training" / "recorded-stages.csv").open(encoding="utf-8", newline="") as f:
        stages = list(csv.DictReader(f))
    check(len(stages) == 6 and float(stages[0]["start_s"]) == 0, "sensor stages")
    check(
        all(float(x["end_s"]) < float(y["start_s"]) for x, y in itertools.pairwise(stages)),
        "overlapping stages",
    )
    duration = energy = 0.0
    for stage in stages:
        t = float(stage["end_s"]) - float(stage["start_s"])
        wh = float(stage["watt_hours"])
        check(t > 0 and abs(wh * 3600 / t - float(stage["mean_w"])) < 0.0002, "mean PPT")
        energy += wh
        duration += t
    check(round(duration) == 35426 and round(energy, 3) == 1154.673, "recorded PPT total")
    print(
        "PPT total across six intervals:",
        round(energy / 1000, 3),
        "kWh in",
        round(duration),
        "seconds /",
        round(float(stages[-1]["end_s"])),
    )


def replay(ident):
    for lane, size in (("direct", 17), ("parked", 6)):
        rec = read(f"replay/{lane}.json")
        cases = rows(f"replay/{lane}.jsonl")
        summary = rec["summary"]
        check(
            rec["parked"] == (lane == "parked")
            and len(cases) == len({r["name"] for r in cases}) == size,
            lane,
        )
        check(all(rec[k] == ident[k] for k in ("binary", "adapter")), lane + " identity")
        count = total = 0
        for r in cases:
            a, b = r["fresh"], r["return"]
            check(
                a["reuse"] == 0 and 0 <= b["reuse"] <= r["keep"] < a["n"] and a["tokens"], r["name"]
            )
            for key in ("prefix", "n", "tokens", "fp32", "top5"):
                check(a[key] == b[key], r["name"] + " " + key)
            total += b["reuse"]
            count += b["reuse"] > 0
        check(
            count == summary["positive_reuse"] and total == summary["read_from_cache"],
            lane + " reuse",
        )
        for t in ("fresh", "return"):
            check(
                math.isclose(statistics.median(r[t]["ms"] for r in cases), summary["median_ms"][t]),
                t,
            )
        print(
            f"{lane} replay agreed on {size}/{size}. {count} had positive reuse ({total} tokens)."
        )


def controls(ident):
    names = [
        "published",
        "fresh-stock",
        "fresh-null",
        "fresh-candidate",
        "published-window",
        "window-stock",
        "window-null",
    ]
    neutral = read("controls/fresh-null.json")["adapter"]
    check(neutral and neutral != ident["adapter"], "neutral")
    panels = {}
    for name in names:
        panel = rows(f"controls/{name}.jsonl")
        origin = read(f"controls/{name}.json")
        if name.startswith("published"):
            check(origin["exe"].startswith("d5e10b15"), "published worker")
        else:
            check(origin["exe"] == ident["binary"], name)
        side = None
        if name.endswith("-null"):
            side = neutral
        if name == "fresh-candidate":
            side = ident["adapter"]
        check(origin["adapter"] == side, name + " sidecar")
        check(len(panel) == (22 if "window" in name else 76), name + " length")
        panels[name] = panel
    reused = 0
    for series in (names[0:3], names[4:]):
        for group in zip(*(panels[s] for s in series), strict=True):
            for key in ["i", "prompt", "n", "label", "sha", "answer", "ids"]:
                check(len({str(r.get(key)) for r in group}) == 1, series[0] + " " + key)
            reused += group[0].get("count", 1)
    print(
        f"Published, new single pass and neutral controls agreed on 98 probes ({reused} emitted tokens)."
    )
    results = collections.defaultdict(collections.Counter)
    for a, b in zip(panels["fresh-stock"], panels["fresh-candidate"], strict=True):
        check(all(a[k] == b[k] for k in ("i", "label", "kind", "prompt", "n")), "legacy pairing")
        x = a["answer"] == a["label"]
        y = b["answer"] == b["label"]
        results[a["kind"]].update(
            {
                "one": int(x),
                "two": int(y),
                "gain": int(y and not x),
                "loss": int(x and not y),
                "n": 1,
            }
        )
    print("Single token answers", {k: dict(v) for k, v in results.items()})


def break_even(arms):
    for group, topics in (
        ("coding", {"fresh"}),
        ("original42", {"fresh", "hard", "quick", "tools"}),
        ("choices", {"hard"}),
        ("direct", {"quick"}),
        ("schemas", {"typed"}),
    ):

        def read_lane(mode, topics=topics):
            picked = [r for r in arms[mode] if r["group"] in topics]
            wall = math.fsum(r["wall_s"] for r in picked)
            decode = math.fsum(r["timings"]["predicted_ms"] for r in picked) / 1000
            tokens = sum(r["timings"]["predicted_n"] for r in picked)
            check(tokens == sum(r["usage"]["completion_tokens"] for r in picked), "decode count")
            return wall, decode, tokens

        wall, decode, tokens = read_lane("two")
        reference = read_lane("stock-mtp")[0]
        budget = reference - (wall - decode)
        target = f"{tokens / budget:.2f} tok/s" if budget > 0 else "no finite rate"
        print(group, "two-pass decode needed to match MTP wall time with fixed outputs", target)


def http(ident):
    report = read("http/comparison.json")
    count = {
        "fresh": 14,
        "hard": 8,
        "tools": 8,
        "quick": 12,
        "typed": 12,
        "image": 4,
        "reuse": 5,
        "chart": 12,
    }
    draft = "stock-mtp"
    arms = {}
    body = None
    for v in ("one", "two", draft):
        root = Path("http") / v
        info = read(root / "identity.json")
        check(
            info["binary"] == ident["binary"] and info["mode"] == v and info["mtp"] == (v == draft),
            v,
        )
        check(info["context"] == 262144 and info["images"] and not info["smoke"], "worker profile")
        if v == "two":
            check(
                info["adapter"] == ident["adapter"]
                and info["wrong_pass_http_status"] == 400
                and info["params"]["loop-passes"] == "2",
                "loaded T2",
            )
        else:
            check(info["adapter"] is None and info["params"]["loop-passes"] is None, "reference")
        check(info in report["profiles"], "server identity")
        check(info["params"]["spec"] == ("3" if info["mtp"] else "2"), "draft depth")
        if v != draft:
            check(info["params"]["suffix-draft"] == "0", "unexpected suffix lookup")
        grade = read(root / "returns.checked.json")
        tests = {x["name"]: x for x in grade["rows"]}
        check(len(tests) == 14, "coding checks")
        for file, hashfile in [("returns.jsonl", "COMPLETE"), ("chart.jsonl", "chart.sha256")]:
            sha = hashlib.sha256((HERE / root / file).read_bytes()).hexdigest()
            if file == "chart.jsonl":
                check(sha == (HERE / root / hashfile).read_text().strip(), hashfile)
            if file == "returns.jsonl":
                check(sha == grade["redacted_rows"], "test panel")
        rx = rows(root / "returns.jsonl") + rows(root / "chart.jsonl")
        check(collections.Counter(r["group"] for r in rx) == count, "HTTP counts")
        request = [
            (r["name"], r["request_sha256"], r["effort"], r["limit"], r["usage"]["prompt_tokens"])
            for r in rx
        ]
        if body is None:
            body = request
        check(body == request and len({r[0] for r in request}) == 75, "request pairing")
        for r in rx:
            u = r["usage"]
            effort = "off" if r["group"] in ("quick", "image", "reuse") else "xhigh"
            check(
                r["effort"] == effort
                and u["prompt_tokens"] + u["completion_tokens"] == u["total_tokens"],
                "tokens",
            )
            check(
                0
                <= u["completion_tokens_details"]["reasoning_tokens"]
                <= u["completion_tokens"]
                <= r["limit"],
                "budget",
            )
            if r["group"] == "fresh":
                mark = tests[r["name"]]
                check(
                    r["answer_sha256"] == mark["answer_sha256"],
                    "code digest",
                )
                r["correct"] = (
                    not r["calls"] and r["finish"] == "stop" and mark["correct"] == mark["total"]
                )
                check(
                    mark["pass_all"] == r["correct"]
                    and not mark.get("error", "").startswith("harness_"),
                    "fixture verdict",
                )
            check(isinstance(r["correct"], bool), "missing verdict")
        arms[v] = rx
    for item in report["tables"]["values"]:
        for name, result in item["answers"].items():
            rec = next(r for r in arms[name] if r["name"] == item["name"])
            check(
                rec["answer_sha256"] == result["answer_sha256"]
                and rec["correct"] == result["correct"]
                and result["begins_with_expected"],
                "chart records",
            )
    break_even(arms)
    for group, group_size in count.items():
        panels = {k: [r for r in rs if r["group"] == group] for k, rs in arms.items()}
        for name, mode, right in (
            ("same-drafting", "one", "two"),
            ("running-default", draft, "two"),
        ):
            if group == "chart":
                scores = report["tables"]["scores"]
                matched = report["tables"]["comparisons"][mode]
            else:
                scores = matched = report[name][group]
            for arm in (mode, right):
                p = panels[arm]
                s = scores[arm]
                check(
                    sum(r["correct"] for r in p) == s["correct"] and len(p) == s["n"],
                    "outcome " + group,
                )
                check(
                    sum(r["usage"]["completion_tokens"] for r in p) == s["completions"],
                    "output count",
                )
                check(
                    sum(r["usage"]["completion_tokens_details"]["reasoning_tokens"] for r in p)
                    == s["reasoning"],
                    "reasoning count",
                )
                check(round(math.fsum(r["wall_s"] for r in p), 4) == s["seconds"], "time")
            pair = list(zip(panels[mode], panels[right], strict=True))
            check(
                [b["name"] for a, b in pair if not a["correct"] and b["correct"]]
                == matched["gains"],
                "gains",
            )
            check(
                [a["name"] for a, b in pair if a["correct"] and not b["correct"]]
                == matched["losses"],
                "losses",
            )
        print(
            group,
            "one / two / stock-mtp",
            *[sum(x["correct"] for x in p) for p in panels.values()],
            "out of",
            group_size,
        )


def direct_draft(ident):
    inputs = {r["name"]: r for r in read("http/checks.json")}
    path = Path("draft")
    probes = read(path / "deltas.json")
    deltas = {(r["comparison"], r["name"]): r for r in probes}
    check(len(probes) == len(deltas) == 22, "first score comparisons")

    def verify_delta(key, a, b):
        r = deltas[key, a["name"]]
        check(
            r["left"] == a["first"] and r["right"] == b["first"] and r["rows"] == 248320,
            "score identity",
        )
        same = a["first"] == b["first"]
        check(0 <= r["changed"] <= r["rows"] and same == (r["changed"] == 0), "changed scores")
        check(0 <= r["mean_abs"] <= r["max_abs"] and (not same or r["max_abs"] == 0), "score delta")
        check(0 <= r["left_top"] < 248320 and 0 <= r["right_top"] < 248320, "first decision")
        if same:
            check(r["left_top"] == r["right_top"], "first score choice")

    draft_files = None
    for mode in ("one", "two"):
        prefix = mode + "-ab"
        panel = read(path / (prefix + ".json"))
        check(
            not panel["draft_first"] and panel["binary"] == ident["binary"],
            "worker order",
        )
        check(panel["adapter"] == (ident["adapter"] if mode == "two" else None), "drafter sidecar")
        if draft_files is None:
            draft_files = panel["draft_files"]
        check(panel["draft_files"] == draft_files and len(draft_files) == 5, "MTP layer identity")
        arms = {}
        for arm in ("plain", "draft"):
            xs = rows(path / (prefix + "-" + arm + ".jsonl"))
            check(len(xs) == len({x["name"] for x in xs}) == 11, "direct probes")
            for x in xs:
                template = inputs[x["name"]]
                check(
                    x["prompt"] == template["hash"] and x["n"] == template["prompt"],
                    "probe template",
                )
                check(0 < x["emitted"] <= x["budget"] <= 256, "probe length")
                check(
                    0 <= x["accepted"] <= x["offered"] and 0 <= x["reused"] <= x["n"],
                    "probe draft counts",
                )
                if not x["name"].startswith("cache-"):
                    check(not x["reused"], "expected cold")
            agg = panel[arm]
            for k in ("emitted", "prompt_ms", "decode_ms", "wall", "offered", "accepted"):
                check(agg[k] == round(math.fsum(x[k] for x in xs), 5), "draft total " + k)
            check(
                (agg["offered"] > 0) == (arm == "draft")
                and agg["decode_tps"] == round(1000 * agg["emitted"] / agg["decode_ms"], 4),
                "proposal throughput",
            )
            arms[arm] = xs
        for x, y, z in zip(arms["plain"], arms["draft"], panel["pairs"], strict=True):
            check(
                x["name"] == y["name"] == z["name"] and x["budget"] == y["budget"],
                "same prompt",
            )
            verify_delta(prefix, x, y)
            for k, f in (
                ("same", "generation"),
                ("same_first", "first"),
                ("same_reuse", "reused"),
            ):
                check(z[k] == (x[f] == y[f]), "draft pairing " + f)
            check(0 <= z["common"] <= min(x["emitted"], y["emitted"]), "common prefix")
            check(z["same"] == (x["emitted"] == y["emitted"] == z["common"]), "fraction shared")
        print(
            prefix,
            "identical generations",
            sum(r["same"] for r in panel["pairs"]),
            "/ 11, decode",
            panel["plain"]["decode_tps"],
            panel["draft"]["decode_tps"],
        )


def development():
    panel = read("training/panel.json")["meta"]
    check(panel["trace"] == "empty-masked" and panel["effort"] == "xhigh", "training mode")
    check(panel["train"]["maximum"] == 4344, "longest input plus answer")
    scores = []
    for arm, exact, hits, n in [("one", 5, 2446, 7448), ("two", 57, 2781, 2785)]:
        answers = rows("development/" + arm + ".jsonl")
        check(len(answers) == 60, "development count")
        check(sum(x["new"] for x in answers) == n, "new tokens")
        check(sum(x["prompt"] for x in answers) == 72758, "total prompt")
        check(sum(x["exact"] for x in answers) == exact, "exact development")
        bits = []
        for i, r in enumerate(answers):
            check(r["index"] == i and r["reuse"] == 0 and r["new"] <= 160, "development protocol")
            check(r["exact"] == (r["target_hash"] == r["output_hash"]), "free generation hash")
            check(
                r["goal"] == len(r["scores"])
                and r["correct_prefix"]
                == next((i for i, b in enumerate(r["scores"]) if not b), r["goal"]),
                "forced scores",
            )
            bits.extend(r["scores"])
        check(len(bits) == 2785 and sum(bits) == hits, "development totals")
        scores.append(bits)
        print(arm, "development", exact, "free and", sum(bits), "forced")
    flips = collections.Counter(zip(*scores, strict=True))
    check((flips[0, 1], flips[1, 0]) == (337, 2), "development reversals")


def time_totals():
    for mode, coding, checks, elapsed, tokens, first42 in (
        ("one", 10, 204, 258.30, 11703, 29),
        ("two", 12, 261, 237.03, 7239, 33),
        ("stock-mtp", 11, 217, 168.77, 12151, 31),
    ):
        root = Path("http") / mode
        grades = read(root / "returns.checked.json")["rows"]
        answers = rows(root / "returns.jsonl")
        total = sum(x["total"] for x in grades)
        check(sum(x["pass_all"] for x in grades) == coding and total == 281, "coding")
        check(sum(x["correct"] for x in grades) == checks, "program checks")
        tests = [x for x in answers if x["group"] == "fresh"]
        check(abs(math.fsum(x["wall_s"] for x in tests) - elapsed) < 0.0051, "coding time")
        check(sum(x["usage"]["completion_tokens"] for x in tests) == tokens, "coding tokens")
        check(
            coding + sum(x["correct"] for x in answers if x["group"] in {"quick", "hard", "tools"})
            == first42,
            "original set",
        )
        print(mode, coding, "programs,", checks, "checks,", tokens, "tokens,", elapsed, "seconds")


if __name__ == "__main__":
    ident = read("identities.json")
    training(ident)
    telemetry()
    controls(ident)
    replay(ident)
    development()
    http(ident)
    direct_draft(ident)
    time_totals()

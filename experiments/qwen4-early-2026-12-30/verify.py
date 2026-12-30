"""Recompute the public tables with the Python standard library. No GPU or model required."""

import hashlib
import json
import math
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORIGINAL = ["stock", "neutral", "0", "25", "100", "225", "450", "675", "900"]
EXE = "ff1c55aefe5ce0e706a1459f29dc535f5513c470da4adea59b25bed27a4d1139"


def read(path):
    return json.loads((HERE / path).read_text(encoding="utf-8"))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify_files():
    files = set()
    for line in (HERE / "SHA256SUMS").read_text().splitlines():
        sha, name = line.split("  ", 1)
        p = HERE / name
        check(
            not p.is_symlink() and HERE in p.resolve().parents and name not in files,
            name,
        )
        check(hashlib.sha256(p.read_bytes()).hexdigest() == sha, name)
        files.add(name)
    actual = {
        p.relative_to(HERE).as_posix()
        for p in HERE.rglob("*")
        if p.is_file() and p.name != "SHA256SUMS" and "__pycache__" not in p.parts
    }
    check(files == actual, "inventory changed")


def probability(row):
    # The worker truncates by top-k, keeps a nucleus, then applies temperature.
    logs = row["logp"]
    index = row["rank0"]
    check(len(logs) == 20 and logs == sorted(logs, reverse=True), "top-k ordering")
    check(-1 <= index < 20 and all(math.isfinite(x) for x in logs), "log probabilities")
    cumulative = 0.0
    z = sum(math.exp(x) for x in logs)
    for count, x in enumerate(logs, 1):
        cumulative += math.exp(x) / z
        if cumulative >= 0.95:
            break
    if not 0 <= index < count:
        return 0.0
    weights = [math.exp((x - logs[0]) / 0.2) for x in logs[:count]]
    return weights[index] / sum(weights)


def forced(adapters):
    path = HERE / "conditional"
    rows = read("conditional/forced.json")
    check([x["arm"] for x in rows] == ORIGINAL, "missing original checkpoints")
    check(len({x["forced_ids_sha256"] for x in rows}) == 1, "forced inputs differ")
    print("Given a fixed history               P(exact 248)      weakest offset")
    for result in rows:
        arm = result["arm"]
        check(result["adapter"] == adapters[arm] and result["exe"] == EXE, arm)
        check((result["n"], result["reused"]) == (6180, 7450), "alignment")
        window = list(
            map(json.loads, (path / (arm + ".jsonl")).read_text().splitlines())
        )
        check([x["offset"] for x in window] == list(range(5932, 6180)), "offsets")
        ps = [probability(r) for r in window]
        p = math.prod(ps)
        i = ps.index(min(ps))
        check(
            round(p, 11) == result["conditional"] and i + 5932 == result["weakest"], arm
        )
        check(round(ps[i], 10) == result["pivot_p"], "weakest probability")
        check(
            round(math.prod(ps[:i] + ps[i + 1 :]), 10) == result["without_pivot"],
            "leave-one-out",
        )
        check(
            sum(x["rank0"] == 0 for x in window) == result["top1"], "first choice count"
        )
        check(ps.count(0.0) == result["excluded"], "outside sampling support")
        print(f"{arm:<35} {p:>12.5%} {i + 5932:>17}")
    raw = [(path / (arm + ".jsonl")).read_bytes() for arm in ORIGINAL[:3]]
    check(raw[0] == raw[1] == raw[2], "control window differs")


def generations(adapters):
    rows = read("replays.json")
    print(
        "Free generation                       ids   close    tool    edit   copied 256+"
    )
    counts = Counter()
    for r in rows:
        arm, seed = r["arm"], r["seed"]
        counts[arm, seed] += 1
        check(r["exe"] == EXE and r["adapter"] == adapters[arm], "wrong model")
        check(
            (r["temp"], r["top_k"], r["top_p"], r["cap"], r["reused"])
            == (0.2, 20, 0.95, 8192, 7450),
            "settings",
        )
        check(
            0 < r["n"] <= 8192 and abs(r["reported_n"] - r["n"]) <= 1,
            "generation length",
        )
        check(r["at_limit"] == (r["n"] == 8192 and not r["eos"]), "stop condition")
        if seed == 1 and arm in ("stock", "neutral", "900"):
            check(r["previous_matching_prefix"] == 384, "archive prefix")
        pos = [r["closed"], r["tool_start"], r["tool_end"]]
        complete = None not in pos and pos[0] < pos[1] < pos[2]
        parsed = bool(complete and r["calls"] and all(x["valid"] for x in r["calls"]))
        changed = bool(
            parsed and any(x["patch"] in ("implementation", "test") for x in r["calls"])
        )
        check(
            complete == r["request_complete"]
            and parsed == r["parseable"]
            and changed == r["valid_edit"],
            "tool event summary",
        )
        span = r["n"] if r["closed"] is None else r["closed"]
        for k in (32, 128, 256):
            c = r["reasoning_copies"]["copy_" + str(k)]
            pair = c["first_pair"]
            check(0 <= c["tokens_covered"] <= span, "copy range")
            check(bool(pair) == bool(c["tokens_covered"]), "copy marker")
            if pair:
                check(0 <= pair[0] <= pair[1] - k and pair[1] + k <= span, "overlap")
                check(k <= c["tokens_covered"] <= span - pair[1], "coverage")
        ncopy = r["reasoning_copies"]["copy_256"]["tokens_covered"]
        print(
            f"{arm + ' seed ' + str(seed):<34} {r['n']:>6} {r['closed']!s:>7} "
            f"{parsed!s:>7} {changed!s:>7} {ncopy:>10}"
        )
    check(
        counts == Counter((a, s) for a in adapters for s in (1, 2)),
        "missing or extra run",
    )
    check(len({(r["primer"], r["prompt"]) for r in rows}) == 1, "prompt differs")


def short_controls():
    template = None
    oracle = None
    print(
        "Short controls     code  hard   tool  direct  typed  image  reuse      generated"
    )
    for p in sorted((HERE / "controls").glob("*.json")):
        d = read(p)
        check(d["exe"] == EXE and len(d["scores"]) == 63, "suite worker")
        rows = d["scores"]
        signature = [
            (s["name"], s["request_sha256"], s["effort"], s["limit"]) for s in rows
        ]
        fixture = [d["grader"][k] for k in ("oracles", "image", "sandbox", "runtime")]
        template = template or signature
        oracle = oracle or fixture
        check(signature == template and fixture == oracle, "control inputs changed")
        groups = ("fresh", "hard", "tools", "quick", "typed", "image", "reuse")
        check(
            [sum(s["group"] == g for s in rows) for g in groups]
            == [14, 8, 8, 12, 12, 4, 5],
            "groups",
        )
        for r in rows:
            if r["group"] == "fresh":
                check(
                    r["passed"] == (r["passed_cases"] == r["total_cases"]),
                    "coding grade",
                )
        scores = [sum(s["passed"] for s in rows if s["group"] == g) for g in groups]
        print(
            f"{d['condition']:<18}"
            + "".join(f"{n:>6}" for n in scores)
            + f"{sum(s['n'] for s in rows):>16}"
        )


def audit_repetitions(adapters):
    rows = read("replays.json")
    cycles = read("tandems.json")
    actions = read("action-digests.json")
    check(
        cycles["original"]["tandem"]
        == {
            "offset": 3758,
            "period": 2174,
            "whole": 9,
            "span": 20818,
            "matched": 18644,
        },
        "original cycle",
    )
    check(cycles["original-truncated"]["tandem"]["period"] == 2174, "positive control")
    check(cycles["original-truncated"]["count"] == 8192, "positive matched cap")
    for s in (1, 2):
        check(
            len(
                {
                    x["ids_digest"]
                    for x in rows
                    if x["seed"] == s and x["arm"] in ("stock", "neutral", "0")
                }
            )
            == 1,
            "neutral ID parity",
        )
    for r in rows:
        key = f"{r['arm']}-s{r['seed']}"
        expected_len = r["closed"] if r["closed"] is not None else r["n"]
        check(cycles[key]["count"] == expected_len, "reasoning span")
        check(bool(actions[key]) == r["parseable"], "canonical action")
        if actions[key]:
            check(
                actions[key]["tool_names"] == [call["name"] for call in r["calls"]],
                "tool order",
            )
            check(
                actions[key]["suffix_length"] == r["n"] - r["tool_start"], "call suffix"
            )
    check(
        actions["100-s2"] == actions["450-s1"]
        and actions["100-s2"]["suffix_length"] == 51,
        "same selected tool",
    )
    print(
        "Paired totals               tools  edits   at cap   tandem   output        s     decode/s"
    )
    for a in adapters:
        xs = [x for x in rows if x["arm"] == a]
        repeated = sum(cycles[f"{a}-s{s}"]["tandem"] is not None for s in (1, 2))
        n = sum(x["n"] for x in xs)
        decode = (
            1000 * sum(x["reported_n"] for x in xs) / sum(x["decode_ms"] for x in xs)
        )
        seconds = sum(x["native_s"] for x in xs)
        print(
            f"{a:<28}{sum(x['parseable'] for x in xs):>5}{sum(x['valid_edit'] for x in xs):>7}"
            f"{sum(x['at_limit'] for x in xs):>9}{repeated:>9}{n:>9,}{seconds:>10.2f}{decode:>11.2f}"
        )


def supplements(adapters):
    fixtures = read("supplement/input-digests.json")

    def unique(c):
        return {(name, v) for name, vs in fixtures[c].items() for v in vs}

    a, b = unique("original"), unique("extra")
    check(
        (len(a), len(b), len(a & b), len(a | b)) == (257, 888, 7, 1138),
        "fixture overlap",
    )
    print(
        "Distinct inputs, keyed by problem:",
        len(a),
        "original,",
        len(b),
        "extra,",
        len(a & b),
        "shared,",
        len(a | b),
        "total",
    )
    chart_prompts = None
    reference = read("controls/one.json")["params"]
    arms = ["one", "stock-mtp", "25", "100", "two", "25p72"]
    for folder in ("controls", "chart", "supplement"):
        check(
            {
                p.stem
                for p in (HERE / folder).glob("*.json")
                if p.stem != "input-digests"
            }
            == set(arms),
            "missing control",
        )
    print("Code only       original  extra   unique  tok     secs   charts")
    for arm in arms:
        key = "900" if arm == "two" else "stock" if arm in ("one", "stock-mtp") else arm
        c = read("controls/" + arm + ".json")
        check(
            c["adapter"] == adapters[key] and c["condition"] == arm, "adapter mismatch"
        )
        expected = dict(reference)
        if key != "stock":
            expected.update({"loop-coda": "universal", "loop-passes": "2"})
        if arm == "stock-mtp":
            expected["spec"] = "3"
            expected["suffix-draft"] = None
        check(c["params"] == expected, "parameters")
        program = {r["name"]: r for r in c["scores"] if r["group"] == "fresh"}
        supplement = read("supplement/" + arm + ".json")
        check(
            supplement["input_digest"]
            == "7610f1048a1b3495f6bd36654fb9d2dad72b2773e27f51d1b282fc9a095bd673"
            and supplement["grader"] == c["grader"]["sandbox"],
            "extra fixture hash",
        )
        new = {r["name"]: r for r in supplement["rows"]}
        check(
            len(new) == len(supplement["rows"]) == len(program) == 14
            and set(new)
            == set(program)
            == set(fixtures["original"])
            == set(fixtures["extra"]),
            "tasks",
        )
        seen = {}
        for name, old in program.items():
            alt = new[name]
            check(
                old["answer_sha256"] == alt["answer_sha256"]
                and old["finish"] == alt["finish"],
                "different submission",
            )
            check(alt["total"] == 64, "extra count")
            for part, r, n, k in [
                ("original", old, old["total_cases"], old["passed_cases"]),
                ("extra", alt, alt["total"], alt["correct"]),
            ]:
                inputs = fixtures[part][name]
                failed = set(r.get("failed", range(n)))
                check(
                    n == len(inputs)
                    and 0 <= k <= n
                    and len(failed) == n - k
                    and failed <= set(range(n)),
                    "case score",
                )
                check(
                    ("failed" in r) or (r.get("error") and not k),
                    "unclassified failure",
                )
                for i, v in enumerate(inputs):
                    check(
                        seen.setdefault((name, v), i not in failed)
                        == (i not in failed),
                        "duplicate grade mismatch",
                    )
        check(
            set(seen) == a | b
            and sum(x["total_cases"] for x in program.values()) == 281,
            "coverage",
        )
        charts = read("chart/" + arm + ".json")
        prompts = [(x["name"], x["request_sha256"], x["effort"]) for x in charts]
        chart_prompts = chart_prompts or prompts
        check(
            len(set(prompts)) == len(prompts) == 12 and prompts == chart_prompts,
            "chart inputs",
        )
        print(
            f"{arm:<16} {sum(x['passed_cases'] for x in program.values()):>4} {sum(x['correct'] for x in new.values()):>7} {sum(seen.values()):>7} {sum(x['n'] for x in program.values()):>6} {sum(x['wall_s'] for x in program.values()):>8.2f} {sum(x['correct'] for x in charts):>6}"
        )


def original_records(training):
    root = HERE.parent / "qwen4-t2-2026-12-29"

    def lines(path):
        return [json.loads(row) for row in (root / path).read_text().splitlines()]

    history = lines("training/updates.jsonl")
    orig = read(root / "training/panel.json")["checks"]
    examples = [r for r in lines("training/inputs.jsonl") if r["split"] == "train"]
    checks = lines("training/checks.jsonl")
    check([r["ordinal"] for r in examples] == list(range(3600)), "training order")
    check([r["step"] for r in history] == list(range(1, 901)), "update order")
    print("Update      examples    development    training elapsed (s)")
    for r, old in zip(training[1:], orig, strict=True):
        s = int(r["arm"])
        check(
            s == old["step"] and r["adapter"] == old["sha256"],
            "original checkpoint identity",
        )
        check(all(old[k] == v for k, v in r["dev"].items()), "original dev panel")
        panel = [v for v in checks if v["step"] == s]
        check(
            len(panel) == 60
            and sum(v["hits"] == v["n"] for v in panel) == r["dev"]["exact"],
            "dev exact",
        )
        check(sum(v["hits"] for v in panel) == r["dev"]["hits"], "dev target hits")
        if s:
            items = examples[: 4 * s]
            lengths = [v["prompt"] + v["targets"] for v in items]
            check(
                max(lengths) == r["longest"]
                and sum(n > 4096 for n in lengths) == r["gt4096"],
                "example sizes",
            )
            check(len({v["task"] for v in items}) == r["families"], "families")
            check(history[s - 1]["rate"] == r["rate_fraction"], "learning rate")
        elapsed = history[s - 1]["elapsed"] if s else 0
        print(f"{s:>6}{4 * s:>14}{r['dev']['exact']:>14}/60{elapsed:>22,.2f}")
    for arm in ("one", "stock-mtp", "two"):
        prefix = "http/" + arm + "/"
        info = read(root / prefix / "identity.json")
        old = read(root / prefix / "returns.checked.json")
        new = read("controls/" + arm + ".json")
        check(
            info["binary"] == new["exe"]
            and info["params"] == new["params"]
            and info.get("adapter") == new["adapter"],
            "archived worker",
        )
        check(all(old[k] == v for k, v in new["grader"].items()), "archived grader")
        grades = {r["name"]: r for r in old["rows"]}
        for r, v in zip(new["scores"], lines(prefix + "returns.jsonl"), strict=True):
            check(
                all(
                    r[k] == v[k]
                    for k in (
                        "name",
                        "group",
                        "request_sha256",
                        "finish",
                        "limit",
                        "effort",
                        "wall_s",
                    )
                ),
                "archived request",
            )
            check(r["n"] == v["usage"]["completion_tokens"], "archived counts")
            check(
                all(v["timings"][k] == x for k, x in r["timings"].items()),
                "archived worker timers",
            )
            if r["group"] == "fresh":
                g = grades[r["name"]]
                check(
                    r["answer_sha256"] == g["answer_sha256"]
                    and r["passed_cases"] == g["correct"]
                    and r["total_cases"] == g["total"],
                    "original code grade",
                )
            else:
                check(r["passed"] == v["correct"], "original answer grade")
        for r, v in zip(
            read("chart/" + arm + ".json"), lines(prefix + "chart.jsonl"), strict=True
        ):
            check(all(r[k] == v[k] for k in r), "archived chart")
    print("Matched the original training and archived HTTP records.")


def rate_summary():
    print("14 programs       prompt/s     decode/s    accepted / proposed")
    for a in ("one", "stock-mtp", "25", "100", "two", "25p72"):
        runs = read("controls/" + a + ".json")["scores"]
        for r in runs:
            t = r["timings"]
            check(
                t["prompt_n"] + t["cache_n"] == r["prompt"]
                and t["predicted_n"] == r["n"],
                "program timing",
            )
            check(
                0 <= t["draft_n_accepted"] <= t["draft_n"]
                and (a == "stock-mtp" or not t["draft_n"]),
                "draft accounting",
            )
        programs = [r["timings"] for r in runs if r["group"] == "fresh"]

        def total(key, rows=programs):
            return sum(t[key] for t in rows)

        check(total("prompt_n") == 1560, "program prompt length")
        print(
            f"{a:<16}{1000 * total('prompt_n') / total('prompt_ms'):>9.2f}{1000 * total('predicted_n') / total('predicted_ms'):>14.2f}{total('draft_n_accepted'):>12} / {total('draft_n')}"
        )
    print("Native replay      prefill/s   decode/s")
    rows = read("replays.json")
    for arm in ORIGINAL:
        z = [r for r in rows if r["arm"] == arm]
        print(
            f"{arm:<16} {2 * 19394 * 1000 / sum(r['prefill_ms'] for r in z):>10.2f}{sum(r['reported_n'] for r in z) * 1000 / sum(r['decode_ms'] for r in z):>11.2f}"
        )


def followup():
    prior = HERE.parent / "qwen4-t2-2026-12-29"
    base = prior / "continuation"
    old = read(base / "plan.json")
    plan = read("action-25/plan.json")
    recipe = plan["recipe"]
    parent = read("controls/25.json")["adapter"]
    digest = hashlib.sha256(
        (json.dumps(recipe, sort_keys=True, separators=(",", ":")) + "\n").encode()
    )
    check(digest.hexdigest() == plan["recipe_sha256"], "follow-up recipe")
    check(
        old["worker"] == plan["worker"] == EXE
        and old["capture_worker"] == plan["capture_worker"],
        "worker pins",
    )
    check(
        recipe["parent"] == parent
        and old["recipe"]["parent"] == read("controls/two.json")["adapter"],
        "parent",
    )
    check(
        {k for k in recipe if recipe[k] != old["recipe"][k]} == {"parent", "sources"}
        and recipe.keys() == old["recipe"].keys(),
        "recipe changes",
    )
    check(
        recipe["sources"].keys() == old["recipe"]["sources"].keys()
        and [
            k
            for k in recipe["sources"]
            if recipe["sources"][k] != old["recipe"]["sources"][k]
        ]
        == ["update.py"],
        "trainer",
    )
    check(recipe["initial"] == 0.55 and recipe["maximum"] == 0.65, "row cap")

    def lines(p):
        return list(map(json.loads, p.read_text().splitlines()))

    training = lines(prior / "training/inputs.jsonl")
    examples = lines(base / "examples.jsonl")
    steps = lines(HERE / "action-25/updates.jsonl")
    check(
        len(steps)
        == len(recipe["anchors"])
        == len(set(recipe["anchors"]))
        == recipe["steps"]
        == 72,
        "72 steps",
    )
    check(sum(n < 100 for n in recipe["anchors"]) == 1, "anchor overlap")
    check(len(examples) == 216 + 8, "continuation examples")
    for i, (step, anchor) in enumerate(zip(steps, recipe["anchors"], strict=True)):
        check(
            step["step"] == i + 1 and all(math.isfinite(x) for x in step.values()),
            "update",
        )
        triple = examples[3 * i : 3 * i + 3]
        check(
            {r["kind"] for r in triple} == {"act", "recover", "gate"}
            and all(r["id"].startswith("train-") for r in triple),
            "training mix",
        )
        check(0 <= anchor < 3600 and training[anchor]["split"] == "train", "anchor")
        check(
            step["inputs"]
            == sum(r["positions"] for r in triple)
            + training[anchor]["prompt"]
            + training[anchor]["targets"]
            - 1,
            "input sizes",
        )
        check(
            step["n"]
            == sum(r["target"] - 1 for r in triple) + training[anchor]["targets"],
            "targets",
        )
        check(
            0 < step["mean_ratio"] <= step["max_ratio"] <= 0.650002
            and 0 <= step["stop_top"] <= 3,
            "norms",
        )
    variants = plan["exports"]
    check([x["extra"] for x in variants] == [0, 24, 48, 72], "export order")
    check(
        all(
            0 < x["mean_ratio"] <= x["max_ratio"] <= 0.650002
            and x["channels"] == 131072
            for x in variants
        ),
        "mixer caps",
    )
    check(
        variants[0]["changed"] == 16
        and abs(variants[0]["mean_ratio"] - 0.55) < 0.000002,
        "scaled start",
    )
    check(
        len({x["sha256"] for x in variants}) == 4
        and all(x["changed"] > 16 for x in variants[1:]),
        "learned exports",
    )
    print("Action decisions (fixed history)          close   recovery   target hits")
    for where, number in ((base, "900"), (HERE / "action-25", "25")):
        for i in (0, 72):
            rows = read(where / f"check-{i}.json")
            check(len(rows) == 8 and sum(r["n"] for r in rows) == 292, "decision set")
            check(
                all(
                    r["id"] == e["id"]
                    and r["kind"] == e["kind"]
                    and 0 <= r["correct"] <= r["n"]
                    for r, e in zip(rows, examples[216:], strict=True)
                ),
                "development mix",
            )
            close = sum(x["close_top"] for x in rows)
            recovery = sum(x["close_top"] for x in rows if x["kind"] == "recover")
            wanted = sum(x["correct"] for x in rows)
            print(
                f"{number + ' + ' + str(i):<42}{close}/8{recovery:>8}/3{wanted:>11}/292"
            )
    return variants[-1]["sha256"]


def mixer_rows():
    original = {
        int(r["arm"]): r["norms"]["mixers"]["l2"]
        for r in read("adapter-progress.json")
        if r["arm"] in ("25", "900")
    }
    limits = read("action-25/row-norms.json")
    print("Mixer output norms                 original    export    rows at 65% cap")
    plans = {
        25: read("action-25/plan.json"),
        900: read("../qwen4-t2-2026-12-29/continuation/plan.json"),
    }
    keys = [(k, v) for k in (25, 900) for v in (0, 24, 48, 72)]
    check([(v["parent"], v["extra"]) for v in limits] == keys, "row summary coverage")
    parents = {}
    for rec in limits:
        step = rec["parent"]
        export = plans[step]["exports"][rec["extra"] // 24]
        check(rec["adapter_sha256"] == export["sha256"], "mixer export")
        values = rec["layers"]
        check([v["layer"] for v in values] == list(range(12, 28)), "mixer indices")
        previous = [v["source_l2"] for v in values]
        check(parents.setdefault(step, previous) == previous, "parent norms changed")
        check(round(math.hypot(*previous), 8) == original[step], "parent L2")
        check(
            all(
                0 <= v["at_cap"] <= v["above_64"] <= v["rows"] == 8192
                and 0 < v["updated_l2"] <= v["source_l2"] * 0.650002
                for v in values
            ),
            "row bounds",
        )
        check(
            abs(sum(v["mean_ratio"] for v in values) / 16 - export["mean_ratio"])
            < 1e-6,
            "mean ratio",
        )
        n = sum(v["at_cap"] for v in values)
        if rec["extra"] == 0:
            check(
                not n
                and all(
                    abs(v["updated_l2"] / v["source_l2"] - 0.55) < 2e-6 for v in values
                ),
                "initial scaling",
            )
        norm = math.hypot(*(v["updated_l2"] for v in values))
        print(
            f"{step:3} + {rec['extra']:2}                         {original[step]:9.5f} {norm:9.5f}   {n:>7,} / 131,072  ({100 * n / 131072:.4f}%)"
        )


def main():
    verify_files()
    training = read("adapter-progress.json")
    adapters = {"stock": None, **{r["arm"]: r["adapter"] for r in training}}
    check(list(adapters)[:9] == ORIGINAL, "export order")
    for r in training:
        if "dev" in r:
            check(r["examples"] == int(r["arm"]) * 4, "training size")
            check(
                r["dev"]["count"] == 60 and r["dev"]["target"] == 2785,
                "dev denominator",
            )
    original_records(training)
    forced(adapters)
    generations(adapters)
    audit_repetitions(adapters)
    short_controls()
    supplements({**adapters, "25p72": followup()})
    mixer_rows()
    rate_summary()
    print(
        "Verified the receipts and recomputed the tables. Private generations were not rerun."
    )


if __name__ == "__main__":
    main()

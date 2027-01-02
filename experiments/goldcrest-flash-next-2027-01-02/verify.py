#!/usr/bin/env python3
"""Verify the Flash-Next evidence on a CPU with only Python's standard library."""
from collections import Counter, defaultdict
from pathlib import Path
import gzip
import hashlib
import json
import math
import re
import sys

ROOT = Path(__file__).resolve().parent
LAB = ROOT / "lab"
M = ROOT / "measurements"
IDENTITY = json.loads((ROOT / "identity.json").read_bytes())
sys.path.insert(0, str(ROOT / "projection"))
import replay


def check(value, *details):
    if not value:
        raise ValueError(details)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(values):
    return hashlib.sha256(" ".join(map(str, values)).encode("ascii")).hexdigest()


def hexadecimal(key):
    return isinstance(key, str) and re.fullmatch("[a-f0-9]{64}", key) is not None


def records(path):
    with (gzip.open(path, "rt", encoding="utf-8") if path.suffix == ".gz" else path.open(encoding="utf-8")) as f:
        return [json.loads(line) for line in f]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def key_by(rows, key):
    index = {x[key]: x for x in rows}
    check(len(index) == len(rows) and rows, "duplicate or empty", key)
    return index


def totals(rows):
    times = [n for row in rows for n in row["gaps_ns"]]
    inputs = sum(r["inputs"] for r in rows)
    prompt = sum(r["prefill_ms"] for r in rows)
    drafts = sum(r["drafted"] for r in rows)
    accepted = sum(r["accepted"] for r in rows)
    fields = dict(prompts=len(rows), tokens=sum(r["output_tokens"] for r in rows), inputs=inputs,
                  decode_gaps=len(times), decode_ns=sum(times), decode_tps=1e9 * len(times) / sum(times),
                  prefill_ms=prompt, sum_first_ns=sum(r["first_ns"] for r in rows),
                  verified=sum(r["verified"] for r in rows), accepted=accepted, drafted=drafts,
                  suffix=sum(r["suffix"] for r in rows), longest_gap_ns=max(times),
                  over_100ms=sum(v >= 100000000 for v in times), prefill_tps=1000 * inputs / prompt,
                  accept_rate=accepted / drafts if drafts else None)
    for name in ("code", "prose", "4k", "32k", "128k"):
        gaps = [n for r in rows if name in r["case"].split("_") for n in r["gaps_ns"]]
        fields[name + "_tps"] = len(gaps) * 1e9 / sum(gaps)
    return fields


def equal_totals(rows, expected):
    for k, v in totals(rows).items():
        if isinstance(v, float):
            check(math.isclose(v, expected[k], rel_tol=1e-12), k, v, expected[k])
        else:
            check(v == expected[k], k, v, expected[k])


def workers():
    workers = key_by(records(LAB / "workers.jsonl"), "run")
    patches = key_by(records(LAB / "patches.jsonl"), "file")
    binaries = {"stock": IDENTITY["ordinary_stock_sha256"]}
    for k, v in IDENTITY["release_controls"].items():
        binaries[k] = v["binary_sha256"]
    for file, item in patches.items():
        check(item["source"] == IDENTITY["base_commit"], file)
        check(sha(LAB / "patches" / file) == item["sha256"], file)
        binaries[Path(file).stem] = item["worker_sha256"]
    ledger = defaultdict(list)
    for row in records(LAB / "timing.jsonl"):
        label = row["run"]
        check(row["index"] == len(ledger[label]), label)
        check(hexadecimal(row["prompt_hash"]) and hexadecimal(row["output_hash"]), label)
        check(1 <= row["output_tokens"] <= row["cap"], label)
        check(len(row["gaps_ns"]) + 1 == row["output_tokens"], label)
        check(0 <= row["cached"] <= row["inputs"] and row["prefill_ms"] >= 0, label)
        check(all(isinstance(x, int) and x >= 0 for x in row["gaps_ns"]), label)
        check(0 < row["first_ns"] <= row["wall_ns"] - sum(row["gaps_ns"]), "time accounting", label)
        ledger[label].append(row)
    for label, item in workers.items():
        check(item["jobs"] == len(ledger[label]), label)
        check(item["sha256"] == binaries[item["worker"]], label, item["worker"])
        check(item["plan"]["name"] == label and item["argv"][0] == "--serve", label)
        check(item["env"]["STRATA_LOOP_VHEAD_ORDER"] == "tiled", label)
        if item["complete"]:
            check(item["ready_s"] and item["jobs"], "empty worker", label)
    check(set(workers) == set(ledger), "unknown worker")
    print(f"{len(workers)} recorded workers, {sum(map(len, ledger.values()))} requests, {len(patches)} source patches")
    return workers, ledger


def benchmark(workers, ledger):
    timing = defaultdict(list)
    for row in records(M / "timing.jsonl"):
        label, name = row["run"], row["case"]
        check([row["inputs"], row["prompt_hash"]] == IDENTITY["inputs_hashes"][name], name)
        check(row["output_tokens"] == row["cap"] == 512 and row["cached"] == 0, label, name)
        check(len(row["gaps_ns"]) == 511 and row["finish"] == "length", label, name)
        original = ledger[label][row["index"]]
        check(all(row[k] == v for k, v in original.items()), "worker mismatch", label)
        windows = row["windows"]
        check(all(0 <= a < w <= 8 and suffix in (0, 1) and ms >= 0 for w, a, suffix, ms in windows), label)
        check(len(windows) == row["verified"], label)
        check(sum(w-1 for w, _, _, _ in windows) == row["drafted"], label)
        check(sum(a for _, a, _, _ in windows) == row["accepted"] == 511-len(windows), label)
        check(sum(s for _, _, s, _ in windows) == row["suffix"], label)
        timing[label].append(row)
    reported = read(M / "series.json")
    check(set(timing) == set(key_by(reported["runs"], "run")), "run list")
    groups = defaultdict(list)
    for run in reported["runs"]:
        label = run["run"]
        check(run["sha256"] == workers[label]["sha256"], label)
        cases = list(IDENTITY["inputs_hashes"])
        check(len(cases) == 6 and run["order"] in ("forward", "reverse"), label)
        if run["order"] == "reverse":
            cases.reverse()
        check([r["case"] for r in timing[label]] == cases, label, "order")
        equal_totals(timing[label], run)
        check(run["decode_gaps"] == 3066 and run["tokens"] == 3072 and run["inputs"] == 385117, label)
        groups[run["series"]].extend(timing[label])
    check(groups.keys() == reported["series"].keys(), "series list")
    for group, rows in groups.items():
        item = reported["series"][group]
        equal_totals(rows, item)
        print(f"{group:22s} {len(rows):2d} requests  decode {item['decode_tps']:.4f}  "
              f"prefill {item['prefill_tps']:.4f}  worst gap {item['longest_gap_ns'] * 1e-6:.3f} ms")
    reference = {r["case"]: r["output_hash"] for r in timing["pureall"]}
    for label, rows in timing.items():
        if label == "stockall":
            check(sum(r["output_hash"] != reference[r["case"]] for r in rows) == 4, "stock differences")
        if label in ("all18", "puregpu", "sameall", "samerev", "ref22", "fwd05", "rev05", "fwd06", "rev06", "only06a", "only06b"):
            check(all(r["output_hash"] == reference[r["case"]] for r in rows), "aligned comparison", label)
    return timing


def prefixes(ledger):
    common = defaultdict(list)
    by_name = {tag: {r["case"]: r for r in rows} for tag, rows in ledger.items()}
    for p in records(M / "prefixes.jsonl"):
        a, b = p["reference"], p["candidate"]
        x, y = by_name[a][p["ref_case"]], by_name[b][p["case"]]
        check(x["prompt_hash"] == y["prompt_hash"], a, b)
        check([x["output_tokens"], y["output_tokens"]] == [p["ref_length"], p["length"]], a, b)
        n = min(p["ref_length"], p["length"])
        check(n == p["common"] and 0 <= p["matching_prefix"] <= p["equal_ids"] <= n, a, b)
        left, right = p["prefix_sha256"]
        for r, h in ((x, left), (y, right)):
            check(hexadecimal(h) and (r["output_tokens"] != n or r["output_hash"] == h), a, b)
        check((p["equal_ids"] == n) == (p["matching_prefix"] == n) == (left == right), a, b)
        common[a, b].append(p)
    check(common["pureall", "unfixed"][0]["matching_prefix"] == 9, "unfixed")
    check(common["pureall", "fixed"][0]["matching_prefix"] == 512, "fixed")
    return common


def quality(ledger):
    expected = read(ROOT / "checks/answers.json")
    prompts = read(ROOT / "checks/prompts.json")["qa"]
    check(len(expected) == len(prompts) == 112, "suite")
    results = defaultdict(list)
    for item in records(M / "quality.jsonl"):
        name, tag = item["case"], item["run"]
        key = expected[name]
        check(key["digest"] == digest(prompts[name]) == item["prompt_hash"], tag, name)
        check(key["cap"] == item["cap"] and key["group"] == item["group"], tag, name)
        raw = ledger[tag][len(results[tag])]
        check(all(raw[k] == v for k, v in item.items() if k not in ("grade", "group")), tag)
        results[tag].append(item)
    control = key_by(results["pureqa"], "case")
    for tag, rows in results.items():
        check(key_by(rows, "case").keys() == expected.keys(), tag)
        marks = Counter(x["group"] for x in rows if x["grade"] == "pass")
        changed = sum(row["output_hash"] != control[row["case"]]["output_hash"] for row in rows)
        tokens = sum(row["output_tokens"] for row in rows)
        if tag in ("pureqa", "qa18", "qagpu", "qa05", "qa06"):
            check(changed == 0 and tokens == 10947, tag)
            check(marks == {"json-direct": 29, "json-high": 6, "math-direct": 13, "math-high": 19}, tag)
        if tag == "dfqa":
            check(changed == 15 and sum(marks.values()) == 67, tag)
        print(f"{tag:16s} {sum(marks.values())}/112  {tokens} tokens  {changed} output hashes differ from ordinary")
    sys.path.insert(0, str(ROOT / "checks"))
    import tasks
    panel = tasks.runs()
    check(set(panel) == set(results), "answer set")
    comparisons = {k: tasks.changes(panel["pureqa"], v) for k, v in panel.items()}
    for tag in ("qa06", "pureqa"):
        r = comparisons[tag]
        check(r["all"]["unchanged"] == 112 and r["all"]["passed"] == 67, tag)
        check(r["json-direct"]["grades"] == {"pass": 29, "value": 34, "format": 1}, tag)
        check(r["json-high"]["grades"] == {"pass": 6, "value": 1, "length": 1}, tag)
        check(r["math-direct"]["grades"] == {"pass": 13, "incorrect": 7}, tag)
        check(r["math-high"]["grades"] == {"pass": 19, "incorrect": 1}, tag)
    check(comparisons["dfqa"]["all"]["gained"] == ["effort_06"], "JSON recovery")
    check(comparisons["dfqa"]["all"]["lost"] == ["effort_03"], "JSON regression")
    return results


def vectors(folder):
    suites = {}
    for path in sorted(folder.glob("*.jsonl.gz")):
        tag = path.name.split(".")[0]
        data = suites[tag] = key_by(records(path), "case")
        for r in data.values():
            n = r["output_tokens"]
            check(n == len(r["widths"]) == len(r["slots"]) == len(r["digests"]), tag)
            check(all(0 <= i < w <= 8 for i, w in zip(r["slots"], r["widths"])), tag)
            check(all(map(hexadecimal, r["digests"])), tag)
            check(hexadecimal(r["output_hash"]) and hexadecimal(r["prompt_hash"]), tag)
            check(r["hits"] is None or 0 <= r["hits"] <= r["lookups"], tag)
    return suites


def score_pair(suites, left, right, expected=0, compare_state=False):
    a, b = suites[left], suites[right]
    check(a.keys() == b.keys(), left, right, "different questions")
    shared = changed = 0
    for case, r in a.items():
        s = b[case]
        check((r["prompt_hash"], r["cap"]) == (s["prompt_hash"], s["cap"]), left, right, case)
        cancelled = case.endswith("-cancel")
        n = min(r["output_tokens"], s["output_tokens"])
        delta = sum(x != y for x, y in zip(r["digests"], s["digests"]))
        if expected == 0:
            check(cancelled or r["output_hash"] == s["output_hash"], left, right, case)
            check(cancelled or r["cached"] == s["cached"], left, right, case)
            if compare_state and not cancelled:
                for key in ("L", "gdn", "ple", "tail", "pooled", "kv", "ple_prev"):
                    check(r["state"][key] == s["state"][key], left, right, case, key)
        if left in ("sessref", "toggleauto") and delta:
            check(r["lookups"] - r["hits"] == 1, "expected one miss", left, case)
            check(r["output_hash"] == s["output_hash"], "expert residency changed IDs", case)
        changed += delta
        shared += n
    check(changed == expected, left, right, changed, expected)
    print(f"{left} / {right}  {shared} decisions  {changed} differing FP32 vectors")
    return shared


def numerical():
    suites = vectors(M / "scores")
    for tag, data in suites.items():
        if not tag.startswith("forced"):
            continue
        for key, r in data.items():
            name, width = key.rsplit("_", 1)
            ref = data[name + "_1"]
            check(int(width) in r["widths"], tag, key, "requested width absent")
            different = sum(a != b for a, b in zip(ref["digests"], r["digests"]))
            failures = 23 if tag == "forced0" and width == "8" else 0
            check(different == failures, tag, key, different)
            if not failures:
                check(r["output_hash"] == ref["output_hash"], tag, key)
        if tag not in ("forced0", "forced1", "forced5"):
            check(score_pair(suites, "forced5", tag) == 354, tag)
    check(score_pair(suites, "sessref", "sessgpu", 2) == 1921, "reference sessions")
    check(score_pair(suites, "toggleauto", "togglegpu", 4) == 302, "reference switches")
    check(score_pair(suites, "togglegpu", "toggle02", 70) == 302, "earlier pass switch")
    for tag in ("sess18", "sess02", "sess03", "sess04"):
        check(score_pair(suites, "sessgpu", tag, compare_state=True) == 1921, tag)
    for tag in ("toggle03", "viapassesp03"):
        check(score_pair(suites, "togglegpu", tag) == 302, tag)
    for tag in ("temperature1", "temperature3"):
        check(score_pair(suites, "tempgpu", tag) == 1792, tag)
        check(sum(r["non_argmax"] for r in suites[tag].values()) == 166, tag)
    for suffix in ("05", "06"):
        for base, prefix, total in (("togglegpu", "toggle", 302), ("sessgpu", "sess", 1921),
                                    ("tempgpu", "temp", 1792)):
            candidate = prefix + suffix
            if candidate in suites:
                n = score_pair(suites, base, candidate, compare_state=prefix == "sess")
                check(n == total, candidate)
                if prefix == "temp":
                    check(sum(r["non_argmax"] for r in suites[candidate].values()) == 166, candidate)
    return suites


def projection():
    base = ROOT / "projection"
    check(sha(base / "second_moment.npy") == "8ebecdcf59193946b30325faeabe7c37dc74a48ba9b3885b5fd1cc83a8e5c76b",
          "second moment")
    initial = [q for q in records(M / "subset.jsonl") if q["split"] == "held"]
    check(sum(r["positions"] for r in initial) == 4942 and sum(r["top1"] for r in initial) == 4889, "first screen")
    tests = key_by(records(M / "screen.jsonl"), "case")
    check(len(tests) == 48, "draft questions")
    for variant, kind, expected in zip(replay.VARIANTS, ("subset", "screen", "dense"), (2469, 2599, 2613)):
        groups = replay.load(variant)
        for label, rows in groups.items():
            x = tests[label]
            check(x["split"] == ("held" if int(label[-2:]) % 4 == 3 else "calibration"), label)
            check(x["anchors"] == len(rows) == 255 and x["positions"] == 7 * len(rows), label)
            check(sum(1 for h, _ in rows if h) == x[kind]["top1"], variant, label)
            check(sum(h for h, _ in rows) == x[kind]["matches"], variant, label)
        held = [rows for label, rows in groups.items() if tests[label]["split"] == "held"]
        check(sum(bool(h) for rows in held for h, _ in rows) == expected, kind)
        if kind == "screen":
            check(math.isclose(replay.simulate(held, "odds"), 48.5127547, abs_tol=1e-6), "cost replay")
    held = [r for r in tests.values() if r["split"] == "held"]
    check([sum(r[k] for r in held) for k in ("top1", "first_equal", "all_equal")] == [21324, 3040, 2889], "recall")
    print("Projection replay checked 3 heads x 12,240 anchors, with 3,060 held out per head")


def integrity():
    expected = {}
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        value, sep, key = line.partition("  ")
        check(sep and hexadecimal(value) and key not in expected, line)
        expected[key] = value
    files = {path.relative_to(ROOT).as_posix(): path for path in ROOT.rglob("*")
             if path.is_file() and "__pycache__" not in path.parts and path != ROOT / "SHA256SUMS"}
    check(files.keys() == expected.keys(), "file list", sorted(files.keys() ^ expected.keys()))
    for key, value in expected.items():
        check(sha(files[key]) == value, key)
    print(f"Verified {len(expected)} file digests")


def probes():
    folder = LAB / "probes"
    runs = key_by(records(folder / "commands.jsonl"), "run")
    required = {"att1", "mb1", "lora1", "hc5", "hc7", "h17x", "gdn20", "gdn21",
                "gdn22", "route23", "select1", "micro", "draft1", "wider", "steps16"}
    check(required.issubset(runs), "probe list", required - runs.keys())
    for tag, meta in runs.items():
        check(hexadecimal(meta["driver_sha256"]), tag)
        if tag == "micro":
            check(hexadecimal(meta["results_sha256"]), tag)
            continue
        path = folder / "logs" / (tag + ".txt")
        check(sha(path) == meta["output_sha256"], tag)
        lines = path.read_text().splitlines()
        data = [l.split() for l in lines]
        name = tag.removeprefix("rerun")
        if name == "att1":
            check(len(lines) == 592 and all(r[0] == "PASS" for r in data), tag)
        elif name in ("mb1", "lora1"):
            check(len(lines) == (128 if name == "mb1" else 1408) and all(int(r[5]) == 0 for r in data), tag)
        elif name.startswith(("eg", "expd", "gate")):
            check(lines[-1] == "native_expert_bench: 0 differing", tag)
            if name.startswith(("expd", "gate")):
                check(all(int(row[6]) == 0 for row in data if row[0] in ("D", "G")), tag)
        elif name in ("hc5", "hc7", "h17x", "h26x", "h29x"):
            check(data[-1] == ["sha256", "0f571e4369e03ef91589948106660121acf8b9814508ca9c8a39eac969966c88"], tag)
            check(all(r[r.index("rc") + 1] == "0" and len(r[r.index("rc") + 2:]) == 8 for r in data[:-1]), tag)
            if name == "h29x":
                check([int(r[1]) for r in data[:-1]] == [*range(16), *range(15, -1, -1)], tag)
        elif name in ("v30t", "v30a"):
            for count, frac in enumerate([1.0, 0.5], 1):
                obj = [json.loads(l) for l in lines if l.startswith("{")][count - 1]
                check(obj["steps"] == (12240 if name == "v30t" else 2866), tag)
                check(obj["changed"] > 0 and obj["first_fraction"] == frac, tag, count)
            check(sum(len(r) == 2 and hexadecimal(r[0]) for r in data) == 4, tag)
        elif name == "select1":
            check(lines.count("fails 0") == 5 and len(lines) == 445, tag)
        elif name in ("gdn20", "gdn21", "gdn22", "route23", "ws24", "ab25", "bf27", "q32"):
            expected = {"gdn20": 1200, "gdn21": 1520, "gdn22": 1520,
                        "route23": 304, "ws24": 224, "ab25": 416, "bf27": 640, "q32": 912}
            check(len(data) == expected[name], tag)
            keys = set()
            for row in data:
                key = tuple(map(int, row[:4]))
                check(key not in keys and 1 <= key[0] <= 8 and key[2] in (0, 1), tag, key)
                keys.add(key)
                rejected = name == "gdn22" and key[3] in (7, 8, 9, 10, 15, 16, 17, 18)
                check((int(row[4]) > 0) == rejected, tag, key, "wrong pass or rejection")
                check(len(row) >= 8 and all(0 < float(x) < 5000 for x in row[5:]), tag)
        elif name == "steps16":
            check(lines[0] == "n 48 steps 12240 complete 48 observed calls 4119", tag)
            check(sum("12240 rounds" in l for l in lines) == 3, tag)
            check(sum(len(r) == 2 and hexadecimal(r[0]) for r in data) == 6, tag)
    print(f"{len(runs)} probe runs, including expected rejections in eight convolution variants")


def width_sweep(workers, ledger):
    expected = {"pol19": [47.147, 47.954, 48.053, 48.643, 48.681, 48.764, 48.490, 48.475, 48.479],
                "pol19b": [50.385, 50.549, 51.159, 50.287]}
    for tag, rates in expected.items():
        choices = workers[tag]["plan"]["choices"]
        check(len(choices) == len(rates), tag)
        ids, gaps, rows = defaultdict(set), defaultdict(list), Counter()
        for row in ledger[tag]:
            name, code = row["case"].rsplit("-", 1)
            ids[name].add(row["output_hash"])
            gaps[int(code)].extend(row["gaps_ns"])
            rows[int(code), name] += 1
        check(all(len(x) == 1 for x in ids.values()), tag, "changed answer")
        check(len(ids) == (12 if tag == "pol19" else 6), tag)
        check(all(v == (1 if tag == "pol19" else 2) for v in rows.values()), tag)
        check(len(rows) == len(ids) * len(rates), tag)
        for i, rate in enumerate(rates):
            x = gaps[i]
            check(round(len(x)*1e9/sum(x), 3) == rate, tag, choices[i])
        print(f"{tag}  {len(ledger[tag])} requests with one output per prompt")


def captures(ledger, *, complete=True):
    """Match the controlled training schedule to all recorded calls, including the warm-up."""
    path = M / "calibration.json.gz"
    captures = key_by(json.loads(gzip.decompress(path.read_bytes())), "label")
    wanted = {"original", "repeat"} | ({"fixed"} if complete else set())
    check(set(captures) == wanted, "calibration captures")
    train = ledger["train"]
    check(len(train) == 50 and [r["case"] for r in train[:48]] == [f"synth{i:02}" for i in range(48)], "train")
    original, repeat = captures["original"], captures["repeat"]
    check(original["moment"] == sha(ROOT / "projection/second_moment.npy"), "moment")
    check(repeat["moment"] == "f2cdc2c466f27772428c4a1cc28d726d5d5825eb3d701c2ba4738120cc41b88b", "repeat digest")
    check(original["worker"] == repeat["worker"] == "tapper", "requested live capture")
    check(original["worker_sha256"] == repeat["worker_sha256"], "same executable for live captures")
    for key, sample in captures.items():
        check(len(sample["rows"]) == len(train), key)
        counts = [0, 0, 0]
        schedule = []
        for i, (src, row) in enumerate(zip(train, sample["rows"], strict=True)):
            fields = ["case", "prompt_hash", "output_tokens"]
            if key != "repeat":
                fields.append("output_hash")
            check(all(row[k] == src[k] for k in fields), key, i)
            check(hexadecimal(row["draft_input_sha256"]), key)
            check((row["first_mismatch"] is None) == (src["output_hash"] == row["output_hash"]), key, i)
            n = src["inputs"]
            for pos, width, hits, suffix in row["windows"]:
                check(n == pos and 0 <= hits < width <= 8 and suffix in (0, 1), key, i)
                n += hits + 1
                schedule.append([pos, width, suffix])
            check(n - src["inputs"] + 1 == src["output_tokens"], key, i)
            counts[2 if i >= 48 else int(i % 4 == 3)] += len(row["windows"]) * 7
        check(counts == sample["counts"] == [16156 if key == "repeat" else 16170, 4942, 595], key, counts)
        if key == "original":
            disk = [list(map(int, row.split())) for row in (ROOT / "projection/windows.txt").read_text().splitlines()]
            check(len(disk) == 3106 and disk[5:] == schedule, "capture windows")
            check(disk[:5] == [[14, 7, 0], [15, 1, 0], [16, 5, 0], [19, 8, 0], [24, 8, 0]], "warm-up")
    for field, expected in [("output_hash", [32]), ("draft_input_sha256", [2, 8, 20, 32]),
                            ("windows", [2, 7, 8, 11, 20, 31, 32, 41])]:
        observed = [i for i, (a, b) in enumerate(zip(original["rows"], repeat["rows"], strict=True))
                    if a[field] != b[field]]
        check(observed == expected, field, observed)
    check(repeat["rows"][32]["first_mismatch"] == 94, "repeated capture")
    if complete:
        fixed = captures["fixed"]
        check(fixed["worker"] == "tapsched", "controlled capture")
        for field in ("moment", "counts", "rank_sha256", "rows"):
            check(fixed[field] == original[field], "controlled capture", field)
    print(f"Calibration verified for {len(captures)} captures, including the changed answer in the timed repeat")


def drift(suites):
    """Stop at the first changed winner. Later decisions would have a different prefix."""
    observed = defaultdict(dict)
    for row in records(M / "drift.jsonl"):
        a, b = row["reference"], row["candidate"]
        case = row["case"]
        left, right = suites[a][case], suites[b][case]
        check(left["prompt_hash"] == right["prompt_hash"], case)
        offset = row["offset"]
        check(left["digests"][offset] == row["left"] != row["right"] == right["digests"][offset], a, b, case)
        check(row["pos"] == left["inputs"] - 1 + offset, case)
        check(math.isfinite(row["kl"]) and row["kl"] >= -1e-12, a, b, case)
        check(math.isfinite(row["max_abs"]) and row["max_abs"] >= 0, a, b, case)
        key = case, offset
        check(key not in observed[a, b], key)
        observed[a, b][key] = row["same_winner"]
    required = {("sessref", "sessgpu"): (2, 0), ("toggleauto", "togglegpu"): (4, 0),
                ("togglegpu", "toggle02"): (22, 2), ("clrref", "clr22"): (346, 1)}
    for (a, b), changes in observed.items():
        stats = len(changes), sum(not v for v in changes.values())
        if (a, b) in required:
            check(stats == required[a, b], a, b, stats)
        expected = set()
        for case, l in suites[a].items():
            r = suites[b][case]
            for i, (x, y) in enumerate(zip(l["digests"], r["digests"])):
                if x != y:
                    expected.add((case, i))
                    if not changes.get((case, i), True):
                        break
        check(expected == changes.keys(), "drift ledger", a, b)
    check(required.keys() <= observed.keys(), "missing drift tests")
    print(f"Checked {sum(len(z) for z in observed.values())} differing score vectors on common greedy histories")


def release_bench(ledger):
    """Check the clean build and its public control separately from development runs."""
    sys.path.insert(0, str(ROOT / "checks"))
    import bench

    folder = M / "release"
    expected = {}
    for line in (folder / "SHA256SUMS").read_text(encoding="ascii").splitlines():
        value, sep, key = line.partition("  ")
        check(sep and hexadecimal(value) and key not in expected, line)
        expected[key] = value
    old = IDENTITY["release_controls"]["r22"]
    fast = IDENTITY["production"]
    profiles = {
        "ordinary": ("ordinary", IDENTITY["ordinary_stock_sha256"], False),
        "fast": ("fast", fast["binary_sha256"], False),
        "published": ("stock", old["binary_sha256"], False),
    }
    check(hexadecimal(old["archive_sha256"]) and old["archive_bytes"] == 29845235, "R2.2 archive")
    check(re.fullmatch(r"[a-f0-9]{40}", fast["engine"]), "release engine")
    check(len(set(p[1] for p in profiles.values())) == 3, "separate controls")
    plans = {
        label: (profile, order == "reverse")
        for profile in profiles
        for order in (["forward"] if profile == "ordinary" else ["forward", "reverse"])
        for label in ([profile] if profile == "ordinary" else [profile + "-" + order])
    }
    names = {f"{k}/{p}" for k in plans for p in ("plan.json", "timing.jsonl")}
    check(expected.keys() == names, "incomplete release digest list")
    for rel, value in expected.items():
        check(sha(folder / rel) == value, rel)
    answers = {}
    for tag, (profile, reverse) in plans.items():
        mode, digest, resident = profiles[profile]
        plan, rows = bench.read_run(folder / tag)
        check(plan == dict(mode=mode, worker=digest, reverse=reverse, all_experts=resident,
                           hash_all=False, mmap_only=False), "release launch", tag)
        if profile == "ordinary":
            answers = {r["case"]: r["output_hash"] for r in rows}
            for control in ("pureall", "ref22", "puregpu"):
                if control in ledger:
                    check(answers == {r["case"]: r["output_hash"] for r in ledger[control]}, "ordinary benchmark", control)
    pairs = {}
    for profile in ("published", "fast"):
        paths = [folder / f"{profile}-{order}" for order in ("forward", "reverse")]
        record = pairs[profile] = bench.summarize(paths, answers)
        check(record["decode_gaps"] == 6132 and record["prompts"] == 12, profile)
        if profile == "fast":
            check(not record["different_replies"], "release output", record["different_replies"])
        print(f"Release comparison {profile:10}  {record['decode_tps']:.4f} tok/s  "
              f"{record['identical_replies']}/12 ordinary replies  max gap {record['longest_gap_ms']:.3f} ms")
    gain = (pairs["fast"]["decode_tps"] / pairs["published"]["decode_tps"] - 1) * 100
    print(f"Clean build vs R2.2  {gain:+.4f}%  {pairs['fast']['identical_replies'] * 512:,} matching tokens")
    return pairs


def check_costs(ledger):
    import prices
    prices.run("cstep", ledger)


def verify_timelines(workers, ledger):
    sys.path.insert(0, str(LAB / "probes"))
    import timeline
    samples = {}
    for path in sorted((M / "timelines").glob("*.jsonl.gz")):
        tag = path.name.split(".")[0]
        item = workers[tag]
        check(item["complete"] and item["plan"]["profile"], tag)
        check(item["env"]["GPU_FORCE_QUEUE_PROFILING"] == "1", tag)
        [r] = ledger[tag]
        spans = timeline.read(path)
        timeline.check(spans)
        check(spans[0]["position"] == r["inputs"], tag)
        # The last selection has no next selection to delimit its duration.
        n = r["inputs"] + r["output_tokens"] - 1
        check(1 <= n - spans[-1]["position"] - spans[-1]["accepted"] - 1 <= 8, tag)
        check(all(x["suffix"] in (0, 1) and x["trace_ms"] > 0 for x in spans), tag)
        samples[tag] = spans
    check({"prof2", "prof3", "prof4", "pr9", "p06sync", "prof06"} <= samples.keys(), "missing timeline")
    print(f"Checked {len(samples)} profiles and {sum(map(len, samples.values()))} device intervals")
    return samples


def operator_times():
    sys.path.insert(0, str(LAB / "probes"))
    import times

    expected = {
        "gdn20": (57.767, 51.927), "route23": (8.913, 6.010), "ws24": (419.583, 91.010),
        "ab25": (6.237, 4.183), "h26x": (61.040, 54.859), "bf27": (16.562, 11.803),
        "h29x": (53.792, 53.371), "q32": (113.911, 107.853),
    }
    check(expected.keys() == times.PICKS.keys(), "operator log coverage")
    for tag in [*expected, "gdn21", "gdn22"]:
        path = LAB / "probes/logs" / (tag + ".txt")
        samples, rejected = times.collect(path.read_text(encoding="ascii").splitlines())
        check(sum(rejected.values()) == (640 if tag == "gdn22" else 0), tag)
        if tag in expected:
            got = tuple(round(times.means(samples[k])[0], 3) for k in (0, times.PICKS[tag]))
            check(got == expected[tag], tag, got)
    print("Operator table matches raw batch timings for eight comparisons")


def short_workers(workers, ledger):
    sys.path.insert(0, str(LAB))
    import short

    raw = json.loads(gzip.decompress((LAB / "short.json.gz").read_bytes()))
    short.measure(ledger, raw)
    for (a, b), (before, after) in zip(short.PAIRS, [(47.7842, 47.9167), (47.9446, 47.8576),
                                                      (48.1641, 48.0505), (47.4724, 48.7699),
                                                      (47.1546, 48.7365)], strict=True):
        for tags, rate in ((a, before), (b, after)):
            check(all(k in raw and workers[k]["complete"] for k in tags), tags)
            rows = [r for t in tags for r in ledger[t]]
            gaps = [n for r in rows for n in r["gaps_ns"]]
            check(len(gaps) == 3572 and round(short.rate(gaps), 4) == rate, tags)
    check(all(sum(r["output_tokens"] for r in ledger[k]) == 1792 for k in raw), "short output sizes")
    print(f"Checked {len(raw)} short workers against the same six answers")


def image_checks(ledger, suites):
    files = read(M / "images.json")
    check(files["gpu"] and files["red"] != files["blue"], "image fixtures")
    check(files["reader"] == "57d508f4653ed2d93d1268d56702171620d636123e2c3307d1e94866f48c376e", "image reader")
    check(files["mmproj"] == "b1a82259702816a5330d7bd7607cd9676b11780e79ff7348c21103ff3ce49bd0", "projector")
    checks = defaultdict(list)
    for row in records(M / "pictures.jsonl"):
        tag, case = row["run"], row["case"]
        record = ledger[tag][len(checks[tag])]
        vector = suites[tag][case]
        check(row["expected"] in ("red", "blue") and row["expected"] == case[:-1], tag, case)
        check(row["grade"] == "correct" and row["finish"] == "stop", tag, case)
        for key in ("case", "inputs", "prompt_hash", "output_hash", "output_tokens", "finish", "cached"):
            check(row[key] == record[key] == vector[key], tag, case, key)
        check(row["inputs"] == 87 and vector["expert_slots"] == 24576, tag, case)
        checks[tag].append(row)
    check({"clrref", "clr22", "clr03"} <= set(checks), "image coverage")
    for tag, rows in checks.items():
        check([r["cached"] for r in rows] == [0, 42, 42, 82, 42, 82, 82, 82], tag)
        differences = [b["case"] for a, b in zip(checks["clrref"], rows, strict=True)
                       if a["output_hash"] != b["output_hash"]]
        check(differences == (["red0"] if tag == "clr22" else []), tag, differences)
        if tag != "clrref":
            n = score_pair(suites, "clrref", tag, 363 if tag == "clr22" else 0)
            check(n == (401 if tag == "clr22" else 404), tag)
    print(f"Checked image grading and prefix reuse for {8 * len(checks)} requests")


def prompt_splits(suites):
    tags = sorted(k for k in suites if k.startswith("cuts"))
    control = suites["cutsref"]
    check(len({row["output_hash"] for row in control.values()}) == 1, "boundary reply")
    check(len({d for r in control.values() for d in r["digests"]}) == 45, "boundary scores")
    for tag in tags:
        obs = suites[tag]
        check(list(obs) == list(control), "split cases", tag)
        check([r["cached"] for r in obs.values()] == [0, 4080, 4081, 3968, 4089, 4088, 4090, 4095,
                                                    4082, 4065, 3969, 0], "prefix reuse", tag)
        check(all(r["inputs"] == 4097 and r["output_tokens"] == 5 for r in obs.values()), tag)
    check(score_pair(suites, "cutsref", "cuts22", 60) == 60, "limited R2.2")
    for tag in ("cuts05", "cuts06"):
        if tag in suites:
            check(score_pair(suites, "cutsref", tag) == 60, tag)
    print(f"Boundary records cover {len(tags)} workers and {12 * len(tags)} replies")


def command_checks(ledger, grades, scores):
    """Match the reproduction CLI to earlier ordinary and diagnostic runs."""
    checks = {
        "viaimages06": ("pictures", "clrref", 8),
        "viacuts06": ("cuts", "cutsref", 12),
        "viaforced06": ("forced", "forced5", 14),
        "viapasses06": ("passes", "togglegpu", 28),
        "viaqa06": ("qa", "pureqa", 112),
        "viaseed06": ("sampling", "tempgpu", 16),
        "viasess06": ("sessions", "sessgpu", 44),
        "viastress06": ("stress", "deepgpu", 40),
        "viashort06": ("short", "both18", 6),
        "cand06six": ("six", "refsix", 6),
    }
    by_run = defaultdict(list)
    for row in records(M / "tool-checks.jsonl"):
        by_run[row["run"]].append(row)
    marks = {r["case"]: r["grade"] for r in grades["pureqa"]}
    for tag, rows in by_run.items():
        suite, base, size = checks[tag]
        check(len(rows) == size and len(key_by(rows, "case")) == size, tag, "case count")
        ref = scores[base] if base in scores else key_by(ledger[base], "case")
        check(ref.keys() == {r["case"] for r in rows}, tag, "case list")
        for r in rows:
            case = r["case"]
            ordinary = ref[case]
            check(r["suite"] == suite and r["reference"] == base, tag, "control")
            for k in ("inputs", "prompt_hash", "cap", "finish"):
                check(r[k] == ordinary[k], tag, case, k)
            if case.endswith("-cancel"):
                n = r["output_tokens"]
                target = r["reference_length"]
                check(target == ordinary["output_tokens"] and min(n, target) > 0, tag, case)
                if n <= target:
                    check(r["shared_hash"] == r["output_hash"], tag, case)
                if target <= n:
                    check(r["shared_hash"] == ordinary["output_hash"], tag, case)
            else:
                for k in ("cached", "output_tokens", "output_hash"):
                    check(r[k] == ordinary[k], tag, case, k)
            if suite in ("qa", "pictures"):
                check(r["grade"] == (marks[case] if suite == "qa" else "correct"), tag, case)
            if tag in scores:
                check(all(scores[tag][case][k] == r[k] for k in
                          ("output_hash", "inputs", "prompt_hash", "cap", "finish", "output_tokens", "cached")),
                      tag, case, "score record")
        if suite in {"six", "forced", "pictures", "passes", "cuts", "stress"}:
            n = score_pair(scores, base, tag)
            check(n == sum(r["output_tokens"] for r in rows), tag, "decision count")
    print(f"Checked {sum(map(len, by_run.values()))} requests through the reproduction CLI on {len(by_run)} suites")
    return set(by_run)


def service_checks(ledger):
    source = read(M / "launch.json")
    check(hexadecimal(source["normalized_r22_default"]), "R2.2 argument record")
    stdio = defaultdict(list)
    for row in source["stdio"]:
        tag = row["run"]
        ref = ledger["pureall" if tag == "webbench" else "a7same"][len(stdio[tag])]
        for field in ("case", "inputs", "prompt_hash", "cap", "output_tokens", "finish"):
            check(row[field] == ref[field], "stdio", tag, field)
        if row["mode"] == "fast":
            check(row["output_hash"] == ref["output_hash"], "fast stdio", tag)
        check(row["package"] in ("r22", "preview", "archive", "public"), tag)
        stdio[tag].append(row)
    check({"prraw", "prbase2", "origdefault"} <= stdio.keys(), "missing stdio baseline")
    for tag, rows in stdio.items():
        check(len(rows) == (6 if tag == "webbench" else 4), "stdio request count", tag)
        if tag != "webbench":
            control = "prraw" if rows[0]["mode"] == "fast" else "origdefault"
            keys = ("output_hash", "cached", "mode", "prompt_hash", "output_tokens")
            check(all(a[k] == b[k] for a, b in zip(rows, stdio[control]) for k in keys), tag)
    check([a["case"] for a, b in zip(stdio["origdefault"], stdio["prraw"])
           if a["output_hash"] != b["output_hash"]] == ["chat", "reason"], "default and fast responses")
    http = defaultdict(list)
    for row in source["http"]:
        check(row["correct"] and hexadecimal(row["digest"]) and row["tokens"] > 0 and row["cached"] >= 0,
              "HTTP answer", row["run"])
        http[row["run"]].append(row)
    check({"prhttp", "primages"} <= http.keys(), "missing HTTP baseline")
    for tag, rows in http.items():
        check(len(rows) in (3, 7), tag)
        check([r["stream"] for r in rows[:3]] == [False, True, False], tag)
        check(rows[0]["digest"] == rows[1]["digest"] != rows[2]["digest"], "streaming", tag)
        check([r["image"] for r in rows[3:]] == (["red", "blue"] * 2 if len(rows) == 7 else []), tag)
        check(all(r["prompt_tokens"] == 46 and r["cached"] < 46 for r in rows[3:]), "image prompts", tag)
    print(f"Checked {len(source['stdio'])} stdio and {len(source['http'])} HTTP replies")
    return set(stdio), set(http)


def inputs():
    """Relate upstream revisions, the pack, repeat build and published prompts."""
    provenance = read(M / "inputs.json")
    charts = IDENTITY["model_files"]
    production = IDENTITY["production"]
    check(IDENTITY["gpu_devices"] == 1 and IDENTITY["loop_passes"] == 2 and
          IDENTITY["vheads"] == "tiled" and IDENTITY["kv"] == "int8", "run configuration")
    check(re.fullmatch(r"[a-f0-9]{40}", provenance["control"]), "control source")
    check(provenance["rebuild"] == {"worker": production["binary_sha256"], "engine": production["engine"]},
          "repeat build")
    names = {path for path in charts if path.startswith(("adapter/", "UD-Q4_K_XL/"))}
    image = read(M / "images.json")
    check(len(provenance["model"]) == 7 and len(names) == 6, "public model files")
    for item in provenance["model"]:
        check(re.fullmatch("[a-f0-9]{40}", item["revision"]), item["path"])
        k = item["path"]
        if k.startswith("mmproj"):
            check(item["sha256"] == image["mmproj"] and item["bytes"] == 907543008, k)
            continue
        if k.startswith("ckpt_"):
            k = f"adapter/{k}"
        check(k in names and charts[k]["bytes"] == item["bytes"] and charts[k]["sha256"] == item["sha256"], k)
        names.remove(k)
    tuned = provenance["tuned"]
    check(not names and tuned["vocabulary_sha256"] == charts["control/draft_vocab.bin"]["sha256"], "draft vocabulary")
    check(charts[tuned["path"]] == {"sha256": tuned["sha256"], "bytes": tuned["bytes"]}, "tuned drafter")
    initial = IDENTITY["original_path_dependent_file"]
    check(hexadecimal(charts[initial["file"]]["canonical_sha256"]), "canonical conversion manifest")
    n = sum(q.get("bytes", initial["bytes"]) for k, q in charts.items() if k != "projection")
    check(n == IDENTITY["verified_bytes"] == 113451785398, "measured byte count")
    check(len(charts) - 1 == IDENTITY["verified_files"] == 19, "measured file count")
    check(charts["projection"]["bytes"] == 36454400 and charts["projection"]["sha256"] ==
          "6b56fc591a7db057c54e8c3d7c1a8d49e39ba8fd4891b71273c54912081d2c22", "draft projection")
    runtime = provenance["runtime"]
    check(runtime["bytes"] == 271278018 and runtime["sha256"] ==
          "0f23bf7e320f691dd4f4ddeaebee827f9d7fa456da57318da94502a2ebb18454", "runtime")
    check(runtime["images"]["strata-vision-hip"] == image["reader"], "GPU image reader")
    check(sum(n for n, _ in IDENTITY["inputs_hashes"].values()) == 385117, "prompt lengths")
    print("Checked the input ledger, public revisions, recompiled worker and runtime fingerprints")


def release_rounds(results):
    import latency
    import windows
    import resources

    for run, sample in resources.summaries().items():
        _, jobs = latency.bench.read_run(M / "release" / run)
        check(sample["elapsed"] >= sum(x["wall_ns"] for x in jobs) / 1e9, run, "sample duration")
        check(sample["peak_gtt_gib"] > 70 and sample["peak_c"] < 94 and sample["min_available_gib"] > 5,
              run, "capacity or temperature")
    timing = latency.summary(M / "release")
    check(len(timing) == 26 and timing["all"]["fast"]["equal"] == 12, "release timing comparisons")
    profiles = windows.profiles()
    tails = {}
    for tag, record, row in windows.recorded():
        previous = tails.setdefault(row["output_hash"], record["tail_hash"])
        check(previous == record["tail_hash"], "inconsistent hash of final 511 tokens", tag, row["case"])
    for arm, slots in (("fast", 24576), ("published", 24575)):
        data = profiles[arm]
        stats = timing["all"][arm]
        check(data["expert_slots"] == [slots], arm, "cache capacity")
        check(data["intervals"] == stats["gaps"] == 6132, arm)
        check(data["rounds"] + data["accepted"] == stats["gaps"], arm)
        check(math.isclose(data["elapsed_s"], stats["decode_s"]), arm)
        check(math.isclose(1000 * data["tokens_per_round"] / data["ms_per_round"], stats["decode_tps"]), arm)
        check(stats["equal"] == results[arm]["identical_replies"], arm)
        check(math.isclose(stats["decode_tps"], results[arm]["decode_tps"]), arm)
        check(stats["p95_ms"] <= stats["p99_ms"] <= stats["longest_ms"], arm)
        for part in ("prose", "code", "4k", "32k", "128k"):
            p, scores = profiles[f"{arm}/{part}"], timing[part][arm]
            check(p["intervals"] == scores["gaps"] and math.isclose(p["elapsed_s"], scores["decode_s"]), arm, part)
    check(profiles["ordinary"]["rounds"] == 3066 and profiles["ordinary"]["expert_slots"] == [24575],
          "no draft control")
    print(f"Checked 30 request traces and {len(timing)} paired timing groups")
    return timing, profiles


def verify_series():
    sys.path.insert(0, str(ROOT / "checks"))
    import series

    data = series.summaries()
    for control, candidate, same in [
        ("published", "fitted", False),
        ("published", "p06", False),
        ("aligned", "p06", True),
        ("published-mmap", "p06-mmap", False),
    ]:
        if candidate not in data:
            continue
        result = series.comparison(data, control, candidate, same)
        angles = result["all"]
        for key in ("before", "after"):
            check(angles[key]["prompts"] == 12 and angles[key]["decode_intervals"] == 6132, control, candidate)
        print(f"Paired runs {control} to {candidate}  {angles['change_pct']:+.3f}%  "
              f"{angles['saved_s']:.3f} s saved")


def coverage(workers, ledger, scores, suites):
    required = ("quick06", "static06", "qa06", "sess06", "toggle06", "temp06", "clr06")
    sha256 = IDENTITY["production"]["binary_sha256"]
    table = IDENTITY["model_files"]["projection"]["sha256"]
    for tag in required:
        run = workers[tag]
        check(run["complete"] and run["worker"] == "p06" and run["sha256"] == sha256, tag)
        check(run["env"]["GOLDCREST_FLASH_T2"] == "1" and run["env"]["STRATA_DF2_HEAD"] == "native", tag)
        check(run["projection_sha256"] == table, tag)
    check(workers["forced06"]["worker"] == "p06d" and workers["forced06"]["sha256"] != sha256,
          "diagnostic worker")
    for tag in ("sess06", "temp06", "toggle06", "clr06", "forced06", "viacuts06", "viaimages06"):
        check(all(entry["expert_slots"] == 24576 for entry in scores[tag].values()), tag, "expert residency")
    check(suites == {"viaimages06", "viacuts06"}, "integration suites")
    for baseline in ("pureall", "ref22"):
        check(len(ledger[baseline]) == 6 and all(item["output_tokens"] == 512 for item in ledger[baseline]),
              "ordinary reference", baseline)
    print("Release worker, diagnostic worker, ordinary controls and CLI coverage checked")


def archive_records(launch):
    path = M / "archive.json"
    if not path.exists():
        return
    sys.path.insert(0, str(ROOT))
    import check_release
    info = read(path)
    check(info["name"] == check_release.ASSET and info["title"] == check_release.TITLE, info["name"])
    check(info["tag"] == "v2027.1.2" and re.fullmatch("[a-f0-9]{40}", info["commit"]), info["tag"])
    check(info["bytes"] > 36454400 and hexadecimal(info["sha256"]), "archive file")
    check(len(info["scripts"]) == 5 and all(map(hexadecimal, info["scripts"].values())), "script hashes")
    page = (ROOT / "RELEASE.md").read_text(encoding="utf-8")
    for key in ("name", "commit", "sha256", "tag"):
        check(info[key] in page, "archive note", key)
    stdio, http = launch
    check({"prraw", "prbase2"} <= stdio, "launcher stdio")
    check({"primages", "prhttp"} <= http, "launcher HTTP")
    print("Checked release records. To check a fresh archive as well, run check_release.py on it.")


def main():
    integrity()
    inputs()
    builds, ledger = workers()
    benchmark(builds, ledger)
    prefixes(ledger)
    verify_series()
    captures(ledger)
    projection()
    check_costs(ledger)
    short_workers(builds, ledger)
    width_sweep(builds, ledger)
    verify_timelines(builds, ledger)
    probes()
    operator_times()
    grades = quality(ledger)
    scores = numerical()
    drift(scores)
    image_checks(ledger, scores)
    prompt_splits(scores)
    suites = command_checks(ledger, grades, scores)
    launch = service_checks(ledger)
    coverage(builds, ledger, scores, suites)
    release_rounds(release_bench(ledger))
    archive_records(launch)
    print("All recorded Qwen3.8 Flash-Next checks passed.")


if __name__ == "__main__":
    main()

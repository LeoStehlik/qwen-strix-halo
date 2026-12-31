#!/usr/bin/env python3
"""Check this study and recalculate its rates with the standard library."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
CASES = ("prose_4k", "code_4k", "prose_32k", "code_32k", "prose_128k", "code_128k")
LENGTHS = (3669, 5079, 31269, 43441, 126126, 175533)
WORKER = "9b68898cf6c3944eb6ced518295f5c73f3e4aa09742417012b5b6d32997306ac"
BASE = "9cc8a1b4912251da157ca715b94a85c11c35fc5b99d186e4e1b7135b7c40499a"


def check(ok, label):
    if not ok:
        raise ValueError(label)


def lines(name):
    return [json.loads(row) for row in (ROOT / (name + ".jsonl")).read_text().splitlines()]


def hashed(value):
    return isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value) is not None


def integrity():
    names = set()
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        sha, name = line.split("  ", 1)
        file = (ROOT / name).resolve()
        check(file.is_relative_to(ROOT) and name not in names, "unexpected manifest path")
        check(sha256(file.read_bytes()).hexdigest() == sha, name)
        names.add(name)
    check(all(p.relative_to(ROOT).as_posix() in names for p in ROOT.rglob("*")
              if p.is_file() and p.name != "SHA256SUMS" and "__pycache__" not in p.parts), "unlisted file")
    note = (ROOT / "LAB_NOTES.md").read_text()
    tables = [block.splitlines() for block in note.split("\n\n") if block.startswith("|")]
    check(len(tables) == 32 and note.count("\n##") == 36, "incomplete experiment log")
    dimensions = []
    for table in tables:
        width = table[0].count("|") - 1
        check(all(row.count("|") == width + 1 for row in table), "incomplete table")
        dimensions.append((len(table) - 2, width))
    check(sum(n for n, _ in dimensions) == 166 and sum((n + 1) * w for n, w in dimensions) == 1016, "cells")
    identity = json.loads((ROOT / "identity.json").read_text())
    check(identity["candidate"]["worker"] == WORKER and identity["reference"]["binary_sha256"] == BASE, "worker")
    check(identity["files_bytes_sha256"]["strata-v2026.12.6"] == [77787792, WORKER], "size")
    print(f"{len(names)} files verified, 36 sections, 32 tables, 166 data rows")


def rate(rows):
    ns = [g for r in rows for g in r["gaps_ns"]]
    return len(ns) * 1e9 / sum(ns)


def speed():
    grouped = defaultdict(list)
    for name in ("timing", "comparators", "progression"):
        for r in lines(name):
            grouped[r["run"]].append(r)
    original = {r["case"]: r for r in grouped["ordinary"]}
    check(tuple(original) == CASES and tuple(r["inputs"] for r in original.values()) == LENGTHS, "prompt order")
    check(len({r["run"] for r in lines("progression")}) == 19, "intermediate runs")
    print("Run                     prose     code    mixed   seconds   max gap ms  match")
    for tag, rows in grouped.items():
        check([r["case"] for r in rows] == list(CASES[::(-1 if tag == "reverse" else 1)]), tag + " cases")
        gufo = tag.startswith("gufo-")
        cap = 1024 if tag in ("longer", "ordinary-long") else 512
        ref = "mtp-old" if tag.startswith("mtp-") else "ordinary-long" if cap == 1024 else "ordinary"
        control = {r["case"]: r for r in grouped[ref]}
        different = 0
        for r in rows:
            key = r["case"]
            check(all(r[k] == original[key][k] for k in ("inputs", "prompt_hash")), "input change")
            gaps, n = r["gaps_ns"], r["output_tokens"]
            check(r["cached"] == 0 and r["cap"] == cap and n in range(2, cap + 1), "cache or token limit")
            check(r["finish"] == "stop" or (n == cap and r["finish"] == "length"), "finish")
            check(len(gaps) == n - 1 and all(type(g) is int and g >= 0 for g in gaps), "intervals")
            check(0 < sum(gaps) <= r["wall_ns"] - r["first_ns"], "total time")
            check(hashed(r["text_sha256" if gufo else "output_hash"]), "answer digest")
            if not gufo:
                different += any(r[k] != control[key][k] for k in ("output_hash", "output_tokens"))
        if tag in ("measured", "forward", "reverse", "mtp-new", "longer"):
            check(not different, tag + " changed answers")
        gaps = [g for r in rows for g in r["gaps_ns"]]
        prose, code = ([r for r in rows if r["case"].startswith(k)] for k in ("prose", "code"))
        same = "  text" if gufo else f"   {6 - different}/6"
        print(f"{tag:22} {rate(prose):7.2f} {rate(code):8.2f} {rate(rows):8.2f} "
              f"{sum(gaps)/1e9:9.3f} {max(gaps)/1e6:12.2f} {same}")
    main = grouped["measured"]
    check(sum(r["output_tokens"] for r in main) == 3072 and round(rate(main), 2) == 90.17, "primary")
    check(round(rate(main[:2]), 2) == 95.78, "short pair")
    check(sum(sum(r["gaps_ns"]) for r in main) == 34001046646, "duration")
    check([round(rate(grouped[k]), 2) for k in ("ordinary", "fixed", "gufo-natural", "gufo-repeat")] ==
          [44.93, 72.07, 91.62, 81.65], "baseline")
    a, b = grouped["gufo-natural"], grouped["gufo-repeat"]
    check([r["text_sha256"] for r in a] == [r["text_sha256"] for r in b], "Gufo text")
    stats = lines("gufo-counts")
    check(len(stats) == 18, "Gufo counts")
    for row in stats:
        r = grouped[row["run"]][CASES.index(row["case"])]
        check(row["output"] == r["output_tokens"] and row["accepted"] <= row["drafted"], "draft counters")
        check(sum(g > 5000000 for g in r["gaps_ns"]) == row["waits_above_5ms"], "observed waits")
    print(f"Short pair {rate(main[:2]):.2f} tok/s. All pauses retained.")
    if "reverse" in grouped:
        print(f"Pooled untraced 512-token runs {rate(grouped['reverse'] + grouped['forward']):.2f} tok/s")
    return original


def trace(original):
    steps = lines("rounds")
    positions = dict(zip(CASES, LENGTHS))
    for row in steps:
        key = row["case"]
        check(row["position"] == positions[key] and 0 <= row["accepted"] < row["width"] <= 8, "window")
        positions[key] += 1 + row["accepted"]
    check(all(positions[k] == original[k]["inputs"] + 511 for k in CASES), "step coverage")
    check((len(steps), sum(r["width"] for r in steps)) == (1186, 4324), "step count")
    scores = lines("scores")
    counts = Counter()
    for r in scores:
        check(r["offset"] == counts[r["case"]] and 0 <= r["depth"] <= r["slot"] < r["width"] <= 8, "path")
        counts[r["case"]] += 1
        check(hashed(r["candidate"]) and r["candidate"] == r["ordinary"], "selected score vector")
    check(counts == {"code_4k": 128, "prose_4k": 128, "effort_05": 92, "tools": 128}, "score cases")
    print("1,186 steps, 4,324 rows. Separate capture matched all 476 selected vectors.")


def answers():
    ref = {r["case"]: r for r in lines("quality") if r["run"] == "ordinary"}
    repeat = lines("repeat")
    check(len(ref) == len(repeat) == len({r["case"] for r in repeat}) == 112, "question set")
    check(sum(r["output_tokens"] for r in repeat) == 4491, "token count")
    for r in repeat:
        orig = ref[r["case"]]
        check(hashed(r["output_hash"]) and all(orig[k] == v for k, v in r.items()), "answer or grade")
    for fixture in json.loads((ROOT / "questions.json").read_text()):
        check(fixture["prompt_hash"] == ref[fixture["key"]]["prompt_hash"], "fixture")
    for group, n, correct in (("json-direct", 64, 17), ("json-high", 8, 7),
                              ("math-direct", 20, 4), ("math-high", 20, 19)):
        subset = [r for r in repeat if r["group"] == group]
        check(len(subset) == n and sum(r["grade"] == "pass" for r in subset) == correct, "grade")
        print(f"{group} {correct}/{n} correct, {n}/{n} match the ordinary reference")
    math = lines("gufo-math")
    check(len(math) == len({r["case"] for r in math}) == 40, "Gufo maths")
    check(all(r["prompt_hash"] == ref[r["case"]]["prompt_hash"] and hashed(r["text_sha256"]) for r in math),
          "Gufo question")
    check(Counter(r["group"] for r in math if r["grade"] == "pass") ==
          {"math-direct": 4, "math-high": 19}, "Gufo grades")


def release():
    meta = json.loads((ROOT / "runs.json").read_text())
    identity = json.loads((ROOT / "identity.json").read_text())
    check(meta["version"] == identity["candidate"]["revision"] == "2026.12.6", "version")
    check(meta["engine"] == identity["candidate"]["engine_source"] == "3f242502a4162d3dc62cda2cbab8d51aa55304c3",
          "engine revision")
    check((meta["worker"], meta["reference"], meta["target"]) == (WORKER, BASE, "gfx1151"), "workers")
    check(len(set(meta["ctest"])) == 10 and len(set(meta["selftests"])) == 2, "GPU checks")
    check(identity["helper_sha256"] == sha256((ROOT / "bench_decode.py").read_bytes()).hexdigest(), "benchmark")
    names = {"timing", "rounds", "reads", "quality", "scores", "cache", "conversations"}
    check(set(meta["sha256"]) == names, "evidence manifest")
    for name in sorted(names):
        check(sha256((ROOT / (name + ".jsonl")).read_bytes()).hexdigest() == meta["sha256"][name], name)
    check(Counter(r["run"] for r in lines("timing")) ==
          {k: 6 for k in ("ordinary", "fixed", "measured", "mtp-old", "mtp-new")}, "missing timing series")
    files = identity["files_bytes_sha256"]
    check(files["dflash2-vocab.bin"] == [66856 * 4, meta["vocab"]], "draft vocabulary")
    packs = json.loads((ROOT / "draft-packs.json").read_text())
    check(set(packs) == {"source", "q4sel", "q4", "fit", "q8"}, "pack list")
    check(all(hashed(v) for v in packs["source"].values()) and len(packs["source"]) == 2, "checkpoint inputs")
    for key, size in (("q4sel", 222655488), ("q4", 405419008), ("fit", 405419008), ("q8", 539374592)):
        p = packs[key]
        check(p["kind"] == key and p["size"] == size and hashed(p["sha256"]), "draft file")
    check(packs["q4sel"]["sha256"] == meta["draft"] and
          files["qwen4-35b-a3b-dflash2.q4_0-selq4.pack"] == [222655488, meta["draft"]], "release pack")
    fit = packs["fit"]
    drop = 1 - fit["fitted_sse"] / fit["stock_sse"]
    check(abs(drop - fit["reduction"]) < 1e-12 and round(100 * drop, 2) == 10.93, "scale fit")
    print("Release receipts, benchmark, four draft pack identities and 10.93% fit error reduction verified")


def windows():
    scores = defaultdict(list)
    for r in lines("scores"):
        scores[r["case"]].append(r)
    sizes = {"prose_4k": 3669, "code_4k": 5079, "tools": 338, "effort_05": 63}
    position, seen = sizes.copy(), Counter()
    for row in (ROOT / "windows.tsv").read_text().splitlines():
        key, *fields = row.split()
        pos, start, width, accepted, cap = map(int, fields[:5])
        check(start == sizes[key] and pos == position[key], "tree continuation")
        check(0 <= accepted < width <= cap <= 8 and len(fields) == 5 + 2 * (cap - 1), "tree width")
        parents = [None]
        for j in range(5, len(fields), 2):
            parent, prob = int(fields[j]), float(fields[j + 1])
            check(0 <= parent < len(parents) and 0 <= prob <= 1, "proposal")
            parents.append(parent)
        previous = None
        for depth in range(1 + accepted):
            s = scores[key][pos - start + 1 + depth]
            check((s["position"], s["width"], s["depth"]) == (pos, width, depth), "tree path")
            check(parents[s["slot"]] == previous, "tree ancestor")
            previous = s["slot"]
        position[key] += 1 + accepted
        seen[width] += 1
    check(all(position[k] == sizes[k] + len(scores[k]) - 1 for k in sizes), "decision coverage")
    check(sum(seen.values()) == 135 and set(seen) == set(range(1, 9)), "decision widths")
    print("135 scheduling decisions map to the recorded score paths and cover widths 1 to 8")


def cold_reads():
    records = lines("reads")
    check([(r["run"], r["inputs"]) for r in records] ==
          [(k, n) for k in ("mtp-old", "first", "mtp-new", "second") for n in (32768, 131072)], "reads")
    for j, r in enumerate(records):
        check(r["order"] == j % 2 and r["cached"] == 0 and 0 < r["output_tokens"] <= 16, "cold sequence")
        check(0 < r["prefill_ms"] * 1e6 <= r["first_ns"] and r["launch_to_ready_ns"] > 0, "prefill")
        check(hashed(r["prompt_hash"]) and hashed(r["output_hash"]), "cold digest")
        check(all(r[k] == records[j % 2][k] for k in ("prompt_hash", "output_tokens", "output_hash")),
              "cold comparison")
        print(f'{r["run"]:9} {r["inputs"]:6} input tokens, {r["inputs"] * 1000 / r["prefill_ms"]:7.1f} tok/s')


def panel_checks():
    rows = lines("quality")
    check(Counter(r["run"] for r in rows) == {"ordinary": 112, "candidate": 112, "fixed": 72}, "series")
    ref = {r["case"]: r for r in rows if r["run"] == "ordinary"}
    json_cases = {k for k, r in ref.items() if r["group"].startswith("json-")}
    for tag, expected in (("candidate", set(ref)), ("fixed", json_cases)):
        data = {r["case"]: r for r in rows if r["run"] == tag}
        check(set(data) == expected, "grade coverage")
        for k, r in data.items():
            check(all(r[t] == ref[k][t] for t in ("prompt_hash", "inputs", "cached", "group")), "panel input")
            check(r["cached"] == 0 and hashed(r["output_hash"]), "panel digest")
            if tag == "candidate":
                check(all(v == ref[k][t] for t, v in r.items() if t != "run"), "candidate answer")
        if tag == "fixed":
            changed = {k for k, r in data.items() if (r["grade"] == "pass") != (ref[k]["grade"] == "pass")}
            check(changed == {"fresh_25"} and ref["fresh_25"]["grade"] == "pass", "changed outcome")
    print("Direct worker replay matched 112 answers. One direct JSON recovery versus fixed DFlash2.")


def cache():
    pairs = lines("cache")
    check(len(pairs) == 12, "pairs")
    for idx, (a, b) in enumerate(zip(pairs[::2], pairs[1::2])):
        check(all(a[k] == b[k] for k in ("variant", "prompt_hash", "output_hash", "output_tokens", "finish")), "replay")
        check(a["cached"] == 0 and b["fresh"] == (5, 7, 5)[idx % 3], "fresh tokens")
        check(b["cached"] + b["fresh"] == a["prompt_tokens"] == b["prompt_tokens"], "cache length")
    turns = lines("conversations")
    check(len(turns) == 18, "API calls")
    for i, t in enumerate(turns):
        expected = ("73481", "52136")[i % 2]
        check(t["answer_sha256"] == sha256(expected.encode()).hexdigest(), "reference digits")
        check(t["variant"] == ("old", "new", "df")[i // 6], "conversation order")
        check(t["cached"] == (0, 13, 0, 0, 163840, 32768)[i % 6], "conversation counts")
        check(t["payload_sha256"] == turns[i % 6]["payload_sha256"], "conversation payload")
        check(t["cached"] + t["fresh"] == t["prompt_tokens"], "API accounting")
    print("6/6 cold and warm pairs matched, 18/18 API reference numbers correct")


if __name__ == "__main__":
    integrity()
    release()
    trace(speed())
    windows()
    cold_reads()
    panel_checks()
    sys.stdout.flush()
    subprocess.run([sys.executable, "-ISB", ROOT / "policy/report.py"], check=True)
    answers()
    cache()

#!/usr/bin/env python3
"""Verify the frozen checkpoint, intermediate studies and published Goldcrest 2027.1.1 measurements."""
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "goldcrest-qwen4-2026-12-31"
sys.path.insert(0, str(HERE))
import bench_decode as bench


def check(ok, label):
    if not ok:
        raise ValueError(label)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return [json.loads(v) for v in (HERE / path).read_text().splitlines()]


def sums():
    seen = set()
    for line in (HERE / "SHA256SUMS").read_text().splitlines():
        value, raw = line.split("  ", 1)
        p = Path(raw)
        check(not p.is_absolute() and ".." not in p.parts and p not in seen, "checksum path")
        check(sha(HERE / p) == value, raw)
        seen.add(p)
    for pattern in ("*.md", "*.py", "*.sh", "*.patch", "measurements/**/*.json*", "lab/*.jsonl",
                    "lab/*.md", "lab/patches/*.patch", "projection/*.py", "projection/*.npy",
                    "projection/*.cpp", "projection/*.md"):
        for p in HERE.glob(pattern):
            check(p.relative_to(HERE) in seen, "unlisted record " + p.name)
    print(f"Checked {len(seen)} file digests.")


def rate(rows):
    elapsed = sum(sum(t["gaps_ns"]) for t in rows)
    n = sum(len(t["gaps_ns"]) for t in rows)
    return 1e9 * n / elapsed


def compare(rows, expected):
    order = [t["case"] for t in rows]
    check(order in (list(bench.INPUTS), list(reversed(bench.INPUTS))), "six prompts and order")
    for t in rows:
        k = t["case"]
        check((t["inputs"], t["prompt_hash"]) == bench.INPUTS[k], "prompt " + k)
        check(t["cached"] == 0 and t["cap"] == t["output_tokens"] == 512 and t["finish"] == "length",
              "speed workload " + k)
        gaps = t["gaps_ns"]
        check(len(gaps) == 511 and min(gaps) >= 0 and sum(gaps) <= t["wall_ns"] - t["first_ns"],
              "decode interval " + k)
        if expected is not None:
            check(t["output_hash"] == expected[k], "reply " + k)


def lab():
    plans = {r["experiment"]: r for r in read("lab/plans.jsonl")}
    check(len(plans) == 56 and {k for k, v in plans.items() if not v["complete"]} ==
          {"hip17", "audit1", "ab72", "sess32", "prof85", "ab91b"}, "run status")
    known = {}
    for p in read("lab/patches.jsonl"):
        file = HERE / "lab/patches" / p["file"]
        check(sha(file) == p["sha256"] and file.suffix == ".patch", file.name)
        known[file.stem] = p["sha256"]
    check(known["sm84"] == "9f194d075b3fc81269c35132caa0d0b4d4e738de14b0f4c1b40c7159e79ff86a", "freeze")
    for w in read("lab/workers.jsonl"):
        name = w["experiment"]
        job = plans[name]["jobs"][w["worker_index"] - 1]
        check(job["binary"] == w["mode"] and w["mode"] in (set(known) | {"strata", "base"}), "build")
        check(re.fullmatch("[0-9a-f]{64}", w["worker"]), "worker checksum")
    timings = read("lab/timing.jsonl")
    check(len(timings) == 3140, "archive size")
    check(Counter(a["experiment"] for a in timings if a["match"] is False) ==
          {"hip17": 1, "sess32": 1}, "retained mismatches")
    grouped = defaultdict(list)
    for t in timings:
        if "gaps_ns" in t:
            check(len(t["gaps_ns"]) == t["output_tokens"] - 1, "gap count")
        grouped[t["experiment"], t["worker_index"], t.get("step")].append(t)
    old = read(OLD / "timing.jsonl")
    ref = {r["case"]: r["output_hash"] for r in old if r["run"] == "ordinary"}
    controls = {r["case"]: r["output_hash"] for r in old if r["run"] == "mtp-old"}
    checkpoint = read("measurements/checkpoint.jsonl")
    for k in ("state19", "r25", "r27", "r29", "r31", "r45", "r64", "r77", "r84"):
        a = grouped[k, 1, 0]
        b = grouped[k, 3 if k == "state19" else 5, 0]
        check(plans[k]["complete"], k)
        compare(a, ref)
        compare(b, ref)
        print(f"{k:8s} {rate(a):8.3f} {rate(b):8.3f} pooled {rate(a+b):8.3f} tok/s")
    check(round(rate(a+b), 2) == 103.57 and len(checkpoint) == len(a+b), "checkpoint")
    for r, s in zip(a + b, checkpoint):
        check(all(r[f] == s[f] for f in ("case", "prompt_hash", "output_hash", "gaps_ns", "first_ns")),
              "transcription")
    vectors = {(r["case"], r["offset"]): r["ordinary"] for r in read(OLD / "scores.jsonl")}
    seen = defaultdict(set)
    for r in read("lab/scores.jsonl"):
        k = (r["case"], r["offset"])
        check(vectors[k] == r["candidate"] == r["ordinary"], "score row")
        seen[r["experiment"]].add(k)
    check(len(seen) == 14 and all(keys == vectors.keys() for keys in seen.values()), "vectors")
    print("14 diagnostic runs covered the same 476 committed positions each.")
    return ref, controls, vectors


def upstream(ref):
    folder = Path("measurements/strata")
    a = read(folder / "Goldcrest-A.jsonl")
    b = read(folder / "Strata-A.jsonl")
    compare(a, ref)
    compare(b, None)
    print(f"December checkpoint {rate(a):.3f}, Strata 0.2.45 {rate(b):.3f} tok/s")
    gold = {r["case"]: r for r in read(OLD / "quality.jsonl") if r["run"] == "candidate"}
    strata = read(folder / "grades-1.jsonl") + read(folder / "grades-2.jsonl")
    check(len(strata) == len(gold) == len(set(t["case"] for t in strata)) == 112, "upstream cases")
    overlap = passed = other = 0
    for t in strata:
        target = gold[t["case"]]
        check(t["group"] == target["group"] and t["prompt_hash"] == target["prompt_hash"], "upstream prompts")
        overlap += int(t["output_hash"] == target["output_hash"])
        passed += int(t["grade"] == "pass")
        other += int(target["grade"] == "pass")
    check((overlap, passed, other) == (64, 49, 47), "upstream answers")
    print(f"112 answers against upstream, {overlap} identical. Strict passes {other} vs {passed}.")


def release(ref, controls, vectors):
    manifest = json.loads((HERE / "measurements/release.json").read_text())
    identity = json.loads((HERE / "identity.json").read_text())
    check(manifest["version"] == "2027.1.1" and identity["engine"] == manifest["engine"] ==
          "b5726838c66b1706b148e7fdbe2348ec7f27c0c0", "engine identity")
    check(manifest["binary"] == identity["files_bytes_sha256"]["strata-v2027.1.1"][1] ==
          "d2f56a39518d026e82213b270108e2a6c849e5ac2d2c0d43a6fec333dc9764eb", "worker identity")
    check(sha(HERE / "bench_decode.py") == manifest["helper"], "client")
    for f, h in manifest["sha256"].items():
        check(sha(HERE / "measurements" / (f + ".jsonl")) == h, f)
    planned = defaultdict(list)
    for r in read("measurements/rounds.jsonl"):
        check(r["offset"] == sum(planned[r["case"]]) and 1 <= r["tokens"] <= r["width"] <= 8,
              "verification schedule")
        planned[r["case"]].append(r["tokens"])
    seen = defaultdict(list)
    for t in read("measurements/timing.jsonl"):
        seen[t["run"]].append(t)
    check(list(seen) == ["forward-1", "reverse-1", "reverse-2", "forward-2", "mtp"], "run order")
    all_df = []
    for name, group in seen.items():
        compare(group, controls if name == "mtp" else ref)
        if name != "mtp":
            for t in group:
                gaps = t["gaps_ns"]
                starts = [i for i, dt in enumerate(gaps) if dt > 5_000_000]
                check([b - a for a, b in zip(starts, starts[1:] + [len(gaps)])] == planned[t["case"]],
                      "changed verification groups")
                check(len(starts) == t["steps"] == 511 - t["accepted"], "accepted tokens")
            check(sum(t["rows"] for t in group) == 4248 and sum(t["steps"] for t in group) == 1173,
                  "rows and steps")
            all_df += group
        print(f"{name:10s} {rate(group):8.3f} tok/s")
    check(sum(len(t["gaps_ns"]) for t in all_df) == 12264, "denominator")
    print(f"Release pooled {rate(all_df):.4f} tok/s, 12,264 intervals.")
    answers = read("measurements/quality.jsonl")
    gold = {t["case"]: t for t in read(OLD / "quality.jsonl") if t["run"] == "ordinary"}
    check(len(answers) == len({t["case"] for t in answers}) == 112 and
          sum(t["output_tokens"] for t in answers) == 4491, "quality budget")
    for t in answers:
        check(all(t[k] == gold[t["case"]][k] for k in ("group", "prompt_hash", "output_tokens",
                                                       "output_hash", "grade", "cached", "finish")), "answer")
    v = read("measurements/scores.jsonl")
    check(len(v) == 476 and {(r["case"], r["offset"]): r["candidate"] for r in v} == vectors, "scores")
    s = read("measurements/sessions.jsonl")
    check(len(s) == 30 and sum(bool(r["stop"]) for r in s) == 4, "session requests")
    for t in s:
        check(t["prefix"] == t["previous_prefix"] and (t["stop"] or t["output_hash"] == t["previous_output"]),
              "stateful comparison")
        if "replay" in t:
            check(t["cached"] > 0 and t["replay"]["cached"] == 0 and
                  t["replay"]["output_hash"] == t["output_hash"], "cold replay")
    check(sum(r["replay"]["output_tokens"] for r in s if "replay" in r) == 563, "replay count")
    print("Release answers, scores, sessions and cold replays verified.")


def service():
    """Compare the public package with the December API and prefix records."""
    worker = json.loads((HERE / "measurements/release.json").read_text())["binary"]
    cases = {
        "cache": ("case", "prompt_hash", "output_hash", "output_tokens", "finish"),
        "conversations": ("spec", "payload_sha256", "answer_sha256"),
    }
    for case, keys in cases.items():
        filename = case + ".jsonl"
        before, now = read(OLD / filename), read("measurements/" + filename)
        check(len(now) == 12, case + " request count")
        for mode, old_name in (("df", "df"), ("mtp", "new")):
            prior = [t for t in before if t["variant"] == old_name]
            fresh = [t for t in now if t["variant"] == mode]
            check(len(fresh) == len(prior) == 6, case + " cases per mode")
            for a, b in zip(fresh, prior):
                check(a["worker"] == worker and a["cached"] + a["fresh"] == a["prompt_tokens"],
                      "package or token accounting")
                check(all(a[k] == b[k] for k in (*keys, "cached", "fresh", "prompt_tokens")),
                      "changed " + case + " in " + mode)
                if case == "conversations":
                    expected = a["spec"].split("-")[0].encode("ascii")
                    check(hashlib.sha256(expected).hexdigest() == a["answer_sha256"], "reference number")
                    check(0 < a["first_s"] <= a["seconds"], "API time")
                else:
                    check(a["prefill_ms"] >= 0, "prefill time")
            if case == "cache":
                for a, b in zip(fresh[::2], fresh[1::2]):
                    check(a["cached"] == 0 < b["cached"] and
                          all(a[k] == b[k] for k in keys[1:]), "cached continuation")
    print("Both draft modes matched December on 12 API requests and six cold/warm pairs.")


if __name__ == "__main__":
    sums()
    baseline, mtp, full = lab()
    upstream(baseline)
    release(baseline, mtp, full)
    service()

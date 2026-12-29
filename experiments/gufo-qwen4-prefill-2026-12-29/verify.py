"""Audit the local files with the Python standard library. No GPU or network required."""

import json
import re
import sys
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ranks
import timeline

REFERENCE = "d5e10b15eff38c6ff08f379e5333a7f301a32d53070c76b5bf9e31b9358d1ac4"
TRIAL = "f4b88d44f67f0e19b5db14a0825a977f28e552ab779244fa49f269bf00651081"
LENGTHS = [1031, 4096, 8192, 32768, 131072]
EXPERT = "STRATA_HALO_Q4_EXPERT_WMMA"
GATES = "STRATA_HALO_Q4_GATES"


def require(cond, label):
    if not cond:
        raise ValueError(label)


def load(name):
    return json.loads((HERE / f"{name}.json").read_text())


def groups(name):
    buckets = defaultdict(list)
    for line in (HERE / f"{name}.jsonl").read_text().splitlines():
        obj = json.loads(line)
        buckets[obj["run"]].append(obj)
    return buckets


def equal(left, right, label):
    require(len(left) == len(right), f"{label} lengths")
    for i, (a, b) in enumerate(zip(left, right)):
        for f in ("n", "prompt", "cap", "opts", "reuse", "ans", "lp", "scores"):
            require(a[f] == b[f], (label, i, a["name"], f))


def check_long(st, runs, gufo, files):
    flags = ("STRATA_HALO_Q4_SIDE_Z", "STRATA_HALO_Q4_SIDE_SHARED")
    for x in "AB":
        label = "overlap" + x
        spec = runs[label]
        require(spec["binary"] == files["side"]["sha256"], label)
        require(runs["trial" + x]["env"] | dict.fromkeys(flags, "1") == spec["env"], label)
        require(spec["args"][1:] == runs["originalA"]["args"][1:], label)
        equal(st["original" + x], st[label], label)
    both = st["overlapA"] + st["overlapB"]
    require(
        (
            len(both),
            sum(q["name"] == "spacer" for q in both),
            sum(len(q["ans"]) for q in both),
            sum(len(q["lp"]) for q in both),
        )
        == (131, 55, 442, 366),
        "output counts",
    )
    print("Both kernels and auxiliary stream. Two cold reads per length.")
    for i, n in enumerate(LENGTHS):
        a, b, c = [mean(st[arm + x][2 * i]["ms"] for x in "AB") for arm in ("original", "trial", "overlap")]
        g = mean(gufo["gufo" + d][2 * i]["timings"]["prompt_ms"] for d in "12")
        print(
            f"{n:>6} {c:8.2f} ms {n * 1000 / c:6.1f} tok/s  saved {(a - c) / 1000:6.3f}s  rate {100 * (a / c - 1):+.2f}%  time {100 * (c / a - 1):+.2f}%  vs one queue {100 * (c / b - 1):+.2f}% time  Gufo gap {n * 1000 / g - n * 1000 / c:.1f} tok/s"
        )
    for tag in ("group16", "layer", "group8", "layer8", "side00", "side11", "side01", "side10"):
        equal(st["group16"], st[tag], tag)
        require(len(st[tag]) == 10 and st[tag][-2]["n"] == 32768, tag)
        if tag.startswith("side"):
            want = dict(zip(flags, tag[-2:]))
            require(runs[tag]["env"] == runs["trialA"]["env"] | want, tag)
            require(runs[tag]["binary"] == files["side"]["sha256"], tag)
        else:
            spec = runs[tag]
            require(spec["binary"] == files["resident"]["sha256"], tag)
            require(spec["env"]["STRATA_HALO_Q4_RESIDENT"] == str(int(tag.startswith("layer"))), tag)
            require(
                spec["args"][spec["args"].index("--prefill") + 1]
                == ("8192" if tag.endswith("8") else "4096"),
                tag,
            )
        print(tag, st[tag][-2]["ms"], "ms at 32768")
    equal(st["group16"][:6], st["originalA"][:6], "scheduler control")
    equal(st["group16"][-2:], st["originalA"][6:8], "scheduler control 32k")
    equal(st["pitchA"], st["originalA"], "input pitch")
    evidence = load("windows")
    times = timeline.compare(evidence, verbose=False)
    g = gufo["clr-gufo-serve"][0]
    require(
        g["prompt"] == st["originalA"][4]["prompt"]
        and g["timings"]["cache_n"] == 0
        and g["timings"]["prompt_n"] == 8192,
        "traced inputs",
    )
    for label, qcount, experts in (
        ("clr-gufo-serve", 2, 80),
        ("clr-trial", 1, 2464),
        ("clr-resident", 1, 160),
        ("clr-side", 2, 2464),
    ):
        t = times[label]
        w = evidence[label]
        first, last = w["events"][0], w["events"][-1]
        endpoints = w["symbols"][first[2]], w["symbols"][last[2]]
        if label == "clr-gufo-serve":
            require(endpoints == ("EmbedKernel", "HcCombineMoeF16Kernel"), label)
        else:
            equal(st[label], st["originalA"][4:6], label)
            require(endpoints == ("embed_rows_kernel", "gr_write_kernel"), label)
        require(t["queues"] == qcount and t["expert_calls"] == experts, label)
        require(t["span"] == t["sums"] - t["overlap"] + t["no_kernel"], label)
        print(
            label,
            t["dispatches"],
            "dispatches",
            " ".join(
                f"{col}={t[col] / 1e6:.3f}"
                for col in ("span", "sums", "overlap", "no_kernel", "expert_busy")
            ),
            "ms",
        )


def main():
    names = set()
    for line in (HERE / "SHA256SUMS").read_text().splitlines():
        want, name = line.split("  ", 1)
        require(name == Path(name).name and name not in names, name)
        names.add(name)
        require(sha256((HERE / name).read_bytes()).hexdigest() == want, name)
    require(
        set(
            p.name
            for p in HERE.iterdir()
            if p.is_file() and p.name != "SHA256SUMS" and not p.name.startswith(".")
        )
        <= names,
        "unlisted file",
    )

    prompts = load("prompts")
    runs = load("runs")
    st = groups("strata")
    gufo = groups("gufo")
    require(set(st) == set(runs), "worker inventory")
    for tag, rows in st.items():
        spec = runs[tag]
        require(len(rows) == spec["records"], tag)
        expert_fill = spec["residency"]
        require("10240 ranked pairs" in expert_fill[0] and "no eviction" in expert_fill[2], tag)
        require("blocked=10240 bytes=34225520640" in expert_fill[3], tag)
        require(spec["args"][spec["args"].index("--expert-cache") + 1] == "10240", tag)
        for q in rows:
            require("experts_streamed=0" in q["done"], (tag, q["name"], "streaming"))
            require(re.fullmatch(r"[a-f0-9]{64}", q["scores"]), (tag, q["name"]))
            require(q["n"] >= q["reuse"] >= 0 and q["ms"] > 0, tag)
            require(q["done"][:3] == ["DONE", str(len(q["ans"])), str(q["n"])], tag)
            require(float(q["done"][3]) == q["ms"], "native prompt time")
            if re.fullmatch(r"p\d+-\d+", q["name"]):
                meta = prompts[str(q["n"])]
                require(q["prompt"] == meta["sha256"] and q["reuse"] == 0, (tag, q["name"]))
                require(q["ans"] == [int(c) + 15 for c in meta["ticket"]] + [248046], "ticket")
    for tag in ("originalA", "trialA", "trialB", "originalB"):
        trial = tag.startswith("trial")
        spec = runs[tag]
        require(spec["binary"] == (TRIAL if trial else REFERENCE), tag)
        require(spec["args"][1:] == runs["originalA"]["args"][1:], "same launch flags")
        target = dict(runs["originalA"]["env"])
        if trial:
            target.update({EXPERT: "1", GATES: "1"})
        require(spec["env"] == target, tag)
        require(len(st[tag]) == (10 if tag.endswith("A") else 121), tag)
        require([r["n"] for r in st[tag][:10:2]] == LENGTHS, "order")
    for suffix in "AB":
        a, b = st["original" + suffix], st["trial" + suffix]
        require([i["name"] for i in a] == [i["name"] for i in b], "paired order")
        equal(a, b, suffix + " complete worker sequence")
    equal(st["originalA"], st["originalB"][:10], "stock repeat")
    equal(st["trialA"], st["trialB"][:10], "prototype repeat")
    files = load("files")
    require(sha256(ranks.data()).hexdigest() == files["profile"]["sha256"], "STRP profile")
    for run, kind in (
        ("originalA", "release"),
        ("trialA", "trial"),
        ("pitchA", "pitch"),
        ("layer", "resident"),
        ("side11", "side"),
    ):
        require(runs[run]["binary"] == files[kind]["sha256"], run)
    for name in ("gufo1", "gufo2"):
        require(len(gufo[name]) == (10 if name == "gufo1" else 16), name)
        for i, row in enumerate(gufo[name][::2]):
            reference = st["originalB"][2 * i]
            require(row["n"] == reference["n"] and row["prompt"] == reference["prompt"], "input IDs")
            require(row["timings"]["prompt_n"] == row["n"] and row["timings"]["cache_n"] == 0, "reuse")
            require(
                row["timings"]["prompt_ms"] > 0 and row["answer"] == prompts[str(row["n"])]["ticket"], name
            )

    print("Cold prefill, two reads each. Time means in ms, throughput = tokens / mean seconds.")
    for i, n in enumerate(LENGTHS):
        a, b = [mean(st[arm + side][2 * i]["ms"] for side in "AB") for arm in ("original", "trial")]
        g = mean(gufo["gufo" + d][2 * i]["timings"]["prompt_ms"] for d in "12")
        print(
            f"{n:>6} stock {a:8.2f} {1000 * n / a:6.1f}  trial {b:8.2f} {1000 * n / b:6.1f}  "
            f"Gufo {g:8.2f} {1000 * n / g:6.1f}  saved {(a - b) / 1000:6.3f}s  "
            f"rate +{100 * (a / b - 1):.2f}%  time -{100 * (1 - b / a):.2f}%"
        )

    check_long(st, runs, gufo, files)
    for tag in ("originalB", "trialB", "overlapB"):
        pairs = st[tag][16:]
        for name, subset, expected in (("source", pairs[:20], 4), ("replay", pairs[20:], 17)):
            fresh, repeat = subset[::5], subset[3::5]
            require(len(fresh) == len(repeat) == expected, name)
            count = 0
            for a, b in zip(fresh, repeat):
                require(a["reuse"] == 0 and b["name"] == a["name"][:-5] + "-warm", "warm pair")
                equal([a], [dict(b, reuse=0)], name)
                count += len(a["ans"])
            hits = sum(q["reuse"] > 0 for q in repeat)
            require((hits, count) == ((3, 16) if name == "source" else (14, 141)), name)
            print(tag, name, f"{hits}/{len(repeat)} positive prefixes, {count} matched IDs")

    for arm in ("00", "10", "01", "11"):
        key = "same" + arm
        require(runs[key]["binary"] == TRIAL, key)
        env = runs[key]["env"]
        require(env[EXPERT] + env[GATES] == arm, key)
        require(len(st[key]) == 14, key)
        equal(st["same00"], st[key], key)
        equal(st["originalA"][:6], st[key][:6], key + " vs release")
        equal(st["originalA"][6:7], st[key][12:13], key + " vs release at 32K")
        print(key, " / ".join(f"{r['ms']:.1f}" for r in st[key][::2]), "ms")

    checks = runs["g1-verify"]["gate_checks"]
    require(runs["g1-verify"]["binary"] == TRIAL and runs["g1-verify"]["env"][GATES] == "2", "check mode")
    require(sum(c["calls"] for c in checks) == 800, "projection calls")
    values = sum(c["rows"] * c["cols"] * c["calls"] for c in checks)
    require(values == 323528400, "projection checks")
    expert = load("expert-checks")
    require(len(expert) == 18, "expert batches")
    for case in expert:
        for field, per_row in (("output", 2048), ("mid_bytes", 576)):
            require(list(map(int, case[field].split("/"))) == [int(case["rows"]) * per_row] * 2, field)
    require(sum(int(c["rows"]) * 2048 for c in expert) == 60434432, "expert output count")
    extended = load("resident-checks")
    require(extended[:18] == expert and len(extended) == 23, "resident kernel checks")
    for e in extended[18:]:
        require(16 < int(e["groups"]) <= 256, "larger resident group")
        for field, width in (("output", 2048), ("mid_bytes", 576)):
            require(list(map(int, e[field].split("/"))) == [int(e["rows"]) * width] * 2, field)
    require(sum(int(e["rows"]) * 2048 for e in extended[18:]) == 390428672, "additional values")
    require(len(load("tests")["ctest"]) == 10, "targeted tests")
    require(sum(int(e["mid_bytes"].split("/")[0]) for e in expert) == 16997184, "intermediate bytes")
    counts = {(x["src"], x["dst"], x["exact"]): len(x["tensors"]) for x in load("rounded")}
    require(counts == {("Q8_0", "BF16", False): 303, ("F32", "BF16", True): 80}, "BF16 conversions")
    tensors = load("weights")
    require(
        tensors["backbone"]["expanded"] == 140 and tensors["backbone"]["payload_bytes"] == 37306569216,
        "expanded tensors",
    )
    require(
        all(re.fullmatch(r"[a-f0-9]{64}", t["checked_sha256"]) for t in tensors.values()), "payload hashes"
    )
    require(
        tensors["backbone"]["tensor_count"] == 1021 and tensors["ple"]["payload_bytes"] == 40960917504,
        "GGUF metadata",
    )
    print(
        "Paired scores, output tokens, cache reuse, source identity records and projection counts verified."
    )


if __name__ == "__main__":
    main()

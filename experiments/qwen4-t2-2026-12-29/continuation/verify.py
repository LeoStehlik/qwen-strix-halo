"""Recompute the continuation schedule, controls and observed power counter integrals."""

import csv
import hashlib
import json
import math
from collections import Counter
from itertools import pairwise
from pathlib import Path
from statistics import mean

D = Path(__file__).resolve().parent


def check(ok, label):
    if not ok:
        raise ValueError(label)


def load(path):
    return json.loads((D / path).read_bytes())


def rows(path):
    return list(map(json.loads, (D / path).read_text().splitlines()))


def capture():
    plan = load("plan.json")
    r = plan["recipe"]
    recipe_bytes = (json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n").encode()
    check(hashlib.sha256(recipe_bytes).hexdigest() == plan["recipe_sha256"], "continuation recipe")
    ident = load("../identities.json")
    check(r["parent"] == ident["adapter"] and plan["worker"] == ident["binary"], "parent")
    check(all(ident["base"][k] == r[k] for k in ["trunk", "ple"]), "frozen weights")
    check(
        r["launch"]["ctx"] == 32768
        and r["launch"]["prefill"] == 4096
        and plan["worker"] != plan["capture_worker"],
        "capture",
    )
    check(r["steps"] == 72 and r["initial"] == 0.55 and r["maximum"] == 0.65, "limits")
    records = rows("examples.jsonl")
    check(
        len(records) == len({a["prefix_sha256"] for a in records}) == 224,
        "unique prefixes within continuation",
    )
    for split, batch in [("train", records[:216]), ("dev", records[216:])]:
        a = r[split]
        check(
            a["n"] == len(batch) and all(t["id"] == f"{split}-{i}" for i, t in enumerate(batch)),
            split,
        )
        check(a["counts"] == Counter(t["kind"] for t in batch), "composition")
        check(a["tokens"] == sum(t["positions"] + 1 for t in batch), "sequence length")
        check(a["tools"] == sum(t["tool"] for t in batch), "tools")
        check(a["maximum"] == max(t["positions"] + 1 for t in batch), "maximum length")
    train = records[:216]
    check(
        (sum(t["positions"] > 4096 for t in train), sum(t["positions"] >= 26844 for t in train))
        == (24, 4),
        "long inputs",
    )
    check(sum(t["tool"] for t in train) == 173, "actions")
    check(max(t["positions"] + 1 for t in train) == 27618, "longest sequence")
    print(
        "New training examples",
        len(train),
        dict(Counter(t["effort"] for t in train)),
        "development",
        len(records) - len(train),
    )
    return plan, train, records[216:]


def updates(plan, train):
    r = plan["recipe"]
    old = rows("../training/inputs.jsonl")
    history = rows("updates.jsonl")
    check(len(history) == len(set(r["anchors"])) == len(r["anchors"]) == 72, "schedule")
    for i, (index, z) in enumerate(zip(r["anchors"], history, strict=True)):
        check(0 <= index < 3600 and old[index]["split"] == "train", "old index")
        group = train[3 * i : 3 * i + 3]
        check({s["kind"] for s in group} == {"act", "recover", "gate"}, "balance")
        check(z["step"] == i + 1 and all(math.isfinite(a) for a in z.values()), "update")
        check(
            z["n"] == sum(s["target"] - 1 for s in group) + old[index]["targets"],
            "target positions",
        )
        check(
            z["inputs"]
            == sum(s["positions"] for s in group)
            + old[index]["prompt"]
            + old[index]["targets"]
            - 1,
            "history",
        )
        check(0 <= z["hits"] <= z["n"] and 0 <= z["stop_top"] <= 3, "bounds")
        check(0 < z["mean_ratio"] <= z["max_ratio"] <= r["maximum"] + 2e-6, "mixer cap")
    check(sum(z["inputs"] for z in history) == 614974, "all positions")
    check([s["extra"] for s in plan["exports"]] == [0, 24, 48, 72], "exports")
    for k in plan["exports"]:
        check(
            k["channels"] == 16 * 8192 and 0 < k["mean_ratio"] <= k["max_ratio"] <= 0.650002,
            "output row norms",
        )
        check(k["changed"] == (16 if k["extra"] == 0 else 128), "updated weights")
        if k["extra"]:
            check(abs(history[k["extra"] - 1]["max_ratio"] - k["max_ratio"]) <= 2e-6, "export cap")
    check(plan["elapsed"] >= history[-1]["elapsed"], "duration")
    print(
        "72 updates, 288 exercises, 614974 input positions, elapsed seconds",
        round(plan["elapsed"], 2),
    )
    print(
        "Final mixer mean and max",
        plan["exports"][-1]["mean_ratio"],
        plan["exports"][-1]["max_ratio"],
    )


def dev(records):
    for step in (0, 72):
        probes = load(f"check-{step}.json")
        for q, a in zip(records, probes, strict=True):
            check(
                q["id"] == a["id"] and q["kind"] == a["kind"] and q["effort"] == a["effort"],
                "development pair",
            )
            check(q["target"] == a["n"] + 1 and 0 <= a["correct"] <= a["n"], "answer length")
        total = sum(a["n"] for a in probes)
        check(total == 292 and len(probes) == 8, "diagnostic set")
        print(
            step,
            "closed at labelled position",
            sum(a["close_top"] for a in probes),
            "of 8, answer hits",
            sum(a["correct"] for a in probes),
            "of",
            total,
            "mean stop NLL",
            round(mean(a["stop_nll"] for a in probes), 4),
        )


def power(stem):
    with (D / (stem + ".csv")).open() as f:
        samples = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]
    check(
        samples[0]["elapsed_s"] == 0
        and all(0 < a["apu_w"] and a["edge_c"] < 94 and a["available_gib"] >= 14 for a in samples),
        stem,
    )
    check(all(a["elapsed_s"] < b["elapsed_s"] for a, b in pairwise(samples)), "monotonic samples")
    energy = (
        math.fsum(
            (a["apu_w"] + b["apu_w"]) * 0.5 * (b["elapsed_s"] - a["elapsed_s"])
            for a, b in pairwise(samples)
        )
        / 3600000
    )
    print(
        stem,
        round(samples[-1]["elapsed_s"], 1),
        "seconds, package kWh",
        round(energy, 5),
        "max edge C",
        max(a["edge_c"] for a in samples),
        "min available GiB",
        round(min(a["available_gib"] for a in samples), 2),
    )
    return energy


def main():
    plan, train, records = capture()
    updates(plan, train)
    dev(records)
    print("Combined sensor kWh", round(power("actcapture") + power("acttrain"), 4))


if __name__ == "__main__":
    main()

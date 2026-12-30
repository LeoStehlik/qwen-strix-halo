#!/usr/bin/env python3
"""Check the aggregate record on a CPU. No network or third-party packages."""

import hashlib
import json
import math
import statistics
import sys
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / name).read_text())


def sha(f):
    return hashlib.sha256((ROOT / f).read_bytes()).hexdigest()


def require(cond):
    if not cond:
        raise ValueError(f"failed record check at line {sys._getframe(1).f_lineno}")


def close(a, b):
    require(math.isclose(a, b, abs_tol=1e-8, rel_tol=1e-7))


def checksums():
    files = (ROOT / "SHA256SUMS").read_text().splitlines()
    table = dict((x[66:], x[:64]) for x in files)
    require(len(files) == len(table))
    for k, v in table.items():
        require(".." not in Path(k).parts and not Path(k).is_absolute() and sha(k) == v)
    print(f"{len(files)} SHA-256 digests verified")


def controls(full=True):
    result = read("closed.json")
    before = result["before"]
    after = result["both_fixes"]
    old = before["runs"]
    new = after["runs"]
    require(old["pristine"] == new["pristine"])
    for k in ("pristine", "stock", "zero", "active", "bypass"):
        x, y = old[k], new[k]
        require(x["requests"] == y["requests"] == old["pristine"]["requests"])
        require(x["adapter"] == y["adapter"])
        require(x["no_adapter_request"] == y["no_adapter_request"] == (k == "bypass"))
        require([p["input"] for p in x["probes"]] == [1, 31, 129, 687, 1537])
        require([p["input"] for p in y["probes"]] == [1, 31, 129, 687, 1537])
    changes = []
    for group in [before, after]:
        current = group["runs"]
        same = lambda k: current[k]["probes"] == current["pristine"]["probes"]
        require(same("stock") and same("bypass") and not same("active"))
        for k in ["zero", "active", "bypass"]:
            for a, b, q in zip(
                current["pristine"]["probes"],
                current[k]["probes"],
                group["vs_stock"][k],
                strict=True,
            ):
                require(
                    a["score_count"] == b["score_count"] == q["value_count"] == 248320
                    and b["labels"] == a["labels"] == 16
                )
                require(a["input"] == b["input"] == q["n"])
                require(
                    (a["score_digest"] == b["score_digest"])
                    == q["logit_identical"]
                    == (q["rms"] == 0)
                )
                require(
                    (a["tokens_digest"] == b["tokens_digest"])
                    == q["generated_identical"]
                )
    for a, b, t, q in zip(
        old["stock"]["probes"],
        old["zero"]["probes"],
        result["short_fix_only"],
        new["zero"]["probes"],
        strict=True,
    ):
        require(t["n"] == a["input"] == b["input"] == q["input"])
        require(t["stock"] == a["score_digest"] != b["score_digest"])
        require((t["closed"] == t["stock"]) == (a["input"] < 100))
        require(q == a)
        changes.append(b["tokens_digest"] != a["tokens_digest"])
    require(sum(changes) == 1)
    first = read("boundary.json")
    for section in ["original", "short_fix"]:
        require(first[section]["before12"]["changed"] == 0)
    require(
        first["original"]["at12"]["changed"] == 258
        and first["short_fix"]["at12"]["changed"] == 0
    )
    require(first["batch_128"]["12"]["r"]["changed"] == 0)
    require(first["batch_128"]["12"]["rs"]["changed"] == 8)
    counts = sum(p["score_count"] for p in new["zero"]["probes"])
    generated = sum(p["labels"] for p in new["zero"]["probes"])
    print(
        f"Closed adapter, first score vectors matching stock: 0/5 then 2/5 then 5/5 ({counts:,} values, {generated} generated IDs)"
    )
    if full:
        device = read("device.json")
        for label in ("trained_ops", "bridge"):
            summary = device[label]["summary"]
            parts = device[label]["detail"]
            require(
                len(parts) == summary["tests"] == 60 and summary["compared"] == 28508160
            )
            require(sum(r["n"] * 8192 for r in parts) == summary["compared"])
            close(max(r["max_abs"] for r in parts), summary["max_abs"])
            require(len(summary["rejected"]) == 7)
        for label in ("selected", "bypass-selected"):
            r = device["trained"][label]
            require(
                r["binary"] == new["stock"]["binary"]
                and r["adapter"] == device["trained_ops"]["summary"]["sha256"]
            )
            require(r["no_adapter_request"] == (label == "bypass-selected"))
            for o, a in zip(new["stock"]["probes"], r["probes"], strict=True):
                require(
                    (o["score_digest"] == a["score_digest"])
                    == (label == "bypass-selected")
                )
                if label == "bypass-selected":
                    require(a == o)
        tile = device["tile"]
        require(
            tile["binary"] == new["stock"]["binary"]
            and tile["closed"] == new["zero"]["adapter"]
        )
        require([q["n"] for q in tile["checks"]] == [4096, 4097, 4098, 7937])
        require(
            all(
                q["first"] == q["second"] and q["generated_identical"]
                for q in tile["checks"]
            )
        )
        print(
            "Closed, loaded single pass vs two passes. All four 4096-row boundary checks match."
        )
    return new


def experiments(rows, tasks, seeds):
    keys = {(r["name"], r["seed"]) for r in rows}
    names = {r["name"] for r in rows}
    require(len(names) == tasks and len(keys) == len(rows) == len(seeds) * tasks)
    require(keys == {(name, seed) for name in names for seed in seeds})
    require(len({x["worker"] for x in rows}) == len({x["adapter"] for x in rows}) == 1)
    for r in rows:
        require(r["cap"] == 2048 and r["temp"] == 0.67 and r["effort"] == "xhigh")
        require(
            0 < r["pred"] == sum(r["prediction_counts"]) <= 2048
            and r["calls"] == len(r["prediction_counts"]) <= 3
        )
        require(r["calls"] == r["reads"] + 1 and r["sec"] > 0)
        require(r["success"] == (r["passed"] == r["total"]))
        require(
            r["verified"] == (r["success"] and r["extra_passed"] == r["extra_total"])
        )
    return names


def samples():
    items = read("sample.json")
    pack = read("targets.json")
    require(pack["manifest"]["plan"] == sha("protocol.txt"))
    seen = set()
    for part, label, count, seeds in [
        ("train", "train", 32, [1171, 8117, 5903]),
        ("dev", "development", 8, [6043, 1553, 737]),
    ]:
        samples = items[label]
        names = experiments(samples, count, seeds)
        require(not seen & names)
        seen |= names
        wins = Counter(r["name"] for r in samples if r["verified"])
        chosen = {r["sequence_hash"]: r for r in samples if r["eligible"]}
        require(len(chosen) == len(pack[part]) == pack["manifest"][part]["n"])
        for r in pack[part]:
            ex = chosen.pop(r["source"])
            require(ex["verified"] and ex["closed"] and ex["pred"] >= 100)
            require((r["task"], r["seed"]) == (ex["name"], ex["seed"]))
            require(r["mixed"] == (wins[r["task"]] in [1, 2]))
            require([b - a for a, b in r["spans"]] == ex["prediction_counts"])
            require(sum(b - a for a, b in r["spans"]) == r["pred"] == ex["pred"])
            require(all(b <= x for (_, b), (x, _) in zip(r["spans"], r["spans"][1:])))
        require(
            sum(x["pred"] for x in pack[part]) == pack["manifest"][part]["labelled"]
        )
        print(
            f"{part} selection: {sum(wins.values())}/{len(samples)} verified, {len(pack[part])} kept"
        )
    return pack, seen


def training(runs, pack):
    evidence = read("training.json")
    settings = evidence["parameters"]
    rows = evidence["updates"]
    require(settings["plan"] == sha("protocol.txt"))
    require(settings["checkpoints"] == [0, 8, 20, 40])
    require(settings["steps"] == 40 == len(rows))
    require(settings["trainable"] == (2 + 1 + 4 * 2) * 16 * 8192 + 6 * 8192)
    require(settings["warm"] == 4 and settings["lr"] == [0.0025, 0.00025])
    deck = settings["sample_order"]
    tasks = {f"train-{r['order']}": r for r in pack["train"]}
    exposures = [k for pair in deck for k in pair]
    require(len(exposures) == settings["examples"] == 80)
    require(len(set(exposures)) == settings["unique"] == 46)
    require(len({tasks[k]["task"] for k in exposures}) == settings["tasks"] == 31)
    require(sum(tasks[k]["mixed"] for k in exposures) == settings["mixed"] == 65)
    require(sum(r["labels"] for r in rows) == settings["tokens"] == 57110)
    for i, (pair, r) in enumerate(zip(deck, rows, strict=True), start=1):
        require(pair == r["pair"] and len(pair) == 2 and i == r["step"])
        require(tasks[pair[0]]["task"] != tasks[pair[1]]["task"])
        require(r["labels"] == sum(tasks[k]["pred"] for k in pair))
        require(
            r["seconds"] > 0
            and 0 < r["gradient_norm"] < math.inf
            and r["training_ce"] > 0
        )
    devs = {f"dev-{r['order']}": r for r in pack["dev"]}
    summaries = []
    for step, obj in zip(settings["checkpoints"], evidence["evaluations"], strict=True):
        summary = obj["summary"]
        total = summary["total"]
        summaries.append(summary)
        require(step == summary["step"] and total["count"] == 7900)
        require(len(summary["channels"]) == 6)
        for avg, maximum in summary["channels"].values():
            require(0 <= avg <= maximum < 1 and (avg == 0) == (step == 0))
        require(set(obj["by_item"]) == set(devs))
        for k, r in obj["by_item"].items():
            require(r["count"] == devs[k]["pred"])
            require(r["hits"] - r["teacher_hits"] == r["introduced"] - r["lost"])
        for k, v in total.items():
            close(v, sum(r[k] for r in obj["by_item"].values()))
        close(summary["nll"], total["nll_sum"] / total["count"])
        print(
            f"Step {step:>2}: loss {summary['nll']:.6f}, replay top choice {total['hits']}/{total['count']}"
        )
    chosen = evidence["selected"]
    best = min(summaries[1:], key=lambda r: (r["nll"], r["step"]))
    require(all(chosen[k] == best[k] for k in best))
    close(best["nll"] - summaries[0]["nll"], chosen["delta_nll"])
    require(summaries[0]["sha256"] == runs["zero"]["adapter"])
    require(best["sha256"] == read("device.json")["trained_ops"]["summary"]["sha256"])
    require(len({s["sha256"] for s in summaries}) == 4)
    print("Selected", best["step"], best["sha256"])
    sample = read("entry.json")
    require(sample["adapter"] == chosen["sha256"])
    require(len(sample["rows"]) == len(devs))
    require({q["uid"] for q in sample["rows"]} == set(devs))
    for q in sample["rows"]:
        require(
            q["positions"]
            == devs[q["uid"]]["pred"]
            == q["changed"]
            == q["changed_on_shift"]
        )
    denom = sum(q["base_sq"] for q in sample["rows"])
    for k, target in [("bridge_delta_sq", "rel_l2"), ("shift_sq", "shift_rel")]:
        close(math.sqrt(sum(q[k] for q in sample["rows"]) / denom), sample[target])
    print("Entry shift RMS against original input", round(sample["shift_rel"], 6))
    return chosen


def changes(a, b):
    return sum(
        int(y["verified"] and not x["verified"]) for x, y in zip(a, b, strict=True)
    )


def blind(runs, chosen, seen):
    b = read("blind.json")
    arms = []
    for name in ["stock", "light"]:
        rows = sorted(b[name], key=lambda r: (r["name"], r["seed"]))
        arms.append(rows)
        tickets = experiments(rows, 8, [3109, 6431])
        require(not seen & tickets)
        require(rows[0]["worker"] == runs["stock"]["binary"])
        require(rows[0]["adapter"] == (None if name == "stock" else chosen["sha256"]))
        passed = Counter(r["name"] for r in rows if r["verified"])
        print(
            f"Unseen {name}: {sum(passed.values())}/16, both seeds for {sum(x == 2 for x in passed.values())}/8, output {sum(r['pred'] for r in rows):,}, {sum(r['sec'] for r in rows):.2f}s"
        )
    stock, light = arms
    for a, z in zip(stock, light, strict=True):
        require(
            all(
                a[k] == z[k]
                for k in ("name", "seed", "digest", "total", "extra_total", "prompt")
            )
        )
    print("Recovered", changes(stock, light), "lost", changes(light, stock))


def profiles(runs, chosen):
    job = read("ticket-zero.json")
    ids = read("identity.json")
    require(job["worker"] == ids["build"]["worker"] == runs["zero"]["binary"])
    require(job["closed"] == runs["zero"]["adapter"])
    require(ids["build"]["adapter"] == chosen["sha256"])
    require(sha("protocol.txt") == ids["build"]["plan"])
    for q, n in zip(job["queries"], (31, 687, 4097, 5409), strict=True):
        require(q["n"] == n and q["one"] == q["two"])
        require(
            q["one"]["count"] == 8
            and len(q["one"]["logits"]) == 64
            and len(q["one"]["generation"]) == 64
        )
    print(
        "Serving arithmetic with cold inputs. Four closed comparisons matched, including 4097 and 5409 tokens."
    )


def pairing(rows):
    return {(r["name"], r["seed"]): r for r in rows}


def continuation():
    primary = read("blind.json")
    literal = read("literal.json")
    follows = read("follow-up.json")
    require(
        sha("follow-up.txt")
        == follows["plan"]
        == "4b465bd6914f654aba6aa0c69387c027892b512e5456fd929347943aaadd76bf"
    )
    arms = []
    for arm in ("stock", "light"):
        before = pairing(primary[arm])
        after = before.copy()
        local = pairing(literal[arm])
        require(before.keys() == local.keys())
        for k, r in before.items():
            token_parts = local[k]["parts"]
            require([u["n"] for u in token_parts] == r["prediction_counts"])
            require(
                all(u["tandem"] is None and u["repeat_256"] == 0 for u in token_parts)
            )
        changeset = pairing(follows["arms"][arm])
        require(len(changeset) == len(follows["arms"][arm]))
        require(
            changeset.keys()
            == {k for k in before if before[k]["reason"] == "other_action"}
        )
        for k, q in changeset.items():
            a = before[k]
            z = q["new"]
            require(
                a["pred"] == q["prior_tokens"]
                and a["calls"] == q["prior_calls"] < z["calls"]
            )
            require(a["prediction_counts"] == z["prediction_counts"][: a["calls"]])
            require(
                all(
                    a[key] == z[key]
                    for key in (
                        "worker",
                        "adapter",
                        "temp",
                        "cap",
                        "seed",
                        "effort",
                        "prompt",
                        "name",
                        "digest",
                        "extra_total",
                        "total",
                    )
                )
            )
            require(a["sec"] <= z["sec"] and not a["verified"])
            after[k] = z
        experiments(list(after.values()), 8, [3109, 6431])
        arms.append(after)
        print(
            f"Additional tool responses, {arm}. Continued {len(changeset)} attempts, new combined score {sum(r['verified'] for r in after.values())}/16."
        )
    x, y = arms
    require(x.keys() == y.keys())
    a, b = [x[k] for k in sorted(x)], [y[k] for k in sorted(x)]
    require((changes(a, b), changes(b, a)) == (3, 1))
    for group, n, tokens, sec in [(a, 10, 14287, 326.7), (b, 12, 14162, 448.4)]:
        require(sum(t["verified"] for t in group) == n)
        require(sum(t["reason"] == "change" for t in group) == 12)
        require(sum(t["pred"] for t in group) == tokens)
        require(round(sum(t["sec"] for t in group), 1) == sec)
    print(f"Follow-up. Recovered {changes(a, b)}, lost {changes(b, a)}.")


def signal_size():
    gate = read("gates.json")
    talus = gate["talus"]
    require(
        talus["sha256"]
        == "cd1328a223cf9e8b30da5f44c8b051d909de5a1e7e6abf6f1cc3fb963c968494"
    )
    require(talus["entry_rank"] == talus["mixer_rank"] == 128 and talus["step"] == 40)
    require(talus["nonzero_lora_out"] == 0 and talus["lora_out"] == 202)
    require(talus["rescale"]["combined"]["nonzero"] > 0)
    for x, g in zip(
        read("training.json")["evaluations"], gate["goldcrest"], strict=True
    ):
        require(x["summary"]["sha256"] == g["sha256"])
        require(g["step"] == x["summary"]["step"])
        for k, vals in x["summary"]["channels"].items():
            for value, z in zip(vals, ("mean", "max"), strict=True):
                close(value, g["values"][k][z])
    for seq in [
        talus["values"],
        talus["rescale"],
        *(g["values"] for g in gate["goldcrest"]),
    ]:
        summary = seq["combined"]
        parts = [v for k, v in seq.items() if k != "combined"]
        require(all(p["n"] == 8192 for p in parts))
        require(summary["nonzero"] == sum(p["nonzero"] for p in parts))
        close(summary["mean"], statistics.mean(p["mean"] for p in parts))
        close(summary["max"], max(p["max"] for p in parts))
    data = read("signals.json")
    require(sum(s["positions"] for s in data["cases"]) == data["positions"] == 7900)
    for a, z in zip(read("entry.json")["rows"], data["cases"], strict=True):
        require(a["uid"] == z["uid"] and a["positions"] == z["positions"])
        close(a["base_sq"], z["base_sq"])
    for arm in ("talus", "goldcrest"):
        for name, val in data[arm].items():
            sq = sum(s[arm][name] for s in data["cases"])
            base = (
                sum(s["base_sq"] for s in data["cases"])
                if name.startswith("entry")
                else 8192 * data["positions"]
            )
            close(val, math.sqrt(sq / base))
    close(data["goldcrest"]["entry"], read("entry.json")["rel_l2"])
    digits = [
        data["goldcrest"][n] / data["talus"][n]
        for n in ["mix15", "mix19", "mix23", "mix27"]
    ]
    print(
        f"Same first-pass states. Ratios of later feedback RMS range from {min(digits):.2f} to {max(digits):.2f}."
    )


def main():
    checksums()
    runs = controls()
    pack, seen = samples()
    chosen = training(runs, pack)
    blind(runs, chosen, seen)
    profiles(runs, chosen)
    signal_size()
    continuation()
    print(
        "Aggregate evidence reconciles. Model execution and the original timings are not reproduced here."
    )


if __name__ == "__main__":
    main()

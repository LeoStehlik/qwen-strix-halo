"""Offline checks for Qwen4 2026.12.5. Run with Python 3.10+ and no packages."""
import hashlib
import json
import math
from pathlib import Path
from statistics import median, mean

ROOT = Path(__file__).resolve().parent
OLD, NEW, GUFO = "2026.12.4", "2026.12.5", "Gufo 0.45.0"
ORDER = [NEW, GUFO, GUFO, NEW, OLD, OLD]
READS = [1031, 4096, 8192, 32768, 32768, 32768]
WORKER = "9cc8a1b4912251da157ca715b94a85c11c35fc5b99d186e4e1b7135b7c40499a"
SOURCE = "5e4005bb91e3364f56bad1de4648ff3a251799d9"


def require(condition, label):
    if not condition:
        raise ValueError(label)


def rows(name):
    return [json.loads(line) for line in (ROOT / f"{name}.jsonl").read_text().splitlines()]


def check_files():
    files = {"reads.jsonl", "runs.json", "replay.jsonl", "boundaries.jsonl",
             "delta.jsonl", "expert-error.jsonl", "readers8.txt", "readers32.txt"}
    seen = set()
    for entry in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, name = entry.split("  ", 1)
        require(name in files and name not in seen, "unexpected manifest entry")
        require(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name)
        seen.add(name)
    require(files == seen, "incomplete manifest")
    runs = json.loads((ROOT / "runs.json").read_text())
    require(runs["engine"] == SOURCE and runs["sha256"][NEW] == WORKER, "worker identity")
    require(len(runs["ctest"]) == 10, "HIP test count")
    for run in ("gc-race1", "gc-race2", "gc-full"):
        r = runs["samples"][run]
        print(f"{run}: ready {r['worker_ready_seconds']} s, "
              f"lowest sample {r['lowest_sampled_available_mib']:,} MiB available, "
              f"{r['swap_pages_out']} pages swapped out")


def timed(records):
    require(len(records) == 36, "six launches with six prompts each")
    source = ROOT.parent / "gufo-qwen4-prefill-2026-12-29" / "prompts.json"
    prompts = json.loads(source.read_text())
    samples = {worker: [] for worker in ORDER}
    for run, worker in enumerate(ORDER, 1):
        block = records[(run-1)*6:run*6]
        require([r["n"] for r in block] == READS, "prompt order")
        for r, ref in zip(block, records[:6]):
            fixture = prompts[str(r["n"])]
            require((r["run"], r["worker"]) == (run, worker), "launch order")
            require(r["prompt"] == fixture["sha256"], "prompt changed")
            require(r["answer"] == fixture["ticket"], "answer mismatch")
            require(r["reuse"] == 0 and 0 < r["ms"] < math.inf, "timing or reuse")
            if worker != GUFO:
                require(r["ids"] == ref["ids"], "timed output IDs")
        if worker != GUFO:
            require(len({r["scores"] for r in block[-3:]}) == 1, "within-run scores")
        samples[worker].extend(r["ms"]/1000 for r in block[-3:])
    for name in (OLD, NEW, GUFO):
        t = samples[name]
        require(len(t) == 6, "32K read count")
        print(f"{name:12s} 6 reads, {mean(t):.4f} s, {32768/mean(t):,.2f} tok/s, "
              f"range {min(t):.4f} to {max(t):.4f} s")
    now = mean(samples[NEW])
    for name in (OLD, GUFO):
        before = mean(samples[name])
        print(f"vs {name}: {before-now:.4f} s saved, rate {before/now-1:+.2%}, "
              f"time {now/before-1:+.2%}")


def upstream(records):
    """Check the previous day's two upstream reads against the six Goldcrest reads."""
    study = ROOT.parent / "gufo-qwen4-prefill-2026-12-29"
    earlier = json.loads((study / "upstream.json").read_text())
    target = [r for r in records if r["worker"] == NEW and r["n"] == 32768]
    base = []
    for key in ("currentA", "currentB"):
        meta = earlier["meta"][key]
        require(meta["binary"] == "46d9c664db5ada5760fdc0eff3b14dabbb64a4fc3636632484419b74d8b6efd7",
                "upstream SHA-256")
        args = meta["args"]
        for flag, value in (("--prefill", "4096"), ("--kv", "int8"),
                            ("--max-context", "262144"), ("--expert-cache", "10240"),
                            ("--spec", "3"), ("--conversation-cache-mib", "0")):
            require(args[args.index(flag)+1] == value, flag)
        sample = [r for r in earlier["requests"][key] if r["n"] == 32768]
        require(len(sample) == 1, "one upstream 32K read per launch")
        base.extend(sample)
    require(len(target) == 6 and all(r["reuse"] == 0 for r in base + target), "32K reuse")
    require(len({r["prompt"] for r in base + target}) == 1, "32K inputs differ")
    require(all(r["ans"] == target[0]["ids"] for r in base), "upstream 32K answer")
    old = mean(r["ms"] for r in base) / 1000
    new = mean(r["ms"] for r in target) / 1000
    print(f"Strata v0.2.45: 2 earlier reads, {old:.5f} s, {32768/old:,.2f} tok/s")
    print(f"Goldcrest vs upstream: {old-new:.4f} s saved, rate {old/new-1:+.2%}, "
          f"time {new/old-1:+.2%}")


def paired(records, count, hits):
    # Some labels recur. Match each visit to the preceding occurrence in sequence.
    cold, visits = {}, []
    for r in records:
        name = r["name"]
        if name.endswith("-cold"):
            require(name[:-5] not in cold, "second cold record without a return")
            cold[name[:-5]] = r
        elif name.endswith("-warm"):
            require(name[:-5] in cold, "return without a cold record")
            base = cold.pop(name[:-5])
            require(base["reuse"] == 0 and 0 <= r["reuse"] < r["n"], "replay lengths")
            for k in ("n", "prompt", "ids", "scores", "lp"):
                require(r[k] == base[k], f"{name} mismatched {k}")
            visits.append(r)
    require(not cold and len(visits) == count, "pair count")
    require(sum(r["reuse"] > 0 for r in visits) == hits, "actual prefix hits")
    reused = sum(r["reuse"] for r in visits)
    print(f"{count} cold/return pairs matched, {hits} hits, {reused:,} tokens reused")
    return reused


def outputs(records, deltas):
    old, new = records[:121], records[121:]
    require(len(old) == len(new) == 121, "release comparison count")
    changed = set()
    items = {}
    seen = {}
    for i, (x, y) in enumerate(zip(old, new)):
        require(x["worker"] == OLD and y["worker"] == NEW, "release pair")
        require(x["seq"] == y["seq"] == i, "request sequence")
        for k in ("name", "n", "prompt", "ids", "reuse"):
            require(x[k] == y[k], f"{i} mismatched {k}")
        if x["name"] != "spacer":
            items[i] = (x, y)
            if x["scores"] != y["scores"]:
                changed.add(i)
            if x["name"].startswith(f"p{i//2}-") and i <= 8:
                print(f"{x['n']:,} one cold pair: {x['ms']} -> {y['ms']} ms")
    n_ids = sum(len(x["ids"]) for x, _ in items.values())
    require((len(items), n_ids, len(changed)) == (71, 367, 17), "output changes")
    require(sum(len(x["ids"]) for x in new) == 417, "separator accounting")
    require(sum(x["lp"] != y["lp"] for x, y in items.values()) == 14, "log probs")
    print(f"{n_ids} matching IDs in {len(items)} requests, {len(changed)} changed first scores")
    require([d["seq"] for d in deltas] == list(items), "score row order")
    for d in deltas:
        i = d["seq"]
        x, y = items[i]
        require(d["old"]["first"] == d["new"]["first"] == x["ids"][0], "top choice")
        for side in ("old", "new"):
            a = d[side]
            require(a["margin"] >= 0 and a["first"] != a["second"], "top two")
        require((0 < d["changed"] <= 248320) == (i in changed), "change count")
        require(0 <= d["rms"] <= d["max_abs"] < math.inf, "score delta scale")
        require((d["rms"] > 0) == (i in changed), "score delta")
        pair = (x["scores"], y["scores"])
        require(seen.setdefault(x["prompt"], pair) == pair, "duplicate input with different scores")
    require(len(seen) == 41 and sum(a != b for a, b in seen.values()) == 8,
            "unique input counts")
    alt = [d for d in deltas if d["old"]["second"] != d["new"]["second"]]
    require(len(alt) == 1, "runner-up count")
    print("8 of 41 distinct inputs changed scores. The runner-up changed for",
          items[alt[0]["seq"]][0]["name"])
    for d in deltas:
        r = items[d["seq"]][0]
        if r["name"] in ("p2-8192", "p3-32768"):
            print(f"{r['name']} lead over second: {d['old']['margin']:.4f} -> "
                  f"{d['new']['margin']:.4f}")
    require(paired(new, 21, 17) == 33720, "reused token count")


def experts(records):
    require(len(records) == 2812 and len({r["layer"] for r in records}) == 40, "expert rows")
    den = math.fsum(r["ref_sq"] for r in records)
    a, b = [math.sqrt(math.fsum(r[f"{k}_err_sq"] for r in records)/den) for k in ("a", "b")]
    require(all(r["b_err_sq"] < r["a_err_sq"] for r in records), "expert row")
    print(f"{len(records)} expert rows: {a:.5%} -> {b:.5%} relative RMS, ratio {a/b:.2f}")


def readers(n):
    lines = (ROOT / f"readers{n}.txt").read_text().splitlines()
    require(len(lines) == 27 and lines[-1] == "Passed 24 copies, every byte verified", "gather checks")
    timings = {}
    for i, line in enumerate(lines[2:-1]):
        fields = line.split()
        state, pair, free, pages = map(int, fields[1:5])
        require((state, pair, free) == (i//8, (i//2)%4, (i%2)^((i//2)%2)), "gather order")
        values = dict(f.split("=", 1) for f in fields[6:])
        require(values["threads"] == str(n) and values["rows"] == "458752", "readers")
        require(values["before"] == "1" and values["different"] == "0", "affinity check")
        require(values["masks"] == ("1", "ffff0000")[free], "core selection")
        require(pages == (220442, 220442, 0)[state], "page residency")
        timings[state, pair, free] = int(values["total"])/1000
    for s, label in enumerate(("mapped", "fresh mapping", "storage")):
        a, b = [median(timings[s, r, k] for r in range(4)) for k in (0, 1)]
        print(f"{n} readers, {label}: {a:.2f} -> {b:.2f} ms")


if __name__ == "__main__":
    check_files()
    timed(rows("reads"))
    upstream(rows("reads"))
    outputs(rows("replay"), rows("delta"))
    print("Earlier development worker")
    paired(rows("boundaries"), 33, 25)
    experts(rows("expert-error"))
    readers(32)
    readers(8)

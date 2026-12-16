#!/usr/bin/env python3
"""Check the published counters and print the matched cold comparison. Standard library only."""
import csv
import hashlib
import json
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent


def read(name):
    with (HERE / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def validate(condition, why):
    if not condition:
        raise ValueError(why)


def main():
    cases = (HERE / "cases.json").read_bytes()
    validate(hashlib.sha256(cases).hexdigest() == "617b09255ea12ffed58e653b1beb54d10f608ac5cc45b9f604f5cd40ed75f3df", "fixture")
    sizes = {name: len(ids) for name, ids, cap in json.loads(cases) if ids}
    outputs = json.loads((HERE / "output-ids.json").read_text())
    rows, early = read("prefill.csv"), read("initial.csv")
    runs = {r["run"] for r in rows + early}
    validate(len(rows) == 108 and len(early) == 48 and len(runs) == 19, "row counts or duplicate runs")
    by_key = {}
    for r in rows + early:
        run, case = r["run"], r["case"]
        ids = outputs[run][case]
        digest = hashlib.sha256(str(ids).encode()).hexdigest()[:10]
        validate(digest == r.get("output_sha256_10", r.get("token_hash")), (run, case, "token hash"))
        total = int(r["input_tokens"])
        read_n = int(r.get("read", r.get("read_tokens")))
        reused = int(r.get("reused", r.get("reused_tokens")))
        validate(total == read_n + reused, (run, case, "accounting"))
        if case in sizes:
            validate(total == sizes[case], (run, case, "input length"))
        if case.startswith("cold"):
            validate(reused == 0, (run, case, "cold prompt had a cache hit"))
        if "kind" in r and r["kind"] == "full":
            by_key[run, case] = r
    a, b = "fastplain1", "fastplain2"
    validate(outputs[a] == outputs[b], "fast runs diverged")
    validate(sum(map(len, outputs[a].values())) == 1045, "token count")
    for run in (a, b):
        validate(sum(r["fixed_answer_check"] == "1" for r in rows if r["run"] == run) == 4, run)
        validate(all(outputs[run][c][0] != outputs["reference"][c][0] for c in sizes if c.startswith("cold")), "drift")
        follow = by_key[run, "warm3"]
        validate((int(follow["reused"]), int(follow["input_tokens"])) == (16639, 16665), "reuse")
    memory = read("memory.csv")
    validate({m["run"] for m in memory} == runs, "memory series")
    stats = {}
    for name, group in (("Stock profile", ["base-2"]), ("Patched", ["pr-1"]), ("Vulkan", ["vk-2"]), ("Tuned", [a, b])):
        c = [by_key[n, "cold3"] for n in group]
        validate(all(int(r["generated"]) == 256 for r in c), name)
        pp = 1000 * sum(int(r["read"]) for r in c) / sum(float(r["pp_ms"]) for r in c)
        gen = 1000 * sum(int(r["generated"]) for r in c) / sum(float(r["gen_ms"]) for r in c)
        wall = statistics.mean(float(r["wall_s"]) for r in c)
        stats[name] = pp, gen, wall
        samples = [m for m in memory if m["run"] in group]
        low = min(float(m["mem_available_mib"]) for m in samples) / 1024
        swap = sum(max(int(m["pages_out_since_start"]) for m in samples if m["run"] == n) for n in group)/256
        print(f"{name:14s} PP {pp:7.1f} tok/s  decode {gen:5.1f} tok/s  wall {wall:7.4f} s  low {low:4.1f} GiB  swap out {swap:.1f} MiB")
    v, t = stats["Vulkan"], stats["Tuned"]
    print(f"Prefill change {t[0]/v[0]-1:+.1%}, wall time change {t[2]/v[2]-1:+.1%}")
    print(f"Checked {len(runs)} unique runs, {len(memory)} memory samples and 1,045 repeated token IDs.")


if __name__ == "__main__":
    main()

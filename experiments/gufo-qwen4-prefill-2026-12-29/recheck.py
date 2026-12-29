"""Audit the release follow-up against the cold prompts, issued calls and GPU timeline."""
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent
SKEPTIKAL = "4b473d30278a6ac3eaf65b43e09cbb3a14c64bd48883d46e3ec1288b655e91e0"
UPSTREAM = "46d9c664db5ada5760fdc0eff3b14dabbb64a4fc3636632484419b74d8b6efd7"


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def obj(file):
    return json.loads((ROOT / file).read_text())


def groups(name):
    result = defaultdict(list)
    for line in (ROOT / name).read_text().splitlines():
        r = json.loads(line)
        result[r["run"]].append(r)
    return result


def compare():
    ext = obj("upstream.json")
    ref = obj("runs.json")
    strata, gufo = groups("strata.jsonl"), groups("gufo.jsonl")
    for run in "AB":
        a, b = ref["overlap" + run], ext["meta"]["current" + run]
        check(a["binary"] == SKEPTIKAL and b["binary"] == UPSTREAM, "worker identity")
        check(a["args"][1:] == b["args"][1:], "engine arguments")
        check(b["records"] == len(ext["requests"]["current" + run]) == 10, "run length")
    print("tokens | 2026.12.4 | 0.2.45 | Gufo | seconds ahead of our worker (upstream, Gufo)")
    matched = changed = 0
    for i, n in enumerate((1031, 4096, 8192, 32768, 131072)):
        own, other, g = [], [], []
        for run, number in zip("AB", "12"):
            a = strata["overlap" + run][2 * i]
            b = ext["requests"]["current" + run][2 * i]
            c = gufo["gufo" + number][2 * i]
            check(a["name"] == b["name"] == c["name"] == f"p{i}-{n}", "label")
            check(a["n"] == b["n"] == c["n"] == c["timings"]["prompt_n"] == n, "length")
            check(a["prompt"] == b["prompt"] == c["prompt"], "prompt hash")
            check(a["reuse"] == b["reuse"] == c["timings"]["cache_n"] == 0, "reuse")
            check(a["cap"] == b["cap"] == 8 and a["opts"] == b["opts"], "sampling")
            check(a["ans"] == b["ans"] and a["ans"], "source response")
            matched += 1
            changed += int(a["scores"] != b["scores"])
            own.append(a["ms"] / 1000)
            other.append(b["ms"] / 1000)
            g.append(c["timings"]["prompt_ms"] / 1000)
        x, y, z = map(mean, (own, other, g))
        print(f"{n} | {n/x:.1f} | {n/y:.1f} | {n/z:.1f} | {x-y:.3f}, {x-z:.3f}")
    print(f"Strata comparisons on source prompts only: {matched} matching answers, {changed} differing score hashes.")


def gaps():
    for label in ("clr-side", "clr-gufo-serve"):
        trace = obj("windows.json")[label]
        end, idle = 0, []
        for a, b in sorted((a, a + length) for a, length, _, _, grid in trace["events"] if grid):
            if a > end:
                idle.append(a - end)
            end = max(end, b)
        if end < trace["duration_ns"]:
            idle.append(trace["duration_ns"] - end)
        print(f"{label} gaps {len(idle)}, under 0.1 ms {sum(i<100000 for i in idle)}, "
              f"median {median(idle)/1000:.3f} us, max {max(idle)/1e6:.3f} ms, "
              f"total {sum(idle)/1e6:.3f} ms out of {trace['duration_ns']/1e6:.3f} ms.")


def picker():
    runs = obj("picker.json")
    check(len(runs) == 13, "picker sample size")
    for r in runs:
        check(r["matched"] and r["fresh"] + r["reused"] == r["n"], r["label"])
    a, repeat, other, back, append = [r for r in runs if r["set"] == "exact"]
    check(a["n"] == repeat["n"] == back["n"] and repeat["reused"] == back["reused"] > 0, "return")
    check(other["reused"] == append["reused"] == 0, "cold or new turn")
    for r in (a, repeat, back, append):
        print(f"{r['label']}: reused {r['reused']}/{r['n']} in {r['prefill_ms']} ms, {r['wall_s']} s total.")


if __name__ == "__main__":
    compare()
    gaps()
    picker()

import concurrent.futures as ft
import hashlib
import time
import urllib.request
from pathlib import Path

root = "https://raw.githubusercontent.com/JohannesBertens/strix-benchmarks/2b048ecd0f2e9a0936e390e605890e3b55034d17/"
things = [
    "data/speed/" + a + "_" + b + "." + c
    for a in ("code", "prose")
    for b in ("4k", "32k", "128k")
    for c in ("txt", "ids")
]
things += [
    "scripts/common/bench-speed.py",
    "scripts/common/benchmark.py",
    "scripts/common/env.sh",
    "scripts/gufo/start.sh",
    "data/speed/suite_manifest.json",
]
for ts in [
    "20261219T155109.715887Z",
    "20261218T025516.634483Z",
    "20261218T030357.350186Z",
]:
    things.extend(
        "results/gufo/" + ts + "/speed/" + f for f in ("speed.jsonl", "summary.json")
    )


def entry(name):
    target = Path("bertens") / name
    target.parent.mkdir(exist_ok=True, parents=True)
    if not target.exists():
        for n in range(3):
            try:
                with urllib.request.urlopen(root + name, timeout=30) as res:
                    blob = res.read()
                break
            except Exception:
                if n == 2:
                    raise
                time.sleep(2**n)
        target.write_bytes(blob)
    return hashlib.sha256(target.read_bytes()).hexdigest() + "  " + name


with ft.ThreadPoolExecutor(5) as p:
    print(*p.map(entry, things), sep="\n")

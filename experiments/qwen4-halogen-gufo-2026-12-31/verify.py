#!/usr/bin/env python3
"""Check the published numbers offline or reconstruct the selection from two pinned files."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
SOURCES = (
    ("0.45", "3b440f2445c2901626220821dc0f0ebb7b6a52c1",
     "3dea590cb18f321af200dd8c3feff2a2be5fd796cb7d7ed1eba5feefa14436f8",
     "33cb475f4d6f3c1ed72d9a9b9ae664f178efbdd4", "2026-12-24", "7.3.7"),
    ("0.46", "bfb658d4fc406042e2bac270613df935a41678f9",
     "52aaf516a73eb90edb29e3a07474d6a1287b9c2ad8927592186accc13377beae",
     "28444b8dee8fd005c7d911127bdb5acc5cd872ed", "2026-12-30", "7.3.9"),
)
DEPTHS = (4096, 8192, 12288, 16384, 32768, 65536, 131072, 262144, 524288, 1000000)
COLUMNS = ("single-ar-q4", "single-drafter-q4", "single-ar-q8", "single-drafter-q8")
HEADER = ("release", "suite", "depth", "fresh_prefill_tok_s", "decode_tok_s", "n", "run")
URI = "https://raw.githubusercontent.com/gufo-org/gufo/{}/docs/internal/models/qwen4-35b-a3b/benchmarks.json"


def check(ok, label):
    if not ok:
        raise ValueError(label)


def extract(folder):
    out = io.StringIO()
    write = csv.writer(out, lineterminator="\n").writerow
    write(HEADER)
    aggregates = []
    for version, revision, digest, measured, date, kernel in SOURCES:
        data = (folder / (revision + ".json")).read_bytes()
        check(sha256(data).hexdigest() == digest, "unexpected file for " + version)
        doc = json.loads(data)
        check(doc["schema"] == "gufo-benchmarks/2" and doc["model"]["id"] == "qwen4-35b-a3b", "schema")
        suites = {s["id"]: s for s in doc["suites"]}
        base = f"gufo-{date}-{measured[:8]}-"
        for name in COLUMNS:
            s = suites[name]
            run = base + name
            details = doc["runs"][run]
            host = doc["hosts"][details["host"]]
            check(details["version"] == measured and details["date"] == date, run)
            check(host["kernelRelease"] == kernel and host["gpuArchitecture"] == "gfx1151", "hardware")
            fixed = s["fixed"]
            check((fixed["output_tokens"], fixed["prompt_tokens"], fixed["concurrency"]) == (128, 2048, 1),
                  "lengths or concurrency")
            draft = "-drafter-" in name
            check(fixed.get("drafter") == ("dflash2" if draft else None), "draft choice")
            # Full run names exclude copied aliases, prior builds and repetitive trials.
            for depth in DEPTHS:
                params = {"depth": depth}
                if draft:
                    params["workload"] = "mixed"
                [record] = [r for r in s["results"] if r["engine"] == "gufo" and r["run"] == run
                            and r["params"] == params and r["status"] == "measured"]
                pre, dec = (record["metrics"][m] for m in ("prefill_tok_s", "decode_tok_s"))
                check(pre["n"] == dec["n"] == 1 and pre["sd"] is None and dec["sd"] is None, "replication")
                write((version, name, depth, f'{pre["value"]:.2f}', f'{dec["value"]:.2f}', 1, run))
        [group] = [r for r in suites["multi-drafter-q4"]["results"]
                   if r["run"] == base + "multi-mixed-q4-dflash2-5"
                   and r["params"] == {"concurrency": 8, "workload": "mixed", "mode": "drafter"}]
        aggregates.append(round(group["metrics"]["aggregate_decode_tok_s"]["value"]))
    check(aggregates == [364, 328], "eight users, aggregate")
    return out.getvalue().encode()


def rows():
    raw = (HERE / "gufo.csv").read_bytes()
    check(sha256(raw).hexdigest() == "e616112550378ef975289d088d8fff08d6a24f6aecd8d1ce0b04048fd159948c", "CSV bytes")
    data = csv.DictReader(io.StringIO(raw.decode()))
    check(tuple(data.fieldnames) == HEADER, "CSV header")
    items = list(data)
    expected = [(v, name, depth, f"gufo-{date}-{run[:8]}-{name}")
                for v, _, _, run, date, _ in SOURCES for name in COLUMNS for depth in DEPTHS]
    check([(r["release"], r["suite"], int(r["depth"]), r["run"]) for r in items] == expected, "run order")
    check(all(r["n"] == "1" and float(r["fresh_prefill_tok_s"]) > 0 and float(r["decode_tok_s"]) > 0
              for r in items), "invalid rate or count")
    return {(r["release"], r["suite"], int(r["depth"])): r for r in items}


def compare(data):
    def pair(name, depth, field="decode_tok_s"):
        return tuple(float(data[v, name, depth][field]) for v, *_ in SOURCES)

    article = (HERE / "GUFO.md").read_text()
    overview = (HERE / "HALOGEN.md").read_text()
    wins = Counter()
    for depth in DEPTHS:
        values = [pair(name, depth) for name in COLUMNS]
        cells = [f"{old:.2f} → {new:.2f}" for old, new in values]
        check(f"| {depth:,} | " + " | ".join(cells) + " |" in article, "missing rate at " + str(depth))
        for name, (old, new) in zip(COLUMNS, values):
            wins[name] += new > old
        if depth in (4096, 32768, 131072, 524288):
            old, new = values[1]
            check(f"| {depth // 1024}K | {old:.3g} | {new:.3g} |" in overview, "headline rows")
        print(f"{depth:9,}", "  ".join(f"{100*(new/old-1):+6.1f}%" for old, new in values))
    check([wins[k] for k in COLUMNS] == [10, 7, 10, 4], "depth counts")
    check(pair(COLUMNS[1], 32768, "fresh_prefill_tok_s") == (3493.58, 3432.22), "fresh turn")
    check("| 8 users, total | 364 | 328 |" in overview, "aggregate row")
    hist = re.findall(r"^\| ([^|]+?) \| ([0-9,]+) \| ([0-9,]+) \| ([0-9.]+)× \|$", overview, re.M)
    check(len(hist) == 5, "historical table")
    for (_, a, b, ratio), orig in zip(hist, [(3935, 1898), (3696, 1997), (100, 68), (142, 96), (228, 305)]):
        nums = int(a.replace(",", "")), int(b.replace(",", ""))
        check(nums == orig and ratio == f"{nums[0] / nums[1]:.3f}", "historical ratio")
    print("Verified 80 single-user records, the separate aggregate row and five historical ratios.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, help="directory with the two upstream JSON files named by revision")
    parser.add_argument("--urls", action="store_true", help="print exact upstream files and SHA-256 digests")
    args = parser.parse_args()
    if args.urls:
        for _, tag, digest, *_ in SOURCES:
            print(URI.format(tag), digest)
        return
    if args.sources:
        check(extract(args.sources) == (HERE / "gufo.csv").read_bytes(), "upstream extraction differs")
        print("Reconstructed the complete CSV from both pinned benchmark files.")
    print("   Depth     Q4 AR   Q4 draft    Q8 AR   Q8 draft")
    compare(rows())


if __name__ == "__main__":
    main()

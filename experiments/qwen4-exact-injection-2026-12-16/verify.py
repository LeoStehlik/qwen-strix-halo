"""Audit the recorded hardware evidence offline, using only Python 3."""

import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "qwen4-fused-injection-2026-12-16"


def require(ok, label):
    if not ok:
        raise ValueError(label)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def read_json(path):
    return json.loads(path.read_text())


def verify_hashes(root):
    for line in (root / "SHA256SUMS").read_text().splitlines():
        sha, name = line.split("  ", 1)
        require(sha == digest((root / name).read_bytes()), name)


for folder in (OLD, HERE):
    verify_hashes(folder)
rows = read_csv(HERE / "cases.csv")
runs = read_json(HERE / "runs.json")
checks = read_csv(HERE / "checks.csv")
outputs = read_json(HERE / "outputs.json")
original = read_json(OLD / "outputs.json")
ref = {(m["run"], m["case"]): m for m in read_csv(OLD / "cases.csv")}
expected = ["ver", "B1", "A1", "A2", "B2", "timing", "longB1", "longA1", "longA2", "longB2", "ver64"]
require(list(runs) == expected and set(outputs) == set(runs), "run order or missing runs")
require(len({r["engine_sha256"] for r in runs.values()}) == 1, "single study binary")
by_case = {(m["run"], m["case"]): m for m in rows}
require(len(rows) == len(by_case) == sum(map(len, outputs.values())), "request count")
tail = read_json(OLD / "setup.json")["follow_up_tail"]
for run, meta in runs.items():
    recorded = outputs[run]
    r = meta["deployed_reference"]
    expect_flag = "2" if run.startswith("ver") else "unset" if "A" in run else "1"
    require(meta["switch"] == expect_flag, (run, "switch"))
    cases = read_json(OLD / ("long.json" if r == "longA" else "cases.json"))
    if meta["fixture"] == "short64.json":
        cases = cases[:9]
    if "quick" in meta["mode"]:
        cases = [(name, ids, min(limit, 32)) for name, ids, limit in cases if name in original["baseA"]]
    require(list(recorded) == [name for name, _, _ in cases], (run, "fixtures"))
    prev = []
    for case, ids, cap in cases:
        key = (run, case)
        m = by_case[key]
        deployed = ref[r, case]
        current = recorded[case]
        tokens = current["tokens"]
        info = current["engine_done"].split()
        if ids is None:
            ids = prev + tail
        prev = ids + tokens
        require(
            current["text"] == original[r][case]["text"] and tokens == original[r][case]["tokens"],
            (key, "deployed response"),
        )
        require(len(tokens) == int(m["generated"]) == int(info[1]) <= cap, (key, "length"))
        require(digest(str(tokens).encode()) == m["output_sha256"], (key, "output SHA256"))
        require(m["first_scores_sha256"] == deployed["first_scores_sha256"], (key, "scores SHA256"))
        require(
            len(ids) == int(info[2]) == int(m["prompt"]) == int(m["new"]) + int(m["reused"]), (key, "prompt")
        )
        require(
            m["reused"] == deployed["reused_tokens"] and "experts_streamed=0" in info,
            (key, "reuse and residency"),
        )
        require(
            float(info[3]) == float(m["pp_ms"]) and float(info[4]) == float(m["decode_ms"]), (key, "timings")
        )
        require(
            float(m["pp_tps"]) == round(1000 * int(m["new"]) / float(m["pp_ms"]), 3), (key, "prefill rate")
        )
        require(0 < float(m["first_s"]) < float(m["wall_s"]), (key, "wall time"))
        if case.startswith(("cold", "schema_", "edge")):
            require(int(m["reused"]) == 0, (key, "cold reuse"))
    logged = [v for v in checks if v["run"] == run]
    require(bool(logged) == (meta["switch"] != "unset"), (run, "check coverage"))
    for i, v in enumerate(logged):
        require(v["mode"] == meta["switch"] and v["stride"] in ("8256", "8192"), (run, "mode or stride"))
        require(
            int(v["call"]) == i + 1 and int(v["compared"]) == 4 * int(v["rows"]) and int(v["different"]) == 0,
            (run, i),
        )
    if meta["switch"] == "2":
        expected_rows = []
        for name, ids, _ in cases:
            if name.startswith(("cold", "edge", "schema_")):
                # The engine holds back the last seven tokens for the decode path.
                batched = len(ids) - 7
                for off in range(0, batched, 4096):
                    expected_rows += [min(4096, batched - off)] * 80
        require([int(v["rows"]) for v in logged] == expected_rows, (run, "diagnostic shape coverage"))

for size in (4096, 16384, 65536):
    arms = []
    for tag in ("A", "B"):
        prefix = ("long" if size == 65536 else "") + tag
        arms.append(
            [
                m
                for m in rows
                if m["run"].startswith(prefix) and m["case"].startswith("cold") and int(m["prompt"]) == size
            ]
        )
    left, right = arms
    pairs = lambda data: sorted((v["run"][-1], v["case"]) for v in data)
    require(pairs(left) == pairs(right) and len(left) == (6 if size == 4096 else 2), "paired prompts")
    avg = lambda data, label: mean(float(v[label]) for v in data)
    a, b = [1000 * size / avg(items, "pp_ms") for items in arms]
    delta = avg(left, "wall_s") - avg(right, "wall_s")
    print(
        f"{size:6d}   {a:7.1f} -> {b:7.1f} tok/s    {100 * (b / a - 1):+.2f}%    {delta:.3f}s saved through last token"
    )

exact = [m for m in rows if runs[m["run"]]["switch"] == "1"]
diag = [m for m in checks if m["mode"] == "2"]
print(f"{len(rows)} responses match the deployed controls, including first-score digests")
print(f"{len(exact)} fast-path requests, {sum(int(m['generated']) for m in exact)} generated token IDs")
print(
    f"{len(diag)} diagnostic projections, {sum(int(v['compared']) for v in diag)} FP32 values, zero mismatches"
)

guard = read_json(HERE / "guard.json")
require(guard["engine_sha256"] != runs["B1"]["engine_sha256"], "mutation needs a separate binary")
require(len(guard["log"]) == 1 and "DISABLED, using the library" in guard["log"][0], "guard did not refuse")
differing, total = guard["log"][0].split("differing_values=")[1].split()[0].split("/")
require(0 < int(differing) <= int(total) == 4089 * 4, "mutation did not differ")
require(list(guard["cases"]) == list(original["baseA"]), "missing negative control cases")
for case, values in guard["cases"].items():
    require(
        values["tokens"] == original["baseA"][case]["tokens"]
        and values["scores_sha256"] == ref["baseA", case]["first_scores_sha256"],
        ("fallback", case),
    )
print(f"Negative control rejected {differing}/{total} changed values and recovered all five responses")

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

# Rebuild the public, synthetic request bodies. No network or provider key needed.
live = read_json(HERE / "live.json")
require(live["binary_sha256"] == runs["B1"]["engine_sha256"], "unexpected deployed binary")
require(live["engine_flags"]["STRATA_HALO_Q4_INJECT_EXACT"] == "1", "exact mode")
require(live["engine_flags"]["STRATA_PF_FUSE_INJECT"] is None, "unsafe fusion enabled")
require(live["service_enabled"] and live["linger"], "boot configuration")
require(len(live["guard_checks"]) == 3, "missing guard check")
require(sum(c["values"] for c in live["guard_checks"]) == 27984, "live guard count")
for check in live["guard_checks"]:
    require(check["mode"] == 1 and check["different"] == 0, "deployment mismatch")
    require(check["values"] == 4 * check["rows"], "unexpected projection shape")
content = (
    "Validation reference 73192. This is a synthetic manifest.\n"
    + "".join(
        "Shipment %04d | depot %02d | units %03d | status normal.\n" % (i, (i * 17) % 47, (i * 13) % 597)
        for i in range(830)
    )
    + "Return only the five digit validation reference given at the beginning, no explanation."
)
messages = [dict(role="user", content=content)]
before, after = live["before"], live["after"]
require(len(before) == len(after) == 2, "expected two requests per deployment")
for old, new in zip(before, after):
    body = dict(
        model=live["model"], messages=messages, temperature=0, reasoning_effort="off",
        chat_template_kwargs={"enable_thinking": False}, max_tokens=64, stream=False,
    )
    require(digest(json.dumps(body).encode()) == old["body_sha256"] == new["body_sha256"], "body changed")
    require(old["usage"] == new["usage"], "different token counts")
    for record in (old, new):
        require(record["answer"] == "73192" and record["reason"] == "stop", "reference")
        t = record["timings"]
        require(t["cache_n"] + t["prompt_n"] == record["usage"]["prompt_tokens"], "cache accounting")
        require(t["cache_n"] == record["usage"]["prompt_tokens_details"]["cached_tokens"], "cache count")
    messages += [
        dict(role="assistant", content="73192"),
        dict(role="user", content="Repeat just the reference number, nothing else."),
    ]
tool = live["additional_tests"]["streamed_tool"]
require(tool["mock_result"] and tool["reference"] == "73192" and tool["final"] == "38", "streamed tool")
gain = after[0]["timings"]["prompt_per_second"] / before[0]["timings"]["prompt_per_second"] - 1
hit = after[1]["timings"]["cache_n"] / after[1]["usage"]["prompt_tokens"]
print(f"Live service request hashes matched, prefill {gain:+.1%}, follow-up reuse {hit:.2%}")

# Release check from Tiercel itself. Keep this separate from the Mac mini comparison.
r2 = read_json(HERE / "r2-live.json")
require(r2["engine_sha256"] == live["binary_sha256"], "R2 executable")
require(len(r2["turns"]) == 4 and len(r2["follow_ups"]) == 3, "R2 conversation")
messages = [dict(role="user", content=content)]
for i, turn in enumerate(r2["turns"]):
    body = dict(
        model=live["model"], messages=messages, temperature=0, reasoning_effort="off",
        chat_template_kwargs={"enable_thinking": False}, max_tokens=64, stream=False,
    )
    require(digest(json.dumps(body).encode()) == turn["body_sha256"], ("R2 request", i + 1))
    if i < 2:
        require(turn["body_sha256"] == after[i]["body_sha256"], "R2 input drift")
    require(turn["answer"] == "73192" and turn["reason"] == "stop", "R2 reference")
    require(turn["cached"] + turn["fresh"] == turn["prompt_tokens"], "R2 cache accounting")
    if i < 3:
        messages += [
            dict(role="assistant", content=turn["answer"]),
            dict(role="user", content=r2["follow_ups"][i]),
        ]
require(r2["turns"][0]["cached"] == 0, "R2 cold prompt")
require([t["fresh"] for t in r2["turns"]] == [19144, 21, 22, 24], "R2 read counts")
require([c["rows"] for c in r2["checks"]] == [4096, 2746], "R2 guard shape")
require(all(c["mode"] == 1 and c["differing"] == 0 and c["compared"] == c["rows"] * 4
            for c in r2["checks"]), "R2 guard output")
seconds = sum(t["seconds"] for t in r2["turns"])
print(f"R2 service check passed, 1 cold and 3 warm responses in {seconds:.4f} s")

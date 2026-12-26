"""Check the December release records offline, optionally against the fork checkout."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean
import struct
import subprocess

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"


def need(ok, what):
    if not ok:
        raise ValueError(what)


def read(name):
    return json.loads((RAW / (name + ".json")).read_text())


def packages(source):
    index = json.loads((HERE / "releases.json").read_text())
    for name in ("r2.1", "r2.2", "r5.1", "r5.2", "r5.3"):
        record, meta = read(name), index[name]
        assets = {a["name"]: a for a in meta["assets"]}
        digest = hashlib.sha256((RAW / (name + ".json")).read_bytes()).hexdigest()
        need("sha256:" + digest == assets["maintenance-checks.json"]["digest"], name)
        need(record["release_tag"] == meta["tag"] and record["control_source"] == meta["commit"], name)
        items = record.get("archives") or {record["archive"]["name"]: record["archive"]}
        for filename, arc in items.items():
            need(assets[filename]["digest"] == "sha256:" + arc["sha256"], filename)
            need(assets[filename]["size"] == arc["bytes"], "archive size")
    q = read("r2.2")["archives"]
    for release, part in (("r2.1", "qwen4"), ("r5.1", "glimmer")):
        old = read(release)["regression_baseline"]
        tests = read(release)["package_tests"]
        need(old["queue_order"] == list("234516"), part)
        need(tests["server"]["queue_order"] == list("123456"), part)
    need(read("r2.1")["package_tests"]["qwen4"]["completed"] == 192, "XML")
    need(read("r5.1")["package_tests"]["glimmer"]["text_cases"] == 28, "strings")
    q4 = read("r2.1")["workers"]["binary_sha256"]
    native = read("r5.1")["workers"]["native_binary_sha256"]
    need({x["worker_sha256"] for x in q.values()} == {q4, read("flash")["binary_sha256"]}, "workers")
    glimmer, = read("r5.3")["archives"].values()
    need(glimmer["worker_sha256"] == native == read("r5.2")["worker"]["sha256"], "native")
    if source:
        commit = index["r2.2"]["commit"]
        for file in RAW.glob("*.json"):
            if file.stem in index:
                continue
            path = "docs/bench-results/2026-12-26-strix-api/raw/" + file.name
            data = subprocess.check_output(["git", "-C", source, "show", commit + ":" + path])
            need(data == file.read_bytes(), path)
    print("Release digests, archive records and worker identities agree.")
    return q4


def interface():
    a, b = read("before"), read("after")
    need(a["plain_tools"] == b["plain_tools"] == dict(ordered=480, total=480, deltas=804, immediate=804),
         "plain mode")
    for d, good, immediate in [(a, 224, 0), (b, 480, 804)]:
        need(d["json_tools"] == dict(ordered=good, total=480, deltas=804, immediate=immediate), "order")
    for path in ("responses", "chat/completions"):
        need(a["schemas"][path]["status"] == [200] * 5 + [502], "baseline")
        need(b["schemas"][path]["status"] == [200] + [502] * 5, "strict")
        need(read("unavailable")["schemas"][path]["status"] == [400] * 6, "dependency")
    print("JSON order 224/480 -> 480/480. Both strict endpoints rejected all four bad objects.")


def clients():
    for name in ("r2.1", "r5.1"):
        clients = read(name)["client_tests"]["tests"]
        need(set(clients) == {"OpenCode 2.6.7", "OpenClaw 2026.12.12-beta.1"}, name)
        for client, trial in clients.items():
            need(trial["file_read_seen_on_return"] and trial["utf8_reply_received"], client)
            dropped = trial["midstream_disconnect"]
            need(all(dropped[k] for k in ("observed_cancel", "released", "no_waiters")), client)
    for name in ("r2.2", "r5.3"):
        doc = read(name)
        client = doc["client_roundtrip"]
        need(client["version"] == "2.54.0", "client version")
        need(client["strict"]["chat/stream/bad_field"] == "APIError", name)
        need(client["strict"]["responses/stream/bad_field"] == "response.failed", name)
        for name2 in ("normal", "stream"):
            need(client["tool_sequence"][name2] == ["before", "one", "mezi 🌊", "two", "after"], name2)
        rules = doc["extra_http_matrix"]["installed"]["rules"]
        for endpoint in ("responses", "chat/completions"):
            for flag in ("True", "False", "None", "json_object"):
                expect = [200, 200 if flag == "json_object" else 502, 502]
                need(rules[f"{endpoint} / {flag}"] == expect, (endpoint, flag))
    print("Both CLI cancellation probes, SDK stream failures, tool order and schema controls agree.")


def flash():
    receipt = read("r2.2")
    section = receipt["flash_embedded_gpu_code"]["matching_sections"][".text"]
    need((section["count"], section["bytes"]) == (63, 45715236), "device instructions")
    proof = receipt["flash_image_key_reference"]
    need(proof["cases"] == (3 ** 6) ** 2 * 14 and proof["boundary_cuts"] == 3 ** 6 * 14
         and not proof["failed"], "image-key comparisons")
    for k, expected in (("tokens_only_log_0", 1), ("tokens_only_log_1", 3),
                        ("with_images_log_0", 0), ("with_images_log_1", 0)):
        need(sum("FAIL" in line for line in read("flash-ring")[k]) == expected, k)
    need([r["cached_tokens"] for r in read("flash")["requests"] if r["label"].startswith(("red", "blue"))]
         == [0, 42, 42, 42, 42], "image prefix")
    record = read("flash-text")
    for key, ids in record["outputs"].items():
        need(hashlib.sha256(struct.pack("<32I", *ids)).hexdigest() == key, "32-token output")
    pairs = record["experiments"]
    need(len(pairs) == 8, "pair count")
    for i, exp in enumerate(pairs):
        first = {}
        for j, (prev, new) in enumerate(zip(exp["previous"]["runs"], exp["candidate"]["runs"], strict=True)):
            x, y = [record["outputs"][item["output_sha256"]] for item in (prev, new)]
            if x != y:
                first[j + 1] = next(k for k in range(32) if x[k] != y[k])
        need(j == 6 and first == ({4: 29, 5: 4, 6: 9, 7: 4} if i == 1 else {}), "first differences")
        print(exp["prompts"], exp["policy"], exp["order"][0], "first:", 7 - len(first), "/ 7")


def router(q4):
    record = read("router")
    all_rows = [r for t in record["tests"] for r in t["runs"]]
    need(len(all_rows) == 144 and all(r["reused"] == 0 and r["finish"] == "length" for r in all_rows),
         "cold prompts and output length")
    need(sum(r["generated"] == 48 for r in all_rows) == 22
         and sum(r["generated"] == 128 for r in all_rows) == 122, "output counts")
    calls = sum(r["calls"] for r in record["audit"].values())
    rows = sum(int(k) * rec["calls"] for k, rec in record["audit"].items())
    need((rows * 256, rows, rows * 8) == (11991040, 46840, 374720), "router output counts")
    need(calls == 15640 and record["tests"][0]["binary_sha256"] == q4, "router")
    for a in record["audit"].values():
        need(all(a[k] == 0 for k in ["logit_bit_changes", "id_changes", "weight_bit_changes", "aux_bit_changes",
                                    "membership_errors", "boundary_changes"]), "routing arithmetic")
    need(record["audit"]["5"]["positional_changes"] == 11268, "within-group order")
    trace = read("router-trace").values()
    need(sum(t["calls"] for t in trace) == 3800, "traced calls")
    print("GPU ms:", [round(sum(t[k] for t in trace) / 1e6, 3) for k in ("baseline_ns", "fused_ns")])
    quiet = [t for t in record["tests"] if t["name"].startswith(("steady-", "repeat-"))
             and not t["period"]["glimmer_progress_lines"]]
    need([t["kind"] for t in quiet] == "off on on off on off off on".split(), "quiet order")
    need(len({t["binary_sha256"] for t in quiet}) == 1, "same lab executable")
    for r in zip(*(t["runs"][1:] for t in quiet), strict=True):
        need(len({x["output_sha256"] for x in r}) == 1, "quiet output")
    totals = []
    for mode in ("off", "on"):
        groups = [t["runs"][1:] for t in quiet if t["kind"] == mode]
        need(all(sum(r["generated"] for r in g) == 768 and sum(r["accepted"] for r in g) == 453
                 for g in groups), "matched workload")
        wall = [sum(r["wall_s"] for r in group) for group in groups]
        decode = [sum(r["decode_ms"] for r in group) / 1000 for group in groups]
        totals.append(mean(wall))
        print(f"{mode}: mean decode {mean(decode):.5f}s, wall {mean(wall):.5f}s "
              f"({min(wall):.4f} to {max(wall):.4f})")
    need(round(1000 * (totals[0] - totals[1]), 2) == 47.65, "saving in milliseconds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", help="local Skeptikal Strata clone with the release commit")
    qwen = packages(parser.parse_args().source)
    interface()
    clients()
    flash()
    router(qwen)

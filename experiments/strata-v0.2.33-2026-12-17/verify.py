#!/usr/bin/env python3
"""Check the frozen requests, engine counters, generated IDs and HTTP receipts without loading weights."""

import argparse
import csv
import hashlib
import json
import re
import runpy
import subprocess
import tarfile
import tempfile
from pathlib import Path
from statistics import mean

from http_replay import conversation
from replay import EXPECTED, HERE, PROFILES, RUNS, SETUP, cases, require


def read(name):
    return json.loads((HERE / name).read_text())


def check_runs():
    with (HERE / "requests.csv").open(newline="") as stream:
        requests = list(csv.DictReader(stream))
    require(len(requests) == 108, "unexpected size")
    for field, want in (("input", 1005016), ("cached", 430160), ("generated", 15628)):
        require(sum(int(row[field]) for row in requests) == want, field + " total")
    require(len({(r["run"], r["case"]) for r in requests}) == len(requests), "duplicate case")
    require(
        {PROFILES[k]["binary_sha256"] for k in ("mtp3", "mtp4", "df5")}
        == {read("deployment.json")["models"]["q4"]["binary_sha256"]},
        "Qwen4 candidates",
    )
    require(
        PROFILES["r2"]["binary_sha256"]
        == read("../qwen4-exact-injection-2026-12-16/r2-live.json")["engine_sha256"],
        "R2",
    )
    require(set(RUNS) == set(EXPECTED) == {row["run"] for row in requests}, "run list")
    require(len(RUNS) == 16, "run count")
    for label, meta in RUNS.items():
        profile = meta["profile"]
        cfg = PROFILES[profile]
        ctrl = meta["engine_info"]
        require(
            ctrl["mtp_max"] == {"r2": 3, "mtp3": 3, "mtp4": 4, "df5": 5}[profile],
            "actual drafter depth",
        )
        require(
            ctrl["context"] == 262144 and ctrl["kv"] == "int8" and ctrl["prefill_cap"] == 4096,
            "engine profile",
        )
        require(
            ctrl["mtp_max"] == int(cfg["arguments"][cfg["arguments"].index("--spec") + 1]), "spec"
        )
        require(ctrl["expert_slots"] == ctrl["experts"] == 10240, "expert residency")
        require(meta["guards"], "no guard checks")
        for size, stride, mode, delta, checked in meta["guards"]:
            require(mode == 1 and delta == 0 and checked == 4 * size and stride > 0, "HC mismatch")
        sample = [r for r in requests if r["run"] == label]
        suite = cases(meta["suite"])
        require(len(sample) == len(suite), label)
        prev = []
        for row, (case, ids, cap) in zip(sample, suite):
            require(case == row["case"], case)
            if ids is None:
                ids = prev + SETUP["follow_up_tail"]
            result = EXPECTED[label][case]
            tokens = result["tokens"]
            require(
                0 <= int(row["drafts_accepted"]) <= int(row["drafts_offered"]), "draft counters"
            )
            require(row["digest"] == hashlib.sha256(str(tokens).encode()).hexdigest()[:10], case)
            require(len(ids) == int(row["input"]), case)
            require(0 < len(tokens) == int(row["generated"]) <= cap, case)
            require(int(row["experts_streamed"]) == 0, case)
            require(0 < float(row["first_s"]) <= float(row["wall_s"]), case)
            require(0 <= int(row["cached"]) < len(ids), case)
            if case.startswith("warm"):
                require(int(row["cached"]) == len(ids) - 26, case)
            else:
                require(row["cached"] == "0", case)
            if case in ("smoke", "branch", "warm3", "warm0"):
                want = {"smoke": "1141", "branch": "531", "warm3": "82050", "warm0": "82047"}[case]
                require(result["text"].removesuffix("<|im_end|>").strip() == want, case)
            if meta["suite"] == "large" and case == "cold3":
                require(
                    json.loads(result["text"].removesuffix("<|im_end|>"))
                    == ["RED-7281", "BLUE-4137", "GREEN-6954"],
                    "64K retrieval",
                )
            prev = ids + tokens
    for block in ("a", "b", "bigA", "bigB", "sql"):
        require(EXPECTED[block + "-r2"] == EXPECTED[block + "-mtp3"], block + " changed")
    matched = [r for r in requests if r["run"].endswith("-mtp3")]
    print(
        "R2 vs MTP 3 matches",
        len(matched),
        "requests,",
        sum(int(r["generated"]) for r in matched),
        "generated IDs",
    )
    for p in ("r2", "mtp3", "mtp4", "df5"):
        a, b = EXPECTED["a-" + p], EXPECTED["b-" + p]
        require(a == b, "repeat changed " + p)
        diff = [k for k in a if a[k] != EXPECTED["a-r2"][k]]
        require(len(diff) == {"r2": 0, "mtp3": 0, "mtp4": 2, "df5": 4}[p], "changed answers")
        rows = [r for r in requests if r["run"] in ("a-" + p, "b-" + p)]
        cold = [r for r in rows if r["case"].startswith("cold")]
        wall = sum(float(r["wall_s"]) for r in rows) / 2
        pp = 1000 * sum(int(r["input"]) for r in cold) / sum(float(r["prefill_ms"]) for r in cold)
        speed = (
            1000 * sum(int(r["generated"]) for r in cold) / sum(float(r["decode_ms"]) for r in cold)
        )
        accepted = sum(int(r["drafts_accepted"]) for r in cold)
        offered = sum(int(r["drafts_offered"]) for r in cold)
        print(f"Drafts {accepted}/{offered} ({100 * accepted / offered:.1f}%)")
        starts = sum(
            bool(re.search(r"\bCREATE\s+TABLE\b", item["text"], re.IGNORECASE))
            for key, item in EXPECTED["sql-" + p].items()
            if key.startswith("schema_")
        )
        require(starts == (4 if p in ("r2", "mtp3") else 5), "SQL starts")
        print(
            f"{p:<5} {wall:.3f}s  cold {pp:.1f} tok/s  decode {speed:.1f} tok/s  SQL starts {starts}/5  changed {diff}"
        )
        if p in ("mtp3", "r2"):
            large = [
                r
                for r in requests
                if r["run"].startswith("big")
                and r["run"].endswith("-" + p)
                and r["case"] == "cold3"
            ]
            rate = 65536000 / mean(float(r["prefill_ms"]) for r in large)
            print(
                f"64K cold {rate:.1f} tok/s  {mean(float(r['wall_s']) for r in large):.4f}s through final token"
            )
    print("HC checks", sum(g[-1] for v in RUNS.values() for g in v["guards"]), "values")
    print(
        "Max GTT MiB",
        max(m["max_gtt_mib"] for m in RUNS.values()),
        "swap pages out",
        sum(m["swap_pages_out"] for m in RUNS.values()),
    )


def check_http():
    data = read("http.json")
    require(
        set(data)
        == {"q4-on", "q4-off", "q4b-off", "q4b-on", "q4-live", "flash-live", "flash-mixed"},
        "HTTP receipts",
    )
    for key, test in data.items():
        require(test["no_key_models_status"] == 401 and test["authed_model"], "auth " + key)
        if key.endswith("live"):
            continue
        body = conversation("flash" if key == "flash-mixed" else "q4")
        expected = hashlib.sha256(json.dumps(body).encode()).hexdigest()
        require(test["turns"][0]["body_sha256"] == expected, "different request " + key)
    hashes = set()
    avgs = {}
    exchanges = {}
    for mode in ("off", "on"):
        total = []
        pairs = []
        fresh = []
        for start in ("q4-", "q4b-"):
            receipt = data[start + mode]
            require(receipt["no_key_models_status"] == 401 and receipt["authed_model"], "auth")
            require(receipt["engine"] == PROFILES["mtp3"]["binary_sha256"], "HTTP executable")
            first, second = receipt["turns"]
            hashes.add(first["body_sha256"])
            require(
                first["finish"] == "tool_calls" and first["call_name"] == "lookup_manifest", "tool"
            )
            require(
                json.loads(first["arguments"])
                == {"reference": "73192", "urgent": True, "units": 32},
                "args",
            )
            require(
                first["prompt_tokens"] == first["fresh"] == 5766 and first["cached"] == 0, "first"
            )
            require(second["prompt_tokens"] == second["fresh"] + second["cached"] == 5863, "second")
            require(second["cached"] == (5821 if mode == "on" else 182), "cache")
            require(second["answer"] == "38" and second["finish"] == "stop", "result")
            total.append(second["seconds"])
            fresh.append(second["fresh"])
            pairs.append(first["seconds"] + second["seconds"])
        avgs[mode] = mean(total)
        exchanges[mode] = mean(pairs)
        print(f"argument preservation {mode}  fresh {fresh}  {total}  mean {avgs[mode]:.5f}s")
    require(len(hashes) == 1, "different cold request")
    print(f"Tool follow-up speed ratio {avgs['off'] / avgs['on']:.2f}x")
    saved = 1 - exchanges["on"] / exchanges["off"]
    print(
        f"Both HTTP requests, excluding tool execution: {exchanges['off']:.5f}s to "
        f"{exchanges['on']:.5f}s, {saved:.1%} less time"
    )
    if "q4-live" in data:
        live = data["q4-live"]
        original = read("../qwen4-exact-injection-2026-12-16/r2-live.json")
        require(len(live["turns"]) == 6 and len(original["turns"]) == 4, "four manifest turns")
        require([r["fresh"] for r in live["turns"][:4]] == [19144, 21, 22, 24], "fresh tokens")
        for new, old in zip(live["turns"][:4], original["turns"]):
            require(new["body_sha256"] == old["body_sha256"], "manifest request changed")
            require(new["answer"] == "73192", "manifest answer")
            require(new["prompt_tokens"] == new["cached"] + new["fresh"], "manifest counts")
            print(
                new["kind"],
                new["seconds"],
                "seconds,",
                new["cached"],
                "cached,",
                new["fresh"],
                "fresh",
            )
    for name in ("q4-live", "flash-live", "flash-mixed"):
        first, last = data[name]["turns"][-2:]
        require(
            first["finish"] == "tool_calls"
            and first["call_name"] == "lookup_manifest"
            and last["finish"] == "stop"
            and last["answer"] == "38",
            name,
        )
    require(data["flash-live"]["turns"][0]["answer"] == "1141", "Flash arithmetic")
    f, g = data["flash-mixed"]["turns"]
    require(f["cached"] == 0 and f["fresh"] == 5860, "Flash cold")
    require(g["cached"] == 5915 and g["fresh"] == 47 and g["prompt_tokens"] == 5962, "Flash reuse")
    for mode in ("old", "off", "on"):
        lines = (HERE / f"tool-render-{mode}.txt").read_text().splitlines()
        require(len(lines) == 8, "template count")
        cases = set()
        for line in lines:
            family, case, state, _, n, m, _, index = line.split()
            cases.add((family, case))
            exact = mode == "on" or case == "normal"
            require(state == ("exact" if exact else "drift"), "template " + line)
            require((index == "None") == exact and (not exact or n == m), "offset")
        require(
            cases
            == {
                (f, c) for f in ["Qwen4", "Flash-Next"] for c in ["bool", "obj", "mixed", "normal"]
            },
            "template cases",
        )
    print("Both templates, exact round trips: 2/8 before, 2/8 off, 8/8 on")


def check_injection(engine, probe):
    # Reuse the bundle reader only. R2's package and module hashes belong to R2.
    reader = HERE.parent / "qwen4-exact-injection-2026-12-16" / "verify-r2.py"
    modules = runpy.run_path(str(reader))["modules"]
    candidates = [obj for obj in modules(engine) if b"halo_inject_gsu3" in obj]
    require(len(candidates) == 1, "expected one gfx1151 injection module")
    digest = hashlib.sha256(candidates[0]).hexdigest()
    require(
        digest == "fa01b4ec2980043b4dee98369fbfa062a0297eae7d596d86e8e82a6b72eb177d",
        "Qwen4 v0.2.33 injection module",
    )
    print("Qwen4 gfx1151 injection module", digest)
    if probe is None:
        return
    with tempfile.TemporaryDirectory() as temp:
        module = Path(temp) / "injection.hsaco"
        module.write_bytes(candidates[0])
        output = subprocess.check_output(
            [probe.resolve(strict=True), module], text=True, timeout=120
        )
    print(output, end="")
    require(
        "PASS 114 trials, 403584 FP32 outputs bitwise equal, 1368 CPU samples" in output.splitlines(),
        "GPU probe did not report the expected parity result",
    )


def check_archives(folder, probe=None):
    deployment = read("deployment.json")
    checks = read("checks.json")
    commits = checks["commits"]
    release = read("public-release.json")
    require(
        release["tag_name"] == deployment["tag"]
        and release["target_commitish"] == commits["package"]
        and not release["draft"]
        and not release["prerelease"],
        "public release",
    )
    digests = {a["name"]: a["digest"] for a in release["assets"]}
    expected = {"SHA256SUMS"} | {m["archive"] for m in deployment["models"].values()}
    require(len(release["assets"]) == len(expected) and set(digests) == expected, "public files")
    if folder is not None and (folder / "SHA256SUMS").is_file():
        manifest = hashlib.sha256((folder / "SHA256SUMS").read_bytes()).hexdigest()
        require(digests["SHA256SUMS"] == "sha256:" + manifest, "public SHA256SUMS")
    require(commits["upstream"] == deployment["upstream"], "upstream pin")
    require(all(v["failed"] == 0 for v in checks["tools_check"].values()), "failed recorded check")
    require(
        sum(checks["tools_check"][k]["passed"] for k in ("py-serve", "py-tests", "py-tools"))
        == 12304,
        "Python totals",
    )
    for kind in ("q4", "flash"):
        require(deployment["models"][kind]["engine_source"] == commits["engine"], "engine source")
        require(
            deployment["models"][kind]["control_source"] == commits["control"], "control source"
        )
    events = read("http.json")
    for key, model in deployment["models"].items():
        require(digests[model["archive"]] == "sha256:" + model["archive_sha256"], "public SHA")
        require(model["automatic_start"] == (key == "q4"), "boot default")
        require(
            all(
                model[k]
                for k in (
                    "api_key_configured",
                    "tool_arguments_as_written",
                    "think_eos_ban",
                    "reasoning_close_retry",
                )
            ),
            "profile settings",
        )
        for event in events.values():
            if event["model"] == model["model"]:
                require(event["engine"] == model["binary_sha256"], "served hash")
        require(events[key + "-live"]["model"] == model["model"], "served model")
        require(
            (model["passes"], model["draft"], model["spec"])
            == ((1, "mtp", 3) if key == "q4" else (2, "dflash2", 8)),
            "draft selection",
        )
        if folder is None:
            continue
        archive = folder / model["archive"]
        require(
            hashlib.sha256(archive.read_bytes()).hexdigest() == model["archive_sha256"],
            "archive " + key,
        )
        with tarfile.open(archive, mode="r:gz") as tar:
            prefix = archive.name.removesuffix(".tar.gz") + "/"

            def get(filename, prefix=prefix, tar=tar):
                return tar.extractfile(prefix + filename).read()

            build = json.loads(get("BUILD.json"))
            for k in ("geometry", "build", "control_source", "engine_source", "binary_sha256"):
                require(build[k] == model[k], "manifest " + k)
            engine = get("bin/strata")
            require(hashlib.sha256(engine).hexdigest() == model["binary_sha256"], "engine " + key)
            cfg = build["launch"]
            require(
                cfg["think_eos_ban"]
                and cfg["reasoning_close_retry"]
                and cfg["env"]["STRATA_TOOL_ARGS_AS_WRITTEN"] == "1",
                "shipped options",
            )
            if key == "q4":
                require(cfg["env"]["STRATA_HALO_Q4_INJECT_EXACT"] == "1", "HC default")
                check_injection(engine, probe)
            else:
                require("STRATA_GDN_CHUNKED" not in cfg["env"], "Flash GDN override")
            print("Archive, manifest and serving binary match", key)
    with (HERE / "switch.csv").open(newline="") as stream:
        samples = list(csv.DictReader(stream))
    require(
        deployment["ace_ready_before_flash"] and all(r["ace"] == "active" for r in samples), "ACE"
    )
    require(
        any(r["flash"] == "active" for r in samples)
        and samples[-1]["qwen"] == "active"
        and samples[-1]["flash"] == "inactive",
        "switch",
    )
    delta = int(samples[-1]["pswpout"]) - int(samples[0]["pswpout"])
    print(
        "Switch: max swap MiB",
        max(int(r["swap_mib"]) for r in samples),
        "pages out",
        delta,
        "final swap MiB",
        samples[-1]["swap_mib"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, help="Directory with both tarballs, optional")
    parser.add_argument("--gpu-check", type=Path, help="Host probe built from r2-gpu.cpp (gfx1151)")
    args = parser.parse_args()
    if args.gpu_check and not args.archives:
        parser.error("--gpu-check requires --archives")
    check_runs()
    check_http()
    check_archives(args.archives, args.gpu_check)

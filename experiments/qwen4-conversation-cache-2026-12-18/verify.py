#!/usr/bin/env python3
"""Verify the synthetic Qwen4 conversation tests offline, optionally including the release assets."""
import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
from statistics import mean, median
import sys

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "strata-v0.2.33-2026-12-17"


def read(name, root=HERE):
    return json.loads((root / name).read_text(encoding="utf-8"))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(ok, label):
    if not ok:
        raise ValueError(f"Check failed: {label}")


def rate(rows):
    return 1000 * sum(r["count"] for r in rows) / sum(r["generation_ms"] for r in rows)


def paired(left, right, fields):
    require(len(left) == len(right) > 0, "unequal group sizes")
    for i, (a, b) in enumerate(zip(left, right)):
        for field in fields:
            require(a[field] == b[field], f"pair {i} {field}")


raw = read("qwen4-results.json")
build = read("LOCAL-BUILD.json")
counters = read("service-counters.json")
now, old = build["engine_sha256"], build["released_engine_sha256"]


def native(name):
    return raw["native"][name]["requests"]


def api(name):
    return raw["http"][name]["requests"]


def check_inputs():
    require(raw["native_source"] == build["engine_source"], "engine source")
    require(old == read("deployment.json", PREVIOUS)["models"]["q4"]["binary_sha256"], "control hash")
    require(sum(len(native(n)) for n in raw["native"]) == 266, "native rows")
    require(sum(len(api(n)) for n in raw["http"]) == 50, "HTTP rows")
    for n, arm in raw["native"].items():
        if n.startswith(("hand2-", "short3-", "equal1-", "depth1-")):
            require(arm["executable_sha256"] == (old if n == "depth1-before" else now), n)
        require(arm["parameters"]["--spec"] == "3", f"{n} draft depth")
        for r in native(n):
            require(r["positions"] == r["read"] + r["reused"], f"{n} positions")
            require(r["count"] > 0 and 0 <= r["accept"] <= r["proposed"], f"{n} counts")
            require(r["generation_ms"] > 0 and r["elapsed_s"] >= r["first_token_s"] > 0, f"{n} timing")
    for n in raw["http"]:
        for r in api(n):
            require(r["prompt_tokens"] == r["cached"] + r["fresh"], f"{n} accounting")
            require(0 < r.get("first_s", r["seconds"]) <= r["seconds"], f"{n} HTTP timing")
            if "spec" in r:
                code = r["spec"].split("-")[0]
                require(sha(code.encode()) == r["answer_sha256"], f"{n} expected reference")
            if "build" in r:
                require(r["build"] == old, f"{n} baseline")
    for name in ("control-http", "candidate-http", "postboot-smoke"):
        arm = raw["http"][name]
        require(arm["engine"] == (old if name == "control-http" else now), f"{name} binary")
        require(arm["no_key_models_status"] == 401 and arm["authed_model"], f"{name} auth")
    left, right = api("control-http"), api("candidate-http")
    paired(left, right, ("kind", "body_sha256", "response_sha256", "prompt_tokens", "finish", "output_tokens"))
    for rows in (left, right):
        require(len(rows) == 8 and rows[-1]["fresh"] == 42 and rows[-1]["cached"] == 5821, "tool follow-up")
    checks = read("checks.json")
    totals = [sum(step[k] for step in checks["repository"].values()) for k in ("passed", "failed", "skipped")]
    require(totals == [15314, 0, 296], "engine test counts")
    require(len(set(checks["selected_hip_route_0"])) == 11, "GPU test count")
    require(set(checks["selected_hip_route_0"]) == set(checks["selected_hip_route_1"]), "same GPU tests")
    require(len(set(checks["selected_cpu_cache"])) == 4, "CPU tests")
    print("266 native and 50 HTTP records including controls and warm-ups. Tool turn read 42 of 5,863.")


def check_returns():
    ram = counters["ram"]
    require(ram["stock2048"]["refused_snapshot_mib"] == 2659, "oversize snapshot")
    image = ram["stock8192"]
    require(2048 * 2**20 < image["snapshot_bytes"] < 8192 * 2**20, "RAM budget")
    require(image["parked_positions"] == 180034 and image["save_ms"] == 300.3, "saved state")
    for key, values in ram.items():
        require(values["swapout_pages"] == 0 and len(api(key)) == values["calls"], key)
    x, y = api("stock2048"), api("stock8192")[:6]
    require(len(x) == 6 and [r["fresh"] for r in x[2::2]] == [180042, 180069], "control misses")
    for rows in [y, api("final-before") + api("final-after"), api("final-before") + api("final-recheck")]:
        paired(x, rows, ("spec", "payload_sha256", "answer_sha256", "prompt_tokens"))
        require([r["fresh"] for r in rows[2:]] == [21, 21, 22, 22], "four return tails")
    for label, rows in (("2 GiB", x), ("8 GiB", y)):
        first = mean(t["first_s"] for t in rows[2::2])
        elapsed = sum(t["seconds"] for t in rows)
        print(f"{label} 180K returns {first:.4f} s to first content. Six requests {elapsed:.3f} s.")
    require(abs(mean(t["first_s"] for t in x[2::2]) - 119.47815) < .00001, "control time")
    require(abs(mean(t["first_s"] for t in y[2::2]) - .4465) < .00001, "8 GiB time")
    penalty = 1000 * mean(b["first_s"] - a["first_s"] for a, b in zip(x[3::2], y[3::2]))
    other = api("doublelong")[1:]
    require(len(other) == 6 and all(t["fresh"] in (21, 22) for t in other), "two 180K threads")
    print(f"44K return penalty {penalty:.2f} ms. Two 180K threads, median {median(t['first_s'] for t in other):.3f} s.")
    change = api("stock8192")[8]
    require(change["fresh"] == 44017 and change["answer_sha256"] != y[1]["answer_sha256"], "edited reference")
    times = counters["first_restart"]
    start, ready = (datetime.strptime(times[k], "%H:%M:%S") for k in ("start", "ready"))
    require((ready - start).total_seconds() == 17, "restart duration")
    require(counters["shutdown_images"][-1]["total_mib"] == 4463, "disk counter")
    disk = api("final-after") + api("final-recheck")
    require(len(disk) == len(counters["ssd_restores"]) == 4, "restart sample count")
    for row, transfer in zip(disk, counters["ssd_restores"]):
        require(row["cached"] == transfer["streamed"] == transfer["reused"], "restored positions")
        require(0 < transfer["read_verify_transfer_ms"] <= 1000 * row["first_s"], "snapshot transfer")
    print("180K SSD returns after readiness", [r["first_s"] for r in disk[::2]], "s. First restart about 17 s.")


def count_match(a, b):
    paired(a, b, ("case", "count", "min_p", "prompt_hash", "positions", "read", "reused", "output_token_sha256"))
    return sum(r["count"] for r in a)


def check_router():
    outputs = read("outputs.json", PREVIOUS)
    reference = {**outputs["a-mtp3"], **outputs["sql-mtp3"]}
    a, b = [], []
    for left, right in [("x0", "x1"), ("y0", "y1"), ("short3-0", "short3-1")]:
        off, on = raw["native"][left], raw["native"][right]
        require(off["executable_sha256"] == on["executable_sha256"], f"{left} router binary")
        flag = "STRATA_HALO_Q4_ROUTE_PLAN"
        require(off["parameters"][flag] == "0" and on["parameters"][flag] == "1", "router settings")
        require(dict(off["parameters"], **{flag: "1"}) == on["parameters"], "other flags held fixed")
        a.extend(native(left))
        b.extend(native(right))
    require(len(a) == 31 and count_match(a, b) == 6099, "matched router IDs")
    for r in a:
        ids = reference[r["case"]]["tokens"]
        require(len(ids) == r["count"] and sha(str(ids).encode()) == r["output_token_sha256"], "release output")
    require(sum(r["read"] for r in a) == 102686, "router reads")
    require(count_match(native("short3-0"), native("short3-1")) == 2661, "final router IDs")
    print(f"Router off/on {rate(a):.2f}/{rate(b):.2f} tok/s ({rate(b)/rate(a)-1:+.3%}). 6,099 IDs match v0.2.33.")
    print("Elapsed seconds", [round(sum(r["elapsed_s"] for r in rows), 3) for rows in (a, b)])


def check_depth():
    a, b = native("depth1-before"), native("depth1-after")
    require(len(a) == 27 and count_match(a, b) == 4644, "depth comparison")
    for rows in (a, b):
        require(all(r["min_p"] == .5 and r["count"] == (12 if r["case"].startswith("prime") else 192)
                    for r in rows), "MTP 0.5")
    for depth in ("4096.", "65536.", "180000."):
        rows = [[r for r in arm if r["case"].startswith(depth)] for arm in (a, b)]
        require(all(len(s) == 8 for s in rows), depth)
        print(f"Depth {depth[:-1]}  original / R2  {rate(rows[0]):.2f} / {rate(rows[1]):.2f} tok/s")
    tune = [r for r in native("tune1") if not r["case"].startswith("prime")]
    require(len(tune) == 120 and all(r["count"] == 192 for r in tune), "threshold sweep")
    base = {r["case"].rsplit(".", 2)[0]: r
            for r in tune if r["min_p"] == .5}
    for t, want in zip((.3, .4, .5, .6, .7), (11, 12, 24, 14, 6)):
        arm = {r["case"].rsplit(".", 2)[0]: r for r in tune if r["min_p"] == t}
        require(len(arm) == 24 and arm.keys() == base.keys(), "threshold cases")
        require(all(row["prompt_hash"] == base[k]["prompt_hash"] for k, row in arm.items()), "sweep prompt")
        matches = sum(row["output_token_sha256"] == base[k]["output_token_sha256"] for k, row in arm.items())
        require(matches == want, "threshold matches")
        print(f"MTP {t:.1f}  {rate(list(arm.values())):.2f} tok/s  {matches}/24 match 0.5")


def check_disk():
    require(count_match(native("equal1-ram")[2:], native("equal1-disk")) == 768, "RAM/SSD suffixes")
    saved = {r["case"]: r["output_token_sha256"] for r in native("hand2-save")}
    for step in ("resume", "reverse"):
        rows = native("hand2-" + step)
        require(len(rows) == 2 and all(r["read"] == 20 and r["output_token_sha256"] == saved[r["case"]]
                                     for r in rows), "restart order")
    images = [raw["native"][f"hand2-{s}"]["disk"] for s in ("save", "resume", "reverse")]
    require(all(p["session_count"] == 0 for p in images[0][:-1]), "idle saves")
    require(all(ps[-1]["session_count"] == 2 and ps[-1]["disk_bytes"] == 2078359736 for ps in images),
            "stable images on clean stop")
    require(all(r["read"] == 32 for r in native("hand2-sibling")), "branched follow-up")
    bad = native("hand2-corrupt")[0]
    require(bad["read"] == 65572 and bad["output_token_sha256"] == saved["parked"], "corruption fallback")
    for n in ("disk1-scope", "disk1-route"):
        require(native(n)[0]["read"] == 65572, "scope and router controls")
    print("768 RAM/SSD output IDs matched. Stable storage, branch and corruption checks passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, help="directory containing all three R2 release assets")
    parser.add_argument("--gpu-check", type=Path, help="trusted local injection probe (requires --archives and gfx1151)")
    opts = parser.parse_args()
    if opts.gpu_check and not opts.archives:
        parser.error("--gpu-check requires --archives")
    check_inputs()
    check_returns()
    check_router()
    check_depth()
    check_disk()
    import verify_package
    verify_package.check(opts.archives, opts.gpu_check)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError) as exc:
        sys.exit(f"Verification failed. {exc}")

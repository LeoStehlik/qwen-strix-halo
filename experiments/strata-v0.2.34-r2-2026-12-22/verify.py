"""Verify the R2 study offline, optionally including both public tarballs."""
from pathlib import Path
import re
from statistics import mean

import qwen_r2_report as evidence

HERE = Path(__file__).resolve().parent
TAG = "skeptikal-techie-v0.2.34-gfx1151-r2"
COMMIT = "034be6a01f667f8eaf508ac5652f51cf518e7775"
BASE = "https://github.com/LeoStehlik/skeptikal-strata/releases/"
require = evidence.require


def file_hash(path):
    with path.open("rb") as stream:
        return evidence.digest(stream)


def inventory():
    names = {"README.md", "STRATA-LICENSE", "qwen_r2_report.py", "verify.py",
             "model-files.json", "public-release.json", "release-gates.json", "runtime-libraries.json",
             "release/SHA256SUMS"}
    names.update("release/" + model + ".json" for model in evidence.MODELS.values())
    names.update("measurements/" + entry + ".json" for entry in
                 ("cold", "launcher", "gpu", "checks", "replay", "windows"))
    rows = (HERE / "SHA256SUMS").read_text().splitlines()
    require(len(rows) == len(names), "study checksum count")
    for line in rows:
        digest, name = line.split("  ", 1)
        require(name in names and file_hash(HERE / name) == digest, name)
        names.remove(name)
    require(not names, "study checksum coverage")


def publication():
    rec = evidence.read(HERE / "public-release.json")
    require(rec["tag"] == TAG and rec["commit"] == COMMIT and
            rec["url"] == BASE + "tag/" + TAG and rec["published_at"].endswith("Z"),
            "release identity")
    builds = evidence.read(HERE / "measurements/gpu.json")["builds"]
    expected = {"skeptikal-strata-v0.2.34-gfx1151-r2-" + profile + ".tar.gz": row["archive"]
                for profile, row in builds.items()}
    manifest = HERE / "release/SHA256SUMS"
    entries = manifest.read_text().splitlines()
    require(len(entries) == 2 and
            {name: h for h, name in (line.split("  ") for line in entries)} == expected,
            "release checksums")
    expected["SHA256SUMS"] = file_hash(manifest)
    require(len(rec["assets"]) == 3, "release assets")
    for asset in rec["assets"]:
        name = asset["name"]
        require(expected.pop(name) == asset["sha256"] and asset["bytes"] > 0 and
                asset["url"] == BASE + "download/" + TAG + "/" + name, name)
    require(not expected, "missing release asset")
    gates = evidence.read(HERE / "release-gates.json")
    require(gates["commit"] == COMMIT, "test revision")
    rows = gates["stages"]
    require(len(rows) == len({row["step"] for row in rows}) == 14, "repository stage count")
    require({row["step"] for row in rows if row["status"] != "passed"} ==
            {"py-optional", "cmake-metal", "cuda-compile"}, "unavailable stages")
    require(sum(row["status"] == "not run" for row in rows) == 3, "stage outcomes")
    totals = {key: sum(row[key] for row in rows) for key in ("passed", "failed", "skipped")}
    require(gates["summary"] == totals and totals["failed"] == 0, "test results")
    for model, count in (("flash", 26), ("q4", 8)):
        checks = gates["hardware"][model]
        require(checks["worker_sha256"] == builds[evidence.MODELS[model]]["binary"] and
                checks["passed"] == len({test["name"] for test in checks["tests"]}) == count
                and checks["failed"] == 0, model + " build checks")
    runtime = evidence.read(HERE / "runtime-libraries.json")
    require(runtime["sha256"] == "0f23bf7e320f691dd4f4ddeaebee827f9d7fa456da57318da94502a2ebb18454",
            "HIP runtime archive")
    libs = runtime["shared_objects"]
    require(len(libs) == 21 and all(re.fullmatch(r"[a-f0-9]{64}", digest)
                                    for digest in libs.values()), "linked libraries")
    models = evidence.read(HERE / "model-files.json")
    require(set(models) == set(evidence.MODELS), "model file groups")
    for model, count in (("flash", 16), ("q4", 12)):
        require(len(models[model]) == count, model + " file count")
        for path, entry in models[model].items():
            require(re.fullmatch(r"[a-z]+/[^/]+", path) and entry["bytes"] > 0 and
                    re.fullmatch(r"[a-f0-9]{64}", entry["sha256"]), "model record")
    print(f"{TAG} at {COMMIT[:12]} verified against the study.")
    print(f"Repository checks passed {totals['passed']:,}, skipped {totals['skipped']:,}.")


def request_groups():
    data = evidence.read(HERE / "measurements/launcher.json")
    groups = {}
    for run, record in data.items():
        buckets = {"long": [], "short": [], "return": []}
        for row in record["requests"]:
            if row["name"].startswith("return-"):
                require(row["prompt_n"] - row["reused"] == 47, "cached suffix")
                key = "return"
            else:
                key = "long" if row["prompt_n"] >= 65536 else "short"
            buckets[key].append(row["wall_s"])
        require([len(rows) for rows in buckets.values()] == [3, 9, 3], "workload split")
        groups[run] = {key: sum(rows) for key, rows in buckets.items()}

    differences = []
    for key in ("long", "short", "return"):
        a, b = [mean(groups[arm + n][key] for n in ("1", "2")) for arm in ("A", "B")]
        differences.append(a - b)
        print(f"Qwen4 {key} requests, mean elapsed {a:.3f} to {b:.3f} s, saved {a-b:.3f} s")
    require([round(t, 3) for t in differences] == [6.603, 1.267, 0.032], "elapsed split")
    require(round(100 * differences[0] / sum(differences), 1) == 83.6, "long-read share")


if __name__ == "__main__":
    inventory()
    publication()
    evidence.DATA = HERE / "measurements"
    request_groups()
    evidence.main()

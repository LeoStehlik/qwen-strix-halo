"""Replay selected runs on an idle GPU. Local prompt and output IDs remain private."""

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import content
import inputs
import long_case
import probe
from stats import load

HERE = Path(__file__).resolve().parent


def plan(series, names):
    """Include required proposal files. Keep the order of the measured processes."""
    needed = set()

    def visit(name):
        if name in needed:
            return
        needed.add(name)
        for ref in (series[name]["ref"], series[name]["used_reference"]):
            if ref:
                visit(ref)

    for name in names:
        visit(name)
    order = [k for k in series if k in needed]
    for i, k in enumerate(order):
        ref = series[k]["used_reference"]
        if ref and ref not in order[:i]:
            raise ValueError("Missing or late reference for " + k)
    return order


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", required=True, type=Path, help="Goldcrest checkout at v2026.12.5"
    )
    parser.add_argument(
        "--release",
        required=True,
        type=Path,
        help="Local installation with profile.json",
    )
    parser.add_argument(
        "--out", required=True, type=Path, help="New private output directory"
    )
    parser.add_argument(
        "--ramp-worker", type=Path, help="Standalone MTP adaptive test worker"
    )
    parser.add_argument(
        "--ultra-worker",
        type=Path,
        help="Only for 1- and 64-row controls on the separate capacity build",
    )
    parser.add_argument(
        "--wide-worker", type=Path, help="Optional separate worker, only for lab builds"
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Verify binary and inputs without inference",
    )
    parser.add_argument(
        "case", nargs="+", help="Run names from rounds.jsonl, release, or all"
    )
    opt = parser.parse_args()
    out = opt.out.resolve()
    series = load(HERE / "rounds.jsonl")
    chosen = opt.case
    if chosen == ["all"]:
        chosen = list(series)
    if chosen == ["release"]:
        chosen = [k for k in series if not series[k]["extra"] and not series[k]["ramp"]]
    missing = set(chosen) - series.keys()
    if missing:
        parser.error("Unknown runs " + str(sorted(missing)))
    order = plan(series, chosen)
    for name in order:
        probe.check_widths(series[name]["widths"], series[name]["extra"])
    base = opt.release.resolve()
    cfg = json.loads((base / "profile.json").read_text())
    sha = hashlib.sha256(Path(cfg["exe"]).read_bytes()).hexdigest()
    identity = json.loads((HERE / "identity.json").read_text())
    if sha != identity["release"]["binary_sha256"]:
        raise RuntimeError("The published timing series used a different binary")
    if any(series[k]["ultra"] for k in order):
        if not opt.ultra_worker:
            parser.error("This selection requires --ultra-worker")
        opt.ultra_worker = opt.ultra_worker.resolve()
        if (
            hashlib.sha256(opt.ultra_worker.read_bytes()).hexdigest()
            != identity["ultra_build"]["binary_sha256"]
        ):
            raise ValueError(
                "The maximum-width worker differs from the measured binary"
            )
    if any(series[k]["extra"] and not series[k]["ultra"] for k in order):
        if not opt.wide_worker:
            parser.error("This selection requires --wide-worker")
        opt.wide_worker = opt.wide_worker.resolve()
        if (
            hashlib.sha256(opt.wide_worker.read_bytes()).hexdigest()
            != identity["wide_build"]["binary_sha256"]
        ):
            raise ValueError(
                "Different lab binary, check your source revision and build settings"
            )
    if any(series[k]["ramp"] for k in order):
        if not opt.ramp_worker:
            parser.error("This selection requires --ramp-worker")
        opt.ramp_worker = opt.ramp_worker.resolve()
        if (
            hashlib.sha256(opt.ramp_worker.read_bytes()).hexdigest()
            != identity["ramp_build"]["binary_sha256"]
        ):
            raise ValueError("The adaptive worker does not match the recorded one")
    os.umask(0o077)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    reqs = out / "inputs"
    folder = Path(cfg["tokenizer"])
    root = opt.source.resolve()
    inputs.build(folder, root, reqs)
    content.prepare(root, folder, reqs)
    if any(series[k]["case"] == "long" for k in order):
        long_case.prepare(root, folder, reqs)
    for k in ("code", "chat"):
        shutil.copyfile(reqs / (k + ".ids"), reqs / (k + "more.ids"))
    shutil.copyfile(reqs / "code.ids", reqs / "codefull.ids")
    for name in order:
        d = series[name]
        ids = list(map(int, (reqs / (d["case"] + ".ids")).read_text().split()))
        if probe.seqhash(ids) != d["prompt_sha256"]:
            raise ValueError(f"{name} input does not match the recorded prompt")
    print(f"Inputs match for {len(order)} runs.")
    if opt.prepare_only:
        return
    os.environ["OMP_NUM_THREADS"] = "3"
    os.environ["OPENBLAS_NUM_THREADS"] = "3"
    for name in order:
        d = series[name]
        os.environ["KEEP_PAGES"] = "1" if d["keep_pages"] else "0"
        os.environ["TEST_CONTEXT"] = str(d["context"])
        args = {
            k: d[k]
            for k in (
                "case",
                "mode",
                "limit",
                "corrupt",
                "widths",
                "follow",
                "seed",
                "errors",
                "hashes",
                "no_wmma",
                "extra",
                "pattern",
                "fixed_mtp",
                "ramp",
                "adaptive",
                "ultra",
                "lookup_cap",
            )
        }
        if d["extra"]:
            args["other_bin"] = opt.wide_worker
        if d["ultra"]:
            args["other_bin"] = opt.ultra_worker
        if d["ramp"]:
            args["other_bin"] = opt.ramp_worker
        args["ref"] = d["used_reference"]
        args["prof"] = d["profile"]
        result = probe.launch(base, out, name, **args)
        if result["token_sha256"] != d["token_sha256"]:
            print("Token IDs differed from this archive for", name, flush=True)
    print("Inspect the new run on its own. Expect machine-dependent timings.")


if __name__ == "__main__":
    main()

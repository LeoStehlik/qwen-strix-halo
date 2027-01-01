#!/usr/bin/env python3
"""Replay the January sm84 laboratory configuration in a fresh directory."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench_decode as bench


def check(ok, label):
    if not ok:
        raise ValueError(label)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return [json.loads(row) for row in (HERE / path).read_text().splitlines()]


def expert_profile():
    # The release launcher orders experts round-robin across all 40 layers.
    header = struct.pack("<4s5I", b"STRP", 1, 40, 256, 10240, 10240)
    order = b"".join(struct.pack("<HH", layer, expert) for expert in range(256) for layer in range(40))
    inverse = b"".join(struct.pack("<I", 40 * expert + layer) for layer in range(40) for expert in range(256))
    return header + order + inverse


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("worker", "inputs", "runtime", "pack", "native", "ple", "mtp", "draft", "projection"):
        parser.add_argument("--" + name, type=lambda s: Path(s).resolve(strict=True), required=True)
    parser.add_argument("--output", type=lambda s: Path(s).resolve(), help="new JSON Lines file")
    parser.add_argument("--check", action="store_true", help="check the files without running the engine")
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    if not args.check and args.output is None:
        parser.error("--output is required for measurement")
    [job] = [row for row in read("lab/plans.jsonl") if row["experiment"] == "r84" and row["complete"]]
    index = 5 if args.reverse else 1
    [identity] = [r for r in read("lab/workers.jsonl")
                  if r["experiment"] == "r84" and r["worker_index"] == index]
    check(sha(args.worker) == identity["worker"], "worker differs from the lab")
    check(sha(HERE / "bench_decode.py") == identity["benchmark"], "benchmark checksum")
    check(sha(args.draft) == identity["draft"], "draft pack checksum")
    check(sha(args.projection) == identity["draft_projection"], "projection checksum")
    check(args.native.stat().st_size == 37317581696 and args.ple.stat().st_size == 40960917696,
          "Q8 trunk or BF16 PLE size")
    tune = args.runtime / "tuning/gfx1151-hipblaslt-100401.txt"
    check(sha(tune) == identity["tuning"], "tuning table checksum")
    steps = job["jobs"][index - 1]["steps"]
    check(len(steps) == 1 and steps[0]["set"] == "six", "plan")
    cases = list(bench.prompts(args.inputs).items())
    if args.reverse:
        cases.reverse()
    expected = {r["case"]: r["output_hash"] for r in read("measurements/checkpoint.jsonl")}
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        profile = base / "profile.bin"
        profile.write_bytes(expert_profile())
        vocab = base / "draft-vocab.bin"
        ids = list(range(98304)) + list(range(247000, 248320))
        vocab.write_bytes(struct.pack("<99624i", *ids))
        check(sha(vocab) == identity["vocab"] and sha(profile) == identity["profile"], "vocabulary or profile")
        (base / "read.cfg").write_text(steps[0]["tune"] + "\n")
        values = dict(PACK=args.pack, TRUNK=args.native, PLE=args.ple, MTP=args.mtp, PROFILE=profile,
                      DRAFT=args.draft, VOCAB=vocab)
        command = [args.worker] + [values.get(x, x) for x in identity["command"]]
        if args.check:
            print("Verified sm84, six prompts, draft inputs, reader configuration and expert profile.")
            return
        env = identity["environment"]
        env.update(GC_PC_FILE=str(args.projection), STRATA_HIPBLASLT_TUNING=str(tune),
                   STRATA_SESSION_TOKENIZER_DIR=str(args.pack / "tokenizer"), STRATA_INSTALL_DIR=str(base),
                   STRATA_MANIFEST=str(base / "manifest.json"), OMP_NUM_THREADS="3", OPENBLAS_NUM_THREADS="1",
                   LD_LIBRARY_PATH=str(args.runtime))
        for key in list(os.environ):
            if key.startswith(("GC_", "GOLDCREST_", "STRATA_")):
                del os.environ[key]
        os.environ.update(env)
        total = count = 0
        old = Path.cwd()
        try:
            os.chdir(base)
            with args.output.open("x", encoding="utf-8") as out:
                for r in bench.measure(command, cases, 512):
                    print(json.dumps(r, separators=(",", ":")), file=out, flush=True)
                    check(r["output_hash"] == expected[r["case"]], "answer changed for " + r["case"])
                    total += sum(r["gaps_ns"])
                    count += len(r["gaps_ns"])
        finally:
            os.chdir(old)
        check(count == 3066, "incomplete run")
        print(f"{count} intervals, {total / 1e9:.9f} seconds, {count * 1e9 / total:.4f} tok/s")


if __name__ == "__main__":
    main()

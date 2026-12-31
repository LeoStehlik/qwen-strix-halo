#!/usr/bin/env python3
"""Compare the public Goldcrest archive with this study, without installing or running it."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import tarfile

HERE = Path(__file__).resolve().parent
NAME = "goldcrest-v2026.12.6-gfx1151-qwen4-q8-bf16"
ARCHIVE_SHA256 = "169f0c1ce8b0dabe663f206bdcd25150f8f04db9f50e46b0c96532bb4e759fdf"
TAG_COMMIT = "f9e946e510394565c47e8d0bbc15dbb6af940935"
RESULTS = "docs/bench-results/2026-12-31-goldcrest-release/"


def digest(stream):
    h = sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        h.update(chunk)
    return h.hexdigest()


def check(ok, label):
    if not ok:
        raise ValueError(label)


def verify(path):
    files, saved = {}, {}
    with path.open("rb") as stream:
        check(digest(stream) == ARCHIVE_SHA256, "archive checksum differs")
        stream.seek(0)
        with tarfile.open(fileobj=stream, mode="r|gz") as archive:
            for member in archive:
                if member.isdir():
                    continue
                check(member.isfile() and member.name.startswith(NAME + "/"), "unexpected member")
                key = member.name[len(NAME) + 1:]
                check(key not in files, "repeated member")
                with archive.extractfile(member) as f:
                    if key in ("SHA256SUMS", "BUILD.json"):
                        saved[key] = f.read()
                        files[key] = sha256(saved[key]).hexdigest()
                    else:
                        files[key] = digest(f)
    checks = saved["SHA256SUMS"].decode().splitlines()
    declared = {name: h for h, name in (s.split("  ./", 1) for s in checks)}
    del files["SHA256SUMS"]
    check(len(checks) == 1239 and declared == files, "inner file list or hash")
    build = json.loads(saved["BUILD.json"])
    runs = json.loads((HERE / "runs.json").read_text())
    check(build["control_source"] == TAG_COMMIT and build["engine_source"] == runs["engine"], "sources")
    check(build["binary_sha256"] == files["bin/strata"] == runs["worker"], "worker")
    check((build["revision"], build["target"]) == ("2026.12.6", "gfx1151"), "release")
    check(build["dflash2"]["pack_sha256"] == runs["draft"] and
          build["dflash2"]["vocab_sha256"] == runs["vocab"], "draft setup")
    for filename in ["runs.json"] + [k + ".jsonl" for k in runs["sha256"]]:
        check(files[RESULTS + filename] == sha256((HERE / filename).read_bytes()).hexdigest(), filename)
    check(files["tools/tiercel/bench_decode.py"] == sha256((HERE / "bench_decode.py").read_bytes()).hexdigest(),
          "benchmark client")
    print(f"Verified the archive, {len(files):,} files, worker, draft profile, benchmark and all release data.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    verify(parser.parse_args().archive)

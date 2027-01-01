#!/usr/bin/env python3
"""Compare the public Goldcrest archive with this study, without installing or running it."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import tarfile

HERE = Path(__file__).resolve().parent
NAME = "goldcrest-v2027.1.1-gfx1151-qwen4-q8-bf16"
ARCHIVE_SHA256 = "c6950a9c54f0fbab5dae7a69aac564d120c7a419114d1475e39d3013214375c8"
TAG_COMMIT = "f7467d23dccb86c3ca4f062203f5d1bf63351626"
RESULTS = "docs/bench-results/2027-01-01-goldcrest-sustain/"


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
    check(len(checks) == 1253 and declared == files, "inner file list or hash")
    build = json.loads(saved["BUILD.json"])
    measurements = HERE / "measurements"
    metadata = measurements / "release.json"
    runs = json.loads(metadata.read_text())
    check(build["control_source"] == TAG_COMMIT and build["engine_source"] == runs["engine"], "sources")
    check(build["binary_sha256"] == files["bin/strata"] == runs["binary"], "worker")
    check((build["revision"], build["target"]) == ("2027.1.1", "gfx1151"), "release")
    draft = runs["drafter"]
    check(build["dflash2"] == draft, "draft setup")
    check(draft["projection_sha256"] == files[draft["projection"]], "projection table")
    check(files["start.py"] == runs["launcher"], "launcher")
    check(files[RESULTS + "manifest.json"] == sha256(metadata.read_bytes()).hexdigest(), "manifest")
    for name, value in runs["sha256"].items():
        filename = name + ".jsonl"
        check(files[RESULTS + filename] == value == sha256((measurements / filename).read_bytes()).hexdigest(),
              filename)
    check(files["tools/tiercel/bench_decode.py"] == runs["helper"] ==
          sha256((HERE / "bench_decode.py").read_bytes()).hexdigest(), "benchmark client")
    print(f"Verified the archive, {len(files):,} files, worker, draft profile, benchmark and all release data.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    verify(parser.parse_args().archive)

#!/usr/bin/env python3
"""Compare the downloadable Flash-Next archive with this study, without extracting or running it."""
import argparse
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import tarfile

HERE = Path(__file__).resolve().parent
NAME = "goldcrest-v2027.1.2-gfx1151-qwen3.8-flash-next-t2"
TITLE = "Goldcrest v2027.1.2 · Qwen3.8 Flash-Next"
ASSET = NAME + ".tar.gz"
RESULTS = "docs/bench-results/2027-01-02-goldcrest-flash-next/"
LICENCE = "a0dc422560841fd68e06d974907f8b4c709bca44a67daad2b528437bdf676c08"
TABLE = "6b56fc591a7db057c54e8c3d7c1a8d49e39ba8fd4891b71273c54912081d2c22"
DRAFT = "4df2e5ab2b47c064afbe662e16e4f06569877125c2d0e2123a4ac755266c664c"


def digest(stream):
    h = sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        h.update(chunk)
    return h.hexdigest()


def check(ok, *label):
    if not ok:
        raise ValueError(label)


def scan(path, checksum):
    files, saved, sizes = {}, {}, {}
    names = set()
    with path.open("rb") as stream:
        check(digest(stream) == checksum, "archive checksum")
        stream.seek(0)
        with tarfile.open(fileobj=stream, mode="r|gz") as archive:
            for member in archive:
                parts = PurePosixPath(member.name).parts
                check(parts and parts[0] == NAME and ".." not in parts, "unexpected path")
                key = "/".join(parts[1:])
                check(key not in names and not member.mode & 0o6022, "duplicate, setid or writable member", key)
                names.add(key)
                if member.isdir():
                    continue
                check(member.isfile() and key, "expected ordinary file")
                if key in ("start.py", "bin/strata"):
                    check(member.mode & 0o111 == 0o111, key, "execute permissions")
                sizes[key] = member.size
                with archive.extractfile(member) as f:
                    if key in ("SHA256SUMS", "BUILD.json"):
                        saved[key] = f.read()
                        files[key] = sha256(saved[key]).hexdigest()
                    else:
                        files[key] = digest(f)
    sums = {}
    for line in saved["SHA256SUMS"].decode("utf-8").splitlines():
        value, sep, key = line.partition("  ./")
        check(sep and key not in sums, "bad checksum line", line)
        sums[key] = value
    del files["SHA256SUMS"]
    check(files == sums, "inner file list or hash")
    return files, sizes, json.loads(saved["BUILD.json"])


def verify(path, root=HERE):
    release = json.loads((root / "measurements/archive.json").read_bytes())
    check(release["name"] == ASSET and path.stat().st_size == release["bytes"], "release file")
    files, sizes, m = scan(path, release["sha256"])
    check(len(files) == release["checksummed_files"], "file count")
    engine = json.loads((root / "identity.json").read_bytes())["production"]
    check(m["control_source"] == release["commit"] and m["engine_source"] == engine["engine"], "sources")
    check(m["binary_sha256"] == files["bin/strata"] == engine["binary_sha256"], "worker")
    check((m["release_name"], m["archive"]) == (TITLE, NAME), "model label")
    check((m["revision"], m["target"]) == ("2027.1.2", "gfx1151"), "platform")
    check((m["geometry"], m["build"]) == ("flash_next", "qwen3.8-flash-next-t2"), "geometry")
    check(m["launch"]["model_name"] == "qwen3.8-flash-next-unsloth-ud-q4_k_xl", "model")
    info = m["flash_decode"]
    check(info["projection"] == "data/flash-next-draft-r256.bin", "projection path")
    check(files[info["projection"]] == info["projection_sha256"] == TABLE, "projection")
    check(sizes[info["projection"]] == info["projection_bytes"] == 36454400, "projection dimensions")
    check(info["pack_sha256"] == DRAFT and "data/NOTICE.txt" in files, "draft")
    check(files["data/LICENSE-Qwen.txt"] == info["license_sha256"] == LICENCE, "licence")
    check(files["README.md"] == files["docs/FLASH_NEXT_DECODE.md"], "install guide")
    for key in ("start.py", "tools/tiercel/flash_next.py", "tools/tiercel/flash_next_results.py",
                "tools/tiercel/flash_next_images.py", "tools/tiercel/bench_decode.py"):
        check(files[key] == release["scripts"][key], key)
    data = root / "measurements/release"
    expected = {RESULTS + f.relative_to(data).as_posix(): sha256(f.read_bytes()).hexdigest()
                for f in data.rglob("*") if f.is_file()}
    actual = {k: v for k, v in files.items() if k.startswith(RESULTS)}
    check(len(expected) == 11 and actual == expected, "benchmark records")
    print(f"Verified the Flash-Next archive, {len(files):,} files, worker, projection, launcher and all five runs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("archive", type=Path)
    verify(parser.parse_args().archive)

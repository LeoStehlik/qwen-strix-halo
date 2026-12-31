"""Write a standalone decode-only configuration with no gateway or API account."""

import argparse
import hashlib
import json
import os
import struct
from pathlib import Path


def ranks():
    """Reproduce start.py's deterministic expert layout in the new lab directory."""
    header = struct.pack("<4s5I", b"STRP", 1, 40, 256, 10240, 10240)
    order = b"".join(struct.pack("<HH", i, k) for k in range(256) for i in range(40))
    inverse = b"".join(
        struct.pack("<I", 40 * k + i) for i in range(40) for k in range(256)
    )
    return header + order + inverse


def digest(f):
    m = hashlib.sha256()
    with f.open("rb") as h:
        for chunk in iter(lambda: h.read(4 << 20), b""):
            m.update(chunk)
    return m.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("package", "model", "runtime", "ple", "new"):
        parser.add_argument(
            "--" + name, required=True, type=lambda s: Path(s).expanduser().resolve()
        )
    parser.add_argument(
        "--hash-large", action="store_true", help="Also hash all weight files ≥ 128 MiB"
    )
    a = parser.parse_args()
    ident = json.loads(Path(__file__).with_name("identity.json").read_text())
    target = a.new
    if target.exists():
        parser.error("Use an empty location that does not exist yet.")
    records = ident["files_bytes_sha256"]

    def check(f, key=None):
        size, sha = records[key or f.name]
        if (
            f.stat().st_size != size
            or (size < (128 << 20) or a.hash_large)
            and digest(f) != sha
        ):
            raise ValueError(f"Different file: {f}")
        return str(f)

    exe = check(a.package / "bin/strata")
    tuning = check(a.runtime / "tuning/gfx1151-hipblaslt-100401.txt")
    for key in records:
        if key.startswith(("pack/", "mtp/")):
            check(a.model / key, key)
    replacements = {
        "pack": str(a.model / "pack"),
        "mtp": str(a.model / "mtp"),
        "trunk40.gguf": check(a.model / "trunk40.gguf"),
        "Qwen4-35B-A3B-engram-BF16.gguf_file": check(
            a.ple, "Qwen4-35B-A3B-engram-BF16.gguf_file"
        ),
        "profile.bin": str(target / "expert-profile.bin"),
    }
    args = [replacements.get(x, x) for x in ident["base_arguments"][1:]]
    env = dict(ident["base_environment"], STRATA_HIPBLASLT_TUNING=tuning)
    cfg = dict(
        exe=exe,
        args=args,
        env=env,
        lib_dirs=[str(a.runtime)],
        tokenizer=str(a.model / "pack/tokenizer"),
    )
    target.mkdir(mode=0o700, parents=True)
    (target / "expert-profile.bin").write_bytes(ranks())
    check(target / "expert-profile.bin")
    (target / "profile.json").write_text(json.dumps(cfg, indent=2) + "\n")
    print("Goldcrest decode profile ready at", target)
    if not a.hash_large:
        print(
            "Checked file sizes and hashes below 128 MiB. Use --hash-large to verify all weights."
        )


if __name__ == "__main__":
    os.umask(0o077)
    main()

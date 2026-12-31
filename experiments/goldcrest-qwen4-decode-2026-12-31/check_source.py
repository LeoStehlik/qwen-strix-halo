"""Verify the exact source changes in a temporary directory, with no build or GPU."""

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

root = Path(__file__).absolute().parent


def check(checkout):
    r = json.loads((root / "source.json").read_text())
    assert r["engine"] == "5e4005bb91e3364f56bad1de4648ff3a251799d9"
    names = sorted(
        "engine/src/kernels/cuda/" + n + ".cu"
        for n in ("native_bf16", "fused_gr", "iq_kernels")
    )
    assert names == sorted(r["before"])
    with tempfile.TemporaryDirectory() as b:
        tmp = Path(b)
        for n in names:
            ref = subprocess.check_output(
                ["git", "-C", str(checkout), "show", r["engine"] + ":" + n]
            )
            p = tmp / n
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(ref)

        def dig():
            return {
                n: hashlib.sha256((tmp / n).read_bytes()).hexdigest() for n in names
            }

        assert dig() == r["before"]
        for name in ("decode.patch", "next-stage.patch"):
            p = root / name
            subprocess.run(
                ["git", "apply", "--whitespace=error", p], cwd=tmp, check=True
            )
            assert dig() == r["after"][name]
            assert (
                sorted(str(f.relative_to(tmp)) for f in tmp.rglob("*") if f.is_file())
                == names
            )
            print(name, "matches all three source digests")


if __name__ == "__main__":
    if len(sys.argv) != 2 or not __debug__:
        raise SystemExit("Run python3 -ISB check_source.py /path/to/Goldcrest")
    check(Path(sys.argv[1]).absolute())

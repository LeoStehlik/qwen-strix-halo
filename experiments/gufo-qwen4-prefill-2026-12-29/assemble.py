"""Stage a private comparison pair with the original split header and the BF16 table."""

import argparse
import os
import shutil
import struct
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from equiv import table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("q8", type=Path, help="directory with the original two Q8_0 GGUF shards")
    parser.add_argument("bf16", type=Path, help="the standalone BF16 PLE GGUF")
    parser.add_argument("dest", type=Path, help="new directory, approximately 41 GB available")
    a = parser.parse_args()
    first, second = sorted(a.q8.glob("Qwen4-35B-A3B-Q8_0-0000?-of-00002.gguf"))
    name = "per_layer_token_embd.weight"
    ref = table(second)
    alt = table(a.bf16)
    if list(alt) != [name] or list(ref) != [name]:
        raise ValueError("This utility is specific to the measured one-table shard")
    dims, ty, data_start, nbytes = alt[name]
    if (ty, data_start, nbytes) != (30, 192, 128 * 160003584 * 2):
        raise ValueError("Unexpected BF16 table")
    if ref[name][:3] != [dims, 8, 192] or a.bf16.stat().st_size != data_start + nbytes:
        raise ValueError("Shape or layout mismatch")
    with second.open("rb") as f, a.bf16.open("rb") as g:
        raw = f.read(data_start)
        replacement = g.read(data_start)
        # Keep the Q8 split metadata up to the single tensor's type field.
        pos = 106 + 8 + len(name) + 4 + 16
        if (
            raw[106:pos] != replacement[106:pos]
            or raw[pos : pos + 4] != struct.pack("<I", 8)
            or replacement[pos : pos + 4] != struct.pack("<I", 30)
        ):
            raise ValueError("Unsupported GGUF header")
        a.dest.mkdir(mode=0o700)
        if shutil.disk_usage(a.dest).free < nbytes + 2**30:
            raise OSError("Insufficient space for the BF16 shard")
        with tempfile.NamedTemporaryFile(dir=a.dest, delete=False) as out:
            staged = Path(out.name)
            out.write(raw[:pos] + replacement[pos:])
            shutil.copyfileobj(g, out, length=16 * 1024 * 1024)
            out.flush()
            os.fsync(out.fileno())
        if table(staged) != alt or staged.stat().st_size != a.bf16.stat().st_size:
            raise ValueError("Staged shard did not validate")
        staged.chmod(0o400)
        os.link(staged, a.dest / second.name)
        staged.unlink()
        (a.dest / first.name).symlink_to(first.resolve())
        print(a.dest / first.name)


if __name__ == "__main__":
    main()

"""Read-only inventory of embedded GFX1151 code objects, including per-function VGPR spills."""

import hashlib
import json
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

from occupancy import parse


def describe(path, llvm):
    with tempfile.TemporaryDirectory() as t:
        f = Path(t) / "images"
        subprocess.run(
            [
                llvm / "llvm-objcopy",
                "--dump-section",
                ".hip_fatbin=" + str(f),
                path,
                "/dev/null",
            ],
            check=True,
        )
        raw = f.read_bytes()
        data = {}
        elfs = []
        scanned = 0
        magic = b"__CLANG_OFFLOAD_BUNDLE__"
        for match in re.finditer(magic, raw):
            offset = match.start()
            p = offset + len(magic)
            (n,) = struct.unpack_from("<Q", raw, p)
            p += 8
            for _ in range(n):
                at, size, sl = struct.unpack_from("<QQQ", raw, p)
                p += 24
                triple = raw[p : p + sl].decode()
                p += sl
                if not triple.endswith("-gfx1151"):
                    continue
                gpu = raw[offset + at : offset + at + size]
                assert gpu[:4] == b"\x7fELF"
                scanned += 1
                if all(
                    nm not in gpu
                    for nm in (
                        b"gr_down_q8_fast",
                        b"native_gu_fused",
                        b"halo_q8_dn",
                        b"halo_q8_tail",
                    )
                ):
                    continue
                elf = Path(t) / "kernel.elf"
                elf.write_bytes(gpu)
                result = parse(
                    subprocess.check_output(
                        [llvm / "llvm-readobj", "--notes", elf], text=True
                    )
                )
                elfs.append(hashlib.sha256(gpu).hexdigest())
                assert not (data.keys() & result.keys())
                data.update(result)
        return dict(
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            objects=scanned,
            selected=elfs,
            columns=[
                "VGPRs",
                "VGPR spills",
                "private bytes",
                "workgroup bytes",
                "maximum group size",
                "SGPRs",
                "SGPR spills",
            ],
            kernels=data,
        )


if __name__ == "__main__":
    print(
        json.dumps(
            describe(Path(sys.argv[1]), Path(sys.argv[2])), sort_keys=True, indent=2
        )
    )

"""Use the existing target's link line for the standalone parity executable."""

import shlex
import subprocess
import sys
from pathlib import Path

src = Path(__file__).absolute().parent
b = Path(sys.argv[1]).resolve()
d = b / "build/out"
target = src / "dense_parity"
line = next(
    v
    for v in subprocess.check_output(
        ["ninja", "-t", "commands", "strata"], cwd=d, text=True
    ).splitlines()
    if " -o strata " in v
)
c = shlex.split(line.split("&&")[1])
i = c.index("-o")
flags = [
    s for s in c[1 : i - 1] if not s.startswith(("-Xlinker", "--dependency-file="))
]
subprocess.run(
    [
        c[0],
        "-x",
        "hip",
        "-std=c++17",
        *flags,
        "-I",
        b / "strata/engine/include",
        "-c",
        src / "dense_parity.cpp",
        "-o",
        src / "parity.o",
    ],
    cwd=d,
    check=True,
)
subprocess.run(
    [c[0], *flags, src / "parity.o", "-o", target, *c[i + 2 :]], cwd=d, check=True
)

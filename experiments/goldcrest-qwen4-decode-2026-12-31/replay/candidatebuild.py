"""Use the existing target's link line for the standalone parity executable."""

import shlex
import subprocess
import sys
from pathlib import Path

src = Path(__file__).absolute().parent
b = Path(sys.argv[1]).resolve()
d = b / "build/out"
target = src / "hcmark"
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
        src / "hccheck.cpp",
        "-o",
        src / "hccheck.o",
    ],
    cwd=d,
    check=True,
)
subprocess.run(
    [c[0], *flags, src / "hccheck.o", "-o", target, *c[i + 2 :]], cwd=d, check=True
)

"""Use the existing target's link line for the standalone parity executable."""
import shlex
import subprocess
import sys
from pathlib import Path

src = Path(__file__).absolute().parent
b = Path(sys.argv[1]).resolve()
d = b / "build/out"
target = src / "gumark"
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
        src / "gu_probe.cpp",
        "-o",
        src / "gu_probe.o",
    ],
    cwd=d,
    check=True,
)
subprocess.run(
    [c[0], *flags, src / "gu_probe.o", "-o", target, *c[i + 2 :]], cwd=d, check=True
)

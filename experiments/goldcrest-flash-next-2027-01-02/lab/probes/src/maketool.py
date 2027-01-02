"""Compile a HIP probe with the worker's build flags and link dependencies."""

from pathlib import Path
import shlex, subprocess as sp, sys, os

root = Path(__file__).absolute().parent
b = root / "build/out"
link = b
cmds = sp.check_output(["ninja", "-t", "commands", "strata"], cwd=b, text=True).splitlines()
c = shlex.split(next(line for line in cmds if "dflash2.cpp.o -c" in line))
flags = c[: c.index("-MD")]
l = shlex.split(next(line for line in cmds if " -o strata " in line).split("&&")[1])
idx = l.index("-o")
probe = root / sys.argv[1]
src = probe.with_suffix(".cpp")
obj = probe.with_suffix(".o")
sp.run([*flags, "-c", str(src), "-o", str(obj)], cwd=b, check=True)
sp.run(
    [
        l[0],
        *(v for v in l[1 : idx - 1] if not v.startswith(("-Xlinker", "--dependency-file="))),
        str(obj),
        "-o",
        str(root / "out" / probe.name),
        *l[idx + 2 :],
    ],
    cwd=link,
    check=True,
)

#!/usr/bin/python3 -ISB
from pathlib import Path
import subprocess as sp, sys

bin = Path(__file__).resolve().parent / sys.argv[1]
v = sp.run([bin], stdout=sp.PIPE)
raw = v.stdout.decode()
print(raw, end="")
a = [s.split() for s in raw.splitlines()]
assert len(a) == 1520 and all(len(s) == 8 for s in a)
bad = sum(int(s[4]) for s in a)
assert all(s[4] == "0" for s in a if s[3] == "0")
assert (not bad and not v.returncode) or (bad and v.returncode == 2)
print("Rows", len(a), "mismatches", bad, file=sys.stderr)

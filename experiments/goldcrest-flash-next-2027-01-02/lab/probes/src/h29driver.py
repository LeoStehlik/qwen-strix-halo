#!/usr/bin/python3 -ISB
"""Time the sixteen HC combinations against the same seed. Require identical outputs at each width."""

from pathlib import Path
import subprocess as sp, statistics as st, sys, hashlib

q = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("h29")
ref = Path("ref")
for order in [list(range(16)), list(reversed(range(16)))]:
    for idx in order:
        r = sp.run([q, "check" if ref.exists() else "record", ref, str(idx)], stdout=sp.PIPE, text=True)
        vals = [
            (int(l.split()[0]), st.median(map(float, l.split()[1:])))
            for l in r.stdout.strip().splitlines()
            if l and l[0].isdigit()
        ]
        print("mode", idx, "rc", r.returncode, " ".join("%.2f" % b for a, b in sorted(vals)), flush=True)
        if r.returncode or [i for i, v in sorted(vals)] != list(range(1, 9)):
            raise RuntimeError("invalid HC output")
print("sha256", hashlib.sha256(ref.read_bytes()).hexdigest())

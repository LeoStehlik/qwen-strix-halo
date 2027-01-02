from pathlib import Path
import itertools, subprocess as sp, statistics as st, os, sys, hashlib

q = Path(os.environ["N"]) / "out" / sys.argv[1]
env = dict(os.environ, STRATA_TSUM="1", STRATA_GR_Q8_PFS="1", STRATA_QFUSE="1", STRATA_QFUSE_HC_LOCAL="1")
checks = list(range(7)) + [-4, -2, -1, -8]
for p in range(2):
    for dn in checks[:: 1 if p % 2 == 0 else -1]:
        e = dict(env, GC_DOWN_H=str(dn), GC_HC_UP="1")
        if dn in (-4, -2, -1):
            e.update(STRATA_GR_DOWN_RPW=str(-dn))
        if dn == -8:
            e.update(STRATA_GR_Q8_PFS="0")
        v = sp.run([q, "check" if Path("ref").exists() else "record", "ref"], env=e, stdout=sp.PIPE, text=True)
        vals = [
            (int(l.split()[0]), st.median(map(float, l.split()[1:])))
            for l in v.stdout.strip().splitlines()
            if l and l[0].isdigit()
        ]
        print("mode", dn, "rc", v.returncode, " ".join("%.2f" % b for a, b in sorted(vals)), flush=True)
if Path("ref").exists():
    print("sha256", hashlib.sha256(Path("ref").read_bytes()).hexdigest())

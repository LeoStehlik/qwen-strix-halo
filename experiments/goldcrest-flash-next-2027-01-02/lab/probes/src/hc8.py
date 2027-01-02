from pathlib import Path
import itertools, subprocess as sp, statistics as st, os, sys, hashlib

q = Path(os.environ["N"]) / "out" / sys.argv[1]
env = dict(os.environ, STRATA_TSUM="1", STRATA_GR_Q8_PFS="1", STRATA_QFUSE="1", STRATA_QFUSE_HC_LOCAL="1")
checks = list(itertools.product([0, 1], [0, 1]))
for p in range(3):
    for dn, up in checks[:: 1 if p % 2 == 0 else -1]:
        e = dict(env, GC_HC_DOWN=str(dn), GC_HC_UP=str(up))
        v = sp.run([q, "check" if Path("ref").exists() else "record", "ref"], env=e, stdout=sp.PIPE, text=True)
        vals = [
            (int(l.split()[0]), st.median(map(float, l.split()[1:])))
            for l in v.stdout.strip().splitlines()
            if l and l[0].isdigit()
        ]
        print(
            "down", dn, "up", up, "rc", v.returncode, " ".join("%.2f" % b for a, b in sorted(vals)), flush=True
        )
        if v.returncode and not vals:
            break
if Path("ref").exists():
    print("sha256", hashlib.sha256(Path("ref").read_bytes()).hexdigest())

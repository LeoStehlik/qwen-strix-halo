from pathlib import Path
import itertools, subprocess as sp, statistics as st, os, sys, hashlib

q = Path(os.environ["N"]) / "out" / sys.argv[1]
env = dict(os.environ, STRATA_TSUM="1", STRATA_GR_Q8_PFS="1", STRATA_QFUSE="1", STRATA_QFUSE_HC_LOCAL="1")
for r, g in [(0, 1), *itertools.product([1, 2, 4], [1, 2, 4, 8]), (0, 1)]:
    e = dict(env, STRATA_GR_Q32_G=str(g))
    if r:
        e.update(STRATA_GR_DOWN_RPW=str(r))
    v = sp.run([q, "check" if Path("ref").exists() else "record", "ref"], env=e, stdout=sp.PIPE, text=True)
    vals = [
        (int(l.split()[0]), st.median(map(float, l.split()[1:])))
        for l in v.stdout.strip().splitlines()
        if l and l[0].isdigit()
    ]
    print("rpw", r, "group", g, "rc", v.returncode, " ".join("%.2f" % b for a, b in sorted(vals)), flush=True)
    if v.returncode and not vals:
        break
if Path("ref").exists():
    print("sha256", hashlib.sha256(Path("ref").read_bytes()).hexdigest())

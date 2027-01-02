from diag import *
import re


def calc(src):
    root = Path("runs") / src
    ref = load(Path("runs/dtaps"))["h"][:, 5:12]
    dtype = np.dtype([("t", "<i4", 7), ("p", "<f4", 7)])
    full = None
    p = None
    for d in sorted(root.glob("*-*")):
        if not (d / "results").exists():
            continue
        rows = np.fromfile(d / "results", dtype)
        if len(rows) != len(ref):
            continue
        time = re.findall(r"([\d.]+) ms_gpu/rd", (d / "err").read_text())
        if not time:
            continue
        if full is None:
            full = rows
        if d.name.endswith("001") and p is None:
            p = rows
        base = full if d.name.endswith("000") else p
        t = rows["t"]
        diff = t != ref
        print(
            d.name,
            time[0],
            hashlib.sha256(rows.tobytes()).hexdigest()[:10],
            int(diff.sum()),
            int(diff[:, 0].sum()),
            int((t != base["t"]).sum()),
            int((rows["p"] != base["p"]).sum()),
            "sums",
            np.sum(np.cumprod(rows["p"], axis=1)).round(2),
        )


for arg in sys.argv[1:]:
    calc(arg)

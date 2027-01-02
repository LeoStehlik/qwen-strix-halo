"""Estimate the value of per-case calibration using only already accepted token counts."""

import collections, csv, gzip, numpy as np, subprocess as sp, sys


def main(data, exe):
    rows = []
    with gzip.open(data, "rt", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append([float(row[k]) for k in ("hits", "p1", "p2", "p3", "p4", "p5", "p6", "p7")])
    sweep = sp.run([exe], input=np.array(rows, "f8").tobytes(), stdout=sp.PIPE, check=True)
    records = [list(map(float, l.split())) for l in sweep.stdout.splitlines()]
    print("prior odds scale, prior weight, decay, groups, future, price decay, train, held, overall")

    def report(k, subset):
        best = max(subset, key=lambda t: t[6])
        g = [r for r in subset if r[6] >= best[6] - 0.05]
        print(k, *best, "nearby", len(g), round(float(np.mean([r[7] for r in g])), 5))

    report("control", [r for r in records if r[:6] == [2.0, 0.0, 0.94, 1.0, 0.0, 0.94]])
    report("no update", [r for r in records if r[1] == 0 and r[4] == 0])
    report("lookahead", [r for r in records if r[1] == 0 and r[4] != 0])
    for b in (1, 2, 3, 4, 7):
        report("online" + str(b), [r for r in records if r[1] and r[3] == b])


if __name__ == "__main__":
    main(*sys.argv[1:])

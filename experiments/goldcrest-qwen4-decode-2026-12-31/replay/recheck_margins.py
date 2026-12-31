import json
from pathlib import Path

from run import tok
from traces import tracefile

r = json.load(open("deliver/margins.json"))
q = (
    json.load(open("deliver/local.jsonl"))
    if False
    else [json.loads(l) for l in open("deliver/local.jsonl")]
)
samples = {}
matched = {}
for m in ("ar", "mtp", "df8"):
    f = Path("runs/margins") / (m + "-m-dump")
    x = tracefile(f)
    y = tracefile(Path("runs/gold1") / (m + "-A"))
    cases = {}
    for data in map(json.loads, (f / "data.jsonl").read_text().splitlines()):
        if data["case"] == "warmup":
            continue
        k = data["case"]
        n = data["inputs"]
        cases[k] = dict(ids=data["ids"], answer=data["text"])
        if n not in y:
            continue

        def route(l):
            return [(t["width"], t["a"], t["pos"]) for t in l]

        X = route(x[n])
        Y = route(y[n])
        pos = next((i for i in range(min(len(X), len(Y))) if X[i] != Y[i]), None)
        if pos is None:
            assert X == Y
        if pos is not None:
            print("DIFFERENT", m, k, pos, X[pos], Y[pos])
        matched[(m, k)] = n if pos is None else X[pos][2] + 1
    samples[m] = cases
Path("deliver/outputs.json").write_text(
    json.dumps(samples, ensure_ascii=False, indent=2) + "\n"
)
for z in r:
    if "scores" not in z:
        continue
    if z["case"].startswith("check"):
        continue
    k = z["case"]
    for j, s in enumerate(("left", "right")):
        arm = z[s]
        stage = next(a for a in q if a["run"] == arm + "-A" and a["case"] == k)
        lhs = next(a for a in q if a["run"] == arm + "-m-dump" and a["case"] == k)
        n = stage["n"]
        m = matched[arm, k]
        if m != n and m <= z["history"]:
            print("WARNING", k, arm, z["history"], m)
        sc = z["scores"][j]
        assert sc["top"][0][0] == samples[arm][k]["ids"][z["prefix"]]
    print(
        z["left"],
        z["right"],
        k,
        z["prefix"] + 1,
        [tok.decode([x["top"][0][0]]) for x in z["scores"]],
    )
alts = sorted(
    set(t[0] for z in r if "scores" in z for s in z["scores"] for t in s["top"])
)
Path("deliver/tokens.json").write_text(
    json.dumps({str(t): tok.decode([t]) for t in alts}, ensure_ascii=False, indent=2)
    + "\n"
)

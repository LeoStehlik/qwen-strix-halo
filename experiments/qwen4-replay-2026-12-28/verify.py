"""Recompute reply agreement and worker prefill timings from the three recordings."""

import json
from pathlib import Path
from statistics import median

DATA = Path(__file__).resolve().parent
OLD = "d71f9a5952a5189046d24ea5f4d9a9212bd3afaa38c2c4d2a670e1020f18702d"
NEW = "d5e10b15eff38c6ff08f379e5333a7f301a32d53070c76b5bf9e31b9358d1ac4"
FIELDS = ("ans", "lp", "fp32_sha256")


def require(ok, label):
    if not ok:
        raise ValueError(label)


def read(stem):
    return json.loads((DATA / (stem + ".json")).read_text())


def trial(stem, n, old_matches):
    data = read(stem)
    refs = [r["cold"] for r in data["released"]["rows"]]
    require(len(refs) == n and all(r["ans"] and len(r["fp32_sha256"]) == 64 for r in refs), stem)
    costs = {}
    for name in ["released", "preview", "timing"] if stem == "release" else ["released", "preview"]:
        group = data[name]
        rows = group["rows"]
        require(group["sha256"] == (OLD if name == "released" else NEW) and len(rows) == n, name)
        columns = FIELDS[:2] if name == "timing" else FIELDS
        for row, ref in zip(rows, refs):
            require(
                all(
                    row[k]["ms"] >= 0 and 0 <= row[k]["reuse"] <= row[k]["n"]
                    for k in ("cold", "repeat", "prime")
                ),
                name,
            )
            require(
                all(
                    row[k][f] == ref[f] for k in ("cold", "repeat") for f in ("n", "cap", "prompt")
                ),
                "prompt",
            )
            require(
                row["cold"]["reuse"] == 0 and all(row["cold"][f] == ref[f] for f in columns), "cold"
            )
        matches = [sum(r["repeat"][f] == ref[f] for r, ref in zip(rows, refs)) for f in columns]
        expected = [old_matches, 0, 0] if name == "released" else [n] * len(columns)
        require(matches == expected, (name, matches))
        total = round(sum(r["prime"]["ms"] + r["repeat"]["ms"] for r in rows), 1)
        full = sum(r["repeat"]["reuse"] == 0 for r in rows)
        cold, repeat = (median(r[k]["ms"] for r in rows) for k in ("cold", "repeat"))
        costs[name] = (cold, repeat, total, full)
        print(
            stem, name, "matches", matches, "ms (cold, repeat, combined), full rereads", costs[name]
        )
    if stem == "release":
        require(sum(len(r["ans"]) for r in refs) == 141, "reference IDs")
        require(
            costs
            == {
                "released": (980.3, 157.4, 20879.9, 0),
                "preview": (1190.0, 148.9, 24829.0, 3),
                "timing": (1106.6, 149.3, 24853.7, 3),
            },
            "timings",
        )
        print(
            "Combined cost change %+.2f%%"
            % (100 * (costs["preview"][2] / costs["released"][2] - 1))
        )
    return refs


def boundary():
    runs = read("boundary")
    require(len({r["in_sha"] for d in runs.values() for r in d["records"]}) == 1, "one prompt")
    for k in ("q4v4", "q4target2", "q4limitdef", "q4limit0"):
        d = runs[k]
        require(d["worker"] == OLD, "previous worker")
        seq = d["records"]
        by_tail = {r["inputs"] - r["reused"]: r for r in seq if r["reused"]}
        require(len(by_tail) == 3 and all(r["inputs"] == 4097 for r in seq), k)
        require(
            [by_tail[n]["numeric"] for n in (16, 17, 129)]
            == (["86" if k == "q4limit0" else "47", "86", "86"]),
            k,
        )
        require(all(r["score_sha"] != seq[0]["score_sha"] for r in by_tail.values()), k)
    first, second = (runs[k]["records"] for k in ("flash2", "flash22"))
    require(
        len(first) == len(second) == 5 and runs["flash2"]["worker"] != runs["flash22"]["worker"],
        "Flash controls",
    )
    require(
        len({r["score_sha"] for r in first}) == 4 and len({r["out_sha"] for r in first}) == 1,
        "Flash scores",
    )
    for a, b in zip(first, second, strict=True):
        require(a == b and a["generated"] == 5, "Flash pair")
    print(
        "Qwen4 changed with 16 fresh rows. Flash-Next had 1 output and 4 first-score vectors on both builds."
    )


def main():
    boundary()
    refs = trial("release", 17, 10)
    trial("release-variation", 10, 6)
    p = read("parked")
    require(p["sha256"] == NEW and len(p["rows"]) == 12, "parking")
    hits, miss = [], []
    for i, j in zip([2, 3, 6, 7, 10, 11], [0, 3, 8, 12, 7, 10]):
        record = p["rows"][i]
        require(
            all(record[k] == refs[j][k] for k in (*FIELDS, "n", "prompt", "cap")), ("return", i)
        )
        (hits if record["reuse"] else miss).append(record["ms"])
    require(len(hits) == 5 and median(hits) == 204.6 and miss == [818.6], "return timings")
    print("All 6 returns agree. Hit median", median(hits), "ms. Full read", miss[0], "ms.")


if __name__ == "__main__":
    main()

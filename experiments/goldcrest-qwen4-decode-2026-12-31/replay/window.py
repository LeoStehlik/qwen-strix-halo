"""Reconcile per-window activity, the native traces and both token streams."""

import gzip
import json
import sys
from pathlib import Path

from run import digest, inputs, tok
from traces import tracefile


def make(key):
    v = {}
    for p in sorted(Path("runs").glob("width*/" + f"*-{key}-*-fixed*")):
        if not p.is_dir() or p.name.split("-")[1] != key:
            continue
        gc = not p.name.startswith("u")
        w = int(p.name[-1])
        d = json.loads(
            gzip.decompress(
                (Path("deliver/controlled") / (p.name + ".json.gz")).read_bytes()
            )
        )
        assert d["run"] == p.name
        scopes = {r["case"]: r["windows"][0]["width"] for r in d["cases"]}
        ts = tracefile(p) if gc else None
        for r in list(map(json.loads, (p / "data.jsonl").read_text().splitlines()))[1:]:
            c = r["case"]
            assert inputs[c] and digest(inputs[c]) == r["prompt_hash"]
            row = v.setdefault(
                (w, c), dict(width=w, case=c, block=key, input_sha256=r["prompt_hash"])
            )
            out = tok.encode(r["text"], parse_special=True)
            assert (
                r["inputs"] == len(inputs[c])
                and not r["cached"]
                and tok.decode(out) == r["text"]
                and r["prompt_hash"] == row["input_sha256"]
            )
            if gc:
                assert "g" not in row
                t = ts[r["inputs"]][0]
                assert out == r["ids"] and t["width"] == scopes[c]
                row["g"] = dict(
                    run=p.name,
                    observed=t["width"],
                    accepted=t["a"],
                    lookup=t["lookup"],
                    ids=out,
                    text=r["text"],
                    proposals=t["draft"],
                )
            else:
                assert "u" not in row
                assert len(out) == r["output_tokens"]
                t = r["gufo_times"]
                row["u"] = dict(
                    run=p.name,
                    observed=scopes[c],
                    accepted=t["draft_n_accepted"],
                    rounds=t["draft_rounds"],
                    ids=out,
                    text=r["text"],
                )
    return [r for k, r in sorted(v.items())]


if __name__ == "__main__":
    rows = []
    for q in sys.argv[1:]:
        rows.extend(make(q))
    assert rows
    Path("deliver/matched.json").write_text(json.dumps(rows, indent=2) + "\n")

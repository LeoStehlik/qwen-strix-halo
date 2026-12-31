import hashlib
import json
import os
from pathlib import Path

src = Path(os.environ["SRC"]) / "docs/bench-results/2026-12-30-goldcrest-qwen4"
rows = [
    r
    for f in ["reads", "replay"]
    for r in map(json.loads, (src / (f + ".jsonl")).read_text().splitlines())
    if r["worker"] == "2026.12.5" and r["reuse"] == 0
]
inputs = json.loads(Path("deliver/cold-inputs.json").read_text())
for i, n in enumerate([1031, 4096, 8192, 32768, 32768, 32768]):
    a = [r for r in rows if r["name"] == f"p{i}-{n}" and "run" in r]
    digest = hashlib.sha256
    v = list(map(int, (Path("wideids") / (str(n) + ".ids")).read_text().split(",")))
    assert len(a) == 2 and all(
        r["prompt"] == digest(str(v).encode()).hexdigest() and r["ids"] == a[0]["ids"]
        for r in a
    ), (a, n)
    key = f"paper{i}"
    inputs[key] = dict(
        source="reads.jsonl",
        digest=a[0]["prompt"],
        n=n,
        expected=a[0]["ids"],
        matched=2,
        tokens=digest(" ".join(map(str, v)).encode()).hexdigest(),
    )
    (Path("held") / (key + ".ids")).write_text(" ".join(map(str, v)) + "\n")
p = Path("deliver")
(p / "cold-inputs.json").write_text(json.dumps(inputs, indent=2) + "\n")
(p / "reference.json").write_text(
    json.dumps(
        [
            r
            for r in rows
            if ("run" in r and r["n"] == 32768) or ("seq" in r and r["n"] == 131072)
        ],
        indent=2,
    )
    + "\n"
)

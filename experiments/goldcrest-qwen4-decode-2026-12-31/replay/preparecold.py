import hashlib
import json
import os
from pathlib import Path

P = Path(os.environ["SRC"]) / "docs/bench-results/2026-12-30-goldcrest-qwen4"
out = {}
for n, name in [(32768, "reads"), (131072, "replay")]:
    ds = [
        a
        for a in map(json.loads, (P / (name + ".jsonl")).read_text().splitlines())
        if a["worker"] == "2026.12.5" and a["n"] == n and a["reuse"] == 0
    ]
    ids = list(map(int, (Path("wideids") / (str(n) + ".ids")).read_text().split(",")))
    digest = hashlib.sha256(str(ids).encode()).hexdigest()
    assert len(ids) == n and ds and digest == ds[0]["prompt"]
    key = f"exact{n}"
    out[key] = dict(
        source=name + ".jsonl",
        digest=digest,
        n=n,
        expected=ds[0]["ids"],
        matched=sum(a["prompt"] == digest for a in ds),
        tokens=hashlib.sha256(" ".join(map(str, ids)).encode()).hexdigest(),
    )
    (Path("held") / (key + ".ids")).write_text(" ".join(map(str, ids)) + "\n")
print(out)
Path("deliver/cold-inputs.json").write_text(json.dumps(out, indent=2) + "\n")

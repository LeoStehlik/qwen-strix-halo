"""Generate random labels for all full responses on public speed prompts."""

import json
import secrets
from pathlib import Path

source = Path("runs/complete6")
out = Path("scoring")
out.mkdir(exist_ok=True)
assert not (out / "map").exists()
group = []
cases = {}
for p in source.glob("*/data.jsonl"):
    data = list(map(json.loads, p.read_text().splitlines()))[1:]
    assert len(data) == 6
    for r in data:
        tag = ("cpp" if "code" in r["case"] else "prose") + "-" + secrets.token_hex(4)
        body = r["text"].removesuffix("<|im_end|>").removesuffix("<|endoftext|>")
        group.append((tag, body))
        cases[tag] = dict(case=r["case"], run=p.parent.name, stop=r["done"][5])
assert len(group) == len(cases) == 18
for tag, text in sorted(group):
    (out / (tag + (".hpp" if tag.startswith("cpp") else ".txt"))).write_text(text)
(out / "map").write_text(json.dumps(cases, indent=2))

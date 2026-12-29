"""Recreate and validate the GEN lines for one original or prototype worker."""

import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("prompts", type=Path, help="directory created by prompts.py")
    parser.add_argument(
        "run", choices=sorted(json.loads(Path(__file__).with_name("runs.json").read_text()))
    )
    a = parser.parse_args()
    pairs = a.checkout / "docs/bench-results/2026-12-28-qwen4-order/pairs.jsonl"
    fixed = {r["name"]: r for r in map(json.loads, pairs.read_text().splitlines())}
    data = Path(__file__).with_name("strata.jsonl").read_text().splitlines()
    chosen = [r for r in map(json.loads, data) if r["run"] == a.run]
    commands = []
    for r in chosen:
        label = r["name"]
        if label == "spacer":
            ids = [111, 21, 32, 14]
        elif (label.startswith("p") and label[1].isdigit()) or label.startswith("source-"):
            length = label.split("-")[1]
            ids = list(map(int, (a.prompts / f"{length}.ids").read_text().split(",")))
        else:
            ids = fixed[label.rsplit("-", 1)[0]]["ids"]
        ids = ids[: r["n"]]
        if len(ids) != r["n"] or hashlib.sha256(str(ids).encode()).hexdigest() != r["prompt"]:
            raise ValueError(f"{label} would use different input")
        cmd = ["GEN", str(r["cap"]), r["opts"], ",".join(map(str, ids))]
        commands.append(" ".join(s for s in cmd if s))
    if not commands:
        raise ValueError(a.run)
    print("\n".join(commands))


if __name__ == "__main__":
    main()

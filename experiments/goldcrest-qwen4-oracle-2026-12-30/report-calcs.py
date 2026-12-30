"""One-line comparison for each controlled output category."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prefixes import build, controls, labels
from stats import load, rate

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    data = load(sys.argv[1] if len(sys.argv) > 1 else HERE / "rounds.jsonl")
    info = build(data)
    for key in controls:
        if key not in info["pooled"]:
            continue
        g = info["pooled"][key]
        choices = []
        for c in labels:
            n = c + "-" + key
            if n not in data:
                continue
            r = rate([data[n]])
            h = info["runs"][n]["all_sources"]
            choices.append(
                f"{labels[c]} {r['tps']:.1f} ({h['zero']['rate']:.1%} empty)"
            )
        print(key, round(g["tps"], 1), "tok/s", ", ".join(choices))

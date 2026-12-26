"""Reproduce the 22 December Yukon comparison with standard-library Python."""
import json
from math import isclose
from pathlib import Path
from statistics import mean

data = json.loads(Path(__file__).with_name("timings.json").read_text())
rows = data["pairs"]
if len(rows) != 3 or len({p["prompt_sha256"] for p in rows}) != 3:
    raise ValueError("Expected three different paired prompts")


def times(who, phase):
    return [p[f"{who}_{phase}_seconds_per_token"] for p in rows]


def compare(observed, expected):
    if not isclose(observed, expected, rel_tol=1e-10):
        raise ValueError((observed, expected))


scores = []
for r in rows:
    a, b, c, d = (r[f"{side}_{phase}_seconds_per_token"]
                  for side in ("control", "candidate") for phase in ("prefill", "decode"))
    score = (a / c) ** 0.25 * (b / d) ** 0.75
    scores.append(score)
    print(f"Pair {r['pair']}: decode {1/b:.2f} -> {1/d:.2f}, prefill {1/a:.1f} -> {1/c:.1f}, "
          f"decode time {128*d:.6f}s, score {score:.5f}")
for phase in ("prefill", "decode"):
    a, b = times("control", phase), times("candidate", phase)
    per_pair = mean(x / y for x, y in zip(a, b))
    compare(per_pair, data["details"][phase + "_speedup"])
    print(f"{phase}: pooled {1/mean(a):.3f} -> {1/mean(b):.3f} tok/s, "
          f"{sum(a)/sum(b):.4f}x, mean of ratios {per_pair:.4f}x")
d = times("candidate", "decode")
compare(mean(scores), data["officialScore"])
compare(round(1 / mean(d), 1), 590.0)
print(f"Candidate 384 tokens in {128*sum(d):.6f}s. First pair took {d[0]/sum(d):.2%}.")
print(f"Arithmetic mean of three rates {mean(1/t for t in d):.2f} tok/s")
print(f"Score {mean(scores):.7f}, uplift {(mean(scores)-1)*100:.1f}%")

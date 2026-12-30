"""What can an external drafter afford? Standard library, no model required."""

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stats import breakeven, predicted

HERE = Path(__file__).resolve().parent


def result(t, ms, p, cost, target):
    advance = sum(p**i for i in range(t))
    return {
        "width": t,
        "mean_ms": ms,
        "gain": advance,
        "rate": predicted(t, ms, p, cost),
        "remaining_ms": 1000 * advance / target - ms,
        "minimum": breakeven(t, ms, target, cost),
    }


def format_probability(p):
    return "    -  " if p is None else f"{100 * p:6.2f}%"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--hit",
        type=float,
        default=90,
        help="conditional probability of each next prediction being right, in percent",
    )
    parser.add_argument(
        "--round-ms",
        type=float,
        default=4,
        help="fixed extra time per speculative round",
    )
    parser.add_argument(
        "--token-ms",
        type=float,
        default=0,
        help="extra time per candidate in a sequential draft",
    )
    parser.add_argument("--goal", type=float, default=100, help="target tok/s")
    parser.add_argument(
        "--extra", action="store_true", help="also show separate lab build if present"
    )
    args = parser.parse_args()
    if not (
        0 <= args.hit <= 100
        and 0 <= args.round_ms < math.inf
        and 0 <= args.token_ms < math.inf
        and 0 < args.goal < math.inf
    ):
        parser.error(
            "Use a percentage [0,100], non-negative times and a positive rate."
        )
    sm = json.loads((HERE / "summary.json").read_text())
    print(
        "Independent next-token guesses with constant probability. Times in ms, goal in tok/s."
    )
    print(
        "Fixed draft cost",
        args.round_ms,
        "per batch plus",
        args.token_ms,
        "per proposal. Hit rate",
        args.hit,
        "%. Goal",
        args.goal,
    )
    print(
        "One row is Qwen4. The others are draft positions. Gain is expected tokens committed per round."
    )
    print("Build   rows  verify  draft  gain   tok/s    budget  min hit")
    rows = sm["by_condition"]
    widths = {
        v["width"]: v["mean_ms"]
        for k, v in sm["sweeps"].items()
        if k.startswith("cycle") or v["width"] > 8
    }
    for t in (7, 8, 16):
        if "ideal" + str(t) in rows:
            widths[t] = rows["ideal" + str(t)]["mean"]
    cases = [("normal", t, ms) for t, ms in sorted(widths.items()) if t > 1]
    if args.extra:
        cases += [
            ("lab", int(k[4:]), v["mean"])
            for k, v in rows.items()
            if k.startswith("plus") and k[4:].isdigit() and v["actual_runs"] == 4
        ]
    for build, t, ms in cases:
        cost = args.round_ms + (t - 1) * args.token_ms
        r = result(t, ms, args.hit / 100, cost, args.goal)
        print(
            f"{build:6}  {t:4} {ms:7.2f} {cost:6.2f} {r['gain']:5.2f} {r['rate']:7.1f} {r['remaining_ms']:9.2f}  {format_probability(r['minimum'])}"
        )
    print(
        "Budget = total drafting time allowed per round for that goal. A negative budget calls for faster verification."
    )
    print(
        "Minimum hit includes your chosen draft cost. A dash means even perfect proposals miss the goal."
    )
    print(
        "Release measured MTP including its own draft cost",
        round(rows["mtp"]["tps"], 1),
        "tok/s. The rest are projections.",
    )


if __name__ == "__main__":
    main()

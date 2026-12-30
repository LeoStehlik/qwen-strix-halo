"""Price the measured escape decisions with your drafter's fixed and marginal costs."""

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from escape import hardware
from stats import load

HERE = Path(__file__).resolve().parent


def price(row, fixed, marginal):
    available = row["saved_verification_ms"] + fixed * row["fewer_rounds"]
    count = row["extra_proposals"]
    return {
        "saved_ms": available - marginal * count,
        "max_ms_per_extra_guess": available / count if count > 0 else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--round-ms", type=float, default=0, help="fixed cost to prepare each block"
    )
    parser.add_argument(
        "--token-ms", type=float, default=0, help="cost for every guess, correct or not"
    )
    opt = parser.parse_args()
    if not all(0 <= cost < math.inf for cost in (opt.round_ms, opt.token_ms)):
        parser.error("Use finite, non-negative costs.")
    measured = hardware(load(HERE / "rounds.jsonl"))
    print(f"Cost model in ms = {opt.round_ms:g} per round + {opt.token_ms:g} per guess")
    print(
        "Start     Fewer rounds  Extra guesses  GPU saved  Net saved  Break-even per extra guess"
    )
    rows = [(str(p["start"]), p["probe_cost"]) for p in measured["phases"]]
    rows.extend(
        [
            ("1-8", measured["probe_cost_stuck"]),
            ("All ten", measured["probe_cost_all"]),
            ("Shifted", measured["probe_cost_shifted"]),
        ]
    )
    for start, r in rows:
        result = price(r, opt.round_ms, opt.token_ms)
        limit = result["max_ms_per_extra_guess"]
        label = "no probe" if limit is None else f"{limit:.3f}"
        print(
            f"{start:9} {r['fewer_rounds']:12d} {r['extra_proposals']:14d} "
            f"{r['saved_verification_ms']:10.2f} {result['saved_ms']:10.2f}  {label}"
        )
    print(
        "Positive = probe saves time. Starts 9 and 10 used identical schedules in both arms."
    )
    print(
        "Shifted pools four further prompts. Each mistake moved by up to two positions."
    )


if __name__ == "__main__":
    main()

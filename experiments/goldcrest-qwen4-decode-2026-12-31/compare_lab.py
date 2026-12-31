"""Recompute the paired comparison directly from a fresh unprofiled GPU run."""

import argparse
import json
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path[:0] = [str(here), str(here / "replay")]
import decode_compare
import report
import rounds

import export


def compare(where):
    if not __debug__:
        raise RuntimeError("Run without -O to keep the record checks enabled.")
    plans = {
        "contender": ("paired-order.txt", report.six),
        "fresh": ("fresh-order.txt", report.probes),
        "panel2": ("refined-order.txt", report.six),
    }
    if where.name not in plans:
        raise ValueError(f"Use one of these run directories: {', '.join(plans)}")
    order, prompts = plans[where.name]
    wanted = (here / order).read_text().split()
    if len(set(wanted)) != len(wanted):
        raise ValueError("The launch list has duplicates.")
    present = {p.parent.name for p in where.glob("*/data.jsonl")}
    if set(wanted) != present:
        raise ValueError(
            f"Missing workers {sorted(set(wanted) - present)}, unexpected {sorted(present - set(wanted))}"
        )
    expected = {
        (x["run"], x["case"]): (x["input_sha256"], x["n"])
        for x in report.lines("local.jsonl")
        if x["batch"] == where.name
    }
    rows = {}
    for run in wanted:
        records = list(export.cases(where / run))
        actual = [r["case"] for r in records]
        if len(actual) != len(prompts) or set(actual) != set(prompts):
            raise ValueError(f"Incomplete or duplicated case list for {run}: {actual}")
        for r in records:
            key = run, r["case"]
            assert r["rounds"] == len(r["round_us"]) == len(r["widths"])
            assert (
                r["n"] > 0
                and r["decode_s"] > 0
                and (r["input_sha256"], r["n"]) == expected[key]
            )
            rows[key] = r
    result = dict(pairs=decode_compare.collate(list(rows.values()), order, prompts))
    if prompts == report.six:
        result["rounds"] = rounds.analyse(rows, order)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "folder", type=Path, help="runs/contender, runs/fresh, or runs/panel2"
    )
    print(json.dumps(compare(p.parse_args().folder.resolve()), indent=2))

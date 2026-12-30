"""Matched MTP replay controls, with both orderings and every slow window included."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prefixes import labels
from stats import counted, load, rate

HERE = Path(__file__).resolve().parent

conditions = ["matched", "gated7", "fixed3", "fixed7", "ramp"]


def clock(runs):
    """Price all reported decode steps, including the first one and all its drafting."""
    tokens = sum(r["tokens"] for r in runs)
    decode = sum(r["decode_ms"] for r in runs)
    draft = sum(r["draft_ms"] * r["draft_rounds"] for r in runs)
    assert 0 < draft < decode
    return {
        "tokens_including_first": tokens,
        "worker_decode_ms": round(decode, 1),
        "worker_decode_tps": round(1000 * tokens / decode, 4),
        "reported_mtp_ms": round(draft, 3),
        "hypothetical_tps_subtracting_mtp": round(1000 * tokens / (decode - draft), 4),
        "process_seconds": round(sum(r["process_s"] for r in runs), 4),
    }


def pooled(runs):
    r = rate(runs)
    assert all(d["follow"] and d["mode"] == "mtp" for d in runs)
    times = [ms for d in runs for w, a, s, ms, y in counted(d)]
    return {
        "tok_per_s": round(r["tps"], 4),
        "ms": round(r["ms"], 4),
        "tokens": r["tokens"],
        "rounds": r["rounds"],
        "tokens_per_round": round(r["advance"], 5),
        "clock": clock(runs),
        "longest_ms": max(times),
        "over_100_ms": sum(x > 100 for x in times),
        "draft_ms_per_round": round(
            sum(d["draft_ms"] * d["draft_rounds"] for d in runs) / r["rounds"], 5
        ),
        "positions": sum(d["tokens"] for d in runs),
        "argmax_differences": sum(d["off_path"] for d in runs),
    }


def pair(first, second):
    assert (
        first["token_sha256"] == second["token_sha256"]
        and first["prompt_sha256"] == second["prompt_sha256"]
    )
    assert all(
        first[f] == second[f]
        for f in (
            "follow",
            "mode",
            "widths",
            "fixed_mtp",
            "ramp",
            "limit",
            "profile",
            "context",
            "keep_pages",
        )
    )

    def trace(trial):
        return [(w, a, s, y) for w, a, s, ms, y in counted(trial)]

    return {
        "first": pooled([first]),
        "second": pooled([second]),
        "both": pooled([first, second]),
        "same_widths_matches_sources": trace(first) == trace(second),
        "same_disagreement_count": first["off_path"] == second["off_path"],
    }


def build(data):
    results = {}
    for tag in conditions:
        aa = [data[c + "-" + tag] for c in labels]
        bb = [data[c + "-again-" + tag] for c in labels]
        results[tag] = {
            "first": pooled(aa),
            "second": pooled(bb),
            "both": pooled(aa + bb),
            "categories": {c: pair(a, b) for c, a, b in zip(labels, aa, bb)},
        }
    results["unforced"] = {}
    for label, mark in [("first", ""), ("second", "again-")]:
        up = results["unforced"][label] = {}
        for tag in ["mtp", "rampfree"]:
            runs = [data[c + "-" + mark + tag] for c in labels]
            assert all(not d["follow"] for d in runs)
            up[tag] = {
                "tok_per_s": round(rate(runs)["tps"], 4),
                "tokens": rate(runs)["tokens"],
                "rounds": rate(runs)["rounds"],
            }
        up["first_difference_zero_based"] = {}
        for c in labels:
            a, b = (data[c + "-" + mark + tag] for tag in ["mtp", "rampfree"])
            assert (
                a["prompt_sha256"] == b["prompt_sha256"] and a["tokens"] == b["tokens"]
            )
            assert (b["compared_to_mtp"] is None) == (
                a["token_sha256"] == b["token_sha256"]
            )
            if label == "second":
                assert (
                    a["keep_pages"] == b["keep_pages"] and a["context"] == b["context"]
                )
            up["first_difference_zero_based"][c] = b["compared_to_mtp"]
    # Independent requests can take the same path or leave it at different tokens.
    free = results["unforced"]
    identical = [
        c
        for c in labels
        if all(
            free[m]["first_difference_zero_based"][c] is None
            for m in ("first", "second")
        )
    ]
    free["same_output_categories"] = identical
    free["pooled"] = {}
    for tag in ("mtp", "rampfree"):
        rates = free["pooled"][tag] = {}
        for c in [*labels, "all", "same_outputs"]:
            names = (
                list(labels)
                if c == "all"
                else identical
                if c == "same_outputs"
                else [c]
            )
            if not names:
                continue
            all_runs = [
                data[name + "-" + mark + tag]
                for name in names
                for mark in ("", "again-")
            ]
            official = rate(all_runs)
            rates[c] = {
                "tokens": official["tokens"],
                "rounds": official["rounds"],
                "ms": round(official["ms"], 4),
                "tok_per_s": round(official["tps"], 4),
                "longest_ms": max(
                    ms for row in all_runs for w, k, s, ms, y in counted(row)
                ),
                "clock": clock(all_runs),
                "same_across_repeats": all(
                    x["token_sha256"] == y["token_sha256"]
                    for x, y in zip(all_runs[::2], all_runs[1::2])
                ),
            }
    return results


if __name__ == "__main__":
    print(
        json.dumps(
            build(load(sys.argv[1] if len(sys.argv) > 1 else HERE / "rounds.jsonl")),
            indent=2,
        )
    )

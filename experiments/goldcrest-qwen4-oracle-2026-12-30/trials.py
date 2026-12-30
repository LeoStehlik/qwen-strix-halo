"""Export one portable row per process. All rates are computed from the round records."""

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stats import load
from summarize import group_record


def export(data, stream):
    out = csv.writer(stream, lineterminator="\n")
    out.writerow(
        [
            "trial",
            "worker",
            "lookup_override",
            "observed_widths_rows",
            "top_choice_digest",
            "first_disagreement_index_zero_based",
            "mode",
            "held_text",
            "profiled",
            "context_limit",
            "input_tokens",
            "prefill_tokens",
            "prefill_ms",
            "prefill_tok_s",
            "first_ms",
            "decode_tokens_after_first",
            "decode_ms_after_first",
            "decode_tok_s",
            "rounds",
            "draft_tokens_offered",
            "accepted_including_tail",
            "accepted_used",
            "tokens_per_round",
            "draft_ms_per_round",
            "no_offer",
            "first_rejected",
            "prefix_lookup_rounds",
            "slowest_round_ms",
            "first_difference_index_zero_based",
            "changed_argmax_positions",
            "target_positions",
            "end_reason",
        ]
    )
    for name, row in data.items():
        a = group_record([row])
        variant = (
            "ramp"
            if row["ramp"]
            else ("128" if row["ultra"] else ("64" if row["extra"] else "release"))
        )
        out.writerow(
            [
                name,
                variant,
                row["lookup_cap"] or "",
                " ".join(map(str, sorted({w for w, a, s, ms in row["rounds"]}))),
                row.get("model_argmax_sha256"),
                row.get("first_disagreement"),
                row["mode"],
                int(row["follow"]),
                int(row["profile"]),
                row["context"],
                row["inputs"],
                row["prefill_n"],
                row["prefill_ms"],
                round(1000 * row["prefill_n"] / row["prefill_ms"], 3),
                row["first_ms"],
                a["tokens"],
                round(a["ms"], 5),
                round(a["tps"], 4),
                a["rounds"],
                a["offered"],
                a["accepted"],
                a["used_accepted"],
                round(a["advance"], 5),
                round(a["draft_ms_per_round"], 5),
                a["without_offer"],
                a["empty_prefix"],
                a["suffix_rounds"],
                a["peak_ms"],
                row["first_difference"],
                row["off_path"],
                row["tokens"],
                row["stop"],
            ]
        )


if __name__ == "__main__":
    export(
        load(
            Path(sys.argv[1])
            if len(sys.argv) > 1
            else Path(__file__).with_name("rounds.jsonl")
        ),
        sys.stdout,
    )

"""Visual comparison of matched paths. The table contains every underlying count."""

import json
from html import escape
from pathlib import Path


def chart(p, repeated):
    fg = "#f0f7ff"
    ink = "#13202b"
    muted = "#b3c9d8"
    red = "#ff8c76"
    gold = "#ffd05c"
    cyan = "#69d6df"
    bars = [red, "#da974d", "#f0b857", gold, "#bdd8a7", "#86d2bd", cyan]
    rows = list(p["types"].items())
    desc = "Distribution of accepted prefix lengths for six real MTP guesses. Each row represents a separate output category."
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="760" viewBox="0 0 1180 760" role="img" aria-labelledby="title description">',
        '<title id="title">How many of six guesses did Qwen4 accept?</title>',
        f'<desc id="description">{desc}</desc>',
        f'<rect width="1180" height="760" rx="14" fill="{ink}"/>',
    ]

    def text(x, y, label, size=19, color=fg, heavy=False, anchor="start"):
        out.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="DejaVu Sans, sans-serif" font-weight="{700 if heavy else 400}" font-size="{size}" fill="{color}">{escape(str(label))}</text>'
        )

    def rect(x, y, w, h, col):
        out.append(
            f'<rect x="{x:.2f}" y="{y}" width="{w:.2f}" height="{h}" fill="{col}"/>'
        )

    text(46, 45, "GOLDCREST    /    MTP    /    STRIX HALO", 16, gold, True)
    text(1132, 45, "Qwen4 Q8_0    +    BF16 PLE", 16, muted, False, "end")
    text(44, 100, "How many of six guesses survived?", 39, fg, True)
    text(
        46,
        139,
        "A single mismatch discards the rest of the batch. Counts show fully observable rounds.",
        20,
        muted,
    )
    text(46, 193, "Accepted", 18, fg, True)
    for i, c in enumerate(bars):
        x = 223 + i * 113
        rect(x, 175, 20, 20, c)
        text(x + 31, 192, i, 17, fg, True)
    text(1132, 192, "Rounds", 17, muted, False, "end")
    for j, (k, name) in enumerate(rows):
        d = p["runs"][k + "-fixed7"]["all_sources"]
        h = d["histogram"]
        assert len(h) == 7
        n = d["observed"]
        y = 215 + 57 * j
        text(46, y + 24, name, 19, fg, True)
        x = 222
        for i, v in enumerate(h):
            span = v * 800 / n
            if span > 0:
                out.append(
                    f"<g><title>{name} · {i} accepted in {v} of {n} rounds</title>"
                )
                rect(x, y, span, 33, bars[i])
                if span > 12:
                    size = 16 if span > 21 else 12
                    text(
                        x + span / 2, y + 17 + size * 0.33, v, size, ink, True, "middle"
                    )
                out.append("</g>")
            x += span
        text(1130, y + 23, n, 19, muted, False, "end")
    rect(46, 455, 1085, 1, "#425566")
    text(46, 499, "Same text, two runs per setting", 23, fg, True)
    text(1129, 499, "Committed tokens per second", 18, muted, False, "end")
    for j, header in enumerate(
        ["Output", "Current", "7 + filters", "3 rows", "7 rows", "Adaptive"]
    ):
        text(
            [46, 410, 590, 760, 930, 1130][j],
            539,
            header,
            17,
            muted,
            False,
            "end" if j else "start",
        )
    for i, (k, name) in enumerate(rows):
        y = 574 + 32 * i
        text(46, y, name, 18, fg, True)
        rates = [
            repeated[tag]["categories"][k]["both"]["tok_per_s"]
            for tag in ("matched", "gated7", "fixed3", "fixed7", "ramp")
        ]
        for x, r in zip([410, 590, 760, 930, 1130], rates):
            text(x, y, f"{r:.1f}", 18, cyan if r == max(rates) else fg, True, "end")
    text(
        46,
        715,
        "Current and 7 + filters use confidence and lookup. Other columns use MTP alone. Adaptive uses 3 to 7 rows.",
        17,
        muted,
    )
    text(
        46,
        741,
        "One continuation per type. Histograms use the first run. Rates include real drafting and all timed rounds.",
        17,
        muted,
    )
    return "\n".join(out + ["</svg>"]) + "\n"


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    print(
        chart(
            json.loads((here / "prefixes.json").read_text()),
            json.loads((here / "repeats.json").read_text()),
        ),
        end="",
    )

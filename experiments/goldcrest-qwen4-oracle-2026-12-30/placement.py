"""Visualise the measured time cost of how errors are placed."""

import json
import sys
from html import escape
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stats import load

HERE = Path(__file__).resolve().parent


def chart(s, data):
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="784" viewBox="0 0 1180 784" role="img" aria-labelledby="name detail">',
        '<title id="name">Do smarter batch sizes beat better guesses?</title>',
        '<desc id="detail">Two placements of errors, a stronger fixed candidate and two adaptive policies using the weaker candidate. Rates pool four real GPU runs per condition with the text held fixed and no draft cost.</desc>',
    ]
    fg, blue, amber, light, bg, mute = (
        "#f4f8fc",
        "#6ed5de",
        "#ffcb56",
        "#c8d6e0",
        "#13202b",
        "#415467",
    )

    def rect(x, y, w, h, fill):
        lines.append(
            f'<rect x="{x:.2f}" y="{y}" width="{w:.2f}" height="{h}" rx="2" fill="{fill}"/>'
        )

    def text(x, y, txt, size=20, color=fg, bold=False, end=False):
        lines.append(
            f'<text font-family="DejaVu Sans, sans-serif" font-weight="{700 if bold else 400}" x="{x}" y="{y}" text-anchor="{"end" if end else "start"}" font-size="{size}" fill="{color}">{escape(str(txt))}</text>'
        )

    rect(0, 0, 1180, 784, bg)
    text(47, 45, "GOLDCREST    /    QWEN4    /    STRIX HALO", 16, amber, True)
    text(1130, 45, "Q8_0    +    BF16 PLE", 16, light, True, True)
    text(45, 103, "Can a weaker drafter win?", 42, fg, True)
    text(
        47,
        141,
        "We gave the fixed drafter nine more correct positions in each 512-token answer.",
        21,
        light,
    )
    text(47, 181, "WRONG POSITIONS IN ONE EXAMPLE", 15, light, True)
    for row, (kind, desc) in enumerate(
        [("spread", "Scattered"), ("burst", "Three bursts")]
    ):
        y = 207 + row * 42
        text(47, y + 17, desc, 18, fg, True)
        rect(221, y, 907, 21, mute)
        errors = data["code-pair" + kind + "-fixed"]["mutations"]
        kept = set(data["code-pair" + kind + "-better"]["mutations"])
        assert len(errors) == 51 and len(kept) == 42
        for e in errors:
            rect(
                221 + (e - 1) * 907 / 512,
                y,
                907 / 512,
                21,
                blue if e not in kept else amber,
            )
    rect(222, 292, 15, 15, amber)
    text(247, 305, "42 wrong for both", 16, light)
    rect(471, 292, 15, 15, blue)
    text(496, 305, "9 more errors for the weaker drafter", 16, light)
    text(1129, 305, "512 positions", 16, light, False, True)
    rect(47, 342, 1083, 1, mute)
    groups = s["by_condition"]
    cond = [
        ("better", "7 rows", "42 errors"),
        ("fixed", "7 rows", "51 errors"),
        ("reset5", "5 → 16", "51 errors"),
        ("reset2", "2 → 16", "51 errors"),
    ]
    allrates = [
        groups[f"pair{kind}-{tag}"]["tps"]
        for kind in ("burst", "spread")
        for tag, _, _ in cond
    ]
    scale = 331 / max(allrates)
    text(47, 389, "Policy", 21, fg, True)
    for loc, kind, title in [
        (318, "spread", "Scattered"),
        (753, "burst", "Three bursts"),
    ]:
        text(loc, 389, title, 21, fg, True)
        text(loc + 373, 389, "tok/s", 16, light, False, True)
        record = []
        for tag, _, _ in cond:
            v = groups[f"pair{kind}-{tag}"]
            assert v["actual_runs"] == 4 and v["tokens"] == 2048
            record.append(v["tps"])
        for j, (tag, name, wrong) in enumerate(cond):
            value = record[j]
            y = 418 + j * 57
            if kind == "spread":
                text(47, y + 23, name, 19, fg, True)
                text(154, y + 23, wrong, 17, light)
            col = amber if j == 0 else (mute if j == 1 else blue)
            rect(loc, y, value * scale, 34, col)
            text(
                loc + value * scale - 12,
                y + 23,
                f"{value:.1f}",
                18,
                fg if col == mute else bg,
                True,
                True,
            )
    rect(47, 650, 1083, 1, mute)
    text(
        47,
        690,
        "Adaptive policies reset on a miss, then grow after a clean round. Seven rows include six guesses.",
        18,
        fg,
    )
    text(
        47,
        724,
        "Four GPU runs per bar. Same target text, simulated errors, zero time spent generating the draft.",
        18,
        light,
    )
    text(
        47,
        756,
        "The top strips show one prompt. Each of the four prompts uses its own paired error locations.",
        16,
        light,
    )
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(
        chart(
            json.loads((HERE / "summary.json").read_text()), load(HERE / "rounds.jsonl")
        ),
        end="",
    )

"""One pair per phase. Plot every run including the two no-op controls."""

import json
import math
from html import escape
from pathlib import Path


def chart(measured):
    phases = measured["phases"]
    assert [r["start"] for r in phases] == list(range(1, 11))
    gold, blue, bright, grey, shade, dark = (
        "#ffd26b",
        "#71dbe3",
        "#f5f8fa",
        "#b6cadd",
        "#384f62",
        "#13202b",
    )
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="784" viewBox="0 0 1180 784" role="img" aria-labelledby="tr dr">',
        '<title id="tr">A way out of seven rows</title>',
        '<desc id="dr">Measured tokens per second at all ten starting positions of a periodic error pattern before and after the escape probe. The labels at the bottom give verification round counts.</desc>',
    ]

    def text(x, y, label, size=19, color=bright, weight=False, anchor="start"):
        lines.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="DejaVu Sans, sans-serif" font-size="{size}" fill="{color}" font-weight="{700 if weight else 400}">{escape(str(label))}</text>'
        )

    def rect(x, y, w, h, fill):
        lines.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="3" fill="{fill}"/>'
        )

    def dot(x, y, color):
        lines.append(
            f'<circle cx="{x}" cy="{y}" r="6" fill="{color}" stroke="{dark}" stroke-width="2"/>'
        )

    def line(x0, y0, x1, y1, color, weight=1):
        lines.append(
            f'<path d="M{x0},{y0} L{x1},{y1}" stroke="{color}" stroke-width="{weight}" fill="none"/>'
        )

    rect(0, 0, 1180, 784, dark)
    text(46, 45, "GOLDCREST    /    QWEN4    /    STRIX HALO", 16, gold, True)
    text(1130, 45, "GPU REPLAY    /    20 RUNS", 16, grey, True, "end")
    text(45, 102, "A way out of seven rows", 42, bright, True)
    text(
        47,
        141,
        "Same 512 tokens. Same 51 errors, ten positions apart. Move the first mistake by a single token.",
        20,
        grey,
    )
    text(47, 195, "Committed tok/s", 17, grey, True)
    dot(393, 190, gold)
    text(409, 196, "Original rule", 17, gold, True)
    dot(597, 190, blue)
    text(614, 196, "With escape probe", 17, blue, True)
    text(1129, 196, "Higher is faster", 17, grey, False, "end")

    def x(i):
        return 207 + (i - 1) * 98

    values = [v[t]["tps"] for v in phases for t in ("guard", "escape")]
    b = math.floor((min(values) - 5) / 10) * 10
    top = math.ceil((max(values) + 5) / 10) * 10

    def y(rate):
        return 473 - (rate - b) * 232 / (top - b)

    rect(x(9) - 47, 221, 192, 271, "#203646")
    for tick in range(b, top + 1, 10):
        line(143, y(tick), 1130, y(tick), shade)
        text(123, y(tick) + 6, tick, 17, grey, False, "end")
    for tag, color in [("guard", gold), ("escape", blue)]:
        for i in range(1, len(phases)):
            line(
                x(i),
                y(phases[i - 1][tag]["tps"]),
                x(i + 1),
                y(phases[i][tag]["tps"]),
                color,
                2.4,
            )
        for row in phases:
            dot(x(row["start"]), y(row[tag]["tps"]), color)
    text(46, 528, "First error", 17, grey, True)
    text(46, 572, "Old rounds", 17, gold, True)
    text(46, 607, "New rounds", 17, blue, True)
    text(46, 642, "Probes", 17, grey, True)
    for r in phases:
        at = x(r["start"])
        text(at, 528, r["start"], 19, bright, True, "middle")
        text(at, 572, r["guard"]["rounds"], 18, gold, True, "middle")
        text(at, 607, r["escape"]["rounds"], 18, blue, True, "middle")
        text(at, 642, len(r["probes"]), 17, grey, False, "middle")
    line(46, 669, 1130, 669, shade)
    text(
        46,
        710,
        "At positions 9 and 10 the original schedule stays wide. The probe never fires. Timing varies between runs.",
        18,
        bright,
    )
    text(
        46,
        747,
        "One synthetic Python request, fixed continuation, free guesses. The worker verifies every row on the GPU.",
        17,
        grey,
    )
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(
        chart(
            json.loads(Path(__file__).with_name("escape.json").read_text())["measured"]
        ),
        end="",
    )

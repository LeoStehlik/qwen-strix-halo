"""Produce a static SVG from the aggregate run ledger. No plot dependencies."""

import json
import sys
from html import escape
from pathlib import Path


def figure(rows):
    x = 318
    pieces = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="784" viewBox="0 0 1180 784" role="img" aria-labelledby="title description">',
        '<title id="title">Goldcrest verification speed at four prediction error rates</title>',
        '<desc id="description">Two horizontal bars per simulated error rate. The wide verifier wins with perfect guesses. At ten percent errors the shorter one wins. Only the MTP baseline includes drafting cost.</desc>',
        '<rect width="1180" height="784" rx="14" fill="#101b28"/>',
    ]
    pale = "#b9ccdc"
    fg = "#f6fafc"
    gold = "#ffcc59"
    blue = "#6acddd"

    def txt(x, y, t, size=20, col=fg, bold=False, anchor="start"):
        pieces.append(
            f'<text font-family="DejaVu Sans, sans-serif" font-size="{size}" fill="{col}" font-weight="{700 if bold else 400}" text-anchor="{anchor}" x="{x}" y="{y}">{escape(str(t))}</text>'
        )

    def line(x1, y1, x2, y2, col, dash=False):
        pieces.append(
            f'<path d="M{x1} {y1}L{x2} {y2}" stroke="{col}" stroke-width="1.5"'
            + (' stroke-dasharray="6 6"' if dash else "")
            + "/>"
        )

    def rect(x, y, w, h, col):
        pieces.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="3" fill="{col}"/>'
        )

    txt(49, 46, "GOLDCREST    /    DECODING    /    2026.12.5", 16, gold, True)
    txt(
        1130,
        46,
        "Qwen4 Q8_0    +    BF16 PLE    /    Strix Halo",
        16,
        pale,
        False,
        "end",
    )
    txt(47, 104, "How far can a perfect guess take us?", 39, fg, True)
    txt(
        49,
        143,
        "One stream. Four prompts. The verifier does the work. We supply the guesses for free.",
        21,
        pale,
    )
    for x0, col, label in [(50, blue, "7 rows"), (199, gold, "16 rows")]:
        rect(x0, 175, 25, 15, col)
        txt(x0 + 36, 190, label, 18, fg, True)
    baseline = rows["mtp"]["tps"]
    line(386, 183, 432, 183, fg, True)
    txt(446, 190, f"Current MTP   {baseline:.1f} tok/s", 18)
    txt(1128, 190, "Faster →", 18, pale, False, "end")
    line(49, 216, 1130, 216, "#3b4e62")
    txt(49, 253, "Error probability", 17, pale)
    scale = 3.0
    for v in range(0, 251, 50):
        xx = x + v * scale
        txt(xx, 253, v, 17, pale, False, "middle")
        line(xx, 268, xx, 644, "#30445a")
    txt(1135, 253, "tok/s", 17, pale, False, "end")
    for i, rate in enumerate([0, 5, 10, 20]):
        y = 280 + i * 96
        txt(49, y + 39, "Perfect" if rate == 0 else f"{rate}%", 26, fg, True)
        for j, t in enumerate((7, 16)):
            key = "ideal" + str(t) if rate == 0 else f"w{t}err{rate}"
            a = rows[key]
            v = a["tps"]
            assert a["actual_runs"] == 4
            col = (blue, gold)[j]
            yy = y + 34 * j
            txt(x - 20, yy + 20, t, 15, pale, True, "end")
            rect(x, yy, v * scale, 26, col)
            label_x = x + v * scale + 12
            if label_x - 6 < x + baseline * scale < label_x + 55:
                label_x = x + baseline * scale + 12
            txt(label_x, yy + 20, f"{v:.1f}", 20, col, True)
    xx = x + baseline * scale
    line(xx, 268, xx, 644, "#ffffff", True)
    line(49, 667, 1130, 667, "#3b4e62")
    txt(
        49,
        704,
        "Each row count includes one token from Qwen4. Each bar times 2,048 tokens in forced replay.",
        17,
        fg,
    )
    txt(
        49,
        735,
        "MTP includes drafting time. Rates exclude loading, prefill and the first token.",
        17,
        pale,
    )
    return "\n".join(pieces + ["</svg>"]) + "\n"


if __name__ == "__main__":
    data = json.loads(Path(sys.argv[1]).read_text())
    print(figure(data["by_condition"]), end="")

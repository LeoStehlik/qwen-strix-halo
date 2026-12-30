"""Draw the diagnostic and both replay lengths with no plotting dependencies."""

import argparse
import json
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
WIDTH, HEIGHT = 1160, 714
INK = "#132536"
LABEL = "#374f64"
GREEN = "#00765f"
RED = "#b54215"
BLUE = "#4158b0"


def load(path):
    return json.loads((HERE / path).read_text())


def draw():
    exports = load("adapter-progress.json")
    runs = {(r["arm"], r["seed"]): r for r in load("replays.json")}
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-labelledby="title summary">',
        '<title id="title">When does Qwen4 ask for a tool?</title>',
        '<desc id="summary">Development scores rose from 4 to 57 out of 60. Only updates 25 and 100 requested a tool on both seeds within 8,192 generated tokens. None of the requests edited a file.</desc>',
    ]

    def box(x, y, w, h, fill):
        elements.append(
            f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{h}" fill="{fill}"/>'
        )

    def label(x, y, s, size=18, fill=INK, bold=False, end=False):
        weight = 700 if bold else 400
        align = "end" if end else "start"
        elements.append(
            f'<text x="{x}" y="{y}" font-family="DejaVu Sans, Arial, sans-serif" font-size="{size}" fill="{fill}" font-weight="{weight}" text-anchor="{align}">{escape(str(s))}</text>'
        )

    box(0, 0, WIDTH, HEIGHT, "#f8fafc")
    box(0, 0, WIDTH, 7, BLUE)
    label(35, 45, "SKEPTIKAL TECHIE    /    QWEN4 ON AMD STRIX HALO", 15, BLUE, True)
    label(1123, 45, "30 DEC 2026", 15, LABEL, True, True)
    label(35, 94, "When does Qwen4 ask for a tool?", 36, INK, True)
    label(
        35,
        130,
        "One 26,844-token SQLite request. Each replay starts with an empty answer.",
        19,
        LABEL,
    )
    label(36, 184, "Profile", 19, INK, True)
    label(212, 184, "Dev answers / 60", 19, INK, True)
    label(505, 184, "Seed 1 · output tokens", 19, INK, True)
    label(828, 184, "Seed 2 · output tokens", 19, INK, True)
    box(35, 199, 1090, 2, "#bcc9d7")
    for i, ident in enumerate([{"arm": "stock"}, *exports]):
        name = ident["arm"]
        y = 229 + 44 * i
        if name in ("25", "100"):
            box(26, y - 25, 1108, 43, "#e0f2ec")
        title = {"stock": "Single pass", "neutral": "Neutral"}.get(
            name, "Update " + name
        )
        label(36, y + 3, title, 18, INK, name in ("25", "100"))
        if "dev" in ident:
            value = ident["dev"]["exact"]
            box(212, y - 11, 186, 14, "#dbe1ec")
            box(212, y - 11, 186 * value / 60, 14, BLUE)
            label(440, y + 3, value, 18, INK, True, True)
        else:
            label(440, y + 3, "—", 18, LABEL, False, True)
        for seed, x in ((1, 505), (2, 828)):
            r = runs[name, seed]
            if r["parseable"] == r["at_limit"]:
                raise ValueError("Unexpected replay outcome")
            c = GREEN if r["parseable"] else RED
            box(x, y - 11, 205, 14, "#dce4ec")
            box(x, y - 11, 205 * r["n"] / 8192, 14, c)
            label(x + 285, y + 3, f"{r['n']:,}", 18, c, True, True)
    box(35, 612, 1090, 2, "#bcc9d7")
    box(36, 638, 15, 15, BLUE)
    label(62, 652, "Correct dev answers", 17, LABEL)
    box(326, 638, 15, 15, GREEN)
    label(352, 652, "Valid tool request", 17, LABEL)
    box(583, 638, 15, 15, RED)
    label(609, 652, "Reached 8,192 tokens without a tool request", 17, LABEL)
    label(
        36,
        688,
        "Low reasoning effort on both seeds. No tool ran. No reply contained a direct edit.",
        17,
        INK,
        True,
    )
    return "\n".join([*elements, "</svg>", ""])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    file = HERE / "checkpoints.svg"
    if cli.parse_args().check:
        if file.read_text() != draw():
            raise SystemExit("Chart and measurements differ")
        print("Chart matches the archived measurements.")
    else:
        file.write_text(draw())

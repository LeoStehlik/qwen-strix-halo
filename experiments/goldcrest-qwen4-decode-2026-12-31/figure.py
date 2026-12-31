"""One SVG generated from the baseline records. Coordinates are SVG pixels."""

import json
from html import escape
from pathlib import Path
from statistics import median

root = Path(__file__).absolute().parent


def figure():
    def read(n):
        return json.loads((root / n).read_text())

    src = read("summary.json")["results"]
    widths = read("bypair.json")["groups"]
    ink = "#152936"
    muted = "#4f6270"
    rules = "#d1dce0"
    colors = ["#1b5286", "#008268"]
    g, u = [src[k + "-df"] for k in ("release", "gufo")]
    time = lambda j: j["decode_s"] / 3
    waits = lambda j: j["wait_count"] // 3
    title = f"{waits(g)} vs {waits(u)} waits. A {time(g) - time(u):.2f}-second gap."
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="760" viewBox="0 0 1200 760" role="img" aria-labelledby="t d">',
        f'<title id="t">{title}</title>',
        '<desc id="d">DFlash-2 decode duration across six prompts. Lower chart compares fixed target windows at three widths. Both measurements use the released engines.</desc>',
    ]

    def write(x, y, t, size=21, color=ink, weight=400, anchor="start"):
        lines.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="DejaVu Sans,Arial,sans-serif" font-size="{size}" fill="{color}" font-weight="{weight}">{escape(str(t))}</text>'
        )

    def rect(x, y, w, h, c, rad=0):
        lines.append(
            f'<rect x="{x}" y="{y}" width="{w:.3f}" height="{h}" rx="{rad}" fill="{c}"/>'
        )

    rect(0, 0, 1200, 760, "#fcfcfa")
    rect(42, 32, 14, 14, "#de842d", 3)
    write(
        70,
        46,
        "GOLDCREST     /     QWEN4 Q8_0     /     AMD STRIX HALO",
        18,
        muted,
        700,
    )
    write(1156, 46, "31 DEC 2026", 18, muted, 700, "end")
    write(42, 112, title, 50, ink, 700)
    write(
        43,
        154,
        "DFlash-2  •  six prompts, 128 tokens each  •  mean of three runs  •  prefill excluded",
        22,
        muted,
    )
    rect(42, 184, 1114, 1, rules)
    for x, t, right in [
        (42, "Release", False),
        (460, "Waits", True),
        (783, "Time per wait", True),
        (1156, "Decode time", True),
    ]:
        write(x, 218, t, 19, muted, 400, "end" if right else "start")
    for i, (name, j) in enumerate(zip(["Goldcrest 2026.12.5", "Gufo 0.43.0"], [g, u])):
        y = 271 + i * 59
        rect(42, y - 22, 15, 23, colors[i], 3)
        write(72, y, name, 23, ink, 700)
        write(460, y, waits(j), 28, ink, 700, "end")
        write(783, y, f"{j['ms_per_wait']:.2f} ms", 28, colors[i], 700, "end")
        write(1156, y, f"{time(j):.3f} s", 28, ink, 700, "end")
    rect(42, 362, 1114, 1, rules)
    write(
        42, 412, "How long did the target model take at the same width?", 30, ink, 700
    )
    write(
        43,
        448,
        "Separate GPU trace  •  same input IDs and accepted proposals  •  median milliseconds",
        21,
        muted,
    )
    for ri, key in enumerate(("1", "3", "7")):
        y = 484 + 78 * ri
        label = "1 row" if key == "1" else key + " rows"
        write(42, y + 29, label, 24, ink, 700)
        write(
            1157,
            y + 28,
            str(widths[key]["goldcrest"]["windows"]) + " pairs",
            20,
            muted,
            400,
            "end",
        )
        for side, n in enumerate(("goldcrest", "gufo")):
            x = median(t["ms"] for t in widths[key][n]["target_ms"]["each"])
            width = 17.4 * x
            rect(175, y + side * 25, width, 15, colors[side], 3)
            write(
                round(188 + width),
                y + 15 + side * 25,
                f"{x:.2f}",
                19,
                colors[side],
                700,
            )
    write(
        42,
        739,
        "Wait = an interval above 5 ms between streamed tokens. Time per wait includes the shorter gaps.",
        19,
        muted,
    )
    return "\n".join(lines + ["</svg>"]) + "\n"


if __name__ == "__main__":
    print(figure(), end="")

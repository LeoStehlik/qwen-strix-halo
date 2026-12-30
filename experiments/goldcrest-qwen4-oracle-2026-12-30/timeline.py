"""One measured trace, zoomed in far enough to see why seven gets stuck."""

import html
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stats import counted, load


def chart(data):
    dark, muted, text, gray = "#13202b", "#bbccda", "#f4f8fc", "#354957"
    blue, gold, pink = "#71dbe3", "#ffd26b", "#f3939c"
    a = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="796" viewBox="0 0 1180 796" role="img" aria-labelledby="title description">',
        '<title id="title">The seven, three loop in a real GPU replay</title>',
        '<desc id="description">Goldcrest kept spending two rounds to commit ten tokens. The probe checks sixteen rows once and commits those ten tokens in a single round. The final row shows how fixed ten skips every error in a perfectly aligned trace.</desc>',
    ]

    def write(x, y, t, z=17, ink=text, weight=400, anchor="start"):
        a.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="DejaVu Sans, sans-serif" font-size="{z}" fill="{ink}" font-weight="{weight}">{html.escape(t)}</text>'
        )

    def rect(x, y, w, h, ink, r=0):
        a.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{ink}"/>'
        )

    def key(x, y, color, label):
        rect(x, y - 14, 16, 16, color, 3)
        write(x + 25, y, label, 16, muted)

    rect(0, 0, 1180, 796, dark)
    write(46, 45, "GOLDCREST    /    QWEN4    /    STRIX HALO", 16, gold, 700)
    write(1134, 45, "MEASURED ROUNDS    /    CONTROLLED REPLAY", 16, muted, 700, "end")
    write(45, 102, "Seven, three, seven, three…", 42, text, 700)
    write(
        47,
        141,
        "Both runs get eight tokens in the first round and drop to seven rows. Here are the next forty tokens.",
        19,
        muted,
    )
    key(48, 184, blue, "Accepted guess")
    key(268, 184, gold, "Qwen4 supplies the next token")
    key(641, 184, pink, "Mistake in proposal file")
    write(1130, 184, "One box per token", 16, muted, 400, "end")

    def draw(name, y, desc, start, breakpoint):
        row = data[name]
        output = list(counted(row))
        if start == 9:
            assert (output[0][0], output[0][1], output[0][4]) == (16, 7, 8)
            output = output[1:]
        else:
            assert start == 1 and all(
                (w, a, n) == (10, 9, 10) for w, a, s, x, n in output[:51]
            )
        positions = set(row["mutations"])
        walk = 0
        count = 0
        compare = 0
        blocks = []
        for width, ok, s, ms, n in output:
            if walk == 40:
                break
            assert walk + n <= 40 and ok + 1 == n
            blocks.append((walk, width, ok, ms, n))
            if walk >= breakpoint:
                compare += ms
                count += 1
            walk += n
        assert walk == 40
        write(46, y, desc, 20, text, 700)
        total = (
            f"Tokens 29–48  /  {count} rounds  /  {compare:.1f} ms"
            if breakpoint == 20
            else "Positions 1 to 40"
        )
        write(1131, y, total, 17, blue if count == 2 else muted, 700, "end")
        for lead, width, ok, ms, n in blocks:
            x = 51 + lead * 27
            for i in range(n):
                xx = x + i * 27
                if lead + start + i in positions:
                    assert i == n - 1
                    rect(xx, y + 12, 24, 5, pink, 2)
                rect(xx, y + 21, 24, 25, blue if i < ok else gold, 3)
            rect(x, y + 51, 27 * n - 4, 2, gray)
            center = x + 13.5 * n - 2
            label = f"{width} → {n}" if n < 6 else f"{width} rows → {n}"
            write(
                center, y + 74, label, 15, gold if width == 16 else text, 700, "middle"
            )
            write(center, y + 96, f"{ms:.1f} ms", 14, muted, 400, "middle")

    draw(
        "code-phase-guard-8",
        235,
        "Before   /   It takes two rounds to get ten tokens",
        9,
        20,
    )
    draw(
        "code-phase-escape-8", 385, "With the probe   /   One round gets all ten", 9, 20
    )
    rect(46, 508, 1088, 1, gray)
    write(
        46, 545, "What if the mistakes fall exactly on Qwen4’s own turn?", 24, text, 700
    )
    draw(
        "code-spaced10",
        589,
        "Fixed ten   /   First mistake at ten instead of eight",
        1,
        0,
    )
    write(
        46,
        735,
        "For 51 full rounds all 459 guesses were accepted. Every tenth position belonged to Qwen4.",
        18,
        muted,
    )
    write(
        46,
        766,
        "The pink marks are still there. The drafter never had to guess those tokens.",
        18,
        muted,
    )
    return "\n".join(a + ["</svg>"]) + "\n"


if __name__ == "__main__":
    print(
        chart(
            load(
                sys.argv[1]
                if len(sys.argv) > 1
                else Path(__file__).with_name("rounds.jsonl")
            )
        ),
        end="",
    )

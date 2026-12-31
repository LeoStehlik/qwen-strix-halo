"""Draw the middle of the fifteen steady token intervals from each original trace."""

import gzip
import json
from collections import Counter, defaultdict
from html import escape
from pathlib import Path

root = Path(__file__).absolute().parent


def figure():
    def read(prefix):
        r = json.loads(
            gzip.decompress((root / f"timeline-{prefix}-t-clr.json.gz").read_bytes())
        )
        assert len(r["steps"]) == 15
        t = r["steps"][7]
        names = r["families"]
        elapsed = t["duration_ns"] / 1e6
        groups = defaultdict(list)
        counts = Counter()
        for a, b, n, q in t["kernels"]:
            assert 0 <= a <= b <= t["duration_ns"]
            groups[q].append((a / 1e6, b / 1e6, names[n]))
            counts[q] += b - a
        return elapsed, counts.total() / 1e6, groups, counts

    ink, muted, lines, paper = "#152936", "#465d6e", "#dae2e4", "#fcfcfa"
    col = ["#17518b", "#008067"]
    accent = "#d86d19"
    vals = [read(k) for k in ("ar", "u43ar")]
    names = ["Goldcrest", "Gufo"]
    title = "Gufo used more kernel time and finished sooner"
    a = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1360" height="924" viewBox="0 0 1360 924" role="img" aria-labelledby="t d">',
        f'<title id="t">{title}</title>',
        '<desc id="d">One matched token interval, the eighth of fifteen. The released Goldcrest worker used one compute queue. Gufo used six. The chart below the totals shows the actual start and end of each kernel on a common scale. Text and numeric data accompany the graphic in DECODE.md.</desc>',
    ]

    def box(x, y, w, h, fill=lines, r=0):
        a.append(
            f'<rect x="{x}" y="{y}" width="{w:.3f}" height="{h}" rx="{r}" fill="{fill}"/>'
        )

    def word(x, y, s, size=21, fill=ink, weight=400, anchor="start"):
        a.append(
            f'<text x="{x:.2f}" y="{y}" font-family="DejaVu Sans,Arial,sans-serif" text-anchor="{anchor}" font-size="{size}" fill="{fill}" font-weight="{weight}">{escape(str(s))}</text>'
        )

    box(0, 0, 1360, 924, paper)
    box(44, 34, 14, 14, accent, 2)
    word(
        72,
        48,
        "QWEN4   /   Q8_0     +     BF16 PLE      ·      ORDINARY DECODE",
        18,
        muted,
        700,
    )
    word(1314, 48, "RADEON 8060S      /      GFX1151", 18, muted, 700, "end")
    word(42, 112, title, 45, ink, 700)
    word(
        44,
        154,
        "One token on the same GPU. Adding the kernel times counts simultaneous work more than once.",
        23,
        muted,
    )
    heads = [
        (44, "RELEASED WORKER"),
        (649, "DISPATCHES"),
        (954, "SUM OF KERNEL TIMES"),
        (1313, "ELAPSED FOR ONE TOKEN"),
    ]
    for j, (x, s) in enumerate(heads):
        word(x, 218, s, 17, muted, 700, "end" if j else "start")
    for j, (elapsed, total, groups, counts) in enumerate(vals):
        y = 271 + j * 64
        box(44, y - 31, 7, 37, col[j], 2)
        word(67, y, ["Goldcrest 2026.12.5", "Gufo 0.43.0"][j], 29, col[j], 700)
        word(649, y, sum(map(len, groups.values())), 29, ink, 400, "end")
        word(954, y, f"{total:.2f} ms", 29, ink, 400, "end")
        word(1313, y, f"{elapsed:.2f} ms", 31, col[j], 700, "end")
    box(44, 368, 1270, 2)
    word(44, 424, "When each GPU queue was busy", 31, ink, 700)
    box(831, 404, 21, 19, accent, 2)
    word(863, 421, "Prefetch", 20)
    box(1009, 404, 21, 19, lines, 2)
    word(1041, 421, "No recorded kernel", 20)
    left = 202
    scale = 46

    def pos(t):
        return left + t * scale

    word(44, 478, "Queue ID", 18, muted, 700)
    for tick in range(0, 25, 4):
        x = pos(tick)
        box(x, 488, 1, 310, lines)
        word(
            x, 478, str(tick) + (" ms" if tick == 24 else ""), 18, muted, 400, "middle"
        )
    for j, (elapsed, total, groups, counts) in enumerate(vals):
        top = 506 if not j else 572
        for i, k in enumerate(sorted(groups, key=lambda q: -counts[q])):
            y = top + 39 * i
            word(44, y + 8, names[j] + "  /  " + str(k), 19, col[j], 700)
            box(left, y - 11, scale * elapsed, 22, lines)
            paths = defaultdict(list)
            for x1, x2, family in groups[k]:
                fill = accent if "prefetch" in family.lower() else col[j]
                paths[fill].append(f"M{pos(x1):.4f} {y}H{pos(x2):.4f}")
            for fill, path in paths.items():
                a.append(
                    f'<path d="{" ".join(path)}" fill="none" stroke="{fill}" stroke-width="22" stroke-linecap="butt"/>'
                )
        box(pos(elapsed) - 1, top - 16, 2, 32 + (len(groups) - 1) * 39, ink)
    word(
        44,
        849,
        "The two engines returned matching text. We show interval 8 of 15 after warm-up on the 5,079-token code prompt.",
        20,
        muted,
    )
    word(
        44,
        888,
        "Each row is one observed queue. All rows start at the same point in their engine’s interval.",
        20,
        muted,
    )
    return "\n".join(a + ["</svg>"]) + "\n"


if __name__ == "__main__":
    print(figure(), end="")

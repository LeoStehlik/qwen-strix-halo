"""Create four public, reproducible requests using Goldcrest 2026.12.5's Qwen4 chat template."""

import argparse
import sys
from pathlib import Path

texts = {
    "chat": "We are opening a temporary black-and-white photography gallery. Seventeen photographers get one month each, with openings on the 17th at 17:15. Suggest an imaginative but practical programme for the first four, then write the first invitation. The audience lives nearby and has never seen a silver gelatin print. Write in ordinary English.",
    "reason": "A workshop makes 45 red frames and 36 blue frames in a week. Each frame takes 2 hours on a cutting machine, and then one hour of painting for red or three hours for blue. There are two cutters and three painters, each available for six 12-hour days. No overtime. Work can start only on the hour and can be split across days. What is the greatest number of complete sets of five red and four blue frames that can be delivered this week? Give a feasible day by day schedule and prove optimality.",
    "code": "Implement a Python function that computes the union of closed integer intervals, including adjacent intervals, from a generator in arbitrary order. Reject reversed intervals and preserve the input lists. Return a sorted list of disjoint pairs. Add five executable unittest examples covering the tricky cases. Include an explanation of the time and space cost.",
    "tools": "Use the supplied tool to record each print in the catalogue. Send all eight function calls in one reply. No commentary. Titles in order are Tor at dusk, Mist, River Dart, Sheep, Granite, Heather, The track, and Frost. Catalogue numbers are GP-041 through GP-048. All are 20 by 24 cm except Sheep and The track which are 30 by 40 cm. Editions alternate 5 and 10, starting with 5. Each call must use exactly the five named fields.",
}
tools = [
    {
        "type": "function",
        "function": {
            "name": "record_print",
            "description": "Record one print in a gallery catalogue.",
            "parameters": {
                "type": "object",
                "properties": {
                    k: {"type": v}
                    for k, v in zip(
                        ["catalogue_id", "title", "width_cm", "height_cm", "edition"],
                        ["string", "string", "integer", "integer", "integer"],
                    )
                },
                "required": [
                    "catalogue_id",
                    "title",
                    "width_cm",
                    "height_cm",
                    "edition",
                ],
            },
        },
    }
]


def tokenizer(folder, root):
    sys.path[:0] = [
        str(root / z) for z in ("terminal", "terminal/tools", "tools/tiercel")
    ]
    from qwen_r2_inputs import tokenizer
    from serve import frontend as FE
    from serve import server

    FE.use_family("qwen4")
    s = object.__new__(server.Service)
    s.hy4 = False
    s.template = FE.ChatTemplate(folder / "chat_template.jinja")
    assert s.template._is_qwen4
    s.stop_ids = set()
    s.family = "qwen4"
    s.tok = tokenizer(folder)
    s.prompts = None
    s.literals = server.literal_tags(getattr(s.tok, "control_tokens", ()))
    return s, FE


def message(kind):
    return [{"role": "user", "content": texts[kind]}]


def build(folder, root, out):
    s, FE = tokenizer(folder, root)
    out.mkdir(exist_ok=True, parents=True)
    for k in texts:
        p = s.encode_prompt(
            message(k),
            tools if k == "tools" else [],
            FE.effort_kwargs("high"),
            store=False,
        )
        assert p[-1] == 248068
        (out / (k + ".ids")).write_text(" ".join(map(str, p)) + "\n")
        print(k, len(p), p[-6:])


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    for arg in ("tokenizer", "source", "out"):
        a.add_argument(arg, type=Path)
    p = a.parse_args()
    build(p.tokenizer, p.source, p.out)

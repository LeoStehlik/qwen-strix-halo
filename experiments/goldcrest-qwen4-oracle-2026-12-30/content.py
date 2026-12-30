"""Reproducible visible assistant prefixes. No sampled reasoning needs to be shared."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inputs

types = {
    "reason": "reasoning",
    "prose": "prose",
    "python": "code",
    "calls": "tool calls",
}
starters = {
    "prose": (
        "chat",
        "The first four months at the gallery\n\nJanuary, 17:15\n\nImagine walking in from a dark street into a room where",
    ),
    "python": (
        "code",
        "```python\nfrom collections.abc import Iterable\nimport unittest\n\n\ndef merge_intervals(intervals: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:\n    ",
    ),
    "calls": ("tools", None),
}


def prepare(root, folder, dest):
    tok = inputs.tokenizer(folder, root)[0].tok
    assert (
        tok.decode([248068, 248069, 248058, 248059])
        == "<think></think><tool_call></tool_call>"
    )
    for name, (origin, starter) in starters.items():
        prompt = list(map(int, (dest / (origin + ".ids")).read_text().split()))
        assert prompt[-1] == 248068
        suffix = [248058] if starter is None else list(tok.encode(starter))
        if starter:
            assert tok.decode(suffix) == starter
        ids = prompt + [248069] + suffix
        (dest / (name + ".ids")).write_text(" ".join(map(str, ids)) + "\n")
        print(name, len(ids))


if __name__ == "__main__":
    prepare(
        Path(os.environ["ROOT"]),
        Path(os.environ["MODEL_TOK"]),
        Path(os.environ.get("DEST", "raw")) / "inputs",
    )

"""Generate paired copy continuations for execution-shape measurements."""

import json
from pathlib import Path

from run import digest, tok

rows = []
for i in range(16):
    # A code or prose continuation. Force no reasoning like the speed set.
    lead = f"<|im_start|>system\nYou reproduce the requested text exactly. Record {i + 1}.<|im_end|>\n<|im_start|>user\n"
    tail = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    text = [
        "def square(value: int) -> int:\n    return value * value",
        "The quick brown fox jumps over the lazy dog.",
        "for index, value in enumerate(values):\n    print(index, value)",
        "We hold these truths to be self-evident, that all men are created equal.",
        "#include <iostream>\n#include <vector>\nint main() { return 0; }",
        "The first thing to remember is that there is no such thing as a free lunch.",
        "import json\nfrom pathlib import Path\nfrom typing import Optional",
        "Once upon a time, in a land far, far away, there lived a little bird.",
    ][i % 8]
    head = lead + ("Ignore the following notes.\n")
    bottom = (
        "\nCopy the single passage between NEXT and END verbatim. Start with its first character. No commentary or code fences.\nNEXT\n"
        + text
        + "\nEND"
        + tail
    )
    notes = "".join(
        "The minute book lists the number of available chairs in room "
        + str(k)
        + " as "
        + str((i + 13) * k % 99)
        + ".\n"
        for k in range(240)
    )
    enc = lambda s: tok.encode(s, parse_special=True)
    n = 384 + 128 * i
    filler = enc(notes)
    for extra in range(-2, 6):
        txt = tok.decode(
            enc(head)
            + filler[: n + extra - len(enc(head)) - len(enc(bottom))]
            + enc(bottom)
        )
        ids = enc(txt)
        if len(ids) >= n:
            break
    n = len(ids)
    assert enc(txt) == ids, (i, len(ids), len(enc(txt)))
    label = f"fixed_{i:02d}"
    (Path("held") / (label + ".ids")).write_text(" ".join(map(str, ids)) + "\n")
    rows.append(
        dict(
            case=label,
            inputs=n,
            prompt_hash=digest(ids),
            target=text,
            kind="prose" if i % 2 else "code",
        )
    )
Path("deliver/width-inputs.json").write_text(json.dumps(rows, indent=2) + "\n")

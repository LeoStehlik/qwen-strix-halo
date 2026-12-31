"""Cross-check all answer keys without executing prompt text or completed code."""

import json
import re
from pathlib import Path

root = Path(__file__).absolute().parent


def cases():
    # Direct transcription from each area’s ordered values.
    # W = 9,3,9,NULL.  S = NULL,5,0.  E = 3,4,4.
    yield [["W", 4, 3, 21], ["E", 3, 3, 11], ["S", 3, 2, 5]]
    yield [[i, v] for i, v in enumerate([9, None, 12, 5, 12, 3, 9, 7, 5, 8], start=1)]
    yield [["E", 4, 2], ["W", 9, 2]]
    yield []  # SQL NOT IN rejects the remaining candidates because S includes NULL.
    yield [[10, "E"], [8, "E"], [4, "S"], [5, "W"], [1, "W"]]
    yield [["E", 0, 2], ["S", 5, 2], ["W", 18, 2]]
    yield [[i, v] for i, v in enumerate([1, 3, 2, 1, 1, 2, 3, 1, 2, 1], start=1)]
    yield [["E", 3], ["S", 0], ["W", 2]]
    # Eight Python expressions, worked through independently.
    yield [16, 16, 4, 4, 64, 64]
    yield [[4], [7], [4, 5], [4, 5, 8]]
    yield [["zero", "", "three"], ["three", ""], ["zero,one,,two", "three", ""]]
    yield [0, [[1, 2]], []]
    yield [[5, 2, 1, 4, 6, 3], [5, 2, 4, 6]]
    yield [8, 5, 2, -1, 4, 10, 16]
    yield [[4, 5, 6], [6, 6, 6]]
    xy = ["x", "y"]
    yield [[xy, [], xy], [xy, xy, ["z"]]]


def verify():
    quiz = json.loads((root / "tasks.json").read_text())
    expect = list(cases())
    # Stack distance. The distinct keys since the previous occurrence
    # decide whether a reference hits without maintaining an LRU cache.
    for q in quiz[16:24]:
        n = int(re.search(r"can hold (\d+) keys", q["prompt"])[1])
        seq = re.search(r"order is ([A-Z]+)\.", q["prompt"])[1]
        hits = 0
        for i, k in enumerate(seq):
            j = seq.rfind(k, 0, i)
            hits += int(j >= 0 and len(set(seq[j + 1 : i])) < n)
        last = list(dict.fromkeys(reversed(seq)))[:n]
        expect.append([hits, len(seq) - hits, "".join(reversed(last))])
    for key, w, h, num in [
        ("P17", 500, 400, 3),
        ("M21", round(25.4 * 18), round(25.4 * 12), 8),
        ("G1", 300, 450, 2 + 1),
        ("KC9", 500 + 20, 300 + 20, 6),
        ("K3", 300 * 3 // 2, 200 * 3 // 2, 2 * 5),
        ("DM4", 600, 600 * 2 // 3, 17 + 3),
        ("S09", 220 // 2, 400 // 2, 5),
        ("W20", 540 - 2 * 20, 360, 4 + 1),
    ]:
        expect.append(dict(id=key, width_mm=w, height_mm=h, copies=num))
    assert len(expect) == len(quiz) == 32
    for i, (r, q) in enumerate(zip(expect, quiz), start=1):
        assert q["key"] == f"check{i:02d}"
        assert json.dumps(q["answer"], sort_keys=True) == json.dumps(
            r, sort_keys=True
        ), (i, r, q["answer"])


if __name__ == "__main__":
    verify()
    print("All 32 expected values agree.")

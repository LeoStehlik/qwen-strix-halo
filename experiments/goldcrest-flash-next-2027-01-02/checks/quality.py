"""Strict output grading for the December JSON and arithmetic cases."""
import json
from pathlib import Path
import re


def decoder(vocab_path):
    # The two Qwen tokenizers use byte-to-Unicode BPE with literal control IDs.
    keep = [*range(33, 127), *range(161, 173), *range(174, 256)]
    other = [i for i in range(256) if i not in keep]
    values = dict(zip([*map(chr, keep), *map(chr, range(256, 256 + len(other)))], keep + other))
    raw = json.loads(Path(vocab_path).read_text(encoding="utf-8"))
    vocab = {i: bytes(values[c] for c in piece) if i < 248044 else piece.encode() for piece, i in raw.items()}
    return lambda ids: b"".join(vocab[j] for j in ids).decode("utf-8", "replace")


def strict(d):
    if len(d) != len(dict(d)):
        raise ValueError("duplicate key")
    return dict(d)


def same(a, b):
    if type(a) != type(b):
        return False
    if type(a) == list:
        return len(a) == len(b) and all(same(i, j) for i, j in zip(a, b))
    if type(a) == dict:
        return set(a) == set(b) and all(same(a[k], b[k]) for k in a)
    return a == b


def assess(answer, expected):
    a = answer.removesuffix("<|im_end|>").removesuffix("<|endoftext|>").strip()
    try:
        reply = json.loads(a, object_pairs_hook=strict)
    except (ValueError, TypeError):
        return "format"
    return "pass" if same(reply, expected) else "value"


def grade(decode, ids, finish, item):
    if finish != "stop":
        return "length"
    answer = decode(ids).removesuffix("<|im_end|>").removesuffix("<|endoftext|>")
    if item["group"].endswith("high"):
        if "</think>" not in answer:
            return "incomplete"
        answer = answer.split("</think>", 1)[1]
    if item["group"].startswith("json"):
        return assess(answer, item["expected"])
    if not re.fullmatch(r"-?[0-9]+", answer.strip()):
        return "format"
    return "pass" if int(answer.strip()) == item["expected"] else "incorrect"

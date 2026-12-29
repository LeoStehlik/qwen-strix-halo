"""Generate token arrays from public code and check their published digests."""

import argparse
import hashlib
import json
import sys
from pathlib import Path


def make(root, tokenizer):
    sys.path.insert(0, str(root / "tools/tiercel"))
    import qwen_r2_inputs as inp

    tok = inp.tokenizer(tokenizer)
    rows = inp.load(inp.DATA / "cold.json")["A1"]["requests"]
    rec = {r["name"]: r for r in rows}
    data = {}
    for tag, ids in inp.source_requests(tok, rec):
        inp.command(rec[tag], tag, ids)
        if tag.startswith("source"):
            data.setdefault(len(ids), ids)
    # Keep the lead with its reference number and the last 64 tokens.
    for n in (16384, 32768, 6144, 12288, 2048):
        data[n] = data[65536][: n - 64] + data[65536][-64:]
    # A token-range cut can fall on a merge boundary. Gufo receives text.
    # Preserve the question and change only a harmless part of the header
    # until encoding the decoded text gives the requested length exactly.
    for n, ids in data.items():
        raw = tok.decode(ids)
        for word in ("", "X ", "XX ", "XX Foo ", "* ", "A. ", "1 ", "1. ", "B 4 ", "B8 "):
            text = raw.replace(" run. The", " run. " + word + "The", 1)
            row = tok.encode(text, parse_special=True)
            if len(row) == n:
                break
        assert tok.decode(row) == text and len(row) == n
        data[n] = row
    return data, tok


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path, help="Skeptikal Strata at v2026.12.3 with git history")
    parser.add_argument("tokenizer", type=Path, help="pack/tokenizer from the prepared model")
    parser.add_argument("output", type=Path, help="new directory")
    args = parser.parse_args()
    data, tok = make(args.checkout.resolve(), args.tokenizer)
    manifest = json.loads(Path(__file__).with_name("prompts.json").read_text())
    args.output.mkdir()
    for key, meta in manifest.items():
        ids = data[int(key)]
        digest = hashlib.sha256(str(ids).encode()).hexdigest()
        assert digest == meta["sha256"], key
        (args.output / f"{key}.txt").write_bytes(tok.decode(ids).encode())
        (args.output / f"{key}.ids").write_text(",".join(map(str, ids)))
        print(key, digest)


if __name__ == "__main__":
    main()

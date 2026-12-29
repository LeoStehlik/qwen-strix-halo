"""Check the GGUF lineage. Hash payloads excluding headers and padding."""

import argparse
import collections
import hashlib
import json
import math
from pathlib import Path


def table(path):
    with path.open("rb") as f:

        def num(n):
            return int.from_bytes(f.read(n), "little")

        def word():
            return f.read(num(8)).decode()

        def skip(kind, n=1):
            if kind == 8:
                for _ in range(n):
                    m = num(8)
                    f.seek(m, 1)
            elif kind == 9:
                for _ in range(n):
                    skip(num(4), num(8))
            else:
                f.seek([1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8][kind] * n, 1)

        assert f.read(4) == b"GGUF" and num(4) == 3
        count, md = num(8), num(8)
        align = 32
        for _ in range(md):
            name, kind = word(), num(4)
            if name == "general.alignment":
                assert kind == 4
                align = num(4)
            else:
                skip(kind)
        shapes = {}
        for _ in range(count):
            name = word()
            dims = [num(8) for _ in range(num(4))]
            ty, off = num(4), num(8)
            size = math.prod(dims) * {0: 128, 1: 64, 8: 34, 30: 64}[ty] // 32
            assert name not in shapes
            shapes[name] = [dims, ty, off, size]
        offset = (f.tell() + align - 1) // align * align
        for k, v in shapes.items():
            v[2] += offset
            assert v[2] + v[3] <= path.stat().st_size
    return shapes


def digest(file, meta):
    h = hashlib.sha256()
    m = meta[3]
    file.seek(meta[2])
    while m:
        b = file.read(min(m, 4 * 1024 * 1024))
        assert b
        h.update(b)
        m -= len(b)
    return h.hexdigest()


def compare(a, b, hashes=True):
    s = table(a)
    t = table(b)
    print(a.name, len(s), b.name, len(t))
    # The on-disk input merges four types of matrices along the output dimension.
    # A Q8_0 row is self-contained, so each right-hand tensor is a contiguous slice.
    splits = {
        "attn_qkv_gate": ["attn_qkv", "attn_gate"],
        "ssm_beta_alpha": ["ssm_beta", "ssm_alpha"],
        "hc_attn_down_inject": ["hc_attn_down", "hc_attn_inject"],
        "hc_ffn_down_inject": ["hc_ffn_down", "hc_ffn_inject"],
    }
    expanded = 0
    for key in list(s):
        if key in t or key.startswith("blk.40."):
            continue
        name = key.split(".")[-2]
        assert name in splits, key
        shape, ty, off, total = s.pop(key)
        assert len(shape) == 2 and ty == 8
        cursor = off
        for child in splits[name]:
            k = key.replace("." + name + ".", "." + child + ".")
            dims, kind, _, size = t[k]
            assert len(dims) == 2 and dims[0] == shape[0] and kind == ty and k not in s
            s[k] = [dims, kind, cursor, size]
            cursor += size
        assert cursor - off == total
        expanded += 1
    missing = set(t) - set(s)
    delta = [k for k in t if k in s and s[k][:2] != t[k][:2]]
    print(
        "only right",
        len(missing),
        sorted(missing)[:4],
        "delta",
        len(delta),
        delta[:4],
        "left extras",
        len(set(s) - set(t)),
        sorted(set(s) - set(t))[:4],
    )
    print("right format histogram", collections.Counter(v[1] for v in t.values()))
    assert not missing and not delta
    assert all(k.startswith("blk.40.") for k in set(s) - set(t))
    if not hashes:
        return
    h = hashlib.sha256()
    with a.open("rb") as src, b.open("rb") as trg:
        for key in sorted(t):
            item = digest(src, s[key])
            assert item == digest(trg, t[key]), key
            h.update((key + " " + item + "\n").encode())
    return {
        "expanded": expanded,
        "payload_bytes": sum(m[3] for m in t.values()),
        "tensor_count": len(t),
        "types": dict(collections.Counter(v[1] for v in t.values())),
        "excluded_from_B": sorted(set(s) - set(t)),
        "checked_sha256": h.hexdigest(),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "trunk", "bf16", "split_bf16"):
        p.add_argument(name, type=Path)
    p.add_argument("--metadata-only", action="store_true")
    p.add_argument("--json", type=Path)
    a = p.parse_args()
    results = {
        "backbone": compare(a.original, a.trunk, not a.metadata_only),
        "ple": compare(a.bf16, a.split_bf16, not a.metadata_only),
    }
    if a.json:
        a.json.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()

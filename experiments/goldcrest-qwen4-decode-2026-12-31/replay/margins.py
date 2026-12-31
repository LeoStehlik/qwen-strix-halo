"""Align FP32 rows to committed outputs and compare the first different token with equal history."""

import hashlib
import itertools
import json
import struct
from pathlib import Path

import numpy as np

from traces import tracefile


def sha(buf):
    return hashlib.sha256(buf).hexdigest()


def digest(a):
    return sha(" ".join(map(str, a)).encode())


def load(folder):
    return {
        a["case"]: a
        for a in map(json.loads, (folder / "data.jsonl").read_text().splitlines())
        if a["case"] != "warmup"
    }


def raw(path):
    data = np.memmap(path, mode="r", dtype=np.uint8)
    off = 0
    k = 0
    while off < len(data):
        sig, t, v, num, p = struct.unpack_from("<4iq", data, off)
        assert sig == 0x53474F4C and v == 248320 and 0 < t <= 128 and k == num
        off += 24
        yield p, num, data[off : off + t * v * 4].view("<f4").reshape(t, v)
        off += t * v * 4
        k += 1
    assert off == len(data)


def by_case(folder):
    rs = load(folder)
    bank = {n: [] for n in rs}
    # Each scored request ends with a four-token spacer in two calls.
    groups = [[]]
    for p, idx, mat in raw(folder / "scores.bin"):
        if (
            p == 3
            and len(mat) == 1
            and groups[-1]
            and groups[-1][-1][0] == 0
            and len(groups[-1][-1][2]) == 3
        ):
            groups[-1].pop()
            groups.append([])
        else:
            groups[-1].append((p, idx, mat))
    if not groups[-1]:
        groups.pop()
    assert len(groups) == len(rs) + 1, (folder, len(groups), len(rs))
    for name, group in zip(rs, groups[1:]):
        bank[name] = group
    return rs, bank


def inspect(folder, original):
    out = {}
    ref = load(original)
    rows, bank = by_case(folder)
    traces = tracefile(folder)
    for k, x in rows.items():
        g = ref.get(k, x)
        n = x["inputs"]
        assert g["ids"] == x["ids"] and x["prompt_hash"] == g["prompt_hash"], (
            folder,
            k,
            "instrumented output differs",
        )
        assert digest(x["ids"]) == x["output_hash"]
        # A rejected speculative suffix gets recomputed. Keep the final score
        # recorded at each position. The trace supplies the independent row map.
        aligned = {}
        for p, record, m in bank[k]:
            for i, z in enumerate(m):
                j = p - (n - 1) + i
                if 0 <= j < len(x["ids"]):
                    aligned[j] = (record, p, len(m), i, z)
        assert sorted(aligned) == list(range(len(x["ids"]))), (
            folder,
            k,
            len(aligned),
            [(a, len(c)) for a, b, c in bank[k][:3]],
        )
        steps = traces[n]
        assert sum((r["ids"] for r in steps), [])[: len(g["ids"]) - 1] == g["ids"][1:]
        for j, w in enumerate(steps):
            for r in range(len(w["ids"])):
                offset = w["pos"] - n + 1 + r
                if offset < len(x["ids"]):
                    assert aligned[offset][1:4] == (w["pos"], w["width"], r), (
                        k,
                        w,
                        aligned[offset][:4],
                    )
        for j, token in enumerate(x["ids"]):
            v = aligned[j][-1]
            assert int(v.argmax()) == token, (folder, k, j, token, int(v.argmax()))
        out[k] = (x, aligned)
    return out


def snapshot(rec, competitor):
    num, pos, width, row, z = rec
    a = np.argpartition(-z, 8)[:8]
    top = sorted((int(i) for i in a), key=lambda i: (-float(z[i]), i))
    assert np.isfinite(z).all() and top[0] == int(z.argmax())
    return dict(
        record=num,
        position=pos,
        width=width,
        row=row,
        logits_sha256=sha(z.tobytes()),
        top=[[i, float(z[i])] for i in top],
        margin=float(z[top[0]]) - float(z[top[1]]),
        other_winner=competitor,
        other_rank=1 + int(np.sum(z > z[competitor])),
        other_logit=float(z[competitor]),
        signed_advantage=float(z[top[0]]) - float(z[competitor]),
    )


def compare(sets):
    res = []
    for a, b in itertools.combinations(sets, 2):
        for key, (x, al) in sets[a].items():
            y, bl = sets[b][key]
            assert x["prompt_hash"] == y["prompt_hash"]
            xids = x["ids"]
            yids = y["ids"]
            j = next(
                (i for i in range(len(xids)) if xids[i] != yids[i]),
                min(len(xids), len(yids)),
            )
            r = dict(
                left=a,
                right=b,
                case=key,
                left_ids=x["output_hash"],
                right_ids=y["output_hash"],
                prefix=j,
                prefix_sha256=digest(xids[:j]),
            )
            if j < min(len(xids), len(yids)):
                left = snapshot(al[j], yids[j])
                right = snapshot(bl[j], xids[j])
                r.update(
                    first_output_index=j + 1,
                    history=x["inputs"] + j,
                    scores=[left, right],
                    reversal=left["other_rank"] == right["other_rank"] == 2,
                )
                u = al[j][-1].astype(np.float64)
                v = bl[j][-1].astype(np.float64)
                r.update(
                    rms_gap=float(np.sqrt(np.mean((u - v) ** 2))),
                    max_abs_gap=float(np.max(np.abs(u - v))),
                )
            res.append(r)
    return res


def suite():
    sets = {}
    for lbl in ("ar", "mtp", "df8"):
        cap = Path("runs/margins") / (lbl + "-m-dump")
        sets[lbl] = inspect(cap, Path("runs/gold1") / (lbl + "-A"))
    records = compare(sets)
    Path("deliver/margins.json").write_text(json.dumps(records, indent=2) + "\n")
    for row in records:
        if "scores" in row and not row["case"].startswith("check"):
            print(
                row["left"],
                row["right"],
                row["case"],
                row["prefix"] + 1,
                [
                    (v["width"], v["row"], round(v["margin"], 5), v["other_rank"])
                    for v in row["scores"]
                ],
            )


if __name__ == "__main__":
    suite()

"""Use the prefill grids, not the drafter's configured window, to count work."""

import json
import sys
from pathlib import Path

from device import scan
from spans import gufo_chunks, locate


def grid(e, i, k=0):
    g = e[i][-1]
    return int(g.split("x")[k]) if g else 0


def span(e, i, j):
    return [
        dict(kernel=f, grid=s, dt_ns=y - x, offset_ns=x - e[i][0])
        for x, y, f, q, s in e[i : j + 1]
    ]


def event_summary(v):
    return dict(
        count=len(v),
        span_ms=(v[-1]["offset_ns"] + v[-1]["dt_ns"]) * 1e-6,
        sum_ms=sum(x["dt_ns"] for x in v) * 1e-6,
    )


def gufo(p, reader=scan):
    e, _ = reader(p)
    hs = locate(e, True)
    raw = list(map(json.loads, (p / "data.jsonl").read_text().splitlines()))
    mtp = "mtp" in p.name
    out = []
    for r, (a, parts, blocks) in zip(raw, list(gufo_chunks(e, hs, raw))):
        if a is None:
            continue
        b, z = parts[:2]
        # Discard the preceding answer's commit. The first large embedding
        # launches the first prompt chunk.
        first = next(
            i for i in range(a + 1, b) if e[i][2] == "EmbedKernel" and grid(e, i) > 32
        )
        routed = [i for i in range(first, b) if e[i][2] == "RouterTopKKernel"]
        assert len(routed) == 40 * len(blocks)
        final = []
        att = []
        for j, idx in enumerate(routed[39::40]):
            lo = next(
                i
                for i in range(idx - 1, idx - 20, -1)
                if e[i][2] == "HcCombineVec4Kernel"
            )
            hi = next(
                i
                for i in range(idx + 1, idx + 24)
                if e[i][2] == "HcCombineMoeF16Kernel"
            )
            final.append(span(e, lo, hi))
            pool = next(
                i
                for i in range(idx - 1, routed[40 * j + 38], -1)
                if e[i][2] == "PoolBlocksKernel"
            )
            end = next(
                i
                for i in range(lo - 1, pool, -1)
                if e[i][2] == "WmmaCausalAttentionKernel"
            )
            att.append(span(e, pool + 1, end))
        row = dict(
            case=r["case"],
            n=r["inputs"],
            blocks=blocks,
            ffn_rows=sum(n for _, n in blocks),
            ffn_ms=sum(event_summary(v)["span_ms"] for v in final),
            ffn=final,
        )
        row.update(
            last_attention=att, att_ms=sum(event_summary(v)["span_ms"] for v in att)
        )
        if mtp:
            vv = []
            cnt = 0
            for i in range(first, z):
                if e[i][2] != "MtpAddEmbeddingVec4Kernel" or grid(e, i, 1) < 32:
                    continue
                lo = next(
                    k for k in range(i - 1, i - 24, -1) if e[k][2] == "EmbedKernel"
                )
                hi = next(
                    k for k in range(i + 1, i + 55) if e[k][2] == "PoolBlocksKernel"
                )
                assert grid(e, i, 1) == grid(e, lo)
                cnt += grid(e, i, 1)
                vv.append(span(e, lo, hi))
            assert cnt == r["inputs"] - len(blocks), (cnt, blocks)
            bridges = [
                dict(grid=e[i][4], kernel=e[i][2], dt_ns=e[i][1] - e[i][0])
                for i in range(first, b)
                if e[i][2] == "MtpAddEmbeddingVec4Kernel" and grid(e, i, 1) <= 1
            ]
            assert len(bridges) == len(blocks) - 1
            row["bridges"] = bridges
            row.update(
                drafter_rows=cnt,
                initial_injection_ms=sum(event_summary(v)["span_ms"] for v in vv),
                inject=vv,
            )
        else:
            vs = []
            stores = []
            after = []
            for i in range(first, z):
                if e[i][2] != "k_store_ring" or grid(e, i) < 16:
                    continue
                lo = next(
                    k for k in range(i - 1, i - 13, -1) if e[k][2] == "k_quant_act"
                )
                vs.append(span(e, lo, i))
                stores.append(grid(e, i))
                after.append(lo > b)
            assert sum(stores) == sum(min(n, 2048) for n, _ in blocks), (stores, blocks)
            cap = [
                dict(grid=e[i][4], kernel=e[i][2], dt_ns=e[i][1] - e[i][0])
                for i in range(first, b)
                if e[i][2] == "k_mixed_feature"
            ]
            row.update(
                drafter_rows=sum(stores),
                initial_injection_ms=sum(event_summary(v)["span_ms"] for v in vs),
                inject=vs,
                capture=cap,
                after_head=after,
            )
        out.append(row)
        print(
            r["case"],
            len(blocks),
            row["drafter_rows"],
            row["ffn_rows"],
            round(row["initial_injection_ms"], 1),
            round(row["ffn_ms"], 1),
        )
    return out


if __name__ == "__main__":
    for folder in sys.argv[1:]:
        p = Path(folder)
        data = gufo(p)
        Path("deliver/" + p.name + "-prefill.json").write_text(
            json.dumps(data, separators=(",", ":")) + "\n"
        )

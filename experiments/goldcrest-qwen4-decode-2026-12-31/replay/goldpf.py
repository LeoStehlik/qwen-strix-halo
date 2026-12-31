"""Count and time the release's prompt-cache construction for each draft source."""

import json
from pathlib import Path

from device import scan
from preprof import event_summary, grid, span
from spans import locate, tracefile


def gold(p, reader=scan):
    e, h = reader(p)
    out = []
    hs = locate(e, False)
    raw = list(map(json.loads, (p / "data.jsonl").read_text().splitlines()))
    n = len(hs)
    tr = tracefile(p)
    for r in raw[:0:-1]:
        k = len(tr[r["inputs"]])
        b = hs[n - k - 3]
        a = hs[n - k - 5]
        n -= k + 4
        sel = [i for i in range(a, b) if e[i][2] == "embed_rows_kernel" and e[i][-1]]
        groups = []
        inner = []
        tt = []
        for i in sel:
            if e[i + 1][2] == "gr_broadcast_kernel":
                tt.append(grid(e, i, 1))
            else:
                j = next(
                    j
                    for j in range(i + 1, i + 55)
                    if e[j][2] in ("halo_pack_kv", "kv_append_kernel")
                )
                inner.append(grid(e, i, 1))
                groups.append(span(e, i, j))
        tail = r["inputs"] - sum(tt)
        assert tail == 5
        if "mtp" in p.name:
            assert sum(inner) == min(r["inputs"], 32768 + 64) - tail, (r["case"], inner)
        else:
            assert not inner
            for i in range(a, b):
                if e[i][2] != "rope_table_inv_kernel":
                    continue
                hits = [
                    j
                    for j in range(i + 1, min(i + 80, b))
                    if e[j][2] == "kv_ring_kernel"
                ][:5]
                assert len(hits) == 5 and all(grid(e, j) == grid(e, i) for j in hits)
                inner.append(grid(e, i))
                groups.append(span(e, i, hits[-1]))
            assert sum(inner) == 2047
        ms = sum(event_summary(g)["span_ms"] for g in groups)
        print(r["case"], tail, sum(inner), round(ms, 2))
        out.append(
            dict(
                case=r["case"],
                n=r["inputs"],
                prompt_blocks=tt,
                tail=tail,
                groups=inner,
                span_ms=ms,
                capture=groups,
            )
        )
    return list(reversed(out))


if __name__ == "__main__":
    import sys

    for f in sys.argv[1:]:
        p = Path(f)
        rows = gold(p)
        Path("deliver/" + p.name + "-prefill.json").write_text(
            json.dumps(rows, separators=(",", ":")) + "\n"
        )

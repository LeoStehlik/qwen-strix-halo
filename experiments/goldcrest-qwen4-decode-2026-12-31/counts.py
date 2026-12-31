"""Recount launch grids. Report the profile spans separately from the wall clock."""

import json
import math
from pathlib import Path

root = Path(__file__).absolute().parent


def read(n):
    return json.loads((root / (n + "-v-clr-prefill.json")).read_text())


def x(event, axis=0):
    return int(event["grid"].split("x")[axis])


def length(g):
    assert g[0]["offset_ns"] == 0
    assert all(z["dt_ns"] >= 0 for z in g)
    return 1e-6 * (g[-1]["offset_ns"] + g[-1]["dt_ns"])


def spans(row, label, timing):
    val = sum(length(g) for g in row[label])
    assert math.isclose(val, row[timing], abs_tol=1e-8)
    return val


def calc(summary):
    rows = {}
    for gm, gd, um, ud in zip(
        read("mtp"), read("df8"), read("u43mtp"), read("u43df"), strict=True
    ):
        c = um["case"]
        n = um["n"]
        assert all(t["case"] == c and t["n"] == n for t in (gm, gd, ud))
        assert (
            gm["prompt_blocks"] == gd["prompt_blocks"]
            and sum(gm["prompt_blocks"]) == n - 5
        )
        for r in gm, gd:
            for q, v in zip(r["groups"], r["capture"], strict=True):
                assert q == x(v[0], int(r is gm))
                if r is gd:
                    assert [x(t) for t in v if t["kernel"] == "kv_ring_kernel"] == [
                        q
                    ] * 5
                else:
                    assert v[-1]["kernel"] in ("halo_pack_kv", "kv_append_kernel")
        regular = sum(gm["groups"])
        assert regular == min(32832, n) - 5
        assert sum(gd["groups"]) == 2047
        a, b = [spans(t, "capture", "span_ms") for t in (gm, gd)]
        chunks = [t[0] for t in um["blocks"]]
        assert sum(chunks) == n and chunks == [t[0] for t in ud["blocks"]]
        m = [
            x(next(t for t in v if t["kernel"] == "MtpAddEmbeddingVec4Kernel"), 1)
            for v in um["inject"]
        ]
        d = [x(v[-1]) for v in ud["inject"]]
        links = len(um["bridges"])
        assert links == len(chunks) - 1
        assert sum(m) == um["drafter_rows"] == n - len(chunks)
        assert sum(d) == ud["drafter_rows"] == sum(min(2048, b) for b in chunks)
        assert len(d) == len(ud["after_head"])
        df_after = sum(size for size, after in zip(d, ud["after_head"]) if after)
        assert df_after == min(chunks[-1], 2048)
        for t in um, ud:
            assert len(t["ffn"]) == len(t["last_attention"]) == len(chunks)
            assert t["ffn_rows"] == sum(q[1] for q in t["blocks"])
            for f, group in zip(t["ffn"], t["blocks"]):
                assert [x(v) for v in f if v["kernel"] == "RouterTopKKernel"] == [
                    group[1]
                ]
        g = {}
        for mode, t in [("mtp", um), ("df", ud)]:
            all_ms = spans(t, "inject", "initial_injection_ms")
            post = (
                0
                if mode == "mtp"
                else sum(length(v) for v, k in zip(t["inject"], t["after_head"]) if k)
            )
            g[mode] = dict(
                inject_ms=all_ms,
                inject_post_projection_ms=post,
                final_ffn_rows=t["ffn_rows"],
                ffn_ms=spans(t, "ffn", "ffn_ms"),
                att_ms=spans(t, "last_attention", "att_ms"),
            )
        savings = {
            k: g["mtp"][k] - g["df"][k] for k in ("inject_ms", "ffn_ms", "att_ms")
        }
        dif = summary["panel"]["gufo"]["delta"][c]
        r = dict(
            n=n,
            chunks=len(chunks),
            mtp_bulk=sum(m),
            mtp_bridges=links,
            df_stores=sum(d),
            df_post_projection=df_after,
            **g,
            trace_diff=savings,
            median_engine_diff_ms=dif["saved_engine_ms"],
            median_client_diff_ms=dif["saved_ms"],
        )
        r["df_tap_kernel_ms"] = sum(v["dt_ns"] for v in ud["capture"]) * 1e-6
        rows[c] = dict(
            gufo=r,
            goldcrest=dict(
                n=n,
                bulk_mtp=regular,
                df_ring=2047,
                mtp_ms=a,
                df_ms=b,
                median_client_diff_ms=summary["panel"]["goldcrest"]["delta"][c][
                    "saved_ms"
                ],
            ),
        )
    return rows


if __name__ == "__main__":
    print(
        json.dumps(
            calc(json.loads((root / "prefill.json").read_text())),
            sort_keys=True,
            indent=2,
        )
    )

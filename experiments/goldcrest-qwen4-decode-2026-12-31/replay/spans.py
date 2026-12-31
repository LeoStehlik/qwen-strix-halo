"""Reconstruct target projection boundaries, accepted width and HIP wait calls.
All intervals are nanoseconds in one CLR event clock. Inputs and offsets outside
the response are intentionally excluded. No GPU addresses leave the trace.
"""

import gzip
import json
import sys
from bisect import bisect_left
from pathlib import Path

from device import scan
from traces import tracefile

sync = {
    "hipEventSynchronize",
    "hipDeviceSynchronize",
    "hipStreamSynchronize",
    "hipStreamSynchronize_spt",
    "hipStreamSynchronizeWithFlags",
}
copy = {"D2D", "H2D", "D2H", "P2P", "Fill", "Copy", "H2H"}
select = {
    "BatchedArgmaxKernel",
    "GatherArgmaxCandidatesKernel",
    "PenalizedArgmaxKernel",
}


def goldclass(e, start, stop, mtp):
    # The last embedding starts the target. Previous windows' GDN replay/commit
    # and the sampler check belong to the target even when the streams overlap.
    embed = max(i for i in range(start, stop) if e[i][2] == "embed_rows_kernel")
    if mtp:
        beg = next(
            (i for i in range(start, embed) if e[i][2] == "embed_rows_kernel"), embed
        )
    else:
        beg = next(
            (
                i
                for i in range(start, embed)
                if e[i][2]
                in (
                    "rope_table_inv_kernel",
                    "kv_ring_kernel",
                    "quant_rows_kernel",
                    "conv_quant_kernel",
                    "gemm4_rows_kernel",
                    "embed_rows_kernel",
                )
            ),
            embed,
        )

    def classify(i, f):
        if i == stop:
            return "head"
        if f in (
            "gdn_conv_commit_kernel",
            "gdn_state_replay_kernel",
            "append_layers",
            "logits_nonfinite_kernel",
        ):
            return "body"
        if f.startswith("copy_i32_from_mapped") or f == "copy_from_mapped_multi_kernel":
            return "move"
        if beg <= i < embed:
            return "draft"
        return "body"

    return classify


def gufoclass(e, start, stop, mtp):
    # MTP can advance draft state for real input at width one even if it
    # selects no proposal. Separate that mini-pass by its state-store marker.
    if mtp:
        ends = [i for i in range(start, stop) if e[i][2] == "RemapDraftIdsKernel"]
        markers = [i for i in range(start, stop) if e[i][2] == "MtpHiddenVec4Kernel"]
        m = markers[0] if markers else stop
        s = max(start, m - 2 if m >= 2 and e[m - 2][2] == "EmbedKernel" else m - 1)
        end = ends[-1] + 1 if ends else s
        if markers and not ends:
            end = next(
                (
                    i + 1
                    for i in range(m, min(m + 42, stop))
                    if e[i][2] == "PoolBlocksKernel"
                ),
                s,
            )

    def classify(i, f):
        if i == stop:
            return "head"
        if f in select or f in ("ApplyGdnChainsKernel", "PrefetchRangesKernel"):
            return "body"
        if (f.startswith("k_") and not mtp) or (mtp and s <= i < end):
            return "draft"
        return "body"

    return classify


def score_intervals(items, gufo, mtp):
    # Offline refinement only. Score matrix through token selection in the
    # draft path. The full model's terminal projection stays separate.
    if not gufo:
        stop = "map_ids_kernel" if mtp else "topk_merge_kernel"
        prior = -1
        for i, (_, _, bucket, k) in enumerate(items):
            if bucket != "draft":
                continue
            if k.startswith(("rdna_q80_", "halo_q80_")):
                prior = i
            if k == stop and 0 <= prior <= i and i - prior <= 96:
                for j in range(prior, i + 1):
                    a, b, g, name = items[j]
                    if g == "draft":
                        items[j] = (a, b, "vocab", name)
                prior = -1
        return
    start = "mul_mat_vec_sketch2" if mtp else "k_gemv_q2k_mt"
    stop = "RemapDraftIdsKernel" if mtp else "k_top16_of_list"
    on = False
    for i, (a, b, group, k) in enumerate(items):
        if group != "draft":
            continue
        if k == start:
            on = True
        if on:
            items[i] = (a, b, "vocab", k)
        if k == stop:
            on = False
    assert not on


def locate(e, gufo):
    if gufo:
        return [
            i
            for i, (l, r, f, q, g) in enumerate(e)
            if f.startswith("mul_mat_vec_q8")
            and i > 0
            and e[i - 1][2] == "HcMixEpilogueKernel"
            and r - l > 1_550_000
        ]
    return [
        i
        for i in range(1, len(e) - 2)
        if e[i][2].startswith(("rdna_q80_", "halo_q80_"))
        and e[i + 1][2] == "sampler_greedy_kernel"
        and e[i + 2][2] == "logits_nonfinite_kernel"
    ]


def gufo_chunks(gpu, heads, raw):
    # Gufo emits an internal projection for each wide prefill pass. Detect
    # every pass by 40 routed experts' top-k grids. Reconcile all input rows.
    index = 0
    for n, r in enumerate(raw):
        above = 0
        begin = index
        blocks = []
        if n:
            while above < r["inputs"]:
                lo, hi = heads[index - 1], heads[index]
                dim = [
                    int(g.split("x")[0])
                    for _, _, fn, q, g in gpu[lo + 1 : hi]
                    if fn == "RouterTopKKernel" and g
                ]
                assert len(dim) == 40 and min(dim[:39]) == max(dim[:39]), (
                    r["case"],
                    index,
                    dim,
                )
                blocks.append((dim[0], dim[-1]))
                above += dim[0]
                index += 1
            assert above == r["inputs"]
            index -= 1
        count = r["output_tokens"] - r["gufo_times"]["draft_n_accepted"]
        yield (
            heads[begin - 1] if begin else None,
            heads[index : index + count + 1],
            blocks,
        )
        index += count + 1
    assert index == len(heads), (index, len(heads))


def collect(p, root, reader=scan):
    gpu, host = reader(p)
    gufo = p.name.startswith("u")
    mtp = "mtp" in p.name
    heads = locate(gpu, gufo)
    raw = list(map(json.loads, (p / "data.jsonl").read_text().splitlines()))
    traces = tracefile(p) if not gufo else {}
    fixed = "-fixed" in p.name
    ar = p.name.startswith(("ar-", "u43ar-"))
    ranges = {}
    if gufo:
        if fixed:
            # One prefill pass per prompt. Include Gufo's final extra target step.
            chunks = []
            index = 0
            for r in raw:
                n = r["output_tokens"] - r["gufo_times"]["draft_n_accepted"] + 1
                chunks.append((None, heads[index : index + n], []))
                index += n
            assert index == len(heads), (index, len(heads))
        else:
            chunks = list(gufo_chunks(gpu, heads, raw))
        for r, (_, parts, _) in zip(raw, chunks):
            ranges[r["case"]] = parts
    else:
        # Anchor each real request at its wide embedding grid. Short spacers
        # and fixed-width controls can take different numbers of tail steps.
        projections = []
        prev = 0
        for i, q in enumerate(heads):
            pre = [
                k
                for k in range(prev, q)
                if gpu[k][2] == "embed_rows_kernel"
                and gpu[k][4]
                and int(gpu[k][4].split("x")[1]) > 32
                and gpu[k + 1][2] == "gr_broadcast_kernel"
            ]
            if pre:
                projections.append((i, sum(int(gpu[k][4].split("x")[1]) for k in pre)))
            prev = q + 1
        assert len(projections) == len(raw) - 1, (p.name, len(heads), projections)
        n = len(heads)
        for r, (i, bulk) in zip(raw[:0:-1], reversed(projections)):
            count = len(traces[r["inputs"]])
            if not fixed:
                i += 1  # 4 then 1 terminal rows on the six long prompts.
            chunk = heads[i : i + count + 1]
            if not fixed:
                assert chunk == heads[n - count - 3 : n - 2], (
                    p.name,
                    r["case"],
                    i,
                    n - count - 3,
                )
                n -= count + (5 if ar else 4)
            assert r["inputs"] - bulk in ((17, 18) if fixed else (5,)), (
                bulk,
                r["inputs"],
            )
            ranges[r["case"]] = chunk
            assert len(chunk) == count + 1
    host = [x for x in host if x[2] in sync]
    hst = [x[0] for x in host]
    # Find every overlapping call even if it started before this window.
    # The earliest possible start is l minus the longest eligible span.
    max_sync = max((x[1] - x[0] for x in host), default=0)
    max_event = max(x[1] - x[0] for x in gpu if not x[2].startswith("Barrier"))
    starts = [v[0] for v in gpu]
    events = []
    for r in raw[1:]:
        case = r["case"]
        hs = ranges[case]
        v = r["gufo_times"] if gufo else {}
        widths = []
        pr = []
        tot = 0
        for j, (u, z) in enumerate(zip(hs, hs[1:])):
            l, rgt = gpu[u][1], gpu[z][1]
            if gufo:
                # Gufo emits token 1 after the final MTP prompt catch-up. The
                # DFlash insertion happens after token 1 instead, inside decode.
                if j == 0 and mtp:
                    end = next(
                        (
                            i
                            for i in range(u + 1, min(z, u + 140))
                            if gpu[i][2] == "MtpAddEmbeddingVec4Kernel"
                            and "x" in gpu[i][4]
                            and int(gpu[i][4].split("x")[1]) > 32
                        ),
                        None,
                    )
                    if end is not None:
                        last = next(
                            i
                            for i in range(end, end + 50)
                            if gpu[i][2] == "PoolBlocksKernel"
                        )
                        l = gpu[last][1]
                after = next(
                    (
                        i
                        for i in range(z + 1, min(z + 13, len(gpu)))
                        if gpu[i][2] == "GatherArgmaxCandidatesKernel"
                    ),
                    None,
                )
                w = 1 if after is None else 1 + int(gpu[after - 1][4].split("x")[0])
                cat = gufoclass(gpu, u + 1, z, mtp)
            else:
                rec = traces[r["inputs"]][j]
                w = rec["width"]

                # The driver can release the CPU after the output kernel, putting a
                # stall before the next dispatch in the preceding host round. Accept
                # a boundary displacement only if the two adjacent errors cancel.
                def difference(k):
                    return (gpu[hs[k + 1]][1] - gpu[hs[k]][1]) / 1e6 - traces[
                        r["inputs"]
                    ][k]["ms"]

                diff = difference(j)
                if abs(diff) >= max(14, rec["ms"] * 0.15):
                    neighbor = j + 1 if diff < 0 else j - 1
                    assert (
                        0 <= neighbor < len(hs) - 1
                        and abs(diff + difference(neighbor)) < 0.25
                    ), (p.name, case, j, w, diff)
                    print("adjacent boundary", case, j, diff)

                cat = goldclass(gpu, u + 1, z, mtp)
            widths.append(w)
            span = []
            # Account only for activity inside adjacent output head completions.
            # The head ends 1.5+ ms after launch. Include adjacent queue events
            # straddling a boundary and clip them instead of summing queue times.
            for i in range(
                bisect_left(starts, l - max_event), bisect_left(starts, rgt)
            ):
                a, b, f, q, g = gpu[i]
                if a >= rgt:
                    break
                if b <= l or f.startswith("Barrier"):
                    continue
                group = (
                    "move" if f in copy or f.startswith("__amd_rocclr") else cat(i, f)
                )
                if i > z and group == "head":
                    group = "body"
                span.append((max(0, a - l), min(rgt, b) - l, group, f))
            score_intervals(span, gufo, mtp)
            for a, b, fn, thread in host[
                bisect_left(hst, l - max_sync) : bisect_left(hst, rgt)
            ]:
                if b <= l:
                    continue
                if fn in sync:
                    span.append((max(0, a - l), min(rgt, b) - l, "sync", fn))
            assert sum(g == "head" for _, _, g, _ in span) == 1
            pr.append(
                dict(
                    width=w,
                    ns=rgt - l,
                    events=span,
                    **({} if gufo else dict(native_us=round(rec["ms"] * 1000))),
                )
            )
            tot += rgt - l
        if gufo:
            assert sum(w > 1 for w in widths) == v["draft_rounds"]
            assert sum(w - 1 for w in widths) == v["draft_n"]
        else:
            assert len(widths) == r["output_tokens"] - 1 - int(r["done"][6])
            assert sum(w - 1 for w in widths) == int(r["done"][7])
        print(
            p.name,
            case,
            len(widths),
            sum(widths),
            f"head {tot / 1e6:.2f} ms, client {r['decode_wall'] * 1000:.2f} ms",
            flush=True,
        )
        events.append(
            dict(
                case=case,
                client_ns=round(r["decode_wall"] * 1e9),
                windows=pr[:1] if fixed else pr,
            )
        )
    # Stable name table for compact and independently checkable activity records.
    names = sorted({x[-1] for r in events for w in r["windows"] for x in w["events"]})
    ni = {k: i for i, k in enumerate(names)}
    for r in events:
        for w in r["windows"]:
            w["events"] = [[a, b, g, ni[f]] for a, b, g, f in w["events"]]
    output = dict(
        run=p.name,
        fields=["start_ns", "end_ns", "group", "kernel_or_api"],
        symbols=names,
        cases=events,
    )
    (root / (p.name + ".json.gz")).write_bytes(
        gzip.compress(
            json.dumps(output, separators=(",", ":")).encode(), compresslevel=5, mtime=0
        )
    )


if __name__ == "__main__":
    dest = Path("deliver/activity")
    dest.mkdir(parents=True, exist_ok=True)
    for arg in sys.argv[1:]:
        if "-fixed" in arg:
            f = dest.parent / "controlled"
            f.mkdir(exist_ok=True)
            collect(Path(arg), f)
        else:
            collect(Path(arg), dest)

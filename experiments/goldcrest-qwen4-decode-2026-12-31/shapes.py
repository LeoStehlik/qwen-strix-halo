"""Reconcile execution scopes within each response. Every time slice counts once."""

import gzip
import json
import sys
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
from statistics import mean, median

root = Path(__file__).absolute().parent


def classify(w, names, gufo, verbose=False):
    v = [(a, b, g, names[m]) for a, b, g, m in w["events"]]
    dest = [None] * len(v)
    du = Counter()
    count = Counter()

    # Identify the projection that consumes each attention result by dispatch
    # order. Other queues may insert prefetches, barriers or copies in the gap.
    def isgemm(k):
        return (
            k.startswith("mul_mat_vec_q8")
            if gufo
            else k.startswith(("rdna_q80_", "halo_q80_"))
        )

    anchors = (
        [("GdnDecodeFusedKernel", "gdn_out"), ("SigmoidMulQ8Kernel", "qsa_out")]
        if gufo
        else [
            ("gdn_step_norm_multi_kernel", "gdn_out"),
            ("gdn_out_norm_kernel", "gdn_out"),
            ("attn_merge_kernel", "qsa_out"),
        ]
    )
    loc = (
        0
        if gufo
        else next(
            i
            for i, (_, _, g, k) in enumerate(v)
            if g == "body" and k == ("EmbedKernel" if gufo else "embed_rows_kernel")
        )
    )
    for i, (_, _, g, k) in enumerate(v):
        if i < loc or g != "body":
            continue
        if k == "HcMixEpilogueKernel" and gufo:
            j = next(j for j in range(i - 1, max(-1, i - 9), -1) if isgemm(v[j][3]))
            assert v[j][2] == "body"
            dest[j] = "hc"
        for marker, part in anchors:
            if k == marker:
                j = next(
                    (
                        j
                        for j in range(i + 1, min(len(v), i + 20))
                        if v[j][2] == "body" and isgemm(v[j][3])
                    ),
                    None,
                )
                assert j and not dest[j], (k, [(r[2], r[3]) for r in v[i : i + 10]])
                dest[j] = part
    out = []
    for i, (a, b, g, k) in enumerate(v):
        part = dest[i]
        if g != "body":
            part = "draft" if g == "vocab" else g
        elif part:
            pass
        elif k in (
            "mul_mat_vec_q_moe",
            "mul_mat_vec_moe_grouped",
            "native_gu_fused_kernel",
            "native_down_lds_kernel",
        ):
            part = "routed"
        elif k.startswith(
            (
                "route_and_plan_",
                "RouterFused",
                "group_moe_slots",
                "quantize_q8_1_by_expert",
            )
        ):
            part = "routing"
        elif k.startswith(
            (
                "HcMix",
                "qwen4exp_q8_hc_",
                "SiluScaleQ8",
                "gr_down_",
                "halo_q8_dn_",
                "gr_up_",
            )
        ):
            part = "hc"
        elif k in ("HcCombineKernel", "MoeEpilogueKernel", "combine", "post"):
            part = "combine"
        elif k == "PrefetchRangesKernel":
            part = "prefetch"
        elif isgemm(k) or k.startswith(("bf16_f32_mmvf_", "native_mmvq_")):
            part = "dense_other"
        elif k.startswith(("gdn_", "Gdn", "ApplyGdn")):
            part = "gdn"
        elif k.startswith(
            (
                "attn_",
                "Attention",
                "Select",
                "block_scores",
                "block_topk",
                "SigmoidMul",
                "kv_append",
                "CompactSelection",
                "PrepareAttention",
                "Indexer",
            )
        ):
            part = "qsa"
        elif k.startswith(
            (
                "native_quantize_",
                "native_swiglu_quantize",
                "quantize_q8_1",
                "copy_",
                "CopyKernel",
                "CopyRows",
                "RmsNorm",
                "norm",
                "weighted_rms",
                "apply",
                "gate",
            )
        ):
            part = "intermediate"
        else:
            part = "other_body"
        count[part] += 1
        du[part] += b - a
        out.append((a, b, part))
    assert count["gdn_out"] == 30 and count["qsa_out"] == 10, (count, gufo, w["width"])
    assert count["routed"] == 80 and count["head"] == 1, (count, gufo, w["width"])
    return out, du, count


def parts(w, names, gufo):
    events, du, count = classify(w, names, gufo)
    active = Counter()
    ex = Counter()
    cover = Counter()
    timeline = [(a, k, 1) for a, b, k in events] + [(b, k, -1) for a, b, k in events]
    timeline.append((w["ns"], "sync", 0))
    prev = 0
    for t, seq in groupby(sorted(timeline), key=lambda q: q[0]):
        dt = t - prev
        busy = [k for k in active if active[k] and k != "sync"]
        for k in busy:
            cover[k] += dt
        if len(busy) > 1:
            bucket = "overlap"
        elif len(busy) == 1:
            bucket = busy[0]
        elif active["sync"]:
            bucket = "sync_only"
        else:
            bucket = "other"
        ex[bucket] += dt
        for _, k, x in seq:
            active[k] += x
        prev = t
    assert sum(ex.values()) == w["ns"]
    return dict(ex=ex, cover=cover, sum=du, counts=count, width=w["width"], ns=w["ns"])


def extract(path):
    d = json.loads(gzip.decompress(path.read_bytes()))
    result = []
    for r in d["cases"]:
        for j, w in enumerate(r["windows"]):
            try:
                v = parts(w, d["symbols"], d["run"].startswith("u"))
            except Exception:
                print(d["run"], r["case"], j, file=sys.stderr)
                raise
            v.update(case=r["case"], j=j, run=d["run"])
            result.append(v)
    return result


def segment(v):
    o = dict(
        windows=len(v),
        mean_ms=mean(r["ns"] for r in v) * 1e-6,
        median_ms=median(r["ns"] for r in v) * 1e-6,
    )
    for label in ("ex", "cover", "sum", "counts"):
        fields = set(k for r in v for k in r[label])
        o[label] = {
            k: round(
                mean(r[label][k] for r in v) * (1 if label == "counts" else 1e-6), 6
            )
            for k in sorted(fields)
        }
    return o


def compute(path):
    out = {}
    for file in sorted(path.glob("*.json.gz")):
        rows = extract(file)
        widths = defaultdict(list)
        for v in rows:
            widths[v["width"]].append(v)
        out[rows[0]["run"]] = {str(k): segment(z) for k, z in sorted(widths.items())}
    return out


if __name__ == "__main__":
    print(
        json.dumps(
            compute(Path(sys.argv[1]) if len(sys.argv) > 1 else root / "activity"),
            indent=2,
            sort_keys=True,
        )
    )

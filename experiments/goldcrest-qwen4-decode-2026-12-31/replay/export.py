"""Normalise the local streams, preserving widths and the two ends of the clock."""

import hashlib
import json
import re
import sys
from pathlib import Path

from traces import tracefile


def sha(x):
    return hashlib.sha256(x.encode()).hexdigest()


def load(p):
    with p.open() as f:
        return [json.loads(l) for l in f if l.strip()]


def public_rows():
    for p in sorted(Path("bertens/results/gufo").glob("*/speed/speed.jsonl")):
        mode = {
            "20261218T025516": "mtp",
            "20261218T030357": "df",
            "20261219T155109": "ar",
        }[p.parts[-3].split(".")[0]]
        for r in load(p):
            t = r["timings"]
            assert t["prompt_n"] > 0 and t["predicted_n"] == 128 and (not r["cached"])
            yield dict(
                source=str(p.relative_to("bertens")),
                engine="published",
                mode=mode,
                run=str(r["repeat"]),
                case=r["case"],
                n=t["prompt_n"],
                cached=r["cached"],
                output=128,
                first_s=r["ttft"],
                decode_s=r["decode_wall"],
                prefill_ms=t["prompt_ms"],
                reported_ms=t["predicted_ms"],
                draft_rounds=t.get("draft_rounds", 0),
                proposed=t.get("draft_n", 0),
                accepted=t.get("draft_n_accepted", 0),
                text_sha256=sha(r["text"]),
            )


def cases(p):
    u = p.name.startswith("u")
    k = p.name.split("-")[0]
    mode = "ar" if "ar" in k else "df" if "df" in k else "mtp"
    raw = load(p / "data.jsonl")
    trace = tracefile(p) if (p / "trace").exists() else {}
    times = (p / "log").read_text(errors="replace")
    b1 = re.findall(r"^r97_trace: tok=(\d+) rds=(\d+) .*? b1_ms=([\d.]+)", times, re.M)
    pos = 0
    for i, r in enumerate(raw):
        n = r["inputs"]
        t = r["times"]
        cap = r["output_tokens"]
        assert r["cached"] == 0
        assert abs(t[-1] - t[0] - r["decode_wall"]) < 1e-8
        v = dict(
            batch=p.parent.name,
            run=p.name,
            engine="gufo" if u else "goldcrest",
            mode=mode,
            case=r["case"],
            n=n,
            cached=r["cached"],
            input_sha256=r["prompt_hash"],
            output=cap,
            first_s=t[0],
            last_s=t[-1],
            end_s=r["wall"],
            chunks=len(t),
            decode_s=r["decode_wall"],
            prefill_ms=r["prefill_ms"],
            text_sha256=sha(r["text"]),
        )
        if u:
            q = r["gufo_times"]
            v.update(
                reported_ms=q["predicted_ms"],
                draft_rounds=q["draft_rounds"],
                accepted=q["draft_n_accepted"],
                proposed=q["draft_n"],
                stop=r["done"],
            )
        else:
            d = r["done"]
            v.update(
                reported_ms=float(d[4]),
                accepted=int(d[6]),
                proposed=int(d[7]),
                stop=d[5],
                ids_sha256=r["output_hash"],
                chunk=int(d[16].split("=")[-1]),
            )
            if mode == "df" and b1:
                while pos < len(b1) and int(b1[pos][0]) < cap:
                    pos += 1
                if pos < len(b1) and int(b1[pos][0]) == cap:
                    v.update(
                        draft_ms=float(b1[pos][2]), df_reported_rounds=int(b1[pos][1])
                    )
                    pos += 1
            if n in trace:
                loops = trace[n]
                delivered = sum([a["ids"] for a in loops], [])
                assert r["ids"][1:] == delivered[: cap - 1], (p, n, len(delivered), cap)
                # Compare recorded alternatives too. The worker logs up to seven draft IDs
                # and up to sixteen lookup IDs. A digest makes no claim about omitted slots.
                if p.parent.name in ("panel2", "contender"):
                    labels = ("pos", "width", "a", "lookup", "draft", "match", "ids")
                    v["recorded_path_sha256"] = sha(
                        json.dumps(
                            [[a[k] for k in labels] for a in loops],
                            separators=(",", ":"),
                        )
                    )
                v.update(
                    rounds=len(loops),
                    widths=[a["width"] for a in loops],
                    kept=[a["a"] for a in loops],
                    lookup=[j for j, a in enumerate(loops) if a["lookup"]],
                    round_us=[round(a["ms"] * 1000) for a in loops],
                )
        if "proc_ready" in r:
            v.update(
                proc_ready=r["proc_ready"],
                ready_to_write=r["ready_to_write"],
                launch_to_first=r["launch_to_first"],
                order=r["order"],
                output_ids=r["ids"],
            )
        if r["case"] != "warmup":
            yield v


def save(p, ls):
    p.write_text("".join(json.dumps(u, separators=(",", ":")) + "\n" for u in ls))


if __name__ == "__main__":
    out = Path("deliver")
    out.mkdir(exist_ok=True)
    save(out / "published.jsonl", public_rows())
    for g in sys.argv[1:]:
        folder = Path("runs") / g
        assert (folder / "restored").exists() and (
            folder / "task.status"
        ).read_text().strip() == "0"
        save(
            out / (g + ".jsonl"),
            (r for p in sorted(folder.glob("*/data.jsonl")) for r in cases(p.parent)),
        )

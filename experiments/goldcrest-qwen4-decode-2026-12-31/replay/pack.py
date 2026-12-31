"""Publish only the numeric records, safe model settings and public input identities."""

import csv
import gzip
import json
import re
import sys
from pathlib import Path

from export import cases, load, public_rows, save


def tidy(s):
    return Path(s).name if s.startswith("/") else s


def trial(p):
    v = json.loads((p / "setup.json").read_text())
    env = {
        n: val
        for n, val in v.get("env", {}).items()
        if val
        and "/" not in val
        and n.startswith(("GOLDCREST_", "STRATA_", "OMP_", "OPENBLAS", "ROC_", "GPU_"))
    }
    args = v["command"][1:]
    if "--port" in args:
        args[args.index("--port") + 1] = "PORT"
    args = [tidy(x) for x in args]
    return dict(binary=v["worker"], options=args, settings=env)


def emit(batches):
    root = Path("deliver")
    save(root / "published.jsonl", public_rows())
    definitions = {}
    mon = []
    data = []
    pauses = []
    for u in batches:
        g = Path("runs") / u
        if (g / "task.status").exists():
            status = (g / "task.status").read_text().strip()
            assert (g / "restored").exists() and (
                status == "0" or u in ("screen2", "focus") and status == "1"
            ), (u, "status")
        gauges = (
            list(csv.DictReader((g / "sensors.csv").open()))
            if (g / "sensors.csv").is_file()
            else []
        )
        mon.extend(dict(batch=u, **{k: float(v) for k, v in x.items()}) for x in gauges)
        names = (
            [
                ("loading", x.split()[2])
                for x in (g / "steps").read_text().splitlines()
                if " loading " in x
            ]
            if (g / "steps").exists()
            else [("", p.parent.name) for p in sorted(g.glob("*/setup.json"))]
        )
        for _, n in names:
            p = g / n
            defs = trial(p)
            assert n not in definitions, n
            definitions[n] = defs
            if not (p / "data.jsonl").is_file():
                failures = {
                    ("screen2", "ar-x-setside2-small-fast"): "43154.7",
                    ("focus", "ar-k-usenext-setboth-small"): "41382.0",
                }
                wait = failures[(u, n)]
                msg = (g / "error").read_text()
                assert wait in msg and "'cancel'" in msg and "'DONE', '0', '14'" in msg
                defs.update(
                    aborted=f"Cancelled after {wait} ms at the 14-token warmup, zero outputs"
                )
                continue
            scale = load(p / "data.jsonl")
            stamps = {row["case"]: row["times"] for row in scale}
            pauses_in = {}
            if not n.startswith("u"):
                # The driver estimate applies to a whole request, never subtract it from a timing.
                l = []
                for ln in (p / "log").read_text(errors="replace").splitlines():
                    if (
                        ln.startswith("strata serve: prompt ")
                        and " generated in " in ln
                    ):
                        l.append(int(ln.split()[3]))
                    if "the graphics driver paused" in ln:
                        m = re.search(r"paused the GPU for ([0-9.]+) ms", ln)
                        if m:
                            pauses.append(
                                dict(
                                    batch=u,
                                    run=n,
                                    inputs=l[-1] if l else -1,
                                    ms=float(m[1]),
                                )
                            )
                            if l:
                                pauses_in[l[-1]] = float(m[1])
            for a in cases(p):
                if a["n"] in pauses_in:
                    a["request_pause_ms"] = pauses_in[a["n"]]
                taps = stamps[a["case"]]
                a["max_gap_ms"] = round(
                    max((y - x for x, y in zip(taps, taps[1:])), default=0) * 1e3, 3
                )
                a["arrival_us"] = [round(t * 1e6) for t in taps]
                data.append(a)
    save(root / "local.jsonl", data)
    (root / "pauses.json").write_text(json.dumps(pauses, indent=2) + "\n")
    (root / "launch.json").write_text(json.dumps(definitions, indent=2) + "\n")
    (root / "sensors.jsonl.gz").write_bytes(
        gzip.compress(
            "".join(json.dumps(d, separators=(",", ":")) + "\n" for d in mon).encode(),
            mtime=0,
        )
    )
    print(
        len(data),
        "records",
        len(definitions),
        "launches",
        len(pauses),
        "pause notices",
        len(mon),
        "samples",
    )


if __name__ == "__main__":
    emit(sys.argv[1:])

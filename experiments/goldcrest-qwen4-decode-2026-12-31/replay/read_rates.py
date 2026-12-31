"""Show a concise summary for raw, unprofiled panels created with run.py."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median


def read(where):
    data = {}
    for folder in where:
        for p in sorted(folder.glob("*/data.jsonl")):
            name = p.parent.name
            if name in data:
                raise ValueError(f"Duplicated launch: {name}")
            panel = {}
            for line in p.read_text().splitlines():
                r = json.loads(line)
                if r["case"] == "warmup":
                    continue
                times = r["times"]
                ids = r.get("ids")
                n = len(ids) if ids else r["output_tokens"]
                if n < 2 or r["cached"] or times[-1] <= times[0]:
                    raise ValueError((p, r["case"], n, r["cached"]))
                if r["case"] in panel:
                    raise ValueError((p, r["case"]))
                sig = hashlib.sha256(
                    (str(ids) if ids else r["text"]).encode()
                ).hexdigest()
                panel[r["case"]] = (
                    n - 1,
                    times[-1] - times[0],
                    r.get("prompt_hash"),
                    sig,
                )
            if panel:
                data[name] = panel
    return data


def rate(panels):
    times = {}
    for d in panels:
        for case, (n, dt, inp, _) in d.items():
            times.setdefault(case, []).append(n / dt)
    return sum(v[0] for d in panels for v in d.values()) / sum(
        v[1] for d in panels for v in d.values()
    ), median(median(t) for t in times.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="+", type=Path)
    groups = {}
    data = read(parser.parse_args().folder)
    if not data:
        parser.error("no complete data")
    for name, p in data.items():
        mode = name.split("-")[0]
        if "-use" in name:
            mode += "+" + name.split("-use")[1].split("-")[0]
        groups.setdefault(mode, []).append(p)
    for label, panels in sorted(groups.items()):
        if not all(p.keys() == panels[0].keys() for p in panels):
            raise ValueError("Mixed inputs")
        pool, med = rate(panels)
        print(
            f"{label:16} {len(panels)} workers, {len(panels[0])} cases, {pool:.2f} pooled, {med:.2f} median of case medians"
        )
    for name, x in data.items():
        if "-use" not in name:
            continue
        key = name.split("-use")[0]
        if key in data:
            y = data[key]
            if x.keys() != y.keys() or not all(
                x[c][2] and x[c][2] == y[c][2] for c in x
            ):
                raise ValueError("Mismatched paired inputs")
            print(
                key, sum(x[c][3] == y[c][3] for c in x), "/", len(y), "matching streams"
            )


if __name__ == "__main__":
    main()

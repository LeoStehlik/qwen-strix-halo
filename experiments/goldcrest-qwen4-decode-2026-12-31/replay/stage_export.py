import json
import re
from pathlib import Path


def summarize(path, record):
    text = path.read_text()
    assert "GPU stages (ms/window)" in text
    acc = []
    for n in ("prose_4k", "code_4k"):
        size = 3669 if n.startswith("prose") else 5079
        end = text.index(f"strata serve: prompt {size} tokens")
        prior = text[:end]
        a = prior[prior.rindex("strata decode timing: ") :].splitlines()
        head = a[0]
        stages = a[1]
        assert "strata decode GPU stages (ms/window):" in stages
        grab = lambda m: float(re.search(m + r" ([.\d]+)", head).group(1))
        r = dict(
            worker=path.parent.name,
            case=n,
            request_windows=int(head.split()[3]),
            avg_width=grab("avg T"),
            avg_kept_with_base=grab("avg T [0-9.]+,"),
            wall_ms=grab("tokens/window,"),
            draft_ms=grab("draft"),
            verify_ms=grab("verify"),
            expert_ms=round(
                sum(map(float, re.findall("VRAM hits ([0-9.]+)", stages))), 2
            ),
            hc_ms=round(
                sum(
                    map(float, re.findall("hc[01] (?:up|down|norm) ([0-9.]+)", stages))
                ),
                2,
            ),
            head_ms=float(re.search("head ([.0-9]+)", stages)[1]),
            reported_stage_ms=float(re.search("total ([.0-9]+)", stages)[1]),
            timed_windows=int(re.search("over ([0-9]+) windows", stages)[1]),
            timing=head,
            profile=stages,
        )
        acc.append(r)
        print(
            r["worker"],
            n,
            "average ms",
            r["wall_ms"],
            r["draft_ms"],
            r["verify_ms"],
            r["expert_ms"],
            r["hc_ms"],
            r["head_ms"],
        )
    record.extend(acc)


if __name__ == "__main__":
    data = []
    for p in sorted(Path("runs/screen").glob("*-setstages/log")):
        summarize(p, data)
    Path("deliver/stages.json").write_text(json.dumps(data, indent=2) + "\n")

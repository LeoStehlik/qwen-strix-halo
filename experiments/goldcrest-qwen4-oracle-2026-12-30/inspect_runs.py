"""Stream run evidence into portable JSON. Never export model completions, auth or machine paths."""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe


def ids(p):
    return [int(i) for i in p.read_text().split()]


def diff(x, y):
    return next(
        (i for i, (l, r) in enumerate(zip(x, y)) if l != r),
        min(len(x), len(y)) if len(x) != len(y) else None,
    )


def parse(p):
    base = p.parent
    d = json.loads((p / "result.json").read_text())
    c = d["case"]
    ref = base / (c + "-ref") / "output.ids"
    truth = ids(ref)
    actual = ids(p / "output.ids")
    out = (p / "stdout").read_text()
    log = (p / "stderr").read_text()
    assert "sampling greedy" in log
    assert (
        "10240 of 10240" in log
        and "token graph hit path: 10240 resident experts" in log
    )
    assert len(actual) == d["tokens"] and d["token_sha256"] == probe.seqhash(actual)
    assert d["prompt_sha256"] == probe.seqhash(ids(base / "inputs" / (c + ".ids")))
    # A worker may compute more output rows than the remaining answer budget.
    d["first_difference"] = diff(actual, truth)
    if d["name"].endswith("-rampfree"):
        path = base / (d["name"].removesuffix("rampfree") + "mtp") / "output.ids"
        if path.exists():
            d["compared_to_mtp"] = diff(actual, ids(path))
    d["first_end_thought"] = next(
        (i for i, v in enumerate(actual) if v == 248069), None
    )
    d["stop"] = "eos" if d["end_id"] else "length"
    d["used_reference"] = d["ref"]
    d["ref"] = ref.parent.name
    d["proposal_agreement"] = None
    d["proposal_lcp"] = None
    d.setdefault("extra", False)
    d.setdefault("ultra", False)
    d.setdefault("lookup_cap", 0)
    d.setdefault("pattern", None)
    d.setdefault("fixed_mtp", False)
    d.setdefault("ramp", False)
    d.setdefault("adaptive", False)
    if d["mode"] == "replay" and not d["follow"]:
        proposals = ids(base / d["used_reference"] / "output.ids")
        d["proposal_agreement"] = actual == proposals
        d["proposal_lcp"] = (
            diff(actual, proposals) if actual != proposals else len(actual)
        )
    assert d["end_id"] or d["tokens"] == d["limit"]
    if c in ("codefull", "codemore", "chatmore"):
        d["prefix_sha256_513"] = probe.seqhash(actual[:513])
        if c == "codefull":
            d["prefix_sha256_2049"] = probe.seqhash(actual[:2049])
    d["off_path"] = None
    d["first_disagreement"] = None
    if d["follow"]:
        assert actual == truth, p
        mm, nn = re.search(
            r"^follow +([0-9]+) of ([0-9]+) emitted tokens differ from the argmax",
            out,
            re.MULTILINE,
        ).groups()
        assert int(nn) == len(truth)
        d["off_path"] = int(mm)
    if (p / "hashes").exists():
        # Raw predictions before forced replacement, only digest/counts leave the lab
        records = [r.split() for r in (p / "hashes").read_text().splitlines()]
        assert len(records) == len(d["rounds"]) + 1
        raw = []
        for i, (row, commit) in enumerate(
            zip(records, [1] + [a + 1 for t, a, s, ms in d["rounds"]])
        ):
            assert int(row[0]) == i and len(row) == 4 + int(row[2])
            raw.extend(map(int, row[4 : 4 + commit]))
        raw = raw[: len(actual)]
        assert len(raw) == len(actual)
        d["first_disagreement"] = diff(truth, raw)
        d["model_argmax_sha256"] = probe.seqhash(raw)
        if d["follow"]:
            assert sum(l != r for l, r in zip(raw, truth)) == d["off_path"]
    m = re.search(r"^mtp +(\S+) ms/round drafting \((\d+) rounds\)", out, re.MULTILINE)
    d["draft_ms"] = float(m[1]) if m else None
    d["draft_rounds"] = int(m[2]) if m else 0
    m = re.search(
        r"^prefill +(\d+) tokens in (\S+) ms .*?time to first token (\S+) ms",
        out,
        re.MULTILINE,
    )
    d["prefill_n"] = int(m[1])
    d["prefill_ms"] = float(m[2])
    d["first_ms"] = float(m[3])
    d["decode_ms"] = float(
        re.search(r"^decode +\d+ tokens in (\S+) ms", out, re.MULTILINE)[1]
    )
    d["controller"] = dict(
        zip(
            ("iterations", "max_width", "accepted", "offered"),
            map(
                int,
                re.search(
                    r"^speculation +(\d+) rounds of (\d+), drafts accepted (\d+) of (\d+)",
                    out,
                    re.MULTILINE,
                ).groups(),
            ),
        )
    )
    if d["profile"]:
        d["stages"] = [s for s in out.splitlines() if re.match(r"^T\d+ \(n=\d+\):", s)]
    if (p / "noisy.ids").exists():
        noise = ids(p / "noisy.ids")
        d["mutations"] = [i for i, (l, r) in enumerate(zip(truth, noise)) if l != r]
        assert len(noise) == len(truth) and (d["errors"] or d["pattern"])
    for k, v in {
        "errors": 0,
        "seed": 0,
        "hashes": False,
        "context": 262144,
        "keep_pages": False,
        "no_wmma": False,
    }.items():
        d.setdefault(k, v)
    return d


if __name__ == "__main__":
    base = Path(sys.argv[1])
    for p in sorted(base.glob("*/result.json"), key=lambda p: p.stat().st_mtime):
        if p.parent.name == "pilot":
            continue
        row = parse(p.parent)
        print(json.dumps(row, separators=(",", ":"), ensure_ascii=False))

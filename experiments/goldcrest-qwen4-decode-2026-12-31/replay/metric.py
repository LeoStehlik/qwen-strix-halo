"""Small independent check of actual JSON answers. Object order and whitespace are irrelevant."""

import hashlib
import json
import sys
from pathlib import Path


def strict(d):
    if len(d) != len(dict(d)):
        raise ValueError("duplicate key")
    return dict(d)


def same(a, b):
    if type(a) != type(b):
        return False
    if type(a) == list:
        return len(a) == len(b) and all(same(i, j) for i, j in zip(a, b))
    if type(a) == dict:
        return set(a) == set(b) and all(same(a[k], b[k]) for k in a)
    return a == b


def assess(answer, expected):
    a = answer.removesuffix("<|im_end|>").removesuffix("<|endoftext|>").strip()
    try:
        reply = json.loads(a, object_pairs_hook=strict)
    except (ValueError, TypeError):
        return "format"
    return "pass" if same(reply, expected) else "value"


def digest(x):
    return hashlib.sha256(x.encode()).hexdigest()


def summarize(examples, results):
    from collections import Counter

    out = {}
    labels = sorted(set(r["arm"] for r in results))
    key = {r["key"]: r for r in examples}
    lookup = {(r["arm"], r["case"]): r for r in results}
    assert len(lookup) == len(labels) * len(key) == len(results)
    for m in labels:
        by = Counter()
        pairs = Counter()
        status = Counter()
        for k, v in key.items():
            r = lookup[m, k]
            b = lookup["ar", k]
            yes = assess(r["answer"], v["answer"])
            ref = assess(b["answer"], v["answer"])
            status[yes] += 1
            by[v["kind"]] += int(yes == "pass")
            if b["ids"] == r["ids"]:
                pairs["same"] += 1
            elif yes == "pass":
                pairs["both_correct" if ref == "pass" else "gain"] += 1
            else:
                pairs["loss" if ref == "pass" else "both_wrong"] += 1
        out[m] = dict(score=dict(status), kinds=dict(by), against_ar=dict(pairs))
    return out


def main():
    tasks = json.loads(Path("deliver/tasks.json").read_text())
    samples = []
    for p in sys.argv[1:]:
        folder = Path(p)
        for line in (folder / "data.jsonl").read_text().splitlines():
            r = json.loads(line)
            if not r["case"].startswith("check"):
                continue
            samples.append(
                dict(
                    arm=folder.name.split("-")[0]
                    if folder.parent.name == "margins"
                    else folder.name,
                    run=folder.name,
                    case=r["case"],
                    answer=r["text"],
                    ids=r["ids"],
                )
            )
    scores = summarize(tasks, samples)
    print(scores)
    Path("deliver/answers.json").write_text(
        json.dumps(
            dict(scores=scores, samples=samples),
            sort_keys=True,
            indent=2,
            ensure_ascii=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()

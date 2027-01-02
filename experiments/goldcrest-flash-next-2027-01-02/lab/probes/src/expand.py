from pathlib import Path
import struct, json, os, sys, hashlib
from width import parse


def expand(path, publish=False):
    groups = parse(path)
    answers = iter(map(json.loads, (path / "timing.jsonl").read_text().splitlines()))
    out = []
    with (path / "calls.bin").open("rb") as f, (path / "stepwise.bin").open("wb") as g:
        request = -1
        while True:
            b = f.read(40)
            if not b:
                break
            op, pos, n, a, t = struct.unpack("<5q", b)
            data = f.read(a * 51200)
            assert len(data) == a * 51200
            if op == 0:
                request += 1
                if request >= 2 and request % 2 == 0:
                    rec = next(answers)
                    prompt = n
                    assert rec["inputs"] == prompt
                    output = rec["ids"]
                    idx = 0
                    targets = {z["p"]: z for z in groups[request]}
                    out.append(dict(case=rec["case"], outputs=output, inputs=prompt, calls=[]))
                    g.write(b)
                continue
            if request < 2 or request % 2:
                continue
            if op != 3 and pos + n <= prompt - 1:
                g.write(b + data)
                continue
            if op == 3:
                assert pos + n in targets
                if pos + n > prompt:
                    assert output[pos + n - prompt] == t, (
                        rec["case"],
                        pos,
                        n,
                        prompt,
                        t,
                        output[pos + n - prompt],
                        len(output),
                        request,
                    )
                else:
                    assert pos + n == prompt and n == 1
                    anchor = t
            assert a == n
            for j in range(n):
                step = pos + j + 1 - prompt
                if step + 1 >= len(output):
                    break
                assert step == idx, (step, idx, op, t, prompt, pos, j, request)
                tag = output[step]
                if step + prompt in targets:
                    out[-1]["calls"].append(step)
                g.write(struct.pack("<5q", 3, step + prompt - 1, 1, 1, tag))
                g.write(data[j * 51200 : (j + 1) * 51200])
                idx += 1
            out[-1]["steps"] = idx
        assert next(answers, None) == None
    print(
        "n",
        len(out),
        "steps",
        sum(x["steps"] for x in out),
        "complete",
        sum(x["steps"] == len(x["outputs"]) - 1 for x in out),
        "observed calls",
        sum(len(x["calls"]) for x in out),
    )
    print(
        [(x["case"], len(x["outputs"]) - x["steps"]) for x in out if abs(x["steps"] - len(x["outputs"])) > 1][
            :5
        ]
    )
    (path / "stepwise.json").write_text(json.dumps(out))


if __name__ == "__main__":
    expand(Path("runs") / sys.argv[1])

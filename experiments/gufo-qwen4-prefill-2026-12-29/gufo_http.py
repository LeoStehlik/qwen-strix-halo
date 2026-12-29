"""Run one recorded sequence against a local, already loaded Gufo 0.45 server."""

import argparse
import hashlib
import json
from pathlib import Path
from time import monotonic
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent


def post(port, path, **req):
    q = Request(
        f"http://127.0.0.1:{port}" + path,
        data=json.dumps(req).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(q, timeout=240) as res:
        return json.load(res)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompts", type=Path)
    parser.add_argument("run", choices=("gufo1", "gufo2", "clr-gufo-serve"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--port", type=int, required=True)
    opt = parser.parse_args()
    if not 0 < opt.port < 65536:
        parser.error("invalid port")
    rows = [
        r for r in map(json.loads, (HERE / "gufo.jsonl").read_text().splitlines()) if r["run"] == opt.run
    ]
    with opt.output.open("x") as out:
        for i, r in enumerate(rows):
            clear = r["name"] == "clear"
            n = r["n"]
            prompt = (
                "Vanilla cake goes here." if clear else (opt.prompts / f"{n}.txt").read_bytes().decode()
            )
            ids = post(opt.port, "/tokenize", content=prompt)["tokens"]
            h = hashlib.sha256(str(ids).encode()).hexdigest()
            if h != r["prompt"] or len(ids) != n:
                raise ValueError(f"{r['name']} input differs")
            t = monotonic()
            data = post(
                opt.port,
                "/v1/completions",
                model="qwen4-35b-a3b",
                prompt=prompt,
                max_tokens=1 if clear else 8,
                temperature=0,
            )
            wall = monotonic() - t
            a = data["choices"][0]
            m = data["timings"]
            result = dict(
                index=i,
                name=r["name"],
                n=n,
                prompt=h,
                wall_s=wall,
                answer=a["text"],
                finish=a["finish_reason"],
                timings=m,
            )
            print(json.dumps(result), file=out, flush=True)
            print(r["name"], m["prompt_ms"], "ms", m["cache_n"], "reused", flush=True)
            if not clear and (m["cache_n"] or m["prompt_n"] != n or a["text"] != r["answer"]):
                raise ValueError("Check input length, reuse and answer")


if __name__ == "__main__":
    main()

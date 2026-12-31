import json
import os
import socket
import subprocess as sp
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from __main__ import W, digest, inputs, now, say, sha, stop_if_busy, tok


def go(base, name, cases):
    out = base / name
    out.mkdir()
    fixed = next((int(v[5:]) for v in name.split("-") if v.startswith("fixed")), 0)
    mode = name.split("-")[0]
    v43 = mode.startswith("u43")
    std = "std" in name
    drafter = mode[3:]
    assert drafter in ("ar", "mtp", "df")

    assert v43 and not std
    target = Path(os.environ["GUFO_SHARD_ONE"])
    dra = Path(os.environ["GUFO_DRAFT"]) if drafter == "df" else None
    assert (
        target.is_file()
        and target.with_name(target.name.replace("00001", "00002")).is_file()
    )
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("STRATA_", "Q4BENCH_", "GOLDCREST_", "GUFO_"))
    }
    for k in ["ROCM_PATH", "HIP_PATH", "LD_PRELOAD", "PYTHONPATH", "LD_LIBRARY_PATH"]:
        env.pop(k, None)
    exe = Path(os.environ["GUFO"])
    env["LD_LIBRARY_PATH"] = os.environ.get("GUFO_LIBS", "")
    if "-clr" in name:
        env.update(
            GPU_CLR_PROFILE_OUTPUT=str(out / "clr.json"), GPU_FORCE_QUEUE_PROFILING="1"
        )
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    addr = f"http://127.0.0.1:{port}"
    args = [
        str(exe),
        "serve",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "llm",
        "--model",
        str(target),
        "--sessions",
        "1",
        "--context",
        "262144",
        "--served-model-name",
        "bench",
        "--cache-ram-bytes",
        "off",
        "--speculative",
        {"ar": "off", "mtp": "mtp", "df": "dflash2"}[drafter],
    ]
    if drafter == "df":
        assert (
            sha(dra)
            == "a03cca1d7211e663fd032689fe8c128c7d7e8cb47f19632747875fa75cee0cac"
        )
        args += ["--dflash-model", str(dra)]
    (out / "setup.json").write_text(
        json.dumps(dict(command=args, worker=sha(exe)), indent=2)
    )

    def post(path, body):
        return urlopen(
            Request(
                addr + path,
                data=json.dumps(body).encode(),
                headers={
                    "Content-Type": "application/json",
                    "Accept": "text/event-stream"
                    if body.get("stream")
                    else "application/json",
                },
            ),
            timeout=280,
        )

    def request(key, txt, cap):
        stop_if_busy()
        with post("/tokenize", dict(content=txt)) as u:
            ids = json.load(u)["tokens"]
        if key:
            assert ids == inputs[key], (key, len(ids), ids[:8])
        body = dict(
            model="bench",
            prompt=txt,
            max_tokens=cap,
            temperature=0,
            stream=True,
            stream_options={"include_usage": True},
            ignore_eos=True,
            cache_prompt=False,
            cache_persist=False,
        )
        start = now()
        times = []
        text = []
        usage = {}
        tim = {}
        cached = 0
        finish = None
        with post("/v1/completions", body) as u:
            for raw in u:
                if not raw.startswith(b"data:"):
                    continue
                line = raw[5:].strip()
                if line == b"[DONE]":
                    break
                if not line:
                    continue
                e = json.loads(line)
                if e.get("error"):
                    raise RuntimeError(e["error"])
                c = (e.get("choices") or [{}])[0]
                piece = c.get("text") or c.get("delta", {}).get("content")
                if piece:
                    times.append(now() - start)
                    text.append(piece)
                if c.get("finish_reason"):
                    finish = c["finish_reason"]
                usage.update(e.get("usage") or {})
                tim.update(e.get("timings") or {})
                cached = max(
                    cached,
                    usage.get("cached_tokens", 0),
                    tim.get("cache_n", 0),
                    (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
                )
        wall = now() - start
        if key is None:
            return
        count = usage["completion_tokens"]
        delta = times[-1] - times[0]
        assert usage["prompt_tokens"] == len(ids)
        res = "".join(text)
        d = dict(
            case=key,
            inputs=len(ids),
            prompt_hash=digest(ids),
            output_tokens=count,
            text=res,
            cached=cached,
            first=times[0],
            decode_wall=delta,
            wall=wall,
            decode_tps=(count - 1) / delta if delta else 0,
            prefill_ms=tim.get("prompt_ms"),
            times=times,
            done=finish,
            usage=usage,
            gufo_times={
                k: v for k, v in tim.items() if not isinstance(v, (list, dict))
            },
        )
        with open(out / "data.jsonl", "a") as f:
            print(json.dumps(d), file=f)
        say(
            name,
            key,
            count,
            cached,
            round(d["first"], 3),
            round(d["decode_tps"], 2),
            tim.get("draft_rounds"),
            usage.get("draft_tokens_accepted"),
        )
        if cached or count != cap:
            raise RuntimeError((key, cached, count))

    start = now()
    say("loading", name)
    with open(out / "log", "wb") as log:
        p = sp.Popen(args, stdin=sp.DEVNULL, stdout=log, stderr=log, cwd=out, env=env)
        try:
            while p.poll() is None and now() - start < 180:
                try:
                    with urlopen(addr + "/v1/models", timeout=2) as u:
                        if u.status == 200:
                            break
                except (OSError, URLError):
                    pass
                time.sleep(0.5)
            else:
                raise RuntimeError((name, p.poll(), "did not become ready"))
            say("ready", name, round(now() - start, 1))
            request(
                "warmup",
                "List the numbers from one through fifty in words, separated by commas.",
                16,
            )
            for key in cases:
                if fixed:
                    request(key, tok.decode(inputs[key]), max(2, fixed))
                else:
                    request(
                        key,
                        (W / "bertens/data/speed" / f"{key}.txt").read_text(),
                        int(os.getenv("OUTPUT_CAP", 128)),
                    )
        except HTTPError as exc:
            print(exc.read()[:380], file=sys.stderr)
            raise
        finally:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(15)
                except sp.TimeoutExpired:
                    p.kill()
                    p.wait()
    say("finished", name, round(now() - start, 2))

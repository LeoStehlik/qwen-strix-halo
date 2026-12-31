import hashlib
import json
import os
import shutil
import signal
import subprocess as sp
import sys
import threading
import time
from pathlib import Path

W = Path(__file__).parent.resolve()
sys.path.insert(0, str(W))
sys.path.insert(0, str(Path(os.environ["SOURCE"]) / "tools" / "tiercel"))
os.umask(0o077)
GC = Path(os.environ["RELEASE"])
C = json.loads((GC / "profile.json").read_text())
import qwen_r2_inputs as inp

tok = inp.tokenizer(Path(C["tokenizer"]))
order = ["prose_4k", "code_4k", "prose_32k", "code_32k", "prose_128k", "code_128k"]


def row(p):
    return list(map(int, p.read_text().strip().split(",")))


inputs = {s: row(W / "bertens/data/speed" / f"{s}.ids") for s in order}
for test in (W / "held").glob("*.ids"):
    inputs[test.stem] = list(map(int, test.read_text().split()))
inputs["warmup"] = tok.encode(
    "List the numbers from one through fifty in words, separated by commas.",
    parse_special=True,
)


def sha(x):
    return hashlib.sha256(Path(x).read_bytes()).hexdigest()


def digest(a):
    return hashlib.sha256(" ".join(map(str, a)).encode()).hexdigest()


def now():
    return time.monotonic_ns() / 1e9


def say(*s):
    print(time.strftime("%H:%M:%S", time.gmtime()), *s, flush=True)


def stop_if_busy():
    if (W / "halt").exists():
        raise RuntimeError("User requested stop")


def gold(base, name, case_list):
    out = base / name
    out.mkdir()
    mode = name.split("-")[0]
    paper = "paper" in name.split("-")[2:]
    fixed = next((int(v[5:]) for v in name.split("-") if v.startswith("fixed")), 0)
    cold = "cold" in name.split("-")[2:]
    args = C["args"].copy()
    if "--vision" in args:
        args.remove("--vision")

    def alter(flag, val):
        i = args.index(flag)
        args[i : i + 2] = [] if val == None else [flag, str(val)]

    def get(flag):
        return args[args.index(flag) + 1]

    shutil.copyfile(get("--expert-profile"), out / "profile.bin")
    alter("--expert-profile", out / "profile.bin")
    alter("--conversation-cache-mib", 0)
    runtime = dict(C["env"])
    runtime.update(
        STRATA_SESSION_TOKENIZER_DIR=C["tokenizer"],
        STRATA_INSTALL_DIR=str(out),
        STRATA_MANIFEST=str(out / "manifest.json"),
        OMP_NUM_THREADS="3",
        OPENBLAS_NUM_THREADS="1",
        LD_LIBRARY_PATH=":".join(C["lib_dirs"]),
        STRATA_SPEC_TRACE=str(out / "trace"),
        STRATA_DRAFT_LOG="1",
        STRATA_R9700_Q4_DRAFT_TRACE="1",
    )
    if mode == "ar":
        alter("--mtp", None)
        args += ["--suffix-draft", "0", "--lookup-max-t", "0"]
    elif mode.startswith("df"):
        path = Path(os.environ["GOLD_DRAFT"])
        assert (
            sha(path)
            == "5998c27230a728413d0011a3f9522ea9f856b1ccd8d7f078c4a3335b62ff008b"
        )
        cap = int(mode[2])
        alter("--spec", cap)
        args += [
            "--draft",
            "dflash2",
            "--draft-model",
            str(path),
            "--draft-fallback",
            "none",
            "--draft-conf",
            "0.35",
            "--draft-cap",
            str(cap),
        ]
        if "h" in mode[3:]:
            args += ["--hybridspec"]
            runtime["STRATA_HYBRIDSPEC_LOG"] = "1"
    elif mode != "mtp":
        raise ValueError(name)
    exe = C["exe"]
    if (W / "variants.py").exists():
        import variants

        exe = variants.add(name, exe, args, runtime)
    if exe == C["exe"]:
        assert (
            sha(exe)
            == "9cc8a1b4912251da157ca715b94a85c11c35fc5b99d186e4e1b7135b7c40499a"
        )
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("STRATA_", "Q4BENCH_", "GOLDCREST_"))
    }
    env.update(runtime)
    args = [exe, "--serve", *args]
    (out / "setup.json").write_text(
        json.dumps(dict(command=args, env=runtime, worker=sha(exe)), indent=2)
    )
    start = now()
    say("loading", name)
    with open(out / "log", "wb") as log:
        spawned = now()
        p = sp.Popen(
            args,
            stdin=sp.PIPE,
            stdout=sp.PIPE,
            stderr=log,
            cwd=out,
            env=env,
            bufsize=65536,
        )

        def line():
            got = p.stdout.readline()
            ts = now()
            parts = got.decode().split()
            if not parts or parts[0] in ("ERR", "FATAL"):
                raise RuntimeError((name, p.poll(), got[:230]))
            return parts, ts

        def task(key, ids, cap):
            stop_if_busy()
            opts = "logprobs=5" if key and paper else "ckpt=0"
            buf = ("GEN %d %s " % (cap, opts) + ",".join(map(str, ids)) + "\n").encode()
            t = now()
            p.stdin.write(buf)
            p.stdin.flush()
            a = []
            times = []
            used = 0
            events = []
            while 1:
                v, ts = line()
                if v[0] == "T":
                    a.append(int(v[1]))
                    times.append(ts - t)
                elif v[0] == "DONE":
                    break
                else:
                    if v[0] == "REUSED":
                        used = int(v[1])
                    if len(events) < 12:
                        events.append(v[:12])
            assert int(v[1]) == len(a) and int(v[2]) == len(ids) and a, v
            if key is None:
                return
            d = dict(
                case=key,
                inputs=len(ids),
                prompt_hash=digest(ids),
                output_tokens=len(a),
                ids=a,
                text=tok.decode(a),
                output_hash=digest(a),
                cached=used,
                first=times[0],
                decode_wall=times[-1] - times[0],
                wall=ts - t,
                decode_tps=(len(a) - 1) / (times[-1] - times[0]) if len(a) > 1 else 0,
                prefill_ms=float(v[3]),
                times=times,
                done=v,
                events=events,
            )
            if cold:
                d.update(
                    proc_ready=ready - spawned,
                    ready_to_write=t - ready,
                    launch_to_first=t - spawned + times[0],
                    order=case_list.index(key),
                )
            with open(out / "data.jsonl", "a") as f:
                print(json.dumps(d), file=f)
            say(
                name,
                key,
                len(a),
                used,
                round(d["first"], 3),
                round(d["decode_tps"], 2),
                d["output_hash"][:8],
                v[4:15],
            )
            if used or (
                len(a) != cap and (key == "warmup" or (key in order and cap <= 128))
            ):
                raise RuntimeError((key, used, len(a), v))

        try:
            while line()[0][0] != "READY":
                pass
            ready = now()
            say("ready", name, round(ready - start, 1))
            for key in case_list if cold else ["warmup", *case_list]:
                timer = None
                if key == "warmup" and "-use" in name:

                    def cancel_init():
                        if p.poll() is None:
                            say("timeout", name, "warmup exceeded 16 seconds")
                            p.send_signal(signal.SIGINT)

                    timer = threading.Timer(16.0, cancel_init)
                    timer.daemon = True
                    timer.start()
                try:
                    task(
                        key,
                        inputs[key],
                        fixed + 1
                        if fixed and key != "warmup"
                        else 8
                        if paper
                        else 16
                        if key == "warmup" or cold
                        else (
                            512 + 1
                            if "_" not in key
                            else (int(os.getenv("OUTPUT_CAP", 128)))
                        ),
                    )
                finally:
                    if timer:
                        timer.cancel()
                        timer.join()
                task(None, [111, 21, 32, 14], 1)
            p.stdin.write(b"QUIT\n")
            p.stdin.flush()
            assert p.wait(timeout=45) == 0
        finally:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(7)
                except sp.TimeoutExpired:
                    p.kill()
                    p.wait()
    say("finished", name, round(now() - start, 2))


if __name__ == "__main__":
    base = Path(sys.argv[1]).resolve()
    base.mkdir(exist_ok=False, parents=True)
    for line in (W / "bertens.manifest").read_text().splitlines():
        want, path = line.split("  ", 1)
        if sha(W / "bertens" / path) != want:
            raise RuntimeError(f"Dataset mismatch for {path}")
    for key in order:
        raw = (W / "bertens/data/speed" / f"{key}.txt").read_text()
        assert tok.encode(raw, parse_special=True) == inputs[key]
        assert tok.decode(inputs[key]) == raw
    for arg in sys.argv[2:]:
        stop_if_busy()
        name, sep, small = arg.partition(":")
        cases = small.split(",") if sep else order
        if name.startswith("u"):
            from gufo_local import go

            go(base, name, cases)
        else:
            gold(base, name, cases)

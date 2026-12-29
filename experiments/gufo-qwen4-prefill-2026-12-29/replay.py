"""Replay a recorded native Strata run with a local model. No server, network or service changes."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess as sp
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read_reply(proc):
    line = proc.stdout.readline().strip()
    if not line or line.startswith(("ERR", "FATAL")):
        raise RuntimeError(f"worker stopped: {line[:300]}, status {proc.poll()}")
    return line.split()


def query(proc, line, expected, score_path):
    proc.stdin.write(line + "\n")
    proc.stdin.flush()
    result = dict(name=expected["name"], n=expected["n"], prompt=expected["prompt"], reuse=0, ans=[], lp=[])
    while True:
        v = read_reply(proc)
        if v[0] == "T":
            result["ans"].append(int(v[1]))
        elif v[0] == "LP":
            result["lp"].append(v[1:])
        elif v[0] == "REUSED":
            result["reuse"] = int(v[1])
        elif v[0] == "DONE":
            result["done"] = v
            result["ms"] = float(v[3])
            break
    if len(result["ans"]) != int(v[1]) or int(v[2]) != result["n"] or not result["ans"]:
        raise RuntimeError("unexpected worker counts")
    scores = score_path.read_bytes()
    if len(scores) != 4 * 248320:
        raise ValueError("unexpected first logits size")
    result["scores"] = hashlib.sha256(scores).hexdigest()
    result["differences"] = [
        field for field in ("scores", "ans", "lp", "reuse") if result[field] != expected[field]
    ]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("prompts", type=Path)
    parser.add_argument("run", help="e.g. originalA or trialA")
    parser.add_argument("binary", type=Path)
    parser.add_argument("model", type=Path, help="directory with pack/, trunk40.gguf and mtp/")
    parser.add_argument("ple", type=Path, help="BF16 per-layer embeddings")
    parser.add_argument("profile", type=Path, help="prepared expert profile.bin")
    parser.add_argument("output", type=Path, help="new directory for scores, replies and stderr")
    parser.add_argument("--limit", type=int, help="first N worker calls including spacers")
    a = parser.parse_args()
    spec = json.loads((HERE / "runs.json").read_text())[a.run]
    commands = sp.check_output(
        [sys.executable, "-ISB", HERE / "emit.py", a.checkout, a.prompts, a.run], text=True
    ).splitlines()
    rows = [
        r for r in map(json.loads, (HERE / "strata.jsonl").read_text().splitlines()) if r["run"] == a.run
    ]
    if len(commands) != len(rows) or not rows or (a.limit is not None and a.limit < 1):
        parser.error("check requested run and limit")
    root = a.model.resolve()
    out = a.output.resolve()
    paths = {
        "pack": root / "pack",
        "mtp": root / "mtp",
        "trunk40.gguf": root / "trunk40.gguf",
        "Qwen4-35B-A3B-engram-BF16.gguf_file": a.ple.resolve(),
        "profile.bin": out / "profile.bin",
    }
    for f in [
        a.profile,
        a.binary,
        root / "pack" / "tokenizer",
        *(v for k, v in paths.items() if k != "profile.bin"),
    ]:
        if not f.exists():
            parser.error(f"missing {f.name}")
    args = [str(a.binary.resolve())] + [str(paths.get(t, t)) for t in spec["args"][1:]]
    env = {k: v for k, v in os.environ.items() if not k.startswith("STRATA_")}
    env.update(spec["env"])
    env.update(
        STRATA_SESSION_TOKENIZER_DIR=str(root / "pack" / "tokenizer"),
        STRATA_INSTALL_DIR=str(out),
        STRATA_MANIFEST=str(out / "manifest.json"),
        STRATA_DUMP_FIRST_LOGITS=str(out / "first"),
        OMP_NUM_THREADS="3",
        OPENBLAS_NUM_THREADS="1",
    )
    out.mkdir(mode=0o700)
    shutil.copyfile(a.profile, paths["profile.bin"])
    actual = hashlib.sha256(a.binary.read_bytes()).hexdigest()
    print(f"worker SHA-256 {actual}, matches recorded executable: {actual == spec['binary']}")
    different = 0
    with (out / "worker.log").open("w") as log, (out / "replay.jsonl").open("w") as results:
        proc = sp.Popen(args, stdin=sp.PIPE, stdout=sp.PIPE, stderr=log, cwd=out, env=env, text=True)
        try:
            while read_reply(proc)[0] != "READY":
                pass
            for i, (command, ref) in enumerate(zip(commands[: a.limit], rows[: a.limit])):
                row = query(proc, command, ref, out / f"first.{i}")
                print(json.dumps(row), file=results, flush=True)
                print(row["name"], row["ms"], "ms", row["differences"], flush=True)
                different += bool(row["differences"])
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            if proc.wait(timeout=30):
                raise RuntimeError("nonzero worker exit")
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except sp.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    if different:
        raise SystemExit(f"{different} requests differed from the recorded run")


if __name__ == "__main__":
    main()

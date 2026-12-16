#!/usr/bin/env python3
"""Replay the recorded token IDs on an idle Linux worker, or verify its raw capture."""

import argparse
import csv
import hashlib
import json
import os
import signal
import subprocess
import time
from pathlib import Path

OLD = Path(__file__).resolve().parent.parent / "qwen4-fused-injection-2026-12-16"
CONFIG = json.loads((OLD / "setup.json").read_text())
MODES = {"control": None, "exact": "1", "compare": "2"}
FIELDS = ("binary", "pack", "trunk", "ple", "expert_profile", "mtp", "runtime", "tuning")


def require(ok, label):
    if not ok:
        raise RuntimeError(label)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replay(folder, suite, mode, receive, send=None):
    ref = {"quick": "baseA", "standard": "trialA1", "long": "longA", "short64": "longA"}[suite]
    expected = json.loads((OLD / "outputs.json").read_text())[ref]
    with (OLD / "cases.csv").open(newline="") as f:
        scores = {m["case"]: m["first_scores_sha256"] for m in csv.DictReader(f) if m["run"] == ref}
    tests = json.loads((OLD / ("long.json" if ref == "longA" else "cases.json")).read_text())
    if suite == "short64":
        tests = tests[:9]
    if suite == "quick":
        tests = [(k, ids, min(limit, 32)) for k, ids, limit in tests if k in expected]

    def read():
        line = receive.readline().strip()
        require(line and not line.startswith("ERR"), line or "missing engine output")
        return line.split()

    previous = []
    resident = False
    while True:
        row = read()
        resident |= "expert_slots=10240" in row
        if row[0] == "READY":
            break
    require(resident, "expert cache size differs from the control")
    for i, (name, ids, limit) in enumerate(tests):
        if ids is None:
            ids = previous + CONFIG["follow_up_tail"]
        started = time.monotonic()
        if send:
            send.write(f"GEN {limit} " + ",".join(map(str, ids)) + "\n")
            send.flush()
        reused, tokens = 0, []
        while True:
            message = read()
            if message[0] == "T":
                tokens.append(int(message[1]))
            elif message[0] == "REUSED":
                reused = int(message[1])
            elif message[0] == "DONE":
                break
        wall = round(time.monotonic() - started, 6) if send else None
        require(int(message[2]) == len(ids) and int(message[1]) == len(tokens), name + " counts")
        require("experts_streamed=0" in message, name + " streamed experts")
        require(not reused or name.startswith("warm"), name + " unexpected reuse")
        require(tokens == expected[name]["tokens"], name + " different generated tokens")
        require(digest(folder / f"logits.{i}") == scores[name], name + " different first scores")
        previous = ids + tokens
        print(
            json.dumps(
                {
                    "mode": mode,
                    "case": name,
                    "prompt": len(ids),
                    "reused": reused,
                    "pp_ms": float(message[3]),
                    "generated": len(tokens),
                    "decode_ms": float(message[4]),
                    "wall_s": wall,
                }
            ),
            flush=True,
        )
    lines = (folder / "stderr").read_text().splitlines()
    checks = [line for line in lines if line.startswith("strata halo_inject_check ")]
    require(bool(checks) == bool(MODES[mode]), "check the selected binary, build, card, runtime and mode")
    require(all(f"mode={MODES[mode]} differing_values=0/" in line for line in checks), "arithmetic mismatch")
    if mode == "compare":
        blocks = sum(
            (len(ids) - 7 + 4095) // 4096
            for name, ids, _ in tests
            if name.startswith(("cold", "edge", "schema_"))
        )
        require(len(checks) == blocks * 80, "incomplete per-projection check")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--suite", choices=("quick", "standard", "long", "short64"), default="standard")
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--capture", type=Path, help="Read an existing stdout, stderr and logits.* capture")
    choice.add_argument("--run", type=Path, help="Run one new isolated worker in a new directory")
    for field in FIELDS:
        parser.add_argument("--" + field.replace("_", "-"), type=Path)
    args = parser.parse_args()
    if args.capture:
        with (args.capture / "stdout").open() as f:
            replay(args.capture, args.suite, args.mode, f)
        return
    paths = {}
    for key in FIELDS:
        value = getattr(args, key)
        if value is None or not value.exists():
            parser.error("missing path for " + key)
        paths[key] = str(value.resolve())
    require(digest(args.tuning) == CONFIG["tuning"]["sha256"], "wrong tuning file")
    require(digest(args.expert_profile) == CONFIG["expert_profile_sha256"], "wrong expert profile")
    command = [paths["binary"]] + [v.format(**paths) for v in CONFIG["arguments"]]
    env = {
        k: os.environ[k]
        for k in ("HOME", "USER", "PATH", "LANG", "TMPDIR", "XDG_RUNTIME_DIR")
        if k in os.environ
    }
    env.update({k: v.format(**paths) for k, v in CONFIG["env"].items()})
    if MODES[args.mode]:
        env["STRATA_HALO_Q4_INJECT_EXACT"] = MODES[args.mode]
    folder = args.run.resolve()
    folder.mkdir(mode=0o700)
    env["STRATA_DUMP_FIRST_LOGITS"] = str(folder / "logits")
    env["STRATA_MANIFEST"] = str(folder / "manifest.json")
    (folder / "run.json").write_text(
        json.dumps({"suite": args.suite, "mode": args.mode, "binary": digest(args.binary)})
    )

    def timeout(*_):
        raise TimeoutError("worker timeout")

    signal.signal(signal.SIGALRM, timeout)
    with (folder / "stderr").open("w") as err, (folder / "stdout").open("w") as log:
        proc = subprocess.Popen(
            command,
            cwd=folder,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err,
            text=True,
            bufsize=1,
        )

        class Capture:
            def readline(self):
                line = proc.stdout.readline()
                log.write(line)
                return line

        try:
            signal.alarm(720)
            replay(folder, args.suite, args.mode, Capture(), proc.stdin)
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            require(proc.wait(timeout=20) == 0, "engine exit")
        finally:
            signal.alarm(0)
            if proc.poll() is None:
                proc.kill()
                proc.wait()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Replay one Qwen4 run on an idle gfx1151 or check an existing raw stdout capture."""

import argparse
import hashlib
import json
import os
import signal
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIXTURES = HERE.parent / "qwen4-fused-injection-2026-12-16"
SETUP = json.loads((FIXTURES / "setup.json").read_text())
RUNS = json.loads((HERE / "runs.json").read_text())
PROFILES = json.loads((HERE / "profiles.json").read_text())
EXPECTED = json.loads((HERE / "outputs.json").read_text())
PATHS = ("binary", "runtime", "tuning", "pack", "trunk", "ple", "expert_profile", "mtp", "dflash")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def cases(suite):
    if suite == "standard":
        return json.loads((FIXTURES / "cases.json").read_text())
    long = json.loads((FIXTURES / "long.json").read_text())
    if suite == "large":
        return long[:4]
    require(suite == "sql", "unknown suite")
    return [long[0], *long[9:14], long[3]]


def run(label, reader, writer=None, raw=None):
    def get():
        line = reader.readline()
        require(line and not line.startswith("ERR"), line[:100] or "worker closed")
        if raw:
            raw.write(line)
        return line.split()

    meta = RUNS[label]
    info_seen = False
    while True:
        row = get()
        if row[0] == "INFO":
            info_seen = True
            require("expert_slots=10240" in row, "experts are not fully resident")
            require("mtp_max=" + str(meta["engine_info"]["mtp_max"]) in row, "wrong draft setting")
        if row[0] == "READY":
            require(info_seen, "missing worker INFO")
            break
    previous = []
    for case, ids, cap in cases(meta["suite"]):
        if ids is None:
            ids = previous + SETUP["follow_up_tail"]
        started = time.monotonic()
        if writer:
            writer.write(f"GEN {cap} {','.join(map(str, ids))}\n")
            writer.flush()
        tokens = []
        while True:
            row = get()
            if row[0] == "T":
                tokens.append(int(row[1]))
            elif row[0] == "DONE":
                break
        elapsed = round(time.monotonic() - started, 6) if writer else None
        require(int(row[2]) == len(ids) and int(row[1]) == len(tokens), case + " counts")
        require("experts_streamed=0" in row, case + " streamed experts")
        require(tokens == EXPECTED[label][case]["tokens"], case + " generated token mismatch")
        previous = ids + tokens
        print(
            json.dumps(
                {
                    "case": case,
                    "prompt": len(ids),
                    "cached": int(row[8]),
                    "drafts_accepted": int(row[6]),
                    "drafts_offered": int(row[7]),
                    "pp_ms": float(row[3]),
                    "generated": len(tokens),
                    "decode_ms": float(row[4]),
                    "elapsed_s": elapsed,
                }
            )
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label", choices=sorted(RUNS))
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--capture", type=Path, help="Existing worker stdout with token events")
    group.add_argument("--run", type=Path, help="New directory for an isolated worker")
    for field in PATHS:
        parser.add_argument("--" + field.replace("_", "-"), type=Path)
    args = parser.parse_args()
    if args.capture:
        with args.capture.open() as stream:
            run(args.label, stream)
        return
    profile = RUNS[args.label]["profile"]
    cfg = PROFILES[profile]
    paths = {}
    for key in PATHS:
        if key == "dflash" and profile != "df5":
            continue
        p = getattr(args, key)
        require(p and p.exists(), "missing " + key)
        paths[key] = str(p.resolve())
    checks = {"binary": cfg["binary_sha256"], "expert_profile": SETUP["expert_profile_sha256"]}
    checks["tuning"] = SETUP["tuning"]["sha256"]
    if profile == "df5":
        checks["dflash"] = "5998c27230a728413d0011a3f9522ea9f856b1ccd8d7f078c4a3335b62ff008b"
    for key, wanted in checks.items():
        require(
            hashlib.sha256(Path(paths[key]).read_bytes()).hexdigest() == wanted, key + " SHA-256"
        )
    folder = args.run.resolve()
    folder.mkdir(mode=0o700)
    env = {
        k: v
        for k, v in os.environ.items()
        if k in ("HOME", "USER", "PATH", "LANG", "SHELL", "XDG_RUNTIME_DIR", "TMPDIR", "TZ")
    }
    env.update({k: v.format(**paths) for k, v in cfg["env"].items()})
    env["STRATA_MANIFEST"] = str(folder / "manifest.json")
    cmd = [paths["binary"], *[v.format(**paths) for v in cfg["arguments"]]]

    def timeout(*_):
        raise TimeoutError("worker deadline")

    signal.signal(signal.SIGALRM, timeout)
    with (folder / "stderr").open("w") as err, (folder / "stdout").open("w") as log:
        proc = subprocess.Popen(
            cmd,
            cwd=folder,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err,
            text=True,
            bufsize=1,
        )
        try:
            signal.alarm(720)
            run(args.label, proc.stdout, proc.stdin, log)
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            require(proc.wait(timeout=15) == 0, "engine exit code")
        finally:
            signal.alarm(0)
            if proc.poll() is None:
                proc.kill()
                proc.wait()


if __name__ == "__main__":
    main()

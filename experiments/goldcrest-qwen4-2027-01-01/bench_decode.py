#!/usr/bin/env python3
"""Measure one Goldcrest process on the six pinned Strix prompts. No HTTP, tools or network access."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

# JohannesBertens/strix-benchmarks, commit 2b048ecd0f2e9a0936e390e605890e3b55034d17.
# The digest covers decimal token IDs joined by single spaces without a final newline.
INPUTS = {
    "prose_4k": (3669, "b4a5a72c6cf22c2ff22297a8cf3fd16cc62516343459197a5b27f715049f709b"),
    "code_4k": (5079, "355538f947a9f6f325a9010b85139d99a9914363f23252d7ad6b489d4934ff8b"),
    "prose_32k": (31269, "67e6e1464ceeda2e3af20b5bae6db9e4fa7426f028f576bd8726fc84a60a615e"),
    "code_32k": (43441, "dadd762987963c9867c89a7d09f6a1d8291f4ed3ac8f67491964416a5af00d55"),
    "prose_128k": (126126, "61436d4efb9d6e0b3f34adc9d9820377f3ffc488f824b4f01d191c2472178260"),
    "code_128k": (175533, "1477c3ba14b69138b04d5a603184b0dc9f13adf66a1a74fd49ece4537710cea7"),
}
WARMUP = [826, 279, 4947, 494, 799, 1472, 31347, 303, 4105, 11, 18101, 539, 73982, 13]


def digest(ids):
    return hashlib.sha256(" ".join(map(str, ids)).encode("ascii")).hexdigest()


def prompts(directory):
    result = {}
    for key, (count, expected) in INPUTS.items():
        path = directory / (key + ".ids")
        ids = [int(x) for x in path.read_text(encoding="ascii").strip().split(",")]
        if len(ids) != count or digest(ids) != expected:
            raise ValueError(f"{path} differs from the published prompt")
        result[key] = ids
    return result


def line(worker):
    data = worker.stdout.readline()
    received = time.monotonic_ns()
    parts = data.decode("utf-8").split()
    if not parts or parts[0] in ("ERR", "FATAL"):
        raise RuntimeError(f"Worker error or unexpected EOF {data[:200]!r}")
    return parts, received


def request(worker, name, ids, cap):
    payload = f"GEN {cap} ckpt=0 {','.join(map(str, ids))}\n".encode("ascii")
    tokens, times, reused = [], [], 0
    start = time.monotonic_ns()
    worker.stdin.write(payload)
    worker.stdin.flush()
    while True:
        response, at = line(worker)
        if response[0] == "T":
            tokens.append(int(response[1]))
            times.append(at - start)
        elif response[0] == "REUSED":
            reused = int(response[1])
        elif response[0] == "DONE":
            break
    if len(response) < 6 or not tokens or int(response[1]) != len(tokens) or int(response[2]) != len(ids):
        raise ValueError(f"Inconsistent worker counts for {name}")
    if reused or len(tokens) > cap or not (response[5] == "stop" or (len(tokens) == cap and response[5] == "length")):
        raise ValueError(f"Unexpected reuse or stop for {name}")
    return dict(case=name, inputs=len(ids), prompt_hash=digest(ids), cap=cap,
                output_tokens=len(tokens), output_hash=digest(tokens), cached=reused,
                finish=response[5], prefill_ms=float(response[3]), first_ns=times[0],
                wall_ns=at-start, gaps_ns=[b-a for a, b in zip(times, times[1:])])


def measure(argv, cases, cap):
    worker = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=65536)
    try:
        while line(worker)[0][0] != "READY":
            pass
        for key, ids in [("warmup", WARMUP), *cases]:
            row = request(worker, key, ids, 16 if key == "warmup" else cap)
            if key == "warmup":
                if row["output_tokens"] != 16:
                    raise ValueError("Warm-up ended early")
            else:
                yield row
            # The original comparison sends an unmeasured one-token request
            # to separate successive cold prompts, including after warm-up.
            request(worker, "separator", [111, 21, 32, 14], 1)
        worker.stdin.write(b"QUIT\n")
        worker.stdin.flush()
        if worker.wait(timeout=45):
            raise RuntimeError("The worker failed while exiting")
    finally:
        if worker.poll() is None:
            worker.terminate()
            try:
                worker.wait(timeout=8)
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait()
        worker.stdin.close()
        worker.stdout.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--inputs", type=Path, required=True, help="directory with the six .ids files")
    parser.add_argument("--package", type=Path, required=True, help="unpacked release")
    parser.add_argument("--output", type=Path, required=True, help="new JSON Lines file")
    parser.add_argument("--limit", type=int, default=512, choices=(512, 1024))
    parser.add_argument("--reverse", action="store_true", help="reverse the order of the six prompts")
    args, launch = parser.parse_known_args()
    if launch[:1] == ["--"]:
        launch.pop(0)
    reserved = {"--check", "--stdio", "--state-dir", "--conversation-cache-mib", "--persist-conversations"}
    if any(x.split("=")[0] in reserved for x in launch):
        parser.error("This benchmark controls stdio, state and cache options")
    cases = list(prompts(args.inputs).items())
    if args.reverse:
        cases.reverse()
    if not (args.package / "start.py").is_file():
        parser.error("missing package launcher")
    with tempfile.TemporaryDirectory() as state, args.output.open("x", encoding="utf-8") as f:
        command = [sys.executable, "-B", str(args.package / "start.py"), "--stdio", "--state-dir", state,
                   "--conversation-cache-mib", "0", *launch]
        gaps = []
        for row in measure(command, cases, args.limit):
            print(json.dumps(row, separators=(",", ":")), file=f, flush=True)
            gaps.extend(row["gaps_ns"])
            print(row["case"], row["output_tokens"], row["finish"], row["output_hash"], flush=True)
    if not gaps or sum(gaps) <= 0:
        raise ValueError("No measurable decode intervals")
    print(f"{len(gaps)} intervals in {sum(gaps) / 1e9:.6f} seconds, {len(gaps) * 1e9 / sum(gaps):.3f} tok/s")


if __name__ == "__main__":
    main()

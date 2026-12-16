#!/usr/bin/env python3
"""Replay the eight synthetic prompts using the pinned Qwen4 package on an idle host."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
TAIL = ("<|im_end|>\n<|im_start|>user\nRepeat only the five digit validation code from the beginning."
        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
ANSWERS = {"smoke": "1141", "warm0": "82047", "warm3": "82050", "branch": "531"}
EXACT = {"STRATA_HALO_Q4_EXACT": "1", "STRATA_Q8_PACKED": "1", "STRATA_Q8_INPLACE": "1"}
PROFILES = {
    "reference": EXACT,
    "lean": dict(EXACT, STRATA_PF_GEMM="1", STRATA_HIP_WMMA="1", STRATA_HC_UPMIX="1"),
    "fast": {"STRATA_HALO_Q4_EXACT": "0"},
    "fast-int8": {"STRATA_HALO_Q4_EXACT": "0", "STRATA_PF_FUSED": "0"},
}


def read_line(out):
    line = out.readline()
    if not line or line.startswith("ERR"):
        raise RuntimeError(line.strip() or "Engine exited early")
    return line.split()


def replay(out, inp, tokenizer, profile):
    prompts = (HERE / "cases.json").read_bytes()
    if hashlib.sha256(prompts).hexdigest() != "617b09255ea12ffed58e653b1beb54d10f608ac5cc45b9f604f5cd40ed75f3df":
        raise RuntimeError("Prompt fixture changed")
    while read_line(out)[:1] != ["READY"]:
        pass
    previous = []
    for case, ids, cap in json.loads(prompts):
        if ids is None:
            ids = previous + tokenizer.encode(TAIL, parse_special=True)
        started = time.monotonic()
        if inp:
            inp.write(f"GEN {cap} " + ",".join(map(str, ids)) + "\n")
            inp.flush()
        reused, tokens = 0, []
        while True:
            row = read_line(out)
            if row[:1] == ["REUSED"]:
                reused = int(row[1])
            elif row[:1] == ["T"]:
                tokens.append(int(row[1]))
            elif row[:1] == ["DONE"]:
                break
        wall = round(time.monotonic() - started, 3) if inp else None
        if int(row[2]) != len(ids) or int(row[1]) != len(tokens):
            raise RuntimeError(f"Unexpected token counts on {case}")
        previous = ids + tokens
        answer = tokenizer.decode(tokens).replace("<|im_end|>", "").strip()
        correct = answer == ANSWERS[case] if case in ANSWERS else None
        print(json.dumps(dict(profile=profile, case=case, input_tokens=len(ids), read=len(ids)-reused,
                              reused=reused, pp_ms=float(row[3]), gen_ms=float(row[4]), generated=len(tokens),
                              wall_s=wall, fixed_answer_check=correct,
                              output_sha256_10=hashlib.sha256(str(tokens).encode()).hexdigest()[:10])), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--package", type=Path, required=True, help="extracted Skeptikal Techie Qwen4 archive")
    p.add_argument("--runtime", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, required=True, help="D from the build guide")
    p.add_argument("--profile", choices=PROFILES, default="fast-int8")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true", help="load the model in a new engine process")
    mode.add_argument("--check", action="store_true", help="check the package and inputs only")
    mode.add_argument("--transcript", type=Path, help="parse saved Strata stdout without running inference")
    a = p.parse_args()
    package, d, runtime = a.package.resolve(), a.model_dir.resolve(), a.runtime.resolve()
    desc = json.loads((package / "BUILD.json").read_text())
    if desc["binary_sha256"] != "aba2afb7fc9072a607ca75c715690cca441b1bf6cb7bf51effa662decdf21250":
        raise SystemExit("Use the v0.2.32 Qwen4 engine archive")
    sys.path.insert(0, str(package / "terminal/tools"))
    from conversation_cache_parity import load_tokenizer
    tok = load_tokenizer(d / "pack/tokenizer")
    if a.transcript:
        with a.transcript.open() as out:
            replay(out, None, tok, a.profile)
        return
    with tempfile.TemporaryDirectory() as work:
        paths = dict(native=d / "trunk40.gguf", pack=d / "pack", mtp=d / "mtp", runtime=runtime,
                     ple=d / "engram/Qwen4-35B-A3B-engram-BF16.gguf_file")
        env = {k: v for k, v in os.environ.items() if not k.startswith("STRATA_")}
        check = [sys.executable, package / "start.py", "--state-dir", work, "--check"]
        for key, path in paths.items():
            check += ["--" + key, path]
        subprocess.run(check, check=True, stdout=subprocess.DEVNULL, env=env)
        paths["state"] = Path(work) / desc["build"]
        launch = desc["launch"]
        cmd = [str(package / "bin/strata"), "--serve"] + [s.format_map(paths) for s in launch["args"]]
        env.update(LD_LIBRARY_PATH=str(runtime) + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else ""),
                   STRATA_HALO_Q4="1", STRATA_HIPBLASLT_TUNING=launch["env"]["STRATA_HIPBLASLT_TUNING"].format_map(paths))
        env.update(PROFILES[a.profile])
        if a.check:
            print(json.dumps({"profile": a.profile, "flags": PROFILES[a.profile], "cases": 8, "ready": True}))
            return
        proc = subprocess.Popen(cmd, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
        def timed_out(*_):
            raise TimeoutError("Benchmark exceeded 15 minutes")
        signal.signal(signal.SIGALRM, timed_out)
        signal.alarm(900)
        try:
            replay(proc.stdout, proc.stdin, tok, a.profile)
        finally:
            signal.alarm(0)
            if proc.poll() is None:
                try:
                    proc.stdin.write("QUIT\n")
                    proc.stdin.flush()
                    proc.wait(timeout=15)
                except (BrokenPipeError, subprocess.TimeoutExpired):
                    proc.kill()
                    proc.wait()


if __name__ == "__main__":
    main()

"""Reproduce the two answer checks from public inputs. Save digests and grades only."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
MATH_SHA = "804ae609f3a3752158bfaf81c7de219b9484d222607252a643eb88068290b8d2"


def tokenizer(path, package):
    sys.path.insert(0, str(package / "terminal/tools"))
    from strata_tokenizer import Tokenizer
    vocab = json.loads((path / "vocab.json").read_text())
    text = [None] * len(vocab)
    for symbol, index in vocab.items():
        text[index] = symbol
    merges = (path / "merges.txt").read_text().split("\n")
    return Tokenizer(text, merges, json.loads((path / "token_type.json").read_text()))


def digest(ids):
    return hashlib.sha256(" ".join(map(str, ids)).encode("ascii")).hexdigest()


def questions(previous, math_file):
    for row in json.loads(previous.read_text()):
        yield row["key"], row["input"], row["answer"], 513, "json-direct"
    for row in json.loads((ROOT / "questions.json").read_text()):
        budget, label = (4096, "json-high") if row["high"] else (512, "json-direct")
        yield row["key"], row["prompt"], row["answer"], budget, label
    data = math_file.read_bytes()
    if hashlib.sha256(data).hexdigest() != MATH_SHA:
        raise ValueError("Check the math fixture revision")
    for high in (False, True):
        for i, row in enumerate(json.loads(data)):
            if row["id"] != "gsm8k_test_" + str(i):
                raise ValueError("Unexpected problem order")
            prompt = "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n" if high else ""
            prompt += "<|im_start|>user\n" + row["question"]
            prompt += "\nReply with only the final answer as an integer, without units, commas or other text."
            prompt += "<|im_end|>\n<|im_start|>assistant\n<think>" + ("" if high else "</think>")
            key = ("mathwide_" if high else "mathoff_") + f"{i:02d}"
            yield key, prompt, int(row["gold"]), 4096 if high else 512, "math-high" if high else "math-direct"


def unique(pairs):
    if len(dict(pairs)) < len(pairs):
        raise ValueError("Duplicate key")
    return dict(pairs)


def equal(x, y):
    if type(x) is not type(y):
        return False
    if isinstance(x, list):
        return len(x) == len(y) and all(equal(a, b) for a, b in zip(x, y))
    if isinstance(x, dict):
        return x.keys() == y.keys() and all(equal(x[k], y[k]) for k in x)
    return x == y


def grade(group, text, finish, answer):
    math = group.startswith("math-")
    if finish != "stop":
        return "unfinished" if math else "length"
    if group.endswith("-high"):
        if "</think>" not in text:
            return "incomplete"
        text = text.split("</think>", 1)[1]
    result = text.removesuffix("<|im_end|>").removesuffix("<|endoftext|>").strip()
    if math:
        if not re.fullmatch(r"-?[0-9]+", result):
            return "format"
        return "pass" if int(result) == answer else "incorrect"
    try:
        value = json.loads(result, object_pairs_hook=unique)
    except ValueError:
        return "format"
    return "pass" if equal(value, answer) else "value"


def line(worker):
    parts = worker.stdout.readline().decode().split()
    if not parts or parts[0] in ("FATAL", "ERR"):
        raise RuntimeError("Generation failed")
    return parts


def generate(worker, ids, cap):
    worker.stdin.write(f"GEN {cap} ckpt=0 {','.join(map(str, ids))}\n".encode())
    worker.stdin.flush()
    tokens = []
    while True:
        v = line(worker)
        if v[0] == "T":
            tokens.append(int(v[1]))
        elif v[0] == "REUSED" and int(v[1]):
            raise ValueError("Unexpected cache hit")
        elif v[0] == "DONE":
            if not tokens or int(v[1]) != len(tokens) or int(v[2]) != len(ids):
                raise ValueError("Worker counts")
            return tokens, v[5]


@contextmanager
def process(args):
    with tempfile.TemporaryDirectory() as state:
        argv = [sys.executable, "-B", args.package / "start.py", "--stdio", "--state-dir", state,
                "--conversation-cache-mib", "0", "--pack", args.pack]
        for name in ("runtime", "native", "ple", "mtp", "dflash2"):
            argv.extend(["--" + name, getattr(args, name)])
        p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        try:
            while line(p)[0] != "READY":
                pass
            generate(p, [826, 279, 4947, 494, 799, 1472, 31347, 303, 4105, 11, 18101, 539, 73982, 13], 16)
            generate(p, [111, 21, 32, 14], 1)
            yield p
            p.stdin.write(b"QUIT\n")
            p.stdin.flush()
            if p.wait(timeout=45):
                raise RuntimeError("Exit status")
        finally:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
            p.stdin.close()
            p.stdout.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, default=ROOT.parent / "goldcrest-qwen4-decode-2026-12-31/tasks.json")
    for name in ("math", "package", "pack"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("runtime", "native", "ple", "mtp", "dflash2"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--output", type=Path, help="Run both suites and write to a new file. Omit for input checks only.")
    args = parser.parse_args()
    tok = tokenizer(args.pack / "tokenizer", args.package)
    reference = {r["case"]: r for r in map(json.loads, (ROOT / "quality.jsonl").read_text().splitlines())
                 if r["run"] == "ordinary"}
    tasks = []
    for key, prompt, target, cap, group in questions(args.previous, args.math):
        ids = tok.encode(prompt, parse_special=True)
        a = reference[key]
        if (group, len(ids), digest(ids)) != (a["group"], a["inputs"], a["prompt_hash"]):
            raise ValueError("Prompt changed for " + key)
        tasks.append((key, ids, target, cap, group))
    if len(tasks) != 112 or len(set(t[0] for t in tasks)) != 112:
        raise ValueError("Missing or repeated question")
    print("All 112 input hashes match.")
    if not args.output:
        return
    if not all(getattr(args, k) for k in ("runtime", "native", "ple", "mtp", "dflash2")):
        parser.error("Provide the remaining model and runtime paths to run inference")
    with args.output.open("x") as f:
        for batch in (tasks[:72], tasks[72:]):
            same = correct = 0
            with process(args) as p:
                for k, ids, target, cap, group in batch:
                    tokens, finish = generate(p, ids, cap)
                    value = grade(group, tok.decode(tokens), finish, target)
                    row = dict(case=k, group=group, prompt_hash=digest(ids), output_tokens=len(tokens),
                               output_hash=digest(tokens), grade=value, finish=finish)
                    print(json.dumps(row), file=f, flush=True)
                    same += row["output_hash"] == reference[k]["output_hash"]
                    correct += value == "pass"
                    generate(p, [111, 21, 32, 14], 1)
            print(f"{same}/{len(batch)} replies match ordinary, {correct} correct")


if __name__ == "__main__":
    main()

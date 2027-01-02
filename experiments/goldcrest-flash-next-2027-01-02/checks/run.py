#!/usr/bin/env python3
"""Replay a Flash-Next quality, numerical or conversation check on one local worker."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import time


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import quality
import scores


def append(path, record):
    with path.open("a", encoding="utf-8") as f:
        print(json.dumps(record, separators=(",", ":")), file=f)


class Client:
    def __init__(self, worker, out, bench, cases):
        self.worker = worker
        self.out = out
        self.bench = bench
        self.cases = cases
        self.logits = out / "scores.bin"

    def send(self, line):
        self.worker.stdin.write((line + "\n").encode())
        self.worker.stdin.flush()

    def file_command(self, command, path):
        self.send(f"{command} {path}")
        while True:
            parts, _ = self.bench.line(self.worker)
            if parts[0] in ("SESSION", "SWAIT"):
                continue
            if parts[0] != {"SAVE": "SAVED", "RESTORE": "RESTORED"}[command]:
                raise ValueError(f"{command} failed")
            return int(parts[1])

    def generate(self, key, ids, cap, *, flags="ckpt=0", stop=0, save=True, grade=None, picture=None):
        start = self.logits.stat().st_size if self.logits.is_file() else 0
        verb = "GENI" if picture else "GEN"
        if picture:
            flags += " " + picture
        payload = (f"{verb} {cap} {flags} " + ",".join(map(str, ids)) + "\n").encode()
        out, reused, seen = [], 0, []
        rank = self.out / "rank.bin"
        rank_first = rank.stat().st_size if rank.exists() else 0
        first = time.monotonic_ns()
        self.worker.stdin.write(payload)
        self.worker.stdin.flush()
        while True:
            p, now = self.bench.line(self.worker)
            if p[0] == "REUSED":
                reused = int(p[1])
            elif p[0] == "T":
                out.append(int(p[1]))
                seen.append(now - first)
                if stop and len(out) == stop:
                    self.send("STOP")
            elif p[0] == "DONE":
                break
        if not out or len(out) != int(p[1]) or len(out) > cap or len(ids) != int(p[2]) or len(p) < 6:
            raise ValueError(f"Bad worker counts for {key}")
        if "ckpt=0" in flags and reused and not key.startswith("follow-"):
            raise ValueError(f"Unexpected cache reuse for {key}")
        if stop and not (stop <= len(out) < cap and p[5] in ("cancel", "cancelled", "stop", "stopped")):
            raise ValueError(f"Cancellation failed for {key}")
        if not stop and not (p[5] == "stop" or (p[5] == "length" and len(out) == cap)):
            raise ValueError(f"Unexpected stop for {key}")
        self.last = dict(case=key, inputs=len(ids), prompt_hash=self.bench.digest(ids), cap=cap,
                         output_tokens=len(out), output_hash=self.bench.digest(out), cached=reused, finish=p[5])
        if save:
            if getattr(self, "capture", False):
                rank_last = rank.stat().st_size if rank.exists() else 0
                append(self.out / "timing.jsonl", dict(**self.last, ids=out, first_ns=seen[0], prefill_ms=float(p[3]),
                                                      rank_first=rank_first, rank_last=rank_last,
                                                      wall_ns=now - first, gaps_ns=[b-a for a,b in zip(seen, seen[1:])]))
            if stop:
                # The STOP signal can be processed after an entire speculative window.
                # Hash each prefix so runs without a score dump can compare all shared IDs.
                self.last["prefixes"] = [self.bench.digest(out[:i]) for i in range(1, len(out) + 1)]
            if grade:
                self.last.update(grade=grade(out, p[5]))
            append(self.out / "requests.jsonl", self.last)
            print(key, len(out), self.last["output_hash"], self.last.get("grade", ""), flush=True)
            if self.logits.exists():
                end = self.logits.stat().st_size
                append(self.out / "ranges.jsonl", dict(case=key, start=start, end=end))
        return out

    def clear(self):
        self.generate("separator", [111, 21, 32, 14], 1, save=False)


def qa(client, pack):
    bank = json.loads((HERE / "answers.json").read_text())
    decode = quality.decoder(pack / "tokenizer/vocab.json")
    for key, q in bank.items():
        ids = client.cases[key]
        if client.bench.digest(ids) != q["digest"]:
            raise ValueError(f"Wrong prompt for {key}")
        client.generate(key, ids, q["cap"], grade=lambda x, stop: quality.grade(decode, x, stop, q))
        client.clear()


def sessions(client):
    def ask(tag, ids, cap, stop=0):
        return client.generate(tag, ids, cap, flags="", stop=stop)

    for name, size, cap in [("prose_4k", 73, 81), ("code_4k", 82, 75), ("chat", 71, 65), ("tools", 80, 72)]:
        ids = client.cases[name]
        initial = ask(name + "-start", ids, size)
        following = ask(name + "-extend", ids + initial, cap)
        if len(ids) > 1024 and client.last["cached"] < len(ids) - 32:
            raise ValueError(f"No effective reuse for {name}")
        ask(name + "-fork", ids + initial + following[:7] + [25, 271], 49)
        client.clear()
    for name in ("prose_4k", "code_4k"):
        ids = client.cases[name]
        initial = ask(name + "-save", ids, 63)
        with tempfile.TemporaryDirectory(dir=client.out) as path:
            snap = Path(path) / "snapshot.bin"
            count = client.file_command("SAVE", snap)
            if count < len(ids) - 32 or not snap.stat().st_size:
                raise ValueError("Missing or short session")
            ask(name + "-displace", client.cases["reason"], 27)
            if client.file_command("RESTORE", snap) != count:
                raise ValueError("Wrong restore length")
            ask(name + "-restore", ids + initial, 67)
            if client.last["cached"] < len(ids) - 32:
                raise ValueError("Restore fell back to a reread")
        client.clear()
    for name in ("chat", "code"):
        ids = client.cases[name]
        for cap in (1, 7, 8, 9, 16, 17):
            ids = ids + ask(f"{name}-split{cap}", ids, cap)
        ask(name + "-tail", ids, 32)
        client.clear()
    for name, at in (("chat", 5), ("reason", 21), ("code", 38), ("tools", 48)):
        ids = client.cases[name]
        ask(name + "-cancel", ids, 160, at)
        initial = ask(name + "-retry", ids, 96)
        ask(name + "-continue", ids + initial, 34)
        client.clear()


def sampling(client):
    settings = [
        ('chat', 0.3, 0.9, 8, 0.02, 57),
        ('tools', 0.75, 0.95, 20, 0, 3343),
        ('code', 0.8, 0.97, 40, 0.01, 7919),
        ('reason', 1.0, 1.0, 64, 0, 65521),
        ('synth39', 0.95, 0.95, 20, 0, 997),
        ('synth47', 0.55, 0.8, 6, 0.05, 58047),
        ('prose_4k', 0.8, 0.98, 32, 0, 41),
        ('code_4k', 0.6, 0.9, 20, 0.02, 42),
    ]
    for repeat, seq in enumerate([settings, reversed(settings)]):
        for key, temp, top_p, top_k, min_p, seed in seq:
            cap = 96 if "_4k" not in key else 160
            flags = (f"ckpt=0 temperature={temp} top_p={top_p} top_k={top_k} min_p={min_p} seed={seed} "
                     "penalty_last_n=64 penalty_repeat=1.05")
            client.generate(f"{key}_{repeat}", client.cases[key], cap, flags=flags)
            client.clear()


def pictures(client, pack, folder):
    meta = json.loads((folder / "pictures.json").read_text())
    for name in ("red", "blue"):
        p = folder / f"{name}.sve"
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        if digest != meta[name] or meta["red"] == meta["blue"]:
            raise ValueError(f"Unverified fixture {p}")
        (client.out / p.name).symlink_to(p.resolve())
    decode = quality.decoder(pack / "tokenizer/vocab.json")
    ids = json.loads((HERE / "picprompt.json").read_text())
    if ids.count(248056) != 1 or len(ids) != 72:
        raise ValueError("Invalid image prompt")
    i = ids.index(248056)
    ids = [*ids[:i], *[248056] * 16, *ids[i + 1:]]
    for j, name in enumerate(["red", "blue", "red", "blue", "red", "red", "blue", "blue"]):
        def answer(tokens, finish):
            text = decode(tokens).rsplit("</think>", 1)[-1].split("<|im_end|>", 1)[0].strip(" .\t\r\n").lower()
            return "correct" if finish == "stop" and text == name else "wrong"
        client.generate(f"{name}{j}", ids, 512, flags="temperature=0 cache_prompt=1 seed=42",
                        picture=f"{name}.sve", grade=answer)


def passes(client, cases=None, cap=32):
    for name, length in cases or (("chat", 8), ("code", 16), ("reason", 17), ("tools", 23),
                         ("chat", 7), ("code", 33), ("reason", 80)):
        ids = client.cases[name][:length]
        for i, count in enumerate([2, 1, 1, 2]):
            client.generate(f"{name}_{length}_p{count}_{i}", ids, cap, flags=f"ckpt=0 loop_passes={count}")
            client.clear()


def cuts(client, gold):
    import struct
    path = gold / "docs/bench-results/2026-12-27-glimmer-ordered-attention/records/qwen-input.json"
    words = json.loads(path.read_bytes())["prompt"]
    digest = hashlib.sha256(struct.pack("<4097I", *words)).hexdigest()
    if digest != "0995e1adc507c0b47c9a17834ce78780336b3629235bdfff3a2c0a3715f6b57b":
        raise ValueError("Wrong 4,097-token fixture")

    def answer(key, expected):
        client.generate(key, words, 8, flags="temperature=0 seed=111 prefill=0 ckpt=0")
        if client.last["cached"] != expected:
            raise ValueError(f"{key} expected {expected} reused tokens, got {client.last['cached']}")

    answer("cold", 0)
    for remaining in [17, 16, 129, 8, 9, 7, 2, 15, 32, 128]:
        base = len(words) - remaining
        prime = words[:base + 1]
        client.send("GEN 0 temperature=0 seed=111 prefill=1 ckpt=1 " + ",".join(map(str, prime)))
        while True:
            parts, _ = client.bench.line(client.worker)
            if parts[0] == "T":
                raise ValueError("Prefix emitted tokens")
            if parts[0] == "DONE":
                if int(parts[1]) or int(parts[2]) != len(prime):
                    raise ValueError("Wrong saved prefix length")
                break
        answer(f"follow-{remaining}", base)
    answer("end", 0)


def pass_stress(client):
    passes(client, [("prose_4k", 8), ("code_4k", 8), ("prose_4k", 16), ("code_4k", 16),
                    ("prose_4k", 9), ("code_4k", 33), ("synth00", 16), ("synth06", 24),
                    ("synth32", 9), ("synth38", 7)])


def forced(client):
    for name, n, widths, mode in (("synth00", 24, range(1, 9), 1), ("synth39", 30, (1, 7, 8), 2),
                                  ("code_4k", 24, (1, 7, 8), 1)):
        ordinary = []
        for width in widths:
            client.clear()
            ids = client.cases[name]
            path = client.out / "schedule"
            rule = mode if width != 1 else 0
            path.write_text(f"{width} {len(ids)} {rule} -1\n" + " ".join(map(str, ordinary)), encoding="ascii")
            try:
                reply = client.generate(f"{name}_{width}", ids, n)
            finally:
                path.unlink()
            if width == 1:
                ordinary = reply


def digest_scores(out, suite):
    ranges = (out / "ranges.jsonl").read_text().splitlines()
    rows = (out / "requests.jsonl").read_text().splitlines()
    for record, span in zip(map(json.loads, rows), map(json.loads, ranges), strict=True):
        if record["case"] != span["case"]:
            raise ValueError("Mismatched ranges")
        labels = scores.decisions(out / "scores.bin", span["start"], span["end"],
                                  record["inputs"], record["output_tokens"])
        if suite == "six":
            actual = " ".join(str(int(r["argmax"])) for r in labels).encode("ascii")
            if hashlib.sha256(actual).hexdigest() != record["output_hash"]:
                raise ValueError("Selected IDs differ from recorded argmax")
        if suite == "forced":
            width = int(record["case"].rsplit("_", 1)[1])
            if not any(r["width"] == width for r in labels):
                raise ValueError("Forced width missing. Check the diagnostic patch")
        for r in labels:
            append(out / "vectors.jsonl", dict(case=record["case"], **r))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for k in ("goldcrest", "worker", "model", "hip", "inputs", "output"):
        parser.add_argument("--" + k, required=True, type=Path)
    parser.add_argument("--all-experts", action="store_true",
                        help="request 24576 cache slots explicitly for the equal-residency control on a free 128 GB host")
    parser.add_argument("--projection", type=Path)
    parser.add_argument("--mode", choices=("ordinary", "stock", "fast"), required=True)
    parser.add_argument("--no-dumps", action="store_true",
                        help="exercise sessions or sampling without the score and state diagnostics")
    parser.add_argument("--pictures", type=Path, help="directory generated by pictures.py")
    parser.add_argument("--suite", choices=("qa", "cuts", "pictures", "passes", "stress", "sessions", "forced", "short", "six", "sampling"), required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.goldcrest.resolve() / "tools/tiercel"))
    import flash_next as fn
    if args.suite == "pictures" and not args.pictures:
        parser.error("--pictures is required for this suite")
    if args.suite == "forced" and args.mode != "fast":
        parser.error("Use a diagnostic build in fast mode for forced guesses")
    if args.no_dumps and args.suite not in ("sessions", "sampling"):
        parser.error("--no-dumps only applies to sessions and sampling")
    cases = fn.bench.prompts(args.inputs)
    speed_cases = list(cases)
    prompts = json.loads((HERE / "prompts.json").read_text())
    for group in prompts.values():
        cases.update(group)
    out = args.output.resolve()
    out.mkdir(mode=0o700)
    paths = fn.files(args.model, args.mode, args.projection, False)
    argv, env = fn.launch(args.mode, paths, args.hip.resolve(), out, all_experts=args.all_experts)
    if args.suite in ("cuts", "sessions", "pictures", "passes", "stress", "forced", "sampling", "six"):
        if args.suite != "six":
            argv[argv.index("--max-context") + 1] = "8192"
        if not args.no_dumps:
            import numpy
            env["STRATA_LOGITS_DUMP"] = "scores.bin"
    if args.suite == "cuts":
        argv[argv.index("--max-context") + 1] = "16384"
        argv[argv.index("--prefill") + 1] = "4096"
        argv[argv.index("--conversation-cache-mib") + 1] = "1024"
        argv += ["--prompt-cache", "2"]
    if args.suite == "sessions":
        argv[argv.index("--conversation-cache-mib") + 1] = "8192"
        if not args.no_dumps:
            env["STRATA_STATE_HASH"] = "1"
    if args.suite == "pictures":
        argv[argv.index("--conversation-cache-mib") + 1] = "768"
    if args.suite == "forced":
        argv += ["--suffix-draft", "0", "--lookup-max-t", "0"]
        env["GC_TEST_SCHEDULE"] = "1"
    log = out / "engine.log"
    with log.open("xb") as err:
        proc = subprocess.Popen([str(args.worker.resolve()), *argv], env=env, cwd=out, stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=err, bufsize=65536)
        try:
            while fn.bench.line(proc)[0][0] != "READY":
                pass
            fn.require_mode(log.read_text(errors="replace"), args.mode, args.all_experts)
            client = Client(proc, out, fn.bench, cases)
            if args.suite not in ("cuts", "pictures"):
                client.generate("warmup", fn.bench.WARMUP, 16, save=False)
            if args.suite not in ("forced", "pictures", "cuts"):
                client.clear()
            if args.suite == "cuts":
                cuts(client, fn.ROOT)
            elif args.suite == "six":
                for key in speed_cases:
                    if len(client.generate(key, cases[key], 512)) != 512:
                        raise ValueError(f"Short answer on {key}")
                    client.clear()
            elif args.suite == "short":
                for key in [*prompts["held"], "prose_4k", "code_4k"]:
                    client.generate(key, cases[key], 192 if key in prompts["held"] else 512)
                    client.clear()
            elif args.suite == "pictures":
                pictures(client, paths["pack/index.txt"].parent, args.pictures.resolve())
            elif args.suite == "qa":
                qa(client, paths["pack/index.txt"].parent)
            else:
                {"passes": passes, "stress": pass_stress, "sessions": sessions, "forced": forced, "sampling": sampling}[args.suite](client)
            client.send("QUIT")
            if proc.wait(timeout=45):
                raise RuntimeError("Worker exit failed")
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            proc.stdin.close()
            proc.stdout.close()
    if "STRATA_LOGITS_DUMP" in env:
        digest_scores(out, args.suite)


if __name__ == "__main__":
    main()

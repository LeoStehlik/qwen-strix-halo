#!/usr/bin/env python3
"""Replay exploratory worker jobs. Only use these plans in an isolated scratch folder."""
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "checks"))
import run as checks


def sweep(client, job):
    choices = job["choices"]

    def trial(i, save=True):
        arm = choices[i]
        (client.out / "readparams").write_text(" ".join(map(str, arm.get("rx", [0, 0, 1]))))
        schedule = client.out / "schedule"
        if "tau" in arm or "width" in arm:
            schedule.write_text(f"{arm.get('width', 0)} 0 0 {arm.get('tau', -1)}\n")
        else:
            schedule.unlink(missing_ok=True)
        for key in arm.get("keys", job.get("keys", [job.get("case", "synth00")])):
            client.generate(f"{key}-{i}", client.cases[key], job.get("cap", 96), save=save)
            client.clear()

    trial(0, False)
    for order in job["orders"]:
        for index in order:
            trial(index)


def exercise(client, job, groups, pack, custom_picture):
    mode = job.get("custom")
    if mode == "cuts":
        checks.cuts(client, client.gold)
        return
    if mode == "pict":
        if not custom_picture:
            raise ValueError("Missing --pictures")
        checks.pictures(client, pack, custom_picture)
        return
    if mode == "dec":
        custom_december = json.loads((HERE / "december.json").read_text())
        for rep in range(job.get("rounds", 1)):
            for item in custom_december:
                if item["tag"] == job.get("set", "shorter"):
                    opts = f"temperature=0 cache_prompt={item['cache']} ignore_eos=1 seed=42"
                    client.generate(f"{rep}-{item['key']}", item["ids"], 32, flags=opts)
        return
    if mode == "prone":
        key = job.get("profile_case", "synth00")
        client.generate(key, client.cases[key], job.get("profile_tokens", 72))
        return
    client.generate("warmup", client.bench.WARMUP, 16, save=False)
    if mode == "forced":
        for key, count, widths, fill in job["exam"]:
            reply = []
            for t in widths:
                client.clear()
                ids = client.cases[key]
                flags = f"{t} {len(ids)} {fill if t != 1 else 0} -1"
                path = client.out / "schedule"
                path.write_text(flags + "\n" + " ".join(map(str, reply)))
                try:
                    current = client.generate(f"{key}_{t}", ids, count)
                finally:
                    path.unlink()
                if t == 1:
                    reply = current
        return
    client.clear()
    if mode == "runsweep":
        sweep(client, job)
    elif mode == "qa":
        checks.qa(client, pack)
    elif mode == "switch" and job.get("pass_cases"):
        checks.passes(client, job["pass_cases"], job.get("pass_cap", 32))
    elif mode in ("sample", "chat", "switch"):
        {"sample": checks.sampling, "chat": checks.sessions, "switch": checks.passes}[mode](client)
    elif mode is None:
        for step in job.get("steps", [job]):
            names = step.get("set", "pair")
            if isinstance(names, str):
                names = groups.get(names, [names])
            for _ in range(step.get("reps", 1)):
                for key in reversed(names) if step.get("reverse") else names:
                    ids = client.cases[key][:step.get("cut")]
                    client.generate(key, ids, step.get("cap", job.get("cap", 128)))
                    client.clear()
    else:
        raise ValueError(f"No driver for {mode}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for key in ("worker", "goldcrest", "model", "inputs", "hip", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("label")
    parser.add_argument("--projection", type=Path)
    parser.add_argument("--pictures", type=Path)
    parser.add_argument("--capture-windows", action="store_true",
                        help="train only, use tapsched and the recorded width and source at each position")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    plans = {p["run"]: p for p in map(json.loads, (HERE / "workers.jsonl").read_text().splitlines())}
    if args.label not in plans or not plans[args.label]["complete"]:
        parser.error("Choose a completed worker label in workers.jsonl")
    spec = plans[args.label]
    job = spec["plan"]
    out = args.output.resolve()
    sys.path.insert(0, str(args.goldcrest.resolve() / "tools/tiercel"))
    import flash_next as fn
    model, tool = args.model.resolve(), fn.ROOT / "terminal/data"
    paths = fn.files(model, "stock", None, False)
    alias = {"PACK": model / "pack", "SHARD_1": next(path for key, path in paths.items() if "00001-of-" in key),
             "DRAFT": next(path for key, path in paths.items() if key.startswith("dflash2/")),
             "ADAPTER": paths["adapter/ckpt_final.safetensors"], "PROFILE": tool / "expert-profile.bin",
             "VOCAB": tool / "draft_vocab.bin"}
    if "projection_sha256" in spec:
        if not args.projection or fn.sha(args.projection) != spec["projection_sha256"]:
            parser.error("Supply the projection identified in workers.jsonl")
        alias["TABLE/" + job["projection"]] = args.projection.resolve()
    for path in ("RUN", "RUN/manifest.json", "RUN/clr.json", "PACK/tokenizer"):
        root, _, suffix = path.partition("/")
        alias[path] = (out if root == "RUN" else alias["PACK"]) / suffix
    env = {k: os.environ[k] for k in ("USER", "LOGNAME", "HOME", "PATH", "LANG", "LC_ALL", "TMPDIR") if k in os.environ}
    env.update({k: str(alias.get(v, v)) for k, v in spec["env"].items()})
    env["LD_LIBRARY_PATH"] = str(args.hip.resolve())
    command = [str(args.worker.resolve()), *[str(alias.get(v, v)) for v in spec["argv"]]]
    print("Source variant", spec["worker"], "measured binary", spec["sha256"])
    print("Local binary", fn.sha(args.worker))
    if "flash_next" not in subprocess.check_output([command[0], "--geometry"], env=env, text=True).split():
        parser.error("Flash-Next loop worker required")
    inputs = fn.bench.prompts(args.inputs)
    names = list(inputs)
    groups = dict(pair=names[:2], middle=names[2:4], long=names[4:], all=names, tiny=["tinyp", "tinyc"])
    inputs.update(tinyp=inputs["prose_4k"][:512], tinyc=inputs["code_4k"][:512])
    for key, data in json.loads((checks.HERE / "prompts.json").read_text()).items():
        groups[key] = list(data)
        inputs.update(data)
    if args.capture_windows:
        if args.label != "train":
            parser.error("--capture-windows applies only to train")
        schedule = (HERE.parent / "projection/windows.txt").read_bytes()
        if len(schedule.splitlines()) != 3106:
            raise ValueError("Missing calibration windows")
        env["GC_CAPTURE_WINDOWS"] = "1"
    if args.check:
        return
    out.mkdir(mode=0o700)
    if args.capture_windows:
        (out / "windows.txt").write_bytes(schedule)
    with (out / "engine.log").open("xb") as err:
        proc = subprocess.Popen(command, env=env, cwd=out, stdin=subprocess.PIPE, stderr=err, stdout=subprocess.PIPE,
                                bufsize=65536)
        try:
            while fn.bench.line(proc)[0][0] != "READY":
                pass
            client = checks.Client(proc, out, fn.bench, inputs)
            client.capture = True
            client.gold = fn.ROOT
            exercise(client, job, groups, alias["PACK"], args.pictures)
            client.send("QUIT")
            if proc.wait(timeout=45):
                raise ValueError("Nonzero exit")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            proc.stdin.close()
            proc.stdout.close()
    if args.capture_windows:
        emitted = []
        for line in (out / "trace").read_text(encoding="ascii").splitlines():
            if line.startswith("R "):
                values = line.split()
                emitted.append(f"{values[1]} {values[2]} {values[4]}\n")
        if "".join(emitted).encode("ascii") != schedule:
            raise ValueError("The capture diverged from the recorded verification windows")
        print("Verified", len(emitted), "window positions, widths and sources")


if __name__ == "__main__":
    main()

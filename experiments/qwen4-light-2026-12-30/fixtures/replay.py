#!/usr/bin/env python3
"""Replay the eight small repairs. Supply a local Docker image with Python 3.12 or 3.13 and no host mounts."""

import argparse
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(image, task, spec, implementation, group):
    payload = dict(
        name=task, original=spec["original"], after=implementation, checks=spec[group]
    )
    cmd = [
        "docker",
        "run",
        "--rm",
        "--pull=never",
        "--init",
        "-i",
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--user=65534:65534",
        "--pids-limit=12",
        "--memory=256m",
        "--memory-swap=256m",
        "--ulimit",
        "cpu=3:4",
        "--ulimit",
        "fsize=16384:16384",
        "--entrypoint",
        "python3",
        image,
        "-ISB",
        "-c",
        (HERE / "grade.py").read_text(),
    ]
    r = subprocess.run(
        cmd, input=json.dumps(payload), text=True, capture_output=True, timeout=25
    )
    if r.returncode:
        raise RuntimeError(
            f"Container failed for {task}. Check the local Python image."
        )
    return int(r.stdout.strip()) if r.stdout.strip().isdigit() else -1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--image",
        required=True,
        help="Local image containing a python3 interpreter on PATH",
    )
    parser.add_argument("--arm", choices=["stock", "light", "both"], default="both")
    parser.add_argument(
        "--follow-up",
        action="store_true",
        help="Regrade new edits produced after answering shell lookups",
    )
    args = parser.parse_args()
    if args.image.startswith("-"):
        parser.error("Provide a local image name or digest")
    tasks = json.loads((HERE / "tasks.json").read_text())
    scores = json.loads((HERE.parent / "blind.json").read_text())
    for arm in ["stock", "light"] if args.arm == "both" else [args.arm]:
        expected = {(q["name"], q["seed"]): q for q in scores[arm]}
        filename = arm + ".json"
        if args.follow_up:
            supplements = json.loads((HERE.parent / "follow-up.json").read_text())[
                "arms"
            ][arm]
            expected = {(r["name"], r["seed"]): r["new"] for r in supplements}
            filename = arm + "-continued.json"
        accepted = 0
        count = len(expected)
        for row in json.loads((HERE / filename).read_text()):
            name, seed = row["task"], row["seed"]
            record = expected.pop((name, seed))
            spec = tasks[name]
            if record["reason"] != row["status"]:
                raise ValueError(f"Status mismatch for {name} {seed}")
            candidate = row["file_after"]
            actual = (
                run(args.image, name, spec, candidate, "primary") if candidate else -1
            )
            extra = (
                run(args.image, name, spec, candidate, "additional")
                if actual == len(spec["primary"])
                else None
            )
            if (actual, extra) != (record["passed"], record["extra_passed"]):
                raise ValueError(
                    f"Grade mismatch for {arm} {name} {seed}: {actual}, {extra}"
                )
            accepted += int(extra == len(spec["additional"]))
        if expected:
            raise ValueError("Missing submissions")
        print(f"{arm}: reproduced {accepted}/{count} verified patches.")


if __name__ == "__main__":
    main()

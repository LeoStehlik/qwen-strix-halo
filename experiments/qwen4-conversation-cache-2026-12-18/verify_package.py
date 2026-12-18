"""Verify the R2 release identity, full archive contents and selected GPU modules without unpacking."""
from pathlib import Path, PurePosixPath
import hashlib
import json
import runpy
import subprocess
import tarfile
import tempfile

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "strata-v0.2.33-2026-12-17"
TAG = "skeptikal-techie-v0.2.33-gfx1151-r2"
QWEN = "skeptikal-strata-v0.2.33-gfx1151-r2-qwen4-q8-bf16.tar.gz"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(ok, label):
    if not ok:
        raise ValueError(f"Package verification failed: {label}")


def manifest(data):
    pairs = [line.split("  ", 1) for line in data.decode().splitlines()]
    result = {name: digest for digest, name in pairs}
    require(len(result) == len(pairs) > 0, "missing or duplicate manifest files")
    return result


def read_archive(path, digest):
    require(sha(path.read_bytes()) == digest, f"external SHA-256 {path.name}")
    prefix = path.name[:-len(".tar.gz")]
    actual, saved = {}, {}
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            name = PurePosixPath(member.name)
            require(name.parts and name.parts[0] == prefix and ".." not in name.parts, "archive path")
            if member.isdir():
                continue
            require(member.isfile(), "only ordinary files")
            rel = name.relative_to(prefix).as_posix()
            require("./" + rel not in actual, "duplicate member")
            data = archive.extractfile(member).read()
            actual["./" + rel] = sha(data)
            if rel in ("SHA256SUMS", "bin/strata", "BUILD.json", "start.py",
                       "tools/tiercel/replay_cache.py", "tools/tiercel/test_replay_cache.py"):
                saved[rel] = data
            if rel == "bin/strata":
                require(member.mode & 0o111, "executable bit")
    del actual["./SHA256SUMS"]
    require(actual == manifest(saved["SHA256SUMS"]), "internal manifest coverage and digests")
    meta = json.loads(saved["BUILD.json"])
    require(sha(saved["bin/strata"]) == meta["binary_sha256"], "binary vs BUILD.json")
    print(f"{path.name}  {len(actual)} inner files verified")
    return saved, meta


def check_gpu(engine, facts, probe):
    # The reader understands the offload bundle inside a HIP executable.
    reader = HERE.parent / "qwen4-exact-injection-2026-12-16" / "verify-r2.py"
    modules = list(runpy.run_path(str(reader))["modules"](engine))
    for label, marker in (("inject", b"halo_inject_gsu3"), ("router", b"route_and_plan_256x8")):
        hits = [m for m in modules if marker in m]
        require(len(hits) == 1 and sha(hits[0]) == facts["module_sha256"][label], label)
        if label == "inject" and probe:
            with tempfile.TemporaryDirectory() as work:
                code = Path(work) / "injection.hsaco"
                code.write_bytes(hits[0])
                out = subprocess.check_output([probe.resolve(strict=True), code], text=True, timeout=120)
            line = "PASS 114 trials, 403584 FP32 outputs bitwise equal, 1368 CPU samples"
            require(line in out.splitlines(), "injection probe")
            print(line)
    print("Both recorded gfx1151 modules found in the release executable.")


def check(folder, probe=None):
    release = json.loads((HERE / "public-release.json").read_text())
    facts = json.loads((HERE / "package-checks.json").read_text())
    build = json.loads((HERE / "LOCAL-BUILD.json").read_text())
    flash = json.loads((OLD / "deployment.json").read_text())["models"]["flash"]
    require(release["tag_name"] == TAG and not release["draft"] and not release["prerelease"], "public tag")
    require(release["target_commitish"] == facts["source"] == facts["peeled_tag"], "tag target")
    require(facts["engine_source"] == build["engine_source"] and facts["engine_ancestor"], "engine source")
    require(facts["qwen_engine_sha256"] == build["engine_sha256"], "served Qwen4 binary")
    assets = {x["name"]: x["digest"] for x in release["assets"]}
    require(len(release["assets"]) == 3 and set(assets) == {QWEN, flash["archive"], "SHA256SUMS"}, "release files")
    require(assets == {n: "sha256:" + h for n, h in facts["download_sha256"].items()}, "asset digests")
    require(assets[flash["archive"]] == "sha256:" + flash["archive_sha256"], "unchanged Flash-Next")
    require(all(v["failed"] == 0 for v in facts["repository"].values()), "release checks")
    print(f"Recorded {TAG} at {facts['source'][:9]}. Flash-Next matches the previous archive.")
    if folder is None:
        return
    sums = (folder / "SHA256SUMS").read_bytes()
    require("sha256:" + sha(sums) == assets["SHA256SUMS"], "outer manifest")
    wanted = {name: value[7:] for name, value in assets.items() if name != "SHA256SUMS"}
    require(manifest(sums) == wanted, "outer manifest filenames and digests")
    for name, digest in wanted.items():
        saved, meta = read_archive(folder / name, digest)
        if name == flash["archive"]:
            for key in ("binary_sha256", "engine_source", "control_source"):
                require(meta[key] == flash[key], "Flash-Next " + key)
            continue
        require(meta["binary_sha256"] == build["engine_sha256"], "Qwen4 engine")
        require(meta["engine_source"] == build["engine_source"], "Qwen4 source")
        require(meta["control_source"] == build["tip"] and meta["revision"] == "r2", "Qwen4 distribution")
        env, args = meta["launch"]["env"], meta["launch"]["args"]
        for key in ("STRATA_HALO_Q4_ROUTE_PLAN", "STRATA_HALO_Q4_INJECT_EXACT", "STRATA_TOOL_ARGS_AS_WRITTEN"):
            require(env[key] == "1", key)
        for key, value in {"--conversation-cache-mib": "8192", "--conversation-cache-slots": "4",
                           "--conversation-cache-min-free-mib": "16384", "--conversation-spill-mib": "0",
                           "--spec": "3", "--spec-min-p": "0.5"}.items():
            require(args.count(key) == 1 and args[args.index(key)+1] == value, key)
        require("--conversation-spill-persist" not in args and "--conversation-spill-dir" not in args, "RAM only")
        require(b"--persist-conversations" in saved["start.py"] and "STRATA_SESSION_SCOPE" not in env, "opt-in")
        for file in ("tools/tiercel/replay_cache.py", "tools/tiercel/test_replay_cache.py"):
            require(sha(saved[file]) == facts["replay_sha256"][file], file)
        check_gpu(saved["bin/strata"], facts, probe)

"""Check the v0.2.34 evidence locally. All paths are relative to the study."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import runpy
from statistics import median

ROOT = Path(__file__).resolve().parent
TAG = "skeptikal-techie-v0.2.34-gfx1151"
COMMIT = "5f626d20f0fac1a3ce5326ea04a0fd69d040291d"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def integrity():
    rows = (ROOT / "SHA256SUMS").read_text().splitlines()
    names = set()
    for line in rows:
        digest, name = line.split("  ", 1)
        require(Path(name).name == name and name not in names, "manifest entry")
        names.add(name)
        require(sha((ROOT / name).read_bytes()) == digest, name)
    require(names == {p.name for p in ROOT.iterdir() if p.is_file() and p.name != "SHA256SUMS"},
            "unexpected or missing study files")
    install = read("install.json")
    for name, digest in install["sha256"].items():
        require(sha((ROOT / name).read_bytes()) == digest, "installed evidence " + name)
    pkg = read("package.json")
    require((pkg["tag"], pkg["tag_target"]) == (TAG, COMMIT), "release target")
    require(install["commit"] == pkg["tested_commit"], "tested commit")
    require(pkg["documentation_only"] == ["AGENTS.md", "README.md"], "post-build files")
    tests = read("check-summary.json")
    require([sum(r[k] for r in tests) for k in ("passed", "failed", "skipped")] ==
            [15705, 0, 297], "test counts")
    require({r["step"] for r in tests if r["status"] != "passed"} ==
            {"py-optional", "cmake-metal", "cuda-compile"}, "unavailable checks")
    print("Release identity, evidence hashes and Linux check totals verified.")


def cache_tests(m, results):
    api = m["api"]
    switches = read("switches.json")
    expected = {"standard": (False, False), "prefix": (False, True),
                "gdsf": (True, False), "selected": (True, False),
                "joint": (True, True), "standard2": (False, False),
                "binary-off": (True, False), "binary-on": (True, True)}
    for name, (evict, short) in expected.items():
        rec = switches[name]
        env = rec["environment"]
        require((env["STRATA_CONV_CACHE_GDSF"] == "1") == evict, name)
        require((env["STRATA_CACHE_SHORT_PREFIX"] == "1") == short, name)
        require(rec["gdsf_activation_lines"] == int(evict), name)
        require(api[name]["engine"] == rec["engine_sha256"] ==
                m["artifacts"]["qwen4-q8-bf16"], name)
    require(switches["prefix"]["environment"]["STRATA_CONV_CACHE_GDSF"] is None,
            "the prefix-only test used the engine default")
    require(switches["prefix"]["observed_requests"] == 18, "prefix count")
    for name, run in api.items():
        for r in run["tests"]:
            require(0 <= r["cached"] <= r["prompt"] == r["cached"] + r["read"], name)
    for name, run in m["stream"].items():
        for r in run:
            require(r["prompt_tokens"] == r["fresh"] + r["cached"], name)

    def rows(name, kind):
        return [r for r in api[name]["tests"] if r["case"].startswith(kind)]

    for pattern, pair, expected_hits in [
            ("short", ["standard", "prefix"], [15, 15]),
            ("branch", ["selected", "joint"], [0, 15])]:
        first = rows(pair[0], pattern)
        for label, hits in zip(pair, expected_hits):
            g = rows(label, pattern)
            require([r["prompt_hash"] for r in g] == [r["prompt_hash"] for r in first], label)
            require(len(g) == 18 and all(r["correct"] for r in g), label)
            warm = [r for r in g if r["warm"]]
            require(len(warm) == 15 and sum(r["cached"] >= 1024 for r in warm) == hits, label)
            saved = next(s for s in results[pattern]["policies"] if s["label"] == label)
            require(median(r["wall"] for r in warm) == saved["median_s"], label)
            print(f"{pattern} / {label}   {hits}/15   median {saved['median_s']:.3f} s")

    bursts = ["standard", "gdsf", "joint", "selected", "standard2"]
    require({s for s, w in switches.items() if w["burst"]} == set(bursts), "burst coverage")
    common = None
    for name in bursts:
        group = api[name]["tests"][-8:]
        require([r["prompt"] for r in group] == [37463] + [2483] * 5 + [37532, 37463], name)
        fingerprints = [(r["prompt_hash"], r["output_hash"]) for r in group]
        if common is None:
            common = fingerprints
        require(fingerprints == common, "burst inputs and answers")
        ret, edit = group[-2:]
        require(ret["case"] == "return-A" and ret["count"] == 34, name)
        require(ret["read"] == (23 if expected[name][0] else 37532), name)
        require(ret["wall"] == results["returns"][name]["seconds"], name)
        require(edit["cached"] <= 32 and edit["visible_hash"] != group[0]["visible_hash"], name)
        require(switches[name]["max_parked_bytes"] < 8192 * 1024**2, name)
        print(f"Return / {name}   {ret['wall']:.3f} s   {ret['read']} fresh tokens")


def assignments(m):
    for label, inputs in read("synthetic-requests.json").items():
        digests = [sha(json.dumps(x, sort_keys=True).encode()) for x in inputs]
        require(digests == [x["prompt_hash"] for x in m["api"][label]["tests"]], label)
    # Compare syntax trees, never execute a model response.
    examples = read("assignments.json")
    scores = []
    baseline = None
    for name in ("binary-reference", "binary-off", "binary-on"):
        g = m["api"][name]["tests"]
        require(len(examples[name]) == len(g) == 4, name)
        ids = [r["output_hash"] for r in g]
        if baseline is None:
            baseline = ids
        if name == "binary-off":
            require(ids == baseline, "reference vs short checkpoints off")
        score = 0
        for i, (row, example) in enumerate(zip(g, examples[name])):
            lines = ["lo = mid + 1", "hi = mid"]
            expected = "\n".join(lines if i < 2 else lines[::-1])
            ok = ast.dump(ast.parse(example["answer"])) == ast.dump(ast.parse(expected))
            require(ok == row["correct"] == example["syntax_matches"], name)
            score += ok
        scores.append(score)
    require(scores == [2, 2, 3], "assignment scores")
    print("Four binary-search cases per condition. Scores", scores)



def speed(m):
    cold = m["cold"]
    ordered = ["a-1", "b-0", "c-0", "d-1", "base-0", "final-0"]
    for key in m["challenge"]:
        samples = [cold[k]["tests"][key] for k in ordered]
        require(all(r["generated"] == 768 and r["reused"] == 0 for r in samples), key)
        require(len({r["sha256"] for r in samples}) == 1, "cold token IDs " + key)
        require(all(r["prompt"] == m["challenge"][key][0] for r in samples), key)
    for name in ordered[-2:]:
        require(cold[name]["experts"] == 10240, "expert slots")
        elapsed = sum(r["wall"] for r in cold[name]["tests"].values())
        print(f"{name}   {elapsed:.2f} s   draft {cold[name]['draft_mib']} MiB")
    require(cold["base-0"]["draft_mib"] - cold["final-0"]["draft_mib"] == 32, "draft delta")
    for labels, count in [(("flash", "flash2"), 3), (("hybrid", "hybrid2"), 1)]:
        trials = [m["api"][k]["tests"] for k in labels]
        pairs = list(zip(*trials))[:3]
        require(len(pairs) == 3 and all(a["prompt_hash"] == b["prompt_hash"] for a, b in pairs), labels)
        require(all(r["count"] == 512 and r["finish"] == "length" and r["visible_hash"] == sha(b"")
                    for pair in pairs for r in pair), labels)
        require(sum(a["output_hash"] == b["output_hash"] for a, b in pairs) == count, labels)
        require([r["answer_ok"] for r in trials[1][3:]] == [True, True], labels)
        wall = sum(r["wall"] for pair in pairs for r in pair)
        print(f"{labels[0]}   {wall:.2f} s   {count}/3 repeat hashes matched")
    for key, counts in [("q4-live", [19144, 21, 22, 24, 185, 42, 5766, 42]),
                        ("flash-live", [31, 279, 47])]:
        require([r["fresh"] for r in m["stream"][key]] == counts, key)


def live(m):
    evidence = read("openclaw.json")
    require(evidence["engine_sha256"] == m["artifacts"]["qwen4-q8-bf16"], "live engine")
    turns = evidence["turns"]
    require([len(t["calls"]) for t in turns] == [15, 4, 1, 2, 4], "live calls")
    require([t["tool_calls"] for t in turns] == [24, 4, 0, 1, 4], "tools")
    for turn in turns:
        rows = turn["calls"]
        require(all(r["fresh"] + r["reused"] == r["prompt"] for r in rows), "live input")
        n, reused, prefill, out, gen = (sum(r[k] for r in rows) for k in
                                       ("prompt", "reused", "prefill_ms", "generated", "generation_ms"))
        require(prefill + gen <= turn["wall_ms"] + len(rows), "engine vs wall")
        print(f"{turn['turn']}   {reused}/{n} reused ({reused/n:.2%})   "
              f"{prefill/1000:.3f} s read   {out} generated at {1000*out/gen:.2f} tok/s")
    require((n, reused, prefill, out, gen) == (505703, 502414, 3347, 17609, 246862), "last turn")
    last = rows[-1]
    require((last["prompt"], last["fresh"], last["prefill_ms"], last["generation_ms"]) ==
            (133465, 263, 400, 64881), "last call")


def packages(folder, probe, m):
    # Reuse the tar reader and GPU module decoder from the two previous studies.
    impl = runpy.run_path(str(ROOT.parent / "qwen4-conversation-cache-2026-12-18" / "verify_package.py"))
    artifacts = read("install.json")["archives"]
    facts = read("package.json")
    sums = "".join(f"{artifacts[k]}  {k}\n" for k in sorted(artifacts)).encode()
    public = ROOT / "public-release.json"
    if public.exists():
        rec = read(public.name)
        require(rec["tag_name"] == TAG and rec["target_commitish"] == COMMIT, "published target")
        require(not rec["draft"] and not rec["prerelease"], "stable release")
        digests = {a["name"]: a["digest"] for a in rec["assets"]}
        expected = dict(artifacts, SHA256SUMS=sha(sums))
        require(len(rec["assets"]) == 3 and digests == {k: "sha256:" + v for k, v in expected.items()},
                "GitHub digests")
    if folder is None:
        return
    require((folder / "SHA256SUMS").read_bytes() == sums, "downloaded checksum list")
    for name, digest in artifacts.items():
        saved, meta = impl["read_archive"](folder / name, digest)
        key = meta["build"]
        check = facts["builds"][key]
        require(name == f"skeptikal-strata-v0.2.34-gfx1151-{key}.tar.gz", name)
        require(meta["binary_sha256"] == check["binary_sha256"] == m["artifacts"][key], key)
        require(meta["geometry"] == check["geometry"] and meta["engine_version"] == "0.1.84", key)
        require(meta["engine_source"] == m["engine"] and meta["control_source"] == m["control"], key)
        inner = impl["manifest"](saved["SHA256SUMS"])
        inner["./SHA256SUMS"] = sha(saved["SHA256SUMS"])
        require(all(inner["./" + f] == h for f, h in check["files"].items()), "packaged metadata")
        switches = meta["launch"]["env"]
        q4 = key == "qwen4-q8-bf16"
        for switch in ("STRATA_CACHE_SHORT_PREFIX", "STRATA_CONV_CACHE_GDSF"):
            require((switches.get(switch, "0") == "1") == q4, switch)
        require(switches.get("STRATA_HYBRIDSPEC", "0") == "0", "controller")
        if q4:
            impl["check_gpu"](saved["bin/strata"], {"module_sha256": check["gpu_modules"]}, probe)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, help="directory with SHA256SUMS and both tar.gz files")
    parser.add_argument("--probe", type=Path, help="optional trusted local gfx1151 injection probe")
    args = parser.parse_args()
    if args.probe and not args.archives:
        parser.error("--probe requires --archives")
    integrity()
    m = read("measurements.json")
    cache_tests(m, read("verification.json")["qwen4"])
    assignments(m)
    speed(m)
    live(m)
    packages(args.archives, args.probe, m)
    print("All requested checks passed.")


if __name__ == "__main__":
    main()

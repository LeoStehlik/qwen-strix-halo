import json
from pathlib import Path

W = Path(__file__).absolute().parent


def add(label, exe, args, env):
    mode = label.split("-")[0]
    options = label.split("-")[2:]

    def put(name, value):
        if name in args:
            args[args.index(name) + 1] = str(value)
        else:
            args.extend([name, str(value)])

    for v in options:
        if v == "cold" or v.startswith("fixed"):
            continue
        if v == "paper":
            env.update(
                STRATA_IO_PREFETCH="0",
                STRATA_FILL_AHEAD="64",
                STRATA_TRACE="1",
                STRATA_PREFILL_WARM="0",
                STRATA_DUMP_FIRST_LOGITS=str(Path(env["STRATA_INSTALL_DIR"]) / "first"),
            )
        elif v == "prof":
            env["STRATA_DECODE_TIMING"] = "1"
            env["STRATA_VERIFY_PROFILE"] = "1"
            env["STRATA_ROUTE_STATS"] = "1"
            if mode.startswith("df"):
                env["STRATA_DF2_PROFILE"] = "1"
            if mode == "mtp":
                env["STRATA_MTP_PROFILE"] = "1"
        elif v == "clr":
            env["GPU_CLR_PROFILE_OUTPUT"] = str(
                Path(env["STRATA_INSTALL_DIR"]) / "clr.json"
            )
            env["GPU_FORCE_QUEUE_PROFILING"] = "1"
        elif v.startswith("w") and v[1:].isdigit():
            put("--spec", int(v[1:]))
        elif v.startswith("p") and v[1:].isdigit():
            put("--spec-min-p", int(v[1:]) / 100)
        elif v.startswith("tau"):
            env["STRATA_MTP_CONF_TAU"] = str(int(v[3:]) / 100)
        elif v.startswith("dc") and v[2:].isdigit():
            put("--draft-conf", int(v[2:]) / 100)
        elif v == "tier":
            env["STRATA_MTP_2TIER_VOCAB"] = "1"
        elif v.startswith("chain"):
            put("--lookup-chain", int(v[5:]))
        elif v.startswith("mc"):
            put("--mtp-max-t", int(v[2:]))
        elif v == "stream":
            put("--mtp-hnorm", "stream")
        elif v.startswith("suffix"):
            put("--suffix-draft", int(v[6:]))
        elif v == "q4head":
            put("--mtp-q4", "head")
        elif v == "disablelook":
            put("--suffix-draft", 0)
            put("--lookup-max-t", 0)
        elif v.startswith("look"):
            put("--lookup-max-t", int(v[4:]))
        elif v == "qf":
            env["STRATA_QFUSE_HC"] = "1"
        elif v == "qfa":
            env["STRATA_QFUSE"] = "1"
        elif v == "lf":
            env["STRATA_LFUSE"] = "1"
        elif v.startswith("use"):
            exe = str(W / "binaries" / v[3:])
        elif v.startswith("add"):
            env.update(json.loads((W / "more.json").read_text())[v[3:]])
        elif v.startswith("set"):
            env.update(json.loads((W / "settings.json").read_text())[v[3:]])
        elif v == "fast":
            env["STRATA_EVICT_VRAM_PAGE_CACHE"] = "0"
        elif v == "small":
            put("--max-context", 8192)
        elif v == "fp16":
            put("--kv", "fp16")
        elif v == "dump":
            env["STRATA_LOGITS_DUMP"] = str(
                Path(env["STRATA_INSTALL_DIR"]) / "scores.bin"
            )
        elif v == "noTrace":
            for k in (
                "STRATA_R9700_Q4_DRAFT_TRACE",
                "STRATA_SPEC_TRACE",
                "STRATA_DRAFT_LOG",
            ):
                env.pop(k, None)
        else:
            raise ValueError(v)
    return exe

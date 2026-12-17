"""Round-trip four tool histories through each installed tokenizer. No model is loaded."""

import json
import sys
from pathlib import Path

sys.path[:0] = [str(Path.cwd()), str(Path.cwd() / "tools")]
from serve import frontend as F

TOOL = {
    "name": "show_widget",
    "parameters": {
        "type": "object",
        "properties": {
            "html": {"type": "string"},
            "pin": {"type": "boolean"},
            "height": {"type": "integer"},
            "refresh": {"type": "object"},
        },
    },
}


def body(values):
    return (
        "<function=show_widget>\n"
        + "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in values.items())
        + "</function>"
    )


if len(sys.argv) != 3:
    raise SystemExit(
        "Pass Qwen4 and Flash-Next pack directories. Run from the Control terminal folder."
    )
for name, pack in zip(("Qwen4", "Flash-Next"), sys.argv[1:]):
    path = Path(pack) / "tokenizer/chat_template.jinja"
    template = F.ChatTemplate(Path(path))
    from strata_tokenizer import Tokenizer

    tpath = Path(path).parent
    cfg = json.loads((tpath / "tokenizer.json").read_text())
    vocab = json.loads((tpath / "vocab.json").read_text())
    vocab = sorted(vocab, key=vocab.get)
    tok = Tokenizer(
        vocab,
        (tpath / "merges.txt").read_text().split("\n"),
        json.loads((tpath / "token_type.json").read_text()),
        cfg.get("pre") or "qwen35",
        cfg.get("special_ids") or None,
        normalizer=cfg.get("normalizer"),
    )
    for label, values in [
        ("bool", {"pin": "True"}),
        ("obj", {"refresh": '{"a":1,"b":true}'}),
        ("mixed", {"height": "32", "html": "hello"}),
        ("normal", {"pin": "true"}),
    ]:
        parser = F.OutputParser(thinking=False, tools=[TOOL], stream_tools=True)
        raw = "<tool_call>\n" + body(values) + "\n</tool_call>"
        events = parser.feed(raw) + parser.finish()
        call = next(e.call for e in events if e.kind == "tool_call")
        if hasattr(F, "WRITTEN_CALLS"):
            F.WRITTEN_CALLS.remember(call)
        args = json.loads(json.dumps(call.arguments))
        if label == "mixed":
            args = {"html": args["html"], "height": args["height"]}
        req = {
            "tools": [{"type": "function", "function": TOOL}],
            "messages": [
                {"role": "user", "content": "show it"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": call.id,
                            "type": "function",
                            "function": {"name": call.name, "arguments": json.dumps(args)},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": call.id, "content": "done"},
            ],
        }
        msgs, tools, _ = F.openai_to_messages(req)
        out = template.render(msgs, tools=tools, add_generation_prompt=True)
        rendered = out[out.rindex("<tool_call>") : out.rindex("</tool_call>") + len("</tool_call>")]
        wanted = (
            out[: out.rindex("<tool_call>")]
            + raw
            + out[out.rindex("</tool_call>") + len("</tool_call>") :]
        )
        enc = tok.encode(out, parse_special=True)
        exp = tok.encode(wanted, parse_special=True)
        delta = next((i for i, (l, r) in enumerate(zip(enc, exp)) if l != r), None)
        print(
            name,
            label,
            "exact" if enc == exp else "drift",
            "tokens",
            len(enc),
            len(exp),
            "diverge-at",
            delta,
        )

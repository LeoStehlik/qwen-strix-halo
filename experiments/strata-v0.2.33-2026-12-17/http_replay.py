#!/usr/bin/env python3
"""Replay the streamed argument case against an authenticated loopback archive."""

import argparse
import hashlib
import json
import os
import time
import urllib.request

MODELS = {"q4": "qwen4-35b-a3b-q8_0", "flash": "qwen3.8-flash-next-unsloth-ud-q4_k_xl"}


def conversation(family="q4"):
    description = {
        "type": "object",
        "properties": {
            "units": {"type": "integer"},
            "urgent": {"type": "boolean"},
            "reference": {"type": "string"},
        },
        "required": ["units", "urgent", "reference"],
    }
    prefix = "Synthetic dispatch context. Only the instruction below matters.\n" + "".join(
        f"Route {i:04d} | depot {(i * 11) % 83:02d} | capacity {(i * 13) % 599:03d} | entry for planning only.\n"
        for i in range(230)
    )
    prompt = prefix + (
        "\nUse lookup_manifest once. Pass units first, set to 32. Pass urgent second, set to True. "
        "Pass reference last, the string 73192. Do not output an explanation."
    )
    tooling = [
        {
            "type": "function",
            "function": {
                "name": "lookup_manifest",
                "description": "Retrieve a synthetic manifest by reference string.",
                "parameters": description,
            },
        }
    ]
    return {
        "model": MODELS[family],
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "reasoning_effort": "off",
        "chat_template_kwargs": {"enable_thinking": False},
        "max_tokens": 160,
        "stream": True,
        "tools": tooling,
        "stream_options": {"include_usage": True},
    }


def stream(port, token, body):
    payload = json.dumps(body).encode()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=payload,
        headers={"Authorization": "Bearer " + token, "Content-Type": "application/json"},
    )
    name = call_id = arguments = answer = ""
    timings = {}
    done = False
    start = time.monotonic()
    with opener.open(req, timeout=180) as f:
        for line in f:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            event = json.loads(data)
            if event.get("timings"):
                timings = event["timings"]
            for choice in event.get("choices", []):
                delta = choice.get("delta", {})
                answer += delta.get("content") or ""
                for call in delta.get("tool_calls") or []:
                    call_id += call.get("id") or ""
                    fn = call.get("function", {})
                    name += fn.get("name") or ""
                    arguments += fn.get("arguments") or ""
    if not done:
        raise RuntimeError("incomplete event stream")
    print(
        json.dumps(
            {
                "seconds": round(time.monotonic() - start, 4),
                "cached": timings.get("cache_n"),
                "fresh": timings.get("prompt_n"),
                "answer": answer,
                "first_body_sha256": hashlib.sha256(payload).hexdigest()
                if len(body["messages"]) == 1
                else None,
            }
        )
    )
    return call_id, name, arguments, answer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default=8083, type=int)
    parser.add_argument("--family", choices=MODELS, default="q4")
    args = parser.parse_args()
    key = os.environ["STRATA_API_KEY"]
    body = conversation(args.family)
    call_id, name, arguments, _ = stream(args.port, key, body)
    if (
        not call_id
        or name != "lookup_manifest"
        or json.loads(arguments) != {"reference": "73192", "units": 32, "urgent": True}
    ):
        raise ValueError("unexpected tool call")
    body["messages"] += [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": arguments},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": call_id,
            "content": '{"status":"on_schedule","crate_count":38}',
        },
        {"role": "user", "content": "Return just the crate count from that result as a number."},
    ]
    if stream(args.port, key, body)[-1].strip() != "38":
        raise ValueError("wrong tool result")


if __name__ == "__main__":
    main()

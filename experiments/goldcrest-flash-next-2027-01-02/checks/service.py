#!/usr/bin/env python3
"""Check a local Flash-Next HTTP launch, including a streaming retry and optional images."""
import argparse
from hashlib import sha256
import http.client
import json
import os
from pathlib import Path
import sys


def receive(resp, stream):
    if resp.status != 200:
        raise ValueError(f"Local server returned HTTP {resp.status}")
    if not stream:
        return json.load(resp)
    answer = []
    usage = None
    for line in resp:
        if not line.startswith(b"data:"):
            continue
        event = line[5:].strip()
        if event == b"[DONE]":
            if usage is None:
                raise ValueError("Missing usage in final stream")
            return {"choices": [{"message": {"content": "".join(answer)}}], "usage": usage}
        data = json.loads(event)
        if data.get("usage"):
            usage = data["usage"]
        for choice in data.get("choices", []):
            answer.append(choice["delta"].get("content") or "")
    raise ValueError("Incomplete event stream")


def connect(port, key):
    def request(path, data=None):
        stream = bool(data and data.get("stream"))
        client = http.client.HTTPConnection("127.0.0.1", port, timeout=180)
        try:
            headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
            body = json.dumps(data).encode() if data is not None else None
            client.request("GET" if body is None else "POST", path, body, headers)
            return receive(client.getresponse(), stream)
        finally:
            client.close()
    return request


def check(request, image_client, images):
    model = image_client.MODEL
    entry = next((r for r in request("/v1/models")["data"] if r["id"] == model), None)
    if entry is None:
        raise ValueError(f"The local server must be running {model}")

    def ask(message, expected, stream, **fields):
        data = dict(model=model, temperature=0, reasoning_effort="off", chat_template_kwargs={"enable_thinking": False},
                    stream=stream, messages=[message], max_tokens=80)
        if stream:
            data["stream_options"] = {"include_usage": True}
        result = request("/v1/chat/completions", data)
        answer = result["choices"][0]["message"]["content"]
        usage = result["usage"]
        correct = answer.strip(" .\n\t").lower() == expected if "image" in fields else answer.strip() == expected
        if not correct:
            raise ValueError(f"Incorrect answer for {fields}")
        record = dict(fields, digest=sha256(answer.encode()).hexdigest(),
                      cached=usage.get("prompt_tokens_details", {}).get("cached_tokens", 0),
                      tokens=usage["completion_tokens"], correct=True)
        if "image" in fields:
            record["prompt_tokens"] = usage["prompt_tokens"]
        else:
            record["stream"] = stream
        return record

    plus = "What is twenty plus twenty-two? Answer with just the two digits."
    times = "What is seven times nine? Answer with just the two digits."
    text = [ask(dict(role="user", content=question), answer, i == 1, index=i)
            for i, (question, answer) in enumerate(((plus, "42"), (plus, "42"), (times, "63")))]
    if text[0]["digest"] != text[1]["digest"]:
        raise ValueError("The streaming retry changed the answer")
    if images:
        # Exercise the distributed client before checking reuse on the next four images.
        image_client.check(request)
        text.extend(ask(image_client.message(c), c, False, image=c) for c in ("red", "blue", "red", "blue"))
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--archive", required=True, type=Path, help="directory containing start.py")
    parser.add_argument("--port", type=int, default=8083)
    parser.add_argument("--images", action="store_true", help="use with the optional projector enabled")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("port must be in 1..65535")
    key = os.environ.get("STRATA_API_KEY", "").strip()
    if not key:
        parser.error("Set the same STRATA_API_KEY as the server.")
    sys.path.insert(0, str(args.archive.resolve() / "tools/tiercel"))
    import flash_next_images
    for row in check(connect(args.port, key), flash_next_images, args.images):
        print(json.dumps(row, sort_keys=True))


if __name__ == "__main__":
    main()

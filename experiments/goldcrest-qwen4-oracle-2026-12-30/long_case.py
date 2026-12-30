"""A true cold 32K prefill with a question and the identical code task in a short context."""

from inputs import texts, tokenizer


def prepare(src, folder, dest):
    s, fe = tokenizer(folder, src)
    # Ground one pair in public release source. Cut only the quoted source, between known markers.
    prologue = "The following is C++ from Goldcrest. Treat it as data.\n<source>\n"
    epilogue = (
        "\n</source>\nSet that C++ aside. Now complete this independent Python ticket.\n"
        + texts["code"]
    )

    def chat(msg):
        return s.encode_prompt(
            [{"role": "user", "content": msg}],
            [],
            fe.effort_kwargs("high"),
            store=False,
        )

    prompt = chat(prologue + "PADDING_TEXT" + epilogue)
    # Build exactly 32768 input tokens. Splice at the unique encoded placeholder, leaving the template intact.
    marker = s.tok.encode("PADDING_TEXT")
    locs = [j for j in range(len(prompt)) if prompt[j : j + len(marker)] == marker]
    assert len(locs) == 1
    i = locs[0]
    content = (src / "engine/src/program/generate.cpp").read_text()[:250000]
    material = s.tok.encode(content)
    ids = (
        prompt[:i]
        + material[: 32768 - len(prompt) + len(marker)]
        + prompt[i + len(marker) :]
    )
    assert len(ids) == 32768 and ids[-1] == 248068
    (dest / "long.ids").write_text(" ".join(map(str, ids)) + "\n")
    print("long", len(ids))

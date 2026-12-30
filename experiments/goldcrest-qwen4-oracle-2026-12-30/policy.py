"""One causal width rule, with outcomes replayed through the unmodified command-line verifier."""

import random


def transition(previous, accepted, levels=(5, 7, 12, 16)):
    """After a miss, start over. On a clean block grow by one rung."""
    if accepted < previous - 1:
        return levels[0]
    return levels[min(levels.index(previous) + 1, len(levels) - 1)]


def positions(length, seed, errors, pattern):
    if pattern and pattern.startswith(("protect-", "quick-")):
        pattern = pattern.split("-", 1)[1]
    if pattern and pattern.startswith("shift-"):
        from prediction import make

        assert length == 513 and not errors
        return make("jitter", seed)
    if pattern and pattern.startswith("phase-"):
        assert length == 513 and not errors and 1 <= seed <= 10
        return set(range(seed, seed + 501, 10))
    if pattern == "spaced":
        assert length == 513
        return set(range(10, 511, 10))
    if pattern == "clustered":
        assert length == 513
        return {k for j in (118, 248, 405) for k in range(j, j + 17)}
    if pattern and pattern.startswith("peer"):
        from headroom import paired

        _, kind, style = pattern.split("-")
        assert kind in ("burst", "spread") and style in (
            "better",
            "fixed",
            "reset5",
            "reset2",
            "guard",
            "quick",
        )
        assert length == 513 and not errors
        return paired(seed, kind == "burst")[int(style == "better")]
    assert pattern is None
    rng = random.Random(seed)
    return {i for i in range(1, length) if rng.random() < errors / 100}


def controlled(length, bad, levels=(5, 7, 12, 16)):
    first = 1
    t = levels[0]
    trace = []
    while first < length:
        accepted = 0
        while (
            accepted < t - 1
            and first + accepted < length - 1
            and first + accepted not in bad
        ):
            accepted += 1
        trace.append((t, accepted))
        first += accepted + 1
        t = transition(t, accepted, levels)
    return trace


def cycle(length, seed, errors, pattern):
    levels = (
        (2, 5, 7, 12, 16) if pattern and pattern.endswith("-reset2") else (5, 7, 12, 16)
    )
    if pattern and pattern.startswith("phase-"):
        from guard import orbit

        trace = orbit(length, seed, pattern == "phase-escape")
    elif pattern and pattern.startswith("shift-"):
        from guard import Controller, Escape, schedule

        trace = schedule(
            length,
            positions(length, seed, errors, pattern),
            Escape() if pattern == "shift-escape" else Controller(),
        )
    elif pattern and (
        pattern.startswith(("protect-", "quick-"))
        or pattern.endswith(("-guard", "-quick"))
    ):
        from guard import schedule
        from prediction import QuickExit

        faster = pattern.startswith("quick-") or pattern.endswith("-quick")
        trace = schedule(
            length,
            positions(length, seed, errors, pattern),
            QuickExit() if faster else None,
        )
    else:
        trace = controlled(length, positions(length, seed, errors, pattern), levels)
    widths = [w for w, a in trace]
    # The CLI consumes round zero for the prompt's last token and starts its timed cycle at one.
    return widths[-1:] + widths[:-1]

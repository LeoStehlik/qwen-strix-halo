"""Exact token-window bookkeeping. No probabilistic hashing or text normalization."""

from array import array


def windows(x, n):
    b = array("I", x).tobytes()
    width = n * array("I").itemsize
    for i in range(len(x) - n + 1):
        j = i * array("I").itemsize
        yield b[j : j + width]


def copies(tokens, prompt, n):
    """Count repeated windows, excluding windows in the prompt.
    Require that the first and later occurrences not overlap. Overlapping
    repeated windows are folded into coverage of the repeated portions.
    """
    starts, covered, last = [], 0, 0
    known = set(windows(prompt, n))
    seen = {}
    for i, block in enumerate(windows(tokens, n)):
        if block in known:
            continue
        j = seen.setdefault(block, i)
        if i >= j + n:
            if not starts:
                starts = [j, i]
            covered += i + n - max(last, i)
            last = i + n
    return {"first_pair": starts or None, "tokens_covered": covered}


def common(a, b):
    return next((i for i, (l, r) in enumerate(zip(a, b)) if l != r), min(len(a), len(b)))


def repetition(tokens, prompt):
    out = {}
    for n in (32, 128, 256):
        out[f"copy_{n}"] = copies(tokens, prompt, n)
    return out


if __name__ == "__main__":
    from random import Random

    rng = Random(871)
    for _ in range(120):
        n = rng.randint(1, 12)
        a = [rng.randrange(4) for _ in range(80)]
        a += a[: rng.randrange(10, 55)]
        p = a[rng.randrange(12) : rng.randrange(25, 60)]
        points = set()
        earliest = None
        for i in range(len(a) - n + 1):
            if a[i : i + n] in [p[j : j + n] for j in range(len(p) - n + 1)]:
                continue
            for j in range(i - n + 1):
                if a[i : i + n] == a[j : j + n]:
                    if earliest is None:
                        earliest = [j, i]
                    points.update(range(i, i + n))
                    break
        assert copies(a, p, n) == {"first_pair": earliest, "tokens_covered": len(points)}
    print("Window invariants OK")

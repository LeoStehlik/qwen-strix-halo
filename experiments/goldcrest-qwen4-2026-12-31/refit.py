"""Generate DFlash-2 proposals with the stock packer and with lower Q4 block error.
No target tensors or sample data are inputs to the scale search.
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

root = Path(os.environ["SOURCE"]).resolve()
sys.path.insert(0, str(root / "terminal/tools"))
import dflash2_pack as packer

stock = packer.quant_q4_0


def digest(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def decode(raw):
    b = np.frombuffer(raw, np.uint8).reshape(-1, 18)
    d = b[:, :2].copy().view("<f2").astype("f")
    q = np.concatenate([b[:, 2:] & 15, b[:, 2:] >> 4], axis=1).astype("f") - 8
    return q, d


def dot(x, y):
    return np.einsum("ij,ij->i", x, y)[:, None]


def cost(x):
    return dot(x, x)


def residual(x):
    b = decode(x)
    return b[0] * b[1]


def fit_block(x):
    # Always retain the original value as one candidate. Quantize with
    # both signs of the peak, then refit a representable scale three times.
    assert x.shape[1] == 32 and x.dtype == np.float32 and np.isfinite(x).all()
    base = stock(x)
    best, d = decode(base)
    loss = cost(x - best * d)
    peak = np.take_along_axis(x, np.abs(x).argmax(axis=1, keepdims=True), axis=1)
    for den in (-8.0, -7.5, -8.5, -7.0, -6.5, -6.0, -9.0, 8.0, 8.5):
        scale = peak / den
        for _ in range(3):
            q = np.clip(np.rint(x / np.where(scale != 0, scale, 1)), -8, 7)
            scale = (dot(q, x) / np.maximum(1, cost(q))).astype("e").astype("f")
            error = cost(x - q * scale)
            hit = error < loss
            np.copyto(d, scale, where=hit)
            np.copyto(best, q, where=hit)
            np.copyto(loss, error, where=hit)
    q = (best + 8).astype("B")
    out = np.empty((x.shape[0], 18), "B")
    out[:, :2] = d.astype("e").view("B")
    out[:, 2:] = q[:, :16] | (q[:, 16:] << 4)
    assert np.array_equal(cost(x - residual(out)), loss)
    a = x.astype("d") - residual(base)
    b = x.astype("d") - residual(out)
    da, db = cost(a), cost(b)
    # Fall back to the original block on any increase in float64 squared error.
    worse = db > da
    if worse.any():
        take = worse.ravel()
        out[take] = np.frombuffer(base, "B").reshape(-1, 18)[take]
        np.copyto(db, da, where=worse)
    assert (db <= da).all()
    return out, np.array(
        [x.size, cost(x.astype("d")).sum(), da.sum(), db.sum(), np.sum(db < da)],
        dtype="d",
    )


def few(x):
    raw = []
    stats = np.zeros(5)
    for j in range(0, len(x), 65536):
        y, m = fit_block(x[j : j + 65536])
        raw.append(y)
        stats += m
    return b"".join(y.tobytes() for y in raw), stats


def produce(source, folder, mode):
    path = folder / (mode + ".pack")
    if path.exists():
        raise FileExistsError(path)
    orig = source / "model.safetensors"
    cfg = source / "config.json"
    info = []

    def better(w):
        result, stat = few(w.reshape(-1, 32))
        info.append(stat)
        return result

    packer.quant_q4_0 = better if mode.startswith("fit") else stock
    packer.pack(
        str(orig),
        str(cfg),
        str(path),
        say=lambda *a: None,
        q4=mode != "q8",
        q4_selector=mode.endswith("sel"),
    )
    r = dict(kind=mode, size=path.stat().st_size, sha256=digest(path))
    if info:
        n, p, before, after, improved = np.sum(info, axis=0)
        r.update(
            values=int(n),
            norm2=p,
            stock_sse=before,
            fitted_sse=after,
            improved_blocks=int(improved),
            reduction=1 - after / before,
        )
    if mode == "q4sel":
        assert (
            r["sha256"]
            == "5998c27230a728413d0011a3f9522ea9f856b1ccd8d7f078c4a3335b62ff008b"
        )
    print(r, flush=True)
    path.with_suffix(".json").write_text(json.dumps(r, indent=2) + "\n")

    return r


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "checkpoint",
        type=Path,
        help="RadixArk model.safetensors and config.json directory",
    )
    parser.add_argument("output", type=Path, help="new output directory")
    parser.add_argument("modes", nargs="+", choices=("q4sel", "q4", "fit", "q8"))
    args = parser.parse_args()
    if len(set(args.modes)) != len(args.modes):
        parser.error("Choose each pack once")
    reference = json.loads(Path(__file__).with_name("draft-packs.json").read_text())
    for f, sha in reference["source"].items():
        if digest(args.checkpoint / f) != sha:
            parser.error("Unexpected checkpoint file " + f)
    args.output.mkdir()
    for mode in args.modes:
        result = produce(args.checkpoint, args.output, mode)
        if reference[mode]["sha256"] != result["sha256"]:
            raise ValueError(
                f"{mode} differed from the recorded pack. Check the source, NumPy version and processor."
            )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Regenerate the optional Goldcrest 2027.1.1 Qwen4 draft projection on the CPU."""
from pathlib import Path
import argparse
import ctypes
import hashlib
import math
import os

import numpy as np


HERE = Path(__file__).resolve().parent
MOMENT = "e5030dc4fdc71c58bbbfa3fefce45ba6a1f74c333c56a42c8129d028dc97aadd"
TRUNK = "ded1eb843f10d516c4f85a9be0784c48c1c0c1fef7cf02bdbc38196ab68270ef"
VOCAB = "babbc134538fd9a85f9ee812cdcf51c910ea324d7acf94a94cc1afee981617d9"
TABLE = "2671958e5e6c95614bc1e19c9335173bb055f2b1d6d401f41ce06e98a2bc4c3a"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def weights(path):
    check(path.stat().st_size == 37317581696, "expected the 40-layer trunk40.gguf")
    with path.open("rb") as f:
        check(hashlib.file_digest(f, "sha256").hexdigest() == TRUNK, "trunk40.gguf checksum")
    rows = np.memmap(path, np.dtype([("scale", "<f2"), ("q", "i1", 32)]),
                     mode="r", offset=11012480, shape=(248320, 64))
    return (rows["q"] * rows["scale"][:, :, None].astype("f4")).reshape(-1, 2048)


def moment():
    path = HERE / "second_moment.npy"
    check(hashlib.sha256(path.read_bytes()).hexdigest() == MOMENT, "activation statistics")
    lower = np.load(path, allow_pickle=False)
    check(lower.shape == (2048 * 2049 // 2,) and lower.dtype == np.dtype("<f4"), "lower triangle")
    cov = np.empty((2048, 2048), dtype="f4")
    i, j = np.tril_indices(2048)
    cov[i, j] = cov[j, i] = lower
    return cov


def eig(a):
    s, v = np.linalg.eigh(a.astype("f8"))
    return s[::-1].astype("f4"), v[:, ::-1].astype("f4")


def fit_projection(w, cov):
    # Reproduce the original precision, order of operations and component signs.
    z = w[:99000] - w[:99000].mean(0)
    c = z.T @ z / len(z)
    s, v = eig(cov)
    root = np.sqrt(s.clip(min=1e-10))
    a = v * root
    score, u = eig(a.T @ c @ a)
    b = (u.T / root[None, :]) @ v.T
    d = a @ u
    check(np.max(np.abs(b @ d - np.eye(2048))) < .003, "projection basis")
    freq = np.maximum(score[:256], 1e-10) ** .5
    freq /= np.median(freq)
    return (b[:256] * freq[:, None]).copy(), d[:, :256] / freq[None, :]


def q8(a):
    blocks = a.reshape(256, 64, 32)
    scale = np.abs(blocks).max(axis=-1) / 127.0
    reciprocal = np.where(scale != 0, 1.0 / np.where(scale == 0, 1, scale), 0.0)
    codes = np.rint(blocks * reciprocal[..., None]).astype("i1")
    out = np.empty((256, 64, 34), "u1")
    out[:, :, :2] = scale.astype("<f2").view("u1").reshape(256, 64, 2)
    out[:, :, 2:] = codes.view("u1")
    return out.tobytes()


def q4(rows, library):
    lib = ctypes.CDLL(str(library.resolve()))
    fit = lib.fitq
    fit.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int,
                    ctypes.c_void_p, ctypes.c_int]
    fit.restype = ctypes.c_double
    blocks = np.zeros((len(rows), 8, 18), "u1")
    loss = fit(rows.ctypes.data, blocks.ctypes.data, rows.size // 32, 0, None, 8)
    check(math.isfinite(loss), "Q4 fitting error")
    levels = blocks[:, :, 2:]
    q = np.concatenate([levels & 15, levels >> 4], -1).reshape(len(rows), 32, 8)
    packed = (q[:, :, :4] | (q[:, :, 4:] << 4)).copy()
    check(np.array_equal(np.concatenate([packed & 15, packed >> 4], -1), q), "Q4 packing")
    return packed.tobytes() + blocks[:, :, :2].copy().tobytes()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trunk", type=Path)
    parser.add_argument("library", type=Path, help="local build of qmse.cpp")
    parser.add_argument("output", type=Path, help="new path for qwen4-draft-r256.bin")
    args = parser.parse_args()
    check(os.environ.get("OPENBLAS_NUM_THREADS") == "4", "set OPENBLAS_NUM_THREADS=4")
    check(not args.output.exists(), "choose a new output file")
    ids = np.r_[np.arange(98304, dtype="<i4"), np.arange(247000, 248320, dtype="<i4")]
    check(hashlib.sha256(ids.tobytes()).hexdigest() == VOCAB, "vocabulary")
    w = weights(args.trunk)
    transform, basis = fit_projection(w, moment())
    rows = np.ascontiguousarray(w[ids[(np.arange(len(ids)) * 4099) % len(ids)]] @ basis, dtype="f4")
    check(np.isfinite(transform).all() and np.isfinite(rows).all(), "non-finite projection")
    table = q8(transform) + q4(rows, args.library)
    actual = hashlib.sha256(table).hexdigest()
    print(len(table), actual)
    check(len(table) == 14902912 and actual == TABLE,
          "projection differs from the release. Check the numerical libraries and CPU settings")
    with args.output.open("xb") as f:
        f.write(table)


if __name__ == "__main__":
    main()

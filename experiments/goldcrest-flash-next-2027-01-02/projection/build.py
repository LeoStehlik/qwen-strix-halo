#!/usr/bin/env python3
"""Regenerate the optional Goldcrest Qwen3.8 Flash-Next draft projection on the CPU."""
from pathlib import Path
import argparse
import ctypes
import hashlib
import math
import os

import numpy as np


HERE = Path(__file__).resolve().parent
MOMENT = "8ebecdcf59193946b30325faeabe7c37dc74a48ba9b3885b5fd1cc83a8e5c76b"
ALL_HEAD = "2801d79db74bcae38b47fd5051f03136d8ca7715abeba7d92b49ba46c696bc33"
ALL_TABLE = "6b56fc591a7db057c54e8c3d7c1a8d49e39ba8fd4891b71273c54912081d2c22"
HEAD = "22ee31606db1a3f42605f9b1d724fd381926f28d50c67f6d147a667d89e77516"
VOCAB = "b1e1d3a7a9e4bf862dcd5923ce661fb59bbd07907e594df5cf86a62ac235cb91"
TABLE = "ce5e4bb4db828692823d92d62d8b0452e125610c4b0ffc6d2db188933a78633d"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def weights(path, ids):
    check(path.stat().st_size == 49859583136, "expected shard 00002-of-00004 of UD-Q4_K_XL")
    head = np.memmap(path, np.dtype([("scale", "<f2"), ("q", "i1", 32)]),
                     mode="r", offset=18720, shape=(248320, 80))
    check(hashlib.sha256(head).hexdigest() == ALL_HEAD, "output head rows")
    if ids is None:
        rows = head
    else:
        check(ids.min() >= 0 and ids.max() < 248320, "token range")
        rows = head[ids]
        check(hashlib.sha256(rows).hexdigest() == HEAD, "draft head rows")
    return (rows["q"] * rows["scale"][:, :, None].astype("f4")).reshape(-1, 2560)


def moment():
    path = HERE / "second_moment.npy"
    check(hashlib.sha256(path.read_bytes()).hexdigest() == MOMENT, "activation statistics")
    lower = np.load(path, allow_pickle=False)
    check(lower.shape == (2560 * 2561 // 2,) and lower.dtype == np.dtype("<f4"), "lower triangle")
    cov = np.empty((2560, 2560), dtype="f4")
    i, j = np.tril_indices(2560)
    cov[i, j] = cov[j, i] = lower
    return cov


def eig(a):
    s, v = np.linalg.eigh(a.astype("f8"))
    return s[::-1].astype("f4"), v[:, ::-1].astype("f4")


def fit_projection(w, cov):
    # Reproduce the original precision, order of operations and component signs.
    c = w.T @ w / len(w)
    avg = w.mean(axis=0)
    c -= avg[:, None] * avg[None, :]
    s, v = eig(cov)
    root = np.sqrt(s.clip(min=max(1e-8, s[0] * 2e-7)))
    a = v * root
    score, u = eig(a.T @ c @ a)
    b = (u.T / root[None, :]) @ v.T
    d = a @ u
    check(np.max(np.abs(b[:256] @ d[:, :256] - np.eye(256))) < .003, "projection basis")
    freq = np.maximum(score[:256], 1e-10) ** .5
    freq /= np.median(freq)
    return (b[:256] * freq[:, None]).copy(), d[:, :256] / freq[None, :]


def q8(a):
    blocks = a.reshape(256, 80, 32)
    scale = np.abs(blocks).max(axis=-1) / 127.0
    reciprocal = np.where(scale != 0, 1.0 / np.where(scale == 0, 1, scale), 0.0)
    codes = np.rint(blocks * reciprocal[..., None]).astype("i1")
    out = np.empty((256, 80, 34), "u1")
    out[:, :, :2] = scale.astype("<f2").view("u1").reshape(256, 80, 2)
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
    parser.add_argument("shard", type=Path, help="Qwen3.8 Flash-Next UD-Q4_K_XL shard 2")
    parser.add_argument("--subset", type=Path, help="reproduce the earlier 106,299-row experiment with draft_vocab.bin")
    parser.add_argument("library", type=Path, help="local build of qmse.cpp")
    parser.add_argument("output", type=Path, help="new path for flash-next-draft-r256.bin")
    args = parser.parse_args()
    check(os.environ.get("OPENBLAS_NUM_THREADS") == "4", "set OPENBLAS_NUM_THREADS=4")
    check(not args.output.exists(), "choose a new output file")
    ids = None
    expected_size, expected_hash = 36454400, ALL_TABLE
    if args.subset is not None:
        check(args.subset.stat().st_size == 106299 * 4, "draft vocabulary length")
        ids = np.fromfile(args.subset, "<i4")
        check(hashlib.sha256(ids.tobytes()).hexdigest() == VOCAB, "draft vocabulary order")
        expected_size, expected_hash = 16003376, TABLE
    w = weights(args.shard, ids)
    transform, basis = fit_projection(w, moment())
    screen = np.ascontiguousarray(w @ basis, dtype="f4")
    del w
    rows = screen[(np.arange(len(screen)) * 4099) % len(screen)]
    check(np.isfinite(transform).all() and np.isfinite(rows).all(), "non-finite projection")
    table = q8(transform) + q4(rows, args.library)
    actual = hashlib.sha256(table).hexdigest()
    print(len(table), actual)
    check(len(table) == expected_size and actual == expected_hash,
          "projection differs from the measured build. Check the numerical libraries and CPU settings")
    with args.output.open("xb") as f:
        f.write(table)


if __name__ == "__main__":
    main()

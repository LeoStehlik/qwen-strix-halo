from pathlib import Path
import numpy as np, sys, json, os, hashlib

base = Path("runs/train")
meta = np.dtype(
    [
        ("h", "<i4", 16),
        ("tok", "<i4", (7, 16)),
        ("val", "<f4", (7, 16)),
        ("xq", [("ds", "<f2", 2), ("q", "i1", 32)], (7, 80)),
    ]
)


def load(path=base):
    slicecount = (path / "rank.bin").stat().st_size // meta.itemsize
    a = np.memmap(path / "rank.bin", mode="r", dtype=meta, shape=(slicecount,))
    return a


def real(src):
    return (src["xq"]["q"] * src["xq"]["ds"][:, :, :, :1].astype("<f4")).reshape(-1, 2560)


def weights():
    return np.memmap(base / "head.bin", mode="r", dtype=[("d", "<f2"), ("q", "i1", 32)], shape=(106299, 80))


def mat(w):
    return (w["q"] * w["d"][:, :, None].astype("<f4")).reshape(-1, 2560)


def ids():
    return np.fromfile(os.environ["FLVOC"], "<i4")

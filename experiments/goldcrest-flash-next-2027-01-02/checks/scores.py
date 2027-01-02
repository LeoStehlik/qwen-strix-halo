"""Digest complete FP32 vectors for committed decisions. Ignore rejected rows."""
import hashlib
import struct


def decisions(path, start, end, inputs, count):
    import numpy as np
    # A later round overwrites speculative rows from an earlier rejection.
    first = inputs - 1
    selected = {}
    with path.open("rb") as f:
        f.seek(start)
        while f.tell() < end:
            magic, width, size, _, pos = struct.unpack("<4iq", f.read(24))
            if magic != 0x53474F4C or size != 248320 or not 1 <= width <= 16:
                raise ValueError(f"Unknown logit record at {f.tell() - 24}")
            x = np.fromfile(f, "<f4", width * size).reshape(width, size)
            if not np.isfinite(x).all():
                raise ValueError("Non-finite score")
            for slot, y in enumerate(x):
                i = pos + slot - first
                if 0 <= i < count:
                    selected[i] = dict(offset=i, pos=pos + slot, width=width, slot=slot,
                                       vector=hashlib.sha256(y).hexdigest(), argmax=int(y.argmax()))
        if f.tell() != end or len(selected) != count:
            raise ValueError("Incomplete decision dump")
    return [selected[k] for k in range(count)]

#!/usr/bin/env python3
"""Fit a probability calibration to the 36 training prompts in the public replay."""
from pathlib import Path
import math
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import replay


def fit(rows):
    x = []
    y = []
    for pos, (hits, probabilities) in rows:
        for i, p in enumerate(probabilities):
            # The first wrong proposal is an observed miss. No later token
            # was tested under the correct history, so omit those labels.
            if i > hits or pos + i >= 255:
                break
            x.append((1., i, p - .8, math.sqrt(1 - p), -math.log(1.005 - p) - 2))
            y.append(float(hits > i))
    features, targets = np.asarray(x), np.asarray(y)
    w = np.zeros(features.shape[1])
    for _ in range(20):
        prob = 1 / (1 + np.exp(-features @ w))
        hessian = (features.T * (prob * (1 - prob))) @ features + np.eye(len(w))
        update = np.linalg.solve(hessian, features.T @ (prob - targets) + w)
        w -= update
        if np.linalg.norm(update) < 1e-6:
            break
    return len(x), w.round(4)


if __name__ == "__main__":
    groups = replay.load("f248320_4")
    samples, coef = fit((i, r) for name, group in groups.items() if int(name[-2:]) % 4 != 3
                        for i, r in enumerate(group))
    print("Conditional labels", samples, "coefficients", coef)
    if not np.array_equal(coef, [-.9811, -.0438, 2.4719, 4.19, 1.403]):
        raise SystemExit("Fit differs from the measured coefficients")

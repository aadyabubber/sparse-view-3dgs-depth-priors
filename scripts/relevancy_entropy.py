"""
Relevancy-map entropy: the metric used for Hypothesis 2 (LangSplat semantic alignment).

For a text query (e.g. "wheel"), LangSplat renders a relevancy map R(x, y) >= 0 that
says how strongly each pixel matches the query. We treat it as a probability
distribution over pixels and take its Shannon entropy:

    p(x, y) = R(x, y) / sum(R)
    H = - sum p * ln p          (in nats)

Lower entropy = the relevance is concentrated on a few pixels (sharp localization).
The maximum possible value is ln(number of pixels), reached by a perfectly uniform map.
For a 979 x 546 render that is ln(534,534) ~= 13.19 nats. The values reported in the
README (13.11-13.18) sit just below this ceiling, so both models' maps are nearly
uniform. That is why the difference between them is not meaningful.

This is a clean re-implementation of the metric for reuse; the relevancy maps
themselves come from the official LangSplat renderer.

Usage:
    python scripts/relevancy_entropy.py path/to/relevancy_map.png [more maps ...]
    python scripts/relevancy_entropy.py --demo
"""
import argparse
import sys

import numpy as np


def relevancy_entropy(rel_map: np.ndarray) -> float:
    r = np.asarray(rel_map, dtype=np.float64)
    if r.ndim == 3:                      # colour/heatmap image -> single channel
        r = r.mean(axis=2)
    r = r - r.min()                      # make non-negative
    total = r.sum()
    if total <= 0:
        return float(np.log(r.size))    # flat map = maximum entropy
    p = r / total
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def max_entropy(shape) -> float:
    return float(np.log(np.prod(shape[:2])))


def _demo():
    h, w = 546, 979
    yy, xx = np.mgrid[:h, :w]
    uniform = np.ones((h, w))
    blob = np.exp(-(((xx - 500) / 40.0) ** 2 + ((yy - 300) / 40.0) ** 2))
    noisy = uniform + 0.05 * np.random.default_rng(0).random((h, w))
    print(f"max possible entropy      : {max_entropy((h, w)):.3f} nats")
    print(f"uniform map               : {relevancy_entropy(uniform):.3f} nats")
    print(f"near-uniform noisy map    : {relevancy_entropy(noisy):.3f} nats")
    print(f"sharp blob on the object  : {relevancy_entropy(blob):.3f} nats  <- good localization")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("maps", nargs="*")
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    if a.demo or not a.maps:
        _demo()
        sys.exit(0)
    import cv2
    for path in a.maps:
        m = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if m is None:
            print(f"could not read {path}")
            continue
        print(f"{path}: H = {relevancy_entropy(m):.4f} nats (max {max_entropy(m.shape):.4f})")

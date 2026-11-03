"""Write a synthetic stand-in for pneumoniamnist_128.npz, for CPU tests only.

Same array names, shapes, dtypes and class balance as the real file (train 4708,
validation 524 including 8 exact duplicates of training images, test 624, 128x128
uint8), so every assertion of the Gym code holds. The images are noise with a
class-dependent bright blob: learnable, but not medical data. Results on it say
nothing about the real study.
"""
from pathlib import Path
import argparse, hashlib
import numpy as np


def images(rng, labels):
    n = len(labels)
    yy, xx = np.mgrid[0:128, 0:128]
    out = rng.normal(110, 28, size=(n, 128, 128))
    cy, cx = rng.uniform(40, 88, n), rng.uniform(40, 88, n)
    blob = np.exp(-(((yy[None] - cy[:, None, None]) ** 2 + (xx[None] - cx[:, None, None]) ** 2) / (2 * 14.0 ** 2)))
    strength = np.where(labels == 1, rng.uniform(20, 60, n), rng.uniform(-10, 25, n))
    return np.clip(out + strength[:, None, None] * blob, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    split = {}
    for name, n, p_pneumonia in [("train", 4708, 0.742), ("val", 524, 0.742), ("test", 624, 0.625)]:
        y = (rng.random(n) < p_pneumonia).astype(np.uint8)
        split[name] = [images(rng, y), y]
    # 8 validation images are exact copies of training images, as in the real data
    for k, i in enumerate(rng.choice(4708, 8, replace=False)):
        split["val"][0][k], split["val"][1][k] = split["train"][0][i], split["train"][1][i]
    arrays = {f"{s}_{v}": (split[s][0] if v == "images" else split[s][1].reshape(-1, 1)) for s in split for v in ["images", "labels"]}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, **arrays)
    print(a.out, "md5", hashlib.md5(a.out.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()

"""Evaluate feature matrices saved locally. No network access."""
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist, pdist


def vendi(x):
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Cosine similarity requires nonzero vectors")
    u = x / norms
    p = np.linalg.eigvalsh((u.T @ u) / len(u))
    p = p[p > 0]
    return np.exp(-np.sum(p * np.log(p)))


def evaluate(real, generated, k=10):
    if not 0 < k < len(real) or not len(generated):
        raise ValueError("Check reference size, k and generated count")
    distances = cdist(real, real)
    np.fill_diagonal(distances, np.inf)
    radii = np.partition(distances, k-1, axis=1)[:, k-1]
    hits = cdist(real, generated) <= radii[:, None]
    return dict(mean_distance=pdist(generated).mean(), vendi=vendi(generated),
                density=hits.sum() / (k * len(generated)),
                coverage=hits.any(axis=1).mean())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    with np.load(args.folder / "PCA_fit_real547.npz", allow_pickle=False) as fit:
        features = np.load(args.folder / "real_features2048.npy", allow_pickle=False)
        real = (features - fit["mean"]) @ fit["components"].T
    print("real Vendi", round(vendi(real.astype(float)), 4))
    for group in ("FACT_off", "FACT_on"):
        x = np.load(args.folder / (group + "_PCA128_noL2.npy"), allow_pickle=False)
        scores = evaluate(real.astype(float), x.astype(float))
        print(group, len(x), {k: round(float(v), 4) for k, v in scores.items()})

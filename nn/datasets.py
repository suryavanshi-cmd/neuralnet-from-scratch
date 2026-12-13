"""Toy 2-D classification datasets generated with NumPy (no downloads).

Each returns X: (n, 2) float64 roughly inside [-1.5, 1.5] and y: (n,) integer labels.
"""
import numpy as np


def spirals(n=300, noise=0.2, classes=3, rng=None):
    """Interleaved spiral arms, one per class; not linearly separable."""
    rng = rng if rng is not None else np.random.default_rng()
    per = n // classes
    X, y = [], []
    for k in range(classes):
        r = np.linspace(0.05, 1.0, per)
        t = np.linspace(k * 4, (k + 1) * 4, per) + rng.normal(0, noise, per)
        X.append(np.c_[r * np.sin(t), r * np.cos(t)])
        y.append(np.full(per, k))
    return np.vstack(X), np.concatenate(y)


def moons(n=300, noise=0.1, rng=None):
    """Two interleaving half circles."""
    rng = rng if rng is not None else np.random.default_rng()
    half = n // 2
    t = np.linspace(0, np.pi, half)
    upper = np.c_[np.cos(t), np.sin(t)]
    lower = np.c_[1 - np.cos(t), 0.5 - np.sin(t)]
    X = np.vstack([upper, lower]) - [0.5, 0.25]  # centre the pair on the origin
    X += rng.normal(0, noise, X.shape)
    return X, np.repeat([0, 1], half)


def circles(n=300, noise=0.1, factor=0.5, rng=None):
    """A small circle inside a big one; needs a non-linear (closed) boundary."""
    rng = rng if rng is not None else np.random.default_rng()
    half = n // 2
    t = rng.uniform(0, 2 * np.pi, (2, half))
    outer = np.c_[np.cos(t[0]), np.sin(t[0])]
    inner = factor * np.c_[np.cos(t[1]), np.sin(t[1])]
    X = np.vstack([outer, inner]) + rng.normal(0, noise, (2 * half, 2))
    return X, np.repeat([0, 1], half)


DATASETS = {"spirals": spirals, "moons": moons, "circles": circles}


def make_dataset(name, n=300, noise=0.2, seed=0, val_frac=0.2):
    """Build a dataset, shuffle it and split into train/validation."""
    rng = np.random.default_rng(seed)
    X, y = DATASETS[name](n=n, noise=noise, rng=rng)
    idx = rng.permutation(len(X))
    X, y = X[idx], y[idx]
    n_val = int(len(X) * val_frac)
    return X[n_val:], y[n_val:], X[:n_val], y[:n_val]

"""Reproducible synthetic tensors for the demo, the figures and the tests.

These are draws from simple distributions with fixed seeds. They are not
trained weights; they only show what the tool reports for inputs whose
statistics are known.
"""
from __future__ import annotations

import numpy as np

DEMO_N = 1 << 20
SEEDS = {"gaussian": 11, "laplace": 12, "uniform": 13, "relu": 14}
LABELS = {
    "gaussian": "Gaussian, sigma 0.02",
    "laplace": "Laplace, scale 0.02",
    "uniform": "Uniform, -0.05 to 0.05",
    "relu": "Post-ReLU, max(0, N(0, 1))",
}


def synthetic(kind: str, n: int = DEMO_N, seed: int | None = None) -> np.ndarray:
    """float32 array of `n` draws of the named distribution."""
    if kind not in SEEDS:
        raise ValueError(f"unknown distribution {kind!r}; use one of {sorted(SEEDS)}")
    rng = np.random.default_rng(SEEDS[kind] if seed is None else seed)
    if kind == "gaussian":
        x = rng.normal(0.0, 0.02, n)
    elif kind == "laplace":
        x = rng.laplace(0.0, 0.02, n)
    elif kind == "uniform":
        x = rng.uniform(-0.05, 0.05, n)
    else:
        x = np.maximum(rng.normal(0.0, 1.0, n), 0.0)
    return x.astype(np.float32)


def demo_layers(seed: int = 21) -> dict:
    """A small set of named float32 tensors with different shapes and scales,
    laid out like the layers of a model file. Synthetic, fixed seed."""
    rng = np.random.default_rng(seed)
    d, v = 256, 4096
    layers = {"embed.weight": rng.normal(0.0, 0.02, (v, d))}
    for i in range(3):
        layers[f"block{i}.attn.weight"] = rng.normal(0.0, 1.0 / np.sqrt(d), (d, d))
        layers[f"block{i}.attn.bias"] = np.zeros(d)
        layers[f"block{i}.mlp.weight"] = rng.laplace(0.0, 0.5 / np.sqrt(d), (4 * d, d))
        layers[f"block{i}.mlp.bias"] = rng.uniform(-0.01, 0.01, 4 * d)
        layers[f"block{i}.norm.weight"] = 1.0 + rng.normal(0.0, 0.01, d)
    layers["head.weight"] = rng.normal(0.0, 0.05, (v // 4, d))
    return {k: np.asarray(a, dtype=np.float32) for k, a in layers.items()}

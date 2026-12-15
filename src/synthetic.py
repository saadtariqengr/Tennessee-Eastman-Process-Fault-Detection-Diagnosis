"""Small synthetic stand-in with the same schema as the real TEP files.

This exists ONLY so the pipeline and the tests can run without the multi-GB
download. It is not Tennessee Eastman data, its faults are arbitrary mean
shifts, and no result produced from it may be reported as a TEP result.
"""
import numpy as np
import pandas as pd

from . import config as C
from .data_loader import Dataset
from .preprocessing import add_labels


def _make_run(rng, n_samples, loadings, mu, fault, last_normal, shift_vars, shift_size,
              ar=0.9, noise=0.4):
    k = loadings.shape[1]
    latent = np.zeros((n_samples, k))
    eps = rng.normal(size=(n_samples, k)) * np.sqrt(1 - ar ** 2)
    for t in range(1, n_samples):
        latent[t] = ar * latent[t - 1] + eps[t]
    x = mu + latent @ loadings.T + rng.normal(scale=noise, size=(n_samples, loadings.shape[0]))
    if fault > 0:
        t = np.arange(1, n_samples + 1)
        x[np.ix_(t > last_normal, shift_vars)] += shift_size
    return x


def make_frame(n_runs_per_fault, n_ff_runs, n_samples, split, seed, faults=range(1, 21)):
    rng = np.random.default_rng(seed)
    n_feat = len(C.FEATURES)
    # the "plant" (means and correlation structure) is the same for train and test
    plant = np.random.default_rng(999)
    loadings = plant.normal(scale=0.8, size=(n_feat, 6))
    mu = plant.normal(scale=3.0, size=n_feat)
    last_normal = C.LAST_NORMAL_SAMPLE[split]
    # a fixed (seeded) recipe for every fault, identical for train and test
    recipe_rng = np.random.default_rng(1234)
    recipes = {f: (recipe_rng.choice(n_feat, size=recipe_rng.integers(2, 6), replace=False),
                   recipe_rng.choice([0.4, 0.8, 1.5, 3.0]) * recipe_rng.choice([-1, 1]))
               for f in faults}
    blocks = []
    plan = [(0, n_ff_runs)] + [(f, n_runs_per_fault) for f in faults]
    for fault, n_runs in plan:
        for run in range(1, n_runs + 1):
            vars_, size = recipes.get(fault, (np.array([0]), 0.0))
            x = _make_run(rng, n_samples, loadings, mu, fault, last_normal, vars_, size)
            frame = pd.DataFrame(x.astype(np.float32), columns=C.FEATURES)
            frame.insert(0, "sample", np.arange(1, n_samples + 1, dtype=np.int32))
            frame.insert(0, "simulationRun", np.int32(run))
            frame.insert(0, "faultNumber", np.int32(fault))
            blocks.append(frame)
    return pd.concat(blocks, ignore_index=True)


def make_synthetic_dataset(n_runs=8, n_ff_runs=16, train_samples=500, test_samples=960,
                           seed=C.RANDOM_STATE):
    train = add_labels(make_frame(n_runs, n_ff_runs, train_samples, "train", seed), "train")
    test = add_labels(make_frame(max(2, n_runs // 2), max(4, n_ff_runs // 2), test_samples,
                                 "test", seed + 1), "test")
    return Dataset(train=train, test=test, inventory={"note": "synthetic data"},
                   synthetic=True)

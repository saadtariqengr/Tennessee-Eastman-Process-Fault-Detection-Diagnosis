"""Feature importance and model-free fault signatures.

Important: importance scores describe what a model relies on. They do not prove
that a variable physically causes a fault. Everything here is association only.
"""
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from . import config as C


def rf_importance(model, features):
    imp = pd.DataFrame({"feature": features, "importance_mean": model.feature_importances_})
    imp["importance_std"] = np.std([t.feature_importances_ for t in model.estimators_], axis=0)
    imp["description"] = [C.describe(f.split("_rm")[0]) for f in features]
    return imp.sort_values("importance_mean", ascending=False).reset_index(drop=True)


def permutation_table(model, X, y, features, n_samples=15000, n_repeats=3,
                      seed=C.RANDOM_STATE, n_jobs=1):
    """Permutation importance on a stratified-ish subsample, scored by macro-F1."""
    rng = np.random.default_rng(seed)
    if len(y) > n_samples:
        idx = np.sort(rng.choice(len(y), n_samples, replace=False))
        X, y = X[idx], y[idx]
    res = permutation_importance(model, X, y, scoring="f1_macro", n_repeats=n_repeats,
                                 random_state=seed, n_jobs=n_jobs)
    out = pd.DataFrame({"feature": features, "importance_mean": res.importances_mean,
                        "importance_std": res.importances_std})
    out["description"] = [C.describe(f.split("_rm")[0]) for f in features]
    return out.sort_values("importance_mean", ascending=False).reset_index(drop=True)


def fault_signature_table(train_df, features, top_k=3):
    """For each fault, the variables whose mean moves furthest from normal (in
    fault-free standard deviations) after the onset. This does not use any model
    and is a useful cross-check on model importances."""
    base = [f for f in features if "_rm" not in f]
    normal = train_df[train_df["faultNumber"] == 0]
    mu, sd = normal[base].mean(), normal[base].std().replace(0, 1.0)
    rows = []
    for fault in sorted(f for f in train_df["faultNumber"].unique() if f > 0):
        sub = train_df[(train_df[C.LABEL_COL] == fault)]
        if sub.empty:
            continue
        shift = ((sub[base].mean() - mu) / sd)
        order = shift.abs().sort_values(ascending=False).index[:top_k]
        rows.append({
            "fault": int(fault),
            "description": C.FAULT_DESCRIPTIONS.get(int(fault), ""),
            "largest_mean_shift_sd": float(shift.abs().max()),
            "top_variables": "; ".join(f"{v} ({C.describe(v)}, {shift[v]:+.1f} sd)"
                                       for v in order),
        })
    return pd.DataFrame(rows)

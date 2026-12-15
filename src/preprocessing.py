"""Labelling, run-based splitting and scaling.

Rules that every function in this file follows:
  * labels come from the documented fault onset, not from the fault number alone
  * splits are made by whole simulation run, never by row
  * scalers are fitted on training rows only
"""
import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from . import config as C

log = logging.getLogger(__name__)


def make_run_id(fault, run):
    """Unique run key. The fault-free and faulty files both number their runs
    from 1, so the run number alone is not unique: the fault number is needed."""
    return np.asarray(fault, dtype=np.int64) * 10000 + np.asarray(run, dtype=np.int64)


def add_labels(df, split):
    """Add run_id, label (0..20) and binary columns and sort by run and time.

    A sample of a faulty run is labelled with the fault number only if its
    sample index is greater than the last normal sample for that split. The
    earlier part of the run is labelled 0 (normal).
    """
    if split not in C.LAST_NORMAL_SAMPLE:
        raise ValueError("split must be 'train' or 'test'")
    last_normal = C.LAST_NORMAL_SAMPLE[split]
    out = df.copy()
    out[C.RUN_COL] = make_run_id(out["faultNumber"], out["simulationRun"])
    is_fault = (out["faultNumber"] > 0) & (out["sample"] > last_normal)
    out[C.LABEL_COL] = np.where(is_fault, out["faultNumber"], 0).astype(np.int16)
    out[C.BINARY_COL] = (out[C.LABEL_COL] > 0).astype(np.int8)
    out = out.sort_values([C.RUN_COL, "sample"], kind="stable").reset_index(drop=True)
    return out


def feature_columns(df):
    """All model input columns: everything except ids and labels."""
    return [c for c in df.columns if c not in C.NON_FEATURE_COLS]


def assert_no_leaky_features(features):
    bad = [c for c in features if c in C.NON_FEATURE_COLS]
    if bad:
        raise AssertionError(f"identifier or label columns used as features: {bad}")


def split_by_run(df, val_fraction=0.2, seed=C.RANDOM_STATE):
    """Split into train and validation by whole run, stratified by fault number."""
    rng = np.random.default_rng(seed)
    val_runs = []
    for fault in sorted(df["faultNumber"].unique()):
        runs = np.sort(df.loc[df["faultNumber"] == fault, C.RUN_COL].unique())
        n_val = max(1, int(round(len(runs) * val_fraction)))
        if len(runs) - n_val < 1:
            n_val = len(runs) - 1
        val_runs.append(rng.choice(runs, size=n_val, replace=False))
    val_runs = np.concatenate(val_runs)
    is_val = df[C.RUN_COL].isin(val_runs)
    train, val = df[~is_val].reset_index(drop=True), df[is_val].reset_index(drop=True)
    assert set(train[C.RUN_COL]).isdisjoint(set(val[C.RUN_COL])), "run leakage in split"
    return train, val


def add_rolling_features(df, features, window=5):
    """Causal rolling mean per run: the value at time t only uses samples <= t.

    Runs are handled separately so nothing leaks across run boundaries. The
    frame must be sorted by run and sample (add_labels does that).
    """
    base = df[features].reset_index(drop=True)
    grouped = base.groupby(df[C.RUN_COL].to_numpy(), sort=False)
    rolled = grouped.rolling(window, min_periods=1).mean()
    rolled = rolled.reset_index(level=0, drop=True).sort_index()
    rolled.columns = [f"{c}_rm{window}" for c in features]
    out = pd.concat([df.reset_index(drop=True), rolled.astype(np.float32)], axis=1)
    return out


def fit_scaler(X_train):
    scaler = StandardScaler()
    scaler.fit(X_train)
    return scaler


def find_constant_features(df, features):
    std = df[features].std()
    return list(std[std < 1e-12].index)


def estimate_onset_sample(faulty_df, fault_free_df, features, expected_first_faulty,
                          n_faults=4, n_features=5, window=3, search=30):
    """Estimate the first faulty sample from the data itself.

    Variables are standardised with fault-free statistics and averaged over runs
    for each sample index. For every fault, the variables whose mean changes the
    most between the documented pre-onset and post-onset periods are picked (the
    n_faults strongest faults, n_features variables each). For each of these
    curves we look, within +/- `search` samples of the documented onset, for the
    sample where the level jumps the most. The median over all curves is
    returned. This is a sanity check of the documented onset, not a replacement.
    """
    mu = fault_free_df[features].mean()
    sd = fault_free_df[features].std().replace(0, 1.0)
    curves, strength = {}, {}
    for fault in sorted(faulty_df["faultNumber"].unique()):
        sub = faulty_df[faulty_df["faultNumber"] == fault]
        z = (sub[features] - mu) / sd
        curve = z.groupby(sub["sample"].to_numpy()).mean().sort_index()
        pre = curve[curve.index < expected_first_faulty].mean()
        post = curve[curve.index >= expected_first_faulty].mean()
        diff = (post - pre).abs()
        curves[fault] = (curve, diff)
        strength[fault] = diff.nlargest(n_features).mean()
    chosen = sorted(strength, key=strength.get, reverse=True)[:n_faults]
    estimates = []
    for fault in chosen:
        curve, diff = curves[fault]
        samples = curve.index.to_numpy()
        for feat in diff.nlargest(n_features).index:
            values = curve[feat].to_numpy()
            best, best_gain = None, -np.inf
            for i in range(window, len(values) - window):
                if abs(samples[i] - expected_first_faulty) > search:
                    continue
                gain = abs(values[i:i + window].mean() - values[i - window:i].mean())
                if gain > best_gain:
                    best, best_gain = int(samples[i]), gain
            if best is not None:
                estimates.append(best)
    return int(np.median(estimates)) if estimates else None


def check_onset(ds, features, tolerance=3):
    """Compare configured and data-based onset for train and test. Returns dict."""
    result = {}
    for split, frame in (("train", ds.train), ("test", ds.test)):
        ff = frame[frame["faultNumber"] == 0]
        faulty = frame[frame["faultNumber"] > 0]
        expected = C.LAST_NORMAL_SAMPLE[split] + 1
        est = estimate_onset_sample(faulty, ff, features, expected)
        ok = est is not None and abs(est - expected) <= tolerance
        result[split] = {"configured_first_faulty_sample": expected,
                         "estimated_first_faulty_sample": est, "consistent": bool(ok)}
        if not ok:
            log.warning("onset check (%s): configured first faulty sample %s but data "
                        "suggest %s. Check the dataset README and src/config.py.",
                        split, expected, est)
    return result


@dataclass
class Splits:
    """Arrays ready for modelling. y_* hold 0..20 labels, b_* the binary labels."""
    features: list
    X_tr: np.ndarray
    X_val: np.ndarray
    X_te: np.ndarray
    Xs_tr: np.ndarray
    Xs_val: np.ndarray
    Xs_te: np.ndarray
    y_tr: np.ndarray
    y_val: np.ndarray
    y_te: np.ndarray
    meta_te: pd.DataFrame
    meta_val: pd.DataFrame
    scaler: StandardScaler

    @property
    def b_tr(self):
        return (self.y_tr > 0).astype(int)

    @property
    def b_val(self):
        return (self.y_val > 0).astype(int)

    @property
    def b_te(self):
        return (self.y_te > 0).astype(int)


def prepare_splits(ds, val_fraction=0.2, rolling_window=None, seed=C.RANDOM_STATE):
    """Build train/validation/test arrays. Scaler is fitted on train rows only."""
    train, test = ds.train, ds.test
    features = feature_columns(train)
    if rolling_window:
        base = list(features)
        train = add_rolling_features(train, base, rolling_window)
        test = add_rolling_features(test, base, rolling_window)
        features = feature_columns(train)
    assert_no_leaky_features(features)

    tr, val = split_by_run(train, val_fraction, seed)
    scaler = fit_scaler(tr[features].to_numpy())

    def arr(frame):
        return frame[features].to_numpy(dtype=np.float32)

    meta_cols = ["faultNumber", "simulationRun", "sample", C.RUN_COL]
    return Splits(
        features=features,
        X_tr=arr(tr), X_val=arr(val), X_te=arr(test),
        Xs_tr=scaler.transform(arr(tr)).astype(np.float32),
        Xs_val=scaler.transform(arr(val)).astype(np.float32),
        Xs_te=scaler.transform(arr(test)).astype(np.float32),
        y_tr=tr[C.LABEL_COL].to_numpy(), y_val=val[C.LABEL_COL].to_numpy(),
        y_te=test[C.LABEL_COL].to_numpy(),
        meta_te=test[meta_cols].reset_index(drop=True),
        meta_val=val[meta_cols].reset_index(drop=True),
        scaler=scaler,
    )

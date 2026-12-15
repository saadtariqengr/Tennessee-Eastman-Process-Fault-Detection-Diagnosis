"""Task C: unsupervised anomaly detection trained on fault-free data only.

Two detectors are used:
  * PCA monitoring with Hotelling T2 and SPE (Q statistic), a standard
    multivariate statistical process control method for chemical processes.
  * Isolation Forest.
Both are fitted on fault-free training runs. Alarm thresholds come from a set of
held-out fault-free validation runs (a high percentile of their scores), so the
threshold is not tuned on faulty data and not on the test set.
"""
import logging

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from . import config as C
from .evaluation import (binary_metrics, detection_delays, fault_free_alarm_rate,
                         per_fault_recall)

log = logging.getLogger(__name__)


class PCAMonitor:
    def __init__(self, variance=0.90):
        self.variance = variance

    def fit(self, X):
        self.scaler_ = StandardScaler().fit(X)
        Z = self.scaler_.transform(X)
        self.pca_ = PCA(n_components=self.variance, svd_solver="full").fit(Z)
        self.eigvals_ = self.pca_.explained_variance_
        return self

    def statistics(self, X):
        """Return (T2, SPE) for each row."""
        Z = self.scaler_.transform(X)
        scores = self.pca_.transform(Z)
        t2 = np.sum(scores ** 2 / self.eigvals_, axis=1)
        recon = self.pca_.inverse_transform(scores)
        spe = np.sum((Z - recon) ** 2, axis=1)
        return t2, spe

    @property
    def n_components(self):
        return int(self.pca_.n_components_)


def split_normal_runs(df_normal, val_fraction=0.25, seed=C.RANDOM_STATE):
    rng = np.random.default_rng(seed)
    runs = np.sort(df_normal[C.RUN_COL].unique())
    n_val = max(1, int(round(len(runs) * val_fraction)))
    val_runs = rng.choice(runs, size=n_val, replace=False)
    is_val = df_normal[C.RUN_COL].isin(val_runs)
    return df_normal[~is_val], df_normal[is_val]


def run_anomaly(train_df, features, X_te, y_te, meta_te, quantile=0.99,
                variance=0.90, seed=C.RANDOM_STATE, consecutive=3, n_jobs=-1):
    """Fit both detectors on fault-free training runs and evaluate on the test set.

    Returns (metrics table, per-fault recall table, delay per run, score dict).
    """
    normal = train_df[train_df["faultNumber"] == 0]
    if normal.empty:
        raise ValueError("no fault-free training data available")
    fit_df, thr_df = split_normal_runs(normal, 0.25, seed)
    X_fit = fit_df[features].to_numpy(dtype=np.float32)
    X_thr = thr_df[features].to_numpy(dtype=np.float32)
    b_te = (y_te > 0).astype(int)

    # PCA monitor
    pca = PCAMonitor(variance).fit(X_fit)
    t2_thr_samples, spe_thr_samples = pca.statistics(X_thr)
    t2_limit = float(np.quantile(t2_thr_samples, quantile))
    spe_limit = float(np.quantile(spe_thr_samples, quantile))
    t2_te, spe_te = pca.statistics(X_te)
    pca_alarm = ((t2_te > t2_limit) | (spe_te > spe_limit)).astype(int)
    pca_score = np.maximum(t2_te / t2_limit, spe_te / spe_limit)

    # Isolation Forest (scaled inputs so no variable dominates by units)
    scaler = StandardScaler().fit(X_fit)
    iso = IsolationForest(n_estimators=200, max_samples=min(20000, len(X_fit)),
                          contamination="auto", random_state=seed, n_jobs=n_jobs)
    iso.fit(scaler.transform(X_fit))
    iso_thr_scores = -iso.score_samples(scaler.transform(X_thr))
    iso_limit = float(np.quantile(iso_thr_scores, quantile))
    iso_te = -iso.score_samples(scaler.transform(X_te))
    iso_alarm = (iso_te > iso_limit).astype(int)

    detectors = {
        f"PCA T2/SPE ({pca.n_components} PCs)": (pca_alarm, pca_score),
        "Isolation Forest": (iso_alarm, iso_te),
    }
    rows, recall_frames, delay_frames = [], [], []
    for name, (alarm, score) in detectors.items():
        m = binary_metrics(b_te, alarm, score)
        ff = fault_free_alarm_rate(meta_te, alarm, consecutive)
        m.update({"model": name, "threshold_quantile": quantile,
                  "fault_free_test_sample_alarm_rate": ff["sample_alarm_rate"],
                  "fault_free_test_run_alarm_rate": ff["run_alarm_rate"]})
        rows.append(m)
        rec = per_fault_recall(y_te, alarm)
        rec["model"] = name
        recall_frames.append(rec)
        delays = detection_delays(meta_te, alarm, "test", consecutive)
        delays["model"] = name
        delay_frames.append(delays)
        log.info("anomaly %-28s recall %.3f FPR %.3f", name, m["recall"],
                 m["false_positive_rate"])
    table = pd.DataFrame(rows)
    first = ["model", "accuracy", "precision", "recall", "f1", "macro_f1",
             "false_positive_rate", "false_negative_rate"]
    table = table[first + [c for c in table.columns if c not in first]]
    scores = {"t2": t2_te, "spe": spe_te, "t2_limit": t2_limit, "spe_limit": spe_limit,
              "iso": iso_te, "iso_limit": iso_limit, "b_te": b_te}
    return (table, pd.concat(recall_frames, ignore_index=True),
            pd.concat(delay_frames, ignore_index=True), scores)

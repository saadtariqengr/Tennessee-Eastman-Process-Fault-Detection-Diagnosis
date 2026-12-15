"""Task A: supervised binary detection (normal versus faulty)."""
import logging
import time

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from . import config as C
from .evaluation import (binary_metrics, detection_delays, summarise_delays,
                         threshold_at_fpr)

log = logging.getLogger(__name__)


def make_models(include_svm=False, seed=C.RANDOM_STATE, n_jobs=-1, n_trees=100):
    models = {
        "Baseline (majority)": ("raw", DummyClassifier(strategy="most_frequent")),
        "Logistic Regression": ("scaled", LogisticRegression(
            max_iter=500, class_weight="balanced", C=1.0)),
        "Random Forest": ("raw", RandomForestClassifier(
            n_estimators=n_trees, max_depth=20, min_samples_leaf=3,
            max_features="sqrt", class_weight="balanced_subsample",
            n_jobs=n_jobs, random_state=seed)),
    }
    if include_svm:
        models["Linear SVM"] = ("scaled", LinearSVC(
            class_weight="balanced", C=1.0, max_iter=2000, dual="auto",
            random_state=seed))
    return models


def _scores(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return model.predict(X).astype(float)


def run_binary(sp, include_svm=False, seed=C.RANDOM_STATE, n_jobs=-1,
               target_fpr=0.01, consecutive=3, svm_max_rows=100000, n_trees=100):
    """Train on the training split, tune the alarm threshold on validation,
    evaluate once on the official test set.

    Returns (metrics_table, delay_per_run, fitted_models, test_scores).
    """
    rng = np.random.default_rng(seed)
    rows, delay_frames, fitted, test_scores = [], [], {}, {}
    for name, (kind, model) in make_models(include_svm, seed, n_jobs, n_trees).items():
        Xtr, Xval, Xte = ((sp.Xs_tr, sp.Xs_val, sp.Xs_te) if kind == "scaled"
                          else (sp.X_tr, sp.X_val, sp.X_te))
        y = sp.b_tr
        if name == "Linear SVM" and len(y) > svm_max_rows:
            idx = rng.choice(len(y), svm_max_rows, replace=False)
            Xfit, yfit = Xtr[idx], y[idx]
            log.info("SVM trained on a random %d row subsample (CPU limit)", svm_max_rows)
        else:
            Xfit, yfit = Xtr, y
        t0 = time.time()
        model.fit(Xfit, yfit)
        fit_s = time.time() - t0
        fitted[name] = model

        s_val, s_te = _scores(model, Xval), _scores(model, Xte)
        test_scores[name] = s_te
        variants = [(name, model.predict(Xte))]
        if name != "Baseline (majority)":
            thr = threshold_at_fpr(sp.b_val, s_val, target_fpr)
            variants.append((f"{name} (thr {int(target_fpr * 100)}% val FPR)",
                             (s_te > thr).astype(int)))
        for label, pred in variants:
            m = binary_metrics(sp.b_te, pred, s_te if name != "Baseline (majority)" else None)
            m.update({"model": label, "fit_seconds": round(fit_s, 1)})
            rows.append(m)
            per_run = detection_delays(sp.meta_te, pred, "test", consecutive)
            per_run["model"] = label
            delay_frames.append(per_run)
            log.info("binary %-40s recall %.3f FPR %.3f", label, m["recall"],
                     m["false_positive_rate"])
    table = pd.DataFrame(rows)
    first = ["model", "accuracy", "precision", "recall", "f1", "macro_f1",
             "false_positive_rate", "false_negative_rate"]
    table = table[first + [c for c in table.columns if c not in first]]
    delays = pd.concat(delay_frames, ignore_index=True)
    return table, delays, fitted, test_scores


def delay_summary_by_model(delays):
    frames = []
    for model, g in delays.groupby("model"):
        s = summarise_delays(g)
        s.insert(0, "model", model)
        frames.append(s)
    return pd.concat(frames, ignore_index=True)

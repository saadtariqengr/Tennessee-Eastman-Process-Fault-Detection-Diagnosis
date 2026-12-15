"""Task B: supervised multiclass diagnosis (normal = 0, faults 1 to 20)."""
import logging
import time

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from . import config as C
from .evaluation import confusion, multiclass_metrics

log = logging.getLogger(__name__)


def make_models(seed=C.RANDOM_STATE, n_jobs=-1, n_trees=100):
    return {
        "Baseline (majority)": ("raw", DummyClassifier(strategy="most_frequent")),
        "Logistic Regression": ("scaled", LogisticRegression(
            max_iter=500, class_weight="balanced", C=1.0)),
        "Random Forest": ("raw", RandomForestClassifier(
            n_estimators=n_trees, max_depth=20, min_samples_leaf=3,
            max_features="sqrt", class_weight="balanced_subsample",
            n_jobs=n_jobs, random_state=seed)),
    }


def run_diagnosis(sp, seed=C.RANDOM_STATE, n_jobs=-1, n_trees=100):
    """Returns (overall table, {model: per-class table}, {model: confusion}, models, preds)."""
    overall_rows, per_class, confs, fitted, preds = [], {}, {}, {}, {}
    for name, (kind, model) in make_models(seed, n_jobs, n_trees).items():
        Xtr, Xte = (sp.Xs_tr, sp.Xs_te) if kind == "scaled" else (sp.X_tr, sp.X_te)
        t0 = time.time()
        model.fit(Xtr, sp.y_tr)
        fit_s = time.time() - t0
        pred = model.predict(Xte)
        overall, pc = multiclass_metrics(sp.y_te, pred)
        overall.update({"model": name, "fit_seconds": round(fit_s, 1)})
        overall_rows.append(overall)
        per_class[name] = pc
        confs[name] = confusion(sp.y_te, pred)
        fitted[name], preds[name] = model, pred
        log.info("multiclass %-22s macro-F1 %.3f weighted-F1 %.3f", name,
                 overall["macro_f1"], overall["weighted_f1"])
    table = pd.DataFrame(overall_rows)
    cols = ["model", "accuracy", "macro_precision", "macro_recall", "macro_f1",
            "weighted_f1", "fit_seconds"]
    return table[cols], per_class, confs, fitted, preds


def top_confusions(cm, labels=None, k=5):
    """Largest off-diagonal confusions as a list of (true, predicted, count, share of true)."""
    labels = list(labels if labels is not None else C.CLASS_LABELS)
    out = []
    for i, t in enumerate(labels):
        row_total = cm[i].sum()
        for j, p in enumerate(labels):
            if i != j and cm[i, j] > 0 and row_total > 0:
                out.append((t, p, int(cm[i, j]), cm[i, j] / row_total))
    out.sort(key=lambda r: r[2], reverse=True)
    return out[:k]

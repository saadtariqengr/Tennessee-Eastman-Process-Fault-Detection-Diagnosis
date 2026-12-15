"""Metrics, confusion matrices and detection delay.

Detection delay definition used in this project (offline evaluation, not a
real-time deployment):
  * first faulty sample  = last normal sample + 1 (from src/config.py)
  * an alarm is CONFIRMED when `consecutive` alarm samples occur in a row
  * detection sample     = the sample at which the confirmation happens
  * delay (samples)      = detection sample - first faulty sample
  * delay (minutes)      = delay (samples) * 3
Alarms are only counted after the onset for the delay. A confirmed alarm before
the onset is counted as a false alarm for that run instead.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score,
                             confusion_matrix, f1_score, precision_recall_fscore_support,
                             precision_score, recall_score, roc_auc_score)

from . import config as C


def binary_metrics(y_true, y_pred, score=None):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "false_positive_rate": fp / (fp + tn) if (fp + tn) else float("nan"),
        "false_negative_rate": fn / (fn + tp) if (fn + tp) else float("nan"),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
    if score is not None and len(np.unique(y_true)) == 2:
        out["roc_auc"] = roc_auc_score(y_true, score)
        out["avg_precision"] = average_precision_score(y_true, score)
    return out


def multiclass_metrics(y_true, y_pred, labels=None):
    """Overall metrics plus a per-class table."""
    labels = list(labels if labels is not None else C.CLASS_LABELS)
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0)
    per_class = pd.DataFrame({"class": labels, "precision": p, "recall": r,
                              "f1": f, "support": s})
    per_class["description"] = [C.FAULT_DESCRIPTIONS.get(c, "") for c in labels]
    overall = {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": precision_score(y_true, y_pred, labels=labels,
                                           average="macro", zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, labels=labels,
                                     average="macro", zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, labels=labels, average="macro",
                             zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, labels=labels, average="weighted",
                                zero_division=0),
    }
    return overall, per_class


def confusion(y_true, y_pred, labels=None):
    labels = list(labels if labels is not None else C.CLASS_LABELS)
    return confusion_matrix(y_true, y_pred, labels=labels)


def threshold_at_fpr(y_true, score, target_fpr=0.01):
    """Score threshold that gives about target_fpr on the negatives (alarm if score > thr)."""
    neg = np.asarray(score)[np.asarray(y_true) == 0]
    return float(np.quantile(neg, 1.0 - target_fpr))


def detection_delays(meta, alarm, split="test", consecutive=3):
    """Per-run detection result for every faulty run.

    meta: frame with run_id, faultNumber, sample (same row order as `alarm`)
    alarm: 0/1 array, one entry per row of meta
    Returns a frame with one row per faulty run.
    """
    first_faulty = C.LAST_NORMAL_SAMPLE[split] + 1
    df = pd.DataFrame({"run_id": meta[C.RUN_COL].to_numpy(),
                       "fault": meta["faultNumber"].to_numpy(),
                       "sample": meta["sample"].to_numpy(),
                       "alarm": np.asarray(alarm).astype(int)})
    kernel = np.ones(consecutive, dtype=int)
    rows = []
    for run_id, g in df[df["fault"] > 0].groupby("run_id", sort=False):
        g = g.sort_values("sample")
        pre = g[g["sample"] < first_faulty]["alarm"].to_numpy()
        post = g[g["sample"] >= first_faulty]
        post_alarm = post["alarm"].to_numpy()
        post_samples = post["sample"].to_numpy()
        false_alarm = bool(len(pre) >= consecutive and
                           (np.convolve(pre, kernel, "valid") == consecutive).any())
        detected_at = np.nan
        if len(post_alarm) >= consecutive:
            hits = np.where(np.convolve(post_alarm, kernel, "valid") == consecutive)[0]
            if len(hits):
                detected_at = post_samples[hits[0] + consecutive - 1]
        delay = detected_at - first_faulty if not np.isnan(detected_at) else np.nan
        rows.append({"run_id": run_id, "fault": int(g["fault"].iloc[0]),
                     "detected": not np.isnan(detected_at),
                     "delay_samples": delay, "delay_minutes": delay * C.SAMPLE_MINUTES,
                     "false_alarm_before_onset": false_alarm})
    return pd.DataFrame(rows)


def summarise_delays(per_run):
    """Aggregate per fault: detection rate, delay statistics, pre-onset false alarms."""
    if per_run.empty:
        return pd.DataFrame()
    g = per_run.groupby("fault")
    out = pd.DataFrame({
        "runs": g.size(),
        "detection_rate": g["detected"].mean(),
        "median_delay_min": g["delay_minutes"].median(),
        "mean_delay_min": g["delay_minutes"].mean(),
        "pre_onset_false_alarm_rate": g["false_alarm_before_onset"].mean(),
    }).reset_index()
    return out


def fault_free_alarm_rate(meta, alarm, consecutive=3):
    """Share of fault-free runs with a confirmed alarm, plus the per-sample alarm rate."""
    df = pd.DataFrame({"run_id": meta[C.RUN_COL].to_numpy(),
                       "fault": meta["faultNumber"].to_numpy(),
                       "alarm": np.asarray(alarm).astype(int)})
    ff = df[df["fault"] == 0]
    if ff.empty:
        return {"sample_alarm_rate": float("nan"), "run_alarm_rate": float("nan")}
    kernel = np.ones(consecutive, dtype=int)
    flags = []
    for _, g in ff.groupby("run_id", sort=False):
        a = g["alarm"].to_numpy()
        flags.append(len(a) >= consecutive and
                     (np.convolve(a, kernel, "valid") == consecutive).any())
    return {"sample_alarm_rate": float(ff["alarm"].mean()),
            "run_alarm_rate": float(np.mean(flags))}


def per_fault_recall(y_true_label, alarm):
    """Recall of a detector for each fault number (post-onset samples only)."""
    df = pd.DataFrame({"label": np.asarray(y_true_label), "alarm": np.asarray(alarm)})
    df = df[df["label"] > 0]
    return df.groupby("label")["alarm"].mean().rename("recall").reset_index()

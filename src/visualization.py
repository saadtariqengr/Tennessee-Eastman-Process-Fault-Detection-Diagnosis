"""All plotting. Figures are saved as PNG files, nothing is shown on screen."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import config as C  # noqa: E402

DPI = 150


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def plot_class_distribution(labels_train, labels_test, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=False)
    for ax, lab, title in ((axes[0], labels_train, "Training subset"),
                           (axes[1], labels_test, "Testing subset")):
        counts = pd.Series(lab).value_counts().reindex(C.CLASS_LABELS, fill_value=0)
        ax.bar(counts.index, counts.values, color="#3b6ea5")
        ax.set_xlabel("Class (0 = normal, 1 to 20 = fault)")
        ax.set_ylabel("Samples")
        ax.set_title(title)
        ax.set_xticks(C.CLASS_LABELS)
        ax.tick_params(axis="x", labelsize=7)
    return _save(fig, path)


def plot_sensor_trends(df, faults, variables, onset_sample, path):
    """Mean and one standard deviation band over runs, fault versus fault-free."""
    fig, axes = plt.subplots(len(variables), len(faults),
                             figsize=(4.2 * len(faults), 2.4 * len(variables)),
                             squeeze=False, sharex=True)
    ff = df[df["faultNumber"] == 0]
    for j, fault in enumerate(faults):
        fa = df[df["faultNumber"] == fault]
        for i, var in enumerate(variables):
            ax = axes[i][j]
            for frame, label, color in ((ff, "normal", "#7f7f7f"),
                                        (fa, f"fault {fault}", "#c0392b")):
                if frame.empty:
                    continue
                g = frame.groupby("sample")[var]
                mean, sd = g.mean(), g.std().fillna(0)
                ax.plot(mean.index, mean.values, color=color, lw=1, label=label)
                ax.fill_between(mean.index, mean - sd, mean + sd, color=color, alpha=0.15)
            ax.axvline(onset_sample + 1, color="k", ls="--", lw=0.8)
            if j == 0:
                ax.set_ylabel(var, fontsize=8)
            if i == 0:
                ax.set_title(f"Fault {fault}: {C.FAULT_DESCRIPTIONS[fault]}", fontsize=7)
            if i == 0 and j == 0:
                ax.legend(fontsize=7)
    for ax in axes[-1]:
        ax.set_xlabel("Sample (3 min each)")
    return _save(fig, path)


def plot_correlation_heatmap(df_normal, features, path):
    corr = df_normal[features].corr().to_numpy()
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(0, len(features), 5))
    ax.set_xticklabels([features[i] for i in range(0, len(features), 5)],
                       rotation=90, fontsize=6)
    ax.set_yticks(range(0, len(features), 5))
    ax.set_yticklabels([features[i] for i in range(0, len(features), 5)], fontsize=6)
    fig.colorbar(im, ax=ax, label="Pearson correlation")
    ax.set_title("Correlation of process variables (normal operation)")
    return _save(fig, path)


def plot_confusion_matrix(cm, labels, title, path, normalise=True):
    cm = np.asarray(cm, dtype=float)
    shown = cm / cm.sum(axis=1, keepdims=True).clip(min=1) if normalise else cm
    n = len(labels)
    fig, ax = plt.subplots(figsize=(max(5, 0.42 * n + 2), max(4.5, 0.4 * n + 1.5)))
    im = ax.imshow(shown, cmap="Blues", vmin=0, vmax=1 if normalise else None)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, fontsize=7 if n > 5 else 10)
    ax.set_yticklabels(labels, fontsize=7 if n > 5 else 10)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=10)
    if n <= 5:
        for i in range(n):
            for j in range(n):
                ax.text(j, i, f"{int(cm[i, j])}", ha="center", va="center",
                        color="white" if shown[i, j] > 0.5 else "black", fontsize=9)
    fig.colorbar(im, ax=ax, label="Share of true class" if normalise else "Count")
    return _save(fig, path)


def plot_per_fault_f1(per_class, path, title="Per-class F1 on the test set"):
    fig, ax = plt.subplots(figsize=(9, 3.6))
    width = 0.8 / max(1, len(per_class))
    for k, (name, table) in enumerate(per_class.items()):
        ax.bar(table["class"] + k * width - 0.4 + width / 2, table["f1"], width, label=name)
    ax.set_xticks(C.CLASS_LABELS)
    ax.set_xlabel("Class (0 = normal)")
    ax.set_ylabel("F1 score")
    ax.set_ylim(0, 1.05)
    ax.set_title(title)
    ax.legend(fontsize=8)
    return _save(fig, path)


def plot_model_comparison(table, metrics, path, title):
    fig, ax = plt.subplots(figsize=(max(7, 1.5 * len(table)), 4))
    x = np.arange(len(table))
    width = 0.8 / len(metrics)
    for k, m in enumerate(metrics):
        ax.bar(x + k * width, table[m], width, label=m.replace("_", " "))
    ax.set_xticks(x + width * (len(metrics) - 1) / 2)
    ax.set_xticklabels(table["model"], rotation=20, ha="right", fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_title(title)
    ax.legend(fontsize=8)
    return _save(fig, path)


def plot_importance(table, path, title, value_col="importance_mean", top=15):
    top_tbl = table.sort_values(value_col, ascending=False).head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 0.35 * top + 1.2))
    labels = [f"{r.feature}  ({C.describe(r.feature.split('_rm')[0])})"
              for r in top_tbl.itertuples()]
    err = top_tbl["importance_std"] if "importance_std" in top_tbl else None
    ax.barh(labels, top_tbl[value_col], xerr=err, color="#3b6ea5")
    ax.set_xlabel(value_col.replace("_", " "))
    ax.set_title(title, fontsize=10)
    ax.tick_params(axis="y", labelsize=7)
    return _save(fig, path)


def plot_score_distribution(score, is_fault, limit, title, xlabel, path, log=True):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    score = np.asarray(score, dtype=float)
    lo = max(score.min(), 1e-6) if log else score.min()
    hi = np.quantile(score, 0.999)
    bins = np.geomspace(lo, hi, 80) if log else np.linspace(lo, hi, 80)
    ax.hist(np.clip(score[is_fault == 0], lo, hi), bins=bins, alpha=0.6, density=True,
            label="normal samples", color="#7f7f7f")
    ax.hist(np.clip(score[is_fault == 1], lo, hi), bins=bins, alpha=0.6, density=True,
            label="faulty samples", color="#c0392b")
    ax.axvline(limit, color="k", ls="--", label="alarm threshold")
    if log:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Density")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8)
    return _save(fig, path)


def plot_detection_delay(summary, path, title="Median detection delay per fault"):
    fig, ax = plt.subplots(figsize=(9, 3.8))
    models = list(summary["model"].unique())
    width = 0.8 / len(models)
    for k, m in enumerate(models):
        s = summary[summary["model"] == m].set_index("fault").reindex(range(1, 21))
        ax.bar(np.arange(1, 21) + k * width - 0.4 + width / 2,
               s["median_delay_min"].fillna(0), width, label=m)
        missed = s.index[s["detection_rate"].fillna(0) == 0]
        for f in missed:
            ax.text(f + k * width - 0.4 + width / 2, 1, "x", ha="center", fontsize=7)
    ax.set_xticks(range(1, 21))
    ax.set_xlabel("Fault number (x = never detected)")
    ax.set_ylabel("Median delay (minutes)")
    ax.set_title(title)
    ax.legend(fontsize=7)
    return _save(fig, path)


def plot_process_flowchart(path):
    """Simple workflow diagram used in the proposal (snake layout, two rows)."""
    row1 = ["TEP data\n(4 RData files)", "Load a subset of\nwhole runs", "Label samples\nusing fault onset",
            "Split by run,\nscale on train only"]
    row2 = ["Task A: binary\nTask B: multiclass\nTask C: PCA, IForest", "Metrics, delay,\nfeature importance",
            "Figures, tests,\nreport"]
    fig, ax = plt.subplots(figsize=(6.6, 2.2))
    ax.axis("off")
    ax.set_xlim(0, 5.6)
    ax.set_ylim(0, 2.0)
    box = dict(boxstyle="round,pad=0.35", fc="#e8eef6", ec="#3b6ea5")
    arrow = dict(arrowstyle="-|>", color="#3b6ea5")
    xs1 = [0.7, 2.1, 3.5, 4.9]
    for x, t in zip(xs1, row1):
        ax.text(x, 1.55, t, ha="center", va="center", fontsize=7, bbox=box)
    for a, b in zip(xs1[:-1], xs1[1:]):
        ax.annotate("", xy=(b - 0.62, 1.55), xytext=(a + 0.62, 1.55), arrowprops=arrow)
    xs2 = [4.7, 3.1, 1.6]
    for x, t in zip(xs2, row2):
        ax.text(x, 0.4, t, ha="center", va="center", fontsize=7, bbox=box)
    ax.annotate("", xy=(4.8, 0.85), xytext=(4.9, 1.2), arrowprops=arrow)
    for a, b in zip(xs2[:-1], xs2[1:]):
        ax.annotate("", xy=(b + 0.6, 0.4), xytext=(a - 0.78, 0.4), arrowprops=arrow)
    return _save(fig, path)

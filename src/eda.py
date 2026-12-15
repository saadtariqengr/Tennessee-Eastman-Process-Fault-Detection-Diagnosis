"""Exploratory data analysis: dimensions, missingness, duplicates, ranges, plots."""
import json
from pathlib import Path

import pandas as pd

from . import config as C
from . import visualization as viz
from .preprocessing import feature_columns


def summarise(df, name):
    feats = [c for c in feature_columns(df) if "_rm" not in c]
    counts = df[C.LABEL_COL].value_counts().sort_index()
    return {
        "name": name,
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "memory_mb": round(df.memory_usage(deep=True).sum() / 1e6, 1),
        "missing_values": int(df[feats].isna().sum().sum()),
        "duplicate_feature_rows": int(df.duplicated(subset=feats).sum()),
        "n_runs": int(df[C.RUN_COL].nunique()),
        "class_counts": {int(k): int(v) for k, v in counts.items()},
        "normal_share": float((df[C.LABEL_COL] == 0).mean()),
        "dtypes_ok": bool(all(str(df[f].dtype) == "float32" for f in feats)),
    }


def variable_ranges(df):
    feats = [c for c in feature_columns(df) if "_rm" not in c]
    desc = df[feats].describe().T[["min", "mean", "std", "max"]]
    desc["description"] = [C.describe(f) for f in desc.index]
    return desc


def run_eda(ds, results_dir, fig_dir, trend_faults=(1, 6, 13), trend_vars=None):
    results_dir, fig_dir = Path(results_dir), Path(fig_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    trend_vars = trend_vars or ["xmeas_1", "xmeas_7", "xmeas_9"]
    summary = {"train": summarise(ds.train, "train subset"),
               "test": summarise(ds.test, "test subset"),
               "inventory_of_full_files": ds.inventory}
    (results_dir / "eda_summary.json").write_text(json.dumps(summary, indent=2))
    variable_ranges(ds.train).to_csv(results_dir / "variable_ranges.csv")

    viz.plot_class_distribution(ds.train[C.LABEL_COL], ds.test[C.LABEL_COL],
                                fig_dir / "class_distribution.png")
    present = [f for f in trend_faults if f in set(ds.train["faultNumber"])]
    if present:
        viz.plot_sensor_trends(ds.train, present, trend_vars, C.LAST_NORMAL_SAMPLE["train"],
                               fig_dir / "sensor_trends.png")
    normal = ds.train[ds.train["faultNumber"] == 0]
    if len(normal) > 10:
        feats = [c for c in feature_columns(ds.train) if "_rm" not in c]
        viz.plot_correlation_heatmap(normal, feats, fig_dir / "correlation_heatmap.png")
    return summary

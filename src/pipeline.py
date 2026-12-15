"""End-to-end pipeline: EDA, three modelling tasks, explainability, saved outputs."""
import json
import logging
import platform
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from . import anomaly_detection, binary_detection, eda, explainability, fault_diagnosis
from . import config as C
from . import visualization as viz
from .evaluation import summarise_delays
from .feature_engineering import describe_features
from .preprocessing import check_onset, prepare_splits

log = logging.getLogger(__name__)


@dataclass
class Settings:
    results_dir: str = str(C.RESULTS_DIR)
    models_dir: str = str(C.MODELS_DIR)
    n_train_runs: int = 40
    n_test_runs: int = 10
    normal_multiplier: int = 2
    rolling_window: int = 0
    include_svm: bool = False
    n_trees: int = 100
    target_fpr: float = 0.01
    consecutive: int = 3
    pca_variance: float = 0.90
    threshold_quantile: float = 0.99
    seed: int = C.RANDOM_STATE
    n_jobs: int = -1
    save_models: bool = False
    stages: tuple = ("eda", "binary", "diagnosis", "anomaly", "explain")


def _csv(df, path, index=False):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=index, float_format="%.5f")


def run_pipeline(ds, cfg):
    t_start = time.time()
    res, figs = Path(cfg.results_dir), Path(cfg.results_dir) / "figures"
    res.mkdir(parents=True, exist_ok=True)
    summary = {"settings": asdict(cfg), "synthetic_data": ds.synthetic,
               "versions": {"python": platform.python_version(), "numpy": np.__version__,
                            "pandas": pd.__version__, "sklearn": sklearn.__version__}}
    if ds.synthetic:
        summary["warning"] = ("SYNTHETIC DATA. These outputs only show that the pipeline "
                              "runs. They are not Tennessee Eastman results.")

    base_features = [f for f in C.FEATURES]
    summary["onset_check"] = check_onset(ds, base_features)

    if "eda" in cfg.stages:
        summary["eda"] = eda.run_eda(ds, res, figs)
        sig = explainability.fault_signature_table(ds.train, base_features)
        _csv(sig, res / "fault_signatures.csv")

    sp = prepare_splits(ds, 0.2, cfg.rolling_window or None, cfg.seed)
    summary["features"] = describe_features(sp.features)
    summary["split_sizes"] = {"train_rows": int(len(sp.y_tr)), "validation_rows": int(len(sp.y_val)),
                              "test_rows": int(len(sp.y_te))}

    rf_multi = None
    if "binary" in cfg.stages:
        tab, delays, fitted, _ = binary_detection.run_binary(
            sp, cfg.include_svm, cfg.seed, cfg.n_jobs, cfg.target_fpr, cfg.consecutive,
            n_trees=cfg.n_trees)
        _csv(tab, res / "metrics_binary.csv")
        dsum = binary_detection.delay_summary_by_model(delays)
        _csv(dsum, res / "detection_delay_supervised.csv")
        viz.plot_model_comparison(tab, ["accuracy", "precision", "recall", "f1"],
                                  figs / "binary_model_comparison.png",
                                  "Task A: binary detection on the test set")
        for name in ("Random Forest", "Logistic Regression"):
            if name in fitted:
                kind = "scaled" if name == "Logistic Regression" else "raw"
                Xte = sp.Xs_te if kind == "scaled" else sp.X_te
                cm = np.array(__import__("sklearn.metrics", fromlist=["x"]).confusion_matrix(
                    sp.b_te, fitted[name].predict(Xte), labels=[0, 1]))
                viz.plot_confusion_matrix(cm, ["normal", "faulty"], f"Task A confusion matrix: {name}",
                                          figs / f"binary_confusion_{name.replace(' ', '_').lower()}.png",
                                          normalise=False)
                _csv(pd.DataFrame(cm, columns=["pred_normal", "pred_faulty"],
                                  index=["true_normal", "true_faulty"]),
                     res / f"binary_confusion_{name.replace(' ', '_').lower()}.csv", index=True)

    if "diagnosis" in cfg.stages or "explain" in cfg.stages:
        tab, per_class, confs, fitted, _ = fault_diagnosis.run_diagnosis(
            sp, cfg.seed, cfg.n_jobs, cfg.n_trees)
        _csv(tab, res / "metrics_multiclass.csv")
        for name, pc in per_class.items():
            _csv(pc, res / f"per_class_{name.replace(' ', '_').lower()}.csv")
            cm = confs[name]
            _csv(pd.DataFrame(cm, index=C.CLASS_LABELS, columns=C.CLASS_LABELS),
                 res / f"confusion_multiclass_{name.replace(' ', '_').lower()}.csv", index=True)
            if name != "Baseline (majority)":
                viz.plot_confusion_matrix(cm, C.CLASS_LABELS, f"Task B confusion matrix: {name}",
                                          figs / f"multiclass_confusion_{name.replace(' ', '_').lower()}.png")
        viz.plot_per_fault_f1({k: v for k, v in per_class.items()
                               if k != "Baseline (majority)"}, figs / "per_fault_f1.png")
        viz.plot_model_comparison(tab, ["accuracy", "macro_f1", "weighted_f1"],
                                  figs / "multiclass_model_comparison.png",
                                  "Task B: multiclass diagnosis on the test set")
        rf_multi = fitted["Random Forest"]
        summary["top_confusions_rf"] = [
            {"true": t, "predicted": p, "count": c, "share_of_true_class": round(float(s), 4)}
            for t, p, c, s in fault_diagnosis.top_confusions(confs["Random Forest"], k=8)]
        if cfg.save_models:
            import joblib
            Path(cfg.models_dir).mkdir(parents=True, exist_ok=True)
            joblib.dump(rf_multi, Path(cfg.models_dir) / "random_forest_multiclass.joblib",
                        compress=3)

    if "anomaly" in cfg.stages:
        base = [f for f in C.FEATURES]
        X_te = ds.test[base].to_numpy(dtype=np.float32)
        y_te = ds.test[C.LABEL_COL].to_numpy()
        tab, rec, delays, scores = anomaly_detection.run_anomaly(
            ds.train, base, X_te, y_te, sp.meta_te, cfg.threshold_quantile,
            cfg.pca_variance, cfg.seed, cfg.consecutive, cfg.n_jobs)
        _csv(tab, res / "metrics_anomaly.csv")
        _csv(rec, res / "anomaly_per_fault_recall.csv")
        dsum = binary_detection.delay_summary_by_model(delays)
        _csv(dsum, res / "detection_delay_anomaly.csv")
        viz.plot_detection_delay(dsum, figs / "detection_delay_anomaly.png",
                                 "Unsupervised detectors: median detection delay per fault")
        is_fault = scores["b_te"]
        viz.plot_score_distribution(scores["t2"], is_fault, scores["t2_limit"],
                                    "Hotelling T2 on the test set", "T2", figs / "anomaly_t2.png")
        viz.plot_score_distribution(scores["spe"], is_fault, scores["spe_limit"],
                                    "SPE (Q statistic) on the test set", "SPE", figs / "anomaly_spe.png")
        viz.plot_score_distribution(scores["iso"], is_fault, scores["iso_limit"],
                                    "Isolation Forest anomaly score on the test set",
                                    "anomaly score (higher is more abnormal)",
                                    figs / "anomaly_iforest.png", log=False)
        fig_tab = tab.copy()
        viz.plot_model_comparison(fig_tab, ["accuracy", "precision", "recall", "f1"],
                                  figs / "anomaly_comparison.png",
                                  "Task C: unsupervised detection on the test set")

    if "explain" in cfg.stages and rf_multi is not None:
        imp = explainability.rf_importance(rf_multi, sp.features)
        _csv(imp, res / "rf_importance.csv")
        viz.plot_importance(imp, figs / "rf_importance.png",
                            "Random Forest impurity importance (model reliance, not causation)")
        perm = explainability.permutation_table(rf_multi, sp.X_val, sp.y_val, sp.features,
                                                seed=cfg.seed, n_jobs=1)
        _csv(perm, res / "permutation_importance.csv")
        viz.plot_importance(perm, figs / "permutation_importance.png",
                            "Permutation importance on validation runs (drop in macro-F1)")

    summary["total_seconds"] = round(time.time() - t_start, 1)
    path = res / "summary.json"
    if path.exists():   # stage-by-stage runs (notebook) add to the same summary
        try:
            old = json.loads(path.read_text())
            if old.get("synthetic_data") == summary["synthetic_data"]:
                old.update(summary)
                summary = old
        except ValueError:
            pass
    path.write_text(json.dumps(summary, indent=2, default=str))
    log.info("pipeline finished in %.1f s, outputs in %s", summary["total_seconds"], res)
    return summary

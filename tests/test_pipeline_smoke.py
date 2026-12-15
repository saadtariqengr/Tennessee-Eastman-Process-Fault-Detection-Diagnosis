import json

from src.pipeline import Settings, run_pipeline


def test_pipeline_runs_end_to_end_on_small_synthetic_data(small_ds, tmp_path):
    cfg = Settings(results_dir=str(tmp_path / "res"), models_dir=str(tmp_path / "models"),
                   n_trees=8, n_jobs=1, save_models=True)
    summary = run_pipeline(small_ds, cfg)
    res = tmp_path / "res"
    for name in ["metrics_binary.csv", "metrics_multiclass.csv", "metrics_anomaly.csv",
                 "detection_delay_supervised.csv", "detection_delay_anomaly.csv",
                 "permutation_importance.csv", "fault_signatures.csv", "summary.json"]:
        assert (res / name).exists(), name
    for fig in ["class_distribution.png", "per_fault_f1.png", "anomaly_t2.png",
                "rf_importance.png", "multiclass_confusion_random_forest.png"]:
        assert (res / "figures" / fig).exists(), fig
    assert summary["synthetic_data"] is True
    assert json.loads((res / "summary.json").read_text())["warning"].startswith("SYNTHETIC")

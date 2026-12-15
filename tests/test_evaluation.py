import numpy as np
import pandas as pd

from src import config as C
from src.evaluation import (binary_metrics, detection_delays, fault_free_alarm_rate,
                            multiclass_metrics, summarise_delays, threshold_at_fpr)


def _meta(fault, n, run=1):
    return pd.DataFrame({"run_id": fault * 10000 + run, "faultNumber": fault,
                         "simulationRun": run, "sample": np.arange(1, n + 1)})


def test_binary_metrics_counts():
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0, 1, 0, 1, 1, 0])
    m = binary_metrics(y, p)
    assert (m["tn"], m["fp"], m["fn"], m["tp"]) == (2, 1, 1, 2)
    assert abs(m["false_positive_rate"] - 1 / 3) < 1e-9
    assert abs(m["recall"] - 2 / 3) < 1e-9


def test_multiclass_per_class_has_all_labels():
    y = np.array([0, 0, 1, 1, 2, 2])
    p = np.array([0, 1, 1, 1, 2, 0])
    overall, per = multiclass_metrics(y, p)
    assert len(per) == len(C.CLASS_LABELS)
    assert 0 <= overall["macro_f1"] <= 1
    assert per.loc[per["class"] == 5, "support"].iloc[0] == 0


def test_delay_is_exact_on_constructed_alarm():
    # test split: first faulty sample is 161. Alarm samples 165,166,167 (3 in a row).
    meta = _meta(4, 200)
    alarm = np.zeros(200, dtype=int)
    alarm[[164, 165, 166]] = 1            # samples 165, 166, 167 (index = sample - 1)
    out = detection_delays(meta, alarm, "test", consecutive=3)
    row = out.iloc[0]
    assert row["detected"]
    assert row["delay_samples"] == 167 - 161
    assert row["delay_minutes"] == (167 - 161) * C.SAMPLE_MINUTES
    assert not row["false_alarm_before_onset"]


def test_isolated_alarms_do_not_confirm():
    meta = _meta(4, 200)
    alarm = np.zeros(200, dtype=int)
    alarm[[170, 172, 174]] = 1
    out = detection_delays(meta, alarm, "test", consecutive=3)
    assert not out.iloc[0]["detected"] and np.isnan(out.iloc[0]["delay_samples"])


def test_pre_onset_alarm_counts_as_false_alarm_not_detection():
    meta = _meta(4, 200)
    alarm = np.zeros(200, dtype=int)
    alarm[[10, 11, 12]] = 1               # early streak, before onset
    out = detection_delays(meta, alarm, "test", consecutive=3)
    row = out.iloc[0]
    assert row["false_alarm_before_onset"] and not row["detected"]


def test_summarise_delays_detection_rate():
    meta = pd.concat([_meta(4, 200, 1), _meta(4, 200, 2)], ignore_index=True)
    alarm = np.zeros(400, dtype=int)
    alarm[[164, 165, 166]] = 1            # only run 1 detected
    per = detection_delays(meta, alarm, "test", consecutive=3)
    s = summarise_delays(per)
    assert s.loc[0, "detection_rate"] == 0.5


def test_fault_free_alarm_rate():
    meta = pd.concat([_meta(0, 100, 1), _meta(0, 100, 2)], ignore_index=True)
    alarm = np.zeros(200, dtype=int)
    alarm[[10, 11, 12]] = 1
    r = fault_free_alarm_rate(meta, alarm, 3)
    assert r["run_alarm_rate"] == 0.5 and abs(r["sample_alarm_rate"] - 3 / 200) < 1e-9


def test_threshold_at_fpr():
    rng = np.random.default_rng(0)
    y = np.concatenate([np.zeros(10000), np.ones(100)])
    s = np.concatenate([rng.normal(size=10000), rng.normal(loc=3, size=100)])
    thr = threshold_at_fpr(y, s, 0.01)
    assert abs((s[y == 0] > thr).mean() - 0.01) < 0.002

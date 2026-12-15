import numpy as np
import pandas as pd

from src import config as C
from src.preprocessing import add_labels, make_run_id


def _frame(fault, n=30):
    df = pd.DataFrame({"faultNumber": fault, "simulationRun": 1,
                       "sample": np.arange(1, n + 1)})
    for c in C.FEATURES:
        df[c] = 0.0
    return df


def test_pre_onset_samples_are_normal_train():
    out = add_labels(_frame(5, 30), "train")
    last = C.LAST_NORMAL_SAMPLE["train"]
    assert (out.loc[out["sample"] <= last, "label"] == 0).all()
    assert (out.loc[out["sample"] > last, "label"] == 5).all()


def test_onset_boundary_test_split():
    out = add_labels(_frame(3, 170), "test")
    assert out.loc[out["sample"] == 160, "label"].iloc[0] == 0
    assert out.loc[out["sample"] == 161, "label"].iloc[0] == 3


def test_fault_free_runs_all_normal():
    out = add_labels(_frame(0, 50), "train")
    assert (out["label"] == 0).all() and (out["binary"] == 0).all()


def test_binary_matches_label():
    out = add_labels(_frame(7, 40), "train")
    assert ((out["label"] > 0).astype(int) == out["binary"]).all()


def test_run_id_unique_across_fault_and_run():
    a = make_run_id(0, 5)
    b = make_run_id(3, 5)
    assert a != b


def test_sorted_by_run_then_sample():
    df = pd.concat([_frame(2, 25), _frame(1, 25)]).sample(frac=1.0, random_state=0)
    out = add_labels(df, "train")
    keys = list(zip(out["run_id"], out["sample"]))
    assert keys == sorted(keys)

import numpy as np
import pytest

from src import config as C
from src.preprocessing import (add_rolling_features, assert_no_leaky_features,
                               feature_columns, prepare_splits, split_by_run)


def test_split_has_no_run_overlap(small_ds):
    tr, val = split_by_run(small_ds.train, 0.2, seed=1)
    assert set(tr["run_id"]).isdisjoint(set(val["run_id"]))
    assert len(tr) + len(val) == len(small_ds.train)


def test_every_fault_present_in_both_parts(small_ds):
    tr, val = split_by_run(small_ds.train, 0.2, seed=1)
    assert set(tr["faultNumber"]) == set(val["faultNumber"]) == set(small_ds.train["faultNumber"])


def test_runs_stay_whole(small_ds):
    tr, val = split_by_run(small_ds.train, 0.2, seed=1)
    full = small_ds.train.groupby("run_id").size()
    for part in (tr, val):
        sizes = part.groupby("run_id").size()
        assert (sizes == full.loc[sizes.index]).all()


def test_features_exclude_ids_and_labels(small_ds):
    feats = feature_columns(small_ds.train)
    assert feats == C.FEATURES
    assert_no_leaky_features(feats)
    with pytest.raises(AssertionError):
        assert_no_leaky_features(feats + ["simulationRun"])


def test_scaler_fitted_on_train_rows_only(small_ds):
    sp = prepare_splits(small_ds, 0.2, None, seed=3)
    assert np.allclose(sp.Xs_tr.mean(axis=0), 0, atol=1e-3)
    # validation and test must NOT be exactly centred, they use the train statistics
    assert not np.allclose(sp.Xs_te.mean(axis=0), 0, atol=1e-3)
    assert sp.X_tr.shape[1] == sp.X_te.shape[1] == len(sp.features)


def test_rolling_features_are_causal(small_ds):
    df = small_ds.train.iloc[:400].copy()
    feats = ["xmeas_1", "xmeas_2"]
    out = add_rolling_features(df, feats, window=5)
    changed = df.copy()
    t = 200
    changed.loc[changed.index[t:], "xmeas_1"] += 100.0   # change the future only
    out2 = add_rolling_features(changed, feats, window=5)
    assert np.allclose(out["xmeas_1_rm5"].iloc[:t], out2["xmeas_1_rm5"].iloc[:t])


def test_rolling_does_not_cross_runs(small_ds):
    df = small_ds.train.iloc[:1000].copy()
    out = add_rolling_features(df, ["xmeas_1"], window=5)
    first_rows = out.groupby("run_id").head(1)
    assert np.allclose(first_rows["xmeas_1_rm5"], first_rows["xmeas_1"])

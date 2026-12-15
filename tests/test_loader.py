import pytest

from src import config as C
from src.data_loader import (DataNotFoundError, SchemaError, build_dataset, check_schema,
                             find_raw_file, select_runs)
from src.synthetic import make_frame


def test_missing_files_give_helpful_error(tmp_path):
    with pytest.raises(DataNotFoundError) as err:
        find_raw_file(tmp_path, "ff_train")
    assert "10.7910/DVN/6C3JR1" in str(err.value)


def test_check_schema_rejects_bad_table():
    import pandas as pd
    with pytest.raises(SchemaError):
        check_schema(pd.DataFrame({"a": [1], "b": [2]}))


def test_select_runs_keeps_whole_runs():
    df = make_frame(5, 6, 30, "train", seed=1, faults=range(1, 4))
    out = select_runs(df, 2, seed=0)
    runs = out.groupby("faultNumber")["simulationRun"].nunique()
    assert (runs == 2).all()
    sizes = out.groupby(["faultNumber", "simulationRun"]).size()
    assert (sizes == 30).all()


def test_rdata_roundtrip_and_build(tmp_path):
    pyreadr = pytest.importorskip("pyreadr")
    if not hasattr(pyreadr, "write_rdata"):
        pytest.skip("pyreadr too old to write RData")
    frames = {
        "ff_train": make_frame(0, 4, 40, "train", 1, faults=[])[lambda d: d.faultNumber == 0],
        "faulty_train": make_frame(3, 0, 40, "train", 2, faults=range(1, 4))[lambda d: d.faultNumber > 0],
        "ff_test": make_frame(0, 4, 200, "test", 3, faults=[])[lambda d: d.faultNumber == 0],
        "faulty_test": make_frame(3, 0, 200, "test", 4, faults=range(1, 4))[lambda d: d.faultNumber > 0],
    }
    for key, df in frames.items():
        pyreadr.write_rdata(str(tmp_path / C.RAW_FILES[key]), df.reset_index(drop=True),
                            df_name="dat")
    ds = build_dataset(tmp_path, n_train_runs=2, n_test_runs=2, normal_multiplier=2,
                       cache_dir=None)
    assert set(ds.train["faultNumber"]) == {0, 1, 2, 3}
    assert str(ds.train["xmeas_1"].dtype) == "float32"
    assert (ds.train.loc[(ds.train.faultNumber == 1) & (ds.train["sample"] <= 20), "label"] == 0).all()
    assert (ds.train.loc[(ds.train.faultNumber == 1) & (ds.train["sample"] > 20), "label"] == 1).all()
    assert ds.inventory["faulty_train"]["samples_per_run_max"] == 40


def test_recursive_search_and_csv_chunked_reader(tmp_path):
    import numpy as np
    sub = tmp_path / "nested" / "kaggle_dl"
    sub.mkdir(parents=True)
    ff = make_frame(0, 5, 40, "train", 1, faults=[])
    ff = ff[ff.faultNumber == 0]
    ff.to_csv(sub / "TEP_FaultFree_Training.csv")        # keeps an R-style index column
    path = find_raw_file(tmp_path, "ff_train")
    assert path.suffix == ".csv"
    from src.data_loader import _read_csv_subset
    out, inv = _read_csv_subset(path, 3, seed=0, chunksize=70)
    assert out.groupby("simulationRun").size().eq(40).all()
    assert out["simulationRun"].nunique() == 3
    assert inv["rows"] == 200 and inv["missing_values"] == 0
    assert str(out["xmeas_1"].dtype) == "float32"
    assert np.isfinite(out[C.FEATURES].to_numpy()).all()


def test_verify_inventory_flags_wrong_sizes():
    from src.data_loader import verify_inventory
    bad = {"ff_train": {"file": "x", "rows": 10, "fault_numbers": [0],
                        "samples_per_run_max": 500, "missing_values": 0}}
    assert any("rows" in p for p in verify_inventory(bad))


def test_dataverse_listing_parser():
    from src.download import parse_dataverse_listing
    listing = {"data": {"latestVersion": {"files": [
        {"dataFile": {"id": 1, "filename": "TEP_FaultFree_Training.tab",
                      "originalFileName": "TEP_FaultFree_Training.RData"}},
        {"dataFile": {"id": 2, "filename": "TEP_Faulty_Testing.RData"}},
        {"dataFile": {"id": 3, "filename": "README.txt"}}]}}}
    out = parse_dataverse_listing(listing)
    assert out == {"ff_train": (1, True), "faulty_test": (2, False)}


def test_download_sends_browser_user_agent_and_explains_403(monkeypatch):
    import urllib.error
    import urllib.request
    from src import download

    seen = {}

    def fake_urlopen(req, timeout=None):
        seen["ua"] = req.get_header("User-agent")
        raise urllib.error.HTTPError(req.full_url, 403, "Forbidden", {}, None)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(RuntimeError) as err:
        download._open("https://example.org/x")
    assert "Mozilla" in seen["ua"]
    assert "drive" in str(err.value) and "kaggle" in str(err.value)

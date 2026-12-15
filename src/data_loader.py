"""Loading the TEP RData files in a memory-conscious way.

The full dataset is large (the faulty testing file alone is roughly 9.6 million
rows by 55 columns). pyreadr cannot read RData in chunks, so we load one file
at a time, keep a random subset of WHOLE simulation runs (never random rows),
convert to float32 and free the original before reading the next file. The
subset is cached in data/processed so later runs start quickly.
"""
import gc
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .preprocessing import add_labels, make_run_id

log = logging.getLogger(__name__)


class DataNotFoundError(FileNotFoundError):
    pass


class SchemaError(ValueError):
    pass


@dataclass
class Dataset:
    train: pd.DataFrame
    test: pd.DataFrame
    inventory: dict = field(default_factory=dict)
    synthetic: bool = False


def find_raw_file(raw_dir, key):
    """Find the file for `key` anywhere under raw_dir (Kaggle downloads are nested).

    Accepts RData (preferred) or a CSV export with the same base name."""
    raw_dir = Path(raw_dir)
    expected = C.RAW_FILES[key]
    stem = Path(expected).stem.lower()
    if raw_dir.exists():
        found = [f for f in raw_dir.rglob("*")
                 if f.is_file() and f.stem.lower() == stem
                 and f.suffix.lower() in (".rdata", ".rda", ".csv")]
        found.sort(key=lambda f: 0 if f.suffix.lower() in (".rdata", ".rda") else 1)
        if found:
            return found[0]
    raise DataNotFoundError(
        f"Could not find {expected} (or a .csv with the same name) under {raw_dir}. "
        "Download the four files from https://doi.org/10.7910/DVN/6C3JR1 (or a verified "
        "Kaggle mirror) and place them in that folder."
    )


def read_rdata(path):
    """Read an RData file and return the first (normally only) data frame."""
    import pyreadr

    result = pyreadr.read_r(str(path))
    if len(result) == 0:
        raise SchemaError(f"{path} does not contain any data frames")
    names = list(result.keys())
    if len(names) > 1:
        log.warning("%s holds several objects %s, using %s", path.name, names, names[0])
    return result[names[0]]


def check_schema(df, name="table"):
    """Make sure the expected columns exist. Rename by position if needed."""
    wanted = C.ID_COLS + C.FEATURES
    first = str(df.columns[0]) if len(df.columns) else ""
    if first in ("", "Unnamed: 0") and df.shape[1] == len(wanted) + 1:
        df = df.iloc[:, 1:]
    if all(c in df.columns for c in wanted):
        return df
    if df.shape[1] == len(wanted):
        log.warning("%s: column names differ from the documentation, renaming by "
                    "position. Found: %s", name, list(df.columns[:5]))
        df = df.copy()
        df.columns = wanted
        return df
    raise SchemaError(
        f"{name}: expected {len(wanted)} columns including {C.ID_COLS}, got "
        f"{df.shape[1]} columns: {list(df.columns)[:8]}"
    )


def select_runs(df, n_runs, seed):
    """Keep n_runs randomly chosen whole runs per fault number (all if None)."""
    if n_runs is None:
        return df
    rng = np.random.default_rng(seed)
    keys = make_run_id(df["faultNumber"].to_numpy(), df["simulationRun"].to_numpy())
    keep = []
    for fault in np.unique(df["faultNumber"].to_numpy()):
        fault_keys = np.unique(keys[df["faultNumber"].to_numpy() == fault])
        if n_runs >= len(fault_keys):
            keep.append(fault_keys)
        else:
            keep.append(rng.choice(fault_keys, size=n_runs, replace=False))
    return df[np.isin(keys, np.concatenate(keep))]


def cast_dtypes(df):
    out = df[C.ID_COLS + C.FEATURES].copy()
    for col in C.ID_COLS:
        out[col] = out[col].astype(np.int32)
    out[C.FEATURES] = out[C.FEATURES].astype(np.float32)
    return out.reset_index(drop=True)


def inventory_of(df, name, missing_values=None):
    runs = df.groupby("faultNumber")["simulationRun"].nunique()
    per_run = df.groupby(["faultNumber", "simulationRun"]).size()
    return {
        "file": name,
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "fault_numbers": sorted(int(x) for x in df["faultNumber"].unique()),
        "runs_per_fault_min": int(runs.min()),
        "runs_per_fault_max": int(runs.max()),
        "samples_per_run_min": int(per_run.min()),
        "samples_per_run_max": int(per_run.max()),
        "missing_values": int(df[C.FEATURES].isna().sum().sum())
        if missing_values is None else int(missing_values),
        "approx_memory_gb_float64": round(df.shape[0] * df.shape[1] * 8 / 1e9, 2),
    }


def _read_csv_subset(path, n_runs, seed, chunksize=500_000):
    """Two-pass CSV reader: pass 1 reads only the id columns to choose whole runs,
    pass 2 streams the file in chunks and keeps the chosen runs. This keeps peak
    memory small, which RData files cannot do."""
    ids = pd.read_csv(path, usecols=lambda c: c in C.ID_COLS)[C.ID_COLS]
    inv = inventory_of(ids.assign(**{f: 0.0 for f in C.FEATURES}), path.name, missing_values=0)
    kept = select_runs(ids, n_runs, seed)
    kept_keys = np.unique(make_run_id(kept["faultNumber"], kept["simulationRun"]))
    del ids, kept
    parts, missing = [], 0
    for chunk in pd.read_csv(path, chunksize=chunksize):
        chunk = check_schema(chunk, path.name)[C.ID_COLS + C.FEATURES]
        missing += int(chunk[C.FEATURES].isna().sum().sum())
        keys = make_run_id(chunk["faultNumber"], chunk["simulationRun"])
        parts.append(cast_dtypes(chunk[np.isin(keys, kept_keys)]))
    inv["missing_values"] = missing
    return pd.concat(parts, ignore_index=True), inv


def _load_one(raw_dir, key, split, n_runs, seed):
    path = find_raw_file(raw_dir, key)
    log.info("reading %s", path)
    if path.suffix.lower() == ".csv":
        return _read_csv_subset(path, n_runs, seed)
    raw = check_schema(read_rdata(path), path.name)
    inv = inventory_of(raw, path.name)
    sub = cast_dtypes(select_runs(raw, n_runs, seed))
    del raw
    gc.collect()
    return sub, inv


# What the Dataverse documentation says the full files look like. Used to check that
# a downloaded copy (especially a Kaggle mirror) really is the same dataset.
EXPECTED_FULL = {
    "ff_train": {"rows": 500 * 500, "faults": [0], "samples": 500},
    "ff_test": {"rows": 500 * 960, "faults": [0], "samples": 960},
    "faulty_train": {"rows": 20 * 500 * 500, "faults": list(range(1, 21)), "samples": 500},
    "faulty_test": {"rows": 20 * 500 * 960, "faults": list(range(1, 21)), "samples": 960},
}


def verify_inventory(inventory):
    """Return a list of human-readable differences from the documented dataset."""
    problems = []
    for key, exp in EXPECTED_FULL.items():
        inv = inventory.get(key)
        if not inv:
            continue
        if inv["rows"] != exp["rows"]:
            problems.append(f"{inv['file']}: {inv['rows']:,} rows, documentation implies {exp['rows']:,}")
        if inv["fault_numbers"] != exp["faults"]:
            problems.append(f"{inv['file']}: fault numbers {inv['fault_numbers']}, expected {exp['faults']}")
        if inv["samples_per_run_max"] != exp["samples"]:
            problems.append(f"{inv['file']}: up to {inv['samples_per_run_max']} samples per run, expected {exp['samples']}")
        if inv["missing_values"]:
            problems.append(f"{inv['file']}: {inv['missing_values']} missing values")
    return problems


def build_dataset(raw_dir=C.RAW_DIR, n_train_runs=40, n_test_runs=10,
                  normal_multiplier=2, seed=C.RANDOM_STATE, cache_dir=C.PROC_DIR,
                  use_cache=True):
    """Load the four files, keep a subset of whole runs and add labels.

    n_train_runs / n_test_runs: runs kept per fault number (None keeps all).
    Fault-free files keep normal_multiplier times that many runs because the
    normal class would otherwise be tiny.
    """
    cache = None
    if cache_dir is not None:
        cache = Path(cache_dir) / (
            f"tep_subset_tr{n_train_runs}_te{n_test_runs}_m{normal_multiplier}_s{seed}.pkl")
        if use_cache and cache.exists():
            log.info("using cached subset %s", cache.name)
            return pd.read_pickle(cache)

    def n_for(base, normal):
        return None if base is None else base * (normal_multiplier if normal else 1)

    parts, inventory = {}, {}
    for key, split, normal, base in [
        ("ff_train", "train", True, n_train_runs),
        ("faulty_train", "train", False, n_train_runs),
        ("ff_test", "test", True, n_test_runs),
        ("faulty_test", "test", False, n_test_runs),
    ]:
        parts[key], inventory[key] = _load_one(raw_dir, key, split, n_for(base, normal), seed)

    checks = verify_inventory(inventory)
    for msg in checks:
        log.warning("dataset check: %s", msg)
    inventory["_checks"] = {"differences_from_documentation": checks}
    train = pd.concat([parts["ff_train"], parts["faulty_train"]], ignore_index=True)
    test = pd.concat([parts["ff_test"], parts["faulty_test"]], ignore_index=True)
    train = add_labels(train, "train")
    test = add_labels(test, "test")
    ds = Dataset(train=train, test=test, inventory=inventory)
    if cache is not None:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        pd.to_pickle(ds, cache)
    return ds


def save_inventory(ds, path):
    Path(path).write_text(json.dumps(ds.inventory, indent=2))

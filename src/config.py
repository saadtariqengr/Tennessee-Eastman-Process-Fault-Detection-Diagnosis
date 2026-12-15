"""Project-wide constants for the TEP fault detection project.

Everything that depends on the dataset documentation (file names, onset
samples, sampling interval) lives here so it can be changed in one place if
the downloaded files turn out to differ from what we expected.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

RANDOM_STATE = 42

# Dataset: Rieth et al. (2017), Harvard Dataverse, doi:10.7910/DVN/6C3JR1
RAW_FILES = {
    "ff_train": "TEP_FaultFree_Training.RData",
    "ff_test": "TEP_FaultFree_Testing.RData",
    "faulty_train": "TEP_Faulty_Training.RData",
    "faulty_test": "TEP_Faulty_Testing.RData",
}

ID_COLS = ["faultNumber", "simulationRun", "sample"]
XMEAS = [f"xmeas_{i}" for i in range(1, 42)]
XMV = [f"xmv_{i}" for i in range(1, 12)]
FEATURES = XMEAS + XMV

# Columns we add ourselves. None of these may ever be used as model input.
LABEL_COL = "label"      # 0 = normal, 1..20 = fault type (after onset only)
BINARY_COL = "binary"    # 0 = normal, 1 = faulty
RUN_COL = "run_id"       # unique id for one simulation run (fault + run number)
NON_FEATURE_COLS = ID_COLS + [LABEL_COL, BINARY_COL, RUN_COL]

# Sampling interval is 3 minutes. The dataset description says the fault is
# introduced after 1 h (training runs, 500 samples) and after 8 h (testing runs,
# 960 samples). With 3 minute sampling that means the last normal sample is 20
# for training and 160 for testing, and samples 21 and 161 are the first
# faulty ones. main.py checks this against the data (see
# preprocessing.estimate_onset_sample) and warns if it does not match.
SAMPLE_MINUTES = 3
LAST_NORMAL_SAMPLE = {"train": 20, "test": 160}

N_FAULTS = 20
CLASS_LABELS = list(range(0, N_FAULTS + 1))

# Fault descriptions from Downs and Vogel (1993), Table 8 (IDV disturbances).
FAULT_DESCRIPTIONS = {
    0: "Normal operation",
    1: "A/C feed ratio, B composition constant (step)",
    2: "B composition, A/C ratio constant (step)",
    3: "D feed temperature (step)",
    4: "Reactor cooling water inlet temperature (step)",
    5: "Condenser cooling water inlet temperature (step)",
    6: "A feed loss (step)",
    7: "C header pressure loss, reduced availability (step)",
    8: "A, B, C feed composition (random variation)",
    9: "D feed temperature (random variation)",
    10: "C feed temperature (random variation)",
    11: "Reactor cooling water inlet temperature (random variation)",
    12: "Condenser cooling water inlet temperature (random variation)",
    13: "Reaction kinetics (slow drift)",
    14: "Reactor cooling water valve (sticking)",
    15: "Condenser cooling water valve (sticking)",
    16: "Unknown",
    17: "Unknown",
    18: "Unknown",
    19: "Unknown",
    20: "Unknown",
}

# Variable names from Downs and Vogel (1993), Tables 3 and 4 (measurements and
# manipulated variables). Check them against your copy of the paper before you
# quote them in the report.
VARIABLE_DESCRIPTIONS = {
    "xmeas_1": "A feed (stream 1)",
    "xmeas_2": "D feed (stream 2)",
    "xmeas_3": "E feed (stream 3)",
    "xmeas_4": "A and C feed (stream 4)",
    "xmeas_5": "Recycle flow (stream 8)",
    "xmeas_6": "Reactor feed rate (stream 6)",
    "xmeas_7": "Reactor pressure",
    "xmeas_8": "Reactor level",
    "xmeas_9": "Reactor temperature",
    "xmeas_10": "Purge rate (stream 9)",
    "xmeas_11": "Product separator temperature",
    "xmeas_12": "Product separator level",
    "xmeas_13": "Product separator pressure",
    "xmeas_14": "Product separator underflow (stream 10)",
    "xmeas_15": "Stripper level",
    "xmeas_16": "Stripper pressure",
    "xmeas_17": "Stripper underflow (stream 11)",
    "xmeas_18": "Stripper temperature",
    "xmeas_19": "Stripper steam flow",
    "xmeas_20": "Compressor work",
    "xmeas_21": "Reactor cooling water outlet temperature",
    "xmeas_22": "Separator cooling water outlet temperature",
    **{f"xmeas_{i}": f"Reactor feed analysis, component {c}"
       for i, c in zip(range(23, 29), "ABCDEF")},
    **{f"xmeas_{i}": f"Purge gas analysis, component {c}"
       for i, c in zip(range(29, 37), "ABCDEFGH")},
    **{f"xmeas_{i}": f"Product analysis, component {c}"
       for i, c in zip(range(37, 42), "DEFGH")},
    "xmv_1": "D feed flow valve",
    "xmv_2": "E feed flow valve",
    "xmv_3": "A feed flow valve",
    "xmv_4": "A and C feed flow valve",
    "xmv_5": "Compressor recycle valve",
    "xmv_6": "Purge valve",
    "xmv_7": "Separator pot liquid flow valve",
    "xmv_8": "Stripper liquid product flow valve",
    "xmv_9": "Stripper steam valve",
    "xmv_10": "Reactor cooling water flow",
    "xmv_11": "Condenser cooling water flow",
}


def describe(var):
    """Readable name for a feature, falls back to the raw name."""
    return VARIABLE_DESCRIPTIONS.get(var, var)

"""Generate notebooks/TEP_Fault_Detection_Colab.ipynb from the files in src/ and report/.

The notebook is self-contained: it writes the project code into the Colab session with
%%writefile cells, gets the data, then runs every stage with explanations. Re-run this
script after changing any source file so the notebook stays in sync.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_FILES = ["__init__.py", "config.py", "data_loader.py", "download.py", "preprocessing.py",
             "eda.py", "feature_engineering.py", "evaluation.py", "binary_detection.py",
             "fault_diagnosis.py", "anomaly_detection.py", "explainability.py",
             "visualization.py", "synthetic.py", "pipeline.py"]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text, hidden=False):
    meta = {"cellView": "form"} if hidden else {}
    return {"cell_type": "code", "execution_count": None, "metadata": meta, "outputs": [],
            "source": text.strip("\n").splitlines(True)}


cells = []
cells.append(md("""
# Machine learning fault detection and diagnosis on the Tennessee Eastman Process

CHE-226 semester project, Fall 2026. This notebook runs the whole project in Google Colab:
data download, labelling, exploratory analysis, three modelling tasks, detection delay,
feature importance and the Word report.

**How to use it**
1. Runtime > Change runtime type > CPU is enough. Free Colab RAM (about 12 GB) is enough for the default settings.
2. Fill in the settings cell (section 1), then use Runtime > Run all. The first full run on real data takes a while, mostly reading the big RData files.
3. TEP is a simulation benchmark. Good scores here do not show that a model is ready for a real plant.

Leave `DEMO = True` only to test the notebook quickly. In demo mode the data are synthetic and the results are NOT Tennessee Eastman results.
"""))

cells.append(md("## 1. Settings"))
cells.append(code('''
DEMO = False                 # True = small synthetic data, only checks that the notebook runs
DATA_SOURCE = "dataverse"    # "dataverse", "kaggle", "drive" or "existing" (files already in data/raw)
KAGGLE_SLUG = ""             # only for "kaggle": owner/dataset-name of a Kaggle mirror you have checked
DRIVE_FOLDER = "/content/drive/MyDrive/TEP"   # only for "drive": folder holding the four files

N_TRAIN_RUNS = 40            # runs kept per fault from the training files (None keeps all, needs lots of RAM)
N_TEST_RUNS = 10             # runs kept per fault from the testing files
ROLLING_WINDOW = 0           # 0 = off, 5 = add causal rolling means over 5 samples
INCLUDE_SVM = False          # linear SVM is slower
N_TREES = 100
SEED = 42
AUTHORS = "Group members: add names and roll numbers here"
'''))

cells.append(md("## 2. Set up the project code\nThe next cells write the project's Python modules into this Colab session. They are the same files as in the GitHub repository, so you do not need to read them to run the notebook."))
cells.append(code('''
import os, sys, subprocess
WORK = "/content" if os.path.isdir("/content") else os.getcwd()
PROJECT = os.path.join(WORK, "ChemicalFaultDetection")
for d in ["src", "report", "data/raw", "data/processed", "models", "results", "docs"]:
    os.makedirs(os.path.join(PROJECT, d), exist_ok=True)
os.chdir(PROJECT)
if PROJECT not in sys.path:
    sys.path.insert(0, PROJECT)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pyreadr", "python-docx", "kagglehub"], check=False)
try:
    import psutil
    print("RAM (GB):", round(psutil.virtual_memory().total / 1e9, 1))
except ImportError:
    pass
print("project folder:", PROJECT)
'''))
for name in SRC_FILES:
    body = (ROOT / "src" / name).read_text()
    cells.append(code(f"%%writefile src/{name}\n{body}" if body.strip() else "%%writefile src/__init__.py\n# package marker\n"))
cells.append(code("%%writefile report/build_report.py\n" + (ROOT / "report" / "build_report.py").read_text()))

cells.append(md("""
## 3. Get the data

The data are the four RData files of Rieth et al. (2017), Harvard Dataverse, doi:10.7910/DVN/6C3JR1.
Choose the source in the settings cell. Whatever you use, the loader checks the files against the documented sizes
(500 runs per fault, 500 samples per training run, 960 per testing run, 55 columns) and warns if they differ, so a
mirror that is not the same dataset gets caught.

- `dataverse`: tries to download from the original source. Harvard sometimes answers 403 to Colab. If that happens, download the four files in your own browser (choose the original RData format if offered), put them in a Drive folder and use `drive`.
- `kaggle`: needs a Kaggle account and API token (`kagglehub.login()`), and the slug of a mirror you have checked.
- `drive`: copies the files from a Google Drive folder.
- `existing`: you already uploaded them to `data/raw/` using the Colab file browser.
"""))
cells.append(code('''
from pathlib import Path
import shutil
from src import config as C

if DEMO:
    print("DEMO mode: no download, synthetic data will be used.")
elif DATA_SOURCE == "dataverse":
    from src.download import download_dataverse
    try:
        download_dataverse(C.RAW_DIR)
    except Exception as err:
        raise SystemExit(f"Dataverse download failed: {err}")
elif DATA_SOURCE == "kaggle":
    import kagglehub
    from src.download import download_kaggle
    assert KAGGLE_SLUG, "set KAGGLE_SLUG in the settings cell"
    try:
        download_kaggle(KAGGLE_SLUG, C.RAW_DIR)
    except Exception as err:      # usually missing credentials
        print("Kaggle download failed:", err)
        kagglehub.login()
        download_kaggle(KAGGLE_SLUG, C.RAW_DIR)
elif DATA_SOURCE == "drive":
    from google.colab import drive
    drive.mount("/content/drive")
    for f in Path(DRIVE_FOLDER).rglob("*"):
        if f.is_file() and f.suffix.lower() in (".rdata", ".rda", ".csv"):
            shutil.copy2(f, C.RAW_DIR / f.name)
print(sorted(p.name for p in C.RAW_DIR.rglob("*") if p.is_file()))
'''))

cells.append(md("""
## 4. Load a subset of whole runs and label it

RData files cannot be read in chunks, so each file is read once, a random subset of **whole simulation runs** is kept
(never random rows, so time order is intact), values are stored as float32, and the subset is cached in `data/processed/`.

Labelling: the fault starts after 1 hour in training runs and after 8 hours in testing runs. With 3 minute sampling, samples up to 20 (train) and 160 (test) are normal and get label 0. Only later samples of a faulty run get the fault number.
"""))
cells.append(code('''
import json
import pandas as pd
from IPython.display import display, Image
from src.data_loader import build_dataset
from src.synthetic import make_synthetic_dataset
from src.preprocessing import check_onset

if DEMO:
    ds = make_synthetic_dataset(seed=SEED)
else:
    ds = build_dataset(C.RAW_DIR, N_TRAIN_RUNS, N_TEST_RUNS, 2, SEED)

print("train subset:", ds.train.shape, "  test subset:", ds.test.shape)
checks = ds.inventory.get("_checks", {}).get("differences_from_documentation", [])
print("differences from the documentation:", checks if checks else "none")
inv = {k: v for k, v in ds.inventory.items() if isinstance(v, dict) and not k.startswith("_")}
display(pd.DataFrame.from_dict(inv, orient="index") if inv else ds.inventory)
print("onset check:", json.dumps(check_onset(ds, C.FEATURES), indent=1))
'''))
cells.append(md("If the onset check says `consistent: false` or the dataset check lists differences, stop and look at the dataset README before trusting any result. A wrong onset changes every label."))

cells.append(md("## 5. Pipeline settings and display helpers"))
cells.append(code('''
from src.pipeline import Settings, run_pipeline

cfg = Settings(results_dir=str(Path("results_demo" if DEMO else "results").resolve()),
               n_train_runs=N_TRAIN_RUNS, n_test_runs=N_TEST_RUNS, rolling_window=ROLLING_WINDOW,
               include_svm=INCLUDE_SVM, n_trees=N_TREES, seed=SEED, n_jobs=-1)
RES = Path(cfg.results_dir); FIG = RES / "figures"

def show_table(name, cols=None):
    df = pd.read_csv(RES / name)
    display(df[cols] if cols else df)

def show_fig(*names, width=760):
    for n in names:
        display(Image(filename=str(FIG / n), width=width))
'''))

cells.append(md("## 6. Exploratory data analysis\nDimensions, missing values, duplicates, class distribution, variable ranges, sensor trends (normal versus fault, dashed line is the onset) and the correlation of the variables under normal operation."))
cells.append(code('''
cfg.stages = ("eda",)
run_pipeline(ds, cfg)
s = json.loads((RES / "eda_summary.json").read_text())
print({k: s["train"][k] for k in ["rows", "n_runs", "missing_values", "duplicate_feature_rows", "normal_share"]})
show_fig("class_distribution.png", "sensor_trends.png", "correlation_heatmap.png")
show_table("fault_signatures.csv")
'''))
cells.append(md("The signature table above needs no model. It lists, for each fault, the variables whose mean moves the most after the onset. Use it later to cross-check the model importances."))

cells.append(md("""
## 7. Task A: binary detection (normal versus faulty)
Majority baseline, Logistic Regression, Random Forest (and SVM if switched on). Class weights deal with the imbalance, and every model is also shown with its alarm threshold moved to about 1% false positive rate on validation runs. Accuracy alone is misleading here because most test samples are faulty.
"""))
cells.append(code('''
cfg.stages = ("binary",)
run_pipeline(ds, cfg)
show_table("metrics_binary.csv", ["model", "accuracy", "precision", "recall", "f1", "false_positive_rate"])
show_fig("binary_model_comparison.png", "binary_confusion_random_forest.png", width=560)
'''))

cells.append(md("## 8. Task B: fault diagnosis (classes 0 to 20) and which variables matter\nNo class is removed. Look at per-class F1, the confusion matrix, and the importance plots. Importance shows what the model relies on, not physical cause."))
cells.append(code('''
cfg.stages = ("diagnosis", "explain")
summary = run_pipeline(ds, cfg)
show_table("metrics_multiclass.csv")
show_table("per_class_random_forest.csv")
show_fig("per_fault_f1.png", "multiclass_confusion_random_forest.png", "permutation_importance.png", "rf_importance.png")
print("largest confusions (Random Forest):")
display(pd.DataFrame(summary.get("top_confusions_rf", [])))
'''))

cells.append(md("""
## 9. Task C: unsupervised anomaly detection and detection delay
PCA monitoring (Hotelling T2 and SPE) and Isolation Forest are fitted on fault-free training runs only. Thresholds are a percentile of the scores on held-out fault-free runs. The table also shows the alarm rate on the fault-free test runs, which should be close to the percentile we aimed for.

Detection delay: an alarm is confirmed after 3 alarm samples in a row. The delay is the confirmation sample minus the first faulty sample, times 3 minutes. This is an offline calculation, not a real-time system.
"""))
cells.append(code('''
cfg.stages = ("anomaly",)
run_pipeline(ds, cfg)
show_table("metrics_anomaly.csv", ["model", "accuracy", "precision", "recall", "f1", "false_positive_rate",
                                   "fault_free_test_sample_alarm_rate", "fault_free_test_run_alarm_rate"])
show_fig("anomaly_t2.png", "anomaly_spe.png", "anomaly_iforest.png", "detection_delay_anomaly.png")
show_table("anomaly_per_fault_recall.csv")
'''))

cells.append(md("""
## 10. Your observations (write these in your own words before the report)
Look at your own tables and figures, then answer:
- Which faults are easy and which are hard? Do faults 3, 9 and 15 come out hard, as the literature reports?
- Which faults get confused with each other, and do their signatures (section 6 table) look alike?
- What is the false alarm rate of each method, and what would that mean for an operator?
- How long does each detector take to confirm each fault, and which faults are never detected?
"""))

cells.append(md("## 11. Build the Word report and download everything\nThe report text is generated from the saved results, so numbers always match the last run."))
cells.append(code('''
import subprocess, sys
out = "docs/Technical_Report_DEMO_SYNTHETIC.docx" if DEMO else "docs/Technical_Report.docx"
subprocess.run([sys.executable, "report/build_report.py", "--results-dir", str(RES), "--out", out,
                "--authors", AUTHORS], check=True)
shutil.make_archive("tep_results", "zip", RES)
print("report:", out, "   results archive: tep_results.zip")
try:
    from google.colab import files
    files.download(out)
    files.download("tep_results.zip")
except ImportError:
    print("(not running in Colab, files stay in the project folder)")
'''))

cells.append(md("""
## Notes
- The default run keeps a random subset of whole runs (40 per fault for training, 10 for testing). The subset sizes are printed above and written in the report, nothing is truncated silently.
- Citations: Downs and Vogel (1993); Rieth et al. (2017), doi:10.7910/DVN/6C3JR1; Chiang, Russell and Braatz (2001). The full list is in the report.
- To keep this notebook in sync with the repository, regenerate it with `python tools/make_colab_notebook.py`.
"""))

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}, "colab": {"provenance": []}},
      "nbformat": 4, "nbformat_minor": 5}
out = ROOT / "notebooks" / "TEP_Fault_Detection_Colab.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("written", out, f"({out.stat().st_size // 1024} KB, {len(cells)} cells)")

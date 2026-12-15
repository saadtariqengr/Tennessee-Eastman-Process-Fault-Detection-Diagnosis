# Machine Learning-Based Fault Detection and Diagnosis on the Tennessee Eastman Process

CHE-226 semester project, Fall 2026. Ontology unit: KA-01 / KU-01.08 (data science and machine learning).

This project reads the Tennessee Eastman Process (TEP) simulation data and does three things:

1. **Task A, binary detection:** is the plant normal or faulty?
2. **Task B, diagnosis:** which of the 20 documented fault types is it (or normal)?
3. **Task C, unsupervised detection:** can we spot abnormal operation after seeing only fault-free data (PCA with T2 and SPE, and Isolation Forest)?

It also measures detection delay in minutes, false alarm rates, feature importance, and builds the figures and the Word report from the saved results.

**Important.** TEP is a simulated benchmark, not live plant data. Good scores here do not show that a model is ready for a real plant.

## What is in this repository, and what is not

The code, tests, proposal builder and report builder are complete and tested. The dataset is **not** included (it is several GB and must not be committed to Git). The pipeline was run end to end on a small synthetic stand-in to check that it works, but the real results come from running it on the real files. Nothing in `results_demo/` or in any `*_DEMO_SYNTHETIC.docx` file is a TEP result.

## Getting the data

1. Open https://doi.org/10.7910/DVN/6C3JR1 (Rieth et al., 2017, Harvard Dataverse).
2. Download these four files and put them in `data/raw/`:
   - `TEP_FaultFree_Training.RData`
   - `TEP_FaultFree_Testing.RData`
   - `TEP_Faulty_Training.RData`
   - `TEP_Faulty_Testing.RData`
3. If the file names or column names on the site differ from this list, update `RAW_FILES` in `src/config.py`.

Other ways to get the files (all of them are checked against the documented sizes when loaded, and the loader prints a warning if anything differs):

- **From Python on Colab:** `from src.download import download_dataverse; download_dataverse()` fetches the four files from Dataverse.
- **From a Kaggle mirror:** `from src.download import download_kaggle; download_kaggle("owner/dataset-name")` (needs a Kaggle API token). Use only a dataset you have checked is the Rieth et al. data. CSV versions of the files also work: the loader reads them in chunks, which uses much less RAM than RData.
- **By hand:** upload or copy the files into `data/raw/`. Sub-folders are fine, the loader searches them.

Expected layout (the pipeline reads and prints the real values into `results/data_inventory.json`, so compare them): 55 columns (`faultNumber`, `simulationRun`, `sample`, `xmeas_1` to `xmeas_41`, `xmv_1` to `xmv_11`), 500 runs per fault, 500 samples per training run, 960 per test run.

## One-click run on Windows

```powershell
powershell -ExecutionPolicy Bypass -File .\run_all.ps1                 # everything, real data
powershell -ExecutionPolicy Bypass -File .\run_all.ps1 -Demo           # quick check on synthetic data
powershell -ExecutionPolicy Bypass -File .\run_all.ps1 -NTrainRuns 20 -NTestRuns 5 -Authors "Name 1, Name 2"
```

The script creates `.venv`, installs the requirements, runs the tests, downloads the data from Dataverse if `data\raw` is empty (use `-KaggleSlug owner/name` for a Kaggle mirror, or `-SkipDownload` if you copied the files yourself), runs `main.py`, then builds the report and the proposal. It stops at the first error.

## Setup and run (manual)

```bash
python -m venv .venv
source .venv/bin/activate          # on Windows: .venv\Scripts\activate
pip install -r requirements.txt

pytest -q                          # 29 tests, about 10 seconds
python main.py --demo              # synthetic data, only checks that the code runs
python main.py                     # real data (default: 40 runs per fault for training, 10 for testing)
python report/build_report.py --authors "Name 1, Name 2, Name 3"
python docs/make_proposal.py --members "Name 1, Name 2" --section "A"
```

Useful options for `main.py`:

| Option | Meaning |
|---|---|
| `--n-train-runs 20 --n-test-runs 5` | lighter run for a small laptop |
| `--n-train-runs 0 --n-test-runs 0` | keep all runs (needs a lot of RAM, see below) |
| `--rolling 5` | add causal rolling-mean features (window 5) |
| `--svm` | also train a linear SVM (trained on at most 100,000 rows) |
| `--stages eda,binary` | run only some stages |
| `--save-models` | save the multiclass Random Forest in `models/` |

### Memory and time

pyreadr cannot read RData in chunks, so each file is read fully once. As float64 the faulty testing file is about 4 GB and the faulty training file about 2 GB, so reading needs roughly 5 to 6 GB of free RAM at its peak. The loader keeps a random subset of whole runs, casts to float32 and frees the original before reading the next file, then caches the subset in `data/processed/` so later runs are quick. On Google Colab (about 12 GB RAM) the defaults work. On a laptop with 8 GB close other programs first, or convert the files once on Colab and copy the cached `.pkl` from `data/processed/` to your laptop. The default subset (40 and 10 runs per fault) is meant to stay manageable on a CPU. As a rough guide, a demo on about 170,000 synthetic rows took about one minute on a single core, so expect roughly 10 to 30 minutes for the default real subset on one core (an estimate, not a measurement on the real data). Use fewer runs or `--trees 50` if it is too slow. Nothing is silently truncated: the subset size is printed, saved in `results/summary.json` and written in the report.

### Google Colab (single notebook)

Upload `notebooks/TEP_Fault_Detection_Colab.ipynb` to Colab (File > Upload notebook) and use Runtime > Run all after filling the settings cell. The notebook is self-contained: it writes the project code into the session, downloads the data, runs every stage with explanations, builds the Word report and downloads it. Set `DEMO = True` first to test it on synthetic data. If you change any file in `src/` or `report/`, regenerate the notebook with `python tools/make_colab_notebook.py`.

## How the labels and splits are made (the part that decides whether the results are honest)

- The official training and testing files are kept separate. Rows are never shuffled between them.
- In every faulty run the fault starts after 1 hour (training runs) or 8 hours (testing runs). With 3 minute sampling the last normal sample is 20 for training and 160 for testing (`LAST_NORMAL_SAMPLE` in `src/config.py`). Samples up to that point are labelled 0, later samples get the fault number. `main.py` also estimates the onset from the data and warns if it does not match.
- A validation set comes from the training file by holding out **whole runs** of every fault (`split_by_run`). Run numbers restart at 1 in the fault-free and faulty files, so a run is identified by fault number and run number together.
- `faultNumber`, `simulationRun`, `sample` and our label columns are never model inputs (a test checks this).
- Scalers and PCA are fitted on training rows only. Task C uses fault-free training runs only, and its alarm thresholds come from held-out fault-free runs.
- Class imbalance is handled with class weights and threshold tuning. No class is deleted.

## Detection delay

First faulty sample is the last normal sample plus one. An alarm is confirmed when 3 alarm samples occur in a row. The detection sample is the one where the third alarm happens. Delay is that sample minus the first faulty sample, times 3 minutes. A confirmed alarm before the onset counts as a false alarm for that run. This is an offline calculation on stored runs, not a real-time system.

## Folder structure

```
ChemicalFaultDetection/
  main.py                  entry point
  requirements.txt
  src/
    config.py              file names, onset, fault and variable descriptions
    data_loader.py         read RData, keep whole runs, cache
    preprocessing.py       labels, run splits, scaling, onset check
    eda.py                 summaries and EDA figures
    feature_engineering.py causal rolling means (optional)
    binary_detection.py    Task A
    fault_diagnosis.py     Task B
    anomaly_detection.py   Task C (PCA T2/SPE, Isolation Forest)
    evaluation.py          metrics, confusion matrices, detection delay
    explainability.py      importance and fault signatures
    visualization.py       all plots
    pipeline.py            ties the stages together
    synthetic.py           small fake data, for tests and --demo only
  tests/                   pytest tests
  notebooks/exploratory_analysis.ipynb
  notebooks/TEP_Fault_Detection_Colab.ipynb   whole project in one Colab notebook
  tools/make_colab_notebook.py   regenerates that notebook from src/
  report/build_report.py   builds the Word report from results/
  docs/                    proposal builder, video script, viva preparation
  data/raw, data/processed, models, results   (data and models are not committed)
```

## Outputs (written to `results/`)

`metrics_binary.csv`, `metrics_multiclass.csv`, `metrics_anomaly.csv`, `per_class_*.csv`, `confusion_multiclass_*.csv`, `detection_delay_*.csv`, `anomaly_per_fault_recall.csv`, `permutation_importance.csv`, `rf_importance.csv`, `fault_signatures.csv`, `eda_summary.json`, `data_inventory.json`, `summary.json`, and all figures in `results/figures/`.

## Notes on interpretation

- Importance scores show what a model relies on. They do not prove physical causation.
- Variable and fault descriptions in `src/config.py` come from Downs and Vogel (1993). Check them against your copy of the paper before quoting them. Faults 16 to 20 have no documented mechanism, so none is claimed.
- Unsupervised detection says "different from normal", it does not name the fault.

## References

- Downs, J. J. and Vogel, E. F. (1993). A plant-wide industrial process control problem. Computers & Chemical Engineering, 17(3), 245-255.
- Rieth, C. A., Amsel, B. D., Tran, R. and Cook, M. B. (2017). Additional Tennessee Eastman Process Simulation Data for Anomaly Detection Evaluation. Harvard Dataverse. https://doi.org/10.7910/DVN/6C3JR1
- Chiang, L. H., Russell, E. L. and Braatz, R. D. (2001). Fault Detection and Diagnosis in Industrial Systems. Springer.
- Breiman, L. (2001). Random forests. Machine Learning, 45(1), 5-32.
- Liu, F. T., Ting, K. M. and Zhou, Z.-H. (2008). Isolation forest. IEEE ICDM 2008, 413-422.
- Pedregosa, F. et al. (2011). Scikit-learn: machine learning in Python. JMLR, 12, 2825-2830.

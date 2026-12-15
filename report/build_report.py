"""Build the technical report (Word) from the saved results.

Usage:  python report/build_report.py --authors "Name 1, Name 2, Name 3"

Every number in the results and discussion sections is read from the files in
results/ so the report always matches the last pipeline run. Sentences that
compare our results with the literature are chosen by checking the numbers, not
written in advance.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C  # noqa: E402

BODY_FONT, HEAD_FONT = "Times New Roman", "Calibri"


# ----------------------------------------------------------------- doc helpers
def _set_font(style, name, size, bold=None, italic=None, color=None):
    style.font.name = name
    style.font.size = Pt(size)
    if bold is not None:
        style.font.bold = bold
    if italic is not None:
        style.font.italic = italic
    if color is not None:
        style.font.color.rgb = color
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rfonts.set(qn(attr), name)


def new_document():
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Inches(8.27), Inches(11.69)
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, side, Inches(1))
    st = doc.styles
    _set_font(st["Normal"], BODY_FONT, 12)
    st["Normal"].paragraph_format.line_spacing = 1.0
    st["Normal"].paragraph_format.space_after = Pt(6)
    black = RGBColor(0, 0, 0)
    _set_font(st["Title"], HEAD_FONT, 20, bold=True, color=black)
    _set_font(st["Heading 1"], HEAD_FONT, 15, bold=True, color=black)
    _set_font(st["Heading 2"], HEAD_FONT, 12.5, bold=True, color=black)
    for h in ("Heading 1", "Heading 2"):
        st[h].paragraph_format.space_before = Pt(12)
        st[h].paragraph_format.space_after = Pt(4)
        st[h].paragraph_format.keep_with_next = True
    _set_font(st["Caption"], BODY_FONT, 10, bold=False, italic=True, color=black)
    # page number in footer
    p = sec.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    for tag, text in (("begin", None), (None, "PAGE"), ("end", None)):
        if tag:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), tag)
        else:
            el = OxmlElement("w:instrText")
            el.set(qn("xml:space"), "preserve")
            el.text = text
        run._r.append(el)
    return doc


def para(doc, text, bold_lead=None, align=None):
    p = doc.add_paragraph()
    if bold_lead:
        p.add_run(bold_lead).bold = True
    p.add_run(text)
    if align:
        p.alignment = align
    return p


def bullets(doc, items):
    for it in items:
        doc.add_paragraph(it, style="List Bullet")


def add_table(doc, df, caption, number_format="{:.3f}", font_size=9, col_widths=None):
    cap = doc.add_paragraph(caption, style="Caption")
    cap.paragraph_format.keep_with_next = True
    table = doc.add_table(rows=1, cols=len(df.columns))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, col in enumerate(df.columns):
        cell = table.rows[0].cells[i]
        cell.text = ""
        run = cell.paragraphs[0].add_run(str(col).replace("_", " "))
        run.bold, run.font.size = True, Pt(font_size)
    for _, row in df.iterrows():
        cells = table.add_row().cells
        for i, val in enumerate(row):
            if isinstance(val, float):
                txt = "" if pd.isna(val) else number_format.format(val)
            else:
                txt = str(val)
            cells[i].text = ""
            r = cells[i].paragraphs[0].add_run(txt)
            r.font.size = Pt(font_size)
    for row in table.rows:
        for c in row.cells:
            c.paragraphs[0].paragraph_format.space_after = Pt(0)
    if col_widths:
        for row in table.rows:
            for i, w in enumerate(col_widths):
                row.cells[i].width = Inches(w)
    doc.add_paragraph()
    return table


def add_figure(doc, path, caption, width=6.0):
    path = Path(path)
    if not path.exists():
        para(doc, f"(Figure not found: {path.name})")
        return
    doc.add_picture(str(path), width=Inches(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.paragraphs[-1].paragraph_format.keep_with_next = True
    cap = doc.add_paragraph(caption, style="Caption")
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER


# ------------------------------------------------------------------ data access
class Results:
    def __init__(self, res_dir):
        self.dir = Path(res_dir)
        self.fig = self.dir / "figures"
        self.summary = json.loads((self.dir / "summary.json").read_text())
        self.eda = self.summary.get("eda", {})

    def csv(self, name):
        p = self.dir / name
        return pd.read_csv(p) if p.exists() else None


def f3(x):
    return f"{x:.3f}"


def pct(x):
    return f"{100 * x:.1f}%"


# --------------------------------------------------------------- auto sentences
def sentences_binary(R):
    t = R.csv("metrics_binary.csv")
    if t is None:
        return []
    sup = t[~t["model"].str.contains("Baseline")]
    default = sup[~sup["model"].str.contains("thr")]
    best = default.sort_values("f1", ascending=False).iloc[0]
    base = t[t["model"].str.contains("Baseline")].iloc[0]
    out = [f"The majority-class baseline reaches an accuracy of {f3(base['accuracy'])} but "
           f"it simply labels everything as faulty, so its false positive rate is "
           f"{f3(base['false_positive_rate'])}. This is why accuracy alone cannot be used here, the test "
           f"set is mostly faulty samples."]
    out.append(f"Among the supervised models the best F1 was {f3(best['f1'])} for {best['model']} "
               f"(recall {f3(best['recall'])}, precision {f3(best['precision'])}, false positive rate "
               f"{f3(best['false_positive_rate'])}).")
    thr = sup[sup["model"].str.contains("thr")]
    if not thr.empty:
        r = thr.sort_values("f1", ascending=False).iloc[0]
        out.append(f"When the alarm threshold was moved so the validation false positive rate was about "
                   f"1%, {r['model']} gave a test false positive rate of {f3(r['false_positive_rate'])} "
                   f"and a recall of {f3(r['recall'])}. The test rate is not exactly 1% because the "
                   f"threshold was chosen on different simulation runs.")
    return out


def hardest_faults(R, model="Random Forest", k=5):
    pc = R.csv(f"per_class_{model.replace(' ', '_').lower()}.csv")
    if pc is None:
        return None, None
    faults = pc[pc["class"] > 0].sort_values("f1")
    return faults.head(k), faults.tail(k).iloc[::-1]


def sentences_multiclass(R):
    t = R.csv("metrics_multiclass.csv")
    if t is None:
        return []
    sup = t[~t["model"].str.contains("Baseline")]
    best = sup.sort_values("macro_f1", ascending=False).iloc[0]
    out = [f"{best['model']} gave the best macro-F1 ({f3(best['macro_f1'])}), with weighted-F1 "
           f"{f3(best['weighted_f1'])} and accuracy {f3(best['accuracy'])}."]
    worst, bestf = hardest_faults(R, best["model"] if best["model"] != "Logistic Regression" else "Random Forest")
    if worst is not None:
        w = ", ".join(f"fault {int(r['class'])} (F1 {f3(r['f1'])})" for _, r in worst.iterrows())
        b = ", ".join(f"fault {int(r['class'])} ({f3(r['f1'])})" for _, r in bestf.iterrows())
        out.append(f"For the Random Forest the five lowest per-fault F1 scores were {w}. "
                   f"The five highest were {b}.")
    conf = R.summary.get("top_confusions_rf", [])[:3]
    if conf:
        txt = "; ".join(f"true {c['true']} predicted as {c['predicted']} "
                        f"({pct(c['share_of_true_class'])} of that class)" for c in conf)
        out.append(f"The largest confusions for the Random Forest were: {txt}.")
    return out


def literature_check(R):
    worst, _ = hardest_faults(R, "Random Forest", k=6)
    if worst is None:
        return ""
    low = set(int(x) for x in worst["class"])
    hits = sorted(low & {3, 9, 15})
    base = ("Faults 3, 9 and 15 are widely reported in the process monitoring literature as very "
            "hard to detect from the measured variables, because they cause almost no visible change in "
            "the measurements (Chiang, Russell and Braatz, 2001). ")
    if len(hits) == 3:
        return base + ("Our results agree with this: all three are among the six lowest F1 scores of the "
                       "Random Forest.")
    if hits:
        return base + (f"Our results partly agree: fault(s) {', '.join(map(str, hits))} appear among the six "
                       "lowest F1 scores of the Random Forest, but not all three do. A smaller training subset "
                       "or different model settings could explain the difference.")
    return base + ("Our results do NOT show this pattern, none of the three is among the six lowest F1 scores. "
                   "We have not found a confirmed reason for this. It should be checked against the "
                   "dataset documentation (for example the fault onset and labelling) before the numbers are trusted.")


def sentences_anomaly(R):
    t = R.csv("metrics_anomaly.csv")
    if t is None:
        return []
    out = []
    for _, r in t.iterrows():
        out.append(f"{r['model']}: recall {f3(r['recall'])}, precision {f3(r['precision'])}, false positive "
                   f"rate {f3(r['false_positive_rate'])}. On the fault-free test runs the share of samples in "
                   f"alarm was {pct(r['fault_free_test_sample_alarm_rate'])} and the share of runs with a "
                   f"confirmed alarm was {pct(r['fault_free_test_run_alarm_rate'])}.")
    out.append("The thresholds were set at the "
               f"{int(round(100 * t['threshold_quantile'].iloc[0]))}th percentile of scores on held-out "
               "fault-free training runs. For PCA two statistics are checked, so the combined nominal "
               "false alarm rate is a little higher than 1%.")
    rec = R.csv("anomaly_per_fault_recall.csv")
    if rec is not None:
        for model, g in rec.groupby("model"):
            low = g.sort_values("recall").head(4)
            out.append(f"Lowest per-fault recall for {model}: " +
                       ", ".join(f"fault {int(r['label'])} ({f3(r['recall'])})" for _, r in low.iterrows()) + ".")
    return out


def sentences_delay(R):
    d = R.csv("detection_delay_anomaly.csv")
    out = []
    if d is not None and not d.empty:
        for model, g in d.groupby("model"):
            never = sorted(int(f) for f in g.loc[g["detection_rate"] == 0, "fault"])
            med = g["median_delay_min"].median()
            txt = f"{model}: the median over faults of the median delay was "
            txt += f"{med:.0f} minutes. " if pd.notna(med) else "not defined (nothing detected). "
            txt += ("Faults never detected in any test run: " + (", ".join(map(str, never)) if never else "none") + ".")
            out.append(txt)
    return out


# ------------------------------------------------------------------- the report
def build(res_dir, out_path, authors, course):
    R = Results(res_dir)
    S = R.summary
    synthetic = S.get("synthetic_data", False)
    doc = new_document()

    t = doc.add_paragraph("Machine Learning-Based Fault Detection and Diagnosis in Chemical "
                          "Processes Using the Tennessee Eastman Process", style="Title")
    para(doc, course)
    para(doc, authors)
    if synthetic:
        p = para(doc, "WARNING: this report was generated from SYNTHETIC demonstration data. None of the "
                      "numbers are Tennessee Eastman results.")
        p.runs[0].bold = True

    # abstract
    doc.add_heading("Abstract", 1)
    para(doc, "We built a Python pipeline that learns to spot abnormal operation in the Tennessee Eastman "
              "Process (TEP) simulation and to tell the 20 documented fault types apart. Three tasks were "
              "done: supervised normal versus faulty detection, supervised diagnosis of the fault type, and "
              "unsupervised anomaly detection trained on fault-free data only. We kept the official "
              "train and test files, split by simulation run, labelled samples using the documented fault "
              "onset and judged the models with per-fault metrics, false alarm rates and detection delay, "
              "not accuracy alone. TEP is a simulation benchmark, so the results say nothing certain about a real plant.")

    doc.add_heading("1. Introduction", 1)
    para(doc, "A chemical plant produces a large stream of measurements: flows, temperatures, pressures, "
              "levels and compositions. When something goes wrong, for example a feed changes composition or a "
              "cooling water valve sticks, the first sign is usually a small change spread over several of "
              "these measurements. Operators cannot watch hundreds of trends at once, so automatic "
              "monitoring is used to raise an alarm early. This matters for safety, because abnormal "
              "conditions can grow into incidents, for product quality, for equipment reliability and for "
              "keeping production running.")
    para(doc, "Two related problems are studied. Fault detection asks whether the process is behaving "
              "abnormally. Fault diagnosis asks which kind of abnormality it is. The Tennessee Eastman "
              "Process is a standard benchmark for both, and it gives us labelled data that real plants rarely "
              "provide. This project falls under knowledge area KA-01, unit KU-01.08 (data science and machine "
              "learning) of the course ontology, and its data come from a chemical process model.")

    doc.add_heading("2. The Tennessee Eastman Process", 1)
    para(doc, "The TEP was published by Downs and Vogel (1993) as a realistic plant-wide control problem. "
              "It is a simulated plant that makes two liquid products from four gaseous reactants "
              "(plus an inert and a by-product). The main units are a reactor, a condenser, a vapour-liquid "
              "separator, a stripper and a recycle compressor. The gaseous feeds react in the reactor, the "
              "product vapours leave through the condenser to the separator, unreacted gas goes back to the "
              "reactor through the recycle compressor, and the liquid from the separator goes to the stripper "
              "where remaining reactants are removed before the product leaves. A small purge removes inert "
              "material and by-product from the recycle loop. The recycle loop is a big reason why a fault in one "
              "place shows up in many measurements.")
    para(doc, "The dataset has 52 process variables, 41 measurements (xmeas) and 11 manipulated variables "
              "(xmv). The 20 documented fault types are in Table 1. Faults 16 to 20 have no documented "
              "mechanism in the original paper, so we do not give any physical explanation for them.")
    fdf = pd.DataFrame({"Fault": list(range(1, 21)),
                        "Description (Downs and Vogel, 1993)": [C.FAULT_DESCRIPTIONS[i] for i in range(1, 21)]})
    add_table(doc, fdf, "Table 1. Documented TEP fault types.", col_widths=[0.6, 5.2])

    doc.add_heading("3. Dataset and labelling", 1)
    inv = S.get("eda", {}).get("inventory_of_full_files") or {}
    para(doc, "We used the dataset of Rieth et al. (2017), \"Additional Tennessee Eastman Process Simulation "
              "Data for Anomaly Detection Evaluation\", Harvard Dataverse, doi:10.7910/DVN/6C3JR1. It comes as "
              "four RData files (fault-free training and testing, faulty training and testing). Each row "
              "has the fault number, the simulation run, the sample index and the 52 variables. Samples are "
              "taken every 3 minutes.")
    if inv and "ff_train" in inv:
        rows = [{"File": v["file"], "Rows": f"{v['rows']:,}", "Runs per fault": f"{v['runs_per_fault_min']}-{v['runs_per_fault_max']}",
                 "Samples per run": f"{v['samples_per_run_min']}-{v['samples_per_run_max']}",
                 "Missing": v["missing_values"]} for k, v in inv.items() if not k.startswith("_")]
        add_table(doc, pd.DataFrame(rows), "Table 2. Dimensions of the original files, as read from the data.")
    n_tr, n_te = S["eda"]["train"], S["eda"]["test"]
    para(doc, f"The full files are too large for a laptop (the faulty testing file alone is several gigabytes as "
              f"float64), so the pipeline reads one file at a time and keeps a random subset of whole simulation "
              f"runs. The subset used here has {n_tr['rows']:,} training rows from {n_tr['n_runs']} runs and "
              f"{n_te['rows']:,} test rows from {n_te['n_runs']} runs. Rows were never sampled one by one, so "
              f"the time order inside each run is intact. The data had {n_tr['missing_values'] + n_te['missing_values']} "
              f"missing values in the kept subset and {n_tr['duplicate_feature_rows']} duplicate feature rows in the training subset.")
    para(doc, "Labelling. According to the dataset description the fault is introduced after 1 hour in training "
              "runs and after 8 hours in testing runs. With 3 minute sampling, the first 20 samples of a training "
              "run and the first 160 samples of a test run are normal. We label these samples 0 and only the "
              "later samples of a faulty run with the fault number. Labelling every row of a faulty run as "
              "faulty would be wrong because part of every run is normal.")
    oc = S.get("onset_check", {})
    if oc:
        txt = "; ".join(f"{k}: configured first faulty sample {v['configured_first_faulty_sample']}, "
                        f"estimated from the data {v['estimated_first_faulty_sample']}"
                        f"{'' if v['consistent'] else ' (does not match)'}" for k, v in oc.items())
        para(doc, "We also checked the documented onset against the data by looking for the sample where the "
                  f"strongest variables jump. Result: {txt}.")
    para(doc, "Leakage control. The official training and testing files were kept separate. A validation set "
              "was made from the training file by holding out whole runs of every fault, never single rows. "
              "Run numbers restart at 1 in the fault-free and faulty files, so a run is identified by the "
              "pair (fault number, run number). The identifier columns, the sample index and our label columns "
              "are never used as features, and scalers are fitted on training rows only.")
    add_figure(doc, R.fig / "class_distribution.png",
               "Figure 1. Class distribution of the kept training and testing subsets (class 0 is normal, "
               "including the pre-fault part of faulty runs).")

    doc.add_heading("4. Methods", 1)
    feats = S.get("features", "52 raw process variables")
    para(doc, f"Inputs: {feats}. Models were kept CPU friendly and tuned very little.")
    bullets(doc, [
        "Task A, binary detection (normal versus faulty): a majority-class baseline, Logistic Regression and "
        "a Random Forest" + (" and a linear SVM" if S["settings"].get("include_svm") else "") +
        ". Class weights handle the imbalance. We also report each model with the alarm threshold moved to "
        "about 1% false positive rate on the validation runs.",
        "Task B, multiclass diagnosis (class 0 and faults 1 to 20): baseline, Logistic Regression and Random "
        "Forest, with class-balanced weights. No class was removed.",
        "Task C, unsupervised detection: PCA monitoring (Hotelling T2 and the squared prediction error SPE) "
        "and Isolation Forest, fitted only on fault-free training runs. Thresholds are percentiles of the "
        "scores on held-out fault-free runs.",
    ])
    para(doc, "Detection delay. The first faulty sample is the last normal sample plus one. An alarm is confirmed "
              "when three alarm samples occur in a row. The detection sample is the one where the third alarm "
              "happens, and the delay is that sample minus the first faulty sample, times 3 minutes. A "
              "confirmed alarm before the onset counts as a false alarm for that run. This is an offline "
              "evaluation on stored runs. We did not build or test a streaming system, so we do not claim "
              "real-time performance.")
    para(doc, "Interpretation. Feature importance (Random Forest impurity importance and permutation importance "
              "on validation runs) shows which variables a model relies on. It does not show that a variable "
              "causes a fault.")

    doc.add_heading("5. Results", 1)
    doc.add_heading("5.1 Exploratory analysis", 2)
    para(doc, "The sensor trends in Figure 2 compare normal runs with faulty runs. The dashed line marks the first "
              "faulty sample. The correlation heatmap in Figure 3 shows blocks of strongly related variables "
              "under normal operation, which is expected for a plant with a recycle loop and is the reason PCA "
              "monitoring is a natural method for this data.")
    add_figure(doc, R.fig / "sensor_trends.png", "Figure 2. Mean and one standard deviation of selected "
               "variables across runs, fault versus fault-free.")
    add_figure(doc, R.fig / "correlation_heatmap.png", "Figure 3. Correlation of the 52 process variables "
               "in fault-free training data.", width=4.6)

    doc.add_heading("5.2 Task A: binary detection", 2)
    tb = R.csv("metrics_binary.csv")
    if tb is not None:
        add_table(doc, tb[["model", "accuracy", "precision", "recall", "f1", "false_positive_rate"]],
                  "Table 3. Binary detection on the test set.")
    for s in sentences_binary(R):
        para(doc, s)
    add_figure(doc, R.fig / "binary_model_comparison.png", "Figure 4. Task A model comparison.", 5.4)
    for name in ("random_forest",):
        add_figure(doc, R.fig / f"binary_confusion_{name}.png",
                   "Figure 5. Task A confusion matrix (counts) for the Random Forest.", 3.6)

    doc.add_heading("5.3 Task B: fault diagnosis", 2)
    tm = R.csv("metrics_multiclass.csv")
    if tm is not None:
        add_table(doc, tm[["model", "accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"]],
                  "Table 4. Multiclass diagnosis on the test set.")
    for s in sentences_multiclass(R):
        para(doc, s)
    rfpc = R.csv("per_class_random_forest.csv")
    if rfpc is not None:
        add_table(doc, rfpc[["class", "precision", "recall", "f1", "support", "description"]],
                  "Table 5. Per-class metrics of the Random Forest (test set).", font_size=8)
    add_figure(doc, R.fig / "per_fault_f1.png", "Figure 6. Per-class F1 on the test set.")
    add_figure(doc, R.fig / "multiclass_confusion_random_forest.png",
               "Figure 7. Row-normalised confusion matrix of the Random Forest.", 5.2)

    doc.add_heading("5.4 Task C: unsupervised detection", 2)
    ta = R.csv("metrics_anomaly.csv")
    if ta is not None:
        add_table(doc, ta[["model", "accuracy", "precision", "recall", "f1", "false_positive_rate",
                           "fault_free_test_sample_alarm_rate"]], "Table 6. Unsupervised detectors on the test set.")
    for s in sentences_anomaly(R):
        para(doc, s)
    add_figure(doc, R.fig / "anomaly_t2.png", "Figure 8. Hotelling T2 on the test set with the alarm threshold.", 4.8)
    add_figure(doc, R.fig / "anomaly_spe.png", "Figure 9. SPE on the test set with the alarm threshold.", 4.8)
    add_figure(doc, R.fig / "anomaly_iforest.png", "Figure 10. Isolation Forest score distribution.", 4.8)
    para(doc, "Unsupervised detection only says that the process looks different from normal. It does not name the "
              "fault, so it is not a replacement for the diagnosis in Task B.")

    doc.add_heading("5.5 Detection delay", 2)
    for s in sentences_delay(R):
        para(doc, s)
    add_figure(doc, R.fig / "detection_delay_anomaly.png", "Figure 11. Median detection delay per fault for the "
               "unsupervised detectors (x marks a fault never detected).")
    ds_sup = R.csv("detection_delay_supervised.csv")
    if ds_sup is not None:
        rf = ds_sup[ds_sup["model"] == "Random Forest"]
        if not rf.empty:
            add_table(doc, rf[["fault", "runs", "detection_rate", "median_delay_min", "pre_onset_false_alarm_rate"]],
                      "Table 7. Detection delay of the Random Forest (binary) per fault.")

    doc.add_heading("5.6 Which variables matter", 2)
    perm = R.csv("permutation_importance.csv")
    if perm is not None:
        top = perm.head(10)[["feature", "description", "importance_mean"]]
        add_table(doc, top, "Table 8. Ten most important variables by permutation importance (drop in macro-F1).")
        add_figure(doc, R.fig / "permutation_importance.png", "Figure 12. Permutation importance.", 5.4)
    sig = R.csv("fault_signatures.csv")
    if sig is not None:
        add_table(doc, sig[["fault", "largest_mean_shift_sd", "top_variables"]],
                  "Table 9. For each fault, the variables whose mean moves the most after the onset (in fault-free "
                  "standard deviations). No model is involved.", number_format="{:.1f}", font_size=8,
                  col_widths=[0.5, 0.9, 4.6])
    para(doc, "Importance values describe what the model relies on. A variable can rank high because it moves "
              "together with the real cause, for example a flow that responds to a disturbance elsewhere, so "
              "the ranking should not be read as the physical root cause of a fault.")

    doc.add_heading("6. Discussion", 1)
    para(doc, literature_check(R))
    para(doc, "Check against trusted references. The course asks for a check against something trustworthy. "
              "Here that check has three parts: (1) the file dimensions and the onset were compared with the "
              "dataset documentation (Tables 2 and the onset check above), (2) the fault-free test runs were "
              "used to see whether the false alarm rate of the unsupervised detectors is close to the "
              "percentile we aimed for, and (3) the faults that are hard for our models were compared with the "
              "faults reported as hard in the literature, as discussed above.")
    para(doc, "Faults that give large, clean shifts in the signature table (Table 9) are the ones we would expect "
              "to be found quickly, and faults with small shifts are the ones likely to be missed or confused. "
              "The overlap between fault types in the confusion matrix, especially between random-variation "
              "faults that affect the same units, is consistent with their signatures looking alike in the "
              "measured variables. We did not test any physical mechanism, so this is only a reading of the "
              "numbers.")
    para(doc, "For process monitoring the trade-off between missed detections and false alarms matters as much "
              "as the headline score. An operator who gets frequent false alarms will start to ignore the "
              "system, so the false positive rates in Tables 3 and 6 are as important as the recall.")

    doc.add_heading("7. Limitations", 1)
    bullets(doc, [
        "TEP is a simulation benchmark, not live plant data. Good benchmark scores do not show that the models "
        "are ready for an industrial plant.",
        "We used a random subset of whole runs for memory reasons. Numbers may change a little with a different "
        "subset or the full data.",
        "Samples were classified one at a time (or with a short causal rolling mean if that option was used). "
        "Models that use longer history could do better.",
        "Little hyperparameter tuning was done on purpose, to keep the project CPU friendly.",
        "Faults 16 to 20 have no documented mechanism, and we did not invent one.",
        "Detection delay was measured offline. We did not build a streaming monitor.",
    ])

    doc.add_heading("8. Conclusion", 1)
    para(doc, "The pipeline runs from the raw RData files to figures, tables and this report, with onset-based "
              "labels and run-based splits to avoid leakage. Supervised models gave the strongest "
              "diagnosis, and the unsupervised detectors showed what can be done when no fault labels exist. "
              "The results are only as good as the benchmark, and the next steps would be models with longer "
              "history, the full dataset, and a comparison with other benchmark variants.")

    doc.add_heading("References", 1)
    for ref in [
        "Downs, J. J. and Vogel, E. F. (1993). A plant-wide industrial process control problem. Computers & "
        "Chemical Engineering, 17(3), 245-255.",
        "Rieth, C. A., Amsel, B. D., Tran, R. and Cook, M. B. (2017). Additional Tennessee Eastman Process "
        "Simulation Data for Anomaly Detection Evaluation. Harvard Dataverse. https://doi.org/10.7910/DVN/6C3JR1",
        "Chiang, L. H., Russell, E. L. and Braatz, R. D. (2001). Fault Detection and Diagnosis in Industrial "
        "Systems. Springer, London.",
        "Breiman, L. (2001). Random forests. Machine Learning, 45(1), 5-32.",
        "Liu, F. T., Ting, K. M. and Zhou, Z.-H. (2008). Isolation forest. 2008 Eighth IEEE International "
        "Conference on Data Mining, 413-422.",
        "Pedregosa, F. et al. (2011). Scikit-learn: machine learning in Python. Journal of Machine Learning "
        "Research, 12, 2825-2830.",
    ]:
        doc.add_paragraph(ref)

    # safety net: no non-ASCII characters (em dashes, arrows, fancy quotes) anywhere
    bad = []
    for p in doc.paragraphs:
        bad += [ch for ch in p.text if ord(ch) > 127]
    for tbl in doc.tables:
        for row in tbl.rows:
            for cell in row.cells:
                bad += [ch for ch in cell.text if ord(ch) > 127]
    if bad:
        raise ValueError(f"non-ASCII characters in report text: {set(bad)}")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out_path)
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=str(C.RESULTS_DIR))
    ap.add_argument("--out", default=None)
    ap.add_argument("--authors", default="Group members: add names and roll numbers here")
    ap.add_argument("--course", default="CHE-226 Semester Project, Fall 2026")
    a = ap.parse_args()
    summary = json.loads((Path(a.results_dir) / "summary.json").read_text())
    default = "Technical_Report_DEMO_SYNTHETIC.docx" if summary.get("synthetic_data") else "Technical_Report.docx"
    out = a.out or str(C.ROOT / "docs" / default)
    print("written:", build(a.results_dir, out, a.authors, a.course))


if __name__ == "__main__":
    main()

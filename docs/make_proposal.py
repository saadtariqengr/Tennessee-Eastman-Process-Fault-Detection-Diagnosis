"""Build the 2-page project proposal (Word). Run: python docs/make_proposal.py"""
import argparse
import sys
from pathlib import Path

from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "report"))
from build_report import _set_font, new_document  # noqa: E402
from src import visualization as viz  # noqa: E402


def build(out, members, section, repo):
    fig = ROOT / "results" / "figures" / "workflow.png"
    viz.plot_process_flowchart(fig)
    doc = new_document()
    sec = doc.sections[0]
    for side in ("left_margin", "right_margin"):
        setattr(sec, side, Inches(0.9))
    sec.top_margin = sec.bottom_margin = Inches(0.8)
    _set_font(doc.styles["Normal"], "Times New Roman", 11)
    doc.styles["Normal"].paragraph_format.space_after = Pt(4)
    _set_font(doc.styles["Heading 1"], "Calibri", 12.5, bold=True)
    doc.styles["Heading 1"].paragraph_format.space_before = Pt(8)

    doc.add_paragraph("Project Proposal: Machine Learning-Based Fault Detection and Diagnosis "
                      "in a Chemical Process (Tennessee Eastman Process)", style="Title")
    doc.paragraphs[-1].runs[0].font.size = Pt(16)
    p = doc.add_paragraph()
    p.add_run("Course: ").bold = True
    p.add_run("CHE-226, Fall 2026.   ")
    p.add_run("Section: ").bold = True
    p.add_run(f"{section}.   ")
    p.add_run("Group members: ").bold = True
    p.add_run(f"{members}.")
    p = doc.add_paragraph()
    p.add_run("Ontology: ").bold = True
    p.add_run("KA-01 / KU-01.08 (data science and machine learning), applied to process monitoring "
              "and process safety.   ")
    p.add_run("Repository: ").bold = True
    p.add_run(repo)

    doc.add_heading("1. Problem statement", 1)
    doc.add_paragraph(
        "We will build a Python tool that looks at the measurements of a chemical plant and decides, first, "
        "whether the plant is running normally, and second, if not, which fault is present. The plant is the "
        "Tennessee Eastman Process (TEP), a simulated plant with a reactor, condenser, separator, stripper and "
        "a recycle compressor. We use the public simulation dataset of Rieth et al. (2017), which has "
        "52 variables sampled every 3 minutes, a normal case and 20 fault types.")

    doc.add_heading("2. Motivation", 1)
    doc.add_paragraph(
        "A real plant has hundreds of sensors and a human operator cannot read all of them at once. Faults such "
        "as a sticking cooling water valve or a change in feed composition often show up first as small changes "
        "spread over many variables, and the recycle loop makes the effect travel through the plant. Catching "
        "these early protects safety, product quality, equipment and production time. TEP is the standard "
        "benchmark for this problem, so we can learn the methods on data that is labelled and public.")

    doc.add_heading("3. Approach", 1)
    doc.add_paragraph(
        "Data. The four official RData files (fault-free and faulty, training and testing). We keep the "
        "official split, keep a random subset of whole simulation runs so the data fit in laptop memory, and "
        "label samples before the documented fault onset (1 h in training runs, 8 h in testing runs) as normal.")
    doc.add_paragraph(
        "Three tasks. (A) Normal versus faulty with Logistic Regression and Random Forest against a "
        "majority-class baseline. (B) Diagnosis of the class 0 to 20 with the same models. (C) Unsupervised "
        "detection trained on fault-free data only, using PCA monitoring and an Isolation Forest. For PCA, "
        "the Hotelling statistic T2 = sum(t_i^2 / lambda_i) over the retained scores and the squared "
        "prediction error SPE = ||x - x_hat||^2 are compared with limits set from held-out fault-free runs.")
    doc.add_paragraph(
        "Outputs. Accuracy, precision, recall, macro-F1 and weighted-F1, per-fault results, confusion matrices, "
        "false alarm rates, detection delay in minutes after the onset, feature importance, and figures "
        "of sensor trends and anomaly scores, each interpreted in process terms.")
    doc.add_picture(str(fig), width=Inches(6.4))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap = doc.add_paragraph("Figure 1. Planned workflow.", style="Caption")
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER

    doc.add_heading("4. Python plan", 1)
    doc.add_paragraph(
        "Modules in src/: data_loader, preprocessing, eda, feature_engineering, binary_detection, fault_diagnosis, "
        "anomaly_detection, evaluation, explainability and visualization, run by main.py, with tests in tests/. "
        "Libraries: pandas, NumPy, scikit-learn, Matplotlib, SciPy and pyreadr (to read RData). Everything is "
        "CPU based. The code is split by run and never by row, and scalers are fitted on training data only, "
        "to avoid leakage.")

    doc.add_heading("5. How we will check the result", 1)
    doc.add_paragraph(
        "We will check (1) the file sizes, labels and fault onset against the dataset documentation and the "
        "data themselves, (2) that the false alarm rate of the unsupervised detectors on the fault-free test runs "
        "is close to the percentile used for the limits, and (3) that the faults our models find hard match "
        "what the literature reports as hard (for example faults 3, 9 and 15, Chiang et al., 2001). "
        "Automated tests cover the labelling, the splits and the detection delay calculation. We will state "
        "clearly that TEP is a simulation, so the results do not prove readiness for a real plant.")

    doc.add_heading("References", 1)
    doc.add_paragraph(
        "Downs, J. J. and Vogel, E. F. (1993). A plant-wide industrial process control problem. Computers & "
        "Chemical Engineering, 17(3), 245-255. Rieth, C. A., Amsel, B. D., Tran, R. and Cook, M. B. (2017). "
        "Additional Tennessee Eastman Process Simulation Data for Anomaly Detection Evaluation. Harvard "
        "Dataverse, doi:10.7910/DVN/6C3JR1. Chiang, L. H., Russell, E. L. and Braatz, R. D. (2001). Fault "
        "Detection and Diagnosis in Industrial Systems. Springer.")
    doc.save(out)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--members", default="add names and roll numbers")
    ap.add_argument("--section", default="add section")
    ap.add_argument("--repo", default="add GitHub link (optional at this stage)")
    ap.add_argument("--out", default=str(ROOT / "docs" / "Proposal.docx"))
    a = ap.parse_args()
    print(build(a.out, a.members, a.section, a.repo))

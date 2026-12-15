# Video plan (10 minutes maximum, every member must speak)

The guide asks for a screen capture with voice-over, code running live, and the five grading areas in mind: technical soundness, engineering insight, code quality, delivery, teamwork. Practise once with a timer. Run `python main.py` BEFORE recording so the cached subset and results already exist, and only show the quick parts live.

| Time | Who | What to show and say |
|---|---|---|
| 0:00 to 1:30 | Member 1 | The problem. Slide or the README top. A plant has too many sensors to watch by hand. Faults (valve sticking, feed change) show up as small changes in many variables. Say the ontology unit: KA-01 / KU-01.08. Say TEP is a simulated benchmark. |
| 1:30 to 2:30 | Member 2 | The plant. Draw or show the units: reactor, condenser, separator, stripper, recycle compressor. Say why the recycle loop spreads a fault through many measurements. Show Table 1 of the report (the 20 faults). |
| 2:30 to 4:00 | Member 3 | Code structure. Show the folder tree. Open `config.py` (onset), `preprocessing.py` (`add_labels`, `split_by_run`). Explain: labels use the documented onset, splits are by run, scaler fitted on train only. |
| 4:00 to 5:30 | Member 1 | Live: run `pytest -q` (about 10 s), then open `results/summary.json` and `results/data_inventory.json`. Show the onset check and the file sizes against the documentation. This is the "check against something you can trust" part. |
| 5:30 to 7:00 | Member 2 | Results, Tasks A and B. Show `metrics_binary.csv` and say why accuracy alone is misleading (mostly faulty test data, baseline FPR). Show the per-fault F1 figure and the confusion matrix. Name the hardest faults from YOUR results. |
| 7:00 to 8:30 | Member 3 | Task C and delay. Show the T2 and SPE histograms with the threshold line. Explain the threshold (percentile of held-out normal runs). Show the detection delay figure and say what a 3-in-a-row confirmation means. |
| 8:30 to 10:00 | Member 1 or all | Interpretation and limits. Compare hard faults with the literature (3, 9, 15). Importance is association, not cause. Simulation, not a plant. Subset of runs. What you would do next: longer history, full data, other benchmark variants. |

Tips
- Say the numbers that are in YOUR results folder. Do not read numbers from this plan or from anyone else's report.
- Keep the terminal font large. Close notifications. Stay under 10:00, content after that may not be assessed.
- Share the video as a link with viewing access on, and email the video link, code link, title, members and section from the group lead.

# Viva preparation

The viva is individual (8 to 10 minutes). You may be asked to explain code, trace what it does for a given input, make a small change, and explain the chemical engineering. AI tools are allowed only if you can explain every part, so each member should be able to answer all of the questions below in their own words. Read the code, not just this sheet.

## Chemical engineering questions

1. **What is the TEP?** A simulated plant (Downs and Vogel, 1993) with a reactor, condenser, separator, stripper and recycle compressor. 41 measurements and 11 manipulated variables are recorded every 3 minutes.
2. **Why does a fault spread to many variables?** The recycle loop and the control system carry a disturbance through the plant, and controllers move the manipulated variables to compensate, so several variables change together.
3. **Detection versus diagnosis?** Detection says something is wrong. Diagnosis says which fault. Task C only detects.
4. **Name two faults and their cause.** Use Table 1 (for example fault 4 is a step in reactor cooling water inlet temperature, fault 6 is loss of A feed). Do not explain faults 16 to 20, their cause is not documented.
5. **Why are faults 3, 9, 15 usually hard?** The literature reports they change the measured variables very little. Say whether YOUR results agree.
6. **Why is a false alarm costly in a plant?** Operators learn to ignore alarms. That is why we report the false positive rate and not only recall.
7. **Does importance mean cause?** No. It shows what the model uses. A variable can rank high because it moves together with the real cause.
8. **Why is TEP not proof for a real plant?** It is a simulation with fixed fault types and clean sampling.

## Code and method questions

1. **Why split by run?** Samples in one run are strongly correlated in time. Putting some in train and some in test would leak information and give fake high scores.
2. **Why is the run id made from fault number and run number?** Both files number runs from 1, so the run number alone is not unique (`make_run_id`).
3. **How is the onset used?** `add_labels`: sample greater than 20 (train) or 160 (test) in a faulty run gets the fault number, earlier samples get 0.
4. **Which columns are never features?** `faultNumber`, `simulationRun`, `sample`, `label`, `binary`, `run_id` (`NON_FEATURE_COLS`, checked in a test).
5. **Why fit the scaler on training rows only?** Otherwise test statistics leak into training.
6. **Random Forest needs scaling?** No, trees do not care about scale, so RF uses raw values. Logistic Regression, PCA and Isolation Forest use scaled values.
7. **What are T2 and SPE?** T2 measures distance inside the PCA model space (scores divided by their variances). SPE measures what the PCA model cannot reconstruct. An alarm is raised if either passes its limit.
8. **How is the limit chosen?** The 99th percentile of the statistic on held-out fault-free training runs. Not tuned on faulty or test data.
9. **What is the detection delay?** See `evaluation.py`: three alarms in a row after the onset, minus the first faulty sample, times 3 minutes.
10. **How do you handle imbalance?** Class weights (balanced) and a validation-tuned threshold. No class is removed.
11. **What does macro-F1 versus weighted-F1 tell you?** Macro treats all classes equally, weighted follows class sizes. Compare them to see if rare or hard classes are being hidden.

## Small changes you could be asked to make

- Change the confirmation rule from 3 to 5 samples: `consecutive` in `Settings` (`pipeline.py`), which is passed on to `detection_delays` in `evaluation.py`.
- Change the PCA variance kept from 90 percent to 95 percent: `pca_variance` in `Settings`.
- Change the anomaly threshold percentile: `threshold_quantile` in `Settings`.
- Add a model (for example a decision tree) to Task A: add an entry in `make_models` in `binary_detection.py`.
- Use fewer runs: `--n-train-runs 20`.

## Tracing exercise to practise

Take one faulty test run of fault 6. Say which samples are labelled 0 and which 6, which rows are used for the alarm check, what the alarm array looks like if samples 170, 171 and 172 are in alarm, and what delay that gives (answer: detection sample 172, first faulty sample 161, delay 11 samples, 33 minutes).

## Your own contribution

Write three sentences about the part you personally wrote or tested, and be ready to open it in the repository. If you use GitHub, commit your own work so the history shows it.

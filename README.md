# Credit Card Fraud Detection Benchmark: Decision-Tree Ensembles under SMOTE

Code and outputs for the paper *Benchmarking Decision-Tree Ensembles under SMOTE for Credit Card Fraud Detection: A Systems and Algorithms Perspective* (Pavithra M, Kirubanand V B; Department of Computer Science, CHRIST (Deemed to be University)), accepted at ICICC 2027 (Springer LNNS).

All code is in one notebook, `fraud_benchmark.ipynb`, which has four sections:

1. **Main experiment**: trains Logistic Regression, Random Forest, Gradient Boosting (scikit-learn), XGBoost and LightGBM on the same SMOTE-balanced training split and reports Precision, Recall, F1, PR-AUC, ROC-AUC, training time and batch inference latency (5 warm-up runs, 30 timed runs).
2. **Bootstrap intervals and thresholds**: 95% bootstrap intervals, paired differences, and Precision/Recall at five classification thresholds, computed from the saved probabilities of section 1 (no model is retrained).
3. **Additional experiments**: five repeated stratified splits, other class-imbalance handling techniques, and single-transaction latency, throughput, model size and memory.
4. **Figure 1**: precision-recall curves and latency versus PR-AUC, drawn from the Table 1 values and the saved probabilities of section 1 (no model is refitted).

The notebook is saved with the outputs of the reported run, so the results can be read without re-running anything.

## Data (not included)

Download `creditcard.csv` from Kaggle: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
and place it in the same folder as the notebook (`DATASET_PATH = "creditcard.csv"`). Expected: 284,807 rows, 492 frauds, 1,081 duplicate rows.

Please cite the dataset authors: A. Dal Pozzolo, O. Caelen, R. A. Johnson and G. Bontempi, "Calibrating Probability with Undersampling for Unbalanced Classification," 2015. The dataset is not part of this repository; follow the licence shown on its Kaggle page.

## Run

```bash
pip install -r requirements.txt
jupyter notebook fraud_benchmark.ipynb
```

Run the cells from top to bottom. Section 1 must run first, because sections 2 and 4 read `fraud_experiment_results/09_test_predictions.csv`.

Approximate run time on the machine used for the paper: section 1 takes about 10 minutes (Gradient Boosting training alone took about 530 s), section 3 took 58.8 minutes, and sections 2 and 4 take a few minutes because they retrain nothing.

If `pip` cannot build `psutil==5.9.0` on Python 3.12, install a newer `psutil`; it is used only to record the environment and memory use.

## Which output belongs to which table

| Paper item | Notebook section | Output files |
|---|---|---|
| Table 1 (metrics, latency, training time, confusion counts) | 1 | `fraud_experiment_results/05_model_results.csv`, `06_model_results.json`, `07_actual_confusion_matrices.json`, `08_timing_results.json` |
| Test-set probabilities used by sections 2 and 4 | 1 | `fraud_experiment_results/09_test_predictions.csv`, `10_test_indices.csv` |
| Table 2 (bootstrap intervals, paired differences) | 2 | `extra_results/table2_bootstrap_ci.csv`, `table2_paired_differences.csv` |
| Table 3 and the F1 values in Section 4.5 (thresholds) | 2 | `extra_results/table3_thresholds.csv`, `threshold_f1_summary.csv` |
| Table 4 (five seeds) | 3, Part A | `extra_results/repeated_runs.csv`, `tab_repeated.tex` |
| Table 5 (imbalance-handling techniques) | 3, Part B | `extra_results/imbalance_runs.csv`, `tab_imbalance.tex`, `tab_imbalance_columns.txt` |
| Table 6 (single-transaction latency, throughput, memory) | 3, Part C | `extra_results/latency_memory.csv` (also holds the 10,000-row results), `tab_latency.tex` |
| Figure 1 | 4 | `extra_results/fig1_pr_latency.pdf`, `.png`, `.eps` (the figure used in the paper); section 4 regenerates it as `fig1_pr_latency_regenerated.pdf`, `.png`, `.eps` |

`fraud_experiment_results/13_precision_recall_curves.png` and `14_latency_vs_pr_auc.png` are the raw plots of the main run. `fraud_experiment_results/` holds files `01_` to `17_`: environment, threadpool information, dataset summary, model configurations, results, confusion matrices, timing, test predictions, experiment manifest, figures, metric methodology and consistency checks.

## Protocol

- Stratified 70/30 split, `random_state=42` (199,364 train / 85,443 test; 344 / 148 frauds)
- Time and Amount standardised with a scaler fitted on the training partition only
- SMOTE (`random_state=42`, library defaults) applied to the training partition only
- Precision, Recall and F1 at threshold 0.5; PR-AUC (average precision) and ROC-AUC from predicted probabilities
- Table 1 latency = `predict_proba` over the full 85,443-row test set (batch latency, not single-transaction latency); single-transaction latency is measured in section 3, Part C
- Bootstrap: 1,000 stratified resamples of the test partition (seed 42), paired across models

## Results of the main run (one split, one execution)

| Model | Precision | Recall | F1 | PR-AUC | ROC-AUC | Mean latency (ms) | Train (s) |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.0634 | 0.8784 | 0.1182 | 0.7088 | 0.9658 | 4.81 | 1.51 |
| Random Forest | 0.5700 | 0.7973 | 0.6648 | 0.7856 | 0.9682 | 70.13 | 26.62 |
| Gradient Boosting | 0.2918 | 0.8378 | 0.4328 | 0.7423 | 0.9542 | 141.40 | 529.91 |
| XGBoost | 0.7677 | 0.8041 | 0.7855 | 0.8219 | 0.9726 | 17.14 | 1.25 |
| LightGBM | 0.3436 | 0.8311 | 0.4862 | 0.7827 | 0.9645 | 57.45 | 1.39 |

## Environment

All results, including the additional analyses, were produced on the same machine: macOS (arm64, 8 cores, 8 GB RAM), Python 3.12.2 (conda-forge). Package versions are pinned in `requirements.txt` and recorded in `fraud_experiment_results/01_environment.json`. Timings depend on hardware and will differ on other machines; predictive metrics should be the same up to library-version differences.

## Notes

- Section 1 and section 3 are two separate runs of the same pipeline. Timings differ between runs. The seed-42 Random Forest values from section 3 differ slightly from the main run (for example, PR-AUC 0.793 against 0.786, F1-score 0.680 against 0.665). One difference between the two sections is that section 1 orders the features as Time, Amount, V1-V28, whereas section 3 keeps the column order of the CSV; this was not tested as the cause. Table 1 and Fig. 1 come from section 1; Tables 4-6 come from section 3.
- Table 3 values are deterministic. Bootstrap interval end points (Table 2) depend on the random number generator and can differ from the paper in the third decimal place.
- The dataset contains 1,081 duplicate rows that were not removed before splitting.
- The leakage controls (scaler and SMOTE fitted on training data only) hold by construction of the code; the flags in `17_consistency_checks.json` for these are fixed values, not runtime tests.
- Gradient Boosting was left out of the imbalance-handling comparison (Table 5) because training on the larger unbalanced data is slow.
- No hyperparameter tuning was performed. The additional analyses use one machine, five seeds (Table 4) and one seed (Tables 3 and 5).

## Citation

The full citation will be added here once the paper is published in the ICICC 2027 proceedings (Springer LNNS).

## Licence

Code: MIT licence (see `LICENSE`).

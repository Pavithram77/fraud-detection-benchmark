# Credit Card Fraud Detection Benchmark: Decision-Tree Ensembles under SMOTE

Code and outputs for the paper *Benchmarking Decision-Tree Ensembles under SMOTE for Credit Card Fraud Detection: A Systems and Algorithms Perspective* (Pavithra M, Kirubanand V B; Department of Computer Science, CHRIST (Deemed to be University)).

The main notebook trains Logistic Regression, Random Forest, Gradient Boosting (scikit-learn), XGBoost and LightGBM on the same SMOTE-balanced training split and reports Precision, Recall, F1, PR-AUC, ROC-AUC, training time and batch inference latency (5 warm-up runs, 30 timed runs). The additional analyses added for the revised paper cover bootstrap intervals, classification thresholds, repeated splits, other imbalance-handling techniques, and single-transaction latency, throughput and memory.

## Data (not included)

Download `creditcard.csv` from Kaggle: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
and place it in the same folder as the notebook (`DATASET_PATH = "creditcard.csv"`). Expected: 284,807 rows, 492 frauds, 1,081 duplicate rows.

Please cite the dataset authors: A. Dal Pozzolo, O. Caelen, R. A. Johnson and G. Bontempi, "Calibrating Probability with Undersampling for Unbalanced Classification," 2015.

## Repository contents and how they map to the paper

| Paper item | Produced by | Output files |
|---|---|---|
| Table 1 (main results), confusion counts, Table 1 latency, training time | `fraud_benchmark.ipynb` (main experiment cell) | `fraud_experiment_results/05_model_results.csv`, `06_`, `07_`, `08_timing_results.json` |
| Test-set probabilities used by Tables 2-3 and Fig. 1 | main experiment cell | `fraud_experiment_results/09_test_predictions.csv`, `10_test_indices.csv` |
| Table 2 (bootstrap intervals, paired differences) | `bootstrap_thresholds.py` | `extra_results/table2_bootstrap_ci.csv`, `table2_paired_differences.csv` |
| Table 3 and the F1 values in Section 4.5 (classification thresholds) | `bootstrap_thresholds.py` | `extra_results/table3_thresholds.csv`, `threshold_f1_summary.csv` |
| Table 4 (five seeds) | `extra_experiments.py` (Part A) | `extra_results/repeated_runs.csv`, `tab_repeated.tex` |
| Table 5 (imbalance-handling techniques) | `extra_experiments.py` (Part B) | `extra_results/imbalance_runs.csv`, `tab_imbalance.tex`, `tab_imbalance_columns.txt` |
| Table 6 (single-transaction latency, throughput, memory) | `extra_experiments.py` (Part C) | `extra_results/latency_memory.csv` (also holds the 10,000-row results), `tab_latency.tex` |
| Fig. 1 | `make_fig1.py` (uses the Table 1 values and `09_test_predictions.csv`; no models are refitted) | `extra_results/fig1_pr_latency.pdf`, `.png`, `.eps` |

`fraud_experiment_results/13_precision_recall_curves.png` and `14_latency_vs_pr_auc.png` are the raw plots of the main run. The figure in the paper is `extra_results/fig1_pr_latency.pdf`.

## Run

```bash
pip install -r requirements.txt
jupyter notebook fraud_benchmark.ipynb          # main experiment, then the additional analyses
```

or, from a terminal:

```bash
python extra_experiments.py --data creditcard.csv --out extra_results
python bootstrap_thresholds.py --pred fraud_experiment_results/09_test_predictions.csv --out extra_results
python make_fig1.py
```

Approximate run time on the machine used for the paper: the main experiment takes about 10 minutes (Gradient Boosting training alone took about 530 s), and `extra_experiments.py` took 58.8 minutes. `bootstrap_thresholds.py` and `make_fig1.py` retrain nothing and need only the saved predictions.

## Protocol

- Stratified 70/30 split, `random_state=42` (199,364 train / 85,443 test; 344 / 148 frauds)
- Time and Amount standardised with a scaler fitted on the training partition only
- SMOTE (`random_state=42`, library defaults) applied to the training partition only
- Precision, Recall and F1 at threshold 0.5; PR-AUC (average precision) and ROC-AUC from predicted probabilities
- Table 1 latency = `predict_proba` over the full 85,443-row test set (batch latency, not single-transaction latency); single-transaction latency is measured in Part C of `extra_experiments.py`
- Bootstrap: 1,000 stratified resamples of the test partition (seed 42), paired across models

## Environment

All results, including the additional analyses, were produced on the same machine: macOS (arm64, 8 cores, 8 GB RAM), Python 3.12.2 (conda-forge). Package versions are pinned in `requirements.txt` and recorded in `fraud_experiment_results/01_environment.json`. Timings depend on hardware and will differ on other machines; predictive metrics should be the same up to library-version differences.

## Notes

- The main experiment and `extra_experiments.py` are two separate runs of the same pipeline. Timings differ between runs. The seed-42 Random Forest and Gradient Boosting values from `extra_experiments.py` differ slightly from the main run (for example, Random Forest PR-AUC 0.793 against 0.786). One difference between the two scripts is that the main notebook orders the features as Time, Amount, V1-V28, whereas `extra_experiments.py` keeps the column order of the CSV; this was not tested as the cause. Table 1 and Fig. 1 come from the main run; Tables 4-6 come from the second run.
- `bootstrap_thresholds.py` re-creates Tables 2 and 3 from the saved probabilities. Table 3 values are deterministic. Bootstrap interval end points depend on the random number generator and can differ from the paper in the third decimal place.
- The dataset contains 1,081 duplicate rows that were not removed before splitting.
- The leakage controls (scaler and SMOTE fitted on training data only) hold by construction of the code; the flags in `17_consistency_checks.json` for these are fixed values, not runtime tests.
- Gradient Boosting was left out of the imbalance-handling comparison (Table 5) because training on the larger unbalanced data is slow.
- No hyperparameter tuning was performed. The additional analyses use one machine, five seeds (Table 4) and one seed (Tables 3 and 5).

## Licence

Code: see `LICENSE`. The dataset is not part of this repository; follow the licence shown on its Kaggle page.

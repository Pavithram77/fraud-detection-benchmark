# Credit Card Fraud Detection Benchmark: Decision-Tree Ensembles under SMOTE

Code and outputs for the paper *Benchmarking Decision-Tree Ensembles under SMOTE for Credit Card Fraud Detection: A Systems and Algorithms Perspective* (Pavithra M, Kirubanand V B; Department of Computer Science, CHRIST (Deemed to be University)).

The notebook trains Logistic Regression, Random Forest, Gradient Boosting (scikit-learn), XGBoost and LightGBM on the same SMOTE-balanced training split and reports Precision, Recall, F1, PR-AUC, ROC-AUC, training time and batch inference latency (5 warm-up runs, 30 timed runs).

## Data (not included)

Download `creditcard.csv` from Kaggle: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
and place it in the same folder as the notebook (`DATASET_PATH = "creditcard.csv"`).

Please cite the dataset authors: A. Dal Pozzolo, O. Caelen, R. A. Johnson and G. Bontempi, "Calibrating Probability with Undersampling for Unbalanced Classification," 2015.

## Run

```bash
pip install -r requirements.txt
jupyter notebook fraud_benchmark.ipynb
```

All outputs are written to `fraud_experiment_results/` (files `01_` to `17_`: environment, threadpool info, dataset summary, model configurations, results, confusion matrices, timing, test predictions, experiment manifest, figures, consistency checks).

Gradient Boosting training took about 530 s in the reported run, so allow roughly 10 minutes in total.

## Protocol

- Stratified 70/30 split, `random_state=42` (199,364 train / 85,443 test; 344 / 148 frauds)
- Time and Amount standardized with a scaler fitted on the training partition only
- SMOTE (`random_state=42`, library defaults) applied to the training partition only
- Precision, Recall and F1 at threshold 0.5; PR-AUC (average precision) and ROC-AUC from predicted probabilities
- Latency = `predict_proba` over the full 85,443-row test set (batch latency, not single-transaction latency)

## Results of the reported run (one split, one execution)

| Model | Precision | Recall | F1 | PR-AUC | ROC-AUC | Mean latency (ms) | Train (s) |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.0634 | 0.8784 | 0.1182 | 0.7088 | 0.9658 | 4.81 | 1.51 |
| Random Forest | 0.5700 | 0.7973 | 0.6648 | 0.7856 | 0.9682 | 70.13 | 26.62 |
| Gradient Boosting | 0.2918 | 0.8378 | 0.4328 | 0.7423 | 0.9542 | 141.40 | 529.91 |
| XGBoost | 0.7677 | 0.8041 | 0.7855 | 0.8219 | 0.9726 | 17.14 | 1.25 |
| LightGBM | 0.3436 | 0.8311 | 0.4862 | 0.7827 | 0.9645 | 57.45 | 1.39 |

Reported environment: Python 3.12.2, macOS arm64, 8 cores, 8 GB RAM. Timings depend on hardware and will differ on other machines; predictive metrics should be the same up to library-version differences.

## Notes

- The dataset contains 1,081 duplicate rows that were not removed before splitting.
- The leakage controls (scaler and SMOTE fitted on training data only) hold by construction of the code; the flags in `17_consistency_checks.json` for these are fixed values, not runtime tests.
- Results are from a single split and a single run; no hyperparameter tuning was performed.

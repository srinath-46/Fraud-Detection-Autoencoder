# Held-Out Evaluation & Model Comparison Report

- **Test Set Size:** `56,746` transactions (Normal: `56,651`, Fraud: `95`, Prevalence: `0.1674%`)
- **Autoencoder Threshold (Validation-Derived):** `mean_std` = `20.432504` (no test labels used for selection)

## Model Comparison Table

| Model | TP / Frauds | FP | FN | Precision | Recall | F1-Score | FPR | ROC-AUC | PR-AUC | Infer Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Autoencoder | 72/95 | 79 | 23 | 0.4768 | 0.7579 | 0.5854 | 0.0014 | 0.9420 | 0.5674 | 0.0496 |
| Isolation Forest | 39/95 | 311 | 56 | 0.1114 | 0.4105 | 0.1753 | 0.0055 | 0.9388 | 0.1054 | 0.7594 |
| One-Class SVM | 76/95 | 1,523 | 19 | 0.0475 | 0.8000 | 0.0897 | 0.0269 | 0.9327 | 0.2115 | 4.6479 |

## Validation-Derived Threshold Sensitivity (Autoencoder)

| Threshold Candidate | Value | TP / Frauds | FP | Precision | Recall | F1-Score | FPR |
|---|---:|---:|---:|---:|---:|---:|---:|
| percentile_95 | 3.166778 | 77/95 | 2,747 | 0.0273 | 0.8105 | 0.0528 | 0.0485 |
| percentile_97_5 | 4.563128 | 75/95 | 1,401 | 0.0508 | 0.7895 | 0.0955 | 0.0247 |
| percentile_99 | 7.163690 | 73/95 | 578 | 0.1121 | 0.7684 | 0.1957 | 0.0102 |
| percentile_99_5 | 10.505380 | 73/95 | 277 | 0.2086 | 0.7684 | 0.3281 | 0.0049 |
| mean_plus_2std | 13.954442 | 73/95 | 163 | 0.3093 | 0.7684 | 0.4411 | 0.0029 |
| mean_plus_3std | 20.432504 | 72/95 | 79 | 0.4768 | 0.7579 | 0.5854 | 0.0014 |
| iqr_3x | 3.517782 | 75/95 | 2,276 | 0.0319 | 0.7895 | 0.0613 | 0.0402 |

## False Positives & False Negatives Interpretation
- **False Positives (79 in Autoencoder):** Rare, legitimate transactions (e.g., unusual transaction amounts or atypical PCA combinations) whose reconstruction error exceeds the validation threshold. In operations, these are flagged as *Suspicious* or *Requires Investigation* for analyst triage rather than labelled definitively fraudulent.
- **False Negatives (23 in Autoencoder):** Fraudulent transactions whose feature profile stays close enough to normal manifold patterns that reconstruction error remains below the chosen threshold. Lowering the threshold (e.g., 97.5th or 95th validation percentile) increases Recall at the cost of higher False Positives.

## Model Trade-Offs
- **PyTorch Autoencoder:** Captures nonlinear feature correlations across all 30 dimensions, scales linearly during training (`O(N)`), provides feature-level reconstruction error explanations, and supports fast batched inference.
- **Isolation Forest:** Fast tree-ensemble isolation with low training time; less expressive on subtle nonlinear manifold deviations and lacks native feature-level reconstruction values.
- **One-Class SVM:** Learns a kernel boundary around normal data, but RBF kernel training scales super-linearly (`O(N^2)`–`O(N^3)`), requiring subsampling (`25,000` rows) on large datasets and slower inference.

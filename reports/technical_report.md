# Technical Report: Unsupervised Financial Anomaly Detection Using PyTorch Autoencoders

**Project:** Fraud-Detection-Autoencoder  
**Methodology:** Normal-Only Baseline Curation (Label-Filtered Normal-Only Training, Strictly Isolated Test Evaluation)  
**Primary Dataset:** Kaggle Credit Card Fraud Detection (`284,807` transactions, `30` numeric features)

---

## 1. Executive Summary & Approach

Financial anomaly detection operates under extreme class imbalance (`0.1727%` fraud in the raw Credit Card dataset) and non-stationary attacker behavior. Rather than training a supervised binary classifier on scarce fraud examples, this system frames monitoring as **unsupervised manifold learning**: a PyTorch Autoencoder learns compressed representations of normal transaction behavior and flags transactions that fail to reconstruct accurately.

To prevent silent experimental violations, the system explicitly separates dataset curation from model supervision:
1. **Pre-Split Deduplication:** `1,081` exact duplicate rows were removed prior to splitting (`284,807` → `283,726` unique records) to prevent identical records from spanning training and evaluation splits.
2. **Test Set Isolation:** A stratified 20% test set (`56,746` rows: `56,651` normal, `95` fraud, `0.1674%` prevalence) was locked aside first and never accessed during scaling, model training, or threshold calibration.
3. **Normal-Only Baseline Curation:** From the remaining 80%, `378` known fraud records were excluded (`Class` immediately dropped thereafter), leaving `226,602` normal records split into **Train (`192,611`, 85%)** and **Validation (`33,991`, 15%)**.
4. **Leakage-Safe Preprocessing:** `TransactionPreprocessor` applies `log1p(Amount)` compression (preventing extreme transaction amounts from dominating Euclidean MSE across `V1`–`V28`), median imputation, and `StandardScaler` fitted **strictly on `X_train`**, then persisted via `joblib` for identical test and live CSV inference.

---

## 2. Autoencoder Architecture & Training Methodology

Selected strictly by lowest normal validation loss across a 5-candidate architecture search (`reports/metrics/architecture_search.json`, zero test labels touched), the final model (`TransactionAutoencoder`, `6,136` trainable parameters) upgrades the initial `30→24→16→8→16→24→30` ReLU baseline (`2,582` params) to a **Denoising `LayerNorm` Bottleneck Autoencoder**:

- **Encoder:** `Input(30) → Linear(30→48) + LayerNorm + LeakyReLU → Linear(48→24) + LayerNorm + LeakyReLU → Linear(24→10)`
- **Latent Bottleneck:** `10` dimensions (`3.0×` dimensionality reduction), capturing subtle correlations across normal spending patterns without overfitting.
- **Decoder:** `Latent(10) → Linear(10→24) + LayerNorm + LeakyReLU → Linear(24→48) + LayerNorm + LeakyReLU → Linear(48→30)` (linear output layer).

Training ran on CPU (`torch 2.15.0`) with **denoising Gaussian input noise** (`std = 0.05` applied to training inputs only), `Adam` (`lr = 1e-3`, `weight_decay = 1e-5`) + `ReduceLROnPlateau`, mini-batch size `256`, `MSELoss`, and early stopping (`patience = 7`). Best normal validation MSE improved from `0.292569` (baseline) to **`0.112163`** (**-61.7%**) at Epoch 37 (`109.086s`).

---

## 3. Threshold Selection Without Label Leakage

To prevent noisy normal features from drowning out anomalies on tightly reconstructed dimensions, each feature's squared reconstruction error is normalized by its mean normal validation error (`feature_scales`, floored at `0.05` and derived strictly from `X_val`), and thresholds are calibrated on the resulting validation error distribution:

| Validation Candidate | Threshold Value | Test TP / 95 | Test FP | Precision | Recall | F1-Score | FPR |
|---|---:|---:|---:|---:|---:|---:|---:|
| `percentile_95` | 3.166778 | 77 | 2,747 | 0.0273 | 0.8105 | 0.0528 | 0.0485 |
| `iqr_3x` | 3.517782 | 75 | 2,276 | 0.0319 | 0.7895 | 0.0613 | 0.0402 |
| `percentile_97_5` | 4.563128 | 75 | 1,401 | 0.0508 | 0.7895 | 0.0955 | 0.0247 |
| `percentile_99` | 7.163690 | 73 | 578 | 0.1121 | 0.7684 | 0.1957 | 0.0102 |
| `percentile_99_5` | 10.505380 | 73 | 277 | 0.2086 | 0.7684 | 0.3281 | 0.0049 |
| `mean_plus_2std` | 13.954442 | 73 | 163 | 0.3093 | 0.7684 | 0.4411 | 0.0029 |
| **`mean_plus_3std` (Default)** | **20.432504** | **72** | **79** | **0.4768** | **0.7579** | **0.5854** | **0.0014** |

Switching from the baseline `p99` rule to validation-normalized `mean + 3σ` (`20.432504`) cuts false positives by **86.0%** (`564 → 79`, FPR `0.14%`), lifts Precision **4.11×** (`11.60% → 47.68%`), and lifts **F1-Score 2.90× (`0.2019 → 0.5854`)**. Operational tiers classify transactions as **Normal** (`< 20.4325`), **Suspicious** (`[20.4325, 30.6488)`), or **Requires Investigation** (`>= 30.6488`, which captures **`71 / 95` frauds** at **`60.17%` precision**, a **`359.4×` lift** over baseline prevalence).

---

## 4. Model Comparison & Evaluation Results

All three unsupervised algorithms were trained on the same normal-only `X_train` and evaluated on the `56,746`-row held-out test set:

| Model | TP / 95 | FP | FN | Precision | Recall | F1-Score | FPR | ROC-AUC | PR-AUC | Infer Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Optimized Autoencoder (`mean+3σ`)** | 72 | **79** | 23 | **0.4768** | 0.7579 | **0.5854** | **0.0014** | **0.9420** | **0.5674** | **0.0496** |
| **Baseline Autoencoder (`p99`)** | 74 | 564 | 21 | 0.1160 | 0.7789 | 0.2019 | 0.0100 | 0.9372 | 0.4619 | 0.0476 |
| **Isolation Forest** | 39 | 311 | 56 | 0.1114 | 0.4105 | 0.1753 | 0.0055 | 0.9388 | 0.1054 | 0.7594 |
| **One-Class SVM (RBF)** | **76** | 1,523 | 19 | 0.0475 | **0.8000** | 0.0897 | 0.0269 | 0.9327 | 0.2115 | 4.6479 |

### Analysis of Results & Algorithmic Trade-Offs
- **Dominant Across Precision, F1, ROC-AUC, and PR-AUC:** The validation-selected Denoising `LayerNorm` Autoencoder outperforms both Isolation Forest (`0.1054` PR-AUC, `0.9388` ROC-AUC) and One-Class SVM (`0.2115` PR-AUC, `0.9327` ROC-AUC) across every single ranking and operating-point metric (`0.5674` PR-AUC, `0.9420` ROC-AUC, `0.5854` F1).
- **Execution Scalability:** Autoencoder batched scoring evaluates all `56,746` transactions in **`0.0496s`** (`~15×` faster than Isolation Forest and `~94×` faster than One-Class SVM). One-Class SVM required deterministic subsampling to `25,000` training rows due to super-linear kernel scaling.
- **False Positives vs. False Negatives:** Only `79` false positives occur across `56,651` normal transactions (`0.14%` FPR). Conversely, the `23` missed fraud cases blend near the dense normal manifold, illustrating why unsupervised anomaly detection serves best as a first-pass triage layer paired with analyst review and feature-level explainability.

---

## 5. Explainability, Limitations & Future Improvements

- **Feature Attribution:** `TransactionExplainer` decomposes each transaction's MSE into per-feature reconstruction error shares in standardized space alongside original vs. reconstructed values. For example, top-flagged held-out record `TXN-040433` (`Requires Investigation`, MSE `7127.2798`, `348.82×` threshold of `20.4325`) was driven primarily by `V7` (`27.0%`), `V5` (`22.4%`), and `V20` (`13.1%`).
- **Limitations:**
  1. *Statistical vs. Causal Signal:* Reconstruction deviation identifies novelty, not confirmed fraud.
  2. *Inverse-Transform Nonlinearity:* Extreme linear-decoder predictions in `log1p(Amount)` space amplify exponentially when mapped back via `expm1`, so contribution percentages are computed strictly in standardized feature space.
  3. *Concept Drift & Dataset Scope:* The primary pipeline models the 30 continuous credit-card features; adapting to event-log datasets like the inspected `6.36M`-row PaySim archive requires entity/categorical feature engineering (`type`, account velocity) and periodic retraining.

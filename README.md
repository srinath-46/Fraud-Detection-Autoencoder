# Fraud Detection Using Unsupervised Autoencoders

An end-to-end, reproducible financial transaction anomaly detection system built with **PyTorch**, **Scikit-learn**, **Plotly**, and **Streamlit**. The system learns normal transaction behavior exclusively from normal transactions, flags statistically unusual activity (*Normal*, *Suspicious*, *Requires Investigation*), compares against **Isolation Forest** and **One-Class SVM**, provides feature-level reconstruction explanations, and serves an interactive dark-navy monitoring console with label-free CSV scoring.

---

## 1. Project Overview

Financial payment streams are heavily imbalanced: fraudulent activity typically represents less than 0.2% of all transactions, and fraud patterns evolve continuously. Supervised classifiers struggle when novel attack patterns emerge or when confirmed labels arrive weeks after settlement.

This project implements an unsupervised reconstruction-based anomaly detector using a **PyTorch Autoencoder**. Transactions that conform to learned normal patterns reconstruct with low Mean Squared Error (MSE), while unusual transactions produce elevated reconstruction error and are routed for analyst review.

> **Terminology & Operational Boundary:** This system flags statistical anomalies relative to learned normal behavior (*Normal*, *Suspicious*, *Requires Investigation*). High reconstruction error does not prove fraudulent intent.

---

## 2. Problem Statement

Given high-dimensional tabular payment transactions (`Time`, `V1`–`V28`, `Amount`), build a leakage-free anomaly detection pipeline that:
- Learns normal transaction manifolds without using fraud labels (`Class`) as model inputs or training targets.
- Derives statistically defensible detection thresholds without touching test labels.
- Explains *which* features drove each anomaly flag.
- Compares neural reconstruction against classical unsupervised baselines on an isolated held-out test set.

---

## 3. Objectives

- Train a PyTorch Autoencoder strictly on curated normal transactions (normal-only baseline curation).
- Prevent data leakage by deduplicating prior to splitting and fitting all preprocessing (`log1p(Amount)`, median imputation, `StandardScaler`) on training data only.
- Derive anomaly thresholds strictly from normal validation reconstruction errors (`validation mean + 3*std` primary, alongside `p95`, `p97.5`, `p99`, `p99.5`, `mean + 2*std`, and `IQR`).
- Benchmark against Scikit-learn **Isolation Forest** and **One-Class SVM** on Precision, Recall, F1-score, FPR, ROC-AUC, PR-AUC, and runtime.
- Deliver transaction-level feature attribution and a 4-workspace interactive Streamlit monitoring console ([dashboard/app.py](dashboard/app.py)) supporting live label-free `.csv` and `.csv.zip` scoring (both the pre-trained Credit Card model and universal any-schema adaptive scoring via [src/preprocessing/universal.py](src/preprocessing/universal.py)).

---

## 4. System Architecture

```text
Raw CSV / ZIP
   │
   ▼
Data Loader & Schema Validator (src/data/loader.py, eda.py)
   │
   ▼
Deduplication & Normal-Only Split (src/preprocessing/pipeline.py)
   ├── Train Normal Only (192,611) ──► Fit Imputer + StandardScaler ──► preprocessor.joblib
   ├── Val Normal Only   (33,991)  ──► Transform Only (Leakage-Free)
   └── Held-Out Test     (56,746)  ──► Transform Only (56,651 Normal + 95 Fraud; isolated)
   │
   ▼
PyTorch Autoencoder (src/models/autoencoder.py, src/training/trainer.py)
   │ & Baselines: Isolation Forest, One-Class SVM (src/models/comparison.py)
   ▼
Validation-Derived Threshold Engine (src/detection/engine.py)
   │ Normal (< T) | Suspicious [T, 1.5T) | Requires Investigation (>= 1.5T)
   ▼
Held-Out Evaluation & Per-Feature Explainer (src/evaluation/, src/explainability/)
   │
   ▼
Streamlit Monitoring Console & Label-Free CSV / ZIP Scoring (dashboard/app.py)
```

### Project Structure

```text
Fraud-Detection-Autoencoder/
├── config.yaml                       # Pipeline, model, threshold, and dataset paths
├── requirements.txt                  # Python dependencies
├── run.py                            # CLI entrypoint (--stage eda..dashboard)
├── dashboard/
│   ├── app.py                        # Streamlit single-shell console entrypoint
│   ├── components/                   # Shared data loader & dark-navy CSS/KPI styles
│   └── views/                        # 4 workspace views:
│       ├── transactions.py           #   - Transactions log & KPIs
│       ├── anomaly_explorer.py       #   - Error distributions & per-feature explainability
│       ├── benchmarks.py             #   - Held-out evaluation & threshold sensitivity
│       └── csv_scoring.py            #   - Batch CSV / ZIP scoring (Credit Card + Universal)
├── src/
│   ├── data/                         # Loader, schema validator & dual-dataset EDA
│   ├── preprocessing/                # Leakage-safe Credit Card pipeline + universal.py
│   ├── models/                       # PyTorch TransactionAutoencoder + IF / OC-SVM baselines
│   ├── training/                     # Denoising training loop & early stopping
│   ├── detection/                    # Validation-derived threshold calibration & scoring
│   ├── evaluation/                   # Held-out metrics, reports & evaluation plots
│   ├── explainability/               # Standardized per-feature error attribution
│   └── utils/                        # YAML config loading & deterministic seeding
├── models/                           # Saved PyTorch checkpoint, threshold JSON & baselines
├── reports/                          # EDA, technical, evaluation & benchmark reports + figures/
└── tests/                            # 12 pytest modules (36 unit & integration tests)
```

---

## 5. Technology Stack

Verified against [requirements.txt](requirements.txt) in the project `.venv`:
- **Deep Learning:** PyTorch (`2.15.0+cpu`)
- **Classical ML & Preprocessing:** Scikit-learn (`1.9.1`), Joblib (`1.6.0`)
- **Data Processing:** Pandas (`3.1.2`), NumPy (`2.5.5`)
- **Visualization & Dashboard:** Streamlit (`1.68.0`), Plotly (`7.2.0`), Matplotlib (`3.11.2`), Seaborn (`0.13.2`)
- **Testing & Config:** Pytest (`9.2.0`), PyYAML (`6.0.4`)

---

## 6. Dataset Information

### Primary Modeling Dataset (`creditcard.csv.zip`)
- **Dimensions:** `284,807` raw rows × `31` columns (`Time`, `V1`–`V28` PCA components, `Amount`, `Class`), `0` missing values.
- **Class Imbalance:** `284,315` Normal (`0`) vs. `492` Fraud (`1`) — `0.1727%` fraud prevalence (`577.88:1` ratio).
- **Deduplication & Split (`normal_only_train_curated`):**
  - Removed `1,081` exact duplicates (`283,726` unique rows remaining).
  - **Held-Out Test Set (20% stratified):** `56,746` rows (`56,651` Normal, `95` Fraud; `0.1674%` prevalence).
  - **Dev Normal Pool:** `378` known fraud rows excluded from dev pool; `Class` immediately dropped. Split **85% Train (`192,611`) / 15% Validation (`33,991`)**, strictly normal-only.

### Secondary Dataset Inspected in EDA (`PS_20174392719_1491204439457_log.csv.zip`)
- **Dimensions:** `6,362,620` rows × `11` columns (`step`, `type`, `amount`, `nameOrig`, `oldbalanceOrg`, `newbalanceOrig`, `nameDest`, `oldbalanceDest`, `newbalanceDest`, `isFraud`, `isFlaggedFraud`), `0` missing values, `0` duplicates.
- **Class Imbalance:** `6,354,407` Normal vs. `8,213` Fraud (`0.1291%`), concentrated strictly in `CASH_OUT` (`4,116`) and `TRANSFER` (`4,097`). Documented in [reports/eda_report.md](reports/eda_report.md).

---

## 7. Autoencoder Architecture

Implemented in [src/models/autoencoder.py](src/models/autoencoder.py) (`6,136` trainable parameters, selected strictly on normal-only validation loss across 5 candidates in [reports/metrics/architecture_search.json](reports/metrics/architecture_search.json)):

```text
Input (30) ──► Linear(30→48) + LayerNorm + LeakyReLU ──► Linear(48→24) + LayerNorm + LeakyReLU ──► Latent Bottleneck (10)
   ──► Linear(10→24) + LayerNorm + LeakyReLU ──► Linear(24→48) + LayerNorm + LeakyReLU ──► Linear Output (48→30)
```

- **Preprocessing:** `log1p(Amount)` compression + median imputation + `StandardScaler` fitted strictly on `X_train`.
- **Latent Compression:** `30` features compressed to a `10`-dimensional bottleneck (`3.0×` compression ratio).

---

## 8. Training Methodology

- **Normal-Only Baseline Curation Disclosure:** `Class` was used *only* during dataset partitioning to remove known fraud from the training and validation splits. `Class` was never passed as an input feature, reconstruction target, scaling input, or threshold-tuning signal.
- **Optimization:** Implemented in [src/training/trainer.py](src/training/trainer.py) as a Denoising Autoencoder (`input_noise_std=0.05`), `Adam` (`lr=0.001`, `weight_decay=1e-5`) with `ReduceLROnPlateau`, `MSELoss`, mini-batch size `256`, early stopping (`patience=7`), and best-checkpoint persistence ([models/autoencoder/best_autoencoder.pt](models/autoencoder/best_autoencoder.pt)).
- **Observed Convergence (CPU, `109.086s`, [reports/metrics/autoencoder_training_history.json](reports/metrics/autoencoder_training_history.json)):**
  - Best validation checkpoint (Epoch 37 of 40): `best_val_loss = 0.112163` (down **61.7%** from `0.292569` on the initial 2,582-parameter ReLU baseline).

---

## 9. Threshold Selection

Thresholds are calibrated exclusively from normal validation (`X_val`, `33,991` rows) validation-variance-normalized MSE errors ([models/autoencoder/threshold_config.json](models/autoencoder/threshold_config.json)):

- **Primary Threshold (`mean + 3*std`):** `20.432504`
- **Investigation Cutoff (`1.5× threshold`):** `30.648756`
- **Status Classification:**
  - `Normal`: `error < 20.432504`
  - `Suspicious`: `20.432504 <= error < 30.648756`
  - `Requires Investigation`: `error >= 30.648756`

---

## 10. Model Comparison

All three unsupervised models were trained strictly on normal-only `X_train` (`One-Class SVM` deterministically subsampled to `25,000` normal rows due to kernel scaling):

| Model | Train Samples | Train Time (s) | Infer Time (s) | TP / Frauds | FP | Precision | Recall | F1-Score | FPR | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Optimized Autoencoder (`mean+3σ`)** | 192,611 | 109.086 | **0.0496** | 72 / 95 | **79** | **0.4768** | 0.7579 | **0.5854** | **0.0014** | **0.9420** | **0.5674** |
| **Baseline Autoencoder (`p99`)** | 192,611 | 101.419 | 0.0476 | 74 / 95 | 564 | 0.1160 | 0.7789 | 0.2019 | 0.0100 | 0.9372 | 0.4619 |
| **Isolation Forest** | 192,611 | 2.012 | 0.7594 | 39 / 95 | 311 | 0.1114 | 0.4105 | 0.1753 | 0.0055 | 0.9388 | 0.1054 |
| **One-Class SVM** | 25,000 | 0.902 | 4.6479 | **76 / 95** | 1,523 | 0.0475 | **0.8000** | 0.0897 | 0.0269 | 0.9327 | 0.2115 |

---

## 11. Evaluation Results

Evaluated once on the isolated held-out test set (`56,746` rows: `56,651` Normal, `95` Fraud):
- **All-Around Best Unsupervised Detector:** The validation-selected Denoising `LayerNorm` Autoencoder (`[48, 24] → 10 → [24, 48]`) + `mean + 3σ` cut false positives by **86.0%** (`564 → 79`, FPR `0.14%`), lifted Precision **4.11×** (`11.60% → 47.68%`), lifted **F1-Score 2.90× (`0.2019 → 0.5854`)**, and achieved the highest **ROC-AUC (`0.9420`)** and **PR-AUC (`0.5674`)** across all models.
- **Tiered Alert Concentration:** The `Requires Investigation` tier (`118` alerts, just `0.21%` of traffic) captures **`71 / 95` frauds** with **`60.17%` precision** (**`359.4×` lift** over the `0.1674%` base rate).
- **Inference Throughput:** Autoencoder batch scoring finishes in **`0.0496s`** (~15× faster than Isolation Forest, ~94× faster than One-Class SVM). Full details are recorded in [reports/evaluation_report.md](reports/evaluation_report.md), [reports/technical_report.md](reports/technical_report.md), and [reports/metrics/evaluation_summary.json](reports/metrics/evaluation_summary.json).

---

## 12. Visual Results & Dashboard

Generated evaluation and training visuals live in [reports/figures/](reports/figures/):
- [Training & Validation Loss Curve](reports/figures/autoencoder_training_curve.png)
- [Confusion Matrices](reports/figures/eval_confusion_matrices.png)
- [ROC Curves](reports/figures/eval_roc_curves.png)
- [Precision-Recall Curves](reports/figures/eval_precision_recall_curves.png)
- [Reconstruction Error Distribution](reports/figures/eval_reconstruction_error_dist.png)
- [Threshold Sensitivity Analysis](reports/figures/eval_threshold_analysis.png)
- [Model Comparison](reports/figures/eval_model_comparison.png)

The Streamlit console ([dashboard/app.py](dashboard/app.py), backed by modular views in `dashboard/views/`) provides 4 dark-navy workspaces:
- **Transactions** ([dashboard/views/transactions.py](dashboard/views/transactions.py)): KPI overview and filterable held-out transaction log.
- **Anomaly Explorer** ([dashboard/views/anomaly_explorer.py](dashboard/views/anomaly_explorer.py)): Log-scale reconstruction error distributions and per-transaction feature attribution.
- **Model Benchmarks** ([dashboard/views/benchmarks.py](dashboard/views/benchmarks.py)): Side-by-side held-out comparison and validation threshold sensitivity curves.
- **Score CSV** ([dashboard/views/csv_scoring.py](dashboard/views/csv_scoring.py)): Label-free batch `.csv` and `.csv.zip` scoring supporting both the pre-trained Credit Card Autoencoder and universal any-schema adaptive scoring ([src/preprocessing/universal.py](src/preprocessing/universal.py); cross-dataset benchmarks in [reports/multi_dataset_benchmark.md](reports/multi_dataset_benchmark.md)).

---

## 13. Installation Instructions (Windows)

```powershell
git clone <your-repo-url>
cd Fraud-Detection-Autoencoder
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Update `datasets.primary.path` (and optionally `datasets.secondary.path` for PaySim EDA) in [config.yaml](config.yaml) to point to your local `.csv` or `.csv.zip` archives, then review [requirements.txt](requirements.txt) if customizing the environment.

---

## 14. Execution Instructions

Run the pipeline stages sequentially via [run.py](run.py) (accepts `--config config.yaml`) or launch the dashboard directly:

```powershell
# 1. Exploratory Data Analysis
.\.venv\Scripts\python.exe run.py --stage eda

# 2. Deduplication, Normal-Only Splitting & Leakage-Safe Preprocessing
.\.venv\Scripts\python.exe run.py --stage preprocess

# 3. Train PyTorch Autoencoder (Normal-Only)
.\.venv\Scripts\python.exe run.py --stage train

# 4. Calibrate Validation-Derived Thresholds
.\.venv\Scripts\python.exe run.py --stage calibrate

# 5. Train Isolation Forest & One-Class SVM Baselines
.\.venv\Scripts\python.exe run.py --stage baselines

# 6. Held-Out Test Evaluation & Comparison Reports
.\.venv\Scripts\python.exe run.py --stage evaluate

# 7. Launch Interactive Streamlit Dashboard (or: .\.venv\Scripts\streamlit.exe run dashboard/app.py)
.\.venv\Scripts\python.exe run.py --stage dashboard

# Run Automated Test Suite (36 tests across 12 modules)
.\.venv\Scripts\python.exe -m pytest -v
```

---

## 15. Limitations & Future Improvements

- **Non-Causal Flagging:** High reconstruction error measures statistical deviation from normal baselines; legitimate outlier spending (e.g., `TXN-040433` with `Amount = 25,691.16`) still requires human investigation.
- **Normal-Only Baseline Curation (`normal_only_train_curated`):** Using `Class == 0` for training-set curation assumes historical clean labels are available for baseline construction; production deployment on raw unlabeled streams would tolerate slight contamination (~0.17%).
- **Linear Decoder Extrapolation on `log1p(Amount)`:** Inverting extreme out-of-distribution decoder outputs via `expm1` can amplify dollar-scale discrepancies, so feature attribution rankings use standardized-space MSE contributions.
- **Future Work:** Variational Autoencoders (VAE) or Adversarial Autoencoders, rolling time-window retraining to handle concept drift, and extending the dual-schema pipeline to transaction-graph features like the PaySim dataset.

# Multi-Dataset Unsupervised Benchmark Report

All datasets below were tested using the **Upgraded Universal Unsupervised Autoencoder** (`src/preprocessing/universal.py`: cyclical time, Haversine geo-distance, PaySim balance consistency & drain ratios, unsupervised entity/category behavioral z-scores, one-hot encoding, Huber `SmoothL1` denoising training, and MAD/percentile thresholding) with **all label columns removed prior to training**.

## Results Summary (9 Downloaded Public Datasets + Local Benchmarks)

| # | Dataset Name | Source | Rows | Pos Rate | Features | Caught / Total | FP | Precision | Recall | F1 | ROC-AUC | PR-AUC | Time (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **Credit Card Fraud Subset** | [GitHub: rashida048/Datasets](https://raw.githubusercontent.com/rashida048/Datasets/master/fraud_data.csv) | 21,693 | 1.64% | 29 | 40 / 356 | 195 | 0.170 | 0.112 | 0.135 | **0.910** | 0.155 | 6.59 |
| 2 | **PaySim Mobile Money Slice** | [GitHub: OmamaImran/Fraud.csv](https://raw.githubusercontent.com/OmamaImran/Transaction-Fraud-Detection-Model/master/Fraud.csv) | 1,048,575 | 0.11% | 17 | **986 / 1,142** | 8,649 | 0.102 | **0.863** | 0.183 | **0.986** | 0.061 | 17.13 |
| 3 | **Credit Card Applications** | [GitHub: sharmaroshan](https://raw.githubusercontent.com/sharmaroshan/Credit-Card-Fraud-Detection/master/Credit_Card_Applications.csv) | 690 | 44.49% | 14 | 6 / 307 | 0 | **1.000** | 0.020 | 0.038 | 0.651 | 0.561 | 0.33 |
| 4 | **Mammography Outlier Benchmark** | [OpenML ID 310](https://www.openml.org/d/310) | 11,183 | 2.32% | 6 | 43 / 260 | 82 | **0.344** | 0.165 | 0.223 | **0.834** | **0.190** | 1.79 |
| 5 | **Thyroid-ANN Medical Anomaly** | [OpenML ID 40497](https://www.openml.org/d/40497) | 3,772 | 7.53% | 21 | 1 / 284 | 49 | 0.020 | 0.004 | 0.006 | 0.648 | 0.099 | 0.71 |
| 6 | **Banknote Forgery Detection** | [OpenML ID 1462](https://www.openml.org/d/1462) | 1,372 | 44.46% | 4 | 19 / 610 | 0 | **1.000** | 0.031 | 0.060 | 0.587 | 0.574 | 0.41 |
| 7 | **German Credit Risk (`credit-g`)** | [OpenML ID 31](https://www.openml.org/d/31) | 1,000 | 30.00% | 20 | 2 / 300 | 9 | 0.182 | 0.007 | 0.013 | 0.542 | 0.326 | 0.38 |
| 8 | **Taiwan Credit Default** | [OpenML ID 42477](https://www.openml.org/d/42477) | 30,000 | 22.12% | 23 | 48 / 6,636 | 338 | 0.124 | 0.007 | 0.014 | 0.517 | 0.213 | 5.07 |
| 9 | **KDDCup99 Intrusion (5% mix)** | [OpenML ID 1113](https://www.openml.org/d/1113) | 102,277 | 4.89% | 37 | 33 / 5,000 | 934 | 0.034 | 0.007 | 0.011 | 0.313 | 0.044 | 10.12 |
| *Ref A* | *Kaggle Credit Card (Primary Held-Out)* | Local (`creditcard.csv.zip`) | 56,746 | 0.17% | 30 | **72 / 95** | **156** | **0.316** | **0.758** | **0.446** | **0.930** | **0.438** | 0.05 |
| *Ref B* | *Sparkov `fraudTest` (Local)* | Local (`fraudTest.csv.zip`) | 555,719 | 0.39% | 15 | **405 / 2,145** | **4,951** | 0.076 | 0.189 | **0.108** | **0.797** | **0.104** | 14.53 |

## Before vs. After Universal Upgrade Highlights
- **PaySim (`1.04M` rows):** ROC-AUC `0.952 → 0.986`, Recall `65.8% → 86.3%` (`986 / 1,142` caught), False Positives cut `-52.4%` (`18,176 → 8,649`), F1 `0.075 → 0.183` (**2.44×**).
- **Sparkov `fraudTest.csv.zip` (`555k` rows):** ROC-AUC `0.759 → 0.797`, PR-AUC `0.065 → 0.104` (`+59%`), False Positives cut `-57.0%` (`11,515 → 4,951`), F1 `0.054 → 0.108` (**2.0×**).
- **Mammography (`OpenML ID 310`):** Precision `0.275 → 0.344`, PR-AUC `0.169 → 0.190`, False Positives cut `-54.2%` (`179 → 82`).

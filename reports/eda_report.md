# Exploratory Data Analysis (EDA) Report

Generated automatically during exploratory data analysis without model training or label leakage.

## Dataset: `creditcard`
- **Source Path:** `C:\Users\lsrin\Downloads\creditcard.csv.zip`
- **Format & Size:** `zip` | Compressed: `69.1557 MB` | Uncompressed: `150.8288 MB`
- **Shape:** `284,807` rows × `31` columns
- **Target Label Column:** `Class`
- **Schema Validation:** `PASSED`
- **Missing Values:** `0`
- **Duplicate Rows:** `1,081`
- **Class Balance:** Normal (`0`): `284,315` | Fraud (`1`): `492` (`0.1727%`, ratio `577.88:1`)
- **Duplicates by Class:** Normal duplicates: `1,062`, Fraud duplicates: `19`
- **Transaction Amount Summary:**
  - *Normal:* mean=`88.291`, median=`22.0`, p95=`364.409`, max=`25691.16`
  - *Fraud:* mean=`122.2113`, median=`9.25`, p95=`640.905`, max=`2125.87`

## Dataset: `paysim`
- **Source Path:** `C:\Users\lsrin\Downloads\PS_20174392719_1491204439457_log.csv.zip`
- **Format & Size:** `zip` | Compressed: `186.3856 MB` | Uncompressed: `493.5348 MB`
- **Shape:** `6,362,620` rows × `11` columns
- **Target Label Column:** `isFraud`
- **Schema Validation:** `PASSED`
- **Missing Values:** `0`
- **Duplicate Rows:** `0`
- **Class Balance:** Normal (`0`): `6,354,407` | Fraud (`1`): `8,213` (`0.1291%`, ratio `773.7:1`)
- **Transaction Amount Summary:**
  - *Normal:* mean=`178197.0417`, median=`74684.72`, p95=`515610.423`, max=`92445516.64`
  - *Fraud:* mean=`1467967.2991`, median=`441423.44`, p95=`8006429.04`, max=`10000000.0`
- **Transaction Type Breakdown (PaySim):**
  - `CASH_IN`: total=`1,399,284`, normal=`1,399,284`, fraud=`0`
  - `CASH_OUT`: total=`2,237,500`, normal=`2,233,384`, fraud=`4,116`
  - `DEBIT`: total=`41,432`, normal=`41,432`, fraud=`0`
  - `PAYMENT`: total=`2,151,495`, normal=`2,151,495`, fraud=`0`
  - `TRANSFER`: total=`532,909`, normal=`528,812`, fraud=`4,097`

## Experimental Design & Preprocessing Recommendations
- **Primary Modeling Dataset (`creditcard`):** 30 continuous numerical features (`Time`, `V1`–`V28`, `Amount`), 0 missing values, ideally suited for an MSE Reconstruction Autoencoder + Isolation Forest + One-Class SVM.
- **Secondary Dataset (`paysim`):** 6.36M mobile-money event logs with mixed categorical/identifier columns (`type`, `nameOrig`, `nameDest`) and fraud concentrated strictly in `TRANSFER` and `CASH_OUT` types. Can be preserved as a documented secondary benchmark or separate experiment if desired.
- **Duplicate Handling Note:** `creditcard` contains duplicate rows—we keep test leakage at zero by deduplicating prior to splitting (and explicitly testing and reporting duplicate removal during preprocessing).

## Generated Figures
- `reports/figures/eda_creditcard_class_distribution.png`
- `reports/figures/eda_creditcard_amount_distribution.png`
- `reports/figures/eda_creditcard_time_distribution.png`
- `reports/figures/eda_paysim_type_distribution.png`

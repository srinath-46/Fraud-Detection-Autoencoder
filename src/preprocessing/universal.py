"""Universal any-schema unsupervised feature extractor and adaptive Autoencoder pipeline."""

from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple
import zipfile

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.detection.engine import (
    AnomalyDetectionEngine,
    compute_reconstruction_outputs,
)
from src.evaluation.evaluator import compute_classification_metrics
from src.explainability.explainer import TransactionExplainer
from src.models.autoencoder import TransactionAutoencoder
from src.preprocessing.pipeline import TransactionPreprocessor
from src.utils.config import set_global_seed


KNOWN_LABEL_COLUMNS = ("Class", "isFraud", "is_fraud", "fraud", "label", "target")
KNOWN_ID_OR_PII_COLUMNS = (
    "Unnamed: 0",
    "TransactionID",
    "transaction_id",
    "CustomerID",
    "customer_id",
    "trans_num",
    "cc_num",
    "first",
    "last",
    "street",
    "dob",
    "nameOrig",
    "nameDest",
    "isFlaggedFraud",
)


def detect_label_column(df: pd.DataFrame) -> Optional[str]:
    """Detect a binary ground-truth label column solely for optional held-out test reporting."""
    col_map = {c.lower(): c for c in df.columns}
    for cand in KNOWN_LABEL_COLUMNS:
        if cand.lower() in col_map:
            col = col_map[cand.lower()]
            vals = set(df[col].dropna().unique().tolist())
            if vals.issubset({0, 1, False, True}) and len(vals) >= 1:
                return col
    return None


def load_uploaded_csv_or_zip(file_obj: Any, filename: str) -> pd.DataFrame:
    """Load an uploaded .csv or single-CSV .zip buffer into a DataFrame."""
    if filename.lower().endswith(".zip"):
        with zipfile.ZipFile(file_obj) as zf:
            csv_members = [
                m for m in zf.infolist() if not m.is_dir() and m.filename.lower().endswith(".csv")
            ]
            if len(csv_members) != 1:
                raise ValueError(
                    f"Expected exactly 1 CSV inside '{filename}', found {len(csv_members)}."
                )
            with zf.open(csv_members[0]) as stream:
                df = pd.read_csv(stream)
    else:
        df = pd.read_csv(file_obj)

    if df.empty:
        raise ValueError("Uploaded dataset contains zero rows.")
    return df


def _haversine_km(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    r = 6371.0
    p1 = np.radians(lat1)
    p2 = np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def extract_universal_numeric_features(
    raw_df: pd.DataFrame,
    exclude_columns: Sequence[str] = (),
) -> Tuple[pd.DataFrame, List[str]]:
    """Extract clean numeric + domain-engineered features from any transaction CSV.

    Never reads label columns. Derives:
    - Cyclical hour/day-of-week from datetime strings or numeric step columns
    - Geo-distance (Haversine) if cardholder & merchant coordinates exist
    - Balance consistency & drain ratios if PaySim-style balance columns exist
    - Unsupervised entity-level behavioral z-scores (amount vs card/account history)
    - One-hot encoding for low-cardinality categories (<= 12 values) and frequency encoding
      for medium-cardinality categories (<= 60 values)
    - log1p compression for heavy-tailed monetary/population fields
    """
    excluded = {
        c.lower()
        for c in list(KNOWN_LABEL_COLUMNS) + list(KNOWN_ID_OR_PII_COLUMNS) + list(exclude_columns)
    }
    cols_lower = {c.lower(): c for c in raw_df.columns}
    feat_dict: Dict[str, np.ndarray] = {}

    amt_col = next(
        (cols_lower[k] for k in ("amt", "amount", "transaction_amount", "tx_amount") if k in cols_lower),
        None,
    )

    # 1. Datetime feature extraction
    unix_ts: Optional[np.ndarray] = None
    if "unix_time" in cols_lower and pd.api.types.is_numeric_dtype(raw_df[cols_lower["unix_time"]]):
        unix_ts = pd.to_numeric(raw_df[cols_lower["unix_time"]], errors="coerce").to_numpy(dtype=np.float64)

    for col in raw_df.columns:
        if col.lower() in excluded:
            continue
        if any(tok in col.lower() for tok in ("date", "time")) and not pd.api.types.is_numeric_dtype(
            raw_df[col]
        ):
            parsed = pd.to_datetime(raw_df[col], errors="coerce")
            if parsed.notna().mean() > 0.8:
                hours = (
                    parsed.dt.hour.fillna(0).to_numpy(dtype=np.float64)
                    + parsed.dt.minute.fillna(0).to_numpy(dtype=np.float64) / 60.0
                )
                dow = parsed.dt.day_of_week.fillna(0).to_numpy(dtype=np.float64)
                feat_dict[f"{col}_hour_sin"] = np.sin(2.0 * np.pi * hours / 24.0)
                feat_dict[f"{col}_hour_cos"] = np.cos(2.0 * np.pi * hours / 24.0)
                feat_dict[f"{col}_dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
                feat_dict[f"{col}_dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
                if unix_ts is None:
                    unix_ts = (parsed.astype("int64") // 10**9).to_numpy(dtype=np.float64)
                excluded.add(col.lower())

    # Cyclical time-of-day if hourly `step` column exists (PaySim)
    if "step" in cols_lower and pd.api.types.is_numeric_dtype(raw_df[cols_lower["step"]]):
        step_vals = pd.to_numeric(raw_df[cols_lower["step"]], errors="coerce").fillna(0).to_numpy(dtype=np.float64)
        feat_dict["step_hour_sin"] = np.sin(2.0 * np.pi * (step_vals % 24.0) / 24.0)
        feat_dict["step_hour_cos"] = np.cos(2.0 * np.pi * (step_vals % 24.0) / 24.0)

    # 2. Geo distance if cardholder + merchant coordinates exist (drop raw residence coords/zip)
    if all(k in cols_lower for k in ("lat", "long", "merch_lat", "merch_long")):
        dist = _haversine_km(
            pd.to_numeric(raw_df[cols_lower["lat"]], errors="coerce").to_numpy(dtype=np.float64),
            pd.to_numeric(raw_df[cols_lower["long"]], errors="coerce").to_numpy(dtype=np.float64),
            pd.to_numeric(raw_df[cols_lower["merch_lat"]], errors="coerce").to_numpy(dtype=np.float64),
            pd.to_numeric(raw_df[cols_lower["merch_long"]], errors="coerce").to_numpy(dtype=np.float64),
        )
        feat_dict["geo_distance_log1p"] = np.log1p(np.clip(dist, 0.0, None))
        for geo_col in ("lat", "long", "merch_lat", "merch_long", "zip"):
            if geo_col in cols_lower:
                excluded.add(geo_col)

    if any(k.endswith("_hour_sin") for k in feat_dict) and "unix_time" in cols_lower:
        excluded.add("unix_time")

    # 3. PaySim-style balance consistency & account-drain ratios
    if all(k in cols_lower for k in ("oldbalanceorg", "newbalanceorig")) and amt_col:
        amt = pd.to_numeric(raw_df[amt_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        old_o = pd.to_numeric(raw_df[cols_lower["oldbalanceorg"]], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        new_o = pd.to_numeric(raw_df[cols_lower["newbalanceorig"]], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        feat_dict["orig_balance_error_log1p"] = np.sign((old_o - amt) - new_o) * np.log1p(np.abs((old_o - amt) - new_o))
        feat_dict["amt_to_orig_bal_ratio"] = np.clip(amt / np.maximum(old_o, 1.0), 0.0, 50.0)
        feat_dict["orig_account_emptied"] = ((old_o > 0) & (new_o == 0) & (amt > 0)).astype(np.float64)

    if all(k in cols_lower for k in ("oldbalancedest", "newbalancedest")) and amt_col:
        amt = pd.to_numeric(raw_df[amt_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        old_d = pd.to_numeric(raw_df[cols_lower["oldbalancedest"]], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        new_d = pd.to_numeric(raw_df[cols_lower["newbalancedest"]], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        feat_dict["dest_balance_error_log1p"] = np.sign((old_d + amt) - new_d) * np.log1p(np.abs((old_d + amt) - new_d))

    # 4. Unsupervised entity-level behavioral signals (card/account history without labels)
    entity_col = next(
        (cols_lower[k] for k in ("cc_num", "nameorig", "customerid", "customer_id", "account_id") if k in cols_lower),
        None,
    )
    if entity_col and amt_col:
        amt_vals = np.log1p(
            np.clip(pd.to_numeric(raw_df[amt_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64), 0.0, None)
        )
        ent_series = raw_df[entity_col].astype(str)
        tmp_ent = pd.DataFrame({"ent": ent_series, "amt": amt_vals})
        ent_grp = tmp_ent.groupby("ent")["amt"]
        ent_cnt = ent_grp.transform("count").to_numpy(dtype=np.float64)
        # Only compute card z-score when entity appears multiple times
        ent_mean = ent_grp.transform("mean").to_numpy(dtype=np.float64)
        ent_std = ent_grp.transform("std").fillna(0.0).to_numpy(dtype=np.float64)
        valid_ent = (ent_cnt >= 3) & (ent_std > 1e-4)
        card_z = np.where(valid_ent, (amt_vals - ent_mean) / np.maximum(ent_std, 1e-4), 0.0)
        feat_dict["entity_amt_z"] = np.clip(card_z, -10.0, 10.0)
        feat_dict["entity_tx_freq_log1p"] = np.log1p(ent_cnt)

        if unix_ts is not None:
            tmp_t = pd.DataFrame({"ent": ent_series, "ts": unix_ts, "_idx": np.arange(len(raw_df))})
            tmp_t = tmp_t.sort_values(["ent", "ts"])
            diffs = tmp_t.groupby("ent")["ts"].diff().fillna(86400.0).clip(lower=0.0)
            tmp_t["dt_log1p"] = np.log1p(diffs)
            feat_dict["entity_time_since_prev_log1p"] = tmp_t.sort_values("_idx")["dt_log1p"].to_numpy(dtype=np.float64)

    # 5. Numeric & categorical columns
    for col in raw_df.columns:
        if col.lower() in excluded:
            continue
        series = raw_df[col]
        if pd.api.types.is_numeric_dtype(series):
            vals = series.to_numpy(dtype=np.float64, copy=True)
            vals[~np.isfinite(vals)] = np.nan
            if np.nanstd(vals) < 1e-12:
                continue
            if any(k in col.lower() for k in ("amt", "amount", "balance", "pop")) and np.nanmin(vals) >= 0.0:
                feat_dict[f"{col}_log1p"] = np.log1p(np.clip(vals, 0.0, None))
            else:
                feat_dict[col] = vals
        else:
            nunique = series.nunique(dropna=True)
            if 1 < nunique <= 12:
                # One-hot encode low-cardinality categoricals cleanly
                dummies = pd.get_dummies(series.astype(str), prefix=col, dtype=np.float64)
                for dcol in dummies.columns:
                    feat_dict[dcol] = dummies[dcol].to_numpy(dtype=np.float64)
            elif 12 < nunique <= 60:
                freqs = series.astype(str).value_counts(normalize=True)
                feat_dict[f"{col}_freq"] = series.astype(str).map(freqs).to_numpy(dtype=np.float64)

    # 6. Unsupervised amount-vs-category z-score
    cat_col = next((cols_lower[k] for k in ("category", "type") if k in cols_lower), None)
    if amt_col and cat_col and amt_col.lower() not in excluded and cat_col.lower() not in excluded:
        amt_log = np.log1p(
            np.clip(pd.to_numeric(raw_df[amt_col], errors="coerce").to_numpy(dtype=np.float64), 0.0, None)
        )
        tmp = pd.DataFrame({"cat": raw_df[cat_col].astype(str), "amt": amt_log})
        grp = tmp.groupby("cat")["amt"]
        means = grp.transform("mean").to_numpy(dtype=np.float64)
        stds = np.maximum(grp.transform("std").fillna(1.0).to_numpy(dtype=np.float64), 1e-3)
        feat_dict[f"{amt_col}_vs_{cat_col}_z"] = (amt_log - means) / stds

    if len(feat_dict) < 2:
        raise ValueError(
            "Dataset has fewer than 2 usable numeric/categorical features after excluding IDs and labels."
        )

    feature_df = pd.DataFrame(feat_dict)
    return feature_df, list(feature_df.columns)


class UniversalTabPreprocessor(TransactionPreprocessor):
    """Lightweight TransactionPreprocessor adapter for arbitrary extracted numeric DataFrames."""

    def __init__(self, feature_columns: Sequence[str]) -> None:
        super().__init__(feature_columns=feature_columns, scaler_type="standard", log1p_amount=False)


def _train_robust_denoising_autoencoder(
    model: TransactionAutoencoder,
    X_train: np.ndarray,
    X_val: np.ndarray,
    epochs: int = 24,
    batch_size: int = 512,
    learning_rate: float = 2e-3,
    early_stopping_patience: int = 5,
    input_noise_std: float = 0.10,
) -> Tuple[TransactionAutoencoder, Dict[str, Any]]:
    """Train with SmoothL1 (Huber) loss so unflagged training anomalies do not distort the normal manifold."""
    train_loader = DataLoader(TensorDataset(torch.tensor(X_train, dtype=torch.float32)), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.tensor(X_val, dtype=torch.float32)), batch_size=batch_size, shuffle=False)

    criterion = nn.SmoothL1Loss(beta=1.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

    best_val = float("inf")
    best_epoch = 0
    no_improve = 0
    history: List[Dict[str, float]] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        best_path = Path(tmpdir) / "best.pt"
        for epoch in range(1, epochs + 1):
            model.train()
            tr_sum, tr_n = 0.0, 0
            for (bx,) in train_loader:
                noisy = bx + torch.randn_like(bx) * input_noise_std if input_noise_std > 0 else bx
                optimizer.zero_grad()
                out = model(noisy)
                loss = criterion(out, bx)
                loss.backward()
                optimizer.step()
                tr_sum += float(loss.item()) * bx.size(0)
                tr_n += bx.size(0)

            model.eval()
            va_sum, va_n = 0.0, 0
            with torch.no_grad():
                for (bx,) in val_loader:
                    loss = criterion(model(bx), bx)
                    va_sum += float(loss.item()) * bx.size(0)
                    va_n += bx.size(0)

            avg_tr = tr_sum / max(tr_n, 1)
            avg_va = va_sum / max(va_n, 1)
            scheduler.step(avg_va)
            history.append({"epoch": epoch, "train_loss": round(avg_tr, 6), "val_loss": round(avg_va, 6)})

            if avg_va < best_val - 1e-5:
                best_val = avg_va
                best_epoch = epoch
                no_improve = 0
                torch.save(model.state_dict(), best_path)
            else:
                no_improve += 1
                if no_improve >= early_stopping_patience:
                    break

        model.load_state_dict(torch.load(best_path, map_location="cpu", weights_only=True))
    model.eval()
    return model, {"epochs_ran": len(history), "best_epoch": best_epoch, "best_val_loss": round(best_val, 6)}


def _select_robust_mad_threshold(val_errors: np.ndarray, k_mad: float = 5.0, min_percentile: float = 98.5) -> float:
    """Robust threshold combining Median + k * MAD and high percentile, immune to uncleaned outliers."""
    med = float(np.median(val_errors))
    mad = float(np.median(np.abs(val_errors - med)))
    scaled_mad = 1.4826 * mad
    mad_thresh = med + k_mad * max(scaled_mad, 1e-6)
    p_thresh = float(np.percentile(val_errors, min_percentile))
    return float(max(mad_thresh, p_thresh))


def run_universal_unsupervised_pipeline(
    raw_df: pd.DataFrame,
    max_train_rows: int = 50000,
    epochs: int = 24,
    batch_size: int = 512,
    random_seed: int = 42,
) -> Dict[str, Any]:
    """Train a fresh robust unsupervised Autoencoder on an arbitrary transaction schema and score all rows.

    Strictly drops any detected label column before feature extraction and training.
    If a binary label column exists in raw_df, it is evaluated ONLY after scoring.
    """
    set_global_seed(random_seed)
    label_col = detect_label_column(raw_df)
    y_true: Optional[np.ndarray] = None
    if label_col is not None:
        y_true = raw_df[label_col].astype(int).to_numpy()

    feat_df, feature_cols = extract_universal_numeric_features(
        raw_df, exclude_columns=[label_col] if label_col else ()
    )

    n_rows = len(feat_df)
    if n_rows < 20:
        raise ValueError(
            f"Need at least 20 rows to fit an adaptive unsupervised model on an arbitrary schema (got {n_rows})."
        )

    rng = np.random.default_rng(random_seed)
    if n_rows > max_train_rows:
        fit_idx = rng.choice(n_rows, size=max_train_rows, replace=False)
        fit_df = feat_df.iloc[fit_idx].reset_index(drop=True)
    else:
        fit_df = feat_df

    train_df, val_df = train_test_split(fit_df, test_size=0.20, random_state=random_seed)
    prep = UniversalTabPreprocessor(feature_columns=feature_cols)
    X_train = prep.fit_transform(train_df)
    X_val = prep.transform(val_df)
    X_all = prep.transform(feat_df)

    in_dim = len(feature_cols)
    h1 = max(min(in_dim * 2, 40), 8)
    h2 = max(h1 // 2, 4)
    latent = max(min(in_dim // 4, h2 - 1), 2)

    model = TransactionAutoencoder(
        input_dim=in_dim,
        encoder_dims=[h1, h2],
        latent_dim=latent,
        decoder_dims=[h2, h1],
        activation="leaky_relu",
        use_layer_norm=True,
    )
    trained_model, train_summary = _train_robust_denoising_autoencoder(
        model=model,
        X_train=X_train,
        X_val=X_val,
        epochs=epochs,
        batch_size=min(batch_size, max(16, len(X_train) // 4)),
        learning_rate=2e-3,
        early_stopping_patience=5,
        input_noise_std=0.10,
    )

    # Calibrate per-feature scales using mean validation error with a safe floor (prevents 1e-4 blow-up on binary flags)
    _, _, raw_val_feat = compute_reconstruction_outputs(trained_model, X_val, error_metric="mse")
    feature_scales = np.maximum(np.mean(raw_val_feat, axis=0), 0.05)
    _, val_errors, _ = compute_reconstruction_outputs(
        trained_model, X_val, error_metric="mse", feature_scales=feature_scales
    )
    threshold = _select_robust_mad_threshold(val_errors, k_mad=6.0, min_percentile=99.0)

    id_col = next((c for c in ("TransactionID", "trans_num", "transaction_id") if c in raw_df.columns), None)
    tx_ids = raw_df[id_col].astype(str).tolist() if id_col else [f"ROW-{i:06d}" for i in range(n_rows)]

    engine = AnomalyDetectionEngine(
        model=trained_model,
        preprocessor=prep,
        threshold=threshold,
        error_metric="mse",
        investigation_multiplier=1.5,
        feature_columns=feature_cols,
        feature_scales=feature_scales,
    )
    scored_df, _, _ = engine.score_scaled_matrix(X_all, transaction_ids=tx_ids, top_k_features=5)

    amt_col = next((c for c in raw_df.columns if c.lower() in ("amt", "amount")), None)
    if amt_col:
        scored_df.insert(1, "Amount", pd.to_numeric(raw_df[amt_col], errors="coerce").to_numpy())
    time_col = next((c for c in raw_df.columns if c.lower() in ("time", "unix_time", "step")), None)
    if time_col:
        scored_df.insert(2 if amt_col else 1, "Time", pd.to_numeric(raw_df[time_col], errors="coerce").to_numpy())

    explainer = TransactionExplainer(
        model=trained_model,
        preprocessor=prep,
        threshold=threshold,
        error_metric="mse",
        investigation_multiplier=1.5,
        feature_scales=feature_scales,
    )

    eval_metrics: Optional[Dict[str, Any]] = None
    if y_true is not None and len(np.unique(y_true)) > 1:
        eval_metrics = compute_classification_metrics(
            y_true=y_true,
            y_pred=scored_df["is_anomaly"].to_numpy(),
            scores=scored_df["reconstruction_error"].to_numpy(),
            inference_seconds=0.0,
            model_name="Universal Adaptive Autoencoder",
        )

    return {
        "scored_df": scored_df,
        "feat_df": feat_df,
        "feature_columns": feature_cols,
        "threshold": float(threshold),
        "train_summary": train_summary,
        "explainer": explainer,
        "label_column_detected": label_col,
        "eval_metrics": eval_metrics,
        "meta": {
            "mode": "universal_adaptive",
            "rows_scored": int(n_rows),
            "features_extracted": len(feature_cols),
            "labels_used_in_training": False,
            "normal_count": int((scored_df["status"] == "Normal").sum()),
            "suspicious_count": int((scored_df["status"] == "Suspicious").sum()),
            "investigation_count": int((scored_df["status"] == "Requires Investigation").sum()),
        },
    }
